#!/usr/bin/env python3
# aac_to_ts.py
# convierte AAC ADTS -> TS con PAT+PMT+PES+PCR (audio-only)

import sys
import os
import binascii
from math import floor

TS_PACKET_SIZE = 188

# ---------- helpers PSI (PAT / PMT) ----------
def crc32_mpeg(data: bytes) -> int:
    return binascii.crc32(data) & 0xFFFFFFFF

def build_pat_section(program_number=1, pmt_pid=0x1000, ts_id=1, version=0):
    # Section without pointer_field
    table = bytearray()
    table.append(0x00)  # table_id PAT
    # section_syntax_indicator (1), '0', reserved (3), section_length (12) -> fill later
    # we'll compute section_length = 5 (ts id + ver/flags + sect# + last) + 4 (program loop for one) + 4 CRC = 13
    section_length = 13
    table += ((0xB << 12) | section_length).to_bytes(2, "big")  # 0xB = 1011 -> ssi + reserved bits as usual
    table += ts_id.to_bytes(2, "big")
    table.append((0xC0) | (version << 1) | 1)  # version + current_next_indicator=1
    table.append(0x00)  # section_number
    table.append(0x00)  # last_section_number
    # program loop: program_number + program_map_PID
    table += program_number.to_bytes(2, "big")
    table += ((0xE000) | (pmt_pid & 0x1FFF)).to_bytes(2, "big")
    crc = crc32_mpeg(bytes(table))
    table += crc.to_bytes(4, "big")
    return bytes(table)

def build_pmt_section(program_number=1, pcr_pid=0x1100, audio_pid=0x1100, version=0):
    table = bytearray()
    table.append(0x02)  # table_id PMT
    # compute section_length roughly: fixed part (9) + streams (5 each) + CRC(4)
    section_length = 9 + 5 + 4
    table += ((0xB << 12) | section_length).to_bytes(2, "big")
    table += program_number.to_bytes(2, "big")
    table.append((0xC0) | (version << 1) | 1)
    table.append(0x00)  # section_number
    table.append(0x00)  # last_section_number
    table += ((0xE000) | (pcr_pid & 0x1FFF)).to_bytes(2, "big")
    # program_info_length = 0
    table += (0xF000).to_bytes(2, "big")
    # one stream: audio AAC (stream_type 0x0F)
    table.append(0x0F)
    table += ((0xE000) | (audio_pid & 0x1FFF)).to_bytes(2, "big")
    table += (0xF000).to_bytes(2, "big")  # ES_info_length = 0
    crc = crc32_mpeg(bytes(table))
    table += crc.to_bytes(4, "big")
    return bytes(table)

# ---------- TS packet helpers ----------
def make_psi_ts_packets(section_data: bytes, pid: int, continuity_counter_start: int = 0):
    """Convierte una sección PSI (PAT/PMT) en uno o más paquetes TS de 188 bytes.
       Inserta pointer_field=0 al inicio del primer paquete (sección empieza inmediatamente)."""
    packets = []
    data = bytes([0x00]) + section_data  # pointer_field = 0
    cc = continuity_counter_start
    first = True
    while data:
        header = bytearray(4)
        header[0] = 0x47
        header[1] = ((pid >> 8) & 0x1F)
        if first:
            header[1] |= 0x40  # payload_unit_start_indicator
        header[2] = pid & 0xFF
        header[3] = 0x10 | (cc & 0x0F)  # payload only (no adaptation)
        cc = (cc + 1) & 0x0F
        space = TS_PACKET_SIZE - 4
        payload = data[:space]
        data = data[len(payload):]
        pkt = header + payload
        if len(pkt) < TS_PACKET_SIZE:
            pkt += bytes(TS_PACKET_SIZE - len(pkt))
        packets.append(bytes(pkt))
        first = False
    return packets, cc

def make_null_packet(cc):
    h = bytearray(4)
    h[0] = 0x47
    h[1] = 0x1F  # PID high (0x1FFF)
    h[2] = 0xFF  # PID low
    h[3] = 0x10 | (cc & 0x0F)
    pkt = h + bytes(TS_PACKET_SIZE - 4)
    return bytes(pkt), (cc + 1) & 0x0F

def make_pcr_packet(pid, continuity_counter, pcr_base):
    """Crea un TS packet con adaptation field que contiene PCR (y sin payload)."""
    # Header: set adaptation_field_control = '10' (adaptation only) OR '11' with zero payload. We'll use '10'.
    header = bytearray(4)
    header[0] = 0x47
    header[1] = ((pid >> 8) & 0x1F)
    header[2] = pid & 0xFF
    header[3] = 0x20 | (continuity_counter & 0x0F)  # adaptation only (10) + cc
    continuity_counter = (continuity_counter + 1) & 0x0F

    # adaptation_field_length = 7 (1 flags + 6 bytes PCR) OR could be 8 with stuffing
    adaptation = bytearray()
    # we'll set adaptation_field_length = 7 (1 flag + 6 bytes PCR)
    adaptation.append(7)
    # flags: PCR_flag = 1 << 7
    adaptation.append(0x80)
    # write PCR base (33 bits) and reserved 6 bits + extension 9 bits (we set ext=0)
    # PCR is 27MHz ticks; pcr_base is integer of 90kHz * ? * 300 => we expect caller to pass full PCR value (PCR_base*300)
    # We'll pass full 42-bit PCR as int: pcr_base (in 27MHz ticks)
    pcr = int(pcr_base)  # 27MHz ticks
    pcr_base33 = (pcr >> 9) & ((1 << 33) - 1)
    pcr_ext = pcr & 0x1FF
    # encode: 33 bits base -> 4 bytes + 1 byte with low bits, then 1 byte ext? Standard: 33bits + 6 reserved + 9 ext = 6 bytes
    # Build 6 bytes:
    b0 = (pcr_base33 >> 25) & 0xFF
    b1 = (pcr_base33 >> 17) & 0xFF
    b2 = (pcr_base33 >> 9) & 0xFF
    b3 = (pcr_base33 >> 1) & 0xFF
    b4 = ((pcr_base33 & 0x1) << 7) | 0x7E | ((pcr_ext >> 8) & 0x1)  # last bit + reserved pattern; safe filler
    b5 = pcr_ext & 0xFF
    adaptation += bytes([b0, b1, b2, b3, b4, b5])

    pkt = header + adaptation
    # pad to 188
    if len(pkt) < TS_PACKET_SIZE:
        pkt += bytes(TS_PACKET_SIZE - len(pkt))
    return bytes(pkt), continuity_counter

# ---------- PES helpers ----------
def encode_pts(pts, prefix):
    # prefix: 0x2 for PTS only => marker bits use 0x2 (21) etc. We'll use marker bytes as in ISO.
    pts = int(pts) & ((1 << 33) - 1)
    b0 = ((prefix & 0x0F) << 4) | (((pts >> 30) & 0x07) << 1) | 1
    b1 = (((pts >> 22) & 0xFF) << 1) | 1
    b2 = (((pts >> 15) & 0x7F) << 1) | 1
    b3 = (((pts >> 7) & 0xFF) << 1) | 1
    b4 = (((pts) & 0x7F) << 1) | 1
    return bytes([b0 & 0xFF, b1 & 0xFF, b2 & 0xFF, b3 & 0xFF, b4 & 0xFF])

def build_pes_packet(stream_id, payload: bytes, pts=None, dts=None):
    pes = bytearray()
    pes += b'\x00\x00\x01'
    pes.append(stream_id & 0xFF)
    flags1 = 0x80
    flags2 = 0x00
    pts_bytes = b''
    if pts is not None:
        if dts is not None and dts != pts:
            flags2 |= 0xC0
            pts_bytes = encode_pts(pts, 0x3)  # PTS + DTS marker (0x3 -> 0x31/0x11 later)
            pts_bytes = encode_pts(pts, 0x31) + encode_pts(dts, 0x11)
        else:
            flags2 |= 0x80
            pts_bytes = encode_pts(pts, 0x21)
    pes_header_data_length = len(pts_bytes)
    pes_length = pes_header_data_length + 3 + len(payload)
    # for audio keep length (fits in 16 bits typically)
    if pes_length > 0xFFFF:
        pes_length = 0
    pes += int(pes_length & 0xFFFF).to_bytes(2, "big")
    pes.append(flags1)
    pes.append(flags2)
    pes.append(pes_header_data_length)
    if pts_bytes:
        pes += pts_bytes
    pes += payload
    return bytes(pes)

def packetize_pes_to_ts(pes: bytes, pid: int, continuity_counter_start: int):
    """Devuelve una lista de TS packets que contienen ese PES. El primer TS tiene payload_unit_start_indicator."""
    out = []
    cc = continuity_counter_start
    pointer = 0
    first = True
    # max payload per TS when no adaptation = 184
    while pointer < len(pes):
        header = bytearray(4)
        header[0] = 0x47
        header[1] = ((pid >> 8) & 0x1F)
        if first:
            header[1] |= 0x40  # payload_unit_start_indicator
        header[2] = pid & 0xFF
        header[3] = 0x10 | (cc & 0x0F)  # payload only
        cc = (cc + 1) & 0x0F
        space = TS_PACKET_SIZE - 4
        chunk = pes[pointer:pointer + space]
        pointer += len(chunk)
        pkt = header + chunk
        if len(pkt) < TS_PACKET_SIZE:
            pkt += bytes(TS_PACKET_SIZE - len(pkt))
        out.append(bytes(pkt))
        first = False
    return out, cc

# ---------- main flow ----------
def run(aac_path, out_ts_path,
        program_number=1,
        pmt_pid=0x1000,
        audio_pid=0x1100,
        insert_every_ms=100,
        continuity_starts=None):
    if continuity_starts is None:
        continuity_starts = {"pat":0, "pmt":0, "audio":0, "null":0}
    # Read ADTS frames:
    with open(aac_path, "rb") as f:
        aac = f.read()
    # split ADTS frames
    frames = []
    i = 0
    while i < len(aac) - 7:
        if aac[i] == 0xFF and (aac[i+1] & 0xF0) == 0xF0:
            # length (13 bits) in ADTS header: aac[i+3] bits + aac[i+4] etc.
            frame_len = ((aac[i+3] & 0x03) << 11) | (aac[i+4] << 3) | ((aac[i+5] & 0xE0) >> 5)
            if frame_len < 7 or i + frame_len > len(aac):
                i += 1
                continue
            frames.append(aac[i:i+frame_len])
            i += frame_len
        else:
            i += 1
    if len(frames) == 0:
        raise RuntimeError("No ADTS frames found in input")

    # Build PAT/PMT sections
    pat = build_pat_section(program_number, pmt_pid)
    pmt = build_pmt_section(program_number, pcr_pid=audio_pid, audio_pid=audio_pid)

    # Convert PAT/PMT to TS packets (we will re-use them many times)
    pat_pkts, pat_cc = make_psi_ts_packets(pat, pid=0x0000, continuity_counter_start=continuity_starts.get("pat",0))
    pmt_pkts, pmt_cc = make_psi_ts_packets(pmt, pid=pmt_pid, continuity_counter_start=continuity_starts.get("pmt",0))

    cc_audio = continuity_starts.get("audio", 0)
    cc_null = continuity_starts.get("null", 0)

    # open output
    with open(out_ts_path, "wb") as out:
        # write an initial cycle: PAT + PMT + a PCR packet
        for p in pat_pkts:
            out.write(p)
        for p in pmt_pkts:
            out.write(p)
        # write an initial PCR packet (PCR base use 0)
        pcr_pkt, cc_audio = make_pcr_packet(audio_pid, cc_audio, pcr_base=0)
        out.write(pcr_pkt)

        # now write audio frames as PES, inserting PAT+PMT each N ms
        pts = 0
        pts_inc = int(1024 * 90000 / 48000)  # 1920
        # target number of TS packets per insert cycle approximate:
        # insert_every_ms -> how many frames between insertions
        frames_per_insert = max(1, int((insert_every_ms/1000.0) * 1000 / (1024/48000 * 1000)))  # rough
        # simpler: insert PAT/PMT every N audio frames (approx 5-10). We'll use frames_per_insert=5
        frames_per_insert = max(1, int((insert_every_ms * 48) / 1024))  # approx
        if frames_per_insert < 1:
            frames_per_insert = 1

        counter_since_insert = 0
        for idx, frame in enumerate(frames):
            # build PES for this ADTS frame
            pes = build_pes_packet(stream_id=0xC0, payload=frame, pts=pts, dts=pts)
            ts_list, cc_audio = packetize_pes_to_ts(pes, audio_pid, cc_audio)
            # write TS packets for this PES
            for t in ts_list:
                out.write(t)
            pts += pts_inc
            counter_since_insert += 1

            # insert PAT/PMT and a PCR packet every frames_per_insert frames
            if counter_since_insert >= frames_per_insert:
                # PAT
                for p in pat_pkts:
                    out.write(p)
                # PMT
                for p in pmt_pkts:
                    out.write(p)
                # write PCR packet (PCR from last pts)
                pcr_val = pts * 300  # PCR ticks = PTS (90kHz) * 300 = 27MHz
                pcr_pkt, cc_audio = make_pcr_packet(audio_pid, cc_audio, pcr_base=pcr_val)
                out.write(pcr_pkt)
                counter_since_insert = 0

        # final flush: write a few null packets to pad
        for _ in range(10):
            nullp, cc_null = make_null_packet(cc_null)
            out.write(nullp)

    print("Finished ->", out_ts_path)
    print("PAT/PMT inserted approx every", insert_every_ms, "ms (approx frames_per_insert=", frames_per_insert, ")")
    print("Audio PID:", hex(audio_pid), "PMT PID:", hex(pmt_pid))

# --------- run as script ----------
if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python aac_to_ts.py input.aac output.ts")
        sys.exit(1)
    run(sys.argv[1], sys.argv[2])
