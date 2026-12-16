"""Tests for wearmon.protocol: binary framing, CRC32, TLV, MTU fragmentation, sequence tracking."""

from __future__ import annotations

import struct
import time

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from wearmon.protocol import (
    HEADER_SIZE,
    MAX_PACKET_SIZE,
    ErrorCode,
    FragmentReassembler,
    PacketType,
    ProtocolError,
    SequenceTracker,
    TelemetryPacket,
    TLVRecord,
    TLVType,
    decode_packet,
    encode_packet,
    fragment_packet,
)


def _sample_records() -> tuple[TLVRecord, ...]:
    return (
        TLVRecord(TLVType.ACCEL_XYZ, (0.125, -0.25, 9.81)),
        TLVRecord(TLVType.GYRO_XYZ, (1.5, -2.0, 0.5)),
        TLVRecord(TLVType.HEART_RATE, 72.5),
        TLVRecord(TLVType.SKIN_TEMP, 36.4),
        TLVRecord(TLVType.BATTERY, 88),
        TLVRecord(TLVType.STATUS_FLAGS, 0x0003),
    )


@pytest.mark.parametrize(
    "record",
    [
        pytest.param(TLVRecord(TLVType.ACCEL_XYZ, (0.1, -0.2, 9.8)), id="accel"),
        pytest.param(TLVRecord(TLVType.GYRO_XYZ, (10.0, -5.5, 2.25)), id="gyro"),
        pytest.param(TLVRecord(TLVType.HEART_RATE, 68.5), id="heart_rate"),
        pytest.param(TLVRecord(TLVType.SKIN_TEMP, 36.25), id="skin_temp"),
        pytest.param(TLVRecord(TLVType.BATTERY, 95), id="battery"),
        pytest.param(TLVRecord(TLVType.STATUS_FLAGS, 0x0102), id="status_flags"),
    ],
)
def test_encode_decode_round_trip_per_tlv(record: TLVRecord) -> None:
    pkt = TelemetryPacket(
        device_id=1001,
        seq=7,
        timestamp_ms=123456,
        packet_type=PacketType.TELEMETRY,
        records=(record,),
    )
    raw = encode_packet(pkt)
    decoded = decode_packet(raw)
    assert isinstance(decoded, TelemetryPacket)
    assert decoded.device_id == 1001
    assert decoded.seq == 7
    assert decoded.timestamp_ms == 123456
    assert decoded.packet_type == PacketType.TELEMETRY
    assert len(decoded.records) == 1
    assert decoded.records[0].tlv_type == record.tlv_type
    if isinstance(record.value, (tuple, float)):
        assert decoded.records[0].value == pytest.approx(record.value, abs=1e-5)
    else:
        assert decoded.records[0].value == record.value


def test_crc_detects_every_single_bit_flip() -> None:
    pkt = TelemetryPacket(
        device_id=2002,
        seq=42,
        timestamp_ms=5000,
        packet_type=PacketType.TELEMETRY,
        records=_sample_records(),
    )
    raw = encode_packet(pkt)
    for byte_idx in range(len(raw)):
        for bit_idx in range(8):
            corrupted = bytearray(raw)
            corrupted[byte_idx] ^= 1 << bit_idx
            res = decode_packet(bytes(corrupted))
            assert isinstance(res, ProtocolError)


@pytest.mark.parametrize(
    "raw,expected_code",
    [
        pytest.param(b"", ErrorCode.EMPTY_INPUT, id="empty"),
        pytest.param(b"WM\x01", ErrorCode.TOO_SHORT, id="too_short"),
        pytest.param(b"A" * (MAX_PACKET_SIZE + 1), ErrorCode.TOO_LARGE, id="too_large"),
        pytest.param(b"XX" + b"\x00" * 18, ErrorCode.BAD_MAGIC, id="bad_magic"),
    ],
)
def test_malformed_inputs_return_typed_errors(raw: bytes, expected_code: ErrorCode) -> None:
    res = decode_packet(raw)
    assert isinstance(res, ProtocolError)
    assert res.code == expected_code


def test_version_mismatch_rejected() -> None:
    pkt = TelemetryPacket(1001, 1, 100, PacketType.HEARTBEAT, ())
    raw = bytearray(encode_packet(pkt))
    raw[2] = 99  # unsupported version
    res = decode_packet(bytes(raw))
    assert isinstance(res, ProtocolError)
    assert res.code == ErrorCode.UNSUPPORTED_VERSION


def test_length_mismatch_rejected() -> None:
    pkt = TelemetryPacket(1001, 1, 100, PacketType.TELEMETRY, (TLVRecord(TLVType.BATTERY, 80),))
    raw = encode_packet(pkt)
    res = decode_packet(raw[:-1])
    assert isinstance(res, ProtocolError)
    assert res.code == ErrorCode.LENGTH_MISMATCH


def test_bad_tlv_rejected() -> None:
    # Craft valid header+CRC with unknown TLV type 0x7F
    payload = b"\x7f\x01\x00"
    hdr = struct.pack("!2sBIHIBH", b"WM", 1, 1001, 1, 100, int(PacketType.TELEMETRY), len(payload))
    import zlib

    body = hdr + payload
    crc = zlib.crc32(body) & 0xFFFFFFFF
    raw = body + struct.pack("!I", crc)
    res = decode_packet(raw)
    assert isinstance(res, ProtocolError)
    assert res.code == ErrorCode.BAD_TLV


@pytest.mark.parametrize("mtu", [20, 185, 244], ids=["mtu20", "mtu185", "mtu244"])
@pytest.mark.parametrize(
    "order", ["in_order", "reversed", "duplicated"], ids=["inorder", "reordered", "dup"]
)
def test_fragmentation_reassembly_all_mtus(mtu: int, order: str) -> None:
    pkt = TelemetryPacket(
        device_id=1001,
        seq=12,
        timestamp_ms=9999,
        packet_type=PacketType.TELEMETRY,
        records=_sample_records(),
    )
    raw = encode_packet(pkt)
    frags = fragment_packet(raw, mtu=mtu, msg_id=55)
    assert all(len(f) <= mtu for f in frags)

    if order == "reversed":
        frags = list(reversed(frags))
    elif order == "duplicated":
        frags = frags + frags[:1]

    reasm = FragmentReassembler(timeout_ms=1000)
    assembled: bytes | None = None
    for i, f in enumerate(frags):
        out = reasm.feed(f, now_ms=100 + i * 10)
        assert not isinstance(out, ProtocolError)
        if out is not None:
            assembled = out
            break
    assert assembled == raw
    decoded = decode_packet(assembled)
    assert isinstance(decoded, TelemetryPacket)
    assert decoded.seq == 12


def test_fragment_timeout_on_missing_fragment() -> None:
    pkt = TelemetryPacket(1001, 1, 100, PacketType.TELEMETRY, _sample_records())
    frags = fragment_packet(encode_packet(pkt), mtu=20, msg_id=9)
    assert len(frags) > 1
    reasm = FragmentReassembler(timeout_ms=500)
    assert reasm.feed(frags[0], now_ms=100) is None
    errs = reasm.expire(now_ms=700)
    assert len(errs) == 1
    assert errs[0].code == ErrorCode.REASSEMBLY_TIMEOUT


def test_sequence_wraparound_gap_dup_reorder() -> None:
    tracker = SequenceTracker()
    assert tracker.observe(65534).status == "in_order"
    assert tracker.observe(65535).status == "in_order"
    assert tracker.observe(0).status == "in_order"
    assert tracker.observe(0).status == "duplicate"
    gap = tracker.observe(3)
    assert gap.status == "gap"
    assert gap.missed_count == 2
    assert tracker.observe(1).status == "reordered"


@given(st.binary(min_size=0, max_size=HEADER_SIZE + 512))
@settings(max_examples=200, deadline=None)
def test_decoder_never_crashes_or_hangs(raw: bytes) -> None:
    t0 = time.perf_counter()
    res = decode_packet(raw)
    elapsed = time.perf_counter() - t0
    assert isinstance(res, (TelemetryPacket, ProtocolError))
    assert elapsed < 0.05
