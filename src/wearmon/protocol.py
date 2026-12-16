"""Versioned, CRC32-protected binary packet protocol with TLV payloads and MTU fragmentation."""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass, field
from enum import IntEnum, StrEnum

MAGIC = b"WM"
PROTOCOL_VERSION = 1
HEADER_FORMAT = "!2sBIHIBH"  # magic(2), ver(1), dev_id(4), seq(2), ts_ms(4), type(1), len(2)
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)  # 16 bytes
CRC_SIZE = 4
MIN_PACKET_SIZE = HEADER_SIZE + CRC_SIZE  # 20 bytes
MAX_PAYLOAD_SIZE = 2048
MAX_PACKET_SIZE = HEADER_SIZE + MAX_PAYLOAD_SIZE + CRC_SIZE

FRAG_MAGIC = b"WF"
FRAG_HEADER_FORMAT = "!2sHBBB"  # magic(2), msg_id(2), frag_idx(1), frag_total(1), chunk_len(1)
FRAG_HEADER_SIZE = struct.calcsize(FRAG_HEADER_FORMAT)  # 7 bytes
SUPPORTED_MTUS = (20, 185, 244)
MAX_FRAGMENTS = 128
MAX_REASSEMBLY_BUFFER = 64


class PacketType(IntEnum):
    TELEMETRY = 1
    HEARTBEAT = 2


class TLVType(IntEnum):
    ACCEL_XYZ = 0x01
    GYRO_XYZ = 0x02
    HEART_RATE = 0x03
    SKIN_TEMP = 0x04
    BATTERY = 0x05
    STATUS_FLAGS = 0x06


TLV_SIZES: dict[int, int] = {
    TLVType.ACCEL_XYZ: 12,
    TLVType.GYRO_XYZ: 12,
    TLVType.HEART_RATE: 4,
    TLVType.SKIN_TEMP: 4,
    TLVType.BATTERY: 1,
    TLVType.STATUS_FLAGS: 2,
}


class ErrorCode(StrEnum):
    EMPTY_INPUT = "EMPTY_INPUT"
    TOO_SHORT = "TOO_SHORT"
    TOO_LARGE = "TOO_LARGE"
    BAD_MAGIC = "BAD_MAGIC"
    UNSUPPORTED_VERSION = "UNSUPPORTED_VERSION"
    UNKNOWN_PACKET_TYPE = "UNKNOWN_PACKET_TYPE"
    LENGTH_MISMATCH = "LENGTH_MISMATCH"
    CRC_MISMATCH = "CRC_MISMATCH"
    BAD_TLV = "BAD_TLV"
    BAD_FRAGMENT = "BAD_FRAGMENT"
    REASSEMBLY_TIMEOUT = "REASSEMBLY_TIMEOUT"


@dataclass(frozen=True, slots=True)
class ProtocolError:
    code: ErrorCode
    message: str


@dataclass(frozen=True, slots=True)
class TLVRecord:
    tlv_type: TLVType
    value: tuple[float, ...] | float | int


@dataclass(frozen=True, slots=True)
class TelemetryPacket:
    device_id: int
    seq: int
    timestamp_ms: int
    packet_type: PacketType
    records: tuple[TLVRecord, ...]
    version: int = PROTOCOL_VERSION


def _encode_tlv(record: TLVRecord) -> bytes:
    t = int(record.tlv_type)
    if record.tlv_type in (TLVType.ACCEL_XYZ, TLVType.GYRO_XYZ):
        if not isinstance(record.value, (tuple, list)) or len(record.value) != 3:
            raise ValueError(f"{record.tlv_type.name} requires 3 floats")
        payload = struct.pack(
            "!3f", float(record.value[0]), float(record.value[1]), float(record.value[2])
        )
    elif record.tlv_type in (TLVType.HEART_RATE, TLVType.SKIN_TEMP):
        payload = struct.pack("!f", float(record.value))  # type: ignore[arg-type]
    elif record.tlv_type == TLVType.BATTERY:
        val = int(record.value)  # type: ignore[arg-type]
        if not (0 <= val <= 255):
            raise ValueError("BATTERY must fit in uint8")
        payload = struct.pack("!B", val)
    elif record.tlv_type == TLVType.STATUS_FLAGS:
        val = int(record.value)  # type: ignore[arg-type]
        if not (0 <= val <= 65535):
            raise ValueError("STATUS_FLAGS must fit in uint16")
        payload = struct.pack("!H", val)
    else:
        raise ValueError(f"Unsupported TLV type: {t}")
    return struct.pack("!BB", t, len(payload)) + payload


def encode_packet(packet: TelemetryPacket) -> bytes:
    """Encode a TelemetryPacket into a CRC32-protected binary frame."""
    if packet.version != PROTOCOL_VERSION:
        raise ValueError(f"Unsupported version: {packet.version}")
    if not (0 <= packet.device_id <= 0xFFFFFFFF):
        raise ValueError("device_id must fit in uint32")
    if not (0 <= packet.timestamp_ms <= 0xFFFFFFFF):
        raise ValueError("timestamp_ms must fit in uint32")

    seq = packet.seq & 0xFFFF
    payload = b"".join(_encode_tlv(r) for r in packet.records)
    if len(payload) > MAX_PAYLOAD_SIZE:
        raise ValueError(f"Payload too large: {len(payload)} > {MAX_PAYLOAD_SIZE}")

    header = struct.pack(
        HEADER_FORMAT,
        MAGIC,
        packet.version,
        packet.device_id,
        seq,
        packet.timestamp_ms,
        int(packet.packet_type),
        len(payload),
    )
    body = header + payload
    crc = zlib.crc32(body) & 0xFFFFFFFF
    return body + struct.pack("!I", crc)


def decode_packet(raw: bytes | bytearray | memoryview) -> TelemetryPacket | ProtocolError:
    """Decode raw bytes into a TelemetryPacket or a typed ProtocolError. Never crashes."""
    if not isinstance(raw, (bytes, bytearray, memoryview)):
        return ProtocolError(ErrorCode.BAD_MAGIC, "Input must be bytes-like")

    n = len(raw)
    if n == 0:
        return ProtocolError(ErrorCode.EMPTY_INPUT, "Empty packet")
    if n > MAX_PACKET_SIZE:
        return ProtocolError(ErrorCode.TOO_LARGE, f"Packet size {n} exceeds {MAX_PACKET_SIZE}")
    if n < MIN_PACKET_SIZE:
        return ProtocolError(ErrorCode.TOO_SHORT, f"Packet size {n} < minimum {MIN_PACKET_SIZE}")

    data = bytes(raw)
    magic, version, device_id, seq, ts_ms, pkt_type_raw, payload_len = struct.unpack(
        HEADER_FORMAT, data[:HEADER_SIZE]
    )
    if magic != MAGIC:
        return ProtocolError(ErrorCode.BAD_MAGIC, f"Invalid magic: {magic!r}")
    if version != PROTOCOL_VERSION:
        return ProtocolError(ErrorCode.UNSUPPORTED_VERSION, f"Unsupported version: {version}")

    try:
        pkt_type = PacketType(pkt_type_raw)
    except ValueError:
        return ProtocolError(ErrorCode.UNKNOWN_PACKET_TYPE, f"Unknown packet type: {pkt_type_raw}")

    if payload_len > MAX_PAYLOAD_SIZE:
        return ProtocolError(
            ErrorCode.TOO_LARGE, f"Declared payload {payload_len} > {MAX_PAYLOAD_SIZE}"
        )

    expected_total = HEADER_SIZE + payload_len + CRC_SIZE
    if n != expected_total:
        return ProtocolError(
            ErrorCode.LENGTH_MISMATCH,
            f"Actual size {n} != expected {expected_total} (payload_len={payload_len})",
        )

    body = data[: HEADER_SIZE + payload_len]
    (expected_crc,) = struct.unpack("!I", data[HEADER_SIZE + payload_len :])
    actual_crc = zlib.crc32(body) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        return ProtocolError(
            ErrorCode.CRC_MISMATCH,
            f"CRC mismatch: got 0x{actual_crc:08x}, expected 0x{expected_crc:08x}",
        )

    records: list[TLVRecord] = []
    offset = HEADER_SIZE
    end = HEADER_SIZE + payload_len
    while offset < end:
        if offset + 2 > end:
            return ProtocolError(ErrorCode.BAD_TLV, "Truncated TLV header")
        t_raw, length = data[offset], data[offset + 1]
        offset += 2
        if offset + length > end:
            return ProtocolError(ErrorCode.BAD_TLV, "TLV value exceeds payload bounds")
        expected_len = TLV_SIZES.get(t_raw)
        if expected_len is None:
            return ProtocolError(ErrorCode.BAD_TLV, f"Unknown TLV type: {t_raw}")
        if length != expected_len:
            return ProtocolError(
                ErrorCode.BAD_TLV, f"TLV 0x{t_raw:02x} length {length} != {expected_len}"
            )

        val_bytes = data[offset : offset + length]
        offset += length
        tlv_type = TLVType(t_raw)
        if tlv_type in (TLVType.ACCEL_XYZ, TLVType.GYRO_XYZ):
            val: tuple[float, ...] | float | int = struct.unpack("!3f", val_bytes)
        elif tlv_type in (TLVType.HEART_RATE, TLVType.SKIN_TEMP):
            (val,) = struct.unpack("!f", val_bytes)
        elif tlv_type == TLVType.BATTERY:
            (val,) = struct.unpack("!B", val_bytes)
        else:
            (val,) = struct.unpack("!H", val_bytes)
        records.append(TLVRecord(tlv_type=tlv_type, value=val))

    return TelemetryPacket(
        device_id=device_id,
        seq=seq,
        timestamp_ms=ts_ms,
        packet_type=pkt_type,
        records=tuple(records),
        version=version,
    )


def fragment_packet(packet_bytes: bytes, mtu: int, msg_id: int) -> list[bytes]:
    """Split an encoded packet into link-layer fragments of at most `mtu` bytes."""
    if mtu <= FRAG_HEADER_SIZE:
        raise ValueError(f"MTU {mtu} must exceed fragment header size {FRAG_HEADER_SIZE}")
    if not packet_bytes:
        raise ValueError("Cannot fragment empty packet")

    max_chunk = mtu - FRAG_HEADER_SIZE
    total = (len(packet_bytes) + max_chunk - 1) // max_chunk
    if total > MAX_FRAGMENTS:
        raise ValueError(f"Fragment count {total} exceeds maximum {MAX_FRAGMENTS}")

    msg_id_u16 = msg_id & 0xFFFF
    fragments: list[bytes] = []
    for idx in range(total):
        chunk = packet_bytes[idx * max_chunk : (idx + 1) * max_chunk]
        hdr = struct.pack(FRAG_HEADER_FORMAT, FRAG_MAGIC, msg_id_u16, idx, total, len(chunk))
        fragments.append(hdr + chunk)
    return fragments


@dataclass
class _PendingAssembly:
    total: int
    created_ms: int
    chunks: dict[int, bytes] = field(default_factory=dict)


class FragmentReassembler:
    """Reassembles MTU fragments with duplicate/reorder handling and timeouts."""

    def __init__(self, timeout_ms: int = 2000, max_pending: int = MAX_REASSEMBLY_BUFFER) -> None:
        self.timeout_ms = timeout_ms
        self.max_pending = max_pending
        self._pending: dict[int, _PendingAssembly] = {}
        self.timeouts: int = 0
        self.duplicates: int = 0

    def expire(self, now_ms: int) -> list[ProtocolError]:
        expired_ids = [
            mid
            for mid, entry in self._pending.items()
            if now_ms - entry.created_ms > self.timeout_ms
        ]
        errors: list[ProtocolError] = []
        for mid in expired_ids:
            del self._pending[mid]
            self.timeouts += 1
            errors.append(
                ProtocolError(ErrorCode.REASSEMBLY_TIMEOUT, f"Fragment msg_id={mid} timed out")
            )
        return errors

    def feed(self, frame: bytes, now_ms: int) -> bytes | ProtocolError | None:
        """Feed one fragment frame. Returns reassembled packet bytes, ProtocolError, or None."""
        self.expire(now_ms)
        if len(frame) < FRAG_HEADER_SIZE:
            return ProtocolError(ErrorCode.BAD_FRAGMENT, "Fragment shorter than header")

        magic, msg_id, idx, total, chunk_len = struct.unpack(
            FRAG_HEADER_FORMAT, frame[:FRAG_HEADER_SIZE]
        )
        if magic != FRAG_MAGIC:
            return ProtocolError(ErrorCode.BAD_FRAGMENT, f"Invalid fragment magic: {magic!r}")
        if total == 0 or total > MAX_FRAGMENTS or idx >= total:
            return ProtocolError(ErrorCode.BAD_FRAGMENT, f"Invalid index {idx}/{total}")
        if len(frame) != FRAG_HEADER_SIZE + chunk_len:
            return ProtocolError(ErrorCode.BAD_FRAGMENT, "Fragment chunk length mismatch")

        chunk = frame[FRAG_HEADER_SIZE:]
        entry = self._pending.get(msg_id)
        if entry is None:
            if len(self._pending) >= self.max_pending:
                oldest_id = min(self._pending, key=lambda k: self._pending[k].created_ms)
                del self._pending[oldest_id]
                self.timeouts += 1
            entry = _PendingAssembly(total=total, created_ms=now_ms)
            self._pending[msg_id] = entry
        elif entry.total != total:
            return ProtocolError(ErrorCode.BAD_FRAGMENT, "Inconsistent fragment total")

        if idx in entry.chunks:
            self.duplicates += 1
        else:
            entry.chunks[idx] = chunk

        if len(entry.chunks) == entry.total:
            assembled = b"".join(entry.chunks[i] for i in range(entry.total))
            del self._pending[msg_id]
            return assembled
        return None


@dataclass(frozen=True, slots=True)
class SequenceStatus:
    status: str  # "in_order" | "gap" | "duplicate" | "reordered"
    missed_count: int = 0


class SequenceTracker:
    """Tracks 16-bit wrapping sequence numbers for gaps, duplicates, and reordering."""

    def __init__(self, window_size: int = 64) -> None:
        self.window_size = window_size
        self._expected_seq: int | None = None
        self._seen: set[int] = set()

    def observe(self, seq: int) -> SequenceStatus:
        seq &= 0xFFFF
        if self._expected_seq is None:
            self._expected_seq = (seq + 1) & 0xFFFF
            self._seen.add(seq)
            return SequenceStatus("in_order", 0)

        if seq in self._seen:
            return SequenceStatus("duplicate", 0)

        diff = (seq - self._expected_seq) & 0xFFFF
        if diff == 0:
            self._seen.add(seq)
            self._expected_seq = (seq + 1) & 0xFFFF
            self._prune_seen()
            return SequenceStatus("in_order", 0)
        if diff < 0x8000:
            # Forward jump -> gap
            self._seen.add(seq)
            self._expected_seq = (seq + 1) & 0xFFFF
            self._prune_seen()
            return SequenceStatus("gap", diff)

        # Behind _expected_seq -> reordered if within window
        self._seen.add(seq)
        self._prune_seen()
        return SequenceStatus("reordered", 0)

    def _prune_seen(self) -> None:
        if len(self._seen) > self.window_size * 2:
            assert self._expected_seq is not None
            keep = {(self._expected_seq - i) & 0xFFFF for i in range(1, self.window_size + 1)}
            self._seen &= keep
