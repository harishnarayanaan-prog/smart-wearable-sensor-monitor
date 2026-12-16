# Binary Packet Protocol Specification (`wearmon.protocol`)

## 1. Frame Layout (Big-Endian / Network Byte Order)

Total overhead: 16-byte header + 4-byte CRC32 = 20 bytes minimum packet size. Maximum payload: 2048 bytes (`MAX_PACKET_SIZE = 2068`).

| Offset | Field | Format | Size | Notes |
| --- | --- | --- | --- | --- |
| `0` | `magic` | `2s` | 2 B | `0x57 0x4D` (`b"WM"`) |
| `2` | `version` | `B` | 1 B | `1` |
| `3` | `device_id` | `I` | 4 B | Synthetic uint32 |
| `7` | `seq` | `H` | 2 B | Wrapping uint16 |
| `9` | `timestamp_ms` | `I` | 4 B | Device clock ms |
| `13` | `packet_type` | `B` | 1 B | `1=TELEMETRY`, `2=HEARTBEAT` |
| `14` | `length` | `H` | 2 B | Payload byte length |
| `16` | `payload` | `bytes` | `length` B | Concatenated TLV records |
| `16+L` | `crc32` | `I` | 4 B | `zlib.crc32(header + payload) & 0xFFFFFFFF` |

## 2. TLV Record Types

| `T` | Name | `L` | Encoding | Units |
| --- | --- | --- | --- | --- |
| `0x01` | `ACCEL_XYZ` | 12 | `!3f` | $\text{m/s}^2$ |
| `0x02` | `GYRO_XYZ` | 12 | `!3f` | $\text{deg/s}$ |
| `0x03` | `HEART_RATE` | 4 | `!f` | bpm (simulated) |
| `0x04` | `SKIN_TEMP` | 4 | `!f` | °C (simulated) |
| `0x05` | `BATTERY` | 1 | `!B` | % (`0..100`) |
| `0x06` | `STATUS_FLAGS` | 2 | `!H` | Bitmask |

## 3. MTU Fragmentation & Reassembly

Supports BLE ATT MTUs of `20`, `185`, and `244` bytes via `fragment_packet(packet_bytes, mtu, msg_id)` and `FragmentReassembler`:
- Fragment header (7 bytes): `magic=b"WF"` (2B), `msg_id` (2B), `frag_idx` (1B), `frag_total` (1B), `chunk_len` (1B).
- Out-of-order and duplicate fragments are tolerated; missing fragments expire after `timeout_ms` (default 2000 ms) with `REASSEMBLY_TIMEOUT`.

## 4. Typed Error Codes (`ErrorCode`)

`EMPTY_INPUT`, `TOO_SHORT`, `TOO_LARGE`, `BAD_MAGIC`, `UNSUPPORTED_VERSION`, `UNKNOWN_PACKET_TYPE`, `LENGTH_MISMATCH`, `CRC_MISMATCH`, `BAD_TLV`, `BAD_FRAGMENT`, `REASSEMBLY_TIMEOUT`.
