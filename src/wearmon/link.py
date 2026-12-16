"""Seeded BLE-like link simulator with loss, bursts, bit-flips, jitter, reordering, and clock drift."""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class LinkConfig:
    seed: int = 42
    loss_rate: float = 0.0
    burst_loss_prob: float = 0.0
    burst_length_range: tuple[int, int] = (2, 5)
    corruption_rate: float = 0.0
    duplicate_rate: float = 0.0
    reorder_rate: float = 0.0
    jitter_ms_max: float = 0.0
    disconnect_prob: float = 0.0
    reconnect_packets: int = 3
    clock_offset_ms: int = 0
    clock_drift_ppm: float = 0.0


@dataclass
class LinkStats:
    sent_packets: int = 0
    delivered_packets: int = 0
    dropped_packets: int = 0
    corrupted_packets: int = 0
    duplicated_packets: int = 0
    reordered_packets: int = 0
    disconnect_events: int = 0

    @property
    def loss_fraction(self) -> float:
        if self.sent_packets == 0:
            return 0.0
        return self.dropped_packets / self.sent_packets


@dataclass(frozen=True, slots=True)
class LinkDelivery:
    payload: bytes
    arrival_ms: float
    corrupted: bool
    duplicated: bool
    reordered: bool


class SimulatedLink:
    """Deterministic BLE-like unreliable link simulator."""

    def __init__(self, config: LinkConfig | None = None) -> None:
        self.config = config or LinkConfig()
        self._rng = random.Random(self.config.seed)
        self.stats = LinkStats()
        self._burst_remaining = 0
        self._disconnect_remaining = 0
        self._reorder_buffer: list[tuple[bytes, float]] = []

    def device_to_host_time_ms(self, device_ts_ms: int) -> float:
        drift_factor = 1.0 + (self.config.clock_drift_ppm * 1e-6)
        return device_ts_ms * drift_factor + self.config.clock_offset_ms

    def _corrupt_bytes(self, data: bytes) -> bytes:
        if not data:
            return data
        buf = bytearray(data)
        byte_idx = self._rng.randrange(len(buf))
        bit_idx = self._rng.randrange(8)
        buf[byte_idx] ^= 1 << bit_idx
        return bytes(buf)

    def transmit(self, packet_bytes: bytes, device_ts_ms: int) -> list[LinkDelivery]:
        """Transmit one packet through the simulated link and return 0..N deliveries."""
        self.stats.sent_packets += 1
        cfg = self.config

        # Connection drop & reconnect state
        if self._disconnect_remaining > 0:
            self._disconnect_remaining -= 1
            self.stats.dropped_packets += 1
            return []
        if cfg.disconnect_prob > 0.0 and self._rng.random() < cfg.disconnect_prob:
            self.stats.disconnect_events += 1
            self._disconnect_remaining = max(1, cfg.reconnect_packets) - 1
            self.stats.dropped_packets += 1
            return []

        # Burst loss
        if self._burst_remaining > 0:
            self._burst_remaining -= 1
            self.stats.dropped_packets += 1
            return []
        if cfg.burst_loss_prob > 0.0 and self._rng.random() < cfg.burst_loss_prob:
            lo, hi = cfg.burst_length_range
            self._burst_remaining = max(0, self._rng.randint(lo, hi) - 1)
            self.stats.dropped_packets += 1
            return []

        # Independent loss
        if cfg.loss_rate > 0.0 and self._rng.random() < cfg.loss_rate:
            self.stats.dropped_packets += 1
            return []

        corrupted = False
        payload = packet_bytes
        if cfg.corruption_rate > 0.0 and self._rng.random() < cfg.corruption_rate:
            payload = self._corrupt_bytes(payload)
            corrupted = True
            self.stats.corrupted_packets += 1

        jitter = self._rng.uniform(0.0, cfg.jitter_ms_max) if cfg.jitter_ms_max > 0.0 else 0.0
        arrival_ms = self.device_to_host_time_ms(device_ts_ms) + jitter

        deliveries: list[LinkDelivery] = []

        # Reorder: hold current packet until next delivery
        if (
            cfg.reorder_rate > 0.0
            and self._rng.random() < cfg.reorder_rate
            and not self._reorder_buffer
        ):
            self._reorder_buffer.append((payload, arrival_ms))
            self.stats.reordered_packets += 1
            return []

        deliveries.append(
            LinkDelivery(
                payload=payload,
                arrival_ms=arrival_ms,
                corrupted=corrupted,
                duplicated=False,
                reordered=False,
            )
        )
        self.stats.delivered_packets += 1

        if self._reorder_buffer:
            held_payload, held_arrival = self._reorder_buffer.pop(0)
            deliveries.append(
                LinkDelivery(
                    payload=held_payload,
                    arrival_ms=max(arrival_ms + 1.0, held_arrival),
                    corrupted=False,
                    duplicated=False,
                    reordered=True,
                )
            )
            self.stats.delivered_packets += 1

        if cfg.duplicate_rate > 0.0 and self._rng.random() < cfg.duplicate_rate:
            deliveries.append(
                LinkDelivery(
                    payload=payload,
                    arrival_ms=arrival_ms + 0.5,
                    corrupted=corrupted,
                    duplicated=True,
                    reordered=False,
                )
            )
            self.stats.duplicated_packets += 1
            self.stats.delivered_packets += 1

        return deliveries

    def flush(self) -> list[LinkDelivery]:
        """Flush any buffered reordered packets at end of stream."""
        out: list[LinkDelivery] = []
        while self._reorder_buffer:
            held_payload, held_arrival = self._reorder_buffer.pop(0)
            out.append(
                LinkDelivery(
                    payload=held_payload,
                    arrival_ms=held_arrival,
                    corrupted=False,
                    duplicated=False,
                    reordered=True,
                )
            )
            self.stats.delivered_packets += 1
        return out
