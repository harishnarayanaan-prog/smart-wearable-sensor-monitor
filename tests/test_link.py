"""Tests for wearmon.link: determinism, loss/corruption rates, clock drift."""

from __future__ import annotations

import pytest

from wearmon.link import LinkConfig, SimulatedLink


def test_link_is_deterministic_by_seed() -> None:
    cfg = LinkConfig(
        seed=123,
        loss_rate=0.1,
        burst_loss_prob=0.05,
        corruption_rate=0.05,
        duplicate_rate=0.05,
        reorder_rate=0.05,
        jitter_ms_max=15.0,
        clock_offset_ms=500,
        clock_drift_ppm=100.0,
    )
    link1 = SimulatedLink(cfg)
    link2 = SimulatedLink(cfg)
    for i in range(200):
        d1 = link1.transmit(b"packet-payload-" + bytes([i % 256]), device_ts_ms=i * 20)
        d2 = link2.transmit(b"packet-payload-" + bytes([i % 256]), device_ts_ms=i * 20)
        assert d1 == d2
    assert link1.stats == link2.stats


@pytest.mark.parametrize(
    "loss_rate,corruption_rate",
    [
        pytest.param(0.0, 0.0, id="clean"),
        pytest.param(0.15, 0.0, id="loss_15pct"),
        pytest.param(0.0, 0.10, id="corrupt_10pct"),
    ],
)
def test_link_rates_match_config_within_tolerance(loss_rate: float, corruption_rate: float) -> None:
    n = 2000
    link = SimulatedLink(LinkConfig(seed=99, loss_rate=loss_rate, corruption_rate=corruption_rate))
    for i in range(n):
        link.transmit(b"WM\x01\x00\x00\x00\x01" + bytes([i % 256]) * 16, device_ts_ms=i * 20)
    assert abs(link.stats.loss_fraction - loss_rate) < 0.03
    if loss_rate == 0.0:
        actual_corrupt = link.stats.corrupted_packets / n
        assert abs(actual_corrupt - corruption_rate) < 0.03


def test_clock_offset_and_drift() -> None:
    link = SimulatedLink(LinkConfig(seed=1, clock_offset_ms=1000, clock_drift_ppm=1000.0))
    deliveries = link.transmit(b"abc", device_ts_ms=10_000)
    assert len(deliveries) == 1
    # 10000 * 1.001 + 1000 = 11010.0
    assert deliveries[0].arrival_ms == pytest.approx(11010.0, abs=1e-6)
