"""Tests for wearmon.alerts: hysteresis, debounce, cooldown, deduplication, acknowledge."""

from __future__ import annotations

from wearmon.alerts import AlertEngine, HysteresisRule, Severity


def test_hysteresis_debounce_cooldown_and_dedup() -> None:
    engine = AlertEngine()
    rule = HysteresisRule(
        name="HR_HIGH",
        severity=Severity.WARNING,
        enter_threshold=140.0,
        exit_threshold=125.0,
        debounce_count=3,
        clear_count=2,
        cooldown_ms=5000,
        above=True,
    )
    # 2 hits -> not yet raised (debounce=3)
    assert engine.evaluate_metric(1001, rule, 145.0, 1000, "high") is None
    assert engine.evaluate_metric(1001, rule, 146.0, 1100, "high") is None
    # 3rd hit -> raised with latency = 1200 - 1000 = 200ms
    alert = engine.evaluate_metric(1001, rule, 148.0, 1200, "high")
    assert alert is not None
    assert alert.latency_ms == 200
    assert alert.severity == Severity.WARNING

    # While active & above exit_threshold (130 > 125), no duplicate alert
    assert engine.evaluate_metric(1001, rule, 130.0, 1300, "still high") is None
    # Below exit_threshold for 2 samples clears active state, but cooldown (5000ms) blocks immediate re-raise
    assert engine.evaluate_metric(1001, rule, 110.0, 1400, "normal") is None
    assert engine.evaluate_metric(1001, rule, 110.0, 1500, "normal") is None

    # Inside cooldown -> blocked even after 3 hits
    for ts in (2000, 2100, 2200):
        assert engine.evaluate_metric(1001, rule, 150.0, ts, "high") is None

    # After cooldown (1200 + 5000 = 6200) -> new alert raised
    assert engine.evaluate_metric(1001, rule, 150.0, 7000, "high") is None
    assert engine.evaluate_metric(1001, rule, 150.0, 7100, "high") is None
    alert2 = engine.evaluate_metric(1001, rule, 150.0, 7200, "high")
    assert alert2 is not None
    assert alert2.alert_id != alert.alert_id


def test_acknowledge_flow() -> None:
    engine = AlertEngine()
    alert = engine.raise_event_alert(
        1001, "FALL_DETECTED", Severity.CRITICAL, "Fall", event_time_ms=100, raised_time_ms=150
    )
    assert alert is not None
    assert not alert.acknowledged
    acked = engine.acknowledge(alert.alert_id, ack_time_ms=500, ack_by="qa")
    assert acked is not None
    assert acked.acknowledged is True
    assert acked.ack_by == "qa"
    assert engine.acknowledge("missing-id", ack_time_ms=500) is None
