"""Alert engine with hysteresis, debounce, cooldown, deduplication, acknowledgement, and latency."""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass
from enum import StrEnum


class Severity(StrEnum):
    INFO = "INFO"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


@dataclass
class Alert:
    alert_id: str
    device_id: int
    rule_name: str
    severity: Severity
    message: str
    event_time_ms: int
    raised_time_ms: int
    latency_ms: int
    acknowledged: bool = False
    ack_time_ms: int | None = None
    ack_by: str | None = None


@dataclass
class _RuleState:
    hits: int = 0
    clear_hits: int = 0
    active: bool = False
    last_raised_ms: int | None = None
    first_trigger_ms: int | None = None


@dataclass(frozen=True, slots=True)
class HysteresisRule:
    name: str
    severity: Severity
    enter_threshold: float
    exit_threshold: float
    debounce_count: int = 3
    clear_count: int = 3
    cooldown_ms: int = 10_000
    above: bool = True  # True: trigger when value >= enter_threshold


class AlertEngine:
    """Stateful, thread-safe alert engine."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._states: dict[tuple[int, str], _RuleState] = {}
        self._alerts: dict[str, Alert] = {}
        self._active_by_key: dict[tuple[int, str], str] = {}

    def evaluate_metric(
        self,
        device_id: int,
        rule: HysteresisRule,
        value: float,
        timestamp_ms: int,
        message: str,
    ) -> Alert | None:
        """Evaluate a scalar metric against a hysteresis/debounce/cooldown rule."""
        with self._lock:
            key = (device_id, rule.name)
            st = self._states.setdefault(key, _RuleState())
            triggered = (
                value >= rule.enter_threshold if rule.above else value <= rule.enter_threshold
            )
            cleared = value <= rule.exit_threshold if rule.above else value >= rule.exit_threshold

            if st.active:
                if cleared:
                    st.clear_hits += 1
                    if st.clear_hits >= rule.clear_count:
                        st.active = False
                        st.clear_hits = 0
                        st.hits = 0
                        st.first_trigger_ms = None
                        self._active_by_key.pop(key, None)
                else:
                    st.clear_hits = 0
                return None

            in_cooldown = (
                st.last_raised_ms is not None
                and (timestamp_ms - st.last_raised_ms) < rule.cooldown_ms
            )
            if in_cooldown:
                st.hits = 0
                st.first_trigger_ms = None
                return None

            if triggered:
                st.hits += 1
                st.clear_hits = 0
                if st.first_trigger_ms is None:
                    st.first_trigger_ms = timestamp_ms
            else:
                st.hits = 0
                st.first_trigger_ms = None

            if st.hits >= rule.debounce_count:
                existing_id = self._active_by_key.get(key)
                if (
                    existing_id
                    and existing_id in self._alerts
                    and not self._alerts[existing_id].acknowledged
                ):
                    return None

                event_ts = st.first_trigger_ms if st.first_trigger_ms is not None else timestamp_ms
                alert = Alert(
                    alert_id=str(uuid.uuid4()),
                    device_id=device_id,
                    rule_name=rule.name,
                    severity=rule.severity,
                    message=message,
                    event_time_ms=event_ts,
                    raised_time_ms=timestamp_ms,
                    latency_ms=max(0, timestamp_ms - event_ts),
                )
                st.active = True
                st.hits = 0
                st.first_trigger_ms = None
                st.last_raised_ms = timestamp_ms
                self._alerts[alert.alert_id] = alert
                self._active_by_key[key] = alert.alert_id
                return alert
            return None

    def raise_event_alert(
        self,
        device_id: int,
        rule_name: str,
        severity: Severity,
        message: str,
        event_time_ms: int,
        raised_time_ms: int,
        cooldown_ms: int = 5000,
    ) -> Alert | None:
        """Raise an immediate event-based alert (e.g. fall) with cooldown and deduplication."""
        with self._lock:
            key = (device_id, rule_name)
            st = self._states.setdefault(key, _RuleState())
            if st.last_raised_ms is not None and (raised_time_ms - st.last_raised_ms) < cooldown_ms:
                return None
            existing_id = self._active_by_key.get(key)
            if (
                existing_id
                and existing_id in self._alerts
                and not self._alerts[existing_id].acknowledged
            ):
                return None

            alert = Alert(
                alert_id=str(uuid.uuid4()),
                device_id=device_id,
                rule_name=rule_name,
                severity=severity,
                message=message,
                event_time_ms=event_time_ms,
                raised_time_ms=raised_time_ms,
                latency_ms=max(0, raised_time_ms - event_time_ms),
            )
            st.active = True
            st.last_raised_ms = raised_time_ms
            self._alerts[alert.alert_id] = alert
            self._active_by_key[key] = alert.alert_id
            return alert

    def acknowledge(
        self, alert_id: str, ack_time_ms: int, ack_by: str = "operator"
    ) -> Alert | None:
        with self._lock:
            alert = self._alerts.get(alert_id)
            if alert is None:
                return None
            if alert.acknowledged:
                return alert
            alert.acknowledged = True
            alert.ack_time_ms = ack_time_ms
            alert.ack_by = ack_by
            key = (alert.device_id, alert.rule_name)
            if self._active_by_key.get(key) == alert_id:
                self._active_by_key.pop(key, None)
                if key in self._states:
                    self._states[key].active = False
            return alert

    def list_alerts(self, device_id: int | None = None) -> list[Alert]:
        with self._lock:
            items = list(self._alerts.values())
            if device_id is not None:
                items = [a for a in items if a.device_id == device_id]
            return sorted(items, key=lambda a: a.raised_time_ms, reverse=True)


DEFAULT_HR_HIGH_RULE = HysteresisRule(
    name="HR_HIGH",
    severity=Severity.WARNING,
    enter_threshold=140.0,
    exit_threshold=125.0,
    debounce_count=3,
    clear_count=3,
    cooldown_ms=10_000,
    above=True,
)

DEFAULT_BATTERY_LOW_RULE = HysteresisRule(
    name="BATTERY_LOW",
    severity=Severity.INFO,
    enter_threshold=20.0,
    exit_threshold=25.0,
    debounce_count=2,
    clear_count=2,
    cooldown_ms=30_000,
    above=False,
)
