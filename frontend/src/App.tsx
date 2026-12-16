import { useEffect, useRef, useState } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

export type ConnectionState = "connecting" | "connected" | "disconnected" | "stale";

export interface TelemetryPoint {
  device_id: number;
  seq: number;
  timestamp_ms: number;
  accel_x: number;
  accel_y: number;
  accel_z: number;
  heart_rate: number;
  skin_temp: number;
  battery: number;
  activity: string;
}

export interface AlertItem {
  alert_id: string;
  device_id: number;
  rule_name: string;
  severity: string;
  message: string;
  raised_time_ms: number;
  latency_ms: number;
  acknowledged: boolean;
}

export interface LinkStats {
  packets_received: number;
  decode_errors: number;
  seq_gaps: number;
  missed_packets: number;
  duplicates: number;
  reordered: number;
}

const API_BASE = "http://127.0.0.1:8000";
const WS_URL = "ws://127.0.0.1:8000/ws/telemetry";

export function computeBackoffMs(attempt: number): number {
  return Math.min(16000, 1000 * 2 ** Math.min(attempt, 4));
}

export default function App() {
  const [connState, setConnState] = useState<ConnectionState>("connecting");
  const [telemetry, setTelemetry] = useState<TelemetryPoint[]>([]);
  const [alerts, setAlerts] = useState<AlertItem[]>([]);
  const [linkStats, setLinkStats] = useState<LinkStats | null>(null);
  const [deviceId, setDeviceId] = useState<number>(1001);
  const lastMsgRef = useRef<number>(Date.now());
  const attemptRef = useRef<number>(0);

  useEffect(() => {
    let ws: WebSocket | null = null;
    let timer: ReturnType<typeof setTimeout> | null = null;
    let closed = false;

    const connect = () => {
      if (closed) return;
      setConnState("connecting");
      try {
        ws = new WebSocket(WS_URL);
        ws.onopen = () => {
          attemptRef.current = 0;
          lastMsgRef.current = Date.now();
          setConnState("connected");
        };
        ws.onmessage = (ev) => {
          lastMsgRef.current = Date.now();
          setConnState("connected");
          try {
            const msg = JSON.parse(ev.data);
            if (msg.type === "telemetry" && msg.telemetry) {
              const pt = msg.telemetry as TelemetryPoint;
              setDeviceId(pt.device_id);
              setTelemetry((prev) => [...prev.slice(-119), pt]);
              if (Array.isArray(msg.alerts) && msg.alerts.length > 0) {
                setAlerts((prev) => [...msg.alerts, ...prev].slice(0, 50));
              }
            }
          } catch {
            // ignore malformed WS frame
          }
        };
        ws.onclose = () => {
          if (closed) return;
          setConnState("disconnected");
          const wait = computeBackoffMs(attemptRef.current++);
          timer = setTimeout(connect, wait);
        };
        ws.onerror = () => {
          ws?.close();
        };
      } catch {
        setConnState("disconnected");
      }
    };

    connect();

    const staleCheck = setInterval(() => {
      if (Date.now() - lastMsgRef.current > 8000) {
        setConnState((c) => (c === "connected" ? "stale" : c));
      }
    }, 2000);

    return () => {
      closed = true;
      if (timer) clearTimeout(timer);
      clearInterval(staleCheck);
      ws?.close();
    };
  }, []);

  useEffect(() => {
    const poll = async () => {
      try {
        const res = await fetch(`${API_BASE}/api/devices/${deviceId}/link-stats`);
        if (res.ok) {
          const data = await res.json();
          setLinkStats(data.link_stats);
        }
      } catch {
        // backend may be offline in unit tests
      }
    };
    const id = setInterval(poll, 3000);
    return () => clearInterval(id);
  }, [deviceId]);

  const handleAck = async (alertId: string) => {
    try {
      const res = await fetch(`${API_BASE}/api/alerts/${alertId}/ack`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ack_by: "dashboard" }),
      });
      if (res.ok) {
        setAlerts((prev) =>
          prev.map((a) => (a.alert_id === alertId ? { ...a, acknowledged: true } : a))
        );
      }
    } catch {
      // ignore network error
    }
  };

  const latest = telemetry[telemetry.length - 1];
  const totalExpected = linkStats
    ? linkStats.packets_received + linkStats.missed_packets
    : 0;
  const lossPct =
    totalExpected > 0 && linkStats
      ? ((linkStats.missed_packets / totalExpected) * 100).toFixed(1)
      : "0.0";

  return (
    <div className="min-h-screen bg-slate-950 p-6 text-slate-100">
      <header className="mb-6 flex flex-wrap items-center justify-between gap-4 border-b border-slate-800 pb-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">
            Smart Wearable Sensor Monitor
          </h1>
          <p className="text-sm text-slate-400">
            Simulated BLE-like telemetry, DSP activity/fall detection & alerts
          </p>
        </div>
        <div className="flex items-center gap-3">
          <span
            data-testid="simulated-badge"
            className="rounded-full border border-amber-500/40 bg-amber-500/15 px-3 py-1 text-xs font-semibold text-amber-300"
          >
            SIMULATED DATA · NOT A MEDICAL DEVICE
          </span>
          <span
            data-testid="conn-badge"
            className="rounded-full border border-slate-700 bg-slate-800 px-3 py-1 text-xs font-medium uppercase"
          >
            {connState}
          </span>
        </div>
      </header>

      <section className="mb-6 grid grid-cols-1 gap-4 sm:grid-cols-4">
        <div className="rounded-xl border border-slate-800 bg-slate-900 p-4">
          <div className="text-xs text-slate-400">Activity</div>
          <div className="mt-1 text-xl font-semibold capitalize">
            {latest?.activity ?? "waiting"}
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900 p-4">
          <div className="text-xs text-slate-400">Heart Rate (Simulated)</div>
          <div className="mt-1 text-xl font-semibold">
            {latest ? `${latest.heart_rate.toFixed(1)} bpm` : "--"}
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900 p-4">
          <div className="text-xs text-slate-400">Battery</div>
          <div className="mt-1 text-xl font-semibold">
            {latest ? `${latest.battery}%` : "--"}
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900 p-4">
          <div className="text-xs text-slate-400">Link Packet Loss</div>
          <div className="mt-1 text-xl font-semibold">{lossPct}%</div>
        </div>
      </section>

      <section className="mb-6 grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-900 p-4">
          <h2 className="mb-3 text-sm font-semibold text-slate-300">
            Accelerometer XYZ (m/s²) — Simulated
          </h2>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={telemetry}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="seq" stroke="#64748b" />
                <YAxis stroke="#64748b" />
                <Tooltip />
                <Line type="monotone" dataKey="accel_x" stroke="#38bdf8" dot={false} isAnimationActive={false} />
                <Line type="monotone" dataKey="accel_y" stroke="#34d399" dot={false} isAnimationActive={false} />
                <Line type="monotone" dataKey="accel_z" stroke="#f472b6" dot={false} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900 p-4">
          <h2 className="mb-3 text-sm font-semibold text-slate-300">
            Heart Rate & Skin Temp — Simulated
          </h2>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={telemetry}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="seq" stroke="#64748b" />
                <YAxis stroke="#64748b" />
                <Tooltip />
                <Line type="monotone" dataKey="heart_rate" stroke="#fb7185" dot={false} isAnimationActive={false} />
                <Line type="monotone" dataKey="skin_temp" stroke="#fbbf24" dot={false} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>

      <section className="rounded-xl border border-slate-800 bg-slate-900 p-4">
        <h2 className="mb-3 text-sm font-semibold text-slate-300">Alerts</h2>
        {alerts.length === 0 ? (
          <p className="text-sm text-slate-500">No simulated alerts raised.</p>
        ) : (
          <ul className="space-y-2">
            {alerts.map((a) => (
              <li
                key={a.alert_id}
                className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-950 px-3 py-2 text-sm"
              >
                <div>
                  <span className="mr-2 font-semibold text-rose-400">[{a.severity}]</span>
                  <span>{a.message}</span>
                  <span className="ml-2 text-xs text-slate-500">
                    (latency {a.latency_ms} ms)
                  </span>
                </div>
                <button
                  type="button"
                  disabled={a.acknowledged}
                  onClick={() => handleAck(a.alert_id)}
                  className="rounded bg-sky-600 px-3 py-1 text-xs font-medium text-white disabled:bg-slate-700"
                >
                  {a.acknowledged ? "Acknowledged" : "Acknowledge"}
                </button>
              </li>
            ))}
          </ul>
        )}
      </section>
    </div>
  );
}
