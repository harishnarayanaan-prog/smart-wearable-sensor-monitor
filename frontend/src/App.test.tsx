import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, fireEvent, render, screen } from "@testing-library/react";
import "@testing-library/jest-dom/vitest";
import App, { computeBackoffMs } from "./App";

globalThis.ResizeObserver = class ResizeObserver {
  observe() {}
  unobserve() {}
  disconnect() {}
};

class MockWebSocket {
  static instances: MockWebSocket[] = [];
  onopen: (() => void) | null = null;
  onmessage: ((ev: { data: string }) => void) | null = null;
  onclose: (() => void) | null = null;
  onerror: (() => void) | null = null;
  url: string;
  closed = false;

  constructor(url: string) {
    this.url = url;
    MockWebSocket.instances.push(this);
  }
  close() {
    this.closed = true;
  }
}

describe("WearMon Dashboard", () => {
  beforeEach(() => {
    MockWebSocket.instances = [];
    vi.stubGlobal("WebSocket", MockWebSocket);
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        json: async () => ({
          link_stats: {
            packets_received: 90,
            decode_errors: 0,
            seq_gaps: 1,
            missed_packets: 10,
            duplicates: 0,
            reordered: 0,
          },
        }),
      })
    );
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it("renders persistent SIMULATED DATA & not-a-medical-device badge", () => {
    render(<App />);
    expect(screen.getByTestId("simulated-badge")).toHaveTextContent(
      "SIMULATED DATA · NOT A MEDICAL DEVICE"
    );
  });

  it("starts in connecting state", () => {
    render(<App />);
    expect(screen.getByTestId("conn-badge")).toHaveTextContent("connecting");
  });

  it("transitions to connected on ws open and updates device status panel", async () => {
    render(<App />);
    const ws = MockWebSocket.instances[0];
    act(() => {
      ws.onopen?.();
      ws.onmessage?.({
        data: JSON.stringify({
          type: "telemetry",
          telemetry: {
            device_id: 1001,
            seq: 5,
            timestamp_ms: 500,
            accel_x: 0.1,
            accel_y: 0.2,
            accel_z: 9.8,
            heart_rate: 76.5,
            skin_temp: 36.4,
            battery: 88,
            activity: "walking",
          },
          alerts: [],
        }),
      });
    });
    expect(screen.getByTestId("conn-badge")).toHaveTextContent("connected");
    expect(screen.getByText("walking")).toBeInTheDocument();
    expect(screen.getByText("76.5 bpm")).toBeInTheDocument();
    expect(screen.getByText("88%")).toBeInTheDocument();
  });

  it("transitions to disconnected on ws close and schedules reconnect backoff", () => {
    vi.useFakeTimers();
    render(<App />);
    const ws1 = MockWebSocket.instances[0];
    act(() => {
      ws1.onclose?.();
    });
    expect(screen.getByTestId("conn-badge")).toHaveTextContent("disconnected");
    act(() => {
      vi.advanceTimersByTime(1000);
    });
    expect(MockWebSocket.instances.length).toBe(2);
  });

  it("transitions to stale after 8s without messages", () => {
    vi.useFakeTimers();
    render(<App />);
    const ws = MockWebSocket.instances[0];
    act(() => {
      ws.onopen?.();
    });
    expect(screen.getByTestId("conn-badge")).toHaveTextContent("connected");
    act(() => {
      vi.advanceTimersByTime(10000);
    });
    expect(screen.getByTestId("conn-badge")).toHaveTextContent("stale");
  });

  it("renders alert list and acknowledges an alert", async () => {
    render(<App />);
    const ws = MockWebSocket.instances[0];
    act(() => {
      ws.onopen?.();
      ws.onmessage?.({
        data: JSON.stringify({
          type: "telemetry",
          telemetry: {
            device_id: 1001,
            seq: 1,
            timestamp_ms: 100,
            accel_x: 0,
            accel_y: 0,
            accel_z: 9.8,
            heart_rate: 155,
            skin_temp: 36.5,
            battery: 90,
            activity: "running",
          },
          alerts: [
            {
              alert_id: "a-1",
              device_id: 1001,
              rule_name: "HR_HIGH",
              severity: "WARNING",
              message: "Simulated high heart rate: 155.0 bpm",
              raised_time_ms: 100,
              latency_ms: 40,
              acknowledged: false,
            },
          ],
        }),
      });
    });
    expect(screen.getByText(/Simulated high heart rate/)).toBeInTheDocument();
    const btn = screen.getByRole("button", { name: "Acknowledge" });
    await act(async () => {
      fireEvent.click(btn);
    });
    expect(screen.getByRole("button", { name: "Acknowledged" })).toBeDisabled();
  });

  it("ignores malformed WebSocket messages without crashing", () => {
    render(<App />);
    const ws = MockWebSocket.instances[0];
    act(() => {
      ws.onopen?.();
      ws.onmessage?.({ data: "{not-valid-json" });
    });
    expect(screen.getByTestId("conn-badge")).toHaveTextContent("connected");
  });

  it("computes bounded exponential reconnect backoff", () => {
    expect(computeBackoffMs(0)).toBe(1000);
    expect(computeBackoffMs(1)).toBe(2000);
    expect(computeBackoffMs(4)).toBe(16000);
    expect(computeBackoffMs(10)).toBe(16000);
  });
});
