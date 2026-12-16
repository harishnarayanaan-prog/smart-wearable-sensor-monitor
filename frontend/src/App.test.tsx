import { describe, expect, it } from "vitest";
import { render, screen } from "@testing-library/react";
import "@testing-library/jest-dom/vitest";
import App, { computeBackoffMs } from "./App";

globalThis.ResizeObserver = class ResizeObserver {
  observe() {}
  unobserve() {}
  disconnect() {}
};

describe("WearMon Dashboard", () => {
  it("renders persistent SIMULATED DATA badge and connection status", () => {
    render(<App />);
    expect(screen.getByTestId("simulated-badge")).toHaveTextContent(
      "SIMULATED DATA · NOT A MEDICAL DEVICE"
    );
    expect(screen.getByTestId("conn-badge")).toBeInTheDocument();
  });

  it("computes bounded exponential reconnect backoff", () => {
    expect(computeBackoffMs(0)).toBe(1000);
    expect(computeBackoffMs(1)).toBe(2000);
    expect(computeBackoffMs(4)).toBe(16000);
    expect(computeBackoffMs(10)).toBe(16000);
  });
});
