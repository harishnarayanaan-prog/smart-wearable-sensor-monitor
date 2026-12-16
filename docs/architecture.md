# Architecture (`wearmon`)

> All data is **simulated; synthetic data; not validated on real wearers**.

```mermaid
flowchart LR
    SIM["wearmon.sim\n(Synthetic Sensors)"] --> PROTO["wearmon.protocol\n(TLV + CRC32 + MTU Frag)"]
    PROTO --> LINK["wearmon.link\n(Loss, Bit Flips, Jitter, Drift)"]
    LINK --> API["wearmon.api\n(FastAPI /api/ingest)"]
    API --> DSP["wearmon.dsp\n(Resample, Filter, Steps, Fall, ML)"]
    DSP --> ALERTS["wearmon.alerts\n(Hysteresis, Debounce, Cooldown)"]
    API --> DB[("SQLite\nwearmon.storage")]
    ALERTS --> DB
    API --> WS["WS /ws/telemetry"]
    WS --> UI["React + Vite Dashboard\n(SIMULATED DATA)"]
```
