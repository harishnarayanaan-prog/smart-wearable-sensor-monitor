# Verification Matrix (`wearmon`)

| Component | Verification Method | Evidence | Status |
| --- | --- | --- | --- |
| Binary Protocol (`wearmon.protocol`) | Unit + Hypothesis property tests | `tests/test_protocol.py` (26 tests) | Unit-test verified |
| Link Simulator (`wearmon.link`) | Seeded determinism & rate tolerance tests | `tests/test_link.py` (5 tests) | Unit-test verified |
| Sensor Simulator (`wearmon.sim`) | Determinism & ground-truth consistency | `tests/test_sim.py` (9 tests) | Simulation verified |
| Signal Processing (`wearmon.dsp`) | Analytic sine/filter, steps, falls, ML | `tests/test_dsp.py` (10 tests) | Unit-test verified |
| Alert Engine (`wearmon.alerts`) | Hysteresis, debounce, cooldown, ack | `tests/test_alerts.py` (2 tests) | Unit-test verified |
| FastAPI + SQLite + WS (`wearmon.api`) | TestClient, 413/422/404/409, concurrency | `tests/test_api.py` (4 tests) | Integration-test verified |
| CLI (`wearmon.cli`) | Typer CliRunner simulate/decode | `tests/test_cli.py` (2 tests) | Unit-test verified |
| Pre-registered Evaluation (`wearmon.eval`) | Locked TEST run + interval unit tests | `tests/test_eval.py`, `docs/results.md` | Simulation verified |
| React Dashboard (`frontend/`) | Vitest + `npm run build` | `frontend/src/*.test.tsx` | Build verified |
| C Encoder Cross-Test / BLE Bridge / Docker | — | — | Not verified |
