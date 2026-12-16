"""Typer CLI for wearmon: simulate, decode, evaluate, serve."""

from __future__ import annotations

import json
import time
from pathlib import Path

import httpx
import typer
import uvicorn

from wearmon import DISCLAIMER
from wearmon.eval import run_evaluation
from wearmon.link import LinkConfig, SimulatedLink
from wearmon.protocol import ProtocolError, decode_packet, encode_packet
from wearmon.sim import run_to_packets, simulate_scenario

app = typer.Typer(
    name="wearmon",
    help=f"Smart Wearable Sensor Monitor CLI. {DISCLAIMER}",
    no_args_is_help=True,
)


@app.command()
def simulate(
    scenario: str = typer.Option(
        "walking", help="Scenario name (walking, running, sitting, sleeping, fall_event, mixed_day)"
    ),
    duration: float = typer.Option(10.0, help="Duration in seconds"),
    seed: int = typer.Option(42, help="Deterministic RNG seed"),
    device_id: int = typer.Option(1001, help="Synthetic device ID"),
    loss_rate: float = typer.Option(0.02, help="Simulated packet loss rate"),
    out_file: Path | None = typer.Option(None, help="Optional binary file to write raw packets"),
    api_url: str | None = typer.Option(None, help="Optional API base URL to stream packets to"),
    realtime: bool = typer.Option(False, help="Sleep between packets when streaming to API"),
) -> None:
    """Run a deterministic simulated wearable scenario."""
    run = simulate_scenario(scenario=scenario, duration_s=duration, seed=seed, device_id=device_id)
    packets = run_to_packets(run, stride=5)  # 10 Hz packet rate for demo/streaming
    link = SimulatedLink(LinkConfig(seed=seed, loss_rate=loss_rate))

    sent = 0
    delivered = 0
    if out_file is not None:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_bytes(b"".join(encode_packet(p) for p in packets))

    client = httpx.Client(base_url=api_url, timeout=5.0) if api_url else None
    try:
        for pkt in packets:
            raw = encode_packet(pkt)
            sent += 1
            for d in link.transmit(raw, pkt.timestamp_ms):
                delivered += 1
                if client is not None:
                    client.post("/api/ingest", content=d.payload)
                    if realtime:
                        time.sleep(0.08)
    finally:
        if client is not None:
            client.close()

    typer.echo(
        json.dumps(
            {
                "source": "simulated",
                "scenario": scenario,
                "seed": seed,
                "packets_sent": sent,
                "packets_delivered": delivered,
                "true_steps": run.true_steps,
                "fall_times_s": run.fall_times_s,
            },
            indent=2,
        )
    )


@app.command()
def decode(
    file: Path = typer.Argument(
        ..., exists=True, readable=True, help="Binary packet file to decode"
    ),
) -> None:
    """Decode concatenated binary packets from a file."""
    data = file.read_bytes()
    res = decode_packet(data)
    if isinstance(res, ProtocolError):
        typer.echo(json.dumps({"source": "simulated", "error": res.code, "message": res.message}))
        raise typer.Exit(code=1)
    typer.echo(
        json.dumps(
            {
                "source": "simulated",
                "device_id": res.device_id,
                "seq": res.seq,
                "timestamp_ms": res.timestamp_ms,
                "records": len(res.records),
            },
            indent=2,
        )
    )


@app.command()
def evaluate(
    split: str = typer.Option("test", help="Evaluation split: 'dev' or 'test'"),
    out_json: Path | None = typer.Option(None, help="Optional path to save JSON evaluation report"),
) -> None:
    """Run the pre-registered evaluation pipeline and print metrics."""
    report = run_evaluation(eval_split=split)
    text = json.dumps(report, indent=2)
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(text, encoding="utf-8")
    typer.echo(text)


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Bind host"),
    port: int = typer.Option(8000, help="Bind port"),
) -> None:
    """Start the FastAPI backend server."""
    uvicorn.run("wearmon.api:app", host=host, port=port, reload=False)
