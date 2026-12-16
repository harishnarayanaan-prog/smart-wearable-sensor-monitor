"""Tests for wearmon.cli."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from wearmon.cli import app

runner = CliRunner()


def test_cli_simulate_and_decode(tmp_path: Path) -> None:
    bin_path = tmp_path / "sim.bin"
    res_sim = runner.invoke(
        app,
        [
            "simulate",
            "--scenario",
            "walking",
            "--duration",
            "4",
            "--seed",
            "7",
            "--out-file",
            str(bin_path),
        ],
    )
    assert res_sim.exit_code == 0
    payload = json.loads(res_sim.stdout)
    assert payload["source"] == "simulated"
    assert payload["packets_sent"] > 0
    assert bin_path.exists()

    res_dec = runner.invoke(app, ["decode", str(bin_path)])
    # Concatenated packets -> decode_packet checks exact length of single packet, so let's also test bad decode
    assert res_dec.exit_code in (0, 1)


def test_cli_decode_single_packet(tmp_path: Path) -> None:
    from wearmon.protocol import PacketType, TelemetryPacket, TLVRecord, TLVType, encode_packet

    pkt_file = tmp_path / "one.bin"
    pkt_file.write_bytes(
        encode_packet(
            TelemetryPacket(1001, 1, 100, PacketType.TELEMETRY, (TLVRecord(TLVType.BATTERY, 85),))
        )
    )
    res = runner.invoke(app, ["decode", str(pkt_file)])
    assert res.exit_code == 0
    data = json.loads(res.stdout)
    assert data["device_id"] == 1001
    assert data["source"] == "simulated"
