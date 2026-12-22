from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "python"))

from aurora.cli import main  # noqa: E402
from aurora.data import CanonicalEvent, DataKind, EventType, Side  # noqa: E402


def _events_file(tmp_path: Path) -> Path:
    events = [
        CanonicalEvent(
            seq_id=i, instrument_id="BTCUSDT-SYNTH", ts_event_ns=i * 10**9, ts_recv_ns=i * 10**9,
            event_type=EventType.TRADE, side=Side.BID, price_tick=5_000_000 + i * 10,
            size_lot=100, order_id=0, flags=0, data_kind=DataKind.SYNTHETIC,
            source_id="cli_test", license="CC0",
        )
        for i in range(1, 30)
    ]
    path = tmp_path / "events.jsonl"
    path.write_text("\n".join(json.dumps(e.to_dict(), sort_keys=True) for e in events) + "\n", encoding="utf-8")
    return path


def test_cli_validate_state_pilot_and_export(tmp_path: Path, capsys) -> None:
    path = _events_file(tmp_path)
    assert main(["validate", str(path)]) == 0
    assert "n_events" in capsys.readouterr().out
    assert main(["state"]) == 0
    assert '"phase"' in capsys.readouterr().out
    assert main(["pilot", str(path), "--strategy", "zero", "--csv"]) == 0
    out = capsys.readouterr().out
    assert "AURORA PILOT RESULT" in out and "net_pnl" in out
    assert main(["experiment", str(path), "--strategy", "zero"]) == 0
    task_out = json.loads(capsys.readouterr().out)["task"]
    assert main(["task", task_out["task_id"], "--export", "csv"]) == 0
    assert "net_pnl" in capsys.readouterr().out


def test_cli_domain_payloads_and_bad_input(tmp_path: Path, capsys) -> None:
    payload = {
        "q_measure": "Q", "q_value": 100.0, "q_std": 0.5,
        "p_measure": "P", "p_value": 101.0, "p_std": 0.5,
        "bid": 99.0, "ask": 101.0, "unit": "USD", "cost_bps": 5.0, "model_error": 0.2,
    }
    p = tmp_path / "payload.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    assert main(["value", "--payload", str(p)]) == 0
    assert '"Q"' in capsys.readouterr().out
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"not":"canonical"}\n', encoding="utf-8")
    assert main(["validate", str(bad)]) == 2
    assert "error:" in capsys.readouterr().err
