"""AURORA terminal interface: thin argparse CLI over the same service layer as the API."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from .api import service


def _kv_table(rows: list[tuple[str, Any]], title: str | None = None) -> str:
    lines = []
    if title:
        lines.append(title)
    width = max((len(k) for k, _ in rows), default=8)
    for k, v in rows:
        lines.append(f"{k:<{width}}  {v}")
    return "\n".join(lines)


def _print_json(obj: Any) -> None:
    print(json.dumps(obj, indent=2, sort_keys=True, default=str))


def _load_payload(path: str) -> dict[str, Any]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:
        raise service.DataValidationError(f"invalid payload file: {exc}") from exc
    if not isinstance(data, dict):
        raise service.DataValidationError("payload file must contain a JSON object")
    return data


def cmd_validate(args: argparse.Namespace) -> int:
    events = service.load_canonical_events(args.path)
    _print_json({"validation": service.data_validation_report(events)})
    return 0


def cmd_state(_: argparse.Namespace) -> int:
    _print_json(service.engine_state())
    return 0


def cmd_pilot(args: argparse.Namespace) -> int:
    out = service.run_pilot_workflow(args.path, args.strategy, args.queue_mode, args.cost_multiplier, args.seed)
    rows = [("schema_version", out["schema_version"]), ("instrument_id", out["instrument_id"]),
            ("events_used", out["events_used"]), ("data_kind", out["validation"]["synthetic_label"]),
            ("result_hash", out["replay"]["result_hash"])]
    rows += [(f"metric.{k}", v) for k, v in sorted(out["replay"]["metrics"].items())]
    print(_kv_table(rows, "AURORA PILOT RESULT"))
    if args.csv:
        print(out["export_csv"], end="")
    return 0


def cmd_experiment(args: argparse.Namespace) -> int:
    task = service.submit_file_replay_task(args.path, args.strategy, args.queue_mode, args.seed)
    _print_json({"task": task})
    return 0


def cmd_task(args: argparse.Namespace) -> int:
    task = service.get_task(args.task_id)
    if task is None:
        print(f"unknown task_id: {args.task_id}", file=sys.stderr)
        return 2
    if args.export == "csv":
        if task.get("status") != "COMPLETED":
            print("task not completed", file=sys.stderr)
            return 2
        result = task["result"]
        metrics = {k: float(result[k]) for k in ("net_pnl", "gross_pnl", "total_fees", "total_slippage", "total_impact", "total_financing", "max_drawdown_pct", "accounting_residual")}
        print(service.metrics_csv(metrics), end="")
    else:
        _print_json({"task": task})
    return 0


def cmd_value(args: argparse.Namespace) -> int:
    _print_json(service.assess_valuation(_load_payload(args.payload)))
    return 0


def cmd_decide(args: argparse.Namespace) -> int:
    _print_json(service.simulate_decision(_load_payload(args.payload)))
    return 0


def cmd_risk(args: argparse.Namespace) -> int:
    _print_json(service.evaluate_risk(_load_payload(args.payload)))
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    from .eval.benchmarks import run_all_benchmarks, run_benchmark
    if args.experiment_id == "all":
        report = {"experiments": [r.to_dict() for r in run_all_benchmarks(seed=args.seed, scale=args.scale)]}
        _print_json(report)
        return 0
    _print_json(run_benchmark(args.experiment_id, seed=args.seed, scale=args.scale).to_dict())
    return 0


def cmd_benchmarks_list(_: argparse.Namespace) -> int:
    from .eval.benchmarks import list_experiments
    for eid in list_experiments():
        print(eid)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="aurora", description="AURORA terminal interface")
    sub = p.add_subparsers(dest="command", required=True)

    v = sub.add_parser("validate", help="validate canonical event JSONL")
    v.add_argument("path")
    v.set_defaults(func=cmd_validate)

    s = sub.add_parser("state", help="show engine state")
    s.set_defaults(func=cmd_state)

    pi = sub.add_parser("pilot", help="run buyer workflow: data file -> replay -> export")
    pi.add_argument("path")
    pi.add_argument("--strategy", default="momentum", choices=["zero", "momentum"])
    pi.add_argument("--queue-mode", default="optimistic", choices=["optimistic", "pessimistic"])
    pi.add_argument("--cost-multiplier", type=float, default=1.0)
    pi.add_argument("--seed", type=int, default=0)
    pi.add_argument("--csv", action="store_true")
    pi.set_defaults(func=cmd_pilot)

    ex = sub.add_parser("experiment", help="submit replay experiment task")
    ex.add_argument("path")
    ex.add_argument("--strategy", default="zero", choices=["zero", "momentum"])
    ex.add_argument("--queue-mode", default="optimistic", choices=["optimistic", "pessimistic"])
    ex.add_argument("--seed", type=int, default=0)
    ex.set_defaults(func=cmd_experiment)

    t = sub.add_parser("task", help="inspect or export a task")
    t.add_argument("task_id")
    t.add_argument("--export", choices=["json", "csv"], default="json")
    t.set_defaults(func=cmd_task)

    for name, func, help_text in [
        ("value", cmd_value, "run typed valuation assessment from JSON payload"),
        ("decide", cmd_decide, "run simulation decision from JSON payload"),
        ("risk", cmd_risk, "run risk evaluation from JSON payload"),
    ]:
        sp = sub.add_parser(name, help=help_text)
        sp.add_argument("--payload", required=True, help="path to JSON payload file")
        sp.set_defaults(func=func)

    bm = sub.add_parser("benchmark", help="run a Phase II validation benchmark")
    bm.add_argument("experiment_id", help="experiment id or 'all'")
    bm.add_argument("--seed", type=int, default=0)
    bm.add_argument("--scale", choices=["test", "full"], default="test")
    bm.set_defaults(func=cmd_benchmark)

    bl = sub.add_parser("benchmarks", help="list available benchmark experiments")
    bl.set_defaults(func=cmd_benchmarks_list)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except service.DataValidationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
