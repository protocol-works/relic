#!/usr/bin/env python3
"""Compare two `bench_engine --json` reports and print a Markdown diff table.

Usage:
    python3 scripts/bench-diff.py <before.json> <after.json> [--threshold 3.0]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any


def load_report(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict) or not isinstance(data.get("benchmarks"), list):
        raise ValueError(f"{path}: expected JSON object with a 'benchmarks' array")
    return data


def pct_delta(before: float, after: float) -> float | None:
    if before <= 0.0 or not math.isfinite(before) or not math.isfinite(after):
        return None
    return ((after - before) / before) * 100.0


def fmt_delta(delta: float | None) -> str:
    if delta is None:
        return "n/a"
    sign = "+" if delta > 0.0 else ""
    return f"{sign}{delta:.2f}%"


def status_tag(delta: float | None, threshold: float) -> str:
    if delta is None:
        return "-"
    if delta > threshold:
        return "REGRESSION"
    if delta < -threshold:
        return "FASTER"
    return "ok"


def fmt_num(val: float | None) -> str:
    if val is None or not math.isfinite(val):
        return "n/a"
    return f"{val:.3f}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare two bench_engine --json reports and flag regressions."
    )
    parser.add_argument("before", type=Path, help="Baseline JSON report")
    parser.add_argument("after", type=Path, help="Candidate JSON report")
    parser.add_argument(
        "--threshold",
        type=float,
        default=3.0,
        help="Regression threshold in percent (default: 3.0)",
    )
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit with code 1 if any benchmark or pass regresses past --threshold",
    )
    args = parser.parse_args(argv)

    before_rep = load_report(args.before)
    after_rep = load_report(args.after)

    before_rows = {row["name"]: row for row in before_rep["benchmarks"] if "name" in row}
    after_rows = {row["name"]: row for row in after_rep["benchmarks"] if "name" in row}
    matched_names = [
        row["name"] for row in after_rep["benchmarks"] if row.get("name") in before_rows
    ]

    before_commit = before_rep.get("commit", "unknown")
    after_commit = after_rep.get("commit", "unknown")
    adapter = (after_rep.get("adapter") or {}).get("name", "unknown")

    print(f"## Benchmark Diff (`{before_commit}` -> `{after_commit}`)")
    print(f"- Adapter: `{adapter}` | Regression threshold: `+{args.threshold:.1f}%`")
    print()

    if not matched_names:
        print("_No matching benchmark rows between the two reports._")
        return 0

    print("| Benchmark | Unit | Before med | After med | Delta | Before p90 | After p90 | Status |")
    print("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |")

    speedups: list[float] = []
    regressions: list[tuple[str, float]] = []

    for name in matched_names:
        b = before_rows[name]
        a = after_rows[name]
        b_med = float(b["median"])
        a_med = float(a["median"])
        b_p90 = float(b.get("p90", b_med))
        a_p90 = float(a.get("p90", a_med))
        unit = str(a.get("unit", b.get("unit", "")))
        delta = pct_delta(b_med, a_med)
        tag = status_tag(delta, args.threshold)
        if b_med > 0.0 and a_med > 0.0:
            speedups.append(b_med / a_med)
        if delta is not None and delta > args.threshold:
            regressions.append((name, delta))
        print(
            f"| {name} | {unit} | {fmt_num(b_med)} | {fmt_num(a_med)} | "
            f"{fmt_delta(delta)} | {fmt_num(b_p90)} | {fmt_num(a_p90)} | {tag} |"
        )

    print()
    if speedups:
        geomean = math.exp(sum(math.log(s) for s in speedups) / len(speedups))
        geomean_pct = (1.0 - (1.0 / geomean)) * 100.0
        print(
            f"**Geometric-mean speedup:** `{geomean:.4f}x` "
            f"({geomean_pct:+.2f}% frame time across {len(speedups)} benchmarks)"
        )
    else:
        print("**Geometric-mean speedup:** `n/a`")

    # Per-pass GPU timing deltas (for rows that recorded GPU timestamp passes).
    pass_rows: list[tuple[str, str, float, float, float | None, str]] = []
    pass_regressions: list[tuple[str, float]] = []
    for name in matched_names:
        b_passes = before_rows[name].get("passes_ms") or {}
        a_passes = after_rows[name].get("passes_ms") or {}
        if not b_passes or not a_passes:
            continue
        for pass_name, a_val in a_passes.items():
            if pass_name not in b_passes:
                continue
            b_ms = float(b_passes[pass_name])
            a_ms = float(a_val)
            delta = pct_delta(b_ms, a_ms)
            tag = status_tag(delta, args.threshold)
            pass_rows.append((name, pass_name, b_ms, a_ms, delta, tag))
            if delta is not None and delta > args.threshold and (a_ms - b_ms) >= 0.01:
                pass_regressions.append((f"{name} :: {pass_name}", delta))

    if pass_rows:
        print()
        print("### Per-Pass GPU Timings (ms)")
        print()
        print("| Benchmark | Pass | Before | After | Delta | Status |")
        print("| :--- | :--- | ---: | ---: | ---: | :--- |")
        for bench_name, pass_name, b_ms, a_ms, delta, tag in pass_rows:
            print(
                f"| {bench_name} | `{pass_name}` | {fmt_num(b_ms)} | "
                f"{fmt_num(a_ms)} | {fmt_delta(delta)} | {tag} |"
            )

    print()
    if regressions or pass_regressions:
        print(f"### Regressions (> +{args.threshold:.1f}%)")
        for label, delta in regressions + pass_regressions:
            print(f"- **{label}**: `{fmt_delta(delta)}`")
        if args.fail_on_regression:
            return 1
    else:
        print(f"No regressions exceeding `+{args.threshold:.1f}%`.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
