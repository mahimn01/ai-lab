"""Per-block estimates. Pool neither GPUs nor different workloads."""

from __future__ import annotations

import argparse
import statistics as stats
from pathlib import Path

from audit import audit, compare, csv_text, p95, summarize
from design import require
from extra_audit import inflight, load_extras


def latencies(r):
    return [
        (row["ticks_ns"][0] - row.get("due_ns", row["submit_ns"])) / 1e6
        for row in r["rows"]
        if row["reason"] != "cancelled"
    ]


def pairs(runs):
    for (name, block, v), left in runs.items():
        if v != "main":
            continue
        right = runs[name, block, "revised"]
        require(left["seed"] == right["seed"], "seed mismatch")
        yield left, right


def details(groups):
    rows = []
    for runs in groups:
        for a, b in pairs(runs):
            name, block = a["case"], a["block"]
            u, v = summarize([a]), summarize([b])
            change = compare(a, b)
            first = next(k[2] for k in runs if k[:2] == (name, block))
            hits = [r["cached"] > 0 for r in b["rows"] if not r["cancel_after"]]
            with_hit = sum(r["right_cached"] > 0 for r in change["details"])
            left, right = latencies(a), latencies(b)
            rows.append(
                {
                    "workload": name,
                    "block": block,
                    "seed": a["seed"],
                    "first": first,
                    "latency_from": "scheduled" if a.get("rate") else "submission",
                    "completed_per_variant": len(hits),
                    "main_rps": u["requests_s"],
                    "revised_rps": v["requests_s"],
                    "ratio": round(a["wall_ns"] / b["wall_ns"], 5),
                    "main_peak_live": inflight(a),
                    "revised_peak_live": inflight(b),
                    "main_p50_ms": round(stats.median(left), 3),
                    "revised_p50_ms": round(stats.median(right), 3),
                    "main_p95_ms": round(p95(left), 3),
                    "revised_p95_ms": round(p95(right), 3),
                    "main_prefill_calls": sum(len(r["chunks"]) for r in a["rows"]),
                    "revised_prefill_calls": sum(len(r["chunks"]) for r in b["rows"]),
                    "completed_hits": sum(hits),
                    "completed_misses": len(hits) - sum(hits),
                    "different_with_hit": with_hit,
                    "different_without_hit": change["different"] - with_hit,
                    "reasons_different": change["different_reasons"],
                }
            )
    return csv_text(rows)


def products(root, with_rates):
    fixed = audit(root, ["primary", "controls"])
    groups = [fixed]
    if with_rates:
        groups.append(load_extras(root / "rates", "rates", fixed))
    return details(groups)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--rates", action="store_true")
    cli.add_argument("--write", action="store_true")
    a = cli.parse_args()
    data = products(a.root, a.rates)
    if a.write:
        (a.root / "blocks.csv").write_text(data)
    else:
        print(data, end="")


if __name__ == "__main__":
    main()
