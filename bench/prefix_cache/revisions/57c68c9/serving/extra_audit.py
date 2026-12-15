"""Verify the separately designed arrival and capacity experiments."""

from __future__ import annotations

import argparse
import statistics as st
from collections import defaultdict
from pathlib import Path

from audit import audit, check_run, compare, csv_text, p95, prompt, summarize
from controls import files, load
from design import HERE, require, sha
from extension import configuration, due, jobs


def load_extras(folder, plan, primary):
    files(folder, [f"{n}-{b}-{v}.json" for n, b, v in jobs(plan)])
    runs = {}
    fixed = {}
    for name, block, variant in jobs(plan):
        r = load(folder / f"{name}-{block}-{variant}.json")
        cfg, seed, rate = configuration(name, block)
        require(
            r["source"] == sha(HERE / "extension.py") and r["rate"] == rate,
            "wrong extension",
        )
        check_run(r, name, block, variant, cfg=cfg, seed=seed, offered=bool(rate))
        reference = primary["mixed", block, variant]
        require(r["meta"] == reference["meta"], "changed machine or model")
        for i, row in enumerate(r["rows"]):
            require(
                fixed.setdefault((block, i), prompt(row)) == prompt(row),
                "inputs changed between jobs",
            )
            if rate:
                require(
                    row["client"] == i
                    and row["due_ns"] == due(i, rate) <= row["submit_ns"],
                    "wrong release",
                )
            else:
                require(
                    prompt(reference["rows"][i]) == prompt(row),
                    "capacity prompt changed",
                )
        runs[name, block, variant] = r
    return runs


def inflight(run):
    events = [
        (r[k], delta)
        for r in run["rows"]
        for k, delta in (("submit_ns", 1), ("end_ns", -1))
    ]
    n = peak = 0
    for _, v in sorted(events):
        n += v
        peak = max(n, peak)
    require(n == 0, "outstanding requests")
    return peak


def rates(runs):
    table = []
    grouped = defaultdict(list)
    for (name, block, v), r in runs.items():
        grouped[r["rate"], v].append(r)
    for (rate, v), group in sorted(grouped.items()):
        rows = [r for run in group for r in run["rows"]]
        measured = summarize(group)
        changes = sum(
            compare(run, runs[run["case"], run["block"], "main"])["different"]
            for run in group
        )
        submit = [(r["submit_ns"] - r["due_ns"]) / 1e6 for r in rows]
        first = [(r["ticks_ns"][0] - r["due_ns"]) / 1e6 for r in rows]
        end = [(r["end_ns"] - r["due_ns"]) / 1e6 for r in rows]
        short = [
            d for r, d in zip(rows, first, strict=True) if r["doc"].startswith("short-")
        ]
        table.append(
            dict(
                offered=rate,
                variant=v,
                **measured,
                max_live=max(map(inflight, group)),
                submit_lag_p95_ms=round(p95(submit), 3),
                submit_lag_max_ms=round(max(submit), 3),
                scheduled_ttft_p50_ms=round(st.median(first), 3),
                scheduled_ttft_p95_ms=round(p95(first), 3),
                short_p95_ttft_ms=round(p95(short), 3),
                scheduled_end_p95_ms=round(p95(end), 3),
                different_from_main=changes,
            )
        )
    return csv_text(table)


def capacity(runs, primary):
    grouped = defaultdict(list)
    for (name, block, v), run in primary.items():
        if name in ("mixed", "pressure") and v == "revised" and block <= 1:
            grouped[run["config"]["cap_mib"], 10].append(run)
    for run in runs.values():
        cfg = run["config"]
        grouped[cfg["cap_mib"], cfg["slots"]].append(run)
    table = []
    for (cap, slots), group in sorted(grouped.items()):
        require(sorted(r["block"] for r in group) == [0, 1], "capacity blocks")
        row = summarize(group)
        fields = (
            "requests",
            "hits",
            "cached_tokens",
            "prompt_tokens",
            "reuse_pct",
            "evictions",
            "max_cache_mib",
            "max_optional_mib",
        )
        hits = {
            k: sum(
                r["cached"] > 0 for run in group for r in run["rows"] if r["doc"] == k
            )
            for k in "ABCD"
        }
        require(sum(hits.values()) == row["hits"], "unexpected one-off hit")
        table.append(
            dict(cap_mib=cap, slots=slots, **{k: row[k] for k in fields}, **hits)
        )
    return csv_text(table)


def product(root, plan, primary):
    extras = load_extras(root / plan, plan, primary)
    return rates(extras) if plan == "rates" else capacity(extras, primary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--only", choices=["rates", "capacity"])
    p.add_argument("--write", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    require(not (a.write and a.check), "choose a mode")
    primary = audit(a.root, ["primary"])
    for plan in ["rates", "capacity"]:
        if a.only and a.only != plan:
            continue
        out = a.root / (plan + ".csv")
        data = product(a.root, plan, primary)
        if a.write:
            out.write_text(data)
        if a.check:
            require(data == out.read_text(), "stale " + plan)
        print(data, end="")


if __name__ == "__main__":
    main()
