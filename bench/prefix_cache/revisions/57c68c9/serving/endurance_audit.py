"""Validate the held-out slot experiment and recompute all summaries."""

from __future__ import annotations

import argparse
import statistics as st
from pathlib import Path

from audit import audit, check_run, compare, csv_text, p95, prompt, summarize, ttft
from breakdown import details
from controls import files, load
from design import HERE, MIB, require, sha
from endurance import SEEDS, SLOTS, N, config, filename, jobs


def check_samples(trial):
    require(len(trial["memory"]) == len(trial["cache"]), "missing memory sample")
    last = 0
    for tick, active, pool in trial["memory"]:
        require(
            all(type(v) is int for v in (tick, active, pool))
            and tick >= last
            and 0 < active <= trial["peak"]
            and pool >= 0,
            "memory observation",
        )
        last = tick
    seen = set()
    for row in trial["rows"]:
        if row["doc"] not in seen:
            require(row["cached"] == 0, "reuse on first appearance")
        seen.add(row["doc"])


def read(root):
    baseline = audit(root, ["primary"])
    d = root / "endurance"
    files(d, [filename(*job) for job in jobs()])
    runs = {}
    for b, slots, v in jobs():
        trial = load(d / filename(b, slots, v))
        c = config(slots)
        check_run(trial, c.name, b, v, cfg=c, seed=SEEDS[b])
        require(trial["meta"] == baseline["mixed", b, v]["meta"], "environment changed")
        require(
            trial["source"] == sha(HERE / "endurance.py"), "endurance source mismatch"
        )
        check_samples(trial)
        runs[c.name, b, v] = trial
    for b in range(len(SEEDS)):
        same = [r for (_, block, _), r in runs.items() if b == block]
        for group in zip(*(r["rows"] for r in same), strict=True):
            require(
                all(prompt(r) == prompt(group[0]) for r in group),
                "different inputs",
            )
    return runs


def outputs(runs):
    summary = []
    windows = []
    for slots in SLOTS:
        name = config(slots).name
        for v in ("main", "revised"):
            subset = [runs[name, b, v] for b in range(len(SEEDS))]
            diff = sum(
                compare(r, runs[name, r["block"], "main"])["different"] for r in subset
            )
            summary.append(
                {
                    "slots": slots,
                    "variant": v,
                    **summarize(subset),
                    "different_from_main": diff,
                }
            )
            for r in subset:
                # Insertion thirds are counted separately from request thirds.
                samples = r["memory"]
                for i in range(3):
                    group = r["rows"][i * (N // 3) : (i + 1) * (N // 3)]
                    lo = len(samples) * i // 3
                    hi = len(samples) * (i + 1) // 3
                    obs = samples[lo:hi]
                    windows.append(
                        {
                            "slots": slots,
                            "variant": v,
                            "block": r["block"],
                            "seed": r["seed"],
                            "third": i + 1,
                            "requests": len(group),
                            "hits": sum(row["cached"] > 0 for row in group),
                            "cached_tokens": sum(row["cached"] for row in group),
                            "p50_ms": round(st.median(map(ttft, group)), 3),
                            "p95_ms": round(p95(list(map(ttft, group))), 3),
                            "samples": len(obs),
                            "store_max_mib": round(
                                max(row[0] for row in r["cache"][lo:hi]) / MIB, 3
                            ),
                            "active_p50_mib": round(
                                st.median(a for _, a, _ in obs) / MIB, 3
                            ),
                            "active_max_mib": round(max(a for _, a, _ in obs) / MIB, 3),
                            "allocator_cache_max_mib": round(
                                max(c for _, _, c in obs) / MIB, 3
                            ),
                        }
                    )
    return {
        "endurance.csv": csv_text(summary),
        "endurance-blocks.csv": details([runs]),
        "windows.csv": csv_text(windows),
    }


def check(root, write=False):
    runs = read(root)
    for key, value in outputs(runs).items():
        dest = root / key
        if write:
            dest.write_text(value)
        require(dest.read_text() == value, "stale " + key)
    return {
        (name, b, v): [prompt(a) for a in r["rows"]] for (name, b, v), r in runs.items()
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--write", action="store_true")
    opts = cli.parse_args()
    checked = check(opts.root, opts.write)
    print("Endurance requests verified", sum(map(len, checked.values())))
