"""Recompute the serving study with Python's standard library. Never require matching outputs."""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

from design import (
    CASES,
    MIB,
    REPO,
    SEEDS,
    SNAPSHOT,
    SOURCE,
    code_hashes,
    require,
    schedule,
    spec,
)

REFERENCE = {
    "engine_probe.py": "207b53e9447833c2140c20a2c44022b7f6873d0609e527b660ef7409cccaf35c",
    "matrix.py": "1f13134eb65d722ffd385fb7bad230cde616b5fc5f97e91524d1abe2ac34f483",
    "run.py": "d8ea38a9d360dd5b7b8ad95452951e9ba5d53506d33099798afa8ce21ec780cb",
    "workloads.py": "9ab070017085a5f6a65c4243daa15396869ec51c945ca849e3b52861f613cf44",
}


def ttft(row):
    return (row["ticks_ns"][0] - row["submit_ns"]) / 1e6


def p95(values):
    return sorted(values)[math.ceil(len(values) * 0.95) - 1]


def prompt(row):
    return (row["prompt_hash"], row["n"], row["shared"], row["checkpoints"])


def check_run(run, name, block, variant, *, cfg=None, seed=None, offered=False):
    cfg = cfg if cfg is not None else CASES[name]
    seed = SEEDS[block] if seed is None else seed
    require(
        (run["case"], run["block"], run["variant"]) == (name, block, variant),
        "job mismatch",
    )
    require(
        run["config"] == dataclasses.asdict(cfg) and run["seed"] == seed,
        "config",
    )
    meta = run["meta"]
    expect = {
        p[7:]: v for p, v in SOURCE["files"][variant].items() if p.startswith("mlx_lm/")
    }
    require(meta["code"] == expect and meta["variant"] == variant, "wrong engine")
    require((meta["model"], meta["snapshot"]) == (REPO, SNAPSHOT), "model mismatch")
    require(
        meta["harness"] == REFERENCE and run["scripts"] == code_hashes(), "source drift"
    )
    require(len(run["rows"]) == cfg.count, "incomplete request stream")
    require(
        run["drained"] is True
        and run["before"]["entries"]
        == run["before"]["stored"]
        == run["before"]["optional"]
        == 0,
        "cache isolation",
    )
    require(
        run["peak"] >= max(run["before"]["active"], run["after"]["active"]) > 0,
        "memory",
    )
    require(len(run["cache"]) >= cfg.count, "missing cache events")
    prev = 0
    for n, opt, entries, evictions in run["cache"]:
        require(
            0 <= opt <= n <= cfg.cap_mib * MIB and 0 <= entries <= cfg.slots,
            "cap breached",
        )
        require(variant != "main" or opt == 0, "baseline anchors")
        require(evictions >= prev and (entries > 0 or n == 0), "cache accounting")
        prev = evictions
    require(
        run["cache"][-1]
        == [run["after"][k] for k in ("stored", "optional", "entries")]
        + [run["evictions"]],
        "cache gap",
    )
    counts = Counter()
    seen = set()
    clients = {}
    handles = []
    for i, r in enumerate(run["rows"]):
        require(all(r[k] == v for k, v in spec(i, seed, cfg).items()), "wrong trace")
        key = r["prompt_hash"]
        require(
            key not in seen and len(key) == 64 and int(key, 16) > 0, "duplicate prompt"
        )
        seen.add(key)
        require(0 <= r["cached"] <= r["shared"] < r["n"] - 1, "impossible cache length")
        require(r["size"] < r["n"] < r["size"] + 128, "prompt length")
        if cfg.unique:
            require(r["shared"] < 64, "long shared prefix in novelty control")
        pos = r["cached"]
        for left, right, available in r["chunks"]:
            require(
                left == pos and 0 < right - left <= available <= cfg.step, "prefill gap"
            )
            pos = right
        require(pos == r["n"] - 1, "incomplete prefill")
        tokens = r["ids"]
        times = r["ticks_ns"]
        require(
            0 < len(tokens) == len(times) == len(r["batches"]) <= r["limit"],
            "output count",
        )
        require(all(type(t) is int and t >= 0 for t in tokens), "invalid token")
        require(
            r["client"] in range(cfg.clients)
            and r["submit_ns"] >= clients.get(r["client"], 0),
            "overlapping client",
        )
        clients[r["client"]] = r["end_ns"]
        handles.append(r["handle"])
        require(
            0 <= r["submit_ns"] < times[0] <= times[-1] <= r["end_ns"] <= run["wall_ns"]
            and times == sorted(times),
            "time order",
        )
        if r["cancel_after"]:
            require(
                r["reason"] == "cancelled" and len(tokens) >= r["cancel_after"],
                "missing cancellation",
            )
            require(
                times[r["cancel_after"] - 1] <= r["cancel_ns"] <= r["end_ns"],
                "early cancel",
            )
        else:
            require(
                r["reason"] in ("eos", "length", "stop_string")
                and r["cancel_ns"] is None,
                "bad finish",
            )
            require(
                r["reason"] != "length" or len(tokens) == r["limit"], "short completion"
            )
        counts.update(r["batches"])
    require(
        handles == list(range(handles[0], handles[0] + cfg.count)), "missing handle"
    )
    require(
        len(clients) == cfg.clients
        and max(clients.values()) == run["wall_ns"] <= run["idle_ns"],
        "client coverage",
    )
    require(max(counts) <= cfg.clients and min(counts) > 0, "batch size")
    require(
        counts == Counter({int(k): int(k) * v for k, v in run["batch_hist"].items()}),
        "batch histogram",
    )
    require(offered or cfg.clients == 1 or max(counts) > 1, "no concurrent decode")
    return tuple(
        meta[k] for k in ("hardware", "os", "python", "mlx", "ram", "transformers")
    )


def summarize(runs):
    rows = [r for run in runs for r in run["rows"]]
    good = [r for r in rows if r["reason"] != "cancelled"]
    tt = [ttft(r) for r in good]
    total = sum(run["wall_ns"] for run in runs) / 1e9
    gaps = [
        (b - a) / 1e6 for r in good for a, b in zip(r["ticks_ns"], r["ticks_ns"][1:])
    ]
    return {
        "runs": len(runs),
        "requests": len(rows),
        "completed": len(good),
        "cancelled": len(rows) - len(good),
        "hits": sum(r["cached"] > 0 for r in rows),
        "cached_tokens": sum(r["cached"] for r in rows),
        "prompt_tokens": sum(r["n"] for r in rows),
        "reuse_pct": round(
            100 * sum(r["cached"] for r in rows) / sum(r["n"] for r in rows), 3
        ),
        "wall_s": round(total, 4),
        "requests_s": round(len(good) / total, 5),
        "output_tokens_s": round(sum(len(r["ids"]) for r in good) / total, 3),
        "p50_ttft_ms": round(st.median(tt), 3),
        "p95_ttft_ms": round(p95(tt), 3),
        "p95_intertoken_ms": round(p95(gaps), 3) if gaps else None,
        "p95_end_ms": round(
            p95([(r["end_ns"] - r["submit_ns"]) / 1e6 for r in good]), 3
        ),
        "evictions": sum(r["evictions"] for r in runs),
        "max_cache_mib": round(max(e[0] for r in runs for e in r["cache"]) / MIB, 3),
        "max_optional_mib": round(max(e[1] for r in runs for e in r["cache"]) / MIB, 3),
        "max_mlx_active_mib": round(max(r["peak"] for r in runs) / MIB, 3),
    }


def compare(left, right):
    reasons = diffs = 0
    examples = []
    for a, b in zip(left["rows"], right["rows"], strict=True):
        require(prompt(a) == prompt(b), "unmatched input")
        if a["cancel_after"]:
            continue
        if a["reason"] != b["reason"]:
            reasons += 1
        if a["ids"] != b["ids"] or a["reason"] != b["reason"]:
            diffs += 1
            first = next(
                (j + 1 for j, (x, y) in enumerate(zip(a["ids"], b["ids"])) if x != y),
                min(len(a["ids"]), len(b["ids"])) + 1 if a["ids"] != b["ids"] else None,
            )
            examples.append(
                {
                    "row": a["index"],
                    "first": first,
                    "left_cached": a["cached"],
                    "right_cached": b["cached"],
                    "same_chunks": a["chunks"] == b["chunks"],
                    "same_emission_sizes": a["batches"] == b["batches"],
                }
            )
    return {
        "n": sum(not r["cancel_after"] for r in left["rows"]),
        "different": diffs,
        "different_reasons": reasons,
        "details": examples,
    }


def audit(directory, plans):
    runs = {}
    metadata = set()
    inputs = {}
    for plan in plans:
        folder = directory / plan
        jobs = list(schedule(plan))
        expected = {f"{case}-{block}-{variant}.json" for case, block, variant in jobs}
        require(
            {p.name for p in folder.iterdir() if p.suffix in (".json", ".incomplete")}
            == expected,
            f"missing or extra records in {plan}",
        )
        for case, block, variant in jobs:
            filename = folder / f"{case}-{block}-{variant}.json"
            run = json.loads(filename.read_text())
            metadata.add(check_run(run, case, block, variant))
            for r in run["rows"]:
                key = (run["seed"], run["config"]["unique"], r["index"])
                require(inputs.setdefault(key, prompt(r)) == prompt(r), "trace changed")
            runs[case, block, variant] = run
    require(len(metadata) == 1, "inconsistent runtime")
    return runs


def report(runs):
    grouped = defaultdict(list)
    pairs = []
    comparisons = []
    for (name, block, variant), run in runs.items():
        grouped[name, variant].append(run)
        if variant == "main":
            other = runs[name, block, "revised"]
            comparisons.append(
                dict(
                    case=name, block=block, kind="upstream_to_pr", **compare(run, other)
                )
            )
            pairs.append(
                {
                    "case": name,
                    "block": block,
                    "seed": run["seed"],
                    "speedup": round(run["wall_ns"] / other["wall_ns"], 5),
                }
            )
        if (name, block - 2, variant) in runs:
            comparisons.append(
                dict(
                    case=name,
                    block=block,
                    kind=variant + "_repeat",
                    **compare(runs[name, block - 2, variant], run),
                )
            )
    summary = [
        dict(case=c, variant=v, **summarize(g)) for (c, v), g in sorted(grouped.items())
    ]
    return summary, pairs, comparisons


def csv_text(rows):
    import io

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def products(runs):
    a, b, c = report(runs)
    return {
        "summary.csv": csv_text(a),
        "paired.csv": csv_text(b),
        "comparisons.json": json.dumps(c, sort_keys=True, indent=2) + "\n",
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--plans", default="primary,controls")
    cli.add_argument("--write", action="store_true")
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    require(not (args.write and args.check), "use either --write or --check")
    runs = audit(args.directory, args.plans.split(","))
    for name, data in products(runs).items():
        if args.write:
            (args.directory / name).write_text(data)
        if args.check:
            require((args.directory / name).read_text() == data, f"stale {name}")
        if name == "summary.csv":
            print(data, end="")


if __name__ == "__main__":
    main()
