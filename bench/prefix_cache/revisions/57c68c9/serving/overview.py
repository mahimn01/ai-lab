"""Compact cross-device table derived from the already audited block summaries."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from audit import audit, csv_text, prompt
from design import HERE, require
from endurance_audit import read as read_endurance
from records import records


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def summarize(folder, chip):
    runs = read(folder / "summary.csv")
    for r in read(folder / "endurance.csv"):
        r["case"] = "sequence-" + r["slots"]
        runs.append(r)
    blocks = read(folder / "blocks.csv") + read(folder / "endurance-blocks.csv")
    repeat = json.loads((folder / "comparisons.json").read_text())
    results = []
    for case in (
        "mixed",
        "pressure",
        "unique",
        "serial",
        "wide",
        "interrupt",
        "sequence-10",
        "sequence-20",
    ):
        pair = [r for r in runs if r["case"] == case]
        require(
            len(pair) == 2 and [r["variant"] for r in pair] == ["main", "revised"],
            "missing pair",
        )
        main, rev = pair
        b = [r for r in blocks if r["workload"] == case]

        def count(key, b=b):
            return sum(int(r[key]) for r in b)

        def consistency(label, case=case):
            rows = [
                q
                for q in repeat
                if q["case"] == case and q["kind"] == label + "_repeat"
            ]
            return sum(q["different"] for q in rows) if rows else ""

        ratio = float(main["wall_s"]) / float(rev["wall_s"])
        require(
            len(b) == int(main["runs"]) == int(rev["runs"])
            and int(main["completed"])
            == int(rev["completed"])
            == count("completed_per_variant")
            == count("completed_hits") + count("completed_misses")
            and main["requests"] == rev["requests"]
            and main["prompt_tokens"] == rev["prompt_tokens"],
            "cross-table count",
        )
        changed = count("different_with_hit") + count("different_without_hit")
        by_case = [q for q in repeat if q["case"] == case]
        if by_case:
            require(
                changed
                == sum(
                    q["different"] for q in by_case if q["kind"] == "upstream_to_pr"
                ),
                "cross-table differences",
            )
        else:
            require(changed == int(rev["different_from_main"]), "endurance differences")
        d = {
            "device": chip,
            "case": case,
            "pairs": len(b),
            "requests_per_version": int(rev["requests"]),
            "completed_per_version": int(rev["completed"]),
            "ratio": round(ratio, 5),
            "slowest_block_ratio": min(float(r["ratio"]) for r in b),
            "fastest_block_ratio": max(float(r["ratio"]) for r in b),
            "outputs_different": changed,
            "different_on_completed_misses": count("different_without_hit"),
            "reasons_different": count("reasons_different"),
            "repeat_pairs_per_version": sum(
                r["n"] for r in by_case if r["kind"] == "main_repeat"
            )
            or "",
            "main_repeat_changes": consistency("main"),
            "revised_repeat_changes": consistency("revised"),
        }
        for name, row in (("main", main), ("revised", rev)):
            for k in (
                "requests_s",
                "p50_ttft_ms",
                "p95_ttft_ms",
                "p95_intertoken_ms",
                "p95_end_ms",
                "hits",
                "reuse_pct",
                "max_cache_mib",
                "max_mlx_active_mib",
                "evictions",
            ):
                d[name + "_" + k] = row[k]
        results.append(d)
    return results


def cross_device(root):
    """Four matched traces per input. No cancellation output comparisons."""
    rows = []
    data = {}
    for d in ("m5", "m1"):
        directory = root / "results" / d
        data[d] = {
            **audit(directory, ["primary", "controls"]),
            **read_endurance(directory),
        }
    require(data["m1"].keys() == data["m5"].keys(), "device workloads")
    for name, block, v in sorted(data["m5"]):
        if v != "main":
            continue
        traces = [
            data[chip][name, block, branch]
            for chip in ("m5", "m1")
            for branch in ("main", "revised")
        ]
        require(
            all(
                r["config"] == traces[0]["config"] and r["seed"] == traces[0]["seed"]
                for r in traces
            ),
            "device plan",
        )
        paired = list(zip(*(t["rows"] for t in traces), strict=True))
        for z in paired:
            require(all(prompt(r) == prompt(z[0]) for r in z), "device prompt")
        completed = [z for z in paired if not z[0]["cancel_after"]]

        def differs(r, s):
            return r["ids"] != s["ids"] or r["reason"] != s["reason"]

        row = {
            "case": name,
            "block": block,
            "seed": traces[0]["seed"],
            "requests": len(paired),
            "completed": len(completed),
        }
        for index, branch in enumerate(("main", "revised")):
            row[branch + "_cache_lengths_changed"] = sum(
                z[index]["cached"] != z[index + 2]["cached"] for z in paired
            )
            row[branch + "_outputs_changed"] = sum(
                differs(z[index], z[index + 2]) for z in completed
            )
            row[branch + "_chunk_plans_changed"] = sum(
                z[index]["chunks"] != z[index + 2]["chunks"] for z in completed
            )
            row[branch + "_emission_sizes_changed"] = sum(
                z[index]["batches"] != z[index + 2]["batches"] for z in completed
            )
        for i, d in ((0, "m5"), (2, "m1")):
            row[d + "_branch_changes"] = sum(differs(z[i], z[i + 1]) for z in completed)
        row["branch_changes_on_both"] = sum(
            differs(a, b) and differs(c, d) for a, b, c, d in completed
        )
        row["all_four_match"] = sum(
            all(not differs(z[0], v) for v in z[1:]) for z in completed
        )
        rows.append(row)
    return csv_text(rows)


def overview(root, devices=("m5", "m1")):
    rows = [r for d in devices for r in summarize(root / "results" / d, d)]
    return csv_text(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    cli.add_argument("--root", type=Path)
    args = cli.parse_args()
    if args.root:
        print(overview(args.root), end="")
    else:
        with records() as root:
            devices = cross_device(root)
            if args.write:
                (HERE / "devices.csv").write_text(devices)
            require((HERE / "devices.csv").read_text() == devices, "stale device pairs")
            body = overview(root)
            if args.write:
                (HERE / "overview.csv").write_text(body)
            require(body == (HERE / "overview.csv").read_text(), "stale overview")
            print(body, end="")
