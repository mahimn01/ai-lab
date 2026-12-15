"""Exploratory first-token and completion latency by prompt class.

Classes are defined from the prompt stream before looking at outputs. A prior
prefix match here says nothing about whether a usable anchor was resident.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from statistics import median

from audit import audit, csv_text, p95, prompt, ttft
from design import HERE, require
from records import records


def classes(pairs):
    rows = defaultdict(list)
    for left, right in pairs:
        require(
            prompt(left) == prompt(right)
            and left["index"] == right["index"]
            and left["limit"] == right["limit"]
            and left["doc"] == right["doc"],
            "different submissions",
        )
        repeat = left["shared"] >= 2048
        short = left["size"] < 2048
        require(not (short and repeat), "short repeated report")
        key = "short" if short else ("repeat" if repeat else "first")
        rows[key].append((left, right))
    return rows


def describe(device, case, label, pairs):
    n = len(pairs)
    main, revised = zip(*pairs, strict=True)
    require(
        not any(r["cached"] for r in main)
        and (label == "repeat" or not any(r["cached"] for r in revised)),
        "unexpected prefix reuse",
    )

    def output(row):
        return row["ids"], row["reason"]

    def end(row):
        return (row["end_ns"] - row["submit_ns"]) / 1e6

    result = dict(
        device=device,
        case=case,
        segment=label,
        per_version=n,
        hits=sum(r["cached"] > 0 for r in revised),
        main_ids=sum(len(r["ids"]) for r in main),
        revised_ids=sum(len(r["ids"]) for r in revised),
        different=sum(output(a) != output(b) for a, b in pairs),
        first_8_ids_different=sum(a["ids"][:8] != b["ids"][:8] for a, b in pairs),
        revised_ttft_lower=sum(ttft(a) > ttft(b) for a, b in pairs),
        revised_end_lower=sum(end(a) > end(b) for a, b in pairs),
    )
    for name, f in [("ttft", ttft), ("end", end)]:
        for q, stat in [("p50", median), ("p95", p95)]:
            for version, rows in [("main", main), ("revised", revised)]:
                ms = [f(r) for r in rows]
                result[f"{version}_{q}_{name}_ms"] = round(stat(ms), 3)
    return result


def segments(root):
    rows = []
    for device in ("m5", "m1"):
        runs = audit(root / "results" / device, ["primary"])
        for case in ("mixed", "pressure", "unique"):
            blocks = sorted(b for k, b, v in runs if k == case and v == "main")
            pairs = []
            for b in blocks:
                left, right = [runs[case, b, v] for v in ("main", "revised")]
                pairs.extend(zip(left["rows"], right["rows"], strict=True))
            groups = classes(pairs)
            expected = {"short": 48}
            if case == "unique":
                expected["first"] = 144
            else:
                expected.update(first=16, repeat=128)
            require(
                {k: len(v) for k, v in groups.items()} == expected, "prompt classes"
            )
            rows.extend(describe(device, case, k, groups[k]) for k in expected)
    return csv_text(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    with records() as root:
        body = segments(root)
        path = HERE / "segments.csv"
        if args.write:
            path.write_text(body)
        require(path.read_text() == body, "stale segment table")
        print(body, end="")
