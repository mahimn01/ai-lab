"""Audit a pair of burst runs. The measured divergence is a result, not a requirement."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

if __package__:
    from .matrix import MODELS, ROOT
    from .validate import check_sources, require
else:
    from matrix import MODELS, ROOT
    from validate import check_sources, require

NORMAL = ("empty", "primed", "empty_again")
CONTROLS = {
    "main": ("force_split_no_reads",),
    "revised": ("normal_no_reads", "skip_split_no_reads"),
}


def load(path, variant):
    meta, *trials = [json.loads(line) for line in path.read_text().splitlines()]
    require(meta["kind"] == "metadata" and meta["variant"] == variant, "wrong variant")
    require((meta["model"], meta["snapshot"]) == MODELS["4b"], "wrong model")
    check_sources(meta, variant)
    require(
        meta["source"] == hashlib.sha256((ROOT / "burst.py").read_bytes()).hexdigest(),
        "different burst script",
    )
    expected = [(s, a) for s in (512, 8192) for a in NORMAL]
    expected.extend((8192, arm) for arm in CONTROLS[variant])
    require([(r["step"], r["arm"]) for r in trials] == expected, "incorrect trial plan")
    for trial in trials:
        check_trial(trial, variant)
    return meta, {(t["step"], t["arm"]): t for t in trials}


def check_trial(t, variant):
    rows = t["rows"]
    require(t["kind"] == "burst" and len(rows) == 3, "expected three requests")
    arm, step = t["arm"], t["step"]
    require((t["before"]["entries"] > 0) == (arm == "primed"), "wrong starting cache")
    for store in (t["before"], t["after"]):
        require(0 <= store["optional"] <= store["stored"] <= 2**63, "cache bytes")
        require(0 <= store["entries"] <= 10, "cache entries")
        require(store["entries"] or not store["stored"], "orphaned bytes")
    schedule = t["batch_size_steps"]
    require(schedule and max(n for n, _ in schedule) == 3, "missing joint decode")
    require(
        all(1 <= n <= 3 and length > 0 for n, length in schedule), "invalid schedule"
    )
    for i, r in enumerate(rows):
        for key in ("state", "prompt_digest"):
            require(re.fullmatch("[0-9a-f]{64}", r[key]), "invalid digest")
        output = r["output"]
        require(
            0 < len(output) <= 48 and all(type(k) is int and k >= 0 for k in output),
            "invalid token stream",
        )
        require(r["reason"] in ("stop", "length"), "incomplete generation")
        require(r["reason"] != "length" or len(output) == 48, "truncated generation")
        hit = variant == "revised" and arm in NORMAL and (arm == "primed" or i > 0)
        pos = r["cached"]
        require(pos == (2048 if hit else 0), "unexpected cache reuse")
        for lo, hi in r["prefill"]:
            require(pos == lo and 0 < hi - lo <= step, "noncontiguous prefill")
            pos = hi
        require(pos == r["n"] - 1 and pos > 2048, "wrong prefill length")
        if step == 8192 and not hit:
            split = arm == "force_split_no_reads" or (
                variant == "revised" and arm != "skip_split_no_reads"
            )
            expected = [[0, 2048], [2048, pos]] if split else [[0, pos]]
            require(r["prefill"] == expected, "wrong split")


def signature(t):
    return [(r["state"], r["output"], r["reason"]) for r in t["rows"]]


def first_difference(left, right):
    for i, (a, b) in enumerate(zip(left, right), start=1):
        if a != b:
            return i
    return min(len(left), len(right)) + 1 if len(left) != len(right) else None


def audit(folder):
    main_meta, main = load(folder / "main.jsonl", "main")
    rev_meta, rev = load(folder / "revised.jsonl", "revised")
    for key in ("mlx", "hardware", "ram", "os", "python", "transformers"):
        require(main_meta[key] == rev_meta[key], "inconsistent runtime")
    identities = {
        tuple((r["prompt_digest"], r["n"]) for r in trial["rows"])
        for trial in (*main.values(), *rev.values())
    }
    require(
        len(identities) == 1 and len(set(next(iter(identities)))) == 3,
        "different prompts",
    )
    result = {}
    for step in (512, 8192):
        for runs in (main, rev):
            for arm in ("empty_again", "primed"):
                require(
                    signature(runs[step, arm]) == signature(runs[step, "empty"]),
                    "starting cache changed the state or completion",
                )
        a, b = main[step, "empty"]["rows"], rev[step, "empty"]["rows"]
        result[str(step)] = {
            "equal_states": [x["state"] == y["state"] for x, y in zip(a, b)],
            "first_different_token": [
                first_difference(x["output"], y["output"]) for x, y in zip(a, b)
            ],
        }
    split = rev[8192, "empty"]
    whole = main[8192, "empty"]
    for control, target in (
        (main[8192, "force_split_no_reads"], split),
        (rev[8192, "normal_no_reads"], split),
        (rev[8192, "skip_split_no_reads"], whole),
    ):
        require(
            control["batch_size_steps"] == target["batch_size_steps"],
            "different decode schedule",
        )
        require(
            signature(control) == signature(target), "control did not reproduce target"
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(audit(parser.parse_args().folder), indent=2))
