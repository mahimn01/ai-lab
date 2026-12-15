"""Compare aligned checkpoints and existing chunk ends, then print a CSV."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

if __package__:
    from . import matrix, validate, validate_burst
else:
    import matrix
    import validate
    import validate_burst


def plan():
    steps = (384, 512, 8192)
    variants = ("revised", "natural")
    for block in (0, 1):
        for step in steps:
            yield f"step{step}_block{block}", variants, "4b", 3, [
                "--cases",
                "4096",
                "--step",
                str(step),
            ]
        steps, variants = steps[::-1], variants[::-1]


def audit(folder):
    return validate.audit(folder, experiments=plan)


def check_bursts(path, reference):
    meta, *runs = [json.loads(line) for line in path.read_text().splitlines()]
    check = validate.require
    check(meta["variant"] == "natural" and meta["kind"] == "metadata", "wrong variant")
    validate.check_sources(meta, "natural")
    for field, script in (("source", "placement_burst.py"), ("burst", "burst.py")):
        digest = hashlib.sha256((matrix.ROOT / script).read_bytes()).hexdigest()
        check(meta[field] == digest, "different runner")
    check((meta["model"], meta["snapshot"]) == matrix.MODELS["4b"], "wrong model")
    expected = [(s, a) for s in (512, 8192) for a in ("empty", "primed")]
    check([(r["step"], r["arm"]) for r in runs] == expected, "unexpected replay")
    validate_burst.audit(reference)
    for variant, step in (("revised", 512), ("main", 8192)):
        other, trials = validate_burst.load(reference / f"{variant}.jsonl", variant)
        for key in ("mlx", "hardware", "ram", "os", "python", "transformers"):
            check(meta[key] == other[key], "inconsistent runtime")
        for run in runs:
            if run["step"] != step:
                continue
            validate_burst.check_trial(run, variant)
            target = trials[step, run["arm"]]
            for key in ("rows", "batch_size_steps"):
                check(
                    run[key] == target[key],
                    f"replay differed from {variant} at step {step}",
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, help="raw trial directory")
    p.add_argument(
        "--trees", type=Path, help="run fresh trials from prepared source trees"
    )
    p.add_argument("--burst", type=Path, help="check a natural-boundary burst replay")
    p.add_argument(
        "--reference",
        type=Path,
        default=matrix.ROOT / "bursts" / "round1",
        help="reference burst runs from the same hardware and runtime",
    )
    args = p.parse_args()
    if args.burst:
        check_bursts(args.burst, args.reference)
    if args.trees:
        args.folder.mkdir(parents=True, exist_ok=False)
        for tag, variants, model, repeats, flags in plan():
            for variant in variants:
                tree = (args.trees / variant).resolve(strict=True)
                matrix.run(tree, tag, model, repeats, flags, variant, args.folder)
    groups, variations = audit(args.folder)
    rows = list(validate.summaries(groups))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if variations or any(row["n"] != row["exact"] for row in rows):
        raise SystemExit(f"Inspect the responses. Cold output counts {variations}")


if __name__ == "__main__":
    main()
