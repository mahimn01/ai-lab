"""Run the non-timed attribution and cancellation experiments, one engine per process."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from design import HERE, require
from suite import environment

ARMS = {
    "main": "main",
    "aligned": "revised",
    "without_reads": "revised",
    "without_splits_or_reads": "revised",
    "force_splits": "main",
    "recompute": "main",
}


def run(args, variant, target, cmd):
    if target.exists() and args.resume:
        require(
            json.loads(target.read_text())["meta"]["variant"] == variant, "bad resume"
        )
        return
    require(not target.exists(), "will not overwrite " + str(target))
    target.parent.mkdir(exist_ok=True, parents=True)
    tmp = target.with_suffix(".incomplete")
    env = environment(args.trees / variant, args.reference, variant)
    print("Starting", target, flush=True)
    with tmp.open("x") as stream:
        subprocess.run(
            [sys.executable, *cmd], env=env, check=True, stdout=stream, timeout=1800
        )
    require(
        json.loads(tmp.read_text())["meta"]["variant"] == variant, "variant changed"
    )
    tmp.rename(target)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--trees", required=True, type=Path)
    cli.add_argument("--reference", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--cases", default="mixed,unique,cancel")
    args = cli.parse_args()
    for case in args.cases.split(","):
        folder = args.out / case
        if case == "cancel":
            for v in ("main", "revised"):
                run(args, v, folder / (v + ".json"), [HERE / "cancellation.py", v])
        else:
            for name, v in ARMS.items():
                if case == "unique" and name in {"aligned", "recompute"}:
                    continue
                run(
                    args,
                    v,
                    folder / (name + ".json"),
                    [HERE / "counterfactual.py", name, case, folder],
                )
