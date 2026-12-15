"""Run paired variants in isolated processes. Each file is written only once."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from design import HERE, SOURCE, require, schedule, sha


def environment(tree, reference, variant):
    tree = tree.resolve()
    bench = reference.resolve() / "bench"
    require(
        json.loads((bench / "variants/sources.json").read_text()) == SOURCE,
        "wrong reference",
    )
    for path, digest in SOURCE["files"][variant].items():
        require(sha(tree / path) == digest, f"source mismatch at {path}")
    env = dict(os.environ)
    env.update(
        PYTHONPATH=os.pathsep.join((str(tree), str(bench))),
        PREFIX_STUDY_TREE=str(tree),
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        PYTHONDONTWRITEBYTECODE="1",
    )
    for var in ("MLX_ENABLE_TF32", "MLX_METAL_FAST_SYNCH", "MLX_METAL_DEBUG"):
        env.pop(var, None)
    return env


def run_one(args, name, block, variant):
    out = args.out / f"{name}-{block}-{variant}.json"
    if out.exists() and args.resume:
        run = json.loads(out.read_text())
        require(
            (run["case"], run["block"], run["variant"]) == (name, block, variant),
            "stale file",
        )
        return
    require(not out.exists(), f"will not overwrite {out}")
    tmp = out.with_suffix(".incomplete")
    env = environment(args.trees / variant, args.reference, variant)
    print(f"Starting {out.name}", flush=True)
    with tmp.open("x") as f:
        subprocess.run(
            [sys.executable, str(HERE / "drive.py"), name, str(block), variant],
            env=env,
            check=True,
            stdout=f,
            timeout=1800,
        )
    trial = json.loads(tmp.read_text())
    require(trial["drained"], "undrained trial")
    tmp.rename(out)
    print(f"Finished {out.name} in {trial['wall_ns'] / 1e9:.2f} s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trees", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--plan", choices=["primary", "controls", "smoke"], required=True)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for job in schedule(args.plan):
        run_one(args, *job)


if __name__ == "__main__":
    main()
