"""Run a fixed set of offline measurements, one fresh process at a time."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = {
    "4b": ("mlx-community/Qwen3.5-4B-4bit", "0e7ffd5c629ef7719d4cbc04069232580bfa9d9c"),
    "9b": ("mlx-community/Qwen3.5-9B-4bit", "8b2b98c00a6b4d291155e4890773ca8f769aee53"),
    "dense": (
        "mlx-community/Qwen3-4B-4bit",
        "4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25",
    ),
}
PAIR = ("main", "revised")
ALL = ("main", "original", "integrated", "revised")


def plan():
    # A separate process per block, with alternating order between checkouts.
    for block in range(4):
        order = PAIR if block % 2 == 0 else PAIR[::-1]
        yield f"reuse{block}", order, "4b", 5, [
            "--cases",
            "4096",
            "--seed",
            str(2054 + block * 5),
        ]
    yield "budget", ALL, "4b", 4, [
        "--pressure",
        "--cap",
        "185729024",
        "--slack",
        "51511296",
    ]
    yield "edges", ALL[::-1], "4b", 2, ["--cases", "2047,2048,2049,cut"]
    yield "edits", PAIR, "4b", 3, [
        "--cases",
        "same,edit0,edit1024,edit2048,edit4095,chat,cancel",
    ]
    yield "attention", PAIR[::-1], "dense", 3, ["--cases", "same,edit0,4096"]
    yield "ragged", PAIR, "4b", 2, ["--cases", "4096,chat", "--step", "384"]
    yield "long4", PAIR[::-1], "4b", 3, ["--cases", "7500,16384"]
    yield "long9", PAIR, "9b", 3, ["--cases", "4096,7500,16384"]


def run(tree, tag, model, repeats, args, variant, out_dir):
    model_id, revision = MODELS[model]
    target = out_dir / f"{tag}-{variant}.jsonl"
    if target.exists():
        raise FileExistsError(
            f"Choose a new output directory to avoid overwriting {target}"
        )
    env = dict(os.environ)
    env.update(
        PYTHONPATH=str(tree),
        PREFIX_STUDY_TREE=str(tree),
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        PYTHONDONTWRITEBYTECODE="1",
    )
    command = [
        sys.executable,
        str(ROOT / "run.py"),
        "--variant",
        variant,
        "--model",
        model_id,
        "--revision",
        revision,
        "--repeats",
        str(repeats),
        *args,
    ]
    print(f"Running {tag} / {variant} / {model_id}", file=sys.stderr, flush=True)
    pending = target.with_suffix(".incomplete")
    with pending.open("x") as stream:
        subprocess.run(command, env=env, check=True, stdout=stream)
    with pending.open() as stream:
        rows = [json.loads(line) for line in stream]
    if rows[0]["variant"] != variant or rows[0]["snapshot"] != revision:
        raise RuntimeError("Incorrect variant or model revision")
    expected = (
        2 + 4 * repeats
        if "--pressure" in args
        else 1 + repeats * len(args[args.index("--cases") + 1].split(","))
    )
    if len(rows) != expected:
        raise RuntimeError(f"Expected {expected} records, got {len(rows)}")
    pending.rename(target)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tree", action="append", required=True, metavar="LABEL=PATH")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--only", help="Select comma-separated groups from the plan")
    args = p.parse_args()
    trees = {}
    for entry in args.tree:
        label, sep, path = entry.partition("=")
        tree = Path(path).resolve()
        if (
            not sep
            or label not in ALL
            or label in trees
            or not (tree / "mlx_lm" / "server_v2" / "engine" / "core.py").is_file()
        ):
            p.error(
                f"Expected one MLX-LM source tree for each label in {ALL}, got {entry}"
            )
        trees[label] = tree
    groups = {g[0] for g in plan()}
    only = set(args.only.split(",")) if args.only else groups
    if not only <= groups:
        p.error(f"Unknown groups {only-groups}")
    args.out.mkdir(exist_ok=True, parents=True)
    selected = 0
    for tag, variants, model, repeats, extra in plan():
        if tag not in only:
            continue
        for variant in variants:
            if variant in trees:
                run(trees[variant], tag, model, repeats, extra, variant, args.out)
                selected += 1
    if selected == 0:
        p.error("No available workloads for the selected trees")


if __name__ == "__main__":
    main()
