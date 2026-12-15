"""Rewind a transcript on one client. No activation probes or timing claims."""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
from pathlib import Path

from design import HERE, MIB, REPO, SNAPSHOT, require, sha
from suite import environment

PROMPTS = HERE / "rewind-prompts.json"
INPUT_HASH = "da9e7ceef958ef641f100d70c86731da1825578307aa5cec1c4a70666ba0c9cb"
ARMS = ("main", "revised", "no-sharing", "no-store")
TYPES = ("local", "fixed", "fork")


def inputs():
    require(sha(PROMPTS) == INPUT_HASH, "rewind inputs")
    rows = json.loads(PROMPTS.read_text())
    require([r["stop"] for r in rows] == [127, 512, 513], "positions")
    for r in rows:
        require(
            len(r["prompt"]) == r["stop"] + 1
            and len(r["continuation"]) == 32
            and len(r["suffix"]) == 133,
            "lengths",
        )
    return rows


def cases(quick):
    if quick:
        yield 0, "revised"
        return
    for repeat in (0, 1):
        for arm in ARMS if repeat == 0 else ARMS[::-1]:
            yield repeat, arm


def version(arm):
    return "main" if arm == "main" else "revised"


def history(example, local, kind):
    continuation = list(local if kind != "fixed" else example["continuation"])
    if kind == "fork":
        # A sibling path with the same length and a different first answer ID.
        continuation[0] = 32 if continuation[0] != 32 else 760
    return example["prompt"] + continuation + example["suffix"]


def filename(repeat, arm):
    return f"rewind-{repeat}-{arm}.json"


async def execute(arm, repeat, quick):
    from engine_probe import (
        close,
        drain,
        local_model,
        measure,
        provenance,
        request,
        start,
    )

    model, tok, rev = local_model(REPO, SNAPSHOT)
    cap = 0 if arm == "no-store" else 3072 * MIB
    engine = await start(model, tok, slots=10, cap=cap, step=512)
    rows = []
    try:
        if arm == "no-sharing":
            require(engine._worker._share_kv, "expected a hybrid model")
            engine._worker._share_kv = False

        async def run(tokens, limit):
            res = await measure(engine, request(tokens, limit))
            return {
                key: res[key] for key in ("prompt_hash", "n", "cached", "ids", "reason")
            }

        examples = inputs()
        if quick:
            examples = examples[:1]
        for example in examples:
            seq = example["prompt"]
            drain(engine)
            ref = await run(seq, 32)
            for kind in ("local",) if quick else TYPES:
                drain(engine)
                long = history(example, ref["ids"], kind)
                earlier = await run(long, 3)
                first = await run(seq, 32)
                again = await run(seq, 32)
                rows.append(
                    dict(
                        stop=len(seq) - 1,
                        kind=kind,
                        reference=ref,
                        earlier=earlier,
                        first=first,
                        again=again,
                    )
                )
        drain(engine)
    finally:
        await close(engine)
    return dict(
        arm=arm,
        repeat=repeat,
        step=512,
        slots=10,
        cap=cap,
        quick=quick,
        source=sha(__file__),
        inputs=sha(PROMPTS),
        meta=provenance(REPO, rev, version(arm)),
        records=rows,
    )


def run(args):
    args.out.mkdir(exist_ok=True, parents=True)
    for repeat, arm in cases(args.quick):
        dst = args.out / filename(repeat, arm)
        if dst.exists() and args.resume:
            q = json.loads(dst.read_text())
            require(
                (q["arm"], q["repeat"], q["source"], q["quick"])
                == (arm, repeat, sha(__file__), args.quick),
                "stale run",
            )
            continue
        require(not dst.exists(), "refusing to overwrite")
        temp = dst.with_suffix(".incomplete")
        key = version(arm)
        env = environment(args.trees / key, args.reference, key)
        print("Starting", dst, flush=True)
        with temp.open("x") as f:
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(HERE / "rewind.py"),
                    "record",
                    arm,
                    str(repeat),
                    str(int(args.quick)),
                ],
                env=env,
                check=True,
                stdout=f,
                timeout=1800,
            )
        obj = json.loads(temp.read_text())
        temp.rename(dst)
        for r in obj["records"]:
            if r["kind"] == "local":
                a, b = r["first"], r["again"]
                print(
                    arm,
                    r["stop"],
                    "cached",
                    b["cached"],
                    "first IDs",
                    a["ids"][0],
                    b["ids"][0],
                    "changed",
                    a["ids"] != b["ids"],
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    tasks = p.add_subparsers(dest="action", required=True)
    one = tasks.add_parser("record")
    one.add_argument("arm", choices=ARMS)
    one.add_argument("repeat", type=int, choices=(0, 1))
    one.add_argument("short", type=int, choices=(0, 1))
    study = tasks.add_parser("run")
    for arg in ("trees", "reference", "out"):
        study.add_argument("--" + arg, type=Path, required=True)
    study.add_argument("--resume", action="store_true")
    study.add_argument(
        "--quick",
        action="store_true",
        help="Only the 128-token transcript case on the PR.",
    )
    a = p.parse_args()
    if a.action == "record":
        print(
            json.dumps(
                asyncio.run(execute(a.arm, a.repeat, bool(a.short))),
                separators=(",", ":"),
                sort_keys=True,
            )
        )
    else:
        run(a)
