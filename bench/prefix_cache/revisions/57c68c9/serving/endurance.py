"""Held-out slot experiment after the short M5 capacity sweep.

Freeze the byte budget at 3072 MiB. Vary slots within each engine and use
new report seeds. Observe active and allocator cache memory at every insert.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

from design import CASES, HERE, REPO, SNAPSHOT, code_hashes, require, sha
from diagnose import run

SEEDS = (315, 831)
SLOTS = (10, 20)
N = 144


def jobs():
    order = ((10, "main"), (10, "revised"), (20, "revised"), (20, "main"))
    for b in range(2):
        for slots, v in order[::-1] if b else order:
            yield b, slots, v


def config(slots):
    return dataclasses.replace(
        CASES["mixed"], name=f"sequence-{slots}", count=N, slots=slots
    )


def filename(block, slots, variant):
    return f"sequence-{slots}-{block}-{variant}.json"


async def execute(block, slots, variant):
    import drive
    import mlx.core as mx
    from engine_probe import local_model, provenance

    model, tok, rev = local_model(REPO, SNAPSHOT)
    cfg = config(slots)
    seed = SEEDS[block]
    memory = []

    class Timeline(list):
        def __init__(self):
            super().__init__()
            self.origin = time.perf_counter_ns()

        def append(self, item):
            super().append(item)
            memory.append(
                [
                    time.perf_counter_ns() - self.origin,
                    mx.get_active_memory(),
                    mx.get_cache_memory(),
                ]
            )

    class WithMemory(drive.Trace):
        def __init__(self, engine, stack):
            super().__init__(engine, stack)
            self.timeline = Timeline()

    with patch.object(drive, "Trace", WithMemory):
        data = await drive.measure(model, tok, cfg, seed)
    require(len(memory) == len(data["cache"]), "insertion count")
    return {
        "case": cfg.name,
        "block": block,
        "seed": seed,
        "variant": variant,
        "config": dataclasses.asdict(cfg),
        "meta": provenance(REPO, rev, variant),
        "source": sha(__file__),
        "scripts": code_hashes(),
        "memory": memory,
        **data,
    }


def main():
    if len(sys.argv) == 5 and sys.argv[1] == "--worker":
        data = asyncio.run(execute(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]))
        print(json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")))
        return
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trees", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    opts = p.parse_args()
    for b, slots, v in jobs():
        run(
            opts,
            v,
            opts.out / filename(b, slots, v),
            [HERE / "endurance.py", "--worker", str(b), str(slots), v],
        )


if __name__ == "__main__":
    main()
