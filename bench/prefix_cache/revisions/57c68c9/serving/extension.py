"""Exploratory load tests. Keep the primary closed-loop experiment frozen."""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import sys
from contextlib import ExitStack
from pathlib import Path

from design import (
    CASES,
    HERE,
    MIB,
    REPO,
    SEEDS,
    SNAPSHOT,
    code_hashes,
    render,
    require,
    sha,
)
from diagnose import run

# Offered rates bracket the two M5 Pro completion rates observed on mixed traffic.
RATES = (0.6, 1.2, 1.8)
# Relative gaps in tenths of the usual period. The eight gaps sum to eight periods.
GAPS = (4, 4, 15, 17, 2, 3, 20, 15)
EXTRA_SEEDS = (101, 227)
# Reuse primary prompts for the capacity controls.
CAPS = (
    (768, 10),
    (1024, 10),
    (1280, 10),
    (1536, 10),
    (1792, 10),
    (2048, 10),
    (3072, 2),
    (3072, 4),
    (3072, 6),
    (3072, 20),
)


def jobs(plan):
    for block in range(2):
        if plan == "capacity":
            for cap, slots in reversed(CAPS) if block else CAPS:
                yield f"cap-{cap}-{slots}", block, "revised"
        elif plan == "rates":
            for rate in reversed(RATES) if block else RATES:
                order = ("main", "revised")
                if (block + RATES.index(rate)) % 2:
                    order = order[::-1]
                for variant in order:
                    yield f"rate-{rate}", block, variant
        else:
            raise ValueError(plan)


def configuration(name, block):
    cfg = CASES["mixed"]
    if name.startswith("cap-"):
        _, cap, slots = name.split("-")
        return (
            dataclasses.replace(cfg, name=name, cap_mib=int(cap), slots=int(slots)),
            SEEDS[block],
            None,
        )
    if name.startswith("rate-"):
        rate = float(name.split("-")[1])
        require(rate in RATES, "invalid rate")
        return (
            dataclasses.replace(cfg, name=name, clients=cfg.count),
            EXTRA_SEEDS[block],
            rate,
        )
    raise ValueError(name)


def due(i, rate):
    return round(sum(GAPS[k % len(GAPS)] for k in range(i)) * 1e9 / (10 * rate))


async def offered(model, tok, cfg, seed, rate):
    import mlx.core as mx
    from drive import Trace, client, clock
    from engine_probe import close, drain, idle, measure, start, store_stats

    prompts, rows = render(tok, cfg, seed)
    engine = await start(
        model, tok, cap=cfg.cap_mib * MIB, slots=cfg.slots, step=cfg.step
    )
    try:
        await measure(engine, prompts[3])
        await measure(engine, prompts[0])
        drain(engine)
        before = store_stats(engine)

        async def deliver(i, row, prompt):
            at = row["due_ns"] = due(i, rate)
            while (delay := t0 + at - clock()) > 0:
                await asyncio.sleep(delay / 1e9)
            await client(engine, [(row, prompt)], i, t0)

        with ExitStack() as stack:
            trace = Trace(engine, stack)
            mx.reset_peak_memory()
            t0 = clock()
            async with asyncio.timeout(1200):
                await asyncio.gather(
                    *(
                        deliver(i, row, req)
                        for i, (row, req) in enumerate(zip(rows, prompts, strict=True))
                    )
                )
                await idle(engine)
            idle_ns = clock() - t0
            peak = mx.get_peak_memory()
            after = store_stats(engine)
        require(
            not engine._queues and not engine._open and not engine._commands,
            "pending requests",
        )
        for row in rows:
            h = row["handle"]
            row.update(chunks=trace.chunks[h], batches=trace.batch_rows[h])
        drain(engine)
        drained = store_stats(engine)
        return {
            "rows": rows,
            "wall_ns": max(r["end_ns"] for r in rows),
            "idle_ns": idle_ns,
            "cache": trace.timeline,
            "evictions": trace.evictions,
            "batch_hist": trace.batches,
            "peak": peak,
            "before": before,
            "after": after,
            "drained": not any(drained[k] for k in ("entries", "stored", "optional")),
        }
    finally:
        await close(engine)


async def execute(name, block, variant):
    from drive import measure
    from engine_probe import local_model, provenance

    cfg, seed, rate = configuration(name, block)
    model, tok, ref = local_model(REPO, SNAPSHOT)
    meta = provenance(REPO, ref, variant)
    data = (
        await offered(model, tok, cfg, seed, rate)
        if rate
        else await measure(model, tok, cfg, seed)
    )
    result = dict(
        case=name,
        variant=variant,
        block=block,
        config=dataclasses.asdict(cfg),
        seed=seed,
        source=sha(__file__),
        scripts=code_hashes(),
        meta=meta,
        rate=rate,
        **data,
    )
    print(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False))


def main():
    if len(sys.argv) == 5 and sys.argv[1] == "--worker":
        asyncio.run(execute(sys.argv[2], int(sys.argv[3]), sys.argv[4]))
        return
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trees", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--plan", choices=["capacity", "rates"], required=True)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    for name, block, variant in jobs(args.plan):
        run(
            args,
            variant,
            args.out / (f"{name}-{block}-{variant}.json"),
            [HERE / "extension.py", "--worker", name, str(block), variant],
        )


if __name__ == "__main__":
    main()
