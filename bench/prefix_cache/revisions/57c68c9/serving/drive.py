"""One timed, closed-loop, in-process MLX-LM serving trace with no model changes."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import sys
import time
from collections import Counter
from contextlib import ExitStack
from unittest.mock import patch

import mlx.core as mx
from design import (
    CASES,
    MIB,
    REPO,
    SEEDS,
    SNAPSHOT,
    SOURCE,
    code_hashes,
    render,
    require,
)
from engine_probe import close, drain, idle, local_model, provenance, start, store_stats

clock = time.perf_counter_ns


class Trace:
    """Record integer counters on the worker. Never wait for the GPU in a hook."""

    def __init__(self, engine, stack):
        self.batches = Counter()
        self.evictions = 0
        self.timeline = []
        self.chunks = {}
        self.batch_rows = {}
        worker = engine._worker
        store = worker._cache_store
        decoder = worker._decoding
        pop = store._lru.pop
        insert = store.insert_cache
        decode = decoder.decode
        prefill = worker._prefill_chunk

        def track_pop():
            item = pop()
            self.evictions += 1
            return item

        def track_insert(*args, **kwargs):
            result = insert(*args, **kwargs)
            n = store.nbytes
            optional = n - sum(store._n_bytes_by_type.values())
            require(
                0 <= optional <= n <= store.max_bytes and len(store) <= store.max_size,
                "cache cap",
            )
            self.timeline.append([n, optional, len(store), self.evictions])
            return result

        def track_prefill(gen, num_tokens):
            pos = gen.num_prefilled
            n = prefill(gen, num_tokens)
            self.chunks.setdefault(gen.handle, []).append(
                [pos, gen.num_prefilled, num_tokens]
            )
            return n

        def track_decode():
            output = decode()
            if output:
                self.batches[len(output)] += 1
                for gen, _, _ in output:
                    self.batch_rows.setdefault(gen.handle, []).append(len(output))
            return output

        for obj, attr, fn in (
            (store._lru, "pop", track_pop),
            (store, "insert_cache", track_insert),
            (worker, "_prefill_chunk", track_prefill),
            (decoder, "decode", track_decode),
        ):
            stack.enter_context(patch.object(obj, attr, fn))


async def client(engine, queue, client_id, t0):
    for row, request in queue:
        ids = []
        ticks = []
        cancel_at = None
        start_ns = clock()
        handle = engine.submit(request)
        row.update(client=client_id, handle=handle, submit_ns=start_ns - t0)
        done = None
        async for update in engine.updates(handle):
            now = clock() - t0
            for event in update.events:
                ids.extend(event.token_ids)
                ticks.extend([now] * len(event.token_ids))
            if update.end is not None:
                done = update.end
                finish = now
            elif (
                row["cancel_after"]
                and len(ids) >= row["cancel_after"]
                and cancel_at is None
            ):
                cancel_at = clock() - t0
                engine.cancel(handle)
        require(done is not None and ticks, "missing streamed completion")
        u = done.usage
        require(
            u.prompt_tokens == row["n"] and u.completion_tokens == len(ids), "usage"
        )
        require(0 <= u.cached_tokens <= row["shared"], "impossible cache length")
        require(
            (done.reason.value == "cancelled") == bool(row["cancel_after"]),
            "cancellation",
        )
        row.update(
            ids=ids,
            ticks_ns=ticks,
            end_ns=finish,
            cancel_ns=cancel_at,
            reason=done.reason.value,
            cached=u.cached_tokens,
        )


async def measure(model, tok, cfg, seed):
    prompts, rows = render(tok, cfg, seed)
    engine = await start(
        model, tok, cap=cfg.cap_mib * MIB, slots=cfg.slots, step=cfg.step
    )
    try:
        # Warm the same short and long paths in every process. Start measurement empty.
        import engine_probe

        await engine_probe.measure(engine, prompts[3])
        await engine_probe.measure(engine, prompts[0])
        drain(engine)
        before = store_stats(engine)
        queue = iter(zip(rows, prompts, strict=True))
        with ExitStack() as stack:
            trace = Trace(engine, stack)
            mx.reset_peak_memory()
            t0 = clock()
            async with asyncio.timeout(1200):
                await asyncio.gather(
                    *(client(engine, queue, i, t0) for i in range(cfg.clients))
                )
                await idle(engine)
            idle_ns = clock() - t0
            peak = mx.get_peak_memory()
            after = store_stats(engine)
        require(
            not engine._queues and not engine._open and not engine._commands,
            "orphan request",
        )
        for row in rows:
            h = row["handle"]
            row.update(chunks=trace.chunks.get(h, []), batches=trace.batch_rows[h])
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


async def main(name, block, variant):
    cfg, seed = CASES[name], SEEDS[block]
    model, tok, ref = local_model(REPO, SNAPSHOT)
    meta = provenance(REPO, ref, variant)
    require(ref == SNAPSHOT, "wrong model revision")
    for path, digest in meta["code"].items():
        require(
            SOURCE["files"][variant]["mlx_lm/" + path] == digest, "wrong MLX-LM source"
        )
    trial = await measure(model, tok, cfg, seed)
    return dict(
        case=name,
        block=block,
        variant=variant,
        seed=seed,
        config=dataclasses.asdict(cfg),
        meta=meta,
        scripts=code_hashes(),
        **trial,
    )


if __name__ == "__main__":
    result = asyncio.run(main(sys.argv[1], int(sys.argv[2]), sys.argv[3]))
    print(json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":")))
