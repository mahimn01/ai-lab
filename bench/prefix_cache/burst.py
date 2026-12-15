"""Separate prefill chunking from reuse in three simultaneous requests.

Run against one prepared MLX-LM source tree. Tracing is intentionally intrusive.
These experiments check correctness and do not report latency.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import itertools
import json
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
from engine_probe import (
    close,
    drain,
    idle,
    local_model,
    measure,
    provenance,
    request,
    start,
    store_stats,
)
from matrix import MODELS
from mlx_lm.models.cache import ArraysCache, KVCache
from mlx_lm.server_v2.engine import core
from workloads import common_length, digest, document

QUESTIONS = (
    " Which measurements did the service record? Give three numbered points.",
    " Explain why checkpointing could fail to save time, with a concrete example.",
    " Write pseudocode for a cache that keeps one entry. Use descriptive names.",
)
PRIME = " Summarize the report in ten words."
PREFIX = 2048
LIMIT = 48


def emit(**fields):
    print(json.dumps(fields, sort_keys=True, allow_nan=False), flush=True)


async def collect(engine, handle, tokens):
    ids = []
    async for update in engine.updates(handle):
        for event in update.events:
            ids.extend(event.token_ids)
        end = update.end
        if end is not None:
            u = end.usage
            assert u.prompt_tokens == len(tokens)
            assert 0 <= u.cached_tokens < len(tokens)
            assert 0 < len(ids) <= LIMIT
            return {
                "prompt_digest": digest(tokens),
                "cached": u.cached_tokens,
                "reason": end.reason.value,
                "output": ids,
                "n": len(tokens),
            }
    raise AssertionError("missing end event")


def state_hash(layers):
    """Hash the valid KV region, array states and metadata before the first decode."""
    sig = hashlib.sha256()

    def visit(node):
        if isinstance(node, mx.array):
            sig.update(f"{node.dtype}{node.shape}".encode())
            # A contiguous byte view also supports bfloat16.
            raw = mx.contiguous(node).view(mx.uint8)
            mx.eval(raw)
            sig.update(memoryview(raw))
        elif isinstance(node, (list, tuple)):
            sig.update(b"[")
            for value in node:
                visit(value)
            sig.update(b"]")
        elif node is None or isinstance(node, int):
            sig.update(repr(node).encode())
        else:
            raise TypeError(type(node))

    for layer in layers:
        sig.update(type(layer).__name__.encode())
        if isinstance(layer, KVCache):
            visit((layer.offset, layer.keys_and_values()))
        elif isinstance(layer, ArraysCache):
            visit(layer.state)
        else:
            raise TypeError(type(layer))
    return sig.hexdigest()


def set_controls(patches, worker, arm):
    # These interventions affect only the worker in this process.
    if arm.endswith("_no_reads"):

        def miss(model, tokens):
            return None, tokens

        patches.enter_context(
            patch.object(worker._cache_store, "fetch_nearest_cache", miss)
        )
    if arm == "force_split_no_reads":
        chunk_end = core._chunk_end

        def split(start, **kwargs):
            end = chunk_end(start, **kwargs)
            return PREFIX if start < PREFIX < end else end

        patches.enter_context(patch.object(core, "_chunk_end", split))
    if arm == "skip_split_no_reads":
        patches.enter_context(patch.object(core, "_next_anchor", lambda *a, **kw: None))


async def burst(engine, prompts, arm):
    await idle(engine)
    schedule = []
    worker = engine._worker
    decoder = worker._decoding
    original = decoder.decode
    prefill = worker._prefill_chunk
    begin = worker._start_decode
    traces = {}
    states = {}

    def trace_batch():
        count = len(decoder._generations)
        if count:
            schedule.append(count)
        return original()

    def trace_input(generation, num_tokens):
        start_pos = generation.num_prefilled
        done = prefill(generation, num_tokens)
        traces.setdefault(generation.handle, []).append(
            [start_pos, generation.num_prefilled]
        )
        return done

    def trace_state(generation):
        states[generation.handle] = state_hash(generation.prompt_cache)
        return begin(generation)

    before = store_stats(engine)
    with ExitStack() as patches:
        set_controls(patches, worker, arm)
        patches.enter_context(patch.object(decoder, "decode", trace_batch))
        patches.enter_context(patch.object(worker, "_prefill_chunk", trace_input))
        patches.enter_context(patch.object(worker, "_start_decode", trace_state))
        handles = [engine.submit(request(tokens, LIMIT)) for tokens in prompts]
        async with asyncio.timeout(150):
            data = await asyncio.gather(
                *(collect(engine, h, t) for h, t in zip(handles, prompts, strict=True))
            )
            await idle(engine)
    if max(schedule) != len(prompts):
        raise AssertionError("expected joint decoding")
    for row, handle in zip(data, handles, strict=True):
        row.update(prefill=traces[handle], state=states[handle])
    compressed = [[m, len(list(group))] for m, group in itertools.groupby(schedule)]
    return {
        "rows": data,
        "batch_size_steps": compressed,
        "before": before,
        "after": store_stats(engine),
    }


async def main(variant):
    repo, rev = MODELS["4b"]
    model, tok, ref = local_model(repo, rev)
    emit(
        kind="metadata",
        source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        **provenance(repo, ref, variant),
    )
    doc = document(tok, PREFIX)

    def prompt(question):
        return doc + tok.encode(question, add_special_tokens=False)

    primer = prompt(PRIME)
    prompts = list(map(prompt, QUESTIONS))
    if any(common_length(primer, p) != PREFIX for p in prompts):
        raise AssertionError("tokenizer changed the shared prefix")
    for step in (512, 8192):
        engine = await start(model, tok, step=step)
        try:
            arms = ["empty", "primed", "empty_again"]
            if step == 8192:
                if variant == "main":
                    arms.append("force_split_no_reads")
                else:
                    arms.extend(["normal_no_reads", "skip_split_no_reads"])
            for arm in arms:
                drain(engine)
                if arm == "primed":
                    prime = await measure(engine, request(primer, 1))
                    if prime["cached"] != 0:
                        raise AssertionError("primer was not cold")
                response = await burst(engine, prompts, arm)
                emit(kind="burst", step=step, arm=arm, **response)
        finally:
            await close(engine)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("variant", choices=("main", "revised"))
    asyncio.run(main(cli.parse_args().variant))
