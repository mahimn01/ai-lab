"""Deterministic worker-step replay for attribution. No latency results."""

from __future__ import annotations

import argparse
import json
from collections import deque
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
from burst import state_hash
from design import CASES, MIB, REPO, SEEDS, SNAPSHOT, digest, render, require, sha
from engine_probe import local_model, provenance
from mlx_lm.models import cache
from mlx_lm.server_v2 import settings
from mlx_lm.server_v2.engine import core, protocol

ARMS = {
    "main": ("main", None),
    "aligned": ("revised", None),
    "without_reads": ("revised", None),
    "without_splits_or_reads": ("revised", None),
    "force_splits": ("main", "without_reads"),
    "recompute": ("main", "aligned"),
}


def replay(model, tok, cfg, seed, arm, target):
    requests, rows = render(tok, cfg, seed)
    commands = deque()
    worker = core._Worker(
        model,
        tok,
        commands=commands,
        group=None,
        config=settings.EngineConfig(
            prefill_step_size=cfg.step,
            prompt_cache_size=cfg.slots,
            prompt_cache_bytes=cfg.cap_mib * MIB,
        ),
    )
    mx.eval(model.state)
    worker.warm_up()
    store = worker._cache_store
    original_fetch = worker._fetch_cache
    original_chunk = worker._prefill_chunk
    original_start = worker._start_decode

    for r in rows:
        r.update(
            prefix=[],
            chunks=[],
            ids=[],
            cached=0,
            origin=None,
            anchor_match=None,
            stages=[],
        )
    staged = {}
    by_req = {id(req): i for i, req in enumerate(requests)}

    def fetch(req):
        i = by_req[id(req)]
        row = rows[i]
        if target is not None:
            # Recompute the skipped tokens on upstream without a cache lookup.
            # Preserve the sequence of forward shapes that created the anchor.
            recorded = target["rows"][i]
            require(recorded["prompt_hash"] == row["prompt_hash"], "request mismatch")
            length = recorded["cached"]
            layers = cache.make_prompt_cache(model)
            left = 0
            for right in recorded["prefix"]:
                require(left < right <= length, "bad prefix")
                model(mx.array(req.tokens[left:right])[None], cache=layers)
                mx.async_eval([c.state for c in layers])
                mx.clear_cache()
                left = right
            require(left == length, "prefix replay gap")
            row["prefix"] = recorded["prefix"]
        elif arm in ("without_reads", "without_splits_or_reads"):
            layers, length = cache.make_prompt_cache(model), 0
        else:
            layers, length = original_fetch(req)
        row["cached"] = length
        if length:
            fingerprint = state_hash(layers)
            row["restored"] = fingerprint
            if target is None:
                key = digest(req.tokens[:length])
                # A different split may have reached the same token prefix.
                options = staged.get(key, [])
                require(options, "hit has no observed source checkpoint")
                match = next(
                    (s for s in reversed(options) if s[1] == fingerprint), None
                )
                parent, _, history = match or options[-1]
                row.update(prefix=history, origin=parent, anchor_match=bool(match))
        return layers, length

    def chunk(gen, num_tokens):
        i = gen.handle
        r = rows[i]
        before = gen.num_prefilled
        if target is not None:
            targets = target["rows"][i]["chunks"]
            start, end = targets[len(r["chunks"])]
            require(
                start == before and 0 < end - start <= num_tokens,
                "chunk cannot be reproduced",
            )
            num_tokens = end - start
        n = original_chunk(gen, num_tokens)
        r["chunks"].append([before, gen.num_prefilled])
        return n

    def stage(gen):
        origin = gen.handle
        r = rows[origin]
        end = gen.num_prefilled
        key = digest(gen.request.tokens[:end])
        fingerprint = state_hash(gen.prompt_cache)
        history = r["prefix"] + [b for _, b in r["chunks"]] + [end]
        staged.setdefault(key, []).append((origin, fingerprint, history))
        r["stages"].append([end, fingerprint])
        save(gen)

    def start(gen):
        rows[gen.handle]["before_decode"] = state_hash(gen.prompt_cache)
        return original_start(gen)

    steps = []
    submitted = 0
    finished = 0
    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(worker, "_fetch_cache", fetch))
            stack.enter_context(patch.object(worker, "_prefill_chunk", chunk))
            stack.enter_context(patch.object(worker, "_start_decode", start))
            if arm == "without_splits_or_reads":
                stack.enter_context(
                    patch.object(core, "_next_anchor", lambda *a, **kw: None)
                )
            if arm == "aligned":
                save = worker._stage_anchor
                stack.enter_context(patch.object(worker, "_stage_anchor", stage))
            while finished < cfg.count or not worker._is_idle:
                arrivals = []
                while submitted < cfg.count and submitted - finished < cfg.clients:
                    i = submitted
                    commands.append(
                        core._Submit(
                            handle=i, request=requests[i], max_tokens=rows[i]["limit"]
                        )
                    )
                    arrivals.append(i)
                    submitted += 1
                events, _idle, closed = worker.advance()
                require(not closed, "unexpected close")
                emitted = []
                for h, event in events:
                    if isinstance(event, protocol.TokensEvent):
                        rows[h]["ids"].extend(event.token_ids)
                        emitted.append(h)
                    elif isinstance(event, protocol.FinishedEvent):
                        rows[h]["reason"] = event.reason.value
                        require(
                            event.usage.cached_tokens == rows[h]["cached"],
                            "cache accounting",
                        )
                        finished += 1
                    else:
                        raise TypeError(event)
                steps.append([arrivals, emitted])
                require(
                    len(steps) < 10000 and store.nbytes <= store.max_bytes, "step bound"
                )
            require(not worker._generations and not worker._waiting, "worker not empty")
        store.trim_to(n_sequences=0)
        require(store.nbytes == len(store) == 0, "cache not empty")
    finally:
        worker.shut_down(core.EngineStatus.CLOSED)
    return {"rows": rows, "steps": steps, "drained": True}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=ARMS)
    cli.add_argument("case", choices=["mixed", "unique", "pressure", "serial", "wide"])
    cli.add_argument("folder", type=Path)
    cli.add_argument("--block", type=int, default=0)
    args = cli.parse_args()
    variant, parent = ARMS[args.arm]
    target = (
        json.loads((args.folder / f"{parent}.json").read_text()) if parent else None
    )
    cfg = CASES[args.case]
    model, tok, rev = local_model(REPO, SNAPSHOT)
    run = replay(model, tok, cfg, SEEDS[args.block], args.arm, target)
    import burst

    run.update(
        arm=args.arm,
        case=args.case,
        block=args.block,
        meta=provenance(REPO, rev, variant),
        source=sha(__file__),
        burst=sha(burst.__file__),
        design=sha(Path(__file__).with_name("design.py")),
    )
    print(json.dumps(run, allow_nan=False, separators=(",", ":"), sort_keys=True))


if __name__ == "__main__":
    main()
