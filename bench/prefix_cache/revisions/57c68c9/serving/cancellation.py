"""Reproduce cancellations at specific request phases using the public Engine.cancel."""

from __future__ import annotations

import argparse
import asyncio
import json
import threading
from unittest.mock import patch

from design import MIB, REPO, SNAPSHOT, require, sha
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
from workloads import common_length, digest, document

CASES = ("waiting", "prefill_continue", "prefill_branch", "decode_branch")


async def receive(engine, handle):
    ids = []
    end = None
    async for update in engine.updates(handle):
        for event in update.events:
            ids.extend(event.token_ids)
        if update.end is not None:
            end = update.end
    require(end is not None and len(ids) == end.usage.completion_tokens, "end event")
    return {
        "ids": ids,
        "reason": end.reason.value,
        "cached": end.usage.cached_tokens,
        "n": end.usage.prompt_tokens,
    }


async def trial(engine, tok, case):
    drain(engine)
    worker = engine._worker
    loop = asyncio.get_running_loop()
    phase = case.split("_")[0]
    doc = document(tok, 4096)

    def encode(t):
        return list(tok.encode(t, add_special_tokens=False))

    first = doc + encode(" Explain the block policy in the report, in four sentences.")
    size = 2200 if case == "prefill_branch" else 4096
    second = doc[:size] + encode(" What does the diagnostic run record? Explain.")
    peer = encode("List the days of the week in a repeating sequence.\n" * 100)[:513]
    require(len(peer) == 513 and common_length(peer, first) == 0, "independent peer")
    require(common_length(first, second) == size, "unexpected prefix")
    signal = threading.Event()
    observed = {}
    advance = worker.advance

    def cancel():
        engine.cancel(target)
        signal.set()

    def barrier():
        result = advance()
        if not signal.is_set() and (gen := worker._generations.get(target)) is not None:
            reached = (phase == "prefill" and gen.num_prefilled == 2560) or (
                phase == "decode" and gen.num_generated == 4
            )
            if reached:
                observed.update(
                    prefilled=gen.num_prefilled, generated=gen.num_generated
                )
                loop.call_soon_threadsafe(cancel)
                # Only the diagnostic worker waits. The next step must see the cancel.
                if not signal.wait(10):
                    raise TimeoutError("event loop failed to cancel")
        return result

    with patch.object(worker, "advance", barrier):
        other = engine.submit(request(peer, 40))
        target = engine.submit(request(first, 48))
        if phase == "waiting":
            observed.update(prefilled=0, generated=0)
            cancel()
        async with asyncio.timeout(300):
            live, cancelled = await asyncio.gather(
                receive(engine, other), receive(engine, target)
            )
            await idle(engine)
    require(signal.is_set() and cancelled["reason"] == "cancelled", "missed cancel")
    require(live["reason"] != "cancelled" and live["ids"], "affected sibling")
    require(len(cancelled["ids"]) == observed["generated"], "extra output after cancel")
    require(
        not engine._queues and not engine._open and not engine._commands,
        "undrained queue",
    )
    before = store_stats(engine)
    resumed = await measure(engine, request(second, 32))
    drain(engine)
    cold = await measure(engine, request(second, 32))
    drain(engine)
    require(
        resumed["cached"] <= min(size, observed["prefilled"]) and cold["cached"] == 0,
        "impossible reuse",
    )

    def output(row):
        return {k: row[k] for k in ("ids", "reason", "cached", "n", "prompt_hash")}

    return {
        "case": case,
        "shared": size,
        "cancelled_prompt": digest(first),
        "peer_prompt": digest(peer),
        "at": observed,
        "other": live,
        "cancelled": cancelled,
        "before": before,
        "resumed": output(resumed),
        "cold": output(cold),
        "drained": store_stats(engine),
    }


async def run(variant):
    model, tok, ref = local_model(REPO, SNAPSHOT)
    result = {
        "source": sha(__file__),
        "meta": provenance(REPO, ref, variant),
        "trials": [],
    }
    for cap in (3072, 512):
        engine = await start(model, tok, cap=cap * MIB, slots=10, step=512)
        try:
            for case in CASES:
                trial_data = await trial(engine, tok, case)
                trial_data["cap_mib"] = cap
                result["trials"].append(trial_data)
        finally:
            await close(engine)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=["main", "revised"])
    print(
        json.dumps(
            asyncio.run(run(parser.parse_args().variant)),
            sort_keys=True,
            allow_nan=False,
        )
    )
