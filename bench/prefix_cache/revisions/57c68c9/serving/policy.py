"""Compare the PR with two ways to avoid adding prefill calls. Local controls only."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
from pathlib import Path
from unittest.mock import patch

from design import CASES, REPO, SEEDS, SNAPSHOT, code_hashes, require, sha
from drive import measure as trace
from engine_probe import close, drain, local_model, measure, provenance, request, start
from mlx_lm.server_v2.engine import core
from workloads import pair

POLICIES = ("aligned", "before", "after")


def eligible(kind, start, end, step, prompt_end, covered, stride):
    if end >= prompt_end or any(0 <= end - v < stride // 4 for v in covered):
        return False
    if kind == "after":
        return start // stride != end // stride
    # At the last natural chunk end before a stride boundary, the next
    # ordinary step would land past it. Exact multiples also qualify.
    edge = ((end + stride - 1) // stride) * stride
    return edge < prompt_end and edge - end < min(step, stride) and end >= stride // 4


@contextlib.contextmanager
def installed(policy):
    if policy == "aligned":
        yield
        return
    chunk = core._Worker._prefill_chunk

    def no_split(self, generation, num_tokens):
        pos = generation.num_prefilled
        n = chunk(self, generation, num_tokens)
        if (
            self._trimmable
            or not self._config.prompt_cache_size
            or not self._config.prompt_cache_bytes
        ):
            return n
        checks = core._checkpoints_to_store(generation.request, trimmable=False)
        covered = [p for p, _ in checks]
        if generation.num_cached:
            covered.append(generation.num_cached)
        if generation.anchors:
            covered.append(generation.anchors[-1][0])
        if eligible(
            policy,
            pos,
            generation.num_prefilled,
            self._config.prefill_step_size,
            len(generation.request.tokens) - 1,
            covered,
            core._ANCHOR_STRIDE,
        ):
            self._stage_anchor(generation)
        return n

    with (
        patch.object(core, "_next_anchor", lambda *a, **kw: None),
        patch.object(core._Worker, "_prefill_chunk", no_split),
    ):
        yield


async def boundaries(model, tok, step):
    left, right = pair(tok, 4096)
    engine = await start(model, tok, step=step)
    try:
        prefilled = []
        chunk = engine._worker._prefill_chunk

        def record(gen, num_tokens):
            n = chunk(gen, num_tokens)
            prefilled.append(gen.num_prefilled)
            return n

        with patch.object(engine._worker, "_prefill_chunk", record):
            prime = await measure(engine, request(left, 1))
        warm = await measure(engine, request(right, 32))
        drain(engine)
        cold = await measure(engine, request(right, 32))
        require(not prime["cached"] and not cold["cached"], "unexpected warmup")
        return {"step": step, "prime_ends": prefilled, "warm": warm, "cold": cold}
    finally:
        await close(engine)


async def run(policy, case, block):
    model, tok, ref = local_model(REPO, SNAPSHOT)
    meta = provenance(REPO, ref, "revised")
    with installed(policy):
        if case == "boundaries":
            data = {
                "trials": [await boundaries(model, tok, s) for s in (384, 512, 8192)]
            }
        else:
            import dataclasses

            cfg = CASES[case]
            data = await trace(model, tok, cfg, SEEDS[block])
            data.update(config=dataclasses.asdict(cfg), seed=SEEDS[block])
    data.update(
        policy=policy,
        case=case,
        block=block,
        variant="revised",
        meta=meta,
        source=sha(Path(__file__)),
        scripts=code_hashes(),
    )
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("policy", choices=POLICIES)
    cli.add_argument("case", choices=("boundaries", "mixed", "unique", "pressure"))
    cli.add_argument("block", type=int)
    args = cli.parse_args()
    print(
        json.dumps(
            asyncio.run(run(args.policy, args.case, args.block)),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )
