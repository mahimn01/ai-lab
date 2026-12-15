"""Replay the concurrency test without creating additional prefill splits."""

import asyncio
import hashlib
from pathlib import Path

import burst
from engine_probe import close, drain, local_model, measure, provenance, request, start
from matrix import MODELS
from workloads import document


async def run():
    repo, rev = MODELS["4b"]
    model, tok, ref = local_model(repo, rev)
    burst.emit(
        kind="metadata",
        source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        burst=hashlib.sha256(Path(burst.__file__).read_bytes()).hexdigest(),
        **provenance(repo, ref, "natural"),
    )
    doc = document(tok, burst.PREFIX)

    def prompt(question):
        return doc + tok.encode(question, add_special_tokens=False)

    prompts = list(map(prompt, burst.QUESTIONS))
    for step in (512, 8192):
        engine = await start(model, tok, step=step)
        try:
            for arm in ("empty", "primed"):
                drain(engine)
                if arm == "primed":
                    prime = await measure(engine, request(prompt(burst.PRIME), 1))
                    if prime["cached"] != 0:
                        raise AssertionError("primer was not cold")
                rows = await burst.burst(engine, prompts, arm)
                burst.emit(kind="burst", step=step, arm=arm, **rows)
        finally:
            await close(engine)


if __name__ == "__main__":
    asyncio.run(run())
