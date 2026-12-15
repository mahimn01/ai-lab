"""Run one isolated MLX-LM checkout. Writes JSONL to stdout, one case at a time."""

import argparse
import asyncio
import json
import random
import sys

from engine_probe import close, drain, local_model, measure, provenance, request, start
from mlx_lm.server_v2 import settings
from mlx_lm.server_v2.chat import rendering
from workloads import chat_pair, common_length, document, pair


def emit(**values):
    print(json.dumps(values, sort_keys=True), flush=True)


async def pressure(model, tok, args):
    # The longest entry under test excludes the token used to start decoding.
    ids = document(tok, args.size + 1)
    req = request(ids, 1)
    engine = await start(model, tok, slots=1, step=args.step)
    try:
        calibrate = await measure(engine, req)
    finally:
        await close(engine)
    use = calibrate["after"]
    cap = args.cap if args.cap is not None else use["stored"] - use["optional"]
    emit(kind="calibration", cap=cap, calibration=calibrate)
    if cap <= 0:
        raise ValueError("Expected a positive byte budget")
    deltas = [0] if args.only_exact else [-1, 0, 1, args.slack]
    for delta in deltas:
        engine = await start(model, tok, cap=cap + delta, slots=1, step=args.step)
        try:
            for trial in range(args.repeats):
                drain(engine)
                initial = await measure(engine, req)
                repeat = await measure(engine, req)
                if (
                    initial["cached"] != 0
                    or initial["prompt_hash"] != repeat["prompt_hash"]
                ):
                    raise AssertionError("Pressure inputs or initial cache changed")
                exact = (
                    initial["ids"] == repeat["ids"]
                    and initial["reason"] == repeat["reason"]
                )
                emit(
                    kind="pressure",
                    trial=trial,
                    cap=cap + delta,
                    delta=delta,
                    prefill=initial,
                    warm=repeat,
                    exact=exact,
                )
                if not exact and args.strict:
                    raise AssertionError("Pressure output mismatch")
        finally:
            await close(engine)


def cases(tok, args):
    for name in args.cases.split(","):
        if name == "chat":
            params = settings.GenerationParams(max_tokens=args.tokens, temperature=0.0)
            a, b = [
                rendering.from_messages(tok, msg, params=params)
                for msg in chat_pair(tok, args.size)
            ]
        elif name == "same":
            a = b = request(document(tok, args.size), args.tokens)
        elif name == "cancel":
            x, y = pair(tok, args.size)
            a, b = request(x, 128), request(y, args.tokens)
        elif name == "cut":
            # The lookup excludes the last decode token and ends on a boundary.
            x, y = pair(tok, args.size)
            a, b = request(x, args.tokens), request(y[: args.size + 1], args.tokens)
        else:
            if name.startswith("edit"):
                n = int(name[4:])
                x, y = pair(tok, n, length=args.size)
            else:
                x, y = pair(tok, int(name))
            a, b = request(x, args.tokens), request(y, args.tokens)
        yield name, a, b


async def workload(model, tok, args):
    engine = await start(
        model,
        tok,
        cap=args.cap if args.cap is not None else 2**63,
        slots=args.slots,
        step=args.step,
    )
    failures = 0
    try:
        tests = list(cases(tok, args))
        for trial in range(args.repeats):
            order = list(tests)
            random.Random(args.seed + trial).shuffle(order)
            for name, a, b in order:
                # Alternate which cache condition runs first to limit order bias.
                drain(engine)
                if trial % 2 == 0:
                    cold = await measure(engine, b)
                    drain(engine)
                first = await measure(engine, a, cancel=name == "cancel")
                warm = await measure(engine, b)
                if trial % 2 == 1:
                    drain(engine)
                    cold = await measure(engine, b)
                shared = common_length(a.tokens, b.tokens)
                exact = warm["ids"] == cold["ids"] and warm["reason"] == cold["reason"]
                if not exact or (name == "cancel" and first["reason"] != "cancelled"):
                    failures += 1
                if warm["cached"] > shared or first["cached"] or cold["cached"]:
                    raise AssertionError(
                        (name, shared, warm["cached"], first["cached"], cold["cached"])
                    )
                emit(
                    kind="workload",
                    case=name,
                    trial=trial,
                    shared=shared,
                    exact=exact,
                    prefill=first,
                    warm=warm,
                    cold=cold,
                )
    finally:
        await close(engine)
    if failures:
        print(f"Inspect {failures} mismatched cases", file=sys.stderr)
        if args.strict:
            raise SystemExit(1)


async def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="mlx-community/Qwen3.5-4B-4bit")
    p.add_argument("--revision", default=None)
    p.add_argument("--variant", required=True)
    p.add_argument("--size", type=int, default=4096)
    p.add_argument("--cap", type=int)
    p.add_argument("--slots", type=int, default=10)
    p.add_argument("--step", type=int, default=512)
    p.add_argument("--tokens", type=int, default=8)
    p.add_argument("--pressure", action="store_true")
    p.add_argument("--only-exact", action="store_true")
    p.add_argument(
        "--slack",
        type=int,
        default=51511296,
        help="Extra budget for a snapshot in the last pressure case, in bytes",
    )
    p.add_argument("--strict", action="store_true")
    p.add_argument("--seed", type=int, default=2054)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument(
        "--cases", default="same,edit0,edit1024,2047,2048,2049,4096,cut,chat,cancel"
    )
    args = p.parse_args()
    if args.repeats < 1 or args.tokens < 1 or args.size < 1:
        p.error("repeats, tokens and size must be positive")
    if (
        args.step < 1
        or args.slots < 0
        or args.slack < 2
        or (args.cap is not None and args.cap < 0)
    ):
        p.error("invalid prefill step, slots, slack or byte cap")
    if args.pressure:
        args.slots, args.tokens, args.cases = 1, 1, None
    model, tokenizer, revision = local_model(args.model, args.revision)
    emit(
        kind="metadata",
        args=vars(args),
        **provenance(args.model, revision, args.variant),
    )
    if args.pressure:
        await pressure(model, tokenizer, args)
    else:
        await workload(model, tokenizer, args)


if __name__ == "__main__":
    asyncio.run(main())
