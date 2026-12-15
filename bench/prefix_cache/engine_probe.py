"""Minimal instrumented adapter for the MLX-LM v2 engine, local execution only."""

import asyncio
import gc
import hashlib
import importlib.metadata
import os
import platform
import time
from pathlib import Path

import mlx.core as mx
import mlx_lm
from mlx_lm.server_v2 import settings
from mlx_lm.server_v2.engine import core, protocol
from workloads import digest

SOURCE = [
    "models/cache.py",
    "server_v2/engine/core.py",
    "server_v2/engine/generations.py",
]


def provenance(model, ref, variant):
    root = Path(mlx_lm.__file__).resolve().parent
    expected = os.getenv("PREFIX_STUDY_TREE")
    if expected and root.parent != Path(expected).resolve():
        raise RuntimeError("MLX-LM was imported from the wrong source tree")
    harness = Path(__file__).resolve().parent
    return {
        "model": model,
        "snapshot": ref,
        "variant": variant,
        "mlx": mx.__version__,
        "python": platform.python_version(),
        "os": platform.mac_ver()[0],
        "transformers": importlib.metadata.version("transformers"),
        "hardware": mx.device_info()["device_name"],
        "ram": mx.device_info()["memory_size"],
        "code": {
            p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in SOURCE
        },
        "harness": {
            p: hashlib.sha256((harness / p).read_bytes()).hexdigest()
            for p in ("engine_probe.py", "workloads.py", "run.py", "matrix.py")
        },
    }


def request(tokens, count=8):
    params = settings.GenerationParams(max_tokens=count, temperature=0.0)
    return protocol.Request(tokens, params=params)


def store_stats(engine):
    store = engine._worker._cache_store
    by_type = store.stats_by_type()
    total = store.nbytes
    state_only = total - sum(v["n_bytes"] for v in by_type.values())
    if (
        not 0 <= total <= store.max_bytes
        or state_only < 0
        or len(store) > store.max_size
    ):
        raise AssertionError((len(store), total, by_type))
    return {
        "stored": total,
        "entries": len(store),
        "optional": state_only,
        "active": mx.get_active_memory(),
    }


async def idle(engine):
    async with asyncio.timeout(120):
        while not engine._worker._is_idle or engine._last_step is not None:
            await asyncio.sleep(0.001)
    mx.synchronize()


async def measure(engine, req, *, cancel=False):
    await idle(engine)
    before = store_stats(engine)
    mx.reset_peak_memory()
    ids, first, end = [], None, None
    t0 = time.perf_counter_ns()
    handle = engine.submit(req)
    async with asyncio.timeout(180):
        async for update in engine.updates(handle):
            for event in update.events:
                if first is None and event.token_ids:
                    first = (time.perf_counter_ns() - t0) / 1e6
                    if cancel:
                        engine.cancel(handle)
                ids.extend(event.token_ids)
            if update.end is not None:
                end = update.end
                break
    duration = (time.perf_counter_ns() - t0) / 1e6
    await idle(engine)
    peak = mx.get_peak_memory()
    after = store_stats(engine)
    if end is None or first is None:
        raise AssertionError("Missing completion or first token")
    if len(
        req.tokens
    ) != end.usage.prompt_tokens or not 0 <= end.usage.cached_tokens < len(req.tokens):
        raise AssertionError(end.usage)
    return {
        "n": len(req.tokens),
        "prompt_hash": digest(req.tokens),
        "cached": end.usage.cached_tokens,
        "ttft": first,
        "wall": duration,
        "ids": ids,
        "reason": end.reason.value,
        "before": before,
        "after": after,
        "peak": peak,
        "peak_extra": peak - before["active"],
    }


def drain(engine):
    store = engine._worker._cache_store
    store.trim_to(n_sequences=0)
    if store.nbytes or len(store):
        raise AssertionError("Retained entries or bytes after drain")
    mx.synchronize()
    mx.clear_cache()


async def start(model, tokenizer, *, cap=2**63, slots=10, step=512):
    config = settings.EngineConfig(
        prefill_step_size=step, prompt_cache_size=slots, prompt_cache_bytes=cap
    )
    engine = core.Engine(model, tokenizer, config=config)
    await engine.start()
    try:
        await measure(engine, request(tokenizer.encode("A short warm-up request."), 2))
        drain(engine)
    except BaseException:
        await engine.close()
        raise
    return engine


async def close(engine):
    drain(engine)
    await engine.close()
    gc.collect()
    mx.clear_cache()


def local_model(model_id, revision):
    from huggingface_hub import try_to_load_from_cache

    config = try_to_load_from_cache(model_id, "config.json", revision=revision)
    if not isinstance(config, str):
        raise FileNotFoundError(
            f"Cache {model_id} at {revision or 'main'} locally first"
        )
    path = Path(config).parent
    if not any(path.glob("*.safetensors")):
        raise FileNotFoundError("Missing model weights")
    model, tokenizer = mlx_lm.load(path)
    return model, tokenizer, path.name
