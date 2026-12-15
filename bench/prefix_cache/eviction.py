"""Measure storage kept live by a short prefix after its longer child is evicted."""

from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path

import mlx.core as mx
from mlx_lm.models import cache


def active():
    gc.collect()
    mx.synchronize()
    mx.clear_cache()
    return mx.get_active_memory()


def entry(length, heads, cls):
    kv = cls()
    # Use unpadded buffers, like those extracted from a decoding batch.
    kv.keys = mx.ones((1, heads, length, 128), dtype=mx.float16)
    kv.values = mx.zeros(kv.keys.shape, dtype=kv.keys.dtype)
    kv.offset = length
    state = cache.ArraysCache(1)
    state[0] = mx.array([length])
    mx.eval(kv.keys, kv.values, state[0])
    return [kv, state]


def probe(length, heads, cls):
    start = active()
    store = cache.LRUPromptCache()
    short = entry(length, heads, cls)
    store.insert_cache(None, [0] * length, short, cache_type="user")
    before = active() - start
    store.insert_cache(None, [0] * 16384, entry(16384, heads, cls))
    with_child = active() - start
    store.trim_to(n_sequences=1)
    after_evict = active() - start
    if len(store) != 1 or short[0].keys is None:
        raise RuntimeError("Expected a surviving prefix")
    mx.eval(short[0].keys, short[0].values)
    after_eval = active() - start
    k, v = short[0].keys_and_values()
    if k.shape[2] != length or not mx.all(k == 1).item() or not mx.all(v == 0).item():
        raise RuntimeError("Restored data changed")
    return {
        "leaf": cls.__name__,
        "length": length,
        "heads": heads,
        "before": before,
        "with_child": with_child,
        "charged": store.nbytes,
        "logical": sum(c.nbytes for c in short),
        "after_evict": after_evict,
        "after_eval": after_eval,
    }


def main():
    runtime = hashlib.sha256(Path(cache.__file__).read_bytes()).hexdigest()
    manifest = json.loads(
        (Path(__file__).resolve().parent / "variants" / "sources.json").read_text()
    )
    tag = next(
        (
            tag
            for tag, files in manifest["files"].items()
            if files["mlx_lm/models/cache.py"] == runtime
        ),
        None,
    )
    if tag not in ("main", "integrated", "revised", "original"):
        raise RuntimeError("This checkout is not one of the recorded source variants")
    results = [
        probe(n, h, cls)
        for cls in (cache.KVCache, cache.ConcatenateKVCache)
        for h in (1, 4)
        for n in (256, 300)
    ]
    print(
        json.dumps(
            {
                "variant": tag,
                "mlx": mx.__version__,
                "device": mx.device_info()["device_name"],
                "source": runtime,
                "measurements": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
