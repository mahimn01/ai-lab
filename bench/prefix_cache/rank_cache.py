"""Two real MLX ranks with unequal KV and recurrent storage. No weights required."""

import json
from types import SimpleNamespace

import mlx.core as mx
from mlx_lm.models import cache
from mlx_lm.server_v2.engine import core, distributed


def check(ok, label):
    if not ok:
        raise AssertionError(label)


def main():
    group = mx.distributed.init(strict=True)
    rank = group.rank()
    check(group.size() == 2, "Need two local ranks")
    try:
        core._sync_trimmable(rank == 1, group=group)
    except ValueError:
        pass
    else:
        raise AssertionError("Mixed trim support should fail")

    def layers(n):
        # Rank 0 owns the largest recurrent state. Only rank 1 owns a KV leaf.
        state = cache.ArraysCache(1)
        state[0] = mx.full((4 if rank == 0 else 2,), n, dtype=mx.int32)
        out = [state]
        if rank == 1:
            kv = cache.KVCache()
            kv.keys = mx.arange(n, dtype=mx.float32).reshape(1, 1, n, 1)
            kv.values = kv.keys + 20
            kv.offset = n
            out.append(kv)
        mx.eval([p.state for p in out])
        return out

    tokens = list(range(8))

    def setup(cap):
        # Use the engine's insertion, snapshot and collective paths directly.
        worker = core._Worker.__new__(core._Worker)
        worker._group = group
        worker._trimmable = core._sync_trimmable(False, group=group)
        local = cache._cache_leaves(layers(2))
        worker._share_kv = bool(
            distributed.all_max(group, any(cache._is_unbounded_kv(c) for c in local))
            and distributed.all_max(
                group, any(not cache._is_unbounded_kv(c) for c in local)
            )
        )
        check(worker._share_kv, "global hybrid layout")
        worker._config = SimpleNamespace(prompt_cache_bytes=cap)
        worker._cache_store = cache.LRUPromptCache(max_size=6, max_bytes=cap)
        return worker

    notes = []
    for cap in (0, 79, 80, 81, 95, 96):
        w = setup(cap)
        gen = SimpleNamespace(
            prompt_cache=layers(4), num_prefilled=4, anchor_bytes=0, anchors=[]
        )
        w._stage_anchor(gen)
        w._store_cache(layers(8), tokens, cache_type="user", anchors=gen.anchors)
        store = w._cache_store
        hits = store.fetch_nearest_cache(None, tokens[:4] + [99])
        cached = 5 - len(hits[1])
        used = 0 if cap < 80 else (80 if cap < 96 else 96)
        check(
            (store.nbytes, len(store), cached)
            == (used, int(cap >= 80), 4 if cap == 96 else 0),
            "budget decision",
        )
        if cached:
            check(hits[0][0][0][0].item() == 4, "state restore")
            if rank == 1:
                check(
                    hits[0][1].keys_and_values()[0].reshape(-1).tolist() == tokens[:4],
                    "anchor KV",
                )
        notes.append([cap, store.nbytes, cached])
        store.trim_to(n_sequences=0)
        check(store.nbytes == len(store) == 0, "failed drain")
    w = setup(128)
    store = w._cache_store
    short = layers(5)
    w._store_cache(short, tokens[:5], cache_type="user")
    check(store.nbytes == 56, "charged prefix")
    w._store_cache(layers(8), tokens)
    check(store.nbytes == 96, "dehydrated prefix")
    if rank == 1:
        check(short[1].keys is None, "retained shared KV")
    store.trim_to(n_sequences=1)
    check(store.nbytes == 56, "restoration charge")
    check(short[0][0][0].item() == 5, "prefix state")
    if rank == 1:
        check(short[1].keys.shape[-2] == 5, "restoration padding")
        check(short[1].keys.reshape(-1).tolist() == tokens[:5], "restoration content")
    check(
        distributed.all_min(group, store.nbytes)
        == distributed.all_max(group, store.nbytes)
        == 56,
        "rank divergence",
    )
    print(
        json.dumps(
            {"rank": rank, "trials": notes, "restored": store.nbytes, "ok": True}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
