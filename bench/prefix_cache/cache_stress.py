"""Fixed-seed mixed prefix traffic. Check state, KV values and accounting on every request."""

from __future__ import annotations

import json
import random
from collections import defaultdict

import mlx.core as mx
from mlx_lm.models import cache as c


def check(value, description):
    if not value:
        raise AssertionError(description)


def signature(tokens):
    return sum((i + 1) * t for i, t in enumerate(tokens)) % 100003


def state(tokens):
    layer = c.ArraysCache(1)
    layer[0] = mx.array([len(tokens), signature(tokens)], dtype=mx.int32)
    mx.eval(layer[0])
    return layer


def make_entry(tokens, padded, model):
    n = len(tokens)
    leaf = c.KVCache() if model == "full" else c.ConcatenateKVCache()
    values = mx.array(tokens, dtype=mx.float32).reshape(1, 1, n, 1)
    if padded:
        leaf.update_and_fetch(values, values + 314)
    else:
        leaf.keys, leaf.values, leaf.offset = values, values + 314, n
    mx.eval(leaf.state)
    return [c.CacheList(leaf, state(tokens))]


def accounting(store):
    by_type = defaultdict(int)
    counts = defaultdict(int)
    retained = 0
    visited = set()
    for root in store._trie._trie.values():
        stack = [root]
        while stack:
            node = stack.pop()
            entry = node.get(c._TRIE_VALUE)
            anc = node.get(c._TRIE_ANCHOR)
            links = [v for k, v in node.items() if k not in c._TRIE_META_KEYS]
            stack.extend(links)
            if entry is not None:
                check(anc is None, "both snapshot and full entry")
                check(entry.has_kv == (not links), "bad leaf ownership")
                own = sum(layer.nbytes for layer in entry.prompt_cache)
                check(entry.nbytes == own, ("entry charge", entry.nbytes, own))
                retained += own
                by_type[entry.cache_type] += own
                counts[entry.cache_type] += 1
            if anc is not None:
                check(bool(links), "dangling anchor")
                check(store._anchors.get(anc) is node, "wrong anchor index")
                expected = sum(
                    x.nbytes for x in c._cache_leaves(anc.state_cache) if x is not None
                )
                check(anc.nbytes == expected, "anchor cost")
                retained += expected
                visited.add(anc)
    check(set(store._anchors) == visited, "dangling index entry")
    check(retained == store.nbytes <= store.max_bytes, "bad total")
    check(sum(counts.values()) == len(store) <= store.max_size, "bad slots")
    for kind, stats in store.stats_by_type().items():
        check(
            stats == {"n_bytes": by_type[kind], "n_sequences": counts[kind]},
            "bad counters",
        )


def probe(store, model, query):
    restored, tail = store.fetch_nearest_cache(model, query)
    if restored is None:
        check(query == tail, "partial miss")
        return 0
    used = len(query) - len(tail)
    check(0 < used <= len(query), "invalid prefix")
    prefix = query[:used]
    check(tail == query[used:], "bad remainder")
    kv, rnn = restored[0].caches
    check(kv.offset == used, "offset")
    check(rnn[0].tolist() == [used, signature(prefix)], "recurrent state")
    keys, values = kv.keys_and_values()
    check(keys.reshape(-1).tolist() == prefix, "keys")
    check(values.reshape(-1).tolist() == [v + 314 for v in prefix], "values")
    # Mutating the result must not change an entry retained in the store.
    rnn[0] = mx.array([-1, -1])
    kv.keys[..., 0, :] = mx.array(-1, dtype=mx.float32)
    return used


def exercise(seed, steps):
    rng = random.Random(seed)
    store = c.LRUPromptCache(max_size=8, max_bytes=11500)
    trunk = [rng.randrange(1000) for _ in range(400)]
    hits = 0
    for i in range(steps):
        n = rng.choice(
            (2, 7, 12, 15, 32, 63, 127, 255, 256, 257, 300, 400, rng.randint(4, 400))
        )
        seq = trunk[:n]
        if n > 12 and rng.random() < 0.55:
            pos = rng.choice((5, 8, n // 2, n - 1))
            seq[pos:] = [1000 + rng.randrange(64) for _ in seq[pos:]]
        model = rng.choice(("full", "concat"))
        if rng.random() < 0.72:
            cps = sorted({p for p in (4, 8, 16, 64, 256, n // 2) if 1 < p < n})
            anchors = [
                (p, [c.CacheList(None, state(seq[:p]))], 8)
                for p in cps
                if rng.random() < 0.8
            ]
            store.insert_cache(
                model,
                seq,
                make_entry(seq, bool(i % 2), model),
                anchors=anchors,
                cache_type=rng.choice(("system", "user", "assistant")),
            )
        else:
            store.trim_to(n_sequences=rng.randrange(10), n_bytes=rng.randrange(12000))
        accounting(store)
        depth = rng.randrange(2, n + 1)
        test = seq[:depth] + rng.choice(([], [5000]))
        for query in (seq, test, test):
            hits += int(probe(store, model, query) > 0)
    store.trim_to(n_sequences=0)
    accounting(store)
    check(len(store) == store.nbytes == 0, "drain")
    return {"seed": seed, "steps": steps, "queries": 3 * steps, "hits": hits}


if __name__ == "__main__":
    mx.set_default_device(mx.cpu)
    for seed in (99, 571, 2054, 2639):
        print(json.dumps(exercise(seed, 1200)), flush=True)
