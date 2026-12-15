# Which part of a long prompt survives a cache limit?

**[Newer revision on M5 Pro and M1 Max](revisions/57c68c9/serving/)** · Four clients benefit when documents repeat and the cache can hold them. A separate single-client experiment found a changed first token on an exact cache hit. The results below cover the earlier revision.

Two readers send the same document to a model and ask different questions. On a 64 GB M5 Pro, the second request to Qwen3.5-4B took a median **1,282 ms to the first token on MLX-LM main and 44 ms with the revised cache**, with 4,096 shared tokens. Each version ran 20 times. At the same length, editing the first token gave both versions zero reuse.

The more interesting result came from giving the cache **exactly enough space for one prompt**. In the first implementation, inserting an optional 49.125 MiB checkpoint could evict the prompt it depended on. Repeating the identical request then required a full prefill. The revised policy preserves that prompt.

**A limit on output equivalence.** All 234 warm and cold pairs in this study matched within their versions. In a [separate three-request experiment](BURSTS.md), one longer answer differed from upstream at token seven with an 8,192-token prefill step. Changing the chunk boundary reproduced the difference even with cache reads disabled.

[Raw trials](results/) · [Summary CSV](summary.csv) · [Source revisions and hashes](variants/sources.json) · [Eviction measurements](eviction.json) · [Concurrent requests](BURSTS.md) · [Checkpoint placement](PLACEMENT.md)

## What changed

A full-attention layer can reuse the first part of a longer key/value buffer. A recurrent layer overwrites its state while reading the prompt. A later state cannot simply be sliced back to an earlier position. The experiment pairs intermediate recurrent states with the corresponding prefix of a surviving descendant's key/value buffers. Each intermediate state is called an **anchor** below.

The initial [MLX-LM implementation](https://github.com/ml-explore/mlx-lm/pull/2154) places anchors at eligible 2,048-token boundaries and lets ancestors share unbounded buffers with descendants. The [second diff](variants/02-revised.patch) changes four details.

- Admit optional states using spare bytes. Under byte pressure, discard optional states in insertion order before evicting a full entry. Bound pending snapshots per generation.
- Reuse the insertion path when attaching snapshots. If the full entry was evicted, skip its pending snapshots.
- Let an anchor cover the entire lookup. The v2 engine already holds back the final token for decoding.
- On eviction, restore the ancestor's original buffer capacity and queue the copies for evaluation. A lazy slice can otherwise retain the large allocation it came from.

[Marconi](https://arxiv.org/abs/2411.19379) studies admission and eviction for hybrid models. [SGLang's checkpoint guide](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hybrid_cache_checkpoints.mdx) explains how checkpoint placement affects late forks. The narrower question here is how much work and storage a concrete MLX-LM implementation saves under explicit limits.

## One entry, four budgets

For a 4,097-token input and a one-token reply on Qwen3.5-4B, the v2 engine reserves the last input token and can reuse 4,096. With a single cache slot, the full checkpoint costs 185,729,024 bytes. The optional snapshot costs 51,511,296 bytes. Each cell shows the median **tokens reused** over four repeat pairs.

| Budget | Main | Original PR | Integrated | Revised |
| --- | ---: | ---: | ---: | ---: |
| One byte short | 0 | 0 | 0 | 0 |
| Full checkpoint | 4,096 | 0 | 0 | 4,096 |
| One extra byte | 4,096 | 0 | 0 | 4,096 |
| Full checkpoint plus one snapshot | 4,096 | 4,096 | 4,096 | 4,096 |

At the exact limit, median repeat latency was 33 ms on main, 1,373 ms on the original PR, 1,375 ms after resolving the merge conflicts, and 30 ms after the revision. The merge-only comparison isolates the admission failure from intervening upstream changes. Main already handles identical repeats well.

## Changing the question

The two prompts share the indicated number of document tokens. The second question adds ten tokens. Times are median milliseconds from engine submission to the first emitted token. The repeated 4B experiment alternates the order of versions across four five-trial blocks. The other rows have three trials per version and are exploratory.

| Model, 4-bit | Shared tokens | Trials per version | Main cached | Revised cached | Main ms | Revised ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-4B | 4,096 | 20 | 0 | 4,096 | 1,282 | 44 |
| Qwen3.5-4B | 7,500 | 3 | 0 | 6,144 | 2,689 | 630 |
| Qwen3.5-4B | 16,384 | 3 | 0 | 16,384 | 6,670 | 81 |
| Qwen3.5-9B | 4,096 | 3 | 0 | 4,096 | 2,483 | 70 |
| Qwen3.5-9B | 7,500 | 3 | 0 | 6,144 | 4,653 | 886 |
| Qwen3.5-9B | 16,384 | 3 | 0 | 16,384 | 10,687 | 108 |

For the 20-trial comparison the nearest-rank warm p95 was 1,456 ms on main and 50 ms with the revision. Cold medians were 1,249 and 1,259 ms. After priming, the store held 362.8 and 325.0 MiB respectively, including 98.25 MiB of optional snapshots in the revision. At 16,384 shared tokens the snapshots alone cost 393 MiB. A byte cap on the store does not bound the model, temporary allocations, or all in-flight generations.

**Cases that matter for interpretation**

- With only 2,047 shared tokens the revised cache reused zero. At 2,048 and 2,049 it reused 2,048. With a 7,500-token prefix it had to replay the last 1,356 document tokens.
- When the new input ended one token beyond a 4,096-token prefix, the original and integrated versions reused 2,048. The revision reused all 4,096. This is the double reservation of the last token described above.
- For an identical 4,096-token input with the ordinary ten-slot budget, main and the revision both reused 4,095 tokens. Median warm latency was 28 and 35 ms. With an edit at position zero it was 1,403 and 1,493 ms. There is no evidence of a general speedup for these cases.
- For the attention-only Qwen3-4B control both versions reused all 4,096 shared document tokens. For a templated five-turn Qwen3.5-4B chat, main reused 14 and the revision reused 4,096 of 4,199 shared tokens.

### Eviction and memory

The [allocation probe](eviction.py) creates an unpadded 300-token prefix and a 16,384-token child with four KV heads of width 128. It evicts the child, synchronizes, and measures active MLX bytes before and after explicitly evaluating the surviving arrays. These are deltas above the starting allocation for a synthetic cache.

| Version | Cache counter | Logical buffers | Active after eviction | Active after forced evaluation |
| --- | ---: | ---: | ---: | ---: |
| Main | 614,404 | 614,404 | 622,596 | 622,596 |
| Original PR | 614,404 | 1,048,580 | 33,554,440 | 1,048,580 |
| Integrated | 614,404 | 1,048,580 | 33,554,440 | 1,048,580 |
| Revised | 614,404 | 614,404 | 622,596 | 622,596 |

The original restoration padded 300 slots to 512. It also left the large source alive until the lazy operation ran. MLX allocates in blocks, so active bytes can exceed logical bytes even when the accounting is correct.

## How to read the evidence

All **234 pairs** matched on generated token IDs and finish reason. The 170 workload pairs compare the same follow-up request with a drained cache and a primed cache. The 64 budget pairs compare a one-token response with its immediate repeat. The records include the unsuccessful cache lookups. The cancellation case cancels the priming request after its first token. The harness also checks an unaligned 384-token prefill step. The default is 512.

Generation was greedy with up to eight tokens for workload comparisons. Inputs use [deterministic synthetic text](workloads.py) and model-specific tokenizers. A different question changes the suffix and an edit changes a single token. Raw records contain prompt digests, token counts, output token IDs, finish reasons, retained bytes, peak MLX allocation and elapsed milliseconds. The harness waits for an idle engine around each observation. It times the in-process engine, excluding model load, tokenization, HTTP and queueing by other clients.

The timed runs used one laptop on battery. Clock rate, thermal conditions and other CPU activity were uncontrolled. The primary comparison alternated source order, but most smaller groups ran one version at a time. Repetition here estimates timing variability for fixed inputs. Exact greedy matches on these prompts give limited coverage of correctness. The [concurrency follow-up](BURSTS.md) tests three simultaneous requests with longer completions. Other devices, sustained traffic, distributed serving and arbitrary checkpoint policies remain open tests.

In a separate Python 3.11 environment with Metal validation enabled, all 141 focused server tests passed on the revision. With the default precision, the same 21 tests failed in full discovery on both trees. Setting [`MLX_ENABLE_TF32=0`](https://ml-explore.github.io/mlx/build/html/usage/precision.html) for the test process gave **545 of 545 passing on main and 555 of 555 on the revision**, with no change to tolerances. The timing results above use the default precision.

MLX-LM's separate two-rank model-parallel suite still hit two setup errors per rank at full precision on both trees. The tests read `args.vocab_size` for Muse Spark, which stores that value under `args.text`. A separate local test-only correction let both versions pass all five tests per rank. That correction is outside the two cache diffs.

Two [additional probes](probes.json) exercise the revised store without loading a model. The CPU stress test mixed 4,800 inserts and trims with 14,400 lookups. It checked counters after each operation and compared the keys, values and recurrent state on 11,504 hits. The two-rank test put the larger recurrent state on one process and the only KV layer on the other. Both processes made the same admission decisions at six byte limits and charged 56 bytes after restoring the shorter entry. This exercises the storage paths and collectives directly, without a distributed inference workload.

## Four source trees

| Label | Source |
| --- | --- |
| `main` | [MLX-LM c99e51b](https://github.com/ml-explore/mlx-lm/commit/c99e51b51c2914022b053df4c9dab71de7cfe123) |
| `original` | [PR head 37aac53](https://github.com/ml-explore/mlx-lm/commit/37aac53aa48d96e2d67d5afec6a69dc0f72e8628), based on [3c5fda5](https://github.com/ml-explore/mlx-lm/commit/3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca) |
| `integrated` | Main with [the original work and conflict resolution](variants/01-integrated.patch), preserving [upstream's iterative trie search](https://github.com/ml-explore/mlx-lm/pull/2149) |
| `revised` | Integrated with [the additional fixes and tests](variants/02-revised.patch) |

The last two trees are experimental reconstructions in this repository. The public PR may change independently. The patches contain MLX-LM code under its [MIT license](variants/LICENSE). Codex assisted with the code, experiments, tests and write-up.

The preparation script also builds a fifth tree for a [separate comparison of checkpoint placement](PLACEMENT.md). It saves state only at existing chunk boundaries. That removed the observed token change at a large prefill step, but lost all reuse for the 4,096-token document at that step. The extra tree is excluded from the 234 pairs above.

## Reproduce

From the root of ai-lab, Python 3.13 can validate the archive without a model, MLX or a GPU.

```sh
study=bench/prefix_cache
python3 "$study/validate.py" "$study/results" | diff -u "$study/summary.csv" -
python3 -m unittest tests.test_prefix_cache
```

For a new run on Apple silicon, use an isolated environment. The benchmark uses MLX 0.32.5 and Transformers 5.27.0. The rest of ai-lab has its own dependency pins. The measured machine ran Python 3.13.18 on macOS 27.2.1. No package in the main development environment needs to change.

```sh
study=bench/prefix_cache
work=$(mktemp -d)
uv venv --python 3.13 "$work/env"
py="$work/env/bin/python"
uv pip install --python "$py" -r "$study/requirements.txt"

git init -q "$work/repo"
git -C "$work/repo" fetch --no-tags --depth=1 https://github.com/ml-explore/mlx-lm.git \
  c99e51b51c2914022b053df4c9dab71de7cfe123 \
  37aac53aa48d96e2d67d5afec6a69dc0f72e8628
"$py" "$study/prepare.py" "$work/repo" "$work/trees"
```

To run just the synthetic checks with the prepared code, use the following commands. The second starts two local MLX processes.

```sh
PYTHONPATH="$work/trees/revised" "$py" "$study/cache_stress.py"
PYTHONPATH="$work/trees/revised" "$work/env/bin/mlx.launch" -n 2 "$py" "$study/rank_cache.py"
```

The runner uses local Hugging Face snapshots only. The following optional download step fetches the pinned models, about 11 GB of weights in total. For the small reproduction only the first snapshot is needed.

```sh
"$work/env/bin/hf" download mlx-community/Qwen3.5-4B-4bit --revision 0e7ffd5c629ef7719d4cbc04069232580bfa9d9c
"$work/env/bin/hf" download mlx-community/Qwen3.5-9B-4bit --revision 8b2b98c00a6b4d291155e4890773ca8f769aee53
"$work/env/bin/hf" download mlx-community/Qwen3-4B-4bit --revision 4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25
```

For a short reproduction, compare the boundary cases using the two versions based on the same upstream commit.

```sh
"$py" "$study/matrix.py" --out "$work/small" --only edges \
  --tree integrated="$work/trees/integrated" --tree revised="$work/trees/revised"
"$py" "$study/validate.py" "$work/small" --subset
```

Run the entire matrix, regenerate a summary, and inspect active allocations separately. Each command needs a new output directory for its run. The full matrix took about 19 minutes on the test machine.

```sh
"$py" "$study/matrix.py" --out "$work/results" \
  --tree main="$work/trees/main" --tree original="$work/trees/original" \
  --tree integrated="$work/trees/integrated" --tree revised="$work/trees/revised"
"$py" "$study/validate.py" "$work/results" > "$work/summary.csv"
for variant in main original integrated revised
do
  PYTHONPATH="$work/trees/$variant" "$py" "$study/eviction.py" > "$work/$variant.json"
done
```

The validator checks the experiment plan, source and harness hashes, complete trial sets, prompt identity, reuse bounds, cache budgets and output agreement. It reports a nonzero exit for mismatches. Latency is allowed to vary.
