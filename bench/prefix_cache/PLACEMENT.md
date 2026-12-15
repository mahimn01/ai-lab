# Should a checkpoint split the prompt?

**At the default prefill step of 512 tokens, both policies reused the entire 4,096-token prefix.** With a step of 8,192 tokens, the engine could finish the whole prompt in one call. Waiting for that call to end meant missing the chance to take an intermediate snapshot.

[Source diff](variants/03-natural.patch) · [Raw pairs](placement_runs/) · [Summary CSV](placement.csv) · [Concurrency replay](bursts/natural.jsonl)

## Two ways to save state

Both versions use the same memory and admission rules from the [prefix-cache study](README.md). They differ in when they save state during prefill.

- **Aligned** (`revised`) can end a model call at the next eligible multiple of 2,048 tokens. This makes checkpoints predictable across requests. It can introduce a new split in the prompt.
- **Existing boundaries** (`natural`) leaves each model call intact. If a call crosses a multiple of 2,048, it can save state at the end of that call. It skips the end of the prompt and avoids snapshots close to an earlier checkpoint.

Each trial primes the engine with one question and asks a different question about the same 4,096-token document. It also runs the second question from an empty cache. The model is Qwen3.5-4B-4bit on one 64 GB M5 Pro. Each entry below is a median over six trials per policy. Times measure the second request to its first generated token inside the engine.

| Prefill step | Aligned reuse | Existing boundaries reuse | Aligned ms | Existing boundaries ms |
| ---: | ---: | ---: | ---: | ---: |
| 384 | 4,096 | 2,304 | 50 | 692 |
| 512 | 4,096 | 4,096 | 49 | 53 |
| 8,192 | 4,096 | 0 | 52 | 1,619 |

At step 384, the sixth complete chunk ends at 2,304. The next multiple of 384 beyond 4,096 is 4,224, already past the question. Only the first checkpoint can help. The second request has to replay 1,792 document tokens. At step 512, the chunk boundaries already include 2,048 and 4,096.

All 36 warm and cold pairs matched on their eight greedy tokens and finish reasons. The runner used two three-trial blocks, reversing both step order and policy order in the second block. The laptop was on AC power during this comparison. These are separate runs from the battery measurements on the main page. Small timing differences at step 512 are difficult to interpret with this sample.

## Did the output change go away?

I replayed the [three simultaneous requests](BURSTS.md) with the existing-boundaries policy, both on an empty store and with a primer. The result depended on the step.

- At 512, the prompts, prefill ranges, decode schedule, state hashes and 48-token answers matched the aligned revision. The second and third requests reused the first 2,048 tokens even when the store started empty.
- At 8,192, those same observations matched upstream. No prompt tokens were reused. The seventh-token difference in the third answer disappeared.

These are two replays of three questions at each step. Keeping existing boundaries removes one source of numerical variation in this example. Cache hits can still change when other requests reach the decoder. Neither policy guarantees bitwise agreement for all inputs.

The choice depends on the serving workload. With a large prefill step, the aligned policy gives a predictable reuse point inside a long document. Saving only at existing boundaries avoids adding a model call, but the cache may have nothing useful when a request branches. The example above makes both outcomes observable before choosing a default.

## Reproduce

From the root of ai-lab, check the archived trials and replay against the first round using the standard library.

```sh
study=bench/prefix_cache
python3 "$study/placement.py" "$study/placement_runs" \
  --burst "$study/bursts/natural.jsonl" | diff -u "$study/placement.csv" -
python3 -m unittest tests.test_prefix_cache
```

For a new run, follow the [setup instructions](README.md#reproduce) using the current version of `prepare.py`. It builds the extra `natural` tree by applying [the third diff](variants/03-natural.patch) to `revised`. Only the 4B model is required. The script below records the comparison and the extra concurrency replay. It also regenerates both reference runs on the same device.

```sh
out=$(mktemp -d)
"$py" "$study/placement.py" "$out/pairs" --trees "$work/trees" > "$out/summary.csv"
for variant in main revised
do
  tree="$work/trees/$variant"
  PREFIX_STUDY_TREE="$tree" PYTHONPATH="$tree" \
    "$py" "$study/burst.py" "$variant" > "$out/$variant.jsonl" || exit 1
done
tree="$work/trees/natural"
PREFIX_STUDY_TREE="$tree" PYTHONPATH="$tree" \
  "$py" "$study/placement_burst.py" > "$out/natural.jsonl"
"$py" "$study/placement.py" "$out/pairs" --reference "$out" \
  --burst "$out/natural.jsonl" | diff -u "$out/summary.csv" -
```

The replay checks the complete recorded rows, including the logical model-state hashes and token IDs, against the aligned implementation at step 512 and upstream at 8,192. If results differ on another system, keep the raw records and inspect the first mismatching step. The timing validator separately checks inputs, source files, reuse bounds, stored bytes and responses.
