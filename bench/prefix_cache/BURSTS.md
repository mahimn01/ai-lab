# Can splitting a prompt change a greedy answer?

**Yes, in this example.** Three requests arrived together with the same 2,048-token document and different questions. On Qwen3.5-4B-4bit, one answer changed at the seventh generated token when the engine split the prompt to save an intermediate state. The difference persisted with every prompt-cache read disabled. Forcing the same split on upstream MLX-LM reproduced the revised output and the state entering decode.

This is a follow-up to the [234 paired measurements](README.md). Those compare warm and cold requests within a version, with at most eight generated tokens. This experiment also compares **across versions**, with three requests in flight and 48 generated tokens each.

[Runner](burst.py) · [Validator](validate_burst.py) · [First run](bursts/round1/) · [Reverse order](bursts/round2/)

## What changed

The server processes a prompt in chunks before generating its first token. An intermediate state can be saved only where a chunk ends. If a chunk would cross position 2,048, the revision can split it there. Changing the size of the input to an operation can change the floating-point result. This experiment isolates the split. It does not identify which arithmetic operation first changed.

Each of the three requests asks a different question. The third asks for pseudocode. The table compares upstream and the revision starting with an empty store. All positions below count from one.

| Prefill step | Identical states entering decode | Identical 48-token responses | First difference |
| ---: | ---: | ---: | --- |
| 512, default | 1 of 3 | 3 of 3 | None |
| 8,192 | 0 of 3 | 2 of 3 | Question 3, token 7 |

With a 512-token step, upstream processed some of the next prompt in the unused part of the previous step. The revision reused a checkpoint from the first request, changing both the prefill chunks and the decode batch sizes. Equal completions here do not imply equal internal states.

With an 8,192-token step, all three rows entered decode together in every run. Upstream processed the third prompt's 2,062 prefill tokens in one call. The revision could process 2,048 tokens followed by 14, or fetch the first 2,048 tokens from the store and process only the remaining 14. The final input token always goes to the decoder.

## Separate the split from the lookup

The [runner](burst.py) temporarily replaces the lookup or chunk-selection function for the controls. It leaves the source files intact. The three controls below run with an empty store at the larger step. The comparison checks **all three** pre-decode state hashes, generated token sequences and finish reasons. Each control used the same decode batch schedule as its target.

| Control | Third request's prefill chunks | Tokens read from cache | Matched |
| --- | --- | ---: | --- |
| Upstream, force a split at 2,048 | 2,048 + 14 | 0 | Ordinary revision |
| Revision, keep the split | 2,048 + 14 | 0 | Ordinary revision |
| Revision, suppress the split | 2,062 | 0 | Ordinary upstream |

In the ordinary runs, starting with an empty store, priming with a fourth question, and starting empty again all produced identical states and answers **within each version and step size**. An empty store at the beginning of a burst still allows reuse. In the revision, the first request stored a checkpoint before requests two and three began their prefill. They each reused 2,048 tokens. With a separate primer all three requests reused 2,048 tokens. Upstream reused zero in this experiment.

This is one reproducible counterexample to a claim of identical outputs across versions. It gives no estimate of how often this happens or which answer is better. A policy that captures only naturally occurring chunk boundaries would avoid imposing this particular split, at the cost of fewer opportunities for reuse. Other requests can still change the batch schedule.

The [checkpoint placement follow-up](PLACEMENT.md) tests that alternative in the engine and measures how much reuse it gives up.

## Data and reproduction

The two rounds ran in fresh processes on one 64 GB M5 Pro with MLX 0.32.5 and the same frozen model and [source files](variants/sources.json) as the paired study. The revision ran first in round one and upstream ran first in round two. Each round contains 15 bursts, including the controls. The resulting 90 completions are repeated observations of three synthetic questions. Reading and hashing the arrays synchronizes work, so these runs make no latency claim.

The hash covers the ordered layer types, logical key/value regions and offsets, recurrent arrays and their metadata, including shapes and dtypes. Buffer padding is excluded. A digest mismatch identifies different bytes and says nothing about the magnitude of the difference. The archive contains hashes and token IDs, with no model weights or activations.

From the root of ai-lab, check the archive with the Python standard library.

```sh
study=bench/prefix_cache
python3 "$study/validate_burst.py" "$study/bursts/round1"
python3 "$study/validate_burst.py" "$study/bursts/round2"
python3 -m unittest tests.test_prefix_cache
```

For a fresh run, use the [environment, prepared trees and pinned 4B model](README.md#reproduce). The following commands expect `study`, `work` and `py` from those steps.

```sh
out=$(mktemp -d)
for variant in main revised
do
  tree="$work/trees/$variant"
  PREFIX_STUDY_TREE="$tree" PYTHONPATH="$tree" \
    "$py" "$study/burst.py" "$variant" > "$out/$variant.jsonl" || exit 1
done
"$py" "$study/validate_burst.py" "$out"
```

The validator requires the recorded plan, source and model identities, cache hits, contiguous prefill chunks, complete requests and agreement with the controls. It reports where the versions differ on a new run. The archive tests additionally check the recorded seventh-token difference and agreement between rounds. A different device or runtime may give a different result.
