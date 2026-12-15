# When does a shared prefix help a busy MLX-LM server?

With four clients asking different questions about recurring documents, the hybrid prefix cache served **1.94× as many requests per second on an M5 Pro and 2.19× on an M1 Max**. Both Macs reused 57.7% of input tokens with ten sequence slots and a 3,072 MiB cache. With a 512 MiB cache, median time to first token rose on both machines. When documents never repeated, throughput changed by less than 1% on each Mac.

**There is a correctness issue in the candidate.** On both Macs, one client sent a longer transcript, then the same 128-token prompt twice. An exact 127-token hit changed the first greedy token from 760 to 32. Upstream and the candidate with KV sharing disabled kept 760. This case needs a fix. The throughput results below describe the affected revision.

[Methods and limits](METHODS.md) · [Reproduce or audit](REPRODUCE.md) · [Summary CSV](overview.csv) · [Matched device runs](devices.csv) · [Download raw traces and code](https://github.com/mahimn01/ai-lab/raw/refs/heads/main/bench/prefix_cache/revisions/57c68c9/mlx-lm-2154-serving-57c68c9.zip) · [SHA-256](https://github.com/mahimn01/ai-lab/blob/main/bench/prefix_cache/revisions/57c68c9/mlx-lm-2154-serving-57c68c9.zip.sha256)

## A repeat can change the first token

A reader might return to the beginning of a longer conversation and rerun a prompt. To test that sequence, a single client sent a longer prompt containing the original question, its answer and a follow-up. It then submitted the original question twice. Every request finished before the next started. This test passed token IDs directly to the engine. It used no state probes. A chat template can change where the first reply branches.

The table shows the first output ID on the two short requests when the longer transcript contains the answer that each version produced locally. Both runs, in opposite treatment order, gave the same values. The engine reserves the final input token for decoding, so a 127-token hit on 128 input tokens reuses the entire user checkpoint.

| Mac | Prompt tokens | Upstream | Candidate | Sharing off | Store off |
| --- | ---: | ---: | ---: | ---: | ---: |
| M5 Pro | 128 | 760 → 760 | 760 → 32 | 760 → 760 | 760 → 760 |
| M5 Pro | 513 | 3710 → 3710 | 3710 → 3710 | 3710 → 3710 | 3710 → 3710 |
| M5 Pro | 514 | 3710 → 3710 | 3710 → 3710 | 3710 → 3710 | 3710 → 3710 |
| M1 Max | 128 | 760 → 760 | 760 → 32 | 760 → 760 | 760 → 760 |
| M1 Max | 513 | 3710 → 3710 | 3710 → 3710 | 3710 → 3710 | 3710 → 3710 |
| M1 Max | 514 | 3710 → 3710 | 3710 → 3710 | 3710 → 3710 | 3710 → 3710 |

On each Mac, both repetitions of the 128-token case changed the first token. The other two prompt lengths matched for the entire generation of up to 32 tokens. The fixed M5 Pro answer was identical to the local answer in every trial, so that control duplicates the same inputs. Changing just the first ID of the earlier answer made every repeat match.

In each trial the first short response after the transcript matched its empty-store reference. The sharing control kept the same full-length hits. The zero-byte store had no hits. No request in this experiment reached the first 2,048-token anchor. The failure can therefore occur without concurrent clients or an intermediate anchor.

These selected prompts test a failure mechanism. They do not estimate its prevalence. The original 186-pair workload below never ran this sequence. [All transcript comparisons](rewind.csv) · [Inputs](rewind-prompts.json) · [Four-request reproduction](REPRODUCE.md#check-repeated-requests-after-a-longer-transcript)

## Four clients, recurring documents

The workload interleaves four long reports with fresh short reports. Six question templates rotate, each with a unique request number. Each client sends its next request when its previous stream completes. The comparison uses [upstream c99e51b](https://github.com/ml-explore/mlx-lm/commit/c99e51b51c2914022b053df4c9dab71de7cfe123) and [candidate 57c68c9](https://github.com/mahimn01/mlx-lm/commit/57c68c9f30915a8a8839884040a422aa58538c42) from [MLX-LM #2154](https://github.com/ml-explore/mlx-lm/pull/2154). Both use Qwen3.5-4B-4bit, MLX 0.32.5, ten sequence slots, 3,072 MiB of cache and a prefill step of 512.

| Mac | Upstream req/s | Candidate req/s | Ratio | Median first token, s | p95 first token, s | Responses changed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M5 Pro | 0.815 | 1.579 | 1.94× | 1.99 → 0.94 | 3.91 → 2.53 | 46/192 |
| M1 Max | 0.205 | 0.449 | 2.19× | 8.01 → 3.49 | 16.23 → 10.43 | 24/192 |

Arrows run from upstream to candidate. Time starts at submission and includes queueing inside the engine. Loading, rendering, tokenization and HTTP are excluded. Each row pools four blocks of 48 requests per revision, using two seeds with reversed order on repetition. The M5 Pro block ratios ranged from 1.90× to 2.03× and the M1 Max ratios from 2.18× to 2.19×. These are repeated traces on two machines operated by the same investigator.

## Cache hits and misses

The candidate can restart from intermediate recurrent states every 2,048 tokens while sharing the matching part of an unbounded attention cache. A request that shares 7,500 tokens can reuse a checkpoint at 6,144 and replay 1,356. An entry must still be resident. The 512 MiB control uses the same prompts and sequence limit with a lower byte limit. The unique control replaces every document.

| Mac | Traffic | Candidate hits | Throughput ratio | Median first token, s | Changed | Changed on misses |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| M5 Pro | Recurring | 92/192 | 1.937× | 1.99 → 0.94 | 46 | 16 |
| M1 Max | Recurring | 92/192 | 2.186× | 8.01 → 3.49 | 24 | 6 |
| M5 Pro | 512 MiB | 4/192 | 1.006× | 1.94 → 2.09 | 12 | 12 |
| M1 Max | 512 MiB | 4/192 | 1.018× | 7.98 → 8.45 | 9 | 7 |
| M5 Pro | Unique | 0/192 | 0.996× | 1.95 → 1.99 | 10 | 10 |
| M1 Max | Unique | 0/192 | 0.993× | 8.02 → 8.09 | 10 | 10 |

Each row has 192 completions per version. Upstream recorded zero hits in these three workloads. A change means the generated token IDs or finish reason differed for the same request. On recurring traffic, repeating the same revision and seed changed 2 of 96 candidate responses on the M5 Pro. All 96 matched on its upstream run and on both M1 Max runs. Different scheduling can change which requests decode together.

The same prompt can also produce different results on different hardware. Across the 192 recurring requests, changing machines while keeping the revision fixed changed 46 upstream responses and 44 candidate responses. All four runs agreed on 125 requests. All candidate prefix lengths were identical across devices. The study compares exact token sequences and finish reasons. It does not score the quality of the answers.

### What happened to short requests?

The 48 short reports in each recurring trace never hit the cache. Even so, their median time to first token fell from 1.61 to 0.68 seconds on the M5 Pro and from 6.67 to 2.50 seconds on the M1 Max. With only 512 MiB, the short requests slowed down on both machines by the same measure. These are observations from the same shared queues. The mix of work in flight can change as longer prompts finish sooner. [Latency by prompt type](segments.csv)

The first eight emitted token IDs already differed on 21 of 192 recurring requests on the M5 Pro and 12 of 192 on the M1 Max. Longer generation alone cannot explain the difference from the short paired results below.

## More slots at the same byte limit

A separate exploratory run served 144 requests without clearing the cache, twice per revision and slot count. The M5 Pro capacity sweep motivated this test. Each row uses four clients and 3,072 MiB. **Another GPU job was active during the M5 Pro long runs.** Compare the two slot settings within this experiment on each machine. Reuse is the share of all prompt tokens skipped by the candidate.

| Mac | Slots | Candidate hits | Reuse | Throughput ratio | p95 first token, s | Candidate peak MLX active, MiB | Changed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M5 Pro | 10 | 150/288 | 61.2% | 1.95× | 4.85 → 3.12 | 6,483 | 45 |
| M5 Pro | 20 | 208/288 | 83.5% | 2.99× | 4.81 → 0.97 | 8,216 | 43 |
| M1 Max | 10 | 150/288 | 61.2% | 2.37× | 16.23 → 9.87 | 6,394 | 45 |
| M1 Max | 20 | 208/288 | 83.5% | 4.72× | 16.26 → 2.55 | 8,213 | 34 |

With 20 slots the candidate hit on all 208 repeat opportunities on each Mac, up from 150 with ten slots. Peak active memory rose on both machines. The byte limit covers the prompt store. MLX active memory also includes weights and in-flight work, and excludes cached allocator blocks. [M5 Pro windows](results/m5/windows.csv) and [M1 Max windows](results/m1/windows.csv) give the measurement sequence in thirds. These finite runs cannot rule out longer-term memory growth.

## How the concurrent schedule affects answers

A separate instrumented replay checked 48 requests per trace. For each hit it compared the restored state to the state recorded at the corresponding token prefix. Upstream then rebuilt those prefixes with the original chunk calls and followed the candidate schedule. On both Macs, **all 48 pre-decode states and all 48 responses matched the candidate in that replay**.

| Mac | Restored states matched | States changed vs ordinary upstream | Responses changed | Changes with reads off, recurring | Changes with reads off, unique |
| --- | ---: | ---: | ---: | ---: | ---: |
| M5 Pro | 23/23 | 26 | 10 | 5 | 1 |
| M1 Max | 23/23 | 26 | 6 | 4 | 2 |

With cache reads disabled, splitting prefill at the anchor boundaries still changed some answers. Forcing the same splits upstream reproduced the no-read result. Removing both splits and reads restored upstream behavior in this control. This accounts for differences in the replay. It does not explain every timed difference or establish general output equivalence.

Both policies that used existing chunk ends avoided the changes on 96 unique prompts in the M5 Pro placement experiment. On recurring traffic, saving an earlier checkpoint changed 21 of 96 responses and saving a later one changed 17 of 96. With an 8,192-token prefill step both policies lost the opportunity to reuse a 4,096-token document. [Placement records](results/m5/policies.json)

## Short generations on a second machine

The [earlier benchmark](https://github.com/mahimn01/ai-lab/tree/7f262ce1e56b54cade69cfb535eb475f7dfb1790/bench/prefix_cache/revisions/57c68c9) asks a different question after an identical 4,096-token document. This table uses 20 trials per revision with the same document and questions. The entire document was reused only by the candidate.

| Mac | Median cold first token, ms | Median warm first token, ms | Warm ratio |
| --- | ---: | ---: | ---: |
| M5 Pro | 1,344.3 → 1,346.1 | 1,359.6 → 48.9 | 27.8× |
| M1 Max | 5,811.1 → 5,810.3 | 5,813.2 → 68.0 | 85.4× |

Each Mac also ran the full 186 short warm/cold comparisons, including one-token budget checks and generations up to eight tokens. Within each revision and device, greedy IDs and finish reasons matched in every pair. Both machines selected identical cache lengths in all 186 cases. On four of the 186 comparisons the two machines produced different outputs. All four were repeats of one shortened prompt, twice on each revision. The difference appeared with the cache warm and cold, beginning at the third generated token. Short repeats and a changing four-client queue answer different questions. [M5 Pro trials](../summary.csv) · [M1 Max trials](replication.csv)

<details>
<summary>Additional controls and load tests</summary>

- **Cancellation.** Each machine ran 16 controlled cases during waiting, prefill and decode. Follow-up requests matched a cold reference and the workers drained. The separate timed interruption case cancelled eight of 48 submitted streams per version per device. [M5 Pro controls](results/m5/diagnostics.json) · [M1 Max controls](results/m1/diagnostics.json)
- **Byte limits.** In the separate one-slot replication both revisions on both Macs reused 4,096 tokens at exactly 185,729,024 bytes and missed one byte below it. At ten slots on the M5 Pro, the candidate recorded 2 hits in 96 requests at 1,024 MiB, 18 at 1,536 MiB, 44 at 1,792 MiB and 46 at 2,048 MiB. At 3,072 MiB it reached 64 hits with 20 slots. These thresholds depend on the request order, model and policy. [Capacity sweep](results/m5/capacity.csv)
- **Scheduled arrivals.** At a nominal 1.2 requests/s on the M5 Pro, p95 time from the scheduled arrival to the first token fell from 58.93 to 9.27 seconds. At 1.8 requests/s it fell from 61.73 to 13.28 seconds. In the latter case the candidate reached 16,223 MiB of peak MLX active memory. The slower 0.6 requests/s schedule varied considerably between blocks. These finite bursts give no sustained service guarantee. [Rates](results/m5/rates.csv) · [Blocks](results/m5/blocks.csv)
- **Prefill and concurrency.** The serial case uses one client. The wide-prefill case keeps four clients and increases the step to 8,192 tokens. [M5 Pro](results/m5/summary.csv) · [M1 Max](results/m1/summary.csv)

</details>

## Audit the data

The bundle includes generated workloads, raw records, the original licensed source patch, pinned dependencies and an offline verifier. Model weights are excluded. Its 6,720 timed requests exclude warmup, smoke checks, short paired measurements, diagnostic replays and the additional 480 serial transcript requests. Background work, clocks and thermals were uncontrolled. See [reproduction instructions](REPRODUCE.md) for a standard-library audit or a hardware rerun.

Codex assisted with the implementation, experiment design, execution, validation, analysis and writing. These are independent measurements of two fixed revisions.
