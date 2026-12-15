# Methods and limits

## What is being compared

The two labels in the raw data are fixed source revisions. [Upstream](https://github.com/ml-explore/mlx-lm/commit/c99e51b51c2914022b053df4c9dab71de7cfe123) is `main`. [The candidate](https://github.com/mahimn01/mlx-lm/commit/57c68c9f30915a8a8839884040a422aa58538c42) is `revised`. They differ in the five files in [sources.json](sources.json). Each timed process imports one source export, checks its hashes, loads the same model snapshot and starts a fresh `server_v2` engine.

The M5 Pro has 64 GiB unified memory and the M1 Max has 32 GiB. Both use macOS 27.2.1, Python 3.13.18, MLX 0.32.5, Transformers 5.27.0 and default Metal precision. The M1 Max used a separate workspace, new Python environment, independent checkout of upstream and a copy of the model files checked against their original SHA-256 hashes. This is a second machine run by the same investigator. It shares software, source and prompts with the first. Clock speed, thermals, background tasks and power draw were uncontrolled. Runtimes should be compared within each machine.

## Workloads

**The short-generation replication** uses the [original harness](../mlx-lm-2154-benchmarks-57c68c9.zip) and its definitions unchanged. On each machine, 93 warm/cold pairs per version include 77 workload pairs with at most eight tokens and 16 one-token byte-budget pairs. The main 20-trial workload asks a different question after the same 4,096 tokens of a document. These are repeated measurements on fixed inputs. Other workloads include a different first token, prefix boundaries, exact repeats, a dense attention model, larger contexts and a 9B model. In budget trials the priming call supplies the cold reference when the same input is repeated. Short-response comparisons are within the same version and device. The replication audit also compares the two machines.

**The serving experiment** uses [Qwen3.5-4B-4bit at 0e7ffd5](https://huggingface.co/mlx-community/Qwen3.5-4B-4bit/tree/0e7ffd5c629ef7719d4cbc04069232580bfa9d9c). It times calls to the in-process engine from submission through streamed updates. The study exercises rendering, prefill, decoding, eviction, usage accounting and cancellation. Rendering, tokenization, model loading and warmup are outside the timed section. There is no HTTP server, network or external request queue. Internal queueing is included. The implementation is in [drive.py](drive.py).

**The serial transcript experiment** is a targeted follow-up to an exploratory state comparison. It uses the same 4B snapshot, one client and no model or activation hooks. It records outputs, finish reasons, prompt hashes and reused lengths. Its purpose is to check whether a repeated request can change its response in the absence of batching. It is excluded from all latency summaries.

## Serial transcript sequence

Each [token fixture](rewind-prompts.json) has a short synthetic prompt S of 128, 513 or 514 tokens, a 32-token completion saved from an earlier M5 Pro run and a 133-token follow-up. The engine reserves the last prompt token for decoding. The three exact user checkpoints therefore end at 127, 512 and 513. The middle position coincides with a full prefill step. None reaches the first 2,048-token anchor. These examples were chosen to investigate a specific failure. They cannot estimate how often it occurs in production.

1. Submit S with an empty store and save its local answer. Use greedy decoding and a limit of 32 tokens.
2. Empty the store. Submit S followed by a continuation and the follow-up, requesting three output tokens. The continuation is either the local answer, the fixed M5 answer or the local answer with its first ID changed. That last case creates a sibling branch. The local and fixed cases can coincide. The requests use token IDs directly.
3. Submit S twice, waiting for each stream to finish. Compare the first short answer after the transcript to the original cold answer. Then compare the repeat to the first. The archive records one-based output positions.
4. Repeat steps 2 and 3 for each continuation. Run all three lengths under each condition. Upstream, candidate and candidate with KV sharing disabled have ten sequence slots and 3,072 MiB. The fourth condition sets the candidate's byte limit to zero. The sharing control changes only the worker's `_share_kv` flag after warmup. The step size stays at 512.

One [run](rewind.py) has 30 requests. Each setting runs twice per machine in opposite order, giving 240 requests per device. Each cold reference is used for all three histories of its length. The [offline audit](rewind_audit.py) reconstructs all prompt hashes, checks hit lengths, matches fixed histories across machines and recomputes the changes from [individual records](rewind.csv). Different continuations can change whether the repeated request follows a previously computed path. This test alone cannot identify which internal tensors changed.

## Traffic and order

[design.py](design.py) generates all reports from a seed, renders real chat requests and records the token hash, length and maximum shared prefix with any earlier prompt. Four long reports contain 4,140, 2,500, 6,150 and 3,150 report tokens before chat formatting. Their order repeats the pattern `ABACADABACAD` with a fresh short report after each three long requests. Each 48-request block has 36 long prompts and 12 short ones. The short reports cycle through 280, 790 and 1,310 tokens. Every question has its own request number. The renderer rejects exact repeats. The controls with unique reports reject any shared prefix of 64 tokens or longer. Real prompt lengths vary slightly with the template.

Each process first sends a short and a long prompt, waits for completion and empties the store. Four clients pull from a shared ordered list. Each submits its next prompt when its previous stream ends. Faster completions can change which client pulls a prompt and which sequences decode together. There is no prescribed interval between arrivals in this part of the study. Greedy decoding uses temperature zero, thinking disabled and limits of 16 to 48 tokens. A generation can stop earlier. Long documents are generated data with regular structure. Neither prompt diversity nor open-ended output quality resembles a representative production sample.

| Case | Clients | Cache MiB | Entries | Prefill step | Blocks per version | Requests per block |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Recurring reports (`mixed`) | 4 | 3,072 | 10 | 512 | 4 | 48 |
| Same prompts, lower budget (`pressure`) | 4 | 512 | 10 | 512 | 4 | 48 |
| Fresh reports (`unique`) | 4 | 3,072 | 10 | 512 | 4 | 48 |
| Serial | 1 | 3,072 | 10 | 512 | 2 | 24 |
| Wide prefill | 4 | 3,072 | 10 | 8,192 | 2 | 24 |
| Interrupt | 4 | 768 | 10 | 512 | 2 | 24 |

The three primary rows use seeds 29, 73, 29, 73. Version order is upstream first, candidate first, candidate first, upstream first for mixed and unique, reversed for pressure. Case order rotates across blocks. Each primary row contains only two distinct sets of prompts. Treat the paired blocks as descriptive repeats. Prompts within the same block share cache and scheduler state and cannot be treated as independent trials. The two blocks per control use one run per seed in opposite version order. The 16 smoke requests on each machine are excluded from summaries. Timed primary and control runs together account for 1,440 requests on each GPU.

## Longer runs with the same byte budget

After the M5 Pro capacity sweep, [the longer test](endurance.py) fixed the store at 3,072 MiB and compared 10 and 20 sequence slots on both machines. This is an exploratory follow-up. Each run serves four clients for 144 requests without emptying the cache between them. Warmup, the mix of reports and output limits stay the same. There are 108 long requests drawn from four documents and 36 one-offs. The first appearance of each document and all 36 one-offs are cold. At most 104 requests per run repeat a document.

The first block uses seed 315 and runs upstream with 10 slots, the candidate with 10, the candidate with 20 and upstream with 20. The second uses seed 831 and reverses that order. Each machine runs eight fresh processes and serves 1,152 additional requests. Each prompt appears under all four conditions within one seed.

Another GPU workload was active on the M5 Pro during these longer runs. This overlap came after the shorter primary blocks. The upstream ten-slot rate was 0.64 requests/s here and 0.82 in the short blocks. Load, seeds and run length differ, so the data cannot assign the gap to any one of them. Compare the ten-slot and twenty-slot results within the longer experiment on each machine.

The memory trace samples MLX active memory and its allocator cache after every store insertion without synchronizing the GPU. The data exclude allocations between samples. The separate active peak counter can exceed the largest recorded sample. In `windows.csv`, request statistics cover successive groups of 48 in submission order. Memory statistics cover thirds of the insertion sequence. Multiple requests overlap, so those two partitions need not cover the same time intervals. These are finite traces. They cannot establish steady-state memory use or rule out leaks.

## Reading the records

- **Throughput** divides total completed requests by summed wall time from starting the clients to the last end event in each run. The ratio is candidate throughput divided by upstream throughput. The block CSV also reports the individual ratios. The time spent cancelling requests remains in the denominator. Output-token throughput counts tokens of completed requests.
- **Time to first token** runs from submission to the first update containing token IDs. End latency uses the end event. The clock is monotonic. Percentiles pool completed requests in the same case, version and device. The median averages the two middle observations for even counts. The 95th percentile uses rank `ceil(0.95 × n)` starting at one. Each token in an update receives that update's timestamp. Inter-token gaps measure stream delivery and can include zeros.
- **Cache hit** means the engine reported a positive cached-token count. Reuse divides total reported cached tokens by total prompt tokens. Hit and reuse counts include interrupted requests. `blocks.csv` separates comparisons on completed candidate hits from completed misses. A missed request can still decode with other requests that hit. This breakdown is descriptive and cannot establish a cause.
- **Memory** records the store's reported bytes, optional bytes and entry count immediately after each insertion. Maxima can occur at different times. Pending state, model weights and live generation caches are outside that store measure. The separate MLX active peak resets after warmup and includes live arrays such as weights and intermediates. Neither measure represents process RSS or physical memory saved. Optional bytes use the difference between total bytes and the per-type accounting for full entries. The eviction counter counts pops from the full-entry LRU. Dropping an optional anchor alone does not increment it.
- **Outputs** differ when token IDs or finish reasons differ. The comparisons pair identical prompt hashes and record the first differing token using one-based positions. `batch_hist` counts emission group sizes. It cannot identify an exact GPU kernel or logits. The same-seed controls compare a version with itself on the repeated blocks. No LLM judge or assessment of correctness is involved.
- **Interruptions** are requested after the client observes at least four generated tokens on every sixth request starting at zero-based index two. More tokens can arrive before cancellation takes effect. The timed runs require a terminal event, consistent usage and no stranded commands. Cancelled streams are excluded from latency and output comparisons.

## Latency by prompt type

The exploratory [prompt breakdown](segments.csv) partitions each 192-request primary trace before inspecting the outputs. The `short` group contains one-off reports of 280, 790 or 1,310 source tokens. Longer reports are classed as `repeat` if they share at least 2,048 input tokens with an earlier submission in the same block, or `first` otherwise. A potential match may have been evicted, or its earlier request may still be running. These counts include every prompt, regardless of whether an anchor was found. Matching uses the block and submission index, with the input hash and generation limit checked on both sides.

The table reports how often the candidate had lower time to first token or completion time and how often the first eight emitted IDs differed. It pools each version's latencies separately for medians and p95. In a closed loop, the submission times and other work queued ahead of the same request can differ. This analysis describes the shared queue. It does not isolate the time taken inside a kernel or the direct effect of a hit on one request.

## Why use separate worker replays

The timed worker hooks record integer counters and call boundaries. They do not copy tensors to the host. [The diagnostic replay](counterfactual.py) instead synchronizes the GPU, hashes logical cache state at intermediate steps and drives a fixed worker sequence. The 48 prompts come from the first seed. This provides evidence about the path under study. Its timings would be misleading.

1. Run upstream and the candidate. At each candidate hit, compare the restored state hash to previously observed staged states for exactly the same token prefix.
2. On upstream, rebuild the skipped prefix from empty state using the recorded chunk sequence of the matched source. Reproduce subsequent prefill boundaries and check the worker schedule, pre-decode hashes, generated IDs and finish reasons. The recorded prefix length in this control describes recomputed work. It does not represent a real hit.
3. Disable reads on the candidate. Keep anchor splits, then remove them as a second control. On upstream, force the same splits as the first no-read run. These comparisons isolate a change in model call boundaries without using cached state.
4. Separately, [cancel](cancellation.py) a waiting, prefilling or decoding request while another request is present. Continue the same prompt or branch from its prefix, then compare a fresh call. Two budgets, two versions and four scenarios produce 16 checks per machine.

A successful forced replay is an existence result for those prompts and steps. It cannot identify the cause of every timed difference or guarantee equality on different models.

## Exploratory M5 Pro extensions

**Arrival schedules.** [extension.py](extension.py) fixes each request's release time before execution, independently of earlier completions. Each of 0.6, 1.2 and 1.8 nominal requests per second uses 48 requests, two fresh seeds (101 and 227) and both variants, for 576 requests. Eight successive gaps are 0.4, 0.4, 1.5, 1.7, 0.2, 0.3, 2.0 and 1.5 periods. The first request is due at zero. The finite trace has 47 gaps. Rate order reverses for the second seed and branch order flips within each rate. The rates were chosen after seeing the primary throughput. Scheduled latency starts at the due time, counting any submission delay. The CSV also includes latency from actual submission. Backlogs can grow across the trace. These finite bursts cannot establish a sustainable arrival rate or a service guarantee.

**Capacity.** The same two 48-request primary seeds run on the candidate at six additional byte limits with ten slots and four alternate slot limits at 3,072 MiB. This contributes 960 new requests. The 512 and 3,072 MiB ten-slot endpoints reuse the first two primary blocks without double counting. The order of the ten additional settings reverses on the second seed. Read this sweep as a cache coverage experiment. Only this report order, request mix and replacement policy were tested.

**Placement.** [policy.py](policy.py) tests whether capturing state only at the ends of pre-existing chunks can avoid extra model calls. The early policy takes an eligible end just before or on a stride boundary. The late policy takes the first eligible chunk that crosses it. Both can skip a boundary when a recent checkpoint covers it or the prompt is ending. In-process method overrides leave the candidate source on disk unchanged. The policy study uses two blocks per mixed or unique comparison and separate 4,096-token boundary probes. These results are separate from the measured branches and do not imply a change to the active pull request.

## Where the totals come from

Across the two devices, primary and control cases contribute 2,880 requests and the longer runs contribute 2,304. The fixed arrival and capacity sweeps contribute 576 and 960 additional requests on the M5 Pro, respectively. The total of 6,720 counts submitted requests, including cancellations. It excludes warmup, smoke tests, paired short generations, placement and diagnostic replays and the 480 serial transcript requests. Each entry in [the overview](overview.csv) groups paired closed-loop runs on a single device. The ratio uses total elapsed time for each version because the number of completions matches. The block extrema describe the observed range. They are not confidence bounds.

[The short-generation CSV](replication.csv) covers only the M1 Max. The corresponding M5 Pro values are in [the earlier summary](../summary.csv). Only the two original source versions and fixed snapshots identified there are compared. For the latest serving experiment, `main` always means the pinned upstream revision.

[The device-pair table](devices.csv) matches submissions across both versions and both machines, one row per case and block. Cache lengths include interrupted requests. Output, chunk-plan and emission-size comparisons use completed requests only. Differences between machines can reflect different schedules, implementations or arithmetic. The column `branch_changes_on_both` counts prompts where changing the revision changed the answer on each machine. The resulting answers need not match across machines.
