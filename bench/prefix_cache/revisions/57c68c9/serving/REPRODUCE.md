# Reproduce the serving experiments

The published records and the following commands use two source trees. `main` means upstream [c99e51b](https://github.com/ml-explore/mlx-lm/commit/c99e51b51c2914022b053df4c9dab71de7cfe123). `revised` means [57c68c9](https://github.com/ml-explore/mlx-lm/pull/2154/commits/57c68c9f30915a8a8839884040a422aa58538c42). Both are fixed even if the branches or pull request change. See the [manifest](sources.json) for all five changed files and the patch hash.

## Check the published data offline

From the [revision directory](../), keep both ZIPs and the serving checksum together, or extract the complete serving ZIP. The Git tree keeps one compressed copy of the raw traces. The verifier reads them from the adjacent ZIP in a temporary directory. The standalone download contains the same traces uncompressed and includes its own copy of the original ZIP. Start inside `serving/`. The original ZIP is pinned to SHA-256 `cd61ebce8533af0ddb72f9e4629ff583bae6771ea479dc836878d5eccf3fadcd`. No GPU, downloaded model or project installation is needed. Use Python 3.13 and the standard library.

```sh
python3 -B verify.py
python3 -B test_audit.py
```

For a standalone download, verify the outer archive against the [checksum](https://github.com/mahimn01/ai-lab/blob/main/bench/prefix_cache/revisions/57c68c9/mlx-lm-2154-serving-57c68c9.zip.sha256) before extraction. On macOS, run `shasum -a 256 -c mlx-lm-2154-serving-57c68c9.zip.sha256` in its directory. After extraction, the optional command `shasum -a 256 -c SHA256SUMS` from the bundle root checks every file inside.

The verifier checks the original ZIP before running its validator on the replication. It checks the device, software, file coverage, source fingerprints, input hashes, token usage, prefill progress, event order, cancellation, cache limits and drainage. It rebuilds summaries from individual requests and checks them against the saved files. The unit tests also inject corrupt records. These steps check the recorded data and arithmetic. Independent timing verification requires new measurements.

## Set up the rerun

The examples use a fresh working directory on an Apple silicon Mac, Git, unzip and uv. Keep the original ZIP next to this directory. The bundled preparation script exports upstream, applies the licensed patch to the alternate tree and checks the hashes. No checkout or branch is modified. The package lock is for the measured macOS arm64 configuration.

```sh
set -eu
work=$(mktemp -d)
ref=mlx-lm-2154-benchmarks-57c68c9
unzip -q "../$ref.zip" -d "$work"
base="$work/$ref"
git init -q "$work/repo"
git -C "$work/repo" fetch --no-tags --depth=1 \
  https://github.com/ml-explore/mlx-lm.git c99e51b51c2914022b053df4c9dab71de7cfe123
uv venv --python 3.13.18 "$work/env"
py="$work/env/bin/python"
uv pip install --python "$py" -r requirements.txt
"$py" -B "$base/prepare.py" "$work/repo" "$work/trees"
"$work/env/bin/hf" download mlx-community/Qwen3.5-4B-4bit \
  --revision 0e7ffd5c629ef7719d4cbc04069232580bfa9d9c --include '*.json' --include '*.safetensors' --include '*.jinja'
out="$work/measurements"
printf 'Rerun directory %s\n' "$work"
```

The remaining serving commands select the hashed local models, disable downloads and leave precision at the MLX default. Run the jobs one at a time. Keep the Mac powered and avoid other GPU work. Expect a sustained load for the full set. All prompts are generated locally. The full experiment takes considerably longer than a smoke test.

## Start with 16 requests

```sh
"$py" -B suite.py --trees "$work/trees" --reference "$base" --out "$out/smoke" --plan smoke
"$py" -B audit.py "$out" --plans smoke
```

Each command starts a new engine per case and variant. A smoke test checks basic work accounting and cancellation. It does not estimate the main performance result.

## Check repeated requests after a longer transcript

The short version sends four measured requests to the candidate. Inspect the last two completions of the same prompt. The full run repeats three prompt lengths, three ways of constructing the history and four cache settings. It uses fresh processes and reverses setting order on the second pass.

```sh
"$py" -B rewind.py run --trees "$work/trees" --reference "$base" --out "$out/quick" --quick
"$py" -B rewind_audit.py "$out/quick" --quick
"$py" -B rewind.py run --trees "$work/trees" --reference "$base" --out "$out/rewind"
"$py" -B rewind_audit.py "$out/rewind" > "$out/rewind.csv"
```

The last column is 1 when IDs or finish reason changed on the repeat. A blank first-difference position means no token changed. The input, hit and source checks pass independently of the answer. Match the fixed history by its SHA-256 across machines and check `matches_local` before comparing the other histories. See [the archived observations](rewind.csv).

## Measure concurrency, memory and cancellation

```sh
for plan in primary controls
do
  "$py" -B suite.py --trees "$work/trees" --reference "$base" --out "$out/$plan" --plan "$plan"
done
"$py" -B audit.py "$out" --write
"$py" -B audit.py "$out" --check
"$py" -B breakdown.py "$out" --write
"$py" -B diagnose.py --trees "$work/trees" --reference "$base" --out "$out/diagnostics"
"$py" -B controls.py "$out" --only diagnostics --write
"$py" -B controls.py "$out" --only diagnostics --check
```

Use `--resume` on the runner only to skip completed files with the same sources and configuration. After an interruption, inspect and move the affected `.incomplete` file outside the results tree first. The audit rejects gaps and partial files. Use a fresh output directory for a new experiment. The release verifier checks exactly the two archived machines. Use the individual audit scripts for new machines.

## Check the longer slot experiment

Run this after the primary study. It adds two 144-request blocks per version and slot count. The second block reverses all four treatments and uses a second fresh seed.

```sh
"$py" -B endurance.py --trees "$work/trees" --reference "$base" --out "$out/endurance"
"$py" -B endurance_audit.py "$out" --write
"$py" -B endurance_audit.py "$out"
```

## Run the exploratory extensions

The published placement variants, fixed arrival schedules and cache size sweeps use only the M5 Pro. These extensions compare to the primary run above. The placement script patches methods in its own process. It does not edit the checked sources.

```sh
"$py" -B policies.py --trees "$work/trees" --reference "$base" --out "$out/policies"
"$py" -B controls.py "$out" --only policies --write
"$py" -B controls.py "$out" --check
for plan in rates capacity
do
  "$py" -B extension.py --trees "$work/trees" --reference "$base" --out "$out/$plan" --plan "$plan"
done
"$py" -B extra_audit.py "$out" --write
"$py" -B extra_audit.py "$out" --check
"$py" -B breakdown.py "$out" --rates --write
```

## Repeat the original 186 warm and cold comparisons

These short requests use the original runner from the reference ZIP. They are a separate experiment from the concurrent requests. The additional snapshots bring the total download to about 11 GB including the 4B hybrid model. For a short 4B check, skip the additional downloads and pass `--only edges` to the matrix command.

```sh
"$work/env/bin/hf" download mlx-community/Qwen3.5-9B-4bit \
  --revision 8b2b98c00a6b4d291155e4890773ca8f769aee53 --include '*.json' --include '*.safetensors' --include '*.jinja'
"$work/env/bin/hf" download mlx-community/Qwen3-4B-4bit \
  --revision 4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25 --include '*.json' --include '*.safetensors' --include 'merges.txt'
unset MLX_ENABLE_TF32
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
"$py" -B "$base/bench/matrix.py" --out "$work/replication" \
  --tree main="$work/trees/main" --tree revised="$work/trees/revised"
"$py" -B "$base/bench/validate.py" "$work/replication" --subset > "$work/replication.csv"
```

The `--subset` flag selects two versions of a runner originally designed for four. The archive verifier separately enforces all 22 files and 186 comparisons. Trial order and workload definitions are in the pinned reference. The models retain their respective licenses and are not redistributed. See [LICENSE](LICENSE) for this harness and `bench/variants/LICENSE` inside the reference for the original MLX-LM source license.
