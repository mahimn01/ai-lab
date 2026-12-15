"""Verify the data release without MLX, a network connection or a GPU."""

from __future__ import annotations

import argparse
import csv
import io
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from audit import audit, products, prompt
from breakdown import products as block_products
from controls import verify_diagnostics, verify_policies
from design import HERE, require, sha
from endurance_audit import check as check_endurance
from extension import configuration
from extension import jobs as extension_jobs
from extra_audit import product
from overview import cross_device, overview
from records import records
from rewind_audit import summary as rewind_summary
from segments import segments

BASE = "mlx-lm-2154-benchmarks-57c68c9"
DIGEST = "cd61ebce8533af0ddb72f9e4629ff583bae6771ea479dc836878d5eccf3fadcd"
GROUPS = (
    "reuse0",
    "reuse1",
    "reuse2",
    "reuse3",
    "budget",
    "edges",
    "edits",
    "attention",
    "ragged",
    "long4",
    "long9",
)
LABELS = ("main", "revised")
DEVICES = {"m1": ("Apple M1 Max", 32), "m5": ("Apple M5 Pro", 64)}


def compare(original, replica):
    """Require the same code, model, prompt hashes, cases, seeds and software."""
    left, right = ([json.loads(l) for l in t.splitlines()] for t in (original, replica))
    m5, m1 = left.pop(0), right.pop(0)
    for k, (label, gb) in DEVICES.items():
        m = m5 if k == "m5" else m1
        require(m["hardware"] == label and m["ram"] == gb * 1024**3, "wrong hardware")
    for key in (
        "args",
        "code",
        "harness",
        "mlx",
        "python",
        "os",
        "model",
        "snapshot",
        "variant",
        "transformers",
    ):
        require(m5[key] == m1[key], "replication differs in " + key)
    totals = {"pairs": 0, "warm_changes": 0, "cold_changes": 0, "reuse_changes": 0}
    for a, b in zip(left, right, strict=True):
        require(a["kind"] == b["kind"], "replication workload")
        if a["kind"] == "calibration":
            require(a["cap"] == b["cap"], "calibration")
            continue
        for k in ("trial", "case", "delta", "shared", "cap"):
            require(a.get(k) == b.get(k), "replication " + k)
        for k in ("prefill", "warm", "cold"):
            if k not in a:
                require(k not in b, "unexpected cold run")
                continue
            require(
                all(a[k][key] == b[k][key] for key in ("n", "prompt_hash")),
                "replication prompt",
            )
        totals["pairs"] += 1
        for key in ("warm", "cold"):
            x, y = a.get(key, a["prefill"]), b.get(key, b["prefill"])
            totals[key + "_changes"] += int(
                (x["ids"], x["reason"]) != (y["ids"], y["reason"])
            )
        totals["reuse_changes"] += int(a["warm"]["cached"] != b["warm"]["cached"])
    return totals


def replica(directory, archive, groups=GROUPS):
    require(sha(archive) == DIGEST, "reference ZIP mismatch")
    copied = {}
    expected = {f"{tag}-{v}.jsonl" for tag in groups for v in LABELS}
    found = {
        p.name for p in directory.iterdir() if p.suffix in (".jsonl", ".incomplete")
    }
    require(found == expected, "incomplete model matrix")
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory() as temp:
        for file in sorted(expected):
            original = z.read(BASE + "/results/" + file).decode()
            copied[file] = compare(original, (directory / file).read_text())
        # Use only the known validator and its dependencies from the pinned ZIP.
        root = Path(temp)
        for rel in (
            "validate.py",
            "matrix.py",
            "engine_probe.py",
            "run.py",
            "workloads.py",
            "variants/sources.json",
        ):
            target = root / rel
            target.parent.mkdir(exist_ok=True, parents=True)
            target.write_bytes(z.read(BASE + "/bench/" + rel))
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-E",
                "-s",
                str(root / "validate.py"),
                str(directory.resolve()),
                "--subset",
            ],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
    rows = list(csv.DictReader(io.StringIO(proc.stdout)))
    pairs = sum(int(row["n"]) for row in rows)
    require(sum(v["pairs"] for v in copied.values()) == pairs, "pair count")
    require(
        (directory.parent / "replication.csv").read_text() == proc.stdout,
        "stale replication CSV",
    )
    if groups == GROUPS:
        require(pairs == 186, "incomplete replication")
    return {k: sum(v[k] for v in copied.values()) for k in next(iter(copied.values()))}


def runtime(meta, device):
    chip, mem = DEVICES[device]
    require(meta["hardware"] == chip and meta["ram"] == mem * 1024**3, "wrong machine")
    for key, v in {
        "python": "3.13.18",
        "mlx": "0.32.5",
        "os": "27.2.1",
        "transformers": "5.27.0",
    }.items():
        require(meta[key] == v, "runtime mismatch " + key)


def audit_release(root, devices=("m5", "m1"), extras=True):
    reference = {}
    endurance_reference = None
    total = 0
    for device in devices:
        folder = root / device
        smoke = audit(folder, ["smoke"])
        runs = audit(folder, ["primary", "controls"])
        for name, text in products(runs).items():
            require((folder / name).read_text() == text, "stale " + device + "/" + name)
        for r in {**smoke, **runs}.values():
            runtime(r["meta"], device)
            for row in r["rows"]:
                index = (r["seed"], r["config"]["unique"], row["index"])
                require(
                    reference.setdefault(index, prompt(row)) == prompt(row),
                    "prompt changed between machines",
                )
        n = sum(len(r["rows"]) for r in runs.values())
        require(n == 1440, "wrong request count")
        print(f"{device} verified {n} measured requests plus smoke tests")
        total += n
        if not extras:
            continue
        require(
            (folder / "blocks.csv").read_text()
            == block_products(folder, device == "m5"),
            "stale block breakdown",
        )
        long = check_endurance(folder)
        if endurance_reference is None:
            endurance_reference = long
        require(long == endurance_reference, "inconsistent endurance prompts")
        extra_count = sum(map(len, long.values()))
        require(extra_count == 1152, "endurance count")
        print(f"{device} verified {extra_count} endurance requests")
        total += extra_count
        for label, fn in [
            ("diagnostics", verify_diagnostics),
            ("policies", verify_policies),
        ]:
            if device == "m1" and label == "policies":
                continue
            expected = (
                json.dumps(
                    fn(folder / label, runs), sort_keys=True, indent=2, allow_nan=False
                )
                + "\n"
            )
            require(
                (folder / (label + ".json")).read_text() == expected, "stale " + label
            )
        if device == "m5":
            for plan in ("capacity", "rates"):
                require(
                    (folder / (plan + ".csv")).read_text()
                    == product(folder, plan, runs),
                    "stale " + plan,
                )
                n = sum(
                    configuration(name, b)[0].count
                    for name, b, _ in extension_jobs(plan)
                )
                require(
                    n == {"rates": 576, "capacity": 960}[plan],
                    "unexpected extension count",
                )
                print(f"{device} verified {n} additional {plan} requests")
                total += n
    return total


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=HERE.parent / (BASE + ".zip"))
    args = p.parse_args()
    with records() as root:
        reported = replica(root / "replication", args.archive)
        print("M1 Max replication vs archived M5 Pro", reported)
        total = audit_release(root / "results")
        require(total == 6720, "overall request count")
        require(
            cross_device(root) == (HERE / "devices.csv").read_text(),
            "stale device comparisons",
        )
        require(overview(root) == (HERE / "overview.csv").read_text(), "stale overview")
        require(segments(root) == (HERE / "segments.csv").read_text(), "stale segments")
        details, serial = rewind_summary(root, runtime)
        require(
            serial == 480 and details == (HERE / "rewind.csv").read_text(),
            "stale transcript data",
        )
        print(f"Verified {serial} additional serial transcript requests.")
        print(
            f"Verified {total} serving requests on two devices, excluding smoke tests."
        )
    print("All archived traces, controls and summaries verified.")


if __name__ == "__main__":
    main()
