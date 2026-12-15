"""Check the serial transcript experiment without loading MLX."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

from audit import REFERENCE
from design import HERE, MIB, REPO, SNAPSHOT, SOURCE, digest, require, sha
from records import records
from rewind import INPUT_HASH, TYPES, cases, filename, history, inputs, version


def response(row):
    return row["ids"], row["reason"]


def check_request(row, tokens, limit, cached):
    require(
        (row["prompt_hash"], row["n"]) == (digest(tokens), len(tokens)),
        "transcript hash",
    )
    require(type(row["cached"]) is int and row["cached"] == cached, "cache position")
    ids = row["ids"]
    require(
        isinstance(ids, list)
        and 0 < len(ids) <= limit
        and all(type(t) is int and t >= 0 for t in ids),
        "generated IDs",
    )
    require(
        row["reason"] == "eos" or (row["reason"] == "length" and len(ids) == limit),
        "finish",
    )


def first_difference(left, right):
    a, b = left["ids"], right["ids"]
    return next(
        (j for j, (x, y) in enumerate(zip(a, b), 1) if x != y),
        min(len(a), len(b)) + 1 if a != b else "",
    )


def check(block, repeat, arm, quick=False):
    key = version(arm)
    meta = block["meta"]
    require(
        (block["arm"], block["repeat"], block["quick"]) == (arm, repeat, quick),
        "wrong block",
    )
    require(
        (block["step"], block["slots"], block["cap"])
        == (512, 10, 0 if arm == "no-store" else 3072 * MIB),
        "cache settings",
    )
    require(
        block["source"] == sha(HERE / "rewind.py") and block["inputs"] == INPUT_HASH,
        "rewind source",
    )
    require(
        meta["variant"] == key
        and meta["code"]
        == {
            p[7:]: h for p, h in SOURCE["files"][key].items() if p.startswith("mlx_lm/")
        },
        "engine",
    )
    require(
        (meta["model"], meta["snapshot"], meta["harness"])
        == (REPO, SNAPSHOT, REFERENCE),
        "weights or harness",
    )
    plan = [(ex, kind) for ex in inputs() for kind in TYPES]
    if quick:
        plan = plan[:1]
    require(len(block["records"]) == len(plan), "record count")
    refs = {}
    rows = []
    for r, (ex, kind) in zip(block["records"], plan, strict=True):
        n = ex["stop"]
        require((r["stop"], r["kind"]) == (n, kind), "wrong transcript")
        short = ex["prompt"]
        ref, early, first, again = [
            r[k] for k in ("reference", "earlier", "first", "again")
        ]
        check_request(ref, short, 32, 0)
        require(refs.setdefault(n, ref) == ref, "reference drift")
        long = history(ex, ref["ids"], kind)
        check_request(early, long, 3, 0)
        check_request(first, short, 32, 0)
        check_request(again, short, 32, 0 if arm == "no-store" else n)
        rows.append(
            dict(
                repeat=repeat,
                arm=arm,
                prompt_tokens=n + 1,
                kind=kind,
                history_hash=early["prompt_hash"],
                matches_local=int(long == history(ex, ref["ids"], "local")),
                cached=again["cached"],
                cold_changed=int(response(ref) != response(first)),
                first_id=first["ids"][0],
                repeat_id=again["ids"][0],
                first_different_token=first_difference(first, again),
                reason_changed=int(first["reason"] != again["reason"]),
                repeat_changed=int(response(first) != response(again)),
            )
        )
    # Each reference is sent once per length. Its record is shared across histories.
    return rows, len(refs) + 3 * len(rows)


def read(folder, quick=False, validate_runtime=None):
    plan = list(cases(quick))
    found = {p.name for p in folder.iterdir() if p.suffix in (".json", ".incomplete")}
    require(found == {filename(i, a) for i, a in plan}, "wrong rewind matrix")
    results = []
    count = 0
    machine = None
    for i, a in plan:
        block = json.loads((folder / filename(i, a)).read_text())
        meta = block["meta"]
        if validate_runtime:
            validate_runtime(meta)
        fingerprint = tuple(
            meta[k] for k in ("os", "hardware", "ram", "python", "mlx", "transformers")
        )
        if machine is None:
            machine = fingerprint
        require(machine == fingerprint, "inconsistent machine")
        rows, n = check(block, i, a, quick)
        results.extend(rows)
        count += n
    require(count == (4 if quick else 240), "wrong number of requests")
    return results, count


def render(rows):
    f = io.StringIO()
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return f.getvalue()


def summary(root, validate_runtime=None, devices=("m5", "m1")):
    data = []
    total = 0
    fixed = {}
    for device in devices:

        def check_device(meta, dev=device):
            if validate_runtime:
                validate_runtime(meta, dev)

        rows, n = read(
            root / "results" / device / "rewind", validate_runtime=check_device
        )
        for row in rows:
            if row["kind"] == "fixed":
                k = row["prompt_tokens"]
                require(
                    fixed.setdefault(k, row["history_hash"]) == row["history_hash"],
                    "fixed history changed",
                )
            data.append(dict(device=device, **row))
        total += n
    return render(data), total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--write", action="store_true", help="Rebuild the archived two-machine summary"
    )
    args = parser.parse_args()
    if args.folder:
        require(not args.write, "use stdout for new runs")
        print(render(read(args.folder, args.quick)[0]), end="")
    else:
        require(not args.quick, "specify a directory")
        with records() as root:
            data, total = summary(root)
        dest = HERE / "rewind.csv"
        if args.write:
            dest.write_text(data)
        require(dest.read_text() == data, "stale serial transcript results")
        print(f"Verified {total} serial transcript requests.")
