"""Audit the raw records and print a compact CSV. Uses only the standard library."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

if __package__:
    from .matrix import MODELS, ROOT, plan
else:
    from matrix import MODELS, ROOT, plan


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_request(req, cap, slots):
    require(re.fullmatch("[0-9a-f]{64}", req["prompt_hash"]), "invalid prompt digest")
    require(0 <= req["cached"] < req["n"], "invalid cached count")
    require(
        req["ids"] and all(type(i) is int and i >= 0 for i in req["ids"]),
        "empty or invalid token stream",
    )
    require(0 < req["ttft"] <= req["wall"] < 180_000, "invalid timing")
    require(
        req["peak"] - req["before"]["active"] == req["peak_extra"] >= 0,
        "inconsistent memory peak",
    )
    for state in (req["before"], req["after"]):
        require(
            0 <= state["optional"] <= state["stored"] <= cap,
            "cache byte limit exceeded",
        )
        require(0 <= state["entries"] <= slots, "cache slot limit exceeded")
        if not state["entries"]:
            require(state["stored"] == 0, "orphaned storage")


def request_id(req):
    return (req["prompt_hash"], req["n"])


def output(req):
    return (tuple(req["ids"]), req["reason"])


def check_row(r, args):
    pressure = args["pressure"]
    require(r["kind"] == ("pressure" if pressure else "workload"), "wrong workload")
    a, w = r["prefill"], r["warm"]
    c = a if pressure else r["cold"]
    cap = r["cap"] if pressure else args["cap"] if args["cap"] is not None else 2**63
    for req in (a, w, c):
        check_request(req, cap, args["slots"])
    require(request_id(w) == request_id(c), "different repeat prompts")
    require(
        a["cached"]
        == c["cached"]
        == a["before"]["entries"]
        == c["before"]["entries"]
        == 0,
        "initial request was not cold",
    )
    for key in ("stored", "optional", "entries"):
        require(a["after"][key] == w["before"][key], "discontinuous cache")
    require(r["exact"] is (output(w) == output(c)), "incorrect equality flag")
    require(
        w["reason"] in ("length", "stop") and c["reason"] in ("length", "stop"),
        "failed completion",
    )
    if w["reason"] == "length":
        require(len(w["ids"]) == args["tokens"], "truncated generation")
    if pressure:
        require(cap == args["cap"] + r["delta"], "wrong cap")
        return str(r["delta"])
    case = r["case"]
    require(
        w["cached"] <= r["shared"] <= min(w["n"], a["n"]),
        "reused beyond matching prefix",
    )
    require(
        (
            a["reason"] == "cancelled"
            if case == "cancel"
            else a["reason"] in ("length", "stop")
        ),
        "unexpected prefill outcome",
    )
    if case.isdecimal():
        require(r["shared"] == int(case), "wrong fork")
    elif case.startswith("edit"):
        require(
            r["shared"] == int(case[4:]) and w["n"] == a["n"] == args["size"],
            "wrong edit",
        )
    elif case in ("cancel", "cut"):
        require(r["shared"] == args["size"], "wrong prefix")
        if case == "cut":
            require(w["n"] == r["shared"] + 1, "wrong decode boundary")
    elif case == "same":
        require(
            request_id(a) == request_id(w) and w["n"] == args["size"], "wrong repeat"
        )
    else:
        require(case == "chat" and r["shared"] >= args["size"], "wrong chat transcript")
    return case


def check_sources(meta, variant):
    manifest = json.loads((ROOT / "variants" / "sources.json").read_text())
    expected_files = {
        path.removeprefix("mlx_lm/"): digest
        for path, digest in manifest["files"][variant].items()
        if path.startswith("mlx_lm/")
    }
    require(meta["code"] == expected_files, "different MLX-LM source")
    for script in ("engine_probe.py", "workloads.py", "run.py", "matrix.py"):
        require(
            meta["harness"][script]
            == hashlib.sha256((ROOT / script).read_bytes()).hexdigest(),
            f"{script} differs from measured version",
        )


def load_file(path, spec, variant, *, verify_source=True):
    name, _, model, repeats, extra = spec
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    require(rows, "empty file")
    meta = rows.pop(0)
    args = meta["args"]
    pressure = "--pressure" in extra
    require(
        meta["kind"] == "metadata" and meta["variant"] == args["variant"] == variant,
        "wrong variant",
    )
    require(
        (meta["model"], meta["snapshot"])
        == MODELS[model]
        == (args["model"], args["revision"]),
        "model or revision changed",
    )
    require(
        args["repeats"] == repeats and args["pressure"] == pressure, "wrong trial plan"
    )
    require(
        args["size"] == 4096
        and args["tokens"] == (1 if pressure else 8)
        and args["slots"] == (1 if pressure else 10),
        "wrong trial shape",
    )
    for flag, key, default in (
        ("--step", "step", 512),
        ("--seed", "seed", 2054),
        ("--slack", "slack", 51511296),
        ("--cap", "cap", None),
    ):
        expected = int(extra[extra.index(flag) + 1]) if flag in extra else default
        require(args[key] == expected, f"wrong {key}")
    if verify_source:
        check_sources(meta, variant)
    if pressure:
        calibration = rows.pop(0)
        require(
            calibration["kind"] == "calibration" and calibration["cap"] == args["cap"],
            "wrong calibration",
        )
        request = calibration["calibration"]
        check_request(request, 2**63, 1)
        state = request["after"]
        require(
            state["stored"] - state["optional"] == args["cap"],
            "full entry size changed",
        )
        cases = ["-1", "0", "1", str(args["slack"])]
    else:
        require(args["cases"] == extra[extra.index("--cases") + 1], "unexpected cases")
        cases = args["cases"].split(",")
    remaining = {(c, i) for c in cases for i in range(repeats)}
    records = []
    for r in rows:
        case = check_row(r, args)
        key = (case, r["trial"])
        require(key in remaining, f"unexpected or duplicate trial {name} {key}")
        remaining.remove(key)
        records.append((case, r))
    require(not remaining, f"missing cases {remaining}")
    return meta, records


def audit(root, *, complete=True, experiments=plan):
    groups = defaultdict(list)
    inputs, codes, outputs, environment = {}, {}, {}, None
    expected = {
        f"{spec[0]}-{v}.jsonl": (spec, v) for spec in experiments() for v in spec[1]
    }
    found = {path.name for path in root.glob("*.jsonl")}
    require(found and found <= expected.keys(), "missing run or unexpected files")
    if complete:
        require(found == expected.keys(), f"missing files {set(expected) - found}")
        require(not list(root.glob("*.incomplete")), "incomplete run")
    for filename in sorted(found):
        spec, variant = expected[filename]
        try:
            meta, rows = load_file(root / filename, spec, variant)
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ValueError(f"{filename} failed validation ({exc})") from exc
        env = {
            k: meta[k]
            for k in ("mlx", "hardware", "os", "python", "ram", "transformers")
        }
        if environment is None:
            environment = env
        require(env == environment, "hardware or runtime changed")
        require(
            codes.setdefault(variant, meta["code"]) == meta["code"],
            f"source changed for {variant}",
        )
        tag = "reuse" if spec[0].startswith("reuse") else spec[0].split("_block")[0]
        for case, r in rows:
            sig = request_id(r["prefill"]), request_id(r["warm"]), r.get("shared")
            key = (tag, case)
            require(inputs.setdefault(key, sig) == sig, f"prompts changed for {key}")
            cold = r.get("cold", r["prefill"])
            outputs.setdefault(key, set()).add(output(cold))
            groups[tag, case, variant].append(r)
    require(
        len({json.dumps(c, sort_keys=True) for c in codes.values()}) == len(codes),
        "two variant names point at the same implementation",
    )
    return groups, {k: len(v) for k, v in outputs.items() if len(v) > 1}


def summaries(groups):
    for (tag, case, variant), rows in sorted(groups.items()):
        warm = sorted(r["warm"]["ttft"] for r in rows)
        n = len(rows)

        def med(which, key, records=rows):
            return round(
                statistics.median(r.get(which, r["prefill"])[key] for r in records), 3
            )

        yield {
            "group": tag,
            "case": case,
            "variant": variant,
            "n": n,
            "exact": sum(r["exact"] for r in rows),
            "cached_tokens": med("warm", "cached"),
            "cold_ms": med("cold", "ttft"),
            "warm_ms": round(statistics.median(warm), 3),
            "p95_warm_ms": round(warm[math.ceil(n * 0.95) - 1], 3) if n >= 20 else "",
            "primed_bytes": statistics.median(
                r["prefill"]["after"]["stored"] for r in rows
            ),
            "optional_bytes": statistics.median(
                r["prefill"]["after"]["optional"] for r in rows
            ),
            "warm_peak_bytes": med("warm", "peak"),
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument(
        "--subset", action="store_true", help="Check a subset of completed files"
    )
    args = p.parse_args()
    groups, variations = audit(args.results, complete=not args.subset)
    rows = list(summaries(groups))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    comparisons = sum(r["n"] for r in rows)
    mismatches = sum(r["n"] - r["exact"] for r in rows)
    print(
        f"Checked {comparisons} pairs, {mismatches} warm/cold mismatches. "
        f"Groups with varying cold outputs {variations}",
        file=sys.stderr,
    )
    if mismatches or variations:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
