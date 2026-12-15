"""Audit worker replays, cancellations and placement experiments without running MLX."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from audit import audit, check_run, compare, prompt, summarize
from design import CASES, HERE, MIB, require, sha
from diagnose import ARMS
from policies import jobs

BURST = "214da8acaab7458883c706284f76842ebd0b8af4cfe8a43e80fe6ba85732a808"


def load(path):
    return json.loads(path.read_text())


def digest_ok(value):
    return isinstance(value, str) and len(value) == 64 and int(value, 16) > 0


def files(root, names):
    present = {p.name for p in root.iterdir() if p.suffix in (".json", ".incomplete")}
    require(present == set(names), f"missing or unexpected files in {root}")


def output(row):
    return (row["ids"], row["reason"])


def differences(first, second):
    rows = list(zip(first["rows"], second["rows"], strict=True))

    def diff(key):
        return sum(a[key] != b[key] for a, b in rows)

    require(all(prompt(a) == prompt(b) for a, b in rows), "mismatched replay prompts")
    return {
        "requests": len(rows),
        "states_different": diff("before_decode"),
        "chunks_different": diff("chunks"),
        "outputs_different": sum(output(a) != output(b) for a, b in rows),
        "different_rows": [a["index"] for a, b in rows if output(a) != output(b)],
        "reasons_different": diff("reason"),
        "same_schedule": first["steps"] == second["steps"],
        "restorations_different": sum(
            a.get("restored") != b.get("restored") for a, b in rows
        ),
    }


def check_replay(run, arm, case, template):
    cfg = CASES[case]
    require(
        run["meta"] == template["meta"]
        and run["arm"] == arm
        and run["case"] == case
        and run["block"] == 0
        and run["drained"] is True,
        "replay config",
    )
    require(
        run["source"] == sha(HERE / "counterfactual.py")
        and run["design"] == sha(HERE / "design.py")
        and run["burst"] == BURST,
        "replay source drift",
    )
    submitted = []
    counts = Counter()
    for arrivals, emitted in run["steps"]:
        submitted.extend(arrivals)
        require(
            len(set(emitted)) == len(emitted) <= cfg.clients
            and set(emitted) <= set(submitted),
            "invalid emits",
        )
        counts.update(emitted)
    require(submitted == list(range(cfg.count)), "missing replay submission")
    for i, (r, real) in enumerate(zip(run["rows"], template["rows"], strict=True)):
        require(
            r["index"] == i
            and prompt(r) == prompt(real)
            and r["limit"] == real["limit"],
            "replay inputs",
        )
        require(
            0 < len(r["ids"]) == counts[i] <= r["limit"]
            and all(type(x) is int and x >= 0 for x in r["ids"]),
            "replay count",
        )
        require(
            r["reason"] in ("eos", "length", "stop_string")
            and (r["reason"] != "length" or counts[i] == r["limit"]),
            "replay finish",
        )
        require(digest_ok(r["before_decode"]), "missing decode hash")
        pos = 0
        for end in r["prefix"]:
            require(pos < end <= pos + cfg.step, "prefix gap")
            pos = end
        require(pos == r["cached"] <= r["shared"], "impossible prefix length")
        for left, right in r["chunks"]:
            require(pos == left < right <= left + cfg.step, "chunk gap")
            pos = right
        require(pos == r["n"] - 1, "incomplete replay")
        for pos, h in r["stages"]:
            require(
                arm == "aligned"
                and digest_ok(h)
                and pos % 2048 == 0
                and pos in [b for _, b in r["chunks"]],
                "invalid staged state",
            )
        if r["cached"]:
            require(
                arm in ("aligned", "recompute") and digest_ok(r["restored"]),
                "unreported source",
            )
            if arm == "aligned":
                require(0 <= r["origin"] < i, "invalid parent")
                parent = run["rows"][r["origin"]]
                candidates = [h for end, h in parent["stages"] if end == r["cached"]]
                require(
                    parent["doc"] == r["doc"] and candidates, "missing source state"
                )
                require(
                    (r["restored"] in candidates) == r["anchor_match"],
                    "incorrect restoration flag",
                )
                require(
                    type(r["anchor_match"]) is bool
                    and r["prefix"]
                    == parent["prefix"]
                    + [b for _, b in parent["chunks"] if b <= r["cached"]],
                    "prefix history",
                )
        else:
            require(
                "restored" not in r and r["origin"] is r["anchor_match"] is None,
                "spurious prefix",
            )


def verify_diagnostics(root, runs):
    result = {}
    for case in ("mixed", "unique"):
        folder = root / case
        arms = {
            a: v
            for a, v in ARMS.items()
            if case == "mixed" or a not in ("aligned", "recompute")
        }
        files(folder, [a + ".json" for a in arms])
        data = {arm: load(folder / (arm + ".json")) for arm in arms}
        for arm, run in data.items():
            check_replay(run, arm, case, runs[case, 0, arms[arm]])
        pairs = [
            ("main", "without_reads"),
            ("main", "without_splits_or_reads"),
            ("without_reads", "force_splits"),
        ]
        if case == "mixed":
            pairs.extend([("main", "aligned"), ("aligned", "recompute")])
        for arm, control in pairs:
            if control in ("recompute", "force_splits"):
                for a, b in zip(data[arm]["rows"], data[control]["rows"], strict=True):
                    require(
                        (a["prefix"], a["cached"], a["chunks"])
                        == (b["prefix"], b["cached"], b["chunks"]),
                        "control drift",
                    )
        result[case] = {f"{a}_vs_{b}": differences(data[a], data[b]) for a, b in pairs}
        if "aligned" in data:
            hits = [r for r in data["aligned"]["rows"] if r["cached"]]
            result[case]["anchors"] = {
                "hits": len(hits),
                "matched": sum(r["anchor_match"] for r in hits),
                "total_cached": sum(r["cached"] for r in hits),
                "stages": sum(len(r["stages"]) for r in data["aligned"]["rows"]),
            }
    result["cancellations"] = verify_cancellations(root / "cancel", runs)
    return result


def verify_cancellations(folder, runs):
    files(folder, ("main.json", "revised.json"))
    inputs = {}
    rows = []
    for variant in ("main", "revised"):
        run = load(folder / (variant + ".json"))
        require(
            run["meta"] == runs["mixed", 0, variant]["meta"]
            and run["source"] == sha(HERE / "cancellation.py"),
            "cancellation provenance",
        )
        cases = ("waiting", "prefill_continue", "prefill_branch", "decode_branch")
        require(
            [(r["case"], r["cap_mib"]) for r in run["trials"]]
            == [(c, cap) for cap in (3072, 512) for c in cases],
            "missing cancellations",
        )
        for r in run["trials"]:
            c = r["case"]
            stopped, peer, warm, cold = [
                r[k] for k in ("cancelled", "other", "resumed", "cold")
            ]
            at = r["at"]
            require(
                stopped["reason"] == "cancelled"
                and len(stopped["ids"]) == at["generated"]
                and peer["ids"]
                and peer["reason"] != "cancelled",
                "cancellation incomplete",
            )
            point = {
                "waiting": (0, 0),
                "prefill": (2560, 0),
                "decode": (stopped["n"] - 1, 4),
            }[c.split("_")[0]]
            require((at["prefilled"], at["generated"]) == point, "wrong phase")
            require(
                r["shared"] == (2200 if c == "prefill_branch" else 4096),
                "shared length",
            )
            require(
                0 <= warm["cached"] <= min(at["prefilled"], r["shared"])
                and cold["cached"] == 0,
                "cancel reuse",
            )
            require(
                warm["prompt_hash"] == cold["prompt_hash"]
                and cold["n"] == warm["n"]
                and warm["ids"]
                and cold["ids"],
                "followup identity",
            )
            sig = (r["cancelled_prompt"], r["peer_prompt"], cold["prompt_hash"])
            require(inputs.setdefault(c, sig) == sig, "cancellation inputs")
            require(
                all(r["drained"][k] == 0 for k in ("entries", "stored", "optional"))
                and 0
                <= r["before"]["optional"]
                <= r["before"]["stored"]
                <= r["cap_mib"] * MIB,
                "post-cancel store",
            )
            rows.append(
                {
                    "variant": variant,
                    "case": c,
                    "cap_mib": r["cap_mib"],
                    "cached": warm["cached"],
                    "matches_cold": output(warm) == output(cold),
                    "peer_completed": peer["reason"],
                }
            )
    return rows


def verify_policies(folder, runs):
    files(folder, [f"{c}-{b}-{p}.json" for p, c, b in jobs()])
    result = {"boundaries": [], "traces": []}
    seen = {}
    for policy, case, block in jobs():
        r = load(folder / f"{case}-{block}-{policy}.json")
        require(
            r["source"] == sha(HERE / "policy.py")
            and r["policy"] == policy
            and (r["case"], r["block"]) == (case, block)
            and r["meta"] == runs["mixed", 0, "revised"]["meta"],
            "policy provenance",
        )
        if case == "boundaries":
            require(
                [x["step"] for x in r["trials"]] == [384, 512, 8192], "step coverage"
            )
            for t in r["trials"]:
                warm, cold = t["warm"], t["cold"]
                ends = t["prime_ends"]
                require(
                    ends
                    and all(0 < b - a <= t["step"] for a, b in zip([0] + ends, ends)),
                    "step length",
                )
                require(
                    cold["cached"] == 0
                    and warm["prompt_hash"] == cold["prompt_hash"]
                    and 0 <= warm["cached"] <= 4096
                    and (warm["cached"] == 0 or warm["cached"] in ends),
                    "invalid boundary",
                )
                require(
                    seen.setdefault(t["step"], cold["prompt_hash"])
                    == cold["prompt_hash"],
                    "boundary inputs",
                )
                result["boundaries"].append(
                    {
                        "policy": policy,
                        "step": t["step"],
                        "chunks": len(ends),
                        "reused": warm["cached"],
                        "same_output": output(warm) == output(cold),
                    }
                )
        else:
            check_run(r, case, block, "revised")
            main = runs[case, block, "main"]
            aggregate = summarize([r])
            result["traces"].append(
                {
                    "policy": policy,
                    "case": case,
                    "block": block,
                    "hits": aggregate["hits"],
                    "cached": aggregate["cached_tokens"],
                    "chunks": sum(len(a["chunks"]) for a in r["rows"]),
                    "different": compare(main, r)["different"],
                    "n": len(r["rows"]),
                }
            )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--only", choices=["diagnostics", "policies"])
    a = parser.parse_args()
    require(not (a.write and a.check), "choose one mode")
    runs = audit(a.root, ["primary"])
    for key, fn in (("diagnostics", verify_diagnostics), ("policies", verify_policies)):
        if a.only and a.only != key:
            continue
        result = fn(a.root / key, runs)
        text = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
        out = a.root / (key + ".json")
        if a.write:
            out.write_text(text)
        if a.check:
            require(out.read_text() == text, "stale " + key)
        print(key, "verified")


if __name__ == "__main__":
    main()
