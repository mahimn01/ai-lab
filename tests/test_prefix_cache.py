"""The archived prefix-cache results must be auditable without a GPU or model weights."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from bench.prefix_cache import matrix, placement, validate, validate_burst, workloads

ROOT = Path(matrix.__file__).parent
RESULTS = ROOT / "results"


class ToyTokenizer:
    def __init__(self):
        self.words = {}

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return [self.words.setdefault(word, len(self.words)) for word in text.split()]


class PrefixCacheTest(unittest.TestCase):
    def test_edits_leave_the_remainder_identical(self):
        tok = ToyTokenizer()
        for n in (0, 1, 2047, 2048, 2049, 4095):
            left, right = workloads.pair(tok, n, length=4096)
            self.assertEqual(len(left), 4096)
            self.assertEqual(workloads.common_length(left, right), n)
            self.assertEqual(left[n + 1 :], right[n + 1 :])
            self.assertNotEqual(workloads.digest(left), workloads.digest(right))

    def test_archive_and_summary(self):
        groups, variations = validate.audit(RESULTS)
        self.assertFalse(variations)
        rows = list(validate.summaries(groups))
        self.assertEqual(sum(r["n"] for r in rows), 234)
        self.assertTrue(all(r["exact"] == r["n"] for r in rows))
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        self.assertEqual(buf.getvalue(), (ROOT / "summary.csv").read_text())

    def test_source_diffs(self):
        manifest = json.loads((ROOT / "variants" / "sources.json").read_text())
        for name, digest in manifest["patches"].items():
            data = (ROOT / "variants" / name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), digest)

    def test_checkpoint_placement(self):
        groups, variations = placement.audit(ROOT / "placement_runs")
        self.assertFalse(variations)
        self.assertEqual(len(groups), 6)
        for (step, case, variant), pairs in groups.items():
            self.assertEqual(case, "4096")
            self.assertEqual(len(pairs), 6)
            expected = {"step384": 2304, "step512": 4096, "step8192": 0}
            hits = expected[step] if variant == "natural" else 4096
            for row in pairs:
                self.assertEqual(row["warm"]["cached"], hits)
                self.assertTrue(row["exact"])
        rows = list(validate.summaries(groups))
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        self.assertEqual(buf.getvalue(), (ROOT / "placement.csv").read_text())
        for name in ("round1", "round2"):
            placement.check_bursts(
                ROOT / "bursts/natural.jsonl", ROOT / "bursts" / name
            )

    def test_reject_incomplete_or_inconsistent_runs(self):
        sample = RESULTS / "reuse0-main.jsonl"

        def tamper(record, path, value):
            for key in path[:-1]:
                record = record[key]
            record[path[-1]] = value

        changes = [
            ((0, "variant"), "revised"),
            ((0, "snapshot"), "different"),
            ((0, "code", "models/cache.py"), "bad-source-hash"),
            ((1, "warm", "cached"), 4097),
            ((1, "cold", "prompt_hash"), "0" * 64),
            ((1, "prefill", "after", "entries"), 11),
            ((1, "exact"), False),
            ((1, "warm", "ids"), [0] * 8),
            ((1, "trial"), 1),
        ]
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            target = root / sample.name
            target.write_text(sample.read_text())
            with self.assertRaisesRegex(ValueError, "missing files"):
                validate.audit(root)
            validate.audit(root, complete=False)
            for path, value in changes:
                rows = [json.loads(line) for line in sample.read_text().splitlines()]
                tamper(rows, path, value)
                target.write_text("".join(json.dumps(r) + "\n" for r in rows))
                with self.subTest(path=path), self.assertRaises(ValueError):
                    validate.audit(root, complete=False)
            target.write_text("\n".join(sample.read_text().splitlines()[:-1]))
            with self.assertRaisesRegex(ValueError, "missing cases"):
                validate.audit(root, complete=False)

    def test_burst_controls_and_recorded_difference(self):
        folders = [ROOT / "bursts" / name for name in ("round1", "round2")]
        for path in folders:
            results = validate_burst.audit(path)
            self.assertEqual(results["512"]["first_different_token"], [None] * 3)
            self.assertEqual(results["512"]["equal_states"], [True, False, False])
            self.assertEqual(results["8192"]["first_different_token"], [None, None, 7])
            self.assertEqual(results["8192"]["equal_states"], [False] * 3)
        for variant in ("main", "revised"):
            a, b = [
                validate_burst.load(path / f"{variant}.jsonl", variant)[1]
                for path in folders
            ]
            for key in a:
                for field in ("rows", "batch_size_steps"):
                    self.assertEqual(a[key][field], b[key][field])
                for row in a[key]["rows"]:
                    self.assertEqual(len(row["output"]), 48)
                    self.assertEqual(row["reason"], "length")

    def test_burst_rejects_broken_controls(self):
        archive = ROOT / "bursts" / "round1"
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            (root / "main.jsonl").write_bytes((archive / "main.jsonl").read_bytes())
            for field, value, message in (
                ("cached", 2048, "unexpected cache reuse"),
                ("prefill", [[0, 2048], [2048, 2062]], "wrong split"),
                ("state", "0" * 64, "control did not reproduce"),
                ("output", [0] * 48, "control did not reproduce"),
            ):
                rows = [
                    json.loads(line)
                    for line in (archive / "revised.jsonl").read_text().splitlines()
                ]
                rows[-1]["rows"][-1][field] = value
                (root / "revised.jsonl").write_text(
                    "".join(json.dumps(r) + "\n" for r in rows)
                )
                with (
                    self.subTest(field=field),
                    self.assertRaisesRegex(ValueError, message),
                ):
                    validate_burst.audit(root)

    def test_eviction_results(self):
        records = json.loads((ROOT / "eviction.json").read_text())
        self.assertEqual(set(records), set(matrix.ALL))
        manifest = json.loads((ROOT / "variants" / "sources.json").read_text())
        for tag, record in records.items():
            self.assertEqual(tag, record["variant"])
            self.assertEqual(
                record["source"], manifest["files"][tag]["mlx_lm/models/cache.py"]
            )
            cases = {
                (r["leaf"], r["length"], r["heads"]) for r in record["measurements"]
            }
            self.assertEqual(len(cases), 8)
            if tag == "revised":
                for r in record["measurements"]:
                    self.assertEqual(r["charged"], r["logical"])
                    self.assertEqual(r["after_evict"], r["after_eval"])
                    self.assertLess(r["after_evict"], r["with_child"])


if __name__ == "__main__":
    unittest.main()
