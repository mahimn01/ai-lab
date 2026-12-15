"""Offline guard tests. Corrupt in-memory copies and verify that the audit notices."""

import copy
import json
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

from audit import audit, check_run, compare, p95, report
from controls import check_replay, differences, load
from design import schedule
from endurance import jobs as sequence_jobs
from endurance_audit import check_samples
from extension import due
from records import BUNDLE, records, stage
from rewind_audit import check as check_transcript
from segments import classes, describe
from verify import compare as compare_replica


class TraceValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = cls.enterClassContext(records()) / "results" / "m5"
        cls.runs = audit(cls.root, ["primary", "controls"])
        cls.job = ("mixed", 0, "revised")
        cls.original = cls.runs[cls.job]

    def corrupt(self, change):
        data = copy.deepcopy(self.original)
        change(data)
        with self.assertRaises(ValueError):
            check_run(data, *self.job)

    def test_timing(self):
        self.corrupt(lambda r: r["rows"][0]["ticks_ns"].__setitem__(0, -5))
        self.corrupt(lambda r: r.update(wall_ns=r["wall_ns"] + 1))

    def test_prompt_classes(self):
        main = self.runs["mixed", 0, "main"]["rows"]
        candidate = self.original["rows"]
        groups = classes(zip(main, candidate, strict=True))
        self.assertEqual(
            {k: len(v) for k, v in groups.items()},
            {"first": 4, "short": 12, "repeat": 32},
        )
        with self.assertRaises(ValueError):
            classes([(main[0], candidate[1])])
        a, b = groups["short"][0]
        with self.assertRaises(ValueError):
            describe("m5", "mixed", "short", [(a, dict(b, cached=2048))])

    def test_provenance(self):
        self.corrupt(lambda r: r["scripts"].update({"drive.py": "0" * 64}))
        self.corrupt(lambda r: r["meta"].update(snapshot="wrong"))

    def test_work(self):
        self.corrupt(lambda r: r["rows"][0].update(cached=5))
        self.corrupt(lambda r: r["rows"][1]["chunks"].pop())
        self.corrupt(lambda r: r["rows"][1].update(handle=r["rows"][0]["handle"]))
        self.corrupt(lambda r: r.update(batch_hist={}))

    def test_cache(self):
        self.corrupt(lambda r: r["cache"][0].__setitem__(0, 2**40))
        self.corrupt(lambda r: r["cache"][0].__setitem__(1, -1))
        self.corrupt(lambda r: r.update(drained=False))

    def test_pairing(self):
        data = copy.deepcopy(self.original)
        data["rows"][0]["prompt_hash"] = "1" * 64
        with self.assertRaisesRegex(ValueError, "unmatched"):
            compare(data, self.original)

    def test_skip_cancelled_output(self):
        job = ("interrupt", 0, "main")
        src = self.runs[job]
        data = copy.deepcopy(src)
        next(r for r in data["rows"] if r["cancel_after"])["ids"][0] += 1
        self.assertEqual(compare(src, data)["different"], 0)
        self.assertEqual(compare(src, data)["n"], 20)

    def test_keep_real_differences(self):
        data = copy.deepcopy(self.original)
        data["rows"][0]["ids"][3] += 1
        change = compare(self.original, data)
        self.assertEqual(change["different"], 1)
        self.assertEqual(change["details"][0]["first"], 4)

    def test_missing(self):
        with TemporaryDirectory() as name:
            d = Path(name)
            (d / "smoke").mkdir()
            (d / "smoke" / "smoke-0-main.json").write_text(json.dumps(self.original))
            with self.assertRaisesRegex(ValueError, "missing"):
                audit(d, ["smoke"])

    def test_schedule(self):
        self.assertEqual(p95(range(1, 21)), 19)
        self.assertEqual(due(8, 1.2), round(8e9 / 1.2))
        jobs = list(schedule("primary"))
        self.assertEqual(len(jobs), 24)
        for case in ("mixed", "unique", "pressure"):
            seq = [v for c, b, v in jobs if case == c][::2]
            self.assertEqual(seq, seq[::-1])
            self.assertEqual(seq.count("main"), 2)
        summary, _, _ = report(self.runs)
        self.assertEqual(sum(r["requests"] for r in summary), 1440)

    def test_memory_timeline(self):
        s = load(self.root / "endurance/sequence-10-0-main.json")
        check_samples(s)
        for index, value in ((0, -1), (1, s["peak"] + 1), (2, -1)):
            broken = copy.deepcopy(s)
            broken["memory"][1][index] = value
            with self.assertRaisesRegex(ValueError, "memory observation"):
                check_samples(broken)
        s["memory"].pop()
        with self.assertRaisesRegex(ValueError, "missing memory"):
            check_samples(s)

    def test_sequence_order(self):
        runs = list(sequence_jobs())
        self.assertEqual(len(runs), 8)
        self.assertEqual([r[1:] for r in runs[:4]], [r[1:] for r in runs[:3:-1]])

    def test_unexpected_first_hit(self):
        s = load(self.root / "endurance/sequence-10-0-main.json")
        s["rows"][0]["cached"] = 2048
        with self.assertRaisesRegex(ValueError, "first appearance"):
            check_samples(s)

    def test_replication_prompts(self):
        rows = (self.root.parent.parent / "replication/reuse0-main.jsonl").read_text()
        changed = list(map(json.loads, rows.splitlines()))
        changed[0].update(hardware="Apple M5 Pro", ram=64 * 1024**3)
        compare_replica("\n".join(map(json.dumps, changed)), rows)
        changed[1]["warm"]["prompt_hash"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "replication prompt"):
            compare_replica("\n".join(map(json.dumps, changed)), rows)

    def test_archive_paths(self):
        with TemporaryDirectory() as name:
            d = Path(name)
            archive = d / "bundle.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr(BUNDLE + "/serving/results/../../outside.json", "n/a")
            with self.assertRaisesRegex(ValueError, "unsafe archive"):
                stage(archive, d / "stage", d)
            self.assertFalse((d / "outside.json").exists())

    def test_changed_checkout(self):
        with TemporaryDirectory() as name:
            d = Path(name)
            archive = d / "bundle.zip"
            (d / "drive.py").write_text("hand-edited")
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr(BUNDLE + "/serving/drive.py", "original")
            with self.assertRaisesRegex(ValueError, "changed study code"):
                stage(archive, d / "stage", d)

    def test_ancestry(self):
        data = load(self.root / "diagnostics/mixed/aligned.json")
        check_replay(data, "aligned", "mixed", self.original)
        selected = next(r for r in data["rows"] if r["cached"])
        selected["origin"] = selected["index"]
        with self.assertRaisesRegex(ValueError, "parent"):
            check_replay(data, "aligned", "mixed", self.original)

    def test_observed_state(self):
        data = load(self.root / "diagnostics/mixed/aligned.json")
        row = next(r for r in data["rows"] if r["cached"])
        row["restored"] = "1" * 64
        with self.assertRaisesRegex(ValueError, "restoration"):
            check_replay(data, "aligned", "mixed", self.original)

    def test_rewind_chains(self):
        original = load(self.root / "rewind/rewind-0-revised.json")
        for field in ("earlier", "first", "again", "reference"):
            data = copy.deepcopy(original)
            data["records"][0][field]["prompt_hash"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "transcript hash"):
                check_transcript(data, 0, "revised")
        data = copy.deepcopy(original)
        data["records"][0]["reference"]["ids"][0] += 1
        with self.assertRaisesRegex(ValueError, "transcript hash"):
            check_transcript(data, 0, "revised")
        data = copy.deepcopy(original)
        data["records"][0]["again"]["cached"] -= 1
        with self.assertRaisesRegex(ValueError, "cache position"):
            check_transcript(data, 0, "revised")

    def test_rewind_ablation(self):
        data = load(self.root / "rewind/rewind-0-no-sharing.json")
        with self.assertRaisesRegex(ValueError, "wrong block"):
            check_transcript(data, 0, "revised")
        row = data["records"][0]
        row["again"]["ids"][0] = row["first"]["ids"][0] + 1
        results, n = check_transcript(data, 0, "no-sharing")
        self.assertEqual(
            (n, results[0]["first_different_token"], results[0]["repeat_changed"]),
            (30, 1, 1),
        )

    def test_schedule_and_state_are_distinct(self):
        src = load(self.root / "diagnostics/mixed/without_reads.json")
        data = copy.deepcopy(src)
        data["rows"][0]["before_decode"] = "2" * 64
        change = differences(src, data)
        self.assertEqual(change["outputs_different"], 0)
        self.assertEqual(change["states_different"], 1)
        self.assertTrue(change["same_schedule"])


if __name__ == "__main__":
    unittest.main()
