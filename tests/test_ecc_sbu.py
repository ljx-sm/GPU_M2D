"""Check ideal SBU correction against real legacy samplers and restart accounting."""
import copy
import gzip
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "tools/g5_faultinj"))
sys.path.insert(0, str(PROJECT / "tools/g8_cache"))
import ecc_model as ecc
import fault_model as fm
import cache_model as cm

spec = importlib.util.spec_from_file_location("g5_ecc_test", PROJECT / "tools/g5_faultinj/run_g5_campaign.py")
g5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g5)


class ECCModelTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_real_dram_sampler_keeps_every_mcu_site_and_does_not_mutate_raw_plan(self):
        rows, anchors = fm._fixture()
        level = dict(level="TEST", ber=1e-7, s=3, d=2, t=1, bits=10)
        raw = [fm.sample_trial(level, t, fm.ResidencyIndex(rows), anchors, 7) for t in range(4)]
        before = copy.deepcopy(raw)
        path = self.root / "dram.gz"
        kept, audit = ecc.filter_dram(raw, level, path)
        self.assertEqual(raw, before)
        self.assertEqual(g5.verify_work_model(level, raw), [])
        self.assertEqual(g5.verify_work_model(ecc.residual_level(level), kept), [])
        for source, residual in zip(raw, kept):
            expected = [s for s in source if s["pattern"] != "SBU"]
            self.assertEqual(len(residual), len(expected))
            for actual, original in zip(residual, expected):
                restored = dict(actual)
                restored["event_index"] = restored.pop("source_event_index")
                self.assertEqual(restored, original)
            self.assertEqual({s["event_index"] for s in residual}, set(range(3)))
            self.assertEqual(max(s["event_index"] for s in residual) + 1, level["d"]+level["t"])
        records = [json.loads(line) for line in gzip.open(path, "rt")]
        self.assertEqual(len(records), 40)
        self.assertEqual(sum(r["ecc_action"] == "corrected" for r in records), 12)
        self.assertEqual(audit["scheduled_bits_per_trial"], 7)
        self.assertEqual(audit["raw_plan_sha256"], ecc._digest(path))

    def test_pattern_multiplicity_mismatch_fails_closed(self):
        rows, anchors = fm._fixture()
        level = dict(s=1, d=0, t=0, bits=1)
        raw = [fm.sample_trial(level, 0, fm.ResidencyIndex(rows), anchors, 7)]
        raw[0][0]["pattern"] = "2H"
        with self.assertRaisesRegex(RuntimeError, "pattern disagrees"):
            ecc.filter_dram(raw, level, self.root / "bad.gz")

    def test_all_corrected_trials_retain_declared_slots(self):
        rows, anchors = fm._fixture()
        level = dict(s=1, d=0, t=0, bits=1)
        raw = [fm.sample_trial(level, t, fm.ResidencyIndex(rows), anchors, 7) for t in range(3)]
        kept, _ = ecc.filter_dram(raw, level, self.root / "all.gz")
        self.assertEqual(kept, [[], [], []])
        self.assertEqual(g5.verify_work_model(ecc.residual_level(level), kept), [])
        fm.write_work_csv(self.root / "work.csv", kept)
        self.assertEqual(len((self.root / "work.csv").read_text().splitlines()), 2)

    def test_streamed_cache_raw_plan_matches_legacy_sampler_exactly(self):
        _, rmap = cm._fixture(self.root, [[(0, 9)], [], [(6, 9)], [(0, 9)]])
        classes = {cm.READ_ONLY: ("trt-internal-0",), cm.ENGINE_WRITTEN: ()}
        live = {"trt-internal-0": 0x1000, "trt-binding-data-gpu-0": 0x2000}
        ber, trials, seed = .04, 4, 7
        raw_n, raw = cm.sample_cache_campaign(rmap, classes, ber, trials, seed, live)
        path = self.root / "cache.gz"
        n, kept, audit = ecc.sample_corrected_cache(cm, rmap, classes, ber, trials, seed, live, path)
        self.assertEqual(n, 0)
        self.assertEqual(kept, [[]] * trials)
        self.assertEqual(audit["raw_bits_per_trial"], raw_n)
        records = [json.loads(line) for line in gzip.open(path, "rt")]
        expected = [dict(s, ecc_action="corrected") for sites in raw for s in sites]
        self.assertEqual(records, json.loads(json.dumps(expected)))
        self.assertEqual(cm.verify_cache_work(rmap, classes, 0, kept), [])
        self.assertEqual(g5.verify_cache_rows(kept, [], []), [])

    def test_restart_summary_excludes_unused_assigned_tail(self):
        args = SimpleNamespace(ecc_sbu_correct=True, trials=5)
        level = dict(s=3, d=2, t=1, bits=10)
        segments = [dict(completed=1, crashed_trial=1, trials=5,
                         extra={"ecc": {"cache": {"raw_bits_per_trial": 10}}}),
                    dict(completed=3, crashed_trial=None, trials=3,
                         extra={"ecc": {"cache": {"raw_bits_per_trial": 20}}})]
        data = ecc.level_summary(args, level, segments)
        self.assertEqual(data["raw_cache_sites"], 80)
        self.assertEqual(data["corrected_cache_sites"], 80)
        self.assertEqual(data["scheduled_cache_sites"], 0)
        self.assertEqual(data["raw_dram_sites"], 50)
        self.assertEqual(data["corrected_dram_sites"], 15)
        self.assertEqual(data["scheduled_dram_sites"], 35)
        self.assertEqual(ecc.scheduled_dram_bits(SimpleNamespace(), level), 10)
        self.assertEqual(ecc.scheduled_dram_bits(SimpleNamespace(no_dram_faults=True), level), 0)

    def test_real_restart_merge_uses_residual_counts_and_preserves_global_slots(self):
        rows, anchors = fm._fixture()
        level = dict(s=3, d=2, t=1, bits=10)
        segments = []
        for k, (assigned, completed, crashed, first) in enumerate(((3, 1, 1, 0), (1, 1, None, 2))):
            directory = self.root / f"segment_{k:03d}"
            directory.mkdir()
            raw = [fm.sample_trial(level, t, fm.ResidencyIndex(rows), anchors, 7+k) for t in range(assigned)]
            residual, dram = ecc.filter_dram(raw, level, directory / "raw.gz")
            fm.write_work_csv(directory / "work.csv", residual)
            for name, (fields, trial_col, target_col) in g5.MERGE_CSV_SPECS.items():
                if name == "work.csv":
                    continue
                output = []
                for t in range(completed):
                    selected = residual[t] if name == "g1_5_g5_site_result.csv" else [None]
                    for site in selected:
                        record = [""] * len(fields)
                        record[trial_col] = str(t)
                        if target_col is not None:
                            record[target_col] = site["target_id"]
                        output.append(record)
                g5.write_merged_csv(directory / name, fields, output)
            segments.append(dict(segment=k, dir=directory, name=directory.name, seed=7+k,
                trials=assigned, first_trial=first, completed=completed, crashed_trial=crashed,
                campaign=residual, extra=dict(level=level, ecc=dict(dram=dram))))
        args = SimpleNamespace(ecc_sbu_correct=True, trials=3, device=0, seed=7)
        result = g5.merge_campaign_outputs(self.root, segments, args, images_total=1)
        self.assertEqual([r["trial_index"] for r in result["trial_rows"]], ["0", "2"])
        work = g5.read_result_csv(self.root / "work.csv", fm.WORK_FIELDS)
        self.assertEqual(len(work), 3 * 7)
        self.assertEqual({r[0] for r in work}, {"0", "1", "2"})
        detail = json.loads((self.root / "work_detail.json").read_text())
        self.assertEqual(detail["ecc"]["raw_dram_sites"], 30)
        self.assertEqual(detail["ecc"]["scheduled_dram_sites"], 21)


if __name__ == "__main__":
    unittest.main()
