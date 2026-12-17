"""Offline regression checks using production manifests and the old Fig. 9 commands."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import campaign as c
from report import check_predictions


class Scale(unittest.TestCase):
    def test_legacy(self):
        folder = c.g11.PROJECT / "artifacts/g11_scale/models/resnet101/eval"
        clean = c.p.read(folder / "clean_summary.json")
        self.assertEqual(check_predictions(folder/"int8_predictions_run1.csv", clean["int8"]), 80.18)
        self.assertEqual(check_predictions(folder/"fp32_predictions.csv", clean["fp32"]), 81.45)
        with self.assertRaises(ValueError):
            check_predictions(folder/"fp32_predictions.csv", clean["int8"])

    def test_commands(self):
        plan = c.plan()
        self.assertEqual(plan["formal_trials_total"], 4200)
        self.assertEqual(len(set(r["workload"] for r in plan["models"])), 6)
        self.assertEqual(c.p.MODELS_ROOT, c.ROOT/"models")
        self.assertEqual(c.driver.ROOT, c.ROOT)
        with patch.object(c.p,"passthrough", return_value=[]):
            for name in c.MANIFEST:
                for i, ber in enumerate(c.g11.BERS, 1):
                    cmd = c.driver.command(name, c.ROOT/"formal"/name, 0, f"L{i}", 100, True)
                    for flag, value in (("--level",f"L{i}"),("--device","0"),("--seed","7"),
                                        ("--cache-rho","10"),("--trials","100"),
                                        ("--workload",c.g11.workload(name)),("--sample-csv",str(c.g11.EVAL_CSV))):
                        self.assertEqual(cmd[cmd.index(flag)+1], value)
                    self.assertIn("--require-idle-gpu",cmd)
                    self.assertEqual(cmd[cmd.index("--contract")+1], str(c.CONTRACT))
                    self.assertIn("--cache-faults",cmd)
                    self.assertNotIn("--ecc-sbu-correct",cmd)
                    self.assertEqual(plan["cache_bers"][i-1],10*ber)
                boot = c.driver.command(name,c.ROOT/"bootstrap"/name,0)
                self.assertIn("--bootstrap",boot)
                self.assertNotIn("--level",boot)
                self.assertNotIn("--cache-faults",boot)

    def test_registry(self):
        before = c.sha(c.p.SPEC)
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            spec = folder/"workloads.json"
            spec.write_bytes(c.p.SPEC.read_bytes())
            snapshot = c.ROOT/"original_workloads.json"
            if snapshot.exists():  # after the first real registration
                (folder/snapshot.name).write_bytes(snapshot.read_bytes())
            original = c.p.read(spec)
            with patch.object(c, "ROOT", folder), patch.object(c.p, "SPEC", spec):
                c.register(c.MANIFEST)
                c.register(c.MANIFEST)
                after = c.p.read(spec)
                self.assertTrue(all(after[k] == v for k,v in original.items()))
                self.assertTrue(all(c.g11.workload(k) in after for k in c.MANIFEST))
        self.assertEqual(c.sha(c.p.SPEC), before)

    def test_mobile(self):
        old = c.g11.PROJECT/"artifacts/g7/campaign/run_bootstrap_gpu0_1790566515139607618/bootstrap.json"
        layout = c.layout(old)
        kept = sum(r["size"] for r in layout["allocations"] if r["allocation"] not in layout["exclusions"])
        self.assertEqual(kept,9087912)


if __name__ == "__main__":
    unittest.main()
