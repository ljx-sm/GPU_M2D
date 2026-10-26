"""Offline regression checks for the reviewed G9 injection surfaces.

Run with: python3 -m unittest discover -s tests -p test_native_surface.py
No CUDA, model files, or recorded experiment artifacts are required.
"""

import ast
import contextlib
import csv
import io
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/g7_prep"))
sys.path.insert(0, str(ROOT / "tools/g5_faultinj"))
import fault_model as fm
import freeze_g7v2_workload as freeze


# Independently measured full/surface bytes, constant pool, plugin count,
# and workspace ID. Small synthetic plugin rows stand in for their payloads.
CASES = (
    ("resnet50_w16a8", 81_059_368, 52_030_504, 310_176, 54, 56),
    ("vit_base_patch16_224_w4a8", 63_975_120, 47_880_400, 1_433_288, 50, 52),
    ("vit_base_patch16_224_w16a8", 191_056_080, 174_961_360, 1_433_288, 50, 52),
)


def registry_rows(case):
    name, full, surface, pool, count, workspace = case
    rows = {"trt-internal-0": pool, "trt-internal-1": 2_048}
    rows.update({f"trt-internal-{i}": 256 for i in range(2, count + 2)})
    rows[f"trt-internal-{count + 1}"] += surface - sum(rows.values()) - 602_120
    rows.update({"input": 602_112, "probability": 4, "class": 4,
                 f"trt-internal-{workspace}": full - surface})
    return rows


class NativeSurfaceTests(unittest.TestCase):
    def scoped_r(self, rows, full, rules):
        with tempfile.TemporaryDirectory() as tmp:
            boot = Path(tmp) / "bootstrap.json"
            with (boot.parent / "g1_5_allocations.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(("allocation_id", "size_bytes"))
                writer.writerows(rows.items())
            return freeze.effective_r({"resident_bytes": full}, boot, *rules)

    def assert_refused(self, function, *args):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            function(*args)

    def test_reviewed_surfaces_keep_every_persistent_region_and_binding(self):
        for case in CASES:
            name, full, surface, _, _, workspace = case
            workload = "g9n_imagenet1k_" + name
            with self.subTest(workload=workload):
                spec = freeze.NATIVE_SURFACE[workload]
                rules = freeze.surface_scoping(workload, spec["engine_sha256"])
                self.assertEqual(rules[0], (f"trt-internal-{workspace}",))
                self.assertEqual(rules[1], {})
                self.assertIs(spec["cache_idle_full_residency"], False)
                self.assertIs(fm.WORKLOADS[workload]["cache_idle_full_residency"], False)
                rows = registry_rows(case)
                self.assertEqual(self.scoped_r(rows, full, rules),
                                 (surface, full, full - surface))
                snapshot = [{"allocation_id": a, "size_bytes": n} for a, n in rows.items()]
                selected = fm.surface_rows_for(workload, snapshot)
                self.assertEqual(sum(r["size_bytes"] for r in selected), surface)
                self.assertEqual({r["allocation_id"] for r in selected},
                                 set(rows) - set(rules[0]))

    def test_engine_change_or_unreviewed_engine_requires_new_review(self):
        for name, *_ in CASES:
            self.assert_refused(freeze.surface_scoping, "g9n_imagenet1k_" + name,
                                "0" * 64)
        self.assert_refused(freeze.surface_scoping, "g9n_unreviewed", "0" * 64)

    def test_registry_drift_is_rejected(self):
        for case in CASES:
            name, full, _, _, _, workspace = case
            workload = "g9n_imagenet1k_" + name
            spec = freeze.NATIVE_SURFACE[workload]
            rules = freeze.surface_scoping(workload, spec["engine_sha256"])
            for allocation in ("trt-internal-0", "trt-internal-1",
                               f"trt-internal-{workspace}"):
                with self.subTest(workload=workload, allocation=allocation):
                    rows = registry_rows(case)
                    rows[allocation] += 1
                    rows["input"] -= 1  # Preserve full R: exercise the size guard.
                    self.assert_refused(self.scoped_r, rows, full, rules)
                    rows = registry_rows(case)
                    rows["input"] += rows.pop(allocation)
                    self.assert_refused(self.scoped_r, rows, full, rules)
            self.assert_refused(self.scoped_r, registry_rows(case), full + 1, rules)

    def test_rendered_single_exclusion_remains_a_tuple(self):
        # The three new surfaces are the first G9 cases with one exclusion.
        # Round-trip the generated Python, then use it with the real filter.
        workloads = ["g9n_imagenet1k_" + c[0] for c in CASES]
        workloads.append("g7v2_imagenet1k_mobilenetv3_large_100")
        for workload in workloads:
            with self.subTest(workload=workload):
                text = freeze.render_entry(workload, "test", 4096, [], "review",
                                           Path("/test/engine"), "a" * 64, "review",
                                           excludes=("workspace",), r_full=8192,
                                           excluded_bytes=4096)
                entry = ast.literal_eval("{\n" + text + "}")[workload]
                self.assertEqual(entry["surface_excludes"], ("workspace",))
                self.assertEqual(entry.get("cache_idle_full_residency", True),
                                 workload not in freeze.NATIVE_SURFACE)
                old = fm.WORKLOADS[workload]
                try:
                    fm.WORKLOADS[workload] = entry
                    self.assertEqual(fm.surface_rows_for(workload, [
                        {"allocation_id": "workspace"}, {"allocation_id": "weights"}
                    ]), [{"allocation_id": "weights"}])
                finally:
                    fm.WORKLOADS[workload] = old

    def test_existing_resnet_w4_and_full_surface_rules_are_preserved(self):
        workload = "g9n_imagenet1k_resnet50_w4a8"
        spec = freeze.NATIVE_SURFACE[workload]
        excludes, prefix, sizes = freeze.surface_scoping(workload, spec["engine_sha256"])
        self.assertEqual(excludes, ("trt-internal-1", "trt-internal-35"))
        self.assertEqual(prefix, {"trt-internal-2": 22_528})
        self.assertEqual(sizes["trt-internal-2"], 41_472)
        for name, *_ in CASES:
            self.assertEqual(freeze.surface_scoping("g9i_imagenet1k_" + name,
                                                   "any engine hash"), ((), {}, {}))


if __name__ == "__main__":
    unittest.main()
