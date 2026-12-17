"""Cross-process Host failures require fixed controls using the original runner."""
from pathlib import Path
import copy
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/g10_host_gpu"))
from cross_process_reference import confirmed
from diagnose_cross_process import compare


class CrossProcessReferenceTests(unittest.TestCase):
    def fixture(self):
        records = [dict(engine=kind, repeat=repeat, engine_sha256="pristine" if kind == "pristine" else "damaged",
            runner_sha256="original-runner", gpu_faults_injected=False, l2_prober_invoked=False,
            pristine_matches_golden=kind == "pristine",
            differences_from_original_candidate_baseline=[] if kind == "pristine" else [dict(image_index=1858)])
            for repeat in range(2) for kind in ("pristine", "candidate")]
        return dict(status="HOST_CROSS_PROCESS_VARIATION_CONFIRMED", candidate_sha256="damaged",
            runner_sha256="original-runner", gpu_faults_injected=False, l2_prober_invoked=False, records=records)

    def test_fixed_original_runner_controls_confirm_variation(self):
        self.assertTrue(confirmed(self.fixture(), "damaged", "pristine", "original-runner"))

    def test_wrong_candidate_runner_or_control_order_is_rejected(self):
        for candidate, runner in (("different", "original-runner"), ("damaged", "modified-runner")):
            self.assertFalse(confirmed(self.fixture(), candidate, "pristine", runner))
        proof = self.fixture()
        proof["records"].reverse()
        self.assertFalse(confirmed(proof, "damaged", "pristine", "original-runner"))

    def test_probe_injection_or_unstable_pristine_does_not_confirm_host_variation(self):
        for index, key, value in ((1, "l2_prober_invoked", True), (3, "gpu_faults_injected", True),
                                  (0, "pristine_matches_golden", False), (1, "runner_sha256", "modified")):
            proof = self.fixture()
            proof["records"][index][key] = value
            self.assertFalse(confirmed(proof, "damaged", "pristine", "original-runner"))

    def test_single_unconfirmed_repeat_is_insufficient(self):
        for index in (1, 3):
            proof = self.fixture()
            proof["records"][index]["differences_from_original_candidate_baseline"] = []
            self.assertFalse(confirmed(proof, "damaged", "pristine", "original-runner"))

    def test_raw_comparison_checks_image_order_and_preserves_numeric_differences(self):
        original = [dict(image_index=str(i), path=f"image/{i}", label=str(i%1000),
                         clean_class="185", clean_probability="0.976189792") for i in range(10000)]
        repeated = copy.deepcopy(original)
        repeated[1858]["clean_probability"] = "0.980678737"
        differences = compare(original, repeated)
        self.assertEqual(len(differences), 1)
        self.assertEqual(differences[0]["image_index"], 1858)
        self.assertEqual(differences[0]["original_class"], differences[0]["repeated_class"])
        repeated[1858]["path"] = "wrong image"
        with self.assertRaises(RuntimeError):
            compare(original, repeated)
        with self.assertRaises(RuntimeError):
            compare(original, repeated[:-1])


if __name__ == "__main__":
    unittest.main()
