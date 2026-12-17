"""Do not disguise injected outcomes or measurement failures as scientific failures."""
import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/g10_host_gpu"))
from analyze import point_stats
from l2_quality_missing import confirmed_candidate_quality_limit, quality_rejection_before_injection


class L2QualityMissingTests(unittest.TestCase):
    def rejection(self):
        summary = dict(status="FAIL_CLOSED", trials_requested=1, lost_event_count=0,
            failures=["segment failed closed: G8 residency-map self-check failed (fail-closed): "
                      "in-gap share 1.1012% > 0.50% (hit/miss separation blurred)"],
            segment_details=[dict(completed=0, crashed_trial=None, runner_alive_after_cleanup=False)])
        text = "\n".join(f"event={event}," for event in
            ("RUNTIME_BEGIN", "CLEAN_PASS_END", "L2_PROBE_PASS_END", "CAMPAIGN_GATE_WAIT"))
        return summary, text

    def proof(self):
        records = []
        for number in range(2):
            for kind in ("pristine", "candidate"):
                records.append(dict(engine=kind, repeat=number, returncode=0,
                    gpu_faults_injected=False, engine_sha256=kind,
                    checks=dict(values=dict(in_gap_share=0.0002 if kind == "pristine" else 0.011),
                        failures=[] if kind == "pristine" else
                        ["in-gap share 1.1000% > 0.50% (hit/miss separation blurred)"])))
        return dict(status="QUALITY_FAILURE_REPRODUCED", candidate_sha256="candidate",
                    gpu_faults_injected=False, records=records)

    def test_only_isolated_preinjection_gap_failure_is_eligible(self):
        summary, text = self.rejection()
        self.assertTrue(quality_rejection_before_injection(summary, text, 19))
        for marker in ("TRIAL_BEGIN", "CAMPAIGN_WORK_BEGIN", "SITE_FLIPPED", "CACHE_FLIPPED"):
            self.assertFalse(quality_rejection_before_injection(summary, text + f"\nevent={marker},", 19))
        self.assertFalse(quality_rejection_before_injection(summary, text, 0))
        self.assertFalse(quality_rejection_before_injection(dict(summary, lost_event_count=1), text, 19))
        self.assertFalse(quality_rejection_before_injection(dict(summary,
            segment_details=[dict(completed=0, crashed_trial=None, runner_alive_after_cleanup=True)]), text, 19))
        self.assertFalse(quality_rejection_before_injection(dict(summary,
            failures=["snapshot injection-surface residency differs from frozen R"]), text, 19))
        self.assertFalse(quality_rejection_before_injection(dict(summary,
            failures=summary["failures"] + ["lost events"]), text, 19))

    def test_two_good_pristine_and_two_bad_identical_candidate_runs_are_required(self):
        proof = self.proof()
        self.assertTrue(confirmed_candidate_quality_limit(proof, "candidate", "pristine"))
        for change in ("good_candidate", "bad_pristine", "wrong_engine", "other_failure", "injected", "duplicate"):
            bad = copy.deepcopy(proof)
            if change == "good_candidate":
                bad["records"][1]["checks"] = dict(values=dict(in_gap_share=0.0002), failures=[])
            elif change == "bad_pristine":
                bad["records"][0]["checks"]["failures"] = ["bad map"]
            elif change == "wrong_engine":
                bad["records"][1]["engine_sha256"] = "other"
            elif change == "other_failure":
                bad["records"][1]["checks"]["failures"].append("wrong surface")
            elif change == "injected":
                bad["records"][1]["gpu_faults_injected"] = True
            else:
                bad["records"][3] = bad["records"][1]
            self.assertFalse(confirmed_candidate_quality_limit(bad, "candidate", "pristine"), change)

    def test_100_requested_slots_preserve_missingness_and_accuracy_bounds(self):
        records = [dict(trial_index=i, status="JOINT_TRIAL_VERIFIED", outcome="SDC_TOP1",
                        completed=True, top1_pct=80) for i in range(99)]
        records.append(dict(trial_index=99, status="PROTOCOL_UNRESOLVED",
            outcome="GPU_RESIDENCY_UNSUPPORTED", completed=False, top1_pct=None))
        result = point_stats(records)
        self.assertEqual(result["status"], "COMPLETE_WITH_PROTOCOL_MISSING")
        self.assertEqual(result["requested_trials"], 100)
        self.assertEqual(result["resolved_trials"], 99)
        self.assertEqual(result["pending_trials"], 0)
        self.assertEqual(result["protocol_missing_trials"], 1)
        self.assertEqual(result["gpu_residency_unsupported_trials"], 1)
        self.assertEqual(result["gpu_injection_trials"], 99)
        self.assertEqual(result["host_failure_trials"], 0)
        self.assertEqual(result["gpu_invalid_output_trials"], 0)
        self.assertEqual(result["gpu_process_fatal_trials"], 0)
        self.assertEqual(result["conditional_top1_pct"], 80)
        self.assertIsNone(result["effective_top1_pct"])
        self.assertAlmostEqual(result["effective_top1_requested_lower_bound_pct"], 79.2)
        self.assertAlmostEqual(result["effective_top1_requested_upper_bound_pct"], 80.2)


if __name__ == "__main__":
    unittest.main()
