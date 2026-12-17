"""Do not relabel incomplete or pre-injection attempts as GPU crashes."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/g10_host_gpu"))
from gpu_death_recovery import PRIMARY_ERROR, candidate, verifier, verify_applied_prefix


class GPUDeathRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g5 = verifier()

    def fixture(self):
        site = dict(target_id="t000-e000-s00", allocation_id="weights", bit=2,
                    expected_gpu_va=0x1000, event_index=0, site_index=0)
        cache = dict(target_id="c000-0", allocation_id="weights", cache_index=0,
                     bit_in_byte=1, start_image=0, expected_gpu_va=0x1001)
        text = ("GPU_M2D_EVENT,event=RUNTIME_BEGIN,\n"
                "GPU_M2D_EVENT,event=CLEAN_PASS_END,\n"
                "GPU_M2D_EVENT,event=L2_PROBE_PASS_END,\n"
                "GPU_M2D_EVENT,event=CAMPAIGN_GATE_WAIT,\n"
                "GPU_M2D_EVENT,event=CAMPAIGN_WORK_BEGIN,\n"
                "GPU_M2D_EVENT,event=TRIAL_BEGIN,trial_index=0,\n"
                "GPU_M2D_EVENT,event=SITE_FLIPPED,trial_index=0,event_index=0,site_index=0,"
                "target_id=t000-e000-s00,allocation_id=weights,gpu_va=0x1000,before=0,after=4,xor_mask=4,\n"
                "GPU_M2D_EVENT,event=CACHE_FLIPPED,trial_index=0,cache_index=0,image=0,"
                "target_id=c000-0,allocation_id=weights,gpu_va=0x1001,before=0,after=2,\n" + PRIMARY_ERROR + "\n")
        summary = dict(status="FAIL_CLOSED", trials_requested=1, lost_event_count=0,
            failures=["segment failed closed: runner died with an unrecoverable failure shape: "
                      "no recoverable CUDA death signature (illegal memory access) in output"],
            segment_details=[dict(completed=0, crashed_trial=None, runner_alive_after_cleanup=False,
                runner_returncode_before_cleanup=1, runner_returncode_after_cleanup=1)])
        return summary, text, [[site]], [[cache]]

    def test_complete_first_image_death_is_verifiable(self):
        s, text, dram, cache = self.fixture()
        self.assertTrue(candidate(s, text))
        self.assertEqual(verify_applied_prefix(self.g5, text, dram, cache),
                         dict(dram_flips=1, first_image_cache_flips=1))

    def test_frozen_cache_event_without_allocation_id_is_verified_by_its_va(self):
        s, text, dram, cache = self.fixture()
        lines = text.splitlines()
        lines = [line.replace("allocation_id=weights,", "") if "event=CACHE_FLIPPED," in line
                 else line for line in lines]
        self.assertEqual(verify_applied_prefix(self.g5, "\n".join(lines), dram, cache),
                         dict(dram_flips=1, first_image_cache_flips=1))

    def test_host_failure_tool_failure_and_event_loss_are_rejected(self):
        s, text, dram, cache = self.fixture()
        self.assertFalse(candidate(dict(s, lost_event_count=1), text))
        self.assertFalse(candidate(dict(s, failures=["mapping failed"]), text))
        for marker in ("CLEAN_PASS_END", "L2_PROBE_PASS_END", "CAMPAIGN_GATE_WAIT", "TRIAL_BEGIN"):
            with self.subTest(marker=marker):
                self.assertFalse(candidate(s, text.replace(f"event={marker},", "event=absent,")))
        for marker in ("TRIAL_END", "TRIAL_INJECTED_END", "CAMPAIGN_WORK_END"):
            self.assertFalse(candidate(s, text + f"event={marker},\n"))

    def test_incomplete_dram_flip_set_is_rejected(self):
        s, text, dram, cache = self.fixture()
        text = "\n".join(line for line in text.splitlines() if "event=SITE_FLIPPED," not in line)
        with self.assertRaises(RuntimeError):
            verify_applied_prefix(self.g5, text, dram, cache)

    def test_wrong_flip_readback_or_address_is_rejected(self):
        s, text, dram, cache = self.fixture()
        for original, altered in (("after=4,xor_mask=4", "after=5,xor_mask=4"),
                                  ("gpu_va=0x1000", "gpu_va=0x2000"),
                                  ("after=2,", "after=3,"), ("image=0", "image=1")):
            with self.subTest(altered=altered), self.assertRaises(RuntimeError):
                verify_applied_prefix(self.g5, text.replace(original, altered), dram, cache)

    def test_missing_cache_flip_and_unknown_death_are_rejected(self):
        s, text, dram, cache = self.fixture()
        without_cache = "\n".join(line for line in text.splitlines() if "event=CACHE_FLIPPED," not in line)
        with self.assertRaises(RuntimeError):
            verify_applied_prefix(self.g5, without_cache, dram, cache)
        unknown = text.replace("invalid program counter", "unknown tool error")
        self.assertFalse(candidate(s, unknown))
        with self.assertRaises(RuntimeError):
            verify_applied_prefix(self.g5, unknown, dram, cache)


if __name__ == "__main__":
    unittest.main()
