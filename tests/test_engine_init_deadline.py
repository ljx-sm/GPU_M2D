"""A short initialization deadline must never shorten subsequent GPU phases."""
import importlib.util
from pathlib import Path
import subprocess
import tempfile
import sys
import time
import unittest
from unittest.mock import Mock, patch

PROJECT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("g5_init_deadline_test", PROJECT / "tools/g5_faultinj/run_g5_campaign.py")
g5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g5)
sys.path.insert(0, str(PROJECT / "tools/g10_host_gpu"))
from late_timeout import initialization_candidate
from common import atomic_json, seed_key
from automatic_recovery import recover_trial


class EngineInitDeadlineTests(unittest.TestCase):
    def run_child(self, body, limit=.05):
        command = "import time\n" + body
        p = subprocess.Popen([sys.executable, "-u", "-c", command], stdout=subprocess.PIPE)
        observer = Mock()
        observer.poll.side_effect = lambda ms: time.sleep(.001)
        captured, extra = bytearray(), {}
        try:
            result = g5.drain_engine_initialization(p, observer, captured, 1, limit, extra)
            return result, bytes(captured), extra
        finally:
            if p.poll() is None:
                p.kill()
            p.wait()
            p.stdout.close()

    def runtime(self):
        return "print('GPU_M2D_EVENT,event=RUNTIME_BEGIN,pid=1,tgid=1,monotonic_ns='+str(time.monotonic_ns()),flush=True)\n"

    def test_stuck_initialization_times_out_without_releasing_gpu_work(self):
        reached, text, extra = self.run_child(self.runtime()+"time.sleep(.3)\n")
        self.assertFalse(reached)
        self.assertTrue(extra["engine_init_timeout"])
        self.assertGreaterEqual(extra["engine_init_elapsed_seconds"], .05)
        self.assertNotIn(b"CAMPAIGN_WORK_BEGIN", text)

    def test_bindings_ready_disables_short_deadline_for_later_work(self):
        body = self.runtime()+"print('GPU_M2D_EVENT,event=BINDINGS_READY,',flush=True)\ntime.sleep(.15)\n"
        body += "print("+repr(g5.GATE_MARKER.decode()+"pid=1,")+",flush=True)\n"
        reached, _, extra = self.run_child(body)
        self.assertTrue(reached)
        self.assertNotIn("engine_init_timeout", extra)

    def test_prelude_before_runtime_is_not_charged_to_initialization(self):
        body = "time.sleep(.15)\n"+self.runtime()+"print('GPU_M2D_EVENT,event=BINDINGS_READY,',flush=True)\n"
        body += "print("+repr(g5.GATE_MARKER.decode()+"pid=1,")+",flush=True)\n"
        reached, _, extra = self.run_child(body)
        self.assertTrue(reached)
        self.assertNotIn("engine_init_timeout", extra)

    def test_default_preserves_original_g5_behavior(self):
        with patch.object(g5, "drain_until_marker", return_value=True) as original:
            self.assertTrue(g5.drain_engine_initialization(None, None, bytearray(), 7200, None, {}))
            self.assertEqual(original.call_args.args[-1], 7200)

    def test_normal_exit_is_not_a_timeout(self):
        reached, _, extra = self.run_child(self.runtime())
        self.assertFalse(reached)
        self.assertNotIn("engine_init_timeout", extra)

    def test_classification_requires_damage_lossless_pre_inference_phase_and_full_budget(self):
        s = dict(status="FAIL_CLOSED", trials_requested=1, lost_event_count=0,
            failures=["segment failed closed: runner did not reach the campaign gate"],
            segment_details=[dict(completed=0, crashed_trial=None, engine_init_timeout=True,
                engine_init_timeout_seconds=60, engine_init_elapsed_seconds=60.01)])
        text = "GPU_M2D_EVENT,event=RUNTIME_BEGIN,pid=1,tgid=1,monotonic_ns=1,\n"
        self.assertTrue(initialization_candidate(s, text, 1))
        self.assertFalse(initialization_candidate(s, text, 0))
        self.assertFalse(initialization_candidate(dict(s, lost_event_count=1), text, 1))
        for event in ("BINDINGS_READY", "CLEAN_PASS_BEGIN", "TRIAL_BEGIN", "SITE_FLIPPED"):
            self.assertFalse(initialization_candidate(s, text+f"event={event},\n", 1))
        altered = dict(s, segment_details=[dict(s["segment_details"][0], engine_init_elapsed_seconds=59.99)])
        self.assertFalse(initialization_candidate(altered, text, 1))

    def test_retained_native_timeout_publishes_without_a_separate_delayed_cleanup_certificate(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);trial=root/'trials/model/L1/t000';segment=trial/'gpu/run_test/segment_000'
            segment.mkdir(parents=True)
            level=dict(level='L1');asset=dict(engine_sha256='a'*64,levels=[level]);assets=dict(master_seed=7,models=dict(model=asset))
            host=dict(model='model',level=level,trial_index=0,actual_hamming=1,candidate_sha256='candidate')
            atomic_json(trial/'host.json',host)
            seed=int.from_bytes(seed_key(7,'model','a'*64,'L1',0,'gpu')[:8],'big')
            summary=dict(status='FAIL_CLOSED',trials_requested=1,lost_event_count=0,seed=seed,engine_sha256='candidate',
                failures=['segment failed closed: runner did not reach the campaign gate'],
                segment_details=[dict(completed=0,crashed_trial=None,runner_alive_after_cleanup=False,
                    engine_init_timeout=True,engine_init_timeout_seconds=60,engine_init_elapsed_seconds=60.1)])
            atomic_json(segment.parent/'summary.json',summary)
            (segment/'harness.log').write_text('GPU_M2D_EVENT,event=RUNTIME_BEGIN,pid=1,tgid=1,monotonic_ns=1,\n')
            published=dict(outcome='HOST_TIMEOUT',gpu_summary=str(segment.parent/'summary.json'))
            with patch('automatic_recovery.commit_gpu_output'),patch('automatic_recovery.publish_retained',return_value=published):
                result=recover_trial(root,trial,assets,0,None)
            self.assertEqual(result['certificate'],published['gpu_summary'])


if __name__ == "__main__":
    unittest.main()
