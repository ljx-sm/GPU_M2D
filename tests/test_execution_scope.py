"""A user cancellation is neither an observed Host failure nor a pending retry."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools/g10_host_gpu'))
from common import atomic_json,MODELS
from execution_scope import active_models,cancelled_identities
from analyze import point_stats
from supervisor import Supervisor


class ExecutionScopeTests(unittest.TestCase):
    def test_cancelled_trials_preserve_count_conservation_and_unknown_accuracy(self):
        rows=[dict(trial_index=0,status='JOINT_TRIAL_VERIFIED',outcome='SDC_TOP1',completed=True,top1_pct=80)]
        s=point_stats(rows,100,cancelled_indices=list(range(1,100)))
        self.assertEqual(s['status'],'FINISHED_WITH_CANCELLATIONS')
        self.assertEqual(s['cancelled_trials'],99)
        self.assertEqual(s['pending_trials'],0)
        self.assertEqual(s['host_failure_trials'],0)
        self.assertEqual(s['gpu_process_fatal_trials'],0)
        self.assertIsNone(s['effective_top1_pct'])
        self.assertEqual(s['effective_top1_requested_lower_bound_pct'],.8)
        self.assertEqual(s['effective_top1_requested_upper_bound_pct'],99.8)

    def test_published_trial_cannot_also_be_cancelled(self):
        row=dict(trial_index=0,status='JOINT_TRIAL_VERIFIED',outcome='HOST_CONTEXT_FAIL',completed=False,top1_pct=None)
        with self.assertRaises(RuntimeError):point_stats([row],100,cancelled_indices=[0])
        with self.assertRaises(RuntimeError):point_stats([],100,cancelled_indices=[1,1])
        with self.assertRaises(RuntimeError):point_stats([],100,cancelled_indices=[100])

    def test_explicit_scope_selects_vit_and_does_not_recover_cancelled_swin(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            self.assertEqual(active_models(root),list(MODELS))
            atomic_json(root/'watchdog/execution_scope.json',dict(user_authorized=True,active_models=[MODELS[-1]]))
            for m in [MODELS[-2],MODELS[-1]]:(root/f'trials/{m}/L6/t035/gpu').mkdir(parents=True)
            self.assertEqual(active_models(root),[MODELS[-1]])
            self.assertEqual(Supervisor(root).outstanding(),[root/f'trials/{MODELS[-1]}/L6/t035'])

    def test_unapproved_or_invalid_scope_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for value in [dict(active_models=[MODELS[-1]]),dict(user_authorized=True,active_models=['unknown']),
                          dict(user_authorized=True,active_models=[MODELS[-1],MODELS[-1]])]:
                atomic_json(root/'watchdog/execution_scope.json',value)
                with self.assertRaises(RuntimeError):active_models(root)

    def test_cancellation_manifest_preserves_registered_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);row=dict(model=MODELS[-2],level='L6',trial_index=35)
            atomic_json(root/'cancellations.json',dict(user_authorized=True,identities=[row]))
            self.assertEqual(cancelled_identities(root),{(MODELS[-2],'L6',35)})
            atomic_json(root/'cancellations.json',dict(user_authorized=True,identities=[row,row]))
            with self.assertRaises(RuntimeError):cancelled_identities(root)


if __name__=='__main__':unittest.main()
