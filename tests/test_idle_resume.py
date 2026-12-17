"""Protect trial identity and evidence when an unreleased probe sees a co-tenant."""
import csv
import gzip
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'tools/g5_faultinj'))
sys.path.insert(0,str(PROJECT/'tools/g8_cache'))
import idle_resume as recovery
import bounded_campaign as bounded
import cache_model


class IdleResumeTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)

    def test_only_pre_injection_idle_failure_is_eligible(self):
        detail=dict(completed=0,crashed_trial=None,g8_cache=None)
        summary=dict(status='FAIL_CLOSED',failures=['segment failed closed: G8 idle rule: residency pass not on an idle GPU (fail-closed): other compute app(s) on the GPU: [123]'],segment_details=[detail])
        self.assertTrue(recovery.eligible(summary))
        for key,value in [('completed',1),('crashed_trial',0),('g8_cache',{})]:
            bad=dict(summary,segment_details=[dict(detail,**{key:value})])
            self.assertFalse(recovery.eligible(bad))
        self.assertFalse(recovery.eligible(dict(summary,failures=['cache verification failed'])))

    def test_no_retry_after_release_or_with_live_runner(self):
        segment=dict(fatal=['GPU busy'],extra=dict(idle_probe_retryable=True,runner_alive_after_cleanup=False))
        self.assertTrue(recovery.retryable(segment))
        for key in ['injection_release_issued','runner_alive_after_cleanup']:
            self.assertFalse(recovery.retryable(dict(segment,extra=dict(segment['extra'],**{key:True}))))
        self.assertFalse(recovery.retryable(dict(segment,fatal=[])))

    def test_unstarted_probe_archive_preserves_bytes_and_rejects_any_trial(self):
        source=self.root/'segment_019';source.mkdir()
        log=source/'harness.log';log.write_bytes(b'L2_PROBE_PASS_END\n')
        (source/'work.csv').write_bytes(b'full sampled DRAM plan\n')
        dest=self.root/'recovery'/'old_probe'
        recovery.archive_probe(source,dest)
        self.assertEqual((dest/'work.csv').read_bytes(),b'full sampled DRAM plan\n')
        self.assertFalse(source.exists())
        for event in ('TRIAL_BEGIN','SITE_FLIPPED','CACHE_FLIPPED'):
            (dest/'harness.log').write_text(f'GPU_M2D_EVENT,event={event},trial_index=0,\n')
            with self.assertRaisesRegex(RuntimeError,'injection events'):
                recovery.assert_unreleased(dest)
        (dest/'harness.log').write_text('probe only\n')
        gate=dest/'.release_1';gate.touch()
        with self.assertRaisesRegex(RuntimeError,'release gate'):
            recovery.assert_unreleased(dest)

    def test_gzip_cache_prefix_keeps_original_site_values(self):
        fields=cache_model.CACHE_WORK_FIELDS
        path=self.root/'cache.csv'
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
            for t in range(3):
                w.writerow(dict(trial_index=t,cache_index=0,target_id=f'c{t:03d}-0',allocation_id='a',byte_offset=4,bit_in_byte=2,expected_gpu_va='0x1004',start_image=2,last_image=9,cache_class='read_only'))
        zipped=self.root/'cache.csv.gz'
        with gzip.open(zipped,'wb') as f:f.write(path.read_bytes())
        plain=recovery.SequentialCachePlan(path,fields);gz=recovery.SequentialCachePlan(zipped,fields)
        try:
            for t in range(3):self.assertEqual(plain[t],gz[t])
        finally:plain.close();gz.close()

    def test_existing_log_index_is_read_only_and_rejects_invalid_brackets(self):
        from types import SimpleNamespace
        core=SimpleNamespace(bounded_campaign=bounded)
        path=self.root/'harness.log'
        raw=(b'GPU_M2D_EVENT,event=TRIAL_BEGIN,trial_index=0,\n'
             b'GPU_M2D_EVENT,event=TRIAL_END,trial_index=0,\n'
             b'GPU_M2D_EVENT,event=TRIAL_BEGIN,trial_index=1,\n')
        path.write_bytes(raw);view=recovery.existing_log(core,path)
        self.assertEqual(path.read_bytes(),raw)
        self.assertEqual(len(list(view.trial_text(0).iter_lines())),2)
        path.write_bytes(raw+b'GPU_M2D_EVENT,event=TRIAL_BEGIN,trial_index=1,\n')
        with self.assertRaisesRegex(RuntimeError,'bracket'):
            recovery.existing_log(core,path)


if __name__=='__main__':unittest.main()
