"""Never turn unknown physical relations into valid fault measurements."""
from pathlib import Path
import copy
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools/g10_host_gpu'))
from mapping_coverage import candidate,valid_bootstrap


class MappingCoverageTests(unittest.TestCase):
    def fixture(self):
        s=dict(status='FAIL_CLOSED',trials_requested=1,lost_event_count=0,
            engine_sha256='candidate',runner_sha256='runner',device_uuid='uuid',table_dir='frozen-table',workload='model',
            failures=['segment failed closed: snapshot refused (fail-closed): trt-internal-0: PA page 0x11c00000 OUTSIDE the G3 table universe (fail-closed -- build the table for it, never extrapolate)'],
            segment_details=[dict(completed=0,crashed_trial=None,runner_alive_before_cleanup=True,
                runner_alive_after_cleanup=False,runner_returncode_before_cleanup=None,
                runner_returncode_after_cleanup=-15,runner_cleanup_wait_timeout=False)])
        text='\n'.join(f'event={e},' for e in ['RUNTIME_BEGIN','CLEAN_PASS_END','L2_PROBE_PASS_END','CAMPAIGN_GATE_WAIT'])
        return s,text

    def test_only_cleaned_pre_injection_coverage_rejection_is_eligible(self):
        s,text=self.fixture();self.assertTrue(candidate(s,text))
        for marker in ['CAMPAIGN_WORK_BEGIN','TRIAL_BEGIN','SITE_FLIPPED','CACHE_FLIPPED']:
            self.assertFalse(candidate(s,text+f'event={marker},'))
        self.assertFalse(candidate(dict(s,lost_event_count=1),text))
        for field,value in [('runner_alive_after_cleanup',True),('runner_cleanup_wait_timeout',True),('completed',1)]:
            changed=copy.deepcopy(s);changed['segment_details'][0][field]=value
            self.assertFalse(candidate(changed,text))

    def test_other_snapshot_and_observer_failures_are_not_retried(self):
        s,text=self.fixture()
        for failure in ['segment failed closed: snapshot refused (fail-closed): PA alias detected',
                        'segment failed closed: observer lost events',
                        s['failures'][0]+'; missing mapping range']:
            self.assertFalse(candidate(dict(s,failures=[failure]),text))

    def test_multiple_uncovered_pages_are_an_exact_match(self):
        s,text=self.fixture();suffix=s['failures'][0].split(': trt-internal',1)[1]
        s['failures'][0]+='; trt-internal'+suffix.replace('0x11c00000','0x11e00000')
        self.assertTrue(candidate(s,text))

    def test_bootstrap_requires_same_engine_binary_gpu_and_table(self):
        s,_=self.fixture();b={k:s[k] for k in ['engine_sha256','runner_sha256','device_uuid','table_dir','workload']}
        b.update(status='G5_BOOTSTRAP_MEASURED',lost_event_count=0,runner_alive_after_cleanup=False)
        text='event=CLEAN_PASS_END,\nevent=CAMPAIGN_GATE_WAIT,'
        self.assertTrue(valid_bootstrap(s,b,text))
        for key in ['engine_sha256','runner_sha256','device_uuid','table_dir','workload']:
            self.assertFalse(valid_bootstrap(s,dict(b,**{key:'different'}),text))
        self.assertFalse(valid_bootstrap(s,dict(b,status='FAIL_CLOSED'),text))
        self.assertFalse(valid_bootstrap(s,dict(b,lost_event_count=1),text))

    def test_probe_or_injected_bootstrap_cannot_authorize_retry(self):
        s,_=self.fixture();b={k:s[k] for k in ['engine_sha256','runner_sha256','device_uuid','table_dir','workload']}
        b.update(status='G5_BOOTSTRAP_MEASURED',lost_event_count=0,runner_alive_after_cleanup=False)
        for e in ['L2_PROBE_PASS_BEGIN','TRIAL_BEGIN','CAMPAIGN_WORK_BEGIN','SITE_FLIPPED','CACHE_FLIPPED']:
            self.assertFalse(valid_bootstrap(s,b,'event=CLEAN_PASS_END,\nevent=CAMPAIGN_GATE_WAIT,\nevent='+e+','))


if __name__=='__main__':unittest.main()
