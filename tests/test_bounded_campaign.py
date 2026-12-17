"""Behavioral equivalence and journal durability for bounded-memory campaigns."""
import csv
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'tools/g5_faultinj'))
sys.path.insert(0,str(PROJECT/'tools/g8_cache'))
import bounded_campaign as b
import cache_model as cm
spec=importlib.util.spec_from_file_location('g5_bounded_test',PROJECT/'tools/g5_faultinj/run_g5_campaign.py')
g5=importlib.util.module_from_spec(spec);spec.loader.exec_module(g5)


class BoundedTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)

    def test_sampled_work_is_byte_identical_to_legacy_rng_and_writer(self):
        _,m=cm._fixture(self.root,[[(0,9)],[],[(6,9)],[(0,9)]])
        classes={cm.READ_ONLY:('trt-internal-0',),cm.ENGINE_WRITTEN:()}
        live={'trt-internal-0':0x1000,'trt-binding-data-gpu-0':0x2000}
        n,legacy=cm.sample_cache_campaign(m,classes,.04,7,7,live)
        old=self.root/'old.csv';cm.write_cache_work(old,legacy)
        new=self.root/'new.csv';n2,index=b.sample_cache_to_disk(cm,m,classes,.04,7,7,live,new)
        self.assertEqual(n,n2);self.assertEqual(old.read_bytes(),new.read_bytes())
        reopened=b.IndexedCacheWork.existing(new,7,cm.CACHE_WORK_FIELDS)
        for t in range(7):
            expected=[{k:s[k] for k in cm.CACHE_WORK_FIELDS} for s in legacy[t]]
            self.assertEqual(index[t],expected);self.assertEqual(reopened[t],expected)
        zero=self.root/'zero.csv';_,z=b.sample_cache_to_disk(cm,m,classes,0.,4,7,live,zero)
        self.assertEqual([z[t] for t in range(4)],[[],[],[],[]])

    def test_journal_cleanup_never_decodes_or_truncates_the_existing_log(self):
        log=self.root/'harness.log';journal=b.JournaledOutput(log)
        data=(b'GPU_M2D_EVENT,event=CACHE_FLIPPED,trial_index=0,cache_index=0,\n'*10000)
        journal.extend(data)
        self.assertLessEqual(len(journal.tail),128<<10)
        self.assertEqual(len(journal),len(data))
        self.assertEqual(journal[len(data)-91:],data[-91:])
        with patch.object(journal,'decode',side_effect=MemoryError('must never decode in cleanup')) as decode:
            g5.cleanup_segment(None,Mock(),journal,log,{})
            decode.assert_not_called()
        self.assertEqual(log.read_bytes(),data)

    def test_disk_log_keeps_fatal_classification_and_unterminated_signatures(self):
        campaign=[[dict(target_id='t000-s0')]]
        prefix=('GPU_M2D_EVENT,event=TRIAL_BEGIN,trial_index=0,pid=1\n'
                'GPU_M2D_EVENT,event=SITE_FLIPPED,trial_index=0,target_id=t000-s0,pid=1\n')
        for known in (True,False):
            signature='an illegal memory access was encountered' if known else 'unknown failure'
            text=prefix+'GPU_M2D_G1_5_FAIL: '+signature
            journal=b.JournaledOutput(self.root/f'death{known}.log')
            raw=text.encode()
            for i in range(0,len(raw),11):journal.extend(raw[i:i+11])
            view=journal.decode()
            self.assertIn('GPU_M2D_G1_5_FAIL',view.control_text())
            self.assertEqual(g5.analyze_process_death(view,campaign),
                             g5.analyze_process_death(text,campaign))
            journal.close()
            self.assertEqual(g5.analyze_process_death(journal.decode(),campaign),
                             g5.analyze_process_death(text,campaign))

    def fixture(self,missing_event=False):
        sites=[];result=[];trials=[];lines=[]
        for t in range(3):
            s=dict(trial_index=t,cache_index=0,target_id=f'c{t:03d}-0',allocation_id='a',byte_offset=0,
                bit_in_byte=0,expected_gpu_va=0x1000,start_image=0,last_image=0,cache_class=cm.READ_ONLY)
            sites.append([s]);r=dict.fromkeys(g5.CACHE_RESULT_FIELDS,'0')
            r.update(run_id='test',trial_index=str(t),cache_index='0',target_id=s['target_id'],allocation_id='a',
                gpu_va='0x1000',expected_gpu_va='0x1000',cache_class=cm.READ_ONLY,applied='1',
                before='0',after='1',xor_mask='1',remove_before='1',remove_after='0',removal='re_xor')
            result.append(r);trials.append(dict(trial_index=str(t),images_evaluated='1',injected_outcome='BENIGN'))
            lines.append(f'GPU_M2D_EVENT,event=TRIAL_BEGIN,trial_index={t},\r\n')
            if not (missing_event and t==1):
                lines.append(f'GPU_M2D_EVENT,event=CACHE_FLIPPED,trial_index={t},cache_index=0,before=0,after=1,\r\n')
            lines.append(f'GPU_M2D_EVENT,event=CACHE_REMOVED,trial_index={t},cache_index=0,before=1,after=0,\r\n')
            lines.append(f'GPU_M2D_EVENT,event=TRIAL_END,trial_index={t},\r\n')
        log=''.join(lines)+'GPU_M2D_G5_CAMPAIGN_PASS'
        return sites,result,trials,log

    def test_streamed_results_and_event_checks_match_legacy_including_missing_event(self):
        for missing in (False,True):
            sites,result,trials,text=self.fixture(missing)
            path=self.root/f'rows{missing}.csv'
            with path.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=g5.CACHE_RESULT_FIELDS);w.writeheader();w.writerows(result)
            journal=b.JournaledOutput(self.root/f'harness{missing}.log')
            raw=text.encode()
            for i in range(0,len(raw),7):journal.extend(raw[i:i+7])
            # A non-newline-terminated final signature is visible before close.
            self.assertIn('GPU_M2D_G5_CAMPAIGN_PASS',journal.decode())
            journal.close();view=journal.decode()
            self.assertEqual(list(g5.iter_selected_events(text,g5.TRIAL_EVENT_NAMES)),list(g5.iter_selected_events(view,g5.TRIAL_EVENT_NAMES)))
            expected=g5.verify_cache_rows(sites,result,trials)+g5.verify_cache_events(text,result)
            actual,stats=b.verify_cache_file(sites,path,trials,view,g5.CACHE_RESULT_FIELDS,g5.verify_cache_rows,g5.verify_cache_events)
            if missing:
                self.assertTrue(actual and expected)
                self.assertTrue(all(x.startswith('CACHE_FLIPPED:') for x in actual+expected))
            else:
                self.assertEqual(actual,expected)
            self.assertEqual(stats['cache_rows'],3)
            self.assertEqual(stats['removal_counts'],{'re_xor':3})


if __name__=='__main__':unittest.main()
