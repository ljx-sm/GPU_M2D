"""Lossless archive recovery and consumed-slot merging for large-rho plans."""
import argparse
import gzip
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'tools/g5_faultinj'))
import artifact_compression as ac
spec=importlib.util.spec_from_file_location('g5_archival_test',PROJECT/'tools/g5_faultinj/run_g5_campaign.py')
g5=importlib.util.module_from_spec(spec);spec.loader.exec_module(g5)
spec=importlib.util.spec_from_file_location('rho_storage_test',PROJECT/'tools/g13_rho/storage.py')
storage=importlib.util.module_from_spec(spec);spec.loader.exec_module(storage)


class ArchivalTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)

    def test_bad_existing_archive_preserves_original(self):
        path=self.root/'cache_work.csv';path.write_bytes(b'original evidence\n')
        (self.root/'cache_work.csv.gz').write_bytes(b'broken archive')
        with self.assertRaises(gzip.BadGzipFile):ac.compress_losslessly(path)
        self.assertEqual(path.read_bytes(),b'original evidence\n')

    def test_closed_hardlinks_are_archived_once_and_accuracy_data_survives(self):
        segment=self.root/'segment_000';segment.mkdir()
        text=b'GPU_M2D_EVENT,event=TRIAL_END,trial_index=0,\n'*100
        log=self.root/'harness.log';log.write_bytes(text)
        os.link(log,segment/'harness.log')
        accuracy=self.root/'g1_5_g5_image_detail.csv';accuracy.write_bytes(b'accuracy rows unchanged\n')
        def atomic(path,data):path.write_text(json.dumps(data))
        storage.compact_closed_level(self.root,atomic)
        manifest=json.loads((self.root/'compression_manifest.json').read_text())
        self.assertEqual(len(manifest['records']),1)
        self.assertEqual(manifest['original_unique_bytes'],len(text))
        self.assertEqual(accuracy.read_bytes(),b'accuracy rows unchanged\n')
        for source in (log,segment/'harness.log'):
            self.assertFalse(source.exists())
            with gzip.open(str(source)+'.gz','rb') as f:self.assertEqual(f.read(),text)

    def test_restart_merge_reads_archived_tail_and_keeps_only_consumed_slots(self):
        fm=g5.fault_model;level=dict(s=1,d=0,t=0,bits=1)
        source,anchors=fm._fixture();index=fm.ResidencyIndex(source)
        segments=[]
        for k,(assigned,completed,crash,first) in enumerate(((3,1,1,0),(1,1,None,2))):
            directory=self.root/f'segment_{k:03d}';directory.mkdir()
            campaign=[fm.sample_trial(level,t,index,anchors,7+k) for t in range(assigned)]
            fm.write_work_csv(directory/'work.csv',campaign)
            for name,(fields,trial_col,target_col) in g5.MERGE_CSV_SPECS.items():
                if name=='work.csv':continue
                result=[]
                for t in range(completed):
                    row=['']*len(fields);row[trial_col]=str(t)
                    if target_col is not None:row[target_col]=campaign[t][0]['target_id']
                    result.append(row)
                g5.write_merged_csv(directory/name,fields,result)
            cache_work=[];cache_results=[]
            for t in range(assigned):
                for c in range(2):
                    cache_work.append([str(t),str(c),f'c{t:03d}-{c}','a',str(c),'0','0x1000','0','0','read_only'])
                    if t<completed:
                        row=['']*len(g5.CACHE_RESULT_FIELDS);row[2]=str(t);row[3]=str(c);row[4]=f'c{t:03d}-{c}'
                        cache_results.append(row)
            g5.write_merged_csv(directory/'cache_work.csv',g5.cache_model.CACHE_WORK_FIELDS,cache_work)
            g5.write_merged_csv(directory/'g1_5_g8_cache_site_result.csv',g5.CACHE_RESULT_FIELDS,cache_results)
            if k==0:
                before=g5.read_result_csv(directory/'cache_work.csv',g5.cache_model.CACHE_WORK_FIELDS)
                info=ac.compress_losslessly(directory/'cache_work.csv')
                self.assertTrue(info['decompression_verified'])
                self.assertEqual(g5.read_result_csv(directory/'cache_work.csv',g5.cache_model.CACHE_WORK_FIELDS),before)
            segments.append(dict(segment=k,dir=directory,name=directory.name,seed=7+k,trials=assigned,
                first_trial=first,completed=completed,crashed_trial=crash,campaign=campaign,extra=dict(level=level)))
        args=argparse.Namespace(trials=3,device=0,seed=7)
        result=g5.merge_campaign_outputs(self.root,segments,args,1)
        self.assertEqual([r['trial_index'] for r in result['trial_rows']],['0','2'])
        work=g5.read_result_csv(self.root/'cache_work.csv',g5.cache_model.CACHE_WORK_FIELDS)
        self.assertEqual([r[0] for r in work],['0','0','1','1','2','2'])
        self.assertEqual([r[2] for r in work],['c000-0','c000-1','c001-0','c001-1','c002-0','c002-1'])
        cache_results=g5.read_result_csv(self.root/'g1_5_g8_cache_site_result.csv',g5.CACHE_RESULT_FIELDS)
        self.assertEqual([r[2] for r in cache_results],['0','0','2','2'])


if __name__=='__main__':unittest.main()
