"""Invented finalizer fixtures only; no actual cache/model/capture access."""
import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import finalize_calibration_003 as f
class Tests(unittest.TestCase):
    def test_higher_ties_strict(self):
        a=np.r_[np.zeros(199),1.].astype(np.float32)
        self.assertEqual(f.higher(a),1.)
        self.assertEqual(f.higher(np.zeros(201,np.float32)),0.)
        for bad in ([],[-1],[float('nan')],[float('inf')]):
            with self.assertRaises(ValueError):f.higher(bad)
        self.assertEqual(f.higher(np.arange(201,dtype=np.float32)),199.)
    def test_full_population_support_and_forced_overlap(self):
        n=201;s=np.zeros((n,21),np.float32);w=np.zeros((n,3),bool);none=np.zeros((n,18),bool);partial=none.copy()
        s[-1,1:7]=2;s[-2,1:7]=1;s[0,0]=2;w[-1,0]=True;none[1,:]=True;partial[1:3,:]=True
        got=f.calculate(s,w,none,partial,dict.fromkeys(('42','43','44'),1.))
        self.assertEqual(got['cutoffs']['42']['P0S1_full'],1.)
        c=got['counts']['42']['P0S1_full'];self.assertEqual((c['statistical'],c['forced'],c['overlap'],c['union']),(2,1,1,2));self.assertEqual(c['B_cutoff_ties'],1)
        self.assertEqual((c['windows'],c['B_no_evidence'],c['B_partial_no_evidence']),(201,1,2))
        self.assertEqual(got['cutoffs']['44']['P1S1_metadata'],0.)
        none[-1,0]=True
        with self.assertRaises(ValueError):f.calculate(s,w,none,partial,dict.fromkeys(('42','43','44'),1.))
    def test_fraction_is_observed_not_assumed(self):
        n=100;s=np.zeros((n,21),np.float32);w=np.ones((n,3),bool);z=np.zeros((n,18),bool)
        c=f.calculate(s,w,z,z,dict.fromkeys(('42','43','44'),0.))['counts']['42']['P1S1_full']
        self.assertEqual(c['union'],100);self.assertFalse(c['empirical_union_at_most_one_percent'])
    def test_invalid_score_schema(self):
        for dtype in (np.float64,np.int64):
            with self.assertRaises(ValueError):f.calculate(np.zeros((1,21),dtype),np.zeros((1,3),bool),np.zeros((1,18),bool),np.zeros((1,18),bool),{})
        s=np.zeros((1,21),np.float32);s[0,0]=np.nan
        with self.assertRaises(ValueError):f.calculate(s,np.zeros((1,3),bool),np.zeros((1,18),bool),np.zeros((1,18),bool),{})
    def test_saved_geometry_gap_support_and_winner_negatives(self):
        n=96;t=np.arange(n,dtype=np.float64)*.01;t[50:]+=2;labels=np.zeros(n,np.uint8);run=np.r_[0,np.cumsum(np.diff(t)>1.,dtype=np.int64)]
        scores=np.zeros((n,21),np.float32);warning=np.zeros((n,3),bool);none=np.zeros((n,18),bool);none[:5,0]=True;warning[60,0]=True;scores[60,1]=3
        starts=np.array([0,32],np.int64);bcols=[i for i in range(21) if i not in (0,7,14)]
        w={k:[] for k in ('start','score','core_warning','B_no_evidence','B_partial_no_evidence','valid','continuity','label','trace_source_row')}
        for left in starts:
            sl=slice(left,left+64);w['start'].append(left);w['score'].append(scores[sl].max(0));w['core_warning'].append(warning[sl].any(0));w['B_no_evidence'].append(none[sl].all(0));w['B_partial_no_evidence'].append(none[sl].any(0));w['valid'].append(False);w['continuity'].append(run[left+63]);w['label'].append(False)
            w['trace_source_row'].append([left+int(np.flatnonzero((~none[sl,k])&(scores[sl,col]==scores[sl,col].max()))[0]) for k,col in enumerate(bcols)])
        w={k:np.asarray(v) for k,v in w.items()};f.replay_windows(t,labels,run,w,scores,warning,none,0)
        for key,val in (('valid',True),('continuity',999),('label',True),('score',9),('trace_source_row',70)):
            bad={k:v.copy() for k,v in w.items()};bad[key][0]=val
            with self.assertRaises(ValueError):f.replay_windows(t,labels,run,bad,scores,warning,none,0)
        with self.assertRaises(ValueError):f.replay_windows(t,labels,run,w,scores,warning,none,1)
        labels[0]=1
        with self.assertRaises(ValueError):f.replay_windows(t,labels,run,w,scores,warning,none,0)
    def test_missing_or_foreign_chunk_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'chunk-0000'
            with self.assertRaises(ValueError):f.chunk_inventory(root)
            root.mkdir();(root/'attempt-1').mkdir();f.chunk_inventory(root)
            (root/'foreign').mkdir()
            with self.assertRaises(ValueError):f.chunk_inventory(root)
    def test_exact_failed002_audited_cutoff_binding(self):
        h='cd91a5794ecebd089ef6f72a22791bf1082ce7a32a54f20e2018d6e878f10dd5'
        receipt=dict(schema='independent-calibration-pretest-actual-acceptance-002-v1',passed=True,complete=True,scientific_pretest_passed=False,pretest_sha256=h)
        f.audited_A_acceptance(receipt,h)
        for key,value in (('schema','unrelated'),('complete',False),('pretest_sha256','wrong'),('passed',False),('scientific_pretest_passed',True)):
            bad=dict(receipt);bad[key]=value
            with self.assertRaises(ValueError):f.audited_A_acceptance(bad,h)
        with self.assertRaises(ValueError):f.audited_A_acceptance(dict(passed=True,scientific_pretest_passed=False),h)
    def test_source_root_inventory_and_bound_partial(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'OWNER.json').write_text('{}');(root/'FROZEN.json').write_text('{}');(root/'captures').mkdir();f.source_inventory(root)
            foreign=root/'FAILURE.json';foreign.write_text('{}')
            with self.assertRaises(ValueError):f.source_inventory(root)
            # Preserve the foreign artifact; exercise a separate valid source instead.
            clean=root/'captures';part=clean/'attempt-1';part.mkdir();file=part/'FAILURE.json';file.write_text('{}');h=f.sha(file)
            release=dict(input_hashes={str(file):h},preserved_partial_hashes={str(file):h})
            f.preserved_partial(part,release,lambda:None)
            for bad in ({'input_hashes':{str(file):h}},dict(input_hashes={str(file):h},preserved_partial_hashes={str(file):'wrong'})):
                with self.assertRaises(ValueError):f.preserved_partial(part,bad,lambda:None)
            file.write_text('changed')
            with self.assertRaises(ValueError):f.preserved_partial(part,release,lambda:None)
    def test_terminal_identity_dead_and_hash(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'terminal.json';source=Path(tmp)/'cal'
            obj=dict(schema='calibration003-root-terminal-v1',complete=True,verified_dead=True,worker_pids=[123,124],calibration_directory=str(source))
            p.write_text(json.dumps(obj));r=dict(calibration_terminal_receipt=str(p),input_hashes={str(p):f.sha(p)})
            self.assertEqual(f.terminal(r,source,lambda p:False,lambda:None),obj)
            with self.assertRaises(ValueError):f.terminal(r,source,lambda p:p==124,lambda:None)
            for key,val in (('worker_pids',[123,123]),('worker_pids',[0]),('complete',False),('calibration_directory','other')):
                bad=dict(obj);bad[key]=val;p.write_text(json.dumps(bad));r['input_hashes'][str(p)]=f.sha(p)
                with self.assertRaises(ValueError):f.terminal(r,source,lambda p:False,lambda:None)
            p.write_text('{}')
            with self.assertRaises(ValueError):f.terminal(r,source,lambda p:False,lambda:None)
    def test_source_only_and_foreign_output(self):
        import ast
        source=Path(f.__file__).read_text(encoding='utf-8-sig');tree=ast.parse(source)
        imports=[v for v in tree.body if isinstance(v,(ast.Import,ast.ImportFrom))]
        self.assertFalse(any('numpy' in ast.unparse(v) or 'torch' in ast.unparse(v) for v in imports))
        self.assertNotIn('torch.load',source);self.assertNotIn('score_batch(',source)
        with self.assertRaises(ValueError):f.execute(SimpleNamespace(calibration='relative',out='x',review='x'))
if __name__=='__main__':unittest.main()
