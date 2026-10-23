"""Synthetic-only codec/features parity and optional bounded CPU benchmark."""
import os
for _name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_name]='2'
import argparse
import copy
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
import unittest
import numpy as np
from decoder import Signal,parse
from features import Layout
from packed_layout import PackedLayout
from inference_features import StreamingCapture
from tabular_inference import TabularLayout
from test_inference_features import fixture
from test_packed_layout import synthetic

BASE=Path(__file__).resolve().parents[2]
DBC=BASE/'outputs/detector-engineering/autonomous/external_reference/anonymized.dbc'


class TabularTests(unittest.TestCase):
    def test_all_published_layouts_mixed_ids_dlc_and_residuals(self):
        messages=parse(DBC.read_text());ids=sorted(messages)
        self.assertEqual((len(ids),sum(map(len,messages.values()))),(105,664))
        frames=synthetic(ids+[0x1ffffffe]);frames=frames[np.random.default_rng(8).permutation(len(frames))]
        for mode in ('raw','decoded'):
            reference=Layout(messages,ids,mode);candidate=TabularLayout(messages,ids,mode)
            self.assertEqual(reference.specs,candidate.specs)
            for a,b in zip(reference.decode(frames),candidate.decode(frames)):np.testing.assert_array_equal(a,b)
    def test_signed64_both_endian_and_wide_centering(self):
        messages={1:[Signal('signedBig',7,64,False,True,.25,-7),Signal('unsignedLittle',0,64,True,False,2.,3.)],737:[Signal('wide',0,42,True,False)]}
        frames=synthetic([1,737,99]);reference=Layout(messages,[1,737],'decoded');candidate=TabularLayout(messages,[1,737],'decoded')
        for a,b in zip(reference.decode(frames),candidate.decode(frames)):np.testing.assert_array_equal(a,b)
        f,original,norm=fixture('decoded');messages={1:[Signal('partial',1,5,True,False)],737:[Signal('wide',0,42,True,False)]}
        newer=TabularLayout(messages,original.vocab,'decoded')
        rows=np.array([17,2,2,0,9,8,4,7,16])
        for context in (False,True):
            expected=StreamingCapture(f,original).build(rows,norm,context)
            actual=StreamingCapture(f,newer).build(rows,norm,context)
            for a,b in zip(expected,actual):np.testing.assert_array_equal(a,b)
    def test_whole_features_raw_decoded_context_own_gaps_and_ties(self):
        for mode in ('raw','decoded'):
            f,reference,norm=fixture(mode)
            messages={1:[Signal('partial',1,5,True,False)],737:[Signal('wide',0,42,True,False)]}
            candidate=TabularLayout(messages,reference.vocab,mode)
            # Nontrivial normalization, while preserving the 42bit mean.
            for ident in norm:norm[ident]['scale']=np.arange(reference.slots)+1.
            rows=np.array([17,2,2,0,9,8,4,7,16])
            for context in (False,True):
                for query in (rows,np.array([],np.int64)):
                    a=StreamingCapture(f,reference).build(query,norm,context)
                    b=StreamingCapture(f,candidate).build(query,norm,context)
                    for x,y in zip(a,b):np.testing.assert_array_equal(x,y)
    def test_used_invalid_missing_and_unused_norms_preserve_reference_policy(self):
        f,reference,norm=fixture('raw');candidate=TabularLayout({},reference.vocab,'raw')
        original=StreamingCapture(f,reference);new=StreamingCapture(f,candidate)
        # Absent known ID4 is unused; invalid metadata must not silently become
        # a valid default if subsequently used, but need not block this query.
        norm[4]={'mean':np.array([np.nan]),'scale':np.array([0])}
        for context in (False,True):
            for a,b in zip(original.build(np.array([3]),norm,context),new.build(np.array([3]),norm,context)):np.testing.assert_array_equal(a,b)
        missing=copy.deepcopy(norm);del missing[1]
        malformed=copy.deepcopy(norm);malformed[1]['scale'][0]=0
        for invalid in (missing,malformed):
            for cap in (original,new):
                with self.assertRaises(ValueError):cap.build(np.array([3]),invalid,True)
        # No dictionary-identity binding: changes are visible on every batch.
        before=new.build(np.array([3]),norm,False)
        norm[1]['mean']+=1
        after=new.build(np.array([3]),norm,False)
        self.assertFalse(np.array_equal(before[1],after[1]))
        for a,b in zip(original.build(np.array([3]),norm,False),after):np.testing.assert_array_equal(a,b)
    def test_partial_dlc_semantics_unchanged_and_bad_frames_fail(self):
        messages={1:[Signal('partial',8,16,True,False)]};f=synthetic([1]);f['dlc']=2
        reference=Layout(messages,[1],'decoded');candidate=TabularLayout(messages,[1],'decoded')
        for a,b in zip(reference.decode(f),candidate.decode(f)):np.testing.assert_array_equal(a,b)
        values,active=candidate.decode(f);self.assertFalse(active[:,0].any());self.assertTrue(active[:,1:].any())
        f['dlc'][0]=9
        with self.assertRaises(ValueError):candidate.decode(f)


def benchmark(out):
    """At most five process-CPU seconds and64MiB synthetic working arrays."""
    started=time.process_time();wall=time.perf_counter();messages=parse(DBC.read_text());vocab=np.array(sorted(messages)+[0x1ffffffe])
    dtype=[('timestamp','f8'),('can_id','i8'),('dlc','i2'),('payload','u1',(8,))]
    frames=np.zeros(2048,dtype);frames['timestamp']=np.arange(2048)*.001;frames['can_id']=np.resize(vocab,2048);frames['dlc']=8
    frames['payload']=np.random.default_rng(987).integers(0,256,(2048,8),dtype=np.uint8)
    old_layout=PackedLayout(messages,vocab,'decoded');new_layout=TabularLayout(messages,vocab,'decoded')
    norm={int(i):dict(mean=np.zeros(old_layout.slots),scale=np.ones(old_layout.slots)) for i in vocab}
    old=StreamingCapture(frames,old_layout);new=StreamingCapture(frames,new_layout);rows=np.arange(1536,2048)
    expected=old.build(rows,norm,True);actual=new.build(rows,norm,True)
    for a,b in zip(expected,actual):np.testing.assert_array_equal(a,b)
    output_bytes=sum(a.nbytes for a in expected)
    metadata_bytes=sum(v.nbytes for v in vars(new_layout).values() if isinstance(v,np.ndarray))
    # Three copies of model-facing assembly plus cache/intermediate tables and
    # results retained for parity. This estimates working arrays, not total RSS.
    array_bound=output_bytes*5+2048*new_layout.slots*8*20+frames.nbytes+metadata_bytes
    if array_bound>64*1024**2:raise RuntimeError('Synthetic working-array bound exceeds64MiB')
    samples={'old':[],'new':[]};cpu={'old':0.,'new':0.};rounds=0
    # Paired alternating order; enough repeats for >15.625ms stage resolution.
    while rounds<12 and time.process_time()-started<3.:
        for name,cap in (('old',old),('new',new)) if rounds%2==0 else (('new',new),('old',old)):
            before_cpu=time.process_time();before_wall=time.perf_counter();result=cap.build(rows,norm,True)
            samples[name].append(time.perf_counter()-before_wall);cpu[name]+=time.process_time()-before_cpu
            if time.process_time()-started>5.:raise RuntimeError('Five CPU-second synthetic budget exceeded')
        rounds+=1
    if rounds<3:raise RuntimeError('Insufficient paired repetitions within synthetic budget')
    old_median=float(np.median(samples['old']));new_median=float(np.median(samples['new']));gain=1-new_median/old_median
    paths=[Path(__file__),Path(__file__).with_name('tabular_inference.py'),Path(__file__).with_name('packed_layout.py'),Path(__file__).with_name('features.py'),Path(__file__).with_name('inference_features.py'),DBC]
    result=dict(schema='future-tabular-synthetic-benchmark-v1',promoted=False,scope='Synthetic CPU context features only; no captures/models/accuracy or whole-run speed claim',rows=512,frames=2048,paired_rounds=rounds,exact_feature_parity=True,wall_samples=samples,median_wall_seconds=dict(old=old_median,new=new_median),total_stage_cpu_seconds=cpu,relative_whole_context_gain=gain,decision='eligible_for_later_independent_actual_parity_only' if gain>=.20 else 'stop_optimization_branch_below20percent',estimated_working_array_bound_bytes=array_bound,process_cpu_seconds=time.process_time()-started,wall_seconds=time.perf_counter()-wall,torch_imported='torch' in sys.modules,numpy=np.__version__,python=sys.version,platform=platform.platform(),source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},limitations=['Single synthetic uniformID/DLC8 geometry; actualtraffic differs','No normalization optimization; reference lookup/history/assembly retained','Partial-DLC field semantics preserved including known present-bit loss','No deployment/fullcapture/runtime benefit established'])
    with Path(out).open('x',encoding='utf-8') as stream:json.dump(result,stream,indent=2,allow_nan=False)
    print(json.dumps({k:result[k] for k in ('paired_rounds','relative_whole_context_gain','decision','process_cpu_seconds','estimated_working_array_bound_bytes','torch_imported')}))


if __name__=='__main__':
    if '--benchmark' in sys.argv:
        parser=argparse.ArgumentParser();parser.add_argument('--benchmark',required=True);benchmark(parser.parse_args().benchmark)
    else:unittest.main()
