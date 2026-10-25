"""Tiny invented state/window/trace fixtures only; no model, files or driver."""
import copy
import json
import unittest
import numpy as np
from features_002 import CausalSnapshots
import chunked_state_003 as state


def data(n,phase):
    layout=state.channel_layout(phase);rng=np.random.default_rng(13)
    scores=rng.random((n,layout['score_count'])).astype(np.float32)
    warning=np.zeros((n,3),bool);warning[::29,1]=True
    none=np.zeros((n,layout['B_count']),bool);peaks=[]
    ts=np.arange(n,dtype=np.float64)*.01
    if n>63:ts[63:]+=1.1
    if n>101:ts[101:]+=1.01
    labels=np.zeros(n,bool);labels[::37]=True
    for row in range(n):
        values=[]
        for path,(column,s0) in enumerate(zip(layout['B_indices'],layout['S0_paths'])):
            if (row+path)%11==0:
                none[row,path]=True;values.append(None);scores[row,column]=0
            else:
                value=float(np.float32((row%5)/3));bit=-1 if s0 else path%64
                peak=state.persisted_frame_peak([(value,path+2,bit),(value,path+1,bit)])
                values.append(peak);scores[row,column]=peak[0]
        peaks.append(tuple(values))
    return scores,warning,none,ts,labels,peaks


def oracle(values,phase):
    scores,warning,none,ts,labels,peaks=values;layout=state.channel_layout(phase)
    starts=np.arange(max(0,(len(ts)-64)//32+1),dtype=np.int64)*32
    run=np.r_[0,np.cumsum(np.diff(ts)>1,dtype=np.int64)]
    result=[]
    for start in starts:
        rows=slice(start,start+64);traces=[]
        for path in range(layout['B_count']):
            candidates=[(-peaks[row][path][0],row,peaks[row][path][1],peaks[row][path][2]) for row in range(start,start+64) if peaks[row][path] is not None]
            traces.append((-1,65535,-1) if not candidates else tuple(min(candidates)[1:]))
        result.append(dict(start=int(start),end=int(start+63),score=scores[rows].max(0),core_warning=warning[rows].any(0),
            B_no_evidence=none[rows].all(0),B_partial_no_evidence=none[rows].any(0),label=bool(labels[rows].any()),
            valid=bool(run[start]==run[start+63]),continuity=int(run[start+63]),traces=traces))
    return result


class Chunked003Fixtures(unittest.TestCase):
    def test_layout_and_exact_window_bytes(self):
        for phase,columns,bpaths,base,total in (('cal',21,18,149,347),('test',9,6,77,143)):
            layout=state.channel_layout(phase)
            self.assertEqual(layout['score_count'],columns);self.assertEqual(layout['B_count'],bpaths)
            self.assertEqual(layout['A_indices'],(0,7,14) if phase=='cal' else (0,3,6))
            values=data(64,phase);output,_,_=state.bridge_windows(*values[:5],0,values[5],phase)
            self.assertEqual(sum(v.nbytes for v in output.values()),total)
            self.assertEqual(sum(v.nbytes for key,v in output.items() if not key.startswith('trace_')),base)

    def test_whole_and_odd_chunks_json_typed_state_match_independent_oracle(self):
        for phase in ('cal','test'):
            values=data(257,phase);scores,warning,none,ts,labels,peaks=values
            expected,_,_=state.bridge_windows(scores,warning,none,ts,labels,0,peaks,phase)
            whole_builder=CausalSnapshots(np.array([1,2]),'invented')
            builder=CausalSnapshots(np.array([1,2]),'invented');tail=trace=None;parts=[]
            for row in range(257):whole_builder.observe(ts[row],99 if row%17==0 else 1+row%2,8,np.full(8,row%256,np.uint8),row)
            boundaries=[0,1,2,31,32,33,63,64,65,95,96,97,101,129,191,192,256,257]
            for start,stop in zip(boundaries,boundaries[1:]):
                for row in range(start,stop):builder.observe(ts[row],99 if row%17==0 else 1+row%2,8,np.full(8,row%256,np.uint8),row)
                output,tail,trace=state.bridge_windows(scores[start:stop],warning[start:stop],none[start:stop],ts[start:stop],labels[start:stop],start,peaks[start:stop],phase,tail,trace)
                parts.append(output);meta,arrays=state.export_boundary(builder,phase,tail,trace)
                self.assertLessEqual(state.boundary_storage_bound(meta,arrays),98304)
                builder,tail,trace=state.restore_boundary(json.loads(json.dumps(meta)),{k:v.copy() for k,v in arrays.items()},np.array([1,2]),'invented',phase)
            for key,value in expected.items():self.assertTrue(np.array_equal(value,np.concatenate([p[key] for p in parts])),(phase,key))
            for key,value in state.export_state(whole_builder).items():self.assertTrue(np.array_equal(value,state.export_state(builder)[key]),key)
            self.assertEqual(expected['start'].tolist(),[0,32,64,96,128,160,192])
            self.assertEqual(len(set(expected['start'].tolist())),len(expected['start']))
            for index,record in enumerate(oracle(values,phase)):
                for key in ('start','end','score','core_warning','B_no_evidence','B_partial_no_evidence','label','valid','continuity'):
                    self.assertTrue(np.array_equal(expected[key][index],record[key]),(phase,key,index))
                for path,identity in enumerate(record['traces']):
                    actual=tuple(int(expected[key][index,path]) for key in ('trace_source_row','trace_field_code','trace_physical_bit'))
                    self.assertEqual(actual,identity)

    def test_cast_before_ties_and_supported_zero_beats_absence(self):
        self.assertEqual(state.persisted_frame_peak([(1.+1e-9,9,3),(1.,1,7)]),(1.,1,7))
        self.assertEqual(state.persisted_frame_peak([None,(0.,3,2)]),(0.,3,2))
        phase='test';values=list(data(64,phase));values[0][:]=0;values[2][:]=True;values[5]=[(None,)*6 for _ in range(64)]
        values[2][5,0]=False;values[5][5]=((0.,4,1),)+(None,)*5
        output,_,_=state.bridge_windows(*values[:5],0,values[5],phase)
        self.assertEqual(output['trace_source_row'][0,0],5);self.assertEqual(output['trace_field_code'][0,0],4)
        self.assertFalse(output['B_no_evidence'][0,0]);self.assertEqual(output['trace_source_row'][0,1],-1)
        self.assertEqual(output['trace_field_code'][0,1],65535)

    def test_invalid_arrays_peaks_source_extent_and_missing_state_rejected(self):
        values=data(2,'test')
        for score in (np.inf,np.nan,-1.):
            altered=list(values);altered[0]=values[0].copy();altered[0][0,0]=score
            with self.assertRaises(ValueError):state.bridge_windows(*altered[:5],0,altered[5],'test')
        for peak in ((1e99,1,0),(1.,0,0),(1.,1,64),(1.,2**63,0)):
            with self.assertRaises(ValueError):state.persisted_frame_peak([peak])
        with self.assertRaises(ValueError):state.bridge_windows(*values[:5],state.MAX_POSITION-1,values[5],'test')
        with self.assertRaises(ValueError):state.bridge_windows(*values[:5],1,values[5],'test')
        with self.assertRaises(ValueError):state.bridge_windows(*values[:5],0,[(None,)]*2,'test')
        altered=list(values);altered[4]=values[4].astype(np.int64)
        with self.assertRaises(ValueError):state.bridge_windows(*altered[:5],0,altered[5],'test')

    def test_strict_gap_boundary_run_overflow_and_S0_path_identity(self):
        values=list(data(64,'test'));values[3]=np.r_[np.zeros(32),np.ones(32)].astype(np.float64)
        result,_,_=state.bridge_windows(*values[:5],0,values[5],'test')
        self.assertTrue(result['valid'][0]);self.assertEqual(result['continuity'][0],0)
        values[3][32:]=np.nextafter(1.,2.)
        result,_,_=state.bridge_windows(*values[:5],0,values[5],'test')
        self.assertFalse(result['valid'][0]);self.assertEqual(result['continuity'][0],1)
        before=data(2,'test');_,tail,trace=state.bridge_windows(*before[:5],0,before[5],'test')
        tail['run'][:]=state.MAX_POSITION;next_values=list(data(1,'test'));next_values[3][:]=3.
        with self.assertRaisesRegex(ValueError,'impossible'):state.bridge_windows(*next_values[:5],2,next_values[5],'test',tail,trace)
        for phase,path,bit in (('test',1,-1),('cal',2,0)):
            altered=list(data(1,phase));peaks=list(altered[5][0]);value=peaks[path]
            self.assertIsNotNone(value);peaks[path]=(value[0],value[1],bit);altered[5]=[tuple(peaks)]
            with self.assertRaisesRegex(ValueError,'physical-bit'):state.bridge_windows(*altered[:5],0,altered[5],phase)

    def checkpoint(self,phase='cal'):
        values=data(65,phase);builder=CausalSnapshots(np.arange(1,107,dtype=np.int64),'invented')
        for row in range(65):builder.observe(values[3][row],1,8,np.zeros(8,np.uint8),row)
        _,tail,trace=state.bridge_windows(*values[:5],0,values[5],phase)
        return state.export_boundary(builder,phase,tail,trace)

    def test_restore_crosschecks_identity_dtype_trace_and_int64_metadata(self):
        meta,arrays=self.checkpoint()
        self.assertLessEqual(state.boundary_storage_bound(meta,arrays),98304)
        for key,value in (('next_row',1.5),('next_row',2**63),('continuity',-1),('trace_paths',6)):
            bad=dict(meta);bad[key]=value
            with self.assertRaises(ValueError):state.restore_boundary(bad,arrays,np.arange(1,107),'invented','cal')
        for key,mutate in (
            ('tail_source_row',lambda a:a.__setitem__(0,0)),
            ('trace_field_code',lambda a:a.__setitem__((0,0),0)),
            ('trace_score',lambda a:a.__setitem__((0,0),np.inf)),
            ('causal_last_bus',lambda a:a.__setitem__((),999.)),
            ('tail_run',lambda a:a.__setitem__(0,-1))):
            changed={k:v.copy() for k,v in arrays.items()};mutate(changed[key])
            with self.assertRaises(ValueError):state.restore_boundary(meta,changed,np.arange(1,107),'invented','cal')
        changed={k:v.copy() for k,v in arrays.items()};changed['trace_score']=changed['trace_score'].astype(np.float64)
        with self.assertRaises(ValueError):state.restore_boundary(meta,changed,np.arange(1,107),'invented','cal')
        with self.assertRaises(ValueError):state.restore_boundary(meta,arrays,np.arange(1,107),'othercapture','cal')
        with self.assertRaises(ValueError):state.restore_boundary(meta,arrays,np.arange(1,107),'invented','test')

    def test_caller_state_not_mutated_on_bad_chunk_and_size_bound(self):
        values=data(2,'test');_,tail,trace=state.bridge_windows(*values[:5],0,values[5],'test')
        before=json.dumps(trace,sort_keys=True);bad=list(data(1,'test'));bad[0][0,1]=7
        with self.assertRaises(ValueError):state.bridge_windows(*bad[:5],2,bad[5],'test',tail,trace)
        self.assertEqual(json.dumps(trace,sort_keys=True),before)
        meta,arrays=self.checkpoint();arrays['huge']=np.zeros(100000,np.uint8)
        with self.assertRaisesRegex(ValueError,'98304'):state.boundary_storage_bound(meta,arrays)

    def test_impossible_initial_and_late_source_continuity_rejected_on_restore(self):
        for n in (2,100):
            phase='test';values=data(n,phase);builder=CausalSnapshots(np.array([1,2]),'invented')
            for row in range(n):builder.observe(values[3][row],1,8,np.zeros(8,np.uint8),row)
            _,tail,trace=state.bridge_windows(*values[:5],0,values[5],phase)
            meta,arrays=state.export_boundary(builder,phase,tail,trace)
            before={k:v.copy() for k,v in arrays.items()};bad={k:v.copy() for k,v in arrays.items()}
            if n==2:
                bad['tail_run'][:]=7;meta['continuity']=7
            else:
                # Preserve legitimate internal jump increments while making their
                # absolute count exceed every retained original source ordinal.
                bad['tail_run']+=100;meta['continuity']+=100
            with self.assertRaisesRegex(ValueError,'impossible'):
                state.restore_boundary(meta,bad,np.array([1,2]),'invented',phase)
            for key in arrays:self.assertTrue(np.array_equal(arrays[key],before[key]),key)


if __name__=='__main__':unittest.main()
