"""Invented frames/fake score kernel only; no actual model/data execution."""
import ast
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import qualify_calibration_parity_003 as q

class ParityFixtures(unittest.TestCase):
    def frames(self,n=2048):
        import numpy as np
        f=np.zeros(n,dtype=[('timestamp','<f8'),('can_id','<u4'),('dlc','u1'),('payload','u1',(8,)),('label','?')])
        f['timestamp']=np.arange(n)*.001;f['can_id']=1+np.arange(n)%2;f['dlc']=8
        f['payload'][:,0]=np.arange(n)%256
        if n>1537:f['timestamp'][1536]=f['timestamp'][1535];f['timestamp'][1537:]+=3
        return f
    def kernel(self,packed):
        import numpy as np
        n=len(packed['id_code']);r=packed['source_row'];score=np.zeros((n,21),np.float32);warning=np.zeros((n,3),bool);none=np.zeros((n,18),bool);peaks=[]
        warning[:,0]=r%257==0
        bcols=[i for i in range(21) if i%7]
        for row,ordinal in enumerate(r):
            p=[]
            for path,col in enumerate(bcols):
                absent=ordinal%71==0;none[row,path]=absent;value=np.float32((ordinal%3)*.25)
                score[row,col]=0 if absent else value;p.append(None if absent else (float(value),path+1,-1 if col%7 in (3,4) else path%8))
            score[row,0]=np.float32(ordinal%11);peaks.append(tuple(p))
        return dict(score=score,core_warning=warning,B_no_evidence=none,peaks=peaks)
    def test_real_typed_split_resume_and_independent_oracle(self):
        import numpy as np
        f=self.frames();v=np.array([1,2],np.int64)
        whole,w,state=q.run_segment(f,v,'invented',0,len(f),self.kernel)
        head,a,boundary=q.run_segment(f,v,'invented',0,1536,self.kernel)
        # Actual uncompressed save/load exercises the future fresh-process state codec.
        with tempfile.TemporaryDirectory() as temporary:
            p=Path(temporary)/'boundary.npz';np.savez(p,**boundary[1]);restored=(copy.deepcopy(boundary[0]),q.load_pack(p))
            tail,b,final=q.run_segment(f,v,'invented',1536,len(f),self.kernel,restored)
        q.exact_arrays(whole,{k:np.concatenate((head[k],tail[k])) for k in whole},'frames')
        q.exact_arrays(w,{k:np.concatenate((a[k],b[k])) for k in w},'windows')
        q.exact_arrays(w,q.independent_windows(whole),'oracle')
        self.assertEqual(state[0],final[0]);q.exact_arrays(state[1],final[1],'state')
        self.assertTrue((~w['valid']).any());self.assertTrue(np.all(whole['source_row']==np.arange(len(f))))
    def test_missing_corrupt_or_foreign_state_fails(self):
        import numpy as np
        f=self.frames();v=np.array([1,2],np.int64);_,_,boundary=q.run_segment(f,v,'invented',0,1536,self.kernel)
        with self.assertRaises(ValueError):q.run_segment(f,v,'invented',1536,len(f),self.kernel)
        bad=(dict(boundary[0],next_row=1535),boundary[1])
        with self.assertRaises(ValueError):q.run_segment(f,v,'invented',1536,len(f),self.kernel,bad)
        arrays={k:x.copy() for k,x in boundary[1].items()};arrays['trace_field_code']=arrays['trace_field_code'].astype(np.int64)
        with self.assertRaises(ValueError):q.run_segment(f,v,'invented',1536,len(f),self.kernel,(boundary[0],arrays))
        with self.assertRaises(ValueError):q.run_segment(f,v,'foreign',1536,len(f),self.kernel,boundary)
    def test_exact_precision_support_and_tie_oracle(self):
        import numpy as np
        f=self.frames(128);x,w,_=q.run_segment(f,np.array([1,2]),'tiny',0,128,self.kernel)
        bad={k:a.copy() for k,a in x.items()};bad['score'][0,0]=np.nextafter(bad['score'][0,0],np.float32(1))
        with self.assertRaises(ValueError):q.exact_arrays(x,bad,'precision')
        with self.assertRaises(ValueError):q.exact_arrays({'zero':np.array([0.],np.float32)},{'zero':np.array([-0.],np.float32)},'signedzero')
        bad={k:a.copy() for k,a in x.items()};bad['B_no_evidence'][0,0]=False
        with self.assertRaises(ValueError):q.exact_arrays(x,bad,'support')
        oracle=q.independent_windows(x);self.assertEqual(oracle['trace_source_row'][0,0],2)
        q.exact_arrays(w,oracle,'ties')
    def test_phase_permission_and_fresh_process_hashes(self):
        with patch.object(q,'read',return_value=dict(passed=False)):
            with self.assertRaises(ValueError):q.verify_release(Path('invented.json'),'whole')
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);p=root/'whole';p.mkdir();(p/'evidence.json').write_text('{}')
            receipt=dict(complete=True,stage='whole',pid=999999,binding='frozen',files={'evidence.json':q.sha(p/'evidence.json')})
            import json
            (p/'COMPLETE.json').write_text(json.dumps(receipt))
            self.assertTrue(q.prior(root,'whole','frozen',lambda pid:False)['complete'])
            with self.assertRaises(ValueError):q.prior(root,'whole','other',lambda pid:False)
            with self.assertRaises(ValueError):q.prior(root,'whole','frozen',lambda pid:True)
            (p/'evidence.json').write_text('{"tampered":true}')
            with self.assertRaises(ValueError):q.prior(root,'whole','frozen',lambda pid:False)
    def test_seven_source_membership_and_original_metadata_freeze(self):
        import json
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);data=root/'data';prep=root/'preparation';data.mkdir();prep.mkdir()
            rows=[dict(capture=f'fit{i}',file=f'fit{i}.train.npy',rows=4096,split='train',role='benign') for i in range(7)]
            meta=data/'metadata.json';meta.write_text(json.dumps(dict(segments=rows)));original={str(meta):q.sha(meta)}
            for row in rows:
                path=data/row['file'];path.write_bytes(b'invented hash-only source, not a real array');original[str(path)]=q.sha(path)
            cache=prep/'PREPARATION.json';cache.write_text(json.dumps(dict(source_hashes=original,shards=[dict(capture=r['capture']) for r in rows])))
            freeze=prep/'FROZEN.json';freeze.write_text(json.dumps(dict(hashes=original,capture_order=[r['capture'] for r in rows])))
            release=dict(input_hashes={**original,str(cache):q.sha(cache),str(freeze):q.sha(freeze)});driver=SimpleNamespace(CACHE=cache,METADATA=meta)
            with patch.object(q,'CACHE_SHA',q.sha(cache)):
                self.assertEqual(len(q.fitting_sources(release,driver,lambda:None)),7)
                missing=copy.deepcopy(release);missing['input_hashes'].pop(str(data/rows[-1]['file']))
                with self.assertRaises(ValueError):q.fitting_sources(missing,driver,lambda:None)
                rows[0]['split']='test';meta.write_text(json.dumps(dict(segments=rows)))
                with self.assertRaises(ValueError):q.fitting_sources(release,driver,lambda:None)
    def test_guard_deadline_and_attempt_budget(self):
        calls=[];clock=[0.]
        with tempfile.TemporaryDirectory() as temporary,patch.object(q.time,'monotonic',side_effect=lambda:clock[0]):
            g=q.Guard(Path(temporary),lambda p:calls.append('resource'),lambda p,**kw:calls.append(kw))
            g.check(32);self.assertEqual(calls[1]['planned_extra_bytes'],32)
            with self.assertRaises(ValueError):g.check(q.LIMIT+1)
            clock[0]=7201
            with self.assertRaises(ValueError):g.check()
    def test_import_no_numpy_torch_or_child_launch(self):
        tree=ast.parse(Path(q.__file__).read_text())
        for n in tree.body:
            if isinstance(n,ast.Import):self.assertFalse(any(i.name in ('numpy','torch','subprocess') for i in n.names))
            if isinstance(n,ast.ImportFrom):self.assertNotIn(n.module,('numpy','torch','subprocess'))

if __name__=='__main__':unittest.main()
