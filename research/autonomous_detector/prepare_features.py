"""Prepare bounded causal fitting caches only, never calibration/test features."""
import os,sys,time,json,hashlib,ctypes,shutil,traceback
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='2'
from pathlib import Path
import numpy as np
from decoder import parse
from features import Layout,Capture
BASE=Path(__file__).resolve().parents[2];ROOT=BASE/'outputs/detector-engineering/autonomous';DEST=ROOT/'experiments/001-decoded-causal-context';DATA=Path('C:/Users/mitch/Documents/cav-security-lab/data/processed/road-capture-v1');LEDGER=ROOT/'EXPERIMENT_LEDGER.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,v):
    p=Path(p);temp=p.with_suffix(p.suffix+'.tmp');temp.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');os.replace(temp,p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(4194304),b''):h.update(chunk)
    return h.hexdigest()
def guard(start):
    class M(ctypes.Structure):_fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','available','totalpage','availpage','totalvirtual','availvirtual','ext')]
    m=M();m.length=ctypes.sizeof(m);assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m));assert m.available>=1.5*1024**3 and shutil.disk_usage(BASE).free>=8*1024**3 and time.monotonic()-start<1800,'Preparation resource guard'
def main():
    began=time.monotonic();guard(began);assert read(ROOT/'external_reference/PARITY.json')['passed'];ledger=read(LEDGER);assert ledger['owned_numerical_job'] is None,'Coordinator must reconcile active worker';DEST.mkdir(parents=True,exist_ok=False)
    worker=dict(pid=os.getpid(),kind='prepare-causal-fitting-features',status='running',directory=str(DEST),started_unix=time.time());ledger['owned_numerical_job']=worker;ledger['current_phase']='train-only normalization and feature preparation';write(LEDGER,ledger)
    try:
        local=Path(__file__).parent;pinned=[Path(__file__),local/'features.py',local/'decoder.py',local/'network.py',local/'train_runner.py',local/'test_features.py',local/'test_decoder.py',local/'test_network.py',ROOT/'GOAL_CONTRACT.json',ROOT/'EXPERIMENT_BRIEF_001.json',ROOT/'external_reference/anonymized.dbc',ROOT/'external_reference/PARITY.json',DATA/'metadata.json',DATA/'vocabulary.npy'];frozen={str(p.resolve()):sha(p) for p in pinned};write(DEST/'FROZEN.json',frozen);write(DEST/'PROTOCOL.json',read(ROOT/'EXPERIMENT_BRIEF_001.json'))
        metadata=read(DATA/'metadata.json');train=[r for r in metadata['segments'] if r['split']=='train'];source_hashes={str(DATA/r['file']):sha(DATA/r['file']) for r in train};write(DEST/'TRAIN_INPUTS.json',source_hashes)
        vocab=np.load(DATA/'vocabulary.npy');messages=parse((ROOT/'external_reference/anonymized.dbc').read_text());layouts={mode:Layout(messages,vocab,mode) for mode in ('raw','decoded')};stats={mode:{int(i):dict(count=np.zeros(layout.slots,np.int64),mean=np.zeros(layout.slots),M2=np.zeros(layout.slots)) for i in vocab} for mode,layout in layouts.items()};samples={};total=0
        for row in train:
            f=np.load(DATA/row['file'],mmap_mode='r');assert np.all(f['label']==0);indexes=[]
            for ident in vocab:
                idx=np.flatnonzero(f['can_id']==ident)
                if not len(idx):continue
                indexes.append(idx[np.linspace(0,len(idx)-1,min(256,len(idx)),dtype=int)])
                for lo in range(0,len(idx),32768):
                    chunk=f[idx[lo:lo+32768]]
                    for mode,layout in layouts.items():
                        values,active=layout.decode(chunk);n=active.sum(0);mean=np.divide((values*active).sum(0),n,out=np.zeros(layout.slots),where=n>0);m2=((values-mean)**2*active).sum(0);s=stats[mode][int(ident)];combined=s['count']+n;delta=mean-s['mean'];weight=np.divide(n,combined,out=np.zeros(layout.slots),where=combined>0);s['mean']+=delta*weight;s['M2']+=m2+np.divide(delta**2*s['count']*n,combined,out=np.zeros(layout.slots),where=combined>0);s['count']=combined
            selected=np.sort(np.concatenate(indexes));samples[row['capture']]=selected;total+=len(selected);write(DEST/'PROGRESS.json',dict(stage='training-only normalization',capture=row['capture'],fitting_observations=total,elapsed_seconds=time.monotonic()-began));guard(began)
        np.savez_compressed(DEST/'FIT_ROWS.npz',**samples);normalization={}
        for mode,layout in layouts.items():
            norm={}
            for ident,s in stats[mode].items():
                variance=np.divide(s['M2'],s['count'],out=np.zeros(layout.slots),where=s['count']>0);norm[ident]=dict(mean=s['mean'].tolist(),scale=np.maximum(np.sqrt(np.maximum(variance,0)),1).tolist(),count=s['count'].tolist())
            normalization[mode]=norm;write(DEST/(mode+'-normalization.json'),norm);write(DEST/(mode+'-layout.json'),dict(schema='anonymous-decoder-plus-residual-v1',mode=mode,vocab=vocab.tolist(),width=layout.width,slots=layout.slots,specs=layout.specs,precision='float64 decoding and normalization; float32 model inputs/targets; no guessed physical labels'))
        del stats
        configurations=[('raw_context','raw',True),('decoded_own','decoded',False),('decoded_context','decoded',True)]
        for name,mode,context in configurations:
            folder=DEST/name;folder.mkdir();layout=layouts[mode];width=4*layout.slots+4+(2*layout.width+2*len(vocab) if context else 0);projected=total*(width*4+layout.slots*5+8)
            assert projected<8*1024**3 and shutil.disk_usage(BASE).free-projected>=8*1024**3,'Insufficient feature-cache budget'
            x=np.lib.format.open_memmap(folder/'x.npy',mode='w+',dtype=np.float32,shape=(total,width));y=np.lib.format.open_memmap(folder/'y.npy',mode='w+',dtype=np.float32,shape=(total,layout.slots));active=np.lib.format.open_memmap(folder/'active.npy',mode='w+',dtype=bool,shape=y.shape);codes=np.lib.format.open_memmap(folder/'id_codes.npy',mode='w+',dtype=np.int64,shape=(total,));offset=0
            for row in train:
                f=np.load(DATA/row['file'],mmap_mode='r');cap=Capture(f,layout);idx=samples[row['capture']]
                for lo in range(0,len(idx),512):
                    rows=idx[lo:lo+512];a,b,c,d=cap.build(rows,normalization[mode],context);assert np.all(d>0) and c.any(1).all();end=offset+len(rows);x[offset:end]=a;y[offset:end]=b;active[offset:end]=c;codes[offset:end]=d;offset=end
                write(DEST/'PROGRESS.json',dict(stage='causal feature cache',configuration=name,capture=row['capture'],rows=offset,total=total,elapsed_seconds=time.monotonic()-began));guard(began)
            assert offset==total
            for a in (x,y,active,codes):a.flush()
            del x,y,active,codes
            manifest=dict(schema='causal-features-v1',configuration=name,x=str(folder/'x.npy'),y=str(folder/'y.npy'),active=str(folder/'active.npy'),id_codes=str(folder/'id_codes.npy'),vocab_size=len(vocab),slots=layout.slots,source_hashes={**frozen,**source_hashes,str(DEST/'FIT_ROWS.npz'):sha(DEST/'FIT_ROWS.npz')},normalization=str(DEST/(mode+'-normalization.json')),feature_layout=str(DEST/(mode+'-layout.json')),input_dim=width,rows=total,fit_only=True)
            write(folder/'manifest.json',manifest)
        assert all(sha(p)==h for p,h in frozen.items()) and all(sha(p)==h for p,h in source_hashes.items())
        write(DEST/'PREPARATION.json',dict(passed=True,training_captures=len(train),fitting_rows=total,elapsed_seconds=time.monotonic()-began,normalization='Full benigntraining Welford fieldstats; unitfloor1',configurations={n:read(DEST/n/'manifest.json')['input_dim'] for n,_,_ in configurations},source_hashes_unchanged=True))
        ledger=read(LEDGER);ledger['owned_numerical_job']=None;ledger['current_phase']='Train-only throughput pilot';ledger['next_action']='Run100step pilot on decoded_context, verifyresources then freezebatch256or512 and start9fixedconfig/seed training jobs serially';ledger['experiments'].append(dict(id='001',directory=str(DEST),state='features_ready',external_decoder_diagnostic_only=True));write(LEDGER,ledger)
        print('Feature preparation complete',total,'rows',time.monotonic()-began,'seconds',flush=True)
    except BaseException:
        failure=dict(status='failed',pid=os.getpid(),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-began);write(DEST/'FAILURE.json',failure);ledger=read(LEDGER);ledger['owned_numerical_job']=None;ledger['current_phase']='Preparation failure diagnosis; goal remains active';ledger['next_action']='Inspect FAILURE.json; preserve partialoutputs and explicitly version/reconcile resume';write(LEDGER,ledger);raise
if __name__=='__main__':main()
