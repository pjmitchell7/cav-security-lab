"""Pure candidate-only003 nine-channel numerical kernel; no I/O or permission.

Exact projection of accepted calibration columns[0,5,6,7,12,13,14,19,20]
and B-support/peak paths[4,5,10,11,16,17]. Each seed calls its shared A once
and its SAME P1 in full/metadata modes. No P0, normalized S0, cutoff, dispatch,
model loader, calibration/test access or acceptance gate exists in this module.
The accepted dual adapter's incidental raw S0 is discarded without reading it.
"""
import os
for _name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_name]='2'

SEEDS=(42,43,44)
CAL_COLUMNS=(0,5,6,7,12,13,14,19,20)
CAL_B_PATHS=(4,5,10,11,16,17)

def need(condition,message):
    if not condition:raise ValueError(message)

def score_batch(packed,dataset,models,A_normalizers,guard=lambda:None):
    """Return score[N,9]f32, A warnings[N,3], B absent[N,6], six peaks/row.

    Absence remains an explicit flag beside the max-aggregate identity zero.
    Model/source/capture qualification belongs to a future separately gated I/O
    driver. This numerical function cannot authorize candidate/test execution.
    """
    import numpy as np
    import scoring_002 as scoring
    from inference_003 import infer_b_dual
    from evaluate_calibration_003 import query_peaks
    n=len(packed['id_code']);need(1<=n<=512,'Bounded original global-grid batch1..512')
    need(type(models) is dict and set(models)==set(SEEDS) and all(type(seed) is int and type(models[seed]) is dict and set(models[seed])=={'A','P1'} for seed in models),'Exactly three seeds with A/P1 only; no P0 or diagnostic models')
    need(type(A_normalizers) is dict and set(A_normalizers)==set(SEEDS),'Exactly three inherited A normalizer tables')
    resident=getattr(dataset,'driver_model_resident_bytes',None)
    need(type(resident) is int and resident>=0,'Explicit nonnegative integer model-resident byte accounting required')
    query_rows,_=scoring.query_indices(packed,dataset.layout,dataset.qualification)
    # Same conservative accepted calibration geometry/temporary-memory plan.
    working=len(query_rows)*64*64+512*len(dataset.vocab)*64*8+512*len(dataset.vocab)*32*4*16+256*1024**2+resident+8*1024**2
    need(working<=2*1024**3,'Shared dual scoring/layout/resident working plan exceeds2GiB')
    scores=np.zeros((n,9),np.float32);warning=np.zeros((n,3),bool);none=np.ones((n,6),bool);peaks=[[None]*6 for _ in range(n)];triage={};timings={}
    for si,seed in enumerate(SEEDS):
        guard();a=scoring.infer_a(models[seed]['A'],packed)
        ar=scoring.a_row_scores(a['raw'],a['available'],a['id_codes'],A_normalizers[seed],a['warnings']['core_unavailable'])
        scores[:,si*3]=ar['score'];warning[:,si]=ar['core_warning'];triage[f'{seed}_A_warning_rows']=int(ar['core_warning'].sum())
        for mi,mode in enumerate(('full','metadata')):
            guard();value=infer_b_dual(models[seed]['P1'],packed,dataset.layout,dataset.qualification,mode=='metadata',guard)
            result,no_evidence,values,missing=query_peaks(value,n,elementary=True)
            need(missing==0,'Elementary S1 must not depend on normalized S0 references')
            channel=si*3+1+mi;path=si*2+mi;scores[:,channel]=result;none[:,path]=no_evidence
            for row,peak in enumerate(values):peaks[row][path]=peak
            triage[f'{seed}_P1S1_{mode}_no_evidence_rows']=int(no_evidence.sum())
            # Retain shared-forward resource counters, never S0 score/diagnostics.
            timings[f'{seed}_P1_{mode}']={k:v for k,v in value['timings'].items() if k!='S0_seconds'}
            del value
    need(np.isfinite(scores).all() and np.all(scores>=0),'All9 persisted frame scores finite/nonnegative')
    return dict(score=scores,core_warning=warning,B_no_evidence=none,peaks=[tuple(p) for p in peaks],triage=triage,timings=timings)
