"""014 pure injected-NumPy log-domain arithmetic. No I/O/model/status/cut authority.
M selectedprospectively; A frozenr2 anchor; F SAME-PMF projected-bit ablation.
Inactive slots exactly loge0, NOT evidence that a frame is supported/healthy.
"""
import math

MAX_BATCH=4096


def need(ok,message):
    if not ok:raise ValueError(message)


def score(np,logp,logq,logdlc,active,unknown_penalty):
    """Inputs F64[N,8],F64[N],bool[N,8],F64[N]; returns F64[N,3] M,A,F.
    Caller separately supplies SAME frozen-PMF logp/logq and future reviewedstatus.
    No precision cast, cutoff, clipping, probability repair or health decision.
    """
    need(isinstance(logp,np.ndarray) and logp.dtype==np.float64 and logp.ndim==2 and logp.shape[1]==8,
         'ExplicitF64N8logp')
    n=len(logp);need(0<=n<=MAX_BATCH,'Boundedbatch')
    need(isinstance(logq,np.ndarray) and logq.dtype==np.float64 and logq.shape==(n,8)
         and isinstance(active,np.ndarray) and active.dtype==np.bool_ and active.shape==(n,8),'Matchedprojection/mask')
    need(all(isinstance(x,np.ndarray) and x.dtype==np.float64 and x.shape==(n,) for x in (logdlc,unknown_penalty)),
         'F64DLC/oldunknownpenalty')
    need(np.array_equal(active,np.arange(8)[None,:]<active.sum(axis=1)[:,None]),'OriginalclassicDLCprefix')
    need(np.all(np.isfinite(logp[active])) and np.all(np.isfinite(logq[active]))
         and np.all(logp[active]<=0) and np.all(logq[active]<=0)
         and np.all(np.isfinite(logdlc)) and np.all(logdlc<=0)
         and np.all(np.isfinite(unknown_penalty)) and np.all(unknown_penalty>=0),'Activefiniteproperlogprobabilities/penalty')
    # Neutralize inactive inputs BEFORE arithmetic: their caller values may beNaN.
    p=np.where(active,logp,0.);q=np.where(active,logq,0.)
    log2=math.log(2.);log256=math.log(256.);log9=math.log(9.)
    m=np.where(active,np.logaddexp(q-p,-log256-p)-log2,0.)
    f=np.where(active,np.logaddexp(0.,-log256-q)-log2,0.)
    d=np.logaddexp(0.,-log9-logdlc)-log2
    def mixture(fields):
        nine=np.concatenate((fields,d[:,None]),axis=1)
        if not n:return np.empty(0,np.float64)
        high=nine.max(axis=1)
        return high+np.log(np.exp(nine-high[:,None]).sum(axis=1))-log9+unknown_penalty
    native=np.zeros(n,np.float64)
    # Preserve originalr2 byte-order successiveF64 additions, not a different reduction.
    for j in range(8):native+=np.where(active[:,j],-p[:,j],0.)
    native/=np.maximum(active.sum(axis=1),1);native-=logdlc;native+=unknown_penalty
    out=np.column_stack((mixture(m),native,mixture(f)))
    need(out.dtype==np.float64 and out.shape==(n,3) and np.all(np.isfinite(out)),
         'Explicitnonfinitefailure; no clipping/healthyfallback')
    return dict(scores=out,arm_order=('M','A','F'),byte_loge_M=m,byte_loge_F=f,dlc_loge=d,
                qualification=None,scope='Arithmeticonly; status/cuts/precision/policy externalandunadmitted')


def projected_logq(np,pmf):
    """Invented/helper bounded SAME-PMF projection, not perframeproductionbackend.
    Nativecode bit0 is LSB; sum8logmarginals, no mean division.
    """
    need(isinstance(pmf,np.ndarray) and pmf.dtype==np.float64 and pmf.shape==(256,)
         and np.all(np.isfinite(pmf)) and np.all(pmf>0),'PositiveF64nativePMF')
    mass=math.fsum(float(x) for x in pmf)
    need(abs(mass-1.)<=128*np.finfo(np.float64).eps,'Normalizationcheckonly,norepair')
    codes=np.arange(256,dtype=np.int64);bits=np.arange(8,dtype=np.int64)
    p1=np.array([math.fsum(float(x) for x in pmf[(codes>>b&1)!=0]) for b in bits],np.float64)
    need(np.all((p1>0)&(p1<1)),'Finitebitmarginals')
    return np.log(np.where((codes[:,None]>>bits&1)!=0,p1[None,:],1.-p1[None,:])).sum(axis=1)
