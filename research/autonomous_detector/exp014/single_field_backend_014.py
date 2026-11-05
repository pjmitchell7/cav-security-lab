"""014 immutable frozenr2 count adapter. No files/model-loading/fit/cut authority.
Caches SAMEconditional-PMF bitP1 fromintegercounts. AllIDs andDLC retained.
"""
from single_field_mixture_014 import score,MAX_BATCH
from types import MappingProxyType

UNKNOWN_ID=1
ZERO_ACTIVE_MARGINAL=2
ZERO_ACTIVE_PARENT=4


def need(ok,message):
    if not ok:raise ValueError(message)


class FrozenByteAdapter:
    def __init__(self,np,bank,check=lambda:None):
        self.np=np
        need(bank.mode=='byte' and bank.alpha==.5,'Exactr2bytealpha')
        def seal(a,dtype,shape):
            need(isinstance(a,np.ndarray) and a.dtype==np.dtype(dtype) and a.shape==shape,'Exactfrozencountarray')
            return np.frombuffer(a.tobytes(order='C'),dtype=np.dtype(dtype)).reshape(shape)
        need(isinstance(bank.vocab,np.ndarray) and bank.vocab.ndim==1 and bank.vocab.dtype.kind in 'iu'
             and 0<len(bank.vocab)<=106 and np.all(bank.vocab[1:]>bank.vocab[:-1])
             and np.all(bank.vocab>=0) and np.all(bank.vocab<=0x1fffffff),'Boundedknownvocabulary')
        self.vocab=np.frombuffer(bank.vocab.astype('<u4').tobytes(),dtype='<u4');c=len(self.vocab)+1
        need(len(bank.states)==c,'Globalplusallknownstates')
        self.dlc=seal(bank.dlc,'<i8',(c,9));self.id_counts=seal(bank.id_counts,'<i8',(c,))
        need(np.all(self.dlc>=0) and np.all(self.id_counts>=0)
             and sum(int(x) for x in self.dlc.flat)<2**52 and sum(int(x) for x in self.id_counts)<2**52,
             'Nonnegativefrozencensus/exactboundedintegerreductions')
        self.states=[];p1=np.empty((c,8,256,8),np.float64);rootp1=np.empty((c,8,8),np.float64)
        bits=np.arange(8,dtype=np.int64);values=np.arange(256,dtype=np.int64)
        for category,state in enumerate(bank.states):
            check();parent=seal(state['parent'],'<i2',(8,));marginal=seal(state['marginal'],'<i8',(8,256));totals=seal(state['totals'],'<i8',(8,256))
            need(np.all((marginal>=0)&(marginal<=2**32-1)) and np.all((totals>=0)&(totals<=2**32-1)) and len(state['edge'])==8,'Countshape/nonnegative')
            need(np.all(marginal.sum(axis=1)<=16384) and np.all(totals<=16384),'Originalr2selectedN<=16384 global/known bound')
            need(parent[0]==-1 and np.sum(parent==-1)==1 and np.all((parent>=-1)&(parent<8)),'Originalroot0/validparents')
            # Reject cycles once; no topology validation in everyforwardbatch.
            for j in range(8):
                visited=set();v=j
                while v!=-1:
                    need(v not in visited,'Acyclicr2tree');visited.add(v);v=int(parent[v])
            edges=[]
            for j in range(8):
                check();keys,counts=state['edge'][j]
                need(isinstance(keys,np.ndarray) and isinstance(counts,np.ndarray) and keys.ndim==counts.ndim==1
                     and keys.shape==counts.shape and keys.dtype==np.uint16 and counts.dtype==np.uint32
                     and np.all(keys[1:]>keys[:-1]) and np.all(counts>0),'Sortedsparseedge')
                keys=seal(keys,'<u2',keys.shape);counts=seal(counts,'<u4',counts.shape);edges.append((keys,counts))
                need(int(marginal[j].sum())<2**52 and np.all(totals[j]<2**52),'Exactintegercountaccumulationrange')
                roots=np.array([marginal[j][(values>>b&1)!=0].sum(dtype=np.int64) for b in bits],np.float64)
                rootp1[category,j]=(roots+64.)/(int(marginal[j].sum())+128.)
                if parent[j]<0:
                    need(not len(keys) and not totals[j].any(),'Rootnoedges');p1[category,j]=rootp1[category,j]
                else:
                    parentcodes=keys.astype(np.int64)//256;childcodes=keys.astype(np.int64)%256
                    actual=np.zeros(256,np.uint64);np.add.at(actual,parentcodes,counts.astype(np.uint64))
                    need(np.array_equal(actual,totals[j].astype(np.uint64)),'Everyparenttotal equals sparseedges')
                    ones=np.zeros((256,8),np.uint64)
                    for b in range(8):
                        take=(childcodes>>b&1)!=0;np.add.at(ones[:,b],parentcodes[take],counts[take].astype(np.uint64))
                    p1[category,j]=(ones.astype(np.float64)+64.)/(totals[j].astype(np.float64)[:,None]+128.)
            self.states.append(MappingProxyType(dict(parent=parent,marginal=marginal,totals=totals,edge=tuple(edges))))
        need(np.isfinite(p1).all() and np.all((p1>0)&(p1<1)) and np.all((rootp1>0)&(rootp1<1)),'Propercount-projection')
        self.p1=np.frombuffer(p1.tobytes(),dtype=np.float64).reshape(p1.shape)
        self.rootp1=np.frombuffer(rootp1.tobytes(),dtype=np.float64).reshape(rootp1.shape)
        self.states=tuple(self.states)
        self.unknown_penalty=float(-np.log(.5/(self.id_counts.sum()+.5*c)))
        need(np.isfinite(self.unknown_penalty) and self.unknown_penalty>=0,'Finiteoriginalunknownpenalty')
        self.cache_bytes=self.p1.nbytes+self.rootp1.nbytes
        check()

    def forward(self,frames,check=lambda:None):
        np=self.np;n=len(frames)
        need(isinstance(frames,np.ndarray) and frames.ndim==1 and 0<=n<=MAX_BATCH
             and frames.dtype.names is not None and all(k in frames.dtype.names for k in ('can_id','dlc','payload')),'Boundednativeframes')
        need(frames['can_id'].dtype==np.uint32 and frames['dlc'].dtype==np.uint8
             and frames['payload'].dtype==np.uint8 and frames['payload'].shape==(n,8)
             and np.all(frames['can_id']<=0x1fffffff) and np.all(frames['dlc']<=8),'CANID/DLC/payloadgrammar')
        pos=np.searchsorted(self.vocab,frames['can_id']);known=(pos<len(self.vocab))&(self.vocab[np.minimum(pos,len(self.vocab)-1)]==frames['can_id'])
        codes=np.where(known,pos+1,0);active=np.arange(8)[None,:]<frames['dlc'][:,None]
        logp=np.zeros((n,8),np.float64);logq=np.zeros_like(logp);logdlc=np.zeros(n,np.float64)
        causes=np.where(known,0,UNKNOWN_ID).astype(np.uint8);penalty=np.where(known,0.,self.unknown_penalty).astype(np.float64)
        # Optionalperbyte cause map boundedN8, no dense256PMF perframe.
        field_causes=np.zeros((n,8),np.uint8)
        for category in np.unique(codes):
            check();rows=np.flatnonzero(codes==category);state=self.states[int(category)]
            x=frames['payload'][rows];a=active[rows]
            for j,parent in enumerate(state['parent']):
                check();counts=state['marginal'][j];rootn=int(counts.sum());prob=(counts[x[:,j]]+.5)/(counts.sum()+128.)
                ps=np.broadcast_to(self.rootp1[int(category),j],(len(rows),8)).copy()
                fc=np.where(a[:,j]&(rootn==0),ZERO_ACTIVE_MARGINAL,0).astype(np.uint8)
                if parent>=0:
                    key=x[:,parent].astype(np.int64)*256+x[:,j];keys,ecounts=state['edge'][j];at=np.searchsorted(keys,key);observed=np.zeros(len(rows),np.float64)
                    if len(keys):
                        hit=(at<len(keys))&(keys[np.minimum(at,len(keys)-1)]==key);observed[hit]=ecounts[at[hit]]
                    parentn=state['totals'][j,x[:,parent]];conditional=(observed+.5)/(parentn+128.)
                    use=a[:,parent];prob=np.where(use,conditional,prob)
                    ps=np.where(use[:,None],self.p1[int(category),j,x[:,parent]],ps)
                    fc|=np.where(a[:,j]&use&(parentn==0),ZERO_ACTIVE_PARENT,0).astype(np.uint8)
                # Countformula precision: eight exactF64logterms, successiveLSB order.
                logp[rows,j]=np.log(prob);q=np.zeros(len(rows),np.float64)
                lp1=np.log(ps);lp0=np.log(1.-ps)
                for b in range(8):q+=np.where((x[:,j]>>b&1)!=0,lp1[:,b],lp0[:,b])
                logq[rows,j]=q;field_causes[rows,j]=fc
            dlc_counts=self.dlc[int(category)];logdlc[rows]=np.log((dlc_counts[frames['dlc'][rows]]+.5)/(dlc_counts.sum()+4.5))
        causes|=np.bitwise_or.reduce(field_causes,axis=1)
        result=score(np,logp,logq,logdlc,active,penalty)
        # Methodprecision: eachframe onceF32; futurewindowmax operatesF32.
        f32=result['scores'].astype(np.float32)
        need(np.isfinite(f32).all(),'FiniteF32framecasting; no clipping')
        result.update(frame_scores_f32=f32,frame_u=causes!=0,frame_u_causes=causes,field_u_causes=field_causes,
                      categories=codes,logp=logp,logq=logq,logdlc=logdlc,active=active,unknown_penalty=penalty)
        check();return result
