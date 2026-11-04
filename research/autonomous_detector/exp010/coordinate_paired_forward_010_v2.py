"""V4 paired log-domain batch scorer and source-aligned foldstream adapter.

No fit, I/O, labels, model acceptance or role authority. Every paired stage uses
this arithmetic: native means math.fsum, accepted vector log-CDF; bit logits
math.fsum then NumPy logaddexp/sum(F64). No scalar-libm bitexact claim.
"""
import math
from collections import defaultdict
from joint_field_residual_010_v3 import need
from coordinate_native_search_010_v5 import NativeCandidate,prepare_native
from vector_native_logmass_010 import gaussian_logmass
from coordinate_causal_index_010 import coordinate_values
from coordinate_fold_stream_010 import Block,FramePacket
from wire_coordinate_context_010 import active_fields,PARTITIONS


def evaluate_batch(np,route,values,parents,context,*,log_ndtr):
    y=np.asarray(values);x=np.asarray(parents);eligible=np.asarray(context)
    n=len(y);k=len(route.parents)
    need(y.ndim==1 and y.dtype.kind in 'iu' and n<=8192 and x.shape==(n,k) and x.dtype.kind in 'iu' and eligible.shape==(n,) and eligible.dtype==np.dtype(np.bool_),'Bounded exact native paired arrays')
    need(bool(np.all((y>=0)&(y<(1<<len(route.target.bits))))),'Native target alphabet')
    for dim,parent in enumerate(route.parents):
        lower=True if x.dtype.kind=='u' else bool(np.all(x[:,dim]>=-1))
        need(lower and bool(np.all(x[:,dim]<(1<<len(parent.bits)))),'Native parent alphabet or EXACT -1 missing')
    y=y.astype(np.int64,copy=False);x=x.astype(np.int64,copy=False)
    priors={int(value):-route.prior.log_mass(int(value)) for value in np.unique(y)}
    prior=np.asarray([priors[int(value)] for value in y],dtype=np.float64)
    native=prior.copy();bits=prior.copy();qualified=np.zeros(n,dtype=np.bool_)
    if route.family in ('gaussian','uniform') and not route.competence_valid:return dict(native_nll=native,bit_nll=bits,prior_nll=prior,qualified=qualified)
    candidate=NativeCandidate(route,(), '');pending=[];means=[];sigmas=[];logits=[]
    for at in range(n):
        point=tuple(None if int(v)<0 else int(v) for v in x[at])
        prepared=prepare_native(candidate,int(y[at]),point,context_complete=bool(eligible[at]))
        if not prepared.get('structural_supported',False):continue
        leaf=prepared['leaf']
        if route.family=='constant':native[at]=bits[at]=0.;qualified[at]=True;continue
        if route.family=='categorical':
            counts=dict(leaf.native_parameters);loss=math.log(sum(counts.values())+.5*(1<<len(route.target.bits)))-math.log(counts.get(int(y[at]),0)+.5)
            native[at]=bits[at]=loss;qualified[at]=True;continue
        if not leaf.bit_parameters:continue
        intercepts,weights=leaf.bit_parameters;point=prepared['normalized']
        try:
            z=tuple(math.fsum((a,*(b*v for b,v in zip(row,point)))) for a,row in zip(intercepts,weights))
            if not all(math.isfinite(v) for v in z):continue
            if route.family=='gaussian':
                a,w,sigma=leaf.native_parameters;mean=math.fsum((a,*(b*v for b,v in zip(w,point))))
                if not math.isfinite(mean):continue
            else:
                low,high=leaf.native_parameters
                if not low<=int(y[at])<=high:continue
                native[at]=math.log(high-low+1);mean=0.;sigma=1.
        except (ValueError,OverflowError):continue
        pending.append(at);means.append(mean);sigmas.append(sigma);logits.append(z)
    if pending:
        indices=np.asarray(pending,dtype=np.int64);z=np.asarray(logits,dtype=np.float64)
        physical=np.arange(len(route.target.bits),dtype=np.int64)
        observed=(y[indices,None]>>physical)&1
        bitloss=np.sum(np.logaddexp(0.,np.where(observed!=0,-z,z)),axis=1,dtype=np.float64)
        valid=np.isfinite(bitloss)&(bitloss>=0)
        if route.family=='gaussian':
            mass=gaussian_logmass(np,y[indices],np.asarray(means,dtype=np.float64),np.asarray(sigmas,dtype=np.float64),route.target.bounds,log_ndtr=log_ndtr)
            valid &= mass['valid'];computed=-mass['log_mass']
        else:computed=native[indices].copy()
        good=indices[valid];native[good]=computed[valid];bits[good]=bitloss[valid];qualified[good]=True
        bad=indices[~valid];native[bad]=bits[bad]=prior[bad]
    return dict(native_nll=native,bit_nll=bits,prior_nll=prior,qualified=qualified)


def score_countset(np,route,summary,*,log_ndtr,check=lambda:None):
    """Complete additive losses, exact sorted multiplicities. Not frame coverage."""
    from exact_observation_counts_010 import weighted_loss
    k=len(route.parents)
    need(summary.width==len(route.target.bits) and summary.parent_widths==tuple(len(p.bits) for p in route.parents),'Identical complete head/parent count alphabet')
    native=np.empty(len(summary.keys),dtype=np.float64);bits=native.copy();qualified=np.zeros(len(native),dtype=np.bool_)
    for start in range(0,len(native),8192):
        check();keys=summary.keys[start:start+8192];context=(keys[:,-2]&((1<<k)-1))==((1<<k)-1)
        result=evaluate_batch(np,route,keys[:,0],keys[:,1:1+k],context,log_ndtr=log_ndtr)
        native[start:start+len(keys)]=result['native_nll'];bits[start:start+len(keys)]=result['bit_nll'];qualified[start:start+len(keys)]=result['qualified']
    a=weighted_loss(summary,native);b=weighted_loss(summary,bits)
    return dict(native=a,bit=b,covered=int(np.sum(summary.multiplicities[qualified],dtype=np.int64)),opportunities=summary.rows,active_bits=summary.rows*summary.width,loss_gain=b['total_nll']-a['total_nll'],frame_coverage_available=False)


class IndexModelScorer:
    """Preselected complete fixed-class paired models on one readonly index.

    SourceBatch.data MUST be exactly this bound CausalIndex (object identity).
    Owner authenticates model/source hashes and keeps index alive for the scope.
    Current payload is observed outcome only, never added to a target's parents.
    """
    def __init__(self,np,index,models,partition,*,log_ndtr):
        need(partition in PARTITIONS and type(models) is tuple,'Frozen fixed class and complete route tuple')
        self.np=np;self.index=index;self.partition=partition;self.log_ndtr=log_ndtr;self.models=defaultdict(list)
        keys=set()
        for route in models:
            target=route.target;need(target.key not in keys and target.query in index.vocabulary,'Unique known model head');keys.add(target.key)
            self.models[target.query].append(route)
        expected={field.key for query in index.vocabulary for dlc in range(9) for field in active_fields(query,partition,dlc)}
        need(keys==expected,'ALL fixed head variants, including empty selected heads, are required')
        self.head_specs={route.target.key:route.target.mask for route in models}

    def __call__(self,batch):
        np=self.np;index=self.index
        need(batch.data is index and batch.capture==index.capture and type(batch.start) is int and type(batch.count) is int and 0<=batch.count<=512 and 0<=batch.start<=len(index.raw)-batch.count,'Exact bound source batch')
        first=batch.start;end=first+batch.count;packets=[[] for _ in range(batch.count)];covered=[0]*batch.count
        raw=index.raw
        for query in sorted(set(int(q) for q in raw['can_id'][first:end])):
            rows=np.flatnonzero(raw['can_id'][first:end]==query).astype(np.int64)+first
            for route in self.models.get(query,()):
                current=coordinate_values(np,index,query,rows,route.target,self.partition)
                values=current['values'];selected=np.flatnonzero(current['usable'])
                if not len(selected):continue
                targetrows=rows[selected];values=values[selected];parentvalues=[];context=np.ones(len(selected),dtype=np.bool_)
                for parent in route.parents:
                    source=coordinate_values(np,index,query,targetrows,parent,self.partition)
                    parentvalues.append(source['values']);context &= source['usable']
                parents=np.column_stack(parentvalues) if parentvalues else np.empty((len(selected),0),dtype=np.int64)
                result=evaluate_batch(np,route,values,parents,context,log_ndtr=self.log_ndtr)
                for at,row in enumerate(targetrows):
                    local=int(row)-first;mask=route.target.mask
                    need(not(covered[local]&mask),'No overlapping active fixed coordinates')
                    covered[local]|=mask
                    packets[local].append(Block(route.target.key,mask,float(result['native_nll'][at]),float(result['bit_nll'][at]),float(result['prior_nll'][at]),bool(result['qualified'][at])))
        result=[]
        for local,row in enumerate(range(first,end)):
            query=int(raw['can_id'][row]);dlc=int(raw['dlc'][row]);active=(1<<(dlc*8))-1;unknown=active^covered[local]
            need(not(covered[local]&~active),'No inactive padding blocks')
            # Known vocabulary must have a complete fixed-class route even when
            # untrained; those empty heads use their selected Jeffreys prior.
            need(query not in index.vocabulary or unknown==0,'Known active bits cannot silently use fabricated unknown prior')
            result.append(FramePacket(index.capture,row,float(index.times[row]),query,dlc,tuple(packets[local]),unknown,unknown.bit_count()*math.log(2.),dlc==0))
        return tuple(result)
