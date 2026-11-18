"""007 protected raw absolute-bit linear primitives; stdlib-only default imports."""
import gc,hashlib,json,math,time,warnings
from pathlib import Path
np=None
FULL=7035;PAYLOAD=6720;META=315
MODEL=dict(C=1.,penalty='l2',solver='newton-cg',fit_intercept=True,tol=1e-6,max_iter=300,class_weight=None,random_state=42)
FIELDS=('can_id','source_row','timestamp','payload','dlc','history_payload','history_dlc','history_timestamp','history_ref')

def need(ok,message):
    if not ok:raise ValueError(message)

def features(packed,vocabulary,query):
    vocab=np.asarray(vocabulary);need(vocab.shape==(106,) and np.all(np.diff(vocab)>0) and int((vocab==query).sum())==1,'One known query in fixed106-ID vocabulary')
    keep=np.flatnonzero(vocab!=query)  # Physically remove every own-history value BEFORE validation.
    row=np.asarray(packed['source_row']);t=np.asarray(packed['timestamp']);n=len(row)
    ref=packed['history_ref'][:,keep];dlc=packed['history_dlc'][:,keep];stamp=packed['history_timestamp'][:,keep];payload=packed['history_payload'][:,keep]
    need(ref.shape==(n,105) and payload.shape==(n,105,8) and payload.dtype==np.uint8 and np.all((dlc>=0)&(dlc<=8))
        and np.isfinite(t).all(),'Exact generic external raw geometry')
    present=ref>=0;age=np.where(present,t[:,None]-stamp,0.)
    need(not np.any(present&((ref>=row[:,None])|(age<0)|~np.isfinite(age))),'Strict earlier source and finite nonnegative age')
    eligible=present&(age<=1.)&(dlc>0);mask=(np.arange(64)[None,None,:]<8*dlc[:,:,None])&eligible[:,:,None]
    bits=np.unpackbits(payload,axis=2,bitorder='little')&mask
    metadata=np.stack((eligible,np.where(eligible,dlc/8.,0.),np.where(eligible,np.log1p(age)/math.log(2.),0.)),axis=2)
    x=np.concatenate((bits.reshape(n,PAYLOAD),metadata.reshape(n,META)),axis=1).astype(np.float64,copy=False)
    need(x.shape==(n,FULL) and np.isfinite(x).all(),'Fixed F64 protected raw geometry')
    return x,eligible.any(1)

def labels(packed):
    dlc=np.asarray(packed['dlc']);payload=np.asarray(packed['payload'])
    need(payload.shape==(len(dlc),8) and payload.dtype==np.uint8 and np.all((dlc>=0)&(dlc<=8)),'Current classic-CAN target schema')
    return np.unpackbits(payload,axis=1,bitorder='little'),np.arange(64)[None,:]<8*dlc[:,None]

def marginal(ones,count):return (int(ones)+.5)/(int(count)+1.)
def logit(probability):return math.log(probability)-math.log1p(-probability)

def task_census(packs,vocabulary):
    counts=np.zeros((106,64,2),np.int64);capture_counts=[];query_rows=np.zeros(106,np.int64);total=0
    for packed in packs:
        y,active=labels(packed);ids=np.asarray(packed['can_id']);one=np.zeros_like(counts)
        need(all(int(v) in vocabulary for v in np.unique(ids)),'All fitting rows route to known IDs')
        for code,query in enumerate(vocabulary):
            selected=ids==query;query_rows[code]+=int(selected.sum())
            for bit in range(64):
                values=y[selected&active[:,bit],bit];ones=int(values.sum());one[code,bit]=[len(values)-ones,ones]
        counts+=one;capture_counts.append(one);total+=len(ids)
    tasks=[]
    for code,query in enumerate(vocabulary):
        for bit in range(64):
            zero,one=map(int,counts[code,bit]);n=zero+one
            tasks.append(dict(can_id=int(query),bit=bit,count=n,zeros=zero,ones=one,
                status='unavailable' if not n else 'constant' if not zero or not one else 'variable',
                fitting_prior=marginal(one,n) if n else None,
                per_capture=[list(map(int,c[code,bit])) for c in capture_counts]))
    return dict(selected_rows=total,query_rows=[int(x) for x in query_rows],tasks=tasks)

def pilot_choice(census,vocabulary):
    blocks=[]
    for code,query in enumerate(vocabulary):
        variable=[t for t in census['tasks'] if t['can_id']==query and t['status']=='variable']
        blocks.append((census['query_rows'][code]*len(variable),-int(query),variable))
    cost,negative_query,variable=max(blocks,key=lambda v:(v[0],v[1]));need(cost>0,'At least one variable task for mechanical pilot')
    # Most balanced means largest minority fraction, not a predictive outcome.
    from fractions import Fraction
    balanced=max(variable,key=lambda t:(Fraction(min(t['zeros'],t['ones']),t['count']),-t['bit']))
    rare=min(variable,key=lambda t:(min(t['zeros'],t['ones']),t['bit']))
    return dict(can_id=-negative_query,block_cost=cost,variable_bits=len(variable),
        bits=list(dict.fromkeys([balanced['bit'],rare['bit']])),selection='largest n_query*variable_bits; smallestID tie; max minority fraction and min minority count; smallestbit ties; deduplicate')

def read_array(directory,name,indices=None):
    a=np.load(Path(directory)/(name+'.npy'),mmap_mode='r',allow_pickle=False)
    try:return a.copy() if indices is None else a[indices].copy()
    finally:a._mmap.close()

def census_shards(spec,guard):
    def packs():
        for shard in spec['shards']:
            directory=Path(shard['directory']);packed={n:read_array(directory,n) for n in ('can_id','payload','dlc')}
            need(len(packed['can_id'])==shard['rows'],'Exact selected shard coverage');yield packed;guard()
    result=task_census(packs(),spec['vocabulary'])
    need(result['selected_rows']==174602 and len(result['tasks'])==6784,'Every original selected row and106x64 tasks retained')
    need(max(result['query_rows'])<=1792,'Bounded original one-query block; no all-row feature cache')
    return result

def load_query(spec,query,guard):
    pieces=[];identities=[]
    for capture,shard in enumerate(spec['shards']):
        directory=Path(shard['directory']);ids=read_array(directory,'can_id');indices=np.flatnonzero(ids==query);del ids
        packed={name:read_array(directory,name,indices) for name in FIELDS}
        need(np.all(packed['can_id']==query) and np.all(np.diff(packed['source_row'])>0),'Exact original selected query routing/order')
        pieces.append(packed);identities.extend(dict(capture_code=capture,source_row=int(row)) for row in packed['source_row']);guard()
    packed={name:np.concatenate([part[name] for part in pieces]) for name in FIELDS};del pieces
    need(len(packed['can_id'])<=1792,'One bounded query only')
    x,context=features(packed,spec['vocabulary'],query);y,active=labels(packed)
    return packed,x,y,active,context,identities

def fit_task(x,y,active,bit,metadata,guard):
    selected=np.flatnonzero(active[:,bit]);target=y[selected,bit];n=len(target);ones=int(target.sum())
    if not n:return dict(status='unavailable',count=0,ones=0,prior=None,coefficient=None,intercept=None)
    prior=marginal(ones,n)
    if ones in (0,n):return dict(status='constant',count=n,ones=ones,prior=prior,coefficient=None,intercept=logit(prior),verified=True)
    from sklearn.linear_model import LogisticRegression
    # A fully active target preserves every row in its original order.
    # Reuse the existing matrix instead of copying it by advanced indexing.
    full_population=len(selected)==len(x)
    values=x[:,6720:] if metadata and full_population else x if full_population else x[selected,6720:] if metadata else x[selected]
    data=np.ascontiguousarray(values,dtype=np.float64)
    estimator=LogisticRegression(**MODEL);guard();start=time.monotonic()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always');estimator.fit(data,target)
    other=[w for w in caught if not (issubclass(w.category,FutureWarning) and 'penalty' in str(w.message) and 'deprecated' in str(w.message))]
    iterations=int(estimator.n_iter_.max());coefficient=estimator.coef_[0].astype(np.float64);intercept=float(estimator.intercept_[0])
    need(all(estimator.get_params()[k]==v for k,v in MODEL.items()),'Frozen both-arm newton-cg statistical/numerical policy')
    need(not other and iterations<300 and np.isfinite(coefficient).all() and math.isfinite(intercept),
        'Variable task unverified; stop attempt at exact task, no retry/solver fallback/extraiterations')
    z=data@coefficient+intercept;residual=np.exp(-np.logaddexp(0.,-z))-target.astype(np.float64)
    gradient=data.T@residual/n+coefficient/n;bias_gradient=float(residual.mean())
    objective=float(np.logaddexp(0.,(1.-2.*target.astype(np.float64))*z).mean()+coefficient@coefficient/(2*n))
    max_gradient=max(float(np.max(np.abs(gradient))),abs(bias_gradient))
    need(math.isfinite(objective) and np.isfinite(gradient).all() and max_gradient<=1e-6,'Same C1/n mean-objective gradient certificate; no retry')
    result=dict(status='variable',count=n,ones=ones,prior=prior,coefficient=coefficient,intercept=intercept,
        verified=True,iterations=iterations,elapsed_seconds=time.monotonic()-start,
        objective=objective,gradient_max_abs=max_gradient,intercept_gradient=bias_gradient,gradient_certificate='C1/n normalized mean BernoulliNLL, intercept unpenalized, <=1e-6',
        warnings=[dict(category=w.category.__name__,message=str(w.message)) for w in caught])
    del estimator,data;gc.collect();guard();return result

def head_logits(x,context,head,metadata=False):
    need(head['status']!='unavailable','Missing task is unscorable, never healthy zero')
    z=np.full(len(x),head['intercept'],np.float64)
    if head['status']=='variable':z+=(x[:,6720:] if metadata else x)@head['coefficient']
    z[~context]=logit(head['prior']);need(np.isfinite(z).all(),'Finite fixed head logits');return z

def fit_query(x,y,active,guard,progress=lambda bit,arm:None):
    """Generic future whole-query primitive; no formal execution route in pilot CLI."""
    heads=[]
    for bit in range(64):
        pair=[]
        for arm,metadata in (('full',False),('metadata',True)):
            progress(bit,arm);pair.append(fit_task(x,y,active,bit,metadata,guard))
        heads.append(pair)
    return heads

def bit_nll(logits,y,active):
    z=np.asarray(logits);y=np.asarray(y);active=np.asarray(active)
    need(z.dtype==np.float64 and z.shape==y.shape==active.shape and active.dtype==np.bool_
        and np.all(np.isfinite(z[active])) and np.all((y[active]==0)|(y[active]==1)),'F64 proper active absolute-bit scoring')
    return np.where(active,np.logaddexp(0.,(1.-2.*y.astype(np.float64))*z),np.nan)

def frame_max(values,usable,current_mask,base_warning):
    usable=np.asarray(usable);need(values.shape==usable.shape==current_mask.shape and values.dtype==np.float64,'F64 complete task score geometry')
    need(np.isfinite(values[usable]).all(),'Finite supported bit losses')
    anybit=usable.any(1);winner=np.where(anybit,np.argmax(np.where(usable,values,-np.inf),axis=1),-1)
    score=np.where(anybit,np.max(np.where(usable,values,-np.inf),axis=1),0.)
    return dict(score=score.astype(np.float64),peak_bit=winner.astype(np.int16),no_evidence=~anybit,
        warning=np.asarray(base_warning,bool)|~anybit|(current_mask&~usable).any(1))

def gpu_features(packed,vocabulary,query,device='cuda:0'):
    """Transfer only compact other-ID raw context; unpack/mask on GPU in F64 geometry."""
    import torch
    need(len(vocabulary)==106 and vocabulary.count(query)==1,'Fixed known query for GPU parity')
    keep=[i for i,v in enumerate(vocabulary) if v!=query]
    put=lambda value:torch.as_tensor(np.array(value,copy=True),device=device)
    row=put(packed['source_row']);t=put(packed['timestamp'])
    ref=put(packed['history_ref'][:,keep]);dlc=put(packed['history_dlc'][:,keep]);stamp=put(packed['history_timestamp'][:,keep]);payload=put(packed['history_payload'][:,keep])
    present=ref>=0;age=torch.where(present,t[:,None]-stamp,0.)
    need(bool(torch.all((~present)|((ref<row[:,None])&(age>=0)&torch.isfinite(age))).item()),'GPU strict prior context')
    need(bool(torch.all(dlc<=8).item()),'GPU exact DLC mask')
    eligible=present&(age<=1.)&(dlc>0);bit=torch.arange(64,device=device)
    mask=(bit[None,None,:]<8*dlc[:,:,None])&eligible[:,:,None]
    values=((payload[:,:,bit//8]>>(bit%8))&1)&mask
    metadata=torch.stack((eligible.to(torch.float64),torch.where(eligible,dlc.to(torch.float64)/8.,0.),torch.where(eligible,torch.log1p(age)/math.log(2.),0.)),dim=2)
    return torch.cat((values.reshape(len(row),6720).to(torch.float64),metadata.reshape(len(row),315)),dim=1),eligible.any(1)

def save_query_checkpoint(directory,heads,binding):
    """Commit a whole query once; interrupted files retained, never reused as complete."""
    directory=Path(directory);directory.mkdir()
    full=np.zeros((64,7035),np.float64);meta=np.zeros((64,315),np.float64);bias=np.zeros((64,2),np.float64)
    prior=np.full(64,np.nan);counts=np.zeros((64,2),np.int64);status=[]
    for bit,pair in enumerate(heads):
        status.append([h['status'] for h in pair]);counts[bit]=[pair[0]['count']-pair[0]['ones'],pair[0]['ones']]
        need(all(h['count']==pair[0]['count'] and h['ones']==pair[0]['ones'] for h in pair),'Exact matched head training rows/labels')
        if pair[0]['status']!='unavailable':prior[bit]=pair[0]['prior']
        for arm,h in enumerate(pair):
            if h['status']!='unavailable':bias[bit,arm]=h['intercept']
            if h['status']=='variable':(full if arm==0 else meta)[bit]=h['coefficient']
    np.savez(directory/'HEADS.npz',full=full,metadata=meta,intercept=bias,prior=prior,counts=counts)
    h=lambda q:hashlib.sha256(q.read_bytes()).hexdigest()
    receipt=dict(schema='can007-query-checkpoint-v1',complete=True,binding=binding,status=status,files={'HEADS.npz':h(directory/'HEADS.npz')})
    with (directory/'COMPLETE.json').open('x',encoding='utf-8') as stream:json.dump(receipt,stream,allow_nan=False)
    return receipt

def load_query_checkpoint(directory,binding):
    directory=Path(directory);receipt=json.loads((directory/'COMPLETE.json').read_text())
    need(receipt['schema']=='can007-query-checkpoint-v1' and receipt['complete'] is True and receipt['binding']==binding,'Exact same complete query/plan/source resume only')
    need(hashlib.sha256((directory/'HEADS.npz').read_bytes()).hexdigest()==receipt['files']['HEADS.npz'],'Complete immutable query checkpoint bytes')
    with np.load(directory/'HEADS.npz',allow_pickle=False) as arrays:result={k:arrays[k].copy() for k in arrays.files}
    expected=dict(full=((64,7035),'f8'),metadata=((64,315),'f8'),intercept=((64,2),'f8'),prior=((64,),'f8'),counts=((64,2),'i8'))
    need(set(result)==set(expected),'Exact checkpoint fields')
    for key,(shape,dtype) in expected.items():need(result[key].shape==shape and result[key].dtype==np.dtype(dtype),'Exact checkpoint coefficient/count geometry '+key)
    return result,receipt
