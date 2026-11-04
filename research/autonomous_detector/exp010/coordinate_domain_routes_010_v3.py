"""EXP010 paired route/domain compiler; supplied fitting-role data only.

No I/O, discovery, optimizer selection, runtime or job authority. NumPy is injected
only into compile_route; fit_valid alone never certifies operational evidence.
"""
from dataclasses import dataclass
from collections import Counter
import math
import hashlib,json
from joint_field_residual_010_v3 import FieldSpec,integer_log_mass,bit_log_mass,MechanicsError,need
import fit_coordinate_density_010_v2 as fitting

@dataclass(frozen=True)
class OutputDomain:
    capture:str
    rows:int
    low:object
    high:object
    field_key:tuple
    physical_bits:tuple
    raw_source_sha256:str

@dataclass(frozen=True)
class Competence:
    heldout:str
    model_captures:tuple
    opportunities:int
    covered:int
    mean_native_nll_per_bit:float
    fitting_mean_native_nll_per_bit:float

@dataclass(frozen=True)
class Prior:
    width:int
    rows:int
    ones:tuple
    def log_mass(self,value):
        need(type(value) is int and 0<=value<1<<self.width,'Native unsigned diagnostic observation')
        return math.fsum(math.log((n+.5)/(self.rows+1.)) if value&(1<<bit) else math.log((self.rows-n+.5)/(self.rows+1.)) for bit,n in enumerate(self.ones))

@dataclass(frozen=True)
class Leaf:
    index:int
    valid:bool
    rejection:str
    capture_rows:tuple
    hulls:tuple
    state_capture_counts:tuple
    native_parameters:tuple
    bit_parameters:tuple
    fit_summary:tuple

@dataclass(frozen=True)
class Route:
    target:FieldSpec
    parents:tuple
    fit_captures:tuple
    family:str
    tree:object
    normalizers:tuple
    output_domains:tuple
    leaves:tuple
    prior:Prior
    competence_valid:bool
    source_identity_sha256:str
    selected_rows:int
    aliases:tuple


def convex_hull(points):
    """Exact integer monotone chain; no vertex truncation/float epsilon."""
    points=sorted(set(points));need(points and all(type(p) is tuple and len(p)==2 and all(type(v) is int for v in p) for p in points),'Nonempty exact integer2D points')
    if len(points)<=1:return tuple(points)
    def cross(a,b,c):return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    lower=[]
    for p in points:
        while len(lower)>=2 and cross(lower[-2],lower[-1],p)<=0:lower.pop()
        lower.append(p)
    upper=[]
    for p in reversed(points):
        while len(upper)>=2 and cross(upper[-2],upper[-1],p)<=0:upper.pop()
        upper.append(p)
    return tuple(lower[:-1]+upper[:-1])


def in_hull(point,hull):
    need(type(point) is tuple and len(point) in (1,2),'One/two-dimensional raw native point')
    if not hull:return False
    if len(point)==1:return hull[0][0]<=point[0]<=hull[-1][0]
    if len(hull)==1:return point==hull[0]
    if len(hull)==2:
        a,b=hull
        return (b[0]-a[0])*(point[1]-a[1])==(b[1]-a[1])*(point[0]-a[0]) and all(min(a[i],b[i])<=point[i]<=max(a[i],b[i]) for i in range(2))
    return all((hull[(i+1)%len(hull)][0]-a[0])*(point[1]-a[1])-(hull[(i+1)%len(hull)][1]-a[1])*(point[0]-a[0])>=0 for i,a in enumerate(hull))


def _tree_leaves(tree,parents,depth=0):
    if type(tree) is int:need(0<=tree<4,'Leaf index0..3');return (tree,)
    need(type(tree) is tuple and len(tree)==5 and depth<2,'Depth<=2 immutable binary partition')
    dimension,op,threshold,left,right=tree
    need(type(dimension) is int and 0<=dimension<parents and op in ('le','eq'),'Frozen parent split')
    need(type(threshold) in (int,float) and math.isfinite(threshold) and (op!='eq' or type(threshold) is int),'Finite threshold/category equality')
    return _tree_leaves(left,parents,depth+1)+_tree_leaves(right,parents,depth+1)


def _leaf(tree,point):
    while type(tree) is not int:
        dimension,op,threshold,left,right=tree
        yes=point[dimension]<=threshold if op=='le' else point[dimension]==threshold
        tree=left if yes else right
    return tree


def competence_pass(records,fit_captures):
    if not records:return False
    need(len(records)==len(fit_captures) and {r.heldout for r in records}==set(fit_captures),'Every fitting-role transport capture, never selected successful subset')
    qualified=0
    for r in records:
        need(isinstance(r,Competence) and r.model_captures==tuple(c for c in fit_captures if c!=r.heldout),'Heldout excluded from model/domain/prior roles')
        need(type(r.opportunities) is int and type(r.covered) is int and 0<=r.covered<=r.opportunities,'Exact transport populations')
        need(all(type(v) in (int,float) and math.isfinite(v) and v>=0 for v in (r.mean_native_nll_per_bit,r.fitting_mean_native_nll_per_bit)),'Finite transport proper losses')
        if r.opportunities<64:continue
        if 20*r.covered<19*r.opportunities or r.mean_native_nll_per_bit>r.fitting_mean_native_nll_per_bit+math.log(4.):return False
        qualified+=1
    return qualified>=2


def compile_route(np,view,parent_indices,fit_captures,family,output_domains,*,tree=0,aliases=(),competence=()):
    """Compile one prescribed route, NEVER search/select on caller outcomes.

    view is QueryRows.for_target output. Weights/priors/hulls use ONLY its exact
    selected fitting rows; output_domains are separately authenticated FULL RAW
    fitting-role summaries, never selected-row ranges silently relabeled raw.
    """
    target=view['target'];need(isinstance(target,FieldSpec) and target.kind!='uncertain' and not target.signed and len(target.bits) in (8,16),'Fixed unsigned byte/word coordinate')
    need(type(fit_captures) is tuple and 2<=len(fit_captures)<=7 and len(set(fit_captures))==len(fit_captures) and all(type(c) is str and c for c in fit_captures),'Explicit fitting roles')
    need(type(parent_indices) is tuple and len(parent_indices)<=2 and parent_indices==tuple(sorted(set(parent_indices))) and all(type(i) is int and 0<=i<len(view['candidates']) for i in parent_indices),'At most2 prescribed deterministic parent indices')
    parents=tuple(view['candidates'][i] for i in parent_indices);blocked={}
    for field in (target,)+tuple(aliases):blocked[field.query]=blocked.get(field.query,0)|field.mask
    for p in parents:need(p.kind!='uncertain' and not p.signed and len(p.bits) in (8,16) and not(p.mask&blocked.get(p.query,0)),'Mask target/aliases before any parent fitting')
    if len(parents)==2 and parents[0].query==parents[1].query:need(not(parents[0].mask&parents[1].mask),'Disjoint parent coordinates')
    ids=tuple(view['identities']);ys=tuple(view['target_codes']);codes=tuple(view['parent_codes']);need(len(ids)==len(ys)==len(codes),'Exact selected data lengths')
    rank={c:i for i,c in enumerate(fit_captures)};last=None;caprows=Counter();records=[]
    for identity,y,allparents in zip(ids,ys,codes):
        capture,row=identity;need(capture in rank and type(row) is int and row>=0,'Only explicit fitting source identities');order=(rank[capture],row)
        need(last is None or order>last,'Unique original fitting capture/source order');last=order;caprows[capture]+=1;need(caprows[capture]<=256,'Immutable perquery/capture selected bound')
        need(type(y) is int and 0<=y<1<<len(target.bits) and len(allparents)==len(view['candidates']),'Exact native target/parent columns')
        point=tuple(allparents[i] for i in parent_indices)
        need(all(v is None or type(v) is int and p.bounds[0]<=v<=p.bounds[1] for v,p in zip(point,parents)),'Native parents or explicitmissingNone')
        records.append((capture,row,y,point))
    prior=Prior(len(target.bits),len(ys),tuple(sum((y>>b)&1 for y in ys) for b in range(len(target.bits))))
    domains=tuple(output_domains);need(len(domains)==len(fit_captures) and {d.capture for d in domains}==set(fit_captures),'Every and only fullraw fitting-role domain')
    for d in domains:
        need(d.field_key==target.key and d.physical_bits==target.bits and type(d.raw_source_sha256) is str and len(d.raw_source_sha256)==64 and all(c in '0123456789abcdef' for c in d.raw_source_sha256),'Raw outputdomain coordinate and source hash identity')
        need(isinstance(d,OutputDomain) and type(d.rows) is int and d.rows>=caprows[d.capture],'Fullraw row count contains selected target opportunities')
        need((d.rows==0 and d.low is None and d.high is None) or (d.rows>0 and type(d.low) is int and type(d.high) is int and 0<=d.low<=d.high<1<<len(target.bits)),'Exact native raw interval or explicit absent domain')
        need(all(d.low<=y<=d.high for c,_,y,_ in records if c==d.capture),'Selected codes lie in corresponding wholefit raw interval')
    need(family in ('gaussian','uniform','categorical','constant'),'Finite frozen family')
    need(not parents or family!='uniform','Uniform is NULL-only')
    need(family!='constant' or not parents and type(tree) is int,'Wholeconstant route has no explanatory parents/tree')
    leafids=_tree_leaves(tree,len(parents));need(len(leafids)<=4 and len(set(leafids))==len(leafids),'Complete distinct <=4 leaves')
    complete=[r for r in records if all(v is not None for v in r[3])]
    normalizers=[]
    for i in range(len(parents)):
        values=np.asarray([r[3][i] for r in complete],dtype=np.float64)
        if len(values):q=np.quantile(values,[.25,.5,.75],method='linear');normalizers.append((float(q[1]),float(q[2]-q[0])))
        else:normalizers.append((0.,0.))
    normalizers=tuple(normalizers)
    def normalized(point):return tuple((v-median)/scale for v,(median,scale) in zip(point,normalizers))
    leaves=[]
    global_category_ok=len(set(ys))<=16
    whole_constant=bool(ys) and len(set(ys))==1 and all(d.rows==0 or d.low==d.high==ys[0] for d in domains)
    for index in sorted(leafids):
        rows=[r for r in complete if _leaf(tree,r[3])==index];counts=Counter(r[0] for r in rows);bycap={c:[r for r in rows if r[0]==c] for c in fit_captures}
        reason='';good=sum(counts[c]>=32 for c in fit_captures)>=2
        if not good:reason='LEAF_FEWER_THAN32_EACH_TWO_CAPTURES'
        if parents and (any(scale<=0 or not math.isfinite(scale) for _,scale in normalizers) or any(sum(len({r[3][i] for r in bycap[c]})>1 for c in fit_captures)<2 for i in range(len(parents)))):good=False;reason='UNIDENTIFIABLE_PARENT_VARIATION_OR_IQR'
        if family=='categorical' and not global_category_ok:good=False;reason='GLOBAL_CATEGORICAL_CARDINALITY_OVER16'
        if family=='constant' and not whole_constant:good=False;reason='NOT_WHOLE_RAW_FITTING_CONSTANT'
        hulls=[]
        for c in fit_captures:
            points=tuple(r[3] for r in bycap[c])
            if not parents or counts[c]<32:hull=()
            elif len(parents)==1:hull=((min(p[0] for p in points),),(max(p[0] for p in points),))
            else:hull=convex_hull(points)
            hulls.append((c,hull))
        state_counts=tuple((c,tuple(sorted(Counter(r[2] for r in bycap[c]).items()))) for c in fit_captures)
        native_parameters=();bit_parameters=();summary=()
        if good:
            x=np.asarray([normalized(r[3]) for r in rows],dtype=np.float64).reshape((len(rows),len(parents)));y=np.asarray([r[2] for r in rows],dtype=np.int64);width=len(target.bits)
            native=(fitting.fit_affine(np,x,y,width) if family=='gaussian' else fitting.fit_uniform(np,y,width) if family=='uniform' else fitting.fit_categorical(np,y,width) if family=='categorical' else fitting.fit_constant(np,y,width))
            control=(fitting.fit_bits(np,x,y,width) if parents else fitting.fit_marginal_bits(np,y,width)) if family in ('gaussian','uniform') else native
            good=native['status']==control['status']=='fit_valid'
            if not good:reason='PAIRED_FIT_OR_NUMERICAL_REJECTION'
            else:
                params=native['parameters']
                native_parameters=((params['intercept'],params['coefficients'],params['sigma']) if family=='gaussian' else (params['low'],params['high']) if family=='uniform' else tuple(sorted(params['counts'].items())) if family=='categorical' else (params['observed'],))
                bit_parameters=(control['parameters']['intercepts'],control['parameters']['coefficients']) if family in ('gaussian','uniform') else ()
                summary=(('native_objective',native['objective']['value']),('bit_objective',control['objective']['value']),('native_status',native['status']),('bit_status',control['status']))
        leaves.append(Leaf(index,good,reason,tuple((c,counts[c]) for c in fit_captures),tuple(hulls),state_counts,native_parameters,bit_parameters,summary))
    return Route(target,parents,fit_captures,family,tree,normalizers,domains,tuple(leaves),prior,competence_pass(competence,fit_captures),hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest(),len(ids),tuple(aliases))


def _fallback(route,value,reason):
    logp=route.prior.log_mass(value)
    return dict(evidence=False,warning=True,prior_used=True,reasons=(reason,),native_logp=logp,bit_logp=logp,native_nll=-logp,bit_nll=-logp,native_minus_bit_nll=0.,bit_minus_native_nll=0.,active_bits=len(route.target.bits),operational=False)


def transport_probe(route,value,parent_values=(),*,context_complete=True):
    """Structural heldout-fit transport measurement ONLY, never operational pass.

    Its caller owns heldout exclusions. This function does not require its own
    recursively learned competence certificate; evaluate() DOES require that
    certificate for numeric operational evidence.
    """
    need(type(value) is int and 0<=value<1<<len(route.target.bits),'Native observed block')
    need(type(parent_values) is tuple and len(parent_values)==len(route.parents) and type(context_complete) is bool,'Prescribed parent set/contextflag')
    if not context_complete or any(v is None for v in parent_values):return _fallback(route,value,'MISSING_OR_STALE_CONTEXT')
    need(all(type(v) is int and p.bounds[0]<=v<=p.bounds[1] for v,p in zip(parent_values,route.parents)),'Exact native parent point')
    leaf=next(x for x in route.leaves if x.index==_leaf(route.tree,parent_values))
    if not leaf.valid:return _fallback(route,value,leaf.rejection)
    context_captures=tuple(c for c,hull in leaf.hulls if route.parents and in_hull(parent_values,hull))
    if route.parents and len(context_captures)<2:return _fallback(route,value,'OUTSIDE_TWO_CAPTURE_JOINT_HULLS')
    if route.family in ('gaussian','uniform'):
        output_captures=tuple(d.capture for d in route.output_domains if d.rows>=32 and d.low<=value<=d.high)
        if len(output_captures)<2:return _fallback(route,value,'OUTSIDE_TWO_RAW_CAPTURE_OUTPUT_INTERVALS')
    elif route.family=='categorical':
        percap=[dict(counts).get(value,0) for _,counts in leaf.state_capture_counts]
        if sum(n>=32 for n in percap)<2:return _fallback(route,value,'CATEGORY_FEWER_THAN32_EACH_TWO_CAPTURES')
        output_captures=tuple(c for (c,counts) in leaf.state_capture_counts if dict(counts).get(value,0)>=32)
    else:
        if value!=leaf.native_parameters[0]:return _fallback(route,value,'OUTSIDE_OBSERVED_CONSTANT_DOMAIN')
        output_captures=tuple(c for c,n in leaf.capture_rows if n>=32)
    try:
        normalized=tuple((v-median)/scale for v,(median,scale) in zip(parent_values,route.normalizers))
        if route.family=='gaussian':
            intercept,coefficients,sigma=leaf.native_parameters;mean=math.fsum((intercept,*(a*x for a,x in zip(coefficients,normalized))))
            native=integer_log_mass(value,mean,sigma,route.target.bounds)
        elif route.family=='uniform':
            low,high=leaf.native_parameters
            if not low<=value<=high:return _fallback(route,value,'ZERO_UNIFORM_MASS_OUTSIDE_FIT_RANGE')
            native=-math.log(high-low+1)
        elif route.family=='categorical':
            counts=dict(leaf.native_parameters);native=math.log(counts.get(value,0)+.5)-math.log(sum(counts.values())+.5*(1<<len(route.target.bits)))
        else:native=0.
        bit=bit_log_mass(value,route.target,*leaf.bit_parameters,normalized) if route.family in ('gaussian','uniform') else native
        if not(math.isfinite(native) and math.isfinite(bit) and native<=0 and bit<=0):return _fallback(route,value,'NONFINITE_OR_INVALID_PAIRED_MASS')
    except (MechanicsError,ValueError,OverflowError,ZeroDivisionError):return _fallback(route,value,'PAIRED_NUMERICAL_UNCERTAINTY')
    return dict(evidence=False,warning=True,prior_used=False,reasons=(),native_logp=native,bit_logp=bit,native_nll=-native,bit_nll=-bit,native_minus_bit_nll=-native+bit,bit_minus_native_nll=native-bit,active_bits=len(route.target.bits),structural_supported=True,operational=False,context_capture_support=context_captures,output_capture_support=output_captures)


def evaluate(route,value,parent_values=(),*,context_complete=True):
    result=transport_probe(route,value,parent_values,context_complete=context_complete)
    if result['prior_used']:return result
    if route.family in ('gaussian','uniform') and not route.competence_valid:return _fallback(route,value,'TRANSPORT_COMPETENCE_NOT_CERTIFIED')
    result.update(evidence=True,warning=False,operational=True)
    return result
