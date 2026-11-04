"""V4 native-only010 fitting search and selected-context pairing; no I/O/job authority.

NativeCandidate is NOT an operational model. It carries no fitted bit control.
Only pair_selected() returns the paired Route; it never refits native parameters.
Gaussian candidate fits use accepted authoritative native_svd_batch_010_v2.
"""
from dataclasses import dataclass,replace
import hashlib,json,math
from collections import Counter
from joint_field_residual_010_v3 import FieldSpec,integer_log_mass,MechanicsError,need
from coordinate_domain_routes_010_v3 import (OutputDomain,Competence,Prior,Leaf,Route,
    convex_hull,in_hull,_tree_leaves,_leaf,competence_pass)
import fit_coordinate_density_010_v2 as fitting
from native_svd_batch_010_v2 import fit_native_batch
from wire_partition_selection_010_v2 import CAPTURES

@dataclass(frozen=True)
class NativeCandidate:
    _route:Route
    parent_indices:tuple
    training_signature:str

def _training_signature(view,parent_indices):
    data=dict(target=(view['target'].query,view['target'].bits),
        parents=[(view['candidates'][i].query,view['candidates'][i].bits) for i in parent_indices],
        identities=view['identities'],targets=view['target_codes'],
        parent_values=[tuple(row[i] for i in parent_indices) for row in view['parent_codes']])
    return hashlib.sha256(json.dumps(data,separators=(',',':')).encode()).hexdigest()

def _native_fit(np,x,y,width,rows,parents,target,normalizers,capture_codes):
    codes={capture:i for i,capture in enumerate(CAPTURES)} if capture_codes is None else capture_codes
    need(all(c in codes and type(codes[c]) is int and 0<=codes[c]<7 for c,_,_,_ in rows),'Explicit canonical capture inventory codes')
    keys=tuple((codes[c],row) for c,row,y,point in rows)
    batch=fit_native_batch(np,x,y.reshape((-1,1)),(width,),row_keys=keys,
        parent_keys=tuple((p.query,p.bits) for p in parents),target_keys=((target.query,target.bits),),normalizers=normalizers)
    if batch['status']!='batch_valid':return dict(status='fit_rejected',parameters=None),('batch_rejected',None)
    return batch['fits'][0],(batch['backend'],batch['group_sha256'])

def _native_fallback(route,value,reason):
    logp=route.prior.log_mass(value)
    return dict(evidence=False,warning=True,prior_used=True,reasons=(reason,),native_logp=logp,native_nll=-logp,active_bits=len(route.target.bits),structural_supported=False,operational=False)

def compile_native_route(np,view,parent_indices,fit_captures,family,output_domains,*,tree=0,aliases=(),competence=(),capture_codes=None,native_registry=None,signature_base=None):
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
        active=tuple(i for i in range(len(parents)) if len({r[3][i] for r in rows})>1)
        global_variation=all(sum(len({r[3][i] for r in complete if r[0]==c})>1 for c in fit_captures)>=2 for i in range(len(parents)))
        leaf_variation=all(sum(len({r[3][i] for r in bycap[c]})>1 for c in fit_captures)>=2 for i in active)
        if parents and (any(scale<=0 or not math.isfinite(scale) for _,scale in normalizers) or not global_variation or (family=='gaussian' and not leaf_variation)):good=False;reason='UNIDENTIFIABLE_PARENT_VARIATION_OR_IQR'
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
            if family=='gaussian':
                fitter=_native_fit if native_registry is None else native_registry.fit
                native,backend=fitter(np,x[:,active],y,width,rows,tuple(parents[i] for i in active),target,tuple(normalizers[i] for i in active),capture_codes)
            else:
                native=(fitting.fit_uniform(np,y,width) if family=='uniform' else fitting.fit_categorical(np,y,width) if family=='categorical' else fitting.fit_constant(np,y,width));backend=('non_gaussian_native',None)
            control=native # Native-only selection never runs logistic controls.
            good=native['status']==control['status']=='fit_valid'
            if not good:reason='PAIRED_FIT_OR_NUMERICAL_REJECTION'
            else:
                params=dict(native['parameters'])
                if family=='gaussian':
                    reduced=params['coefficients'];params['coefficients']=tuple(reduced[active.index(i)] if i in active else 0. for i in range(len(parents)))
                native_parameters=((params['intercept'],params['coefficients'],params['sigma']) if family=='gaussian' else (params['low'],params['high']) if family=='uniform' else tuple(sorted(params['counts'].items())) if family=='categorical' else (params['observed'],))
                bit_parameters=()
                summary=(('active_parent_indices',active),('native_objective',native['objective']['value']),('native_status',native['status']),('control_state','NOT_FITTED_NONOPERATIONAL'),('native_backend',backend[0]),('native_group_sha256',backend[1]))
        leaves.append(Leaf(index,good,reason,tuple((c,counts[c]) for c in fit_captures),tuple(hulls),state_counts,native_parameters,bit_parameters,summary))
    route=Route(target,parents,fit_captures,family,tree,normalizers,domains,tuple(leaves),prior,competence_pass(competence,fit_captures),hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest(),len(ids),tuple(aliases))
    if signature_base is None:signature=_training_signature(view,parent_indices)
    else:
        need(view is signature_base.view(target,fit_captures),'Exact immutable fitting-role query view')
        signature=signature_base.signature(view,parent_indices)
    return NativeCandidate(route,parent_indices,signature)

def prepare_native(candidate,value,parent_values=(),*,context_complete=True):
    """Structural heldout-fit transport measurement ONLY, never operational pass.

    Its caller owns heldout exclusions. This function does not require its own
    recursively learned competence certificate; evaluate() DOES require that
    certificate for numeric operational evidence.
    """
    need(isinstance(candidate,NativeCandidate),'Native-only candidate type')
    route=candidate._route
    need(type(value) is int and 0<=value<1<<len(route.target.bits),'Native observed block')
    need(type(parent_values) is tuple and len(parent_values)==len(route.parents) and type(context_complete) is bool,'Prescribed parent set/contextflag')
    if not context_complete or any(v is None for v in parent_values):return _native_fallback(route,value,'MISSING_OR_STALE_CONTEXT')
    need(all(type(v) is int and p.bounds[0]<=v<=p.bounds[1] for v,p in zip(parent_values,route.parents)),'Exact native parent point')
    leaf=next(x for x in route.leaves if x.index==_leaf(route.tree,parent_values))
    if not leaf.valid:return _native_fallback(route,value,leaf.rejection)
    context_captures=tuple(c for c,hull in leaf.hulls if route.parents and in_hull(parent_values,hull))
    if route.parents and len(context_captures)<2:return _native_fallback(route,value,'OUTSIDE_TWO_CAPTURE_JOINT_HULLS')
    if route.family in ('gaussian','uniform'):
        output_captures=tuple(d.capture for d in route.output_domains if d.rows>=32 and d.low<=value<=d.high)
        if len(output_captures)<2:return _native_fallback(route,value,'OUTSIDE_TWO_RAW_CAPTURE_OUTPUT_INTERVALS')
    elif route.family=='categorical':
        percap=[dict(counts).get(value,0) for _,counts in leaf.state_capture_counts]
        if sum(n>=32 for n in percap)<2:return _native_fallback(route,value,'CATEGORY_FEWER_THAN32_EACH_TWO_CAPTURES')
        output_captures=tuple(c for (c,counts) in leaf.state_capture_counts if dict(counts).get(value,0)>=32)
    else:
        if value!=leaf.native_parameters[0]:return _native_fallback(route,value,'OUTSIDE_OBSERVED_CONSTANT_DOMAIN')
        output_captures=tuple(c for c,n in leaf.capture_rows if n>=32)
    normalized=tuple((v-median)/scale for v,(median,scale) in zip(parent_values,route.normalizers))
    return dict(structural_supported=True,leaf=leaf,normalized=normalized,context_capture_support=context_captures,output_capture_support=output_captures)


def probe_native(np,candidate,value,parent_values=(),*,context_complete=True,log_ndtr):
    """NONoperational authoritative log-domain PMF, one native observation."""
    from vector_native_logmass_010 import gaussian_logmass
    prepared=prepare_native(candidate,value,parent_values,context_complete=context_complete)
    if not prepared.get('structural_supported',False):return prepared
    route=candidate._route;leaf=prepared['leaf'];normalized=prepared['normalized']
    try:
        if route.family=='gaussian':
            intercept,weights,sigma=leaf.native_parameters;mean=math.fsum((intercept,*(a*x for a,x in zip(weights,normalized))))
            mass=gaussian_logmass(np,np.asarray([value],dtype=np.int64),np.asarray([mean],dtype=np.float64),np.asarray([sigma],dtype=np.float64),route.target.bounds,log_ndtr=log_ndtr)
            if not bool(mass['valid'][0]):return _native_fallback(route,value,'LOGDOMAIN_NUMERICAL_UNCERTAINTY')
            native=float(mass['log_mass'][0])
        elif route.family=='uniform':
            low,high=leaf.native_parameters
            if not low<=value<=high:return _native_fallback(route,value,'ZERO_UNIFORM_MASS_OUTSIDE_FIT_RANGE')
            native=-math.log(high-low+1)
        elif route.family=='categorical':
            counts=dict(leaf.native_parameters);native=math.log(counts.get(value,0)+.5)-math.log(sum(counts.values())+.5*(1<<len(route.target.bits)))
        else:native=0.
        if not math.isfinite(native) or native>0:return _native_fallback(route,value,'INVALID_NATIVE_LOG_MASS')
    except (MechanicsError,ValueError,OverflowError,ZeroDivisionError):return _native_fallback(route,value,'NATIVE_NUMERICAL_UNCERTAINTY')
    return dict(evidence=False,warning=True,prior_used=False,reasons=(),native_logp=native,native_nll=-native,active_bits=len(route.target.bits),structural_supported=True,operational=False,context_capture_support=prepared['context_capture_support'],output_capture_support=prepared['output_capture_support'])


def score_exact_counts(np,candidate,summary,*,log_ndtr,check=lambda:None):
    """Every full-source multiplicity retained; authoritative sorted-key F64 sum.

    Source completeness is proved by the owned FullHeldout wrapper, not inferred
    from compressed numeric keys. No ECDF/window geometry can use these counts.
    """
    from exact_observation_counts_010 import weighted_loss
    from vector_native_logmass_010 import gaussian_logmass
    route=candidate._route;k=len(route.parents)
    need(summary.width==len(route.target.bits) and summary.parent_widths==tuple(len(p.bits) for p in route.parents),'Exact target/parent alphabet metadata')
    losses=np.empty(len(summary.keys),dtype=np.float64);covered=np.zeros(len(summary.keys),dtype=np.bool_)
    for first in range(0,len(summary.keys),8192):
        check();pending=[];values=[];means=[];sigmas=[]
        for at in range(first,min(first+8192,len(summary.keys))):
            key=summary.keys[at];value=int(key[0]);point=tuple(None if int(v)<0 else int(v) for v in key[1:1+k]);eligible=(int(key[-2])&((1<<k)-1))==((1<<k)-1)
            losses[at]=-route.prior.log_mass(value)
            prepared=prepare_native(candidate,value,point,context_complete=eligible)
            if not prepared.get('structural_supported',False):continue
            if route.family=='gaussian':
                leaf=prepared['leaf'];intercept,weights,sigma=leaf.native_parameters
                try:mean=math.fsum((intercept,*(a*x for a,x in zip(weights,prepared['normalized']))))
                except (ValueError,OverflowError):continue
                pending.append(at);values.append(value);means.append(mean);sigmas.append(sigma)
            else:
                result=probe_native(np,candidate,value,point,context_complete=eligible,log_ndtr=log_ndtr)
                losses[at]=result['native_nll'];covered[at]=result['structural_supported']
        if pending:
            batch=gaussian_logmass(np,np.asarray(values,dtype=np.int64),np.asarray(means,dtype=np.float64),np.asarray(sigmas,dtype=np.float64),route.target.bounds,log_ndtr=log_ndtr)
            for j,at in enumerate(pending):
                if bool(batch['valid'][j]):losses[at]=-float(batch['log_mass'][j]);covered[at]=True
    report=weighted_loss(summary,losses);report['covered']=int(np.sum(summary.multiplicities[covered],dtype=np.int64));report['prior_used']=summary.rows-report['covered'];report['operational']=False
    return report


def with_competence(candidate,records):
    need(isinstance(candidate,NativeCandidate),'Native-only candidate type')
    return replace(candidate,_route=replace(candidate._route,competence_valid=competence_pass(records,candidate._route.fit_captures)))

def pair_selected(np,candidate,view,*,signature_base=None):
    """Fit controls ONLY for the fixed winner; preserve exact native batch floats.

    Same target/parent values and source identities are hash-checked. Failed bit
    optimization invalidates that leaf, warning+shared prior; no alternative route
    chosen on heldout data. Source/operator owns the preceding fitting-only choice.
    """
    need(isinstance(candidate,NativeCandidate),'Native candidate type')
    if signature_base is None:signature=_training_signature(view,candidate.parent_indices)
    else:
        need(view is signature_base.view(candidate._route.target,candidate._route.fit_captures),'Exact immutable paired fitting-role query view')
        signature=signature_base.signature(view,candidate.parent_indices)
    need(signature==candidate.training_signature,'Exact same selected native/control training data')
    route=candidate._route;leaves=[]
    for leaf in route.leaves:
        if not leaf.valid or route.family not in ('gaussian','uniform'):leaves.append(leaf);continue
        rows=[];ys=[]
        for identity,y,allparents in zip(view['identities'],view['target_codes'],view['parent_codes']):
            point=tuple(allparents[i] for i in candidate.parent_indices)
            if any(v is None for v in point) or _leaf(route.tree,point)!=leaf.index:continue
            rows.append(tuple((v-median)/scale for v,(median,scale) in zip(point,route.normalizers)));ys.append(y)
        x=np.asarray(rows,dtype=np.float64).reshape((len(rows),len(route.parents)));targets=np.asarray(ys,dtype=np.int64)
        active=dict(leaf.fit_summary)['active_parent_indices']
        fitted=fitting.fit_bits(np,x[:,active],targets,len(route.target.bits)) if active else fitting.fit_marginal_bits(np,targets,len(route.target.bits))
        if fitted['status']!='fit_valid':leaves.append(replace(leaf,valid=False,rejection='PAIRED_BIT_FIT_OR_NUMERICAL_REJECTION'));continue
        params=fitted['parameters'];coefficients=tuple(tuple(row[active.index(i)] if i in active else 0. for i in range(len(route.parents))) for row in params['coefficients']);parameters=(params['intercepts'],coefficients)
        summary=tuple((key,value) for key,value in leaf.fit_summary if key!='control_state')+(('control_state','FIT_VALID_FIXED_SELECTED_CONTEXT'),('bit_objective',fitted['objective']['value']))
        leaves.append(replace(leaf,bit_parameters=parameters,fit_summary=summary))
    result=replace(route,leaves=tuple(leaves))
    need(all(a.native_parameters==b.native_parameters for a,b in zip(route.leaves,result.leaves)),'Native authoritative parameters never refitted/rounded during pairing')
    return result


def evaluate_paired(np,route,value,parent_values=(),*,context_complete=True,log_ndtr):
    """V4 operational paired scorer using the SAME vector log-CDF as search.

    All domain/competence/paired-fit failures preserve shared-prior diagnostic
    loss and warning. This source interface does not authenticate learned models.
    """
    candidate=NativeCandidate(route,(), '')
    native=probe_native(np,candidate,value,parent_values,context_complete=context_complete,log_ndtr=log_ndtr)
    # Domain evaluator's Gaussian erfc may underflow although log-CDF is finite.
    # Compute bits directly after identical structural predicates, never ask scalar
    # Gaussian mass to arbitrate an otherwise valid log-domain result.
    def fallback(reason):
        nll=-route.prior.log_mass(value)
        return dict(evidence=False,warning=True,prior_used=True,reasons=(reason,),native_nll=nll,bit_nll=nll,bit_minus_native_nll=0.,native_minus_bit_nll=0.,structural_supported=False)
    if native['prior_used']:return fallback(native['reasons'][0])
    if route.family in ('gaussian','uniform') and not route.competence_valid:return fallback('NUMERIC_COMPETENCE_NOT_QUALIFIED')
    prepared=prepare_native(candidate,value,parent_values,context_complete=context_complete);leaf=prepared['leaf']
    if route.family in ('categorical','constant'):bit=native['native_logp']
    else:
        if not leaf.bit_parameters:return fallback('PAIRED_CONTROL_NOT_FITTED')
        intercepts,coefficients=leaf.bit_parameters
        logits=tuple(math.fsum((a,*(b*x for b,x in zip(row,prepared['normalized'])))) for a,row in zip(intercepts,coefficients))
        bit=math.fsum(-math.log1p(math.exp(-z)) if (value>>i)&1 and z>=0 else z-math.log1p(math.exp(z)) if (value>>i)&1 else -z-math.log1p(math.exp(-z)) if z>=0 else -math.log1p(math.exp(z)) for i,z in enumerate(logits))
    if not math.isfinite(bit) or bit>0:return fallback('PAIRED_NUMERICAL_UNCERTAINTY')
    a=native['native_nll'];b=-bit
    return dict(evidence=True,warning=False,prior_used=False,reasons=(),native_nll=a,bit_nll=b,bit_minus_native_nll=b-a,native_minus_bit_nll=a-b,structural_supported=True)
