"""Prospective 010 fitting-only V4 route search; injected data/NumPy, no I/O.

Every validation evaluation consumes a complete raw heldout countset. Selected
rows fit parameters only. No reference/cut/outer validation enters this module.
Provider authenticates original source rows and populations; no job authority.
"""
from dataclasses import dataclass,replace
from collections import OrderedDict,Counter
from itertools import combinations
import math
from joint_field_residual_010_v3 import need
from coordinate_native_search_010_v6 import (compile_native_route,score_exact_counts,
    probe_native,with_competence,pair_selected)
from coordinate_domain_routes_010_v3 import Competence,competence_pass

@dataclass(frozen=True)
class Policy:
    parents:tuple
    family:str
    # int leaf or (dimension,'q'/'eq',quantile/native-code,left,right)
    tree:object=0

@dataclass(frozen=True)
class Choice:
    policy:Policy
    objective:float
    captures:tuple
    reports:tuple
    competence:tuple
    candidate:object
    paired:object
    ranked_parents:tuple
    eligible:bool


def _physical(field):return field.query,field.bits

def _view(provider,field,partition,roles):
    return provider.selected_view(field.query,partition,roles).for_target(field,aliases=())

def _subset(view,roles):
    at=[i for i,(capture,row) in enumerate(view['identities']) if capture in roles]
    result=dict(view)
    for name in ('identities','target_codes','parent_codes'):result[name]=tuple(view[name][i] for i in at)
    return result

def _materialize(np,policy,view):
    """Rematerialize ALL ancestor/node quantiles on THIS child fit only.

    Literal categorical equality codes never become code-rank tokens. A missing
    code/node cannot borrow heldout rows; compilation remains a complete tree
    with invalid leaves and evaluates shared-prior fallback for those outcomes.
    """
    rows=[tuple(row[i] for i in policy.parents) for row in view['parent_codes']]
    rows=[r for r in rows if all(v is not None for v in r)]
    def visit(node,points):
        if type(node) is int:return node
        dim,kind,value,left,right=node
        if kind=='q':
            if not points:threshold=0.
            else:threshold=float(np.quantile(np.asarray([p[dim] for p in points],dtype=np.float64),value,method='linear'))
            operator='le'
        else:need(kind=='eq' and type(value) is int,'Literal categorical code');threshold=value;operator='eq'
        low=[];high=[]
        for point in points:
            choose=point[dim]<=threshold if operator=='le' else point[dim]==threshold
            (low if choose else high).append(point)
        return dim,operator,threshold,visit(left,low),visit(right,high)
    return visit(policy.tree,rows)

def _leaves(tree,path=()):
    if type(tree) is int:return ((path,tree),)
    return _leaves(tree[3],path+(0,))+_leaves(tree[4],path+(1,))

def _replace(tree,path,new):
    if not path:return new
    values=list(tree);at=3+path[0];values[at]=_replace(values[at],path[1:],new);return tuple(values)

def _tree_key(tree):
    if type(tree) is int:return (0,tree)
    dim,kind,value,left,right=tree
    return (1,dim,0 if kind=='q' else 1,value,_tree_key(left),_tree_key(right))

def _tie(policy,view):
    return len(policy.parents),len(_leaves(policy.tree)),0 if not policy.parents else 1,tuple(_physical(view['candidates'][i]) for i in policy.parents),policy.family,_tree_key(policy.tree)

def _eligible(np,view,roles):
    result=[]
    for i,field in enumerate(view['candidates']):
        bycap={c:[] for c in roles}
        for (c,row),values in zip(view['identities'],view['parent_codes']):
            if values[i] is not None:bycap[c].append(values[i])
        values=[v for c in roles for v in bycap[c]]
        if sum(len(set(bycap[c]))>1 for c in roles)<2 or not values:continue
        q=np.quantile(np.asarray(values,dtype=np.float64),[.25,.75],method='linear')
        if float(q[1])>float(q[0]):result.append(i)
    return tuple(sorted(result,key=lambda i:_physical(view['candidates'][i])))

def _families(view,parents,domains):
    ys=view['target_codes'];constant=bool(ys) and len(set(ys))==1 and all(d.rows==0 or d.low==d.high==ys[0] for d in domains)
    if constant:return ('constant',) if not parents else ()
    result=['gaussian']
    if not parents:result.append('uniform')
    if len(set(ys))<=16:result.append('categorical')
    return tuple(result)

def _fitting_mean(np,candidate,view,log_ndtr):
    losses=[]
    for y,row in zip(view['target_codes'],view['parent_codes']):
        point=tuple(row[i] for i in candidate.parent_indices)
        losses.append(probe_native(np,candidate,y,point,log_ndtr=log_ndtr)['native_nll'])
    return math.fsum(losses)/(len(losses)*len(view['target'].bits)) if losses else 0.


def assess(np,provider,field,partition,roles,policies,*,log_ndtr,check=lambda:None,fit_cache=None):
    """Capture-outer evaluation avoids rebuilding an index per candidate.

    All candidate child fits are selected-only. Provider.select_capture opens one
    raw capture index; complete countset is reused only for identical parent keys.
    Objective denominators are COMPLETE capture active bits, not head-frequency
    denominators. Empty head populations contribute zero, never disappear.
    """
    need(type(roles) is tuple and len(roles)>=3,'Capture-heldout selection needs >=3 fitting roles')
    reports=[[] for _ in policies];certificates=[[] for _ in policies]
    full=_view(provider,field,partition,roles)
    for heldout in roles:
        train=tuple(c for c in roles if c!=heldout);view=_view(provider,field,partition,train)
        domains=provider.output_domains(field,train);models=[]
        registry=_registry(np,provider,field.query,partition,train,fit_cache)
        for policy in policies:
            check();tree=_materialize(np,policy,view)
            model=compile_native_route(np,view,policy.parents,train,policy.family,domains,tree=tree,native_registry=registry,signature_base=getattr(provider,'query_base',None))
            models.append(model)
        provider.select_capture(heldout)
        lastparents=None;counts=None
        # Group parent-identical candidates without changing deterministic report order.
        for at in sorted(range(len(policies)),key=lambda i:(policies[i].parents,i)):
            check();policy=policies[at];model=models[at]
            if lastparents!=policy.parents:
                parents=tuple(view['candidates'][i] for i in policy.parents)
                counts=provider.countset(field,parents,heldout,train);lastparents=policy.parents
            report=score_exact_counts(np,model,counts,log_ndtr=log_ndtr,check=check)
            totalbits=provider.capture_active_bits(heldout)
            need(type(totalbits) is int and totalbits>0 and report['active_bit_opportunities']<=totalbits,'Full capture active-bit denominator')
            reports[at].append((heldout,report,totalbits))
            mean=report['total_nll']/report['active_bit_opportunities'] if report['active_bit_opportunities'] else 0.
            certificates[at].append(Competence(heldout,train,report['opportunities'],report['covered'],mean,_fitting_mean(np,model,view,log_ndtr)))
    return tuple((math.fsum(report['total_nll']/bits for c,report,bits in rows)/len(roles),tuple(rows),tuple(certs)) for rows,certs in zip(reports,certificates))


def _split_proposals(np,policy,view):
    if not policy.parents or policy.family=='constant':return ()
    maxleaf=max(leaf for path,leaf in _leaves(policy.tree));result=[]
    materialized=_materialize(np,policy,view)
    from coordinate_domain_routes_010_v3 import _leaf
    complete=[row for row in view['parent_codes'] if all(row[i] is not None for i in policy.parents)]
    for path,leaf in _leaves(policy.tree):
        if len(path)>=2:continue
        # Candidate literal codes depend only on selected model-role values.
        # Alphabet is predeclared; unavailable codes in a child are NOT remapped.
        for dim,parent in enumerate(policy.parents):
            values=[row[parent] for row in complete if _leaf(materialized,tuple(row[i] for i in policy.parents))==leaf]
            tokens=[];thresholds=set()
            for q in (.25,.5,.75):
                if not values:continue
                threshold=float(np.quantile(np.asarray(values,dtype=np.float64),q,method='linear'))
                if threshold not in thresholds:tokens.append(('q',q));thresholds.add(threshold)
            codes=sorted(set(values))
            if len(codes)<=16:tokens.extend(('eq',v) for v in codes)
            for kind,value in tokens:
                tree=_replace(policy.tree,path,(dim,kind,value,leaf,maxleaf+1))
                result.append(Policy(policy.parents,policy.family,tree))
    return tuple(result)


def _final_eligible(candidate,score):
    route=candidate._route
    if route.family in ('gaussian','uniform'):
        return any(leaf.valid for leaf in route.leaves) and competence_pass(score[2],route.fit_captures)
    # State counts never override an invalid complete-case leaf, IQR/variation,
    # wholeconstant or native numerical rejection.
    for leaf in route.leaves:
        if not leaf.valid:continue
        if route.family=='constant':return True
        states={value for capture,counts in leaf.state_capture_counts for value,count in counts}
        for state in states:
            if sum(dict(counts).get(state,0)>=32 for capture,counts in leaf.state_capture_counts)>=2:return True
    return False


class SearchEngine:
    """Bounded canonical fit-result cache shared across sibling head selection.

    Keys are immutable source/design/group hashes. View/parent matrices are NOT
    retained in the cache. Fixed multi-RHS membership precedes any fit/cache hit.
    Owner schedules heads query-by-query and separately budgets temporary views.
    """
    def __init__(self,np,provider,*,log_ndtr,check=lambda:None):
        self.np=np;self.provider=provider;self.log_ndtr=log_ndtr;self.check=check;self.fit_cache=OrderedDict();self.execution=None
    def select_head(self,field,partition,roles,*,pair=True):
        from coordinate_query_execution_010 import QueryExecution
        key=(field.query,partition)
        if self.execution is None or (self.execution.query,self.execution.partition)!=key:
            self.fit_cache.clear()
            self.execution=QueryExecution(self.provider,self.np,field.query,partition,tuple(self.provider.bindings),self.fit_cache)
        return select_head(self.np,self.execution,field,partition,roles,log_ndtr=self.log_ndtr,pair=pair,check=self.check,fit_cache=self.fit_cache)

def _registry(np,provider,query,partition,roles,fit_cache):
    if hasattr(provider,'native_registry'):return provider.native_registry(np,query,partition,roles,fit_cache)
    from coordinate_native_batch_registry_010_v2 import NativeBatchRegistry
    views=tuple(_view(provider,field,partition,roles) for field in provider.fields(query,partition))
    return NativeBatchRegistry(np,views,max_cached_groups=4096,shared_cache=fit_cache)


def select_head(np,provider,field,partition,roles,*,log_ndtr,pair=True,check=lambda:None,fit_cache=None):
    """Full declared parent pool -> best8 -> empty/singles/pairs -> greedy tree.

    No outer reference/cut/validation arguments exist. Bit controls are fitted
    only once after native selection; control failure never selects an alternate.
    This is a computational library, not an ownership/resource authorization.
    """
    view=_view(provider,field,partition,roles);domains=provider.output_domains(field,roles)
    if fit_cache is None:fit_cache=OrderedDict()
    wholeconstant=bool(view['target_codes']) and len(set(view['target_codes']))==1 and all(d.rows==0 or d.low==d.high==view['target_codes'][0] for d in domains)
    eligible=() if wholeconstant else _eligible(np,view,roles)
    ranking=tuple(Policy((i,),family) for i in eligible for family in _families(view,(i,),domains))
    scored=assess(np,provider,field,partition,roles,ranking,log_ndtr=log_ndtr,check=check,fit_cache=fit_cache) if ranking else ()
    rankloss={i:min(score[0] for policy,score in zip(ranking,scored) if policy.parents==(i,)) for i in eligible}
    best=tuple(sorted(eligible,key=lambda i:(rankloss[i],_physical(view['candidates'][i])))[:8])
    best=tuple(sorted(best))
    contexts=[()]+[(i,) for i in best]
    contexts.extend(pair for pair in combinations(best,2) if view['candidates'][pair[0]].query!=view['candidates'][pair[1]].query or not(view['candidates'][pair[0]].mask&view['candidates'][pair[1]].mask))
    policies=tuple(Policy(parents,family) for parents in contexts for family in _families(view,parents,domains))
    scores=assess(np,provider,field,partition,roles,policies,log_ndtr=log_ndtr,check=check,fit_cache=fit_cache)
    # Greedy strictly positive capture-heldout improvement per context/family.
    finalists=[]
    for policy,score in zip(policies,scores):
        finalists.append((policy,score))
        while len(_leaves(policy.tree))<4:
            proposals=_split_proposals(np,policy,view)
            if not proposals:break
            proposed=assess(np,provider,field,partition,roles,proposals,log_ndtr=log_ndtr,check=check,fit_cache=fit_cache)
            winner=min(zip(proposals,proposed),key=lambda item:(item[1][0],_tie(item[0],view)))
            if not winner[1][0]<score[0]:break
            policy,score=winner
            finalists.append((policy,score))
    registry=_registry(np,provider,field.query,partition,roles,fit_cache)
    fitted=[]
    for policy,score in finalists:
        candidate=compile_native_route(np,view,policy.parents,roles,policy.family,domains,tree=_materialize(np,policy,view),competence=score[2],native_registry=registry,signature_base=getattr(provider,'query_base',None))
        fitted.append((policy,score,candidate))
    eligible_finalists=[item for item in fitted if _final_eligible(item[2],item[1])]
    # All already-evaluated greedy prefixes participate; no extra search sweep.
    # Explicit no-eligible result preserves the lowest diagnostic-loss route ONLY
    # as an uncertain paired diagnostic, never as a qualified operational winner.
    pool=eligible_finalists if eligible_finalists else fitted
    policy,score,candidate=min(pool,key=lambda item:(item[1][0],_tie(item[0],view)))
    if not eligible_finalists:
        candidate=replace(candidate,_route=replace(candidate._route,leaves=tuple(replace(leaf,valid=False,rejection='NO_ELIGIBLE_FITTING_ONLY_ROUTE') for leaf in candidate._route.leaves)))
    paired=pair_selected(np,candidate,view,signature_base=getattr(provider,'query_base',None)) if pair else None
    return Choice(policy,score[0],roles,score[1],score[2],candidate,paired,best,bool(eligible_finalists))
