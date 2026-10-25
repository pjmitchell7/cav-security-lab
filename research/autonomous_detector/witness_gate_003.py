"""Pure003 binary competence/capability predicates; no I/O or test permission.

Caller supplies the COMPLETE frozen binary-query identity/support population and
arm-exact scored values. This module does not reconstruct S0, compute cutoffs,
read a bank, fit a model, prove population provenance or authorize test access.
Raw S1 float64 and normalized S0 float64 must be cast to the declared persisted
float32 QUERY domain by the actual arm reader BEFORE calling these predicates.
Frozen float64 cutoffs are never rounded down to that query domain.
"""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_key]='2'
import math
import numpy as np

SEEDS=(42,43,44)
ARMS=('P0S1','P1S0','P1S1')
KINDS={'P0S1':'elementary-bit-max','P1S0':'mixed-field-MAD','P1S1':'elementary-bit-max'}
MARGIN=1e-6


def need(value,message):
    if not value:raise ValueError(message)


def _vector(value,n,name,kind=None):
    array=np.asarray(value);need(array.shape==(n,),name+': aligned vector required')
    if kind=='bool':need(array.dtype==bool,name+': boolean support required')
    if kind=='int':need(np.issubdtype(array.dtype,np.integer),name+': exact integer identities required')
    return array


def proper_binary_nll(logits,outcome,available):
    logits=np.asarray(logits);need(logits.ndim==1 and logits.dtype in (np.dtype('float32'),np.dtype('float64')),'Finite real floating logit vector required')
    n=len(logits);need(np.isfinite(logits).all(),'All emitted logits must be finite')
    y=_vector(outcome,n,'outcome');need(y.dtype==bool or np.issubdtype(y.dtype,np.integer),'Binary integer/bool outcome required')
    need(np.all((y==0)|(y==1)),'Binary outcome0/1 required');active=_vector(available,n,'available','bool')
    value=np.logaddexp(0.,np.where(y,-logits.astype(np.float64),logits.astype(np.float64)))
    return np.where(active,value,np.nan)


def _saved_logits(value,n,name):
    array=_vector(value,n,name)
    need(array.dtype==np.dtype('float32') and np.isfinite(array).all(),name+': exact finite saved float32 bank/base logits required')
    return array


def _scores(value,n,available,name):
    array=_vector(value,n,name);need(array.dtype==np.float32,name+': exact persisted float32 score domain required')
    need(np.isfinite(array[available]).all() and np.all(array[available]>=0) and np.isnan(array[~available]).all(),name+': finite nonnegative available/NaN unavailable required')
    return array


def _frame_scores(value,n,no_evidence,name):
    score=_vector(value,n,name);need(score.dtype==np.float32 and np.isfinite(score).all() and np.all(score>=0),'Finite nonnegative float32 frame aggregates required')
    absent=_vector(no_evidence,n,name+'_no_evidence','bool');need(np.all(score[absent]==0),'Unavailable frame retains zero identity')
    return score,absent


def substitute_query_frames(scores,available,query_rows,selected_queries,flipped_scores,flipped_available,row_count):
    """Query-local replacement with exact maxima, ties and explicit absence.

    Other queries stay fixed, including aliases. This is not a packet mutation.
    Max/second-max/tie counts avoid quadratic scans for many query probes.
    """
    need(type(row_count) is int and 0<=row_count<2**63,'Exact nonnegative int64 source-row count required')
    values=np.asarray(scores);need(values.ndim==1,'Query score vector required');n=len(values)
    active=_vector(available,n,'available','bool');values=_scores(values,n,active,'scores')
    rows=_vector(query_rows,n,'query_rows','int');need(np.all((rows>=0)&(rows<row_count)),'Unknown frame identity')
    selected=np.asarray(selected_queries);need(selected.ndim==1 and np.issubdtype(selected.dtype,np.integer),'Exact selected query indices required')
    need(np.all((selected>=0)&(selected<n)) and len(np.unique(selected))==len(selected),'Duplicate or unknown selected query')
    flip_available=_vector(flipped_available,len(selected),'flipped_available','bool')
    need(np.array_equal(flip_available,active[selected]),'Target-only flips cannot change input/support availability')
    flip=_scores(flipped_scores,len(selected),flip_available,'flipped_scores')
    maximum=np.zeros(row_count,np.float32);count=np.zeros(row_count,np.int64)
    np.maximum.at(maximum,rows[active],values[active]);np.add.at(count,rows[active],1)
    tied=np.zeros(row_count,np.int64);second=np.zeros(row_count,np.float32)
    top=active&(values==maximum[rows]);np.add.at(tied,rows[top],1)
    lower=active&~top;np.maximum.at(second,rows[lower],values[lower])
    selected_rows=rows[selected];other_count=count[selected_rows]-active[selected].astype(np.int64)
    unique_top=active[selected]&(values[selected]==maximum[selected_rows])&(tied[selected_rows]==1)
    other=np.where(unique_top,second[selected_rows],maximum[selected_rows]).astype(np.float32)
    other=np.where(other_count>0,other,np.float32(0))
    changed=other.copy();changed[flip_available]=np.maximum(changed[flip_available],flip[flip_available])
    changed_count=other_count+flip_available.astype(np.int64)
    return dict(actual_query=values[selected].copy(),query_available=active[selected].copy(),
        actual_frame=maximum[selected_rows],actual_frame_no_evidence=count[selected_rows]==0,
        other_max=other,other_count=other_count,counterfactual_frame=changed,counterfactual_frame_no_evidence=changed_count==0)


def _cutoff(value,name):
    need(not isinstance(value,(bool,np.bool_)) and isinstance(value,(int,float,np.integer,np.floating)),name+': finite cutoff required')
    result=float(value);need(math.isfinite(result) and result>=0,name+': finite nonnegative cutoff required')
    return np.float64(result)


def witness_predicates(arm,score_kind,full_logits,metadata_logits,marginal_logits,outcome,score_available,
                       actual_full_query,actual_full_frame,actual_full_no_evidence,
                       flipped_full_query,flipped_metadata_frame,flipped_metadata_no_evidence,full_cutoff,metadata_cutoff):
    """Strict arm-exact score comparisons; stable legal-probability ordering.

    P1S0 callers MUST supply original-precision mixed-field/MAD arm values, not
    elementary contrasts. The explicit kind tag checks the declared contract;
    actual provenance/arithmetic requires the separate reader/auditor.
    """
    need(arm in ARMS and score_kind==KINDS[arm],'Unknown arm or wrong arm-specific score law')
    full=np.asarray(full_logits);need(full.ndim==1,'Aligned logit vectors required');n=len(full)
    full=_saved_logits(full,n,'full_logits');metadata_logits=_saved_logits(metadata_logits,n,'metadata_logits');marginal_logits=_saved_logits(marginal_logits,n,'marginal_logits')
    available=_vector(score_available,n,'score_available','bool')
    full_nll=proper_binary_nll(full,outcome,np.ones(n,bool))
    metadata_nll=proper_binary_nll(_vector(metadata_logits,n,'metadata_logits'),outcome,np.ones(n,bool))
    marginal_nll=proper_binary_nll(_vector(marginal_logits,n,'marginal_logits'),outcome,np.ones(n,bool))
    # Bernoulli probability of the observed bit is strictly monotone in this
    # signed logit. This also preserves ordering in both saturated tails where
    # exp/log-sigmoid values may round to zero or one in finite precision.
    signed=lambda value:np.where(np.asarray(outcome),np.asarray(value,dtype=np.float64),-np.asarray(value,dtype=np.float64))
    legal_full,legal_meta,legal_marginal=signed(full_logits),signed(metadata_logits),signed(marginal_logits)
    query=_scores(actual_full_query,n,available,'actual_full_query');flip=_scores(flipped_full_query,n,available,'flipped_full_query')
    frame,no_frame=_frame_scores(actual_full_frame,n,actual_full_no_evidence,'actual_full_frame')
    meta_frame,no_meta=_frame_scores(flipped_metadata_frame,n,flipped_metadata_no_evidence,'flipped_metadata_frame')
    need(not np.any(available&(no_frame|no_meta)),'Available selected query cannot have an absent containing frame')
    need(np.all(query[available]<=frame[available]),'Selected actual query exceeds containing full-frame maximum')
    cf,cm=_cutoff(full_cutoff,'Bfull'),_cutoff(metadata_cutoff,'Bmetadata')
    # Widen already-rounded query values exactly; do not downcast frozen cutoffs.
    predicates=dict(score_available=available.copy(),actual_query_below_cutoff=available&(query.astype(np.float64)<=cf),
        actual_full_frame_below_cutoff=frame.astype(np.float64)<=cf,
        legal_full_probability_above_metadata=legal_full>legal_meta,
        legal_full_probability_above_marginal=legal_full>legal_marginal,
        flipped_full_query_crosses=available&(flip.astype(np.float64)>cf),
        flipped_metadata_full_frame_below_cutoff=meta_frame.astype(np.float64)<=cm)
    passed=np.ones(n,bool)
    for value in predicates.values():passed&=value
    return dict(passed=passed,predicates=predicates,full_nll=full_nll,metadata_nll=metadata_nll,marginal_nll=marginal_nll,
        comparison_domain='Exact persisted float32 query/frame values widened tofloat64; original float64 cutoffs unchanged')


def _declared(tasks,captures,expected_contexts):
    tasks=tuple(tasks);captures=tuple(captures)
    need(tasks and all(type(task) is int and task>0 for task in tasks) and len(set(tasks))==len(tasks),'Unique declared positive binary task codes required')
    need(captures and all(type(c) is str and c for c in captures) and len(set(captures))==len(captures),'Unique declared fitting captures required')
    expected={};row_capture={}
    for record in expected_contexts:
        need(isinstance(record,dict) and set(record)=={'global_row','task','capture','outcome','input_available'},'Exact frozen context identity/support record required')
        row,task,outcome=record['global_row'],record['task'],record['outcome']
        need(type(row) is int and 0<=row<2**63 and task in tasks and type(task) is int and record['capture'] in captures and type(outcome) is int and outcome in (0,1) and type(record['input_available']) is bool,'Unknown frozen context cohort/identity/support')
        key=(row,task);need(key not in expected,'Duplicate frozen context identity')
        need(row not in row_capture or row_capture[row]==record['capture'],'One global source row cannot belong to different captures');row_capture[row]=record['capture']
        expected[key]=(record['capture'],outcome,record['input_available'])
    return tasks,captures,expected


def _stable_mean(values):
    need(len(values)>0 and np.isfinite(values).all() and np.all(values>=0),'Finite nonempty proper NLL population required')
    scale=float(np.max(values));result=0. if scale==0 else float(np.mean(values/scale,dtype=np.float64)*scale)
    need(math.isfinite(result),'Nonfinite mean NLL');return result


def assess_arm(arm,score_kind,evidence,tasks,captures,expected_contexts,cutoffs):
    """All seed×task×outcome×capture strata, including absent/failed strata.

    expected_contexts is the caller's immutable full binary bank population,
    including unavailable contexts. Every seed must supply exactly that identity
    and input-support population, once. This cannot authenticate a reader that
    lies about its frozen population; that remains an independent audit duty.
    """
    need(arm in ARMS and score_kind==KINDS[arm],'Unknown arm/score kind')
    tasks,captures,expected=_declared(tasks,captures,expected_contexts)
    names={'seed','global_row','task','capture','outcome','input_available','score_available','full_logits','metadata_logits','marginal_logits',
        'actual_full_query','actual_full_frame','actual_full_no_evidence','flipped_full_query','flipped_metadata_frame','flipped_metadata_no_evidence'}
    need(isinstance(evidence,dict) and set(evidence)==names,'Exact evidence columns required; missing support is not healthy')
    n=len(np.asarray(evidence['seed']));values={key:_vector(value,n,key) for key,value in evidence.items()}
    for key in ('seed','global_row','task','outcome'):values[key]=_vector(values[key],n,key,'int')
    need(values['capture'].dtype.kind=='U','Capture names must be explicit Unicode strings')
    for key in ('input_available','score_available','actual_full_no_evidence','flipped_metadata_no_evidence'):_vector(values[key],n,key,'bool')
    need(not np.any(values['score_available']&~values['input_available']),'Scores cannot invent unavailable model inputs')
    need(set(cutoffs)=={str(seed) for seed in SEEDS},'Frozen cutoffs for every declared seed required')
    seen={seed:set() for seed in SEEDS}
    for i in range(n):
        seed=int(values['seed'][i]);key=(int(values['global_row'][i]),int(values['task'][i]))
        need(seed in SEEDS and key in expected,'Unknown seed/task/source cohort identity')
        need(key not in seen[seed],'Duplicate seed/context evidence')
        observed=(str(values['capture'][i]),int(values['outcome'][i]),bool(values['input_available'][i]))
        need(observed==expected[key],'Frozen context capture/outcome/input-support mismatch');seen[seed].add(key)
    need(all(keys==set(expected) for keys in seen.values()),'Missing declared contexts; favorable subsets forbidden')
    reports=[];passing_tasks={};row_pass=np.zeros(n,bool)
    for seed in SEEDS:
        cutoff=cutoffs[str(seed)];need(isinstance(cutoff,dict) and set(cutoff)=={'full','metadata','score_kind','score_dtype'},'Exact arm cutoff contract required')
        need(cutoff['score_kind']==score_kind and cutoff['score_dtype']=='float32','Wrong arm or persisted score precision cutoff')
        seed_indices=np.flatnonzero(values['seed']==seed)
        decision=witness_predicates(arm,score_kind,**{key:values[key][seed_indices] for key in ('full_logits','metadata_logits','marginal_logits','outcome','score_available',
            'actual_full_query','actual_full_frame','actual_full_no_evidence','flipped_full_query','flipped_metadata_frame','flipped_metadata_no_evidence')},full_cutoff=cutoff['full'],metadata_cutoff=cutoff['metadata'])
        row_pass[seed_indices]=decision['passed'];passed_capture={task:{0:[],1:[]} for task in tasks}
        for task in tasks:
            for outcome in (0,1):
                for capture in captures:
                    local=np.flatnonzero((values['task'][seed_indices]==task)&(values['outcome'][seed_indices]==outcome)&(values['capture'][seed_indices]==capture))
                    # Canonical source order fixes numerical aggregation order.
                    local=local[np.argsort(values['global_row'][seed_indices[local]],kind='stable')]
                    common=local[values['input_available'][seed_indices[local]]]
                    count=len(common);full_mean=_stable_mean(decision['full_nll'][common]) if count else None
                    meta_mean=_stable_mean(decision['metadata_nll'][common]) if count else None
                    advantage=None if not count else meta_mean-full_mean
                    competent=bool(count and advantage>MARGIN);witnesses=local[decision['passed'][local]]
                    score_count=int(values['score_available'][seed_indices[local]].sum());reasons=[]
                    if not len(local):reasons.append('absent_declared_outcome_capture')
                    if not count:reasons.append('no_common_available_contexts')
                    if not score_count:reasons.append('no_score_available_contexts')
                    if not competent:reasons.append('no_full_NLL_advantage_gt1e-6')
                    if not len(witnesses):reasons.append('no_context_crossing_witness')
                    passed=competent and bool(len(witnesses))
                    if passed:passed_capture[task][outcome].append(capture)
                    reports.append(dict(seed=seed,task=task,outcome=outcome,capture=capture,contexts=len(local),common_input_available=count,
                        score_available=score_count,unavailable_input=len(local)-count,
                        full_mean_NLL=full_mean,metadata_mean_NLL=meta_mean,metadata_minus_full_NLL=advantage,competent=competent,
                        witness_count=len(witnesses),witness_global_rows=[int(row) for row in values['global_row'][seed_indices[witnesses]]],
                        predicate_failure_counts={key:int((~flag[local]).sum()) for key,flag in decision['predicates'].items()},passed=passed,reasons=reasons))
        passing_tasks[str(seed)]=[task for task in tasks if all(len(passed_capture[task][outcome])>=2 for outcome in (0,1))]
    intersection=set(tasks)
    for seed in SEEDS:intersection&=set(passing_tasks[str(seed)])
    return dict(arm=arm,score_kind=score_kind,score_dtype='float32',passed=bool(intersection),common_tasks=sorted(intersection),
        passing_tasks_by_seed=passing_tasks,strata=reports,row_witness_mask=row_pass,declared_tasks=list(tasks),declared_captures=list(captures),
        strata_denominator=len(SEEDS)*len(tasks)*2*len(captures),declared_contexts_per_seed=len(expected),test_permission=False,
        scope='In-sample binary capability only; no family coverage, authenticated dependence, attack recall or actual test release')


def assess_all_arms(evidence_by_arm,tasks,captures,expected_contexts,cutoffs_by_arm):
    need(set(evidence_by_arm)==set(ARMS) and set(cutoffs_by_arm)==set(ARMS),'All three declared arms required; no candidate/control substitution')
    tasks,captures,expected_contexts=tuple(tasks),tuple(captures),tuple(expected_contexts)
    results={arm:assess_arm(arm,KINDS[arm],evidence_by_arm[arm],tasks,captures,expected_contexts,cutoffs_by_arm[arm]) for arm in ARMS}
    return dict(arms=results,candidate='P1S1',candidate_gate_passed=results['P1S1']['passed'],test_permission=False,
        controls_can_replace_candidate=False)
