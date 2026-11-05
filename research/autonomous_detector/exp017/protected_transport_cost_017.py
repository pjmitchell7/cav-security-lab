"""One RAM-invented shape/cost qualification, not data or predictive evidence.

This measures known maximum dimensions, not worst possible value-dependent
optimizer iterations. No I/O, numerical imports, root grant or auto launcher.
"""
import gc
import hashlib
import time
from fixture_protected_transport_017_v2 import Field
from protected_transport_fit_017 import choose_shortlist,choose_inner,fit_final,score_batch
from protected_grouping_017_v2 import compress,reduce,MAX_ROWS

def run(np,*,log_ndtr,check=lambda:None):
    timings={}
    def measure(name,call):
        check();wall=time.monotonic();cpu=time.process_time();answer=call();check()
        timings[name]=dict(wall_seconds=time.monotonic()-wall,cpu_seconds=time.process_time()-cpu)
        return answer
    roles=('synthetic_a','synthetic_b','synthetic_c');n=768;k=848
    row=np.arange(n,dtype=np.int64)[:,None];column=np.arange(k,dtype=np.int64)[None,:]
    raw=((row*(2*column+3)+row*row*(2*column+1)+17*column)%65521).astype(np.int64)
    a=(np.arange(n,dtype=np.int64)%16);b=(np.arange(n,dtype=np.int64)//16)%16
    raw[:,0]=a;raw[:,1]=b
    target=1024+257*a+113*b
    identities=tuple((roles[i//256],i%256) for i in range(n))
    candidates=tuple(Field(100+j,tuple(range(16))) for j in range(k))
    view=dict(target=Field(7,tuple(range(16))),candidates=candidates,identities=identities,
              target_codes=tuple(int(v) for v in target),parent_codes=tuple(tuple(int(v) for v in values) for values in raw))
    rank=measure('shortlist_768_by_848',lambda:choose_shortlist(np,view,roles,check=check))
    if len(rank['shortlist'])!=4:raise ValueError('Invented max-shape shortlist did not exercise four inputs')
    choice=measure('selected_inner_all_policies',lambda:choose_inner(np,view,roles,rank['shortlist'],dict.fromkeys(roles,256*64),log_ndtr=log_ndtr,check=check))
    if choice['reason']!='SELECTED_INNER_ONLY' or len(choice['records'])!=10 or not all(r['valid'] for r in choice['records']):
        raise ValueError('Invented max-shape selection did not exercise ten policies')
    # A supplied policy isolates maximum-dimensional model/score work from
    # whichever data-dependent policy the preceding selection happens to pick.
    # This is not a learned-policy claim, and no comparison can advance a model.
    model=measure('final_word_native_and_16bit_logistic',lambda:fit_final(np,view,roles,(0,1,2,3),dict(single=(2,),pair=(0,1)),check=check))
    if not model.fit_available:raise ValueError('Invented max-shape final model failed; cost qualification unverified')
    policies=len(choice['records']);valid_policies=sum(bool(r['valid']) for r in choice['records'])
    selected_outcomes=sum(p['rows'] for r in choice['records'] for p in r['captures'])
    del raw,row,column,a,b,target,view,rank,choice,identities,candidates
    gc.collect();check()
    ordinal=np.arange(MAX_ROWS,dtype=np.int64)
    y=(ordinal*13)%65536
    context=np.column_stack((ordinal%65536,ordinal//65536,(ordinal*17)%65536,(ordinal//17)%65536)).astype(np.int64,copy=False)
    eligibility=np.full(MAX_ROWS,15,dtype=np.int64);novelty=ordinal%8
    group=measure('group_283402_unique_four_context_rows',lambda:compress(np,y,context,eligibility,novelty,width=16,parent_widths=(16,)*4,
        source_rows_sha256=hashlib.sha256(b'invented017-cost-ordinal-0-through-283401').hexdigest()))
    if len(group.keys)!=MAX_ROWS:raise ValueError('Invented grouping did not reach maximum unique-key count')
    del ordinal,y,context,eligibility,novelty
    gc.collect();check()
    callback=lambda y,x,complete:score_batch(np,model,y,x,complete,log_ndtr=log_ndtr)
    reduced=measure('all_five_arm_grouped_word_loss',lambda:reduce(np,group,callback,check=check))
    full=reduced['groups']['full']
    if full['opportunities']!=MAX_ROWS or full['prediction_available']!=MAX_ROWS:
        raise ValueError('Invented maximum model path did not score every input through candidate PMFs')
    return dict(passed=True,synthetic_only=True,actual_data_or_model_read=False,selected_rows=768,candidate_columns=848,
        selected_policies=policies,selected_valid_policies=valid_policies,inner_observed_outcomes=selected_outcomes,
        target_width=16,scored_unique_rows=MAX_ROWS,scored_original_rows=full['opportunities'],prediction_available=full['prediction_available'],
        stages=timings,scope='Shape/cost observation only, not a worst-value optimizer bound, whole-job runtime forecast, predictive gain, detector or actual-data admission.')
