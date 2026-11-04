"""Invented execution-order/cache differential fixture; no source I/O."""
from dataclasses import replace,asdict
from types import SimpleNamespace
import json
from coordinate_training_inputs_010 import selected_query_rows
from coordinate_query_base_010 import QueryBase
from coordinate_first_fold_provider_010_v2 import FirstFoldProvider,CaptureBinding,RawCapture,FIRST_FIT
from coordinate_raw_stream_010 import RAW_DTYPE
from wire_coordinate_context_010 import CaptureContext,WireFrame
from coordinate_model_selection_010_v3 import SearchEngine as OldEngine
from coordinate_model_selection_010_v4 import SearchEngine as NewEngine,Policy
from coordinate_native_search_010_v6 import compile_native_route,pair_selected
from coordinate_domain_routes_010_v3 import OutputDomain


def _provider(np,variable):
    raws={};snapshots={};bindings=[];states={(1,b,s):[0]*7 for b in range(64) for s in (0,1)};loads=[]
    for ordinal,capture in enumerate(FIRST_FIT,3):
        raw=np.zeros(96,dtype=np.dtype(RAW_DTYPE));context=CaptureContext((1,),capture);saved=[]
        for row in range(96):
            value=95+2*(row%32) if variable else 7
            payload=(value,value if variable else 0,0,0,0,0,0,0);clock=row*.01
            raw[row]['timestamp']=clock;raw[row]['can_id']=1;raw[row]['dlc']=8;raw[row]['payload']=payload
            saved.append(context.observe(WireFrame(capture,row,clock,1,8,payload)))
            for bit in range(64):states[(1,bit,(payload[bit//8]>>(bit%8))&1)][ordinal]+=1
        raw.flags.writeable=False;raws[capture]=raw;snapshots[capture]=tuple(saved)
        bindings.append(CaptureBinding(capture,ordinal,96,str(ordinal)*64,'b'*64,'c'*64,96,((1,96),)))
    def selected(binding,query):loads.append((binding.capture,query));return iter(snapshots[binding.capture])
    def raw(binding):return RawCapture(binding.capture,binding.raw_sha256,raws[binding.capture],lambda:None)
    provider=FirstFoldProvider(np,(1,),tuple(bindings),selected,raw,state_counts={key:tuple(value) for key,value in states.items()},state_census_sha256='d'*64)
    return provider,loads


def run(np,log_ndtr):
    old,oldloads=_provider(np,True);new,newloads=_provider(np,True)
    base_rows=new.selected_view(1,'BYTE',FIRST_FIT);base=QueryBase(base_rows)
    for roles in (FIRST_FIT,FIRST_FIT[:3],FIRST_FIT[1:3]):
        expected=old.selected_view(1,'BYTE',roles)
        for field in old.fields(1,'BYTE'):
            a=expected.for_target(field);b=base.view(field,roles)
            assert a['identities']==b['identities'] and a['target_codes']==b['target_codes'] and a['candidates']==b['candidates']
            assert tuple(tuple(row) for row in a['parent_codes'])==tuple(tuple(row) for row in b['parent_codes'])
            assert b['parent_codes'].base is base_rows.parent_values
    roles=FIRST_FIT[:3];field=old.fields(1,'BYTE')[0]
    before=OldEngine(np,old,log_ndtr=log_ndtr).select_head(field,'BYTE',roles)
    engine=NewEngine(np,new,log_ndtr=log_ndtr);after=engine.select_head(field,'BYTE',roles)
    assert asdict(before.policy)==asdict(after.policy) and before.objective==after.objective and before.ranked_parents==after.ranked_parents and before.paired==after.paired
    stats=engine.execution.query_base.counts();assert stats['base_fingerprints']==1 and stats['projected_full_parent_matrices']==0 and stats['training_signatures']>0
    previous=len(newloads);again=engine.select_head(field,'BYTE',roles)
    assert again.paired==after.paired and len(newloads)==previous # no selected cache replay or parent matrix resealing
    # Full-controller execution-order differential uses predeclared constant
    # models: actual paired count/source-mask reducers, no search outcome stub.
    import coordinate_first_fold_selection_010_v3 as whole
    import coordinate_first_fold_querywise_010_v2 as querywise
    class FixedEngine:
        calls=0
        def __init__(self,np_,provider,**kwargs):self.provider=provider
        def select_head(self,field,partition,roles):
            FixedEngine.calls+=1;view=self.provider.selected_view(1,partition,roles).for_target(field)
            candidate=compile_native_route(np,view,(),roles,'constant',self.provider.output_domains(field,roles))
            paired=pair_selected(np,candidate,view)
            return SimpleNamespace(paired=paired,policy=Policy((),'constant'),eligible=any(leaf.valid for leaf in paired.leaves),objective=0.,ranked_parents=())
    old_engine=whole.SearchEngine;new_engine=querywise.SearchEngine
    try:
        whole.SearchEngine=querywise.SearchEngine=FixedEngine
        a,loads=_provider(np,False);b,loads=_provider(np,False)
        original=whole.first_fold(np,a,log_ndtr=log_ndtr)
        commits={};finals={}
        def checkpoint(kind,partition,query,record):
            if kind=='inner_query':commits[(partition,query)]=record
            if kind=='final_query':finals[query]=record
        revised=querywise.first_fold_querywise(np,b,log_ndtr=log_ndtr,checkpoint=checkpoint)
        assert original['status']==revised['status'] and original['selected_class']==revised['selected_class'] and original['models']==revised['models']
        for left,right in zip(original['class_reports'],revised['class_reports']):
            assert left['partition']==right['partition'] and left['eligible']==right['eligible'] and left['equal_capture_gain']==right['equal_capture_gain']
            for x,y in zip(left['reports'],right['reports']):
                for key in ('native_total_nll','bit_total_nll','gain_per_bit','coverage','coverage_pass'):assert x[key]==y[key]
        assert len(commits)==3
        # Explicit JSON-decoded restore simulates only owner-supplied hash-bound
        # records. No filesystem scan or automatic retry exists in the library.
        restored={key:json.loads(json.dumps(value)) for key,value in commits.items()};c,loads=_provider(np,False)
        before_calls=FixedEngine.calls
        resumed=querywise.first_fold_querywise(np,c,log_ndtr=log_ndtr,restored=restored)
        final_heads=len(revised['models'])
        assert FixedEngine.calls-before_calls==final_heads and resumed['models']==revised['models']
        from coordinate_model_codec_010 import dumps,loads
        decoded={}
        for query,record in finals.items():
            payload,metadata=dumps(record['models'],protocol_sha256='a'*64,source_manifest_sha256='b'*64)
            import hashlib
            models=loads(payload,expected_sha256=hashlib.sha256(payload).hexdigest(),protocol_sha256='a'*64,source_manifest_sha256='b'*64)
            decoded[query]=dict(record,models=models)
        c,unused=_provider(np,False);before_calls=FixedEngine.calls
        finalresume=querywise.first_fold_querywise(np,c,log_ndtr=log_ndtr,restored=restored,final_restored=decoded)
        assert FixedEngine.calls==before_calls and finalresume['selected_class']==revised['selected_class']
        # Codec intentionally omits unused noncategorical state tables. Compare
        # exact serialized inference payload and all inference/source fields.
        assert dumps(finalresume['models'],protocol_sha256='a'*64,source_manifest_sha256='b'*64)==dumps(revised['models'],protocol_sha256='a'*64,source_manifest_sha256='b'*64)
        wrong={q:dict(record,partition='WRONG') for q,record in decoded.items()};c,unused=_provider(np,False)
        try:querywise.first_fold_querywise(np,c,log_ndtr=log_ndtr,restored=restored,final_restored=wrong)
        except ValueError:pass
        else:raise AssertionError('Final restore selected-class mismatch must reject')

        bad=dict(restored);key=next(iter(bad));bad[key]=dict(bad[key],query=999)
        d,loads=_provider(np,False)
        try:querywise.first_fold_querywise(np,d,log_ndtr=log_ndtr,restored=bad)
        except ValueError:pass
        else:raise AssertionError('Wrong query restore provenance must reject')
    finally:whole.SearchEngine=old_engine;querywise.SearchEngine=new_engine
    return dict(passed=True,base_projection_exact=True,variable_head_search_model_exact=True,one_base_no_parent_matrix_copies=True,repeated_head_no_selected_cache_replay=True,querywise_loss_coverage_class_models_exact=True,explicit_checkpoint_restore=True,no_actual_data=True,no_worker_authority=True)
