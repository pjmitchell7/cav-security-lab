"""Query-wise exact first-fold execution; no filesystem or resume authority.

A checkpoint callback receives a COMPLETE four-heldout query/class record. Owner
must atomically hash-bind records and separately authorize any explicit restore.
No inner paired model survives its query; loss ordering and all frame counts are
identical to the whole-class controller's canonical physical-head reductions.
"""
import math
from dataclasses import asdict
from coordinate_first_fold_selection_010_v3 import FIRST_FIT,structural_screen,_coverage_pass
from coordinate_model_selection_010_v4 import SearchEngine
from coordinate_paired_forward_010_v2 import evaluate_batch,score_countset
from coordinate_causal_index_010 import coordinate_values
from wire_partition_selection_010_v2 import CAPTURES
from wire_coordinate_context_010 import PARTITIONS
from joint_field_residual_010_v3 import need


def _query_score(np,provider,models,partition,heldout,train,query,*,log_ndtr,check):
    reports=[];provider.select_capture(heldout)
    for route in models:
        check();counts=provider.countset(route.target,route.parents,heldout,train)
        result=score_countset(np,route,counts,log_ndtr=log_ndtr,check=check)
        reports.append((route.target.key,result))
    with provider.capture_scope(heldout):
        index=provider.active_index;rows=index.rows_by_query[query]
        masks=np.zeros(len(rows),dtype=np.uint64)
        for route in models:
            for start in range(0,len(rows),8192):
                check();part=rows[start:start+8192]
                current=coordinate_values(np,index,query,part,route.target,partition);which=np.flatnonzero(current['usable'])
                if not len(which):continue
                chosen=part[which];values=current['values'][which];columns=[];usable=np.ones(len(which),dtype=np.bool_)
                for parent in route.parents:
                    context=coordinate_values(np,index,query,chosen,parent,partition);columns.append(context['values']);usable &= context['usable']
                x=np.column_stack(columns) if columns else np.empty((len(which),0),dtype=np.int64)
                evaluated=evaluate_batch(np,route,values,x,usable,log_ndtr=log_ndtr)
                good=which[evaluated['qualified']]+start
                need(not bool(np.any((masks[good]&np.uint64(route.target.mask))!=0)),'Disjoint qualified physical head masks')
                masks[good]|=np.uint64(route.target.mask)
        dlc=index.raw['dlc'][rows];active=8*int(np.sum(dlc,dtype=np.int64))
        bytecounts=np.asarray([int(v).bit_count() for v in range(256)],dtype=np.uint8)
        covered=int(np.sum(bytecounts[masks.view(np.uint8)],dtype=np.int64))
        allmask=np.asarray([(1<<(8*int(d)))-1 for d in dlc],dtype=np.uint64)
        complete=int(np.sum((dlc>0)&(masks==allmask),dtype=np.int64));frames=len(rows)
    need(sum(report['active_bits'] for head,report in reports)==active,'ALL known query head countset opportunities equal independent raw DLC bits')
    return dict(capture=heldout,model_fitroles=train,query=query,active_bits=active,covered_bits=covered,frames=frames,fully_covered_frames=complete,head_reports=tuple(sorted(reports)))


def _unknown(np,provider,heldout,check):
    with provider.capture_scope(heldout):
        index=provider.active_index;rows=bits=0
        for first in range(0,len(index.raw),65536):
            check();raw=index.raw[first:first+65536];unknown=~np.isin(raw['can_id'],index.vocabulary)
            rows+=int(np.sum(unknown,dtype=np.int64));bits+=8*int(np.sum(raw['dlc'][unknown],dtype=np.int64))
        need(rows==index.unknown_rows,'Independent unknown query frame conservation')
        return dict(frames=rows,active_bits=bits,total_frames=len(index.raw),total_active_bits=provider.capture_active_bits(heldout))


def _validate_record(record,partition,query,provider):
    need(record['partition']==partition and record['query']==query and record['complete'] is True,'Exact complete query/class record')
    need(tuple(item['capture'] for item in record['reports'])==FIRST_FIT,'ALL four heldout captures, canonical order')
    expected=tuple(sorted(field.key for field in provider.fields(query,partition)))
    for report in record['reports']:
        heldout=report['capture'];need(tuple(report['model_fitroles'])==tuple(c for c in FIRST_FIT if c!=heldout) and report['query']==query,'Checkpoint disjoint child fitting roles')
        need(tuple(tuple(head) for head,result in report['head_reports'])==expected,'Complete fixed query head inventory')
        for name in ('active_bits','covered_bits','frames','fully_covered_frames'):need(type(report[name]) is int and report[name]>=0,'Exact checkpoint query populations')
        need(report['covered_bits']<=report['active_bits'] and report['fully_covered_frames']<=report['frames'],'Checkpoint count bounds')
    proofs=record['selected_proofs']
    need(len(proofs)==len(expected)*len(FIRST_FIT),'Every query model source identity proof')
    for heldout in FIRST_FIT:
        subset=[proof for proof in proofs if proof['heldout']==heldout]
        need(tuple(sorted(tuple(proof['head']) for proof in subset))==expected,'Exact source proof head inventory')
        for proof in subset:
            digest=proof['selected_identity_sha256']
            need(tuple(proof['model_fitroles'])==tuple(c for c in FIRST_FIT if c!=heldout) and type(digest) is str and len(digest)==64 and all(c in '0123456789abcdef' for c in digest) and type(proof['selected_rows']) is int and 0<=proof['selected_rows']<=768,'Selected model role/count/hash proof')
    # File/protocol/source/producer/phase/previous-commit hashes are NOT inferred
    # here. They are mandatory external owner checks before supplying a restore.


def first_fold_querywise(np,provider,*,log_ndtr,check=lambda:None,checkpoint=lambda kind,partition,query,record:None,restored=None,final_restored=None):
    need(tuple(provider.bindings)==FIRST_FIT,'Canonical first four fitting roles')
    provider.prepare_summaries();bounds=structural_screen(provider)
    eligible=tuple(p for p in PARTITIONS if bounds[p]['possible'])
    if not eligible:return dict(status='REJECT_ALL_CLASSES_OUTPUT_SUPPORT_UPPERBOUND',structural_bounds=bounds,models=(),selected_class=None,no_reference_cut_validation_reads=True)
    restored={} if restored is None else restored
    final_restored={} if final_restored is None else final_restored
    need(type(final_restored) is dict and all(type(key) is int and key in provider.vocabulary for key in final_restored),'Explicit owner-authenticated final query map ONLY')
    need(type(restored) is dict and all(type(key) is tuple and len(key)==2 and key[0] in eligible and key[1] in provider.vocabulary for key in restored),'Explicit owner-authenticated query restore map ONLY')
    engine=SearchEngine(np,provider,log_ndtr=log_ndtr,check=check);classes=[]
    unknown={capture:_unknown(np,provider,capture,check) for capture in FIRST_FIT}
    for partition in eligible:
        query_records=[]
        for query in provider.vocabulary:
            key=(partition,query)
            if key in restored:
                record=restored[key];_validate_record(record,partition,query,provider)
            else:
                reports=[];proofs=[];choices=[]
                for heldout in FIRST_FIT:
                    train=tuple(c for c in FIRST_FIT if c!=heldout);models=[]
                    for field in provider.fields(query,partition):
                        check();choice=engine.select_head(field,partition,train);models.append(choice.paired)
                        choices.append(dict(heldout=heldout,head=field.key,policy=asdict(choice.policy),eligible=choice.eligible,objective=choice.objective,ranked_parents=choice.ranked_parents))
                        proofs.append(dict(heldout=heldout,head=field.key,model_fitroles=train,selected_identity_sha256=choice.paired.source_identity_sha256,selected_rows=choice.paired.selected_rows))
                    reports.append(_query_score(np,provider,tuple(models),partition,heldout,train,query,log_ndtr=log_ndtr,check=check))
                    # models becomes unreachable at the next heldout iteration.
                record=dict(partition=partition,query=query,complete=True,reports=tuple(reports),choices=tuple(choices),selected_proofs=tuple(proofs))
                _validate_record(record,partition,query,provider);checkpoint('inner_query',partition,query,record)
            query_records.append(record)
        captures=[]
        for heldout in FIRST_FIT:
            pieces=[next(report for report in record['reports'] if report['capture']==heldout) for record in query_records]
            u=unknown[heldout];active=sum(report['active_bits'] for report in pieces)+u['active_bits'];frames=sum(report['frames'] for report in pieces)+u['frames']
            need(active==u['total_active_bits'] and frames==u['total_frames'],'Complete query partition plus independently counted unknown frames/bits')
            heads=sorted((tuple(head),result) for report in pieces for head,result in report['head_reports'])
            native=math.fsum(result['native']['total_nll'] for head,result in heads)+u['active_bits']*math.log(2.)
            bit=math.fsum(result['bit']['total_nll'] for head,result in heads)+u['active_bits']*math.log(2.)
            coverage=dict(active_bits=active,covered_bits=sum(report['covered_bits'] for report in pieces),frames=frames,fully_covered_frames=sum(report['fully_covered_frames'] for report in pieces))
            captures.append(dict(capture=heldout,model_fitroles=tuple(c for c in FIRST_FIT if c!=heldout),native_total_nll=native,bit_total_nll=bit,gain_per_bit=(bit-native)/active,coverage=coverage,coverage_pass=_coverage_pass(coverage)))
        classes.append(dict(partition=partition,reports=tuple(captures),eligible=all(report['coverage_pass'] for report in captures),equal_capture_gain=math.fsum(report['gain_per_bit'] for report in captures)/len(captures),query_records=tuple(query_records)))
    passing=[record for record in classes if record['eligible']]
    if not passing:return dict(status='REJECT_ALL_CLASSES_ACTUAL_INNER_COVERAGE',structural_bounds=bounds,class_reports=tuple(classes),models=(),selected_class=None,no_reference_cut_validation_reads=True)
    winner=min(passing,key=lambda record:(-record['equal_capture_gain'],PARTITIONS.index(record['partition'])));partition=winner['partition'];models=[];finalchoices=[]
    for query in provider.vocabulary:
        if query in final_restored:
            record=final_restored[query]
            need(record['partition']==partition and record['query']==query,'Final restore matches selected class/query')
            querymodels=tuple(record['models']);querychoices=tuple(record['choices'])
            expected=provider.fields(query,partition)
            need(tuple(model.target for model in querymodels)==expected,'Canonical complete fixed head/physical field sequence')
            need(tuple(tuple(choice['head']) for choice in querychoices)==tuple(field.key for field in expected),'Canonical complete final choice sequence')
            from coordinate_model_codec_010 import _validate
            for model in querymodels:
                _validate(model)
                need(model.fit_captures==FIRST_FIT and model.selected_rows==model.prior.rows and 0<=model.selected_rows<=1024,'Full four-role selected row/prior identity')
                digest=model.source_identity_sha256
                need(type(digest) is str and len(digest)==64 and all(c in '0123456789abcdef' for c in digest),'Exact selected source identity hash')
            # Codec payload/file/protocol/input/source/release/journal hashes and
            # literal continuation authority are checked by the external owner.
        else:
            querymodels=[];querychoices=[]
            for field in provider.fields(query,partition):
                check();choice=engine.select_head(field,partition,FIRST_FIT);querymodels.append(choice.paired)
                querychoices.append(dict(head=field.key,policy=asdict(choice.policy),eligible=choice.eligible,objective=choice.objective,ranked_parents=choice.ranked_parents))
            checkpoint('final_query',partition,query,dict(partition=partition,query=query,models=tuple(querymodels),choices=tuple(querychoices)))
        models.extend(querymodels);finalchoices.extend(querychoices)
    return dict(status='PRESELECTED_AWAIT_DISJOINT_BENIGN_SCREEN',structural_bounds=bounds,class_reports=tuple(classes),selected_class=partition,models=tuple(models),final_choices=tuple(finalchoices),no_reference_cut_validation_reads=True,reference_role=CAPTURES[2],cut_role=CAPTURES[1],validation_role=CAPTURES[0])
