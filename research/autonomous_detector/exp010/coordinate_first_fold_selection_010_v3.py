"""First whole benign fold 010 integration, no I/O or ownership authority.

Output-domain optimism can reject a class, never select/pass it. Surviving
classes undergo complete nested selected fitting/fullraw heldout scoring. No
reference/cut/validation rows enter selection. Source owner later performs those
three disjoint stages using the returned preselected paired model tuple.
"""
from dataclasses import dataclass
import math
from coordinate_model_selection_010_v3 import SearchEngine
from coordinate_paired_forward_010_v2 import IndexModelScorer,score_countset
from coordinate_fold_stream_010 import SourceBatch
from wire_partition_selection_010_v2 import CAPTURES
from wire_coordinate_context_010 import PARTITIONS
from joint_field_residual_010_v3 import need

FIRST_FIT=CAPTURES[3:]


def _coverage_pass(report):
    return (report['active_bits']>0 and report['frames']>0 and
        100*report['covered_bits']>=95*report['active_bits'] and
        100*report['fully_covered_frames']>=95*report['frames'])


def structural_screen(provider):
    """Full four inner heldouts, each outside its three fitting-role domains."""
    result={}
    for partition in PARTITIONS:
        captures=[]
        for heldout in FIRST_FIT:
            train=tuple(c for c in FIRST_FIT if c!=heldout)
            report=dict(provider.structural_output_bound(partition,train,heldout))
            need(report['capture']==heldout and report['model_fitroles']==train and report['partition']==partition and report['optimistic_upper_bound_only'] is True,'Exact structural population/roles/class/optimistic provenance')
            for name in ('active_bits','potentially_supported_bits','frames','potentially_fully_covered_frames'):
                need(type(report[name]) is int and report[name]>=0,'Exact full-population optimistic counts')
            need(report['potentially_supported_bits']<=report['active_bits'] and report['potentially_fully_covered_frames']<=report['frames'],'Optimistic count conservation')
            possible=(report['active_bits']>0 and report['frames']>0 and
                100*report['potentially_supported_bits']>=95*report['active_bits'] and
                100*report['potentially_fully_covered_frames']>=95*report['frames'])
            captures.append(dict(capture=heldout,model_fitroles=train,possible=possible,counts=report))
        result[partition]=dict(possible=all(r['possible'] for r in captures),captures=tuple(captures),optimistic_only=True)
    return result


def _score_class(np,provider,models,partition,heldout,model_roles,*,log_ndtr,check):
    """Additive canonical tuple loss + separate exact source-order frame union."""
    additive=[]
    provider.select_capture(heldout)
    for route in models:
        check();counts=provider.countset(route.target,route.parents,heldout,model_roles)
        report=score_countset(np,route,counts,log_ndtr=log_ndtr,check=check)
        additive.append((route.target.key,report))
    with provider.capture_scope(heldout):
        index=provider.active_index;scorer=IndexModelScorer(np,index,models,partition,log_ndtr=log_ndtr)
        coveredbits=activebits=frames=fullycovered=actualunknownbits=0
        for start in range(0,len(index.raw),512):
            check();batch=SourceBatch(heldout,start,min(512,len(index.raw)-start),index)
            for packet in scorer(batch):
                frames+=1;activebits+=8*packet.dlc;actualunknownbits+=packet.unknown_mask.bit_count()
                mask=0
                for block in packet.blocks:
                    if block.qualified:mask|=block.physical_mask
                coveredbits+=mask.bit_count()
                fullycovered+=int(not packet.empty and packet.unknown_mask==0 and mask==(1<<(8*packet.dlc))-1)
    need(activebits==provider.capture_active_bits(heldout),'Complete raw-frame active-bit conservation')
    native=math.fsum(report['native']['total_nll'] for key,report in sorted(additive))
    bit=math.fsum(report['bit']['total_nll'] for key,report in sorted(additive))
    # Known head countsets do not contain UNKNOWN-ID bits. They have no selected
    # observations: Jeffreys(.5,.5) both arms, and never qualify. Retain their
    # diagnostic mass explicitly in both complete all-active-bit loss totals.
    knownbits=sum(report['active_bits'] for key,report in additive)
    need(knownbits==activebits-actualunknownbits,'Independent source packet unknown masks account for EXACT known head countset opportunities')
    unknownbits=actualunknownbits;shared_unknown=unknownbits*math.log(2.)
    native+=shared_unknown;bit+=shared_unknown
    coverage=dict(active_bits=activebits,covered_bits=coveredbits,frames=frames,fully_covered_frames=fullycovered)
    return dict(capture=heldout,model_fitroles=model_roles,native_total_nll=native,bit_total_nll=bit,native_nll_per_bit=native/activebits,bit_nll_per_bit=bit/activebits,gain_per_bit=(bit-native)/activebits,unknown_active_bits=unknownbits,coverage=coverage,coverage_pass=_coverage_pass(coverage),head_reports=tuple(additive))


def first_fold(np,provider,*,log_ndtr,check=lambda:None):
    """ONE complete prospective outer fold; no worker or runtime authorization.

    If all class output-support upperbounds fail, legitimate REJECT occurs here
    before fitting. On positive path search is complete; resource owner MUST
    forecast/admit its cost, never treat the early-exit estimate as full runtime.
    """
    need(tuple(provider.bindings)==FIRST_FIT,'Only canonical four first-fold fitting captures')
    provider.prepare_summaries();bounds=structural_screen(provider)
    eligible=tuple(partition for partition in PARTITIONS if bounds[partition]['possible'])
    if not eligible:return dict(status='REJECT_ALL_CLASSES_OUTPUT_SUPPORT_UPPERBOUND',structural_bounds=bounds,models=(),selected_class=None,no_reference_cut_validation_reads=True)
    engine=SearchEngine(np,provider,log_ndtr=log_ndtr,check=check);classes=[]
    for partition in eligible:
        inner_models={c:[] for c in FIRST_FIT};choices=[]
        # Query-outer retains compatible sibling fit-result cache reuse. Full raw
        # index work inside search remains heldout-outer for candidate batches.
        for query in provider.vocabulary:
            for heldout in FIRST_FIT:
                train=tuple(c for c in FIRST_FIT if c!=heldout)
                for field in provider.fields(query,partition):
                    check();choice=engine.select_head(field,partition,train)
                    inner_models[heldout].append(choice.paired)
                    choices.append(dict(heldout=heldout,head=field.key,policy=choice.policy,eligible=choice.eligible,objective=choice.objective,ranked_parents=choice.ranked_parents))
        reports=[]
        for heldout in FIRST_FIT:
            train=tuple(c for c in FIRST_FIT if c!=heldout)
            reports.append(_score_class(np,provider,tuple(inner_models[heldout]),partition,heldout,train,log_ndtr=log_ndtr,check=check))
        classes.append(dict(partition=partition,reports=tuple(reports),eligible=all(report['coverage_pass'] for report in reports),equal_capture_gain=math.fsum(report['gain_per_bit'] for report in reports)/len(reports),choices=tuple(choices)))
    passing=[record for record in classes if record['eligible']]
    if not passing:return dict(status='REJECT_ALL_CLASSES_ACTUAL_INNER_COVERAGE',structural_bounds=bounds,class_reports=tuple(classes),models=(),selected_class=None,no_reference_cut_validation_reads=True)
    winner=min(passing,key=lambda record:(-record['equal_capture_gain'],PARTITIONS.index(record['partition'])))
    partition=winner['partition'];models=[];finalchoices=[]
    for query in provider.vocabulary:
        for field in provider.fields(query,partition):
            check();choice=engine.select_head(field,partition,FIRST_FIT);models.append(choice.paired)
            finalchoices.append(dict(head=field.key,policy=choice.policy,eligible=choice.eligible,objective=choice.objective,ranked_parents=choice.ranked_parents))
    return dict(status='PRESELECTED_AWAIT_DISJOINT_BENIGN_SCREEN',structural_bounds=bounds,class_reports=tuple(classes),selected_class=partition,models=tuple(models),final_choices=tuple(finalchoices),no_reference_cut_validation_reads=True,reference_role=CAPTURES[2],cut_role=CAPTURES[1],validation_role=CAPTURES[0])
