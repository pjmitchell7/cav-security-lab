"""Invented complete reference/cut/validation stream; no actual source I/O."""
from dataclasses import replace
from types import MappingProxyType
import math
from coordinate_fold_stream_010 import (SourceBatch,Block,FramePacket,collect_reference,stream_capture)


def _reject(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError("Expected strict population/packet rejection")


def _batches(packets, size):
    for start in range(0,len(packets),size):
        part=tuple(packets[start:start+size])
        yield SourceBatch(part[0].capture,start,len(part),part)


def _packets(capture, count, changed=False):
    result=[]
    for row in range(count):
        timestamp=row*.01+(2. if changed and row>=160 else 0.)
        blocks=(Block((1,'b0'),255,float(row%4),float(row%4)+1.,8*math.log(2.),True),
                Block((1,'b1'),65280,.5,1.5,8*math.log(2.),True))
        packet=FramePacket(capture,row,timestamp,1,2,blocks,0,0.,False)
        if changed:
            if row==20:packet=replace(packet,blocks=(blocks[0],replace(blocks[1],qualified=False)))
            if row==50:packet=replace(packet,blocks=(replace(blocks[0],native_nll=100.,bit_nll=100.),blocks[1]))
            if row==80:packet=replace(packet,blocks=(),unknown_mask=65535,unknown_prior_nll=16*math.log(2.))
            if row==100:packet=replace(packet,blocks=(replace(blocks[0],bit_nll=float('nan')),blocks[1]))
            if row==110:packet=replace(packet,blocks=(replace(blocks[0],head=(1,'unknown')),blocks[1]))
            if row==150:packet=replace(packet,dlc=0,blocks=(),empty=True)
        result.append(packet)
    return tuple(result)


def run(np, burden_function):
    specs={(1,'b0'):255,(1,'b1'):65280}
    scorer=lambda batch:batch.data
    ref_packets=_packets('reference',128)
    def reference(arm,packets=ref_packets,size=17):
        return collect_reference(np,specs,_batches(packets,size),scorer,arm=arm,capture=packets[0].capture,
                                 expected_rows=len(packets),max_reference_values=2*len(packets))
    native=reference('native');bit=reference('bit')
    assert native.rows==bit.rows==128
    assert all(r.count==128 for r in native.references.values())
    assert native.references[(1,'b0')].data!=bit.references[(1,'b0')].data
    assert native.identity!=bit.identity
    tests=['separate_compact_exact_reference_arms_all_qualified_examples']
    cut_packets=_packets('cut',128)
    cut_packets=(replace(cut_packets[0],blocks=(),unknown_mask=65535,unknown_prior_nll=16*math.log(2.)),)+cut_packets[1:]
    def cut(ref,size=31,packets=cut_packets):
        return stream_capture(np,specs,_batches(packets,size),scorer,ref,capture=packets[0].capture,
                              expected_rows=len(packets),phase='cut',max_windows=10,burden_function=burden_function)
    native_cut=cut(native);bit_cut=cut(bit)
    assert native_cut['cutoff'].population==3 and native_cut['cutoff'].rank_zero_based==2
    assert bool(np.any(native_cut['windows']['warning'])) # warned validcutwindows are NOTfiltered
    assert not bool(np.any(native_cut['windows']['score_alert'])) # strict equality never crosses
    validation=_packets('validation',256,True)
    observed=[]
    def run_validation(size,ref=native,rule=native_cut['cutoff'],observer=None):
        return stream_capture(np,specs,_batches(validation,size),scorer,ref,capture='validation',
                              expected_rows=256,phase='validation',max_windows=10,burden_function=burden_function,
                              cutoff=rule,observer=observer)
    result=run_validation(7,observer=lambda packet,blocks,frame:observed.append((packet,blocks,frame)))
    replay=run_validation(128)
    for key in result['windows']:
        assert np.array_equal(result['windows'][key],replay['windows'][key])
    assert result['counters']==replay['counters'] and result['burden']==replay['burden']
    w=result['windows'];assert tuple(w['start'])==(0,32,64,96,128,160,192)
    assert tuple(w['valid'])==(True,True,True,True,False,True,True)
    assert w['score_alert'][0] and w['score_alert'][1]
    assert result['counters']['nonfinite_pairs']==1 and result['counters']['model_head_mismatches']==1
    assert result['counters']['unknown_bits']==16 and result['counters']['empty_frames']==1
    assert result['counters']['rows']==256 and not result['frame_predictions_retained']
    assert result['counters']['active_bits']==255*16
    assert all(bool(frame['warning']) for packet,blocks,frame in observed if frame['no_evidence'])
    assert observed[80][2]['no_evidence'] and observed[80][2]['score']==0.
    failed=observed[100][1][0]
    assert not failed['model_qualified'] and failed['native_nll']==failed['bit_nll']==8*math.log(2.)
    assert observed[50][1][0]['head']==(1,'b0') and observed[50][1][0]['physical_mask']==255
    assert 'peak_field_representative' in w and 'peak_bit' not in w
    tests.append('complete_rows_unknown_pairfail_empty_gap_warning_chunk_parity_no_frame_archive')
    # Exact canonical burden against FULL source timestamps: endpoint adapter and
    # continuity preserve union duration / gap-aware one-second episodes.
    timestamps=np.array([packet.timestamp for packet in validation],dtype=np.float64)
    for name,flag in (('score_only',w['score_alert']),('warning_only',w['warning']),('combined',w['combined_alert'])):
        assert result['burden'][name]==burden_function(timestamps,w,flag)
    assert result['burden']['combined']['occupied_seconds']<=result['burden']['combined']['valid_seconds']
    tests.append('canonical_interval_union_and_gap_continuity_burden_reuse')
    bit_result=run_validation(64,ref=bit,rule=bit_cut['cutoff'])
    assert bit_result['counters']['rows']==result['counters']['rows']
    assert bit_result['reference_identity']!=result['reference_identity']
    for count in (63,64):
        short_packets=_packets('short_reference',count)
        short=reference('native',short_packets)
        scored=cut(short)
        assert bool(np.all(scored['windows']['no_evidence']))==(count<64)
        if count<64:assert bool(np.all(scored['windows']['warning'])) and bool(np.all(scored['windows']['combined_alert']))
    mismatch=replace(native,head_specs=MappingProxyType({}))
    missing=cut(mismatch)
    assert bool(np.all(missing['windows']['warning'])) and bool(np.all(missing['windows']['no_evidence']))
    noop=collect_reference(np,{},_batches(ref_packets,64),scorer,arm='native',capture='reference',expected_rows=128,max_reference_values=0)
    noop_cut=stream_capture(np,{},_batches(cut_packets,64),scorer,noop,capture='cut',expected_rows=128,phase='cut',max_windows=10,burden_function=burden_function)
    assert bool(np.all(noop_cut['windows']['warning'])) and bool(np.all(noop_cut['windows']['no_evidence']))
    tests.append('sequential_arms_min64_noop_model_and_reference_layout_mismatch_warning')
    _reject(lambda:collect_reference(np,specs,_batches(ref_packets,64),scorer,arm='native',capture='reference',expected_rows=129,max_reference_values=1000))
    _reject(lambda:collect_reference(np,specs,_batches(ref_packets,64),lambda b:b.data[:-1],arm='native',capture='reference',expected_rows=128,max_reference_values=1000))
    _reject(lambda:collect_reference(np,specs,_batches(ref_packets,64),scorer,arm='native',capture='reference',expected_rows=128,max_reference_values=10))
    bad=(replace(ref_packets[0],blocks=ref_packets[0].blocks[:1]),)
    _reject(lambda:collect_reference(np,specs,_batches(bad,1),scorer,arm='native',capture='reference',expected_rows=1,max_reference_values=10))
    _reject(lambda:run_validation(64,ref=bit,rule=native_cut['cutoff']))
    _reject(lambda:stream_capture(np,specs,_batches(validation,64),scorer,native,capture='validation',expected_rows=256,
                                phase='validation',max_windows=1,burden_function=burden_function,cutoff=native_cut['cutoff']))
    tests.append('population_filtering_allocation_incompletebits_wrongarm_cutoff_rejected')
    return dict(schema='can010-fold-stream-invented-fixture-v1',passed=True,tests=tuple(tests),
                scope='Invented fullcapture stream mechanics only; no actual CAN roles/model qualification or performance')
