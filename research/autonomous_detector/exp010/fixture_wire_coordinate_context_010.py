"""Invented codec/context differential fixtures; no actual sources or model fit."""
from wire_coordinate_context_010 import (PARTITIONS,WireFrame,CaptureContext,partition_fields,
    active_fields,snapshot_from_cache)
from joint_field_residual_010_v3 import FieldSpec,MechanicsError

def reject(call):
    try:call()
    except MechanicsError:return
    raise AssertionError('Expected rejected source/interface input')

def scalar(payload,dlc,partition):
    if partition=='BYTE':return [(8, payload[b]) for b in range(dlc)]
    result=[]
    for b in range(0,dlc,2):
        if b+1==dlc:result.append((8,payload[b]))
        else:result.append((16,payload[b]+256*payload[b+1] if partition=='WORD_LE' else 256*payload[b]+payload[b+1]))
    return result

def values(snapshot,partition):return [(len(f.bits),value) for f,value in snapshot.encoded_current(partition)['values']]

def run():
    checks=0
    for value in range(256):
        payload=tuple((value+17*j)%256 for j in range(8))
        for dlc in range(9):
            snap=CaptureContext((1,),'invented').observe(WireFrame('invented',0,0.,1,dlc,payload))
            for partition in PARTITIONS:
                actual=snap.encoded_current(partition)
                assert values(snap,partition)==scalar(payload,dlc,partition)
                assert actual['active_bit_count']==8*dlc
                assert sum(f.mask for f,_ in actual['values'])==(1<<(8*dlc))-1
                fields=partition_fields(1,partition,dlc)
                assert sum(f.mask for f in fields)==2**64-1
                assert actual['warning']==(dlc==0)
                checks+=1
    for payload in ((255,0,0,1,255,255,128,0),(0,1,1,0,0,0,0,128)):
        snapshot=CaptureContext((1,),'carry').observe(WireFrame('carry',0,0.,1,8,payload))
        for partition in PARTITIONS:assert values(snapshot,partition)==scalar(payload,8,partition)
    # Current companions only; target and alias masks precede all extraction.
    c=CaptureContext((1,2),'poison')
    c.observe(WireFrame('poison',0,0.,1,8,(255,)*8))
    c.observe(WireFrame('poison',1,.1,2,8,(10,20,30,40,50,60,70,80)))
    current=c.observe(WireFrame('poison',2,.1,1,8,(127,128,129,130,131,132,133,134)))
    assert 1 not in current.latest
    byte=active_fields(1,'BYTE',8);external=active_fields(2,'BYTE',8)
    view=current.parent_context('BYTE',byte[0])
    good=view.observations((byte[1],external[0]));assert good['complete']
    assert good['observations'][byte[1].key].source_row==2 and good['observations'][external[0].key].source_row==1
    assert good['observations'][byte[1].key].payload[1]==128
    assert view.observations((byte[0],))['reasons'][byte[0].key]=='TARGET_OR_ALIAS_MASKED'
    alias=active_fields(1,'WORD_LE',8)[0]
    assert current.parent_context('BYTE',byte[0],(alias,)).observations((byte[1],))['reasons'][byte[1].key]=='TARGET_OR_ALIAS_MASKED'
    assert current.parent_context('BYTE',byte[0],(alias,)).observations((byte[2],))['complete']
    # Poison own history, unused lag/label keys and target byte do not change companion.
    mapping=dict(source_row=0,timestamp=0.,can_id=1,dlc=8,payload=(0,128,129,130,131,132,133,134),label=object(),lag_payload=object(),history_payload=object())
    poisoned=CaptureContext((1,2),'poison').observe(WireFrame.from_mapping('poison',mapping))
    before=poisoned.parent_context('BYTE',byte[0]).observations((byte[1],))
    mapping['payload']=(255,128,129,130,131,132,133,134)
    after=CaptureContext((1,2),'poison').observe(WireFrame.from_mapping('poison',mapping)).parent_context('BYTE',byte[0]).observations((byte[1],))
    assert before['observations'][byte[1].key].payload[1]==after['observations'][byte[1].key].payload[1]==128
    # Saved snapshot cannot observe later state mutation/future records.
    c.observe(WireFrame('poison',3,.2,2,8,(99,)*8))
    assert current.parent_context('BYTE',byte[0]).observations((external[0],))['observations'][external[0].key].payload[0]==10
    # Exactly1s is eligible; >1s bus gap resets; ties preserve source ordinal past.
    c=CaptureContext((1,2),'clock');c.observe(WireFrame('clock',0,0.,2,8,(7,)*8))
    exactly=c.observe(WireFrame('clock',1,1.,1,8,(0,)*8))
    assert exactly.parent_context('BYTE',byte[0]).observations((external[0],))['complete']
    reset=c.observe(WireFrame('clock',2,2.0000001,1,8,(0,)*8))
    assert reset.parent_context('BYTE',byte[0]).observations((external[0],))['reasons'][external[0].key]=='MISSING_EXTERNAL_CONTEXT'
    c=CaptureContext((1,2),'stale');c.observe(WireFrame('stale',0,0.,2,8,(7,)*8));c.observe(WireFrame('stale',1,.6,1,8,(0,)*8))
    stale=c.observe(WireFrame('stale',2,1.1,1,8,(0,)*8))
    assert stale.parent_context('BYTE',byte[0]).observations((external[0],))['reasons'][external[0].key]=='STALE_EXTERNAL_CONTEXT'
    # Odd DLC creates a distinct8bit last head; no fabricated second byte.
    odd=CaptureContext((1,2),'odd').observe(WireFrame('odd',0,0.,1,3,(1,2,3,255,255,255,255,255)))
    assert values(odd,'WORD_LE')==[(16,513),(8,3)]
    reject(lambda:odd.parent_context('WORD_LE',active_fields(1,'WORD_LE',4)[1]))
    # Whole invented raw sequence, chunk invariance and accepted-cache interface parity.
    vocabulary=tuple(range(106));frames=[];times=[];t=0.
    for i in range(1091):
        if i and i%17:t+=.001
        if i==650:t+=2.
        query=999 if i in (7,512,1089) else i%3
        frame=WireFrame('raw',i,t,query,8 if i in (0,650) else i%9,tuple((i+19*j)%256 for j in range(8)))
        frames.append(frame);times.append(t)
    def replay(size):
        builder=CaptureContext(vocabulary,'raw');result=[];assert builder.consume(())==()
        for start in range(0,len(frames),size):result.extend(builder.consume(tuple(frames[start:start+size])))
        assert builder.next_row==1091 and builder.unknown_frames==3
        return result
    original=replay(512)
    for size in (1,127,511):
        other=replay(size)
        for left,right in zip(original,other):
            assert left.current==right.current and dict(left.latest)==dict(right.latest)
            for partition in PARTITIONS:assert left.encoded_current(partition)==right.encoded_current(partition)
    selected=(0,1,17,127,513,650,651,1090)
    for index in selected:
        raw=original[index];frame=raw.current;code=vocabulary.index(frame.query);queries=vocabulary[:code]+vocabulary[code+1:]
        record=dict(source_row=index,query_code=code,capture_code=0,payload=frame.payload,dlc=frame.dlc,external_ref=[],external_dlc=[],external_payload=[],own_lags=object(),label=object())
        for query in queries:
            prior=raw.latest.get(query)
            record['external_ref'].append([prior.source_row if prior else -1,object()])
            record['external_dlc'].append([prior.dlc if prior else object(),object()])
            record['external_payload'].append([prior.payload if prior else object(),object()])
        cached=snapshot_from_cache(record,vocabulary,times,'raw',0)
        assert cached.current==raw.current and dict(cached.latest)==dict(raw.latest)
        for partition in PARTITIONS:
            assert cached.encoded_current(partition)==raw.encoded_current(partition)
            fields=active_fields(frame.query,partition,frame.dlc)
            if fields:
                candidates=fields[1:3]
                assert cached.parent_context(partition,fields[0]).observations(candidates)==raw.parent_context(partition,fields[0]).observations(candidates)
        reject(lambda:snapshot_from_cache(record,vocabulary,times,'raw',1))
        bad=dict(record,external_ref=[list(x) for x in record['external_ref']]);bad['external_ref'][0][0]=index
        reject(lambda:snapshot_from_cache(bad,vocabulary,times,'raw',0))
    unknown=original[7].encoded_current('BYTE');assert not unknown['known'] and unknown['warning'] and unknown['active_bit_count']==56
    invalid=CaptureContext((1,),'bad')
    reject(lambda:invalid.observe(WireFrame('bad',1,0.,1,8,(0,)*8)))
    reject(lambda:WireFrame('bad',0,0.,1,9,(0,)*8))
    reject(lambda:WireFrame('bad',0,float('nan'),1,8,(0,)*8))
    reject(lambda:CaptureContext((1,),'a').observe(WireFrame('b',0,0.,1,8,(0,)*8)))
    reject(lambda:current.parent_context('BYTE',byte[0]).observations((byte[1],byte[2],byte[3])))
    return dict(passed=True,coordinate_checks=checks,invented_raw_rows=1091,partitions=PARTITIONS,DLCs=list(range(9)),chunk_plans=[1,127,511,512],cache_selected_rows=len(selected),no_actual_sources=True,no_fit=True,no_physical_decoding=True)
