"""Invented differential against the accepted sequential codec, all wire views."""
from dataclasses import replace
from coordinate_causal_index_010 import build_index,coordinate_values
from coordinate_raw_stream_010 import RAW_DTYPE
from wire_coordinate_context_010 import CaptureContext,WireFrame,active_fields,PARTITIONS


def run(np):
    vocabulary=(256,257,258);raw=np.zeros(203,dtype=np.dtype(RAW_DTYPE))
    clock=0.;context=CaptureContext(vocabulary,'invented');snapshots=[]
    for row in range(len(raw)):
        if row and row%37==0:clock+=1.2
        elif row%7:clock+=.01
        query=999 if row%11==0 else vocabulary[row%3];dlc=row%9
        payload=tuple((row*17+byte*29)%256 for byte in range(8))
        raw[row]['timestamp']=clock;raw[row]['can_id']=query;raw[row]['dlc']=dlc;raw[row]['payload']=payload
        snapshots.append(context.observe(WireFrame('invented',row,clock,query,dlc,payload)))
    raw.flags.writeable=False;index=build_index(np,raw,vocabulary,capture='invented')
    assert index.unknown_rows==sum(s.current.query==999 for s in snapshots)
    checks=0
    for target_query in vocabulary+(999,):
        rows=np.flatnonzero(raw['can_id']==target_query)
        for partition in PARTITIONS:
            for parent_query in vocabulary:
                union={f.key:f for dlc in range(9) for f in active_fields(parent_query,partition,dlc)}
                for field in union.values():
                    actual=coordinate_values(np,index,target_query,rows,field,partition)
                    for j,row in enumerate(rows):
                        snapshot=snapshots[int(row)]
                        frame=snapshot.current if parent_query==target_query else snapshot.latest.get(parent_query)
                        present=frame is not None and any(f.key==field.key and f.bits==field.bits for f in active_fields(parent_query,partition,frame.dlc))
                        value=field.extract(frame.payload,frame.dlc) if present else -1
                        usable=snapshot.known and present and snapshot.current.timestamp-frame.timestamp<=1.
                        assert int(actual['values'][j])==value
                        assert int(actual['latest_rows'][j])==(frame.source_row if frame is not None else -1)
                        assert bool(actual['usable'][j])==usable
                        checks+=1
    poison=raw.copy();poison['label']=255;poison['dt_bus']=np.nan;poison['dt_id']=np.inf;poison.flags.writeable=False
    changed=build_index(np,poison,vocabulary,capture='invented')
    assert np.array_equal(index.times,changed.times) and np.array_equal(index.epochs,changed.epochs)
    assert all(np.array_equal(index.rows_by_query[q],changed.rows_by_query[q]) for q in vocabulary)
    def reject(fn):
        try:fn()
        except ValueError:return
        raise AssertionError('Expected invalid causal input rejection')
    reject(lambda:build_index(np,raw.copy(),vocabulary,capture='invented'))
    bad=raw.copy();bad['timestamp'][3]=-1.;bad.flags.writeable=False
    reject(lambda:build_index(np,bad,vocabulary,capture='invented'))
    bad=raw.copy();bad['dlc'][3]=9;bad.flags.writeable=False
    reject(lambda:build_index(np,bad,vocabulary,capture='invented'))
    rows=index.rows_by_query[256];field=active_fields(257,'BYTE',8)[0]
    reject(lambda:coordinate_values(np,index,256,rows[::-1],field,'BYTE'))
    reject(lambda:coordinate_values(np,index,256,rows,replace(field,kind='uncertain'),'BYTE'))
    return dict(passed=True,invented_only=True,rows=203,differential_coordinate_checks=checks,
                partitions=3,rejections=5,label_delta_poison_ignored=True,
                scope='Invented scalar-codec differential only; no real input/model/throughput or role certification')
