"""Invented stdlib only; no actualarrays/raw/models."""
from io import BytesIO
from copy import deepcopy
import struct
from joint_byte_contingency import selected_arrays,saved_mask,finish,histogram,observe,need,reconcile_selected


def npy(dtype,shape,data):
    h=repr(dict(descr=dtype,fortran_order=False,shape=shape)).encode()+b'\n'
    return b'\x93NUMPY\x01\x00'+len(h).to_bytes(2,'little')+h+data


def run():
    values=list(range(256));n=258
    def streams():
        return dict(can_id=BytesIO(npy('<u4',(n,),struct.pack('<'+'I'*n,*([1255]*256+[208,1255])))),
            source_row=BytesIO(npy('<i8',(n,),struct.pack('<'+'q'*n,*range(n)))),
            payload=BytesIO(npy('|u1',(n,8),b''.join(bytes([0]*5+[v]+[0]*2) for v in values+[255,255]))),
            dlc=BytesIO(npy('|u1',(n,),bytes([8]*257+[5]))))
    r=selected_arrays(streams(),capture='invented',rows=n,raw_rows=n)
    need(r['codes256']==[1]*256 and r['matching_rows']==257 and r['geometry_absent_rows']==1,'All256/unrelatedquery/shortDLC')
    need(all(x['cells00_01_10_11']==[64]*4 for x in r['pairs28']) and r['bit_marginals']==[[128,128]]*8,'All28pairmarginals')
    raw=b''.join(struct.pack('<IBBBB',v,v,0,0,144) for v in values)+struct.pack('<IBBBB',256,255,0,15,128)
    mask=saved_mask(BytesIO(raw),capture='invented',cohort='cal2',rows=257,raw_rows=257)
    need(mask['codes256']==r['codes256'] and mask['geometry_absent_rows']==1,'Savedmask wholebytehist versus selectedarray')
    rejects=0
    def bad(fn):
        nonlocal rejects
        try:fn()
        except (ValueError,SyntaxError):rejects+=1
        else:raise AssertionError('Malformedinput accepted')
    for kind in ('dtype','shape','truncate','trailing','order'):
        a=streams()
        if kind=='dtype':a['can_id']=BytesIO(npy('<i4',(n,),bytes(4*n)))
        if kind=='shape':a['dlc']=BytesIO(npy('|u1',(n+1,),bytes(n)))
        if kind=='truncate':a['payload']=BytesIO(a['payload'].getvalue()[:-1])
        if kind=='trailing':a['dlc']=BytesIO(a['dlc'].getvalue()+b'x')
        if kind=='order':a['source_row']=BytesIO(npy('<i8',(n,),struct.pack('<'+'q'*n,*([0]*n))))
        bad(lambda:selected_arrays(a,capture='invented',rows=n,raw_rows=n))
    # Exact originalpopulation1792, sourceidentity7roles, all8percap taskcounts.
    reports=[]
    for i in range(7):
        h=histogram(str(i),'selected_fit7')
        for v in values:observe(h,v,dlc=8,source_row=v)
        reports.append(finish(h))
    tasks=[dict(can_id=1255,bit=40+b,per_capture=[[128,128]]*7,zeros=896,ones=896,count=1792) for b in range(8)]
    reconcile_selected(reports,tasks,tuple(str(i) for i in range(7)))
    broken=deepcopy(tasks);broken[0]['per_capture'][0]=[127,129]
    bad(lambda:reconcile_selected(reports,broken,tuple(str(i) for i in range(7))))
    return dict(passed=True,all_codes=256,all_pairs=28,rejections=rejects,actual_inputs_read=False)
