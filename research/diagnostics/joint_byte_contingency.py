"""013 complete byte contingency, stdlib streaming only. No I/O authority.
All256 codes/all28 pairs; geometry absent is separate, never padded state0.
"""
import ast
import struct
from itertools import combinations

PAIRS=tuple(combinations(range(8),2))


def need(ok,message):
    if not ok:raise ValueError(message)


def header(stream,dtype,shape):
    need(stream.read(6)==b'\x93NUMPY','NPY magic')
    version=stream.read(2);need(version in (b'\x01\x00',b'\x02\x00',b'\x03\x00'),'Explicit NPYversion')
    width=2 if version==b'\x01\x00' else 4;raw=stream.read(width);need(len(raw)==width,'Header length bytes')
    n=int.from_bytes(raw,'little');need(0<n<=65536,'Bounded header')
    text=stream.read(n);need(len(text)==n,'Complete header')
    d=ast.literal_eval(text.decode('utf8' if version==b'\x03\x00' else 'latin1'))
    need(type(d) is dict and set(d)=={'descr','fortran_order','shape'} and d['descr']==dtype
         and d['fortran_order'] is False and d['shape']==shape,'Literal dtype/Corder/shape')


def histogram(capture,cohort):
    return dict(capture=capture,cohort=cohort,matching_rows=0,observed_byte_rows=0,geometry_absent_rows=0,
                codes256=[0]*256,status256=[0]*256,dlc9=[0]*9,selected_source_coordinates=[])


def observe(result,value,*,dlc=None,status=None,source_row=None):
    result['matching_rows']+=1
    if dlc is not None:
        need(type(dlc) is int and 0<=dlc<=8,'DLC0..8');result['dlc9'][dlc]+=1
        active=dlc>=6
    else:
        need(type(status) is int and 0<=status<=255 and status&128 and not status&1,'Knowncoolant statuscodec')
        result['status256'][status]+=1;active=bool(status&16)
    if active:
        need(type(value) is int and 0<=value<=255,'Observed unsigned nativebyte')
        result['codes256'][value]+=1;result['observed_byte_rows']+=1
    else:result['geometry_absent_rows']+=1
    if source_row is not None:result['selected_source_coordinates'].append([source_row,value if active else None,dlc])


def finish(result):
    h=result['codes256'];need(sum(h)==result['observed_byte_rows'] and sum(h)+result['geometry_absent_rows']==result['matching_rows'],'Allopportunities conserved')
    result['bit_marginals']=[[sum(n for v,n in enumerate(h) if not(v>>b&1)),sum(n for v,n in enumerate(h) if v>>b&1)] for b in range(8)]
    result['pairs28']=[dict(physical_bits=[40+a,40+b],cells00_01_10_11=[sum(n for v,n in enumerate(h) if ((v>>a&1)*2+(v>>b&1))==cell) for cell in range(4)]) for a,b in PAIRS]
    for pair in result['pairs28']:
        a,b=(v-40 for v in pair['physical_bits']);c=pair['cells00_01_10_11']
        need(sum(c)==sum(h) and [c[0]+c[1],c[2]+c[3]]==result['bit_marginals'][a]
             and [c[0]+c[2],c[1]+c[3]]==result['bit_marginals'][b],'Everypair/marginal conservation')
    return result


def selected_arrays(streams,*,capture,rows,raw_rows,check=lambda:None):
    need(type(rows) is int and rows>0 and type(raw_rows) is int and raw_rows>=rows,'Bounded declared sourceextent')
    need(set(streams)=={'can_id','source_row','payload','dlc'},'Exactlyfour scalararrays')
    for name,dtype,shape in (('can_id','<u4',(rows,)),('source_row','<i8',(rows,)),('payload','|u1',(rows,8)),('dlc','|u1',(rows,))):header(streams[name],dtype,shape)
    result=histogram(capture,'selected_fit7');last=-1
    for i in range(rows):
        if i%128==0:check()
        values={k:f.read(n) for k,f,n in ((k,streams[k],n) for k,n in (('can_id',4),('source_row',8),('payload',8),('dlc',1)))}
        need(all(len(values[k])==n for k,n in (('can_id',4),('source_row',8),('payload',8),('dlc',1))),'Complete scalarrow')
        query=struct.unpack('<I',values['can_id'])[0];row=struct.unpack('<q',values['source_row'])[0];dlc=values['dlc'][0]
        need(last<row<raw_rows and 0<=dlc<=8,'Allselected sourceorder/range/DLC including nonmatchingquery');last=row
        if query==1255:observe(result,values['payload'][5],dlc=dlc,source_row=row)
    need(all(not f.read(1) for f in streams.values()),'No undeclared/trailing arraybytes');check()
    return finish(result)


def saved_mask(stream,*,capture,cohort,rows,raw_rows,check=lambda:None):
    need(cohort in ('cal2','clean3') and type(rows) is int and rows>=0,'Complete saved benigncohort')
    result=histogram(capture,cohort);last=-1
    for i in range(rows):
        if i%128==0:check()
        raw=stream.read(8);need(len(raw)==8,'Complete8Bmask');row,state,cross,unresolved,status=struct.unpack('<IBBBB',raw)
        need(last<row<raw_rows and cross<16 and unresolved<16 and not cross&unresolved,'Savedsource order/masks');last=row
        observe(result,state,status=status)
    need(not stream.read(1),'No undeclared matchingopportunities');check();return finish(result)


def reconcile_selected(reports,tasks,capture_order):
    need(tuple(r['capture'] for r in reports)==tuple(capture_order) and len(reports)==7,'Canonical7selectedcaptures')
    need(sum(r['matching_rows'] for r in reports)==1792,'Exactoriginalq1255selectedpopulation')
    selected={t['bit']:t for t in tasks if t['can_id']==1255 and 40<=t['bit']<48}
    need(set(selected)==set(range(40,48)),'All8accepted physicalbit tasks')
    for b in range(8):
        task=selected[40+b];actual=[r['bit_marginals'][b] for r in reports]
        need(actual==task['per_capture'] and [sum(v[k] for v in actual) for k in range(2)]==[task['zeros'],task['ones']]
             and task['count']==task['zeros']+task['ones'],'Exact selected per-capture/pooled8bitlineage')


def summarize(reports):
    need(len(reports)==12 and [sum(r['cohort']==c for r in reports) for c in ('selected_fit7','cal2','clean3')]==[7,2,3],'Complete7+2+3cohorts')
    pooled={c:[sum(r['codes256'][v] for r in reports if r['cohort']==c) for v in range(256)] for c in ('selected_fit7','cal2','clean3')}
    fit=pooled['selected_fit7'];cal=pooled['cal2']
    exposures=[dict(capture=r['capture'],cohort=r['cohort'],observed_rows=r['observed_byte_rows'],
        absent_in_selected_fit=sum(n for v,n in enumerate(r['codes256']) if fit[v]==0),
        absent_in_cal=sum(n for v,n in enumerate(r['codes256']) if cal[v]==0)) for r in reports]
    return dict(reports=reports,pooled_codes256=pooled,descriptive_exposures=exposures,
        scope='Jointcounts only. Selectedfit absence is NOTfullrawfit absence; no physical/causal/performance/health/architectureclaim.',
        goal_complete=False,new_execution_permission=False)
