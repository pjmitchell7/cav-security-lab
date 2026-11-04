"""Complete saved011 known-head table, exact F64 repr, no inference or I/O authority."""
import hashlib,math
from audit_predictive_transport_math_011_v2 import FIT,PARTITIONS
HEADER=('partition','heldout','query','target_start','target_width','group','parent_query','parent_start','parent_width','fit_available','reason','selected_rows','matched_rows','opportunities','active_bits','prediction_available','unavailable_1','unavailable_2','unavailable_3','null_native_nll','context_native_nll','context_bits_nll')
GROUPS=('full','range_only_failure')
REASONS=('INSUFFICIENT_MATCHED_CAPTURE_ROWS','INVALID_FITTING_NORMALIZATION','PAIRED_FIT_REJECTED_NO_ALTERNATE_PARENT','MATCHED_DIAGNOSTIC_FIT_ONLY')
ROW_MAX=264;EXPECTED_HEADS=10176;EXPECTED_ROWS=20352
TABLE_MAX=ROW_MAX*EXPECTED_ROWS+len(('\t'.join(HEADER)+'\n').encode('ascii'))

def need(ok,message):
    if not ok:raise ValueError(message)

def coordinate(field):
    start=min(field.bits);width=len(field.bits)
    need(not field.signed and field.kind!='uncertain' and width in (8,16) and tuple(sorted(field.bits))==tuple(range(start,start+width)) and 0<=start<=63 and type(field.query) is int and 0<=field.query<=0x1fffffff,'Explicit contiguous fixed wire coordinate, not physical signal meaning')
    return field.query,start,width

def rows(partition,heldout,record):
    need(partition in PARTITIONS and heldout in FIT,'Canonical table class/heldout')
    model=record['model'];field=record['field'];need(model.target==field and model.reason in REASONS and type(model.fit_available) is bool,'Exact model/head and availability reason')
    query,start,width=coordinate(field);parent=('NA','NA','NA') if model.parent is None else tuple(str(x) for x in coordinate(model.parent))
    need(type(model.selected_rows) is int and type(model.matched_rows) is int and 0<=model.matched_rows<=model.selected_rows<=768,'Selected/matched row counts')
    result=[]
    for group in GROUPS:
        g=record['losses']['groups'][group];n=g['opportunities'];counts=(n,g['active_bits'],g['prediction_available'],*(g['unavailable_by_reason'][str(i)] for i in (1,2,3)))
        need(all(type(value) is int and value>=0 for value in counts) and n<=283402 and counts[1]==n*width and counts[2]+sum(counts[3:])==n,'Exact table physical-bit/head-opportunity units')
        losses=tuple(g['total_nll'][arm] for arm in ('null_native','context_native','context_bits'))
        need(all(type(v) in (float,int) and math.isfinite(v) and v>=0 for v in losses),'Finite proper saved NLL totals')
        strings=tuple(repr(float(v)) for v in losses);need(all(len(v)<=24 for v in strings),'Unrounded F64 repr byte bound')
        values=(partition,heldout,str(query),str(start),str(width),group,*parent,'1' if model.fit_available else '0',model.reason,str(model.selected_rows),str(model.matched_rows),*(str(v) for v in counts),*strings)
        need(len(values)==len(HEADER),'Exact table columns');line=('\t'.join(values)+'\n').encode('ascii');need(len(line)<=ROW_MAX,'Proven264B whole-row bound, no truncation');result.append(line)
    return tuple(result)

def write_table(stream,entries,*,check=lambda:None,expected_heads=EXPECTED_HEADS):
    digest=hashlib.sha256();count=size=0;seen=set();header=('\t'.join(HEADER)+'\n').encode('ascii')
    need(stream.write(header)==len(header),'Complete table header');digest.update(header);size+=len(header)
    for partition,heldout,record in entries:
        key=(partition,heldout,*coordinate(record['field']));need(key not in seen,'Every declared known head exactly once');seen.add(key)
        for line in rows(partition,heldout,record):
            need(stream.write(line)==len(line),'Complete immutable table row');digest.update(line);size+=len(line);count+=1
            if count%128==0:stream.flush();check()
    need(len(seen)==expected_heads and count==2*expected_heads and size<=TABLE_MAX,'Complete all-head/full+range table, no top-k/subset')
    return dict(rows=count,known_heads=len(seen),bytes=size,sha256=digest.hexdigest(),columns=HEADER,row_max_bytes=ROW_MAX,absolute_table_max_bytes=TABLE_MAX,units='opportunities/prediction_available/unavailable are head-frame counts; active_bits=target_width*opportunities; NLL totals are natural-log F64 full sums; coordinates observational wire intervals; NAparent all3fields',unknown_contribution='Unknown frames/bits excluded from known-head rows and remain explicit in AUDIT capture aggregates',unavailable_reason_codebook={'1':'model unavailable','2':'missing or stale context','3':'input-only numerical representation guard'})
