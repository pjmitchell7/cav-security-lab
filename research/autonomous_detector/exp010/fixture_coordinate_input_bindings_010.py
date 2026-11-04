"""Invented pure-metadata binding/parser fixtures; no real files or NumPy."""
import csv
import io
import struct
from coordinate_input_bindings_010 import parse_state_census,selected_counts_from_census,scan_cache_query_counts,build_inputs
from coordinate_cache_rows_010 import CACHE_DTYPE
from wire_partition_selection_010_v2 import CAPTURES


def reject(call):
    try:call()
    except ValueError:return
    raise AssertionError('Expected rejected metadata')


def run(provider_module,loader_module):
    vocabulary=(256,257);text=io.StringIO();writer=csv.writer(text,delimiter='	',lineterminator='\n')
    columns=['query','bit','state']+[c+'_full' for c in CAPTURES]+[c+'_selected' for c in CAPTURES]+['ignored_clean_n']
    writer.writerow(columns)
    for query in vocabulary:
        for bit in range(64):
            for state in (0,1):
                full=2 if bit<8 and state==0 else 0
                selected=1 if bit<8 and state==0 else 0
                writer.writerow([query,bit,state]+[full]*7+[selected]*7+['NOT_A_MODEL_INPUT'])
    states,counts=parse_state_census(text.getvalue(),vocabulary,CAPTURES)
    assert len(states)==256 and counts[CAPTURES[3]]==((256,1),(257,1))
    assert selected_counts_from_census(dict(selected_rows=2),counts[CAPTURES[3]])==((256,1),(257,1))
    reject(lambda:selected_counts_from_census(dict(selected_rows=3),counts[CAPTURES[3]]))
    reject(lambda:parse_state_census(text.getvalue()+text.getvalue().splitlines()[1]+'\n',vocabulary,CAPTURES))
    def cache(records):
        header=repr(dict(descr=CACHE_DTYPE,fortran_order=False,shape=(len(records),))).encode('latin1')+b'\n'
        out=io.BytesIO(b'\x93NUMPY\x01\x00'+len(header).to_bytes(2,'little')+header)
        out.seek(0,2)
        for source,query,capture in records:
            record=bytearray([255]*2750) # payload intentionally meaningless
            struct.pack_into('<qH',record,0,source,query);record[19]=capture;out.write(record)
        out.seek(0);return out
    args=dict(selected_rows=2,raw_rows=10,capture_code=3,vocabulary=vocabulary)
    assert scan_cache_query_counts(cache([(2,0,3),(7,1,3)]),**args)==((256,1),(257,1))
    reject(lambda:scan_cache_query_counts(cache([(2,0,4),(7,1,3)]),**args))
    reject(lambda:scan_cache_query_counts(cache([(2,0,3),(2,1,3)]),**args))
    captures=[]
    for ordinal,capture in enumerate(CAPTURES):
        captures.append(dict(capture=capture,capture_code=ordinal,raw_rows=10,selected_rows=2,raw_sha256='a'*64,raw_path='C:/invented/'+capture+'.npy',
                             arrays={'cache.npy':dict(path='C:/invented/'+capture+'.cache.npy',sha256='b'*64,shape=[2]),'timestamps.npy':dict(path='C:/invented/'+capture+'.time.npy',sha256='c'*64,shape=[10])}))
    parent=dict(vocabulary=list(vocabulary),capture_order=list(CAPTURES),captures=captures)
    vocab,inputs=build_inputs(provider_module,loader_module,parent,counts)
    assert vocab==vocabulary and tuple(x.binding.capture for x in inputs)==provider_module.FIRST_FIT
    assert all(x.binding.query_selected_counts==((256,1),(257,1)) for x in inputs)
    return dict(schema='can010-input-binding-metadata-invented-fixture-v1',passed=True,rows=256,
                raw_or_actual_cache_opened=False,numerical_packages_used=False,
                scope='Pure invented metadata shape/count/binding helpers; no actual byte authentication or model authority')
