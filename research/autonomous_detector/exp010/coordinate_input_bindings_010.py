"""Pure metadata binding helpers; no source I/O or numerical package import.

Owner authenticates JSON/TSV bytes and all canonical paths in the admitted phase.
Only fitting full/selected census columns are interpreted; clean/reference tail
columns are ignored, never used as model evidence or input selection.
"""
import csv
import io
import struct
from pathlib import Path
from coordinate_cache_rows_010 import array_header, CACHE_DTYPE


def need(ok,message):
    if not ok:raise ValueError(message)


def parse_state_census(text,vocabulary,capture_order):
    need(type(text) is str and type(vocabulary) is tuple and type(capture_order) is tuple and len(capture_order)==7, 'Authenticated complete census text/vocab/order')
    reader=csv.DictReader(io.StringIO(text),delimiter='	')
    columns=tuple(c+'_full' for c in capture_order)+tuple(c+'_selected' for c in capture_order)
    need(reader.fieldnames is not None and all(c in reader.fieldnames for c in ('query','bit','state')+columns), 'Exact fitting count columns')
    states={};selected0={c:{q:0 for q in vocabulary} for c in capture_order}
    for row in reader:
        query,bit,state=(int(row[k]) for k in ('query','bit','state'));key=(query,bit,state)
        need(query in vocabulary and 0<=bit<64 and state in (0,1) and key not in states, 'Unique complete known physical-bit/state')
        full=tuple(int(row[c+'_full']) for c in capture_order)
        selected=tuple(int(row[c+'_selected']) for c in capture_order)
        need(all(n>=0 for n in full+selected) and all(s<=f for s,f in zip(selected,full)), 'Nonnegative subset count provenance')
        states[key]=full
        if bit==0:
            for c,n in zip(capture_order,selected):selected0[c][query]+=n
    need(len(states)==len(vocabulary)*64*2, 'ALL known bit/state rows, no subset')
    return states,{c:tuple((q,counts[q]) for q in vocabulary) for c,counts in selected0.items()}


def selected_counts_from_census(entry,counts):
    """Valid only when EVERY selected row contributes active bit0 exactlyonce.

    Equality with accepted selected_rows proves no uncovered DLC0 row remains.
    Otherwise caller scans cache metadata INSIDE admitted whole-fold job.
    """
    need(type(counts) is tuple and all(type(q) is int and type(n) is int and 0<=n<=256 for q,n in counts), 'Known <=256 query counts')
    need(sum(n for q,n in counts)==entry['selected_rows'], 'Census bit0 cannot close complete selection; use phase-owned cache metadata scan')
    return counts


def scan_cache_query_counts(stream,*,selected_rows,raw_rows,capture_code,vocabulary,check=lambda:None):
    """Fallback: decode ONLY source/query/capture metadata, no payload/DLC.

    Supplied stream/hash/provenance is owner-authenticated. No separate pilot or
    feature cache; use inside whole-fold input-binding stage and exhaust exactly.
    """
    need(type(selected_rows) is int and selected_rows>0 and type(raw_rows) is int and raw_rows>=selected_rows, 'Exact complete counts')
    array_header(stream,CACHE_DTYPE,(selected_rows,),2750)
    counts=[0]*len(vocabulary);last=-1
    for i in range(selected_rows):
        if i%128==0:check()
        prefix=stream.read(10);need(len(prefix)==10,'Complete source-row/query metadata')
        source,code=struct.unpack('<qH',prefix)
        stream.seek(9,1) # skip current payload8 + DLC1, decode neither
        capture=stream.read(1);need(len(capture)==1 and capture[0]==capture_code,'Exact original capture binding')
        need(last<source<raw_rows and 0<=code<len(vocabulary),'Complete ordered known selection identity')
        last=source;counts[code]+=1;need(counts[code]<=256,'Immutable perquery limit')
        stream.seek(2730,1) # skip external observation payloads/refs
    check();need(sum(counts)==selected_rows,'All selected records accounted')
    return tuple(zip(vocabulary,counts))


def build_inputs(provider_module,loader_module,parent,query_counts):
    """Authenticated parent JSON + exact complete count vectors -> typed bindings.

    Parent/child completion SHA and actual byte authentication remain owner jobs.
    This function never opens raw/cache/time files or trusts context-derivedcounts.
    """
    vocabulary=tuple(parent['vocabulary']);entries={e['capture']:e for e in parent['captures']}
    need(tuple(parent['capture_order'])[-4:]==provider_module.FIRST_FIT,'Canonical first-fold fitting four')
    result=[]
    for capture in provider_module.FIRST_FIT:
        entry=entries[capture];counts=selected_counts_from_census(entry,query_counts[capture])
        need(tuple(q for q,n in counts)==vocabulary,'Full canonical106(or declared) query count vector')
        arrays=entry['arrays'];cache=arrays['cache.npy'];times=arrays['timestamps.npy']
        need(cache['shape']==[entry['selected_rows']] and times['shape']==[entry['raw_rows']], 'Exact input extent metadata')
        binding=provider_module.CaptureBinding(capture,entry['capture_code'],entry['raw_rows'],entry['raw_sha256'],cache['sha256'],times['sha256'],entry['selected_rows'],counts)
        result.append(loader_module.InputPaths(binding,Path(entry['raw_path']),Path(cache['path']),Path(times['path'])))
    return vocabulary,tuple(result)
