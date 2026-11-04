"""Bounded exact-F64 query evidence codec; deterministic gzip JSON, no I/O.

Parent rankings/provenance are preserved as canonical SHA256 digests, not huge
statistic tables. Completed losses and full TransportFit parameters roundtrip.
No pickle, executable deserialization, optimizer state or execution authority.
"""
import base64,gzip,hashlib,io,json,math,struct
from dataclasses import asdict,is_dataclass
from collections.abc import Mapping
from predictive_transport_fit_011 import TransportFit
from predictive_transport_capture_011 import GROUPS
from predictive_transport_reduce_011 import ARMS
from coordinate_parent_rank_011 import need
from wire_partition_selection_010_v2 import CAPTURES
FIT=CAPTURES[3:];SCHEMA='can011-completed-query-packed-v1'
FIT_REASONS=('INSUFFICIENT_MATCHED_CAPTURE_ROWS','INVALID_FITTING_NORMALIZATION','PAIRED_FIT_REJECTED_NO_ALTERNATE_PARENT','MATCHED_DIAGNOSTIC_FIT_ONLY')
RANK_REASONS=('NO_TARGET_ROWS_OR_CANDIDATES','NO_ELIGIBLE_PARENT','EXACT_FIT_ONLY_CORRELATION')
HEADER=struct.Struct('<BBHH3HHhHHBB');GROUP=struct.Struct('<6I3d')
MAX_JSON=65536;MAX_GZIP=MAX_JSON+128

def plain(value):
    if is_dataclass(value):return plain(asdict(value))
    if isinstance(value,Mapping):return {str(k):plain(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [plain(v) for v in value]
    need(value is None or type(value) in (str,int,float,bool),'Nonexecuting JSON scalar')
    if type(value) is float:need(math.isfinite(value),'Finite JSON value')
    return value

def digest(value):return hashlib.sha256(json.dumps(plain(value),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def _sha(value):
    need(type(value) is str and len(value)==64 and all(c in '0123456789abcdef' for c in value),'Exact SHA256');return bytes.fromhex(value)
def _hex(value):return value.hex()
def _inventory(provider,partition):return tuple(field for query in provider.vocabulary for field in provider.fields(query,partition))

def _pack(record,inventory):
    model=record['model'];loss=record['losses'];rank=record['parent_selection'];proof=record.get('population_provenance');width=len(model.target.bits)
    need(proof is not None or record.get('population_provenance_sha256') is not None,'Explicit complete provenance or authenticated digest')
    ranksha=rank.get('reports_sha256') or digest(rank['reports']);proofsha=record.get('population_provenance_sha256') or digest(proof)
    if model.selected_rows==0 and loss['rows']==0:
        need(model.parent is None and not model.fit_available and model.matched_rows==0 and model.prior_probabilities==(.5,)*width and model.parent_mean==0. and model.parent_scale==1. and not model.null_native and not model.context_native and not model.context_bits and all(group['opportunities']==group['active_bits']==group['prediction_available']==0 and all(n==0 for n in group['unavailable_by_reason'].values()) and all(value==0 for value in group['total_nll'].values()) for group in loss['groups'].values()),'Exact empty-head shortcut only')
        return b'\0'+_sha(proofsha)
    parent=65535 if model.parent is None else inventory.index(model.parent)
    eligible=rank.get('eligible_count',sum(bool(r['eligible']) for r in rank.get('reports',())))
    reports=rank.get('report_count',len(rank.get('reports',())))
    selected=-1 if rank['selected_index'] is None else rank['selected_index']
    counts=tuple(n for capture,n in model.matched_capture_counts)
    need(len(counts)==3 and sum(counts)==model.matched_rows and all(0<=n<=256 for n in counts) and 0<=model.matched_rows<=model.selected_rows<=768,'Model selected/matched census')
    out=bytearray(HEADER.pack(1,int(model.fit_available),model.selected_rows,model.matched_rows,*counts,parent,selected,reports,eligible,FIT_REASONS.index(model.reason),RANK_REASONS.index(rank['reason'])))
    for value in (model.selected_identity_sha256,model.matched_identity_sha256,ranksha,loss['population_sha256'],proofsha):out.extend(_sha(value))
    floats=list(model.prior_probabilities)+[model.parent_mean,model.parent_scale]
    need(len(model.prior_probabilities)==width and all(0<p<1 for p in model.prior_probabilities),'Proper selected prior')
    if model.fit_available:
        a,w,sigma=model.null_native;need(not w,'NULL intercept model');floats.extend((a,sigma))
        if model.parent is not None:
            a,w,sigma=model.context_native;need(len(w)==1,'One chosen parent');floats.extend((a,w[0],sigma))
        else:need(model.context_native==model.null_native,'Matched NULL context shares exact fit')
        intercepts,weights=model.context_bits;need(len(intercepts)==len(weights)==width and all(len(row)==int(model.parent is not None) for row in weights),'Matched bit dimensions')
        floats.extend(intercepts)
        if model.parent is not None:floats.extend(row[0] for row in weights)
    else:need(not model.null_native and not model.context_native and not model.context_bits,'Rejected fit has no retained partial fit')
    need(all(math.isfinite(value) for value in floats),'Finite fitted parameter vector');out.extend(struct.pack('<'+'d'*len(floats),*floats))
    for name in GROUPS:
        g=loss['groups'][name];counts=(g['opportunities'],g['active_bits'],g['prediction_available'],*(g['unavailable_by_reason'][str(i)] for i in (1,2,3)))
        need(all(type(n) is int and 0<=n<2**32 for n in counts) and counts[1]==counts[0]*width and counts[2]+sum(counts[3:])==counts[0],'Exact group population conservation')
        values=tuple(g['total_nll'][arm] for arm in ARMS);need(all(math.isfinite(v) and v>=0 for v in values),'Finite proper losses');out.extend(GROUP.pack(*counts,*values))
    return bytes(out)

def _unpack(data,field,heldout,inventory):
    roles=tuple(c for c in FIT if c!=heldout);width=len(field.bits)
    if data[:1]==b'\0':
        need(len(data)==33,'Exact empty record');empty=hashlib.sha256(b'[]').hexdigest()
        model=TransportFit(field,None,roles,0,0,tuple((c,0) for c in roles),empty,empty,(.5,)*width,0.,1.,(),(),(),False,FIT_REASONS[0])
        loss=dict(population_sha256=hashlib.sha256(bytes((width,0))).hexdigest(),rows=0,groups={name:dict(opportunities=0,active_bits=0,prediction_available=0,unavailable_by_reason={str(i):0 for i in (1,2,3)},total_nll={arm:0. for arm in ARMS}) for name in GROUPS},operational_evidence_certified=False,temporal_geometry_preserved=False)
        rank=dict(selected_index=None,reason=RANK_REASONS[0],reports_sha256=digest(()),report_count=0,eligible_count=0,target_rows=0)
        return dict(field=field,model=model,parent_selection=rank,losses=loss,population_provenance_sha256=_hex(data[1:]))
    need(len(data)>=HEADER.size+160+288,'Complete bounded record');h=HEADER.unpack_from(data);tag,available,selected,matched,*tail=h;capcounts=tuple(tail[:3]);parentid,rankat,nreports,neligible,fitreason,rankreason=tail[3:]
    need(tag==1 and available in (0,1) and fitreason<len(FIT_REASONS) and rankreason<len(RANK_REASONS) and 0<=matched<=selected<=768 and sum(capcounts)==matched and all(n<=256 for n in capcounts) and neligible<=nreports<=848 and -1<=rankat<848,'Exact model record bounds')
    parent=None if parentid==65535 else inventory[parentid] if parentid<len(inventory) else None
    need(parentid==65535 or parent is not None,'Known physical parent index')
    need((parent is None)==(rankat==-1),'Chosen parent and ranking summary agree')
    need(parent is None or parent.query!=field.query or not(parent.mask&field.mask),'Target absent from chosen parent')
    at=HEADER.size;hashes=tuple(_hex(data[at+32*i:at+32*(i+1)]) for i in range(5));at+=160
    count=width+2+(2+(3 if parent is not None else 0)+width*(2 if parent is not None else 1) if available else 0)
    need(len(data)==at+8*count+6*GROUP.size,'Exact record length');f=struct.unpack_from('<'+'d'*count,data,at);at+=8*count
    need(all(math.isfinite(v) for v in f) and all(0<p<1 for p in f[:width]),'Finite proper model parameters');prior=f[:width];mean,scale=f[width:width+2];cursor=width+2
    null=context=bits=()
    if available:
        null=(f[cursor],(),f[cursor+1]);cursor+=2
        if parent is None:context=null
        else:context=(f[cursor],(f[cursor+1],),f[cursor+2]);cursor+=3
        intercepts=tuple(f[cursor:cursor+width]);cursor+=width
        weights=tuple((f[cursor+i],) for i in range(width)) if parent is not None else tuple(() for i in range(width));bits=(intercepts,weights)
    model=TransportFit(field,parent,roles,selected,matched,tuple(zip(roles,capcounts)),hashes[0],hashes[1],tuple(prior),mean,scale,null,context,bits,bool(available),FIT_REASONS[fitreason])
    groups={}
    for name in GROUPS:
        g=GROUP.unpack_from(data,at);at+=GROUP.size;op,bitsn,pred,r1,r2,r3,*nll=g
        need(bitsn==op*width and pred+r1+r2+r3==op and all(math.isfinite(v) and v>=0 for v in nll),'Decoded count/loss conservation')
        groups[name]=dict(opportunities=op,active_bits=bitsn,prediction_available=pred,unavailable_by_reason=dict(zip(('1','2','3'),(r1,r2,r3))),total_nll=dict(zip(ARMS,nll)))
    rows=groups['full']['opportunities'];need(sum(groups[g]['opportunities'] for g in ('count_floor_failure','range_only_failure','old_optimistic_pass'))==rows,'Decoded stratum partition')
    loss=dict(population_sha256=hashes[3],rows=rows,groups=groups,operational_evidence_certified=False,temporal_geometry_preserved=False)
    rank=dict(selected_index=None if rankat<0 else rankat,reason=RANK_REASONS[rankreason],reports_sha256=hashes[2],report_count=nreports,eligible_count=neligible,target_rows=selected)
    return dict(field=field,model=model,parent_selection=rank,losses=loss,population_provenance_sha256=hashes[4])


def dumps(provider,partition,query,records,*,binding_sha256):
    _sha(binding_sha256);inventory=_inventory(provider,partition);fields=provider.fields(query,partition)
    need(tuple(row['capture'] for row in records)==FIT,'Complete canonical four-heldout query')
    packed=[]
    for row in records:
        need(tuple(row['fitroles'])==tuple(c for c in FIT if c!=row['capture']) and tuple(r['field'] for r in row['records'])==fields,'Exact complete query heads/roles')
        for record in row['records']:need(record['model'].target==record['field'] and record['model'].fitroles==tuple(row['fitroles']),'Model bound to exact field and fitting roles')
        packed.append([base64.b64encode(_pack(r,inventory)).decode('ascii') for r in row['records']])
    document=dict(s=SCHEMA,p=partition,q=query,b=binding_sha256,r=packed)
    raw=json.dumps(document,separators=(',',':'),allow_nan=False).encode();need(len(raw)<=MAX_JSON,'Bounded query JSON')
    stream=io.BytesIO()
    with gzip.GzipFile(filename='',mode='wb',fileobj=stream,mtime=0,compresslevel=6) as z:z.write(raw)
    payload=stream.getvalue();need(len(payload)<=MAX_GZIP and len(payload)<=len(raw)+64,'Bounded query gzip overhead');return payload,dict(sha256=hashlib.sha256(payload).hexdigest(),json_bytes=len(raw),payload_bytes=len(payload))


def loads(provider,payload,*,expected_sha256,partition,query,binding_sha256):
    _sha(expected_sha256);_sha(binding_sha256);need(type(payload) is bytes and len(payload)<=MAX_GZIP and hashlib.sha256(payload).hexdigest()==expected_sha256,'Exact externally authenticated payload')
    with gzip.GzipFile(fileobj=io.BytesIO(payload),mode='rb') as z:raw=z.read(MAX_JSON+1)
    need(len(raw)<=MAX_JSON,'Bounded nonexecuting JSON');doc=json.loads(raw,parse_constant=lambda x:(_ for _ in ()).throw(ValueError('NonfiniteJSON')))
    need(set(doc)=={'s','p','q','b','r'} and doc['s']==SCHEMA and doc['p']==partition and doc['q']==query and doc['b']==binding_sha256 and len(doc['r'])==4,'Exact source-bound query document')
    fields=provider.fields(query,partition);inventory=_inventory(provider,partition);result=[]
    for heldout,items in zip(FIT,doc['r']):
        need(type(items) is list and len(items)==len(fields),'Complete fixed field inventory')
        records=tuple(_unpack(base64.b64decode(encoded,validate=True),field,heldout,inventory) for encoded,field in zip(items,fields))
        result.append(dict(capture=heldout,fitroles=tuple(c for c in FIT if c!=heldout),records=records))
    return tuple(result)
