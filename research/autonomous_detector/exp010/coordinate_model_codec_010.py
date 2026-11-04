"""Bounded selected-paired-model snapshots, JSON/gzip only; no I/O or pickle.

Noncategorical state frequency tables are omitted because selected-model
inference never reads them. Full hulls, priors, parameters and provenance remain.
This format is NOT a native-search optimizer-state checkpoint.
"""
from dataclasses import asdict
import gzip
import hashlib
import io
import json
import math
from joint_field_residual_010_v3 import FieldSpec
from coordinate_domain_routes_010_v3 import OutputDomain,Prior,Leaf,Route,_tree_leaves

SCHEMA='can010-selected-paired-model-json-gzip-v1'
MAX_RAW=64*1024**2
MAX_COMPRESSED=32*1024**2


def need(ok,message):
    if not ok:raise ValueError(message)


def _sha(value):
    return type(value) is str and len(value)==64 and all(c in '0123456789abcdef' for c in value)


def _freeze(value):
    if isinstance(value,list):return tuple(_freeze(x) for x in value)
    if isinstance(value,dict):return {k:_freeze(v) for k,v in value.items()}
    return value


def _field(value):
    need(type(value) is dict and set(value)=={'query','name','bits','signed','kind'},'Exact field schema')
    result=FieldSpec(**_freeze(value))
    need(not result.signed and result.kind!='uncertain' and len(result.bits) in (8,16),'Fixed unsigned active wire coordinate')
    return result


def _validate(route):
    need(type(route) is Route and route.family in ('gaussian','uniform','categorical','constant'),'Selected route type/family')
    need(type(route.fit_captures) is tuple and 2<=len(route.fit_captures)<=7
         and len(set(route.fit_captures))==len(route.fit_captures),'Explicit model fitting captures')
    need(len(route.parents)<=2 and len(route.normalizers)==len(route.parents),'Complete original parent design')
    need(type(route.selected_rows) is int and route.selected_rows>=0 and _sha(route.source_identity_sha256),'Selected identity provenance')
    need(route.prior.width==len(route.target.bits) and route.prior.rows==route.selected_rows
         and len(route.prior.ones)==route.prior.width
         and all(type(n) is int and 0<=n<=route.prior.rows for n in route.prior.ones),'Head-conditioned selected bit prior')
    need(type(route.competence_valid) is bool,'Explicit competence result')
    leaves=_tree_leaves(route.tree,len(route.parents))
    need(tuple(sorted(leaves))==tuple(leaf.index for leaf in route.leaves)
         and len(set(leaves))==len(leaves),'Exact routed leaf inventory')
    need({d.capture for d in route.output_domains}==set(route.fit_captures)
         and len(route.output_domains)==len(route.fit_captures),'Full fitting-role domain inventory')
    for domain in route.output_domains:
        need(domain.field_key==route.target.key and domain.physical_bits==route.target.bits
             and _sha(domain.raw_source_sha256),'Raw output-domain identity')
    for leaf in route.leaves:
        need(type(leaf.valid) is bool and type(leaf.rejection) is str,'Explicit leaf status')
        need(tuple(c for c,n in leaf.capture_rows)==route.fit_captures
             and all(type(n) is int and 0<=n<=256 for c,n in leaf.capture_rows),'Selected leaf capture counts')
        if leaf.valid and route.family in ('gaussian','uniform'):
            need(len(leaf.bit_parameters)==2,'Only PAIRED selected models may be saved')
            intercepts,coefficients=leaf.bit_parameters
            need(len(intercepts)==len(coefficients)==len(route.target.bits)
                 and all(len(row)==len(route.parents) for row in coefficients),'Full restored bit coefficient dimensions')
            need(all(math.isfinite(float(v)) for v in intercepts)
                 and all(math.isfinite(float(v)) for row in coefficients for v in row),'Finite bit parameters')
    return route


def _encode(route):
    _validate(route)
    # Avoid dataclasses.asdict(route): it would copy every unused frequency table.
    result=dict(target=asdict(route.target),parents=[asdict(p) for p in route.parents],
                fit_captures=route.fit_captures,family=route.family,tree=route.tree,
                normalizers=route.normalizers,output_domains=[asdict(d) for d in route.output_domains],
                prior=asdict(route.prior),competence_valid=route.competence_valid,
                source_identity_sha256=route.source_identity_sha256,selected_rows=route.selected_rows,
                aliases=[asdict(a) for a in route.aliases],leaves=[])
    for leaf in route.leaves:
        result['leaves'].append(dict(index=leaf.index,valid=leaf.valid,rejection=leaf.rejection,
            capture_rows=leaf.capture_rows,hulls=leaf.hulls,
            state_capture_counts=leaf.state_capture_counts if route.family=='categorical' else (),
            native_parameters=leaf.native_parameters,bit_parameters=leaf.bit_parameters,
            fit_summary=leaf.fit_summary))
    return result


def _decode(record):
    need(type(record) is dict and set(record)==set(Route.__dataclass_fields__),'Exact route schema')
    value=_freeze(record);value['target']=_field(record['target'])
    value['parents']=tuple(_field(p) for p in record['parents'])
    value['aliases']=tuple(_field(p) for p in record['aliases'])
    value['prior']=Prior(**_freeze(record['prior']))
    value['output_domains']=tuple(OutputDomain(**_freeze(d)) for d in record['output_domains'])
    value['leaves']=tuple(Leaf(**_freeze(leaf)) for leaf in record['leaves'])
    return _validate(Route(**value))


def dumps(models,*,protocol_sha256,source_manifest_sha256):
    need(type(models) is tuple and 0<len(models)<=4096,'Bounded complete selected model tuple')
    need(_sha(protocol_sha256) and _sha(source_manifest_sha256),'External protocol/source closure binding')
    need(len({(m.target.key,m.target.bits) for m in models})==len(models),'No duplicate selected heads')
    record=dict(schema=SCHEMA,protocol_sha256=protocol_sha256,
                source_manifest_sha256=source_manifest_sha256,
                omitted_non_categorical_state_tables=True,models=[_encode(m) for m in models])
    raw=json.dumps(record,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')
    need(len(raw)<=MAX_RAW,'Bounded model JSON allocation')
    buffer=io.BytesIO()
    with gzip.GzipFile(filename='',mode='wb',fileobj=buffer,mtime=0,compresslevel=6) as stream:stream.write(raw)
    payload=buffer.getvalue();need(len(payload)<=MAX_COMPRESSED,'Bounded compressed model allocation')
    return payload,dict(sha256=hashlib.sha256(payload).hexdigest(),compressed_bytes=len(payload),
                        json_bytes=len(raw),models=len(models),schema=SCHEMA)


def loads(payload,*,expected_sha256,protocol_sha256,source_manifest_sha256):
    need(type(payload) is bytes and len(payload)<=MAX_COMPRESSED and _sha(expected_sha256)
         and hashlib.sha256(payload).hexdigest()==expected_sha256,'Exact externally authenticated model bytes')
    with gzip.GzipFile(fileobj=io.BytesIO(payload),mode='rb') as stream:raw=stream.read(MAX_RAW+1)
    need(len(raw)<=MAX_RAW,'Bounded decompressed model JSON')
    def invalid(value):raise ValueError('Nonfinite JSON constant')
    record=json.loads(raw,parse_constant=invalid)
    need(type(record) is dict and set(record)=={'schema','protocol_sha256','source_manifest_sha256','omitted_non_categorical_state_tables','models'}
         and record['schema']==SCHEMA and record['protocol_sha256']==protocol_sha256
         and record['source_manifest_sha256']==source_manifest_sha256
         and record['omitted_non_categorical_state_tables'] is True,'Exact model/protocol/source schema')
    need(type(record['models']) is list and 0<len(record['models'])<=4096,'Bounded model list')
    models=tuple(_decode(m) for m in record['models'])
    need(len({(m.target.key,m.target.bits) for m in models})==len(models),'No duplicate loaded heads')
    return models
