"""One immutable selected query base with shared role/target projections.

No I/O, snapshot decoding or NumPy. Source rows/values are validated once and
never copied into per-target full parent matrices. Fingerprints include the
entire base; a role projection changes which rows can train, never their values.
"""
from dataclasses import dataclass
from collections.abc import Sequence
from types import MappingProxyType
import hashlib,json
from joint_field_residual_010_v3 import FieldSpec,need

@dataclass(frozen=True)
class ProjectedRow(Sequence):
    row:tuple
    columns:tuple
    def __len__(self):return len(self.columns)
    def __getitem__(self,at):
        if isinstance(at,slice):return tuple(self.row[i] for i in self.columns[at])
        return self.row[self.columns[at]]

@dataclass(frozen=True)
class ProjectedRows(Sequence):
    base:tuple
    rows:tuple
    columns:tuple
    fingerprint:str
    def __len__(self):return len(self.rows)
    def __getitem__(self,at):
        if isinstance(at,slice):return tuple(ProjectedRow(self.base[i],self.columns) for i in self.rows[at])
        return ProjectedRow(self.base[self.rows[at]],self.columns)

@dataclass(frozen=True,init=False)
class QueryBase:
    def __init__(self,queryrows):
        need(type(queryrows.identities) is tuple and type(queryrows.parent_values) is tuple and type(queryrows.values) is tuple,'Immutable selected query tuple base')
        need(len(queryrows.identities)==len(queryrows.parent_values)==len(queryrows.values),'Complete shared base rows')
        need(all(type(row) is tuple and len(row)==len(queryrows.candidates) for row in queryrows.parent_values),'Immutable complete base parent columns')
        need(all(isinstance(f,FieldSpec) for f in queryrows.candidates+queryrows.targets),'Immutable physical field descriptors')
        for row in queryrows.parent_values:
            need(all(value is None or type(value) is int and 0<=value<1<<len(field.bits) for value,field in zip(row,queryrows.candidates)),'Exact native base parents or None')
        for row in queryrows.values:
            need(type(row) is tuple and len(row)==len(queryrows.targets) and all(value is None or type(value) is int and 0<=value<1<<len(field.bits) for value,field in zip(row,queryrows.targets)),'Exact base current target columns')
        need(len(set(queryrows.identities))==len(queryrows.identities),'Unique immutable selected source rows')
        object.__setattr__(self,'base',queryrows)
        descriptor=(queryrows.query,queryrows.partition,queryrows.fitting_captures,queryrows.identities,tuple((f.query,f.bits) for f in queryrows.targets),queryrows.values,tuple((f.query,f.bits) for f in queryrows.candidates),queryrows.parent_values)
        object.__setattr__(self,'sha256',hashlib.sha256(json.dumps(descriptor,separators=(',',':')).encode()).hexdigest())
        object.__setattr__(self,'views',{});object.__setattr__(self,'signatures',{})

    def view(self,target,roles):
        need(type(roles) is tuple and len(roles)>=2 and len(set(roles))==len(roles) and all(c in self.base.fitting_captures for c in roles),'Explicit base subset fitting roles')
        need(tuple(c for c in self.base.fitting_captures if c in roles)==roles,'Canonical fitting role order')
        key=(target.key,target.bits,roles)
        if key in self.views:return self.views[key]
        need(target in self.base.targets,'Fixed complete target inventory')
        at=self.base.targets.index(target);blocked=target.mask
        columns=tuple(i for i,f in enumerate(self.base.candidates) if f.query!=target.query or not(f.mask&blocked))
        rows=tuple(i for i,((capture,ordinal),values) in enumerate(zip(self.base.identities,self.base.values)) if capture in roles and values[at] is not None)
        fingerprint=hashlib.sha256(json.dumps((self.sha256,target.key,target.bits,roles,rows,columns),separators=(',',':')).encode()).hexdigest()
        parents=ProjectedRows(self.base.parent_values,rows,columns,fingerprint)
        result=MappingProxyType(dict(target=target,identities=tuple(self.base.identities[i] for i in rows),target_codes=tuple(self.base.values[i][at] for i in rows),candidates=tuple(self.base.candidates[j] for j in columns),parent_codes=parents,source_row_indices=rows,total_query_rows=sum(c in roles for c,ordinal in self.base.identities),target_absent_rows=sum(c in roles for c,ordinal in self.base.identities)-len(rows),identity_sha256=fingerprint))
        self.views[key]=result;return result

    def subset(self,view,roles):return self.view(view['target'],roles)

    def signature(self,view,parents):
        key=(view['parent_codes'].fingerprint,parents)
        if key not in self.signatures:
            data=dict(target=(view['target'].query,view['target'].bits),parents=[(view['candidates'][i].query,view['candidates'][i].bits) for i in parents],identities=view['identities'],targets=view['target_codes'],parent_values=[tuple(row[i] for i in parents) for row in view['parent_codes']])
            self.signatures[key]=hashlib.sha256(json.dumps(data,separators=(',',':')).encode()).hexdigest()
        return self.signatures[key]

    def counts(self):return dict(base_rows=len(self.base.identities),base_columns=len(self.base.candidates),base_fingerprints=1,shared_views=len(self.views),training_signatures=len(self.signatures),projected_full_parent_matrices=0)
