"""Canonical compatible-head multi-RHS registry; no I/O or selection authority.

All available head views are sealed before any fit request. Group membership is
physical/source/design based and computed before fitting, never from outcomes.
Eviction may repeat an identical fixed group, never change its membership.
"""
from collections import OrderedDict
from types import MappingProxyType
import hashlib,json
from native_svd_batch_010_v2 import fit_native_batch
from joint_field_residual_010_v3 import need
from wire_partition_selection_010_v2 import CAPTURES


def _key(field):return field.query,field.bits

def _seal(view,query_base=None):
    target=view['target'];ids=tuple(view['identities']);ys=tuple(view['target_codes']);parents=tuple(view['candidates']);values=view['parent_codes'] if query_base is not None else tuple(tuple(row) for row in view['parent_codes'])
    need(len(ids)==len(ys)==len(values) and len(set(ids))==len(ids),'Unique complete selected head identities')
    need(all(type(c) is str and type(row) is int and row>=0 for c,row in ids),'Exact source identities')
    need(all(type(y) is int and 0<=y<1<<len(target.bits) for y in ys),'Exact selected target codes')
    if query_base is None:need(all(len(row)==len(parents) and all(v is None or type(v) is int for v in row) for row in values),'Exact parent columns')
    else:
        from coordinate_query_base_010 import ProjectedRows
        need(isinstance(values,ProjectedRows) and any(view is cached for cached in query_base.views.values()),'Validated immutable query-base projection identity')
    parent_map={_key(p):i for i,p in enumerate(parents)}
    need(len(parent_map)==len(parents),'Unique physical parent inventory')
    fingerprint=values.fingerprint if query_base is not None else hashlib.sha256(json.dumps((ids,ys,tuple(_key(p) for p in parents),values),separators=(',',':')).encode()).hexdigest()
    return MappingProxyType(dict(target=target,ids=ids,ys=ys,parents=parents,values=values,parent_map=MappingProxyType(parent_map),positions=MappingProxyType({identity:i for i,identity in enumerate(ids)}),sha256=fingerprint))


class NativeBatchRegistry:
    def __init__(self,np,views,*,capture_codes=None,max_cached_groups=256,shared_cache=None,query_base=None):
        need(type(views) is tuple and views,'Predeclared complete selected sibling head inventory')
        need(type(max_cached_groups) is int and 1<=max_cached_groups<=4096,'Bounded group cache')
        self.np=np;self.views=tuple(_seal(view,query_base) for view in views)
        need(len({_key(v['target']) for v in self.views})==len(self.views),'No duplicate physical target views')
        self.bykey=MappingProxyType({_key(v['target']):v for v in self.views})
        self.codes=MappingProxyType({capture:i for i,capture in enumerate(CAPTURES)} if capture_codes is None else dict(capture_codes))
        need(len(set(self.codes.values()))==len(self.codes) and all(type(v) is int and 0<=v<7 for v in self.codes.values()),'Canonical distinct capture codes')
        self.limit=max_cached_groups;self.cache=OrderedDict() if shared_cache is None else shared_cache;self.calls=0;self.cache_hits=0;self.rhs_fits=0

    def fit(self,np,x,y,width,rows,parents,target,normalizers,capture_codes=None):
        need(np is self.np,'Same injected NumPy numerical profile')
        if capture_codes is not None:need(dict(capture_codes)==dict(self.codes),'One capture-code authority')
        current=self.bykey[_key(target)];parentkeys=tuple(_key(p) for p in parents)
        need(all(key in current['parent_map'] for key in parentkeys),'Requested exact retained parent columns')
        ids=tuple((c,row) for c,row,value,point in rows);positions=tuple(current['positions'][identity] for identity in ids)
        need(tuple(current['ys'][i] for i in positions)==tuple(int(v) for v in y),'Registry selected values match request')
        fullparent=tuple(tuple(row[current['parent_map'][key]] for key in parentkeys) for row in current['values'])
        expected=np.asarray([tuple((fullparent[i][j]-m)/s for j,(m,s) in enumerate(normalizers)) for i in positions],dtype=np.float64).reshape((len(rows),len(parents)))
        need(x.shape==expected.shape and bool(np.array_equal(x,expected)),'Exact same row mask/normalization/retained design')
        compatible=[]
        for view in self.views:
            field=view['target']
            if field.query!=target.query or view['ids']!=current['ids'] or any(p.query==field.query and p.mask&field.mask for p in parents):continue
            if not all(key in view['parent_map'] for key in parentkeys):continue
            projected=tuple(tuple(row[view['parent_map'][key]] for key in parentkeys) for row in view['values'])
            if projected==fullparent:compatible.append(view)
        compatible.sort(key=lambda view:_key(view['target']))
        groups=[];pending=[];mask=0
        for view in compatible:
            field=view['target']
            if len(pending)==8 or mask&field.mask:
                groups.append(tuple(pending));pending=[];mask=0
            pending.append(view);mask|=field.mask
        if pending:groups.append(tuple(pending))
        group=next(group for group in groups if any(_key(view['target'])==_key(target) for view in group))
        groupkeys=tuple(_key(view['target']) for view in group)
        # Immutable source-table fingerprints include every RHS value. No labels,
        # outcomes, fit validity or cache state participate in group formation.
        design_hash=hashlib.sha256(np.ascontiguousarray(x,dtype='<f8').tobytes()).hexdigest()
        key=hashlib.sha256(json.dumps((groupkeys,tuple(view['sha256'] for view in group),ids,parentkeys,normalizers,design_hash),separators=(',',':')).encode()).hexdigest()
        if key in self.cache:
            self.cache_hits+=1;batch=self.cache.pop(key);self.cache[key]=batch
        else:
            columns=np.column_stack([np.asarray([view['ys'][i] for i in positions],dtype=np.int64) for view in group])
            batch=fit_native_batch(np,x,columns,tuple(len(view['target'].bits) for view in group),row_keys=tuple((self.codes[c],row) for c,row in ids),parent_keys=parentkeys,target_keys=groupkeys,normalizers=normalizers)
            self.calls+=1;self.rhs_fits+=len(group);self.cache[key]=batch
            while len(self.cache)>self.limit:self.cache.popitem(last=False)
        if batch['status']!='batch_valid':return dict(status='fit_rejected',parameters=None),('canonical_batch_rejected',None)
        at=groupkeys.index(_key(target))
        return batch['fits'][at],(batch['backend'],batch['group_sha256'])

    def statistics(self):
        return dict(actual_batch_calls=self.calls,actual_rhs_fits=self.rhs_fits,cache_hits=self.cache_hits,cached_groups=len(self.cache),max_cached_groups=self.limit,claimed_runtime_speedup=False)
