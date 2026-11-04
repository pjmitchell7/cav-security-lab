"""Bounded one-query execution cache; same selected values and search criteria."""
from collections import OrderedDict
from coordinate_query_base_010 import QueryBase
from coordinate_native_batch_registry_010_v2 import NativeBatchRegistry
from joint_field_residual_010_v3 import need

class RoleView:
    def __init__(self,base,roles):self.base=base;self.roles=roles
    def for_target(self,field,aliases=()):
        need(aliases==(),'Fixed wire route has no extra aliases')
        return self.base.view(field,self.roles)

class QueryExecution:
    def __init__(self,provider,np,query,partition,outer_roles,fit_cache):
        self.provider=provider;self.np=np;self.query=query;self.partition=partition;self.outer_roles=outer_roles
        self.query_base=QueryBase(provider.selected_view(query,partition,outer_roles));self.registries={};self.fit_cache=fit_cache
    def __getattr__(self,name):return getattr(self.provider,name)
    def selected_view(self,query,partition,roles):
        need(query==self.query and partition==self.partition,'One bounded execution query/class')
        return RoleView(self.query_base,roles)
    def native_registry(self,np,query,partition,roles,fit_cache):
        need(np is self.np and query==self.query and partition==self.partition and fit_cache is self.fit_cache,'Same numerical/query/cache execution context')
        if roles not in self.registries:
            views=tuple(self.query_base.view(field,roles) for field in self.provider.fields(query,partition))
            self.registries[roles]=NativeBatchRegistry(np,views,max_cached_groups=4096,shared_cache=fit_cache,query_base=self.query_base)
        return self.registries[roles]
