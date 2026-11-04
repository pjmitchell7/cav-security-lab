"""EXP010 first-fold provider; injected authenticated loaders, no file opening here.

Only four original fitting captures can be requested. Models/priors use selected
views; whole-raw summaries serve output domains, novelty and heldout counts only.
Up to four readonly indexes in an explicitly bounded RAM LRU; ONE active scope.
Metadata/codeword bitsets are separate, and no disk feature cache is created.
"""
from dataclasses import dataclass, replace
from contextlib import contextmanager
from collections import OrderedDict
from types import MappingProxyType
import hashlib
from coordinate_training_inputs_010 import QueryRows, selected_query_rows
from coordinate_causal_index_010 import build_index, coordinate_values
from coordinate_domain_routes_010_v3 import OutputDomain
from exact_observation_counts_010 import compress, ExactCounts
from wire_coordinate_context_010 import active_fields, PARTITIONS, _vocabulary
from wire_partition_selection_010_v2 import CAPTURES

FIRST_FIT = CAPTURES[3:]
ELIGIBILITY_V1 = 'PARENT_USABLE_LOW_BITS_REASON5_FROM_BIT2_V1'
STRATA_V1 = 'RAW_BIT_NOVEL_1_CODEWORD_NOVEL_2_V1'


def need(ok, message):
    if not ok:
        raise ValueError(message)


def _sha(value):
    return type(value) is str and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


@dataclass(frozen=True)
class CaptureBinding:
    capture: str
    ordinal: int
    raw_rows: int
    raw_sha256: str
    cache_sha256: str
    times_sha256: str
    selected_rows: int
    query_selected_counts: tuple


@dataclass(frozen=True)
class RawCapture:
    capture: str
    raw_sha256: str
    raw: object
    close: object


@dataclass(frozen=True)
class _HeadSummary:
    domain: OutputDomain
    code_bits: bytes
    source_rows_sha256: str


@dataclass(frozen=True)
class FullCountSet(ExactCounts):
    provenance: object


class FirstFoldProvider:
    def __init__(self, np, vocabulary, bindings, selected_loader, raw_loader, *, state_counts, state_census_sha256, check=lambda:None, max_head_opportunities=283402, index_cache_bytes=320*1024**2, build_working_bytes=96*1024**2):
        self.np=np;self.vocabulary=_vocabulary(vocabulary);self.check=check
        need(0<len(self.vocabulary)<=106, 'Bounded authenticated fitting ID vocabulary')
        self._field_sets={};self._field_partitions={}
        for query in self.vocabulary:
            for partition in PARTITIONS:
                union={f.key:f for dlc in range(9) for f in active_fields(query,partition,dlc)}
                fields=tuple(sorted(union.values(),key=lambda f:(f.query,f.bits)))
                self._field_sets[(query,partition)]=fields
                for field in fields:self._field_partitions[(field.key,field.bits)]=partition
        need(type(bindings) is tuple and tuple(b.capture for b in bindings)==FIRST_FIT, 'ONLY canonical first outer fitting four captures')
        need(callable(selected_loader) and callable(raw_loader) and callable(check), 'Injected owned authenticated loaders/check')
        need(type(max_head_opportunities) is int and 0<max_head_opportunities<=283402, 'Accepted full-raw head ceiling')
        self.bindings=MappingProxyType({b.capture:b for b in bindings})
        for b in bindings:
            need(type(b) is CaptureBinding and b.ordinal==CAPTURES.index(b.capture) and type(b.raw_rows) is int and b.raw_rows>0, 'Immutable capture inventory identity')
            need(all(_sha(x) for x in (b.raw_sha256,b.cache_sha256,b.times_sha256)), 'Owner-authenticated raw/cache/time SHA256')
            need(type(b.query_selected_counts) is tuple and tuple(q for q,n in b.query_selected_counts)==self.vocabulary and all(type(n) is int and 0<=n<=256 for q,n in b.query_selected_counts) and sum(n for q,n in b.query_selected_counts)==b.selected_rows, 'Exact immutable cache perquery counts')
        need(_sha(state_census_sha256), 'Accepted whole-seven-fitting raw-state census hash')
        self.state_counts=MappingProxyType(dict(state_counts))
        for q in self.vocabulary:
            for bit in range(64):
                for state in (0,1):
                    counts=self.state_counts.get((q,bit,state))
                    need(type(counts) is tuple and len(counts)==7 and all(type(n) is int and n>=0 for n in counts), 'Complete physical-bit-state percapture raw census')
        self.state_census_sha256=state_census_sha256
        self.selected_loader=selected_loader;self.raw_loader=raw_loader
        self.max_head_opportunities=max_head_opportunities
        self._index=None;self._raw=None;self._pinned=None;self._summaries={};self._selected=None
        need(type(index_cache_bytes) is int and 0<index_cache_bytes<=320*1024**2, 'Explicit <=320MiB readonly index payload/metadata cache')
        need(type(build_working_bytes) is int and 0<build_working_bytes<=96*1024**2, 'Explicit <=96MiB additional build workspace envelope')
        self.index_cache_bytes=index_cache_bytes;self.build_working_bytes=build_working_bytes
        self._indexes=OrderedDict();self._capture_bits={};self.resident_index_bytes=0;self.peak_index_bytes=0
        self.index_loads=0;self.index_closes=0;self.index_hits=0;self.index_evictions=0

    def _roles(self, roles):
        need(type(roles) is tuple and 2<=len(roles)<=4 and tuple(c for c in FIRST_FIT if c in roles)==roles and len(set(roles))==len(roles), 'Explicit unique canonical MODEL FIT roles within first four')
        return roles

    def _field(self, field):
        need(field.query in self.vocabulary and not field.signed and field.kind!='uncertain', 'Known fixed unsigned coordinate')
        partition=self._field_partitions.get((field.key,field.bits))
        need(partition is not None, 'Exact coordinate belongs to one predeclared wire partition')
        return partition

    def _evict_one(self):
        need(bool(self._indexes), 'An index entry exists for deterministic LRU eviction')
        capture,(index,source,cost)=self._indexes.popitem(last=False)
        need(capture!=self._pinned, 'Never evict active capture scope')
        if self._index is index:self._index=None;self._raw=None
        self.resident_index_bytes-=cost
        source.close();self.index_closes+=1;self.index_evictions+=1

    def close(self):
        need(self._pinned is None, 'Close only after active scope exits')
        while self._indexes:self._evict_one()
        self._index=None;self._raw=None
        need(self.resident_index_bytes==0, 'All cached readonly index reservations released')

    def _get(self, capture):
        need(capture in self.bindings and (self._pinned is None or self._pinned==capture), 'No unauthorized capture or active-context switch')
        if capture in self._indexes:
            self._indexes.move_to_end(capture);index,source,cost=self._indexes[capture]
            self._index=index;self._raw=source;self.index_hits+=1
            return index
        self.check();b=self.bindings[capture]
        # Raw30 + F64times8 + epochs4 + queryrowindices<=4 per source row.
        # Fixed64KiB/entry conservatively reserves bounded Python/index metadata.
        reservation=46*b.raw_rows+65536
        workspace=20*b.raw_rows+8*262144
        need(reservation<=self.index_cache_bytes and workspace<=self.build_working_bytes, 'Index/build allocation envelope before raw loader')
        while self.resident_index_bytes+reservation>self.index_cache_bytes:self._evict_one()
        source=self.raw_loader(b)
        need(type(source) is RawCapture and callable(source.close), 'Typed raw loader with owned close')
        try:
            need(source.capture==capture and source.raw_sha256==b.raw_sha256 and len(source.raw)==b.raw_rows, 'Authenticated complete readonly raw identity')
            index=build_index(self.np,source.raw,self.vocabulary,capture=capture,check=self.check)
            cost=int(source.raw.nbytes+index.times.nbytes+index.epochs.nbytes+sum(rows.nbytes for rows in index.rows_by_query.values()))+65536
            need(cost<=reservation and self.resident_index_bytes+cost<=self.index_cache_bytes, 'Measured array payload stays inside index reservation')
            self.check()
        except BaseException:
            source.close();self.index_closes+=1
            raise
        self._indexes[capture]=(index,source,cost);self.resident_index_bytes+=cost
        self.peak_index_bytes=max(self.peak_index_bytes,self.resident_index_bytes)
        self._index=index;self._raw=source;self.index_loads+=1
        return index

    def capture_active_bits(self, capture):
        need(capture in self.bindings, 'First-fitting-only capture denominator')
        if capture not in self._capture_bits:
            index=self._get(capture);total=0
            for start in range(0,len(index.raw),65536):
                self.check();total+=8*int(self.np.sum(index.raw['dlc'][start:start+65536],dtype=self.np.int64))
            need(total>0, 'Capture must contain positive active bit opportunities')
            self._capture_bits[capture]=total
        return self._capture_bits[capture]

    @contextmanager
    def capture_session(self, capture):
        need(self._pinned is None and capture in self.bindings, 'One capture-context lease')
        self._get(capture);self._pinned=capture
        try:
            yield self
        finally:
            self._pinned=None

    def capture_scope(self, capture):
        return self.capture_session(capture)

    def select_capture(self, capture):
        self._get(capture)

    def fields(self, query, partition):
        need(query in self.vocabulary and partition in PARTITIONS, 'Fixed query/partition inventory')
        return self._field_sets[(query,partition)]

    @property
    def active_index(self):
        need(self._pinned is not None and self._index is not None and self._index.capture==self._pinned, 'Readonly index exposed ONLY inside capture_scope; never retain beyond scope/switch')
        return self._index

    def selected_view(self, query, partition, fitroles):
        roles=self._roles(fitroles)
        need(query in self.vocabulary and partition in PARTITIONS, 'Known query/fixed class')
        key=(query,partition,roles)
        if self._selected is not None and self._selected[0]==key:
            return self._selected[1]
        def snapshots():
            for capture in roles:
                self.check();binding=self.bindings[capture];count=0
                for snapshot in self.selected_loader(binding,query):
                    need(snapshot.current.capture==binding.capture and snapshot.current.query==query, 'Each cache callback row binds EXACT requested capture/query')
                    count+=1
                    need(count<=dict(binding.query_selected_counts)[query], 'No extra selected row')
                    yield snapshot
                need(count==dict(binding.query_selected_counts)[query], 'Every immutable selected query row retained')
        material=tuple(snapshots())
        if not material:
            base=QueryRows(query,partition,roles,(),(),(),(),(),hashlib.sha256(b'[]').hexdigest())
        else:
            base=selected_query_rows(material,roles,query,partition)
        targets=self.fields(query,partition)
        candidates=tuple(sorted((f for q in self.vocabulary for f in self.fields(q,partition)),key=lambda f:(f.query,f.bits)))
        old_targets={(f.key,f.bits):i for i,f in enumerate(base.targets)}
        old_parents={(f.key,f.bits):i for i,f in enumerate(base.candidates)}
        ti=tuple(old_targets.get((f.key,f.bits)) for f in targets)
        pi=tuple(old_parents.get((f.key,f.bits)) for f in candidates)
        result=replace(base,targets=targets,values=tuple(tuple(None if i is None else row[i] for i in ti) for row in base.values),candidates=candidates,parent_values=tuple(tuple(None if i is None else row[i] for i in pi) for row in base.parent_values))
        self._selected=(key,result)
        return result

    def _summarize(self, capture):
        if capture in self._summaries:
            return
        np=self.np;index=self._get(capture);binding=self.bindings[capture];output={}
        self.capture_active_bits(capture)
        # One capture visit fills compact ALL-head domains/code inventories, so
        # subsequent fit-role domain requests do not rebuild a raw index/head.
        for query in self.vocabulary:
            query_rows=index.rows_by_query[query]
            for partition in PARTITIONS:
                union={f.key:f for dlc in range(9) for f in active_fields(query,partition,dlc)}
                for field in sorted(union.values(),key=lambda f:f.bits):
                    self.check();seen=np.zeros(1<<len(field.bits),dtype=np.bool_);count=0;rowhash=hashlib.sha256()
                    for start in range(0,len(query_rows),65536):
                        self.check();rows=query_rows[start:start+65536]
                        values=coordinate_values(np,index,query,rows,field,partition)
                        valid=values['usable'];selected=values['values'][valid]
                        count+=len(selected);need(count<=self.max_head_opportunities, 'Full head opportunity allocation ceiling')
                        seen[selected]=True;rowhash.update(np.asarray(rows[valid],dtype='<i8').tobytes())
                    codes=np.flatnonzero(seen)
                    domain=OutputDomain(capture,count,int(codes[0]) if count else None,int(codes[-1]) if count else None,field.key,field.bits,binding.raw_sha256)
                    packed=np.packbits(seen,bitorder='little').tobytes()
                    output[(partition,field.key,field.bits)]=_HeadSummary(domain,packed,rowhash.hexdigest())
        self._summaries[capture]=MappingProxyType(output)

    def prepare_summaries(self):
        need(self._pinned is None, 'Prepare compact domains before capture-pinned scoring')
        for capture in FIRST_FIT:
            self._summarize(capture)

    def _head(self, field, capture):
        partition=self._field(field);self._summarize(capture)
        return self._summaries[capture][(partition,field.key,field.bits)]

    def raw_domain(self, field, capture, *, fitroles):
        roles=self._roles(fitroles);need(capture in roles, 'Heldout domain may never enter model fit')
        return self._head(field,capture).domain

    def output_domains(self, field, fitroles):
        roles=self._roles(fitroles)
        return tuple(self.raw_domain(field,capture,fitroles=roles) for capture in roles)

    def structural_output_bound(self, partition, model_fitroles, heldout):
        roles=self._roles(model_fitroles)
        need(partition in PARTITIONS and heldout in self.bindings and heldout not in roles, 'Disjoint full heldout structural bound')
        # Only NECESSARY conditions: raw range support and enough selected query
        # rows. Ignore predictor/context/competence failures to remain optimistic.
        for capture in roles+(heldout,):
            self._summarize(capture)
        np=self.np;index=self._get(heldout);active=0;possible_bits=0;possible_frames=0
        for start in range(0,len(index.raw),65536):
            self.check();active+=8*int(np.sum(index.raw['dlc'][start:start+65536],dtype=np.int64))
        for query in self.vocabulary:
            rows=index.rows_by_query[query]
            for start in range(0,len(rows),65536):
                self.check();part=rows[start:start+65536];covered=np.zeros(len(part),dtype=np.uint8)
                bits=index.raw['dlc'][part].astype(np.uint8)*8
                for field in self.fields(query,partition):
                    current=coordinate_values(np,index,query,part,field,partition);votes=np.zeros(len(part),dtype=np.uint8)
                    for capture in roles:
                        domain=self._head(field,capture).domain
                        if domain.rows>=32 and dict(self.bindings[capture].query_selected_counts)[query]>=32:
                            votes+=current['usable']&(current['values']>=domain.low)&(current['values']<=domain.high)
                    covered[votes>=2]+=len(field.bits)
                possible_bits+=int(np.sum(covered,dtype=np.int64))
                possible_frames+=int(np.sum((bits>0)&(covered==bits)))
        return dict(capture=heldout,model_fitroles=roles,partition=partition,active_bits=active,
                    potentially_supported_bits=possible_bits,frames=len(index.raw),
                    potentially_fully_covered_frames=possible_frames,
                    raw_source_sha256=self.bindings[heldout].raw_sha256,
                    optimistic_upper_bound_only=True,unknown_rows=index.unknown_rows,
                    scope='Necessary raw output interval/two selected-query-count conditions only; no actual predictor/context/leaf/domain-competence qualification')

    def countset(self, field, parents, capture, model_fitroles, *, eligibilityflags=ELIGIBILITY_V1, strata=STRATA_V1, aliases=()):
        roles=self._roles(model_fitroles);need(capture in self.bindings and capture not in roles, 'Explicit disjoint complete heldout fitting capture')
        need(eligibilityflags==ELIGIBILITY_V1 and strata==STRATA_V1, 'Frozen causal eligibility and independent novelty strata policies')
        partition=self._field(field)
        need(type(parents) is tuple and len(parents)<=2 and tuple(sorted(parents,key=lambda p:(p.query,p.bits)))==parents and len(set((p.key,p.bits) for p in parents))==len(parents), 'Canonical <=2distinct parent coordinates')
        blocked={}
        for excluded in (field,)+tuple(aliases):blocked[excluded.query]=blocked.get(excluded.query,0)|excluded.mask
        for i,parent in enumerate(parents):
            need(self._field(parent)==partition and not(parent.mask&blocked.get(parent.query,0)), 'Same class target/alias bit protection before extraction')
            need(all(parent.query!=other.query or not(parent.mask&other.mask) for other in parents[:i]), 'Parent coordinates may not overlap')
        np=self.np;size=1<<len(field.bits);code_bits=np.zeros((size+7)//8,dtype=np.uint8)
        for c in roles:
            info=self._head(field,c);np.bitwise_or(code_bits,np.frombuffer(info.code_bits,dtype=np.uint8),out=code_bits)
        state_seen=tuple(tuple(sum(self.state_counts[(field.query,physical,state)][self.bindings[c].ordinal] for c in roles)>0 for state in (0,1)) for physical in field.bits)
        expected=self._head(field,capture);index=self._get(capture);rows=index.rows_by_query[field.query];n=expected.domain.rows
        y=np.empty(n,dtype=np.int64);x=np.empty((n,len(parents)),dtype=np.int64);e=np.empty(n,dtype=np.int64);s=np.empty(n,dtype=np.int64)
        used=0;rowhash=hashlib.sha256()
        for start in range(0,len(rows),65536):
            self.check();part=rows[start:start+65536]
            target=coordinate_values(np,index,field.query,part,field,partition);valid=target['usable'];selected_rows=part[valid];values=target['values'][valid];end=used+len(values)
            need(end<=n, 'No excess full-raw head opportunities');y[used:end]=values
            eligibility=np.zeros(len(values),dtype=np.int64)
            for j,parent in enumerate(parents):
                context=coordinate_values(np,index,field.query,selected_rows,parent,partition)
                x[used:end,j]=context['values'];eligibility|=context['usable'].astype(np.int64)<<j
                eligibility|=context['flags'].astype(np.int64)<<(2+5*j)
            e[used:end]=eligibility
            novelty=np.zeros(len(values),dtype=np.int64)
            for bit,(zero,one) in enumerate(state_seen):
                state=(values>>bit)&1
                if not zero:novelty[state==0]|=1
                if not one:novelty[state==1]|=1
            known=(code_bits[values>>3]>>(values&7))&1
            novelty[known==0]|=2;s[used:end]=novelty
            rowhash.update(np.asarray(selected_rows,dtype='<i8').tobytes());used=end
        need(used==n and rowhash.hexdigest()==expected.source_rows_sha256, 'Complete sorted full-raw target population/hash conservation')
        summary=compress(np,y,x,e,s,width=len(field.bits),parent_widths=tuple(len(p.bits) for p in parents))
        need(summary.rows==n, 'ExactCounts retains EVERY target opportunity')
        provenance=MappingProxyType(dict(capture=capture,model_fitroles=roles,target=field,parents=parents,
                    opportunities=n,inventory_opportunities=n,complete=True,raw_source_sha256=self.bindings[capture].raw_sha256,
                    model_raw_sources=tuple((c,self.bindings[c].raw_sha256) for c in roles),
                    model_codeword_inventories=tuple((c,hashlib.sha256(self._head(field,c).code_bits).hexdigest()) for c in roles),
                    source_rows_sha256=rowhash.hexdigest(),state_census_sha256=self.state_census_sha256,
                    eligibilityflags=ELIGIBILITY_V1,strata=STRATA_V1,
                    scope='Full additive-loss population only, not temporal windows or learned domain qualification'))
        return FullCountSet(summary.keys,summary.multiplicities,summary.rows,summary.width,summary.parent_widths,summary.sha256,provenance)
