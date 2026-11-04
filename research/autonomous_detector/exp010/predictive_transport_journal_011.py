"""Exclusive complete-query journal; owner supplies explicit authenticated restore.

No automatic scanning/retry, capcredit, cleanup or authority. Every retained byte
counts. A payload becomes restorable only after its chained commit readback.
"""
from pathlib import Path
import hashlib,json,os,math
from predictive_transport_checkpoint_011 import dumps,loads
from coordinate_parent_rank_011 import need
from wire_coordinate_context_010 import PARTITIONS
COMMIT_MAX=384;ROOT_ALLOWANCE=192*1024;ORPHAN_ALLOWANCE=128*1024;OUTPUT=8*1024**2

def wire(value):return (json.dumps(value,separators=(',',':'),allow_nan=False)+'\n').encode()
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def payload_bound(partition):return 31264 if partition=='BYTE' else 20704

class QueryJournal:
    def __init__(self,out,provider,binding_sha256,release_sha256,invocation,*,write_bytes,check,usage,restored_commits=(),allowed_releases=None):
        self.out=Path(out);self.provider=provider;self.binding=binding_sha256;self.release=release_sha256;self.invocation=invocation;self.write_bytes=write_bytes;self.check=check;self.usage=usage
        need(type(invocation) is int and 0<=invocation<32,'At most32 explicitly admitted invocations')
        self.allowed_releases=(release_sha256,) if allowed_releases is None else tuple(allowed_releases)
        need(release_sha256 in self.allowed_releases,'Current literal release belongs to externally authenticated chain')
        self.catalog=tuple((partition,query) for partition in PARTITIONS for query in provider.vocabulary);self.commits=[];self.restored={};self.previous='0'*64
        for name,expected in restored_commits:
            self.check();path=self.out/name;need(Path(name).name==name and path.is_file() and sha(path)==expected,'Exact externally authenticated existing commit')
            data=path.read_bytes();need(len(data)<=COMMIT_MAX,'Compact commit bound');c=json.loads(data)
            self._accept(c,expected)
        need(len(self.commits)<=len(self.catalog),'No extra commits')

    def _accept(self,c,digest):
        need(type(c) is list and len(c)==10,'Exact compact query commit schema')
        sequence,partition,query,name,payloadsha,previous,release,cpu,wall,size=c
        need(len(self.commits)<len(self.catalog),'No extra commits')
        need(release in self.allowed_releases,'Commit release externally authenticated')
        need(sequence==len(self.commits) and (partition,query)==self.catalog[sequence] and previous==self.previous,'Canonical complete-query prefix and unbroken hashchain')
        need(type(name) is str and Path(name).name==name and name.endswith('.gz') and type(size) is int and 0<size<=payload_bound(partition),'Exact bounded payload path/extent')
        need(all(type(v) in (float,int) and math.isfinite(v) and v>=0 for v in (cpu,wall)),'Finite cumulative usage')
        if self.commits:need(cpu>=self.commits[-1][7] and wall>=self.commits[-1][8],'Never reset cumulative counters')
        payload=(self.out/name).read_bytes();need(len(payload)==size,'Exact existing payload size')
        records=loads(self.provider,payload,expected_sha256=payloadsha,partition=partition,query=query,binding_sha256=self.binding)
        self.restored[(partition,query)]=records;self.commits.append(c);self.previous=digest

    def remaining_bound(self,*,root_bytes=0,orphan_bytes=0):
        need(type(root_bytes) is int and 0<=root_bytes<=ROOT_ALLOWANCE and type(orphan_bytes) is int and 0<=orphan_bytes<=ORPHAN_ALLOWANCE,'Global root/orphan allowances, never per invocation')
        return sum(payload_bound(partition)+COMMIT_MAX for partition,query in self.catalog[len(self.commits):])+ROOT_ALLOWANCE-root_bytes+ORPHAN_ALLOWANCE-orphan_bytes

    def checkpoint(self,partition,query,records):
        self.check();need((partition,query)==self.catalog[len(self.commits)],'Only next complete query, no selected population')
        payload,receipt=dumps(self.provider,partition,query,records,binding_sha256=self.binding)
        need(len(payload)<=payload_bound(partition),'Absolute query byte forecast')
        name=f'p{len(self.commits):03d}i{self.invocation:02d}.gz';commitname=f'c{len(self.commits):03d}i{self.invocation:02d}.json'
        self.write_bytes(name,payload);need(sha(self.out/name)==receipt['sha256'],'Exclusive payload fsync/readback')
        # Full decode proves parameters/losses/schema before the commit exists.
        loads(self.provider,(self.out/name).read_bytes(),expected_sha256=receipt['sha256'],partition=partition,query=query,binding_sha256=self.binding)
        cpu,wall=self.usage();c=[len(self.commits),partition,query,name,receipt['sha256'],self.previous,self.release,cpu,wall,len(payload)];data=wire(c)
        need(len(data)<=COMMIT_MAX,'384B immutable commit forecast');self.write_bytes(commitname,data)
        expected=hashlib.sha256(data).hexdigest();need(sha(self.out/commitname)==expected,'Commit fsync/readback');self._accept(c,expected)
        # Restored records are NOT retained during a fresh job; population already
        # carries complete reduced losses. Only explicit restored prefix needsRAM.
        self.restored.pop((partition,query),None)
