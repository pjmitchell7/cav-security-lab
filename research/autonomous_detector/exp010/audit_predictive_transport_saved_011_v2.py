"""Saved011 artifact/provenance auditor; stdlib only, no fitting/inference.

Root externally supplies actual native receipt hashes. Files alone never prove
native exit. Shared qualified checkpoint decoder is used; aggregate math is
independent. Raw hashes are provenance, NOT independent row/likelihood replay.
"""
from pathlib import Path
import csv,hashlib,json,math,re
from predictive_transport_checkpoint_011 import loads
from wire_coordinate_context_010 import active_fields
from audit_predictive_transport_math_011_v2 import (FIT,PARTITIONS,GROUPS,ARMS,need,integer,loss,reconstruct,compare_result)
PHASE='011-full-population-predictive-transport'
PARENT_SHA='f4d3edc251c92e42c0384706484fd40e28583fdc78b8c9888aa3af92c7168fdf'
CENSUS_SHA='6bb87033bc812cacc44e27575fcebe5feae271ea2d667cd2b9ceddf51226f3cc'


def sha(path,check=lambda:None):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        while True:
            check();block=stream.read(1048576)
            if not block:return h.hexdigest()
            h.update(block)

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'),parse_constant=lambda x:(_ for _ in ()).throw(ValueError('Nonfinite JSON')))
def _hex(value):return type(value) is str and len(value)==64 and all(c in '0123456789abcdef' for c in value)
def verify_sources(pins,check=lambda:None):
    need(type(pins) is dict and bool(pins),'Explicit source manifest')
    for path,h in pins.items():need(_hex(h) and sha(path,check)==h,'Exact source bytes '+path)

def verify_binding(frozen,release):
    need(frozen['source_hashes']==release['source_hashes'] and frozen['input_binding_sha256']==release['input_binding_sha256'] and frozen['protocol_sha256']==release['protocol_sha256'],'Frozen source/protocol/input release binding')

def verify_native(native,release_sha,*,success):
    need(native['schema'] in ('can008-root-observed-native-v1','can011-root-observed-native-v1') and native['phase']==PHASE and native['release_sha256']==release_sha,'Root-supplied exact native receipt scope')
    need(type(native['managed_session']) is int and native['managed_session']>0 and type(native['pid']) is int and native['pid']>0 and type(native['final_chunk_id']) is str and bool(native['final_chunk_id'].strip()),'Actual managed native identity/final chunk')
    need(type(native['exit_code']) is int and type(native['normal_terminal_verified']) is bool,'Native receipt types')
    if success:need(native['exit_code']==0 and native['normal_terminal_verified'] is True,'Externally observed actual normal0 required')
    else:need(native['exit_code']!=0,'Continuation only follows actual failed terminal')

class Inventory:
    def __init__(self,vocabulary):
        self.vocabulary=tuple(vocabulary);self._fields={}
        need(self.vocabulary==tuple(sorted(set(self.vocabulary))) and all(type(q) is int for q in self.vocabulary),'Canonical query vocabulary')
        for p in PARTITIONS:
            for q in self.vocabulary:self._fields[(q,p)]=tuple(sorted({f.key:f for dlc in range(9) for f in active_fields(q,p,dlc)}.values(),key=lambda f:(f.query,f.bits)))
    def fields(self,q,p):return self._fields[(q,p)]


def verify_chain(out,provider,binding,terminal_head,release_invocations,*,check=lambda:None):
    """All canonical complete queries, reverse hash walk then full decode."""
    out=Path(out);catalog=tuple((p,q) for p in PARTITIONS for q in provider.vocabulary);files={p.name:p for p in out.iterdir()}
    need(all(p.is_file() and not p.is_symlink() for p in files.values()),'Flat regular retained artifact inventory')
    digests={name:sha(path,check) for name,path in files.items()};byhash={}
    for name,h in digests.items():
        if re.fullmatch(r'c\d{3}i\d{2}\.json',name):byhash.setdefault(h,[]).append(name)
    head=terminal_head;reversed_chain=[];used=set()
    for sequence in range(len(catalog)-1,-1,-1):
        check();need(_hex(head) and len(byhash.get(head,()))==1,'Unique complete chained commit, never skip orphan/fork')
        name=byhash[head][0];path=files[name];need(path.stat().st_size<=384,'384B immutable query commit')
        c=read(path);need(type(c) is list and len(c)==10,'Exact compact commit shape')
        n,p,q,payload,payloadsha,previous,release,cpu,wall,size=c
        need(n==sequence and (p,q)==catalog[sequence] and release in release_invocations,'Canonical complete query prefix/class/invocation')
        inv=release_invocations[release];need(name==f'c{n:03d}i{inv:02d}.json' and payload==f'p{n:03d}i{inv:02d}.gz','Owned canonical filenames')
        need(integer(size) and 0<size<=(31264 if p=='BYTE' else 20704) and payload in files and files[payload].stat().st_size==size and digests[payload]==payloadsha,'Exact exclusive bounded payload')
        need(loss(cpu) and loss(wall) and cpu<=28800 and wall<=43200 and _hex(previous),'Finite globally bounded commit usage/head')
        need(name not in used and payload not in used,'No reused physical commit/payload');used|={name,payload};reversed_chain.append((name,c,head));head=previous
    need(head=='0'*64,'Complete chain begins at zero, no omitted query prefix')
    chain=tuple(reversed(reversed_chain));decoded={};lastcpu=lastwall=0.
    for name,c,h in chain:
        check();n,p,q,payload,payloadsha,previous,release,cpu,wall,size=c
        need(cpu>=lastcpu and wall>=lastwall,'Cumulative query usage never reset');lastcpu,lastwall=cpu,wall
        decoded[(p,q)]=loads(provider,files[payload].read_bytes(),expected_sha256=payloadsha,partition=p,query=q,binding_sha256=binding)
    return decoded,chain,used,digests


def _runtime(snapshot,profile,pins,check):
    need(snapshot['numpy_version']=='2.3.0' and snapshot['scipy_version']==next(p['version'] for p in profile['runtime']['packages'] if p['distribution']=='scipy'),'Exact saved numerical versions')
    sources=sorted(pins);inventory=sorted(profile['runtime']['code_inventory']);seen=set()
    for kind,index in snapshot['files']:
        need(kind in ('s','p') and type(index) is int and index>=0,'Manifest-indexed runtime file')
        entries=sources if kind=='s' else inventory;need(index<len(entries),'Runtime manifest index bounds');path=entries[index];expected=pins[path] if kind=='s' else profile['runtime']['code_inventory'][path]
        need((kind,index) not in seen and sha(path,check)==expected,'Actual qualified runtime file hash');seen.add((kind,index))
    need(_hex(snapshot['module_origins_sha256']) and integer(snapshot['module_count']) and snapshot['interpreter_sha256']==profile['runtime']['interpreter']['sha256'],'Runtime origin-map digest/interpreter')
    need(all(type(p['num_threads']) is int and 0<p['num_threads']<=2 for p in snapshot['threadpools']),'Two-thread numerical pools')
    for path,h in snapshot['native'].items():need(_hex(h) and sha(path,check)==h,'Saved host/dependency DLL bytes')


def _accounting(out,releases,current_inv,native,chain):
    previous_cpu=previous_wall=0.;begins={};ends={}
    for inv in range(current_inv+1):
        begin=read(out/f'i{inv:02d}.begin.json');need(begin['invocation']==inv and begin['release_sha256'] in releases,'Every invocation BEGIN and literal release')
        r=releases[begin['release_sha256']];need(r['invocation']==inv,'Same root invocation')
        need((begin['base_cpu'],begin['base_wall'],begin['slice_cpu'],begin['slice_wall'])==(r['base_cumulative_cpu_seconds'],r['base_cumulative_wall_seconds'],r['invocation_cpu_seconds'],r['invocation_wall_seconds']),'BEGIN matches exact root cumulative admission')
        need(all(loss(begin[k]) for k in ('base_cpu','base_wall','slice_cpu','slice_wall')) and begin['slice_cpu']>0 and begin['slice_wall']>0 and begin['base_cpu']+begin['slice_cpu']<=28800 and begin['base_wall']+begin['slice_wall']<=43200,'Finite nonreset global/slice budgets')
        need(begin['base_cpu']>=previous_cpu and begin['base_wall']>=previous_wall,'All prior including uncommitted work charged')
        if inv==0:need(begin['base_cpu']==begin['base_wall']==0,'Initial base zero')
        endpath=out/f'i{inv:02d}.end.json'
        if endpath.exists():
            end=read(endpath);need(end['invocation']==inv and end['release_sha256']==begin['release_sha256'] and type(end['completed']) is bool,'Same END invocation/release')
            need(loss(end['cumulative_cpu_seconds']) and loss(end['cumulative_wall_seconds']) and end['cumulative_cpu_seconds']>=begin['base_cpu'] and end['cumulative_wall_seconds']>=begin['base_wall'],'Actual terminal counters include base')
            previous_cpu=end['cumulative_cpu_seconds'];previous_wall=end['cumulative_wall_seconds'];ends[inv]=end
            need(end['completed']==(inv==current_inv),'Only final normal0 is complete')
        else:
            need(inv<current_inv,'Final actual normal0 requires preserved END');previous_cpu=begin['base_cpu']+begin['slice_cpu'];previous_wall=begin['base_wall']+begin['slice_wall']
        begins[inv]=begin
    need(native['pid']==begins[current_inv]['identity']['pid'] and previous_cpu<=28800 and previous_wall<=43200,'Actual terminal PID and global totals')
    release_to_inv={b['release_sha256']:i for i,b in begins.items()}
    for name,c,h in chain:
        inv=release_to_inv[c[6]];b=begins[inv];need(b['base_cpu']<=c[7]<=b['base_cpu']+b['slice_cpu'] and b['base_wall']<=c[8]<=b['base_wall']+b['slice_wall'],'Commit within owned admitted invocation')
        if inv in ends:need(c[7]<=ends[inv]['cumulative_cpu_seconds'] and c[8]<=ends[inv]['cumulative_wall_seconds'],'Terminal accounts include every complete query')
    return begins,ends,dict(cumulative_cpu_seconds=previous_cpu,cumulative_wall_seconds=previous_wall)


def verify_previous_native_chain(out,releases,digests,check=lambda:None):
    """Every continuation binds its actual prior root-terminal proof/charge."""
    out=Path(out);byinv={r['invocation']:(h,r) for h,r in releases.items()}
    need(len(byinv)==len(releases) and set(byinv)==set(range(max(byinv)+1)),'Complete canonical root-release invocation chain')
    verified=0
    for inv in range(1,len(byinv)):
        check();h,r=byinv[inv];previous_h,previous_r=byinv[inv-1]
        need(sha(r['previous_native_receipt_path'],check)==r['previous_native_receipt_sha256'],'Literal prior external native receipt')
        native=read(r['previous_native_receipt_path']);verify_native(native,previous_h,success=False)
        begin=read(out/f'i{inv-1:02d}.begin.json')
        need(native['pid']==begin['identity']['pid'] and native['output_directory']==str(out) and native['release_sha256']==begin['release_sha256'],'Prior actual root/PID/output/release')
        need(all(digests.get(name)==digest for name,digest in native['artifact_hashes'].items()),'All prior terminal retained bytes conserved')
        need(sha(r['resume_manifest_path'],check)==r['resume_manifest_sha256'],'Literal independently root-adopted continuation manifest')
        manifest=read(r['resume_manifest_path'])
        need(manifest['invocation']==inv-1 and manifest['binding_sha256']==r['input_binding_sha256'] and manifest['previous_begin']==f'i{inv-1:02d}.begin.json','Exact prior invocation/binding/BEGIN adoption')
        need(all(digests.get(name)==digest for name,digest in manifest['files'].items()),'ALL explicitly adopted prior retained bytes conserved')
        if manifest.get('previous_end'):
            need(manifest['previous_end']==f'i{inv-1:02d}.end.json' and manifest['previous_end'] in manifest['files'],'Exact authenticated END path')
            end=read(out/manifest['previous_end']);need(end['invocation']==inv-1 and end['release_sha256']==previous_h and end['completed'] is False,'Incomplete prior same-release actual accounting')
            cpu=end['cumulative_cpu_seconds'];wall=end['cumulative_wall_seconds']
        else:cpu=begin['base_cpu']+begin['slice_cpu'];wall=begin['base_wall']+begin['slice_wall']
        need(r['base_cumulative_cpu_seconds']>=cpu and r['base_cumulative_wall_seconds']>=wall,'Adopted ENDactuals or FULLmissing-END slice charged, no reset')
        verified+=1
    return verified


def verify_saved(out,native_path,*,native_sha256,release_path,release_sha256,profile_path,parent_path,census_path,check=lambda:None):
    out=Path(out);need(out.is_absolute() and out.resolve()==out,'Canonical saved output path')
    need(sha(native_path,check)==native_sha256 and sha(release_path,check)==release_sha256,'Root-supplied literal actual-native/release hashes')
    native=read(native_path);release=read(release_path);verify_native(native,release_sha256,success=True)
    need(native['output_directory']==release['output_directory']==str(out) and release['approved_phases']==[PHASE] and release['normal_only_transport_diagnostic_permission'] is True,'Root terminal/output/diagnostic authority')
    frozen=read(out/'FROZEN.json');resultdoc=read(out/'RESULT.json');complete=read(out/'COMPLETE.json');verify_binding(frozen,release)
    need(complete['complete'] is True and complete['complete_queries']==resultdoc['complete_queries']==318 and complete['journal_head']==resultdoc['journal_head'],'Complete318-query terminal journal head')
    need(set(complete['files'])=={'FROZEN.json','RESULT.json'} and all(sha(out/name,check)==h for name,h in complete['files'].items()),'COMPLETE root hashes, not substitute for payload traversal')
    verify_sources(release['source_hashes'],check)
    need(sha(release['protocol_path'],check)==release['protocol_sha256'],'Exact frozen protocol bytes')
    need(sha(profile_path,check)=='961fc8c5e9fa4bb42fb0dcbd21d5af9bf4259f56632bb2625967a036716452e6' and sha(parent_path,check)==PARENT_SHA and sha(census_path,check)==CENSUS_SHA,'Accepted runtime/cache/census manifest bytes')
    profile=read(profile_path);parent=read(parent_path);vocab=tuple(parent['vocabulary']);need(len(vocab)==106 and tuple(parent['capture_order'][3:])==FIT,'Canonical106queries/four originalfit captures')
    provider=Inventory(vocab);bindings=frozen['bindings'];need(tuple(b['capture'] for b in bindings)==FIT and sum(b['raw_rows'] for b in bindings)==6228935,'Entire original population')
    binding=hashlib.sha256(json.dumps(dict(protocol=release['protocol_sha256'],sources=release['source_hashes'],parent=PARENT_SHA,census=CENSUS_SHA,inputs=bindings),sort_keys=True,separators=(',',':')).encode()).hexdigest();need(binding==release['input_binding_sha256'],'Recomputed exact scientific/source/input binding')
    expected_raw={};selected={};full={}
    with Path(census_path).open(encoding='utf-8',newline='') as stream:
        for row in csv.DictReader(stream,delimiter='\t'):
            q,b,s=(int(row[k]) for k in ('query','bit','state'))
            need(q in vocab and 0<=b<64 and s in (0,1) and (q,b,s) not in full,'Complete unique accepted census states')
            full[(q,b,s)]=tuple(int(row[c+'_full']) for c in parent['capture_order']);selected[(q,b,s)]=tuple(int(row[c+'_selected']) for c in parent['capture_order'])
    need(len(full)==106*128,'All known physical states')
    for ordinal,b in enumerate(bindings,3):
        entry=parent['captures'][ordinal];need(b['ordinal']==entry['capture_code']==ordinal and b['capture']==entry['capture'] and b['raw_rows']==entry['raw_rows'],'Exact original capture ordinal/whole rows')
        need(b['raw_sha256']==entry['raw_sha256'] and b['cache_sha256']==entry['arrays']['cache.npy']['sha256'] and b['times_sha256']==entry['arrays']['timestamps.npy']['sha256'] and b['selected_rows']==entry['selected_rows'],'Original typed input hashes/counts')
        need(sha(entry['completion_path'],check)==entry['completion_sha256'],'Original child completion proof')
        for path,h in ((entry['raw_path'],b['raw_sha256']),(entry['arrays']['cache.npy']['path'],b['cache_sha256']),(entry['arrays']['timestamps.npy']['path'],b['times_sha256'])):need(sha(path,check)==h,'Current byte-only input provenance, not raw numerical replay')
        counts={q:full[(q,0,0)][ordinal]+full[(q,0,1)][ordinal] for q in vocab};unknown=b['raw_rows']-sum(counts.values());need(unknown>=0,'Known-query source census bounded')
        for q in vocab:
            need(all(full[(q,bit,0)][ordinal]+full[(q,bit,1)][ordinal]==counts[q] for bit in range(64)),'Known all-DLC8 physical-bit census')
        need(tuple(q for q,n in b['query_selected_counts'])==vocab and all(type(n) is int and 0<=n<=256 for q,n in b['query_selected_counts']) and sum(n for q,n in b['query_selected_counts'])==b['selected_rows'],'Canonical106query selectedcounts/total')
        need(tuple((q,selected[(q,0,0)][ordinal]+selected[(q,0,1)][ordinal]) for q in vocab)==tuple(tuple(item) for item in b['query_selected_counts']),'Independent selectedbit0 query-count lineage')
        expected_raw[b['capture']]=dict(raw_rows=b['raw_rows'],raw_active_bits=64*b['raw_rows'],known_query_rows=counts,unknown_rows=unknown,unknown_active_bits=64*unknown)
    for capture,raw in expected_raw.items():
        saved=resultdoc['result']['raw_counters'][capture]
        need(all(saved[key]==raw[key] for key in ('raw_rows','raw_active_bits','unknown_rows','unknown_active_bits')) and {int(q):n for q,n in saved['known_query_rows'].items()}==raw['known_query_rows'],'Independent old-census capture/query counts')
    for key in ('input_hashes_before','input_hashes_after'):need(resultdoc[key]==dict(files=12,complete_hashes_verified=True),'Full12 input pre/post proof')
    _runtime(frozen['runtime'],profile,release['source_hashes'],check);_runtime(resultdoc['runtime_after'],profile,release['source_hashes'],check)
    need(frozen['runtime']['threadpools']==resultdoc['runtime_after']['threadpools'],'Saved pool configuration conserved')
    releases={release_sha256:release}
    if release['invocation']:
        need(sha(release['resume_manifest_path'],check)==release['resume_manifest_sha256'],'Latest authenticated explicit continuation manifest');manifest=read(release['resume_manifest_path'])
        for h,path in manifest['root_releases'].items():need(sha(path,check)==h,'All previous literal root releases');releases[h]=read(path)
        for name,h in manifest['files'].items():need(sha(out/name,check)==h,'All pre-continuation retained bytes conserved')
    for h,r in releases.items():need(r['source_hashes']==release['source_hashes'] and r['input_binding_sha256']==binding and r['protocol_sha256']==release['protocol_sha256'] and r['approved_phases']==[PHASE],'Unchanged method/source/input across invocationchain')
    release_inv={h:r['invocation'] for h,r in releases.items()}
    decoded,chain,used,digests=verify_chain(out,provider,binding,complete['journal_head'],release_inv,check=check)
    prior_native_proofs=verify_previous_native_chain(out,releases,digests,check)
    begins,ends,usage=_accounting(out,releases,release['invocation'],native,chain)
    need(native['artifact_hashes']==digests,'Root terminal receipt binds ALL retained file hashes')
    need(type(complete['peak_host_bytes']) is int and 0<complete['peak_host_bytes']<=1024**3,'Saved guarded peak within1GiB')
    roots={'FROZEN.json','RESULT.json','COMPLETE.json'}|{f'i{i:02d}.{kind}.json' for i in range(release['invocation']+1) for kind in ('begin','end') if(out/f'i{i:02d}.{kind}.json').exists()}
    orphans=set(digests)-used-roots
    need(all(re.fullmatch(r'[pc]\d{3}i\d{2}\.(gz|json)',name) for name in orphans),'Every retained file accounted, no hidden additions')
    need(sum((out/n).stat().st_size for n in roots)<=192*1024 and sum((out/n).stat().st_size for n in orphans)<=128*1024 and sum(p.stat().st_size for p in out.iterdir())<=8*1024**2,'Global root/orphan/output bounds, never invocation capreset')
    for (partition,q),records in decoded.items():
        for row in records:
            train=row['fitroles'];ordinals=[parent['capture_order'].index(c) for c in train]
            for r in row['records']:
                field=r['field'];m=r['model'];present=any(f.key==field.key for f in active_fields(q,partition,8))
                n=sum(dict(bindings[i-3]['query_selected_counts'])[q] for i in ordinals) if present else 0
                need(m.selected_rows==n,'Independent selected target-row population')
                expected=tuple((sum(selected[(q,bit,1)][i] for i in ordinals)+.5)/(n+1.) for bit in field.bits) if present else (.5,)*len(field.bits)
                need(m.prior_probabilities==expected,'Exact selected-state Jeffreys prior lineage')
                percap={c:dict(bindings[parent['capture_order'].index(c)-3]['query_selected_counts'])[q] if present else 0 for c in train}
                need(tuple(c for c,n in m.matched_capture_counts)==tuple(train) and all(type(n) is int and 0<=n<=percap[c] for c,n in m.matched_capture_counts) and sum(n for c,n in m.matched_capture_counts)==m.matched_rows,'Matched selected subset capture counts')
                if m.parent is None:need(m.matched_rows==m.selected_rows and m.selected_identity_sha256==m.matched_identity_sha256,'NULL uses ALL selected rows')
                if m.fit_available:need(sum(n>=32 for c,n in m.matched_capture_counts)>=2,'Available model needs32EACH2 matched captures')
                count_pass=sum(n>=32 for n in percap.values())>=2
                need(r['losses']['groups']['count_floor_failure']['opportunities']==(0 if count_pass else r['losses']['rows']),'Independent oldquery count-floor stratum')
                need(r['losses']['rows']==(expected_raw[row['capture']]['known_query_rows'][q] if present else 0),'ALL full known head opportunities, including absent variants')
    rebuilt=reconstruct(decoded,provider,expected_raw);compare_result(resultdoc['result'],rebuilt)
    return dict(passed=True,artifact_arithmetic_verified=True,queries=318,declared_heads=10176,retained_files=len(digests),orphan_files=sorted(orphans),journal_head=complete['journal_head'],usage=usage,classes=[dict(partition=c['partition'],independent_decision=c['decision'],numerically_verified_advancement=c['numerically_verified_advancement'],numerical_ambiguity=c['numerical_ambiguity']) for c in rebuilt],prior_native_receipts_verified=prior_native_proofs,native_receipt_sha256=native_sha256,terminal_release_sha256=release_sha256,scope='Saved artifact/internal arithmetic/provenance only; no independent raw membership, parent selection, fitted coefficient or every-likelihood replay. No detector/attack/F1 or operational qualification.',goal_complete=False)
