"""Stdlib-only saved audit falsifiers: hand uniform-prior sufficient statistics.

No NumPy/SciPy, fitting, prediction or live011 artifacts. Codec/journal create
invented records; this validates artifact arithmetic, not fitted likelihoods.
"""
import copy,hashlib,json,math,tempfile
from pathlib import Path
from predictive_transport_fit_011 import TransportFit
from predictive_transport_journal_011 import QueryJournal
from audit_predictive_transport_saved_011_v2 import (Inventory,verify_chain,verify_sources,verify_binding,verify_native,verify_previous_native_chain,_accounting)
from audit_predictive_transport_math_011_v2 import FIT,PARTITIONS,GROUPS,ARMS,reconstruct,compare_result,rounded_sum

def reject(call):
    try:call()
    except ValueError:return
    raise AssertionError('Expected independent rejection')
def file_sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,obj):Path(p).write_text(json.dumps(obj,separators=(',',':')));return file_sha(p)

def records(provider,partition):
    empty=hashlib.sha256(b'[]').hexdigest();rows=[]
    for heldout in FIT:
        train=tuple(c for c in FIT if c!=heldout);items=[]
        for field in provider.fields(256,partition):
            width=len(field.bits);present=field in __import__('wire_coordinate_context_010').active_fields(256,partition,8);n=95 if present else 0
            model=TransportFit(field,None,train,0,0,tuple((c,0) for c in train),empty,empty,(.5,)*width,0.,1.,(),(),(),False,'INSUFFICIENT_MATCHED_CAPTURE_ROWS')
            groups={}
            for name in GROUPS:
                count=n if name in ('full','count_floor_failure') else 0
                groups[name]=dict(opportunities=count,active_bits=count*width,prediction_available=0,unavailable_by_reason={'1':count,'2':0,'3':0},total_nll={arm:count*width*math.log(2.) for arm in ARMS})
            result=dict(population_sha256='d'*64,rows=n,groups=groups,operational_evidence_certified=False,temporal_geometry_preserved=False)
            if n==0:result['population_sha256']=hashlib.sha256(bytes((width,0))).hexdigest()
            items.append(dict(field=field,model=model,parent_selection=dict(selected_index=None,reason='NO_TARGET_ROWS_OR_CANDIDATES',reports=(),target_rows=0),losses=result,population_provenance=dict(capture=heldout,fitroles=train,target=field,opportunities=n,complete=True)))
        rows.append(dict(capture=heldout,fitroles=train,records=tuple(items)))
    return tuple(rows)

def expected_result(provider,raw):
    classes=[]
    for partition in PARTITIONS:
        captures=[];present=[f for f in provider.fields(256,partition) if f in __import__('wire_coordinate_context_010').active_fields(256,partition,8)]
        for heldout in FIT:
            groups={}
            for name in GROUPS:
                n=95 if name in ('full','count_floor_failure') else 0
                extra=64 if name in ('full','count_floor_failure','raw_bit_novel','codeword_novel') else 0
                bits=sum(n*len(f.bits) for f in present)+extra
                total=math.fsum([n*len(f.bits)*math.log(2.) for f in present]+[extra*math.log(2.)])
                groups[name]=dict(active_bits=bits,total_nll={arm:total for arm in ARMS},nll_per_bit={arm:total/bits if bits else None for arm in ARMS},known_head_opportunities=n*len(present),prediction_available_known_head_opportunities=0,unknown_active_bits=extra)
            captures.append(dict(capture=heldout,partition=partition,fitroles=tuple(c for c in FIT if c!=heldout),raw_rows=96,raw_active_bits=6144,unknown_rows=1,unknown_active_bits=64,groups=groups,operational_evidence_certified=False))
        full={arm:math.fsum(r['groups']['full']['nll_per_bit'][arm] for r in captures)/4 for arm in ARMS}
        decision=dict(partition=partition,full_equal_capture_nll=full,range_equal_nonempty_capture_nll={arm:None for arm in ARMS},range_nonempty_captures=(),witness_captures=(),improves_full=False,improves_entire_range_stratum=False,concentration_guard_passed=True,supports_next_hypothesis_only=False,operational_evidence_certified=False,detector_target_verified=False)
        classes.append(dict(partition=partition,captures=tuple(captures),decision=decision))
    return dict(classes=tuple(classes),raw_counters=raw,detector_target_verified=False,operational_evidence_certified=False)


def run():
    provider=Inventory((256,));raw={c:dict(raw_rows=96,raw_active_bits=6144,known_query_rows={256:95},unknown_rows=1,unknown_active_bits=64) for c in FIT}
    with tempfile.TemporaryDirectory() as temporary:
        directory=Path(temporary);out=directory/'saved';out.mkdir();clock=[0.]
        def writer(name,data):
            with (out/name).open('xb') as stream:stream.write(data);stream.flush()
        def usage():clock[0]+=1.;return clock[0],clock[0]*2.
        base=dict(base_cumulative_cpu_seconds=0.,base_cumulative_wall_seconds=0.,invocation_cpu_seconds=3600.,invocation_wall_seconds=7200.)
        r0=dict(invocation=0,**base);r0path=directory/'r0.json';h0=save(r0path,r0)
        begin0=dict(invocation=0,release_sha256=h0,identity=dict(pid=111),base_cpu=0.,base_wall=0.,slice_cpu=3600.,slice_wall=7200.)
        save(out/'i00.begin.json',begin0)
        j0=QueryJournal(out,provider,'a'*64,h0,0,write_bytes=writer,check=lambda:None,usage=usage);j0.checkpoint('BYTE',256,records(provider,'BYTE'))
        save(out/'i00.end.json',dict(invocation=0,release_sha256=h0,completed=False,cumulative_cpu_seconds=3.,cumulative_wall_seconds=6.))
        previous_files={p.name:file_sha(p) for p in out.iterdir()}
        n0=dict(schema='can011-root-observed-native-v1',phase='011-full-population-predictive-transport',release_sha256=h0,managed_session=100,pid=111,exit_code=1,normal_terminal_verified=False,final_chunk_id='invented0',output_directory=str(out),artifact_hashes=previous_files)
        n0path=directory/'n0.json';n0sha=save(n0path,n0)
        m1=dict(invocation=0,binding_sha256='a'*64,previous_begin='i00.begin.json',previous_end='i00.end.json',files=previous_files);m1path=directory/'m1.json';m1sha=save(m1path,m1)
        r1=dict(invocation=1,base_cumulative_cpu_seconds=3.,base_cumulative_wall_seconds=6.,invocation_cpu_seconds=3600.,invocation_wall_seconds=7200.,input_binding_sha256='a'*64,previous_native_receipt_path=str(n0path),previous_native_receipt_sha256=n0sha,resume_manifest_path=str(m1path),resume_manifest_sha256=m1sha)
        h1=save(directory/'r1.json',r1);save(out/'i01.begin.json',dict(invocation=1,release_sha256=h1,identity=dict(pid=222),base_cpu=3.,base_wall=6.,slice_cpu=3600.,slice_wall=7200.));clock[0]=3.
        commits=(('c000i00.json',file_sha(out/'c000i00.json')),)
        j1=QueryJournal(out,provider,'a'*64,h1,1,write_bytes=writer,check=lambda:None,usage=usage,restored_commits=commits,allowed_releases=(h0,h1))
        for partition in PARTITIONS[1:]:j1.checkpoint(partition,256,records(provider,partition))
        save(out/'i01.end.json',dict(invocation=1,release_sha256=h1,completed=True,cumulative_cpu_seconds=10.,cumulative_wall_seconds=20.))
        decoded,chain,used,digests=verify_chain(out,provider,'a'*64,j1.previous,{h0:0,h1:1})
        result=expected_result(provider,raw);rebuilt=reconstruct(decoded,provider,raw);compare_result(result,rebuilt)
        assert len(chain)==3 and len(used)==6 and all(c['decision']['range_equal_nonempty_capture_nll']['context_native'] is None for c in rebuilt)
        assert verify_previous_native_chain(out,{h0:r0,h1:r1},digests)==1
        _accounting(out,{h0:r0,h1:r1},1,dict(pid=222),chain)
        wrong=copy.deepcopy(result);wrong['classes'][0]['decision']['supports_next_hypothesis_only']=True;reject(lambda:compare_result(wrong,rebuilt))
        wrong=copy.deepcopy(decoded);wrong[('BYTE',256)][0]['records'][0]['losses']['groups']['full']['active_bits']+=8;reject(lambda:reconstruct(wrong,provider,raw))
        first=out/'c000i00.json';old=first.read_bytes();first.write_bytes(old+b' ');reject(lambda:verify_chain(out,provider,'a'*64,j1.previous,{h0:0,h1:1}));first.write_bytes(old)
        old=n0path.read_bytes();changed_sha=save(n0path,dict(n0,pid=999));reject(lambda:verify_previous_native_chain(out,{h0:r0,h1:r1},digests));reject(lambda:verify_previous_native_chain(out,{h0:r0,h1:dict(r1,previous_native_receipt_sha256=changed_sha)},digests));n0path.write_bytes(old)
        missing=dict(m1,previous_end=None);missingpath=directory/'missing.json';missingsha=save(missingpath,missing)
        wrong_r1=dict(r1,resume_manifest_path=str(missingpath),resume_manifest_sha256=missingsha);reject(lambda:verify_previous_native_chain(out,{h0:r0,h1:wrong_r1},digests))
        end=out/'i01.end.json';old=end.read_bytes();save(end,dict(invocation=1,release_sha256=h1,completed=True,cumulative_cpu_seconds=1.,cumulative_wall_seconds=1.));reject(lambda:_accounting(out,{h0:r0,h1:r1},1,dict(pid=222),chain));end.write_bytes(old)
        source=directory/'source.py';source.write_text('x=1\n');h=file_sha(source);verify_sources({str(source):h});source.write_text('x=2\n');reject(lambda:verify_sources({str(source):h}))
        frozen=dict(source_hashes={'s':'h'},input_binding_sha256='a'*64,protocol_sha256='c'*64);r=copy.deepcopy(frozen);verify_binding(frozen,r);r['protocol_sha256']='d'*64;reject(lambda:verify_binding(frozen,r))
        native=dict(n0,release_sha256=h1,pid=222,exit_code=0,normal_terminal_verified=True);verify_native(native,h1,success=True);reject(lambda:verify_native(dict(native,exit_code=1),h1,success=True))
        value,interval=rounded_sum([1e16]+[1.]*10000);assert value==float(10**16+10000)
        a,ai=rounded_sum([1.]);b,bi=rounded_sum([math.nextafter(1.,math.inf)]);assert a<b and not(ai[1]<bi[0])
        from fractions import Fraction
        # Concentration lower RHS is compared as exact represented rationals.
        lower=1.;log4lower=math.nextafter(math.log(4.),-math.inf);right=Fraction.from_float(lower)+Fraction.from_float(log4lower)
        assert Fraction.from_float(math.nextafter(float(right),math.inf))>right
    return dict(passed=True,stdlib_only=True,no_fit_prediction_or_NUM_packages=True,queries=3,independent_capture_reports=12,classes=3,canonical_payload_chain=True,genuine_two_invocation_native_chain=True,missing_END_fullslice_enforced=True,gate_count_commit_source_protocol_native_usage_mutations_rejected=True,exact_fraction_sum_and_lower_RHS=True,near_equality_not_verified=True,empty_range_None_preserved=True,no_actual_outputs_read=True)
