"""Execution-only003 necessary-screen adapter for exact byte-only vocabulary provenance.
The original accepted LearningScreen/FittingCache/NLL/mean mathematics is reused
unchanged. No metadata vocabulary NPY or raw recording is parsed. Only the exact
pinned vocabulary file is added to the original numerical-suffix byte allowlist.
Nonempty screen is not candidate acceptance; actual failure needs separate review.
"""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_key]='2'
import argparse
import json
from pathlib import Path
import re
import time
import screen_learning_003 as original
ROOT=original.ROOT
EXPERIMENT=original.EXPERIMENT
OLD=original.OLD
BANK=original.BANK
CACHE=original.CACHE
METADATA=original.METADATA
METHOD=original.METHOD
METHOD_SHA=original.METHOD_SHA
FORMAT_SHA=original.FORMAT_SHA
CACHE_SHA=original.CACHE_SHA
BRIEF=original.BRIEF
REGISTRY=original.REGISTRY
BRIEF_SHA=original.BRIEF_SHA
REGISTRY_SHA=original.REGISTRY_SHA
SEEDS=original.SEEDS
ROWS,QUERIES,BITS=original.ROWS,original.QUERIES,original.BITS
need=original.need
read=original.read
sha=original.sha
maps=original.maps
canonical=original.canonical
verify_audit=original.verify_audit
phase_context=original.phase_context
profile_context=original.profile_context
accepted_phase_sources=original.accepted_phase_sources
byte_only_payload=original.byte_only_payload
immutable_freeze=original.immutable_freeze
LearningScreen=original.LearningScreen
FittingCache=original.FittingCache
Guard=original.Guard
proper_nll=original.proper_nll
np=None
VOCABULARY=METADATA.parent/'vocabulary.npy'
VOCABULARY_SHA='0adcfa48bc0ad11302554199b4b4b7dc239227f804a2d122400b7aef7c746023'
# Same immutable byte-only selector identity as accepted bank-audit v2 amendment.
SELECTOR=ROOT/'experiments/001-decoded-causal-context/FIT_ROWS.npz'
SELECTOR_SHA='81fd5689126a5a07ced589383572a00b01582ad5d3f4278e5697c76634df3ba7'
AMENDMENT=ROOT/'LEARNING_SCREEN_EXECUTION_AMENDMENT_003_v2.json'
AMENDMENT_SHA='ec93d527f037e7f0d16c6d889c68a56d00955216c0753a0d4917687c1879b00c'

def load_numpy():
    global np
    original.load_numpy();np=original.np

def required_sources():
    return original.required_sources()|{str(Path(__file__).resolve()),str(Path(__file__).with_name('test_screen_learning_003_v2.py').resolve())}

def verify_sources(release,guard=lambda:None):
    sources=release.get('source_hashes',{});reviews=release.get('review_receipts',{})
    for name,schema,expected in (('LEARNING_SCREEN_SOURCE_ACCEPTANCE_003.json','can-learning-screen-source-acceptance-003-v1',original.required_sources()),('LEARNING_SCREEN_V2_SOURCE_ACCEPTANCE_003.json','can-learning-screen-v2-source-acceptance-003-v1',required_sources())):
        path=ROOT/name;need(reviews.get(str(path))==sha(path,guard),'Both original and adapter source receipts required');accepted=read(path)
        need(accepted.get('schema')==schema and accepted.get('passed') is True and expected<=set(sources),'Exact accepted original/adapter source schema/set')
        for p in expected:need(accepted.get('source_hashes',{}).get(p)==sources[p]==sha(p,guard),'Original/adapter source changed')

def amendment_binding(release,guard=lambda:None):
    need(release['input_hashes'].get(str(AMENDMENT))==AMENDMENT_SHA==sha(AMENDMENT,guard),'Exact root vocabulary-only execution amendment binding')
    a=read(AMENDMENT);acceptance=ROOT/'LEARNING_SCREEN_SOURCE_ACCEPTANCE_003.json'
    need(a.get('schema')=='can003-learning-screen-execution-amendment-v2' and a.get('method_sha256')==METHOD_SHA and a.get('format_sha256')==FORMAT_SHA and a.get('original_core_path')==str(Path(original.__file__).resolve()) and a.get('original_core_sha256')==sha(original.__file__,guard) and a.get('original_source_acceptance_sha256')==sha(acceptance,guard) and a.get('vocabulary_path')==str(VOCABULARY) and a.get('vocabulary_sha256')==VOCABULARY_SHA and a.get('numerical_execution_approved') is False and a.get('test_permission') is False,'Original screen/accepted source/vocabulary/unchanged scope amendment differs')

def vocabulary_binding(rootmap,bank_phase,reference_phase,guard=lambda:None):
    path=canonical(VOCABULARY);need(path==METADATA.parent/'vocabulary.npy','Only exact canonical metadata vocabulary is eligible')
    need(rootmap.get(str(CACHE))==CACHE_SHA==sha(CACHE,guard),'Exact preparation manifest binding')
    h=read(CACHE)['source_hashes'].get(str(path))
    need(h==VOCABULARY_SHA==rootmap.get(str(path))==bank_phase['input_hashes'].get(str(path))==reference_phase['input_hashes'].get(str(path))==sha(path,guard),'Vocabulary requires SAME accepted preparation/original bank/reference/root/current byte identity')
    return path,h

def selector_binding(rootmap,bank_phase,reference_phase,guard=lambda:None):
    path=canonical(SELECTOR)
    need(path==ROOT/'experiments/001-decoded-causal-context/FIT_ROWS.npz','Exact immutable selected fitting metadata path')
    need(rootmap.get(str(CACHE))==CACHE_SHA==sha(CACHE,guard),'Accepted preparation selector lineage')
    need(read(CACHE)['source_hashes'].get(str(path))==SELECTOR_SHA==rootmap.get(str(path))==bank_phase['input_hashes'].get(str(path))==reference_phase['input_hashes'].get(str(path))==sha(path,guard),'Exact selector requires SAME preparation/bank/reference/root/current byte identity')
    return path,SELECTOR_SHA

def allowed_payload(path,fitfiles,vocabulary,selector=None):
    path=canonical(path)
    if path.suffix.lower() not in ('.npy','.npz'):return
    need(not path.name.lower().endswith(('.cal.npy','.test.npy')) and (path.is_relative_to(BANK) or path.is_relative_to(CACHE.parent) or path in fitfiles or path==vocabulary==VOCABULARY or path==selector==SELECTOR),'Only bank/cache, exact original fitfiles/selector/vocabulary numerical byte bindings are permitted')

def provenance(release,guard):
    rootmap=maps(release);audit_path=canonical(release['bank_audit_receipt']);audit_freeze=audit_path.with_name('FROZEN.json')
    need(audit_path.parent.parent==EXPERIMENT and re.fullmatch('bank-audit-attempt-[0-9]+',audit_path.parent.name) and audit_path.name=='AUDIT.json','Canonical actual bank audit')
    need(rootmap.get(str(audit_path))==sha(audit_path,guard) and rootmap.get(str(audit_freeze))==sha(audit_freeze,guard),'Actual audit/freeze must be root bound')
    audit=read(audit_path);verify_audit(audit,release);af=read(audit_freeze);ap=canonical(af['root_release'])
    tp=canonical(release['bank_audit_terminal_receipt']);need(rootmap.get(str(tp))==sha(tp,guard),'Actual audit terminal receipt root-bound');terminal=read(tp)
    need(terminal.get('schema')=='bank003-audit-terminal-v1' and terminal.get('complete') is True and terminal.get('verified_dead') is True and terminal.get('audit_path')==str(audit_path) and terminal.get('audit_sha256')==rootmap[str(audit_path)] and type(terminal.get('worker_pid')) is int and terminal['worker_pid']>0 and terminal['worker_pid'] in release['terminal_workers'],'Exact actual audit worker terminal proof')
    need(rootmap.get(str(ap))==af['root_release_sha256']==audit['root_release_sha256']==sha(ap,guard),'Original audit release binding')
    ar=read(ap);am=maps(ar);need(af['bindings']==am and ar.get('schema')=='can003-owned-bank-audit-release-v1' and ar.get('passed') is True and ar.get('approved_phases')==['003-bank-audit'] and ar.get('method_sha256')==METHOD_SHA and ar.get('format_sha256')==FORMAT_SHA,'Exact original audit source/input maps')
    auditor=str(Path(__file__).with_name('audit_bank_003.py').resolve());need(audit.get('auditor_sha256')==ar['source_hashes'].get(auditor)==rootmap.get(auditor),'Actual independent audit code identity')
    releases=[ar];br=canonical(audit['bank_release_path']);need(rootmap.get(str(br))==audit['bank_release_sha256']==sha(br,guard),'Original bank release binding');bp=read(br);releases.append(bp)
    frozen=read(BANK/'FROZEN.json');reference=read(BANK/'REFERENCE.json')
    phase_context(ar,frozen['device'])
    need(bp.get('schema')=='can003-owned-fitting-bank-release-v1' and bp.get('passed') is True and bp.get('approved_phases')==['003-bank'] and bp.get('method_sha256')==METHOD_SHA and bp.get('format_sha256')==FORMAT_SHA and bp['input_hashes'].get(str(CACHE))==CACHE_SHA and bp.get('device')==frozen['device'] and all(bp[k]==frozen[k] for k in ('source_hashes','input_hashes','review_receipts')),'Original exact bank phase/freeze maps')
    refpaths=[canonical(p) for p,h in ar['phase_releases'].items() if h==reference['release_sha256']];need(len(refpaths)==1,'Unique original reference release')
    rp=refpaths[0];need(rootmap.get(str(rp))==reference['release_sha256']==sha(rp,guard),'Original reference release root binding');rr=read(rp);releases.append(rr)
    need(rr.get('schema')=='can003-owned-fitting-reference-release-v1' and rr.get('passed') is True and rr.get('approved_phases')==['003-reference'] and rr.get('method_sha256')==METHOD_SHA and rr.get('format_sha256')==FORMAT_SHA and rr['input_hashes'].get(str(BANK/'BANK.json'))==audit['bank_sha256'] and rr['input_hashes'].get(str(BANK/'FROZEN.json'))==audit['bank_freeze_sha256'],'Exact reference phase/bank identity')
    phase_context(rr,frozen['device']);profile_context(rr,rootmap,frozen['device'],guard)
    for receipt,phase in (('BANK_AUDITOR_SOURCE_ACCEPTANCE_003.json',ar),('BANK_SOURCE_ACCEPTANCE_003.json',bp),('BANK_SOURCE_ACCEPTANCE_003.json',rr)):
        p=ROOT/receipt;v=read(p);schema='independent-bank-auditor-source-review-003-v2' if receipt.startswith('BANK_AUDITOR') else 'can-bank-source-acceptance-003-v1'
        need(v.get('schema')==schema and v.get('passed') is True and v.get('source_hashes') and phase['review_receipts'].get(str(p))==rootmap.get(str(p))==sha(p,guard),'Original accepted phase sources required')
        need(accepted_phase_sources('auditor' if receipt.startswith('BANK_AUDITOR') else 'writer')<=set(v['source_hashes']),'Every mandatory reviewed phase source required')
        need(all(phase['source_hashes'].get(s)==rootmap.get(s)==h for s,h in v['source_hashes'].items()),'Reviewed source identity differs')
    for phase in releases:
        for p,h in maps(phase).items():need(rootmap.get(p)==h,'All original transitive maps must match root')
    for record in audit['final_model_provenance']:
        status=read(record['status_path']);config=read(record['config_path'])
        need(status.get('status')=='complete' and status.get('formal_model') is True and status.get('epoch')==20 and status.get('seed')==record['seed'] and status.get('checkpoint_sha256')==record['checkpoint_sha256'] and status.get('config_sha256')==record['config_sha256'] and type(status.get('pid')) is int and status['pid'] in release['terminal_workers'] and config.get('epochs')==20 and config.get('pilot_steps')==0 and config.get('seed')==record['seed'],'Audited final-model small JSON/terminal lineage')
    vocabulary,vocabulary_sha=vocabulary_binding(rootmap,bp,rr,guard)
    selector,selector_sha=selector_binding(rootmap,bp,rr,guard)
    fitfiles={(METADATA.parent/r['file']).resolve() for r in read(METADATA)['segments'] if r['split']=='train'}
    for p,h in rootmap.items():
        allowed_payload(p,fitfiles,vocabulary,selector)
        need(sha(p,guard)==h,'Consumed source/bank/cache/transitive artifact changed')
    return audit,rootmap

def run(args):
    out=canonical(args.out);rp=canonical(args.review);need(out.parent==EXPERIMENT and re.fullmatch('learning-screen-attempt-[0-9]+',out.name) and not out.exists(),'Fresh fixed003 screen output')
    release=read(rp);initial=sha(rp);need(release.get('schema')=='can003-owned-learning-screen-release-v1' and release.get('passed') is True and release.get('approved_phases')==['003-learning-screen'] and release.get('method_sha256')==METHOD_SHA==sha(METHOD) and release.get('format_sha256')==FORMAT_SHA and release.get('cache_manifest_sha256')==CACHE_SHA,'Exact necessary-screen phase only')
    bindings=maps(release);verify_sources(release);amendment_binding(release)
    core_review=ROOT/'WITNESS_CORE_SOURCE_ACCEPTANCE_003.json';core=read(core_review)
    need(core.get('schema')=='can-witness-core-source-acceptance-003-v1' and core.get('passed') is True and release['review_receipts'].get(str(core_review))==sha(core_review) and {str(Path(__file__).with_name(n).resolve()) for n in ('witness_gate_003.py','test_witness_gate_003.py','network_002.py','network_003.py','inference_003.py','scoring_003.py')}<=set(core['source_hashes']) and all(release['source_hashes'].get(p)==h for p,h in core['source_hashes'].items()),'Exact independently accepted witness NLL reduction dependency')
    need(all(release['input_hashes'].get(str(p))==h==sha(p) for p,h in ((BRIEF,BRIEF_SHA),(REGISTRY,REGISTRY_SHA))) and read(BRIEF).get('method_sha256')==METHOD_SHA,'Frozen necessary implication brief/phase registry must be root bound')
    from run_owned_audit import numerical_lease,resources,process_live
    from resource_budget_003 import check_budget
    def terminal():
        need(read(ROOT/'EXPERIMENT_LEDGER.json').get('owned_serial_queue') is None,'Serial queue blocks screen');workers=release.get('terminal_workers');need(type(workers) is list and workers and all(type(p) is int and p>0 and not process_live(p) for p in workers),'Explicit terminal prior workers')
    terminal()
    with numerical_lease(ROOT,'003-learning-screen',out=out):
        guard=Guard(out,resources,check_budget);guard.check(force=True);terminal();audit,bindings=provenance(release,guard.check)
        out.mkdir()
        def write(name,value):
            data=(json.dumps(value,indent=2,allow_nan=False)+'\n').encode();guard.check(len(data),True)
            with (out/name).open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
        try:
            write('FROZEN.json',dict(schema='learning003-screen-freeze-v1',release_path=str(rp),release_sha256=initial,bindings=bindings,proof=__doc__))
            own_freeze=sha(out/'FROZEN.json',guard.check)
            load_numpy();import audit_bank_003 as codecs;codecs.load_numpy()
            cache=FittingCache(bindings,guard.check);codecs.check_descriptor(cache.specs,cache.qualification,cache.vocab)
            need(cache.bytes+QUERIES*(12*8+256)+64*1024**2<=2*1024**3,'Cache plus conservative full binary-loss/identity working plan exceeds2GiB');screen=LearningScreen(cache.tasks,cache.captures)
            bank=read(BANK/'BANK.json');freeze_sha=sha(BANK/'FROZEN.json',guard.check);need(bank['complete'] is True and bank['seed_order']==list(SEEDS) and bank['logit_paths']==['P0full','P0metadata','P1full','P1metadata'] and len(bank['batches'])==342,'Complete fixed bank path geometry')
            qtotal=btotal=0;artifacts={};rowtotal=0
            for number,entry in enumerate(bank['batches']):
                guard.check();lo=number*512;hi=min(ROWS,lo+512);directory=canonical(BANK/entry['directory']);need(directory.parent==BANK/'batches'/f'batch-{number:04d}' and re.fullmatch('attempt-[0-9]+',directory.name),'Fixed bank batch namespace')
                receipt_path=directory/'COMPLETE.json';need(sha(receipt_path,guard.check)==entry['completion_sha256'],'Audited complete bank receipt changed');r=read(receipt_path)
                need(r['schema']=='can003-bank-batch-v1' and r['batch']==number and r['lo']==lo and r['hi']==hi and r['source_rows']==hi-lo and r['freeze_sha256']==freeze_sha,'Full exact once source batch range')
                packed,captures=cache.batch(lo,hi);expected,positions,query_rows,bits=codecs.geometry(packed,np.arange(lo,hi,dtype=np.int64),cache.specs,cache.qualification,cache.vocab)
                index,meta=codecs.npy(directory/'INDEX.npy',codecs.index_dtype(),(len(expected),),guard.check);codecs.same(r['files']['INDEX.npy'],meta);codecs.validate_index(index,expected,bits)
                need(r['queries']==len(index) and r['target_bits']==bits,'Full query geometry conservation');artifacts[str(receipt_path)]=entry['completion_sha256'];artifacts[str(directory/'INDEX.npy')]=meta['sha256']
                binary=np.asarray([len(p)==1 for p in positions],bool);which=np.flatnonzero(binary);offsets=index['bit_offset'][which];qr=query_rows[which];fields=index['field_code'][which]
                outcomes=np.asarray([(int(packed['payload'][row,positions[q][0]//8])>>(positions[q][0]%8))&1 for q,row in zip(which,qr)],bool)
                logits={}
                for seed in SEEDS:
                    path=directory/f'seed{seed}-LOGITS.npy';array,meta=codecs.npy(path,'<f4',(4,bits),guard.check);codecs.same(r['files'][path.name],meta);need(np.isfinite(array).all(),'All saved logits finite');logits[seed]=np.asarray(array[:,offsets]);artifacts[str(path)]=meta['sha256']
                screen.add([captures[int(row)] for row in qr],index['global_row'][which].copy(),packed['source_row'][qr].astype(np.int64),fields.copy(),outcomes,index['available'][which].copy(),logits)
                qtotal+=len(index);btotal+=bits;rowtotal+=hi-lo
            need((rowtotal,qtotal,btotal)==(ROWS,QUERIES,BITS),'Complete full fitting population required')
            result=screen.finish();result.update(format_sha256=FORMAT_SHA,cache_manifest_sha256=CACHE_SHA,bank_audit_receipt=release['bank_audit_receipt'],bank_audit_sha256=bindings[release['bank_audit_receipt']],source_rows=rowtotal,total_queries=qtotal,total_target_bits=btotal,source_hashes=release['source_hashes'],fitting_capture_identities=cache.captures,byte_only_verified_original_raw_or_weight_payload_provenance={p:h for p,h in bindings.items() if byte_only_payload(p)},wall_seconds=time.monotonic()-guard.start)
            result.update(executor_schema='can003-learning-screen-executor-v2',executor_sha256=sha(__file__,guard.check),core_sha256=sha(original.__file__,guard.check),vocabulary_byte_provenance=dict(path=str(VOCABULARY),sha256=VOCABULARY_SHA,parsed=False))
            for p,h in {**bindings,**cache.artifacts,**artifacts}.items():need(sha(p,guard.check)==h,'Source/cache/bank changed during screen')
            need(sha(rp,guard.check)==initial,'Initial screen release changed');terminal();guard.check(force=True);immutable_freeze(out/'FROZEN.json',own_freeze,guard.check);write('SCREEN.json',result)
            need(sha(rp,guard.check)==initial,'Initial screen release changed before completion');immutable_freeze(out/'FROZEN.json',own_freeze,guard.check)
            write('COMPLETE.json',dict(schema='learning003-screen-complete-v1',complete=True,pid=os.getpid(),screen_sha256=sha(out/'SCREEN.json',guard.check),freeze_sha256=own_freeze,candidate_accepted=False,test_permission=False))
        except BaseException as e:
            try:write('FAILURE.json',dict(complete=False,error=repr(e),preserve_attempt=True))
            except BaseException:pass
            raise

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True);p.add_argument('--review',required=True);run(p.parse_args())
