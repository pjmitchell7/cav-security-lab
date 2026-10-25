"""Execution-only003 bank-audit adapter: exact selector byte provenance exception.
All geometry, support, S1/NLL and median/MAD audit arithmetic remains v1.
The selected-row NPZ is NEVER parsed here or by the v1 numerical audit.
"""
import os
for _k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_k]='2'
import argparse
import json
from pathlib import Path
import re
import time
import audit_bank_003 as core
ROOT=core.ROOT
EXPERIMENT=core.EXPERIMENT
CACHE=core.CACHE
OLD_METHOD=ROOT/'EXPERIMENT_BRIEF_002_EFFECTIVE.json'
SELECTOR=ROOT/'experiments/001-decoded-causal-context/FIT_ROWS.npz'
SELECTOR_SHA='81fd5689126a5a07ced589383572a00b01582ad5d3f4278e5697c76634df3ba7'
AMENDMENT=ROOT/'BANK_AUDIT_EXECUTION_AMENDMENT_003_v2.json'
AMENDMENT_SHA='f8001e7e56e91a67d2ec93cb4bac712629e78f28f205629cdb498e3c2075e58c'
need=core.need
read=core.read
sha=core.sha

def canonical(path):
    path=Path(path);need(path.is_absolute() and path.resolve()==path and '..' not in path.parts,'Canonical unredirected absolute path required');return path

def required_sources():
    return {str(Path(__file__).with_name(n).resolve()) for n in ('audit_bank_003_v2.py','test_audit_bank_003_v2.py','audit_bank_003.py','test_audit_bank_003.py','run_owned_audit.py','resource_budget_003.py')}
def verify_sources(release,guard=lambda:None):
    sources=release.get('source_hashes',{});reviews=release.get('review_receipts',{})
    groups=[('BANK_AUDITOR_SOURCE_ACCEPTANCE_003.json','independent-bank-auditor-source-review-003-v2',required_sources()-{str(Path(__file__).resolve()),str(Path(__file__).with_name('test_audit_bank_003_v2.py').resolve())}),('BANK_AUDITOR_V2_SOURCE_ACCEPTANCE_003.json','can-bank-auditor-v2-source-acceptance-003-v1',required_sources())]
    for name,schema,expected in groups:
        path=ROOT/name;need(reviews.get(str(path))==sha(path,guard),'Both original and adapter source acceptances required');accepted=read(path)
        need(accepted.get('schema')==schema and accepted.get('passed') is True and expected<=set(sources),'Exact accepted core/adapter source schema/set required')
        for p in expected:need(accepted.get('source_hashes',{}).get(p)==sources[p]==sha(p,guard),'Accepted core/adapter source changed')

def amendment_binding(release,guard=lambda:None):
    need(release['input_hashes'].get(str(AMENDMENT))==AMENDMENT_SHA==sha(AMENDMENT,guard),'Exact root execution-only amendment binding required')
    a=read(AMENDMENT);old=ROOT/'BANK_AUDITOR_SOURCE_ACCEPTANCE_003.json';original=Path(core.__file__).resolve()
    need(a.get('schema')=='can003-bank-audit-execution-amendment-v2' and a.get('method_sha256')==core.METHOD_SHA and a.get('format_sha256')==core.FORMAT_SHA and a.get('original_core_path')==str(original) and a.get('original_core_sha256')==sha(original,guard) and a.get('original_source_acceptance_sha256')==sha(old,guard) and a.get('selector_path')==str(SELECTOR) and a.get('selector_sha256')==SELECTOR_SHA and a.get('numerical_execution_approved') is False and a.get('test_permission') is False,'Original accepted core/selector/scope amendment identity differs')

def selector_binding(release,guard=lambda:None):
    """Only JSON metadata is parsed; selected FIT_ROWS content is byte hashed."""
    inputs=release['input_hashes'];need(inputs.get(str(OLD_METHOD))==core.OLD_METHOD_SHA==sha(OLD_METHOD,guard),'Immutable original002 method required')
    need(inputs.get(str(CACHE))==core.CACHE_SHA==sha(CACHE,guard),'Exact accepted preparation manifest required')
    method=read(OLD_METHOD);references=method['references'];path=canonical(ROOT/references['selected_fit_rows']);expected=references['selected_fit_rows_sha256']
    need(path==SELECTOR and expected==SELECTOR_SHA and read(CACHE)['source_hashes'].get(str(path))==expected==inputs.get(str(path)),'Only immutable original selected-row metadata may be admitted')
    return path,expected

def allowed_numerical(path,bank,selector):
    path=canonical(path)
    if path.suffix.lower() not in ('.npy','.npz'):return
    need(path.is_relative_to(bank) or path.is_relative_to(CACHE.parent) or path==selector,'Only bank/cache arrays or exact byte-only selected metadata permitted')

def binding_map(release,bank,selector):
    result={}
    for name in ('source_hashes','review_receipts','input_hashes'):
        need(type(release.get(name)) is dict,'Complete immutable release maps required')
        for p,h in release[name].items():
            path=canonical(p);need(type(h) is str and re.fullmatch('[0-9a-f]{64}',h) and (p not in result or result[p]==h),'Exact conflict-free SHA256 map required');allowed_numerical(path,bank,selector)
            need(not path.is_relative_to(EXPERIMENT/'qualification-attempt-1'),'No synthetic weights/outputs needed for bank artifact audit');result[p]=h
    return result

def final_phase_record(phase,manifest,freeze_sha,original_sha,workers):
    need(phase.get('result')==manifest and manifest.get('complete') is True and phase.get('release_sha256')==original_sha and phase.get('freeze_sha256')==freeze_sha and type(phase.get('pid')) is int and phase['pid'] in workers,'Successful final bank phase/source/terminal identity differs')

def phase_receipt(release,bank,guard=lambda:None):
    path=canonical(release['bank_phase_receipt']);need(path.parent==bank and re.fullmatch('PHASE-[0-9]+[.]json',path.name) and release['input_hashes'].get(str(path))==sha(path,guard),'Exact root-bound final bank PHASE receipt required')
    frozen=read(bank/'FROZEN.json');need(release.get('device')==frozen.get('device'),'Audit context device must match original bank freeze');original,original_sha=core.bank_phase_provenance(frozen,release,guard);phase=read(path)
    final_phase_record(phase,read(bank/'BANK.json'),sha(bank/'FROZEN.json',guard),original_sha,release['terminal_workers'])
    return dict(path=str(path),sha256=sha(path,guard),original_release_path=original,original_release_sha256=original_sha,pid=phase['pid'])

def end_conservation(bindings,rp,initial,out,own_freeze,guard):
    for p,h in bindings.items():need(sha(p,guard)==h,'Root-bound artifact changed during audit')
    need(sha(rp,guard)==initial and sha(out/'FROZEN.json',guard)==own_freeze,'Initial adapter root release/own freeze changed')

def execute(args):
    bank=canonical(args.bank);out=canonical(args.out);rp=canonical(args.review)
    need(bank==EXPERIMENT/'bank-v1','Exact canonical bank root required')
    need(out.parent==EXPERIMENT and re.fullmatch('bank-audit-attempt-[1-9][0-9]*',out.name) and not out.exists(),'Fresh fixed bank audit attempt required')
    release=read(rp);initial=sha(rp)
    need(release.get('schema')=='can003-owned-bank-audit-release-v1' and release.get('passed') is True and release.get('approved_phases')==['003-bank-audit'] and release.get('method_sha256')==core.METHOD_SHA==sha(core.METHOD) and release.get('format_sha256')==core.FORMAT_SHA and release.get('device') in ('cpu','cuda:0') and release.get('execution_device')=='cpu','Exact original bank audit phase/CPU executor/context device required')
    verify_sources(release);amendment_binding(release);selector,selector_sha=selector_binding(release);bindings=binding_map(release,bank,selector)
    mandatory=[CACHE,bank/'FROZEN.json',bank/'BANK.json',bank/'REFERENCE.json',bank/'NORMALIZERS.json',selector,OLD_METHOD,AMENDMENT]
    need(set(map(str,mandatory))<=set(release['input_hashes']),'Completed bank/reference/selector metadata required')
    from run_owned_audit import numerical_lease,process_live,resources
    from resource_budget_003 import check_budget
    def terminal():
        need(read(ROOT/'EXPERIMENT_LEDGER.json').get('owned_serial_queue') is None,'Serial owner blocks bank audit');workers=release.get('terminal_workers')
        need(type(workers) is list and workers and len(set(workers))==len(workers),'Explicit unique terminal prior workers required')
        for pid in workers:need(type(pid) is int and pid>0 and not process_live(pid),'Bank/reference/model worker remains live')
    terminal()
    with numerical_lease(ROOT,'independent003-bank-audit',out=out):
        guard=core.Guard(out,resources,check_budget);guard.check(force=True);terminal();phase=phase_receipt(release,bank,guard.check);verify_sources(release,guard.check)
        check_budget(EXPERIMENT,planned_extra_bytes=core.LIMIT);out.mkdir()
        def write(name,value):
            data=(json.dumps(value,indent=2,allow_nan=False)+'\n').encode();need(len(data)<=8*1024**2,'Single audit receipt8MiB cap');guard.check(len(data),force=True)
            with (out/name).open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
        try:
            for p,h in bindings.items():need(sha(p,guard.check)==h,'Released artifact changed '+p)
            write('FROZEN.json',dict(root_release=str(rp),root_release_sha256=initial,bindings=bindings));own_freeze=sha(out/'FROZEN.json',guard.check)
            core.load_numpy();guard.check(force=True);result=core.audit_bank(bank,release,guard.check)
            end_conservation(bindings,rp,initial,out,own_freeze,guard.check);terminal();phase_receipt(release,bank,guard.check);guard.check(force=True)
            result.update(auditor_sha256=sha(Path(core.__file__).resolve(),guard.check),executor_sha256=sha(__file__,guard.check),executor_schema='can003-bank-audit-executor-v2',executor_scope='Execution allowlist compatibility only; original independent audit arithmetic unchanged',execution_device='cpu',context_device=release['device'],selected_row_metadata_byte_provenance=dict(path=str(selector),sha256=selector_sha,parsed=False),bank_phase_receipt=phase,root_release_sha256=initial,wall_seconds=time.monotonic()-guard.started)
            write('AUDIT.json',result);return result
        except BaseException as error:
            try:write('FAILURE.json',dict(passed=False,complete=False,error=repr(error),preserve_attempt=True))
            except BaseException:pass
            raise
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bank',required=True);p.add_argument('--out',required=True);p.add_argument('--review',required=True);result=execute(p.parse_args());print(json.dumps(dict(passed=result['passed'],complete=result['complete'])))
