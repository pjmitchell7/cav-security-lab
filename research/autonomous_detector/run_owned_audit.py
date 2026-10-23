"""Run one independent saved-result audit under the shared numerical lease.

Same process, no children. Audit receipt content remains exactly the independent
module's result. Uncertain ledger persistence retains the lock for reconciliation.
"""
import os
for _name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name]='2'
import argparse
import contextlib
import ctypes
import importlib
import json
from pathlib import Path
import shutil
import time
import uuid

ROOT=Path(__file__).resolve().parents[2]/'outputs/detector-engineering/autonomous'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def require(condition,message):
    if not condition:raise ValueError(message)


def persist(path,value):
    temporary=path.with_suffix(path.suffix+'.owned-audit.tmp')
    with temporary.open('w',encoding='utf-8') as stream:
        json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    os.replace(temporary,path)


def process_live(pid):
    if type(pid) is not int or pid<=0:raise ValueError('Terminal evaluation requires actual worker PID')
    if os.name!='nt':
        try:os.kill(pid,0);return True
        except ProcessLookupError:return False
        except PermissionError:return True
    from ctypes import wintypes
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD];kernel.OpenProcess.restype=wintypes.HANDLE
    kernel.GetExitCodeProcess.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)];kernel.GetExitCodeProcess.restype=wintypes.BOOL
    kernel.CloseHandle.argtypes=[wintypes.HANDLE]
    handle=kernel.OpenProcess(0x1000,False,pid)
    if not handle:return ctypes.get_last_error()!=87
    try:
        code=wintypes.DWORD();return not kernel.GetExitCodeProcess(handle,ctypes.byref(code)) or code.value==259
    finally:kernel.CloseHandle(handle)


def preflight(evaluation):
    status=read(evaluation/'status.json')
    require(status.get('status')=='complete' and not (evaluation/'FAILURE.json').exists(),'Requires clean completed evaluation')
    require(read(evaluation/'FROZEN.json').get('schema')=='causal-evaluation-v5','Requires reviewed final v5')
    require(read(evaluation/'RESULTS.json').get('schema')=='causal-evaluation-v5','Result schema differs')
    require(not process_live(status.get('pid')),'Evaluation process still live or uncertain')


def resources(parent):
    free_disk=shutil.disk_usage(parent).free
    if os.name=='nt':
        class Memory(ctypes.Structure):
            _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('totalPhys','availPhys','totalPageFile','availPageFile','totalVirtual','availVirtual','availExtendedVirtual')]
        state=Memory();state.length=ctypes.sizeof(state)
        require(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)),'Available RAM inspection failed')
        free_ram=state.availPhys
    else:free_ram=os.sysconf('SC_AVPHYS_PAGES')*os.sysconf('SC_PAGE_SIZE')
    require(free_ram>=1.5*1024**3 and free_disk>=8*1024**3,'Requires1.5GiB free RAM and8GiB free disk')
    return dict(free_ram_bytes=int(free_ram),free_disk_bytes=int(free_disk))


@contextlib.contextmanager
def numerical_lease(root,kind,evaluation=None,out=None):
    """Shared stdlib-only lease for one core, event, or structural audit."""
    root=Path(root);ledger_path=root/'EXPERIMENT_LEDGER.json';lock=root/'COORDINATOR.lock'
    require(read(ledger_path).get('owned_numerical_job') is None,'Numerical owner active or unreconciled')
    require(isinstance(kind,str) and bool(kind),'Audit lease kind is required')
    identity=dict(pid=os.getpid(),token=uuid.uuid4().hex,kind=kind,started_unix=time.time())
    if evaluation is not None:identity['evaluation']=str(evaluation)
    if out is not None:identity['out']=str(out)
    # Existing locks are never removed/reclaimed by this wrapper.
    stream=lock.open('x',encoding='utf-8');uncertain=False
    try:
        try:
            with stream:json.dump(identity,stream);stream.flush();os.fsync(stream.fileno())
        except BaseException:
            uncertain=True;raise
        ledger=read(ledger_path)
        require(ledger.get('owned_numerical_job') is None,'Numerical owner changed while claiming lock')
        ledger['owned_numerical_job']=identity
        try:persist(ledger_path,ledger)
        except BaseException:uncertain=True;raise
        yield identity
    finally:
        if not uncertain:
            try:
                ledger=read(ledger_path)
                if ledger.get('owned_numerical_job')==identity:
                    ledger['owned_numerical_job']=None;persist(ledger_path,ledger)
                # Foreign owners remain intact. Only our token's lock can go.
                if read(lock)==identity:lock.unlink()
            except BaseException as error:
                raise RuntimeError('Audit ownership cleanup uncertain; retain lease and reconcile ledger/lock') from error


@contextlib.contextmanager
def owned_lease(kind,evaluation,out,root=ROOT):
    with numerical_lease(root,'independent-'+kind+'-audit',evaluation,out) as identity:
        yield identity


def run(args,root=ROOT):
    require(args.kind in ('core','events'),'Unknown audit kind')
    evaluation=Path(args.evaluation).resolve();out=Path(args.out).resolve()
    require(out.parent.is_dir() and not out.exists(),'Audit output must be fresh with an existing parent')
    with owned_lease(args.kind,evaluation,out,root):
        require(not out.exists(),'Audit output appeared after lease claim')
        preflight(evaluation);before=resources(out.parent)
        # Independent auditors import only here, after terminal/free-owner checks.
        module=importlib.import_module('audit_results' if args.kind=='core' else 'audit_events')
        receipt=module.audit(evaluation)
        after=resources(out.parent);preflight(evaluation)
        require(receipt.get('passed') is True,'Independent auditor did not pass')
        with out.open('x',encoding='utf-8') as stream:
            json.dump(receipt,stream,indent=2,allow_nan=False);stream.write('\n')
    return dict(passed=True,output=str(out),kind=args.kind,pid=os.getpid(),resources_before=before,resources_after=after)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--kind',choices=('core','events'),required=True)
    parser.add_argument('--evaluation',required=True);parser.add_argument('--out',required=True)
    print(json.dumps(run(parser.parse_args()),indent=2))
