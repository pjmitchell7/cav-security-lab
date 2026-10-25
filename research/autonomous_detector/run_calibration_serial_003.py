"""Fixed22-chunk003 execution controller; never a numerical/scientific gate.

The coordinator MUST honor owned_execution_controller/CALIBRATION_CONTROLLER.lock
through child launch gaps. This controller never writes owned_serial_queue or
owned_numerical_job. Each unmodified child obtains/releases its original lease.
No retries/resume, process termination, foreign unlock, arbitrary work or arrays.
"""
import os
for _k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_k]='2'
import argparse
import contextlib
import ctypes
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid
from run_owned_audit import persist,process_live,resources
from resource_budget_003 import check_budget

ROOT=Path(__file__).resolve().parents[2]/'outputs/detector-engineering/autonomous'
EXPERIMENT=ROOT/'experiments/003-elementary-conditional-evidence'
CAL=EXPERIMENT/'calibration-v1'
LEDGER=ROOT/'EXPERIMENT_LEDGER.json'
LOCK=ROOT/'CALIBRATION_CONTROLLER.lock'
COORD=ROOT/'COORDINATOR.lock'
DRIVER=Path(__file__).with_name('evaluate_calibration_003.py').resolve()
PYTHON=Path('C:/Users/mitch/Documents/cav-security-lab/.venv-road-gpu/Scripts/python.exe')
METADATA=Path('C:/Users/mitch/Documents/cav-security-lab/data/processed/road-capture-v1/metadata.json')
BRIEF=ROOT/'CALIBRATION_SERIAL_EXECUTION_BRIEF_003.json'
BRIEF_SHA='6a923f77fb0628b56bb0001e543305db1b87535e3e776c346949c6a212e02823'
CAL_RELEASE=ROOT/'CALIBRATION_SOURCE_RELEASE_003.json'
CAL_SHA='fc0a860ae074ca801cd8dc9c0f105708b23fcd4a677ec0fbce58e984e9c5985b'
METHOD_SHA='f2943d0868a18de0e78f13cff93c5f5a18f9778875e5ba6afd0ef4ec5d5e4490'
RESOURCE_REVIEW=ROOT/'CALIBRATION_FIRST_CHUNK_ACTUAL_RESOURCE_ACCEPTANCE_003.json'
FIRST_TERMINAL=ROOT/'CALIBRATION_FIRST_CHUNK_TERMINAL_003.json'
BASIC='ambient_dyno_drive_basic_short'
RADIO='ambient_dyno_drive_radio_infotainment'
CHUNK=92672
LIMIT=8*1024**2
WORK=[dict(capture=BASIC,chunk=i,attempt=1) for i in range(1,12)]+[dict(capture=RADIO,chunk=i,attempt=1) for i in range(11)]

def need(x,message):
    if not x:raise ValueError(message)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def canonical(p):
    p=Path(p);need(p.is_absolute() and p.resolve()==p and '..' not in p.parts,'Canonical unaliased absolute path required');return p
def required_sources():return {str(Path(__file__).with_name(n).resolve()) for n in ('run_calibration_serial_003.py','test_run_calibration_serial_003.py','run_owned_audit.py','resource_budget_003.py')}
def binding_map(r):
    result={}
    for name in ('source_hashes','input_hashes','review_receipts'):
        need(type(r.get(name)) is dict,'Complete binding maps required')
        for p,h in r[name].items():canonical(p);need(type(h) is str and len(h)==64 and all(c in '0123456789abcdef' for c in h) and (p not in result or result[p]==h),'Conflicting/invalid bindings');result[p]=h
    return result
def boundary_guard(out,reserve=0):
    need(type(reserve) is int and reserve>=0,'Exact metadata byte reservation');resources(EXPERIMENT);check_budget(EXPERIMENT,planned_extra_bytes=reserve)
    size=sum(p.stat().st_size for p in out.rglob('*') if p.is_file()) if out.exists() else 0
    need(size+reserve<=LIMIT,'Controller logs/state exceed8MiB; preserve and stop')
def state_write(out,value):
    data=(json.dumps(value,indent=2,allow_nan=False)+'\n').encode();boundary_guard(out,len(data));temporary=out/'STATE.json.tmp'
    with temporary.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
    os.replace(temporary,out/'STATE.json')
def exclusive_json(path,value,out):
    data=(json.dumps(value,indent=2,allow_nan=False)+'\n').encode();boundary_guard(out,len(data))
    with path.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())

def free_ledger(identity=None):
    l=read(LEDGER);need(l.get('owned_numerical_job') is None and l.get('owned_serial_queue') is None,'Numerical/legacy serial owner is not free')
    need(l.get('owned_execution_controller')==identity,'Foreign/live/unreconciled controller claim');need(not COORD.exists(),'Numerical lock present; never reclaim it')
    if identity is not None:need(read(LOCK)==identity,'Controller lock changed')
    return l

class LaunchTracker:
    """Separate mutable evidence, never part of immutable controller identity."""
    def __init__(self):self.children=[]
    def track(self,child):self.children.append(dict(child=child,verified=False,worker_pid=None,completion_sha256=None))
    def verify(self,child,result):
        matches=[x for x in self.children if x['child'] is child];need(len(matches)==1,'Exactly one tracked launch')
        need(child.poll()==0 and not process_live(child.pid) and type(result.get('pid')) is int and result['pid']>0 and not process_live(result['pid']) and type(result.get('sha256')) is str and len(result['sha256'])==64,'Terminal launcher/worker and complete receipt required before releasing reservation')
        matches[0].update(verified=True,worker_pid=result['pid'],completion_sha256=result['sha256'])
    def unresolved(self):return any(not x['verified'] for x in self.children)
    def summary(self):return [dict(launcher_pid=x['child'].pid,verified=x['verified'],worker_pid=x['worker_pid'],completion_sha256=x['completion_sha256']) for x in self.children]

@contextlib.contextmanager
def claim(out,tracker=None):
    if tracker is None:tracker=LaunchTracker()
    free_ledger();identity=dict(pid=os.getpid(),token=uuid.uuid4().hex,kind='003-calibration-serial',out=str(out),started_unix=time.time());uncertain=False;claimed=False;ours=False
    try:
        with LOCK.open('x',encoding='utf-8') as f:json.dump(identity,f);f.flush();os.fsync(f.fileno())
        ours=True
        # A short shared-lock barrier closes the ledger-claim race; never a
        # numerical owner. Existing workers remain entirely unchanged.
        with COORD.open('x',encoding='utf-8') as f:json.dump(identity,f);f.flush();os.fsync(f.fileno())
        l=read(LEDGER);need(l.get('owned_numerical_job') is None and l.get('owned_serial_queue') is None and l.get('owned_execution_controller') is None,'Owner changed during registration')
        l['owned_execution_controller']=identity
        try:persist(LEDGER,l);need(read(LEDGER).get('owned_execution_controller')==identity,'Controller registration persistence uncertain');claimed=True
        except BaseException:uncertain=True;raise
        need(read(COORD)==identity,'Registration barrier changed');COORD.unlink()
        yield identity
    finally:
        if ours and not uncertain:
            if tracker.unresolved():raise RuntimeError('Launched child lacks verified terminal/completion handoff; retain controller claim/lock even when numerical ledger is empty')
            l=read(LEDGER)
            if l.get('owned_numerical_job') is not None or COORD.exists():
                # Preserve our claim too: a child/foreign owner may still live.
                raise RuntimeError('Numerical ownership unresolved; retain controller claim/lock for reconciliation')
            if claimed:
                need(l.get('owned_execution_controller')==identity,'Foreign controller owner; do not clear');l['owned_execution_controller']=None
                try:persist(LEDGER,l)
                except BaseException:uncertain=True;raise
            need(read(LOCK)==identity,'Foreign controller lock; do not unlink');LOCK.unlink()

def chunk_parent(item):return CAL/'captures'/item['capture']/f"chunk-{item['chunk']:04d}"
def validate_work(work):need(work==WORK,'Only exact22 predeclared work items permitted')
def fresh_target(item):need(not chunk_parent(item).exists(),'Target exists: never adopt/retry/duplicate an unplanned attempt')
def completion(item,rows,binding,previous,expected_pid=None):
    start=item['chunk']*CHUNK;stop=min(rows,start+CHUNK);need(0<=start<stop,'Exact original chunk range')
    parent=chunk_parent(item);directory=canonical(parent/'attempt-1');cp=canonical(directory/'COMPLETE.json');need(cp.is_file() and {p.name for p in parent.iterdir()}=={'attempt-1'},'Exactly one expected fresh attempt and completion')
    r=read(cp);need(cp.stat().st_size<=4096,'Completion4KiB bound');wanted=dict(schema='can003-calibration-chunk-v1',complete=True,capture=item['capture'],chunk=item['chunk'],start_row=start,stop_row=stop,input_binding_sha256=binding,previous_complete_sha256=previous)
    need(all(type(r.get(k)) is type(v) and r[k]==v for k,v in wanted.items()),'Complete range/input/predecessor identity differs')
    names={'BEFORE.json','BEFORE.npz','AFTER.json','AFTER.npz','FRAME_SCORES.npy','A_WARNING.npy','B_NO_EVIDENCE.npy','WINDOWS.npz','PROGRESS.json','THROUGHPUT.json'}
    need(set(r['files'])==names and {p.name for p in directory.iterdir()}==names|{'COMPLETE.json'},'Exact completion file inventory')
    for name,h in r['files'].items():p=canonical(directory/name);need(p.is_file() and sha(p)==h,'Completed chunk file changed')
    first=((max(0,start-63)+31)//32)*32;n=max(0,(stop-64-first)//32+1);actual=sum(p.stat().st_size for p in directory.iterdir())
    need(r['actual_bytes']==actual and r['frame_payload_bytes']==(stop-start)*105 and r['window_payload_bytes']==n*347 and 0<=actual-(stop-start)*105-n*347<=128*1024,'Exact completed allocation bytes')
    for name,width in (('FRAME_SCORES.npy',84),('A_WARNING.npy',3),('B_NO_EVIDENCE.npy',18)):need(0<(directory/name).stat().st_size-(stop-start)*width<=256,'Declared frame byte extent/header bound')
    need((directory/'WINDOWS.npz').stat().st_size>=n*347,'Uncompressed window payload byte lower bound')
    progress=read(directory/'PROGRESS.json');pid=progress.get('pid')
    need(type(pid) is int and pid>0 and (expected_pid is None or pid==expected_pid) and progress.get('capture')==item['capture'] and progress.get('chunk')==item['chunk'] and progress.get('start_row')==start and progress.get('stop_row')==stop and progress.get('processed_until')==stop and progress.get('complete_source_range') is True,'Actual worker PROGRESS/source identity')
    throughput=read(directory/'THROUGHPUT.json');need(throughput.get('frames')==stop-start and throughput.get('batches')==(stop-start+511)//512 and type(throughput.get('wall_seconds')) in (int,float) and math.isfinite(throughput['wall_seconds']) and 0<throughput['wall_seconds']<=7200,'Actual source throughput/frame/batch/runtime identity')
    for role,ordinal in (('BEFORE',start),('AFTER',stop)):
        m=read(directory/(role+'.json'));need(m.get('schema')=='can003-boundary-v1' and m.get('phase')=='cal' and m.get('next_row')==ordinal and m.get('trace_paths')==18,'Boundary JSON extent')
    return dict(path=str(cp),sha256=sha(cp),pid=pid,throughput_sha256=sha(directory/'THROUGHPUT.json'),throughput=throughput)

def argv_for(item):return [str(PYTHON),str(DRIVER),'--out',str(CAL),'--review',str(CAL_RELEASE),'--capture',item['capture'],'--chunk',str(item['chunk']),'--attempt','1']
def command_argv(command):
    need(os.name=='nt','CIM command-line identity is Windows only');count=ctypes.c_int();api=ctypes.windll.shell32.CommandLineToArgvW;api.argtypes=(ctypes.c_wchar_p,ctypes.POINTER(ctypes.c_int));api.restype=ctypes.POINTER(ctypes.c_wchar_p);p=api(command,ctypes.byref(count));need(bool(p),'Invalid child command line')
    try:return [p[i] for i in range(count.value)]
    finally:ctypes.windll.kernel32.LocalFree(ctypes.cast(p,ctypes.c_void_p))
def cim_ancestry(worker,launcher):
    result={};current=worker
    for _ in range(8):
        need(type(current) is int and current>0,'Exact CIM PID')
        script=f"$p=Get-CimInstance Win32_Process -Filter 'ProcessId={current}'; if($null -ne $p){{[pscustomobject]@{{pid=[int]$p.ProcessId;parent=[int]$p.ParentProcessId;command=$p.CommandLine;executable=$p.ExecutablePath;created=$p.CreationDate.ToUniversalTime().ToString('o')}}|ConvertTo-Json -Compress}}"
        r=subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-Command',script],shell=False,capture_output=True,text=True,timeout=15,creationflags=subprocess.CREATE_NO_WINDOW)
        need(r.returncode==0 and len(r.stdout)<=65536,'Bounded exact-PID CIM query failed')
        if not r.stdout.strip():break
        record=json.loads(r.stdout);need(record['pid']==current and current not in result,'CIM PID/ancestry cycle');result[current]=record
        if current==launcher:break
        current=record['parent']
    return result
def verify_worker(records,worker,launcher,argv):
    need(worker in records and launcher in records,'Observed worker must descend from actual launcher')
    current=worker;visited=set()
    while current!=launcher:
        need(current in records and current not in visited,'Unproven child ancestry');visited.add(current);current=records[current]['parent']
    allowed={canonical(PYTHON),canonical(sys._base_executable)}
    record=records[worker];actual=command_argv(record['command'])
    need(canonical(record['executable']) in allowed and len(actual)==len(argv) and canonical(actual[0]) in allowed and actual[1:]==argv[1:] and type(record['created']) is str and record['created'],'Exact worker executable/command/creation identity')
    return dict(pid=worker,created=record['created'],command=record['command'],executable=record['executable'],creation_ticks=process_stamp(worker))

def process_stamp(pid):
    """Cheap Windows kernel creation time prevents PID reuse without CIM loops."""
    from ctypes import wintypes
    kernel=ctypes.WinDLL('kernel32',use_last_error=True);kernel.OpenProcess.argtypes=(wintypes.DWORD,wintypes.BOOL,wintypes.DWORD);kernel.OpenProcess.restype=wintypes.HANDLE
    kernel.GetProcessTimes.argtypes=(wintypes.HANDLE,ctypes.POINTER(wintypes.FILETIME),ctypes.POINTER(wintypes.FILETIME),ctypes.POINTER(wintypes.FILETIME),ctypes.POINTER(wintypes.FILETIME));kernel.GetProcessTimes.restype=wintypes.BOOL;kernel.CloseHandle.argtypes=(wintypes.HANDLE,)
    handle=kernel.OpenProcess(0x1000,False,pid);need(bool(handle),'Cannot verify live process creation time')
    try:
        c,e,k,u=(wintypes.FILETIME() for _ in range(4));need(kernel.GetProcessTimes(handle,ctypes.byref(c),ctypes.byref(e),ctypes.byref(k),ctypes.byref(u)),'Cannot inspect process creation stamp');return (int(c.dwHighDateTime)<<32)|int(c.dwLowDateTime)
    finally:kernel.CloseHandle(handle)

def wait_child(child,argv,out,controller,save):
    began=time.monotonic();observed=None;lease=None
    def observe(pid):
        nonlocal observed
        if observed is None:observed=verify_worker(cim_ancestry(pid,child.pid),pid,child.pid,argv)
        else:need(observed['pid']==pid and process_stamp(pid)==observed['creation_ticks'],'Stable worker PID/creation changed')
    while True:
        boundary_guard(out);need(time.monotonic()-began<=7500,'Child exceeded7200s worker plus300s startup allowance; stop without killing')
        l=read(LEDGER);need(l.get('owned_execution_controller')==controller and l.get('owned_serial_queue') is None and read(LOCK)==controller,'Controller/legacy ownership changed')
        job=l.get('owned_numerical_job')
        if job is not None:
            need(job.get('kind')=='003-calibration-chunk' and job.get('out')==str(CAL) and type(job.get('pid')) is int and job['pid']>0 and job.get('token') and COORD.exists() and read(COORD)==job,'Foreign or inconsistent numerical lease')
            need(lease is None or lease==job,'Child lease identity changed');lease=job
            if process_live(job['pid']):observe(job['pid'])
        elif COORD.exists():
            candidate=read(COORD);need(candidate.get('kind')=='003-calibration-chunk' and candidate.get('out')==str(CAL) and type(candidate.get('pid')) is int and candidate['pid']>0 and candidate.get('token'),'Foreign lock during launch/cleanup')
            need(lease is None or lease==candidate,'Foreign startup/cleanup lease identity');lease=candidate
            if process_live(candidate['pid']):observe(candidate['pid'])
        code=child.poll()
        if code is not None:
            finished=read(LEDGER);need(finished.get('owned_execution_controller')==controller and finished.get('owned_serial_queue') is None,'Controller identity changed at child exit')
            need(code==0,'Child failed; never retry');need(finished.get('owned_numerical_job') is None and not COORD.exists(),'Launcher exited with unresolved numerical owner/lock')
            need(observed is not None and lease is not None and observed['pid']==lease['pid'],'Successful child requires observed exact CIM/kernel identity and original lease; no fast-child waiver')
            need(not process_live(child.pid) and not process_live(observed['pid']),'Actual child still live; no next launch')
            return observed,lease
        save(dict(status='child_running',launcher_pid=child.pid,worker_identity=observed,worker_lease=lease))
        time.sleep(2)

def preflight(release):
    need(release.get('schema')=='can003-owned-calibration-controller-release-v1' and release.get('passed') is True and release.get('approved_phases')==['003-calibration-serial'] and release.get('method_sha256')==METHOD_SHA,'Exact execution-only controller root permission')
    bindings=binding_map(release);need(bindings.get(str(BRIEF))==BRIEF_SHA==sha(BRIEF) and bindings.get(str(CAL_RELEASE))==CAL_SHA==sha(CAL_RELEASE),'Fixed brief and immutable worker release')
    validate_work(read(BRIEF)['remaining_work']);worker=read(CAL_RELEASE);need(worker.get('passed') is True and worker.get('approved_phases')==['003-calibration-chunk'] and worker.get('method_sha256')==METHOD_SHA,'Original worker scope')
    source_review=ROOT/'CALIBRATION_DRIVER_SOURCE_ACCEPTANCE_003.json';accepted=read(source_review)
    need(accepted.get('passed') is True and worker['review_receipts'].get(str(source_review))==bindings.get(str(source_review))==sha(source_review),'Exact accepted worker source receipt')
    need(all(worker['source_hashes'].get(p)==release['source_hashes'].get(p)==h==sha(p) for p,h in accepted['source_hashes'].items()),'Original worker source changed')
    review=ROOT/'CALIBRATION_SERIAL_SOURCE_ACCEPTANCE_003.json';r=read(review)
    need(r.get('schema')=='can-calibration-serial-source-acceptance-003-v1' and r.get('passed') is True and bindings.get(str(review))==sha(review) and all(r['source_hashes'].get(p)==release['source_hashes'].get(p)==sha(p) for p in required_sources()),'Independent controller source acceptance')
    need(release.get('python_executable')==str(PYTHON) and bindings.get(str(PYTHON))==sha(PYTHON),'Exact absolute venv launcher byte binding')
    need(bindings.get(str(METADATA))==worker['input_hashes'].get(str(METADATA))==sha(METADATA),'Original metadata row geometry')
    rows={r['capture']:r['rows'] for r in read(METADATA)['segments'] if r['split']=='cal'};need(set(rows)=={BASIC,RADIO} and (rows[BASIC]+CHUNK-1)//CHUNK==12 and (rows[RADIO]+CHUNK-1)//CHUNK==11,'Original2capture23chunk geometry')
    need(bindings.get(str(CAL/'FROZEN.json'))==sha(CAL/'FROZEN.json') and bindings.get(str(CAL/'OWNER.json'))==sha(CAL/'OWNER.json'),'Original calibration root/freeze adoption')
    frozen=read(CAL/'FROZEN.json');need(read(CAL/'OWNER.json').get('root_release_sha256')==CAL_SHA and frozen.get('hashes')==binding_map(worker),'Exact original phase/freeze input map');binding=digest(frozen)
    first=completion(dict(capture=BASIC,chunk=0,attempt=1),rows[BASIC],binding,None)
    need(bindings.get(first['path'])==first['sha256'] and not process_live(first['pid']),'Adopt only root-bound completed terminal first worker')
    first_directory=Path(first['path']).parent
    need(bindings.get(str(first_directory/'THROUGHPUT.json'))==first['throughput_sha256'] and bindings.get(str(first_directory/'PROGRESS.json'))==sha(first_directory/'PROGRESS.json'),'First throughput/progress explicitly root-bound')
    need(bindings.get(str(FIRST_TERMINAL))==sha(FIRST_TERMINAL),'Root first terminal receipt bound');ft=read(FIRST_TERMINAL)
    need(ft.get('schema')=='can003-calibration-first-chunk-terminal-v1' and ft.get('complete') is True and ft.get('verified_dead') is True and ft.get('exit_code')==0 and ft.get('worker_pid')==first['pid'] and type(ft.get('launcher_pid')) is int and ft['launcher_pid']>0 and not process_live(ft['launcher_pid']) and ft.get('completion_path')==first['path'] and ft.get('completion_sha256')==first['sha256'] and ft.get('throughput_path')==str(first_directory/'THROUGHPUT.json') and ft.get('throughput_sha256')==first['throughput_sha256'] and ft.get('calibration_release_sha256')==CAL_SHA and ft.get('source_range_complete') is True,'Exact first launcher/worker successful terminal proof')
    need(bindings.get(str(RESOURCE_REVIEW))==sha(RESOURCE_REVIEW),'Actual first resource acceptance root-bound');rr=read(RESOURCE_REVIEW)
    need(rr.get('schema')=='can003-calibration-first-chunk-resource-acceptance-v1' and rr.get('passed') is True and rr.get('method_sha256')==METHOD_SHA and rr.get('calibration_release_sha256')==CAL_SHA and rr.get('first_completion_path')==first['path'] and rr.get('first_completion_sha256')==first['sha256'] and rr.get('first_throughput_path')==str(first_directory/'THROUGHPUT.json') and rr.get('first_throughput_sha256')==first['throughput_sha256'] and rr.get('first_worker_pid')==first['pid'] and type(rr.get('maximum_projected_chunk_seconds')) in (int,float) and math.isfinite(rr['maximum_projected_chunk_seconds']) and 0<rr['maximum_projected_chunk_seconds']<=7200,'Actual first chunk resource/source/terminal acceptance')
    for item in WORK:fresh_target(item)
    for p,h in bindings.items():need(sha(p)==h,'Controller released dependency changed')
    return bindings,rows,binding,first

def run(args):
    out=canonical(args.out);rp=canonical(args.review);need(out.parent==EXPERIMENT and re.fullmatch('calibration-controller-attempt-[1-9][0-9]*',out.name) and not out.exists(),'Fresh fixed controller output only')
    release=read(rp);initial=sha(rp);bindings,rows,binding,first=preflight(release);free_ledger();boundary_guard(out);out.mkdir();completed=[first];tracker=LaunchTracker();state=dict(schema='can003-calibration-controller-state-v1',status='prepared',complete=False,work=WORK,completed=completed,goal_complete=False)
    def save(update):state.update(update);state_write(out,state)
    try:
        exclusive_json(out/'FROZEN.json',dict(root_release=str(rp),root_release_sha256=initial,bindings=bindings,brief_sha256=BRIEF_SHA,work=WORK),out);own_freeze=sha(out/'FROZEN.json')
        with claim(out,tracker) as controller:
            save(dict(status='registered',controller=controller))
            for number,item in enumerate(WORK):
                free_ledger(controller);boundary_guard(out);need(sha(rp)==initial and sha(out/'FROZEN.json')==own_freeze,'Initial root/own freeze changed')
                for p,h in bindings.items():need(sha(p)==h,'Pinned controller/worker dependency changed')
                fresh_target(item);previous=completed[-1]['sha256'] if item['chunk'] else None;token=uuid.uuid4().hex;argv=argv_for(item)
                exclusive_json(out/f'LAUNCH-{number:02d}.json',dict(token=token,item=item,argv=argv,controller=controller),out)
                with (out/f'child-{number:02d}.stdout.log').open('xb') as stdout,(out/f'child-{number:02d}.stderr.log').open('xb') as stderr:
                    child=subprocess.Popen(argv,shell=False,stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW,env={**os.environ,'CAN_CALIBRATION_CONTROLLER_TOKEN':token})
                    tracker.track(child)  # Before ANY potentially failing state/log/resource operation.
                    save(dict(status='launched',current=item,child_token=token,launcher_pid=child.pid));observed,lease=wait_child(child,argv,out,controller,save)
                free_ledger(controller);result=completion(item,rows[item['capture']],binding,previous,observed['pid']);need(result['pid']==lease['pid'] and not process_live(result['pid']),'Completed worker differs from observed exact lease/terminal identity')
                tracker.verify(child,result)
                result.update(launcher_pid=child.pid,worker_identity=observed,worker_lease=lease,actual_worker_observed=True,child_token=token);completed.append(result);save(dict(status='child_verified',current=item,completed=completed))
            previous_by_capture={}
            for item,record in zip([dict(capture=BASIC,chunk=0,attempt=1)]+WORK,completed):
                checked=completion(item,rows[item['capture']],binding,previous_by_capture.get(item['capture']),record['pid']);need(checked['sha256']==record['sha256'],'Completed/adopted source changed before final handoff');previous_by_capture[item['capture']]=checked['sha256']
            for p,h in bindings.items():need(sha(p)==h,'Pinned dependency changed before final controller handoff')
            save(dict(status='finished',complete=False))
        need(sha(rp)==initial and sha(out/'FROZEN.json')==own_freeze,'Root/own freeze changed before controller completion');boundary_guard(out);save(dict(status='complete',complete=True))
        exclusive_json(out/'COMPLETE.json',dict(schema='can003-calibration-controller-complete-v1',complete=True,pid=os.getpid(),chunks=len(completed),state_sha256=sha(out/'STATE.json'),freeze_sha256=own_freeze,scientific_gate_passed=False,test_permission=False,goal_complete=False),out)
    except BaseException as error:
        try:save(dict(status='failed',complete=False,error=repr(error),launches=tracker.summary(),controller_registration_retained=tracker.unresolved()));exclusive_json(out/'FAILURE.json',dict(complete=False,error=repr(error),preserve=True,launches=tracker.summary()),out)
        except BaseException:pass
        raise

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True);p.add_argument('--review',required=True);run(p.parse_args())
