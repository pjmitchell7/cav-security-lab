"""Persistent single-worker phase coordinator; chat heartbeat supervises strategy."""
import os,sys,time,json,subprocess,hashlib,traceback,argparse
from pathlib import Path
BASE=Path(__file__).resolve().parents[2];ROOT=BASE/'outputs/detector-engineering/autonomous';EXP=ROOT/'experiments/001-decoded-causal-context';PYTHON=Path('C:/Users/mitch/Documents/cav-security-lab/.venv-road-gpu/Scripts/python.exe');WORK=Path(__file__).parent;LEDGER=ROOT/'EXPERIMENT_LEDGER.json';STATUS=ROOT/'COORDINATOR.json';LOCK=ROOT/'COORDINATOR.lock'
SPAWNED=[]
def read(p):return json.loads(Path(p).read_text())
def write(p,v):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');os.replace(tmp,p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def evaluation_destination(value):
    path=Path(value)
    destination=(path if path.is_absolute() else EXP/path).resolve()
    destination.relative_to(EXP.resolve())
    if destination==EXP.resolve():raise ValueError('Evaluation must use a separate experiment child directory')
    return destination
def process_live(pid):
    if pid is None:return False
    if os.name!='nt':
        try:os.kill(int(pid),0);return True
        except ProcessLookupError:return False
        except PermissionError:return True
    import ctypes
    from ctypes import wintypes
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD];kernel.OpenProcess.restype=wintypes.HANDLE
    kernel.GetExitCodeProcess.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)];kernel.GetExitCodeProcess.restype=wintypes.BOOL
    kernel.CloseHandle.argtypes=[wintypes.HANDLE]
    handle=kernel.OpenProcess(0x1000,False,int(pid))
    if not handle:return ctypes.get_last_error()!=87 # Access uncertainty is not proof of exit.
    try:
        code=wintypes.DWORD()
        return not kernel.GetExitCodeProcess(handle,ctypes.byref(code)) or code.value==259
    finally:kernel.CloseHandle(handle)
def failure_ownership(owner,coordinator_pid,worker_live):
    if owner is None or owner.get('pid')!=coordinator_pid:return owner
    return dict(owner,status='needs-process-reconciliation') if worker_live else None
def launch_worker(args,stream,run_directory,phase,**metadata):
    child=subprocess.Popen(args,stdout=stream,stderr=subprocess.STDOUT,cwd=BASE)
    # Retain the real process handle before any fallible status persistence.
    job=dict(child=child,run_directory=str(run_directory),settled=False)
    SPAWNED.append(job)
    update(phase,child_pid=child.pid,run_directory=str(run_directory),**metadata)
    return child,job
def reconcile_spawned_owner(owner,coordinator_pid):
    unresolved=[]
    for job in SPAWNED:
        if job['settled']:continue
        child=job['child'];launcher_live=child.poll() is None
        status_path=Path(job['run_directory'])/'status.json';actual_pid=None;uncertain=False
        try:
            if status_path.exists():
                actual_pid=read(status_path).get('pid')
                if type(actual_pid) is not int or actual_pid<=0:uncertain=True;actual_pid=None
            else:uncertain=True
        except (OSError,ValueError):uncertain=True
        if launcher_live or uncertain or process_live(actual_pid):
            unresolved.append(dict(child_pid=child.pid,actual_worker_pid=actual_pid,
                run_directory=job['run_directory'],launcher_live=launcher_live,status_uncertain=uncertain))
    if unresolved and (owner is None or owner.get('pid')==coordinator_pid):
        latest=unresolved[-1]
        owner=dict(pid=coordinator_pid,kind='serial-training-scoring-coordinator',
            status='needs-process-reconciliation',directory=str(EXP),**latest)
    return owner,unresolved
def record_failure(error_trace):
    state=dict(pid=os.getpid(),status='failed',traceback=error_trace,updated_unix=time.time(),goal_remains_active=True)
    ledger=None
    try:ledger=read(LEDGER)
    except (OSError,ValueError) as error:state['ledger_read_error']=repr(error)
    owner,unresolved=reconcile_spawned_owner(None if ledger is None else ledger.get('owned_numerical_job'),os.getpid())
    owner=failure_ownership(owner,os.getpid(),bool(unresolved))
    state.update(recovered_owner=owner,unreconciled_spawned_children=unresolved)
    ledger_persisted=False
    if ledger is not None:
        ledger['owned_numerical_job']=owner
        ledger['unreconciled_spawned_children']=unresolved
        ledger['current_phase']='Coordinator failure diagnosis, active overallgoal'
        ledger['next_action']='Inspectfailureandlocallytrackedchildren;verifylauncherANDactualstatusPIDexited before newworker;reconcile retainedlease/partialoutputs withoutduplicates'
        try:write(LEDGER,ledger);ledger_persisted=True
        except (OSError,ValueError) as error:state['ledger_write_error']=repr(error)
    # A failed diagnostic receipt must not prevent ownership recovery. If no
    # reliable persistence succeeded, leave the coordinator lease in place.
    retain=not ledger_persisted or bool(unresolved)
    state.update(ledger_persisted=ledger_persisted,retain_lease=retain)
    receipt_persisted=False
    try:write(ROOT/'COORDINATOR_FAILURE.json',state);receipt_persisted=True
    except (OSError,ValueError) as error:print('Failure receipt unavailable; recovered ownership/lease:',state,repr(error),flush=True)
    return dict(retain_lease=retain,ledger_persisted=ledger_persisted,
        receipt_persisted=receipt_persisted,unresolved=unresolved)
def update(phase,**extra):
    state=dict(pid=os.getpid(),started_unix=STARTED,source_sha256=sha(__file__),phase=phase,updated_unix=time.time(),**extra);write(STATUS,state)
    ledger=read(LEDGER)
    if phase!='waiting_for_preparation':ledger['owned_numerical_job']=dict(pid=os.getpid(),kind='serial-training-scoring-coordinator',status=phase,directory=str(EXP),**{k:v for k,v in extra.items() if k in ('child_pid','run_directory')})
    ledger['current_phase']=phase;write(LEDGER,ledger);print(phase,extra,flush=True)
def train(manifest,out,seed,batch,pilot=False):
    if (out/'status.json').exists():
        status=read(out/'status.json')
        if status['status']==('pilot_complete' if pilot else 'complete'):
            config=read(out/'config.json');assert config['seed']==seed and config['batch']==batch and config['manifest']==str(manifest) and config['epochs']==20 and bool(config['pilot_steps'])==pilot
            assert config['manifest_sha256']==sha(manifest)
            if not pilot:assert (out/'model.pt').exists()
            return status
    resume=(out/'partial.pt').exists() and not (out/'model.pt').exists() and not pilot
    args=[str(PYTHON),str(WORK/'train_runner.py'),'--manifest',str(manifest),'--out',str(out),'--seed',str(seed),'--epochs','20','--batch',str(batch)]
    if pilot:args+=['--pilot-steps','100']
    if resume:args+=['--resume']
    log=EXP/('pilot.log' if pilot else 'train-'+manifest.parent.name+'-'+str(seed)+'.log')
    with log.open('ab') as stream:
        child,job=launch_worker(args,stream,out,'training_pilot' if pilot else 'training',configuration=manifest.parent.name,seed=seed)
        while child.poll() is None:time.sleep(2)
    if child.returncode:raise RuntimeError(f'Worker failed exit{child.returncode}; inspect{log} and{out}/status.json; preserve checkpoint')
    result=read(out/'status.json');assert result['status']==('pilot_complete' if pilot else 'complete');job['settled']=True;return result
def main(evaluation_out='evaluation'):
    destination=evaluation_destination(evaluation_out)
    release_lease=True
    with LOCK.open('x') as f:json.dump(dict(pid=os.getpid(),started_unix=STARTED,source=str(Path(__file__))),f)
    try:
        update('waiting_for_preparation')
        wait=time.monotonic()
        while not (EXP/'PREPARATION.json').exists():
            if (EXP/'FAILURE.json').exists():raise RuntimeError('Feature preparation failed; inspect preserved FAILURE.json')
            if time.monotonic()-wait>1800:raise RuntimeError('Preparation not ready after30minutes; reconcile original worker before continuing')
            time.sleep(2)
        assert read(EXP/'PREPARATION.json')['passed'];ledger=read(LEDGER);assert ledger['owned_numerical_job'] is None,'Reconcile preexisting numerical owner'
        pilot=EXP/'pilot-b512-seed42';train(EXP/'decoded_context/manifest.json',pilot,42,512,True);throughput=read(pilot/'pilot.json')
        decision=dict(batch=512,source='100step fitting-only pilot at batch512',pilot=str(pilot),estimated_epoch_seconds=throughput['estimated_full_epoch_seconds'],architecture_unchanged=True,measured_resources=throughput['resources'],no_calibration_or_test_used=True)
        assert decision['estimated_epoch_seconds']<=3600,'Pilot indicates excessive runtime; strategy/resource review required'
        if (EXP/'PILOT_DECISION.json').exists():assert read(EXP/'PILOT_DECISION.json')==decision
        else:write(EXP/'PILOT_DECISION.json',decision)
        for configuration in ('decoded_own','raw_context','decoded_context'):
            for seed in (42,43,44):train(EXP/configuration/'manifest.json',EXP/'models'/configuration/f'seed-{seed}',seed,512)
        update('training_complete_waiting_evaluator')
        evaluator=WORK/'evaluate_runner.py';wait=time.monotonic()
        while not evaluator.exists():
            if time.monotonic()-wait>1800:raise RuntimeError('Evaluation implementation pending; heartbeat should continue engineering from9complete models')
            time.sleep(2)
        # Root must release a reviewed evaluator explicitly; mere file presence
        # is not a promise its implementation/tests are complete.
        while not (ROOT/'EVALUATOR_READY.json').exists():
            if time.monotonic()-wait>1800:raise RuntimeError('Evaluator review/release pending; preserve completed models for heartbeat continuation')
            time.sleep(2)
        released=read(ROOT/'EVALUATOR_READY.json');assert released['source_sha256']==sha(evaluator),'Evaluator changed after reviewed release'
        if not (destination/'RESULTS.json').exists():
            if destination.exists():raise RuntimeError('Partial evaluation exists; preserve it and choose a new reviewed output directory')
            log=EXP/(destination.name+'.log')
            with log.open('ab') as stream:
                args=[str(PYTHON),str(evaluator),'--experiment',str(EXP),'--out',str(destination)];child,job=launch_worker(args,stream,destination,'calibration_and_full_evaluation');code=child.wait()
            if code:raise RuntimeError(f'Evaluation failed exit{code}; inspect{log}, preserve partialscores and frozen cutoff')
            assert read(destination/'status.json')['status']=='complete' and (destination/'RESULTS.json').exists()
            job['settled']=True
        else:
            assert read(destination/'status.json')['status']=='complete' and not (destination/'FAILURE.json').exists()
            assert read(destination/'RESULTS.json')['schema']==released['evaluation_schema']
        update('evaluation_ready_independent_review')
        ledger=read(LEDGER);ledger['owned_numerical_job']=None;ledger['current_phase']='Independent audit and Franklin strategic decision';ledger['next_action']='Review001results againstGOAL_CONTRACT; independentlyaudit orfixevaluation, thenstrategypivot/nextbrief iftargetsnotmet. Externaldecodertrack cannotalonefinishgoal.';write(LEDGER,ledger)
    except BaseException:
        # Even an unexpected bug in failure reporting must not remove the lease.
        release_lease=False
        release_lease=not record_failure(traceback.format_exc())['retain_lease']
        raise
    finally:
        # This coordinator owns this small lease; scientific artifacts remain.
        try:
            if release_lease and read(LOCK).get('pid')==os.getpid():LOCK.unlink()
        except (OSError,ValueError):pass
STARTED=time.time()
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation-out',default='evaluation',help='New evaluation child directory inside this experiment')
    main(parser.parse_args().evaluation_out)
