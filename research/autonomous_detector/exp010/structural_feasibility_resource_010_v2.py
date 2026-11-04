"""Finite READONLY structural-feasibility resource scope; no execution authority."""
from contextlib import contextmanager
from datetime import datetime,timezone
from pathlib import Path
import ctypes,hashlib,json,os,shutil
ROOT=Path(__file__).resolve().parents[2]/'outputs/detector-engineering/autonomous'
PHASE='010-wholefit-structural-feasibility';EXPIRY='2026-11-04T07:00:00+00:00'
ORIGINAL=1024**3;AMENDED=1107296256;FLOOR=4*1024**3
PRIOR='e34801d94bef8b9163a3e6a5ab812df1989e94ca80908088188a1eeff75fe3b8'
def need(ok,message):
    if not ok:raise ValueError(message)
def expiry(minimum=0):
    remaining=(datetime.fromisoformat(EXPIRY)-datetime.now(timezone.utc)).total_seconds()
    need(remaining>=minimum and remaining>0,'Finite structural phase expiry/horizon');return remaining
@contextmanager
def structural_policy(root,path,digest,*,minimum_remaining_seconds=2100):
    need(Path(root)==ROOT and Path(root).resolve()==ROOT,'Exact owned root')
    path=Path(path);need(path.is_absolute() and path.resolve()==path and path.is_relative_to(ROOT),'Exact policy path')
    data=path.read_bytes();need(hashlib.sha256(data).hexdigest()==digest,'Literal phase policy');policy=json.loads(data)
    decision=ROOT/'piccolo-generalization-20261103/WHOLEFIT_STRUCTURAL_RESOURCE_DECISION_V2.json'
    need(hashlib.sha256(decision.read_bytes()).hexdigest()=='0c9275890db27b326febb45c49c7582ca0c6dc46514d0ec2c74ee13fdf5b434c','Exact independently reviewed entry3GiB resource decision')
    expected=dict(schema='can010-structural-resource-policy-v1',phase=PHASE,execution_permission=False,free_disk_floor_bytes=FLOOR,original_exp008_cap_bytes=ORIGINAL,amended_exp008_cap_bytes=AMENDED,combined_007_008_cap_bytes=3*1024**3,pending_bytes=9122682,additional_allowance_bytes=0,entry_free_ram_bytes=3*1024**3,live_free_ram_bytes=1536*1024**2,entry_extra_disk_bytes=300*1024**2,host_bytes=768*1024**2,output_bytes=1024**2,wall_seconds=1800,process_cpu_seconds=1200,threads=2,expiry_overhead_seconds=300,expires_utc=EXPIRY,prior_cap_authority_sha256=PRIOR,reserve_entire_remaining=True,reserve_all_pending=True,automatic_extension=False)
    need(policy==expected,'Exact scoped resource decision, no unreviewed policy fields')
    prior=ROOT/'piccolo-engineering/ROOT_EXP009_ONE_TIME_EXECUTION_OVERHEAD_AMENDMENT_V1.json';need(hashlib.sha256(prior.read_bytes()).hexdigest()==PRIOR,'Existing allowance only')
    expiry(minimum_remaining_seconds)
    import run_owned_audit as lease
    import trajectory_storage_008_v3 as storage
    old_resources=lease.resources
    need(storage.FREE_FLOOR==8*1024**3 and storage.NEW_CAP==ORIGINAL and storage.COMBINED_CAP==3*1024**3,'Original defaults before finite scope')
    def resources(parent):
        expiry();need(Path(parent)==ROOT,'Exact phase resource root');free_disk=shutil.disk_usage(parent).free
        class Memory(ctypes.Structure):
            _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('totalPhys','availPhys','totalPageFile','availPageFile','totalVirtual','availVirtual','availExtendedVirtual')]
        state=Memory();state.length=ctypes.sizeof(state);need(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)),'Available RAM proof')
        need(state.availPhys>=1536*1024**2 and free_disk>=FLOOR,'Live1.5GiBRAM/4GiBphase floor')
        return dict(free_ram_bytes=int(state.availPhys),free_disk_bytes=int(free_disk))
    try:
        lease.resources=resources;storage.FREE_FLOOR=FLOOR;storage.NEW_CAP=AMENDED;resources(ROOT)
        yield dict(policy_path=str(path),policy_sha256=digest,policy=policy)
    finally:
        lease.resources=old_resources;storage.FREE_FLOOR=8*1024**3;storage.NEW_CAP=ORIGINAL
