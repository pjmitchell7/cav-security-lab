"""Owned necessary-only full fitting structural screen; no fit/density scoring."""
import argparse,ast,csv,ctypes,hashlib,json,os,struct,sys,time
from pathlib import Path
SOURCE=Path(__file__).resolve().parent;sys.path.insert(0,str(SOURCE))
import run_marginal_support_attribution_009_v4 as u
ROOT=u.ROOT;P=u.P;EXP=u.EXP;OLD=u.OLD;PARENT=u.PARENT;R=ROOT/'piccolo-generalization-20261103'
PHASE='010-wholefit-structural-feasibility';PENDING=9122682;OUTPUT=1024**2
need=u.need;read=u.read;sha=u.sha
# Exact local import closure filled prospectively from AST before source freeze.
REQUIRED=('coordinate_authenticated_loaders_010.py', 'coordinate_cache_rows_010.py', 'coordinate_causal_index_010.py', 'coordinate_domain_routes_010_v3.py', 'coordinate_first_fold_provider_010_v2.py', 'coordinate_first_fold_selection_010_v3.py', 'coordinate_fold_stream_010.py', 'coordinate_input_bindings_010.py', 'coordinate_model_selection_010_v3.py', 'coordinate_native_batch_registry_010.py', 'coordinate_native_search_010_v5.py', 'coordinate_paired_forward_010_v2.py', 'coordinate_raw_stream_010.py', 'coordinate_training_inputs_010.py', 'exact_benign_reference_010.py', 'exact_observation_counts_010.py', 'exact_reference_batch_010.py', 'execution_resource_snapshot_009_v1.py', 'external_absolute_probe_stage_b_v2_006.py', 'fit_coordinate_density_010.py', 'fit_coordinate_density_010_v2.py', 'fixture_marginal_support_attribution_009.py', 'fixture_marginal_support_attribution_009_v2.py', 'joint_field_residual_010_v3.py', 'marginal_support_attribution_009.py', 'marginal_support_attribution_009_v2.py', 'native_svd_batch_010_v2.py', 'run_marginal_support_attribution_009_v4.py', 'run_owned_audit.py', 'run_wholefit_structural_feasibility_010.py', 'structural_feasibility_resource_010_v2.py', 'temporary_disk_policy_009_marginal_support_v1.py', 'trajectory_array_transaction_008_v4.py', 'trajectory_storage_008_v3.py', 'vector_native_logmass_010.py', 'window_absolute_007.py', 'window_snapshot_009.py', 'wire_coordinate_context_010.py', 'wire_partition_selection_010_v2.py', '__pycache__\\run_owned_audit.cpython-312.pyc')
PARENT_SHA='f4d3edc251c92e42c0384706484fd40e28583fdc78b8c9888aa3af92c7168fdf'
CENSUS_SHA='6bb87033bc812cacc44e27575fcebe5feae271ea2d667cd2b9ceddf51226f3cc'
NP_INIT_SHA='fe2fec0788b33a3f9841a10acd47c3936138d72f35b47b3343a20dc769209bad'


def runtime_snapshot(profile,pins,check):
    from threadpoolctl import threadpool_info
    inventory=profile['runtime']['code_inventory'];dependency=Path(profile['runtime']['dependency_root']);python=Path(profile['runtime']['python_root']);files={};origins={}
    for name,module in list(sys.modules.items()):
        path=getattr(module,'__file__',None)
        if not path:continue
        path=Path(path).resolve();key=str(path)
        if path.suffix.lower() not in ('.py','.pyc','.pyd'):continue
        expected=pins.get(key) if path.is_relative_to(SOURCE) else inventory.get(key)
        need(expected is not None and sha(path,check)==expected,'Qualified actual imported module '+key);files[key]=expected;origins[name]=key
        cache=getattr(module,'__cached__',None)
        if cache and Path(cache).exists():
            cache=Path(cache).resolve();expected=pins.get(str(cache),inventory.get(str(cache)));need(expected is not None and sha(cache,check)==expected,'Qualified existing module cache');files[str(cache)]=expected
    package=next(p for p in profile['runtime']['packages'] if p['distribution']=='numpy')
    for path,h in package['metadata_hashes'].items():need(sha(path,check)==h,'NumPy metadata bytes')
    # Enumerate actual process DLLs without importing psutil/SciPy/model packages.
    process=ctypes.windll.kernel32.GetCurrentProcess();modules=(ctypes.c_void_p*4096)();needed=ctypes.c_ulong()
    psapi=ctypes.WinDLL('psapi');psapi.EnumProcessModules.argtypes=(ctypes.c_void_p,ctypes.c_void_p,ctypes.c_ulong,ctypes.POINTER(ctypes.c_ulong));psapi.GetModuleFileNameExW.argtypes=(ctypes.c_void_p,ctypes.c_void_p,ctypes.c_wchar_p,ctypes.c_ulong)
    need(psapi.EnumProcessModules(process,modules,ctypes.sizeof(modules),ctypes.byref(needed)) and needed.value<=ctypes.sizeof(modules),'Bounded native module inventory')
    native={}
    for module in modules[:needed.value//ctypes.sizeof(ctypes.c_void_p)]:
        check();text=ctypes.create_unicode_buffer(32768);need(psapi.GetModuleFileNameExW(process,module,text,len(text)),'Native module path');path=Path(text.value).resolve();h=sha(path,check);native[str(path)]=h
        if path.is_relative_to(dependency):need(inventory.get(str(path))==h,'Qualified NumPy/native dependency bytes')
    from threadpoolctl import threadpool_info
    pools=threadpool_info();need(all(pool.get('num_threads',0)<=2 for pool in pools),'Actual2thread BLAS pools')
    return dict(threadpools=pools,files=files,module_origins=origins,native=native,sys_path=list(sys.path),interpreter=str(Path(sys.executable).resolve()),interpreter_sha256=sha(sys.executable,check),numpy_version=sys.modules['numpy'].__version__,numpy_origin=str(Path(sys.modules['numpy'].__file__).resolve()))


def census_bindings(path,parent):
    from coordinate_input_bindings_010 import parse_state_census
    return parse_state_census(Path(path).read_text(encoding='utf-8'),tuple(parent['vocabulary']),tuple(parent['capture_order']))


def execute(args):
    start=time.monotonic();cpu=time.process_time();peak=[0]
    def deadline():need(time.monotonic()-start<=1800 and time.process_time()-cpu<=1200,'1800wall/1200CPU whole-stage bound')
    need(sha(args.release,deadline)==args.release_sha256,'Literal root release bytes');release=read(args.release)
    need(release['schema']=='can010-structural-feasibility-release-v1' and release['passed'] is True and release['approved_phases']==[PHASE] and release['necessary_only_structural_permission'] is True,'Only fresh exact structural phase authority')
    need(all(release[k] is False for k in ('fitting_permission','scoring_permission','calibration_permission','test_permission','attack_permission','resume_permission','cleanup_permission')),'No model/evaluation/retry/cleanup authority')
    need((release['wall_seconds'],release['process_cpu_seconds'],release['host_bytes'],release['output_bytes'],release['threads'],release['expected_existing_outstanding_bytes'],release['future_reserved_bytes'])==(1800,1200,768*1024**2,OUTPUT,2,PENDING,0),'Fixed bounds/entire original reservations')
    out=EXP/'010-wholefit-structural-feasibility-attempt-1';need(release['output_directory']==str(out) and not out.exists() and not list(EXP.glob('010-wholefit-structural-feasibility-attempt-*')),'Fresh attempt1 only, preserve all past work')
    pins=release['source_hashes'];need(set(pins)=={str(SOURCE/n) for n in REQUIRED},'Exact prospective local closure')
    for path,h in pins.items():need(sha(path,deadline)==h,'Literal source closure')
    def authenticated(name,check=deadline):
        path=Path(release[name+'_path']);need(path==path.resolve() and sha(path,check)==release[name+'_sha256'],'Bound '+name);return read(path)
    review=authenticated('independent_source_review');admission=authenticated('resource_admission');amendment=authenticated('executive_amendment');protocol=authenticated('protocol')
    need(release['protocol_sha256']=='3fe95b9ccaa96fb2d4765ec6dca90d6224a960e6fe02d36b05c0763599931ad8','Unchanged scientific protocol bytes')
    need(review['passed'] is True and review['source_hashes']==pins and review['accepted_phases']==[PHASE] and admission['passed'] is True and admission['source_hashes']==pins,'Independent source/resource admission')
    need(release['executive_amendment_sha256']=='5135024380e0c74d4fa4ac6e6bd8a95af26898d5e3a2889c8e4da00746cf882e','Frozen executive staged amendment hash')
    need(amendment['next_phase']==PHASE and amendment['supersedes_monolithic_positive_path_admission_before_rejection_gate'] is True and amendment['execution_permission'] is False,'Explicit staged prerequisite, not positive fit admission')
    need(sha(u.PROFILE,deadline)==u.PROFILE_SHA,'Qualified full profile');profile=read(u.PROFILE);runtime=profile['runtime']
    need(sys.flags.isolated and sys.dont_write_bytecode and Path(sys.executable).resolve()==Path(runtime['interpreter']['path']).resolve() and sha(sys.executable,deadline)==runtime['interpreter']['sha256'],'Qualified -B-I CPython')
    sys.path[:]=[runtime['dependency_root'],str(SOURCE)]+[p for p in sys.path if p and 'site-packages' not in p.lower() and Path(p).is_relative_to(Path(runtime['python_root']))]
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='2'
    acceptance=authenticated('cache_semantic_acceptance');native=authenticated('cache_semantic_native_receipt');inventory=authenticated('raw_source_inventory');census_acceptance=authenticated('census_actual_acceptance')
    parent_path=EXP/'cache-build-attempt-1/COMPLETE.json';need(sha(parent_path,deadline)==PARENT_SHA==release['cache_complete_sha256']==acceptance['cache_complete_sha256'],'Original accepted parent')
    parent=read(parent_path);need(acceptance['passed'] is True and acceptance['native_exit_code']==0 and native['exit_code']==0 and native['normal_terminal_verified'] is True and acceptance['native_receipt_sha256']==release['cache_semantic_native_receipt_sha256'],'External original cache native0 +actual independent acceptance')
    need(native['schema']=='can008-root-observed-native-v1' and native['phase']=='008-trajectory-cache-audit' and native['cache_completion_sha256']==PARENT_SHA,'Canonical externally observed cache native proof')
    census=Path(release['state_census_path']);need(sha(census,deadline)==CENSUS_SHA and census_acceptance['passed'] is True,'Accepted original full-state census')
    states,querycounts=census_bindings(census,parent)
    need(len(parent['vocabulary'])==106 and len(parent['capture_order'])==7,'Complete106-ID seven-fitting provenance')
    byname={entry['capture']:entry for entry in inventory['data_inventory'] if entry['split']=='train'}
    for entry in parent['captures']:
        metadata=byname[entry['capture']];need(metadata['role']=='benign' and metadata['path']==entry['raw_path'] and metadata['rows']==entry['raw_rows'] and metadata['sha256_from_frozen_allocation']==entry['raw_sha256'],'All7 original fitting metadata bindings')
    from structural_feasibility_resource_010_v2 import structural_policy,expiry
    import run_owned_audit as lease
    import external_absolute_probe_stage_b_v2_006 as q
    import trajectory_storage_008_v3 as storage
    from trajectory_array_transaction_008_v4 import AllocationRegistry
    with structural_policy(ROOT,release['policy_path'],release['policy_sha256'],minimum_remaining_seconds=2100) as policy:
        stable=authenticated('root_stable_resource_preflight');samples=stable['samples']
        need(stable['passed'] is True and stable['phase']==PHASE and stable['source_hashes']==pins and len(samples)==2 and samples[1]['monotonic_seconds']-samples[0]['monotonic_seconds']>=30 and 0<=time.time()-stable['observed_epoch_seconds']<=120,'Fresh2samples30s/120s resource proof')
        for sample in samples:need(sample['free_ram_bytes']>=3*1024**3 and sample['free_disk_bytes']>=sample['minimum_all_reserved_disk_bytes']+300*1024**2,'Stable RAM/disk cushion')
        need(lease.resources(ROOT)['free_ram_bytes']>=3*1024**3,'Actual entry3GiBRAM');budget=storage.ArtifactBudget(EXP,OLD,expected_parent=PARENT);entry=budget.check(OUTPUT,unwritten_bytes=PENDING)
        need(entry['free_disk_bytes']>=storage.FREE_FLOOR+entry['remaining_reserved_bytes']+PENDING+300*1024**2,'300MiB OS cushion separate from artifact reservation')
        with lease.numerical_lease(ROOT,PHASE,out=out) as identity:
            registry=[None];last=[-1e30]
            def check(force=False):
                deadline();expiry()
                if force or time.monotonic()-last[0]>=1:
                    lease.resources(ROOT);q.owner(identity);peak[0]=max(peak[0],u.memory());need(peak[0]<=768*1024**2,'768MiB peak working set')
                    need(not any(n.split('.')[0] in ('scipy','sklearn','torch','psutil') for n in sys.modules),'No unnecessary model/other numerical packages')
                    if registry[0] is not None:
                        need(registry[0].unwritten_bytes==PENDING,'All9122682 oldpending preserved');used=storage.tree_bytes(out) if out.exists() else 0;need(used<=OUTPUT,'1MiB hard output');budget.check(OUTPUT-used,unwritten_bytes=PENDING)
                    last[0]=time.monotonic()
            check(True);registry[0]=AllocationRegistry(budget,check);check(True)
            import numpy as np
            need(np.__version__=='2.3.0' and sha(np.__file__,check)==NP_INIT_SHA,'Exact NumPy-only origin/version')
            import coordinate_first_fold_provider_010_v2 as provider_module
            import coordinate_authenticated_loaders_010 as loader_module
            from coordinate_authenticated_loaders_010 import AuthenticatedLoaders
            from coordinate_input_bindings_010 import scan_cache_query_counts,build_inputs
            from coordinate_first_fold_selection_010_v3 import structural_screen
            from coordinate_cache_rows_010 import array_header,CACHE_DTYPE
            bindings=[];inputs=[];children=[]
            for ordinal in range(3,7):
                item=parent['captures'][ordinal];capture=item['capture'];metadata=byname[capture]
                need(metadata['path']==item['raw_path'] and metadata['sha256_from_frozen_allocation']==item['raw_sha256'] and metadata['rows']==item['raw_rows'],'Exact original four fitting sources')
                need(sha(item['completion_path'],check)==item['completion_sha256'],'Full child completion hash');child=read(item['completion_path']);need(child['complete'] is True and child['capture']==capture and child['capture_code']==ordinal,'Exact child completed capture')
                selected=querycounts[capture]
                if sum(n for query,n in selected)!=item['selected_rows']:
                    # Metadata-only fallback counts query_code, not payload/history.
                    path=Path(item['arrays']['cache.npy']['path'])
                    need(sha(path,check)==item['arrays']['cache.npy']['sha256'],'Authenticate cache BEFORE fallback metadata reads')
                    with path.open('rb') as stream:selected=scan_cache_query_counts(stream,selected_rows=item['selected_rows'],raw_rows=item['raw_rows'],capture_code=ordinal,vocabulary=tuple(parent['vocabulary']),check=check)
                need(sum(n for query,n in selected)==item['selected_rows'] and all(0<=n<=256 for query,n in selected),'Exact106 selected query count conservation')
                querycounts[capture]=selected;children.append(item)
            vocabulary,typed_inputs=build_inputs(provider_module,loader_module,parent,querycounts)
            inputs=list(typed_inputs);bindings=[item.binding for item in inputs]
            need(sum(b.raw_rows for b in bindings)==6228935,'ALL four whole captures6228935 rows')
            loaders=AuthenticatedLoaders(np,provider_module,tuple(inputs),tuple(parent['vocabulary']),check=check)
            def authenticate_inputs():
                need(sha(parent_path,check)==PARENT_SHA and sha(census,check)==CENSUS_SHA,'Parent/census conserved')
                for item in children:need(sha(item['completion_path'],check)==item['completion_sha256'],'All four child commits conserved')
                for path,h in pins.items():need(sha(path,check)==h,'Source closure conserved')
                return loaders.authenticate_all()
            before_inputs=authenticate_inputs();before=runtime_snapshot(profile,pins,check);out.mkdir()
            def write(name,value):
                check(True);data=(json.dumps(value,separators=(',',':'),allow_nan=False)+'\n').encode();need(storage.tree_bytes(out)+len(data)<=OUTPUT,'Compact1MiB prospective write');budget.write_new_json(out/name,value,unwritten_bytes=PENDING)
            write('FROZEN.json',dict(schema='can010-structural-feasibility-frozen-v1',identity=identity,phase=PHASE,release_sha256=args.release_sha256,source_hashes=pins,policy=policy,cache_parent_sha256=PARENT_SHA,state_census_sha256=CENSUS_SHA,bindings=[b.__dict__ for b in bindings],runtime=before,necessary_only=True,model_fitting=False,density_scoring=False,reference_cut_validation=False))
            provider=provider_module.FirstFoldProvider(np,tuple(parent['vocabulary']),tuple(bindings),loaders.selected,loaders.raw,state_counts=states,state_census_sha256=CENSUS_SHA,check=check)
            try:
                provider.prepare_summaries();reports=structural_screen(provider)
            finally:provider.close()
            need(len(reports)==3 and sum(len(x['captures']) for x in reports.values())==12,'Complete3classes x4heldouts')
            after_inputs=authenticate_inputs();after=runtime_snapshot(profile,pins,check)
            need(all(after['files'].get(path)==h for path,h in before['files'].items()) and all(after['module_origins'].get(name)==path for name,path in before['module_origins'].items()) and before['sys_path']==after['sys_path'] and before['interpreter_sha256']==after['interpreter_sha256'] and before['threadpools']==after['threadpools'],'Runtime imported bytes/origins/pools conserved')
            decision='REJECT_EXACT_POLICY' if all(not x['possible'] for x in reports.values()) else 'PREREQUISITE_ONLY_STOP'
            write('RESULT.json',dict(schema='can010-structural-feasibility-result-v1',decision=decision,reports=reports,captures=4,raw_rows=6228935,classes=3,inner_reports=12,input_hashes_before=before_inputs,input_hashes_after=after_inputs,runtime_after=after,goal_complete=False,positive_path_permission=False,scientific_scope='Necessary optimistic output-support bound ONLY. Any pass cannot qualify a model or demonstrate detection. No fitting/scoring/reference/calibration/test/attack work.'))
            write('COMPLETE.json',dict(schema='can010-structural-feasibility-complete-v1',complete=True,files={p.name:sha(p,check) for p in out.iterdir() if p.is_file()},elapsed_wall_seconds=time.monotonic()-start,process_cpu_seconds=time.process_time()-cpu,peak_host_bytes=peak[0],pending_bytes=PENDING,native_exit_proof_required=True,independent_actual_acceptance_required=True,goal_complete=False));check(True)
    need(storage.FREE_FLOOR==8*1024**3 and storage.NEW_CAP==1024**3 and storage.COMBINED_CAP==3*1024**3,'Original defaults restored')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--release',required=True);parser.add_argument('--release-sha256',required=True);execute(parser.parse_args())
