"""Independent saved014cal F32 order-statistics checker; stdlib only.
No raw/model/prediction replay or execution/acceptance authority on import.
"""
import argparse,ast,hashlib,json,math,os,struct,time
from pathlib import Path
CAPTURES=(('ambient_dyno_drive_basic_short',1063624,33237),('ambient_dyno_drive_radio_infotainment',932852,29150))
ARMS=('M','A','F');PHASE='014-calibration'
METHOD='82190b58691dd532718ce96290d43ab30982c788fb261643ea3c91103ab1f809'
MODEL='8a0c73a62792d68c2ce14c6fd2012ada0056f1d3ecc727ad41fb0608e8259fb2'
AUTHORITY='bf8fabd1573849c9fdbb19c17195c06e9e6882626f4943b40ef084899d0db7a2'
INVENTORY='2d9c24d8cce4ea7e55ec97a527339d9fa1531cf69cf5b82d540240ccae2c892b'
QUAL='fcf38e21dbd03dd44498e4f61128599c48a7c68c6369ba4cbc48da0028647c90'

def need(value,message):
    if not value:raise ValueError(message)

def ordinary(path):
    path=Path(path);need(path.is_absolute() and path.resolve()==path and path.is_file(),'Canonical ordinary input')
    for p in (path,*path.parents):need(not p.is_symlink() and not getattr(p.lstat(),'st_file_attributes',0)&0x400,'No reparse ancestry')
    return path

def sha(path,check=lambda:None):
    h=hashlib.sha256()
    with ordinary(path).open('rb') as f:
        while True:
            check();b=f.read(1024*1024)
            if not b:return h.hexdigest()
            h.update(b)

def read(path):
    need(ordinary(path).stat().st_size<=2*1024**2,'Bounded JSON input')
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def header(f,dtype,shape):
    need(f.read(6)==b'\x93NUMPY','NPY magic');v=f.read(2);need(v in (b'\x01\x00',b'\x02\x00',b'\x03\x00'),'NPY version')
    width=2 if v==b'\x01\x00' else 4;b=f.read(width);need(len(b)==width,'Header length')
    n=int.from_bytes(b,'little');need(0<n<=4096,'Bounded NPY header');b=f.read(n);need(len(b)==n,'Full header')
    h=ast.literal_eval(b.decode('utf8' if v==b'\x03\x00' else 'latin1'))
    need(h==dict(descr=dtype,fortran_order=False,shape=shape),'Exact scalar dtype/shape/order')
    return f.tell()

def saved_arrays(scores,status,n,check=lambda:None):
    """Independent F32 decode, including signed scores; no clipping or rounding."""
    columns=[[],[],[]];patterns=[0]*8;hs=hashlib.sha256();hu=hashlib.sha256()
    with ordinary(scores).open('rb') as sf,ordinary(status).open('rb') as uf:
        so=header(sf,'<f4',(n,3));uo=header(uf,'|u1',(n,))
        need(Path(scores).stat().st_size==so+12*n and Path(status).stat().st_size==uo+n,'Exact NPY extent')
        for start in range(0,n,512):
            check();count=min(512,n-start);b=sf.read(count*12);u=uf.read(count)
            need(len(b)==count*12 and len(u)==count,'Complete payload');hs.update(b);hu.update(u)
            for value in u:need(value<8,'Calibration low3 reason bits only');patterns[value]+=1
            for row in struct.iter_unpack('<fff',b):
                for a,value in enumerate(row):need(math.isfinite(value),'Every saved F32 finite');columns[a].append(value)
        need(not sf.read(1) and not uf.read(1),'No trailing data')
    return columns,patterns,hs.hexdigest(),hu.hexdigest()

def order_statistics(columns,patterns,per_capture,check=lambda:None):
    n=sum(per['valid_windows'] for per in per_capture);need(n>0 and all(len(c)==n for c in columns),'Pooled full population')
    rank=(99*(n-1)+99)//100;cuts=[]
    for arm,column in zip(ARMS,columns):
        check();ordered=sorted(column);cut=ordered[rank]
        below=sum(x<cut for x in column);equal=sum(x==cut for x in column);above=sum(x>cut for x in column)
        need(below<=rank<below+equal and below+equal+above==n,'Full ties at integer higher99')
        cuts.append(dict(arm=arm,cut_f32_as_json_float=cut,cut_f32_le_hex=struct.pack('<f',cut).hex(),strictly_below=below,equal_to_cut=equal,strictly_above=above))
    return dict(capture_counts=per_capture,pooled_valid_windows=n,zero_based_rank=rank,reason_patterns=patterns,unresolved_windows=sum(patterns[1:]),cuts=cuts)

def verify_saved(output,release_path,release_sha256,native_path,native_sha256,check=lambda:None):
    """Caller must externally observe genuine native0/deadPID and own finite lease.
    Supplied native JSON hash authenticates root evidence; it cannot observe OS history.
    """
    out=Path(output);need(out.is_absolute() and out.resolve()==out and out.name=='014-calibration-attempt-1','Exact fresh producer scope')
    need(sha(release_path,check)==release_sha256 and sha(native_path,check)==native_sha256,'Literal root evidence hashes')
    release=read(release_path);native=read(native_path)
    need(release['schema']=='can014-calibration-release-v1' and release['passed'] is True and release['approved_phases']==[PHASE] and release['calibration_permission'] is True and release['output_directory']==str(out),'Exact producer release')
    need(native['schema']=='can014-root-observed-native-v1' and native['phase']==PHASE and native['native_exit_code']==0 and native['normal_terminal_verified'] is True and native['release_sha256']==release_sha256 and native['owned_job_and_lock_clear'] is True and native['source20_post_hashes_verified'] is True,'Root observed normal terminal and cleared owner')
    need(native_sha256=='dd7a64dfab0c57ffe6a6937278a2fc05b9954757a54e484693f2768e4117a50f' and type(native['worker_pid']) is int and native['worker_pid']>0 and type(native['parent_pid']) is int and native['parent_pid']>0 and type(native['token']) is str and native['token'],'Concrete literal root native identity')
    child_path=Path(native_path).parent/'ROOT_CALIBRATION_014_CHILD_NATIVE_V1.json'
    need(sha(child_path,check)==native['terminal_receipt_sha256'],'Authenticated child terminal')
    child=read(child_path);need(child['schema']=='can014-root-calibration-child-native-terminal-v1' and child['phase']==PHASE and child['native_exit_code']==0 and child['normal_terminal_verified'] is True and child['release_sha256']==release_sha256 and child['worker_pid']==native['worker_pid'] and child['parent_pid']==native['parent_pid'],'Matching child terminal')
    pins=release['source_hashes'];need(len(pins)==20,'Producer source20 closure')
    for p,digest in pins.items():need(sha(p,check)==digest,'Immutable producer source')
    def bound(name,expected=None):
        p=Path(release[name+'_path']);digest=release[name+'_sha256'];need(expected is None or digest==expected,'Fixed '+name)
        need(sha(p,check)==digest,'Authenticated '+name);return read(p)
    authority=bound('population_authority',AUTHORITY);inventory=bound('source_inventory',INVENTORY);qual=bound('qualification_actual',QUAL)
    need(qual['passed'] is True and qual['complete'] is True and qual['native_exit_code']==0 and qual['model_sha256']==MODEL,'Accepted frozen bank qualification')
    bound('method',METHOD);bound('method_review','49a741370848df5f31c187d6656ed770ba9dc836afaa3d69115c39cd3b97336f')
    frozen=read(out/'FROZEN.json');result=read(out/'RESULT.json');complete=read(out/'COMPLETE.json');cutdoc=read(out/'CUTS.json')
    need(frozen['source_hashes']==result['source_hashes']==complete['source_hashes']==cutdoc['source_hashes']==pins,'All source identities')
    need(all(doc['phase']==PHASE for doc in (frozen,result,complete,cutdoc)) and all(doc['release_sha256']==release_sha256 for doc in (frozen,complete,cutdoc)),'Phase/release identities')
    need(frozen['model_sha256']==cutdoc['model_sha256']==MODEL and frozen['method_sha256']==cutdoc['method_sha256']==METHOD and frozen['qualification_actual_sha256']==QUAL,'Model/method/qualification identities')
    need(result['complete'] is True and result['passed'] is True and complete['complete'] is True and result['test_read'] is False and result['model_fitted'] is False and result['raw_rows']==1996476 and result['valid_windows']==62387,'Complete calibration population only')
    expected={'FROZEN.json','RESULT.json','CUTS.json','COMPLETE.json'}|{str(Path(cap)/name) for cap,_,_ in CAPTURES for name in ('scores.npy','status.npy','ALLOCATION.json','ARRAYS_COMPLETE.json')}
    actual={str(p.relative_to(out)) for p in out.rglob('*') if p.is_file()}
    need(actual==expected and set(complete['files'])==expected-{'COMPLETE.json'} and set(native['output_artifact_hashes'])=={str(out/name) for name in expected},'Complete exact12 file inventory')
    hashes={name:sha(out/name,check) for name in sorted(expected)}
    need(sum((out/name).stat().st_size for name in expected)<=2*1024**2,'Producer 2MiB hard bound')
    for name,digest in hashes.items():
        need(native['output_artifact_hashes'][str(out/name)]==digest,'All native artifact hashes')
        if name!='COMPLETE.json':need(complete['files'][name]==digest,'Complete artifact hash')
    reports=result['captures'];need(len(reports)==2 and [r['capture'] for r in reports]==[c[0] for c in CAPTURES],'Both ordered captures')
    geometries={x['capture']:x['geometry'] for x in authority['cal_geometry']};metas={x['capture']:x for x in inventory['data_inventory']}
    pooled=[[],[],[]];joint=[0]*8;per=[];ranges=[]
    for (cap,rawrows,n),report in zip(CAPTURES,reports):
        check();directory=out/cap;geometry=geometries[cap];meta=metas[cap]
        need(meta['role']=='benign' and meta['split']=='cal' and meta['rows']==rawrows and geometry['raw_rows']==rawrows and geometry['valid_windows']==n,'Canonical metadata population')
        need(result['input_prepost_hashes'][meta['path']]==meta['sha256_from_frozen_allocation'],'Saved whole-source pre/post digest assertion')
        need(report['complete'] is True and report['raw_rows']==rawrows and report['valid_windows']==n and report['raw_label_positive_frames']==0,'Capture count/label assertions')
        for key in ('geometric_windows','invalid_gap_windows','timestamp_f64_sha256','valid_u1_sha256'):need(report[key]==geometry[key],'Canonical geometry/hash assertion')
        columns,patterns,hs,hu=saved_arrays(directory/'scores.npy',directory/'status.npy',n,check)
        need(report['valid_scores_f32_sha256']==hs and report['valid_status_u1_sha256']==hu and report['valid_U_joint_patterns']==patterns,'Independent payload digests/U reasons')
        for key,total in (('source_DLC_counts',rawrows),('frame_U_joint_patterns',rawrows),('all_geometric_U_joint_patterns',geometry['geometric_windows'])):
            counts=report[key];need(len(counts)==(9 if key=='source_DLC_counts' else 8) and all(type(v)is int and v>=0 for v in counts) and sum(counts)==total,'Count algebra '+key)
        intent=read(directory/'ALLOCATION.json');closed=read(directory/'ARRAYS_COMPLETE.json')
        need(closed['complete'] is True and closed['allocation_sha256']==hashes[str(Path(cap)/'ALLOCATION.json')] and closed['binding']==intent['binding'],'Allocation closure')
        need(intent['binding']==dict(capture=cap,source_sha256=meta['sha256_from_frozen_allocation'],release_sha256=release_sha256,phase=PHASE),'Allocation source/release binding')
        need(set(intent['files'])==set(closed['files'])=={'scores.npy','status.npy'},'Exactly two capture arrays')
        for name,dtype,shape,size in (('scores.npy','<f4',[n,3],n*12),('status.npy','|u1',[n],n)):
            spec=intent['files'][name];need(spec['dtype']==dtype and spec['shape']==shape and spec['file_bytes']==size+spec['header_bytes'] and (directory/name).stat().st_size==spec['file_bytes'] and closed['files'][name]==hashes[str(Path(cap)/name)],'Typed allocation extent/hash')
            with (directory/name).open('rb') as f:need(hashlib.sha256(f.read(spec['header_bytes'])).hexdigest()==spec['header_sha256'],'Allocated header hash')
        for a in range(3):pooled[a].extend(columns[a])
        joint=[x+y for x,y in zip(joint,patterns)];per.append(dict(capture=cap,valid_windows=n,unresolved_windows=sum(patterns[1:]),reason_patterns=patterns))
        ranges.append(dict(capture=cap,arms={arm:dict(minimum=min(c),maximum=max(c)) for arm,c in zip(ARMS,columns)}))
    rebuilt=order_statistics(pooled,joint,per,check)
    for saved in (result['cutpoints'],cutdoc['cutpoints']):
        need(saved['schema']=='can014-pure-calibration-cutpoints-v1' and saved['quantile']=='higher99_integer_rank' and saved['classification_rule']=='strict score > frozen cut' and saved['unresolved_fallback_windows_included'] is True,'Fixed calibration rule')
        for key,value in rebuilt.items():need(saved[key]==value,'Independent exact orderstat/ties/counts '+key)
    return dict(schema='can014-saved-calibration-independent-check-v1',passed=True,complete=True,producer_output_directory=str(out),producer_release_sha256=release_sha256,producer_native_sha256=native_sha256,source_hashes=pins,artifact_hashes=hashes,independent_order_statistics=rebuilt,ranges=ranges,saved_f32_all_values_verified=62387*3,saved_status_values_verified=62387,raw_source_or_probability_replay=False,limits='Root-native evidence externally observed by caller. Saved geometry/raw-label/source-SHA fields authenticated and reconciled to authority, not independently replayed. No model inference or efficacy verification.',execution_permission=False,goal_complete=False)
