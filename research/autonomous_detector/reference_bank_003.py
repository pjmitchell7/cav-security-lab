"""Owned exact full-fitting P1S0 references from the complete003 bank.

No model forward, calibration/test access or S0 counterfactual reconstruction.
Import is stdlib-only. Failed publication is preserved, never overwritten.
"""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_key]='2'
import argparse
from pathlib import Path
import time
import traceback
from bank_003 import (ROOT,EXPERIMENT,DEFAULT,CACHE,CACHE_SHA,METHOD_SHA,FORMAT_SHA,ROWS,QUERIES,BITS,BATCH,SEEDS,
    Guard,canonical,read,sha,need,verify_release,verify_completed_batch,query_geometry,write_json)
from run_owned_audit import numerical_lease,resources
from qualify_learning_003 import assert_no_serial_queue
from resource_budget_003 import check_budget


def load_bank(out,dataset,guard):
    import numpy as np
    bank=read(out/'BANK.json');frozen=read(out/'FROZEN.json');freeze_sha=sha(out/'FROZEN.json',guard.check)
    need(bank.get('schema')=='can003-bank-v1' and bank.get('complete') is True and bank.get('source_rows')==ROWS and bank.get('total_queries')==QUERIES and bank.get('total_target_bits')==BITS,'Complete exact full fitting bank required')
    need(bank.get('freeze_sha256')==freeze_sha and bank.get('method_sha256')==METHOD_SHA and bank.get('format_sha256')==FORMAT_SHA and bank.get('cache_manifest_sha256')==CACHE_SHA,'Bank input/precision freeze differs')
    need(bank.get('seed_order')==list(SEEDS) and bank.get('logit_paths')==['P0full','P0metadata','P1full','P1metadata'] and bank.get('P1S0_modes')==['full','metadata'],'Bank path order differs')
    entries=bank.get('batches',[]);need(len(entries)==(ROWS+BATCH-1)//BATCH,'Full committed batch list required')
    loaded=[];queries=bits=0
    for number,item in enumerate(entries):
        guard.check();directory=canonical(out/item['directory'])
        need(directory.is_relative_to(out/'batches'/f'batch-{number:04d}') and directory.parent==out/'batches'/f'batch-{number:04d}','Batch directory identity/order differs')
        need(sha(directory/'COMPLETE.json',guard.check)==item['completion_sha256'],'Completed bank receipt changed')
        receipt=verify_completed_batch(directory,freeze_sha,guard);need(receipt['batch']==number,'Batch index differs')
        packed=dataset.batch(np.arange(receipt['lo'],receipt['hi']))
        expected,_,offset=query_geometry(packed,dataset.layout,dataset.qualification,dataset.counts['b_observed'])
        index=np.load(directory/'INDEX.npy',mmap_mode='r',allow_pickle=False)
        need(np.array_equal(index,expected) and int(offset[-1])==receipt['target_bits'],'Full reference bank/cache geometry differs')
        raw={seed:np.load(directory/f'seed{seed}-P1S0.npy',mmap_mode='r',allow_pickle=False) for seed in SEEDS}
        loaded.append(dict(index=index,raw=raw,directory=directory,completion_sha256=item['completion_sha256']))
        queries+=len(index);bits+=receipt['target_bits']
    need(queries==QUERIES and bits==BITS,'Reference full bank query/bit counts differ')
    return bank,frozen,loaded


def field_normalizers(loaded,qualified_fields,guard):
    """One field's available values at a time; exact all-fitting median/MAD."""
    import numpy as np
    from scoring_002 import fit_normalizers
    tables={};absent={};counts={}
    qualified=[int(code) for code in qualified_fields]
    need(len(set(qualified))==len(qualified) and all(code>0 for code in qualified),'Unique positive qualified fields required')
    observed_fields={int(code) for part in loaded for code in np.unique(part['index']['field_code'])}
    need(observed_fields<=set(qualified),'Bank includes undeclared qualified field')
    for seed in SEEDS:
        key=str(seed);tables[key]={};absent[key]={};counts[key]={}
        for mode,mode_index in (('full',0),('metadata',1)):
            table={};missing=[];total=0
            for field in qualified:
                guard.check();parts=[];size=0
                for entry in loaded:
                    index=entry['index'];use=index['available']&(index['field_code']==field)
                    if use.any():
                        value=np.asarray(entry['raw'][seed][mode_index,use],np.float64)
                        need(np.isfinite(value).all(),'Available full-fitting S0 value nonfinite');need(np.all(value>=0),'Available full-fitting S0 score cannot be negative');parts.append(value);size+=len(value)
                if not size:missing.append(field);continue
                # At most one observation of a fixed field per selected source row.
                need(size<=ROWS and size*64<=64*1024**2,'Per-field gather/sort work exceeds64MiB plan')
                values=np.concatenate(parts);normalizer=fit_normalizers(values,np.full(size,field,np.int64),np.ones(size,bool))[field]
                need(normalizer['count']==size,'Reference fitting count differs');table[str(field)]=normalizer;total+=size
            expected=sum(int(entry['index']['available'].sum()) for entry in loaded)
            need(total==expected,'Reference eligibility/contributing-count conservation failed')
            tables[key][mode]=table;absent[key][mode]=missing
            counts[key][mode]=dict(available_queries=total,represented_fields=len(table),absent_fields=len(missing))
    return tables,absent,counts


def run(args):
    out=canonical(args.bank);release_path=canonical(args.review);need(out==DEFAULT,'Fixed complete003 bank-v1 required')
    assert_no_serial_queue()
    with numerical_lease(ROOT,'003-reference',out=out):
        guard=Guard(out);owned=False
        try:
            assert_no_serial_queue();guard.check(force=True);release_sha=sha(release_path,guard.check)
            release,bindings=verify_release(release_path,'003-reference',guard)
            need(not (out/'NORMALIZERS.json').exists() and not (out/'REFERENCE.json').exists(),'Fresh references only; preserve incomplete prior publication')
            inputs=release['input_hashes']
            for name in ('BANK.json','FROZEN.json'):need(inputs.get(str(out/name))==sha(out/name,guard.check),'Reference release must bind exact complete bank/freeze')
            import numpy as np
            from features_002 import PackedDataset
            dataset=PackedDataset(CACHE,verify=True);bank,frozen,loaded=load_bank(out,dataset,guard)
            need(all(release['source_hashes'].get(name)==h for name,h in frozen['source_hashes'].items()),'Reference/bank execution sources differ')
            need(all(inputs.get(name)==h for name,h in frozen['input_hashes'].items()),'Reference release omits original bank model/profile inputs')
            owned=True;bank_sha=sha(out/'BANK.json',guard.check);freeze_sha=sha(out/'FROZEN.json',guard.check)
            guard.check(32*1024**2,force=True)
            tables,absent,counts=field_normalizers(loaded,dataset.qualified_field_codes,guard)
            normalizers=dict(schema='can003-P1S0-normalizers-v1',population='ALL174602 selected fitting source rows; every available qualified task-active query',
                seed_order=list(SEEDS),modes=['full','metadata'],tables=tables)
            # Recheck every bank/cache/release before publishing reference evidence.
            need(sha(release_path,guard.check)==release_sha,'Initial reference release changed')
            verify_release(release_path,'003-reference',guard);PackedDataset(CACHE,verify=True)
            need(sha(out/'BANK.json',guard.check)==bank_sha and sha(out/'FROZEN.json',guard.check)==freeze_sha,'Initial complete bank/freeze changed')
            for part in loaded:verify_completed_batch(part['directory'],freeze_sha,guard)
            guard.check(force=True);write_json(out/'NORMALIZERS.json',normalizers,guard)
            result=dict(schema='can003-bank-reference-v1',complete=True,bank_sha256=bank_sha,freeze_sha256=freeze_sha,
                normalizers_sha256=sha(out/'NORMALIZERS.json',guard.check),method_sha256=METHOD_SHA,format_sha256=FORMAT_SHA,cache_manifest_sha256=CACHE_SHA,
                absent_fields=absent,counts=counts,source_hashes=release['source_hashes'],release_sha256=release_sha,
                wall_seconds=time.monotonic()-guard.started,scope='Full-fitting P1S0 references only; no calibration/witness/ROAD accuracy acceptance',goal_complete=False)
            write_json(out/'REFERENCE.json',result,guard);return result
        except BaseException:
            if owned:
                import json
                payload=json.dumps(dict(complete=False,error=traceback.format_exc(),pid=os.getpid())).encode();resources(out);check_budget(EXPERIMENT,planned_extra_bytes=len(payload))
                with (out/f'REFERENCE-FAILURE-{time.time_ns()}.json').open('xb') as stream:stream.write(payload);stream.flush();os.fsync(stream.fileno())
            raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--bank',default=str(DEFAULT));parser.add_argument('--review',required=True)
    print(run(parser.parse_args())['complete'])
