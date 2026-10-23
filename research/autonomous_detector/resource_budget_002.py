"""Read-only cumulative storage reservations for the entire002 experiment.

The separate1GiB cache allocation covers only recognized packed-array filenames
under preparation/captures/. Every other file, including preparation metadata,
pilot/model/reference/evaluation siblings and preserved failed attempts, consumes
the cumulative2GiB additional-output allocation. No file is deleted or exempted
because its attempt failed. Logical byte sizes are conservative for sparse files;
hard-linked files are counted once per directory entry, without inode discounts.

This helper neither reads array contents nor enforces RAM/free-disk availability.
The caller must invoke the existing resources() helper before allocation/growth.
Use planned reservations BEFORE writes, then recheck measured cumulative growth.
"""
import os
from pathlib import Path
import stat

GIB=1024**3
CACHE_LIMIT_BYTES=GIB
ADDITIONAL_LIMIT_BYTES=2*GIB
EXPECTED_EXPERIMENT_ROOT=Path(__file__).resolve().parents[2]/'outputs/detector-engineering/autonomous/experiments/002-change-and-conditional-evidence'
PACKED_ARRAY_NAMES=frozenset(name+'.npy' for name in (
    'source_row','timestamp','can_id','id_code','payload','dlc',
    'lag_payload','lag_dlc','lag_timestamp','lag_ref',
    'history_payload','history_dlc','history_timestamp','history_ref'))


class BudgetExceeded(RuntimeError):
    def __init__(self,message,receipt):
        super().__init__(message);self.receipt=receipt


def _reservation(value,name):
    if type(value) is not int or value<0:raise ValueError(name+' must be a nonnegative exact integer byte count')
    return value


def _canonical(path):
    return os.path.normcase(os.path.normpath(str(path)))


def _reject_link(path,status):
    if stat.S_ISLNK(status.st_mode) or getattr(status,'st_file_attributes',0)&getattr(stat,'FILE_ATTRIBUTE_REPARSE_POINT',0x400):
        raise ValueError('Symbolic links/junctions/reparse points are not allowed in002 accounting: '+str(path))


def check_budget(experiment_root,planned_extra_bytes=0,planned_cache_extra_bytes=0):
    """Check cumulative actual+reserved bytes without touching file contents.

    The root must be an absolute canonical path. Missing roots are permitted for
    preallocation planning, but existing ancestors must not redirect the path.
    All descendant links, including internal links, are rejected to make escape,
    cycles and duplicate traversal impossible. Reservations are additional future
    bytes, not replacements for existing files; never overwrite to hide growth.
    """
    extra=_reservation(planned_extra_bytes,'planned_extra_bytes')
    cache_extra=_reservation(planned_cache_extra_bytes,'planned_cache_extra_bytes')
    supplied=Path(experiment_root)
    if not supplied.is_absolute():raise ValueError('Experiment root must be absolute')
    if '..' in supplied.parts:raise ValueError('Experiment root must not contain parent traversal')
    root=supplied.resolve(strict=False)
    if _canonical(root)!=_canonical(supplied):raise ValueError('Experiment root must be canonical without symlink/junction/relative redirection')
    if _canonical(root)!=_canonical(EXPECTED_EXPERIMENT_ROOT):raise ValueError('Requires the fixed002 experiment root; refusing an unrelated accounting scan')
    cache=additional=files=directories=0;cache_files=additional_files=0
    by_top_level={};root_identity=None
    if root.exists():
        root_stat=root.lstat();_reject_link(root,root_stat)
        if not stat.S_ISDIR(root_stat.st_mode):raise ValueError('Experiment root must be a directory')
        root_identity=(root_stat.st_dev,root_stat.st_ino)
        pending=[root]
        while pending:
            directory=pending.pop();directories+=1
            if directory.resolve(strict=True)!=directory:raise ValueError('Accounting path escaped its canonical location: '+str(directory))
            with os.scandir(directory) as entries:
                for entry in entries:
                    path=Path(entry.path);status=entry.stat(follow_symlinks=False);_reject_link(path,status)
                    if path.resolve(strict=True)!=path:raise ValueError('Accounting descendant is redirected: '+str(path))
                    try:relative=path.relative_to(root)
                    except ValueError:raise ValueError('Accounting descendant escaped experiment root')
                    if stat.S_ISDIR(status.st_mode):pending.append(path);continue
                    if not stat.S_ISREG(status.st_mode):raise ValueError('Unsupported nonregular output file: '+str(path))
                    size=int(status.st_size)
                    if size<0:raise ValueError('Negative file size')
                    parts=relative.parts;packed=len(parts)>=4 and parts[:2]==('preparation','captures') and path.name in PACKED_ARRAY_NAMES
                    category='packed_cache_bytes' if packed else 'additional_output_bytes'
                    top=parts[0] if len(parts)>1 else '(experiment-root-files)'
                    group=by_top_level.setdefault(top,dict(packed_cache_bytes=0,additional_output_bytes=0,files=0))
                    group[category]+=size;group['files']+=1;files+=1
                    if packed:cache+=size;cache_files+=1
                    else:additional+=size;additional_files+=1
        final=root.lstat();_reject_link(root,final)
        if (final.st_dev,final.st_ino)!=root_identity:raise ValueError('Experiment root identity changed during accounting')
    receipt=dict(schema='can-cumulative-resource-budget-002-v1',passed=False,experiment_root=str(root),
        packed_cache_bytes=cache,additional_output_bytes=additional,total_file_bytes=cache+additional,
        packed_cache_files=cache_files,additional_output_files=additional_files,files=files,directories=directories,
        planned_cache_extra_bytes=cache_extra,planned_extra_bytes=extra,
        projected_packed_cache_bytes=cache+cache_extra,projected_additional_output_bytes=additional+extra,
        packed_cache_limit_bytes=CACHE_LIMIT_BYTES,additional_output_limit_bytes=ADDITIONAL_LIMIT_BYTES,
        cache_remaining_bytes=CACHE_LIMIT_BYTES-cache-cache_extra,
        additional_remaining_bytes=ADDITIONAL_LIMIT_BYTES-additional-extra,by_top_level=by_top_level,
        policy='Only recognized preparation/captures/** packed NPY filenames use separate1GiB cache; ALL remaining files including preparation metadata and preserved failed attempts share cumulative2GiB additional allocation; no deletion/inode discount/link traversal',
        availability_requirement='Caller separately enforces freeRAM>=1.5GiB and freeDisk>=8GiB using resources() before allocation/growth')
    if cache+cache_extra>CACHE_LIMIT_BYTES:raise BudgetExceeded('Cumulative packed cache plus reservation exceeds1GiB',receipt)
    if additional+extra>ADDITIONAL_LIMIT_BYTES:raise BudgetExceeded('Cumulative additional outputs plus reservation exceeds2GiB',receipt)
    receipt['passed']=True;return receipt
