"""Pure cumulative accounting checks; no clock, process, I/O or authority."""
import math
from coordinate_parent_rank_011 import need

def validate_continuation(begin,end,*,invocation,base_cpu,base_wall,native_pid,native_release):
    need(type(invocation) is int and 1<=invocation<32 and begin['invocation']==invocation-1 and begin['release_sha256']==native_release and begin['identity']['pid']==native_pid,'Same actual previous owned invocation/release/PID')
    values=tuple(begin[k] for k in ('base_cpu','base_wall','slice_cpu','slice_wall'))+(base_cpu,base_wall)
    need(all(type(v) in (int,float) and math.isfinite(v) and v>=0 for v in values) and begin['slice_cpu']>0 and begin['slice_wall']>0,'Finite nonnegative admitted accounting')
    if end is None:
        charged=(begin['base_cpu']+begin['slice_cpu'],begin['base_wall']+begin['slice_wall']);method='FULL_ADMITTED_SLICE_MISSING_END'
    else:
        need(end['invocation']==invocation-1 and end['release_sha256']==native_release and end['completed'] is False,'Incomplete same invocation terminal accounting only')
        charged=(end['cumulative_cpu_seconds'],end['cumulative_wall_seconds']);method='PRESERVED_TERMINAL_ACTUALS'
        need(all(type(v) in (int,float) and math.isfinite(v) and v>=0 for v in charged) and charged[0]>=begin['base_cpu'] and charged[1]>=begin['base_wall'],'Actuals include all prior base work')
    need(base_cpu>=charged[0] and base_wall>=charged[1] and base_cpu<28800 and base_wall<43200,'No reset/refund; finite remaining global budget')
    return dict(method=method,minimum_charged_cpu=charged[0],minimum_charged_wall=charged[1])
