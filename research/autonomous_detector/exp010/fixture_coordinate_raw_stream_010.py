"""Invented chunk invariance, history, gap, unknown-ID and label-isolation checks."""
import struct
import tempfile
from pathlib import Path
from coordinate_raw_stream_010 import RAW_DTYPE,iter_capture_snapshots
from fixture_coordinate_cache_rows_010 import _npy


def run():
    frames=[(0.,256,2,(1,2)),(.1,257,2,(3,4)),(.1,256,2,(5,6)),
            (1.2,256,1,(7,)),(1.3,999,1,(8,)),(1.4,257,2,(9,10))]
    def bytes_for(poison):
        return b''.join(struct.pack('<dIB',t,q,dlc)+bytes(p)+(b'\x00'*(8-len(p)))+bytes((poison,))*9
                        for t,q,dlc,p in frames)
    def signature(snapshots):
        return tuple((s.current.source_row,s.current.timestamp,s.current.query,s.current.dlc,
                      s.current.payload,s.known,
                      tuple((q,v.source_row,v.timestamp,v.payload) for q,v in sorted(s.latest.items()))) for s in snapshots)
    with tempfile.TemporaryDirectory(prefix='can010-invented-raw-') as directory:
        path=Path(directory).resolve()/'raw.npy';reference=None
        for poison in (0,255):
            _npy(path,RAW_DTYPE,(len(frames),),bytes_for(poison))
            for batch in (1,2,3,512):
                result=list(iter_capture_snapshots(path,capture='invented-fit',vocabulary=(256,257),raw_rows=len(frames),batch_rows=batch))
                value=signature(result)
                if reference is None:reference=value
                assert value==reference
                assert set(result[2].latest)=={257} and result[2].latest[257].source_row==1
                assert result[3].latest=={} and result[4].known is False
                assert 999 not in result[5].latest and result[5].latest[256].source_row==3
        original=path.read_bytes();path.write_bytes(original[:-1])
        try:list(iter_capture_snapshots(path,capture='invented-fit',vocabulary=(256,257),raw_rows=6))
        except ValueError:pass
        else:raise AssertionError('Truncated raw input accepted')
    return dict(passed=True,invented_only=True,rows=6,batch_plans=4,label_poison_variants=2,
                scope='Invented raw files only; no real capture throughput or full CAN provenance certification')
