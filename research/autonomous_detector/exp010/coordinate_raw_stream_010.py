"""Bounded, source-ordered raw-to-codec iterator. No label/delta decoding or fit.

Owner authenticates raw bytes, capture role and complete opportunity inventory.
This iterator must be exhausted before claiming complete capture processing.
"""
import struct
from pathlib import Path
from coordinate_cache_rows_010 import array_header,need
from wire_coordinate_context_010 import CaptureContext,WireFrame

RAW_DTYPE=[('timestamp','<f8'),('can_id','<u4'),('dlc','|u1'),('payload','|u1',(8,)),
           ('label','|u1'),('dt_bus','<f4'),('dt_id','<f4')]


def iter_capture_snapshots(path,*,capture,vocabulary,raw_rows,batch_rows=512,check=lambda:None):
    need(type(raw_rows) is int and raw_rows>0 and type(batch_rows) is int
         and 1<=batch_rows<=512,'Declared complete capture and bounded batch')
    path=Path(path)
    need(path.is_absolute() and path.resolve()==path and not path.is_symlink(),'Resolved raw input')
    for component in (path,*path.parents):
        need(not getattr(component.lstat(),'st_file_attributes',0)&0x400,'No reparse input components')
    before=(path.stat().st_size,path.stat().st_mtime_ns)
    builder=CaptureContext(vocabulary,capture);row=0
    with path.open('rb') as stream:
        array_header(stream,RAW_DTYPE,(raw_rows,),30)
        while row<raw_rows:
            check();count=min(batch_rows,raw_rows-row);data=stream.read(count*30)
            need(len(data)==count*30,'Complete bounded source batch')
            for index in range(count):
                if index%128==0:check()
                at=index*30
                # Offsets21..29 (labels and precomputed deltas) never decoded.
                timestamp,query=struct.unpack_from('<dI',data,at)
                frame=WireFrame(capture,row,timestamp,query,data[at+12],tuple(data[at+13:at+21]))
                row+=1
                yield builder.observe(frame)
    check()
    need(row==raw_rows and (path.stat().st_size,path.stat().st_mtime_ns)==before,
         'Complete unchanged raw extent; owner separately verifies hashes')
