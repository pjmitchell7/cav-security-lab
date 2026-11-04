"""Read-only lazy selected-query cache adapter. Owner authenticates file hashes.

Only the accepted 008 record layout is supported. No labels, previous history
slot, model, fitting, role inference or NumPy import. File size/mtime are checked
before and after iteration; these do not replace owner's phase-boundary hashes.
"""
import ast
import mmap
import struct
from pathlib import Path
from wire_coordinate_context_010 import snapshot_from_cache

CACHE_DTYPE = [('source_row','<i8'),('query_code','<u2'),('payload','|u1',(8,)),
               ('dlc','|u1'),('capture_code','|u1'),('external_payload','|u1',(105,2,8)),
               ('external_dlc','|u1',(105,2)),('external_ref','<i4',(105,2))]


def need(ok, message):
    if not ok: raise ValueError(message)


def array_header(stream, descriptor, shape, itemsize):
    need(stream.read(6)==b'\x93NUMPY', 'NPY magic')
    version=stream.read(2)
    need(version in (b'\x01\x00',b'\x02\x00',b'\x03\x00'), 'Explicit supported NPY version')
    size=2 if version==b'\x01\x00' else 4
    encoded=stream.read(size);need(len(encoded)==size, 'Complete header length')
    count=int.from_bytes(encoded,'little');need(0<count<=65536, 'Bounded literal NPY header')
    text=stream.read(count);need(len(text)==count, 'Complete NPY header')
    header=ast.literal_eval(text.decode('utf-8' if version==b'\x03\x00' else 'latin1'))
    need(type(header) is dict and set(header)=={'descr','fortran_order','shape'}
         and header['descr']==descriptor and header['fortran_order'] is False
         and header['shape']==shape, 'Exact dtype, C order and declared shape')
    offset=stream.tell();position=stream.seek(0,2)
    need(position==offset+itemsize*shape[0], 'Exact file extent; no trailing or truncated records')
    stream.seek(offset)
    return offset


class _Times:
    def __init__(self, mapping, offset, count):
        self.mapping=mapping;self.offset=offset;self.count=count
    def __len__(self): return self.count
    def __getitem__(self,index):
        need(type(index) is int and 0<=index<self.count, 'Original timestamp row extent')
        return struct.unpack_from('<d',self.mapping,self.offset+8*index)[0]


def decode_record(record):
    need(type(record) is bytes and len(record)==2750, 'One complete accepted cache record')
    return dict(source_row=struct.unpack_from('<q',record,0)[0],
                query_code=struct.unpack_from('<H',record,8)[0],payload=tuple(record[10:18]),
                dlc=record[18],capture_code=record[19],
                external_payload=tuple((tuple(record[20+16*i:28+16*i]),(0,)*8) for i in range(105)),
                external_dlc=tuple((record[1700+2*i],0) for i in range(105)),
                external_ref=tuple((struct.unpack_from('<i',record,1910+8*i)[0],-1) for i in range(105)))


def iter_query_snapshots(cache_path,times_path,*,capture,capture_code,vocabulary,
                         selected_rows,raw_rows,query_code,check=lambda:None):
    """One capture/query generator, with exact row count and source-order checks.

    Open both inputs read-only. Map only timestamp bytes; skip unmatched cache
    payloads after reading source ordinal/query/capture metadata. Full hash and
    source/selection/capture-role proofs remain the calling owner's obligation.
    Exhaust this iterator so its post-read checks execute; closing early is not
    successful complete-input qualification.
    """
    need(type(selected_rows) is int and selected_rows>0 and type(raw_rows) is int
         and raw_rows>=selected_rows, 'Positive exact immutable row counts')
    need(type(query_code) is int and 0<=query_code<106 and type(capture_code) is int
         and 0<=capture_code<7, 'Explicit query/capture vocabulary ordinals')
    paths=tuple(Path(p) for p in (cache_path,times_path))
    for p in paths:
        need(p.is_absolute() and p.resolve()==p and not p.is_symlink(), 'Absolute resolved input path')
        for parent in (p,*p.parents):
            need(not getattr(parent.lstat(),'st_file_attributes',0)&0x400, 'No reparse input components')
    before=tuple((p.stat().st_size,p.stat().st_mtime_ns) for p in paths)
    yielded=0;last=-1
    with paths[0].open('rb') as cache,paths[1].open('rb') as stamps:
        array_header(cache,CACHE_DTYPE,(selected_rows,),2750)
        offset=array_header(stamps,'<f8',(raw_rows,),8)
        with mmap.mmap(stamps.fileno(),0,access=mmap.ACCESS_READ) as mapping:
            times=_Times(mapping,offset,raw_rows)
            for index in range(selected_rows):
                if index%128==0:check()
                prefix=cache.read(20);need(len(prefix)==20, 'Complete selected metadata')
                row,code=struct.unpack_from('<qH',prefix)
                need(last<row<raw_rows and 0<=code<106 and prefix[19]==capture_code,
                     'Every selected row ordered, known and from this original capture')
                last=row
                if code!=query_code:
                    cache.seek(2730,1);continue
                tail=cache.read(2730);need(len(tail)==2730, 'Complete selected payload')
                snapshot=snapshot_from_cache(decode_record(prefix+tail),vocabulary,times,capture,capture_code)
                yielded+=1;need(yielded<=256, 'Immutable <=256 selected rows per query/capture')
                yield snapshot
    check()
    need(tuple((p.stat().st_size,p.stat().st_mtime_ns) for p in paths)==before,
         'Input metadata unchanged across complete read; owner also checks hashes')
