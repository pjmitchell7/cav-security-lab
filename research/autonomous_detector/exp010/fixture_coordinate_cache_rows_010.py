"""Invented files exercise exact cache decoding, precision, causality and extents."""
import struct
import tempfile
from pathlib import Path
from coordinate_cache_rows_010 import CACHE_DTYPE,iter_query_snapshots


def _npy(path,descriptor,shape,payload):
    header=repr(dict(descr=descriptor,fortran_order=False,shape=shape)).encode('latin1')
    header+=b' '*((-(10+len(header)+1))%64)+b'\n'
    path.write_bytes(b'\x93NUMPY\x01\x00'+len(header).to_bytes(2,'little')+header+payload)


def run():
    vocabulary=tuple(range(256,362))
    with tempfile.TemporaryDirectory(prefix='can010-invented-cache-') as directory:
        root=Path(directory).resolve();cache=root/'cache.npy';times=root/'times.npy'
        record=bytearray(2750)
        struct.pack_into('<qH',record,0,1,0);record[10:18]=bytes((5,6,0,0,0,0,0,0))
        record[18]=2;record[19]=0
        for i in range(105):struct.pack_into('<ii',record,1910+8*i,-1,-1)
        # Latest ID257 is row0; second history slot is deliberately poisoned and
        # must never become a predictor. Timestamp ties are valid source-past.
        record[20:28]=bytes((3,4,0,0,0,0,0,0));record[28:36]=b'\xff'*8
        record[1700]=2;record[1701]=255
        struct.pack_into('<ii',record,1910,0,999999)
        stamp=.12500000000000003
        def write(rec=record,descriptor=CACHE_DTYPE):
            _npy(cache,descriptor,(1,),bytes(rec));_npy(times,'<f8',(3,),struct.pack('<ddd',stamp,stamp,stamp+1.))
        def read(code=0):
            return list(iter_query_snapshots(cache,times,capture='fit-a',capture_code=0,
                       vocabulary=vocabulary,selected_rows=1,raw_rows=3,query_code=code))
        write();before=(cache.read_bytes(),times.read_bytes());got=read()
        assert len(got)==1 and got[0].current.payload[:2]==(5,6)
        assert struct.pack('<d',got[0].current.timestamp)==struct.pack('<d',stamp)
        assert set(got[0].latest)=={257} and got[0].latest[257].payload[:2]==(3,4)
        assert got[0].latest[257].source_row==0 and 256 not in got[0].latest
        assert read(1)==[] and before==(cache.read_bytes(),times.read_bytes())
        def rejects(fn):
            try:fn()
            except ValueError:return
            raise AssertionError('Expected invalid cache rejection')
        cache.write_bytes(cache.read_bytes()[:-1]);rejects(read)
        write();cache.write_bytes(cache.read_bytes()+b'X');rejects(read)
        write(descriptor='|u1');rejects(read)
        bad=bytearray(record);bad[19]=1;write(bad);rejects(read)
        bad=bytearray(record);struct.pack_into('<i',bad,1910,1);write(bad);rejects(read)
        write();_npy(times,'<f8',(3,),struct.pack('<ddd',stamp+1.,stamp,stamp+2.));rejects(read)
    return dict(passed=True,invented_only=True,selected_rows=1,external_latest_slots=105,
                rejection_cases=6,scope='Invented files only; no real cache hash/provenance or model training certification')
