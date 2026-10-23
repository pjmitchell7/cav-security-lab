"""Copy one compressed container, then inspect only its ZIP directory metadata."""
import ctypes
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import struct
import time
import traceback
import zipfile

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / 'outputs/detector-engineering/autonomous/resource_qualification/cards_recovery'
ARCHIVE = HERE / 'CAN.publisher-verified.zip'
DEST = HERE / 'containers'
TEMP = DEST / 'advanced.copy.partial'
FINAL = DEST / 'advanced.zip'
SIZE = 380885293
CHUNK = 4 * 1024**2
GIB = 1024**3


def stat(path):
    s = path.stat()
    return {'path': str(path), 'size': s.st_size, 'mtime_ns': s.st_mtime_ns}


def resource():
    class Memory(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong) for name in ('totalPhys', 'availPhys', 'totalPageFile',
            'availPageFile', 'totalVirtual', 'availVirtual', 'availExtendedVirtual')]
    memory = Memory(); memory.length = ctypes.sizeof(memory)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
        raise RuntimeError('Cannot establish available RAM')
    result = {'ram_available': memory.availPhys, 'disk_available': shutil.disk_usage(HERE).free}
    if result['ram_available'] < 1.5 * GIB or result['disk_available'] < 8 * GIB:
        raise RuntimeError('RAM/disk floor reached')
    return result


def write(path, value, exclusive=False):
    with path.open('x' if exclusive else 'w', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2)


def safe(name):
    path = PurePosixPath(name)
    return not path.is_absolute() and '..' not in path.parts and ':' not in name and '\\' not in name


def main():
    DEST.mkdir(exist_ok=True)
    receipt_path = HERE / 'ADVANCED_CONTAINER_RECEIPT.json'
    if any(p.exists() for p in (TEMP, FINAL, receipt_path)):
        raise FileExistsError('Preserve previous advanced-container artifacts; no overwrite or resume')
    started = time.monotonic()
    verification_path = HERE / 'INDEPENDENT_ARCHIVE_CHECK.json'
    verification_bytes = verification_path.read_bytes()
    verification = json.loads(verification_bytes)
    record = {'pid': os.getpid(), 'status': 'starting', 'started_unix': time.time(),
              'code': str(Path(__file__).resolve()), 'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'verification_receipt_sha256': hashlib.sha256(verification_bytes).hexdigest(),
              'source_before': stat(ARCHIVE), 'member': 'CAN/advanced.zip',
              'limits': {'new_disk_bytes': 1000000000, 'wall_seconds': 600,
                         'chunk_bytes': CHUNK, 'inner_metadata_bytes': 32 * 1024**2, 'inner_member_count': 50000}}
    def guard():
        if time.monotonic()-started > 600:
            raise TimeoutError('Ten-minute advanced-container qualification limit exceeded')
        return resource()
    try:
        if not verification.get('passed') or verification['size_bytes'] != record['source_before']['size']:
            raise ValueError('Independent archive verification does not match source size')
        r = guard(); record['initial_resources'] = r
        if r['disk_available'] < SIZE+8*GIB:
            raise RuntimeError('Insufficient headroom for isolated container')
        digest = hashlib.sha256(); written = 0; next_check = 64*1024**2
        with zipfile.ZipFile(ARCHIVE) as outer:
            info = outer.getinfo('CAN/advanced.zip')
            if info.file_size != SIZE or info.flag_bits & 1 or not safe(info.filename):
                raise ValueError('Outer advanced member size/encryption/path differs')
            record['outer_binding'] = {'compression': info.compress_type, 'compressed_bytes': info.compress_size,
                                       'uncompressed_bytes': info.file_size, 'crc32': f'{info.CRC:08x}'}
            record['status'] = 'copying_container'
            write(HERE/'ADVANCED_CONTAINER_PROGRESS.json', record)
            # Reading ZipExtFile through EOF checks its central-directory CRC.
            with outer.open(info, 'r') as source, TEMP.open('xb') as target:
                while True:
                    guard()
                    block = source.read(CHUNK)
                    if not block:
                        break
                    if written+len(block) > SIZE or written+len(block) > 1000000000:
                        raise ValueError('Container size or disk budget exceeded')
                    target.write(block); digest.update(block); written += len(block)
                    if written >= next_check:
                        record.update(bytes_written=written, wall_seconds=time.monotonic()-started, latest_resources=guard())
                        write(HERE/'ADVANCED_CONTAINER_PROGRESS.json', record)
                        next_check += 64*1024**2
                target.flush(); sync_start=time.monotonic(); os.fsync(target.fileno())
                record['fsync_seconds'] = time.monotonic()-sync_start
        if written != SIZE or TEMP.stat().st_size != SIZE:
            raise ValueError('Container exact-size check failed')
        guard()
        if stat(ARCHIVE) != record['source_before']:
            raise ValueError('Source archive metadata changed')
        os.rename(TEMP, FINAL)
        record.update(container_path=str(FINAL), container_sha256=digest.hexdigest(),
                      bytes_written=written, outer_member_crc_verified_by_eof=True)
        # Bound directory size/count before ZipFile allocates its entry objects.
        with FINAL.open('rb') as stream:
            stream.seek(max(0, SIZE-65557)); tail = stream.read(65557)
        position = tail.rfind(b'PK\x05\x06')
        if position < 0 or len(tail)-position < 22:
            raise ValueError('Inner EOCD unavailable')
        eocd = struct.unpack('<4s4H2IH', tail[position:position+22])
        _, disk, cd_disk, on_disk, count, cd_bytes, cd_offset, comment = eocd
        if disk or cd_disk or on_disk != count or count == 65535 or cd_bytes == 0xffffffff:
            raise ValueError('Multidisk/ZIP64 inner directory requires separately bounded parser')
        if count > 50000 or cd_bytes > 32*1024**2 or cd_offset+cd_bytes > SIZE:
            raise ValueError('Inner central-directory metadata/count exceeds declared bounds')
        if position+22+comment != len(tail):
            raise ValueError('Inner EOCD comment/trailing-byte ambiguity')
        records = []
        with zipfile.ZipFile(FINAL) as inner:
            infos = inner.infolist()
            if len(infos) != count:
                raise ValueError('Inner EOCD/directory member count differs')
            for item in infos:
                if not safe(item.filename):
                    raise ValueError('Unsafe inner filename; no member access performed')
                parts = PurePosixPath(item.filename).parts
                records.append({'path': item.filename, 'directory': item.is_dir(),
                    'path_parts': list(parts), 'extension': PurePosixPath(item.filename).suffix.lower(),
                    'compressed_bytes': item.compress_size, 'uncompressed_bytes': item.file_size,
                    'crc32': f'{item.CRC:08x}', 'compression': item.compress_type,
                    'flags': item.flag_bits, 'header_offset': item.header_offset})
        from collections import Counter
        files = [r for r in records if not r['directory']]
        scenario_tokens = Counter()
        for row in files:
            lower = row['path'].lower()
            for token in ('slow', 'fast', 'reverse', 'standstill', 'driving', 'train', 'test', 'asc', 'log'):
                if token in lower:
                    scenario_tokens[token] += 1
        summary = {'members': len(records), 'files': len(files), 'central_directory_bytes': cd_bytes,
                   'extension_counts': dict(Counter(r['extension'] for r in files)),
                   'parent_directory_counts': dict(Counter(str(PurePosixPath(r['path']).parent) for r in files)),
                   'scenario_name_token_counts': dict(scenario_tokens),
                   'bus_assignment': 'Filename tokens are recorded only; exact bus/channel identity requires source guide/schema and no frame payload was opened.',
                   'lineage': 'Train/test directories, sequential numbers and alternate extensions do not prove independent acquisitions; synchronized or converted formats must remain grouped.'}
        write(HERE/'ADVANCED_INNER_DIRECTORY.json', {'container': str(FINAL), 'container_sha256': digest.hexdigest(),
              'members': records, 'summary': summary, 'scope': 'Central-directory metadata only; no recording-member decompression/read or interpretation.'}, True)
        record.update(status='container_crc_verified_inner_directory_inspected', summary=summary,
                      final_resources=guard(), independence_qualified=False,
                      limitation='Archive/container integrity and filename metadata do not establish clean operating conditions, bus/session lineage, decoder semantics or untouched confirmation.')
    except BaseException:
        record.update(status='failed_preserved_for_review', traceback=traceback.format_exc())
        raise
    finally:
        record.update(source_after=stat(ARCHIVE), wall_seconds=time.monotonic()-started)
        record['source_archive_metadata_unchanged'] = record['source_before'] == record['source_after']
        write(receipt_path, record, True)
        print(json.dumps({'status': record['status'], 'receipt': str(receipt_path), 'wall_seconds': record['wall_seconds']}), flush=True)


if __name__ == '__main__':
    main()
