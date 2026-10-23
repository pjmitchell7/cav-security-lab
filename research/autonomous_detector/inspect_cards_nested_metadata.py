"""Bounded ZIP-directory inspection; never decompress an outer container."""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '2'
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import struct
import time
import zipfile

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / 'outputs/detector-engineering/autonomous/resource_qualification/cards_recovery'
ARCHIVE = HERE / 'CAN.publisher-verified.zip'
CAP = 32 * 1024**2
STARTED = time.monotonic()


class Budget:
    def __init__(self):
        self.bytes = 0

    def check(self, size):
        if size < 0 or self.bytes + size > CAP:
            raise RuntimeError('Metadata read cap exceeded; no unbounded body read permitted')
        if time.monotonic() - STARTED > 300:
            raise TimeoutError('Five-minute metadata inspection guard exceeded')


class Slice(io.RawIOBase):
    """Read-only bounded seekable view sharing one cumulative physical-read cap."""
    def __init__(self, raw, start, length, budget):
        self.raw, self.start, self.length, self.budget, self.position = raw, start, length, budget, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        position = offset if whence == 0 else self.position + offset if whence == 1 else self.length + offset
        if whence not in (0, 1, 2) or not 0 <= position <= self.length:
            raise ValueError('Seek outside verified member slice')
        self.position = position
        return position

    def read(self, size=-1):
        size = self.length-self.position if size == -1 else min(size, self.length-self.position)
        self.budget.check(size)
        self.raw.seek(self.start+self.position)
        data = self.raw.read(size)
        self.budget.bytes += len(data)
        self.position += len(data)
        return data


def safe(name):
    path = PurePosixPath(name)
    return not path.is_absolute() and '..' not in path.parts and ':' not in name and '\\' not in name


def member(info):
    return {'path': info.filename, 'compressed_bytes': info.compress_size,
            'uncompressed_bytes': info.file_size, 'crc32': f'{info.CRC:08x}',
            'compress_type': info.compress_type, 'flags': info.flag_bits,
            'header_offset': info.header_offset, 'safe_relative_path': safe(info.filename)}


def main():
    out = HERE / 'NESTED_METADATA_QUALIFICATION.json'
    if out.exists():
        raise FileExistsError('Preserve existing inspection receipt')
    verification_path = HERE / 'INDEPENDENT_ARCHIVE_CHECK.json'
    verification_bytes = verification_path.read_bytes()
    verification = json.loads(verification_bytes)
    before = ARCHIVE.stat()
    receipt = {'schema': 'cards-nested-metadata-qualification-v1', 'status': 'starting',
               'archive': str(ARCHIVE), 'archive_bytes': before.st_size,
               'source_verification': str(verification_path),
               'source_verification_sha256': hashlib.sha256(verification_bytes).hexdigest(),
               'code': str(Path(__file__).resolve()),
               'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'max_read_bytes': CAP, 'max_wall_seconds': 300, 'host_memory_bound': '32 MiB read cap plus bounded central-directory metadata; below100MiB',
               'outer_selected_members': [], 'inner_members': {}, 'pid': os.getpid()}
    budget = Budget()
    try:
        if not verification.get('passed') or verification.get('size_bytes') != before.st_size:
            raise ValueError('Independent complete-archive verification unavailable or size changed')
        targets = ('CAN/benign.zip', 'CAN/advanced.zip', 'CAN/dos.zip',
                   'CAN/fuzzing.zip', 'CAN/replay.zip', 'CAN/spoofing.zip')
        with ARCHIVE.open('rb') as raw:
            outer_view = Slice(raw, 0, before.st_size, budget)
            with zipfile.ZipFile(outer_view) as outer:
                infos = {info.filename: info for info in outer.infolist()}
                for name in targets:
                    info = infos[name]
                    record = member(info)
                    receipt['outer_selected_members'].append(record)
                    if info.compress_type != zipfile.ZIP_STORED:
                        record['decision'] = 'No nested seek is valid: outer member is compressed; no decompression attempted'
                        continue
                    if info.flag_bits & 1 or not safe(info.filename):
                        raise ValueError('Encrypted or unsafe outer member refused')
                    if info.compress_size != info.file_size or info.header_offset < 0:
                        raise ValueError('Stored member size/offset inconsistent')
                    outer_view.seek(info.header_offset)
                    header = outer_view.read(30)
                    signature, version, flags, method, mtime, mdate, crc, compressed, size, nlen, xlen = struct.unpack('<4s5H3I2H', header)
                    if signature != b'PK\x03\x04' or flags != info.flag_bits or method != info.compress_type:
                        raise ValueError('Local/central ZIP method or flag mismatch')
                    name_bytes = outer_view.read(nlen)
                    local_name = name_bytes.decode('utf-8' if flags & 0x800 else 'cp437')
                    if local_name != info.filename:
                        raise ValueError('Local/central member name mismatch')
                    if not flags & 8 and (crc != info.CRC or compressed != info.compress_size or size != info.file_size):
                        raise ValueError('Local/central stored-member size/CRC mismatch')
                    payload_start = info.header_offset + 30 + nlen + xlen
                    payload_end = payload_start + info.compress_size
                    if not 0 <= payload_start <= payload_end <= outer.start_dir <= before.st_size:
                        raise ValueError('Nested member exceeds verified payload bounds')
                    record.update(payload_start=payload_start, payload_end=payload_end)
                    nested_view = Slice(raw, payload_start, info.compress_size, budget)
                    with zipfile.ZipFile(nested_view) as nested:
                        receipt['inner_members'][name] = [member(i) for i in nested.infolist()]
                    record['decision'] = 'Stored nested central directory inspected without decompression or frame reads'
        blocked = [i for i in receipt['outer_selected_members'] if i['compress_type'] != zipfile.ZIP_STORED]
        receipt['status'] = 'blocked_compressed_outer_containers' if blocked else 'nested_directories_inspected'
        receipt['summary'] = {'selected_outer_containers': len(receipt['outer_selected_members']),
                              'compressed_outer_containers': len(blocked),
                              'inner_directories_read': len(receipt['inner_members']),
                              'acquisition_or_bus_assignments_qualified': 0}
        if blocked:
            receipt['next_root_decision'] = {
                'why': 'Outer DEFLATE prevents direct random access to the inner ZIP directory. Reading a near-end inner directory requires streaming decompression through preceding compressed container bytes.',
                'smallest_next_stage': 'Authorize only CAN/benign.zip container decompression into a new isolated759524429byte file, with4MiB streaming, outerCRC/size verification and RAM/disk/time guards. Then read only innercentraldirectory filenames to identify slow-driving candidates before choosing any attack container. No capture extraction, parser or scores.',
                'initial_new_disk_bytes': 759524429,
                'followup': 'Choose at most one matched attack category from sourceguide and benignfilename structure, before outcomes. Spoofing container is252858127bytes; advanced380885293bytes if sourceattack semantics justify it. Do not decompress allcategories just to inventory.',
                'no_automatic_action': True}
        receipt['qualification_limits'] = ['Filenames do not prove independent acquisition, same bus or derivative lineage.',
            'Current public rights are CC BY-SA4.0 per qualified publisher record; paper/disclaimer difference on modified attack vectors still unresolved.',
            'No target/companion physical signal decoder or same-vehicle causal observation contract established by archive identity.',
            'No network request, new data acquisition, fitting, scoring, thresholds or frame access performed.']
    except Exception as error:
        receipt.update(status='failed_bounded_inspection', error_type=type(error).__name__, error=str(error))
        raise
    finally:
        after = ARCHIVE.stat()
        receipt.update(metadata_bytes_read=budget.bytes, wall_seconds=time.monotonic()-STARTED,
                       archive_stat_unchanged=(before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns))
        with out.open('x', encoding='utf-8') as stream:
            json.dump(receipt, stream, indent=2)
        print(json.dumps({'status': receipt['status'], 'metadata_bytes_read': budget.bytes, 'receipt': str(out)}))


if __name__ == '__main__':
    main()
