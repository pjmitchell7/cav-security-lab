"""Frozen seven-member structural/lineage pass. No model inputs or outcomes."""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '2'
import collections
import hashlib
import io
import json
from pathlib import Path
import time
import traceback
import zipfile
from inspect_cards_prefix_schema import PATTERN, FD_LENGTHS, resources

BASE = Path(__file__).resolve().parents[2]
HERE = BASE/'outputs/detector-engineering/autonomous/resource_qualification/cards_recovery'
OUT = HERE/'full_stream_qualification'
MAX_ARTIFACT = 32*1024**2
MAX_WORKING = 64*1024**2
BLOCK_ROWS = 1024


def stat(path):
    s = path.stat()
    return {'path': str(path), 'size': s.st_size, 'mtime_ns': s.st_mtime_ns}


def sha_small(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value, exclusive=True):
    data = json.dumps(value, indent=2, allow_nan=False).encode('utf-8')
    existing = sum(p.stat().st_size for p in OUT.glob('*') if p.is_file())
    if path.exists():
        existing -= path.stat().st_size
    if existing+len(data) > MAX_ARTIFACT:
        raise RuntimeError('32MiB new artifact budget reached; preserve completed-file checkpoints')
    with path.open('xb' if exclusive else 'wb') as stream:
        stream.write(data)


def nanoseconds(token):
    seconds, _, fraction = token.partition(b'.')
    if len(fraction) > 9:
        raise ValueError('Timestamp finer than declared nanosecond parser supports')
    return int(seconds)*1000000000+int(fraction.ljust(9, b'0') or b'0')


def main():
    started = time.monotonic()
    if OUT.exists() or (HERE/'FULL_STREAM_PLAN.json').exists():
        raise FileExistsError('Existing qualification must be preserved; no silent restart')
    OUT.mkdir()
    packet_path = HERE/'PROSPECTIVE_OBSERVATION_PACKET.json'
    packet = json.loads(packet_path.read_text())
    roles = packet['prospective_roles_NOT_committed']
    benign = roles['fit']+roles['calibration']+roles['clean_evaluation']+roles['clean_context_challenge']
    attacks = roles['gear_attack_evaluation']
    if len(benign) != 5 or len(attacks) != 2:
        raise ValueError('Seven prospective files required')
    containers = {kind: HERE/'containers'/f'{kind}.zip' for kind in ('benign', 'advanced')}
    before = {kind: stat(path) for kind, path in containers.items()}
    assignments = []
    for kind, names in (('benign', benign), ('advanced', attacks)):
        with zipfile.ZipFile(containers[kind]) as archive:
            for name in names:
                info = archive.getinfo(name)
                assignments.append({'container': kind, 'member': name, 'uncompressed_bytes': info.file_size,
                                    'compressed_bytes': info.compress_size, 'crc32': f'{info.CRC:08x}'})
    plan = {'schema': 'cards-full-stream-plan-v1', 'pid': os.getpid(), 'started_unix': time.time(),
        'code_sha256': sha_small(Path(__file__)), 'parser_sha256': sha_small(Path(__file__).with_name('inspect_cards_prefix_schema.py')),
        'source_packet_sha256': sha_small(packet_path), 'prospective_roles_unchanged': roles,
        'source_containers_before': before, 'members': assignments,
        'container_bindings': {kind: {'receipt_sha256': sha_small(HERE/(kind.upper()+'_CONTAINER_RECEIPT.json')),
             'verified_container_sha256': json.loads((HERE/(kind.upper()+'_CONTAINER_RECEIPT.json')).read_text())['container_sha256']}
             for kind in containers},
        'limits': {'wall_seconds': 900, 'working_buffers_and_fingerprints_bytes': MAX_WORKING,
                   'new_artifacts_bytes': MAX_ARTIFACT, 'max_line_bytes': 4096, 'stream_buffer_bytes': 1024**2,
                   'fingerprint_block_rows': BLOCK_ROWS},
        'observations': ['All buses/classicFD/IDs/lengths/labels/time ordering retained in counts; targetcan6/0C6 observed label runs separately.',
                         'Complete member SHA256 and EOF/CRC verification; no expanded recording files.',
                         'Normalized full/first256/last256 SHA256 and nonoverlapping1024-frame block SHA256. Normalizebus/protocol/ID/FDflags/payload, exclude timestamp and label solely for overlap discovery.',
                         'Shared blocks are possible overlap evidence, not physical attack attribution or proof of derivative origin. Different hashes/no shared aligned blocks do not establish independent sessions.',
                         'If any can6FD observed, classic-only pipeline qualification fails with explicit coverage; preserve all sourceFD counts.'],
        'no_training_scoring_thresholds_or_model_access': True}
    # The plan is committed before any selected recording payload is opened.
    with (HERE/'FULL_STREAM_PLAN.json').open('x', encoding='utf-8') as stream:
        json.dump(plan, stream, indent=2)
    status = {'status': 'running', 'pid': os.getpid(), 'plan_sha256': sha_small(HERE/'FULL_STREAM_PLAN.json'),
              'completed_members': [], 'started_unix': plan['started_unix']}
    results = []; block_lookup = collections.defaultdict(list); shared = []
    def guard():
        if time.monotonic()-started > 900:
            raise TimeoutError('15-minute full-stream qualification budget reached')
        return resources()
    try:
        status['initial_resources'] = guard()
        write(OUT/'PROGRESS.json', status)
        fingerprint_estimate = 0
        for number, assignment in enumerate(assignments):
            guard()
            kind, name = assignment['container'], assignment['member']
            row_count = line_count = byte_count = 0
            raw_hash = hashlib.sha256(); normal_hash = hashlib.sha256(); block_hash = hashlib.sha256()
            first_hash = hashlib.sha256(); last = collections.deque(maxlen=256)
            block_count = 0; block_start = 0; blocks = []; target_runs = []; current_run = None
            per_bus = {}; counts = collections.Counter(); time_precision = collections.Counter()
            minimum = maximum = previous = None; backstep_max = 0; max_gap = 0
            member_started = time.monotonic()
            status.update(current_member=name, current_member_number=number+1)
            write(OUT/'PROGRESS.json', status, False)
            with zipfile.ZipFile(containers[kind]) as archive:
                info = archive.getinfo(name)
                if info.file_size != assignment['uncompressed_bytes'] or f'{info.CRC:08x}' != assignment['crc32']:
                    raise ValueError('Frozen member directory binding changed')
                with archive.open(info) as raw, io.BufferedReader(raw, buffer_size=1024**2) as stream:
                    while True:
                        line = stream.readline(4097)
                        if not line:
                            break  # EOF forces ZipExtFile full-member CRC check
                        if len(line) > 4096:
                            raise ValueError('Source line exceeds frozen structural bound')
                        byte_count += len(line); line_count += 1; raw_hash.update(line)
                        if not line.strip():
                            counts['blank_lines'] += 1
                            continue
                        match = PATTERN.fullmatch(line.rstrip(b'\r\n'))
                        if not match:
                            raise ValueError(f'Unrecognized structural line at ordinal{line_count}; no raw content emitted')
                        timestamp = nanoseconds(match[1]); bus = int(match[2]); ident = int(match[3], 16)
                        fd = match[4] == b'##'; body = match[5]; flag = int(body[:1], 16) if fd and body else None
                        payload = body[1:] if fd else body; label = match[6].decode('ascii')
                        length = len(payload)//2
                        if ident > 0x1fffffff or len(payload)%2 or (fd and (flag is None or length not in FD_LENGTHS)) or (not fd and length > 8):
                            raise ValueError(f'Unsupported structural field at line{line_count}')
                        precision = len(match[1].partition(b'.')[2]); time_precision[str(precision)] += 1
                        minimum = timestamp if minimum is None else min(minimum, timestamp)
                        maximum = timestamp if maximum is None else max(maximum, timestamp)
                        if previous is not None:
                            delta = timestamp-previous
                            counts['timestamp_ties'] += delta == 0
                            counts['timestamp_backsteps'] += delta < 0
                            backstep_max = max(backstep_max, -delta)
                            max_gap = max(max_gap, delta)
                        previous = timestamp
                        counts['parsed_frames'] += 1
                        counts['fd_frames' if fd else 'classic_frames'] += 1
                        counts['label_'+label] += 1
                        group = per_bus.setdefault(str(bus), {'frames': 0, 'classic_frames': 0, 'fd_frames': 0,
                            'labels': collections.Counter(), 'payload_byte_lengths': collections.Counter(),
                            'identifiers': collections.Counter(), 'target_0C6_frames': 0,
                            'target_0C6_labels': collections.Counter()})
                        group['frames'] += 1; group['fd_frames' if fd else 'classic_frames'] += 1
                        group['labels'][label] += 1; group['payload_byte_lengths'][str(length)] += 1
                        group['identifiers'][f'{ident:03X}'] += 1
                        if ident == 0x0C6:
                            group['target_0C6_frames'] += 1; group['target_0C6_labels'][label] += 1
                        if bus == 6 and ident == 0x0C6:
                            if label == 'T':
                                if current_run is None:
                                    current_run = {'first_source_row': row_count, 'last_source_row': row_count,
                                                   'first_timestamp_ns': timestamp, 'last_timestamp_ns': timestamp, 'target_positive_frames': 0}
                                current_run['last_source_row'] = row_count; current_run['last_timestamp_ns'] = timestamp
                                current_run['target_positive_frames'] += 1
                            elif current_run is not None:
                                target_runs.append(current_run); current_run = None
                        normalized = f'{bus}|{ident:X}|{int(fd)}|{flag if fd else "-"}|'.encode()+payload.upper()+b'\n'
                        normal_hash.update(normalized); block_hash.update(normalized); last.append(normalized)
                        if row_count < 256:
                            first_hash.update(normalized)
                        row_count += 1; block_count += 1
                        if block_count == BLOCK_ROWS:
                            value = block_hash.hexdigest()
                            blocks.append({'start_row': block_start, 'rows': block_count, 'sha256': value})
                            block_hash = hashlib.sha256(); block_count = 0; block_start = row_count
                        if row_count%65536 == 0:
                            guard()
                            # Conservative Python object overhead estimate; raw
                            # payloads are retained for at most256 bounded rows.
                            transient = fingerprint_estimate+len(blocks)*256+len(target_runs)*512+4*1024**2
                            if transient > MAX_WORKING:
                                raise MemoryError('Fingerprint/interval/buffer budget exceeded')
                            status.update(current_frames=row_count, current_bytes=byte_count,
                                          wall_seconds=time.monotonic()-started, latest_resources=resources())
                            write(OUT/'PROGRESS.json', status, False)
            if current_run is not None:
                target_runs.append(current_run)
            if byte_count != info.file_size:
                raise ValueError('Complete member stream byte count mismatch')
            if block_count:
                blocks.append({'start_row': block_start, 'rows': block_count, 'sha256': block_hash.hexdigest()})
            suffix_hash = hashlib.sha256()
            for item in last:
                suffix_hash.update(item)
            result = {'assignment': assignment, 'member_sha256': raw_hash.hexdigest(),
                'complete_member_eof_crc_verified': True, 'rows': row_count, 'bytes': byte_count,
                'counts': counts, 'per_bus': per_bus, 'timestamp_precision_digits': time_precision,
                'timestamp_min_ns': minimum, 'timestamp_max_ns': maximum,
                'duration_seconds': (maximum-minimum)/1e9 if minimum is not None else None,
                'max_adjacent_backstep_ns': backstep_max, 'max_adjacent_gap_ns': max_gap,
                'normalized_full_sha256': normal_hash.hexdigest(), 'normalized_first256_sha256': first_hash.hexdigest(),
                'normalized_last256_sha256': suffix_hash.hexdigest(), 'normalized_blocks': blocks,
                'target_can6_0C6_T_runs': target_runs,
                'target_interval_semantics': 'Consecutive T-labeled target arrivals until next R-labeled target arrival. Other IDs do not end a target run; no time cutoff or physical-attack-effect assumption.',
                'classic_can6_supported': per_bus.get('6', {}).get('fd_frames', 0) == 0,
                'wall_seconds': time.monotonic()-member_started}
            for block in blocks:
                key = (block['sha256'], block['rows'])
                for previous_block in block_lookup[key]:
                    if previous_block['member'] != name:
                        shared.append({'left': previous_block, 'right': {'member': name, 'start_row': block['start_row'], 'rows': block['rows']},
                                       'sha256': block['sha256']})
                # Cap repetitive matches to avoid periodic-traffic hash storms.
                if len(block_lookup[key]) < 16:
                    block_lookup[key].append({'member': name, 'start_row': block['start_row'], 'rows': block['rows']})
            fingerprint_estimate += len(blocks)*512+len(shared)*1024
            if fingerprint_estimate+4*1024**2 > MAX_WORKING:
                raise MemoryError('Cross-file fingerprint budget exceeded; completed result retained')
            write(OUT/f'member-{number+1:02d}.json', result)
            # Retain only small identity summaries for subsequent exact matches.
            results.append({k: result[k] for k in ('assignment', 'member_sha256', 'normalized_full_sha256',
                'normalized_first256_sha256', 'normalized_last256_sha256', 'rows', 'classic_can6_supported', 'duration_seconds')})
            status['completed_members'].append({'member': name, 'receipt': str(OUT/f'member-{number+1:02d}.json'),
                                                 'member_sha256': result['member_sha256'], 'crc_verified': True})
            write(OUT/'PROGRESS.json', status, False)
        exact_groups = []
        for field in ('member_sha256', 'normalized_full_sha256'):
            groups = collections.defaultdict(list)
            for item in results:
                groups[item[field]].append(item['assignment']['member'])
            exact_groups.extend({'basis': field, 'sha256': key, 'members': group} for key, group in groups.items() if len(group)>1)
        after = {kind: stat(path) for kind, path in containers.items()}
        if before != after:
            raise ValueError('Source container metadata changed')
        summary = {'status': 'seven_full_stream_structures_verified', 'member_summaries': results,
            'exact_duplicate_groups': exact_groups, 'shared_normalized_aligned_blocks': shared,
            'block_fingerprint_scope': 'Nonoverlapping1024-frame blocks across ALL bus records; detects aligned identical normalized blocks, not all shifted overlaps. Shorter final blocks included. Shared periodic normal payloads can collide semantically without common acquisition; inspect before derivative attribution.',
            'classic_can6_pipeline_observation_supported': all(r['classic_can6_supported'] for r in results),
            'whole_source_fd_coverage': 'All sourceFD frames counted separately; can6-specific classic scope does not cover other bus domains.',
            'source_containers_after': after, 'source_container_metadata_unchanged': True,
            'acquisition_independence_qualified': False,
            'remaining_uncertainties': ['Source-backed acquisition/date/derivative mapping is not provided by filenames. Hash differences or absence of aligned blocks do not prove independent sessions.',
                'Current publisher disclaimer withholds signal definitions/DBCs and states attack vectors modified; no physical signal/companion semantics or original attack-effect proof.',
                'Raw same-bus external pipeline replication would require new benign-only transformations/fitting/calibration, fixed source groups and held-out outcomes. No training or detector score produced.'],
            'wall_seconds': time.monotonic()-started, 'final_resources': guard()}
        write(OUT/'FULL_STREAM_RESULT.json', summary)
        status['status'] = summary['status']
    except BaseException:
        status.update(status='guard_or_error_preserved_completed_files', traceback=traceback.format_exc())
        raise
    finally:
        status.update(wall_seconds=time.monotonic()-started)
        write(OUT/'PROGRESS.json', status, False)
        print(json.dumps({'status': status['status'], 'completed_members': len(status['completed_members']),
                          'directory': str(OUT), 'wall_seconds': status['wall_seconds']}), flush=True)


if __name__ == '__main__':
    main()
