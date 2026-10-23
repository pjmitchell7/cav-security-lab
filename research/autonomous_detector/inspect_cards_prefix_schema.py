"""Strictly bounded structural prefixes; no recording extraction or model work."""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '2'
import collections
import ctypes
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import time
import traceback
import zipfile

BASE = Path(__file__).resolve().parents[2]
HERE = BASE / 'outputs/detector-engineering/autonomous/resource_qualification/cards_recovery'
PATTERN = re.compile(rb'^\(([0-9]+(?:\.[0-9]+)?)\)\s+can([0-9]+)\s+([0-9A-Fa-f]{1,8})(##?)([0-9A-Fa-f]*)\s+([RT])\s*$')
FD_LENGTHS = {0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 20, 24, 32, 48, 64}


def stats(path):
    s = path.stat()
    return {'path': str(path), 'size': s.st_size, 'mtime_ns': s.st_mtime_ns}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resources():
    class Memory(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong) for name in ('totalPhys', 'availPhys', 'totalPageFile',
              'availPageFile', 'totalVirtual', 'availVirtual', 'availExtendedVirtual')]
    state = Memory(); state.length = ctypes.sizeof(state)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
        raise RuntimeError('Cannot inspect available RAM')
    result = {'ram_available': state.availPhys, 'disk_available': shutil.disk_usage(HERE).free}
    if result['ram_available'] < 1.5*1024**3 or result['disk_available'] < 8*1024**3:
        raise RuntimeError('Structural inspection RAM/disk floor violated')
    return result


def inspect(data):
    # Omit the incomplete final line at the artificial prefix boundary.
    newline = data.rfind(b'\n')
    complete = data[:newline+1] if newline >= 0 else b''
    counts = collections.Counter()
    per_bus = {}
    minimum = maximum = previous = None
    for line in complete.splitlines():
        if not line.strip():
            counts['blank_lines'] += 1
            continue
        match = PATTERN.fullmatch(line)
        if not match:
            counts['unrecognized_lines'] += 1
            # No raw line or payload is retained in the report.
            continue
        timestamp = float(match[1]); bus = int(match[2]); ident = int(match[3], 16)
        fd = match[4] == b'##'; body = match[5]; label = match[6].decode('ascii')
        flags = int(body[:1], 16) if fd and body else None
        payload = body[1:] if fd else body
        if not math.isfinite(timestamp) or ident > 0x1fffffff or len(payload)%2:
            counts['invalid_fields'] += 1
            continue
        length = len(payload)//2
        if (fd and (flags is None or length not in FD_LENGTHS)) or (not fd and length > 8):
            counts['invalid_fields'] += 1
            continue
        counts['parsed_frames'] += 1
        counts['fd_frames' if fd else 'classic_frames'] += 1
        counts['label_' + label] += 1
        minimum = timestamp if minimum is None else min(minimum, timestamp)
        maximum = timestamp if maximum is None else max(maximum, timestamp)
        if previous is not None:
            counts['timestamp_backsteps'] += timestamp < previous
            counts['timestamp_ties'] += timestamp == previous
        previous = timestamp
        row = per_bus.setdefault(str(bus), {'frames': 0, 'classic_frames': 0, 'fd_frames': 0,
                                             'labels': collections.Counter(), 'payload_byte_lengths': collections.Counter(),
                                             'identifiers': collections.Counter(), 'fd_flags': collections.Counter(),
                                             'target_0C6_frames': 0, 'target_0C6_labels': collections.Counter()})
        row['frames'] += 1; row['fd_frames' if fd else 'classic_frames'] += 1
        row['labels'][label] += 1; row['payload_byte_lengths'][str(length)] += 1
        row['identifiers'][f'{ident:03X}'] += 1
        if fd:
            row['fd_flags'][str(flags)] += 1
        if ident == 0x0C6:
            row['target_0C6_frames'] += 1; row['target_0C6_labels'][label] += 1
    return {'complete_line_bytes': len(complete), 'incomplete_final_line_bytes': len(data)-len(complete),
            'counts': dict(counts), 'timestamp_min': minimum, 'timestamp_max': maximum,
            'observed_prefix_seconds': maximum-minimum if minimum is not None else None,
            'per_bus': per_bus}


def main():
    started = time.monotonic()
    out = HERE/'PREFIX_STRUCTURAL_QUALIFICATION.json'
    if out.exists():
        raise FileExistsError('Preserve existing structural inspection receipt')
    packet_path = HERE/'PROSPECTIVE_OBSERVATION_PACKET.json'
    packet = json.loads(packet_path.read_text())
    roles = packet['prospective_roles_NOT_committed']
    benign = roles['fit']+roles['calibration']+roles['clean_evaluation']+roles['clean_context_challenge']
    attacks = roles['gear_attack_evaluation']
    if len(benign) != 5 or len(attacks) != 2 or len(set(benign+attacks)) != 7:
        raise ValueError('Exact seven-member qualification contract differs')
    containers = {kind: HERE/'containers'/f'{kind}.zip' for kind in ('benign', 'advanced')}
    before = {kind: stats(path) for kind, path in containers.items()}
    record = {'schema': 'cards-prefix-structural-v1', 'pid': os.getpid(), 'status': 'starting',
              'code': str(Path(__file__).resolve()), 'code_sha256': digest(Path(__file__)),
              'packet_sha256': digest(packet_path), 'containers_before': before,
              'scope': 'Structural prefix counts only; no raw payload values, model input, scores or expanded recording files',
              'prior_schema_preflight': {'member': benign[0], 'decompressed_bytes': 4096,
                  'purpose': 'Only sanitized token shapes inspected; accounted within this member256KiB aggregate budget.'},
              'limits': {'per_file_decompressed_bytes_including_preflight': 262144,
                         'total_recording_bytes': 2097152, 'max_wall_seconds': 120}, 'members': []}
    total = 4096
    try:
        record['initial_resources'] = resources()
        for kind, names in (('benign', benign), ('advanced', attacks)):
            binding_path = HERE/(kind.upper()+'_CONTAINER_RECEIPT.json')
            binding = json.loads(binding_path.read_text())
            if binding['status'] != 'container_crc_verified_inner_directory_inspected' or binding['bytes_written'] != before[kind]['size']:
                raise ValueError('Container verification unavailable or size differs')
            record.setdefault('container_bindings', {})[kind] = {'receipt': str(binding_path),
                'receipt_sha256': digest(binding_path), 'container_sha256_from_verified_stream': binding['container_sha256'],
                'full_container_rehash_this_stage': False}
            with zipfile.ZipFile(containers[kind]) as archive:
                for name in names:
                    if time.monotonic()-started > 120:
                        raise TimeoutError('Two-minute structural inspection limit exceeded')
                    resources()
                    info = archive.getinfo(name)
                    cap = 262144-4096 if name == benign[0] else 262144
                    if total+cap > 2097152:
                        raise RuntimeError('Recording prefix budget exceeded')
                    with archive.open(info) as stream:
                        prefix = stream.read(cap)
                    total += len(prefix)
                    result = inspect(prefix)
                    if result['counts'].get('unrecognized_lines', 0) or result['counts'].get('invalid_fields', 0):
                        raise ValueError('Actual prefix schema unsupported; no fallback reinterpretation')
                    entry = {'container': kind, 'member': name, 'full_member_uncompressed_bytes': info.file_size,
                             'prefix_bytes_this_stage': len(prefix), 'prefix_sha256': hashlib.sha256(prefix).hexdigest(),
                             'prefix_crc_scope': 'Prefix only; inner recording member EOF/CRC not verified. Outer ZIP and full nested container identity were separately verified.',
                             'source_member_crc32_from_directory': f'{info.CRC:08x}', 'schema': result}
                    if name == benign[0]:
                        entry['preflight_prefix_4096_sha256'] = hashlib.sha256(prefix[:4096]).hexdigest()
                        entry['total_requested_bytes_including_preflight'] = len(prefix)+4096
                    record['members'].append(entry)
        record['status'] = 'seven_prefix_structures_supported'
        record['schema_contract'] = {'format': '(decimal_timestamp) can<zero_based_index> HEX_ID#HEX_BYTES R|T; FD uses HEX_ID##FLAG_NIBBLE_HEX_BYTES',
            'identifier': 'Hexadecimal source token, up to29bits. Keep channel in identity; never merge IDs across buses.',
            'length': 'Actual payload byte count derived from hex length, classic<=8 and FD permitted lengths. This is not on-wire encoded DLC; converting FD byte length to encoded DLC requires explicit mapping.',
            'fd_flag': 'Keep flag nibble independently from payload; do not treat it as a payload byte or training target.',
            'annotation': 'TrailingR/T maps benign/malicious by publisher documentation, retained solely as evaluation metadata, never predictor features.',
            'bus_mapping': 'Observed canN integer agrees with documented zero-based LOG convention; guideCAN7 therefore candidatecan6. Prefix target0C6 counts establish presence only, not causal semantics or full-capture target labeling.'}
        record['next_fullstream_lineage_plan_NOT_RUN'] = [
            'Freeze exact seven member identities, container hashes, byte budgets and output schema before full reads; reserve detector outcomes.',
            'One sequential pass per selected member with streaming parser, fixed RAM and no expanded recording files. Verify member EOF/CRC and SHA256; retain timestamp min/max, gaps/backsteps, bus/protocol/ID/length/label totals and targetcan6/0C6 availability. No model fitting/scoring.',
            'Compare exact stream hashes plus hashes of normalized bus/protocol/ID/payload record blocks across candidate fit/cal/test/attack files. Exclude timestamps and labels from overlap fingerprints to detect edited/context reuse, retaining original lineage and flags separately.',
            'Detect common prefixes/suffixes and interior shared normalized blocks; keep any linked acquisitions/derived fragments in one group before assigning fit/cal/test. Use conservative grouping when timing/session identity remains ambiguous.',
            'No overlapping block found is not proof of independent trips. Seek source-backed acquisition mapping; absent it, report file-separated external replication with explicit uncertainty, not independent-session confirmation.',
            'Confirm whether samebus clean fit/cal/test contain supported classic traffic and target state variety. If FD shares target context, do not silently discard it or pass it to classic-only model; declare adapter or narrower observation scope before outcomes.']
        record['outcomes_unseen'] = True
        record['independent_session_qualification'] = False
    except BaseException:
        record.update(status='failed_preserved_for_review', traceback=traceback.format_exc())
        raise
    finally:
        after = {kind: stats(path) for kind, path in containers.items()}
        record.update(containers_after=after, container_metadata_unchanged=before == after,
                      total_recording_bytes_including_preflight=total, wall_seconds=time.monotonic()-started)
        with out.open('x', encoding='utf-8') as stream:
            json.dump(record, stream, indent=2)
        print(json.dumps({'status': record['status'], 'members': len(record['members']),
                          'recording_bytes': total, 'receipt': str(out)}))


if __name__ == '__main__':
    main()
