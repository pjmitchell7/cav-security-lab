"""Audit active-field structural bit coverage; never change a frozen detector.

Corpus mode must be explicitly requested. It reads only ID/DLC fields for the
histogram, and hashes full source files as opaque bytes for provenance.
"""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '2'
import argparse
import collections
import hashlib
import json
from pathlib import Path
import time
import traceback
import numpy as np
from decoder import parse
from features import Layout
from run_owned_audit import numerical_lease, resources

BASE = Path(__file__).resolve().parents[2]
ROOT = BASE/'outputs/detector-engineering/autonomous'
DATA = Path('C:/Users/mitch/Documents/cav-security-lab/data/processed/road-capture-v1')
EXPERIMENT = ROOT/'experiments/001-decoded-causal-context'
MAX_CHUNK = 64*1024**2
MAX_OUTPUT = 128*1024**2
FRAME_DTYPE = np.dtype([('can_id', np.int64), ('dlc', np.uint8), ('payload', np.uint8, (8,))])


def combination_coverage(layout, can_id, dlc):
    """Present payload bits represented by the actual per-field active mask."""
    if not 0 <= int(dlc) <= 8 or not 0 <= int(can_id) <= 0x1fffffff:
        raise ValueError('Expected classic CAN identifier and byte length')
    known = int(can_id) in layout.groups
    present = set(range(int(dlc)*8))
    row = np.zeros(1, dtype=FRAME_DTYPE)
    row['can_id'] = can_id; row['dlc'] = dlc
    _, active = layout.decode(row)
    represented = set(); active_fields = []
    specs = [spec for spec in layout.specs if spec['can_id'] == int(can_id)]
    for spec in specs:
        if not active[0, spec['slot']]:
            continue
        if spec['kind'] == 'signal':
            bits = set(spec['positions'])
        else:
            bits = {spec['byte']*8+bit for bit in range(8) if spec['mask'] & (1 << bit)}
        if not bits <= present:
            raise AssertionError('Active field references an absent payload bit')
        represented.update(bits); active_fields.append(spec['slot'])
    missing = sorted(present-represented)
    count = len(active_fields)
    if not known:
        category = 'unknown_id_separate_novelty'
    elif not present:
        category = 'zero_payload_no_active_field' if not count else 'zero_payload_with_active_field'
    elif missing and not count:
        category = 'known_zero_active_present_bits_unrepresented'
    elif missing:
        category = 'known_partial_unrepresented_with_active_fields'
    else:
        category = 'all_present_bits_structurally_represented'
    return {'mode': layout.mode, 'can_id': int(can_id), 'dlc': int(dlc), 'known_id': known,
            'present_bits': len(present), 'represented_present_bits': len(represented),
            'missing_present_bit_positions': missing, 'active_field_slots': active_fields,
            'active_fields': count, 'category': category, 'coverage_gap': bool(missing),
            'known_payload_coverage_gap': known and bool(missing),
            'partial_gap_while_other_fields_active': known and bool(missing) and count > 0,
            'zero_active': count == 0}


def id_dlc_histogram(ids, lengths):
    ids, lengths = np.asarray(ids), np.asarray(lengths)
    if ids.ndim != 1 or ids.shape != lengths.shape:
        raise ValueError('Expected row-aligned identifier/length vectors')
    if not np.issubdtype(ids.dtype, np.integer) or not np.issubdtype(lengths.dtype, np.integer):
        raise ValueError('ID and byte length must be integers')
    if np.any((ids < 0) | (ids > 0x1fffffff)) or np.any((lengths < 0) | (lengths > 8)):
        raise ValueError('Invalid classic-CAN ID/DLC observed; no silent reinterpretation')
    encoded = ids.astype(np.int64)*9+lengths.astype(np.int64)
    values, counts = np.unique(encoded, return_counts=True)
    return {(int(value//9), int(value%9)): int(count) for value, count in zip(values, counts)}


def normalization_support(coverage, normalization):
    """Fitting-observation support, separate from structural coverage/history."""
    if not coverage['known_id']:
        return {'status': 'unknown_id_novelty', 'active_untrained_field_slots': [],
                'active_untrained_fields': 0, 'history_support': 'Not assessed by ID/DLC histogram'}
    item = normalization.get(str(coverage['can_id']), normalization.get(coverage['can_id']))
    if item is None or 'count' not in item:
        return {'status': 'normalization_or_count_unavailable', 'active_untrained_field_slots': None,
                'active_untrained_fields': None, 'history_support': 'Not assessed by ID/DLC histogram'}
    counts = np.asarray(item['count'])
    if counts.ndim != 1 or not np.issubdtype(counts.dtype, np.integer) or np.any(counts < 0):
        raise ValueError('Normalization fitting counts must be nonnegative integer vector')
    slots = coverage['active_field_slots']
    if slots and max(slots) >= len(counts):
        raise ValueError('Normalization count vector does not cover active field slots')
    absent = [slot for slot in slots if counts[slot] == 0]
    return {'status': 'active_fields_without_fitting_observations' if absent else 'active_fields_have_fitting_observations',
            'active_untrained_field_slots': absent, 'active_untrained_fields': len(absent),
            'fitting_counts_for_active_fields': [int(counts[slot]) for slot in slots],
            'history_support': 'Not assessed; count support is not causal history availability',
            'variance_policy': 'Only exact fittingcount0 is flagged. Scale1 or low variance is not treated as unsupported.'}


def sha(path, deadline):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while True:
            if time.monotonic() > deadline:
                raise TimeoutError('Two-minute audit budget exceeded while hashing')
            block = stream.read(4*1024**2)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def stat(path):
    s = Path(path).stat()
    return {'size': s.st_size, 'mtime_ns': s.st_mtime_ns}


def write(path, value, output):
    data = json.dumps(value, indent=2, allow_nan=False).encode('utf-8')
    if sum(p.stat().st_size for p in output.glob('*') if p.is_file())+len(data) > MAX_OUTPUT:
        raise RuntimeError('128MiB artifact budget exceeded')
    with path.open('xb') as stream:
        stream.write(data)


def _corpus_audit(args, creation):
    started = time.monotonic(); deadline = started+120
    output = Path(args.out).resolve()
    if output.exists():
        raise FileExistsError('Preserve existing audit output; choose a new path')
    if not output.parent.is_dir():
        raise FileNotFoundError('Audit output parent must already exist')
    resources(output.parent)
    data = Path(args.data).resolve()
    metadata_path = data/'metadata.json'; vocab_path = data/'vocabulary.npy'
    dbc_path = Path(args.dbc).resolve()
    fixed_paths = [Path(__file__).resolve(), Path(__file__).with_name('features.py').resolve(),
                   Path(__file__).with_name('decoder.py').resolve(), Path(__file__).with_name('run_owned_audit.py').resolve(),
                   metadata_path, vocab_path, dbc_path,
                   EXPERIMENT/'raw-layout.json', EXPERIMENT/'decoded-layout.json',
                   EXPERIMENT/'raw-normalization.json', EXPERIMENT/'decoded-normalization.json',
                   EXPERIMENT/'FROZEN.json', EXPERIMENT/'TRAIN_INPUTS.json', Path(args.evaluation_frozen).resolve()]
    fixed_hashes = {str(path): sha(path, deadline) for path in fixed_paths}
    expected_hashes = {}
    for receipt_path in (EXPERIMENT/'FROZEN.json', EXPERIMENT/'TRAIN_INPUTS.json', Path(args.evaluation_frozen).resolve()):
        receipt = json.loads(receipt_path.read_text())
        bindings = receipt.get('hashes', receipt)
        for name, value in bindings.items():
            if name in expected_hashes and expected_hashes[name] != value:
                raise ValueError('Conflicting immutable input bindings: '+name)
            expected_hashes[name] = value
    for path, value in fixed_hashes.items():
        if path in expected_hashes and expected_hashes[path] != value:
            raise ValueError('Source differs from immutable001bindings: '+path)
    metadata = json.loads(metadata_path.read_text())
    segments = metadata['segments']
    split_counts = dict(collections.Counter(r['split'] for r in segments))
    if len(segments) != 41 or split_counts != {'train': 7, 'cal': 2, 'test': 32}:
        raise ValueError('Frozen ROAD41capture split contract differs')
    vocabulary = np.load(vocab_path, allow_pickle=False)
    layouts = {mode: Layout(parse(dbc_path.read_text()), vocabulary, mode) for mode in ('raw', 'decoded')}
    norms = {mode: json.loads((EXPERIMENT/(mode+'-normalization.json')).read_text()) for mode in layouts}
    # Cross-check field definitions against the actual training artifact.
    for mode, layout in layouts.items():
        serialized = json.loads((EXPERIMENT/(mode+'-layout.json')).read_text())
        specs = serialized.get('specs', serialized) if isinstance(serialized, dict) else serialized
        if specs != layout.specs:
            raise ValueError('Training field layout differs from audited source: '+mode)
    cache = {(mode, int(ident), dlc): combination_coverage(layouts[mode], int(ident), dlc)
             for mode in layouts for ident in vocabulary for dlc in range(9)}
    static = [dict(row, fitting_support=normalization_support(row, norms[row['mode']])) for row in cache.values()]
    raw_gap = any(row['known_payload_coverage_gap'] for row in static if row['mode'] == 'raw')
    if raw_gap:
        raise AssertionError('Raw known-ID reference unexpectedly loses present payload bits')
    # Shared ownership and all source/layout preflight checks precede creation.
    output.mkdir(exist_ok=False)
    creation['owned_output'] = True
    plan = {'schema': 'structural-bit-coverage-plan-v1', 'pid': os.getpid(), 'fixed_hashes': fixed_hashes,
        'segments': [{'capture': r['capture'], 'split': r['split'], 'file': r['file'], 'rows': r['rows']} for r in segments],
        'split_counts': split_counts, 'max_wall_seconds': 120, 'max_chunk_working_bytes': MAX_CHUNK,
        'max_new_artifact_bytes': MAX_OUTPUT, 'row_chunk': 131072,
        'scope': 'No label column, model, score or threshold consulted. Whole-file provenance hashing reads opaque bytes, not semantic payload/label values.',
        'semantics': 'Union of present bits in actualactivefields; staticcoveredbits alone are insufficient when a signal extends beyond observedDLC.',
        'decision': 'Do not change001scores/pinnedsource. If observed decodedgap exists, qualify representation claim and require futureexplicitfallback/unsupportedversion. Noobservedgap limits claim to audited ID/DLC combinations, not arbitraryshortDLC.'}
    write(output/'FROZEN_PLAN.json', plan, output)
    write(output/'ALL_KNOWN_ID_DLC_COVERAGE.json', static, output)
    results = []; overall = collections.Counter(); failure = None
    initial_resources = resources(output)
    try:
        for number, row in enumerate(segments):
            if time.monotonic() > deadline:
                raise TimeoutError('Two-minute audit guard reached; completed capture receipts preserved')
            resources(output)
            path = data/row['file']; before = stat(path)
            source_hash = sha(path, deadline)
            if str(path) not in expected_hashes or expected_hashes[str(path)] != source_hash:
                raise ValueError('Prepared capture hash absent or differs from immutable001bindings')
            frames = np.load(path, mmap_mode='r', allow_pickle=False)
            if len(frames) != row['rows'] or frames.dtype.names is None or not {'can_id', 'dlc'} <= set(frames.dtype.names):
                raise ValueError('Prepared array schema/row count differs')
            histogram = collections.Counter()
            for start in range(0, len(frames), 131072):
                if time.monotonic() > deadline:
                    raise TimeoutError('Two-minute audit guard reached inside capture; partial capture not qualified')
                if start%(131072*8) == 0:
                    resources(output)
                stop = min(start+131072, len(frames))
                # ID/DLC views plus sorting/validation temporaries bounded at
                # a conservative128bytes/row, well below64MiB per chunk.
                if (stop-start)*128 > MAX_CHUNK:
                    raise MemoryError('Chunk working-array estimate exceeds64MiB')
                histogram.update(id_dlc_histogram(frames['can_id'][start:stop], frames['dlc'][start:stop]))
            entries = []; totals = collections.Counter()
            for (ident, dlc), count in sorted(histogram.items()):
                observation = {'can_id': ident, 'dlc': dlc, 'frames': count}
                for mode in layouts:
                    key = (mode, ident, dlc)
                    if key not in cache:
                        cache[key] = combination_coverage(layouts[mode], ident, dlc)
                    coverage = cache[key]
                    support = normalization_support(coverage, norms[mode])
                    observation[mode] = dict(coverage, fitting_support=support)
                    totals[mode+'_'+coverage['category']+'_frames'] += count
                    if coverage['known_payload_coverage_gap']:
                        totals[mode+'_known_gap_frames'] += count
                        totals[mode+'_missing_present_bits_frame_sum'] += count*len(coverage['missing_present_bit_positions'])
                    if support['active_untrained_fields']:
                        totals[mode+'_untrained_active_frames'] += count
                        totals[mode+'_untrained_active_fields_frame_sum'] += count*support['active_untrained_fields']
                    if support['status'] == 'normalization_or_count_unavailable':
                        totals[mode+'_normalization_count_unavailable_frames'] += count
                entries.append(observation)
            del frames
            after = stat(path)
            if before != after:
                raise ValueError('Source file metadata changed during audit')
            result = {'capture': row['capture'], 'split': row['split'], 'file': str(path), 'rows': row['rows'],
                'source_sha256': source_hash, 'source_before': before, 'source_after': after,
                'source_metadata_unchanged': True, 'observed_id_dlc': entries, 'totals': dict(totals)}
            write(output/f'capture-{number+1:02d}.json', result, output)
            results.append({'capture': row['capture'], 'split': row['split'], 'rows': row['rows'],
                            'source_sha256': source_hash, 'totals': dict(totals)})
            overall.update(totals)
        after_hashes = {str(path): sha(path, deadline) for path in fixed_paths}
        if after_hashes != fixed_hashes:
            raise ValueError('Fixed audit/decoder/layout/metadata source changed')
        observed_gaps = overall.get('decoded_known_gap_frames', 0)
        summary = {'status': 'complete_structural_audit', 'completed_captures': len(results),
            'total_captures': len(segments), 'split_counts': split_counts, 'capture_results': results,
            'observed_totals': dict(overall), 'fixed_hashes_after': after_hashes,
            'observed_decoded_gaps': bool(observed_gaps),
            'interpretation': ('Decodedpresentbits are unrepresented in observed knownID/DLCcombinations. Existing001scoresremainunchanged; futureversionmustmarkunsupportedorfallbackexplicitly.' if observed_gaps else
                'No activefield structuralgap in observedknownID/DLCcombinations. This doesnotprovecoverageforunobservedshortDLCcases.'),
            'limitations': ['Structural bit union only; this does not prove numeric invertibility, scaledfloat precision or signal semantics.',
                'Unknown IDs remain separate novelty cases; zeroDLC frames have no presentpayloadbits but noactivepayloadfield.',
                'Fittingcount0 support is reported separately from structuralbits and causalhistory. No standarddeviation threshold or scale1 heuristic is used.',
                'Synthetic combinations qualify the algorithmic limitation; observedhistograms qualify its incidence, withoutlabelsorattackoutcomes.',
                'SourcefileSHA computedbeforehistogram with filemetadata unchangedafter; no secondfullfilehash in thisboundedpass.'],
            'initial_resources': initial_resources, 'final_resources': resources(output), 'wall_seconds': time.monotonic()-started}
        write(output/'RESULT.json', summary, output)
    except BaseException:
        failure = traceback.format_exc()
        raise
    finally:
        write(output/'STATUS.json', {'status': 'complete' if failure is None else 'incomplete_preserved',
            'completed_captures': len(results), 'total_captures': len(segments), 'failure_traceback': failure,
            'wall_seconds': time.monotonic()-started, 'goal_complete': False}, output)


def audit(args):
    """Public corpus entry: acquire shared numerical ownership before any IO."""
    output = Path(args.out).resolve()
    with numerical_lease(ROOT, 'coverage-corpus-audit',
                         evaluation=Path(args.evaluation_frozen).resolve().parent, out=output):
        creation = {'owned_output': False}
        try:
            return _corpus_audit(args, creation)
        except BaseException:
            status = {'status': 'preflight_or_setup_failed_preserved', 'pid': os.getpid(),
                      'failure_traceback': traceback.format_exc(), 'goal_complete': False}
            if creation['owned_output'] and output.is_dir():
                if not (output/'STATUS.json').exists():
                    write(output/'STATUS.json', status, output)
            elif output.parent.is_dir():
                # No requested output directory is created on preflight failure.
                # Preserve a separate attempt receipt under this acquired lease.
                attempt = output.parent/(output.name+f'.preflight-failure-{os.getpid()}-{time.time_ns()}.json')
                with attempt.open('x', encoding='utf-8') as stream:
                    json.dump(status, stream, indent=2)
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', action='store_true', help='Explicitly authorize actual ID/DLC corpus scan')
    parser.add_argument('--data', default=str(DATA))
    parser.add_argument('--dbc', default=str(ROOT/'external_reference/anonymized.dbc'))
    parser.add_argument('--evaluation-frozen', default=str(EXPERIMENT/'evaluation-v5/FROZEN.json'))
    parser.add_argument('--out', default=str(ROOT/'STRUCTURAL_BIT_COVERAGE_AUDIT_001'))
    arguments = parser.parse_args()
    if not arguments.corpus:
        parser.error('Corpus launch requires explicit--corpus; analytic fixtures are separate unit tests')
    audit(arguments)
