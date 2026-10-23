"""Independent packed002 preparation qualification; no fit/cal/test/model access.

Actual execution requires a root-issued exact-source/input release, a dead prep
worker and the shared numerical lease. NumPy loads only after those checks.
"""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '2'
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import time

ROOT = Path(__file__).resolve().parents[2]/'outputs/detector-engineering/autonomous'
EXPERIMENT = ROOT/'experiments/002-change-and-conditional-evidence'
PREPARATION = EXPERIMENT/'preparation'
METHOD = ROOT/'EXPERIMENT_BRIEF_002_EFFECTIVE.json'
PREP_RELEASE = ROOT/'PREP_SOURCE_RELEASE_002.json'
np = None


def load_numpy():
    global np
    if np is None:
        import numpy as numeric
        np = numeric


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')


def sha(path, guard=lambda: None):
    guard(); digest = hashlib.sha256(); blocks = 0
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024**2), b''):
            digest.update(chunk); blocks += 1
            if blocks % 64 == 0: guard()
    return digest.hexdigest()


def schema(v):
    # Independently transcribed from the accepted cache contract, not imported.
    return dict(source_row=('i8', ()), timestamp=('f8', ()), can_id=('u4', ()), id_code=('u2', ()), payload=('u1', (8,)), dlc=('u1', ()),
                lag_payload=('u1', (2, 8)), lag_dlc=('u1', (2,)), lag_timestamp=('f8', (2,)), lag_ref=('i8', (2,)),
                history_payload=('u1', (v, 8)), history_dlc=('u1', (v,)), history_timestamp=('f8', (v,)), history_ref=('i8', (v,)))


def terminal(preparation, process_live):
    progress = read(preparation/'PROGRESS.json')
    require(progress.get('phase') == 'complete' and progress.get('complete') is True, 'Preparation is not terminal complete')
    require(type(progress.get('pid')) is int and not process_live(progress['pid']), 'Preparation owner is live or uncertain')
    manifest = read(preparation/'PREPARATION.json')
    require(manifest.get('schema') == 'packed-causal-features-002-v1' and manifest.get('complete') is True, 'Missing complete preparation manifest')
    return manifest


def check_audit_release(path, manifest_path):
    release = read(path)
    require(release.get('passed') is True and 'preparation_audit' in release.get('approved_phases', []), 'Root audit release required')
    require(release.get('method_sha256') == sha(METHOD), 'Released effective method differs')
    require(release.get('input_hashes') == {str(manifest_path): sha(manifest_path)}, 'Audit release must bind the exact sole preparation manifest')
    sources = release.get('source_hashes', {}); receipts = release.get('review_receipts', {})
    mandatory = [Path(__file__), Path(__file__).with_name('test_audit_preparation_002.py'), Path(__file__).with_name('run_owned_audit.py'), Path(__file__).with_name('resource_budget_002.py')]
    require({str(p.resolve()) for p in mandatory}.issubset(sources) and bool(receipts), 'Audit source/helper/independent review binding incomplete')
    for source, expected in {**sources, **receipts}.items():
        require(Path(source).is_absolute() and sha(source) == expected, 'Audit released source/review changed: '+source)
    return release


def time_boundaries(source, guard=lambda: None):
    """Timestamp-only source scan: validate chronology and locate bus resets."""
    starts = [0]; previous = None
    for lo in range(0, len(source), 65536):
        guard(); times = source['timestamp'][lo:lo+65536]
        require(np.isfinite(times).all(), 'Nonfinite source timestamp')
        if previous is not None:
            require(times[0] >= previous, 'Source time reversal')
            if times[0]-previous > 1: starts.append(lo)
        change = np.diff(times); require((change >= 0).all(), 'Source time reversal')
        starts.extend((lo+1+np.flatnonzero(change > 1)).tolist())
        if len(times): previous = float(times[-1])
    return np.asarray(starts, np.int64)


def check_reference_content(source, rows, refs, timestamps, dlc, payload, expected_ids, run_start):
    require((refs >= -1).all(), 'Reference below absent sentinel')
    present = refs >= 0
    require((~present | ((refs < rows[:, None]) & (refs >= run_start[:, None]))).all(), 'Reference is current/future or crosses capture continuity reset')
    require(np.isfinite(timestamps).all() and (dlc <= 8).all(), 'Invalid reference timestamp/DLC')
    require((timestamps[~present] == 0).all() and (dlc[~present] == 0).all() and (payload[~present] == 0).all(), 'Absent reference carries invented content')
    if present.any():
        observed = source[refs[present]]
        expected_ids = np.broadcast_to(expected_ids, refs.shape)
        require(np.array_equal(observed['can_id'], expected_ids[present]), 'Reference source CAN ID differs')
        require(np.array_equal(observed['timestamp'], timestamps[present]), 'Reference source timestamp differs')
        require(np.array_equal(observed['dlc'], dlc[present]) and np.array_equal(observed['payload'], payload[present]), 'Reference source DLC/payload differs')


def validate_cache(source, arrays, selected, vocab, guard=lambda: None):
    n = len(selected); v = len(vocab)
    for key, (dtype, shape) in schema(v).items():
        require(arrays[key].dtype == np.dtype(dtype) and arrays[key].shape == (n,)+shape, 'Cache schema '+key)
    require(selected.dtype == np.int64 and selected.ndim == 1 and len(selected) > 0 and (np.diff(selected) > 0).all(), 'Selected rows not sorted unique int64')
    require(selected[0] >= 0 and selected[-1] < len(source), 'Selected ordinal outside immutable source')
    require(np.array_equal(arrays['source_row'], selected), 'Selected source identities differ')
    boundaries = time_boundaries(source, guard)
    previous_history = None; previous_run = None; present_count = 0
    for lo in range(0, n, 512):
        guard(); sl = slice(lo, min(n, lo+512)); ordinal = selected[sl]
        current = source[ordinal]
        require(not current['label'].any(), 'Selected fitting source has attack label')
        require((current['dlc'] <= 8).all() and (current['can_id'] <= 0x1fffffff).all(), 'Invalid current classic-CAN source DLC/ID')
        for key in ('timestamp', 'can_id', 'dlc', 'payload'):
            require(np.array_equal(arrays[key][sl], current[key]), 'Current source content differs '+key)
        position = np.searchsorted(vocab, current['can_id']); known = np.isin(current['can_id'], vocab)
        code = np.where(known, position+1, 0)
        require(np.array_equal(code, arrays['id_code'][sl]), 'Cache ID vocabulary routing differs')
        run_start = boundaries[np.searchsorted(boundaries, ordinal, side='right')-1]
        refs = arrays['history_ref'][sl]; times = arrays['history_timestamp'][sl]
        check_reference_content(source, ordinal, refs, times, arrays['history_dlc'][sl], arrays['history_payload'][sl], vocab[None, :], run_start)
        own_refs = arrays['lag_ref'][sl]; own_times = arrays['lag_timestamp'][sl]
        check_reference_content(source, ordinal, own_refs, own_times, arrays['lag_dlc'][sl], arrays['lag_payload'][sl], current['can_id'][:, None], run_start)
        require(((refs < 0) | (times <= current['timestamp'][:, None])).all() and ((own_refs < 0) | (own_times <= current['timestamp'][:, None])).all(), 'History time exceeds current precise time')
        require(((own_refs[:, 1] < 0) | ((own_refs[:, 0] >= 0) & (own_refs[:, 1] < own_refs[:, 0]))).all(), 'Own lag ordering differs')
        require((own_refs[~known] == -1).all(), 'Unknown ID gained own history')
        k = np.flatnonzero(known)
        if len(k):
            for suffix in ('ref', 'timestamp', 'dlc', 'payload'):
                require(np.array_equal(arrays['lag_'+suffix][sl][k, 0], arrays['history_'+suffix][sl][k, code[k]-1]), 'Own lag/latest history identity differs '+suffix)
        stacked = refs if previous_history is None else np.concatenate((previous_history[None], refs))
        run_values = run_start if previous_run is None else np.r_[previous_run, run_start]
        if len(stacked) > 1:
            same_run = run_values[1:] == run_values[:-1]
            required = (stacked[:-1] >= 0) & same_run[:, None]
            require((~required | (stacked[1:] >= stacked[:-1])).all(), 'Stored latest history regresses within continuity run')
        previous_history = np.asarray(refs[-1]).copy(); previous_run = int(run_start[-1])
        present_count += int((refs >= 0).sum()+(own_refs >= 0).sum())
    return boundaries, present_count


def check_sample_latest(source, arrays, selected, vocab, boundaries, guard=lambda: None):
    samples = sorted(set((0, len(selected)//2, len(selected)-1)))
    for ident in vocab:
        guard(); indices = np.flatnonzero(source['can_id'] == ident)
        column = int(np.searchsorted(vocab, ident))
        for sample in samples:
            ordinal = int(selected[sample]); start = int(boundaries[np.searchsorted(boundaries, ordinal, side='right')-1])
            pointer = int(np.searchsorted(indices, ordinal))
            prior = int(indices[pointer-1]) if pointer and indices[pointer-1] >= start else -1
            require(int(arrays['history_ref'][sample, column]) == prior, 'Sample latest external/own source reference differs')
            if int(arrays['can_id'][sample]) == int(ident):
                second = int(indices[pointer-2]) if pointer >= 2 and indices[pointer-2] >= start else -1
                require(np.array_equal(arrays['lag_ref'][sample], [prior, second]), 'Sample most-recent own lag1/lag2 differs')
    return [dict(selected_index=i, source_row=int(selected[i])) for i in samples]


def selected_task_counts(specs, arrays):
    """Decode only selected current payloads; no imported decoder/qualifier."""
    result = {}
    for spec in specs:
        positions = spec['positions_lsb']; width = spec['width']
        require(type(width) is int and 1 <= width <= 63 and len(positions) == width and len(set(positions)) == width and all(type(p) is int and 0 <= p < 64 for p in positions), 'Native field positions/width invalid')
        require(spec['native_cardinality'] == 1 << width, 'Native field cardinality differs')
        take = (arrays['can_id'] == spec['can_id']) & np.isin(arrays['dlc'], spec['task_dlcs']) & (arrays['dlc']*8 > max(positions))
        payload = arrays['payload'][take]
        if not len(payload): continue
        encoded = np.zeros(len(payload), np.uint64)
        for significance, physical in enumerate(positions):
            encoded |= ((payload[:, physical//8] >> (physical % 8)) & 1).astype(np.uint64) << np.uint64(significance)
        if spec['signed']:
            sign = np.uint64(1 << (width-1)); native = ((encoded ^ sign)-sign).view(np.int64)
        else: native = encoded.astype(np.int64)
        values, counts = np.unique(native, return_counts=True)
        result[str(spec['global_index'])] = [[int(value), int(count)] for value, count in zip(values, counts)]
    return result


def qualification(specs, by_capture):
    result = {}
    for spec in specs:
        key = str(spec['global_index']); combined = Counter(); capture_totals = {}; varied = 0
        for capture, tasks in by_capture.items():
            values = tasks.get(key, []); counts = {}
            for value, count in values:
                require(type(value) is int and type(count) is int and count > 0 and value not in counts, 'Malformed native task histogram')
                require(spec['native_minimum'] <= value <= spec['native_maximum'], 'Native task value outside declared integer support')
                counts[value] = count
            combined.update(counts); capture_totals[capture] = sum(counts.values()); varied += len(counts) > 1
        total = sum(combined.values()); modal_count = max(combined.values(), default=0)
        modal = min((value for value, count in combined.items() if count == modal_count), default=None)
        nonmodal = total-modal_count; reasons = []
        if total < 128: reasons.append('fewer_than128selected_observations')
        if nonmodal < 16: reasons.append('fewer_than16nonmodal_observations')
        if varied < 2: reasons.append('variation_in_fewer_than2fit_captures')
        result[key] = dict(qualified=not reasons, selected_observations=total, nonmodal_observations=nonmodal,
                           modal_native_value=modal, varying_fit_captures=varied, selected_counts_by_capture=capture_totals, reasons=reasons)
    return result


def count_tables(path, v):
    keys = ('a_observed', 'a_changed', 'b_observed', 'b_ones')
    with np.load(path, allow_pickle=False) as z:
        require(set(z.files) == set(keys), 'Count-table names differ')
        result = {key: z[key] for key in keys}
    for key, array in result.items():
        require(array.dtype == np.int64 and array.shape == (v+1, 64) and (array >= 0).all() and not array[0].any(), 'Invalid A/B count shape/value '+key)
    require((result['a_changed'] <= result['a_observed']).all() and (result['b_ones'] <= result['b_observed']).all() and (result['a_observed'] <= result['b_observed']).all(), 'Count numerator/denominator inconsistency')
    return result


def audit(preparation, guard=lambda: None):
    manifest_path = preparation/'PREPARATION.json'; manifest = read(manifest_path); frozen = read(preparation/'FROZEN.json')
    require(frozen['schema'] == 'packed-preparation-inputs-002-v1' and manifest['source_hashes'] == frozen['hashes'], 'Manifest/FROZEN source bindings differ')
    hashes = frozen['hashes']; method = read(METHOD); references = method['references']; release = read(PREP_RELEASE)
    require(release.get('passed') is True and 'prepare' in release.get('approved_phases', []) and release['method_sha256'] == sha(METHOD, guard), 'Preparation source release/method mismatch')
    for source, expected in {**release['source_hashes'], **release['review_receipts']}.items():
        require(hashes.get(source) == expected, 'Prep release dependency not bound in FROZEN')
    require(hashes.get(str(PREP_RELEASE)) == sha(PREP_RELEASE, guard), 'Original preparation release unbound')
    for path, expected in hashes.items(): require(Path(path).is_absolute() and sha(path, guard) == expected, 'Frozen source/input changed '+path)
    def source(suffix):
        found = [Path(p) for p in hashes if p.replace('\\', '/').endswith(suffix)]
        require(len(found) == 1, 'Missing/ambiguous source '+suffix); return found[0]
    metadata_path = source('/road-capture-v1/metadata.json'); data = metadata_path.parent
    rows = [row for row in read(metadata_path)['segments'] if row['split'] == 'train']
    order = [r['capture'] for r in rows]
    require(len(order) == len(set(order)) == 7 and all(r['role'] == 'benign' for r in rows), 'Original seven benign training allocations required')
    require(order == frozen['capture_order'] == [s['capture'] for s in manifest['shards']], 'Capture order differs')
    vocab = np.load(data/'vocabulary.npy', allow_pickle=False)
    require(len(vocab) == 106 and np.issubdtype(vocab.dtype, np.integer) and (np.diff(vocab.astype(np.int64)) > 0).all(), 'Original106-ID sorted vocabulary required')
    require(vocab.tolist() == manifest['vocabulary'] == frozen['vocabulary'], 'Vocabulary binding differs')
    fit_path = ROOT/references['selected_fit_rows']
    require(hashes.get(str(fit_path)) == references['selected_fit_rows_sha256'], 'Original selected-row reference not frozen')
    for name, digest_key in (('starting_brief', 'starting_sha256'), ('independent_amendment', 'amendment_sha256')):
        require(hashes.get(str(ROOT/references[name])) == references[digest_key], 'Effective method lineage differs')
    documents = {}
    for key in ('native_layout', 'qualification', 'base_counts'):
        item = manifest[key]; path = Path(item['path'])
        require(path.is_relative_to(preparation) and sha(path, guard) == item['sha256'], 'Final preparation artifact changed '+key)
        documents[key] = path
    layout = read(documents['native_layout']); specs = layout['specs']
    require(layout['version'] == frozen['native_version'] and layout['width'] == len(specs) and [s['global_index'] for s in specs] == list(range(len(specs))), 'Native descriptor identity differs')
    with np.load(fit_path, allow_pickle=False) as fit:
        require(set(fit.files) == set(order), 'Selected fitting captures differ')
        selected = {capture: fit[capture] for capture in order}
    require(sum(map(len, selected.values())) == frozen['selected_rows'] == manifest['selected_rows'] == 174602, 'Original174602 selected identities required')
    aggregate = {key: np.zeros((107, 64), np.int64) for key in ('a_observed', 'a_changed', 'b_observed', 'b_ones')}
    tasks = {}; receipts = []; offset = 0
    for row, shard in zip(rows, manifest['shards']):
        guard(); capture = row['capture']; directory = Path(shard['directory']); complete_path = directory/'COMPLETE.json'
        require(directory.is_relative_to(preparation/'captures'/capture) and not (directory/'FAILURE.json').exists(), 'Shard path/failure differs')
        require(sha(complete_path, guard) == shard['completion_sha256'], 'Shard completion receipt changed')
        complete = read(complete_path); n = len(selected[capture]); source_path = data/row['file']
        require(complete['complete'] is True and complete['capture'] == capture and complete['rows'] == shard['rows'] == n and shard['selected_offset'] == offset and complete['history_count'] == 106, 'Shard lineage differs')
        require(complete['source_sha256'] == hashes.get(str(source_path)), 'Immutable raw fitting source not bound')
        expected_files = {key+'.npy' for key in schema(106)} | {'COUNTS.npz', 'TASK_COUNTS.json'}
        require(set(complete['files']) == expected_files, 'Missing/extra shard artifact inventory')
        for name, expected in complete['files'].items(): require(sha(directory/name, guard) == expected, 'Shard cached artifact changed '+name)
        arrays = {key: np.load(directory/(key+'.npy'), mmap_mode='r', allow_pickle=False) for key in schema(106)}
        raw = np.load(source_path, mmap_mode='r', allow_pickle=False)
        require(len(raw) == complete['source_rows'], 'Raw source length differs')
        boundaries, reference_count = validate_cache(raw, arrays, selected[capture], vocab, guard)
        samples = check_sample_latest(raw, arrays, selected[capture], vocab, boundaries, guard)
        tasks[capture] = read(directory/'TASK_COUNTS.json')
        require(tasks[capture] == selected_task_counts(specs, arrays), 'Selected native task histograms differ from independently decoded cached source payloads')
        counts = count_tables(directory/'COUNTS.npz', 106)
        for key in aggregate: aggregate[key] += counts[key]
        receipts.append(dict(capture=capture, selected_offset=offset, selected_rows=n, source_rows=len(raw), referenced_contents_verified=reference_count,
                             latest_reference_samples=samples, completion_sha256=shard['completion_sha256'], artifact_hashes=complete['files']))
        offset += n; del raw, arrays, boundaries
    actual = count_tables(documents['base_counts'], 106)
    for key in aggregate: require(np.array_equal(actual[key], aggregate[key]), 'Aggregate count sum differs '+key)
    recomputed_qualification = qualification(specs, tasks)
    require(read(documents['qualification']) == recomputed_qualification, 'Independent task qualification differs')
    guard()
    return dict(schema='independent-preparation-002-audit-v1', passed=True, preparation=str(preparation), selected_rows=offset,
                captures=receipts, native_tasks=len(specs), qualified_tasks=sum(q['qualified'] for q in recomputed_qualification.values()),
                aggregate_count_array_sha256={key: hashlib.sha256(value.tobytes()).hexdigest() for key, value in aggregate.items()},
                input_manifest_sha256=sha(manifest_path, guard), preparation_frozen_sha256=sha(preparation/'FROZEN.json', guard), method_sha256=sha(METHOD, guard),
                preparation_release_sha256=sha(PREP_RELEASE, guard), auditor_sha256=sha(Path(__file__)), fixture_sha256=sha(Path(__file__).with_name('test_audit_preparation_002.py')),
                source_hashes_checked=len(hashes), goal_complete=False,
                checks=['All selected source identities and current payload/ID/time/DLC/benign labels', 'All stored present-reference source ID/payload/time/DLC and strict past/same-run order',
                        'All selected native task histograms and independent qualification', 'Aggregate count equality to seven saved count shards', 'Exact source/release/artifact hashes'],
                limits=['Most-recent/lag2 correctness independently checked only at first/middle/last selected source rows per capture, not every cached row.',
                        'No independent full-source reconstruction of A/B raw count tables; verifies shard invariants and their aggregate sum.',
                        'External native grouping remains diagnostic provenance; no training/calibration/test scores, model performance or goal acceptance established.'])


def execute(args):
    preparation = Path(args.preparation).resolve(); out = Path(args.out).resolve(); review_path = Path(args.review).resolve()
    require(preparation == PREPARATION.resolve(), 'Fixed002 preparation required')
    require(out.parent == EXPERIMENT.resolve() and re.fullmatch(r'preparation-audit-attempt-[0-9]+', out.name) and not out.exists(), 'Fresh fixed experiment/preparation-audit-attempt-N output required')
    check_audit_release(review_path, preparation/'PREPARATION.json')
    # Shared helpers are stdlib-only and were exact-hash checked above.
    from run_owned_audit import numerical_lease, process_live, resources
    from resource_budget_002 import check_budget
    terminal(preparation, process_live)
    with numerical_lease(ROOT, 'independent-preparation-002-audit', out=out):
        terminal(preparation, process_live); resources(EXPERIMENT)
        check_budget(EXPERIMENT, planned_extra_bytes=1024**2)
        started = time.monotonic(); out.mkdir(); created = True
        def guard():
            require(time.monotonic()-started <= 7200, 'Two-hour preparation audit limit')
            resources(EXPERIMENT); check_budget(EXPERIMENT)
        try:
            write(out/'FROZEN.json', dict(review=str(review_path), review_sha256=sha(review_path), input_hashes={str(preparation/'PREPARATION.json'): sha(preparation/'PREPARATION.json')},
                                         auditor_sha256=sha(Path(__file__)), fixture_sha256=sha(Path(__file__).with_name('test_audit_preparation_002.py'))))
            load_numpy()
            result = audit(preparation, guard)
            terminal(preparation, process_live); check_audit_release(review_path, preparation/'PREPARATION.json'); guard()
            result.update(wall_seconds=time.monotonic()-started, root_release_sha256=sha(review_path), resources_after=resources(EXPERIMENT))
            write(out/'AUDIT.json', result); guard()
            return result
        except BaseException as error:
            if created: write(out/'FAILURE.json', dict(error=repr(error), complete=False, wall_seconds=time.monotonic()-started, preserve_attempt=True))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--preparation', default=str(PREPARATION)); parser.add_argument('--out', required=True); parser.add_argument('--review', required=True)
    result = execute(parser.parse_args()); print(json.dumps(dict(passed=True, selected_rows=result['selected_rows'], goal_complete=False)))
