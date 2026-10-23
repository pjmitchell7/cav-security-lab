"""Independent event/target-frame and descriptive-seed audit of saved scores.

Read-only, NumPy/stdlib only. Does not import evaluator/core-audit code, execute
inference, authenticate attack causes, or qualify the external decoder.
"""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '2'
import argparse
import hashlib
import json
import math
import time
from pathlib import Path
import numpy as np

CONFIGS = ('raw_context', 'decoded_own', 'decoded_context')
SEEDS = (42, 43, 44)
NAMES = tuple(c+'_'+str(s) for c in CONFIGS for s in SEEDS)
BASE = Path(__file__).resolve().parents[2]
READY = BASE/'outputs/detector-engineering/autonomous/EVALUATOR_READY.json'
# Inspected source: Embedding(V+1,16), Linear(I+16,128), Linear(128,64),
# Linear(64,S), biases on all linears. Padding index still counts parameters.
INSPECTED_NETWORK_SHA256 = 'ca1646546a6e72586aa61d4cc7ac42791506bc223dfddd6e5a06506db1fd3933'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def qualified_intervals(rows, document):
    """Validate identity/role/timebase before resolving immutable event bounds."""
    capture_ids = [entry['id'] for entry in document['captures']]
    check(len(set(capture_ids)) == len(capture_ids), 'Ambiguous published capture IDs')
    lookup = dict(zip(capture_ids, document['captures'])); result = {}
    for row in rows:
        name = row['capture']
        check(name in lookup, 'Missing published capture '+name)
        entry = lookup[name]
        check(row['role'] in ('benign', 'attack'), 'Unexpected capture role '+name)
        for key in ('role', 'family', 'split'):
            check(entry.get(key) == row[key], 'Published/prepared '+key+' mismatch '+name)
        if row['role'] == 'benign':
            check(entry.get('attack_intervals', []) == [], 'Benign capture has events '+name)
            result[name] = []
        else:
            check(entry.get('interval_timebase') == 'capture_elapsed', 'Attack interval timebase missing/wrong '+name)
            pairs = entry.get('attack_intervals')
            check(isinstance(pairs, list) and bool(pairs), 'Attack intervals missing/empty '+name)
            result[name] = []
            for pair in pairs:
                check(isinstance(pair, (list, tuple)) and len(pair) == 2, 'Malformed attack interval '+name)
                for endpoint in pair:
                    check(type(endpoint) in (int, float) and math.isfinite(endpoint), 'Invalid attack interval endpoint '+name)
                check(0 <= pair[0] <= pair[1], 'Unordered/negative attack interval '+name)
                result[name].append(list(pair))
    return result


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def check(value, message):
    if not value:
        raise ValueError(message)


def equal(actual, expected, context):
    if isinstance(expected, dict):
        for key, value in expected.items():
            check(key in actual, context+': missing '+key)
            equal(actual[key], value, context+'.'+key)
    elif isinstance(expected, list):
        check(len(actual) == len(expected), context+': length')
        for i, value in enumerate(expected):
            equal(actual[i], value, context+'['+str(i)+']')
    elif expected is None or isinstance(expected, (str, bool, int)):
        check(actual == expected, context)
    else:
        check(math.isfinite(actual) and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12), context)


def percentile(values, fraction):
    """Independent linear interpolation of the ordered sample."""
    if not len(values):
        return None
    ordered = sorted(float(v) for v in values)
    offset = (len(ordered)-1)*fraction
    lower, upper = math.floor(offset), math.ceil(offset)
    return ordered[lower] + (ordered[upper]-ordered[lower])*(offset-lower)


def source_windows(frames):
    n = len(frames); times = frames['timestamp']
    start = np.arange(0, max(0, n-63), 32, dtype=np.int64); end = start+63
    valid = np.empty(len(start), bool)
    for lo in range(0, len(start), 2048):
        rows = start[lo:lo+2048, None]+np.arange(64)
        values = times[rows]; delta = np.diff(values, axis=1)
        valid[lo:lo+len(rows)] = np.isfinite(values).all(1) & (delta >= 0).all(1) & (delta <= 1).all(1)
    count = np.r_[0, np.cumsum(frames['label'] > 0)]
    label = count[end+1] != count[start]
    run = np.cumsum(np.r_[False, np.diff(times) > 1], dtype=np.int64)
    return dict(start=start, end=end, valid=valid, label=label, continuity=run[end])


def recompute_flags(frames, errors, novel, unavailable, cutoff, saved):
    n = len(frames)
    check(errors.dtype == np.float32 and errors.shape == (n, 9), 'Residual schema')
    check(novel.dtype == bool and novel.shape == (n,), 'Novelty schema')
    check(unavailable.dtype == bool and unavailable.shape == (n, 3), 'Unavailable schema')
    w = source_windows(frames)
    for key, value in w.items():
        check(np.array_equal(saved[key], value), 'Saved source-window identity differs: '+key)
    flags = np.empty((len(w['start']), 9), bool)
    for lo in range(0, len(w['start']), 1024):
        rows = w['start'][lo:lo+1024, None]+np.arange(64)
        value = errors[rows]; finite = np.isfinite(value)
        maximum = np.where(finite, value, -np.inf).max(axis=1)
        maximum[~finite.any(axis=1)] = np.nan
        novel_window = novel[rows].any(1)
        unavailable_window = np.repeat(unavailable[rows].any(1), 3, axis=1)
        known_unavailable = ~finite & ~novel[rows, None]
        check(np.array_equal(known_unavailable, np.repeat(unavailable[rows], 3, axis=2)), 'Frame support and residual availability differ')
        union = (maximum > cutoff) | novel_window[:, None] | unavailable_window
        sl = slice(lo, lo+len(rows))
        check(np.array_equal(maximum, saved['score'][sl], equal_nan=True), 'Frame/window maximum differs')
        check(np.array_equal(novel_window, saved['novelty'][sl]), 'Window novelty differs')
        check(np.array_equal(unavailable_window, saved['unsupported'][sl]), 'Window unsupported differs')
        check(np.array_equal(maximum > cutoff, saved['residual_alert'][sl]), 'Window residual channel differs')
        check(np.array_equal(union, saved['flag'][sl]), 'Window composite flags differ')
        flags[sl] = union
    return w, flags


def event_record(row, frames, w, flags, error, novel, unavailable, threshold, interval, number):
    times = frames['timestamp']; elapsed = times-times[0]
    left, right = interval
    check(math.isfinite(left) and math.isfinite(right) and left <= right, 'Invalid published interval')
    selected = (frames['label'] == 1) & (elapsed >= left) & (elapsed <= right)
    positive = np.flatnonzero(selected)
    total = np.r_[0, np.cumsum(selected, dtype=np.int64)]
    eligible = w['valid'] & (total[w['end']+1] > total[w['start']])
    hit = np.flatnonzero(eligible & flags)
    unsupported_positive = unavailable[positive]
    novel_positive = novel[positive]
    crossing = novel_positive | unsupported_positive | (error[positive] > threshold)
    after = times[positive] >= times[positive[0]]+1 if len(positive) else np.empty(0, bool)
    first_cross = np.flatnonzero(crossing)
    return dict(capture=row['capture'], family=row['family'], event=number,
                derived='_masquerade' in row['capture'],
                status='hit' if len(hit) else 'miss' if eligible.any() else 'unscorable',
                delay_s=float(times[w['end'][hit[0]]]-times[positive[0]]) if len(hit) else None,
                positive_frames=len(positive), positive_frame_crossings=int(crossing.sum()),
                unsupported_positive_frames=int(unsupported_positive.sum()), novel_positive_frames=int(novel_positive.sum()),
                positive_frames_after_first_second=int(after.sum()), crossings_after_first_second=int((after & crossing).sum()),
                positive_frame_crossing_fraction=float(crossing.sum()/len(positive)) if len(positive) else None,
                positive_frame_delay_s=float(times[positive[first_cross[0]]]-times[positive[0]]) if len(first_cross) else None)


def summarize_events(events):
    delays = [event['delay_s'] for event in events if event['status'] == 'hit']
    summary = dict(hit=sum(e['status'] == 'hit' for e in events), miss=sum(e['status'] == 'miss' for e in events),
                   unscorable=sum(e['status'] == 'unscorable' for e in events),
                   median_delay_s=percentile(delays, .5), p95_delay_s=percentile(delays, .95))
    return summary


def cohort_events(events):
    output = {}
    for derived, name in ((False, 'original'), (True, 'derived')):
        selected = [e for e in events if e['derived'] == derived]
        entry = summarize_events(selected)
        for key in ('positive_frames', 'positive_frame_crossings', 'positive_frames_after_first_second', 'crossings_after_first_second'):
            entry[key] = sum(e[key] for e in selected)
        output[name] = entry
    return output


def model_parameters(config):
    check(config.get('architecture') == 'IDembedding16_MLP128ReLU64ReLU', 'Unreviewed architecture')
    i, s, v = (config[k] for k in ('input_dim', 'slots', 'vocab_size'))
    check(all(type(n) is int and n > 0 for n in (i, s, v)), 'Invalid architecture dimension')
    return (v+1)*16 + (i+16)*128+128 + 128*64+64 + 64*s+s


def statistics(values):
    check(len(values) == 3 and all(v is not None and math.isfinite(v) for v in values), 'Three finite seed values required')
    average = math.fsum(values)/3
    deviation = math.sqrt(math.fsum((v-average)**2 for v in values)/3)
    return dict(values=list(values), mean=average, population_std=deviation)


def interval_union_duration(intervals):
    merged = []; total = 0.
    for start, end in sorted(intervals):
        if not merged:
            merged = [float(start), float(end)]
        elif start > merged[1]:
            total += merged[1]-merged[0]; merged = [float(start), float(end)]
        else:
            merged[1] = max(merged[1], float(end))
    return total + (merged[1]-merged[0] if merged else 0.)


def burden(times, w, flags):
    valid = w['valid']; selected = np.flatnonzero(valid & flags)
    start, end = times[w['start']], times[w['end']]
    episodes = 0; previous = None
    for current in selected:
        if previous is None or end[current]-end[previous] > 1 or w['continuity'][current] != w['continuity'][previous]:
            episodes += 1
        previous = current
    seconds = interval_union_duration(zip(start[valid], end[valid]))
    occupied = interval_union_duration(zip(start[selected], end[selected]))
    return dict(fpr=len(selected)/int(valid.sum()) if valid.any() else None,
                episodes=episodes, valid_seconds=seconds, occupied_seconds=occupied,
                episodes_per_hour=episodes*3600/seconds if seconds else None,
                occupied_fraction=occupied/seconds if seconds else None)


def pooled(counts):
    tp, fp, tn, fn = (int(n) for n in counts)
    return dict(precision=tp/(tp+fp) if tp+fp else 0., recall=tp/(tp+fn) if tp+fn else 0.,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0., fpr=fp/(fp+tn) if fp+tn else None)


def seed_supplement(metrics):
    result = {}
    for config in CONFIGS:
        models = [metrics[config+'_'+str(s)] for s in SEEDS]
        cohort = {c: {m: statistics([model[c][m] for model in models]) for m in ('precision', 'recall', 'f1', 'fpr')} for c in ('primary', 'full')}
        clean = {capture: {m: statistics([model['clean'][capture][m] for model in models]) for m in ('fpr', 'episodes', 'episodes_per_hour', 'occupied_fraction')} for capture in models[0]['clean']}
        result[config] = dict(cohorts=cohort, original_macro_recall=statistics([model['original_macro_recall'] for model in models]), clean=clean)
    return result


def audit(evaluation):
    started = time.monotonic(); root = Path(evaluation).resolve()
    check(read(root/'status.json').get('status') == 'complete' and not (root/'FAILURE.json').exists(), 'Requires terminal successful evaluation')
    results_path = root/'RESULTS.json'; result = read(results_path); frozen = read(root/'FROZEN.json'); cal = read(root/'CALIBRATION_FROZEN.json')
    schema = result.get('schema')
    check(schema in ('causal-evaluation-v2', 'causal-evaluation-v3', 'causal-evaluation-v4', 'causal-evaluation-v5') and schema == frozen.get('schema'), 'Unsupported evaluation schema')
    check(result.get('goal_complete') is False and result.get('source_hashes_unchanged') is True, 'Result qualification/integrity flags')
    hashes = frozen['hashes']; check(hashes == cal['input_hashes'], 'Calibration/source freeze mismatch')
    def source(suffix):
        matches = [Path(p) for p in hashes if p.replace('\\', '/').endswith(suffix)]
        check(len(matches) == 1, 'Missing/ambiguous frozen source '+suffix)
        return matches[0]
    ready = read(READY); evaluator = source('/work/autonomous_detector/evaluate_runner.py')
    check(ready.get('schema') == schema.replace('causal-evaluation-', 'causal-evaluator-release-') and ready.get('evaluation_schema', schema) == schema, 'Reviewed release schema mismatch')
    check(hashes[str(evaluator)] == ready['source_sha256'] == sha(evaluator), 'Evaluator differs from reviewed release')
    check(sha(evaluator.with_name('test_evaluation.py')) == ready['test_sha256'], 'Reviewed evaluator tests changed')
    if schema in ('causal-evaluation-v3', 'causal-evaluation-v4', 'causal-evaluation-v5'):
        inference = source('/work/autonomous_detector/inference_features.py')
        check(hashes[str(inference)] == ready.get('inference_sha256') and 'inference_features' in evaluator.read_text(encoding='utf-8'), 'Streaming module is not reviewed/bound')
    if schema in ('causal-evaluation-v4', 'causal-evaluation-v5'):
        packed = source('/work/autonomous_detector/packed_layout.py')
        check(hashes[str(packed)] == ready.get('packed_sha256', ready.get('packed_layout_sha256')) and 'packed_layout' in evaluator.read_text(encoding='utf-8'), 'Packed layout is not reviewed/bound')
    metadata_path = source('/road-capture-v1/metadata.json'); data = metadata_path.parent
    published_path = source('/examples/road_manifest.json'); network_path = source('/work/autonomous_detector/network.py')
    check(sha(network_path) == INSPECTED_NETWORK_SHA256 == hashes[str(network_path)], 'Network differs from inspected parameter formula')
    parameters = read(root/'MODEL_PARAMETERS.json'); computed_parameters = {}
    for config in CONFIGS:
        for seed in SEEDS:
            path = source('/models/'+config+'/seed-'+str(seed)+'/config.json'); cfg = read(path)
            check(cfg['configuration'] == config and cfg['seed'] == seed and cfg['epochs'] == 20 and cfg['pilot_steps'] == 0, 'Configuration identity/completion contract')
            manifest_path = Path(cfg['manifest']); check(str(manifest_path) in hashes and sha(manifest_path) == cfg['manifest_sha256'], 'Unbound fitting manifest')
            name = config+'_'+str(seed); computed_parameters[name] = model_parameters(cfg)
    equal(parameters, computed_parameters, 'MODEL_PARAMETERS')
    for path, expected in hashes.items():
        check(sha(path) == expected, 'Changed frozen source/model '+path)
    metadata = read(metadata_path); rows = [r for r in metadata['segments'] if r['split'] == 'test']
    check(len(rows) == 32 and sum(r['role'] == 'benign' or '_masquerade' not in r['capture'] for r in rows) == 19, 'Original cohort changed')
    intervals = qualified_intervals([r for r in metadata['segments'] if r['split'] in ('cal', 'test')], read(published_path))
    vocab = np.load(source('/road-capture-v1/vocabulary.npy'), allow_pickle=False)
    cutoffs = np.asarray([cal['thresholds'][name] for name in NAMES]); check(np.isfinite(cutoffs).all(), 'Nonfinite cutoff')
    all_events = {name: [] for name in NAMES}; clean = {name: {} for name in NAMES}
    counts = {name: {c: np.zeros(4, np.int64) for c in ('primary', 'full')} for name in NAMES}
    families = {name: {} for name in NAMES}; receipts = []
    for row in rows:
        capture = row['capture']; frames_path = data/row['file']; check(str(frames_path) in hashes, 'Unbound immutable frames')
        f = np.load(frames_path, mmap_mode='r', allow_pickle=False)
        check(np.isin(f['label'], (0, 1)).all(), 'Nonbinary immutable labels')
        error_path = root/(capture+'-frame.npy'); novel_path = root/(capture+'-novelty.npy'); unavailable_path = root/(capture+'-unsupported.npy'); windows_path = root/(capture+'-windows.npz')
        errors = np.load(error_path, mmap_mode='r', allow_pickle=False); novel = np.load(novel_path, mmap_mode='r', allow_pickle=False); unavailable = np.load(unavailable_path, mmap_mode='r', allow_pickle=False)
        check(errors.dtype == np.float32 and errors.shape == (len(f), 9), 'Residual artifact shape/dtype')
        check(novel.dtype == bool and novel.shape == (len(f),), 'Novelty artifact shape/dtype')
        check(unavailable.dtype == bool and unavailable.shape == (len(f), 3), 'Unavailable artifact shape/dtype')
        check(np.array_equal(novel, ~np.isin(f['can_id'], vocab)), 'Novelty differs from immutable vocabulary')
        check(not unavailable[novel].any(), 'Unknown traffic mislabeled known unsupported')
        for lo in range(0, len(f), 65536):
            sl = slice(lo, lo+65536); missing = novel[sl, None] | np.repeat(unavailable[sl], 3, axis=1)
            check(np.array_equal(np.isnan(errors[sl]), missing), 'Unavailable/novel residual support differs, including tail rows')
            finite = errors[sl][~missing]
            check(np.isfinite(finite).all() and (finite >= 0).all(), 'Invalid supported frame residual')
        with np.load(windows_path, allow_pickle=False) as saved:
            w, flags = recompute_flags(f, errors, novel, unavailable, cutoffs, saved)
        complete = read(root/(capture+'-complete.json'))
        check(complete['phase'] == 'test' and complete['rows'] == len(f) and complete['windows'] == len(flags), 'Incomplete capture')
        primary = row['role'] == 'benign' or '_masquerade' not in capture
        y = w['label']; valid = w['valid']
        for column, name in enumerate(NAMES):
            flag = flags[:, column]
            totals = np.asarray([np.count_nonzero(valid & y & flag), np.count_nonzero(valid & ~y & flag), np.count_nonzero(valid & ~y & ~flag), np.count_nonzero(valid & y & ~flag)])
            counts[name]['full'] += totals
            if primary: counts[name]['primary'] += totals
            if row['role'] == 'benign':
                clean[name][capture] = burden(f['timestamp'], w, flag)
                saved_clean = next(c for c in result['results'][name]['clean'] if c['capture'] == capture)
                equal(saved_clean, clean[name][capture], name+'.clean.'+capture)
            elif '_masquerade' not in capture:
                pair = families[name].setdefault(row['family'], [0, 0]); pair[0] += int((valid & y & flag).sum()); pair[1] += int((valid & y).sum())
            for number, interval in enumerate(intervals[capture]):
                all_events[name].append(event_record(row, f, w, flag, errors[:, column], novel, unavailable[:, column//3], cutoffs[column], interval, number))
        receipts.append(dict(capture=capture, immutable_source_sha256=hashes[str(frames_path)], artifact_hashes={p.name: sha(p) for p in (error_path, novel_path, unavailable_path, windows_path)}))
    metrics = {}; event_output = {}
    for name in NAMES:
        events = all_events[name]; summary = summarize_events(events); cohorts = cohort_events(events)
        saved = result['results'][name]
        equal(saved['events'], events, name+'.events'); equal(saved['event_summary'], summary, name+'.event_summary'); equal(saved['event_cohorts'], cohorts, name+'.event_cohorts')
        metric = {cohort: pooled(counts[name][cohort]) for cohort in ('primary', 'full')}
        check(len(families[name]) == 6 and all(n > 0 for _, n in families[name].values()), 'Six original positive families required')
        metric['original_macro_recall'] = math.fsum(a/b for a, b in families[name].values())/6; metric['clean'] = clean[name]
        for cohort in ('primary', 'full'): equal(saved[cohort], metric[cohort], name+'.'+cohort)
        equal(saved['original_macro_recall'], metric['original_macro_recall'], name+'.macro')
        metrics[name] = metric; event_output[name] = dict(events=events, event_summary=summary, event_cohorts=cohorts)
    variations = seed_supplement(metrics)
    for config in CONFIGS:
        equal(result['seed_variation'][config]['original_macro_recall'], variations[config]['original_macro_recall'], config+'.saved_seed_macro')
    check(read(root/'status.json').get('status') == 'complete' and not (root/'FAILURE.json').exists(), 'Evaluation changed during audit')
    return dict(schema='independent-events-targets-seeds-audit-v1', passed=True, goal_complete=False, evaluation=str(root),
                results_sha256=sha(results_path), frozen_sha256=sha(root/'FROZEN.json'), calibration_sha256=sha(root/'CALIBRATION_FROZEN.json'), reviewed_release_sha256=sha(READY),
                auditor_sha256=sha(Path(__file__)), fixture_sha256=sha(Path(__file__).with_name('test_audit_events.py')),
                source_hashes_verified=len(hashes), model_parameter_counts=computed_parameters, events=event_output,
                seed_variation=variations, capture_receipts=receipts, elapsed_seconds=time.monotonic()-started,
                interpretation='Window hits can be collateral; crossings are statistical surprise on immutable positive source frames. They do not establish authenticated attack causation or physical harm.',
                limits=['External decoder and repeatedly exposed ROAD remain diagnostic; this audit cannot complete the goal.',
                        'Uses saved model residuals and explicit unavailable channel. Layout-derived no-active correctness and calibration quantiles require the separate core saved-result audit.',
                        'No repeated inference, checkpoint payload inspection, decoder/feature causality verification or live-bus assurance.',
                        'Seed variation is descriptive across three fixed seeds, not a significance test or independent-session replication.'],
                forward_latency=dict(status='unverified', reason='Per-batch timings are not saved. Reported median/p95 cannot be independently recomputed; no runtime acceptance claim.'))


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--evaluation', required=True); parser.add_argument('--out', required=True)
    args = parser.parse_args(); out = Path(args.out).resolve(); check(not out.exists(), 'Use a new audit output file')
    receipt = audit(args.evaluation)
    with out.open('x', encoding='utf-8') as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps(dict(passed=True, goal_complete=False, output=str(out))))


if __name__ == '__main__':
    main()
