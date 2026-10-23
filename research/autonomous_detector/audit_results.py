"""Independent, read-only audit of a terminal reviewed causal evaluation.

No evaluator, feature builder, decoder or Torch imports. Reconstructs saved-score
statistics, not neural inference or the externally supplied decoder's validity.
"""
import os
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '2'
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parents[2]
CONTRACT = BASE / 'outputs/detector-engineering/autonomous/GOAL_CONTRACT.json'
READY = CONTRACT.with_name('EVALUATOR_READY.json')
CONFIGS = ('raw_context', 'decoded_own', 'decoded_context')
NAMES = tuple(c + '_' + str(s) for c in CONFIGS for s in (42, 43, 44))


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def validate_interval_metadata(rows, document):
    """Audit metadata independently; benign missing intervals mean no events."""
    entries = document['captures']
    names = [entry['id'] for entry in entries]
    require(len(names) == len(set(names)), 'Duplicate published capture')
    for row in rows:
        matches = [entry for entry in entries if entry['id'] == row['capture']]
        require(len(matches) == 1, 'Published capture missing')
        entry = matches[0]
        require(row['role'] in ('benign', 'attack'), 'Unexpected prepared role')
        require(all(entry.get(key) == row[key] for key in ('role', 'family', 'split')), 'Published/prepared metadata disagreement')
        intervals = entry.get('attack_intervals', []) if row['role'] == 'benign' else entry.get('attack_intervals')
        if row['role'] == 'benign':
            require(intervals == [], 'Benign metadata contains attack intervals')
            continue
        require(entry.get('interval_timebase') == 'capture_elapsed' and isinstance(intervals, list) and len(intervals) > 0, 'Attack metadata needs explicit elapsed intervals')
        for pair in intervals:
            require(isinstance(pair, (list, tuple)) and len(pair) == 2, 'Attack interval must be a pair')
            require(all(type(value) in (int, float) and np.isfinite(value) for value in pair), 'Attack interval endpoint type/value')
            require(0 <= pair[0] <= pair[1], 'Attack interval endpoint order/range')


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def require(condition, description):
    if not condition:
        raise ValueError(description)


def same(actual, expected, description):
    require(np.array_equal(actual, expected, equal_nan=True), description)


def compare(actual, expected, description):
    """Compare independently produced numeric/structural subset of saved JSON."""
    if isinstance(expected, dict):
        for key, value in expected.items():
            require(key in actual, description + ': missing ' + key)
            compare(actual[key], value, description + '.' + key)
    elif isinstance(expected, list):
        require(len(actual) == len(expected), description + ': list length differs')
        for index, value in enumerate(expected):
            compare(actual[index], value, description + '[' + str(index) + ']')
    elif expected is None or isinstance(expected, (str, bool, int)):
        require(actual == expected, description)
    else:
        require(np.isfinite(actual) and np.isclose(actual, expected, rtol=1e-10, atol=1e-12), description)


def reconstruct(frames, frame_error, frame_novelty, frame_unavailable):
    """Use original row indices; check every internal edge, not sampled times."""
    ts = frames['timestamp']
    starts = np.arange(0, max(0, len(frames) - 63), 32, dtype=np.int64)
    ends = starts + 63
    count = len(starts)
    score = np.full((count, 9), np.nan, dtype=np.float32)
    unavailable = np.zeros((count, 9), bool)
    novelty = np.zeros(count, bool)
    valid = np.ones(count, bool)
    label = np.zeros(count, bool)
    run = np.cumsum(np.r_[False, np.diff(ts) > 1], dtype=np.int64)
    for lo in range(0, count, 1024):
        hi = min(count, lo + 1024)
        rows = starts[lo:hi, None] + np.arange(64)
        times = ts[rows]
        edges = np.diff(times, axis=1)
        valid[lo:hi] = np.isfinite(times).all(1) & (edges >= 0).all(1) & (edges <= 1).all(1)
        errors = frame_error[rows]
        finite = np.isfinite(errors)
        maximum = np.max(np.where(finite, errors, -np.inf), axis=1)
        maximum[~finite.any(axis=1)] = np.nan
        score[lo:hi] = maximum
        nov = frame_novelty[rows]
        novelty[lo:hi] = nov.any(1)
        unavailable[lo:hi] = ((~finite) & (~nov[:, :, None])).any(1)
        label[lo:hi] = (frames['label'][rows] > 0).any(1)
        explicit = np.repeat(frame_unavailable[rows], 3, axis=2)
        require(np.array_equal((~finite) & ~nov[:, :, None], explicit), 'Frame residual availability differs from independently derived active fields')
    return dict(start=starts, end=ends, valid=valid, continuity=run[ends], score=score,
                novelty=novelty, unsupported=unavailable, label=label)


def unavailable_frames(frames, vocab, raw_layout, decoded_layout):
    known = np.isin(frames['can_id'], vocab)
    out = np.zeros((len(frames), 3), bool)
    code = np.searchsorted(vocab, frames['can_id'])
    for column, layout in enumerate((raw_layout, decoded_layout)):
        minimum = {int(ident): 9 for ident in vocab}
        for spec in layout['specs']:
            if spec['kind'] == 'signal':
                needed = max(spec['positions']) // 8 + 1
            else:
                require(spec['kind'] == 'byte' and 0 < spec['mask'] <= 255, 'Invalid fallback field')
                needed = spec['byte'] + 1
            require(spec['can_id'] in minimum and 1 <= needed <= 8, 'Invalid field identity/extent')
            minimum[spec['can_id']] = min(minimum[spec['can_id']], needed)
        active = np.zeros(len(frames), bool)
        needed_by_code = np.asarray([minimum[int(ident)] for ident in vocab])
        active[known] = frames['dlc'][known] >= needed_by_code[code[known]]
        if column == 0:
            out[:, 0] = known & ~active
        else:
            out[:, 1:] = (known & ~active)[:, None]
    return ~known, out


def check_frame_residuals(error, novel, unavailable):
    """Validate all rows, including tail rows outside the final full window."""
    require(error.dtype == np.float32 and error.shape == (len(novel), 9), 'Residual schema mismatch')
    require(unavailable.shape == (len(novel), 3), 'Unavailable frame schema mismatch')
    for start in range(0, len(error), 65536):
        sl = slice(start, start + 65536)
        values = error[sl]
        unavailable_columns = novel[sl, None] | np.repeat(unavailable[sl], 3, axis=1)
        require(np.array_equal(np.isnan(values), unavailable_columns), 'Finite/NaN residual differs from independently derived support')
        require(np.isfinite(values[~unavailable_columns]).all() and (values[~unavailable_columns] >= 0).all(), 'Unavailable/negative supported squared residual')


def average_precision(labels, scores, exceptional):
    """Discrete survival thresholds, grouped ties (independent AP derivation)."""
    y = np.asarray(labels, bool)
    if not y.any():
        return None
    ranks = np.asarray(scores, float).copy()
    ranks[exceptional] = np.inf
    require(np.isfinite(ranks[~exceptional]).all(), 'Unexplained unavailable AP rank')
    values, inverse = np.unique(ranks, return_inverse=True)
    positive = np.bincount(inverse, weights=y, minlength=len(values))[::-1]
    population = np.bincount(inverse, minlength=len(values))[::-1]
    precision = positive.cumsum() / population.cumsum()
    return float(np.dot(positive, precision) / y.sum())


def metrics(y, flag, score, novel, unavailable):
    tp = int(np.count_nonzero(y & flag)); fp = int(np.count_nonzero(~y & flag))
    fn = int(np.count_nonzero(y & ~flag)); tn = int(np.count_nonzero(~y & ~flag))
    return dict(tp=tp, fp=fp, tn=tn, fn=fn, windows=len(y), precision=tp/(tp+fp) if tp+fp else 0.,
                recall=tp/(tp+fn) if tp+fn else 0., f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
                fpr=fp/(fp+tn) if fp+tn else None, novelty_windows=int(novel.sum()),
                unsupported_windows=int(unavailable.sum()), average_precision=average_precision(y, score, novel | unavailable))


def union_duration(intervals):
    intervals = sorted(intervals)
    merged = []
    for start, end in intervals:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([float(start), float(end)])
    return sum(end-start for start, end in merged)


def clean_metrics(record, column):
    w = record['w']; valid = w['valid']; indices = np.flatnonzero(valid & record['flags'][:, column])
    st, en = record['times'][w['start']], record['times'][w['end']]
    episodes = 0; previous = None
    for index in indices:
        if previous is None or en[index]-en[previous] > 1 or w['continuity'][index] != w['continuity'][previous]:
            episodes += 1
        previous = index
    seconds = union_duration(zip(st[valid], en[valid]))
    occupied = union_duration(zip(st[indices], en[indices]))
    return dict(valid_windows=int(valid.sum()), invalid_windows=int((~valid).sum()),
                fpr=len(indices)/int(valid.sum()) if valid.any() else None, episodes=episodes,
                valid_seconds=seconds, occupied_seconds=occupied,
                episodes_per_hour=episodes*3600/seconds if seconds else None,
                occupied_fraction=occupied/seconds if seconds else None)


def primary(row):
    return row['role'] == 'benign' or '_masquerade' not in row['capture']


def summarize(records, column):
    result = {}
    for cohort in ('primary', 'full'):
        chosen = [r for r in records if cohort == 'full' or primary(r['row'])]
        y = np.concatenate([r['w']['label'][r['w']['valid']] for r in chosen])
        flag = np.concatenate([r['flags'][r['w']['valid'], column] for r in chosen])
        score = np.concatenate([r['w']['score'][r['w']['valid'], column] for r in chosen])
        nov = np.concatenate([r['w']['novelty'][r['w']['valid']] for r in chosen])
        un = np.concatenate([r['w']['unsupported'][r['w']['valid'], column] for r in chosen])
        entry = metrics(y, flag, score, nov, un); entry['captures'] = len(chosen)
        entry['channel_contributions'] = {}
        for channel, cf in (('residual', np.concatenate([r['residual'][r['w']['valid'], column] for r in chosen])), ('novelty', nov), ('unsupported', un)):
            entry['channel_contributions'][channel] = dict(tp=int((y & cf).sum()), fp=int((~y & cf).sum()), alerted_windows=int(cf.sum()))
        result[cohort] = entry
    family = {'original': {}, 'derived': {}}
    for r in records:
        if r['row']['role'] == 'benign':
            continue
        cohort = 'derived' if '_masquerade' in r['row']['capture'] else 'original'
        counts = family[cohort].setdefault(r['row']['family'], [0, 0])
        positive = r['w']['valid'] & r['w']['label']
        counts[0] += int((positive & r['flags'][:, column]).sum()); counts[1] += int(positive.sum())
    result['families'] = {cohort: {name: dict(detected=a, positive=b, recall=a/b if b else None) for name, (a, b) in groups.items()} for cohort, groups in family.items()}
    recalls = [x['recall'] for x in result['families']['original'].values()]
    result['original_macro_recall'] = float(np.mean(recalls)) if len(recalls) == 6 and all(x is not None for x in recalls) else None
    result['development_metric_gate'] = bool(result['original_macro_recall'] is not None and result['original_macro_recall'] > .70 and all(result[c][k] > .70 for c in ('primary', 'full') for k in ('recall', 'f1')))
    result['goal_complete'] = False
    result['clean'] = [dict(capture=r['row']['capture'], **clean_metrics(r, column)) for r in records if r['row']['role'] == 'benign']
    clean = [r for r in records if r['row']['role'] == 'benign']
    if clean:
        y = np.concatenate([r['w']['label'][r['w']['valid']] for r in clean])
        flag = np.concatenate([r['flags'][r['w']['valid'], column] for r in clean])
        score = np.concatenate([r['w']['score'][r['w']['valid'], column] for r in clean])
        novel = np.concatenate([r['w']['novelty'][r['w']['valid']] for r in clean])
        unavailable = np.concatenate([r['w']['unsupported'][r['w']['valid'], column] for r in clean])
        result['normal_only'] = metrics(y, flag, score, novel, unavailable)
        seconds = sum(c['valid_seconds'] for c in result['clean']); episodes = sum(c['episodes'] for c in result['clean'])
        occupied = sum(c['occupied_seconds'] for c in result['clean'])
        result['normal_only'].update(valid_seconds=seconds, episodes=episodes,
            episodes_per_hour=episodes*3600/seconds if seconds else None, occupied_fraction=occupied/seconds if seconds else None)
    result['attack_background'] = {}
    for cohort in ('primary', 'full'):
        selected = [r for r in records if r['row']['role'] != 'benign' and (cohort == 'full' or primary(r['row']))]
        neg = sum(int((r['w']['valid'] & ~r['w']['label']).sum()) for r in selected)
        fp = sum(int((r['w']['valid'] & ~r['w']['label'] & r['flags'][:, column]).sum()) for r in selected)
        result['attack_background'][cohort] = dict(negative_windows=neg, false_positive_windows=fp, fpr=fp/neg if neg else None)
    return result


def audit(evaluation):
    started = time.monotonic(); root = Path(evaluation).resolve()
    require(read(root/'status.json').get('status') == 'complete', 'Evaluation is not terminal success')
    require(not (root/'FAILURE.json').exists(), 'Evaluation carries a failure artifact')
    result = read(root/'RESULTS.json'); frozen = read(root/'FROZEN.json'); cal = read(root/'CALIBRATION_FROZEN.json')
    schema = frozen.get('schema')
    require(schema in ('causal-evaluation-v2', 'causal-evaluation-v3', 'causal-evaluation-v4', 'causal-evaluation-v5') and result.get('schema') == schema, 'Unsupported evaluation schema')
    require(result.get('source_hashes_unchanged') is True and result.get('goal_complete') is False, 'Result integrity/qualification flags differ')
    contract = read(CONTRACT); ready = read(READY)
    require(ready.get('evaluation_schema', schema) == schema and ready.get('schema') == schema.replace('causal-evaluation-', 'causal-evaluator-release-'), 'Evaluation/reviewed release schema mismatch')
    require(contract['primary_development_gate']['original_six_family_macro_recall'] == '>0.70', 'Contract macro gate changed')
    require(contract['primary_development_gate']['pooled_positive_window_recall'] == '>0.70' and contract['primary_development_gate']['pooled_positive_class_F1'] == '>0.70', 'Contract pooled gates changed')
    hashes = dict(frozen['hashes']); require(hashes == cal['input_hashes'], 'Calibration/source/model freeze differs')
    def bound_path(suffix):
        found = [Path(p) for p in hashes if str(p).replace('\\', '/').endswith(suffix)]
        require(len(found) == 1, 'Missing or ambiguous bound path: ' + suffix)
        return found[0]
    evaluator = bound_path('/work/autonomous_detector/evaluate_runner.py')
    require(hashes[str(evaluator)] == ready['source_sha256'] == sha(evaluator), 'Evaluator is not the reviewed release')
    if schema in ('causal-evaluation-v3', 'causal-evaluation-v4', 'causal-evaluation-v5'):
        inference = bound_path('/work/autonomous_detector/inference_features.py')
        require(hashes[str(inference)] == ready.get('inference_sha256'), 'Streaming module differs from reviewed release')
        require('inference_features' in evaluator.read_text(encoding='utf-8'), 'Streaming implementation missing from evaluator')
    if schema in ('causal-evaluation-v4', 'causal-evaluation-v5'):
        packed = bound_path('/work/autonomous_detector/packed_layout.py')
        require(hashes[str(packed)] == ready.get('packed_sha256', ready.get('packed_layout_sha256')), 'Packed layout differs from reviewed release')
        require('packed_layout' in evaluator.read_text(encoding='utf-8'), 'Packed layout implementation missing from evaluator')
    require(sha(evaluator.with_name('test_evaluation.py')) == ready['test_sha256'], 'Reviewed evaluator tests changed')
    require(str(CONTRACT) in hashes, 'Goal contract is not hash bound')
    metadata_path = bound_path('/road-capture-v1/metadata.json'); data = metadata_path.parent
    metadata = read(metadata_path); rows = [r for r in metadata['segments'] if r['split'] in ('cal', 'test')]
    validate_interval_metadata(rows, read(bound_path('/examples/road_manifest.json')))
    test_rows = [r for r in rows if r['split'] == 'test']
    require(len(test_rows) == 32 and sum(primary(r) for r in test_rows) == 19, 'Capture population changed')
    configs = [Path(p) for p in hashes if Path(p).name == 'config.json']
    require(len(configs) == 9, 'Expected nine frozen configurations')
    checkpoint_records = []
    layouts = {}
    for path in configs:
        cfg = read(path); manifest_path = Path(cfg['manifest']); manifest = read(manifest_path)
        require(cfg['epochs'] == 20 and cfg['pilot_steps'] == 0 and cfg['manifest_sha256'] == sha(manifest_path), 'Training epoch/pilot/manifest mismatch')
        require(cfg['configuration'] in CONFIGS and cfg['seed'] in (42, 43, 44), 'Unexpected model identity')
        history = read(path.with_name('history.json')); status = read(path.with_name('status.json'))
        require(status.get('status') == 'complete' and status.get('completed_epoch') == 20, 'Training metadata not complete')
        require([h['epoch'] for h in history] == list(range(1, 21)) and all(np.isfinite(h['masked_mse']) for h in history), 'Training loss/history incomplete')
        checkpoint_records.append(dict(configuration=cfg['configuration'], seed=cfg['seed'], metadata_history_verified=True, checkpoint_payload_read=False,
            history_sha256=sha(path.with_name('history.json')), status_sha256=sha(path.with_name('status.json'))))
        for source, digest in cfg['hashes'].items():
            require(source not in hashes or hashes[source] == digest, 'Training/evaluation input hash conflict')
            hashes[source] = digest
        mode = 'raw' if cfg['configuration'] == 'raw_context' else 'decoded'
        layout_path = Path(manifest['feature_layout'])
        require(str(layout_path) in cfg['hashes'], 'Feature layout is not training-hash bound')
        layouts[mode] = read(layout_path)
    require(len({(r['configuration'], r['seed']) for r in checkpoint_records}) == 9, 'Duplicate/missing configuration seed')
    for source, expected in hashes.items():
        require(sha(source) == expected, 'Frozen input changed: ' + source)
    vocab = np.load(data/'vocabulary.npy', allow_pickle=False)
    for layout in layouts.values():
        same(np.asarray(layout['vocab']), vocab, 'Layout vocabulary differs')
    thresholds = np.asarray([cal['thresholds'][name] for name in NAMES])
    require(np.isfinite(thresholds).all(), 'Unavailable cutoff')
    records = []; calibration = []; receipts = []; cal_counts = []
    for row in rows:
        capture = row['capture']; frames = np.load(data/row['file'], mmap_mode='r', allow_pickle=False)
        require(str(data/row['file']) in frozen['hashes'], 'Unbound source frames')
        require(np.isin(frames['label'], [0, 1]).all(), 'Nonbinary immutable source label')
        if row['split'] == 'cal': require(not frames['label'].any(), 'Attack in calibration source')
        error_path = root/(capture+'-frame.npy'); nov_path = root/(capture+'-novelty.npy'); un_path = root/(capture+'-unsupported.npy')
        error = np.load(error_path, mmap_mode='r', allow_pickle=False)
        require(error.dtype == np.float32 and error.shape == (len(frames), 9), 'Residual schema mismatch')
        novel, unavailable = unavailable_frames(frames, vocab, layouts['raw'], layouts['decoded'])
        check_frame_residuals(error, novel, unavailable)
        same(np.load(nov_path, mmap_mode='r'), novel, 'Unknown-ID channel differs from source vocabulary')
        same(np.load(un_path, mmap_mode='r'), unavailable, 'Known-ID no-active channel differs from layout/DLC')
        w = reconstruct(frames, error, novel, unavailable)
        path = root/(capture+'-windows.npz')
        with np.load(path, allow_pickle=False) as saved:
            for key, value in w.items(): same(saved[key], value, capture+' '+key)
            if row['split'] == 'test':
                residual = w['score'] > thresholds
                flags = residual | w['novelty'][:, None] | w['unsupported']
                same(saved['flag'], flags, 'Threshold/novelty/unavailable union differs')
                same(saved['residual_alert'], residual, 'Residual channel differs')
        complete = read(root/(capture+'-complete.json'))
        require(complete['phase'] == row['split'] and complete['rows'] == len(frames) and complete['windows'] == len(w['valid']), 'Capture not complete')
        receipts.append(dict(capture=capture, frame_rows=len(frames), windows=len(w['valid']), geometry_valid=int(w['valid'].sum()), artifacts={p.name: sha(p) for p in (error_path, nov_path, un_path, path)}))
        if row['split'] == 'cal':
            require(not w['unsupported'][w['valid']].any() and np.isfinite(w['score'][w['valid']]).all(), 'Unavailable valid calibration denominator')
            calibration.append(w['score'][w['valid']])
            cal_counts.append(dict(full_windows=len(w['valid']), valid_windows=int(w['valid'].sum()), invalid_windows=int((~w['valid']).sum()), novelty_valid_windows=int((w['novelty'] & w['valid']).sum()), unsupported_valid_windows=w['unsupported'][w['valid']].sum(0).tolist()))
        else:
            records.append(dict(row=row, w=w, flags=flags, residual=residual, times=np.asarray(frames['timestamp']).copy()))
    ordered = np.sort(np.concatenate(calibration), axis=0)
    index = int(np.ceil(.99*(len(ordered)-1)))
    same(ordered[index], thresholds, 'Independent higher99 calibration cutoffs differ')
    require(cal['valid_windows'] == len(ordered) and cal['full_windows'] == sum(c['full_windows'] for c in cal_counts), 'Calibration support denominator mismatch')
    require(cal['capture_counts'] == cal_counts, 'Calibration capture support differs')
    checks = {}
    for column, name in enumerate(NAMES):
        checks[name] = summarize(records, column)
        compare(result['results'][name], checks[name], name)
    baseline_path = bound_path('/test_scores.npz'); baseline_cal = read(baseline_path.with_name('calibration.json'))
    baseline_records = []; offset = 0
    with np.load(baseline_path, allow_pickle=False) as z:
        for r in records:
            n = len(r['w']['valid']); sl = slice(offset, offset+n); offset += n
            expected = dict(capture=np.full(n, r['row']['capture']), family=np.full(n, r['row']['family']), label=r['w']['label'], start_s=r['times'][r['w']['start']], end_s=r['times'][r['w']['end']])
            for key, value in expected.items():
                require(np.array_equal(z[key][sl], value), 'Fixed baseline exact identity mismatch: ' + key)
            score = z['score'][sl, None]; flag = score > baseline_cal['threshold']
            require(np.isfinite(score).all() and np.array_equal(flag[:, 0], z['flagged'][sl]), 'Fixed baseline flags differ')
            w = dict(r['w'], score=score, novelty=np.zeros(n, bool), unsupported=np.zeros((n, 1), bool))
            baseline_records.append(dict(r, w=w, flags=flag, residual=flag))
        require(offset == len(z['score']), 'Fixed baseline missing/extra windows')
    checks['fixed_original_combined_42'] = summarize(baseline_records, 0)
    compare(result['results']['fixed_original_combined_42'], checks['fixed_original_combined_42'], 'fixed baseline')
    require(read(root/'status.json').get('status') == 'complete' and not (root/'FAILURE.json').exists(), 'Evaluation changed during audit')
    return dict(schema='independent-saved-evaluation-audit-v1', passed=True, evaluation=str(root), evaluation_schema=schema, goal_complete=False,
                auditor_sha256=sha(Path(__file__)), fixture_sha256=sha(Path(__file__).with_name('test_audit_results.py')),
                source_hashes_checked=len(hashes), results_sha256=sha(root/'RESULTS.json'), calibration_sha256=sha(root/'CALIBRATION_FROZEN.json'),
                frozen_sha256=sha(root/'FROZEN.json'), goal_contract_sha256=sha(CONTRACT), reviewed_release_sha256=sha(READY),
                capture_receipts=receipts, checkpoint_metadata=checkpoint_records, recomputed=checks,
                elapsed_seconds=time.monotonic()-started, limitations=[
                    'Neural inference, feature causality and external decoder correctness are not independently repeated.',
                    'Checkpoint bytes are hash verified; epoch completion is independently checked in history/status metadata, not Torch checkpoint payload.',
                    'Event/target-frame and forward latency/parameter count/seed-variation summaries are not audited by this CLI.',
                    'External decoder and exposed ROAD remain diagnostic development evidence; passing metric checks cannot complete the goal.',
                    'Audit reuses saved residuals and hash-bound layout schema; it does not validate physical semantics or deployment readiness.'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', required=True); parser.add_argument('--out', required=True)
    args = parser.parse_args(); out = Path(args.out).resolve()
    require(not out.exists(), 'Audit output already exists; use a new path')
    receipt = audit(args.evaluation)
    with out.open('x', encoding='utf-8') as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps(dict(passed=True, output=str(out), goal_complete=False)))


if __name__ == '__main__':
    main()
