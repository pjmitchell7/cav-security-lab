"""Fitting-only timestamp coverage description, never sample/metric selection."""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '2'
import hashlib
import json
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parents[2]
ROOT = BASE / 'outputs/detector-engineering/autonomous'
EXP = ROOT / 'experiments/001-decoded-causal-context'
DATA = Path('C:/Users/mitch/Documents/cav-security-lab/data/processed/road-capture-v1')


def main():
    destination = ROOT / 'FIT_TIME_COVERAGE.json'
    if destination.exists():
        raise FileExistsError('Preserve prior fitting-time diagnostic')
    metadata = json.loads((DATA / 'metadata.json').read_text())
    inputs = json.loads((EXP / 'TRAIN_INPUTS.json').read_text())
    captures = []
    with np.load(EXP / 'FIT_ROWS.npz', allow_pickle=False) as selected:
        for row in metadata['segments']:
            if row['split'] != 'train':
                continue
            frames = np.load(DATA / row['file'], mmap_mode='r')
            ts = np.asarray(frames['timestamp'])
            assert np.isfinite(ts).all() and np.all(np.diff(ts) >= 0)
            indexes = selected[row['capture']]
            assert np.all((indexes >= 0) & (indexes < len(ts))) and np.all(frames['label'][indexes] == 0)
            observed_bins = np.unique(np.floor(ts - ts[0]).astype(np.int64))
            chosen_times = ts[indexes]
            chosen_bins = np.unique(np.floor(chosen_times - ts[0]).astype(np.int64))
            assert np.isin(chosen_bins, observed_bins).all()
            unique_times = np.unique(chosen_times)
            differences = np.diff(unique_times)
            captures.append(dict(capture=row['capture'], training_rows=len(ts),
                selected_targets=len(indexes), observed_one_second_bins=len(observed_bins),
                bins_with_selected_target=len(chosen_bins),
                selected_bin_fraction=len(chosen_bins) / len(observed_bins),
                distinct_selected_timestamps=len(unique_times),
                sample_time_gap_median_s=float(np.median(differences)) if len(differences) else None,
                sample_time_gap_p95_s=float(np.quantile(differences, .95)) if len(differences) else None,
                sample_time_gap_max_s=float(differences.max()) if len(differences) else None))
    receipt = dict(schema='fitting-time-coverage-v1', fitting_only=True, captures=captures,
        purpose='Describe temporal concentration of the fixed per-ID uniform fitting targets before attack results; no changes to weights, sampling or acceptance gates',
        source_hashes=inputs,
        fit_rows_sha256=hashlib.sha256((EXP / 'FIT_ROWS.npz').read_bytes()).hexdigest(),
        inspector_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        limits='One-second bins are a coarse descriptive choice, not independent examples, full transition coverage, valid exposure or proof of missing information. History/context can observe rows outside sampled target bins. No target values or model outcomes were analyzed.')
    with destination.open('x') as stream:
        json.dump(receipt, stream, indent=2)
    print(json.dumps({'captures':len(captures), 'bin_fractions':{r['capture']:r['selected_bin_fraction'] for r in captures}}))


if __name__ == '__main__':
    main()
