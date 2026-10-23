"""Bounded, ledger-owned actual-calibration packed inference parity qualification.

This is an execution-equivalence check. It fits no model and changes no scores,
thresholds, source arrays or prior evaluation artifacts.
"""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '2'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import ctypes
import gc
import hashlib
import json
from pathlib import Path
import time
import traceback
import numpy as np
import torch
from decoder import parse
from features import Layout, Capture
from inference_features import StreamingCapture
from packed_layout import PackedLayout
from network import Predictor
from train_runner import resources, write_json

BASE = Path(__file__).resolve().parents[2]
ROOT = BASE / 'outputs/detector-engineering/autonomous'
DEFAULT = ROOT / 'experiments/001-decoded-causal-context'
DATA = Path('C:/Users/mitch/Documents/cav-security-lab/data/processed/road-capture-v1')
CONFIGURATIONS = ('raw_context', 'decoded_own', 'decoded_context')
SEEDS = (42, 43, 44)
STARTS = (0, 4096, 12288)
LIMIT = 200 * 1024**2


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path, deadline):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while True:
            if time.monotonic() > deadline:
                raise TimeoutError('Ten-minute qualification guard exceeded during hashing')
            block = stream.read(4 * 1024**2)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def alive(pid):
    if not pid:
        return False
    if int(pid) == os.getpid():
        return True
    if os.name != 'nt':
        try:
            os.kill(int(pid), 0)
            return True
        except ProcessLookupError:
            return False
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    kernel.WaitForSingleObject.restype = ctypes.c_ulong
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel.OpenProcess(0x00100000, False, int(pid))  # SYNCHRONIZE only
    if not handle:
        code = ctypes.get_last_error()
        if code == 87:  # ERROR_INVALID_PARAMETER: no such PID
            return False
        raise RuntimeError(f'Cannot establish old PID {pid} exit (Windows error {code})')
    try:
        result = kernel.WaitForSingleObject(handle, 0)
        if result == 0xFFFFFFFF:
            raise RuntimeError('Cannot inspect previous process state')
        return result == 0x00000102  # WAIT_TIMEOUT: still running
    finally:
        kernel.CloseHandle(handle)


def validate_checkpoint(config, checkpoint):
    history = checkpoint.get('history', [])
    if config.get('epochs') != 20 or config.get('pilot_steps') != 0:
        raise ValueError('Nonpilot twenty-epoch configuration required')
    if checkpoint.get('epoch') != 20 or [e.get('epoch') for e in history] != list(range(1, 21)):
        raise ValueError('Checkpoint does not prove all twenty epochs')
    if any(not np.isfinite(e.get('masked_mse', np.nan)) for e in history):
        raise ValueError('Nonfinite or unavailable training history')


def exact_array(a, b, label):
    if a.dtype != b.dtype or a.shape != b.shape:
        raise AssertionError(f'{label}: shape/dtype differ')
    if a.tobytes() != b.tobytes():
        raise AssertionError(f'{label}: bit patterns differ (including zeros/NaNs)')


def guard(started, destination, transient=0):
    if time.monotonic() - started > 600:
        raise TimeoutError('Ten-minute qualification guard exceeded')
    if transient > LIMIT:
        raise MemoryError(f'Explicit transient allocation estimate {transient} exceeds 200 MiB')
    return resources(destination.parent)


def main(args):
    started = time.monotonic(); deadline = started + 600
    experiment = Path(args.experiment).resolve()
    old = Path(args.old_evaluation).resolve()
    destination = Path(args.out).resolve()
    ledger_path = ROOT / 'EXPERIMENT_LEDGER.json'
    lock = ROOT / 'PACKED_PIPELINE_PARITY.lock'
    result = {'schema': 'packed-pipeline-parity-v1', 'passed': False,
              'pid': os.getpid(), 'started_unix': time.time(), 'scope': 'Actual benign calibration-prefix execution equivalence only',
              'limits': {'max_wall_seconds': 600, 'max_transient_bytes': LIMIT,
                         'prefix_rows': 16384, 'batch_rows': 512, 'starts': list(STARTS)},
              'configuration_results': []}
    owner = {'pid': os.getpid(), 'kind': 'packed-pipeline-parity', 'started_unix': result['started_unix'],
             'status': 'qualifying', 'directory': str(experiment)}
    acquired = False; claimed = False
    if destination.exists():
        raise FileExistsError('Preserve existing parity receipt; choose a new destination')
    if not destination.parent.is_dir():
        raise FileNotFoundError('Output parent must already exist')
    try:
        # The coordinator and operator must have reconciled the old run first.
        if (ROOT / 'COORDINATOR.lock').exists():
            raise RuntimeError('Coordinator lock exists; parity job refused')
        ledger = read(ledger_path)
        if ledger.get('owned_numerical_job') is not None:
            raise RuntimeError('Another numerical owner is registered')
        old_pids = []
        for path in (ROOT / 'COORDINATOR.json', old / 'status.json'):
            if path.exists():
                state = read(path)
                for key in ('pid', 'child_pid'):
                    if state.get(key):
                        old_pids.append({'source': str(path), 'key': key, 'pid': state[key]})
        for item in old_pids:
            if alive(item['pid']):
                raise RuntimeError(f'Old process still live or PID reused; reconcile before launch: {item}')
        result['old_process_exit_checks'] = old_pids
        with lock.open('x', encoding='utf-8') as stream:
            json.dump(owner, stream)
        acquired = True
        ledger = read(ledger_path)
        if (ROOT / 'COORDINATOR.lock').exists() or ledger.get('owned_numerical_job') is not None:
            raise RuntimeError('Ownership changed during lock acquisition')
        ledger['owned_numerical_job'] = owner
        ledger['current_phase'] = 'Bounded packed inference execution parity, not detector fitting'
        write_json(ledger_path, ledger); claimed = True
        result['initial_resources'] = guard(started, destination)
        torch.set_num_threads(2)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        result['device'] = str(device)
        result['torch_version'] = torch.__version__
        result['threads'] = torch.get_num_threads()
        metadata_path, vocab_path = DATA / 'metadata.json', DATA / 'vocabulary.npy'
        metadata = read(metadata_path)
        row = next(r for r in metadata['segments'] if r['split'] == 'cal')
        frame_path = DATA / row['file']
        saved_residual_path = old / (row['capture'] + '-frame.npy')
        frozen_path = old / 'FROZEN.json'
        frozen = read(frozen_path)
        if frozen.get('schema') != 'causal-evaluation-v3' or frozen.get('batch') != 512:
            raise ValueError('Exact old v3/batch512 frozen evaluation required')
        dbc = ROOT / 'external_reference/anonymized.dbc'
        paths = [Path(__file__), Path(__file__).with_name('packed_layout.py'),
                 Path(__file__).with_name('inference_features.py'), Path(__file__).with_name('features.py'),
                 Path(__file__).with_name('decoder.py'), Path(__file__).with_name('network.py'),
                 Path(__file__).with_name('train_runner.py'), metadata_path, vocab_path,
                 frame_path, saved_residual_path, frozen_path, dbc]
        for mode in ('raw', 'decoded'):
            paths.extend(experiment / (mode + suffix) for suffix in ('-normalization.json', '-layout.json'))
        for configuration in CONFIGURATIONS:
            paths.append(experiment / configuration / 'manifest.json')
            for seed in SEEDS:
                folder = experiment / 'models' / configuration / f'seed-{seed}'
                paths.extend(folder / name for name in ('config.json', 'model.pt', 'history.json', 'status.json'))
        paths = list(dict.fromkeys(p.resolve() for p in paths))
        hashes = {str(path): sha(path, deadline) for path in paths}
        result['hashes_before'] = hashes
        checked = []
        for path, value in hashes.items():
            if path in frozen['hashes']:
                if frozen['hashes'][path] != value:
                    raise ValueError('Input differs from old v3 snapshot: ' + path)
                checked.append(path)
        result['old_snapshot_common_bindings_verified'] = checked
        frames = np.load(frame_path, mmap_mode='r', allow_pickle=False)[:16384]
        if len(frames) != 16384 or not np.all(frames['label'] == 0):
            raise ValueError('Required whole benign prefix unavailable')
        saved_residual = np.load(saved_residual_path, mmap_mode='r', allow_pickle=False)
        if saved_residual.dtype != np.float32 or saved_residual.shape[1:] != (9,) or len(saved_residual) < 12800:
            raise ValueError('Saved old-v3 residual shape/dtype/coverage differs')
        vocab = np.load(vocab_path, allow_pickle=False)
        messages = parse(dbc.read_text())
        result.update(capture=row['capture'], source_file=str(frame_path), saved_residual_file=str(saved_residual_path))
        peak_estimate = 0
        for ci, configuration in enumerate(CONFIGURATIONS):
            mode = 'raw' if configuration == 'raw_context' else 'decoded'
            context = configuration != 'decoded_own'
            norm_path = experiment / (mode + '-normalization.json')
            normalization = {int(k): v for k, v in read(norm_path).items()}
            reference_layout = Layout(messages, vocab, mode)
            packed_layout = PackedLayout(messages, vocab, mode)
            tick = time.perf_counter()
            reference = Capture(frames, reference_layout)
            reference_init = time.perf_counter() - tick
            tick = time.perf_counter()
            candidate = StreamingCapture(frames, packed_layout)
            candidate_init = time.perf_counter() - tick
            entries = []; reference_total = 0.; candidate_total = 0.
            for start in STARTS:
                guard(started, destination)
                query = np.arange(start, start + 512, dtype=np.int64)
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                tick = time.perf_counter()
                expected = reference.build(query, normalization, context)
                ref_seconds = time.perf_counter() - tick
                tick = time.perf_counter()
                actual = candidate.build(query, normalization, context)
                packed_seconds = time.perf_counter() - tick
                reference_total += ref_seconds; candidate_total += packed_seconds
                for index, (a, b) in enumerate(zip(expected, actual)):
                    exact_array(a, b, f'{configuration}/{start}/feature{index}')
                x, y, active, codes = actual
                known = (codes > 0) & active.any(1)
                transient = sum(a.nbytes for a in expected + actual) + frames.nbytes + query.nbytes
                # Bound NumPy history/cache temporaries conservatively. Models
                # and checkpoint optimizer payloads are accounted separately.
                transient += 4 * 512 * (packed_layout.width * 16 + packed_layout.slots * 32)
                if transient > LIMIT:
                    raise MemoryError('Feature transient estimate exceeds cap')
                entry = {'source_start_row': start, 'rows': len(query), 'four_arrays_bitwise_equal': True,
                         'reference_cpu_feature_seconds': ref_seconds, 'packed_cpu_feature_seconds': packed_seconds,
                         'known_active_rows': int(known.sum()), 'unknown_rows': int((codes == 0).sum()),
                         'known_no_active_rows': int(((codes > 0) & ~active.any(1)).sum()), 'models': []}
                for si, seed in enumerate(SEEDS):
                    folder = experiment / 'models' / configuration / f'seed-{seed}'
                    config = read(folder / 'config.json')
                    if config['configuration'] != configuration or config['seed'] != seed:
                        raise ValueError('Model configuration/seed identity differs')
                    if config['manifest_sha256'] != hashes[str((experiment / configuration / 'manifest.json').resolve())]:
                        raise ValueError('Model training manifest differs')
                    if read(folder / 'status.json').get('status') != 'complete':
                        raise ValueError('Training status is not complete')
                    for path, value in hashes.items():
                        if path in config['hashes'] and config['hashes'][path] != value:
                            raise ValueError('Checked training source changed: ' + path)
                    checkpoint = torch.load(folder / 'model.pt', map_location=device, weights_only=False)
                    validate_checkpoint(config, checkpoint)
                    if read(folder / 'history.json') != checkpoint['history']:
                        raise ValueError('Standalone/checkpoint training histories differ')
                    model = Predictor(config['input_dim'], config['slots'], config['vocab_size']).to(device)
                    model.load_state_dict(checkpoint['model']); model.eval()
                    model_bytes = sum(t.numel() * t.element_size() for t in model.state_dict().values())
                    # Adam carries two moment tensors, model + checkpoint
                    # duplicate weights, and transferred input staging.
                    batch_estimate = transient + 5 * model_bytes + 2 * (x.nbytes + codes.nbytes + y.nbytes)
                    peak_estimate = max(peak_estimate, batch_estimate)
                    guard(started, destination, batch_estimate)
                    tx = torch.from_numpy(x).to(device); tc = torch.from_numpy(codes).to(device)
                    with torch.no_grad():
                        pred = model(tx, tc)
                    if device.type == 'cuda':
                        torch.cuda.synchronize()
                    error = (pred.cpu().numpy() - y)**2
                    if not np.isfinite(error[active]).all():
                        raise ValueError('Nonfinite active prediction error')
                    # Exact old-v3 float32 NumPy arithmetic, no alternative
                    # masked reduction or changed batch size is permitted.
                    score = np.divide(np.where(active, error, 0).sum(1), active.sum(1),
                                      out=np.full(len(query), np.nan, np.float32), where=known)
                    old_score = np.array(saved_residual[query, ci*3+si], copy=True)
                    if not np.isfinite(old_score[known]).all():
                        raise ValueError('Old v3 residual column is not fully populated on checked known rows')
                    exact_array(score, old_score, f'{configuration}/{seed}/{start}/residual')
                    entry['models'].append({'seed': seed, 'column': ci*3+si, 'rows_bitwise_equal': len(query),
                                            'nan_rows': int(np.isnan(score).sum()),
                                            'residual_sha256': hashlib.sha256(score.tobytes()).hexdigest()})
                    del checkpoint, model, tx, tc, pred, error, score, old_score
                    gc.collect()
                entries.append(entry)
                del expected, actual, x, y, active, codes
            result['configuration_results'].append({'configuration': configuration, 'batches': entries,
                'reference_constructor_seconds': reference_init, 'packed_constructor_seconds': candidate_init,
                'reference_feature_seconds': reference_total, 'packed_feature_seconds': candidate_total,
                'cpu_feature_speedup': reference_total / candidate_total,
                'packed_feature_rows_per_second': 1536 / candidate_total})
            del reference, candidate, reference_layout, packed_layout
            gc.collect()
        result['hashes_after'] = {str(path): sha(path, deadline) for path in paths}
        if result['hashes_before'] != result['hashes_after']:
            raise ValueError('Source changed during qualification')
        result.update(passed=True, feature_batches=9, feature_arrays_bitwise_equal=36,
                      model_batches=27, residual_values_bitwise_equal=13824,
                      estimated_peak_transient_bytes=peak_estimate,
                      final_resources=guard(started, destination),
                      limitations='Three512-row batches from one benign prefix; CPU feature timings exclude constructors, model inference, full capture processing, parsing and IO. Exact parity on checked rows is not complete-capture proof, live throughput or detector improvement. External decoded semantics remain diagnostic-only. No fit/calibration/threshold/model/scientific change.')
    except BaseException:
        result['failure_traceback'] = traceback.format_exc()
        raise
    finally:
        result['wall_seconds'] = time.monotonic() - started
        if claimed:
            ledger = read(ledger_path)
            if ledger.get('owned_numerical_job') == owner:
                ledger['owned_numerical_job'] = None
                ledger['current_phase'] = ('Packed pipeline parity passed; coordinator integration pending review'
                                           if result['passed'] else 'Packed pipeline parity failed; inspect preserved receipt')
                write_json(ledger_path, ledger)
                result['ledger_released'] = True
            else:
                result['ledger_released'] = False
                result['ownership_change_warning'] = 'Different current owner retained; no overwrite performed'
        if acquired:
            if read(lock) == owner:
                lock.unlink()
        with destination.open('x', encoding='utf-8') as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
        print(json.dumps({'passed': result['passed'], 'receipt': str(destination),
                          'wall_seconds': result['wall_seconds']}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment', default=str(DEFAULT))
    p.add_argument('--old-evaluation', default=str(DEFAULT / 'evaluation'))
    p.add_argument('--out', default=str(ROOT / 'PACKED_PIPELINE_PARITY.json'))
    main(p.parse_args())
