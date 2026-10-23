"""Single-worker, fitting-only trainer. No validation/test selection is performed."""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '2'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import shutil
import time
import traceback
import numpy as np
import torch
from network import Predictor, masked_mse, seed_everything


GIB = 1024 ** 3


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temp, path)


def resources(out):
    if os.name == 'nt':
        class Memory(ctypes.Structure):
            _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [
                (name, ctypes.c_ulonglong) for name in
                ('totalPhys', 'availPhys', 'totalPageFile', 'availPageFile', 'totalVirtual', 'availVirtual', 'availExtendedVirtual')]
        state = Memory(); state.length = ctypes.sizeof(state)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
            raise RuntimeError('Cannot inspect available RAM')
        available = state.availPhys
    else:
        available = os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
    result = {'ram_available_bytes': int(available), 'disk_available_bytes': shutil.disk_usage(out).free}
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        result.update(cuda_free_bytes=free, cuda_total_bytes=total,
                      cuda_allocated_bytes=torch.cuda.memory_allocated(),
                      cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated())
    if available < 1.5 * GIB or result['disk_available_bytes'] < 8 * GIB:
        raise RuntimeError('Resource guard: requires 1.5 GiB free RAM and 8 GiB free disk')
    return result


def load_inputs(manifest_path):
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('schema') != 'causal-features-v1' or manifest.get('configuration') not in (
            'raw_context', 'decoded_own', 'decoded_context'):
        raise ValueError('Unexpected fitting manifest schema/configuration')
    hashes = {}
    for name, expected in manifest['source_hashes'].items():
        path = Path(name)
        if not path.is_absolute() or sha(path).lower() != expected.lower():
            raise ValueError('Source hash mismatch: ' + name)
        hashes[str(path)] = expected.lower()
    for key in ('x', 'y', 'active', 'id_codes', 'normalization', 'feature_layout'):
        path = Path(manifest[key])
        if not path.is_absolute():
            raise ValueError('Manifest paths must be absolute')
        hashes[str(path)] = sha(path)
    arrays = {key: np.load(manifest[key], mmap_mode='r', allow_pickle=False)
              for key in ('x', 'y', 'active', 'id_codes')}
    x, y, active, codes = (arrays[key] for key in ('x', 'y', 'active', 'id_codes'))
    n = len(x)
    if x.dtype != np.float32 or x.ndim != 2 or y.dtype != np.float32 or y.shape != (n, manifest['slots']):
        raise ValueError('Unexpected feature/target shape or dtype')
    if active.dtype != bool or active.shape != y.shape or codes.dtype != np.int64 or codes.shape != (n,):
        raise ValueError('Unexpected active/ID shape or dtype')
    if not n or not manifest['vocab_size'] > 0:
        raise ValueError('Empty fitting data or vocabulary')
    return manifest, arrays, hashes


def eligible_rows(arrays, vocab_size):
    chunks = []
    for start in range(0, len(arrays['x']), 65536):
        stop = start + 65536
        codes = arrays['id_codes'][start:stop]
        active = arrays['active'][start:stop]
        x, y = arrays['x'][start:stop], arrays['y'][start:stop]
        if np.any((codes < 0) | (codes > vocab_size)) or not np.isfinite(x).all() or not np.isfinite(y[active]).all():
            raise ValueError('Invalid ID code or nonfinite fitting observation')
        chunks.append(np.flatnonzero((codes > 0) & active.any(axis=1)) + start)
    rows = np.concatenate(chunks)
    if not len(rows):
        raise ValueError('No known-ID rows with observed targets')
    return rows


def checkpoint(path, model, optimizer, epoch, history):
    temp = path.with_suffix('.tmp')
    torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                'epoch': epoch, 'history': history}, temp)
    os.replace(temp, path)


def run(args):
    out = Path(args.out).resolve()
    if args.resume:
        if not out.is_dir():
            raise ValueError('Resume output does not exist')
    else:
        out.mkdir(parents=True, exist_ok=False)
    lock = out / 'worker.lock'
    # Never infer a stale worker from a PID. A left-behind lock requires explicit
    # operator reconciliation against the coordinator ledger before removal.
    with lock.open('x', encoding='utf-8') as stream:
        json.dump({'pid': os.getpid(), 'started_unix': time.time()}, stream)
    started = time.monotonic()
    status = {'pid': os.getpid(), 'status': 'starting', 'started_unix': time.time()}
    write_json(out / 'launcher.json', status)
    try:
        manifest_path = Path(args.manifest).resolve()
        manifest, arrays, hashes = load_inputs(manifest_path)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        initial_resources = resources(out)
        # Stream from read-only memmaps even when a GPU cache could fit. This
        # avoids silently taking VRAM from a separately running application.
        config = {'manifest': str(manifest_path), 'manifest_sha256': sha(manifest_path),
                  'configuration': manifest['configuration'], 'hashes': hashes,
                  'seed': args.seed, 'epochs': args.epochs, 'batch': args.batch,
                  'input_dim': arrays['x'].shape[1], 'slots': manifest['slots'],
                  'vocab_size': manifest['vocab_size'], 'device': str(device),
                  'architecture': 'IDembedding16_MLP128ReLU64ReLU',
                  'optimizer': {'name': 'Adam', 'lr': .001, 'weight_decay': .00001},
                  'pilot_steps': args.pilot_steps, 'max_epoch_seconds': args.max_epoch_seconds,
                  'gpu_cache': False, 'threads': 2,
                  'trainer_sha256': sha(Path(__file__)), 'network_sha256': sha(Path(__file__).with_name('network.py'))}
        if args.resume:
            if config != json.loads((out / 'config.json').read_text()):
                raise ValueError('Frozen resume configuration/input hashes differ')
        else:
            write_json(out / 'config.json', config)
            write_json(out / 'initial_resources.json', initial_resources)
        n = len(arrays['x'])
        # Includes two complete row-index arrays and conservative batch staging.
        working_estimate = (32 * n + args.batch * (config['input_dim'] + 3 * config['slots'] + 8) * 16
                            + min(n, 65536) * (config['input_dim'] + 3 * config['slots'] + 8) * 8
                            + 16 * 1024**2)
        if working_estimate > 2 * GIB:
            raise RuntimeError('Host working-array estimate exceeds 2 GiB')
        rows = eligible_rows(arrays, manifest['vocab_size'])
        seed_everything(args.seed)
        model = Predictor(config['input_dim'], config['slots'], config['vocab_size']).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.00001)
        history, completed_epoch = [], 0
        if args.resume:
            saved = torch.load(out / 'partial.pt', map_location=device, weights_only=False)
            model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
            history, completed_epoch = saved['history'], saved['epoch']
            if completed_epoch > args.epochs or (out / 'model.pt').exists() or args.pilot_steps:
                raise ValueError('Cannot resume completed training or pilot')
        status.update(status='running', device=str(device), eligible_rows=len(rows), excluded_fit_rows=n-len(rows),
                      host_working_array_estimate_bytes=working_estimate)
        write_json(out / 'status.json', status)
        for epoch in range(completed_epoch + 1, args.epochs + 1):
            epoch_started = time.monotonic()
            # Epoch-indexed permutations make epoch-boundary resumes exact.
            order = np.random.default_rng(np.random.SeedSequence([args.seed, epoch])).permutation(rows)
            total_loss, total_fields, total_rows, steps = 0., 0, 0, 0
            for offset in range(0, len(order), args.batch):
                index = order[offset:offset+args.batch]
                batch = {key: torch.from_numpy(np.array(value[index], copy=True)).to(device)
                         for key, value in arrays.items()}
                optimizer.zero_grad(set_to_none=True)
                loss, count = masked_mse(model(batch['x'], batch['id_codes']), batch['y'], batch['active'], batch['id_codes'])
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite training loss')
                loss.backward(); optimizer.step()
                total_loss += loss.item() * count; total_fields += count
                total_rows += len(index); steps += 1
                if time.monotonic() - epoch_started > args.max_epoch_seconds:
                    raise RuntimeError('Per-epoch runtime guard exceeded')
                if steps % 256 == 0:
                    resources(out)
                if args.pilot_steps and steps >= args.pilot_steps:
                    break
            if device.type == 'cuda':
                torch.cuda.synchronize()
            duration = time.monotonic() - epoch_started
            entry = {'epoch': epoch, 'masked_mse': total_loss / total_fields, 'observed_fields': total_fields,
                     'rows': total_rows, 'steps': steps, 'wall_seconds': duration,
                     'rows_per_second': total_rows / duration, 'resources': resources(out)}
            history.append(entry)
            write_json(out / 'history.json', history)
            if args.pilot_steps:
                write_json(out / 'pilot.json', dict(entry, estimated_full_epoch_seconds=len(rows)/(total_rows/duration),
                                                   trained_model=False))
                status['status'] = 'pilot_complete'
                break
            checkpoint(out / 'partial.pt', model, optimizer, epoch, history)
            status.update(completed_epoch=epoch, latest_masked_mse=entry['masked_mse'])
            write_json(out / 'status.json', status)
        if not args.pilot_steps:
            checkpoint(out / 'model.pt', model, optimizer, args.epochs, history)
            status['status'] = 'complete'
        status['wall_seconds'] = time.monotonic() - started
        return status
    except BaseException:
        status.update(status='failed', traceback=traceback.format_exc(), wall_seconds=time.monotonic()-started)
        raise
    finally:
        write_json(out / 'status.json', status)
        lock.unlink()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True); p.add_argument('--out', required=True)
    p.add_argument('--seed', type=int, choices=(42, 43, 44), required=True)
    p.add_argument('--epochs', type=int, default=20); p.add_argument('--batch', type=int, choices=(256, 512), default=256)
    p.add_argument('--pilot-steps', type=int, default=0); p.add_argument('--max-epoch-seconds', type=float, default=3600)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    if args.epochs < 1 or args.pilot_steps < 0 or args.max_epoch_seconds <= 0:
        p.error('Epochs/runtime must be positive and pilot steps nonnegative')
    print(json.dumps(run(args), indent=2))
