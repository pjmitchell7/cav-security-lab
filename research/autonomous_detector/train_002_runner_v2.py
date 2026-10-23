"""One owned002 training/pilot phase. No numerical imports before release gates."""
import argparse
import hashlib
import json
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '2'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path
import time
import traceback
from run_owned_audit import numerical_lease, resources
from resource_budget_002 import check_budget

BASE = Path(__file__).resolve().parents[2]
ROOT = BASE/'outputs/detector-engineering/autonomous'
METHOD = ROOT/'EXPERIMENT_BRIEF_002_EFFECTIVE.json'
METHOD_SHA = '696f0a4f63bdc2d3330c6adedaf0f6cd592c17dda5e06036bacbd1f8544a90ee'
EPOCHS, BATCH_ROWS, PILOT_UPDATES = 20, 256, 100


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name+f'.tmp-{os.getpid()}')
    with temp.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def verify_release(path, phase):
    release = read(path)
    if release.get('passed') is not True or phase not in release.get('approved_phases', ()):
        raise ValueError('Independent source release does not approve this phase')
    if release.get('method_sha256') != METHOD_SHA or sha(METHOD) != METHOD_SHA:
        raise ValueError('Effective method differs from accepted freeze')
    sources = release.get('source_hashes', {})
    required = [Path(__file__), Path(__file__).with_name('training_002.py'),
                Path(__file__).with_name('features_002.py'), Path(__file__).with_name('network_002.py'),
                Path(__file__).with_name('native_fields_002.py'), Path(__file__).with_name('decoder.py'),
                Path(__file__).with_name('run_owned_audit.py'), Path(__file__).with_name('resource_budget_002.py')]
    if any(str(p.resolve()) not in sources for p in required):
        raise ValueError('Source release omits a training dependency')
    receipts = release.get('review_receipts', {})
    if not receipts:
        raise ValueError('Independent source review receipts required')
    for name, expected in dict(sources, **receipts).items():
        target = Path(name)
        if not target.is_absolute() or sha(target) != expected.lower():
            raise ValueError('Released source/review hash differs: '+name)
    return release


def verify_cache_binding(manifest, release):
    expected = ROOT/'experiments/002-change-and-conditional-evidence/preparation/PREPARATION.json'
    if manifest != expected.resolve() or release.get('input_hashes', {}).get(str(manifest)) != sha(manifest):
        raise ValueError('Release must bind the exact accepted preparation manifest')
    preparation = read(manifest)
    frozen = read(manifest.parent/'FROZEN.json')
    if not preparation.get('complete') or frozen.get('schema') != 'packed-preparation-inputs-002-v1':
        raise ValueError('Completed accepted preparation lineage required')
    if preparation.get('source_hashes') != frozen.get('hashes'):
        raise ValueError('Preparation input/source lineage differs from its freeze')
    for name, expected_hash in preparation['source_hashes'].items():
        if not Path(name).is_absolute() or sha(name) != expected_hash:
            raise ValueError('Preparation input/source changed: '+name)
    selected = ROOT/read(METHOD)['references']['selected_fit_rows']
    if preparation['source_hashes'].get(str(selected.resolve())) != read(METHOD)['references']['selected_fit_rows_sha256']:
        raise ValueError('Preparation lacks original fixed selected-row lineage')


def verify_pilot_decision(experiment, manifest, release):
    decision_path = experiment/'PILOT_DECISION.json'
    decision = read(decision_path)
    if release.get('input_hashes', {}).get(str(decision_path.resolve())) != sha(decision_path):
        raise ValueError('Formal release must bind the independently accepted pilot decision')
    if decision.get('passed') is not True or decision.get('method_sha256') != METHOD_SHA or decision.get('cache_manifest_sha256') != sha(manifest):
        raise ValueError('A complete accepted train-only resource pilot is required before formal training')
    execution = ('network_002.py', 'features_002.py', 'training_002.py', 'train_002_runner_v2.py',
                 'native_fields_002.py', 'decoder.py', 'run_owned_audit.py', 'resource_budget_002.py')
    for key in execution:
        name = str(Path(__file__).with_name(key).resolve())
        if decision.get('source_hashes', {}).get(name) != release['source_hashes'].get(name):
            raise ValueError('Pilot and formal execution sources differ: '+key)
    evidence = decision.get('evidence_hashes', {})
    reviews = decision.get('independent_review_receipts', {})
    if not reviews:
        raise ValueError('Pilot resource acceptance needs an independent review receipt')
    for name, expected_hash in {**evidence, **reviews}.items():
        if not Path(name).is_absolute() or sha(name) != expected_hash:
            raise ValueError('Pilot evidence/review changed: '+name)
    for channel in ('A', 'B'):
        folder = experiment/'pilot-v2'/channel/'seed-42'
        for name in ('status.json', 'config.json', 'checkpoint.pt'):
            path = folder/name
            if evidence.get(str(path.resolve())) != sha(path):
                raise ValueError('Pilot decision omits actual channel evidence: '+str(path))
        status, config = read(folder/'status.json'), read(folder/'config.json')
        if status.get('status') != 'complete' or status.get('phase') != 'pilot' or status.get('pilot_updates') != PILOT_UPDATES or status.get('formal_model') is not False:
            raise ValueError('Both pilot channels must complete exactly100 optimizer updates')
        if config.get('channel') != channel or config.get('seed') != 42 or config.get('batch_rows') != BATCH_ROWS or config.get('cache_manifest_sha256') != sha(manifest):
            raise ValueError('Pilot execution configuration differs')
        if status.get('checkpoint_sha256') != sha(folder/'checkpoint.pt') or status.get('config_sha256') != sha(folder/'config.json'):
            raise ValueError('Pilot completion is not bound to checkpoint/config')
        for key in execution:
            name = str(Path(__file__).with_name(key).resolve())
            if config.get('source_hashes', {}).get(name) != release['source_hashes'].get(name):
                raise ValueError('Actual pilot numerical source differs: '+key)
    profile = experiment/'pilot-v2/profile-seed-42/PROFILE.json'
    if evidence.get(str(profile.resolve())) != sha(profile) or read(profile).get('complete') is not True:
        raise ValueError('Actual end-to-end inference/reference resource profile required')
    return decision


def resource_receipt(parent, torch=None):
    result = resources(Path(parent))
    result['cumulative_output_budget'] = check_budget(ROOT/'experiments/002-change-and-conditional-evidence')
    if torch is not None and torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        result.update(cuda_free_bytes=int(free), cuda_total_bytes=int(total),
                      cuda_allocated_bytes=int(torch.cuda.memory_allocated()),
                      cuda_peak_allocated_bytes=int(torch.cuda.max_memory_allocated()))
    return result


def checkpoint(path, model, optimizer, epoch, history, config, torch):
    check_budget(ROOT/'experiments/002-change-and-conditional-evidence', planned_extra_bytes=16*1024**2)
    temp = path.with_name(path.name+f'.tmp-{os.getpid()}')
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch,
                    history=history, channel=config['channel'], seed=config['seed'],
                    source_hashes=config['source_hashes'], cache_manifest_sha256=config['cache_manifest_sha256'],
                    config_sha256=sha(path.parent/'config.json')), temp)
    with temp.open('r+b') as stream:
        os.fsync(stream.fileno())
    os.replace(temp, path)


def validate_resume_history(epoch, history):
    if type(epoch) is not int or not 0 <= epoch <= EPOCHS or [r['epoch'] for r in history] != list(range(1, epoch+1)):
        raise ValueError('Checkpoint epoch history is inconsistent')
    # Epoch20 can have a valid checkpoint before final source revalidation/model.pt.
    # Recovery at that boundary performs zero optimizer steps and only finalizes.
    return epoch


def run(args):
    out, manifest = Path(args.out).resolve(), Path(args.cache).resolve()
    experiment = ROOT/'experiments/002-change-and-conditional-evidence'
    expected_parent = experiment/('pilot-v2' if args.pilot else 'models')/args.channel
    if out.parent != expected_parent or out.name != f'seed-{args.seed}':
        raise ValueError('Use the frozen experiment/channel/seed output path')
    if args.seed not in (42, 43, 44) or args.pilot and args.seed != 42:
        raise ValueError('Only declared seeds and seed42 pilot are permitted')
    phase = 'pilot' if args.pilot else 'train'
    started = time.monotonic()
    with numerical_lease(ROOT, f'002-{phase}-{args.channel}-{args.seed}', out=out):
        created = False
        owned_output = False
        try:
            release = verify_release(args.review, phase)
            verify_cache_binding(manifest, release)
            if not args.pilot:
                verify_pilot_decision(experiment, manifest, release)
            if not out.parent.is_dir():
                out.parent.mkdir(parents=True, exist_ok=True)
            resource_receipt(out.parent)
            if args.resume:
                if args.pilot or not out.is_dir() or read(out/'status.json').get('status') == 'complete':
                    raise ValueError('Resume requires an incomplete formal phase')
            else:
                out.mkdir(exist_ok=False)
                created = True
                owned_output = True
            # All numerical modules load after ownership/release/output gates.
            import numpy as np
            import torch
            from features_002 import PackedDataset
            from network_002 import ChangeNetwork, ConditionNetwork, jeffreys_bit_logits
            from training_002 import seed_everything, a_training_loss, b_training_loss
            resource_receipt(out)
            seed_everything(args.seed)
            dataset = PackedDataset(manifest)
            if dataset.rows != 174602 or len(dataset.vocab) != 106:
                raise ValueError('Declared fitting lineage/population differs')
            counts = dataset.counts
            observed = counts['a_observed' if args.channel == 'A' else 'b_observed']
            ones = counts['a_changed' if args.channel == 'A' else 'b_ones']
            base = jeffreys_bit_logits(torch.tensor(ones), torch.tensor(observed))
            model = ChangeNetwork(base, torch.tensor(observed)) if args.channel == 'A' else ConditionNetwork(base, torch.tensor(observed), dataset.layout.width)
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model.to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=1e-5)
            config = dict(schema='can-two-channel-training-v1', channel=args.channel, seed=args.seed,
                epochs=0 if args.pilot else EPOCHS, pilot_steps=PILOT_UPDATES if args.pilot else 0,
                batch_rows=BATCH_ROWS, vocab_size=len(dataset.vocab), field_count=dataset.layout.width,
                method_sha256=METHOD_SHA, cache_manifest=str(manifest), cache_manifest_sha256=sha(manifest),
                source_hashes=release['source_hashes'], release_path=str(Path(args.review).resolve()),
                release_sha256=sha(args.review), parameters=sum(p.numel() for p in model.parameters()),
                precision='float32 network logits/parameters; typed likelihood and normalization scopes declared separately',
                schedule='Adam lr0.001 weight_decay0.00001; finalepoch20; deterministic epoch row permutations',
                pilot_weights_are_not_formal=args.pilot)
            history, first_epoch, updates = [], 0, 0
            if args.resume:
                if read(out/'config.json') != config:
                    raise ValueError('Resume configuration/source/cache identity differs')
                prior = torch.load(out/'checkpoint.pt', map_location=device, weights_only=False)
                if prior['source_hashes'] != config['source_hashes'] or prior['cache_manifest_sha256'] != config['cache_manifest_sha256'] or prior['config_sha256'] != sha(out/'config.json'):
                    raise ValueError('Checkpoint provenance differs')
                if prior['channel'] != args.channel or prior['seed'] != args.seed:
                    raise ValueError('Checkpoint channel/seed differs')
                model.load_state_dict(prior['model'])
                optimizer.load_state_dict(prior['optimizer'])
                first_epoch, history = prior['epoch'], prior['history']
                validate_resume_history(first_epoch, history)
                owned_output = True
                if (out/'FAILURE.json').exists():
                    (out/'FAILURE.json').rename(out/f'FAILURE.prior-{time.time_ns()}.json')
            else:
                atomic_json(out/'config.json', config)
            atomic_json(out/'status.json', dict(status='running', pid=os.getpid(), phase=phase, channel=args.channel,
                seed=args.seed, completed_epoch=first_epoch, started_unix=time.time()))
            initial = resource_receipt(out, torch)
            model.train()
            last = None
            for epoch in range(first_epoch, EPOCHS):
                order = np.random.default_rng(args.seed*1000003+epoch).permutation(dataset.rows)
                epoch_start = time.monotonic()
                row_loss_sum, eligible_rows, eligible_bits, fields, batch_count = 0., 0, 0, 0, 0
                data_seconds, step_seconds = 0., 0.
                for offset in range(0, dataset.rows, BATCH_ROWS):
                    if time.monotonic()-started > 7200:
                        raise RuntimeError('Two-hour owned phase deadline; retain last completed epoch checkpoint')
                    begin = time.monotonic()
                    packed = dataset.batch(order[offset:offset+BATCH_ROWS])
                    planning_bytes = sum(v.nbytes for v in packed.values() if isinstance(v, np.ndarray)) + 512*1024**2
                    if planning_bytes > 2*1024**3:
                        raise RuntimeError('Conservative host working-array planning bound exceeded')
                    data_seconds += time.monotonic()-begin
                    if args.pilot and torch.cuda.is_available():
                        torch.cuda.synchronize()
                    begin = time.monotonic()
                    optimizer.zero_grad(set_to_none=True)
                    result = a_training_loss(model, packed, counts['a_observed']) if args.channel == 'A' else b_training_loss(model, packed, dataset.layout, dataset.qualification, epoch)
                    if result['loss'] is not None:
                        if not torch.isfinite(result['loss']).item():
                            raise ValueError('Nonfinite training loss')
                        result['loss'].backward()
                        optimizer.step()
                        updates += 1
                        row_loss_sum += float(result['loss'].detach().cpu())*result['available_rows']
                        eligible_rows += result['available_rows']
                        eligible_bits += result.get('available_bits', 0)
                        fields += result.get('available_fields', 0)
                    if args.pilot and torch.cuda.is_available():
                        torch.cuda.synchronize()
                    step_seconds += time.monotonic()-begin
                    batch_count += 1
                    if batch_count % 100 == 0:
                        if sum(p.stat().st_size for p in out.rglob('*') if p.is_file()) > 128*1024**2:
                            raise RuntimeError('Per-model phase artifact bound128MiB exceeded')
                        atomic_json(out/'status.json', dict(status='running', pid=os.getpid(), phase=phase,
                            channel=args.channel, seed=args.seed, epoch=epoch+1, completed_epoch=epoch,
                            batches=batch_count, updates_this_phase=updates, row_offset=offset,
                            wall_seconds=time.monotonic()-started, resources=resource_receipt(out, torch)))
                    if args.pilot and updates >= PILOT_UPDATES:
                        break
                if not eligible_rows:
                    raise ValueError('No eligible training observations; no fictional loss or target')
                last = dict(epoch=epoch+1, mean_row_loss=row_loss_sum/eligible_rows, eligible_rows=eligible_rows,
                    available_bits=eligible_bits, available_fields=fields, batches=batch_count,
                    updates_this_phase=updates, wall_seconds=time.monotonic()-epoch_start,
                    cache_batch_seconds=data_seconds, forward_backward_seconds=step_seconds,
                    resources=resource_receipt(out, torch))
                history.append(last)
                atomic_json(out/'history.json', history)
                checkpoint(out/'checkpoint.pt', model, optimizer, epoch+1, history, config, torch)
                print(json.dumps(dict(channel=args.channel, seed=args.seed, pilot=args.pilot, **last)), flush=True)
                if args.pilot:
                    if updates != PILOT_UPDATES:
                        raise ValueError('Pilot did not perform exactly100 optimizer updates')
                    break
            # Reverify immutable source/cache bytes before any completion claim.
            verify_release(args.review, phase)
            if sha(manifest) != config['cache_manifest_sha256']:
                raise ValueError('Fitting manifest changed during training')
            PackedDataset(manifest, verify=True)
            if not args.pilot:
                if len(history) != EPOCHS or history[-1]['epoch'] != EPOCHS:
                    raise ValueError('Formal model did not finish20epochs')
                checkpoint(out/'model.pt', model, optimizer, EPOCHS, history, config, torch)
            receipt = dict(status='complete', pid=os.getpid(), phase=phase, channel=args.channel, seed=args.seed,
                epoch=history[-1]['epoch'], formal_model=not args.pilot, pilot_updates=updates if args.pilot else None,
                wall_seconds=time.monotonic()-started, config_sha256=sha(out/'config.json'),
                checkpoint_sha256=sha(out/('checkpoint.pt' if args.pilot else 'model.pt')),
                cache_manifest_sha256=config['cache_manifest_sha256'], initial_resources=initial,
                final_resources=resource_receipt(out, torch), goal_complete=False)
            atomic_json(out/'status.json', receipt)
            return receipt
        except BaseException:
            if owned_output:
                atomic_json(out/'FAILURE.json', dict(status='incomplete_preserved', pid=os.getpid(),
                    traceback=traceback.format_exc(), wall_seconds=time.monotonic()-started,
                    remaining='Preserve outputs. Reconcile terminal owner and exact failure; only source/hash-bound completed-epoch resume is allowed.'))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('cache', 'out', 'review'):
        parser.add_argument('--'+key, required=True)
    parser.add_argument('--channel', choices=('A', 'B'), required=True)
    parser.add_argument('--seed', type=int, choices=(42, 43, 44), required=True)
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--resume', action='store_true')
    print(json.dumps(run(parser.parse_args()), indent=2))
