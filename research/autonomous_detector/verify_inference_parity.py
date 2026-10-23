"""Bounded real fitting-source feature parity; no model predictions or fitting."""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '2'
import hashlib
import json
from pathlib import Path
import numpy as np
from decoder import parse
from features import Layout, Capture
from inference_features import StreamingCapture

BASE = Path(__file__).resolve().parents[2]
ROOT = BASE / 'outputs/detector-engineering/autonomous'
DATA = Path('C:/Users/mitch/Documents/cav-security-lab/data/processed/road-capture-v1')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    destination = ROOT / 'INFERENCE_SOURCE_PARITY.json'
    if destination.exists():
        raise FileExistsError('Preserve existing parity receipt')
    metadata = json.loads((DATA / 'metadata.json').read_text())
    row = next(r for r in metadata['segments'] if r['split'] == 'train')
    # A source prefix retains exact earlier-row semantics for all queried rows.
    frames = np.load(DATA / row['file'], mmap_mode='r')[:16384]
    assert len(frames) >= 4608 and np.all(frames['label'] == 0)
    vocab = np.load(DATA / 'vocabulary.npy')
    dbc = ROOT / 'external_reference/anonymized.dbc'
    messages = parse(dbc.read_text())
    results = []
    bindings = [Path(__file__), Path(__file__).with_name('features.py'),
                Path(__file__).with_name('inference_features.py'),
                Path(__file__).with_name('decoder.py'), dbc, DATA / row['file']]
    for configuration, mode, context in (
            ('raw_context', 'raw', True), ('decoded_own', 'decoded', False),
            ('decoded_context', 'decoded', True)):
        norm_path = ROOT / 'experiments/001-decoded-causal-context' / (mode + '-normalization.json')
        bindings.append(norm_path)
        normalization = {int(k): v for k, v in json.loads(norm_path.read_text()).items()}
        layout = Layout(messages, vocab, mode)
        reference, candidate = Capture(frames, layout), StreamingCapture(frames, layout)
        for start in (0, 4096):
            query = np.arange(start, start + 512)
            expected = reference.build(query, normalization, context)
            actual = candidate.build(query, normalization, context)
            for index, (a, b) in enumerate(zip(expected, actual)):
                assert a.dtype == b.dtype and a.shape == b.shape
                assert np.array_equal(a, b), (configuration, start, index)
            results.append(dict(configuration=configuration, source_start_row=start,
                                rows=512, all_four_outputs_bitwise_equal=True))
    receipt = dict(passed=True, scope='Two512row batches per configuration from first16384source rows of one immutable benign fitting capture; no model, cal or test access',
                   capture=row['capture'], batches=results,
                   hashes={str(p): sha(p) for p in bindings},
                   limits='Fixtures separately cover unsupported, unknown, gaps and42bit precision. This proves checked feature equivalence, not speed or detector improvement.')
    with destination.open('x') as stream:
        json.dump(receipt, stream, indent=2)
    print(json.dumps(dict(passed=True, batches=len(results), receipt=str(destination))))


if __name__ == '__main__':
    main()
