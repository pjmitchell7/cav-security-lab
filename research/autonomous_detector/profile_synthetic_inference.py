"""Tiny CPU-only synthetic execution feasibility probe; never a speed claim."""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '2'
import cProfile
import hashlib
import json
from pathlib import Path
import platform
import pstats
import sys
import time
import traceback
import numpy as np
from decoder import parse
from features import Capture
from inference_features import StreamingCapture
from packed_layout import PackedLayout

BASE = Path(__file__).resolve().parents[2]
ROOT = BASE/'outputs/detector-engineering/autonomous'
EXPERIMENT = ROOT/'experiments/001-decoded-causal-context'
CPU_CAP = 5.
ARRAY_CAP = 64*1024**2


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def profile_call(callback):
    profile = cProfile.Profile(time.process_time)
    wall, cpu = time.perf_counter(), time.process_time()
    value = profile.runcall(callback)
    cpu_seconds, wall_seconds = time.process_time()-cpu, time.perf_counter()-wall
    stats = pstats.Stats(profile)
    rows = [{'file': key[0], 'line': key[1], 'function': key[2], 'calls': item[1],
             'exclusive_cpu_seconds': item[2], 'cumulative_cpu_seconds': item[3]}
            for key, item in stats.stats.items()]
    rows.sort(key=lambda row: row['cumulative_cpu_seconds'], reverse=True)
    return value, {'cpu_seconds': cpu_seconds, 'wall_seconds': wall_seconds, 'profile_rows': rows}


def cumulative(profile, filename, function):
    return sum(r['cumulative_cpu_seconds'] for r in profile['profile_rows']
               if Path(r['file']).name == filename and r['function'] == function)


def main():
    out = ROOT/'SYNTHETIC_INFERENCE_MICROPROFILE.json'
    if out.exists():
        raise FileExistsError('Preserve prior probe receipt; no repeated automatic measurements')
    cpu_started, wall_started = time.process_time(), time.perf_counter()
    result = {'schema': 'synthetic-inference-microprofile-v1', 'pid': os.getpid(), 'status': 'starting',
        'scope': 'Synthetic CPU-only engineering feasibility; no captured array/model/inference outcomes',
        'limits': {'cpu_seconds': CPU_CAP, 'array_bytes': ARRAY_CAP, 'frames': 2048, 'query_rows': 512},
        'hardware': {'platform': platform.platform(), 'machine': platform.machine(),
                     'processor': platform.processor(), 'processor_identifier': os.environ.get('PROCESSOR_IDENTIFIER'),
                     'logical_cpu_count': os.cpu_count()},
        'runtime': {'python': sys.version, 'numpy': np.__version__,
                    'thread_environment': {k: os.environ.get(k) for k in
                        ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')}},
        'stages': {}}
    def budget():
        used = time.process_time()-cpu_started
        if used >= CPU_CAP:
            raise TimeoutError('Five-second process-CPU probe budget reached; no next stage launched')
        return used
    try:
        source_paths = [Path(__file__), Path(__file__).with_name('features.py'),
            Path(__file__).with_name('inference_features.py'), Path(__file__).with_name('packed_layout.py'),
            Path(__file__).with_name('decoder.py'), ROOT/'external_reference/anonymized.dbc',
            EXPERIMENT/'decoded-layout.json']
        result['source_hashes_before'] = {str(p.resolve()): sha(p) for p in source_paths}
        meta = json.loads((EXPERIMENT/'decoded-layout.json').read_text())
        vocabulary = np.array(meta['vocab'], dtype=np.int64)
        if len(vocabulary) != 106:
            raise ValueError('Expected106knownIDs in source layout metadata')
        messages = parse((ROOT/'external_reference/anonymized.dbc').read_text())
        layout = PackedLayout(messages, vocabulary, 'decoded')
        if layout.specs != meta['specs']:
            raise ValueError('Synthetic source layout differs from fixed representation metadata')
        dtype = np.dtype([('timestamp', np.float64), ('can_id', np.int64),
                          ('dlc', np.uint8), ('payload', np.uint8, (8,))])
        frames = np.zeros(2048, dtype=dtype)
        frames['timestamp'] = np.arange(2048, dtype=np.float64)*.0001
        frames['can_id'] = vocabulary[np.arange(2048)%106]
        frames['dlc'] = 8
        # Deterministic mathematical fixture, not bytes copied from a capture.
        frames['payload'] = ((np.arange(2048)[:, None]*17+np.arange(8)[None, :]*29)%256).astype(np.uint8)
        normalization = {int(ident): {'mean': [0.]*layout.slots, 'scale': [1.]*layout.slots}
                         for ident in vocabulary}
        query = np.arange(1536, 2048, dtype=np.int64)
        # Conservative largest-context temporary estimate: three complete
        # feature outputs, history/cache values and ID/source-index staging.
        context_width = 4*layout.slots+4+2*layout.width+2*len(vocabulary)
        estimated_arrays = (frames.nbytes+query.nbytes+3*512*(context_width+layout.slots)*8
                            +8*len(frames)*layout.slots*9+512*len(vocabulary)*16)
        if estimated_arrays > ARRAY_CAP:
            raise MemoryError('Conservative synthetic temporary estimate exceeds64MiB')
        result['estimated_peak_array_bytes'] = estimated_arrays
        result['synthetic_geometry'] = {'layout_width': layout.width, 'slots': layout.slots,
                                       'known_ids': len(vocabulary), 'query_start': int(query[0]),
                                       'normalization': 'Zero means/unit scales for every padded field; no fit or source norms used'}
        budget()
        decoded, decode_profile = profile_call(lambda: layout.decode(frames))
        result['stages']['standalone_decode'] = dict(decode_profile, rows=len(frames),
            output_bytes=sum(a.nbytes for a in decoded))
        del decoded
        for name, context in (('decoded_own', False), ('decoded_context', True)):
            budget()
            capture = StreamingCapture(frames, layout)
            arrays, profile = profile_call(lambda: capture.build(query, normalization, context))
            decode = cumulative(profile, 'packed_layout.py', 'decode')
            base_standard = cumulative(profile, 'features.py', '_standard')
            cached_standard = cumulative(profile, 'inference_features.py', '_standard')
            previous = cumulative(profile, 'features.py', '_previous')
            history = cumulative(profile, 'features.py', '_history')
            total = cumulative(profile, 'inference_features.py', 'build')
            components = {'grouped_packed_decode': decode,
                'base_per_id_normalization_excluding_decode': max(0., base_standard-decode),
                'causal_previous_lookup': previous,
                'cached_standard_lookup': cached_standard,
                'history_values_masks_ages_excluding_cached_lookup': max(0., history-cached_standard),
                'remaining_cache_planning_and_feature_assembly': max(0., total-base_standard-previous-history)}
            component_total = sum(components.values())
            profile.update(rows=len(query), input_feature_shape=list(arrays[0].shape),
                output_array_bytes=sum(a.nbytes for a in arrays),
                approximated_disjoint_cpu_components=components,
                approximated_component_fractions={k: v/component_total if component_total else None for k, v in components.items()},
                component_method='Subtract nestedcProfile cumulative calls; exclusive decomposition assumes cached_standard doesnot reenterbase_standard, as this fullypopulated syntheticcache path doesnot. Remainder includescacheplanning, grouping, loopdispatch, assembly andprofileoverhead.',
                all_outputs_finite=bool(np.isfinite(arrays[0]).all() and np.isfinite(arrays[1]).all()))
            result['stages'][name] = profile
            del capture, arrays
        result['source_hashes_after'] = {str(p.resolve()): sha(p) for p in source_paths}
        if result['source_hashes_before'] != result['source_hashes_after']:
            raise ValueError('Imported/source metadata changed during probe')
        budget()
        result['status'] = 'bounded_synthetic_profile_complete'
        result['interpretation_policy'] = 'Only propose a separatefuture mixed-ID table prototype if metadata/normalization/decode categories plausiblyoffer material attainable savings. Nooptimization selectedfrom syntheticratiosalone; requirefuturebitwise actualprefix parity beforeintegration. Currentv5worker/source untouched.'
        result['limitations'] = ['SyntheticuniformIDs/DLC8 and arbitrarybytes differfrom realIDmix, fieldvalues, gaps and missinghistory.',
            'cProfile processCPU timing includes instrumentation overhead and excludes imports beforemain; no fullcapture or activemodel throughput claim.',
            'Simple finite normalization is deliberately not learned; no training/calibration/model/prediction/scoring access.',
            'No activeworker, numericalledger, pinnedsource or sourcearrays were changed.']
    except BaseException:
        result.update(status='probe_stopped_preserved', failure_traceback=traceback.format_exc())
        raise
    finally:
        result['process_cpu_seconds'] = time.process_time()-cpu_started
        result['wall_seconds'] = time.perf_counter()-wall_started
        result['torch_imported'] = 'torch' in sys.modules
        with out.open('x', encoding='utf-8') as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
        print(json.dumps({'status': result['status'], 'cpu_seconds': result['process_cpu_seconds'],
                          'receipt': str(out)}), flush=True)


if __name__ == '__main__':
    main()
