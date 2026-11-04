"""Tiny temporary-file checks of authenticated loader boundaries, no CAN data."""
from dataclasses import replace
import hashlib
from pathlib import Path
import tempfile
from coordinate_authenticated_loaders_010 import AuthenticatedLoaders, InputPaths
from coordinate_cache_rows_010 import CACHE_DTYPE
from coordinate_raw_stream_010 import RAW_DTYPE


def reject(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError('Expected source-binding rejection')


def run(np, provider_module):
    with tempfile.TemporaryDirectory(prefix='can010-invented-loaders-') as temp:
        root = Path(temp).resolve()
        inputs = []
        vocabulary = tuple(range(256, 362))
        for ordinal, capture in enumerate(provider_module.FIRST_FIT, 3):
            directory = root / str(ordinal)
            directory.mkdir()
            raw = np.zeros(3, dtype=np.dtype(RAW_DTYPE))
            raw['timestamp'] = (0., .1, .2)
            raw['can_id'] = 256
            raw['dlc'] = 8
            raw['payload'][:, 0] = (1, 2, 3)
            raw['label'] = 255
            raw['dt_bus'] = np.nan
            raw['dt_id'] = np.inf
            cache = np.zeros(2, dtype=np.dtype(CACHE_DTYPE))
            cache['source_row'] = (0, 2)
            cache['capture_code'] = ordinal
            cache['payload'] = raw['payload'][[0, 2]]
            cache['dlc'] = 8
            cache['external_ref'] = -1
            paths = tuple(directory / name for name in ('raw.npy', 'cache.npy', 'times.npy'))
            for path, array in zip(paths, (raw, cache, raw['timestamp'])):
                np.save(path, array, allow_pickle=False)
            hashes = tuple(hashlib.sha256(path.read_bytes()).hexdigest() for path in paths)
            binding = provider_module.CaptureBinding(
                capture, ordinal, 3, *hashes, 2, tuple((q, 2 if q == 256 else 0) for q in vocabulary))
            inputs.append(InputPaths(binding, *paths))
        loaders = AuthenticatedLoaders(np, provider_module, tuple(inputs), vocabulary)
        first = inputs[0].binding
        reject(lambda: loaders.raw(first))
        proof = loaders.authenticate_all()
        assert proof == dict(files=12, complete_hashes_verified=True)
        selected = tuple(loaders.selected(first, 256))
        assert tuple(row.current.source_row for row in selected) == (0, 2)
        assert tuple(row.current.payload[0] for row in selected) == (1, 3)
        reject(lambda: tuple(loaders.selected(first, 999)))
        reject(lambda: loaders.raw(replace(first, raw_sha256='f' * 64)))
        source = loaders.raw(first)
        assert not source.raw.flags.writeable and len(source.raw) == 3
        assert tuple(int(value) for value in source.raw['payload'][:, 0]) == (1, 2, 3)
        reject(lambda: loaders.raw(first))
        reject(loaders.authenticate_all)
        source.close()
        reject(source.close)
        assert loaders.authenticate_all() == proof
        # Only invented temporary bytes are changed. A boundary proof must fail.
        path = inputs[0].raw
        with path.open('r+b') as stream:
            stream.seek(-1, 2)
            old = stream.read(1)
            stream.seek(-1, 2)
            stream.write(bytes((old[0] ^ 1,)))
        reject(loaders.authenticate_all)
        assert not loaders.live
    return dict(passed=True, invented_only=True, temporary_files=12,
                exact_selected_source_rows=2, readonly_raw_rows=3,
                boundary_hashes=True, rejections=7,
                scope='Synthetic file/hash/role/mapping lifecycle only; '
                      'no real source acceptance or numerical model fitting')
