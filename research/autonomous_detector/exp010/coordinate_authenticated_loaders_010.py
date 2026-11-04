"""Owned read-only input adapters; no execution or role authority on import.

The owner binds canonical captures and paths from authenticated inventories and
calls authenticate_all both before and after a phase. Per-open metadata checks
complement, but do not replace, those complete SHA256 passes. Source labels and
precomputed deltas are never used as features by these adapters.
"""
from dataclasses import dataclass
import hashlib
from pathlib import Path
from coordinate_cache_rows_010 import array_header, iter_query_snapshots
from coordinate_raw_stream_010 import RAW_DTYPE


def need(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class InputPaths:
    binding: object
    raw: Path
    cache: Path
    times: Path


def _fingerprint(path):
    need(type(path) is Path or isinstance(path, Path), 'Explicit input Path')
    need(path.is_absolute() and path.resolve() == path, 'Resolved absolute input')
    for component in (path, *path.parents):
        stat = component.lstat()
        need(not component.is_symlink() and not getattr(stat, 'st_file_attributes', 0) & 0x400,
             'No symlink or reparse input component')
    stat = path.stat()
    need(path.is_file(), 'Regular immutable input')
    return stat.st_size, stat.st_mtime_ns, stat.st_dev, stat.st_ino


class AuthenticatedLoaders:
    def __init__(self, np, provider_module, inputs, vocabulary, *, check=lambda: None):
        need(type(inputs) is tuple and inputs, 'Explicit immutable input bindings')
        need(tuple(item.binding.capture for item in inputs) == provider_module.FIRST_FIT,
             'Only canonical first-fold fitting captures')
        need(len({path for item in inputs for path in (item.raw, item.cache, item.times)})
             == 3 * len(inputs), 'Distinct raw/cache/time input paths')
        self.np, self.provider_module = np, provider_module
        self.inputs = {item.binding.capture: item for item in inputs}
        self.vocabulary, self.check = tuple(vocabulary), check
        self.fingerprints, self.live = {}, {}

    def authenticate_all(self):
        """Complete source-byte proof. No numerical source values are decoded."""
        need(not self.live, 'Close all raw mappings before boundary authentication')
        fingerprints = {}
        for item in self.inputs.values():
            for path, expected in ((item.raw, item.binding.raw_sha256),
                                   (item.cache, item.binding.cache_sha256),
                                   (item.times, item.binding.times_sha256)):
                self.check()
                before = _fingerprint(path)
                digest = hashlib.sha256()
                with path.open('rb') as stream:
                    while True:
                        self.check()
                        block = stream.read(1024 * 1024)
                        if not block:
                            break
                        digest.update(block)
                need(digest.hexdigest() == expected and _fingerprint(path) == before,
                     'Complete unchanged immutable input hash')
                if self.fingerprints:
                    need(before == self.fingerprints[path], 'Same source identity across phase')
                fingerprints[path] = before
        self.fingerprints = fingerprints
        return dict(files=len(fingerprints), complete_hashes_verified=True)

    def _bound(self, binding):
        need(binding.capture in self.inputs and
             binding == self.inputs[binding.capture].binding,
             'Exact owner-bound capture inventory')
        item = self.inputs[binding.capture]
        need(bool(self.fingerprints), 'Owner must authenticate all bytes before loading')
        for path in (item.raw, item.cache, item.times):
            need(_fingerprint(path) == self.fingerprints[path], 'Authenticated metadata unchanged')
        return item

    def selected(self, binding, query):
        item = self._bound(binding)
        need(query in self.vocabulary, 'Known exact selected query')
        yield from iter_query_snapshots(
            item.cache, item.times, capture=binding.capture,
            capture_code=binding.ordinal, vocabulary=self.vocabulary,
            selected_rows=binding.selected_rows, raw_rows=binding.raw_rows,
            query_code=self.vocabulary.index(query), check=self.check)
        self._bound(binding)

    def raw(self, binding):
        item = self._bound(binding)
        need(binding.capture not in self.live, 'At most one raw mapping per capture')
        with item.raw.open('rb') as stream:
            offset = array_header(stream, RAW_DTYPE, (binding.raw_rows,), 30)
        raw = self.np.memmap(item.raw, dtype=self.np.dtype(RAW_DTYPE), mode='r',
                             offset=offset, shape=(binding.raw_rows,), order='C')
        need(not raw.flags.writeable, 'Read-only original raw bytes')
        self.live[binding.capture] = raw

        def close():
            need(self.live.get(binding.capture) is raw, 'Exact live mapping closed once')
            raw._mmap.close()
            del self.live[binding.capture]
            self._bound(binding)

        return self.provider_module.RawCapture(binding.capture, binding.raw_sha256, raw, close)
