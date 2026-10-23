"""Bounded batch-local decoding cache for reference-equivalent inference.

The original Capture owns feature order, causal lookup, masking, normalization,
and float32 conversion. This subclass only deduplicates decoding/normalization
of source rows within one build call. It retains no decoded capture-wide cache.
Instances are deliberately not reentrant or thread-safe; use one per worker.
"""
import numpy as np
from features import Capture


class StreamingCapture(Capture):
    MAX_BATCH = 512

    def build(self, rows, normalization, context: bool):
        rows = np.asarray(rows)
        if rows.ndim != 1 or not np.issubdtype(rows.dtype, np.integer) or np.any((rows < 0) | (rows >= len(self.frames))):
            raise ValueError('Rows must be valid ordinal integers')
        if len(rows) > self.MAX_BATCH:
            raise ValueError('Streaming inference batches must contain at most 512 rows')
        if getattr(self, '_batch_cache', None) is not None:
            raise RuntimeError('StreamingCapture.build is not reentrant')
        rows = rows.astype(np.int64, copy=False)
        sources = [rows]
        ids = self.frames['can_id'][rows]
        for ident in np.unique(ids):
            take = ids == ident
            for lag in (1, 2):
                previous = self._previous(rows[take], ident, lag)
                sources.append(previous[previous >= 0])
        if context:
            for ident in self.layout.vocab:
                previous = self._previous(rows, ident)
                sources.append(previous[previous >= 0])
        unique = np.unique(np.concatenate(sources))
        # Explicit base dispatch prevents recursion. Float64 centering/scaling
        # occurs once and remains identical to the pinned reference operation.
        values, masks = Capture._standard(self, unique, normalization)
        self._batch_cache = (unique, values, masks, normalization)
        try:
            return super().build(rows, normalization, context)
        finally:
            self._batch_cache = None

    def _standard(self, rows, normalization):
        cache = getattr(self, '_batch_cache', None)
        if cache is None:
            return super()._standard(rows, normalization)
        unique, values, masks, expected_normalization = cache
        if normalization is not expected_normalization:
            raise RuntimeError('Normalization changed inside a cached batch')
        rows = np.asarray(rows)
        positions = np.searchsorted(unique, rows)
        if np.any(positions >= len(unique)):
            raise RuntimeError('Requested source row absent from batch cache')
        if np.any(unique[positions] != rows):
            raise RuntimeError('Requested source row absent from batch cache')
        # Advanced indexing returns independent arrays, matching reference
        # ownership even if a future caller mutates its returned values.
        return values[positions], masks[positions]
