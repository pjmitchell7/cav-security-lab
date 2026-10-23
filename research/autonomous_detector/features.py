"""Lossless field layouts and strictly causal, capture-local prediction features.

Features contain only earlier rows, including when timestamps tie. No labels are
consulted here: split ownership belongs to the training/evaluation caller.
"""
import numpy as np


def _validate(frames):
    required = {'timestamp', 'can_id', 'dlc', 'payload'}
    if frames.dtype.names is None or not required.issubset(frames.dtype.names):
        raise ValueError('Missing frame columns')
    payload, dlc = frames['payload'], frames['dlc']
    if payload.dtype != np.uint8 or payload.shape != (len(frames), 8):
        raise ValueError('Expected padded uint8 payload with shape N by 8')
    if not np.issubdtype(dlc.dtype, np.integer) or np.any((dlc < 0) | (dlc > 8)):
        raise ValueError('Invalid classic-CAN DLC')
    ids = frames['can_id']
    if not np.issubdtype(ids.dtype, np.integer) or np.any((ids < 0) | (ids > 0x1fffffff)):
        raise ValueError('Invalid CAN ID')
    times = frames['timestamp']
    if not np.isfinite(times).all() or np.any(np.diff(times) < 0):
        raise ValueError('Timestamps must be finite and nondecreasing')


class Layout:
    def __init__(self, messages, vocab, mode):
        if mode not in ('raw', 'decoded'):
            raise ValueError('Unknown representation')
        vocab = np.asarray(vocab)
        if vocab.ndim != 1 or not np.issubdtype(vocab.dtype, np.integer):
            raise ValueError('Vocabulary must be an integer vector')
        if np.any((vocab < 0) | (vocab > 0x1fffffff)) or np.any(np.diff(vocab.astype(np.int64)) <= 0):
            raise ValueError('Vocabulary must contain sorted unique CAN IDs')
        self.vocab = vocab.astype(np.int64, copy=True)
        self.mode, self.groups, self.specs = mode, {}, []
        self._fields = {}
        offset = 0
        for ident in self.vocab:
            ident = int(ident)
            signals = list(messages.get(ident, [])) if mode == 'decoded' else []
            fields = [('signal', s) for s in signals]
            covered = np.zeros(8, np.uint8)
            for signal in signals:
                for bit in signal.positions():
                    covered[bit // 8] |= np.uint8(1 << (bit % 8))
            for byte in range(8):
                mask = 255 ^ int(covered[byte])
                if mask:
                    fields.append(('byte', (byte, mask)))
            self._fields[ident] = fields
            self.groups[ident] = np.arange(offset, offset + len(fields), dtype=np.int64)
            for local, (kind, definition) in enumerate(fields):
                spec = {'can_id': ident, 'slot': local, 'global': offset + local, 'kind': kind}
                if kind == 'signal':
                    spec.update(positions=definition.positions(), signed=definition.signed,
                                factor=definition.factor, offset=definition.offset)
                else:
                    spec.update(byte=definition[0], mask=definition[1])
                self.specs.append(spec)
            offset += len(fields)
        self.width = offset
        self.slots = max((len(v) for v in self.groups.values()), default=0)

    def codes(self, ids):
        ids = np.asarray(ids)
        if not len(self.vocab):
            return np.zeros(ids.shape, np.int64)
        pos = np.searchsorted(self.vocab, ids)
        match = (pos < len(self.vocab)) & (self.vocab[np.minimum(pos, len(self.vocab)-1)] == ids)
        return np.where(match, pos + 1, 0).astype(np.int64)

    def decode(self, frames):
        """Return float64 field values and bool masks, preserving wide integers.

        Centering/scaling must precede the model-facing float32 conversion.
        """
        # A subset may be grouped/out of chronological order, so validate payload
        # shape/ranges here without imposing chronological order on this view.
        if frames.dtype.names is None or not {'payload', 'dlc', 'can_id'}.issubset(frames.dtype.names):
            raise ValueError('Missing payload columns')
        p, dlc = frames['payload'], frames['dlc']
        if p.dtype != np.uint8 or p.shape != (len(frames), 8):
            raise ValueError('Expected padded uint8 payload')
        if not np.issubdtype(dlc.dtype, np.integer) or np.any((dlc < 0) | (dlc > 8)):
            raise ValueError('Invalid classic-CAN DLC')
        ids = frames['can_id']
        if not np.issubdtype(ids.dtype, np.integer) or np.any((ids < 0) | (ids > 0x1fffffff)):
            raise ValueError('Invalid CAN ID')
        values = np.zeros((len(frames), self.slots), np.float64)
        active = np.zeros_like(values, bool)
        for ident in np.unique(ids):
            fields = self._fields.get(int(ident), [])
            rows = np.flatnonzero(ids == ident)
            for slot, (kind, definition) in enumerate(fields):
                if kind == 'signal':
                    v, m = definition.decode(p[rows], dlc[rows])
                else:
                    byte, mask = definition
                    v, m = p[rows, byte] & mask, dlc[rows] > byte
                if np.any(~np.isfinite(v[m])):
                    raise ValueError('Nonfinite active decoded field')
                values[rows, slot] = np.where(m, v, 0)
                active[rows, slot] = m
        if not np.isfinite(values).all():
            raise ValueError('Decoded field exceeds float64 range')
        return values, active


class Capture:
    def __init__(self, frames, layout):
        _validate(frames)
        self.frames, self.layout = frames, layout
        self.continuity = np.r_[0, np.cumsum(np.diff(frames['timestamp']) > 1)].astype(np.int64) if len(frames) else np.empty(0, np.int64)
        self.indexes = {int(i): np.flatnonzero(frames['can_id'] == i) for i in np.unique(frames['can_id'])}

    def sample(self, target, cap):
        if not isinstance(cap, (int, np.integer)) or cap < 0:
            raise ValueError('Sample cap must be a nonnegative integer')
        rows = self.indexes.get(int(target), np.empty(0, np.int64))
        if len(rows) <= cap:
            return rows.copy()
        if cap == 0:
            return rows[:0].copy()
        return rows[np.linspace(0, len(rows)-1, cap, dtype=np.int64)]

    def _previous(self, rows, ident, lag=1):
        source = self.indexes.get(int(ident), np.empty(0, np.int64))
        position = np.searchsorted(source, rows, side='left') - lag
        previous = np.full(len(rows), -1, np.int64)
        good = position >= 0
        previous[good] = source[position[good]]
        if np.any(good):
            good[good] &= self.continuity[previous[good]] == self.continuity[rows[good]]
        previous[~good] = -1
        return previous

    def _standard(self, rows, normalization):
        values, mask = self.layout.decode(self.frames[rows])
        ids = self.frames['can_id'][rows]
        for ident in np.unique(ids):
            if int(ident) not in self.layout.groups:
                continue
            if int(ident) not in normalization:
                raise ValueError('Missing training-only normalization for CAN ID')
            norm = normalization[int(ident)]
            mean, scale = np.asarray(norm['mean']), np.asarray(norm['scale'])
            if mean.shape != (self.layout.slots,) or scale.shape != mean.shape or not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
                raise ValueError('Normalization requires finite padded means and positive scales')
            take = ids == ident
            values[take] = np.where(mask[take], (values[take] - mean) / scale, 0)
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite standardized values')
        return values, mask

    def _history(self, rows, previous, normalization):
        values = np.zeros((len(rows), self.layout.slots), np.float32)
        masks = np.zeros_like(values, bool)
        present = previous >= 0
        ages = np.zeros(len(rows), np.float32)
        if present.any():
            values[present], masks[present] = self._standard(previous[present], normalization)
            elapsed = self.frames['timestamp'][rows[present]] - self.frames['timestamp'][previous[present]]
            ages[present] = np.log1p(np.minimum(elapsed, 1)) / np.log(2)
        return values, masks, ages, present

    def build(self, rows, normalization, context: bool):
        rows = np.asarray(rows)
        if rows.ndim != 1 or not np.issubdtype(rows.dtype, np.integer) or np.any((rows < 0) | (rows >= len(self.frames))):
            raise ValueError('Rows must be valid ordinal integers')
        rows = rows.astype(np.int64, copy=False)
        y, mask = self._standard(rows, normalization)
        codes = self.layout.codes(self.frames['can_id'][rows])
        histories = []
        for lag in (1, 2):
            prev = np.full(len(rows), -1, np.int64)
            for ident in np.unique(self.frames['can_id'][rows]):
                take = self.frames['can_id'][rows] == ident
                prev[take] = self._previous(rows[take], ident, lag)
            v, m, age, presence = self._history(rows, prev, normalization)
            histories.extend((v, m.astype(np.float32), age[:, None], presence[:, None].astype(np.float32)))
        if context:
            global_values = np.zeros((len(rows), self.layout.width), np.float32)
            global_masks = np.zeros_like(global_values)
            ages = np.zeros((len(rows), len(self.layout.vocab)), np.float32)
            presence = np.zeros_like(ages)
            for column, ident in enumerate(self.layout.vocab):
                previous = self._previous(rows, ident)
                v, m, a, p = self._history(rows, previous, normalization)
                group = self.layout.groups[int(ident)]
                global_values[:, group] = v[:, :len(group)]
                global_masks[:, group] = m[:, :len(group)]
                ages[:, column], presence[:, column] = a, p
            histories.extend((global_values, global_masks, ages, presence))
        x = np.concatenate(histories, axis=1).astype(np.float32)
        y = y.astype(np.float32)
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError('Standardized features exceed float32 range')
        return x, y, mask, codes
