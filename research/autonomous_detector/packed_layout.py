"""Reference-equivalent packed classic-CAN decoding for inference.

This changes execution only: Layout field order, anonymity, residual masks,
float64 arithmetic and DLC validity rules remain those of the reference.
"""
import numpy as np
from features import Layout


class PackedLayout(Layout):
    def __init__(self, messages, vocab, mode):
        super().__init__(messages, vocab, mode)
        self._plans = {}
        for ident, fields in self._fields.items():
            plans = []
            for little in (True, False):
                selected = [(slot, s) for slot, (kind, s) in enumerate(fields)
                            if kind == 'signal' and s.little == little]
                if not selected:
                    continue
                slots, signals = zip(*selected)
                shifts = [s.start if little else 56-8*(s.start//8)+(s.start%8)-s.width+1 for s in signals]
                plans.append(dict(little=little, slots=np.asarray(slots),
                    shifts=np.asarray(shifts, np.uint64),
                    masks=np.asarray([(1 << s.width)-1 for s in signals], np.uint64),
                    signbits=np.asarray([1 << (s.width-1) if s.signed else 0 for s in signals], np.uint64),
                    signed=np.asarray([s.signed for s in signals]),
                    modulus=np.asarray([float(2**s.width) for s in signals]),
                    factor=np.asarray([s.factor for s in signals]),
                    offset=np.asarray([s.offset for s in signals]),
                    required=np.asarray([max(s.positions())//8+1 for s in signals])))
            residual = [(slot, d) for slot, (kind, d) in enumerate(fields) if kind == 'byte']
            self._plans[ident] = (plans,
                np.asarray([slot for slot, _ in residual], np.int64),
                np.asarray([d[0] for _, d in residual], np.int64),
                np.asarray([d[1] for _, d in residual], np.uint8))

    def decode(self, frames):
        if frames.dtype.names is None or not {'payload', 'dlc', 'can_id'}.issubset(frames.dtype.names):
            raise ValueError('Missing payload columns')
        payload, dlc, ids = frames['payload'], frames['dlc'], frames['can_id']
        if payload.dtype != np.uint8 or payload.shape != (len(frames), 8):
            raise ValueError('Expected padded uint8 payload')
        if not np.issubdtype(dlc.dtype, np.integer) or np.any((dlc < 0) | (dlc > 8)):
            raise ValueError('Invalid classic-CAN DLC')
        if not np.issubdtype(ids.dtype, np.integer) or np.any((ids < 0) | (ids > 0x1fffffff)):
            raise ValueError('Invalid CAN ID')
        values = np.zeros((len(frames), self.slots), np.float64)
        active = np.zeros_like(values, bool)
        for ident in np.unique(ids):
            plan = self._plans.get(int(ident))
            if plan is None:
                continue
            rows = np.flatnonzero(ids == ident)
            p = np.ascontiguousarray(payload[rows])
            lengths = dlc[rows, None]
            signals, slots, byte, mask = plan
            for s in signals:
                dtype = '<u8' if s['little'] else '>u8'
                words = p.view(dtype).reshape(-1).astype(np.uint64, copy=False)
                integer = (words[:, None] >> s['shifts']) & s['masks']
                result = integer.astype(np.float64)
                negative = ((integer & s['signbits']) != 0) & s['signed']
                result = np.where(negative, result-s['modulus'], result)
                result = result*s['factor'] + s['offset']
                valid = lengths >= s['required']
                if np.any(~np.isfinite(result[valid])):
                    raise ValueError('Nonfinite active decoded field')
                values[np.ix_(rows, s['slots'])] = np.where(valid, result, 0)
                active[np.ix_(rows, s['slots'])] = valid
            if len(slots):
                valid = lengths > byte
                values[np.ix_(rows, slots)] = np.where(valid, p[:, byte] & mask, 0)
                active[np.ix_(rows, slots)] = valid
        if not np.isfinite(values).all():
            raise ValueError('Decoded field exceeds float64 range')
        return values, active
