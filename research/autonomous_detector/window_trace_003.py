"""Bounded provenance reducer for declared 003 window peaks.

Pure standard library; no model/data I/O. This is not the calibration writer.
Callers provide per-frame B peaks in the persisted float32 score domain. Each
peak is (score, field_code, physical_bit), or None for unavailable evidence.
S0 joint-field physical_bit is -1. Labels, gap validity, thresholds and support
denominators remain the separate window writer's responsibility.
"""
from collections import deque
import math
import struct


ABSENT = (-1, 65535, -1)
MAX_POSITION = (1 << 63) - 1


def checked_peak(value):
    if value is None:
        return None
    if not isinstance(value, tuple) or len(value) != 3:
        raise ValueError('Peak must be a score/field/bit tuple or None')
    score, field, bit = value
    if type(score) is not float or not math.isfinite(score) or score < 0:
        raise ValueError('Finite nonnegative float score required')
    try:
        stored = struct.unpack('<f', struct.pack('<f', score))[0]
    except (OverflowError, struct.error) as error:
        raise ValueError('Finite persisted float32 score required') from error
    if stored != score:
        raise ValueError('Score must already be in persisted float32 domain')
    if type(field) is not int or not 1 <= field <= 65534:
        raise ValueError('Available field code must be 1..65534; zero is padding')
    if type(bit) is not int or not -1 <= bit < 64:
        raise ValueError('Physical bit must be -1 or 0..63')
    return value


def frame_peak(queries):
    """Highest persisted score, then lowest field and physical bit.

    Supported zero evidence wins over absence. Queries are iterable and need
    not be sorted. None entries represent unavailable queries, not negatives.
    """
    winner = None
    for value in queries:
        value = checked_peak(value)
        if value is not None and (winner is None or
                (-value[0], value[1], value[2]) <
                (-winner[0], winner[1], winner[2])):
            winner = value
    return winner


class WindowTrace:
    """Emit original 64-frame/hop32 trace identities with at most64 rows.

    Output includes every geometric window, including those a separate gap
    validator marks invalid. Values are small Python records; callers serialize
    only per-window identities with the frozen int64/uint16/int8 layout.
    """
    def __init__(self, paths):
        if type(paths) is not int or paths not in (6, 18):
            raise ValueError('Exactly6 test or18 calibration B paths required')
        self.paths = paths
        self.next_row = 0
        self.tail = deque(maxlen=64)

    def observe(self, source_row, peaks):
        if type(source_row) is not int or not 0 <= source_row < MAX_POSITION or source_row != self.next_row:
            raise ValueError('Contiguous original source ordinals required')
        if not isinstance(peaks, (tuple, list)) or len(peaks) != self.paths:
            raise ValueError('Exact aligned path count required')
        peaks = tuple(checked_peak(value) for value in peaks)
        self.tail.append((source_row, peaks))
        self.next_row += 1
        if source_row < 63 or (source_row - 63) % 32:
            return None
        result = []
        for path in range(self.paths):
            winner = None
            for row, values in self.tail:
                value = values[path]
                if value is None:
                    continue
                key = (-value[0], row, value[1], value[2])
                if winner is None or key < winner[0]:
                    winner = (key, value[0], (row, value[1], value[2]))
            result.append(dict(score=0.0 if winner is None else winner[1],
                               identity=ABSENT if winner is None else winner[2],
                               available=winner is not None))
        return dict(start=source_row-63, end=source_row, paths=result)

    def export(self):
        # A future restore resumes before observing next_row, hence only63 are
        # needed. Returning copies prevents aliasing a running reducer.
        return dict(schema='can003-window-trace-state-v1', paths=self.paths,
                    next_row=self.next_row,
                    tail=[(row, tuple(values)) for row, values in list(self.tail)[-63:]])

    @classmethod
    def restore(cls, state):
        if not isinstance(state, dict) or set(state) != {'schema','paths','next_row','tail'}:
            raise ValueError('Exact trace state keys required')
        if state['schema'] != 'can003-window-trace-state-v1':
            raise ValueError('Trace schema mismatch')
        obj = cls(state['paths'])
        row = state['next_row']
        tail = state['tail']
        if type(row) is not int or not 0 <= row <= MAX_POSITION or not isinstance(tail, list) or len(tail) != min(row,63):
            raise ValueError('Trace state coverage mismatch')
        for expected, item in zip(range(row-len(tail), row), tail):
            if not isinstance(item, (list,tuple)) or len(item) != 2 or type(item[0]) is not int or item[0] != expected:
                raise ValueError('Trace state ordinals mismatch')
            values = item[1]
            if not isinstance(values,(list,tuple)) or len(values) != obj.paths:
                raise ValueError('Trace state path shape mismatch')
            # JSON converts tuples to lists; normalize only the container, not
            # score/field/bit values, retaining strict scalar validation.
            values = tuple(checked_peak(tuple(v) if isinstance(v,list) else v) for v in values)
            obj.tail.append((expected, values))
        obj.next_row = row
        return obj
