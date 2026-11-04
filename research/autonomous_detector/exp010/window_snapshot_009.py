"""One-arm adapter over the preserved 007 source-window kernel.

No I/O, numerical runtime import, fitting or execution authority. The owned
caller binds its qualified NumPy. A duplicated temporary column is an exact
wire adapter, never another model or an independently chosen detector arm.
The preserved kernel retains original 64-frame/hop-32/gap>1s geometry.
"""
import window_absolute_007 as original

np = None
ARM_FIELDS = ('score', 'warning', 'no_evidence', 'peak_bit')
FRAME_FIELDS = ('timestamp', *ARM_FIELDS)


def need(ok, message):
    if not ok:
        raise ValueError(message)


def configure(numpy):
    """Bind only inside an authorized numerical owner."""
    global np
    np = numpy
    original.np = numpy


def validate_state(state, next_row):
    need(np is not None and original.np is np, 'One bound numerical runtime')
    original.validate(state, next_row)
    for key in ARM_FIELDS:
        need(np.array_equal(state[key][:, 0], state[key][:, 1]),
             'Identical temporary wire columns: ' + key)
    need(np.all(state['warning'][state['no_evidence']]),
         'Absent evidence is never a quiet healthy placeholder')
    return state


def bridge(frame, start, state=None):
    """Consume every source row and return one-arm windows plus <=63 carry rows.

    Scores stay F64. All warnings supplied by the frozen frame/support policy
    are retained; absence of any usable score adds a mandatory warning. Unknown
    and other support categories belong to that frame policy, not this adapter.
    Windows keep every geometric slot and its validity. They are not filtered
    by labels, score availability, warnings, or support.
    """
    need(np is not None and original.np is np, 'One bound numerical runtime')
    need(set(frame) == set(FRAME_FIELDS), 'Exact single-arm frame fields')
    need(type(start) is int and start >= 0, 'Absolute source start')
    expected = dict(timestamp=np.dtype('float64'), score=np.dtype('float64'),
                    warning=np.dtype('bool'), no_evidence=np.dtype('bool'),
                    peak_bit=np.dtype('int16'))
    current = {key: np.asarray(frame[key]) for key in FRAME_FIELDS}
    count = len(current['timestamp'])
    for key, value in current.items():
        need(value.shape == (count,) and value.dtype == expected[key],
             'Exact single-arm scalar row geometry: ' + key)
    # Never mutate caller-owned warning arrays.
    current['warning'] = current['warning'] | current['no_evidence']
    dual = {'timestamp': current['timestamp']}
    for key in ARM_FIELDS:
        dual[key] = np.repeat(current[key][:, None], 2, axis=1)
    if state is not None:
        validate_state(state, start)
    windows, retained = original.bridge(dual, start, state)
    validate_state(retained, start + count)
    out = {}
    for key, value in windows.items():
        if key in (*ARM_FIELDS, 'peak_row'):
            need(np.array_equal(value[:, 0], value[:, 1]),
                 'Identical adapted output columns: ' + key)
            out[key] = value[:, 0].copy()
        else:
            out[key] = value
    need(np.all(out['warning'][out['no_evidence']]),
         'No-evidence windows remain mandatory warnings')
    return out, retained
