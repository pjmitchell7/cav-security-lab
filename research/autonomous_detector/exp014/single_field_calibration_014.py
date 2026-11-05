"""014 fixed benign calibration arithmetic, without file or execution authority.

The owned caller must authenticate raw sources, labels, geometry, complete
membership and the canonical authority before using these returned cutpoints.
This helper cannot turn supplied arrays into verified calibration evidence.
"""
import struct

ARMS = ('M', 'A', 'F')
CAPTURES = (
    ('ambient_dyno_drive_basic_short', 33237),
    ('ambient_dyno_drive_radio_infotainment', 29150),
)


def need(ok, message):
    if not ok:
        raise ValueError(message)


def higher99_index(n):
    """Zero-based ceil(.99*(n-1)), with no floating-point rank arithmetic."""
    need(type(n) is int and n > 0, 'Nonempty integer calibration population')
    return (99 * (n - 1) + 99) // 100


def derive_calibration_cutpoints(np, captures, check=lambda: None):
    """Pool ALL canonical valid windows, including finite unresolved fallbacks.

    captures is two dictionaries: capture, scores F32[N,3], status U1[N].
    Status is only the three shared unresolved-cause bits; there are no R
    decisions before cuts. Exact input counts are mandatory. Inputs are never
    mutated. Only pooled rank selection is performed, with no cut search.
    """
    need(type(captures) in (tuple, list) and len(captures) == 2,
         'Exactly the original two complete benign calibration captures')
    by_name = {}
    expected = dict(CAPTURES)
    for item in captures:
        check()
        need(type(item) is dict and set(item) == {'capture', 'scores', 'status'},
             'Exact calibration array interface')
        name = item['capture']
        need(type(name) is str and name in expected and name not in by_name,
             'Each original calibration capture exactly once')
        n = expected[name]
        scores, status = item['scores'], item['status']
        need(isinstance(scores, np.ndarray) and scores.dtype == np.float32
             and scores.shape == (n, 3) and np.isfinite(scores).all(),
             'Complete finite represented-F32 score matrix')
        need(isinstance(status, np.ndarray) and status.dtype == np.uint8
             and status.shape == (n,) and np.all(status <= 7),
             'Calibration has unresolved causes only, no resolved-crossing bits')
        by_name[name] = item
    need(set(by_name) == set(expected), 'Both canonical capture names present')
    total = sum(expected.values())
    rank = higher99_index(total)
    reason_patterns = np.zeros(8, dtype=np.int64)
    per_capture = []
    for name, n in CAPTURES:
        status = by_name[name]['status']
        counts = np.bincount(status, minlength=8)
        reason_patterns += counts
        per_capture.append(dict(capture=name, valid_windows=n,
                                unresolved_windows=int(np.count_nonzero(status)),
                                reason_patterns=[int(x) for x in counts]))
    cuts = []
    for a in range(3):
        check()
        # Per-arm copied workspace preserves the saved input score arrays.
        pooled = np.concatenate([by_name[name]['scores'][:, a]
                                 for name, _ in CAPTURES])
        pooled.partition(rank)
        cut = float(pooled[rank])
        # float() widens the chosen F32 exactly; it does not round a new cutoff.
        bits = struct.pack('<f', cut).hex()
        equal = below = above = 0
        for name, _ in CAPTURES:
            values = by_name[name]['scores'][:, a]
            equal += int(np.count_nonzero(values == cut))
            below += int(np.count_nonzero(values < cut))
            above += int(np.count_nonzero(values > cut))
        need(below <= rank < below + equal and below + equal + above == total,
             'Selected exact pooled order statistic and full tie conservation')
        cuts.append(dict(arm=ARMS[a], cut_f32_as_json_float=cut,
                         cut_f32_le_hex=bits, strictly_below=below,
                         equal_to_cut=equal, strictly_above=above))
        del pooled
    check()
    return dict(schema='can014-pure-calibration-cutpoints-v1',
                capture_counts=per_capture, pooled_valid_windows=total,
                zero_based_rank=rank, quantile='higher99_integer_rank',
                reason_patterns=[int(x) for x in reason_patterns],
                unresolved_windows=int(sum(reason_patterns[1:])),
                unresolved_fallback_windows_included=True,
                cuts=cuts, classification_rule='strict score > frozen cut',
                source_membership_verified=False, labels_verified=False,
                calibration_acceptance=False, execution_permission=False,
                goal_complete=False)
