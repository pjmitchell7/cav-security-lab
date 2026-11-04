"""Exact EXP010 benign reference mechanics; no data I/O or numerical import.

One immutable little-endian F64 byte segment per head/arm. Owner must supply ALL
qualified examples and authenticate roles/head identities; finite scores do not.
"""
from dataclasses import dataclass, field
import hashlib
import math
import struct


class ReferenceError(ValueError):
    pass


def _need(condition, message):
    if not condition:
        raise ReferenceError(message)


@dataclass(frozen=True)
class SortedF64:
    """Immutable exact sorted segment; no Python-float tuple stored."""
    data: bytes = field(repr=False)
    count: int = field(init=False)
    sha256: str = field(init=False)

    def __post_init__(self):
        _need(type(self.data) is bytes and len(self.data) % 8 == 0, "immutable whole little-endian F64 segment")
        previous = -math.inf
        for (value,) in struct.iter_unpack("<d", self.data):
            _need(math.isfinite(value) and value >= previous, "finite nondecreasing exact reference")
            previous = value
        object.__setattr__(self, "count", len(self.data)//8)
        object.__setattr__(self, "sha256", hashlib.sha256(self.data).hexdigest())

    def at(self, index):
        _need(type(index) is int and 0 <= index < self.count, "reference index")
        return struct.unpack_from("<d", self.data, index*8)[0]


def build_sorted(np, values, qualified):
    """Build ONE head/arm at a time. Caller injects NumPy; inputs unchanged.

    Peak construction: source arrays + boolean index + selected F64 array + immutable
    segment for this head, not Python objects for an entire arm. Owner streams heads.
    """
    original = np.asarray(values)
    mask = np.asarray(qualified)
    _need(original.ndim == 1 and original.dtype == np.dtype("float64"), "exact F64 one-dimensional values")
    _need(mask.ndim == 1 and mask.dtype == np.dtype("bool") and len(mask) == len(original), "explicit same-length qualification mask")
    selected = np.array(original[mask], dtype="<f8", copy=True)
    _need(bool(np.all(np.isfinite(selected))), "qualified nonfinite NLL cannot silently disappear")
    selected.sort(kind="quicksort")
    return SortedF64(selected.tobytes(order="C"))


def _unqualified(reason):
    return dict(evidence=False, reasons=(reason,), score=None, tail_count=None, reference_count=None)


def score(reference, nll, *, qualified, stale=False):
    """Exact upper tail incl equality. Qualification/provenance remain external."""
    _need(type(qualified) is bool and type(stale) is bool, "explicit qualification/staleness booleans")
    if not qualified:
        return _unqualified("UNQUALIFIED_HEAD_OR_OBSERVATION")
    if stale:
        return _unqualified("STALE_REFERENCE_OR_CONTEXT")
    if not isinstance(reference, SortedF64):
        return _unqualified("MISSING_REFERENCE")
    if reference.count < 64:
        return _unqualified("FEWER_THAN_64_QUALIFIED_REFERENCES")
    if type(nll) not in (int, float) or not math.isfinite(nll):
        return _unqualified("NONFINITE_OR_INVALID_CURRENT_NLL")
    # lower_bound gives first ref >= x, preserving every tied reference.
    low, high = 0, reference.count
    while low < high:
        mid = (low+high)//2
        if reference.at(mid) < nll:
            low = mid+1
        else:
            high = mid
    count = reference.count-low
    value = -math.log((1+count)/(reference.count+1))
    return dict(evidence=True, reasons=(), score=value, tail_count=count,
                reference_count=reference.count, reference_sha256=reference.sha256,
                scope="External head/context/role qualification required; empirical-tail mechanics only")


def q99_higher(sorted_valid_scores):
    """Exact zero-based ceil(99*(n-1)/100), no floating quantile arithmetic.

    Owner supplies ALL valid geometric windows including warned windows, separately
    per arm. This function authenticates neither completeness nor window geometry.
    """
    _need(isinstance(sorted_valid_scores, SortedF64) and sorted_valid_scores.count > 0, "nonempty exact sorted valid-window scores")
    n = sorted_valid_scores.count
    rank = (99*(n-1)+99)//100
    value = sorted_valid_scores.at(rank)
    return dict(cut=value, cut_hex=value.hex(), rank_zero_based=rank,
                population=n, sorted_scores_sha256=sorted_valid_scores.sha256,
                rule="strict_score_greater_than_cut_OR_warning")


def reference_memory_plan(max_frames=4419422, heads_per_frame=8):
    _need(type(max_frames) is int and max_frames >= 0 and type(heads_per_frame) is int and heads_per_frame > 0, "positive explicit geometry")
    return dict(one_arm_F64_payload_bytes=max_frames*heads_per_frame*8,
                default_282843008_bound=(max_frames == 4419422 and heads_per_frame == 8),
                representation="immutable little-endian F64 sorted segments, one head per construction",
                owner_obligation="Bound all source buffers/selection temporaries/current head plus resident arm; sequentially release arms if required. No whole-cohort Python float tuples.",
                provenance="Memory arithmetic only, not actual resource admission")
