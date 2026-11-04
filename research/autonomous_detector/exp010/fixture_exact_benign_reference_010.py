"""Invented exact-reference fixtures, no actual data or automatic execution."""
import math
import struct
from exact_benign_reference_010 import (SortedF64, ReferenceError, build_sorted,
    score, q99_higher, reference_memory_plan)


def _segment(values):
    return SortedF64(b"".join(struct.pack("<d", v) for v in values))


def _reject(call):
    try:
        call()
    except ReferenceError:
        return
    raise AssertionError("Expected explicit reference rejection")


def run(np):
    tests = []
    short = _segment([1.]*63)
    assert score(short, 1., qualified=True)["score"] is None
    reference = _segment([1.]*32+[2.]*16+[3.]*16)
    tied = score(reference, 2., qualified=True)
    assert tied["evidence"] and tied["tail_count"] == 32
    assert tied["score"] == -math.log(33/65)
    assert score(reference, 1., qualified=True)["tail_count"] == 64
    assert score(reference, .5, qualified=True)["score"] == 0.
    above = score(reference, 4., qualified=True)
    assert above["tail_count"] == 0 and above["score"] == -math.log(1/65)
    assert reference.count == 64 and isinstance(reference.data, bytes)
    tests.append("63reject_64pass_exact_ties_below_above")

    for args in (dict(qualified=False), dict(qualified=True, stale=True)):
        invalid = score(reference, 2., **args)
        assert invalid["evidence"] is False and invalid["score"] is None
    for value in (float("nan"), float("inf"), -float("inf"), True, "2"):
        invalid = score(reference, value, qualified=True)
        assert invalid["evidence"] is False and invalid["score"] is None
    assert score(None, 2., qualified=True)["score"] is None
    _reject(lambda: _segment([2., 1.]))
    _reject(lambda: _segment([float("nan")]))
    _reject(lambda: SortedF64(bytearray(8)))
    _reject(lambda: SortedF64(b"x"))
    tests.append("nonfinite_stale_unqualified_never_healthy_zero")

    # Known boundary ranks independently hand-counted.
    for n, expected in ((1, 0), (2, 1), (64, 63), (100, 99), (101, 99), (102, 100), (201, 198)):
        segment = _segment([float(i) for i in range(n)])
        cut = q99_higher(segment)
        assert cut["rank_zero_based"] == expected and cut["cut"] == float(expected)
        assert cut["cut_hex"] == float(expected).hex()
    _reject(lambda: q99_higher(SortedF64(b"")))
    tests.append("exact_integer_q99_higher_boundary_ranks")

    values = np.array([3., 1., float("nan"), 2., 2.], dtype=np.float64)
    qualified = np.array([True, True, False, True, True], dtype=np.bool_)
    original_values = values.tobytes()
    original_mask = qualified.tobytes()
    native = build_sorted(np, values, qualified)
    assert native.data == struct.pack("<4d", 1., 2., 2., 3.)
    assert values.tobytes() == original_values and qualified.tobytes() == original_mask
    # Separate native/bit construction has no mutable sharing, even if data match.
    bit_values = np.array([9., 7., 8., 8.], dtype=np.float64)
    bit = build_sorted(np, bit_values, np.ones(4, dtype=np.bool_))
    assert bit.data != native.data and bit.sha256 != native.sha256
    values[0] = 12345.
    bit_values[0] = 45678.
    assert native.data == struct.pack("<4d", 1., 2., 2., 3.)
    assert bit.data == struct.pack("<4d", 7., 8., 8., 9.)
    _reject(lambda: build_sorted(np, np.array([float("nan")]), np.array([True])))
    _reject(lambda: build_sorted(np, np.array([1.], dtype=np.float32), np.array([True])))
    _reject(lambda: build_sorted(np, np.array([1.]), np.array([1], dtype=np.int64)))
    tests.append("qualified_only_exact_copy_no_mutation_no_arm_sharing")
    assert reference_memory_plan()["one_arm_F64_payload_bytes"] == 282843008
    assert not any(isinstance(v, tuple) for v in vars(native).values())
    tests.append("compact_immutable_segment_memory_arithmetic")
    return dict(schema="can010-exact-reference-invented-fixture-v1", passed=True, tests=tuple(tests),
                scope="Invented exact scoring only; no reference population completeness/roles/domain/window certification")
