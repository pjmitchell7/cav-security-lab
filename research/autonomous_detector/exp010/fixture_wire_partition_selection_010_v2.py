"""Invented leakage, completeness, coverage and tie checks."""
from dataclasses import replace
from wire_partition_selection_010_v2 import CAPTURES, CLASSES, InnerResult, outer_fold, select_partition


def rejected(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError('Invalid selection evidence accepted')


def run():
    for k in range(7):
        fold = outer_fold(k)
        assert len(fold.fitting) == 4
        assert set(fold.fitting) | {fold.reference, fold.joint_cut, fold.validation} == set(CAPTURES)
        rows = []
        for partition in CLASSES:
            for capture in fold.fitting:
                others = tuple(c for c in fold.fitting if c != capture)
                blocks, prior = (800, 40) if partition == 'BYTE' else (400, 20)
                rows.append(InnerResult(partition, capture, others, others,
                    100, 95, 6400, 6080, blocks, prior, 100., 110., 7., 7.))
        assert select_partition(k, rows)['selected'] == 'BYTE'
        # A spectacular gain on a narrow subset cannot win over full coverage.
        narrow = [replace(r, covered_frames=94, native_nll=7.) if r.partition == 'WORD_BE'
                  else r for r in rows]
        assert select_partition(k, narrow)['selected'] == 'BYTE'
        improved = [replace(r, native_nll=90.) if r.partition == 'WORD_LE' else r for r in rows]
        assert select_partition(k, improved)['selected'] == 'WORD_LE'
        all_bad = [replace(r, covered_frames=94) for r in rows]
        assert select_partition(k, all_bad)['selected'] is None
        rejected(lambda: select_partition(k, rows[:-1]))
        rejected(lambda: select_partition(k, rows+[rows[0]]))
        rejected(lambda: select_partition(k, [replace(rows[0], frames=101)]+rows[1:]))
        rejected(lambda: select_partition(k, rows[:4]+[replace(rows[4], active_bits=6392)]+rows[5:]))
        rejected(lambda: select_partition(k, rows[:4]+[replace(rows[4], prior_blocks=0,
            prior_native_nll=0., prior_bit_nll=0.)]+rows[5:]))
        for change in (dict(heldout=fold.validation),
                       dict(parent_selection=rows[0].parent_selection+(fold.reference,)),
                       dict(prior_bit_nll=8.), dict(native_nll=float('nan')),
                       dict(covered_bits=6401), dict(frames=True),
                       dict(active_blocks=0), dict(covered_frames=100, covered_bits=0)):
            rejected(lambda change=change: select_partition(k, [replace(rows[0], **change)]+rows[1:]))
    return dict(passed=True, invented_only=True, outer_folds=7,
                complete_inner_comparisons=84, actual_stream_provenance_tested=False)

