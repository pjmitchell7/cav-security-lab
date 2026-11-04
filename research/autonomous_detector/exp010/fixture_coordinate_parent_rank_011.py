"""Invented ranking falsifiers, NumPy injected; no files or actual CAN data."""
from coordinate_parent_rank_011 import rank_parent
from wire_coordinate_context_010 import active_fields


def run(np):
    roles = ('a', 'b', 'c')
    target, first, second = active_fields(256, 'BYTE', 8)[:3]
    identities = tuple((capture, row) for capture in roles for row in range(32))
    values = tuple(2 * row + 3 for capture, row in identities)
    # Perfect positive/negative correlations tie exactly. Physical order wins,
    # independently of candidate tuple order. Missingness is separately tested.
    parents = tuple((31 - row, row) for capture, row in identities)
    view = dict(target=target, identities=identities, target_codes=values,
                candidates=(second, first), parent_codes=parents)
    report = rank_parent(np, view, roles)
    assert report['selected_index'] == 1
    assert all(item['association_numerator'] == item['association_denominator'] == 1
               for item in report['reports'])
    missing = dict(view, parent_codes=tuple((a, None) for a, b in parents))
    assert rank_parent(np, missing, roles)['selected_index'] == 0
    assert rank_parent(np, dict(view, target_codes=(7,) * len(values)), roles)[
        'selected_index'] is None
    realzero = dict(view, parent_codes=tuple((0, b) for a, b in parents))
    assert rank_parent(np, realzero, roles)['selected_index'] == 1
    rejects = 0
    for candidate in (dict(view, candidates=(target, first)),
                      dict(view, identities=(('heldout', 0),) + identities[1:]),
                      dict(view, identities=(identities[1], identities[0]) + identities[2:])):
        try:
            rank_parent(np, candidate, roles)
        except ValueError:
            rejects += 1
    assert rejects == 3
    return dict(passed=True, invented_only=True, exact_physical_ties=True,
                missing_not_zero=True, constant_target_null=True,
                provenance_mask_rejections=rejects, actual_data_used=False)
