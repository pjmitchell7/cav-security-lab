"""Fitting-only global coordinate choice. This is not an evaluation acceptance."""
from dataclasses import dataclass, asdict
import math

CAPTURES = (
    'ambient_dyno_drive_basic_long',
    'ambient_dyno_drive_extended_long',
    'ambient_dyno_drive_extended_short',
    'ambient_dyno_drive_winter',
    'ambient_dyno_exercise_all_bits',
    'ambient_dyno_idle_radio_infotainment',
    'ambient_dyno_reverse',
)
CLASSES = ('BYTE', 'WORD_LE', 'WORD_BE')


def need(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class Fold:
    index: int
    fitting: tuple
    reference: str
    joint_cut: str
    validation: str


def outer_fold(index):
    need(type(index) is int and 0 <= index < 7, 'Original seven-fold index')
    validation = CAPTURES[index]
    joint_cut = CAPTURES[(index + 1) % 7]
    reference = CAPTURES[(index + 2) % 7]
    fitting = tuple(c for c in CAPTURES if c not in (validation, joint_cut, reference))
    return Fold(index, fitting, reference, joint_cut, validation)


@dataclass(frozen=True)
class InnerResult:
    partition: str
    heldout: str
    model_fitting: tuple
    parent_selection: tuple
    frames: int
    covered_frames: int
    active_bits: int
    covered_bits: int
    active_blocks: int
    prior_blocks: int
    native_nll: float
    bit_nll: float
    prior_native_nll: float
    prior_bit_nll: float


def validate_result(result, fold):
    need(isinstance(result, InnerResult), 'Typed complete inner result')
    need(result.partition in CLASSES and result.heldout in fold.fitting,
         'Only four fitting captures may supply selection outcomes')
    expected = tuple(c for c in fold.fitting if c != result.heldout)
    need(result.model_fitting == expected and result.parent_selection == expected,
         'Inner model and parent search use the other three fitting captures only')
    for name in ('frames', 'covered_frames', 'active_bits', 'covered_bits',
                 'active_blocks', 'prior_blocks'):
        value = getattr(result, name)
        need(type(value) is int and value >= 0, 'Exact nonnegative population counts')
    need(result.covered_frames <= result.frames and result.covered_bits <= result.active_bits
         and result.prior_blocks <= result.active_blocks, 'Coverage population bounds')
    need(8*result.active_blocks <= result.active_bits <= 16*result.active_blocks
         and result.active_bits <= 64*result.frames
         and result.active_bits % 8 == result.covered_bits % 8 == 0,
         'Complete byte/word coordinate population')
    need(8*result.covered_frames <= result.covered_bits
         and result.covered_bits + 8*result.prior_blocks <= result.active_bits
         and result.active_bits-result.covered_bits <= 16*result.prior_blocks,
         'Fully covered nonempty frames and prior blocks belong to counted bits')
    if result.partition == 'BYTE':
        need(result.active_bits == 8*result.active_blocks
             and result.covered_bits + 8*result.prior_blocks == result.active_bits,
             'Every byte block has exactly eight active bits')
    else:
        need(result.active_blocks <= 4*result.frames
             and 16*result.active_blocks-result.active_bits <= 8*result.frames,
             'Word partition has at most four blocks and one odd-DLC byte per frame')
    for name in ('native_nll', 'bit_nll', 'prior_native_nll', 'prior_bit_nll'):
        value = getattr(result, name)
        need(type(value) in (int, float) and math.isfinite(value) and value >= 0,
             'Finite all-active-block diagnostic log-loss totals')
    need(result.prior_native_nll == result.prior_bit_nll,
         'Identical diagnostic prior on every unqualified outcome; warning remains')
    need(result.prior_blocks != 0 or result.prior_native_nll == 0,
         'No prior losses without prior outcomes')
    for total in (result.native_nll, result.bit_nll):
        need(result.prior_native_nll <= total + 1e-12 * max(1., total),
             'Prior subtotal belongs to full-population loss')


def select_partition(index, results):
    """Consume all 3x4 inner results; never consume reference/cut/outer outcomes.

    Supplied counts and losses require independent producer verification. This
    selector cannot prove that their underlying streams were actually complete.
    """
    fold = outer_fold(index)
    records = {}
    for result in results:
        validate_result(result, fold)
        key = result.partition, result.heldout
        need(key not in records, 'No duplicated inner outcome')
        records[key] = result
    need(set(records) == {(p, c) for p in CLASSES for c in fold.fitting},
         'Every global class and whole inner-heldout capture retained')
    for capture in fold.fitting:
        need(len({(records[p, capture].frames, records[p, capture].active_bits)
                  for p in CLASSES}) == 1,
             'Identical source-frame and active-bit population across coordinate classes')
    report = {}
    for partition in CLASSES:
        rows = [records[partition, c] for c in fold.fitting]
        eligible = all(r.frames > 0 and r.active_bits > 0
                       and 20*r.covered_frames >= 19*r.frames
                       and 20*r.covered_bits >= 19*r.active_bits for r in rows)
        gain = (math.fsum((r.bit_nll-r.native_nll)/r.active_bits for r in rows)/4
                if all(r.active_bits > 0 for r in rows) else None)
        report[partition] = dict(eligible=eligible, equal_capture_gain_per_active_bit=gain)
    choices = [p for p in CLASSES if report[p]['eligible']]
    winner = (max(choices, key=lambda p: (report[p]['equal_capture_gain_per_active_bit'],
                                         -CLASSES.index(p))) if choices else None)
    return dict(selected=winner, classes=report, fold=asdict(fold),
                outer_validation_used_for_selection=False, performance_accepted=False)
