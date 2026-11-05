"""Pure V3 window evaluation. No model, file, calibration or execution authority.

The caller supplies ALL canonical valid windows and a shared U/reason namespace.
R is an observed resolved crossing, not whole-window support or target attribution.
"""
import math
import struct

ARMS = ('M', 'A', 'F')
VIEWS = ('primary_lower_bound', 'nominal', 'operational')
CELLS = ('tp', 'fp', 'tn', 'fn')


def need(ok, message):
    if not ok:
        raise ValueError(message)


def f32(value):
    need(type(value) is float and math.isfinite(value), 'Finite decoded F32 value')
    try:
        packed = struct.pack('<f', value)
    except (OverflowError, struct.error) as exc:
        raise ValueError('Representable F32 value') from exc
    need(struct.unpack('<f', packed)[0] == value, 'Already F32; no metric-time rounding')
    return packed.hex()


def rates(cells):
    tp, fp, tn, fn = (cells[k] for k in CELLS)
    def ratio(a, b):
        return a / b if b else None
    return dict(precision=ratio(tp, tp+fp), recall=ratio(tp, tp+fn),
                f1=ratio(2*tp, 2*tp+fp+fn), fpr=ratio(fp, fp+tn))


class WindowCounts:
    """One immutable operating point per arm; distinct views share populations."""
    def __init__(self, cuts):
        need(len(cuts) == 3, 'Three frozen cuts in M/A/F order')
        self.cuts = tuple(cuts)
        self.cut_bits = tuple(f32(x) for x in cuts)
        self.windows = self.positives = self.unresolved = 0
        self.reason_patterns = [0]*8
        self.joint = {}
        self.cells = {arm: {view: dict.fromkeys(CELLS, 0) for view in VIEWS} for arm in ARMS}

    def add(self, label, scores, status):
        need(type(label) in (bool, int) and label in (0, 1), 'Immutable binary window label')
        need(type(status) is int and 0 <= status < 64, 'Three reason bits and three R bits only')
        need(len(scores) == 3, 'All three score arms retained')
        for value in scores:
            f32(value)
        # Evaluate score decisions without consulting the class label.
        reason = status & 7
        unresolved = bool(reason)
        nominal = tuple(value > cut for value, cut in zip(scores, self.cuts))
        resolved = tuple(bool(status & (1 << (3+i))) for i in range(3))
        for crossing, witness in zip(nominal, resolved):
            need(not witness or crossing, 'Resolved crossing implies nominal crossing')
            need(unresolved or witness == crossing, 'Fully resolved window has R=C')
        y = bool(label)
        c_bits = sum(int(x) << i for i, x in enumerate(nominal))
        r_bits = status >> 3
        # Sparse [label,reason,C-vector,R-vector] counts retain shared-warning tags.
        key = (int(y), reason, c_bits, r_bits)
        self.joint[key] = self.joint.get(key, 0) + 1
        self.windows += 1
        self.positives += int(y)
        self.unresolved += int(unresolved)
        self.reason_patterns[reason] += 1
        for arm, crossing, witness in zip(ARMS, nominal, resolved):
            for view, flag in (('nominal', crossing), ('operational', crossing or unresolved)):
                cell = 'tp' if y and flag else 'fn' if y else 'fp' if flag else 'tn'
                self.cells[arm][view][cell] += 1
            # Bounds, not a label-dependent deployed decision: positive U has no
            # detection credit unless there is a separate resolved alert witness.
            cell = 'tp' if y and witness else 'fn' if y else 'fp' if crossing or unresolved else 'tn'
            self.cells[arm]['primary_lower_bound'][cell] += 1

    def merge(self, other):
        need(type(other) is WindowCounts and other is not self and self.cut_bits == other.cut_bits,
             'Merge distinct populations at the exact same three F32 operating points')
        self.windows += other.windows
        self.positives += other.positives
        self.unresolved += other.unresolved
        self.reason_patterns = [a+b for a, b in zip(self.reason_patterns, other.reason_patterns)]
        for key, n in other.joint.items():
            self.joint[key] = self.joint.get(key, 0) + n
        for arm in ARMS:
            for view in VIEWS:
                for cell in CELLS:
                    self.cells[arm][view][cell] += other.cells[arm][view][cell]

    def summary(self):
        need(sum(self.reason_patterns) == self.windows and sum(self.joint.values()) == self.windows,
             'All warning patterns and joint labels retained')
        need(self.unresolved == sum(self.reason_patterns[1:]), 'Unresolved never silently removed')
        negatives = self.windows-self.positives
        arms = {}
        for arm in ARMS:
            arms[arm] = {}
            for view in VIEWS:
                cells = self.cells[arm][view]
                need(cells['tp']+cells['fn'] == self.positives
                     and cells['fp']+cells['tn'] == negatives, 'Same full populations in every view')
                arms[arm][view] = dict(counts=dict(cells), **rates(cells))
        return dict(schema='can014-window-confusion-v3', windows=self.windows,
                    positive_windows=self.positives, negative_windows=negatives,
                    arm_order=list(ARMS), cuts=list(self.cuts), cuts_f32_hex=list(self.cut_bits),
                    unresolved_windows=self.unresolved, reason_patterns=list(self.reason_patterns),
                    joint_y_reason_C_R_count=[list(k)+[n] for k, n in sorted(self.joint.items())],
                    arms=arms, primary_scope='R-based lower performance bound; not an oracle deployment policy',
                    source_membership_verified=False, calibration_permission=False, goal_complete=False)


def clean_gate(captures, original_positive=24490, full_positive=47537):
    """Only the predeclared complete-three-clean gate; never detector acceptance."""
    need(len(captures) == 3 and len({c['capture'] for c in captures}) == 3,
         'Three distinct canonical clean captures')
    need((original_positive, full_positive) == (24490, 47537), 'Authenticated unchanged positive populations')
    point = captures[0]['metrics']['cuts_f32_hex']
    comparisons = []
    for item in captures:
        report = item['metrics']
        need(report['positive_windows'] == 0 and report['negative_windows'] == report['windows']
             and report['windows'] > 0 and report['cuts_f32_hex'] == point,
             'Complete nonempty clean populations at one shared point')
        expected = dict.fromkeys(ARMS, 0)
        joint_total = 0
        for row in report['joint_y_reason_C_R_count']:
            need(len(row) == 5 and all(type(x) is int for x in row), 'Exact joint count row')
            y, reason, c_bits, r_bits, n = row
            need(y == 0 and 0 <= reason < 8 and 0 <= c_bits < 8 and 0 <= r_bits < 8
                 and n > 0 and not r_bits & ~c_bits and (reason or r_bits == c_bits),
                 'Clean joint labels, evidence and warning masks')
            joint_total += n
            for i, arm in enumerate(ARMS):
                if reason or c_bits >> i & 1:
                    expected[arm] += n
        need(joint_total == report['windows'], 'Complete clean joint population')
        for arm in ARMS:
            for view in VIEWS:
                cells = report['arms'][arm][view]['counts']
                need(set(cells) == set(CELLS) and all(type(v) is int and v >= 0 for v in cells.values())
                     and cells['tp'] == cells['fn'] == 0
                     and cells['fp']+cells['tn'] == report['windows'], 'Conserved clean confusion cells')
        count = {a: report['arms'][a]['operational']['counts']['fp'] for a in ARMS}
        need(count == expected, 'Clean gate uses joint-evidence operational counts, not stale summaries')
        comparisons.append(dict(capture=item['capture'], operational_false_alert_windows=count,
                                candidate_not_worse_than_native=count['M'] <= count['A']))
    total = {a: sum(x['operational_false_alert_windows'][a] for x in comparisons) for a in ARMS}
    ceilings = {name: dict(positive_windows=p, clean_possible_false_positives=total['M'],
                          optimistic_f1=2*p/(2*p+total['M']),
                          strictly_above_70=7*(2*p+total['M']) < 20*p)
                for name, p in (('original19', original_positive), ('full32', full_positive))}
    passed = (all(x['candidate_not_worse_than_native'] for x in comparisons)
              and total['M'] < total['A'] and all(x['strictly_above_70'] for x in ceilings.values()))
    return dict(passed=passed, captures=comparisons, pooled_operational_false_alert_windows=total,
                necessary_optimistic_f1_ceilings=ceilings,
                qualification_only=True, actual_attack_performance_proven=False, goal_complete=False)
