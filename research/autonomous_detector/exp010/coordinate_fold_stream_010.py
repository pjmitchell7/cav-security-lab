"""EXP010 one-arm whole-capture stream mechanics; no I/O/fit/role authority.

Scorer is PRESELECTED and receives opaque source batches. It must return EVERY
row and active physical block, plus explicit unknown bits and fitting-only prior.
Sequential arms replay the source; owner authenticates identical source/model.
"""
from array import array
from dataclasses import dataclass
from types import MappingProxyType
import hashlib
import json
import math
from exact_benign_reference_010 import SortedF64, build_sorted, q99_higher
from exact_reference_batch_010 import score_batch
import window_snapshot_009 as window


def need(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class SourceBatch:
    capture: str
    start: int
    count: int
    data: object


@dataclass(frozen=True)
class Block:
    head: tuple
    physical_mask: int
    native_nll: float
    bit_nll: float
    prior_nll: float
    qualified: bool


@dataclass(frozen=True)
class FramePacket:
    capture: str
    source_row: int
    timestamp: float
    query: int
    dlc: int
    blocks: tuple
    unknown_mask: int
    unknown_prior_nll: float
    empty: bool


@dataclass(frozen=True)
class ReferenceArm:
    arm: str
    capture: str
    head_specs: object
    references: object
    rows: int
    counters: object
    identity: str


@dataclass(frozen=True)
class Cutoff:
    arm: str
    source_capture: str
    reference_identity: str
    value: float
    rank_zero_based: int
    population: int
    sorted_scores_sha256: str


def _specs(specs):
    result = dict(specs)
    for key, mask in result.items():
        need(type(key) is tuple and len(key) == 2 and type(key[0]) is int and 0 <= key[0] <= 0x1fffffff and type(key[1]) is str and bool(key[1]), "Canonical (query,name) head identity")
        need(type(mask) is int and 0 < mask < 1 << 64 and mask.bit_count() <= 16, "Explicit1..16bit head mask")
    return MappingProxyType(result)


def _valid_nll(value):
    try:
        return type(value) in (int, float) and math.isfinite(value) and value >= 0
    except OverflowError:
        return False


def _prepare(packet, capture, row, specs):
    need(type(packet) is FramePacket and packet.capture == capture and packet.source_row == row, "Exact capture/source row packet")
    need(type(packet.timestamp) in (float, int) and math.isfinite(packet.timestamp), "Finite source timestamp")
    need(type(packet.query) is int and 0 <= packet.query <= 0x1fffffff and type(packet.dlc) is int and 0 <= packet.dlc <= 8, "Classic CAN query/DLC")
    need(type(packet.empty) is bool and packet.empty == (packet.dlc == 0), "Explicit empty/DLC agreement")
    need(type(packet.blocks) is tuple and type(packet.unknown_mask) is int, "Complete immutable block tuple/unknown mask")
    active = (1 << (8*packet.dlc))-1
    need(0 <= packet.unknown_mask <= active and _valid_nll(packet.unknown_prior_nll), "Unknown bits have explicit finite shared prior NLL")
    need(packet.unknown_mask != 0 or packet.unknown_prior_nll == 0, "No unknown loss when no unknown bits")
    covered = packet.unknown_mask
    prepared = []
    seen = set()
    for block in packet.blocks:
        need(type(block) is Block and type(block.qualified) is bool, "Typed block qualification")
        need(type(block.head) is tuple and len(block.head) == 2 and type(block.head[0]) is int and block.head[0] == packet.query and type(block.head[1]) is str, "Block belongs to current query")
        need(block.head not in seen, "No duplicate head per source row")
        seen.add(block.head)
        mask = block.physical_mask
        need(type(mask) is int and mask > 0 and mask.bit_count() <= 16 and mask & active == mask and not(mask & covered), "Complete disjoint present physical blocks")
        covered |= mask
        need(_valid_nll(block.prior_nll), "Every block supplies its fitting-only proper diagnostic prior")
        known = specs.get(block.head) == mask
        finite_pair = _valid_nll(block.native_nll) and _valid_nll(block.bit_nll)
        good = known and block.qualified and finite_pair
        # Any failed pair is replaced in BOTH arms, never a healthy placeholder.
        native = float(block.native_nll) if good else float(block.prior_nll)
        bit = float(block.bit_nll) if good else float(block.prior_nll)
        prepared.append((block.head, mask, native, bit, good, not finite_pair, not known))
    need(covered == active, "Every active physical bit must be a block or explicit unknown")
    return tuple(sorted(prepared, key=lambda item: item[0])), active


def _packets(batches, scorer, capture, check, expected_rows):
    need(type(expected_rows) is int and expected_rows >= 0, "Authenticated complete capture row denominator")
    expected = 0
    previous = None
    for source in batches:
        check()
        need(type(source) is SourceBatch and source.capture == capture and type(source.start) is int and source.start == expected and type(source.count) is int and 1 <= source.count <= 512, "Ordered complete bounded source batch")
        need(expected+source.count <= expected_rows, "Source batch exceeds capture inventory")
        result = scorer(source)
        need(type(result) is tuple and len(result) == source.count, "Scorer returns every source row, no filtering")
        for offset, packet in enumerate(result):
            need(type(packet) is FramePacket and packet.capture == capture and packet.source_row == expected+offset, "Exact packet source order")
            need(type(packet.timestamp) in (int, float) and math.isfinite(packet.timestamp) and (previous is None or packet.timestamp >= previous), "Ordered immutable finite timestamps")
            previous = packet.timestamp
        yield source, result
        expected += source.count
    need(expected == expected_rows, "Capture source ended before authenticated full population")
    check()


def _counter():
    return dict(rows=0, active_bits=0, model_qualified_bits=0, fully_model_covered_frames=0,
                unknown_bits=0, empty_frames=0, nonfinite_pairs=0, model_head_mismatches=0)


def _account(counters, packet, prepared, active):
    good_bits = sum(mask.bit_count() for _, mask, _, _, good, _, _ in prepared if good)
    counters['rows'] += 1
    counters['active_bits'] += active.bit_count()
    counters['model_qualified_bits'] += good_bits
    counters['fully_model_covered_frames'] += int(bool(active) and good_bits == active.bit_count())
    counters['unknown_bits'] += packet.unknown_mask.bit_count()
    counters['empty_frames'] += int(packet.empty)
    counters['nonfinite_pairs'] += sum(bad for _, _, _, _, _, bad, _ in prepared)
    counters['model_head_mismatches'] += sum(bad for _, _, _, _, _, _, bad in prepared)


def collect_reference(np, head_specs, batches, scorer, *, arm, capture, expected_rows, max_reference_values, check=lambda: None):
    need(arm in ('native', 'bit') and type(capture) is str and bool(capture), "Explicit reference arm/capture")
    need(type(max_reference_values) is int and max_reference_values >= 0, "Owned reference allocation bound")
    specs = _specs(head_specs)
    pending = {head: array('d') for head in specs}
    counters = _counter()
    total = 0
    for source, packets in _packets(batches, scorer, capture, check, expected_rows):
        for i, packet in enumerate(packets):
            prepared, active = _prepare(packet, capture, source.start+i, specs)
            _account(counters, packet, prepared, active)
            for head, _, native, bit, good, _, _ in prepared:
                if good:
                    total += 1
                    need(total <= max_reference_values, "Exact reference allocation bound exceeded")
                    pending[head].append(native if arm == 'native' else bit)
    references = {}
    for head in sorted(specs):
        check()
        values = np.frombuffer(pending[head], dtype=np.float64)
        references[head] = build_sorted(np, values, np.ones(len(values), dtype=np.bool_))
        del values
        del pending[head]
    need(sum(ref.count for ref in references.values()) == total, "Every qualified reference retained exactly")
    payload = dict(arm=arm, capture=capture, rows=counters['rows'], heads=[(key, specs[key], references[key].count, references[key].sha256) for key in sorted(specs)])
    identity = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()
    return ReferenceArm(arm, capture, specs, MappingProxyType(references), counters['rows'], MappingProxyType(counters), identity)


class _EndpointTimes:
    """Canonical burden only needs source-window endpoint timestamp indexing."""
    def __init__(self, np, windows):
        self.np, self.windows = np, windows
    def __getitem__(self, indices):
        if self.np.array_equal(indices, self.windows['start']):
            return self.windows['start_s']
        if self.np.array_equal(indices, self.windows['end']):
            return self.windows['end_s']
        raise ValueError("Burden requested undeclared source timestamp coordinates")


def stream_capture(np, head_specs, batches, scorer, reference, *, capture, expected_rows, phase, max_windows, burden_function, cutoff=None, observer=None, check=lambda: None):
    need(type(reference) is ReferenceArm and reference.arm in ('native', 'bit'), "One explicit authenticated arm")
    need(phase in ('cut', 'validation') and type(capture) is str and capture != reference.capture, "Distinct reference and scored capture roles")
    need(type(max_windows) is int and max_windows >= 0, "Explicit owned window allocation bound")
    if phase == 'validation':
        need(type(cutoff) is Cutoff and cutoff.arm == reference.arm and cutoff.reference_identity == reference.identity and cutoff.source_capture not in (capture, reference.capture) and _valid_nll(cutoff.value), "Frozen same-arm/same-reference distinct-capture cutoff")
    else:
        need(cutoff is None, "Cut capture never accepts a preselected validation cutoff")
    need(callable(burden_function) and (observer is None or callable(observer)), "Injected canonical audit_events.burden and optional nonmutating observer")
    specs = _specs(head_specs)
    window.configure(np)
    storage = {key: array(code) for key, code in (('start','q'),('end','q'),('start_s','d'),('end_s','d'),('score','d'),('valid','B'),('warning','B'),('no_evidence','B'),('peak_row','q'),('peak_bit','h'),('continuity','q'))}
    counters = _counter()
    counters.update(scored_head_opportunities=0, reference_failures=0, warning_frames=0, no_evidence_frames=0,
                    operational_qualified_bits=0, fully_operational_covered_frames=0)
    state = None
    for source, packets in _packets(batches, scorer, capture, check, expected_rows):
        count = source.count
        frame = dict(timestamp=np.empty(count,dtype=np.float64), score=np.zeros(count,dtype=np.float64), warning=np.zeros(count,dtype=np.bool_), no_evidence=np.ones(count,dtype=np.bool_), peak_bit=np.full(count,-1,dtype=np.int16))
        grouped = {}
        operational_bits = np.zeros(count, dtype=np.int16)
        observed = [dict() for _ in range(count)] if observer is not None else None
        for i, packet in enumerate(packets):
            prepared, active = _prepare(packet, capture, source.start+i, specs)
            _account(counters, packet, prepared, active)
            frame['timestamp'][i] = packet.timestamp
            frame['warning'][i] = bool(packet.unknown_mask) or packet.empty or any(not item[4] for item in prepared)
            for head, mask, native, bit, good, _, _ in prepared:
                if observed is not None:
                    observed[i][head] = dict(head=head,physical_mask=mask,native_nll=native,bit_nll=bit,
                                            model_qualified=good,reference_evidence=False,field_score=None)
                if good:
                    group = grouped.setdefault(head, (array('I'),array('d'),mask))
                    group[0].append(i)
                    group[1].append(native if reference.arm == 'native' else bit)
        for head in sorted(grouped):
            check()
            indices, values, mask = grouped[head]
            indexes = np.frombuffer(indices,dtype=np.uint32)
            nll = np.frombuffer(values,dtype=np.float64)
            ref = reference.references.get(head) if reference.head_specs.get(head) == specs.get(head) else None
            scored = score_batch(np,ref,nll,np.ones(len(nll),dtype=np.bool_))
            peak = (mask & -mask).bit_length()-1
            good_scores = scored['evidence']
            frame['warning'][indexes[~good_scores]] = True
            counters['reference_failures'] += int(np.sum(~good_scores))
            usable = indexes[good_scores]
            values = scored['score'][good_scores]
            counters['scored_head_opportunities'] += len(usable)
            update = (frame['no_evidence'][usable] | (values > frame['score'][usable])
                      | ((values == frame['score'][usable]) & (peak < frame['peak_bit'][usable])))
            frame['score'][usable[update]] = values[update]
            frame['peak_bit'][usable[update]] = peak
            frame['no_evidence'][usable] = False
            operational_bits[usable] += mask.bit_count()
            if observed is not None:
                for j, index in enumerate(indexes):
                    item = observed[int(index)][head]
                    item['reference_evidence'] = bool(good_scores[j])
                    item['field_score'] = float(scored['score'][j]) if good_scores[j] else None
        frame['warning'] |= frame['no_evidence']
        counters['operational_qualified_bits'] += int(np.sum(operational_bits))
        counters['fully_operational_covered_frames'] += sum(packet.dlc > 0 and int(operational_bits[i]) == 8*packet.dlc for i,packet in enumerate(packets))
        if observer is not None:
            for i,packet in enumerate(packets):
                observer(packet,tuple(MappingProxyType(observed[i][key]) for key in sorted(observed[i])),
                         MappingProxyType(dict(arm=reference.arm,score=float(frame['score'][i]),warning=bool(frame['warning'][i]),
                                               no_evidence=bool(frame['no_evidence'][i]),peak_field_representative=int(frame['peak_bit'][i]))))
        counters['warning_frames'] += int(np.sum(frame['warning']))
        counters['no_evidence_frames'] += int(np.sum(frame['no_evidence']))
        # Same gap epochs as preserved window bridge; only adds its continuity ID.
        origin = source.start-(len(state['run']) if state is not None else 0)
        prior_run = int(state['run'][-1]) if state is not None and len(state['run']) else 0
        prior_time = float(state['timestamp'][-1]) if state is not None and len(state['timestamp']) else float(frame['timestamp'][0])
        current_run = prior_run+np.cumsum(np.r_[frame['timestamp'][0]-prior_time > 1., np.diff(frame['timestamp']) > 1.],dtype=np.int64)
        joined_run = np.concatenate((state['run'],current_run)) if state is not None else current_run
        out, state = window.bridge(frame,source.start,state)
        out['continuity'] = joined_run[out['start']-origin].copy()
        need(len(storage['score'])+len(out['score']) <= max_windows, "Window output allocation bound exceeded")
        for key in storage:
            storage[key].extend(out[key].tolist())
    windows = {}
    for key, values in storage.items():
        dtype = np.uint8 if key in ('valid','warning','no_evidence') else np.int16 if key == 'peak_bit' else np.int64 if key in ('start','end','peak_row','continuity') else np.float64
        windows[key] = np.frombuffer(values,dtype=dtype).copy()
        if key in ('valid','warning','no_evidence'):
            windows[key] = windows[key].astype(np.bool_)
    if phase == 'cut':
        check()
        sorted_valid = build_sorted(np,windows['score'],windows['valid'])
        cut = q99_higher(sorted_valid)
        cutoff = Cutoff(reference.arm,capture,reference.identity,cut['cut'],cut['rank_zero_based'],cut['population'],cut['sorted_scores_sha256'])
    windows['score_alert'] = windows['score'] > cutoff.value
    windows['combined_alert'] = windows['score_alert'] | windows['warning']
    counters.update(geometric_windows=len(windows['score']), valid_windows=int(np.sum(windows['valid'])))
    endpoint_times = _EndpointTimes(np,windows)
    burden = {name: burden_function(endpoint_times,windows,flags) for name,flags in
              (('score_only',windows['score_alert']),('warning_only',windows['warning']),('combined',windows['combined_alert']))}
    windows['peak_field_representative'] = windows.pop('peak_bit')
    check()
    return dict(arm=reference.arm,capture=capture,phase=phase,windows=windows,counters=counters,cutoff=cutoff,
                reference_identity=reference.identity,frame_predictions_retained=False,head_specs=specs,burden=burden,
                peak_field_representative_scope="Lowest physical bit of winning BLOCK, not per-bit NLL attribution; observer preserves headkey/mask",
                owner_obligations="Authenticate complete source/model/capture roles and paired replay; labels/loss tables/runtime/resources external")
