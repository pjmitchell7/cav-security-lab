"""017 raw/context-to-exact-groups bridge, injected authenticated010 provider.

No file opening, fitting, scoring, labels, model loading or operational authority.
Fit-reference construction must finish BEFORE the outer capture is pinned.
"""
from dataclasses import dataclass
from types import MappingProxyType
import hashlib
import json
from coordinate_first_fold_provider_010_v2 import FirstFoldProvider, FIRST_FIT
from coordinate_causal_index_010 import coordinate_values
from wire_coordinate_context_010 import active_fields, PARTITIONS
from protected_grouping_017_v2 import compress, MAX_ROWS


def need(ok, message):
    if not ok:
        raise ValueError(message)


def _key(field):
    return field.query, field.bits


@dataclass(frozen=True)
class FitReference:
    partition: str
    target: object
    shortlist: tuple
    pair: tuple
    fitroles: tuple
    heldout: str
    raw_sources: tuple
    cold_seen_bits: bytes
    parent_ranges: tuple
    joint_tokens: bytes
    fit_counts: tuple
    sha256: str


def _digest(ref):
    metadata = dict(partition=ref.partition, target=_key(ref.target),
                    shortlist=tuple(_key(p) for p in ref.shortlist), pair=ref.pair,
                    fitroles=ref.fitroles, heldout=ref.heldout, raw_sources=ref.raw_sources,
                    parent_ranges=ref.parent_ranges, fit_counts=ref.fit_counts)
    h = hashlib.sha256(b'can017-fullraw-fit-reference-v1\0')
    h.update(json.dumps(metadata, separators=(',', ':'), sort_keys=True).encode())
    h.update(ref.cold_seen_bits); h.update(ref.joint_tokens)
    return h.hexdigest()


def _contract(np, provider, target, partition, shortlist, pair, fitroles, heldout, aliases):
    need(type(provider) is FirstFoldProvider and provider.np is np, 'Authenticated bounded010 provider/library')
    need(partition in PARTITIONS and heldout in FIRST_FIT and type(fitroles) is tuple and
         fitroles == tuple(c for c in FIRST_FIT if c != heldout), 'Canonical disjoint threefit/oneouter roles')
    need(target.query in provider.vocabulary and target in provider.fields(target.query, partition),
         'Exact fixed known target coordinate')
    need(type(shortlist) is tuple and len(shortlist) <= 4 and len(set(_key(p) for p in shortlist)) == len(shortlist),
         'Fixed distinct shortlist<=4')
    need(type(pair) is tuple and len(pair) in (0, 2) and len(set(pair)) == len(pair) and
         all(type(i) is int and 0 <= i < len(shortlist) for i in pair), 'Selected local pair or explicit no-pair')
    blocked = {}
    for f in (target,)+tuple(aliases):
        blocked[f.query] = blocked.get(f.query, 0) | f.mask
    for p in shortlist:
        need(p.query in provider.vocabulary and p in provider.fields(p.query, partition) and
             not p.mask & blocked.get(p.query, 0), 'Same class exact target/alias-masked inputs')
    if pair:
        a, b = (shortlist[i] for i in pair)
        need(a.query != b.query or not a.mask & b.mask, 'Nonoverlapping selected pair')


def _target_rows(np, provider, index, target, partition, check, batch_rows):
    query_rows = index.rows_by_query[target.query]
    allowed = tuple(d for d in range(9) if target in active_fields(target.query, partition, d))
    need(bool(allowed), 'At least one active target DLC')
    # Only one head's source rows; never n-by848 raw feature materialization.
    chunks = []
    total = 0
    for start in range(0, len(query_rows), batch_rows):
        check(); rows = query_rows[start:start+batch_rows]
        chosen = rows[np.isin(index.raw['dlc'][rows], allowed)]
        total += len(chosen)
        need(total <= provider.max_head_opportunities and total <= MAX_ROWS, 'Whole-head allocation ceiling')
        chunks.append(chosen)
    result = np.concatenate(chunks).astype('<i8', copy=False) if chunks else np.empty(0, dtype='<i8')
    result.flags.writeable = False
    return result


def _extract(np, index, target, partition, shortlist, rows):
    current = coordinate_values(np, index, target.query, rows, target, partition)
    need(bool(np.all(current['usable'])), 'Every declared target opportunity actually active')
    contexts = tuple(coordinate_values(np, index, target.query, rows, p, partition) for p in shortlist)
    k = len(shortlist)
    values = np.column_stack(tuple(c['values'] for c in contexts)) if k else np.empty((len(rows), 0), dtype=np.int64)
    eligibility = np.zeros(len(rows), dtype=np.int64)
    for j, context in enumerate(contexts):
        eligibility |= context['usable'].astype(np.int64) << j
        eligibility |= context['flags'].astype(np.int64) << (k+5*j)
    common = (eligibility & ((1 << k)-1)) == ((1 << k)-1)
    return current['values'], values, eligibility, common, contexts


def _tokens(np, codes, pair, shortlist):
    width = len(shortlist[pair[0]].bits)
    return codes[:, pair[0]].astype(np.uint64) | (codes[:, pair[1]].astype(np.uint64) << width)


def prepare_reference(np, provider, target, partition, shortlist, pair, fitroles, heldout, *,
                      aliases=(), check=lambda: None, batch_rows=65536):
    """Cold target codes: all active fitting target outcomes, regardless context.

    Axis ranges: parent's OWN-ID full active raw domains, never target-conditioned.
    Joint-pair membership: target opportunities with ALL shortlist coordinates
    usable, including non-pair/non-single inputs. No outer source is inspected.
    """
    _contract(np, provider, target, partition, shortlist, pair, fitroles, heldout, aliases)
    need(type(batch_rows) is int and 1 <= batch_rows <= 65536, 'Bounded coordinate extraction chunks')
    need(provider._pinned is None, 'Fit references cannot switch a pinned outer capture')
    ranges = []
    for axis in pair:
        parent = shortlist[axis]
        domains = tuple(provider.raw_domain(parent, c, fitroles=fitroles) for c in fitroles)
        for c, d in zip(fitroles, domains):
            need(d.capture == c and d.field_key == parent.key and d.physical_bits == parent.bits and
                 d.raw_source_sha256 == provider.bindings[c].raw_sha256,
                 'Whole own-ID parent raw-domain provenance')
        nonempty = tuple(d for d in domains if d.rows > 0)
        need(bool(nonempty), 'Claimed selected parent has no raw training domain')
        ranges.append((min(d.low for d in nonempty), max(d.high for d in nonempty)))
    seen = np.zeros(1 << len(target.bits), dtype=np.bool_)
    joint = np.empty(0, dtype='<u8')
    summaries = []
    for capture in fitroles:
        check()
        with provider.capture_scope(capture):
            index = provider.active_index
            rows = _target_rows(np, provider, index, target, partition, check, batch_rows)
            h = hashlib.sha256(); common_count = 0
            for start in range(0, len(rows), batch_rows):
                check(); part = rows[start:start+batch_rows]
                y, codes, eligibility, common, contexts = _extract(np, index, target, partition, shortlist, part)
                seen[y] = True; common_count += int(np.count_nonzero(common))
                h.update(np.asarray(part, dtype='<i8').tobytes())
                if pair and bool(np.any(common)):
                    tokens = _tokens(np, codes[common], pair, shortlist)
                    joint = np.union1d(joint, tokens).astype('<u8', copy=False)
            summaries.append((capture, len(rows), common_count, h.hexdigest()))
            # Do not retain an index/raw array beyond the public capture scope.
            del index, rows
    cold_bits = np.packbits(seen, bitorder='little').tobytes()
    sources = tuple((c, provider.bindings[c].raw_sha256) for c in fitroles)
    provisional = FitReference(partition, target, shortlist, pair, fitroles, heldout, sources,
                               cold_bits, tuple(ranges), joint.tobytes(), tuple(summaries), '')
    return FitReference(*tuple(getattr(provisional, f) for f in
                        ('partition', 'target', 'shortlist', 'pair', 'fitroles', 'heldout',
                         'raw_sources', 'cold_seen_bits', 'parent_ranges', 'joint_tokens', 'fit_counts')),
                        _digest(provisional))


def collect_heldout(np, provider, reference, *, aliases=(), check=lambda: None, batch_rows=65536):
    """Prepare exactly one head's grouped outer population, no scoring.

    The function owns its outer scope and never calls another capture/domain
    while pinned. Unknowns are separate census, not invented target heads.
    """
    ref = reference
    need(type(batch_rows) is int and 1 <= batch_rows <= 65536, 'Bounded coordinate extraction chunks')
    need(type(ref) is FitReference and ref.sha256 == _digest(ref), 'Immutable full fitting reference')
    _contract(np, provider, ref.target, ref.partition, ref.shortlist, ref.pair, ref.fitroles, ref.heldout, aliases)
    need(ref.raw_sources == tuple((c, provider.bindings[c].raw_sha256) for c in ref.fitroles),
         'Fitting raw bindings unchanged')
    need(len(ref.cold_seen_bits) == (1 << len(ref.target.bits))//8 and len(ref.joint_tokens)%8 == 0,
         'Complete finite native reference extents')
    seen = np.frombuffer(ref.cold_seen_bits, dtype=np.uint8)
    joint = np.frombuffer(ref.joint_tokens, dtype='<u8')
    with provider.capture_scope(ref.heldout):
        index = provider.active_index
        rows = _target_rows(np, provider, index, ref.target, ref.partition, check, batch_rows)
        n, k = len(rows), len(ref.shortlist)
        y = np.empty(n, dtype=np.int64); x = np.empty((n, k), dtype=np.int64)
        e = np.empty(n, dtype=np.int64); s = np.empty(n, dtype=np.int64)
        row_hash, context_hash = hashlib.sha256(), hashlib.sha256()
        for start in range(0, n, batch_rows):
            check(); end = min(n, start+batch_rows); part = rows[start:end]
            values, codes, eligibility, common, contexts = _extract(np, index, ref.target, ref.partition, ref.shortlist, part)
            novelty = np.zeros(len(part), dtype=np.int64)
            novelty[((seen[values >> 3] >> (values & 7)) & 1) == 0] |= 1
            if ref.pair:
                for axis, (low, high) in zip(ref.pair, ref.parent_ranges):
                    # Each coordinate's usable raw value vs its OWN-ID range.
                    novelty[contexts[axis]['usable'] & ((codes[:, axis] < low) | (codes[:, axis] > high))] |= 2
                at = np.flatnonzero(common)
                if len(at):
                    tokens = _tokens(np, codes[at], ref.pair, ref.shortlist)
                    if len(joint):
                        positions = np.searchsorted(joint, tokens)
                        within = np.flatnonzero(positions < len(joint))
                        present = np.zeros(len(tokens), dtype=np.bool_)
                        present[within] = joint[positions[within]] == tokens[within]
                    else:
                        present = np.zeros(len(tokens), dtype=np.bool_)
                    novelty[at[~present]] |= 4
            y[start:end], x[start:end], e[start:end], s[start:end] = values, codes, eligibility, novelty
            row_hash.update(np.asarray(part, dtype='<i8').tobytes())
            # Canonical row-major record is invariant to chunk partitions.
            columns = (part,)+tuple(c['latest_rows'] for c in contexts)+tuple(c['flags'] for c in contexts)
            context_hash.update(np.asarray(np.column_stack(columns), dtype='<i8').tobytes())
        source_sha = row_hash.hexdigest()
        group = compress(np, y, x, e, s, width=len(ref.target.bits),
                         parent_widths=tuple(len(p.bits) for p in ref.shortlist), source_rows_sha256=source_sha)
        need(group.rows == n, 'Every outer active head opportunity retained')
        proof = MappingProxyType(dict(capture=ref.heldout, partition=ref.partition,
                    model_fitroles=ref.fitroles, target=ref.target, shortlist=ref.shortlist,
                    pair=ref.pair, complete=True, opportunities=n, source_rows_sha256=source_sha,
                    context_reference_sha256=context_hash.hexdigest(), fit_reference_sha256=ref.sha256,
                    raw_source_sha256=provider.bindings[ref.heldout].raw_sha256,
                    model_raw_sources=ref.raw_sources,
                    scope='Complete additive native-head population only; no temporal anomaly geometry or healthy classification'))
        del index, rows
    return dict(group=group, provenance=proof)


def capture_census(np, provider, capture, *, check=lambda: None):
    """Independent raw/DLC units for reducer; labels and lag columns ignored."""
    need(type(provider) is FirstFoldProvider and provider.np is np and capture in FIRST_FIT,
         'Authenticated bounded provider/capture')
    with provider.capture_scope(capture):
        index = provider.active_index
        counts = {q: len(index.rows_by_query[q]) for q in provider.vocabulary}
        bits = dict.fromkeys(provider.vocabulary, 0)
        unknown_rows = unknown_bits = raw_bits = 0
        for start in range(0, len(index.raw), 65536):
            check(); chunk = index.raw[start:start+65536]
            active = chunk['dlc'].astype(np.int64)*8
            raw_bits += int(np.sum(active, dtype=np.int64))
            for q in provider.vocabulary:
                bits[q] += int(np.sum(active[chunk['can_id'] == q], dtype=np.int64))
            unknown = ~np.isin(chunk['can_id'], provider.vocabulary)
            unknown_rows += int(np.count_nonzero(unknown))
            unknown_bits += int(np.sum(active[unknown], dtype=np.int64))
        need(sum(counts.values())+unknown_rows == len(index.raw) and
             sum(bits.values())+unknown_bits == raw_bits and unknown_rows == index.unknown_rows,
             'Whole raw query/unknown frame and bit conservation')
        return dict(capture=capture, raw_rows=len(index.raw), expected_raw_rows=provider.bindings[capture].raw_rows,
                    raw_active_bits=raw_bits, known_query_rows=counts, known_query_active_bits=bits,
                    unknown_rows=unknown_rows, unknown_active_bits=unknown_bits,
                    raw_source_sha256=provider.bindings[capture].raw_sha256,
                    scope='Census only; unknown bits cannot supply native-head witnesses')
