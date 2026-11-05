"""Invented four-capture provider/scalar-history differential; no automatic run."""
from collections import Counter
from dataclasses import replace
import hashlib
import struct
from coordinate_first_fold_provider_010_v2 import FirstFoldProvider, CaptureBinding, RawCapture, FIRST_FIT
from coordinate_raw_stream_010 import RAW_DTYPE
from wire_coordinate_context_010 import active_fields
from protected_provider_017 import prepare_reference, collect_heldout, capture_census

VOCABULARY = (256, 257, 258, 259)


def invented(np, *, poison=False):
    raws, bindings = {}, []
    states = {(q, b, s): [0]*7 for q in VOCABULARY for b in range(64) for s in (0, 1)}
    for ordinal, capture in enumerate(FIRST_FIT, 3):
        # Globally seen250 is overwritten before any target: an axis range
        # derived from target-coactive values would incorrectly call it shifted.
        events = [(257, 2, 250), (257, 2, 0), (258, 2, 0), (259, 2, 0), (256, 2, 10)]
        for block in range(24):
            value = block % 2
            events.extend(((257, 2, value), (258, 2, value),
                           (256 if 3 <= block < 12 else 259, 2, value),
                           (256, 0 if block == 18 else 1 if block == 7 else 2, 10+value)))
        if capture == FIRST_FIT[-1]:
            events.extend(((257, 2, 250), (258, 2, 0), (259, 2, 0), (256, 2, 99),
                           (257, 2, 0), (258, 2, 2), (259, 2, 0), (256, 2, 10)))
        events.extend(((999, 0, 0), (999, 2, 255), (256, 2, 10)))
        raw = np.zeros(len(events), dtype=np.dtype(RAW_DTYPE))
        clock = 0.
        for row, (query, dlc, value) in enumerate(events):
            clock += .1
            if row == 48:
                clock += 1.5
            payload = (value, 7, 0, 0, 0, 0, 0, 0)
            raw[row]['timestamp'], raw[row]['can_id'], raw[row]['dlc'] = clock, query, dlc
            raw[row]['payload'] = payload
            if poison:
                raw[row]['label'], raw[row]['dt_bus'], raw[row]['dt_id'] = 255, np.nan, np.inf
            if query in VOCABULARY:
                for bit in range(8*dlc):
                    states[(query, bit, (payload[bit//8] >> (bit%8)) & 1)][ordinal] += 1
        raw.flags.writeable = False; raws[capture] = raw
        sha = hashlib.sha256(raw.tobytes()).hexdigest()
        times = hashlib.sha256(np.asarray(raw['timestamp'], dtype='<f8').tobytes()).hexdigest()
        bindings.append(CaptureBinding(capture, ordinal, len(raw), sha, 'a'*64, times, 0,
                                       tuple((q, 0) for q in VOCABULARY)))
    opened, live = [], set()

    def selected_loader(*args):
        raise AssertionError('Raw population bridge must not open selected caches')

    def raw_loader(binding):
        assert binding.capture not in live
        live.add(binding.capture); opened.append(binding.capture)
        def close():
            live.remove(binding.capture)
        return RawCapture(binding.capture, binding.raw_sha256, raws[binding.capture], close)

    provider = FirstFoldProvider(np, VOCABULARY, tuple(bindings), selected_loader, raw_loader,
                 state_counts={key: tuple(counts) for key, counts in states.items()}, state_census_sha256='b'*64)
    return provider, raws, opened, live


def scalar(raw, target, shortlist, partition):
    """Independent scalar epochs/latest references/native extraction/flags."""
    def active(field, dlc):
        return field in active_fields(field.query, partition, int(dlc))

    def extract(payload, bits):
        return sum(((int(payload[bit//8]) >> (bit%8)) & 1) << significance
                   for significance, bit in enumerate(bits))

    latest, output = {}, []
    epoch = 0; previous_time = None
    for row, record in enumerate(raw):
        time, query, dlc = float(record['timestamp']), int(record['can_id']), int(record['dlc'])
        if previous_time is not None and time-previous_time > 1.:
            epoch += 1
        if query == target.query and active(target, dlc):
            codes, flags, refs = [], [], []
            for parent in shortlist:
                saved = (row, time, epoch, dlc, tuple(int(v) for v in record['payload'])) if parent.query == query else latest.get(parent.query)
                flag = 0
                if saved is None:
                    flag = 2; ref = -1; value = -1
                elif saved[2] != epoch:
                    flag = 4; ref = -1; value = -1
                else:
                    ref, old_time, old_epoch, old_dlc, payload = saved
                    if time-old_time > 1.:
                        flag |= 8
                    if not active(parent, old_dlc):
                        flag |= 16; value = -1
                    else:
                        value = extract(payload, parent.bits)
                codes.append(value); flags.append(flag); refs.append(ref)
            output.append((row, extract(record['payload'], target.bits), tuple(codes), tuple(flags), tuple(refs)))
        if query in VOCABULARY:
            latest[query] = (row, time, epoch, dlc, tuple(int(v) for v in record['payload']))
        previous_time = time
    return tuple(output)


def _word_provider(np):
    raws, bindings = {}, []
    states = {(q, b, s): [0]*7 for q in VOCABULARY for b in range(64) for s in (0, 1)}
    def payload(a, b=0): return (a & 255, a >> 8, b & 255, b >> 8, 0, 0, 0, 0)
    for ordinal, capture in enumerate(FIRST_FIT, 3):
        events = [(257, 4, payload(65535)), (258, 4, payload(0)), (259, 4, payload(0)),
                  (256, 4, payload(0, 513)),  # pair(65535,0), target0
                  (257, 4, payload(0)), (258, 4, payload(1)),
                  (256, 4, payload(513, 513)),  # pair(0,1), endian-sensitive target
                  (256, 3, payload(513, 513)),  # absent16bit companion, present8bit tail
                  (256, 1, payload(255)),      # absent16bit target, present8bit target
                  (258, 1, payload(1)),       # missing parentWORD16, real8bit odd head
                  (256, 4, payload(0, 513))]
        # Duplicate complete contexts ensure pooling is set membership, notcount.
        events += events[:7]
        if capture == FIRST_FIT[-1]:
            events += [(257, 4, payload(65535)), (258, 4, payload(65535)), (259, 4, payload(0)),
                       (256, 4, payload(65535, 513)),  # coldendpoint+shift+max32bit token
                       (256, 3, payload(65535, 513))] # samepair but missingunused companion
        events += [(999, 0, payload(0)), (999, 4, payload(65535))]
        raw = np.zeros(len(events), dtype=np.dtype(RAW_DTYPE))
        for row, (query, dlc, values) in enumerate(events):
            raw[row]['timestamp'] = row*.05
            raw[row]['can_id'], raw[row]['dlc'], raw[row]['payload'] = query, dlc, values
            raw[row]['label'], raw[row]['dt_bus'], raw[row]['dt_id'] = 255, np.nan, np.inf
            if query in VOCABULARY:
                for bit in range(8*dlc):
                    states[(query, bit, (values[bit//8] >> (bit%8)) & 1)][ordinal] += 1
        raw.flags.writeable = False; raws[capture] = raw
        bindings.append(CaptureBinding(capture, ordinal, len(raw), hashlib.sha256(raw.tobytes()).hexdigest(),
                           'a'*64, hashlib.sha256(np.asarray(raw['timestamp'], dtype='<f8').tobytes()).hexdigest(),
                           0, tuple((q, 0) for q in VOCABULARY)))
    def no_selected(*args): raise AssertionError('No selected cache needed by raw bridge')
    def raw_loader(b): return RawCapture(b.capture, b.raw_sha256, raws[b.capture], lambda: None)
    provider = FirstFoldProvider(np, VOCABULARY, tuple(bindings), no_selected, raw_loader,
                  state_counts={k: tuple(v) for k, v in states.items()}, state_census_sha256='b'*64)
    return provider, raws


def word_cases(np, partition):
    provider, raws = _word_provider(np)
    heldout, roles = FIRST_FIT[-1], FIRST_FIT[:-1]
    target = active_fields(256, partition, 4)[0]
    shortlist = (active_fields(257, partition, 4)[0], active_fields(258, partition, 4)[0],
                 active_fields(256, partition, 4)[1], active_fields(259, partition, 4)[0])
    assert all(len(p.bits) == 16 for p in (target,)+shortlist)
    pair = (0, 1)
    oracle = {c: scalar(raws[c], target, shortlist, partition) for c in FIRST_FIT}
    cold = {v for c in roles for row, v, codes, flags, refs in oracle[c]}
    joint = {(codes[0], codes[1]) for c in roles for row, v, codes, flags, refs in oracle[c] if not any(flags)}
    # Independent field bit extraction over each parent's OWN raw frames.
    ranges = []
    for axis in pair:
        parent = shortlist[axis]
        codes = [sum(((int(r['payload'][b//8]) >> (b%8)) & 1) << j for j, b in enumerate(parent.bits))
                 for c in roles for r in raws[c] if int(r['can_id']) == parent.query and int(r['dlc']) >= 2]
        ranges.append((min(codes), max(codes)))
    expected = Counter()
    for row, value, codes, flags, refs in oracle[heldout]:
        eligibility = sum(int(f == 0) << j for j, f in enumerate(flags))
        eligibility |= sum(f << (4+5*j) for j, f in enumerate(flags))
        novelty = int(value not in cold)
        if any(flags[j] == 0 and not ranges[a][0] <= codes[j] <= ranges[a][1] for a, j in enumerate(pair)):
            novelty |= 2
        if not any(flags) and (codes[0], codes[1]) not in joint: novelty |= 4
        expected[(value, *codes, eligibility, novelty)] += 1
    previous = None
    for batch in (1, 17, 65536):
        reference = prepare_reference(np, provider, target, partition, shortlist, pair, roles, heldout, batch_rows=batch)
        assert len(reference.cold_seen_bits) == 8192
        assert {v for v in range(65536) if (reference.cold_seen_bits[v//8] >> (v%8)) & 1} == cold
        actual_tokens = set(int(t) for t in np.frombuffer(reference.joint_tokens, dtype='<u8'))
        assert actual_tokens == {a | (b << 16) for a, b in joint}
        assert 65535 in actual_tokens  # (65535,0)
        other_axis = 1 if partition == 'WORD_LE' else 256
        assert other_axis << 16 in actual_tokens  # (0,1)/(0,256), nevercollision
        assert 65535 != other_axis << 16
        packet = collect_heldout(np, provider, reference, batch_rows=batch)
        grouped = packet['group']
        actual = {tuple(int(v) for v in key): int(n) for key, n in zip(grouped.keys, grouped.multiplicities)}
        assert actual == dict(expected) and grouped.rows == len(oracle[heldout])
        identity = reference.sha256, grouped.sha256, packet['provenance']['context_reference_sha256']
        if previous is not None: assert identity == previous
        previous = identity
    # Knownfull16bit65535+65535 tuple exercises max2**32-1 packing; allKusable
    # row is jointnovel/cold/shift, while oddDLC3 excludesunused companion.
    endpoint = [key for key in expected if key[0] == 65535 and key[1] == key[2] == 65535]
    assert endpoint and any((key[-2] & 15) == 15 and key[-1] == 7 for key in endpoint)
    assert any(((key[-2] >> (4+5*2)) & 16) and not key[-1] & 4 for key in endpoint)
    assert (65535 | (65535 << 16)) == 2**32-1
    endian_value = 513 if partition == 'WORD_LE' else 258
    assert any(row[1] == endian_value for row in oracle[heldout])
    assert all(int(raws[heldout][row]['dlc']) >= 2 for row, value, codes, flags, refs in oracle[heldout])
    # Odd-DLC8bit target variants are separate heads, active ONLYdlc1 here.
    tail = next(f for f in provider.fields(256, partition) if len(f.bits) == 8 and min(f.bits) == 0)
    tail_oracle = scalar(raws[heldout], tail, (), partition)
    tail_ref = prepare_reference(np, provider, tail, partition, (), (), roles, heldout)
    tail_group = collect_heldout(np, provider, tail_ref)['group']
    assert tail_group.rows == len(tail_oracle) == 1
    assert int(tail_group.keys[0, 0]) == 255 and tail_group.parent_widths == ()
    # AWORD16/WORD8 variant may not be silently substituted for the other.
    assert not any(int(raws[heldout][row]['dlc']) == 1 for row, *rest in oracle[heldout])
    provider.close()
    return dict(partition=partition, word_opportunities=len(oracle[heldout]),
                cold_alphabet=65536, joint_tokens=len(joint), endpoint_token=2**32-1,
                endian_value=endian_value, odd_head_opportunities=tail_group.rows)


def run(np):
    provider, raws, opened, live = invented(np)
    heldout, roles = FIRST_FIT[-1], FIRST_FIT[:-1]
    target = active_fields(256, 'BYTE', 2)[0]
    shortlist = (active_fields(257, 'BYTE', 2)[0], active_fields(258, 'BYTE', 2)[0],
                 active_fields(256, 'BYTE', 2)[1], active_fields(259, 'BYTE', 2)[0])
    pair = (0, 1)
    oracle = {c: scalar(raws[c], target, shortlist, 'BYTE') for c in FIRST_FIT}
    cold = {y for c in roles for row, y, codes, flags, refs in oracle[c]}
    joint = {(codes[0], codes[1]) for c in roles for row, y, codes, flags, refs in oracle[c] if not any(flags)}
    ranges = []
    for axis in pair:
        parent = shortlist[axis]
        values = [int(row['payload'][0]) for c in roles for row in raws[c]
                  if int(row['can_id']) == parent.query and int(row['dlc']) >= 1]
        ranges.append((min(values), max(values)))
    expected, expected_source, expected_context = Counter(), hashlib.sha256(), hashlib.sha256()
    for row, y, codes, flags, refs in oracle[heldout]:
        eligibility = sum(int(flag == 0) << j for j, flag in enumerate(flags))
        eligibility |= sum(flag << (4+5*j) for j, flag in enumerate(flags))
        novelty = int(y not in cold)
        if any(flags[axis] == 0 and not ranges[j][0] <= codes[axis] <= ranges[j][1]
               for j, axis in enumerate(pair)):
            novelty |= 2
        if not any(flags) and (codes[0], codes[1]) not in joint:
            novelty |= 4
        expected[(y, *codes, eligibility, novelty)] += 1
        expected_source.update(struct.pack('<q', row))
        expected_context.update(struct.pack('<9q', row, *refs, *flags))
    previous = None; callbacks = [0]
    def check(): callbacks[0] += 1
    for chunk in (1, 17, 65536):
        reference = prepare_reference(np, provider, target, 'BYTE', shortlist, pair, roles, heldout,
                                      batch_rows=chunk, check=check)
        assert heldout not in opened  # no outerraw before frozen fit reference
        assert reference.parent_ranges == tuple(ranges) and reference.parent_ranges[0][1] == 250
        assert {i for i in range(256) if (reference.cold_seen_bits[i//8] >> (i%8)) & 1} == cold
        assert set(int(v) for v in np.frombuffer(reference.joint_tokens, dtype='<u8')) == {a | (b << 8) for a, b in joint}
        result = collect_heldout(np, provider, reference, batch_rows=chunk, check=check)
        group, proof = result['group'], result['provenance']
        actual = {tuple(int(v) for v in key): int(n) for key, n in zip(group.keys, group.multiplicities)}
        assert actual == dict(expected)
        assert group.rows == len(oracle[heldout]) == sum(actual.values())
        assert proof['source_rows_sha256'] == expected_source.hexdigest()
        assert proof['context_reference_sha256'] == expected_context.hexdigest()
        identity = reference.sha256, group.sha256, proof['context_reference_sha256']
        if previous is not None: assert identity == previous
        previous = identity
        # A repeated preparation may use cached outer metadata but must not
        # inspect/switch outerraw during fit-role reference construction.
        opened[:] = [c for c in opened if c != heldout]
    assert any(key[-1] & 1 for key in expected) and any(key[-1] & 2 for key in expected) and any(key[-1] & 4 for key in expected)
    assert any(any((key[-2] >> (4+5*j)) & 8 for j in range(4)) for key in expected)  # stale unused4th
    assert any(any((key[-2] >> (4+5*j)) & 4 for j in range(4)) for key in expected)  # gap reset
    assert any(key[0] == 99 and key[1] == 250 and not key[-1] & 2 and key[-1] & 4 for key in expected)
    census = capture_census(np, provider, heldout, check=check)
    assert census['raw_rows'] == len(raws[heldout])
    assert census['unknown_rows'] == 2 and census['unknown_active_bits'] == 16
    assert sum(census['known_query_rows'].values())+2 == census['raw_rows']
    assert sum(census['known_query_active_bits'].values())+16 == census['raw_active_bits']
    rejected = 0
    bad_calls = (lambda: prepare_reference(np, provider, target, 'BYTE', (target,), (), roles, heldout),
                 lambda: prepare_reference(np, provider, target, 'BYTE', shortlist, pair, roles, heldout, aliases=(shortlist[0],)),
                 lambda: prepare_reference(np, provider, target, 'BYTE', shortlist, pair, FIRST_FIT[:2], heldout),
                 lambda: collect_heldout(np, provider, replace(reference, sha256='0'*64)),
                 lambda: prepare_reference(np, provider, target, 'WORD_BE', shortlist, pair, roles, heldout))
    for call in bad_calls:
        try: call()
        except ValueError: rejected += 1
    with provider.capture_scope(heldout):
        try: prepare_reference(np, provider, target, 'BYTE', shortlist, pair, roles, heldout)
        except ValueError: rejected += 1
    assert rejected == 6
    assert provider.peak_index_bytes <= provider.index_cache_bytes and len(live) <= 4
    provider.close(); assert not live
    # Labels and serialized lag hints are forbidden inputs, including onfitrows.
    poisoned, poison_raws, poison_opened, poison_live = invented(np, poison=True)
    poison_ref = prepare_reference(np, poisoned, target, 'BYTE', shortlist, pair, roles, heldout)
    poison = collect_heldout(np, poisoned, poison_ref)
    assert np.array_equal(poison['group'].keys, group.keys)
    assert np.array_equal(poison['group'].multiplicities, group.multiplicities)
    assert poison['group'].sha256 == group.sha256
    assert poison['provenance']['context_reference_sha256'] == expected_context.hexdigest()
    poisoned.close(); assert not poison_live
    words = tuple(word_cases(np, partition) for partition in ('WORD_LE', 'WORD_BE'))
    assert words[0]['endian_value'] != words[1]['endian_value']
    return dict(passed=True, rows_per_capture=tuple((c, len(raws[c])) for c in FIRST_FIT),
                word_partitions=words,
                head_opportunities=len(oracle[heldout]), exact_unique_keys=len(expected),
                chunk_plans=3, rejects=rejected, callbacks=callbacks[0],
                scope='Inventedraw/provider/scalar differential only; no actual source, model, likelihood or detector evidence')
