"""Lossless keys and descriptive age bands for frozen query-208 inputs."""

import hashlib
import math


QUERY = 208


def compact_inputs(np, core, packed, vocabulary):
    """Return compact exact inputs, eligible flags, and parent age bands.

    No labels enter this function. The frozen predictor builds the input
    matrix. Packing removes storage redundancy without rounding any input.
    """
    features, has_context = core.features(packed, vocabulary, query=QUERY)
    payload = features[:, :core.PAYLOAD]
    metadata = features[:, core.PAYLOAD:].reshape(len(features), 105, 3)
    present, dlc_fraction, age = (metadata[:, :, index] for index in range(3))
    eligible = present.astype(bool)
    if not np.array_equal(has_context, eligible.any(axis=1)):
        raise ValueError('Frozen context availability does not match its inputs')
    dlc = dlc_fraction * 8
    if not (
        np.all((payload == 0) | (payload == 1))
        and np.array_equal(present, eligible)
        and np.all((dlc >= 0) & (dlc <= 8) & (dlc == np.floor(dlc)))
        and np.all(age[~eligible] == 0)
    ):
        raise ValueError('Frozen input layout cannot be encoded losslessly')

    payload_bytes = np.packbits(payload.astype(bool), axis=1, bitorder='little')
    presence_bytes = np.packbits(eligible, axis=1, bitorder='little')
    dlc_bytes = dlc.astype(np.uint8)
    # The predictor treats the two IEEE zero representations identically.
    age_bytes = np.ascontiguousarray(np.where(age == 0, 0., age), dtype='<f8')
    exact = [
        bits.tobytes() + presence.tobytes() + lengths.tobytes() + ages.tobytes()
        for bits, presence, lengths, ages in zip(
            payload_bytes, presence_bytes, dlc_bytes, age_bytes, strict=True
        )
    ]
    # Band 0 means unavailable. The remaining bands are [0,10ms),
    # [10ms,100ms), and [100ms,1s] under the frozen age transformation.
    cuts = np.log1p(np.array([0.01, 0.1])) / math.log(2.)
    bands = np.where(eligible, np.searchsorted(cuts, age, side='right') + 1, 0)
    return exact, eligible, bands.astype(np.uint8)


def context_digest(exact_input):
    """Index candidate matches. Verify exact bytes before counting a match."""
    return hashlib.sha256(exact_input).digest()


def capture_contexts(np, core, raw, frames, binding, vocabulary, *, intern, check):
    """Consume all rows and keep exact keys only for diagnostic ON populations."""
    if len(frames) != binding['raw_rows']:
        raise ValueError('Whole capture row count mismatch')
    builder = raw.CausalSnapshots(vocabulary, binding['capture'])
    groups = ('benign_off', 'benign_on', 'attack_off', 'attack_on',
              'benign_unknown_state', 'attack_unknown_state')
    counts = {group: 0 for group in groups}
    ages = {group: np.zeros((105, 4), dtype=np.int64) for group in groups}
    # One entry per query opportunity. None breaks a contiguous match run.
    on_sequence = []
    for start in range(0, len(frames), 512):
        check()
        snapshots = []
        for row in range(start, min(start + 512, len(frames))):
            frame = frames[row]
            if binding['role'] == 'benign' and int(frame['label']) > 0:
                raise ValueError('Attack label in benign capture')
            query = int(frame['can_id']) == QUERY
            snapshot = builder.observe(
                frame['timestamp'], frame['can_id'], frame['dlc'], frame['payload'],
                row, emit=query,
            )
            if query:
                snapshots.append(snapshot)

        for offset in range(0, len(snapshots), 128):
            check()
            batch = snapshots[offset:offset + 128]
            packed = raw.stack_snapshots(batch, len(vocabulary))
            keys, _, bands = compact_inputs(np, core, packed, vocabulary)
            for snapshot, key, band in zip(batch, keys, bands, strict=True):
                positive = int(frames[int(snapshot['source_row'])]['label']) > 0
                if snapshot['dlc'] < 3:
                    group = 'attack_unknown_state' if positive else 'benign_unknown_state'
                else:
                    state = 'on' if int(snapshot['payload'][2]) & 8 else 'off'
                    group = f"{'attack' if positive else 'benign'}_{state}"
                counts[group] += 1
                ages[group][np.arange(105), band] += 1
                if group == 'attack_on' or group == 'benign_on' and binding['role'] == 'benign':
                    on_sequence.append(intern(key))
                else:
                    on_sequence.append(None)
    if sum(counts.values()) != binding['matching_query208']:
        raise ValueError('Whole query opportunity count mismatch')
    return counts, {group: table.tolist() for group, table in ages.items()}, on_sequence


def compare_captures(np, core, raw, bindings, vocabulary, *, open_capture, calibration,
                     max_exact_keys, check, fitting_batches=()):
    """Summarize exact cross-role ON overlap and all per-parent age strata.

    The owner must validate the admitted whole-capture inventory and hashes.
    Python's bytes dictionary verifies equality even if internal hashes collide.
    A hard key cap prevents unbounded retention on unexpectedly large populations.
    """
    exact = {}
    sequences = {}
    results = {}
    attack_keys = set()
    clean_keys = set()
    calibration_keys = set()
    fitting_keys = set()
    fitting_any_target_keys = set()
    no_external_context_keys = set()
    fitting = {}

    def intern(key):
        if key not in exact:
            if len(exact) >= max_exact_keys:
                raise ValueError('Admitted exact-key budget exceeded')
            exact[key] = len(exact)
        index = exact[key]
        if not any(key[840:854]):
            no_external_context_keys.add(index)
        return index

    for name, packed in fitting_batches:
        check()
        if name in fitting:
            raise ValueError('Repeated selected fitting capture')
        keys, _, bands = compact_inputs(np, core, packed, vocabulary)
        state = (packed['payload'][:, 2] & 8) != 0
        transmitted = packed['dlc'] >= 3
        for key, on, observed in zip(keys, state, transmitted, strict=True):
            if observed:
                index = intern(key)
                fitting_any_target_keys.add(index)
                if on:
                    fitting_keys.add(index)
        by_state = {}
        for group, rows in (
            ('on', state & transmitted),
            ('off', ~state & transmitted),
            ('unknown_state', ~transmitted),
        ):
            table = np.stack([(bands[rows] == band).sum(axis=0) for band in range(4)], axis=1)
            by_state[group] = dict(count=int(rows.sum()), parent_age_counts=table.tolist())
        fitting[name] = by_state

    for binding in bindings:
        name = binding['capture']
        if name in results:
            raise ValueError('Repeated capture')
        with open_capture(binding) as frames:
            counts, age_counts, sequence = capture_contexts(
                np, core, raw, frames, binding, vocabulary, intern=intern, check=check,
            )
        results[name] = dict(role=binding['role'], counts=counts, parent_age_counts=age_counts)
        sequences[name] = sequence
        if name in calibration:
            index = calibration_keys
        else:
            index = attack_keys if binding['role'] == 'attack' else clean_keys
        index.update(key for key in sequence if key is not None)

    for name, sequence in sequences.items():
        result = results[name]
        reference = clean_keys if result['role'] == 'attack' else attack_keys
        hits = runs = calibration_hits = fitting_hits = fitting_any_hits = fallback_hits = 0
        previous_hit = False
        for key in sequence:
            hit = key in reference
            hits += hit
            fallback_hits += hit and key in no_external_context_keys
            runs += hit and not previous_hit
            previous_hit = hit
            if name not in calibration:
                calibration_hits += key in calibration_keys
            fitting_hits += key in fitting_keys
            fitting_any_hits += key in fitting_any_target_keys
        result.update(
            exact_on_comparison='clean' if result['role'] == 'attack' else 'attack',
            exact_on_matches=hits,
            exact_on_matches_without_external_context=fallback_hits,
            contiguous_matching_query_runs=runs,
            exact_calibration_on_matches=None if name in calibration else calibration_hits,
            exact_selected_fit_on_matches=fitting_hits if fitting else None,
            exact_selected_fit_any_target_matches=fitting_any_hits if fitting else None,
        )

    return dict(
        parent_ids=[int(can_id) for can_id in vocabulary if can_id != QUERY],
        unique_exact_on_inputs=len(exact),
        selected_fitting_captures=fitting,
        captures=results,
    )
