"""Synthetic integration with the real provider, search and fold controller.

Numerical libraries and exact reviewed module objects are injected by root.
No files, real captures, selection stubs or runtime authority are supplied here.
The constant case deliberately bounds search cost; it cannot forecast variable
parent search, generalization or actual detector performance.
"""
from coordinate_raw_stream_010 import RAW_DTYPE
from wire_coordinate_context_010 import CaptureContext, WireFrame
from wire_partition_selection_010_v2 import CAPTURES


def run(np, log_ndtr, provider_module, fold_module, check=lambda: None):
    vocabulary = (256,)
    roles = CAPTURES[3:]
    raws, snapshots, bindings = {}, {}, []
    states = {(256, bit, state): [0] * 7
              for bit in range(64) for state in (0, 1)}
    for ordinal, capture in enumerate(roles, 3):
        raw = np.zeros(96, dtype=np.dtype(RAW_DTYPE))
        raw['timestamp'] = np.arange(96, dtype=np.float64) / 100
        raw['can_id'] = 256
        raw['dlc'] = 8
        raw['payload'][:] = (3, 5, 7, 11, 13, 17, 19, 23)
        raw['label'] = 255
        raw['dt_bus'] = np.nan
        raw['dt_id'] = np.inf
        context = CaptureContext(vocabulary, capture)
        saved = []
        for row in range(96):
            payload = tuple(int(x) for x in raw[row]['payload'])
            saved.append(context.observe(WireFrame(
                capture, row, float(raw[row]['timestamp']), 256, 8, payload)))
            for bit in range(64):
                states[(256, bit, (payload[bit // 8] >> (bit % 8)) & 1)][ordinal] += 1
        raw.flags.writeable = False
        raws[capture], snapshots[capture] = raw, tuple(saved)
        bindings.append(provider_module.CaptureBinding(
            capture, ordinal, 96, str(ordinal) * 64, 'b' * 64,
            'c' * 64, 96, ((256, 96),)))
    active, opened, closed = set(), [], []

    def selected_loader(binding, query):
        assert binding.capture in roles and query == 256
        return iter(snapshots[binding.capture])

    def raw_loader(binding):
        assert binding.capture in roles and binding.capture not in active
        active.add(binding.capture)
        opened.append(binding.capture)

        def close():
            assert binding.capture in active
            active.remove(binding.capture)
            closed.append(binding.capture)

        return provider_module.RawCapture(
            binding.capture, binding.raw_sha256, raws[binding.capture], close)

    provider = provider_module.FirstFoldProvider(
        np, vocabulary, tuple(bindings), selected_loader, raw_loader,
        state_counts={key: tuple(value) for key, value in states.items()},
        state_census_sha256='d' * 64, check=check)
    try:
        result = fold_module.first_fold(
            np, provider, log_ndtr=log_ndtr, check=check)
        assert result['status'] == 'PRESELECTED_AWAIT_DISJOINT_BENIGN_SCREEN'
        assert result['selected_class'] in ('BYTE', 'WORD_LE', 'WORD_BE')
        assert result['no_reference_cut_validation_reads'] is True
        assert len(result['class_reports']) == 3
        reports = 0
        for record in result['class_reports']:
            assert record['eligible'] is True
            assert record['equal_capture_gain'] == 0
            assert len(record['reports']) == 4
            for report in record['reports']:
                reports += 1
                assert report['capture'] in roles
                assert report['capture'] not in report['model_fitroles']
                assert len(report['model_fitroles']) == 3
                assert report['coverage'] == dict(
                    active_bits=6144, covered_bits=6144,
                    frames=96, fully_covered_frames=96)
                if 'unknown_active_bits' in report:
                    assert report['unknown_active_bits'] == 0
                else:
                    # Querywise reports retain the complete known-query pieces;
                    # prove no unknown mass rather than inventing a missing key.
                    pieces = tuple(piece for query in record['query_records']
                                   for piece in query['reports']
                                   if piece['capture'] == report['capture'])
                    assert len(pieces) == 1
                    assert sum(piece['active_bits'] for piece in pieces) == 6144
                    assert sum(piece['frames'] for piece in pieces) == 96
                assert report['coverage_pass'] is True
                assert report['native_total_nll'] == 0
                assert report['bit_total_nll'] == 0
        assert result['models'] and all(
            route.family == 'constant' for route in result['models']
            if route.selected_rows > 0)
        assert set(opened) == set(roles)
    finally:
        provider.close()
    assert not active and len(opened) == len(closed)
    return dict(
        passed=True, invented_only=True, real_search_engine=True,
        real_provider=True, real_fold_controller=True,
        classes=3, complete_inner_capture_reports=reports,
        rows_per_capture=96, active_bits_per_capture=6144,
        final_models=len(result['models']), selected_class=result['selected_class'],
        all_source_handles_closed=True,
        scope='Constant synthetic positive-path composition only; no variable-parent '
              'runtime forecast, actual CAN fitting, benign outer screen or efficacy')
