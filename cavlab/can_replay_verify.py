"""Read-only reconciliation of supervised replay artifacts and launcher evidence."""

from collections import Counter
import json
import math
from pathlib import Path

from .can_supervised_replay import RowSet, digest
from .can_supervision import SupervisorConfig
from .can_worker import _bounded_json


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate_json_key')
        result[key] = value
    return result


def _json(data):
    def reject(_):
        raise ValueError('nonfinite_json_constant')
    value = json.loads(data, object_pairs_hook=_pairs, parse_constant=reject)
    if type(value) is not dict:
        raise ValueError('expected_json_object')
    _bounded_json(value)
    return value


def verify_artifacts(directory, launcher=None):
    directory = Path(directory).resolve()
    marker = _json((directory/'completion.json').read_bytes())
    checksums = _json((directory/'checksums.json').read_bytes())
    if (marker.get('schema_version') != 1 or checksums.get('schema_version') != 1
            or marker.get('checksums_sha256') != digest(directory/'checksums.json')
            or checksums.get('run_id') != marker.get('run_id')):
        raise ValueError('artifact_marker_identity')
    for key in ('schema_version','writer_generation','last_seq','event_count'):
        if type(marker.get(key)) is not int or marker[key] < 0:
            raise ValueError('marker_integer_fields')
    files = checksums.get('files')
    if type(files) is not dict or set(files) != {'events.jsonl','summary.json','summary.md','config.json'}:
        raise ValueError('artifact_file_set')
    for name, expected in files.items():
        path = directory/name
        if path.resolve().parent != directory or digest(path) != expected:
            raise ValueError('artifact_hash_mismatch:'+name)
    summary = _json((directory/'summary.json').read_bytes())
    config = _json((directory/'config.json').read_bytes())
    run_id = marker['run_id']
    if (summary.get('schema_version') != 2 or config.get('schema_version') != 2
            or summary.get('run_id') != run_id or config.get('run_id') != run_id
            or summary.get('status') != marker.get('status')
            or summary['threshold'] != config['settings']['threshold']):
        raise ValueError('summary_config_identity')
    if (summary['status'] not in ('completed', 'failed')
            or summary.get('source_code_sha256') != config.get('source_code_sha256')):
        raise ValueError('status_or_source_code_identity')
    if (summary.get('bundle_manifest_sha256') != config.get('bundle_manifest_sha256')
            or summary.get('bundle_inputs_sha256') != config.get('bundle_inputs_sha256')):
        raise ValueError('bundle_identity_disagreement')
    SupervisorConfig(**config['settings'])
    code_map = summary.get('source_code_sha256')
    if (type(code_map) is not dict or not code_map
            or any(type(value) is not str or len(value) != 64
                   or any(char not in '0123456789abcdef' for char in value) for value in code_map.values())):
        raise ValueError('required_source_code_identity')
    reports = {report['capture']: report for report in summary['captures']}
    if len(reports) != len(summary['captures']) or not 1 <= len(reports) <= 64:
        raise ValueError('capture_identity_or_budget')
    sources = config.get('sources')
    if type(sources) is not list or len(sources) != len(reports):
        raise ValueError('configured_source_identity')
    expected_sources = {source['capture']: source for source in sources}
    if set(expected_sources) != set(reports) or len(expected_sources) != len(sources):
        raise ValueError('configured_source_identity')
    for name, report in reports.items():
        if (expected_sources[name]['sha256'] != report['source_sha256']
                or expected_sources[name]['selected_rows'] != report['selected_rows']):
            raise ValueError('configured_source_identity')
    counts = summary['counts']
    if any(type(value) is not int or value < 0 for value in counts.values()):
        raise ValueError('nonnegative_integer_window_counts')
    generated = counts['generated']
    if type(generated) is not int or not 0 <= generated <= 4_000_000:
        raise ValueError('generated_budget')
    seen = bytearray(generated)
    supports = {}
    derived = {}
    for name, report in reports.items():
        selected = report['selected_rows']
        if type(selected) is not int or not 0 <= selected <= 2_000_000:
            raise ValueError('row_budget')
        if any(type(report[key]) is not int or report[key] < 0 for key in
               ('available_rows','consumed_rows','unread_rows','accepted_rows','rejected_rows',
                'generated_windows','generated_positive_windows','positive_windows_without_finite_result',
                'unique_finite_frames','unique_timely_frames','unique_acknowledged_finite_frames',
                'accepted_frames_outside_generated_windows')):
            raise ValueError('nonnegative_integer_capture_counts')
        if report['selected_rows'] > report['available_rows']:
            raise ValueError('selection_exceeds_available')
        if any(type(value) is not int or value < 0 for field in
               ('outcomes','reasons','finite_model_confusion') for value in report[field].values()):
            raise ValueError('nonnegative_integer_capture_counts')
        if (selected != report['consumed_rows']+report['unread_rows']
                or report['consumed_rows'] != report['accepted_rows']+report['rejected_rows']):
            raise ValueError('source_accounting')
        supports[name] = dict(finite=RowSet(selected), timely=RowSet(selected))
        derived[name] = dict(categories=Counter(), reasons=Counter(), confusion=dict(tp=0,fp=0,tn=0,fn=0),
                             generated=0, positive=0, lost_positive=0, positive_alarms=0,
                             windowed=RowSet(selected))
    totals = Counter()
    lines = 0
    saved_capture_reports = {}
    with (directory/'events.jsonl').open('rb') as stream:
        while True:
            line = stream.readline(65538)
            if not line:
                break
            if len(line) > 65537 or not line.endswith(b'\n'):
                raise ValueError('incomplete_or_oversized_evidence_line')
            event = _json(line)
            lines += 1
            if event.get('evidence_sequence') != lines or event.get('run_id') != run_id:
                raise ValueError('evidence_sequence_or_identity')
            if event.get('type') != 'window_outcome':
                if event.get('type') == 'capture_summary':
                    name = event['capture_id']
                    if name not in reports or name in saved_capture_reports or event['report'] != reports[name]:
                        raise ValueError('capture_summary_event_identity')
                    saved_capture_reports[name] = event['report']
                elif event.get('type') not in {'lifecycle','source_reset'}:
                    raise ValueError('unknown_evidence_type')
                continue
            window = event['window_id']
            if type(window) is not int or not 1 <= window <= generated or seen[window-1]:
                raise ValueError('duplicate_or_unknown_window')
            seen[window-1] = 1
            name = event['capture_id']
            if name not in reports or event['source_sha256'] != reports[name]['source_sha256']:
                raise ValueError('window_capture_identity')
            first, last = event['first_row'], event['after_last_row']
            if (type(first) is not int or type(last) is not int or last-first != 64
                    or first < 0 or last > reports[name]['consumed_rows']):
                raise ValueError('window_original_row_support')
            category, score, alarm = event['category'], event['score'], event['model_alarm']
            if category not in {'timely_finite','delayed_finite','discarded','unavailable'}:
                raise ValueError('outcome_category')
            positive = event['post_score_attack_label']
            if type(positive) is not bool:
                raise ValueError('nonbinary_post_score_label')
            item = derived[name]
            item['generated'] += 1
            item['positive'] += int(positive)
            item['categories'][category] += 1
            item['reasons'][event['reason']] += 1
            item['windowed'].mark(first,last)
            totals[category] += 1
            finite = category in {'timely_finite','delayed_finite'}
            if finite:
                if (type(score) not in (float,int) or not math.isfinite(score) or score < 0
                        or type(alarm) is not bool or alarm != (score > summary['threshold'])):
                    raise ValueError('finite_score_decision')
                if (type(event['received_at']) not in (float,int)
                        or event['received_at'] < event['ready_at']
                        or event['dispatch_at'] < event['ready_at']
                        or event['dispatch_at'] > event['received_at']
                        or event['received_at'] > event['dispatch_at']+config['settings']['hard_timeout_s']
                        or event['terminal_at'] != event['received_at']):
                    raise ValueError('result_clock_order')
                timely = event['received_at']-event['ready_at'] <= config['settings']['soft_age_s']
                if timely != (category == 'timely_finite'):
                    raise ValueError('soft_deadline_classification')
                item['confusion'][('t' if alarm==positive else 'f')+('p' if alarm else 'n')] += 1
                item['positive_alarms'] += int(positive and alarm)
                supports[name]['finite'].mark(first,last)
                if timely:
                    supports[name]['timely'].mark(first,last)
            else:
                if score is not None or alarm is not None or event['received_at'] is not None:
                    raise ValueError('no_result_must_remain_unavailable')
                item['lost_positive'] += int(positive)
                if (type(event['terminal_at']) not in (float,int)
                        or event['terminal_at'] < event['ready_at']):
                    raise ValueError('terminal_clock_order')
    if (lines != marker['event_count'] or lines != marker['last_seq']
            or summary['evidence']['produced'] != lines
            or summary['evidence']['acknowledged'] != lines
            or summary['evidence']['undelivered'] != 0
            or counts['pending'] != 0 or counts['active'] != 0
            or sum(seen) != generated or counts['terminal'] != generated):
        raise ValueError('final_window_or_evidence_conservation')
    if summary.get('capture_summaries_in_events') is True and set(saved_capture_reports) != set(reports):
        raise ValueError('missing_capture_summary_events')
    if any(totals[category] != counts[category] for category in
           ('timely_finite','delayed_finite','discarded','unavailable')):
        raise ValueError('global_category_reconciliation')
    for name, item in derived.items():
        report = reports[name]
        if (item['generated'] != report['generated_windows']
                or dict(item['categories']) != report['outcomes']
                or dict(item['reasons']) != report['reasons']
                or item['confusion'] != report['finite_model_confusion']
                or item['positive'] != report['generated_positive_windows']
                or item['lost_positive'] != report['positive_windows_without_finite_result']
                or supports[name]['finite'].count != report['unique_finite_frames']
                or supports[name]['finite'].count != report['unique_acknowledged_finite_frames']
                or supports[name]['timely'].count != report['unique_timely_frames']
                or report['accepted_rows']-item['windowed'].count != report['accepted_frames_outside_generated_windows']
                or report['unconditional_attack_window_recall'] !=
                   (item['positive_alarms']/item['positive'] if item['positive'] else None)):
            raise ValueError('capture_result_reconciliation:'+name)
        finite_alarms = report.get('positive_windows_with_finite_alarm',item['positive_alarms'])
        delivered = report.get('positive_windows_with_delivered_alarm')
        if finite_alarms != item['positive_alarms'] or type(finite_alarms) is not int:
            raise ValueError('finite_alarm_numerator')
        if delivered is not None:
            if (type(delivered) is not int or not 0 <= delivered <= finite_alarms
                    or report['delivery_deadline_attack_window_recall'] !=
                       (delivered/item['positive'] if item['positive'] else None)):
                raise ValueError('parent_delivery_numerator_bounds')
    operational = None
    if launcher is not None:
        receipt = _json(Path(launcher).read_bytes())
        final = receipt.get('supervisor_final')
        exits = final.get('scorer_exits') if type(final) is dict else None
        operational = bool(summary['status'] == 'completed'
                           and receipt.get('exit_code') == 0 and type(receipt.get('exit_code')) is int
                           and type(final) is dict and final.get('run_id') == run_id
                           and final.get('operational_success') is True
                           and final.get('exit_code') == 0 and type(final.get('exit_code')) is int
                           and final.get('artifact_commit_acknowledged') is True
                           and final.get('writer_exit_code') == 0 and type(final.get('writer_exit_code')) is int
                           and final.get('writer_forced', False) is False
                           and type(exits) is list and bool(exits)
                           and exits == summary['scorer_exits']
                           and type(exits[-1]['exit_code']) is int and exits[-1]['exit_code'] == 0
                           and exits[-1]['forced'] is False)
    return dict(run_id=run_id, artifact_consistent=True, events=lines, windows=generated,
                operational_success=operational,
                shutdown_verification='unverified_without_launcher' if launcher is None else
                                      ('verified' if operational else 'failed'),
                status=summary['status'],
                reconciled_metrics=['source/capture identity and row accounting',
                                    'window identity/outcomes, finite confusion and threshold decisions',
                                    'unconditional generated-window recall and finite/timely row unions',
                                    'acknowledged finite coverage at complete evidence finalization',
                                    'line sequences and artifact hashes'],
                parent_reported_metrics=['per-window flush ACK ages and delivery-deadline timing',
                                        'producer lateness, pauses, and loop/worker age histograms',
                                        'unknown-ID warnings'],
                note='Delivery numerator bounds are checked; ACK timing is not independently reconstructed.')

