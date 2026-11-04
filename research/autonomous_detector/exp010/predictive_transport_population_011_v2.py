"""Draft complete four-capture diagnostic composition, no ownership authority.

Only authenticated providers may supply inputs. Checkpoint callbacks do not
grant resume; an owner must persist/hash complete records and admit resources.
"""
from coordinate_parent_rank_011 import need
from predictive_transport_fit_011 import fit_bundle
from predictive_transport_reduce_011 import reduce_head
from predictive_transport_capture_011 import capture_report, class_report
from wire_coordinate_context_010 import PARTITIONS
from wire_partition_selection_010_v2 import CAPTURES

FIT = CAPTURES[3:]


def evaluate_population(np, provider, *, log_ndtr, check=lambda: None,
                        checkpoint=lambda partition, query, records: None, restored=None):
    need(tuple(provider.bindings) == FIT, 'Canonical four whole fitting captures')
    provider.prepare_summaries()
    restored={} if restored is None else restored
    need(type(restored) is dict and all(type(key) is tuple and len(key)==2 and key[0] in PARTITIONS and key[1] in provider.vocabulary for key in restored),'Explicit externally authenticated complete query restore map ONLY')
    raw = {}
    for capture in FIT:
        check()
        with provider.capture_scope(capture):
            index = provider.active_index
            known = {query: len(index.rows_by_query[query]) for query in provider.vocabulary}
            unknown_rows = index.unknown_rows
            unknown_bits = 0
            for start in range(0, len(index.raw), 65536):
                check()
                chunk = index.raw[start:start+65536]
                unknown = ~np.isin(chunk['can_id'], index.vocabulary)
                unknown_bits += 8*int(np.sum(chunk['dlc'][unknown], dtype=np.int64))
            raw[capture] = dict(raw_rows=len(index.raw),
                                raw_active_bits=provider.capture_active_bits(capture),
                                known_query_rows=known, unknown_rows=unknown_rows,
                                unknown_active_bits=unknown_bits)
    classes = []
    for partition in PARTITIONS:
        per_capture = {capture: [] for capture in FIT}
        for query in provider.vocabulary:
            if (partition,query) in restored:
                query_records=restored[(partition,query)]
                _validate_restored(provider,partition,query,query_records)
                for row in query_records:
                    for record in row['records']:per_capture[row['capture']].append((record['field'],record['losses']))
                continue
            query_records = []
            for heldout in FIT:
                train = tuple(capture for capture in FIT if capture != heldout)
                view = provider.selected_view(query, partition, train)
                records = []
                for field in provider.fields(query, partition):
                    check()
                    model, selection = fit_bundle(np, view.for_target(field), train, check=check)
                    parents = () if model.parent is None else (model.parent,)
                    counts = provider.countset(field, parents, heldout, train)
                    # Counts must carry exactly the fitted context, complete
                    # heldout population and explicit disjoint-role provenance.
                    proof = counts.provenance
                    need(proof['capture'] == heldout and proof['model_fitroles'] == train
                         and proof['target'] == field and proof['parents'] == parents
                         and proof['complete'] is True and proof['opportunities'] == counts.rows,
                         'Complete heldout counts bound to selected model inputs')
                    domains = provider.output_domains(field, train)
                    query_counts = tuple((capture, dict(provider.bindings[capture].query_selected_counts)[query])
                                         for capture in train)
                    result = reduce_head(np, model, counts, domains, query_counts,
                                         log_ndtr=log_ndtr, check=check)
                    per_capture[heldout].append((field, result))
                    records.append(dict(field=field, model=model, parent_selection=selection,
                                        losses=result, population_provenance=proof))
                query_records.append(dict(capture=heldout, fitroles=train, records=tuple(records)))
            # ALL four heldouts/heads finish before an atomic query checkpoint.
            # Models need not survive beyond its persisted inference snapshot.
            _validate_restored(provider,partition,query,tuple(query_records))
            checkpoint(partition, query, tuple(query_records))
        captures = []
        expected = tuple(field for query in provider.vocabulary
                         for field in provider.fields(query, partition))
        for heldout in FIT:
            captures.append(capture_report(heldout, partition,
                             tuple(capture for capture in FIT if capture != heldout),
                             tuple(per_capture[heldout]), expected, **raw[heldout]))
        classes.append(dict(partition=partition, captures=tuple(captures),
                            decision=class_report(partition, tuple(captures), FIT)))
    return dict(classes=tuple(classes), raw_counters=raw,
                detector_target_verified=False, operational_evidence_certified=False,
                scope='Complete normal-only diagnostic; no reference/cut/test or attack evaluation')


def _validate_restored(provider,partition,query,records):
    """Semantic bounds only; owner MUST authenticate bytes/chain/source/grant.

    No on-disk discovery/retry or implicit authority. Completed query records
    alone restore additive diagnostic losses; unfinished query work is replayed.
    """
    import math
    from predictive_transport_capture_011 import GROUPS
    from predictive_transport_reduce_011 import ARMS
    fields=provider.fields(query,partition)
    need(type(records) is tuple and tuple(row['capture'] for row in records)==FIT,'ALL four canonical heldout query records')
    for row in records:
        train=tuple(c for c in FIT if c!=row['capture'])
        need(tuple(row['fitroles'])==train and tuple(r['field'] for r in row['records'])==fields,'Exact query field inventory and disjoint roles')
        for record in row['records']:
            model=record['model'];loss=record['losses'];field=record['field']
            need(model.target==field and model.fitroles==train and model.operational_evidence_certified is False and 0<=model.matched_rows<=model.selected_rows<=768,'Model target/roles/selected bounds')
            need(tuple(c for c,n in model.matched_capture_counts)==train and sum(n for c,n in model.matched_capture_counts)==model.matched_rows,'Matched capture conservation')
            need(model.parent is None or model.parent.query!=field.query or not(model.parent.mask&field.mask),'Target physically excluded from parent')
            need(type(loss['rows']) is int and loss['rows']>=0 and set(loss['groups'])==set(GROUPS) and loss['groups']['full']['opportunities']==loss['rows'],'Complete restored head population')
            for name in GROUPS:
                g=loss['groups'][name]
                need(type(g['opportunities']) is int and 0<=g['opportunities']<=loss['rows'] and g['active_bits']==g['opportunities']*len(field.bits),'Exact stratum bit units')
                need(g['prediction_available']+sum(g['unavailable_by_reason'].values())==g['opportunities'],'All prediction/prior rows retained')
                need(set(g['total_nll'])==set(ARMS) and all(type(v) in (float,int) and math.isfinite(v) and v>=0 for v in g['total_nll'].values()),'Finite complete allarm totals')
            need(sum(loss['groups'][name]['opportunities'] for name in ('count_floor_failure','range_only_failure','old_optimistic_pass'))==loss['rows'],'All old-policy opportunities partition exactly')
