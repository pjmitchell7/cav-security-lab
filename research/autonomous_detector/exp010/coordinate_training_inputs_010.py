"""One-query selected-row view for EXP010; no file I/O, fitting or imports of NumPy.

The caller authenticates immutable cache identities and capture-role provenance.
Missing/stale parent observations are None, never a numeric zero or a dropped row.
"""
from dataclasses import dataclass
import hashlib
import json
from wire_coordinate_context_010 import Snapshot, PARTITIONS, active_fields


def need(ok, message):
    if not ok: raise ValueError(message)


@dataclass(frozen=True)
class QueryRows:
    query: int
    partition: str
    fitting_captures: tuple
    identities: tuple
    targets: tuple
    values: tuple
    candidates: tuple
    parent_values: tuple
    identity_sha256: str

    def for_target(self, target, aliases=()):
        """Retain every row where this exact active block exists; report others.

        No parent-completeness filtering occurs. The model producer must account
        for absent target blocks in whole-frame coverage and all active blocks.
        """
        need(target in self.targets, 'Target is an observed active coordinate')
        aliases = tuple(aliases)
        blocked = {}
        for field in (target,)+aliases:
            blocked[field.query] = blocked.get(field.query, 0) | field.mask
        allowed = tuple(i for i, field in enumerate(self.candidates)
                        if not field.mask & blocked.get(field.query, 0))
        target_at = self.targets.index(target)
        rows = tuple(i for i, row in enumerate(self.values) if row[target_at] is not None)
        return dict(target=target, identities=tuple(self.identities[i] for i in rows),
                    target_codes=tuple(self.values[i][target_at] for i in rows),
                    candidates=tuple(self.candidates[j] for j in allowed),
                    parent_codes=tuple(tuple(self.parent_values[i][j] for j in allowed) for i in rows),
                    source_row_indices=rows, total_query_rows=len(self.identities),
                    target_absent_rows=len(self.identities)-len(rows),
                    identity_sha256=self.identity_sha256,
                    parent_missing_policy='NONE_RETAINS_ROW_AND_REQUIRES_UNCERTAINTY')


def selected_query_rows(snapshots, fitting_captures, query, partition):
    """Build only one query, <=256 selected rows per fitting capture.

    Non-fitting snapshots and other queries are rejected instead of silently
    filtered. Filtering authenticated records to one query is an owner duty.
    Field identities retain odd-DLC 8-bit versus full 16-bit distinctions.
    """
    need(type(fitting_captures) is tuple and 2 <= len(fitting_captures) <= 7
         and len(set(fitting_captures)) == len(fitting_captures)
         and all(type(c) is str and c for c in fitting_captures), 'Explicit unique fitting roles')
    need(partition in PARTITIONS and type(query) is int and 0 <= query <= 0x1fffffff,
         'Fixed partition and exact query ID')
    rank = {c:i for i,c in enumerate(fitting_captures)}
    material = []; identities = []; counts = {c:0 for c in fitting_captures}
    vocabulary = None; last = None; target_fields = {}; candidate_fields = {}
    for snapshot in snapshots:
        need(isinstance(snapshot, Snapshot), 'Qualified codec snapshot type')
        frame = snapshot.current
        need(frame.capture in rank and frame.query == query and snapshot.known,
             'Only this known query from explicit fitting roles')
        if vocabulary is None: vocabulary = snapshot.vocabulary
        need(snapshot.vocabulary == vocabulary, 'One immutable ID vocabulary')
        identity = (frame.capture, frame.source_row)
        order = (rank[frame.capture], frame.source_row)
        need(last is None or order > last, 'Unique original row order within ordered fitting captures')
        last = order; counts[frame.capture] += 1
        need(counts[frame.capture] <= 256, 'Immutable selection bound <=256 per query/capture')
        current = {}
        for field in active_fields(query, partition, frame.dlc):
            target_fields[field.key] = field
            current[field.key] = field.extract(frame.payload, frame.dlc)
        available = dict(current)
        for q, prior in snapshot.latest.items():
            need(q != query and q in vocabulary and prior.query == q,
                 'External known ID only; own-query history physically excluded')
            need(prior.capture == frame.capture and 0 <= prior.source_row < frame.source_row
                 and prior.timestamp <= frame.timestamp, 'Causal same-capture parent identity')
            if frame.timestamp-prior.timestamp > 1.: continue
            for field in active_fields(q, partition, prior.dlc):
                candidate_fields[field.key] = field
                available[field.key] = field.extract(prior.payload, prior.dlc)
        for key, field in target_fields.items():
            # Earlier and later current blocks may differ by DLC; only actual
            # present coordinates get values for each row.
            candidate_fields[key] = field
        identities.append(identity); material.append((current, available))
    need(bool(material), 'Nonempty selected query view')
    targets = tuple(target_fields[key] for key in sorted(target_fields))
    candidates = tuple(candidate_fields[key] for key in sorted(candidate_fields))
    need(len(candidates) <= 8*len(vocabulary), 'Bounded fixed-coordinate candidate union')
    values = tuple(tuple(current.get(f.key) for f in targets) for current,_ in material)
    parents = tuple(tuple(available.get(f.key) for f in candidates) for _,available in material)
    payload = json.dumps(identities, separators=(',', ':'), ensure_ascii=True).encode()
    return QueryRows(query, partition, fitting_captures, tuple(identities), targets,
                     values, candidates, parents, hashlib.sha256(payload).hexdigest())
