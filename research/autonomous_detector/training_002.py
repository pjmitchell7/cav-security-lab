"""002 training objectives; real-data callers must acquire numerical ownership.

No dataset, checkpoint, calibration or GPU is opened by importing this module.
The B loss is bit mean -> field mean within source row -> source-row mean.
Its detection evidence is separately defined as a TOTAL-nat likelihood ratio.
"""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '2'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import random
import numpy as np
import torch
from torch.nn import functional as F


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def tensor_dict(values, device):
    return {key: torch.as_tensor(value, device=device) for key, value in values.items()}


def metadata_modes(global_rows, field_codes, epoch):
    """The prescribed modality does not depend on batching or score outcomes."""
    rows, fields = np.asarray(global_rows), np.asarray(field_codes)
    if rows.shape != fields.shape or rows.ndim != 1:
        raise ValueError('Aligned row and field identity vectors required')
    if not np.issubdtype(rows.dtype, np.integer) or not np.issubdtype(fields.dtype, np.integer):
        raise ValueError('Exact integer row/field identities required')
    if np.any(rows < 0) or np.any(fields <= 0) or type(epoch) is not int or epoch < 0:
        raise ValueError('Invalid source identity or epoch')
    return (rows % 2 + fields % 2 + epoch % 2) % 2 == 0


def query_pairs(packed, layout, qualification):
    """Every task-active qualified field, deterministically ordered by row/code."""
    rows, fields = [], []
    for row, (ident, dlc) in enumerate(zip(packed['can_id'], packed['dlc'])):
        for index in layout.groups.get(int(ident), ()):
            spec = layout.specs[int(index)]
            key = str(spec['global_index'])
            if key not in qualification:
                raise ValueError('Qualification manifest is incomplete')
            if qualification[key]['qualified'] and int(dlc) in spec['task_dlcs']:
                rows.append(row)
                fields.append(int(index)+1)
    return np.asarray(rows, np.int64), np.asarray(fields, np.int64)


def grouped_field_loss(field_losses, row_indices, available, source_rows):
    """Equal source-row weighting, regardless of its field or bit count."""
    if field_losses.ndim != 1 or row_indices.shape != field_losses.shape or available.shape != field_losses.shape:
        raise ValueError('Aligned field losses, rows and availability required')
    if row_indices.dtype != torch.int64 or available.dtype != torch.bool or type(source_rows) is not int or source_rows < 1:
        raise ValueError('Invalid grouping types')
    if any(v.device != field_losses.device for v in (row_indices, available)):
        raise ValueError('Grouping tensors must share device')
    if torch.any((row_indices < 0) | (row_indices >= source_rows)).item():
        raise ValueError('Query row outside original minibatch')
    if not torch.isfinite(field_losses[available]).all().item():
        raise ValueError('Nonfinite available field loss')
    if not available.any().item():
        return {'loss': None, 'available_rows': 0, 'available_fields': 0}
    values, rows = field_losses[available], row_indices[available]
    sums = torch.zeros(source_rows, dtype=values.dtype, device=values.device).index_add(0, rows, values)
    counts = torch.zeros(source_rows, dtype=values.dtype, device=values.device).index_add(0, rows, torch.ones_like(values))
    use = counts > 0
    return {'loss': (sums[use]/counts[use]).mean(),
            'available_rows': int(use.sum().item()), 'available_fields': int(available.sum().item())}


def a_training_loss(model, packed, fitting_counts):
    import features_002 as features
    from network_002 import masked_row_bce
    inputs, target, available, warnings = features.a_batch(packed, fitting_counts)
    device = model.base_logits.device
    output = model(**tensor_dict(inputs, device))
    expected = torch.as_tensor(available, device=device)
    expected_warning = torch.as_tensor(warnings['core_unavailable'], device=device)
    if not torch.equal(output['available'], expected) or not torch.equal(output['history_warning'], expected_warning):
        raise ValueError('A feature/network support definitions differ')
    result = masked_row_bce(output['logits'], torch.as_tensor(target, device=device), output['available'])
    return dict(result, original_rows=len(target), required_warning_rows=int(expected_warning.sum().item()))


def b_training_loss(model, packed, layout, qualification, epoch):
    """All eligible field queries; two shared row-level history encodings."""
    import features_002 as features
    rows, fields = query_pairs(packed, layout, qualification)
    n = len(packed['can_id'])
    if not n:
        raise ValueError('Empty original row minibatch')
    if 'global_row' not in packed:
        raise ValueError('Stable concatenated fitting-row identities required')
    if not len(rows):
        return {'loss': None, 'available_rows': 0, 'available_fields': 0, 'available_bits': 0,
                'original_rows': n, 'qualified_queries': 0, 'metadata_fields': 0, 'full_fields': 0}
    modes = metadata_modes(np.asarray(packed['global_row'])[rows], fields, epoch)
    query, diagnostics = features.b_query_batch(packed, rows, fields, qualification, layout)
    row_values = features.b_row_batch(packed, metadata_only=False)
    device = model.base_logits.device
    row_tensors, query_tensors = tensor_dict(row_values, device), tensor_dict(query, device)
    query_rows = torch.as_tensor(rows, dtype=torch.int64, device=device)
    losses, group_rows, availability = [], [], []
    total_bits = 0
    modality_counts = {}
    for metadata in (False, True):
        indices = np.flatnonzero(modes == metadata)
        if not len(indices):
            modality_counts[metadata] = 0
            continue
        take = torch.as_tensor(indices, dtype=torch.int64, device=device)
        state = model.encode_history(
            query_id=row_tensors['query_id'], history_bits=row_tensors['history_bits'],
            history_masks=row_tensors['history_masks'], history_id_codes=row_tensors['history_id_codes'],
            history_age_seconds=row_tensors['history_age_seconds'], history_present=row_tensors['history_present'],
            history_dlc=row_tensors['history_dlc'],
            metadata_only=torch.full((n,), metadata, dtype=torch.bool, device=device))
        output = model.forward_queries(
            state, query_rows[take], query_tensors['field_codes'][take],
            query_tensors['target_mask'][take], query_tensors['alias_mask'][take],
            row_tensors['current_bits'], row_tensors['current_mask'], row_tensors['current_dlc'],
            query_tensors['task_qualified'][take])
        expected = torch.as_tensor(diagnostics['relational_available'][indices], device=device)
        if not torch.equal(output['available'], expected):
            raise ValueError('B feature/network availability definitions differ')
        mask = query_tensors['target_mask'][take] & output['available'][:, None]
        safe_logits = torch.where(mask, output['logits'], 0)
        truth = torch.where(mask, row_tensors['current_bits'][query_rows[take]], 0)
        bit_loss = F.binary_cross_entropy_with_logits(safe_logits, truth, reduction='none')
        field_loss = (bit_loss*mask).sum(1)/mask.sum(1).clamp_min(1)
        losses.append(field_loss)
        group_rows.append(query_rows[take])
        availability.append(output['available'])
        total_bits += int(mask.sum().item())
        modality_counts[metadata] = int(output['available'].sum().item())
    result = grouped_field_loss(torch.cat(losses), torch.cat(group_rows), torch.cat(availability), n)
    return dict(result, available_bits=total_bits, original_rows=n, qualified_queries=len(rows),
                metadata_fields=modality_counts.get(True, 0), full_fields=modality_counts.get(False, 0))
