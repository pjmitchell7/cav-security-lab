"""002 Torch probability primitives; no calibration, alert or dataset policy.

Physical bit index is8*payload_byte+LSB_bit. A consumes XOR history only.
B masks target/aliases before current encoding and removes the entire own-ID
history before independent message encoding/attention. Historical state may be
shared across field queries within one unchanged-weight forward/backward pass.
It must never be persisted across optimizer updates or serialized as a cache.
"""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '2'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import math
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(2)
UNIFORM_MIXTURE = .05
BIT_ORDER = '8*byte+LSBbit'


def _tensor(value, shape, name, dtype=None, device=None):
    if not isinstance(value, torch.Tensor) or tuple(value.shape) != tuple(shape):
        raise ValueError(name+': unexpected tensor shape')
    if dtype is not None and value.dtype != dtype:
        raise ValueError(name+': unexpected dtype')
    if device is not None and value.device != device:
        raise ValueError(name+': tensors must share device')


def _mask(value, shape, name, device):
    _tensor(value, shape, name, torch.bool, device)


def _codes(value, shape, maximum, name, device):
    _tensor(value, shape, name, torch.int64, device)
    if torch.any((value < 0) | (value > maximum)).item():
        raise ValueError(name+': code outside frozen vocabulary')


def _finite(value, shape, name, device, nonnegative=False):
    _tensor(value, shape, name, device=device)
    if not value.is_floating_point() or not torch.isfinite(value).all().item():
        raise ValueError(name+': finite floating tensor required')
    if nonnegative and torch.any(value < 0).item():
        raise ValueError(name+': nonnegative values required')


def _bits(value, shape, mask, name, device, dtype=torch.float32):
    _tensor(value, shape, name, device=device)
    if value.dtype not in (torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
                           torch.float32, torch.float64):
        raise ValueError(name+': binary numeric tensor required')
    if torch.any(mask & ~((value == 0) | (value == 1))).item():
        raise ValueError(name+': observed entries must be binary')
    return torch.where(mask, value, torch.zeros((), dtype=value.dtype, device=device)).to(dtype)


def dlc_bit_mask(dlc):
    if not isinstance(dlc, torch.Tensor) or dlc.dtype != torch.int64:
        raise ValueError('DLC must be int64 actualbytecount')
    if torch.any((dlc < 0) | (dlc > 8)).item():
        raise ValueError('Classic CAN byte count must be0..8')
    return torch.arange(64, device=dlc.device)//8 < dlc[..., None]


def payload_bits(payload):
    """Convert uint8[...,8] into bool[...,64], explicitly least significant first."""
    if not isinstance(payload, torch.Tensor) or payload.dtype != torch.uint8 or payload.shape[-1:] != (8,):
        raise ValueError('Expected uint8 padded8byte payload')
    shifts = torch.arange(8, device=payload.device)
    return (((payload[..., :, None].to(torch.int64) >> shifts) & 1).reshape(*payload.shape[:-1], 64)).bool()


def jeffreys_bit_logits(ones, counts):
    if not isinstance(ones, torch.Tensor) or not isinstance(counts, torch.Tensor) or ones.shape != counts.shape:
        raise ValueError('Aligned count tensors required')
    if ones.device != counts.device or not torch.isfinite(ones).all().item() or not torch.isfinite(counts).all().item():
        raise ValueError('Finite same-device counts required')
    if torch.any((ones < 0) | (counts < ones) | (ones != ones.round()) | (counts != counts.round())).item():
        raise ValueError('Counts must be integral with0<=ones<=counts')
    return (torch.log(ones.to(torch.float64)+.5)-torch.log((counts-ones).to(torch.float64)+.5)).to(torch.float32)


def change_targets(current_bits, lag_bits, current_mask, lag_masks, presence):
    """Targets/features from native bits; absolute bits never enter ChangeNetwork."""
    n = len(current_bits); device = current_bits.device
    _mask(current_mask, (n, 64), 'current_mask', device)
    _mask(lag_masks, (n, 2, 64), 'lag_masks', device)
    _mask(presence, (n, 2), 'presence', device)
    current = _bits(current_bits, (n, 64), current_mask, 'current_bits', device).bool()
    lag = _bits(lag_bits, (n, 2, 64), lag_masks & presence[..., None], 'lag_bits', device).bool()
    target_mask = current_mask & lag_masks[:, 0] & presence[:, 0, None]
    previous_mask = lag_masks[:, 0] & lag_masks[:, 1] & presence.all(1)[:, None]
    return {'target': (current ^ lag[:, 0]).to(torch.float32), 'target_mask': target_mask,
            'previous_xor': torch.where(previous_mask, lag[:, 0] ^ lag[:, 1], False).to(torch.float32),
            'previous_xor_mask': previous_mask}


def masked_row_bce(logits, targets, available):
    """Mean active-bit BCE within each available row, then mean rows equally."""
    n, width = logits.shape
    _mask(available, (n, width), 'available', logits.device)
    observed = _bits(targets, (n, width), available, 'targets', logits.device, logits.dtype)
    if not torch.isfinite(logits[available]).all().item():
        raise ValueError('Nonfinite available logits')
    per_row = available.sum(1); rows = per_row > 0
    if not rows.any().item():
        return {'loss': None, 'available_rows': 0, 'available_bits': 0}
    # Replace unavailable logits before arithmetic, not just after NaN creation.
    safe_logits = torch.where(available, logits, torch.zeros_like(logits))
    losses = F.binary_cross_entropy_with_logits(safe_logits, observed, reduction='none')
    row_loss = (losses*available).sum(1)/per_row.clamp_min(1)
    return {'loss': row_loss[rows].mean(), 'available_rows': int(rows.sum().item()),
            'available_bits': int(available.sum().item())}


def bit_negative_log_mass(logits, observed_bits, available):
    _mask(available, logits.shape, 'available', logits.device)
    bits = _bits(observed_bits, logits.shape, available, 'observed_bits', logits.device, logits.dtype)
    if not torch.isfinite(logits[available]).all().item():
        raise ValueError('Nonfinite available logits')
    safe = torch.where(available, logits, torch.zeros_like(logits))
    score = F.binary_cross_entropy_with_logits(safe, bits, reduction='none')
    return torch.where(available, score, torch.full_like(score, torch.nan))


def native_field_log_mass(logits, observed_bits, target_mask, observed_mask, row_available):
    """Product Bernoulli unit mass over the exact native field bitset."""
    n = len(logits); device = logits.device
    _tensor(logits, (n, 64), 'logits')
    _mask(target_mask, (n, 64), 'target_mask', device)
    _mask(observed_mask, (n, 64), 'observed_mask', device)
    _mask(row_available, (n,), 'row_available', device)
    width = target_mask.sum(1)
    available = row_available & (width > 0) & (target_mask & ~observed_mask).sum(1).eq(0)
    use = target_mask & available[:, None]
    nll = bit_negative_log_mass(logits, observed_bits, use)
    log_mass = -torch.where(use, nll, torch.zeros_like(nll)).sum(1)
    return {'log_mass': torch.where(available, log_mass, torch.full_like(log_mass, torch.nan)),
            'width': width, 'available': available}


def shared_uniform_ratio(log_pc, log_pm, width, available):
    """Exact .05 shared2^-width prior; score is UNNORMALIZED positive nats."""
    n = len(log_pc); device = log_pc.device
    _tensor(log_pm, (n,), 'log_pm', device=device)
    _tensor(log_pc, (n,), 'log_pc')
    _tensor(width, (n,), 'width', torch.int64, device)
    _mask(available, (n,), 'available', device)
    if not log_pc.is_floating_point() or log_pc.dtype != log_pm.dtype:
        raise ValueError('Log masses must share a floating dtype')
    if torch.any(available & ((width < 1) | (width > 64))).item():
        raise ValueError('Available native field width must be1..64')
    if torch.any(available & (torch.isnan(log_pc) | torch.isnan(log_pm) | (log_pc > 0) | (log_pm > 0))).item():
        raise ValueError('Available log masses must be <=0; negativeinfinity is an exactzero mass')
    lc = torch.where(available, log_pc, torch.zeros_like(log_pc))
    lm = torch.where(available, log_pm, torch.zeros_like(log_pm))
    uniform = -width.to(log_pc.dtype)*math.log(2)
    prior = math.log(UNIFORM_MIXTURE)+uniform
    conditional = torch.logaddexp(math.log1p(-UNIFORM_MIXTURE)+lc, prior)
    marginal = torch.logaddexp(math.log1p(-UNIFORM_MIXTURE)+lm, prior)
    signed = marginal-conditional
    values = {'log_conditional_mixture': conditional, 'log_marginal_mixture': marginal,
              'signed_log_ratio': signed, 'score': signed.clamp_min(0),
              'conditional_learned_responsibility': torch.exp(math.log1p(-UNIFORM_MIXTURE)+lc-conditional),
              'marginal_learned_responsibility': torch.exp(math.log1p(-UNIFORM_MIXTURE)+lm-marginal),
              'conditional_prior_responsibility': torch.exp(prior-conditional),
              'marginal_prior_responsibility': torch.exp(prior-marginal)}
    values = {key: torch.where(available, value, torch.full_like(value, torch.nan)) for key, value in values.items()}
    return dict(values, width=width, available=available)


class _Bases(nn.Module):
    def __init__(self, base_logits, fitting_counts):
        super().__init__()
        if not isinstance(base_logits, torch.Tensor) or base_logits.ndim != 2 or base_logits.shape[1] != 64 or len(base_logits) < 2:
            raise ValueError('Base logits must have shape[V+1,64]')
        if not base_logits.is_floating_point() or not torch.isfinite(base_logits).all().item():
            raise ValueError('Finite fixed base logits required')
        if fitting_counts.shape != base_logits.shape or fitting_counts.device != base_logits.device:
            raise ValueError('Fitting counts must align with base logits')
        if not torch.isfinite(fitting_counts).all().item() or torch.any((fitting_counts < 0) | (fitting_counts != fitting_counts.round())).item():
            raise ValueError('Nonnegative integral fitting counts required')
        if torch.any(fitting_counts[0] != 0).item():
            raise ValueError('Unknown code0 must not have fitting observations')
        self.register_buffer('base_logits', base_logits.detach().clone().to(torch.float32))
        self.register_buffer('fitting_counts', fitting_counts.detach().clone())
        self.vocab_size = len(base_logits)-1
        self.id_embedding = nn.Embedding(self.vocab_size+1, 16, padding_idx=0)


class ChangeNetwork(_Bases):
    INPUT_WIDTH = 327

    def __init__(self, base_logits, fitting_counts):
        super().__init__(base_logits, fitting_counts)
        self.net = nn.Sequential(nn.Linear(self.INPUT_WIDTH+16, 128), nn.ReLU(),
                                 nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 64))

    def forward(self, id_codes, previous_xor, current_mask, lag_masks, ages, presence, dlc):
        n = len(id_codes); device = self.base_logits.device
        _codes(id_codes, (n,), self.vocab_size, 'id_codes', device)
        _mask(current_mask, (n, 64), 'current_mask', device)
        _mask(lag_masks, (n, 2, 64), 'lag_masks', device)
        _mask(presence, (n, 2), 'presence', device)
        _finite(ages, (n, 2), 'ages', device, True)
        _tensor(dlc, (n, 3), 'dlc', torch.int64, device)
        expected = dlc_bit_mask(dlc)
        if torch.any(current_mask & ~expected[:, 0]).item() or torch.any(lag_masks & ~expected[:, 1:]).item():
            raise ValueError('Bit mask exceeds DLC')
        history_masks = lag_masks & presence[..., None]
        xor_mask = history_masks.all(1)
        xor = _bits(previous_xor, (n, 64), xor_mask, 'previous_xor', device)
        encoded_age = torch.where(presence, torch.log1p(ages.clamp(max=1))/math.log(2), 0).to(torch.float32)
        encoded_dlc = torch.cat((dlc[:, :1], torch.where(presence, dlc[:, 1:], 0)), dim=1).float()/8
        features = torch.cat((xor, xor_mask.float(), current_mask.float(), history_masks.flatten(1).float(),
                              encoded_age, presence.float(), encoded_dlc), dim=1)
        correction = 4*torch.tanh(self.net(torch.cat((features, self.id_embedding(id_codes)), dim=1)))
        logits = self.base_logits[id_codes]+correction
        available = current_mask & history_masks[:, 0] & (self.fitting_counts[id_codes] > 0) & (id_codes > 0)[:, None]
        required_missing = expected[:, 0] & ~available
        return {'logits': logits, 'available': available, 'row_available': available.any(1),
                'required_unavailable': required_missing, 'unknown_id': id_codes == 0,
                'history_warning': (id_codes == 0) | ~available.any(1) | required_missing.any(1)}


class ConditionNetwork(_Bases):
    def __init__(self, base_logits, fitting_counts, field_count):
        super().__init__(base_logits, fitting_counts)
        if type(field_count) is not int or field_count < 1:
            raise ValueError('Positive frozen global field count required')
        self.field_count = field_count
        self.field_embedding = nn.Embedding(field_count+1, 16, padding_idx=0)
        self.history_encoder = nn.Sequential(nn.Linear(147, 32), nn.ReLU())
        self.history_key = nn.Linear(32, 32, bias=False)
        self.current_encoder = nn.Sequential(nn.Linear(130, 32), nn.ReLU())
        self.query_encoder = nn.Sequential(nn.Linear(96, 32), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(97, 64), nn.ReLU(), nn.Linear(64, 64))

    def encode_history(self, query_id, history_bits, history_masks, history_id_codes,
                       history_age_seconds, history_present, history_dlc, metadata_only):
        n = len(query_id); device = self.base_logits.device
        if not isinstance(history_bits, torch.Tensor) or history_bits.ndim != 3 or history_bits.shape[0] != n or history_bits.shape[2] != 64:
            raise ValueError('history_bits must have shape[N,H,64]')
        h = history_bits.shape[1]
        if h != self.vocab_size:
            raise ValueError('History requires one slot per sorted known-ID vocabulary entry')
        _codes(query_id, (n,), self.vocab_size, 'query_id', device)
        _codes(history_id_codes, (n, h), self.vocab_size, 'history_id_codes', device)
        columns = torch.arange(1, h+1, device=device)[None, :]
        if torch.any((history_id_codes != 0) & (history_id_codes != columns)).item():
            raise ValueError('History slot code must be its sorted-vocabulary column or0 for absent')
        _mask(history_masks, (n, h, 64), 'history_masks', device)
        _mask(history_present, (n, h), 'history_present', device)
        _mask(metadata_only, (n,), 'metadata_only', device)
        _finite(history_age_seconds, (n, h), 'history_age_seconds', device, True)
        _tensor(history_dlc, (n, h), 'history_dlc', torch.int64, device)
        if torch.any(history_masks & ~dlc_bit_mask(history_dlc)).item():
            raise ValueError('History mask exceeds DLC')
        eligible = history_present & (history_id_codes > 0) & (history_id_codes != query_id[:, None]) & (history_age_seconds <= 1) & history_masks.any(2)
        masks = history_masks & eligible[..., None]
        bits = _bits(history_bits, (n, h, 64), masks, 'history_bits', device)
        bits = torch.where(metadata_only[:, None, None], 0, bits)
        codes = torch.where(eligible, history_id_codes, 0)
        ages = torch.where(eligible, torch.log1p(history_age_seconds.clamp(max=1))/math.log(2), 0).float()
        lengths = torch.where(eligible, history_dlc, 0).float()/8
        inputs = torch.cat((bits, masks.float(), ages[..., None], eligible[..., None].float(),
                            lengths[..., None], self.id_embedding(codes)), dim=2)
        tokens = self.history_encoder(inputs)
        # Remove even encoder bias from ineligible tokens before attention.
        tokens = torch.where(eligible[..., None], tokens, 0)
        return {'tokens': tokens, 'keys': self.history_key(tokens), 'eligible': eligible,
                'query_id': query_id.clone(), 'metadata_only': metadata_only.clone(),
                'network_identity': id(self), 'state_signature': self._history_state_signature(),
                # Retain references so discarded tensors' Python identities cannot
                # be recycled during the lifetime of this ephemeral state.
                '_bound_tensors': tuple(self.parameters())+tuple(self.buffers())}

    def _history_state_signature(self):
        # Ephemeral state belongs to the exact parameter/buffer objects, versions,
        # devices and dtypes. Replacing a tensor may leave its version unchanged.
        return tuple((name, id(tensor), tensor._version, tensor.device, tensor.dtype)
                     for name, tensor in tuple(self.named_parameters())+tuple(self.named_buffers()))

    def forward_queries(self, history_state, query_row_indices, field_codes, target_mask, alias_mask,
                        current_bits, current_mask, current_dlc, task_qualified):
        device = self.base_logits.device
        if history_state.get('network_identity') != id(self) or history_state.get('state_signature') != self._history_state_signature():
            raise ValueError('History state must belong to this network at unchanged weights')
        if not isinstance(query_row_indices, torch.Tensor) or query_row_indices.ndim != 1:
            raise ValueError('query_row_indices must be a vector')
        n = len(query_row_indices); rows = len(history_state['query_id'])
        _codes(history_state['query_id'], (rows,), self.vocab_size, 'state_query_id', device)
        _mask(history_state['metadata_only'], (rows,), 'state_metadata_only', device)
        _mask(history_state['eligible'], (rows, self.vocab_size), 'state_eligible', device)
        _finite(history_state['tokens'], (rows, self.vocab_size, 32), 'state_tokens', device)
        _finite(history_state['keys'], (rows, self.vocab_size, 32), 'state_keys', device)
        _codes(query_row_indices, (n,), rows-1, 'query_row_indices', device)
        _codes(field_codes, (n,), self.field_count, 'field_codes', device)
        _mask(target_mask, (n, 64), 'target_mask', device)
        _mask(alias_mask, (n, 64), 'alias_mask', device)
        _mask(task_qualified, (n,), 'task_qualified', device)
        _mask(current_mask, (rows, 64), 'current_mask', device)
        _tensor(current_dlc, (rows,), 'current_dlc', torch.int64, device)
        if torch.any(current_mask & ~dlc_bit_mask(current_dlc)).item():
            raise ValueError('Current mask exceeds DLC')
        _tensor(current_bits, (rows, 64), 'current_bits', device=device)
        query_id = history_state['query_id'][query_row_indices]
        modality = history_state['metadata_only'][query_row_indices]
        full_mask = current_mask[query_row_indices]
        allowed = full_mask & ~(target_mask | alias_mask)
        bits = _bits(current_bits[query_row_indices], (n, 64), allowed, 'current_bits', device)
        bits = torch.where(modality[:, None], 0, bits)
        current = self.current_encoder(torch.cat((bits, allowed.float(),
            current_dlc[query_row_indices, None].float()/8, modality[:, None].float()), dim=1))
        query = self.query_encoder(torch.cat((self.id_embedding(query_id), self.field_embedding(field_codes), target_mask.float()), dim=1))
        tokens = history_state['tokens'][query_row_indices]
        keys = history_state['keys'][query_row_indices]
        eligible = history_state['eligible'][query_row_indices]
        attention_logits = (keys*query[:, None]).sum(2)/math.sqrt(32)
        any_history = eligible.any(1)
        safe = attention_logits.masked_fill(~eligible, -torch.inf)
        safe = torch.where(any_history[:, None], safe, 0)
        weights = torch.softmax(safe, dim=1)*eligible
        history = (weights[..., None]*tokens).sum(1)
        correction = 4*torch.tanh(self.head(torch.cat((query, current, history, modality[:, None].float()), dim=1)))
        logits = self.base_logits[query_id]+correction
        width = target_mask.sum(1)
        complete_target = (width > 0) & ~(target_mask & ~full_mask).any(1)
        fit_support = ~(target_mask & (self.fitting_counts[query_id] == 0)).any(1)
        companion = allowed.any(1) | any_history
        available = task_qualified & (query_id > 0) & (field_codes > 0) & complete_target & fit_support & companion
        return {'logits': logits, 'available': available, 'width': width,
                'target_complete': complete_target, 'fitting_supported': fit_support,
                'companion_available': companion, 'task_qualified': task_qualified,
                'metadata_only': modality, 'attention_weights': weights}

    def forward(self, query_id, field_codes, target_mask, alias_mask, current_bits, current_mask,
                current_dlc, history_bits, history_masks, history_id_codes, history_age_seconds,
                history_present, history_dlc, task_qualified, metadata_only):
        state = self.encode_history(query_id, history_bits, history_masks, history_id_codes,
            history_age_seconds, history_present, history_dlc, metadata_only)
        return self.forward_queries(state, torch.arange(len(query_id), device=query_id.device), field_codes,
            target_mask, alias_mask, current_bits, current_mask, current_dlc, task_qualified)
