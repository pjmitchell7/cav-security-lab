"""003 P1 conditional output-capacity primitive; no runner or fitting policy.

Inherits the accepted002 constructor, encoders, cache guards and direct forward.
The sole algebra change in forward_queries is base+4*z instead of base+4*tanh(z).
No parameters, buffers, initialization, masking or availability rules are added.
Finite logits define proper Bernoulli probabilities; the future runner must reject
nonfinite activations/gradients rather than clamp or silently repair them.
"""
import network_002 as _accepted
from network_002 import ChangeNetwork, _codes, _mask, _tensor, _finite, _bits, dlc_bit_mask

torch = _accepted.torch
math = _accepted.math


class UnboundedConditionNetwork(_accepted.ConditionNetwork):
    """Same seeded weights/state keys as002; unbounded scaled residual logits."""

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
        correction = 4*self.head(torch.cat((query, current, history, modality[:, None].float()), dim=1))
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


# Module-local conventional name for future factory selection;002 is untouched.
ConditionNetwork = UnboundedConditionNetwork
