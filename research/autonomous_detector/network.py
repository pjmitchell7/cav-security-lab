"""Fixed causal predictor; targets are standardized by fitting data upstream."""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '2'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from torch import nn


class Predictor(nn.Module):
    def __init__(self, input_dim, slots, vocab_size):
        super().__init__()
        if min(input_dim, slots, vocab_size) < 1:
            raise ValueError('Positive dimensions required')
        self.embedding = nn.Embedding(vocab_size + 1, 16, padding_idx=0)
        self.net = nn.Sequential(nn.Linear(input_dim + 16, 128), nn.ReLU(),
                                 nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, slots))

    def forward(self, x, id_codes):
        return self.net(torch.cat((x, self.embedding(id_codes)), dim=-1))


def masked_mse(prediction, target, active, id_codes):
    """Return observed-field mean and count; excluded rows remain scoreable."""
    mask = active.bool() & (id_codes[:, None] > 0)
    count = int(mask.sum().item())
    if not count:
        return prediction.sum() * 0, 0
    return (prediction[mask] - target[mask]).square().mean(), count


def seed_everything(seed):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
