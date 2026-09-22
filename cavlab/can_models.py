"""Dense reference model and four controlled GRU autoencoder variants."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class DenseAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(640, 128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(32, 64), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(64, 128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, 640))

    def score(self, x, ids=None):
        flat = x.reshape(x.shape[0], -1)
        rebuilt = self.layers(flat)
        return (rebuilt - flat).square().mean(dim=1)


class GRUAutoencoder(nn.Module):
    def __init__(self, continuous_features, vocabulary_size, use_id_embedding):
        super().__init__()
        self.use_id_embedding = use_id_embedding
        self.embedding = nn.Embedding(vocabulary_size + 1, 16) if use_id_embedding else None
        width = continuous_features + (16 if use_id_embedding else 0)
        self.encoder = nn.GRU(width, 128, batch_first=True)
        self.latent = nn.Linear(128, 64)
        self.decoder = nn.GRU(64, 128, batch_first=True)
        self.continuous_head = nn.Linear(128, continuous_features)
        self.id_head = nn.Linear(128, vocabulary_size + 1) if use_id_embedding else None

    def score(self, x, ids=None):
        if self.use_id_embedding:
            if ids is None:
                raise ValueError("IDs are required for the embedding variants")
            encoded = torch.cat([x, self.embedding(ids)], dim=-1)
        else:
            encoded = x
        _, hidden = self.encoder(encoded)
        code = torch.tanh(self.latent(hidden[-1]))
        steps = code.unsqueeze(1).expand(-1, x.shape[1], -1)
        decoded, _ = self.decoder(steps)
        continuous = self.continuous_head(decoded)
        loss = (continuous - x).square().mean(dim=(1, 2))
        if self.use_id_embedding:
            logits = self.id_head(decoded)
            id_loss = F.cross_entropy(logits.transpose(1, 2), ids, reduction="none")
            loss = loss + 0.2 * id_loss.mean(dim=1)
        return loss


def build_model(variant, vocabulary_size):
    if variant == "dense":
        return DenseAutoencoder()
    if variant not in {"sequence", "id", "timing", "combined"}:
        raise ValueError("unknown variant")
    continuous_features = {"sequence": 10, "id": 9,
                           "timing": 12, "combined": 11}[variant]
    return GRUAutoencoder(continuous_features, vocabulary_size,
                          use_id_embedding=variant in {"id", "combined"})
