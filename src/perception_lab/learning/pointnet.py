"""Lightweight PointNet-style binary segmentation with one global feature per scan."""

import torch
from torch import nn
from torch.utils.data import Dataset

from .ground_data import ground_targets, load_roi_frame, training_rows


class GroundDataset(Dataset):
    """Map-style dataset. Full frames keep all ROI rows, including ignored labels."""

    def __init__(self, root, frames, config, sample_points=None):
        self.root = root
        self.frames = tuple(frames)
        self.config = config
        self.sample_points = sample_points
        self.epoch = 0

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        key = self.frames[index]
        features, ids, rows = load_roi_frame(self.root, key, self.config)
        if self.sample_points is not None:
            sample = training_rows(len(features), self.sample_points, self.config["seed"],
                                   self.epoch, key)
            features, ids, rows = features[sample], ids[sample], rows[sample]
        targets = ground_targets(ids, self.config["ground_definition"])
        return {
            "features": torch.from_numpy(features),
            "targets": torch.from_numpy(targets),
            "semantic_ids": torch.from_numpy(ids.astype("int64")),
            "rows": torch.from_numpy(rows.astype("int64", copy=False)),
            "sequence": key[0],
            "frame": key[1],
        }


class GroundPointNet(nn.Module):
    """(B,N,4) normalized XYZI → (B,N) logits; pooling is within each scan."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 48), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(96, 48), nn.ReLU(), nn.Linear(48, 16),
                                  nn.ReLU(), nn.Linear(16, 1))

    def forward(self, features):
        if features.ndim != 3 or features.shape[-1] != 4 or not features.shape[1]:
            raise ValueError("Expected nonempty (B,N,4) features")
        local = self.encoder(features)
        context = local.amax(dim=1, keepdim=True).expand_as(local)
        return self.head(torch.cat((local, context), dim=2)).squeeze(2)


def ground_loss(logits, targets):
    """Mean BCE over labelled rows, leaving unknown/outlier points out of the loss."""
    if logits.shape != targets.shape:
        raise ValueError("Logits and targets must align")
    valid = targets >= 0
    if not valid.any():
        raise ValueError("No labelled ROI points in batch")
    return nn.functional.binary_cross_entropy_with_logits(logits[valid], targets[valid])
