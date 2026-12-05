"""V2.1 variants built around the unchanged occupancy encoder, skip and decoder."""

import torch
from torch import nn
from torch.nn import functional as F

from .models import ResidualBlock, TemporalTransformer, build_model


BINARY_DYN = ("cnn_dyn025", "cnn_dyn100", "convgru_dyn025", "convgru_dyn100")
OBSERVATION = ("binary_cnn_masked", "tri_cnn", "tri_cnn_obs")
SPACETIME = ("space2", "space4")
ATTENTION_DYN = ("temporal_dyn025", "space2_dyn025", "space4_dyn025")


def input_kind(variant):
    if variant not in (*BINARY_DYN, *OBSERVATION, *SPACETIME, *ATTENTION_DYN):
        raise ValueError(f"Unknown V2.1 variant {variant}")
    return "tristate" if variant.startswith("tri_") else "binary"


def branch_head(channels, horizons):
    return nn.Sequential(ResidualBlock(channels), nn.Conv2d(channels, 16, 3, padding=1),
                         nn.SiLU(), nn.Conv2d(16, horizons, 1))


class FactorizedTransformer(TemporalTransformer):
    """Causal temporal attention per patch followed by spatial attention at the anchor."""

    def __init__(self, depth):
        super().__init__(4, 3, width=32)
        if depth != 2:
            self.temporal = self.stack(depth)
        self.spatial = self.stack(depth)
        # A depthwise local offset convolution shares relative-position parameters across patches.
        self.position = nn.Conv2d(32, 32, 3, padding=1, groups=32, bias=False)

    @staticmethod
    def stack(depth):
        layer = nn.TransformerEncoderLayer(32, 4, 64, dropout=0.0, batch_first=True, norm_first=True)
        return nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)

    def encode_history(self, occupancy):
        features = self.frame_features(occupancy)
        b, t, channels, height, width = features.shape
        padded = F.pad(features.flatten(0, 1), (0, width % 2, 0, height % 2))
        patches = self.patch(padded)
        ph, pw = patches.shape[-2:]
        temporal = patches.reshape(b, t, channels, ph * pw).permute(0, 3, 1, 2)
        latest = self.temporal_tokens(temporal.reshape(-1, t, channels))[:, -1]
        grid = latest.reshape(b, ph, pw, channels).permute(0, 3, 1, 2)
        tokens = (grid + self.position(grid)).flatten(2).transpose(1, 2)
        spatial = self.spatial(tokens).transpose(1, 2).reshape(b, channels, ph, pw)
        context = F.interpolate(spatial, size=(height, width), mode="bilinear", align_corners=False)
        return self.context(torch.cat((features[:, -1], context), dim=1))


class Forecaster(nn.Module):
    """Map (B,4,C,H,W) histories to a dictionary of (B,3,H,W) logits per task."""

    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        self.channels = 3 if input_kind(variant) == "tristate" else 1
        backbone = variant.split("_")[0]
        if backbone in SPACETIME:
            self.backbone = FactorizedTransformer(int(backbone[-1]))
        elif backbone == "temporal":
            self.backbone = build_model("transformer", 4, 3)
        else:
            name = "convgru" if variant.startswith("convgru_") else "cnn"
            self.backbone = build_model(name, 4 * self.channels, 3)
        self.auxiliary = nn.ModuleDict()
        if variant in (*BINARY_DYN, *ATTENTION_DYN):
            self.auxiliary["dynamic"] = branch_head(32, 3)
        if variant == "tri_cnn_obs":
            self.auxiliary["observable"] = branch_head(32, 3)

    def forward(self, history):
        if history.ndim != 5 or history.shape[1:3] != (4, self.channels):
            raise ValueError(f"Expected B,4,{self.channels},H,W aligned input")
        occupancy = history.flatten(1, 2)
        features = self.backbone.encode_history(occupancy)
        size = occupancy.shape[-2:]
        def decode(head):
            return F.interpolate(head(features), size=size, mode="bilinear", align_corners=False)
        result = {"occupancy": decode(self.backbone.spatial_head) + self.backbone.input_skip(occupancy)}
        for name, head in self.auxiliary.items():
            result[name] = decode(head)
        return result


def make_forecaster(variant):
    return Forecaster(variant)
