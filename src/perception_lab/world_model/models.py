"""Compact occupancy forecasters using a finite, oldest-to-newest history."""

import torch
from torch import nn
from torch.nn import functional as F


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.activation = nn.SiLU()

    def forward(self, x):
        return self.activation(x + self.conv2(self.activation(self.conv1(x))))


def encoder(input_channels, width):
    return nn.Sequential(
        nn.Conv2d(input_channels, width // 2, 5, stride=2, padding=2),
        nn.SiLU(),
        nn.Conv2d(width // 2, width, 3, stride=2, padding=1),
        nn.SiLU(),
        ResidualBlock(width),
    )


class OccupancyModel(nn.Module):
    """Map float occupancy (B,T,H,W) to unthresholded logits (B,K,H,W)."""

    def __init__(self, history, horizons, width=32):
        super().__init__()
        self.history = history
        self.spatial_head = nn.Sequential(
            ResidualBlock(width),
            nn.Conv2d(width, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, horizons, 1),
        )

    def forward(self, occupancy):
        if occupancy.ndim != 4 or occupancy.shape[1] != self.history:
            raise ValueError(f"occupancy must have shape (B,{self.history},H,W)")
        height, width = occupancy.shape[-2:]
        if height < 1 or width < 1:
            raise ValueError("occupancy grid must be nonempty")
        x = self.encode_history(occupancy)
        # A binary map has important current-frame detail below the stride-4 scale.
        # A shallow, full-resolution skip is shared by every learned baseline.
        coarse = F.interpolate(self.spatial_head(x), size=(height, width),
                               mode="bilinear", align_corners=False)
        return coarse + self.input_skip(occupancy)


class StackedCNN(OccupancyModel):
    def __init__(self, history, horizons, width=32):
        super().__init__(history, horizons, width)
        self.encoder = encoder(history, width)
        self.input_skip = nn.Conv2d(history, horizons, 1)

    def encode_history(self, occupancy):
        return self.encoder(occupancy)


class FrameModel(OccupancyModel):
    """Encode one frame per shared CNN call and restore its chronological axis."""

    def __init__(self, history, horizons, width):
        super().__init__(history, horizons, width)
        self.encoder = encoder(1, width)
        self.input_skip = nn.Conv2d(history, horizons, 1)

    def frame_features(self, occupancy):
        batch, steps = occupancy.shape[:2]
        features = self.encoder(occupancy.flatten(0, 1).unsqueeze(1))
        return features.unflatten(0, (batch, steps))


class ConvGRU(FrameModel):
    def __init__(self, history, horizons, width=32):
        super().__init__(history, horizons, width)
        self.gates = nn.Conv2d(2 * width, 2 * width, 3, padding=1)
        self.candidate = nn.Conv2d(2 * width, width, 3, padding=1)

    def encode_history(self, occupancy):
        features = self.frame_features(occupancy)
        hidden = torch.zeros_like(features[:, 0])
        for frame in features.unbind(dim=1):
            reset, update = self.gates(torch.cat((frame, hidden), dim=1)).sigmoid().chunk(2, dim=1)
            candidate = self.candidate(torch.cat((frame, reset * hidden), dim=1)).tanh()
            hidden = update * hidden + (1 - update) * candidate
        return hidden


class TemporalTransformer(FrameModel):
    """Patchwise temporal attention with spatial context from the residual CNN."""

    def __init__(self, history, horizons, width=32):
        super().__init__(history, horizons, width)
        self.patch = nn.Conv2d(width, width, 2, stride=2)
        self.time_embedding = nn.Parameter(torch.empty(1, history, width))
        nn.init.normal_(self.time_embedding, std=0.02)
        # An upper triangle blocks tokens from attending to later tokens.
        self.register_buffer("causal_mask", torch.ones(history, history, dtype=torch.bool).triu(1),
                             persistent=False)
        block = nn.TransformerEncoderLayer(d_model=width, nhead=4, dim_feedforward=2 * width,
                                           dropout=0.0, batch_first=True, norm_first=True)
        self.temporal = nn.TransformerEncoder(block, num_layers=2, enable_nested_tensor=False)
        self.context = nn.Conv2d(2 * width, width, 1)

    def temporal_tokens(self, tokens):
        """Apply causal attention to (B*patches,T,channels) tokens."""
        return self.temporal(tokens + self.time_embedding, mask=self.causal_mask)

    def encode_history(self, occupancy):
        features = self.frame_features(occupancy)
        batch, steps, channels, height, width = features.shape
        patches = self.patch(F.pad(features.flatten(0, 1), (0, width % 2, 0, height % 2)))
        patch_height, patch_width = patches.shape[-2:]
        # Spatial indices remain aligned to the current frame. The Transformer
        # attends over time separately per patch, so its attention length is T.
        token_grid = patches.reshape(batch, steps, channels, patch_height, patch_width)
        tokens = token_grid.permute(0, 3, 4, 1, 2).reshape(-1, steps, channels)
        latest = self.temporal_tokens(tokens)[:, -1]
        context = latest.reshape(batch, patch_height, patch_width, channels).permute(0, 3, 1, 2)
        context = F.interpolate(context, size=(height, width), mode="bilinear", align_corners=False)
        return self.context(torch.cat((features[:, -1], context), dim=1))


def build_model(name, history, horizons):
    """Construct one forecaster. Horizons is the number of output maps."""
    choices = {"cnn": StackedCNN, "convgru": ConvGRU, "transformer": TemporalTransformer}
    if name not in choices:
        raise ValueError(f"unknown occupancy model: {name}")
    if type(history) is not int or history < 1 or type(horizons) is not int or horizons < 1:
        raise ValueError("history and horizons must be positive integers")
    return choices[name](history, horizons)
