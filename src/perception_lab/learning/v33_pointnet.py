"""PointNet ablation features and frozen inference on the currently observed scan."""

from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from perception_lab.learning.pointnet import GroundPointNet
from perception_lab.pointcloud.ground import GroundConfig, segment_ground_piecewise
from perception_lab.pointcloud.processing import crop_roi_mask


ROI_MIN = np.array([-10., -12., -2.5], np.float32)
ROI_MAX = np.array([35., 12., 2.], np.float32)
PLANE = GroundConfig()
USE_PLANE = {"P0": False, "P1": False, "P2": True, "P3": True}


def plane_channels(xyz, segments):
    """Signed normal distance (m), validity; inherited valid planes are usable."""
    output = np.zeros((len(xyz), 2), dtype=np.float32)
    for j, segment in enumerate(segments):
        if segment.plane is None:
            continue
        left, right = PLANE.x_edges[j:j+2]
        inside = (xyz[:, 0] >= left) & ((xyz[:, 0] <= right) if j == 2 else (xyz[:, 0] < right))
        a, b, c, d = segment.plane
        local = xyz[inside]
        output[inside, 0] = a*local[:, 0] + b*local[:, 1] + c*local[:, 2] + d
        output[inside, 1] = 1.
    return output


def observation_features(observation, *, use_plane):
    """Return original observed row IDs and normalized XYZI (+ signed metres, validity)."""
    rows = np.flatnonzero(crop_roi_mask(observation, ROI_MIN, ROI_MAX))
    roi = np.array(observation[rows], dtype=np.float32, copy=True)
    extra = None
    if use_plane:
        segments, _ = segment_ground_piecewise(roi[:, :3], config=PLANE, seed=0)
        extra = plane_channels(roi[:, :3], segments)
    roi[:, :3] = (roi[:, :3] - (ROI_MAX + ROI_MIN)/2) / ((ROI_MAX - ROI_MIN)/2)
    features = np.column_stack((roi, extra)) if use_plane else roi
    return rows, features


def yaw_features(features, angle):
    """Rotate an already selected observation and its plane around sensor Z.

    The scalar distance to the co-rotated plane and the plane validity do not change.
    Cropping took place before this rigid augmentation, so point identities are stable.
    """
    result = features.copy()
    half = (ROI_MAX[:2] - ROI_MIN[:2])/2
    center = (ROI_MAX[:2] + ROI_MIN[:2])/2
    xy = features[:, :2] * half + center
    c, s = np.cos(angle), np.sin(angle)
    rotated = xy @ np.array([[c,s],[-s,c]], dtype=np.float32)
    result[:, :2] = (rotated - center) / half
    return result


class PlanePointNet(GroundPointNet):
    """Use the pilot local/global pooling head with two additional input channels."""

    def forward(self, features):
        if features.ndim != 3 or features.shape[-1] != 6 or features.shape[1] == 0:
            raise ValueError("Expected nonempty (B,N,6) features")
        local = self.encoder(features)
        global_feature = local.amax(dim=1, keepdim=True).expand_as(local)
        return self.head(torch.cat((local, global_feature), dim=2)).squeeze(2)


def make_model(variant):
    model = PlanePointNet() if USE_PLANE[variant] else GroundPointNet()
    if USE_PLANE[variant]:
        base = model.encoder[0]
        wider = nn.Linear(6, base.out_features)
        with torch.no_grad():
            wider.weight.zero_()
            wider.weight[:, :4].copy_(base.weight)
            wider.bias.copy_(base.bias)
        model.encoder[0] = wider
    return model


class PointNetSuite:
    """Load all selected seeds once; predict each on the same observed scan."""

    def __init__(self, checkpoints, device="cuda"):
        self.device = torch.device(device)
        self.models = {}
        for path in checkpoints:
            ck = torch.load(Path(path), map_location=self.device, weights_only=True)
            variant, seed = ck["variant"], ck["seed"]
            key = (variant, seed)
            if key in self.models:
                raise ValueError(f"Duplicate checkpoint: {key}")
            model = make_model(variant).to(self.device)
            model.load_state_dict(ck["model_state"])
            self.models[key] = model.eval()
        if not self.models:
            raise ValueError("At least one checkpoint is required")

    @torch.inference_mode()
    def predict(self, observation):
        """Return observed ROI row indices, {(variant,seed): bool[N]}, timing in ms.

        Timings include per-method cost when run alone (common base/geometry are shared
        across checkpoints for this call). No cached clean features are accepted.
        """
        start = perf_counter()
        rows, xyzi = observation_features(observation, use_plane=False)
        raw_ms = (perf_counter()-start)*1000
        features = {False: xyzi}
        geom_ms = 0.
        if any(USE_PLANE[var] for var, _ in self.models):
            start = perf_counter()
            xyz = observation[rows, :3]
            segments, _ = segment_ground_piecewise(xyz, config=PLANE, seed=0)
            features[True] = np.column_stack((xyzi, plane_channels(xyz, segments)))
            geom_ms = (perf_counter()-start)*1000
        masks, timings = {}, {}
        for key, model in self.models.items():
            use = USE_PLANE[key[0]]
            start = perf_counter()
            if len(rows):
                x = torch.from_numpy(features[use]).unsqueeze(0).to(self.device)
                masks[key] = (model(x)[0] >= 0).cpu().numpy()
            else:
                masks[key] = np.zeros(0, dtype=bool)
            forward_ms = (perf_counter()-start)*1000
            timings[key] = dict(roi_features_ms=raw_ms, geometry_ms=geom_ms if use else 0.,
                                forward_ms=forward_ms, model_ms=raw_ms+forward_ms+(geom_ms if use else 0.))
        return rows, masks, timings
