"""Small causal BEV forecaster and missing-current-sweep posterior for nuScenes-mini."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


GROUPS = ("M1", "M4", "M5", "M7")
FEATURE_KEYS = ("lidar", "radar", "image", "intrinsics", "anchor_from_camera", "camera_valid")


def conv_block(inputs, outputs, stride=1):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, stride=stride, padding=1, bias=False),
                         nn.GroupNorm(4, outputs), nn.SiLU())


class CameraBEV(nn.Module):
    """Depth-aware inverse projection of image features onto several BEV height planes.

    Geometry uses x forward and y left. Each anchor cell queries depths along the
    camera z-axis. Samples outside the image or depth range contribute zero.
    """

    def __init__(self, width):
        super().__init__()
        self.image_encoder = nn.Sequential(conv_block(3, 8, 2), conv_block(8, 12, 2),
                                           conv_block(12, 16, 2), conv_block(16, width, 2))
        self.depth = nn.Conv2d(width, 20, 1)
        # Height above the nuScenes ego-frame ground, in metres.
        self.register_buffer("levels", torch.tensor([0.35, 0.95, 1.65, 2.50]))

    def forward(self, image, intrinsics, anchor_from_camera, valid, shape):
        features = self.image_encoder(image.float() / 255.0)
        # Bin centres [1, 3.5, ..., 48.5] m in rectified optical-camera depth.
        depth_prob = self.depth(features).float().softmax(1)
        n, width = features.shape[:2]
        rows, cols = shape
        image_h, image_w = image.shape[-2:]
        with torch.autocast(device_type=image.device.type, enabled=False):
            x = (torch.arange(rows, device=image.device) + 0.5) * (40.0 / rows)
            y = (torch.arange(cols, device=image.device) + 0.5) * (40.0 / cols) - 20.0
            xx, yy, zz = torch.meshgrid(x, y, self.levels, indexing="ij")
            anchor_xyz = torch.stack((xx, yy, zz), -1).reshape(1, -1, 3)
            pose = anchor_from_camera.float()
            camera_xyz = (anchor_xyz - pose[:, None, :3, 3]) @ pose[:, :3, :3]
            uvz = camera_xyz @ intrinsics.float().transpose(1, 2)
            z = camera_xyz[..., 2]
            uv = uvz[..., :2] / uvz[..., 2:3].clamp_min(1e-5)
            u, v = uv.unbind(-1)
            inside = ((z >= 1) & (z <= 48.5) & (u >= 0) & (u < image_w)
                      & (v >= 0) & (v < image_h) & valid.reshape(-1, 1))
            grid = torch.stack((2 * (u + 0.5) / image_w - 1,
                                2 * (v + 0.5) / image_h - 1), -1)
            grid = grid.reshape(n, rows, cols * len(self.levels), 2)
            sampled = F.grid_sample(features.float(), grid, align_corners=False)
            depths = F.grid_sample(depth_prob, grid, align_corners=False)
            index = ((z - 1) / 2.5).clamp(0, 19).reshape(n, 1, rows, -1)
            low = index.floor().long()
            high = (low + 1).clamp_max(19)
            weights = depths.gather(1, low).lerp(depths.gather(1, high), index - low)
            weights = (weights * inside.reshape(n, 1, rows, -1)).reshape(n, 1, rows, cols, -1)
            mass = weights.sum(-1)
            bev = (sampled.reshape(n, width, rows, cols, -1) * weights).sum(-1)
            bev = bev / mass.clamp_min(1e-6)
        return bev.to(features.dtype), mass.to(features.dtype)


class MiniWorldModel(nn.Module):
    """Paired CNN time fusion. Future and posterior each consume their own causal inputs."""

    def __init__(self, group, width=16):
        super().__init__()
        if group not in GROUPS:
            raise ValueError(f"Unknown group {group}")
        self.group = group
        self.width = width
        self.has_camera = group in ("M4", "M7")
        self.has_radar = group in ("M5", "M7")
        self.lidar = nn.Sequential(conv_block(5, width, 2), conv_block(width, width, 2))
        # Identical seeds initialise the shared trunk/heads identically across all groups.
        self.history = nn.Sequential(conv_block(3 * width, 2 * width), conv_block(2 * width, width))
        self.update = conv_block(2 * width, width)
        self.future = nn.Conv2d(width, 9, 1)
        self.posterior = nn.Conv2d(width, 3, 1)
        if self.has_camera:
            self.camera = CameraBEV(width)
            self.cam_gate = nn.Conv2d(2 * width + 1, 1, 1)
        if self.has_radar:
            self.radar = nn.Sequential(conv_block(5, width, 2), conv_block(width, width, 2))
            self.rad_gate = nn.Conv2d(2 * width + 1, 1, 1)

    def forward(self, inputs, *, task, intervention="clean"):
        if task not in ("future", "posterior"):
            raise ValueError("task must be future or posterior")
        if intervention not in ("clean", "radar_zero", "camera_off"):
            raise ValueError("Unknown intervention")
        lidar = inputs["lidar"]
        if lidar.ndim != 5 or lidar.shape[1:3] != (4, 5):
            raise ValueError("Expected (B,4,5,H,W) aligned LiDAR observations")
        batch, _, _, rows, cols = lidar.shape
        base = self.lidar(lidar.flatten(0, 1).float())
        shape = base.shape[-2:]
        cam_gate = torch.zeros_like(base[:, :1])
        rad_gate = torch.zeros_like(cam_gate)
        merged = base
        if self.has_camera and intervention != "camera_off":
            camera, mass = self.camera(inputs["image"].flatten(0, 1),
                                       inputs["intrinsics"].flatten(0, 1),
                                       inputs["anchor_from_camera"].flatten(0, 1),
                                       inputs["camera_valid"].flatten(), shape)
            cam_gate = self.cam_gate(torch.cat((base, camera, mass), 1)).sigmoid() * (mass > 0)
            merged = merged + cam_gate * camera
        if self.has_radar:
            raw = inputs["radar"].flatten(0, 1).float()
            if intervention == "radar_zero":
                raw = torch.cat((raw[:, :2], torch.zeros_like(raw[:, 2:])), 1)
            encoded = self.radar(raw)
            # Permit spatial propagation by one low-resolution cell around a return.
            support = F.adaptive_max_pool2d(raw[:, :1], shape)
            support = F.max_pool2d(support, 3, stride=1, padding=1)
            rad_gate = self.rad_gate(torch.cat((base, encoded, support), 1)).sigmoid() * (support > 0)
            merged = merged + rad_gate * encoded
        frames = merged.reshape(batch, 4, self.width, *shape)
        prior = self.history(frames[:, :3].reshape(batch, -1, *shape))
        # The prior uses only the three earlier scans. The update at the anchor
        # consumes only the observation allowed by the selected task.
        history = prior + self.update(torch.cat((prior, frames[:, 3]), dim=1))
        head = self.future if task == "future" else self.posterior
        logits = F.interpolate(head(history), size=(rows, cols), mode="bilinear", align_corners=False)
        occ, dynamic, uncertainty = logits.chunk(3, dim=1)
        # An observation-preserving residual improves the spatial precision of the 4x decoder.
        occ = occ + 2.0 * lidar[:, -1, :1].float() - 0.5
        def latest(gate):
            last = gate.reshape(batch, 4, 1, *shape)[:, -1]
            return F.interpolate(last.float(), size=(rows, cols), mode="nearest")
        return {"occ": occ, "dynamic": dynamic, "uncertainty": uncertainty,
                "camera_gate": latest(cam_gate), "radar_gate": latest(rad_gate)}


def model_loss(outputs, targets, *, task, sector=None):
    """Occupancy BCE on evidenced cells, dynamic BCE on annotated cells, error calibration.

    The uncertainty head estimates |occupancy_probability - observed_binary_state|
    on held observations through detached soft targets, rather than predictive variance.
    """
    offset = slice(1, 4) if task == "future" else slice(0, 1)
    truth = targets["occ"][:, offset].bool()
    known = truth | targets["free"][:, offset].bool()
    annotated = targets["annotated"][:, offset, None, None].bool()
    valid_dyn = known & annotated & targets["box_valid"][:, offset].bool()
    moving = truth & targets["dynamic"][:, offset].bool()
    importance = torch.ones_like(truth, dtype=torch.float32)
    if task == "posterior" and sector is not None:
        importance = importance + 3 * sector[:, None].float()
    def reduce_loss(loss, mask):
        weight = mask.float() * importance
        return (loss * weight).sum() / weight.sum().clamp_min(1)
    occ_loss = reduce_loss(F.binary_cross_entropy_with_logits(outputs["occ"].float(), truth.float(),
                                                              reduction="none"), known)
    dyn_weight = 1.0 + 7.0 * moving.float()
    dynamic_loss = reduce_loss(F.binary_cross_entropy_with_logits(outputs["dynamic"].float(),
                        moving.float(), reduction="none") * dyn_weight, valid_dyn)
    error = (outputs["occ"].detach().float().sigmoid() - truth.float()).abs()
    unc_loss = reduce_loss(F.binary_cross_entropy_with_logits(outputs["uncertainty"].float(),
                                                              error, reduction="none"), known)
    return occ_loss + 0.4 * dynamic_loss + 0.15 * unc_loss
