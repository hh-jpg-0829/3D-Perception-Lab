"""Cross-check CameraBEV mass against independent pinhole geometry for real train/val sweeps."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from perception_lab.world_model.mini_data import MiniData
from perception_lab.world_model.mini_model import CameraBEV
from perception_lab.world_model.wm21_observation import load_traversal


def expected_support(intrinsics, transforms, valid, image_shape, bev_shape, levels):
    """Evaluate camera visibility in float64 by inverse homogeneous transforms."""
    h, w = image_shape
    rows, cols = bev_shape
    x = (np.arange(rows) + 0.5) * 40 / rows
    y = (np.arange(cols) + 0.5) * 40 / cols - 20
    xx, yy, zz = np.meshgrid(x, y, levels, indexing="ij")
    points = np.stack((xx, yy, zz, np.ones_like(xx)), axis=-1)
    supports = []
    for k, tf, present in zip(intrinsics, transforms, valid, strict=True):
        camera = points @ np.linalg.inv(tf.astype(np.float64)).T
        depth = camera[..., 2]
        uvw = camera[..., :3] @ k.T
        # Image bounds in homogeneous coordinates avoid division at zero optical depth.
        visible = ((depth >= 1.) & (depth <= 48.5) &
                   (uvw[..., 0] >= 0) & (uvw[..., 0] < w * depth) &
                   (uvw[..., 1] >= 0) & (uvw[..., 1] < h * depth))
        supports.append(visible.any(axis=-1) & present)
    return np.stack(supports)


@torch.inference_mode()
def probe(data, split):
    torch.manual_seed(1207)
    camera = CameraBEV(width=16).eval()
    bev_shape = (40, 40)
    levels = camera.levels.tolist()
    rows = []
    for fold in ("train", "val"):
        scene = split[fold][0]
        anchors = data.windows(scene)[:20]
        if len(anchors) != 20:
            raise ValueError(f"Camera probe requires 20 complete windows in {scene}")
        for anchor in anchors:
            obs = data.inputs(scene, anchor)
            image, k, tf, valid = (torch.from_numpy(obs[key]) for key in
                                   ("image", "intrinsics", "anchor_from_camera", "camera_valid"))
            bev, mass = camera(image, k, tf, valid, bev_shape)
            expected = expected_support(k.numpy(), tf.numpy(), valid.numpy(), image.shape[-2:],
                                        bev_shape, levels)
            supported = mass[:, 0].numpy() > 0
            rows.append(dict(fold=fold, scene=scene, anchor=anchor,
                             valid_images=int(valid.sum()), history_images=len(valid),
                             all_bev_cells=supported.size, geometric_fov=int(expected.sum()),
                             mass_positive=int(supported.sum()),
                             missed_in_fov=int((expected & ~supported).sum()),
                             positive_outside_fov=int((supported & ~expected).sum()),
                             finite=bool(bev.isfinite().all() & mass.isfinite().all())))
    summaries = {}
    for fold in ("train", "val"):
        sample = [r for r in rows if r["fold"] == fold]
        total = {key:sum(r[key] for r in sample) for key in
                 ("valid_images","history_images","all_bev_cells","geometric_fov",
                  "mass_positive","missed_in_fov","positive_outside_fov")}
        total["mass_share_of_grid"] = total["mass_positive"] / total["all_bev_cells"]
        visible = total["geometric_fov"]
        total["share_of_fov_with_mass"] = (visible - total["missed_in_fov"]) / visible if visible else None
        summaries[fold] = total
    return dict(passed=all(r["finite"] and 0 < r["mass_positive"] < r["all_bev_cells"]
                           and r["missed_in_fov"] == r["positive_outside_fov"] == 0 for r in rows),
                levels_m=levels, bev_latent_shape=list(bev_shape),
                support="positive depth mass on the union of 4 height planes in camera depth [1,48.5] m",
                sampling="first 20 complete windows in first train and validation scenes; 4 historical images per window",
                probe_weights="deterministic random initialization; no training; support is geometric",
                summary=summaries, windows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--kernel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = json.loads(args.config.read_bytes())
    data = MiniData(args.data_root, kernel=load_traversal(args.kernel.resolve()))
    result = probe(data, cfg["split"])
    result["config_sha256"] = sha256(args.config.read_bytes()).hexdigest()
    result["model_sha256"] = sha256((REPO / "src/perception_lab/world_model/mini_model.py").read_bytes()).hexdigest()
    with args.output.open("x", encoding="utf8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(result["summary"], indent=2))
    if not result["passed"]:
        raise RuntimeError(f"CameraBEV visibility mismatch; see {args.output}")


if __name__ == "__main__":
    main()
