"""Complete missing 04/07 structured-corruption cells on v3.4's exact surviving rows."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import torch

from perception_lab.learning.v33_pointnet import PLANE, make_model, observation_features, plane_channels
from perception_lab.learning.v34_fast_planes import fit_observed_p3_planes
from perception_lab.pointcloud.ground import segment_ground_piecewise
from perception_lab.pointcloud.kitti import load_kitti_bin
from v34_robo3d import PROTOCOL, cases, digest, load_table, packed, table, unpack
from v34_robo3d_results import align_rows, confusion, metrics, summaries, truth_channels


def load_models(assets, seeds):
    models = {}
    for row in load_table(assets):
        weight, seed = int(row["weight"]), int(row["seed"])
        if row["variant"] != "P3" or weight not in (1, 4):
            continue
        path = Path(row["path"])
        if digest(path.read_bytes()) != row["sha256"]:
            raise ValueError(f"Checkpoint changed: {path}")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["seed"] != seed or state["variant"] != "P3":
            raise ValueError(f"Invalid model metadata: {path}")
        model = make_model("P3")
        model.load_state_dict(state["model_state"], strict=True)
        models[f"P3_{weight}x", seed] = model.eval().cuda()
    if set(models) != {(f"P3_{w}x", s) for w in (1, 4) for s in seeds}:
        raise ValueError("Incomplete P3 weights")
    return models


@torch.inference_mode()
def predictions(obs, models):
    local, xyzi = observation_features(obs, use_plane=False)
    xyz = obs[local, :3]
    segments = fit_observed_p3_planes(xyz, scatter=True)
    inputs = np.column_stack((xyzi, plane_channels(xyz, segments)))
    tensor = torch.from_numpy(inputs)[None].cuda()
    masks = {key: (model(tensor)[0] >= 0).cpu().numpy() for key, model in models.items()}
    _, masks["raw3", 0] = segment_ground_piecewise(xyz, config=PLANE, seed=0)
    return local, masks


def run(args):
    plan = json.loads(PROTOCOL.read_bytes())
    geo = args.archive / "robo/geometry"
    if (geo / "protocol.json").read_bytes() != PROTOCOL.read_bytes():
        raise ValueError("Development observation protocol changed")
    models = load_models(args.archive / "factorial/results/assets.csv", plan["training_seeds"])
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    scored = []
    for seq, frames, mode, perturb_seed, case in cases(plan):
        clean_case = seq + "_clean_0"
        manifest = load_table(geo / case / "manifest.csv")
        with ExitStack() as stack:
            input_zip = stack.enter_context(ZipFile(geo / case / "masks.zip"))
            clean_geo = stack.enter_context(ZipFile(geo / clean_case / "masks.zip"))
            output_zip = stack.enter_context(ZipFile(args.out / (case + ".zip"), "x", ZIP_DEFLATED, compresslevel=1))
            clean_pred = None if mode == "clean" else stack.enter_context(ZipFile(args.out / (clean_case + ".zip")))
            for frame, prior in zip(frames, manifest, strict=True):
                stem = f"{frame:06}"
                root = args.data / "sequences" / seq
                scan = load_kitti_bin(root / "velodyne" / (stem + ".bin"))
                blob = (root / "labels" / (stem + ".label")).read_bytes()
                if (int(prior["frame"]) != frame or digest(scan.tobytes()) != prior["scan_sha256"]
                        or digest(blob) != prior["labels_sha256"]):
                    raise ValueError(f"Frame changed: {seq}/{stem}")
                keep = np.flatnonzero(unpack(input_zip.read(stem + "/survivors"), len(scan)))
                local, masks = predictions(scan[keep], models)
                rows = keep[local]
                if digest(rows.astype("<i4").tobytes()) != prior["roi_sha256"]:
                    raise ValueError("Different evaluation support")
                clean_rows = np.flatnonzero(unpack(clean_geo.read(stem + "/roi"), len(scan)))
                pos = align_rows(clean_rows, rows)
                ids = (np.frombuffer(blob, "<u4") & 65535)[rows]
                truth = truth_channels(ids)
                for (method, seed), mask in masks.items():
                    member = f"{stem}/{method}_{seed}"
                    output_zip.writestr(member, packed(mask))
                    paired = mask if clean_pred is None else unpack(clean_pred.read(member), len(clean_rows))[pos]
                    row = dict(sequence=seq, frame=frame, condition=mode, perturb_seed=perturb_seed,
                               method=method, training_seed=seed)
                    for prefix, pred in (("observed_", mask), ("paired_clean_", paired)):
                        counts = confusion(pred, truth)
                        row.update({prefix + k: v for k, v in (counts | metrics(counts)).items()})
                    scored.append(row)
        print(case, len(frames), flush=True)
    table(args.out / "per_frame.csv", scored)
    per_run, pooled = summaries(scored)
    table(args.out / "per_run.csv", per_run)
    table(args.out / "pooled.csv", pooled)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
