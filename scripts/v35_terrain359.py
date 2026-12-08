"""Reconstruct the 07/000359 terrain failure on corresponding original scan rows."""
import argparse
import json
import sys
import os
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from perception_lab.evaluation.ground_metrics import GROUND_IDS
from perception_lab.pointcloud.processing import crop_roi_mask
from v34_robo3d import PROTOCOL, cases, digest, load_table, table, unpack
from v34_robo3d_results import align_rows, confusion, metrics, truth_channels


SEEDS = (20261127, 20261128, 20261129)
STEM = "000359"


def cell_geometry(xyz):
    """Occupancy per square metre and PCA surface tilt, estimated on observed ROI only."""
    xyz = np.asarray(xyz, dtype=np.float64)
    grid, inv, counts = np.unique(np.floor(xyz[:, :2]).astype(int), axis=0,
                                  return_inverse=True, return_counts=True)
    order = np.argsort(inv, kind="stable")
    starts = np.cumsum(counts) - counts
    normals = np.full((len(grid), 3), np.nan)
    for i in np.flatnonzero(counts >= 8):
        local = xyz[order[starts[i]:starts[i]+counts[i]]]
        centered = local - local.mean(axis=0)
        values, vectors = np.linalg.eigh(centered.T @ centered / len(local))
        if values[1] >= 1e-4 and (values[1] - values[0]) / values[2] >= .1:
            normals[i] = vectors[:, 0] * (1 if vectors[2, 0] >= 0 else -1)
    slope = np.rad2deg(np.arccos(np.clip(normals[:, 2], 0, 1)))
    return grid, inv, counts, normals, slope


def terrain_transitions(ids, reference, observed):
    terrain = ids == 72
    return dict(terrain_n=int(terrain.sum()),
                paired_clean_fn=int(np.count_nonzero(terrain & ~reference)),
                observed_fn=int(np.count_nonzero(terrain & ~observed)),
                newly_missed=int(np.count_nonzero(terrain & reference & ~observed)),
                recovered=int(np.count_nonzero(terrain & ~reference & observed)))


def masks_from_archives(root, case, n, seeds):
    blobs = {}
    for group, method in (("geometry", "Patchwork"), ("original", "P0"), ("candidate", "P3w2")):
        with ZipFile(root/group/case/"masks.zip") as archive:
            def read(name):
                return archive.read(f"{STEM}/{name}")

            if group == "geometry":
                for name in ("survivors", "roi"):
                    blobs[name] = np.flatnonzero(unpack(read(name), n))
                blobs["Patchwork"] = unpack(read("patchworkpp"), len(blobs["roi"]))
            else:
                for seed in seeds:
                    blobs[f"{method}_{seed}"] = unpack(read(str(seed)), len(blobs["roi"]))
    return blobs


def check_masks(obs, rows, model, reference):
    if not np.array_equal(obs, reference):
        raise ValueError(f"{model}: {np.count_nonzero(obs != reference)} mask differences on {len(rows)} rows")


def strata_groups(xyz, density, slope):
    distance = np.linalg.norm(xyz[:, :2], axis=1)
    def bins(name, values, cuts):
        edges = [0, *cuts, np.inf]
        for low, high in zip(edges, edges[1:]):
            yield name, f"[{low},{high})", (values >= low) & (values < high)
    yield from bins("horizontal_distance_m", distance, [5, 10, 20, 30])
    yield from bins("density_points_per_m2", density, [16, 64, 256])
    yield from bins("pca_tilt_deg", slope, [8, 15, 30])
    yield "pca_tilt_deg", "invalid", ~np.isfinite(slope)
    for segment, inside in (("near", xyz[:, 0] < 5), ("mid", (xyz[:, 0] >= 5) & (xyz[:, 0] < 20)),
                            ("far", xyz[:, 0] >= 20)):
        for side, positive in (("left", xyz[:, 1] >= 0), ("right", xyz[:, 1] < 0)):
            yield "segment_side", segment + "_" + side, inside & positive


def counts_and_scores(pred, ids):
    counts = confusion(pred, truth_channels(ids))
    return counts | metrics(counts)


def run(args):
    import torch
    from perception_lab.learning.v33_pointnet import PLANE, ROI_MAX, ROI_MIN, make_model, plane_channels
    from perception_lab.pointcloud.ground import segment_ground_piecewise

    start = perf_counter()
    outputs = args.store/"outputs"
    history = outputs/"v34_round_20261129_b"/"robo"
    base = args.store/"data/kitti_odometry/sequences/07"
    scan_bytes = (base/"velodyne"/(STEM+".bin")).read_bytes()
    label_bytes = (base/"labels"/(STEM+".label")).read_bytes()
    scan = np.frombuffer(scan_bytes, dtype="<f4").reshape(-1, 4)
    ids = np.frombuffer(label_bytes, dtype="<u4") & 65535
    if len(ids) != len(scan) or not np.isfinite(scan).all():
        raise ValueError("Invalid original KITTI input")
    plan = json.loads(PROTOCOL.read_bytes())
    if (history/"geometry/protocol.json").read_bytes() != PROTOCOL.read_bytes():
        raise ValueError("Historical observation protocol changed")
    assets = load_table(outputs/"v34_round_20261129_b/factorial/results/assets.csv")
    models, clean_history, weights = {}, {}, []
    torch.set_num_threads(1)
    for asset in assets:
        if asset["variant"] != "P3" or asset["weight"] not in ("1", "2"):
            continue
        path = Path(asset["path"])
        if digest(path.read_bytes()) != asset["sha256"]:
            raise ValueError("Changed checkpoint")
        ck = torch.load(path, weights_only=True, map_location="cpu")
        seed = int(asset["seed"])
        if (ck["variant"], ck["seed"]) != ("P3", seed):
            raise ValueError("Unexpected checkpoint identity")
        model = make_model("P3")
        model.load_state_dict(ck["model_state"])
        name = f"P3w{asset['weight']}_{seed}"
        models[name] = model.eval().to("cuda")
        weights.append(asset)
        archive_path = path.parent/"diagnosis_masks.npz"
        if digest(archive_path.read_bytes()) != asset["diagnosis_masks_sha256"]:
            raise ValueError("Changed clean diagnostic archive")
        with np.load(archive_path) as saved:
            clean_history[name] = saved["07_"+STEM].tobytes()
    if len(models) != 6:
        raise ValueError("Expected 6 P3 checkpoints")
    args.out.mkdir(parents=True, exist_ok=False)
    table(args.out/"weights.csv", weights)
    (args.out/"observation_protocol.json").write_bytes(PROTOCOL.read_bytes())
    original_roi = np.flatnonzero(crop_roi_mask(scan, ROI_MIN, ROI_MAX))
    np.savez_compressed(args.out/"original.npz", xyzi=scan, semantic_id=ids, roi=original_roi)
    sample, score, strata, cells, feature_stats, planes, changes, interventions = ([] for _ in range(8))
    prior = {(r["condition"], int(r["perturb_seed"]), r["method"], int(r["training_seed"])):r
             for r in load_table(history/"results/per_frame.csv") if r["sequence"]=="07" and r["frame"]=="359"}
    history_checked = 0
    observations = [(mode, seed, key) for seq, _, mode, seed, key in cases(plan) if seq == "07"]
    for mode, perturbation, case in observations:
        ident = dict(sequence="07", frame=359, condition=mode, perturb_seed=perturbation)
        meta = next(r for r in load_table(history/"geometry"/case/"manifest.csv") if r["frame"]=="359")
        masks = masks_from_archives(history, case, len(scan), SEEDS)
        keep, rows = masks.pop("survivors"), masks.pop("roi")
        positions = align_rows(original_roi, rows)
        if (meta["scan_sha256"] != digest(scan_bytes) or meta["labels_sha256"] != digest(label_bytes)
                or digest(rows.astype("<i4").tobytes()) != meta["roi_sha256"]
                or len(keep) != int(meta["retained"])
                or not np.array_equal(keep[crop_roi_mask(scan[keep], ROI_MIN, ROI_MAX)], rows)):
            raise ValueError(f"{case}: raw support mismatch")
        sample.append(ident | dict(raw=len(scan), survivors=len(keep), roi=len(rows),
                                   terrain=int(np.count_nonzero(ids[rows] == 72)), lost_rings=meta["occupied_lost"],
                                   scan_sha256=digest(scan_bytes), labels_sha256=digest(label_bytes),
                                   roi_sha256=meta["roi_sha256"]))
        xyz = scan[rows, :3]
        segments, _ = segment_ground_piecewise(xyz, config=PLANE, seed=0)
        channels = plane_channels(xyz, segments)
        obs_features = np.column_stack((scan[rows], channels))
        obs_features[:, :3] = (xyz-(ROI_MAX+ROI_MIN)/2) / ((ROI_MAX-ROI_MIN)/2)
        if mode == "clean":
            clean_features = obs_features
        counterfactual = clean_features[positions]
        if not np.array_equal(obs_features[:, :4], counterfactual[:, :4]):
            raise ValueError("Original XYZI mismatch")
        for j, segment in enumerate(segments):
            coeff = segment.plane if segment.plane is not None else [np.nan]*4
            planes.append(ident | dict(segment=j, source=segment.source, **dict(zip("abcd",coeff))))
        state = {}
        with torch.inference_mode():
            observed_tensor = torch.from_numpy(obs_features)[None].to("cuda")
            control_tensor = torch.from_numpy(counterfactual)[None].to("cuda")
            for name, model in models.items():
                prediction = (model(observed_tensor)[0] >= 0).cpu().numpy()
                if name in masks:
                    check_masks(prediction, rows, name, masks[name])
                if mode == "clean":
                    check_masks(prediction, rows, name, unpack(clean_history[name], len(rows)))
                masks[name] = prediction
                state[name] = (model(control_tensor)[0] >= 0).cpu().numpy() if mode != "clean" else prediction
        if mode == "clean":
            clean_masks = masks.copy()
        local_ids = ids[rows]
        grid, inv, density, normals, slopes = cell_geometry(xyz)
        for name, observed in masks.items():
            paired = clean_masks[name][positions]
            ref = counts_and_scores(paired, local_ids)
            outcome = counts_and_scores(observed, local_ids)
            method, _, seed_id = name.partition("_")
            key = ident | dict(method=method, train_seed=int(seed_id) if seed_id else 0)
            if method != "P3w1":
                old = prior[(mode, perturbation, {"Patchwork":"patchworkpp","P0":"original","P3w2":"candidate"}[method],
                             key["train_seed"])]
                for prefix, counters in (("observed_", outcome), ("paired_clean_", ref)):
                    for metric, value in counters.items():
                        if not np.isclose(float(old[prefix+metric]), value, rtol=0, atol=1e-12, equal_nan=True):
                            raise ValueError(f"{case} {name} {metric} differs from v3.4")
                history_checked += 1
            score.append(key | {"observed_"+k:v for k,v in outcome.items()}
                         | {"paired_clean_"+k:v for k,v in ref.items()})
            for dimension, group, chosen in strata_groups(xyz, density[inv], slopes[inv]):
                strata.append(key | dict(dimension=dimension, group=group, n=int(chosen.sum()))
                              | terrain_transitions(local_ids[chosen], paired[chosen], observed[chosen]))
            if name in state:
                control = counts_and_scores(state[name], local_ids)
                for metric in ("expanded_iou", "terrain_recall", "expanded_fpr"):
                    interventions.append(key | dict(metric=metric, clean_on_survivors=ref[metric],
                        fixed_clean_plane_repool=control[metric], recomputed_observed_plane=outcome[metric]))
        target_name = "P3w2_20261128"
        paired, observed = clean_masks[target_name][positions], masks[target_name]
        terrain = local_ids == 72
        targets = dict(terrain_n=terrain, paired_fn=terrain & ~paired, observed_fn=terrain & ~observed,
                       newly_missed=terrain & paired & ~observed, recovered=terrain & ~paired & observed)
        binned = {k:np.bincount(inv[val], minlength=len(grid)) for k,val in targets.items()}
        for i, (cx, cy) in enumerate(grid):
            cells.append(ident | dict(x_min_m=cx, y_min_m=cy, n=density[i], tilt_deg=slopes[i],
                         nx=normals[i,0], ny=normals[i,1], nz=normals[i,2]) | {k:v[i] for k,v in binned.items()})
        for tag, chosen in (("all", np.ones(len(rows), bool)), ("terrain", terrain),
                            ("newly_missed_20261128", targets["newly_missed"])):
            delta = channels[chosen, 0] - counterfactual[chosen, 4]
            feature_stats.append(ident | dict(scope=tag, n=len(delta),
                         signed_distance_median_m=np.median(delta) if len(delta) else np.nan,
                         absolute_distance_p95_m=np.percentile(np.abs(delta),95) if len(delta) else np.nan,
                         validity_flips=int(np.count_nonzero(channels[chosen,1] != counterfactual[chosen,5]))))
        for seed in SEEDS:
            one, two = (masks[f"P3w{w}_{seed}"] for w in (1,2))
            for label in np.unique(local_ids):
                hit = local_ids == label
                changes.append(ident | dict(train_seed=seed, semantic_id=label, support=int(hit.sum()),
                          positive_1x=int(np.count_nonzero(one & hit)), positive_2x=int(np.count_nonzero(two & hit)),
                          gained=int(np.count_nonzero(~one & two & hit)), lost=int(np.count_nonzero(one & ~two & hit)),
                          expanded_ground=bool(label in GROUND_IDS["expanded"]), ignored=bool(label in (0,1))))
        np.savez_compressed(args.out/(case+".npz"), raw_survivors=keep, roi_original_rows=rows,
                            signed_distance_m=channels[:,0], plane_valid=channels[:,1], **masks)
        print(case, len(rows), "rows, masks", len(masks), flush=True)
    for filename, records in (("support",sample), ("frame_metrics",score), ("terrain_strata",strata),
                              ("local_geometry_and_transitions",cells), ("plane_features",feature_stats),
                              ("fitted_planes",planes), ("sampling_class_changes",changes), ("interventions",interventions)):
        table(args.out/(filename+".csv"), records)
    (args.out/"receipt.json").write_text(json.dumps(dict(command=sys.argv, python=sys.executable,
        code_sha256=digest(Path(__file__).read_bytes()), torch=torch.__version__, numpy=np.__version__,
        gpu=torch.cuda.get_device_name(), observations=len(sample), predictions=len(score),
        archived_predictions_recounted=history_checked, weights_sha256=digest((args.out/"weights.csv").read_bytes()),
        seconds=perf_counter()-start), indent=2),encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=Path(os.environ.get("PERCEPTION_STORE", Path(__file__).resolve().parents[1])))
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
