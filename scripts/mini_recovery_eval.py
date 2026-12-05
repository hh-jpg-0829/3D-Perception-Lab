"""Evaluate static propagation, compensated radar motion and frozen M7 posterior selection."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from perception_lab.world_model.mini_geometry import GRID, RECOVERY_Z, cells, sector_rows
from perception_lab.world_model.mini_recovery import (
    diverse_order, dynamic_box_mask, geometry_score, history_candidates, in_free_voxels,
    posterior_rank, representatives,
)


def save_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    with Path(path).open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def camera_uv(xyz, ego_from_camera, k):
    camera = (xyz - ego_from_camera[:3, 3]) @ ego_from_camera[:3, :3]
    uvw = camera @ k.T
    uv = np.full((len(camera), 2), np.nan)
    front = camera[:, 2] > 0.1
    uv[front] = uvw[front, :2] / uvw[front, 2:3]
    return uv, front & (uv[:, 0] >= 0) & (uv[:, 0] < 400) & (uv[:, 1] >= 0) & (uv[:, 1] < 224)


def alignment_figure(data, scene, indices, path):
    from matplotlib import pyplot as plt

    for i in indices:
        obs = data.inputs(scene, i)
        radar = data.raw_radar(scene, i, i)
        k, tf = obs["intrinsics"][-1], obs["anchor_from_camera"][-1]
        uv, good = camera_uv(radar[:, :3], tf, k)
        if good.any() and obs["camera_valid"][-1]:
            break
    else:
        raise RuntimeError("No camera-visible radar measurement in alignment smoke windows")
    xyz = data.raw_lidar(scene, i, i)[:, :3]
    pixels, vis = camera_uv(xyz, tf, k)
    end = radar[:, :3].copy()
    end[:, :2] += radar[:, 4:6] * 0.5
    ends, valid_end = camera_uv(end, tf, k)
    arrows = good & valid_end
    fig, (ax, bev) = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    ax.imshow(obs["image"][-1].transpose(1, 2, 0))
    ax.scatter(*pixels[vis][::5].T, c="#44D5D2", s=1, alpha=.45, label="LiDAR (1 in 5 visible)")
    ax.scatter(*uv[good].T, s=14, c="#E69F00", edgecolors="black", linewidths=.4, label="Radar")
    ax.quiver(*uv[arrows].T, *(ends[arrows]-uv[arrows]).T, angles="xy", scale_units="xy", scale=1,
              color="#F3C43A", width=.005)
    ax.set(xlim=(0, 400), ylim=(224, 0), title="Projection into CAM_FRONT")
    ax.legend(loc="lower right", fontsize=8)
    rows, _ = cells(xyz)
    bev.scatter(xyz[rows, 1], xyz[rows, 0], s=.5, c="#5D7783", alpha=.5)
    bev.scatter(radar[:, 1], radar[:, 0], color="#E69F00", s=12)
    bev.quiver(radar[:, 1], radar[:, 0], .5*radar[:, 5], .5*radar[:, 4],
               angles="xy", scale_units="xy", scale=1, color="#B34D00")
    bev.set(aspect="equal", xlim=(20, -20), ylim=(0, 40), xlabel="left y (m)", ylabel="forward x (m)",
            title="Compensated planar velocity × 0.5 s")
    fig.suptitle(f"nuScenes-mini   |   {scene} · sweep {i}   |   traditional front radar")
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return {"scene":scene, "sweep":i, "visible_lidar":int(vis.sum()), "visible_radar":int(good.sum()),
            "timestamps_us":obs["timestamps"][-1].tolist(), "vector_seconds":.5}


def score_run(data, run, cfg):
    run = Path(run)
    params = cfg["recovery"]
    outputs = run / "recovery"
    outputs.mkdir(exist_ok=False)
    details, lineage, timing = [], [], []
    for scene in cfg["split"]["test"]:
        for anchor in data.recovery_anchors(scene):
            start = perf_counter()
            # Candidate construction and predictions use only the history and damaged input.
            raw = {m:history_candidates(data, scene, anchor, params, velocity_mode=m, deduplicate=False)
                   for m in ("static", "normal", "zero", "shuffle")}
            pools = {m:representatives(pool,params["history_voxel_m"]) for m,pool in raw.items()}
            damaged_free = data.free_voxels(scene, anchor, anchor, sector_center=0)
            xyz = data.raw_lidar(scene, anchor, anchor)[:, :3]
            rows, _ = cells(xyz)
            truth = xyz[rows[sector_rows(xyz[rows])]]
            free = data.free_voxels(scene, anchor, anchor)
            boxes = data.boxes(scene, anchor, anchor)
            moving_reference = truth[dynamic_box_mask(truth, boxes, params["dynamic_speed_mps"])]
            folder = outputs / scene / f"{anchor:06d}"
            folder.mkdir(parents=True)
            stable, grids = {}, {}
            common_source_priorities = np.random.default_rng(1207 + anchor)
            ids = sorted({tuple(row) for pool in pools.values() for row in pool.source})
            priorities = dict(zip(ids, common_source_priorities.random(len(ids))))
            for name, pool in pools.items():
                order = np.argsort([priorities[tuple(row)] for row in pool.source], kind="stable")
                blocked = in_free_voxels(pool.xyz, damaged_free)
                stable[name] = order[~blocked[order]]
                grids[name] = cells(pool.xyz)[1]
                np.savez_compressed(folder / f"{name}.npz", xyz=pool.xyz, source=pool.source, warped=pool.warped,
                                    raw_source=raw[name].source, raw_xyz=raw[name].xyz, raw_warped=raw[name].warped,
                                    eligible_order=stable[name], blocked=blocked,
                                    reference=truth if name == "static" else np.empty((0,3)),
                                    reference_row=rows[sector_rows(xyz[rows])] if name=="static" else [])

            # The cap-limited capacity depends only on the number of admissible candidates
            # in each occupied XY cell, independent of network scores, seed and labels.
            cap = 2
            capacities = [len(order) for order in stable.values()]
            for base in ("normal", "zero"):
                capacities.append(len(diverse_order(stable[base], grids[base], cap)))
            common_capacity = min(capacities)
            evaluation_masks = {
                (is_raw, name): dynamic_box_mask(pool.xyz, boxes, params["dynamic_speed_mps"])
                for is_raw, source_pools in ((True, raw), (False, pools)) for name, pool in source_pools.items()
            }

            def record(name, seed, base, take, policy, budget):
                is_raw = policy == "unfiltered"
                pool = raw[base] if is_raw else pools[base]
                in_moving_box = evaluation_masks[is_raw, base]
                pred = pool.xyz[take]
                moving_pred = pred[in_moving_box[take]]
                for roi, estimate, reference, domain_size in (
                    ("all", pred, truth, len(pool.xyz)),
                    ("dynamic_boxes", moving_pred, moving_reference, int(in_moving_box.sum())),
                ):
                    _, xy = cells(estimate)
                    n_cells = len(np.unique(np.ravel_multi_index(xy.T, GRID.shape)))
                    for margin in params["distance_thresholds_m"]:
                        details.append(dict(scene=scene, anchor=anchor, history_sweeps=sum(anchor+x>=0 for x in (-2,-4,-6)),
                                            method=name, seed=seed, policy=policy, budget=budget,
                                            domain=roi, tolerance=margin, candidates=len(pool.xyz),
                                            selected=len(pred), dynamic_warped=int(pool.warped[take].sum()),
                                            distinct_bev_cells=n_cells, domain_candidates=domain_size,
                                            coverage=len(estimate)/domain_size if domain_size else None,
                                            **geometry_score(estimate, reference, free, margin)))

            for name in pools:
                record(name, "", name, np.arange(len(raw[name].xyz)), "unfiltered", "all")
            for b in params["max_points"]:
                k = min(b, common_capacity)
                for name in pools:
                    record(name, "", name, stable[name][:k], "equal_points", b)
            for seed in cfg["seeds"]:
                for variant, base in (("M7","normal"), ("M7_radar_zero","zero"), ("M7_camera_off","normal")):
                    npz = run/"predictions"/variant/f"seed_{seed}"/scene/f"{anchor:06d}.npz"
                    with np.load(npz) as posterior:
                        order, uncertainty, blocked = posterior_rank(pools[base], posterior, damaged_free)
                        ij = grids[base]
                        occupied = posterior["posterior_occ"][ij[:,0],ij[:,1]] >= params["posterior_occupancy_threshold"]
                    for selector in ("raw_rank", "diverse"):
                        method = f"{variant}_{selector}"
                        ranked = order if selector == "raw_rank" else diverse_order(order, ij, cap)
                        file = folder / f"{method}_{seed}.npz"
                        np.savez_compressed(file, order=ranked, raw_order=order, uncertainty=uncertainty,
                                            blocked=blocked, occupied=occupied, common_capacity=common_capacity)
                        lineage.append(dict(scene=scene,anchor=anchor,method=method,seed=seed,pool=base,
                                            origins="DYNAMIC_WARPED or HISTORY_STATIC",candidate_file=f"{base}.npz",
                                            selection_file=file.name,source_columns="scene_sweep_index,original_lidar_row"))
                        for b in params["max_points"]:
                            k = min(b, common_capacity)
                            record(method, seed, base, ranked[:k], "equal_points", b)
                        for threshold in params["uncertainty_thresholds"]:
                            take = order[occupied[order] & (uncertainty[order] <= threshold)]
                            if selector == "diverse":
                                take = diverse_order(take, ij, cap)
                            record(method, seed, base, take, "abstain", threshold)
            timing.append(dict(scene=scene, anchor=anchor, wall_seconds=perf_counter()-start))
    save_csv(outputs/"frames.csv", details)
    save_csv(outputs/"lineage.csv", lineage)
    save_csv(outputs/"times.csv", timing)
    groups = defaultdict(list)
    for r in details:
        for region in (r["scene"], "ALL"):
            groups[(region,r["method"],r["seed"],r["policy"],r["budget"],r["domain"],r["tolerance"])].append(r)
    summary = []
    for key, part in groups.items():
        item = dict(zip(("scene","method","seed","policy","budget","domain","tolerance"),key))
        for field in ("n_out","n_ref","hit_out","hit_ref","free_insertions","candidates","selected",
                      "domain_candidates", "distinct_bev_cells"):
            item[field] = sum(r[field] for r in part)
        p = item["hit_out"]/item["n_out"] if item["n_out"] else None
        r = item["hit_ref"]/item["n_ref"] if item["n_ref"] else None
        cd = [x["chamfer_m"] for x in part if x["chamfer_m"] is not None]
        summary.append(dict(**item,frames=len(part),empty_output=sum(x["n_out"]==0 for x in part),
                            precision=p,recall=r,fscore=2*p*r/(p+r) if p and r else
                            (0. if item["n_ref"] or item["n_out"] else None),
                            risk=1-p if p is not None else None,
                            coverage=item["n_out"]/item["domain_candidates"] if item["domain_candidates"] else None,
                            cd_defined=len(cd),chamfer_m=np.mean(cd) if cd else None,
                            free_rate=item["free_insertions"]/item["n_out"] if item["n_out"] else None))
    save_csv(outputs/"summary.csv", summary)
    _risk_curve(run, summary, cfg["seeds"])
    _case_figure(run, details, cfg)


def _risk_curve(run, summary, seeds):
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1,2,figsize=(10,4), sharey=True, layout="constrained")
    for ax, domain in zip(axes, ("all","dynamic_boxes")):
        for seed, color in zip(seeds, ("#0072B2","#D55E00"), strict=True):
            for method, style in (("M7_raw_rank", "-"), ("M7_diverse", "--")):
                rows = [r for r in summary if r["scene"]=="ALL" and r["domain"]==domain
                        and r["method"]==method and r["seed"]==seed and r["policy"]=="abstain"
                        and r["tolerance"]==.30]
                rows.sort(key=lambda r: float(r["budget"]))
                ax.plot([np.nan if r["coverage"] is None else 100*r["coverage"] for r in rows],
                        [np.nan if r["risk"] is None else 100*r["risk"] for r in rows],
                        marker="o",ls=style,color=color,label=f"{method[3:]} · {seed}")
        ax.set(xlim=(0,100),ylim=(0,100),xlabel="Candidates retained in this domain (%)",
               title="All hidden surfaces" if domain=="all" else "Moving-box subset")
        ax.grid(alpha=.25)
    axes[0].set_ylabel("Unmatched inserted points at 0.30 m (%)")
    axes[1].legend(fontsize=8)
    fig.suptitle("M7 uncertainty abstention · free-evidence conflicts excluded")
    fig.savefig(run/"figures/mm_wm_risk_coverage.png",dpi=160)
    plt.close(fig)


def _case_figure(run, details, cfg):
    from matplotlib import pyplot as plt

    budget = cfg["recovery"]["case_budget"]
    seed = cfg["seeds"][0]
    case = defaultdict(dict)
    for row in details:
        if (row["policy"]=="equal_points" and row["budget"]==budget and row["domain"]=="all"
            and row["tolerance"]==.30 and row["method"] in ("normal","M7_diverse")
            and row["seed"] in ("",seed) and row["fscore"] is not None and row["n_ref"] and row["selected"]):
            point = case[(row["scene"],row["anchor"])]
            point[row["method"]] = row["fscore"]
            point["selected"] = row["selected"]
    diffs = sorted((v["M7_diverse"]-v["normal"], k) for k,v in case.items() if {"M7_diverse","normal"}<=v.keys())
    if not diffs:
        fig, ax = plt.subplots(figsize=(8,3))
        ax.set_axis_off()
        ax.text(.5, .5, "No keyframe has both a nonempty paired output and a hidden reference.",
                ha="center", va="center", transform=ax.transAxes)
        fig.savefig(run/"figures/mm_wm_3d_recovery_cases.png",dpi=180)
        plt.close(fig)
        (run/"recovery/cases.json").write_text("[]",encoding="utf8")
        return
    positive = [d for d in diffs if d[0] > 0]
    panels = [positive[len(positive)//2] if positive else diffs[-1], diffs[0]]
    reasons = ["median positive delta" if positive else "largest delta; no improvement case",
               "largest regression" if diffs[0][0]<0 else "smallest delta; no regression case"]
    fig, axes = plt.subplots(2,4,figsize=(15,7.2),layout="constrained",
                             subplot_kw={"projection":"3d"})
    case_meta = []
    for row,(gain,(scene,anchor)) in enumerate(panels):
        folder = run/"recovery"/scene/f"{anchor:06d}"
        with np.load(folder/"static.npz") as f:
            ref = f["reference"].copy()
        k = case[(scene,anchor)]["selected"]
        for col, name in enumerate(("static", "normal", "M7_raw_rank", "M7_diverse")):
            base = name if name in ("static", "normal") else "normal"
            with np.load(folder/f"{base}.npz") as f:
                cloud = f["xyz"]
                take = f["eligible_order"][:k]
            if name != base:
                with np.load(folder/f"{name}_{seed}.npz") as selection:
                    take = selection["order"][:k]
            xyz = cloud[take]
            ax = axes[row,col]
            ax.scatter(*ref.T,s=1,c="#999999",alpha=.4)
            ax.scatter(*xyz.T,s=3,c=("#0072B2","#D55E00","#CC79A7","#009E73")[col],alpha=.8)
            ax.set(xlim=GRID.x,ylim=(-12,12),zlim=RECOVERY_Z,xlabel="x (m)",ylabel="y (m)",zlabel="z (m)")
            ax.set_box_aspect((40,24,8))
            ax.view_init(elev=27,azim=-65)
            ax.set_title(f"{['Static history','Velocity warp','M7 raw rank','M7 diverse'][col]} · {scene}/{anchor}",fontsize=9)
        case_meta.append(dict(scene=scene,anchor=anchor,delta_f_pp=gain*100,selected=k,reference_points=len(ref),
                              comparison="M7_diverse minus normal",selection_rule=reasons[row],seed=seed))
    fig.suptitle("30° synthetic loss on measured LiDAR · grey = withheld returns\n"
                 f"Equal count, seed {seed}. M7 diverse − velocity warp F: {panels[0][0]*100:+.2f} / {panels[1][0]*100:+.2f} pp")
    fig.savefig(run/"figures/mm_wm_3d_recovery_cases.png",dpi=180)
    plt.close(fig)
    (run/"recovery/cases.json").write_text(json.dumps(case_meta,indent=2),encoding="utf8")
