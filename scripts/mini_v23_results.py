"""Recount a finished V2.3 experiment from per-frame results, then write its review evidence."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np


FIXED = ("persistence", "all_occupied", "all_empty")
GROUPS = ("M1", "M4", "M5", "M7")
INTERVENTIONS = ("M7_radar_zero", "M7_camera_off")
GEOMETRY = ("static", "normal", "zero", "shuffle")
SELECTORS = tuple(f"{m}_{s}" for m in ("M7", *INTERVENTIONS) for s in ("raw_rank", "diverse"))
DOMAINS = ("known_occ", "known_free", "whole_echo", "moving_box_occ", "static_box_occ", "dynamic_head")
REGIONS = ("all", "dynamic_boxes")
GCOUNTS = ("n_out", "n_ref", "hit_out", "hit_ref", "free_insertions", "candidates", "domain_candidates",
           "selected", "distinct_bev_cells")
REPO = Path(__file__).resolve().parents[1]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def ratio(a, b):
    return a / b if b else None


def numeric(v):
    return None if v in (None, "") else float(v)


def compare(expected, actual, label):
    for k, v in expected.items():
        measured = numeric(actual[k])
        if v is None:
            equal = measured is None
        else:
            equal = measured is not None and math.isclose(v, measured, rel_tol=1e-11, abs_tol=1e-12)
        if not equal:
            raise ValueError(f"{label}: {k} independently recounts to {v}, reported {measured}")


def equal_set(observed, expected, label):
    if observed != expected:
        raise ValueError(f"{label}: missing={next(iter(expected - observed), None)}, "
                         f"unexpected={next(iter(observed - expected), None)}")


def seed_means(samples, fields):
    result = {"samples": samples}
    for k in fields:
        values = [s[k] for s in samples]
        result[k] = mean(values) if all(v is not None for v in values) else None
    return result


def recount_bev(rows):
    tp, fp, fn, support = (sum(int(r[k]) for r in rows) for k in ("tp", "fp", "fn", "evaluated_cells"))
    frame_ious = []
    for r in rows:
        a, b, c = (int(r[k]) for k in ("tp", "fp", "fn"))
        v = ratio(a, a+b+c)
        compare({"iou":v}, r, f"BEV anchor {r['scene']}/{r['anchor']}")
        if v is not None:
            frame_ious.append(v)
    return dict(tp=tp, fp=fp, fn=fn, iou=ratio(tp, tp+fp+fn), precision=ratio(tp, tp+fp),
                recall=ratio(tp, tp+fn), f1=ratio(2*tp, 2*tp+fp+fn), evaluated_cells=support,
                macro_iou=mean(frame_ious) if frame_ious else None,
                defined_frame_ious=len(frame_ious), frames=len(rows))


def verify_forecast(run, seeds, anchors):
    identity = {(r["scene"], r["i"], h, d) for r in anchors for h in (0, 2, 6, 10)
                if r["complete"] or (h == 0 and r["keyframe"]) for d in DOMAINS}
    reference_support = {}
    all_records, forecast, timings = [], {}, {}
    hashes = {}
    for method in (*FIXED, *GROUPS, *INTERVENTIONS):
        aggregate = defaultdict(list)
        for seed in ([0] if method in FIXED else seeds):
            stem = f"{method}_{seed}"
            framefile = run/"metrics"/f"{stem}_frames.csv"
            summaryfile = run/"metrics"/f"{stem}_summary.json"
            groups = defaultdict(list)
            seen = set()
            for r in csv_rows(framefile):
                scene, i, h, domain = r["scene"], int(r["anchor"]), int(r["sweep_offset"]), r["domain"]
                key = scene, i, h, domain
                if (key in seen or r["method"] != method or int(r["seed"]) != seed
                        or r["task"] != ("future" if h else "posterior")):
                    raise ValueError(f"Duplicate or mislabeled BEV row: {stem}, {key}")
                seen.add(key)
                tp, fp, fn, cells = (int(r[k]) for k in ("tp", "fp", "fn", "evaluated_cells"))
                if min(tp, fp, fn, cells) < 0 or tp+fp+fn > cells:
                    raise ValueError(f"Invalid confusion matrix: {stem}, {key}")
                support = cells, tp+fn
                if reference_support.setdefault(key, support) != support:
                    raise ValueError(f"Different BEV evaluation point set: {stem}, {key}")
                if method in ("all_occupied", "all_empty") and domain in ("known_free", "known_occ","whole_echo"):
                    positive = (method == "all_occupied") != (domain == "known_free")
                    if tp+fp != (cells if positive else 0):
                        raise ValueError(f"Incorrect constant baseline: {stem}, {key}")
                for scope in (scene, "ALL"):
                    groups[scope, h, domain].append(r)
            equal_set(seen, identity, stem)
            summary = load(summaryfile)
            if summary["method"] != method or summary["seed"] != seed:
                raise ValueError(f"Wrong summary identity: {stem}")
            summary_rows = {(r["scene"], r["sweep_offset"], r["domain"]):r for r in summary["rows"]}
            if len(summary_rows) != len(summary["rows"]):
                raise ValueError(f"Duplicate BEV summary: {stem}")
            equal_set(set(groups), set(summary_rows), stem)
            for (scope, h, domain), part in groups.items():
                values = recount_bev(part)
                compare({k:v for k,v in values.items() if k != "evaluated_cells"},
                        summary_rows[scope, h, domain], (stem, scope, h, domain))
                row = dict(scene=scope, method=method, seed=seed, horizon=h, domain=domain, **values)
                all_records.append(row)
                if scope == "ALL":
                    aggregate[h,domain].append(row)
            timings[stem] = summary["time"]
            for path in (framefile, summaryfile):
                hashes[path.relative_to(run).as_posix()] = sha(path)
        forecast[method] = {}
        for (h, domain), part in aggregate.items():
            forecast[method].setdefault(str(h), {})[domain] = seed_means(
                part, ("iou","precision","recall","f1","macro_iou"))
    return forecast, all_records, timings, hashes


def recount_geometry(rows):
    c = {k:sum(int(r[k]) for r in rows) for k in GCOUNTS}
    p, r = ratio(c["hit_out"],c["n_out"]), ratio(c["hit_ref"],c["n_ref"])
    f = 2*p*r/(p+r) if p and r else (0. if c["n_out"] or c["n_ref"] else None)
    cd = [float(row["chamfer_m"]) for row in rows if row["chamfer_m"] != ""]
    return dict(**c, frames=len(rows), empty_output=sum(int(row["n_out"]) == 0 for row in rows),
                precision=p, recall=r, fscore=f, coverage=ratio(c["n_out"], c["domain_candidates"]),
                risk=1-p if p is not None else None, free_rate=ratio(c["free_insertions"],c["n_out"]),
                cd_defined=len(cd), chamfer_m=mean(cd) if cd else None)


def xy_cells(xyz):
    return np.floor((xyz[:, :2] + [0.,20.]) / .25).astype(np.int64)


def verify_selections(folder, rows, budgets, seeds):
    """Match the frozen eligible/ranked rows to the archived 3-D reference and per-frame CSV."""
    from scipy.spatial import cKDTree
    with np.load(folder/"static.npz") as f:
        ref = f["reference"]
        ref_rows = f["reference_row"]
        if len(ref_rows) != len(ref) or len(np.unique(ref_rows)) != len(ref):
            raise ValueError(f"Invalid reference row IDs: {folder}")
    tree = cKDTree(ref) if len(ref) else None
    pools = {}
    for method in GEOMETRY:
        with np.load(folder/f"{method}.npz") as f:
            pools[method] = f["xyz"], f["eligible_order"], f["blocked"]
            source = f["source"]
            if (source.shape != (len(f["xyz"]),2) or np.any(source < 0) or
                not np.isin(int(folder.name)-source[:,0], (2,4,6)).all() or
                len(np.unique(source,axis=0)) != len(source)):
                raise ValueError(f"Invalid historical source rows: {folder}/{method}")
    capacity = min(len(order) for _, order, _ in pools.values())
    for name in ("normal", "zero"):
        xyz, order, _ = pools[name]
        _, counts = np.unique(xy_cells(xyz[order]), axis=0, return_counts=True)
        capacity = min(capacity, int(np.minimum(counts, 2).sum()))
    for method in (*GEOMETRY, *SELECTORS):
        for seed in ([""] if method in GEOMETRY else map(str, seeds)):
            base = method if method in GEOMETRY else ("zero" if "radar_zero" in method else "normal")
            xyz, order, blocked = pools[base]
            if method in SELECTORS:
                with np.load(folder/f"{method}_{seed}.npz") as f:
                    order = f["order"]
                    if int(f["common_capacity"]) != capacity or not np.array_equal(blocked, f["blocked"]):
                        raise ValueError(f"Candidate pool or cap changed: {folder}/{method}/{seed}")
            if len(order) and (np.min(order) < 0 or np.max(order) >= len(xyz) or
                               len(np.unique(order)) != len(order) or np.any(blocked[order])):
                raise ValueError(f"Invalid eligible order: {folder.name}/{method}/{seed}")
            for budget in budgets:
                row = rows[(method, seed, str(budget))]
                selected = int(row["n_out"])
                points = xyz[order[:selected]]
                _, counts = np.unique(xy_cells(points), axis=0, return_counts=True)
                if method.endswith("_diverse") and len(counts) and counts.max() > 2:
                    raise ValueError(f"Two-point BEV cap violated: {folder}/{method}")
                if (selected != min(budget,capacity) or selected != len(points) or int(row["n_ref"]) != len(ref) or
                    int(row["distinct_bev_cells"]) != len(counts)):
                    raise ValueError(f"Saved selection disagrees with frame counts: {folder}/{method}")
                if len(points) and tree is not None:
                    fwd = tree.query(points)[0]
                    rev = cKDTree(points).query(ref)[0]
                    values = {"hit_out":int((fwd <= .30).sum()), "hit_ref":int((rev <= .30).sum()),
                              "chamfer_m":float((fwd.mean()+rev.mean())/2)}
                else:
                    values = {"hit_out":0, "hit_ref":0, "chamfer_m":None}
                compare(values, row, (folder.name, method, seed, budget))


def verify_recovery(run, cfg, anchors):
    params, seeds = cfg["recovery"], cfg["seeds"]
    keyframes = {(r["scene"],r["i"]) for r in anchors if r["keyframe"]}
    budgets = params["max_points"]
    policies = {"unfiltered":["all"], "equal_points":list(map(str,budgets)),
                "abstain":[str(float(x)) for x in params["uncertainty_thresholds"]]}
    specs = set()
    for policy, bs in policies.items():
        methods = GEOMETRY if policy == "unfiltered" else SELECTORS if policy == "abstain" else (*GEOMETRY,*SELECTORS)
        for method in methods:
            ss = [""] if method in GEOMETRY else list(map(str,seeds))
            specs.update(product([method],ss,[policy],bs,REGIONS,map(str,params["distance_thresholds_m"])))
    def key(r):
        return tuple(r[k] for k in ("method","seed","policy","budget","domain","tolerance"))
    groups, by_frame = defaultdict(list), defaultdict(dict)
    by_scene = set(cfg["split"]["test"])
    matched, refs = {}, {}
    for r in csv_rows(run/"recovery/frames.csv"):
        scene, i = r["scene"], int(r["anchor"])
        spec = key(r)
        if spec in by_frame[scene,i] or spec not in specs or (scene,i) not in keyframes:
            raise ValueError(f"Unexpected 3-D score: {scene}/{i}/{spec}")
        by_frame[scene,i][spec] = r
        c = {k:int(r[k]) for k in GCOUNTS}
        if (min(c.values()) < 0 or c["n_out"] > c["domain_candidates"] or c["n_out"] > c["selected"]
            or c["hit_out"] > c["n_out"] or c["hit_ref"] > c["n_ref"] or c["free_insertions"] > c["n_out"]
            or c["distinct_bev_cells"] > c["n_out"] or (r["domain"] == "all" and c["selected"] != c["n_out"])):
            raise ValueError(f"Invalid 3-D support: {scene}/{i}/{spec}")
        if refs.setdefault((scene,i,r["domain"]), c["n_ref"]) != c["n_ref"]:
            raise ValueError(f"Mismatched hidden reference counts: {scene}/{i}/{spec}")
        one = recount_geometry([r])
        compare({k:one[k] for k in ("precision","recall","fscore","free_rate","coverage")},r,(scene,i,spec))
        if bool(c["n_ref"] and c["n_out"]) != (one["chamfer_m"] is not None):
            raise ValueError(f"Undefined or spuriously defined Chamfer: {scene}/{i}/{spec}")
        if r["policy"] == "equal_points":
            if c["selected"] > int(r["budget"]) or matched.setdefault((scene,i,r["budget"]), c["selected"]) != c["selected"]:
                raise ValueError(f"Mismatched per-frame output budget: {scene}/{i}/{spec}")
        for scope in (scene, "ALL"):
            groups[(scope,*spec)].append(r)
    equal_set(set(by_frame), keyframes, "3-D keyframes")
    expected_lineage = {(s,i,m,str(seed)) for s,i in keyframes for m,seed in product(SELECTORS,seeds)}
    lineage = set()
    for r in csv_rows(run/"recovery/lineage.csv"):
        k = r["scene"],int(r["anchor"]),r["method"],r["seed"]
        base = "zero" if "radar_zero" in r["method"] else "normal"
        if (k in lineage or r["pool"] != base or r["candidate_file"] != base+".npz" or
            r["selection_file"] != f"{r['method']}_{r['seed']}.npz"):
            raise ValueError(f"Ambiguous recovery provenance: {k}")
        lineage.add(k)
    equal_set(lineage, expected_lineage, "per-frame selector provenance")
    for (scene,i), frame in by_frame.items():
        equal_set(set(frame),specs,f"3-D methods for {scene}/{i}")
        selection_rows = {(m,s,b):r for (m,s,policy,b,domain,t),r in frame.items()
                          if (policy,domain,float(t)) == ("equal_points","all",.30)}
        verify_selections(run/"recovery"/scene/f"{i:06d}", selection_rows, budgets, seeds)
    summary_rows = list(csv_rows(run/"recovery/summary.csv"))
    summary = {(r["scene"],*key(r)):r for r in summary_rows}
    if len(summary) != len(summary_rows):
        raise ValueError("Duplicate recovery summary rows")
    equal_set(set(summary), {(scope,*s) for scope in by_scene | {"ALL"} for s in specs}, "geometry summary")
    reduction, risk, records = defaultdict(list), [], []
    for (scope, method, seed, policy, b, domain, t), part in groups.items():
        value = recount_geometry(part)
        compare(value,summary[scope,method,seed,policy,b,domain,t],(scope,method,seed,policy,b,domain,t))
        row = dict(scene=scope,method=method,seed=int(seed) if seed else None,policy=policy,budget=b,
                   domain=domain,tolerance=float(t),**value)
        records.append(row)
        if scope != "ALL":
            continue
        if policy == "abstain":
            risk.append(row)
        else:
            reduction[method,"unfiltered" if policy == "unfiltered" else b,domain,f"{float(t):.2f}"].append(row)
    result = {}
    for (method,b,domain,t),part in reduction.items():
        result.setdefault(method,{}).setdefault(b,{}).setdefault(domain,{})[t] = seed_means(
            part, ("precision","recall","fscore","free_rate","chamfer_m","distinct_bev_cells","n_ref","n_out"))
    return result, records, risk, by_frame


def verify_cases(run, cfg, frames):
    seed, budget = cfg["seeds"][0], str(cfg["recovery"]["case_budget"])
    eligible = []
    for key, methods in frames.items():
        selector = ("equal_points", budget, "all", "0.3")
        baseline = methods[("normal", "", *selector)]
        candidate = methods[("M7_diverse", str(seed), *selector)]
        if int(baseline["n_ref"]) and int(baseline["selected"]):
            delta = float(candidate["fscore"]) - float(baseline["fscore"])
            eligible.append((delta, key, int(baseline["selected"]), int(baseline["n_ref"])))
    eligible.sort()
    positive = [r for r in eligible if r[0] > 0]
    expected = [positive[len(positive)//2] if positive else eligible[-1], eligible[0]] if eligible else []
    cases = load(run/"recovery/cases.json")
    if len(cases) != len(expected):
        raise ValueError("Missing or excess representative recovery frames")
    for row, (delta, (scene, i), nout, nref) in zip(cases, expected):
        if row["scene"] != scene or row["seed"] != seed:
            raise ValueError("Inconsistent recovery case scene or seed")
        compare(dict(delta_f_pp=delta*100, anchor=i, selected=nout, reference_points=nref), row, "case")
    return cases


def verify_fit(run, cfg, protocol, hashes):
    complete = load(run/"network_complete.json")
    seeds = cfg["seeds"]
    if len(seeds) != 2 or len(set(seeds)) != 2 or complete["models"] != 8:
        raise ValueError("Expected four methods with two independent fits each")
    expected = {Path("fit")/g/f"seed_{s}"/"best.pt" for g, s in product(GROUPS, seeds)}
    checkpoints = {Path(n):v for n,v in complete["checkpoints"].items()}
    equal_set(set(checkpoints), expected, "weights")
    fits = []
    for rel in sorted(expected):
        base = run/rel.parent
        meta = load(base/"frozen.json")
        weights = sha(run/rel)
        if (checkpoints[rel] != weights or meta["weights_sha256"] != weights or
            rel != Path("fit")/meta["group"]/f"seed_{meta['seed']}"/"best.pt"):
            raise ValueError(f"Checkpoint identity or SHA mismatch: {rel}")
        epochs = list(csv_rows(base/"epochs.csv"))
        if (meta["epochs"] != cfg["epochs"] or
            [int(r["epoch"]) for r in epochs] != list(range(1, cfg["epochs"]+1)) or
            not all(math.isfinite(float(r[k])) for r in epochs for k in ("validation_iou","loss","lr"))):
            raise ValueError(f"Invalid or incomplete learning curve: {rel}")
        best = max(epochs, key=lambda r:float(r["validation_iou"]))
        compare(dict(best_epoch=int(best["epoch"]), validation_mean_known_iou=float(best["validation_iou"])),
                meta, rel)
        fits.append(meta)
        for name in ("epochs.csv","frozen.json","best.pt"):
            hashes[(rel.parent/name).as_posix()] = weights if name == "best.pt" else sha(base/name)
    return dict(fit=fits,peak_reserved_gib=max(r["peak_reserved_bytes"] for r in fits)/2**30,
                peak_allocated_gib=max(r["peak_allocated_bytes"] for r in fits)/2**30,
                training_validation_seconds=sum(r["training_and_validation_seconds"] for r in fits),
                cache_build_seconds=protocol["cache_build_seconds"],device=protocol["gpu"])


def verify_results(run):
    """Validate original run files before creating the two derived review files; safe to rerun."""
    run = Path(run).resolve()
    cfg = load(run/"config.json")
    signature = sha(run/"config.json")
    protocol = load(run/"network_protocol.json")
    gate = load(run/"pretraining_checks.json")
    if (cfg["experiment_version"] != "v2.3-fix" or cfg["target_offsets"] != [2,6,10] or
        set(cfg["recovery"]["max_points"]) != {512,1024} or set(cfg["recovery"]["distance_thresholds_m"]) != {.25,.30} or
        protocol["split"] != cfg["split"] or protocol["seeds"] != cfg["seeds"] or tuple(protocol["groups"]) != GROUPS or
        protocol["config_sha256"] != signature or gate["config_sha256"] != signature or gate["passed"] is not True):
        raise ValueError("Incomplete protocol or changed configuration")
    for field, path in (("observation_gate_sha256", "observation_gate.json"),
                        ("camera_gate_sha256","camera_gate.json"), ("pytest_sha256",gate["pytest_log"])):
        if gate[field] != sha(run/path):
            raise ValueError(f"Pretraining evidence changed: {path}")
    observation, camera = load(run/"observation_gate.json"), load(run/"camera_gate.json")
    if (observation["gate_passed"] is not True or camera["passed"] is not True or
        observation["config_sha256"] != signature or camera["config_sha256"] != signature):
        raise ValueError("Unpassed observation/camera gate")
    files = ["config.json","network_protocol.json","network_complete.json","pretraining_checks.json",
             "observation_gate.json","camera_gate.json","inventory.json","split_audit.json","causality_smoke.json",
             "devkit_parity.json","alignment_smoke.json","mini_network_cache/index.json",
             "metrics/paired_bev.csv","metrics/seed_summary.csv", "train_eval.log",gate["pytest_log"],
             "recovery/frames.csv","recovery/summary.csv","recovery/lineage.csv","recovery/times.csv",
             "recovery/cases.json","figures/mm_wm_bev_compare.json"]
    figures = ["mm_wm_alignment_check","mm_wm_bev_compare","mm_wm_3d_recovery_cases","mm_wm_risk_coverage"]
    files += [f"figures/{name}.png" for name in figures]
    hashes = {p:sha(run/p) for p in files}
    sources = dict(protocol["inputs_sha256"])
    training_sources = {"mini_train.py","mini_model.py","mini_geometry.py","mini_data.py"}
    if (not training_sources.issubset(sources) or camera["model_sha256"] != sources["mini_model.py"] or
        observation["kernel_sha256"] not in (v for k,v in sources.items() if k not in training_sources)):
        raise ValueError("Training and preflight source/kernel digests differ")
    for name,digest in observation["sources_sha256"].items():
        if name in sources and sources[name] != digest:
            raise ValueError(f"Preflight and training source mismatch: {name}")
    source_root = run/"source_snapshot" if (run/"source_snapshot").is_dir() else REPO
    for sub in ("scripts/mini_train.py","src/perception_lab/world_model/mini_model.py",
                "src/perception_lab/world_model/mini_data.py","src/perception_lab/world_model/mini_geometry.py",
                "src/perception_lab/world_model/mini_recovery.py","scripts/mini_recovery_eval.py",
                "scripts/mini_v23_results.py"):
        path = source_root/sub
        value = sha(path)
        if sources.setdefault(path.name, value) != value:
            raise ValueError(f"Training-time inference source changed: {sub}")
    all_anchors = load(run/"mini_network_cache/index.json")
    by_split = {s:[r for r in all_anchors if r["split"] == s] for s in ("train","val","test")}
    for split, anchors in by_split.items():
        if (len(anchors) != protocol[split+"_anchors"] or
            {r["scene"] for r in anchors} != set(cfg["split"][split]) or
            len({(r["scene"],r["i"]) for r in anchors}) != len(anchors)):
            raise ValueError(f"Inconsistent {split} index")
    if sum(len(v) for v in cfg["split"].values()) != len(set(sum(cfg["split"].values(), []))) or len(all_anchors) != sum(map(len,by_split.values())):
        raise ValueError("Overlapping scene split or unknown partition")
    anchors = by_split["test"]
    forecast, regions, timings, bev_hashes = verify_forecast(run,cfg["seeds"],anchors)
    hashes.update(bev_hashes)
    recovery, raw_geometry, risk, per_frame = verify_recovery(run,cfg,anchors)
    cases = verify_cases(run,cfg,per_frame)
    costs = verify_fit(run,cfg,protocol,hashes)
    costs["timings"] = timings
    costs["recovery_wall_seconds_including_scoring_and_io"] = sum(float(r["wall_seconds"]) for r in csv_rows(run/"recovery/times.csv"))
    evidence = dict(schema_version=1, config_sha256=signature,source_sha256=sources,artifacts_sha256=hashes,
                    split=cfg["split"],seeds=cfg["seeds"],forecast=forecast,recovery=recovery,
                    costs=costs,cases=cases,risk_coverage=risk,per_scene_forecast=regions,per_scene_recovery=raw_geometry,
                    scene_inventory=cfg["scene_inventory"],counts=dict(
                        train=len(by_split["train"]),validation=len(by_split["val"]),test=len(anchors),
                        future_anchors=sum(r["complete"] for r in anchors),recovery_keyframes=len(per_frame)),
                    observation={k:part["rules"][observation["free_rule"]]["anchor"] for k,part in observation["partitions"].items()},
                    camera=camera["summary"])
    rendered = {run/"mini_v23_results.md":render_report(evidence),
                run/"verified_metrics.json":json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False)+"\n"}
    for path, value in rendered.items():
        if path.exists() and path.read_text(encoding="utf8") != value:
            raise ValueError(f"Existing audited artifact differs: {path}")
    for path, value in rendered.items():
        if not path.exists():
            with path.open("x",encoding="utf8",newline="\n") as f:
                f.write(value)
    return evidence


def render_report(e):
    def pct(v):
        return "—" if v is None else f"{100*v:.2f}%"
    def unit(v, digits=3):
        return "—" if v is None else f"{v:.{digits}f}"
    n, cost = e["counts"], e["costs"]
    lines = [
        "# nuScenes-mini 多模态世界模型 V2.3-Fix 实测报告",
        "",
        f"10 个驾驶场景按 6/2/2 划分。训练 {n['train']} 个窗口，验证 {n['validation']} 个窗口。"
        f"留出 {', '.join(e['split']['test'])}，未来预测 {n['future_anchors']} 个窗口，"
        f"当前后验 {n['test']} 个锚点，三维补点 {n['recovery_keyframes']} 个有标注关键帧。"
        f"四组网络各训练两个种子 {e['seeds']}，所有网络按同一验证规则选权重。",
        "",
        "## 监督与相机核验", "",
        "|20 帧探针|占据|自由|未知|相机有效投影占 BEV 格|视野内实际有质量的格|",
        "|---|---:|---:|---:|---:|---:|"]
    for fold in ("train","val"):
        g,c = e["observation"][fold], e["camera"][fold]
        lines.append("|"+"|".join([fold,*[pct(g[k+"_fraction"]) for k in ("occupied","free","unknown")],
                                  pct(c["mass_share_of_grid"]),pct(c["share_of_fov_with_mass"])])+"|")
    lines.extend(["","射线仅使用实测回波。BEV 障碍物高度为自车系 [0.30,3.50) m，两层净空之一有穿越且无命中即记为自由。"
                  "完整门控含分距离覆盖、真实常数基线及合成遮挡测试，见 observation_gate.json。"
                  "相机四层反投影的几何支持见 camera_gate.json。","",
                  "## 预测与当前缺损后验", "",
                  "以下每格依次列出已知区占据 IoU、已知区自由 IoU 和全图回波 IoU。先在每个种子内累积混淆计数，再平均种子。"
                  "全图回波以有回波的格为正类，未知无回波的格也进入分母。当前后验只评估被删除的 30° 扇区。","",
                  "|方法|+2 扫|+6 扫|+10 扫|当前后验|","|---|---|---|---|---|"])
    for method in (*FIXED,*GROUPS,*INTERVENTIONS):
        by_h = e["forecast"][method]
        cells = [" / ".join(pct(by_h[h][d]["iou"]) for d in DOMAINS[:3]) for h in ("2","6","10","0")]
        lines.append("|"+"|".join([method,*cells])+"|")
    lines.extend(["","动态输出与占据输出分别评分。各种子及各场景的动态框、静态框、动态头计数与分母见 verified_metrics.json。","",
                  "## 三维补点", "",
                  "真实锚点实测扇区作为隐藏几何参考，参考高度 [−0.5,3.5) m。下表采用 0.30 m 双向最近邻门限。"
                  "P、R、F 由逐种子点数合并计算，CD 在双侧都非空的帧上求算术均值，单位为米。"
                  "固定预算为每帧请求上限，实际选择量取各方法共同容量。unfiltered 保留全部历史候选。","",
                  "|方法|预算|全域 P / R / F|全域 CD|动态框 P / R / F|动态 CD|每帧平均全域占用格数|",
                  "|---|---:|---|---:|---|---:|---:|"])
    for budget in ("512","1024","unfiltered"):
        for method in (GEOMETRY if budget=="unfiltered" else (*GEOMETRY,*SELECTORS)):
            entry = e["recovery"][method][budget]
            a,d = (entry[k]["0.30"] for k in REGIONS)
            scores = lambda values:" / ".join(pct(values[k]) for k in ("precision","recall","fscore"))
            lines.append("|"+"|".join([method,budget,scores(a),unit(a["chamfer_m"]),scores(d),unit(d["chamfer_m"]),
                                      unit(a["distinct_bev_cells"]/n["recovery_keyframes"],1)])+"|")
    def point_delta(method, base, domain):
        rec = e["recovery"]
        a,b = [rec[m]["512"][domain]["0.30"]["fscore"] for m in (method,base)]
        return f"{100*(a-b):+.2f}" if a is not None and b is not None else "无定义"
    lines.extend(["",f"512 点、0.30 m 条件下，正常雷达速度补偿相对静态传播的动态框 F 变化 "
                  f"{point_delta('normal','static','dynamic_boxes')} 个百分点，相对速度置乱变化 "
                  f"{point_delta('normal','shuffle','dynamic_boxes')} 个百分点。"
                  f"全域 F 方面，M7 raw 相对正常速度传播变化 {point_delta('M7_raw_rank','normal','all')} 个百分点，"
                  f"diverse 相对 raw 变化 {point_delta('M7_diverse','M7_raw_rank','all')} 个百分点。","",
                  "各留出场景动态隐藏实测点支持如下。",""])
    for row in e["per_scene_recovery"]:
        if (row["scene"] != "ALL" and row["method"]=="normal" and row["budget"]=="512" and
            row["domain"]=="dynamic_boxes" and row["tolerance"]==.30):
            lines.append(f"- {row['scene']} 共 {row['n_ref']} 个动态参考点，双侧非空 {row['cd_defined']}/{row['frames']} 帧。")
    lines.extend(["", "同一历史点经自车静态对齐、实测 Doppler 补偿、置零或置乱后，可能落入不同空间格。"
                  "M7 raw/diverse 与正常传播共用候选，radar_zero 使用零速候选；camera_off 只关闭冻结 M7 相机支路。"
                  "两个种子的 0.25/0.30 m 逐场景结果、分子分母、自由空间冲突率及不同不确定性阈值的风险–覆盖见 verified_metrics.json。","",
                  "代表帧以第一个预设种子和 512 点预算选取，比较 M7_diverse 相对 normal 的 F。",""])
    for row in e["cases"]:
        lines.append(f"- {row['scene']}/{row['anchor']}，{row['selection_rule']}，"
                     f"变化 {row['delta_f_pp']:+.2f} 个百分点，选择 {row['selected']} 点，参考 {row['reference_points']} 点。")
    lines.extend(["","## 成本与审核入口","",
                  f"GPU 为 {cost['device']}。正式缓存构建耗时 {cost['cache_build_seconds']:.1f} 秒，"
                  f"8 次训练含每轮验证累计 {cost['training_validation_seconds']:.1f} 秒。"
                  f"训练峰值分配/保留显存 {cost['peak_allocated_gib']:.2f}/{cost['peak_reserved_gib']:.2f} GiB。"
                  "逐模型推理计时区分缓存至输出与模型加回传，原始传感器预处理单列。",
                  "", "|模型|种子|验证选中轮次|最佳验证均值 IoU|未来预测模型+回传 P95（ms/帧）|",
                  "|---|---:|---:|---:|---:|"])
    for fit in cost["fit"]:
        latency=cost["timings"][f"{fit['group']}_{fit['seed']}"]["future_model_and_d2h"]["p95_ms"]
        lines.append(f"|{fit['group']}|{fit['seed']}|{fit['best_epoch']}|{pct(fit['validation_mean_known_iou'])}|{latency:.2f}|")
    logs = defaultdict(list)
    fold_for = {s:fold for fold,scenes in e["split"].items() for s in scenes}
    for info in e["scene_inventory"]:
        logs[info["log"]].append((info["scene"],fold_for[info["scene"]]))
    overlap = ["、".join(f"{scene}（{fold}）" for scene,fold in entries)
               for entries in logs.values() if len({fold for _,fold in entries}) > 1]
    lines.extend(["","- [逐帧配对预测的聚合表](metrics/paired_bev.csv) 及同目录各方法逐帧混淆计数 CSV。",
                  "- [三维逐帧评分](recovery/frames.csv)、[历史点索引](recovery/lineage.csv)、"
                  "[风险–覆盖](figures/mm_wm_risk_coverage.png)、[代表帧](figures/mm_wm_3d_recovery_cases.png)。",
                  "- [配置](config.json)、[协议](network_protocol.json)、[逐种子数值及 SHA-256](verified_metrics.json)。",
                  "", "复核命令从仓库根目录执行，RUN 为本报告所在目录。", "",
                  '`python -B scripts/mini_v23_results.py --run "RUN"`', "",
                  "mini 仅含 10 个场景。场景内相邻扫描高度相关，动态几何分母需结合场景逐项解释。"
                  "本轮使用传统汽车毫米波雷达。该报告记录开发方逐帧复算，独立审核与用户验收另行记录。",""])
    if overlap:
        lines.extend(["划分按不同场景冻结。以下跨划分场景共享采集日志，路线泛化仍待验证。","",
                      *["- "+names for names in overlap],""])
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    run_path = parser.parse_args().run
    verify_results(run_path)
    print(run_path/"mini_v23_results.md")
