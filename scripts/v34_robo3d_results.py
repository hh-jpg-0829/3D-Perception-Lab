"""Score shared observed rows and compare against clean predictions on those exact rows."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from perception_lab.evaluation.ground_metrics import GROUND_IDS, IGNORE_IDS
from v34_robo3d import PROTOCOL, cases, digest, load_table, table, unpack


def align_rows(clean, observed):
    """Map strictly increasing surviving raw IDs to positions in the clean ROI."""
    if np.any(np.diff(clean) <= 0) or np.any(np.diff(observed) <= 0):
        raise ValueError("Source rows must increase strictly")
    positions = np.searchsorted(clean, observed)
    if np.any(positions >= len(clean)) or not np.array_equal(clean[positions], observed):
        raise ValueError("Observation contains rows outside the clean ROI")
    return positions


def truth_channels(ids):
    valid = ~np.isin(ids, IGNORE_IDS)
    return {k: np.isin(ids, classes) for k, classes in GROUND_IDS.items()}, valid, ids == 72


def confusion(pred, channels):
    truth, valid, terrain = channels
    positive = pred & valid
    total_positive = int(np.count_nonzero(positive))
    total_valid = int(valid.sum())
    counters = dict(terrain_n=int(terrain.sum()), terrain_hit=int(np.count_nonzero(terrain & pred)))
    for name, ground in truth.items():
        tp = int(np.count_nonzero(pred & ground))
        fp = total_positive - tp
        fn = int(ground.sum()) - tp
        counters.update({f"{name}_{key}": value for key, value in
                         dict(tp=tp, fp=fp, fn=fn, tn=total_valid-tp-fp-fn).items()})
    return counters


def ratio(n, d):
    return n / d if d else float("nan")


def metrics(counts):
    scores = dict(terrain_recall=ratio(counts["terrain_hit"], counts["terrain_n"]))
    for name in GROUND_IDS:
        tp, fp, fn, tn = (counts[f"{name}_{m}"] for m in ("tp", "fp", "fn", "tn"))
        scores.update({f"{name}_{key}": value for key, value in dict(
            iou=ratio(tp, tp+fp+fn), precision=ratio(tp, tp+fp),
            recall=ratio(tp, tp+fn), fpr=ratio(fp, fp+tn)).items()})
    return scores


def shared_drop(values, threshold):
    """Use the weakest decrease across all registered methods and both corruption seeds."""
    minimum = float(min(values)) if len(values) and np.all(np.isfinite(values)) else float("nan")
    return minimum, bool(minimum >= threshold)


def load_archives(stack, root, case):
    return {group: stack.enter_context(ZipFile(root/group/case/"masks.zip"))
            for group in ("geometry", "original", "candidate")}


def model_list(plan):
    return [("geometry", 0, "patchworkpp")] + [
        (family, seed, str(seed)) for family in ("original", "candidate")
        for seed in plan["training_seeds"]]


def frame_rows(root, data, plan):
    rows = []
    history = []
    for seq, frames, mode, seed, case in cases(plan):
        clean_case = seq + "_clean_0"
        manifest = load_table(root/"geometry"/case/"manifest.csv")
        with ExitStack() as stack:
            clean = load_archives(stack, root, clean_case)
            observed = clean if mode == "clean" else load_archives(stack, root, case)
            old = {}
            if mode == "clean":
                for family in ("original", "candidate"):
                    for ck in json.loads((root/family/"models.json").read_bytes())["weights"]:
                        split = "validation" if seq == "04" else "diagnosis"
                        old[(family, ck["seed"])] = stack.enter_context(
                            np.load(Path(ck["path"]).parent/f"{split}_masks.npz", allow_pickle=False))
            for idx, item in zip(frames, manifest, strict=True):
                stem = f"{idx:06}"
                blob = (data/"sequences"/seq/"labels"/(stem+".label")).read_bytes()
                if digest(blob) != item["labels_sha256"] or int(item["frame"]) != idx:
                    raise ValueError(f"Label or row manifest mismatch in {case}/{idx}")
                labels = np.frombuffer(blob, dtype="<u4") & 65535
                n = int(item["raw"])
                original_rows = np.flatnonzero(unpack(clean["geometry"].read(stem+"/roi"), n))
                survivor_rows = np.flatnonzero(unpack(observed["geometry"].read(stem+"/roi"), n))
                if (len(labels) != n or len(survivor_rows) != int(item["roi"]) or
                        digest(survivor_rows.astype("<i4").tobytes()) != item["roi_sha256"]):
                    raise ValueError(f"Corrupt observation support in {case}/{idx}")
                positions = align_rows(original_rows, survivor_rows)
                channels = truth_channels(labels[survivor_rows])
                for family, training, mask_key in model_list(plan):
                    member = stem + "/" + mask_key
                    byte_mask = observed[family].read(member)
                    prediction = unpack(byte_mask, len(survivor_rows))
                    if mode == "clean":
                        paired = prediction
                        if family != "geometry":
                            old_mask = old[(family, training)][f"{seq}_{stem}"]
                            different = np.count_nonzero(prediction != unpack(old_mask.tobytes(), len(prediction)))
                            history.append(dict(sequence=seq,frame=idx,method=family,training_seed=training,
                                                rows=len(prediction),changed=int(different)))
                    else:
                        paired = unpack(clean[family].read(member), len(original_rows))[positions]
                    row = dict(sequence=seq, frame=idx, condition=mode, perturb_seed=seed,
                               method=family if family != "geometry" else "patchworkpp", training_seed=training)
                    for prefix, pred in (("observed", prediction), ("paired_clean", paired)):
                        counts = confusion(pred, channels)
                        row.update({prefix+"_"+k: v for k, v in (counts | metrics(counts)).items()})
                    rows.append(row)
        print("scored", case, flush=True)
    return rows, history


def groups(rows, keys):
    output = defaultdict(list)
    for row in rows:
        output[tuple(row[k] for k in keys)].append(row)
    return output


def average(rows, key):
    sample = [r[key] for r in rows if np.isfinite(r[key])]
    return float(np.mean(sample)) if sample else float("nan")


def summaries(rows):
    keys = ("sequence", "condition", "method", "training_seed", "perturb_seed")
    runs = []
    for identity, frames in groups(rows, keys).items():
        run = dict(zip(keys, identity), frames=len(frames))
        for prefix in ("observed_", "paired_clean_"):
            counts = {k: sum(f[prefix+k] for f in frames) for k in
                      ("terrain_n", "terrain_hit", *(f"{d}_{k}" for d in GROUND_IDS for k in ("tp","fp","fn","tn")))}
            run.update({prefix+k:v for k,v in (counts | metrics(counts)).items()})
            for definition in GROUND_IDS:
                run[prefix+definition+"_macro"] = average(frames, prefix+definition+"_iou")
        runs.append(run)
    pooled = []
    for identity, all_runs in groups(runs, keys[:3]).items():
        row = dict(zip(keys, identity), runs=len(all_runs))
        for k in ("expanded_iou", "expanded_macro", "strict_iou", "strict_macro", "terrain_recall", "expanded_fpr"):
            for prefix in ("observed_", "paired_clean_"):
                row[prefix+k] = average(all_runs, prefix+k)
            row["drop_"+k] = row["paired_clean_"+k] - row["observed_"+k]
        pooled.append(row)
    return runs, pooled


def common(rows, plan):
    rules = plan["common_failure"]
    keys = ("sequence", "condition", "frame")
    failures = []
    for identity, models in groups([r for r in rows if r["condition"] != "clean"], keys).items():
        expected = {(m if m != "geometry" else "patchworkpp", t, s)
                    for m, t, _ in model_list(plan) for s in plan["seeds"]}
        actual = {(r["method"], r["training_seed"], r["perturb_seed"]) for r in models}
        if expected != actual or len(models) != len(expected):
            raise ValueError(f"Incomplete paired models for {identity}")
        row = dict(zip(keys, identity))
        row["min_terrain_support"] = min(m["observed_terrain_n"] for m in models)
        for key, target in (("expanded_iou", rules["expanded_iou_drop"]),
                            ("terrain_recall", rules["terrain_recall_drop"])):
            drops = [m["paired_clean_"+key] - m["observed_"+key] for m in models]
            minimum, hits = shared_drop(drops, target)
            valid = np.isfinite(minimum) and (key != "terrain_recall" or row["min_terrain_support"] >= rules["min_terrain"])
            row[key+"_eligible"] = int(valid)
            row[key+"_min_drop"] = minimum
            row[key+"_hit"] = int(valid and hits)
        failures.append(row)
    counts = []
    for identity, frames in groups(failures, keys[:2]).items():
        row = dict(zip(keys, identity), frames=len(frames))
        for key in ("expanded_iou", "terrain_recall"):
            valid = [r for r in frames if r[key+"_eligible"]]
            row[key+"_eligible"] = len(valid)
            row[key+"_hits"] = sum(r[key+"_hit"] for r in valid)
            row[key+"_fraction"] = ratio(row[key+"_hits"], len(valid))
            if valid:
                for tag, choose in (("largest", max), ("counterexample", min)):
                    case = choose(valid, key=lambda r: r[key+"_min_drop"])
                    row[f"{key}_{tag}_frame"] = case["frame"]
                    row[f"{key}_{tag}_drop"] = case[key+"_min_drop"]
        counts.append(row)
    return failures, counts


def visualize(path, failures):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharey=True, layout="constrained")
    for ax, ((seq, mode), rows) in zip(axes.flat, groups(failures, ("sequence", "condition")).items(), strict=True):
        ax.plot([r["frame"] for r in rows], [100*r["expanded_iou_min_drop"] for r in rows], lw=1, color="#1a5571")
        ax.axhline(2, color="#a13e28", ls="--", label="registered 2 pp threshold")
        ax.axhline(0, color="#999999", lw=.6)
        ax.set(title=f"Sequence {seq} / {mode.replace('_', ' ')}", xlabel="Original frame")
    for ax in axes[:, 0]:
        ax.set_ylabel("Minimum paired IoU drop (pp)")
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Weakest degradation across seven predictors and two perturbation seeds")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(PROTOCOL.read_bytes())
    for family in ("geometry", "original", "candidate"):
        if not (args.root/family/"complete.json").is_file() or (args.root/family/"protocol.json").read_bytes()!=PROTOCOL.read_bytes():
            raise ValueError(f"Incomplete or different protocol for {family}")
    start = perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    rows, history = frame_rows(args.root, args.data, plan)
    runs, averages = summaries(rows)
    failures, counts = common(rows, plan)
    for name, items in (("per_frame",rows), ("per_run",runs), ("condition_means",averages),
                        ("common_by_frame",failures), ("common_by_sequence",counts), ("historical_clean_check",history)):
        table(args.output/(name+".csv"), items)
    visualize(args.output/"common_drop.png", failures)
    print("predictions", len(rows), "history masks", len(history), "history changed rows",
          sum(r["changed"] for r in history), "scoring seconds", perf_counter()-start, flush=True)


if __name__ == "__main__":
    main()
