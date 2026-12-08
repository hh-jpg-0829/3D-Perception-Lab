"""Re-score a deployed Transformer with the frozen BEV or 3D hidden-surface evaluator."""
import argparse
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v24_wm_engine
from v24_wm_engine import file_hash, load_backend, plan_receipt


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    with path.open("x", encoding="utf8") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)


def checked_reference(evaluation, freeze, section, group, seed):
    marker = read(evaluation / "complete.json")
    key = f"{group}_{seed}_clean" if section == "bev" else "geometry"
    relative = marker["forecast"][key] if section == "bev" else marker["geometry"]
    dest = (evaluation / relative).resolve()
    receipt = read(evaluation / key / "complete.json")
    if (dest.parent != (evaluation / key).resolve() or receipt["attempt"] != dest.name
            or marker["freeze_sha256"] != freeze or receipt["proof"] != freeze):
        raise ValueError("Reference completion is not bound to this freeze and attempt")
    required = ["frames.csv", "summary.json"] + (["protocol.json"] if section == "geometry" else [])
    for filename in required:
        if file_hash(dest / filename) != receipt["sha256"][filename]:
            raise ValueError(f"Reference file changed: {filename}")
    return dest


def deployment_graph(directory, args, task):
    import importlib
    import torch
    from v24_transformer_export import HEADS, input_names, source_hashes

    p = read(directory / "deployment.json")
    graph = directory / "model.onnx"
    expected = dict(schema_version=1, group=args.group, task=task, seed=args.seed, intervention="clean",
                    freeze_sha256=file_hash(args.freeze), checkpoint_sha256=file_hash(args.weights),
                    weights="frozen_checkpoint", onnx_sha256=file_hash(graph), threshold=.5,
                    input_names=list(input_names(args.group)), output_names=list(HEADS),
                    sources=source_hashes(), backend=args.backend,
                    adapter_sha256=file_hash(HERE / "v24_transformer_export.py"),
                    runtime_adapter_sha256=file_hash(Path(v24_wm_engine.__file__)),
                    torch_version=str(torch.__version__),
                    backend_version=importlib.import_module("tensorrt" if args.backend == "tensorrt" else "onnxruntime").__version__,
                    device_name=torch.cuda.get_device_name() if args.device == "cuda" else "CPU")
    if any(p.get(k) != v for k, v in expected.items()) or type(p.get("numeric_gate_passed")) is not bool:
        raise ValueError(f"{task} graph, signature or checkpoint differs from export")
    if not p["numeric_gate_passed"] and not args.diagnostic:
        raise ValueError(f"{task} failed numeric checks; request an explicitly diagnostic comparison")
    if not (0 <= p["atol"] <= 1e-4 and 0 <= p["rtol"] <= 1e-4 and 0 <= p["max_occ_flip_fraction"] <= .001):
        raise ValueError("Export tolerance exceeds the deployment protocol")
    if args.backend == "tensorrt":
        plan = directory / "model.plan"
        info = read(plan_receipt(plan))
        if (info["onnx_sha256"] != p["onnx_sha256"] or info["precision"] != p["precision"]
                or info["engine_sha256"] != p["engine_sha256"]):
            raise ValueError("Engine build and tested ONNX identity disagree")
        graph = plan
    prediction = load_backend(graph, backend=args.backend, input_names=p["input_names"],
                              output_names=p["output_names"], device=args.device)
    return p, prediction


def paired_counts(reference_csv, deployment_csv, section, group, seed, expected_frames=None):
    """Join by actual observed roster; require identical reference geometry and evaluation support."""
    is_bev = section == "bev"
    name = group if is_bev else f"{group}_seed_{seed}"
    counts = ("tp", "fp", "fn") if is_bev else ("n_out", "n_ref", "hit_out", "hit_ref")
    identity = ("evaluated_cells", "elapsed_seconds") if is_bev else (
        "candidates", "candidate_sha256", "reference_sha256", "n_ref")
    strata = ("task","sweep_offset","domain") if is_bev else ("budget","domain")

    def rows(path):
        result = {}
        with path.open(newline="", encoding="utf8") as inp:
            for row in csv.DictReader(inp):
                if row["method"] != name:
                    continue
                if is_bev and int(row["seed"]) != seed:
                    raise ValueError("Model seed differs")
                key = (row["scene"], row["anchor"], *(row[k] for k in strata))
                if key in result:
                    raise ValueError("Duplicate per-frame score")
                result[key] = (tuple(row[k] for k in identity), tuple(int(row[k]) for k in counts))
        return result

    left, right = rows(reference_csv), rows(deployment_csv)
    if not left or left.keys() != right.keys():
        raise ValueError("Paired scoring rosters differ or are empty")
    anchors = {k[:2] for k in left}
    if expected_frames and (len(anchors) != expected_frames or len({s for s, _ in anchors}) != 150):
        raise ValueError("Unexpected official validation window or scene count")
    totals = {}
    for key, (support, original) in left.items():
        support_new, deployed = right[key]
        if support != support_new or (is_bev and original[0]+original[2] != deployed[0]+deployed[2]):
            raise ValueError(f"Reference geometry or labelled support differs for {key}")
        pair = totals.setdefault(key[2:], [[0] * len(counts), [0] * len(counts)])
        for total, row in zip(pair, (original, deployed), strict=True):
            for i, value in enumerate(row):
                total[i] += value

    def metric(values):
        if is_bev:
            return values[0] / sum(values) if sum(values) else None
        n, r, h, k = values
        if n == r == 0:
            return None
        return 2*h*k / (h*r+k*n) if h and k else 0.

    results = []
    for key, (base, new) in sorted(totals.items()):
        a, b = metric(base), metric(new)
        results.append(dict(zip(strata, key), metric="micro_iou" if is_bev else "surface_fscore_0.30m",
                            reference_counts=dict(zip(counts,base)), deployed_counts=dict(zip(counts,new)),
                            reference=a, deployed=b, delta_pp=None if a is None or b is None else 100*(b-a)))
    return dict(frames=len(anchors), rows=len(left), metrics=results)


def run(args):
    # Both unmodified scoring modules import v23_full_bev_eval by its top-level name.
    import v23_full_bev_eval as bev
    import v23_full_recovery_eval as geometry
    from v24_full_inputs import TransformerDataset
    from v24_transformer_export import validate_inputs, input_names

    args.freeze = args.evaluation / "frozen_candidates.json"
    args.device = "cpu" if args.backend == "ort-cpu" else "cuda"
    reference = checked_reference(args.evaluation, file_hash(args.freeze), args.section, args.group, args.seed)
    tasks = ("posterior",) if args.section == "geometry" else ("future", "posterior")
    manifests, predictors = {}, {}
    for task in tasks:
        directory = getattr(args, task)
        if directory is None:
            raise ValueError(f"Missing {task} export directory")
        manifests[task], predictors[task] = deployment_graph(directory, args, task)
    if len({m["precision"] for m in manifests.values()}) != 1:
        raise ValueError("Mixed future/posterior precision")

    def deployed(batch, *, task, intervention="clean"):
        if intervention != "clean":
            raise ValueError("Only the registered clean model is exported")
        sensors = {k: batch[k] for k in input_names(args.group)}
        return predictors[task](validate_inputs(args.group, sensors))

    def model_views(method, weights, device, dataset, *, intervention="clean", **options):
        if (method != args.group or Path(weights) != args.weights or intervention != "clean"
                or any(m["model_options"] != options for m in manifests.values())):
            raise ValueError("Frozen checkpoint options or intervention differ")
        return deployed, TransformerDataset.from_base(dataset, method)

    out = args.output / "scored"
    common = dict(split="val", root=args.root, manifest=args.manifest, kernel=args.kernel, freeze=args.freeze,
                  gate=args.gate, device=args.device, output=out)
    write(args.output / "protocol.json", dict(section=args.section, reference=str(reference), group=args.group,
          backend=args.backend, threshold=.5, model_seed=args.seed, diagnostic=args.diagnostic,
          source_sha256=file_hash(Path(__file__)), reference_frames_sha256=file_hash(reference / "frames.csv"),
          exports={k:file_hash(getattr(args,k) / "deployment.json") for k in tasks}))
    # Scoped injection in a dedicated process preserves the frozen evaluator bytes, input
    # construction, output probabilities, ranking and scoring. It never patches the live queue.
    with patch.object(bev, "load_model_views", model_views):
        if args.section == "bev":
            bev.run(SimpleNamespace(**common, method=args.group, weights=args.weights, seed=args.seed,
                                    cache=args.output / "cache", intervention="clean", limit=None))
        else:
            geom = read(reference / "protocol.json")
            if geom["budgets"] != [512,1024] or geom["margin_m"] != .30:
                raise ValueError("Reference recovery protocol differs")
            geometry.run(SimpleNamespace(**common, cnn=[(args.group,args.seed,args.weights)], scene=None,
                         seed=geom["seed"], max_frames=None, cache_root=args.output / "cache",
                         paired_physical=True, export_detector_inputs=False))
    comparison = paired_counts(reference / "frames.csv", out / "frames.csv", args.section,
                               args.group, args.seed, 5698 if args.section == "bev" else 6019)
    comparison.update(scored_frames_sha256=file_hash(out / "frames.csv"),
                      passed_numeric_gate=all(m["numeric_gate_passed"] for m in manifests.values()))
    write(args.output / "paired_metrics.json", comparison)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "manifest", "gate", "kernel", "weights", "evaluation", "posterior", "output"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--future", type=Path)
    p.add_argument("--backend", choices=("ort-cpu","ort-cuda","tensorrt"), required=True)
    p.add_argument("--section", choices=("bev","geometry"), required=True)
    p.add_argument("--group", choices=("T1","T2","T3"), required=True)
    p.add_argument("--seed", type=int, default=20261204)
    p.add_argument("--diagnostic", action="store_true", help="Allow recording labelled deltas after an explicit numeric failure")
    arguments = p.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=False)
    try:
        run(arguments)
    except Exception as error:
        write(arguments.output / "failure.json", dict(exception=type(error).__name__, message=str(error)))
        raise
