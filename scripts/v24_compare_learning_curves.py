"""Audit completed M1/T1 training receipts and plot Train/Dev curves on CPU."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys


OFFSETS = (0, 2, 6, 10)
MEMBERS = ("inputs.jsonl", "targets.jsonl", "sensors.jsonl", "split.json", "audit.json")
SHARED = ("train_v23_full.py", "full_training_data.py", "mini_model.py")


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_history(group, config, records, sizes):
    require([r["epoch"] for r in records] == list(range(1, config["epochs"] + 1)), "Incomplete epoch history")
    rows = []
    support = None
    for record in records:
        dev = record["development"]
        require(tuple(dev["offsets"]) == OFFSETS and dev["windows"] == sizes["dev"], "Development split or offsets changed")
        tp, fp, fn = dev["counts"]["occ"]
        require(all(len(x) == 4 and all(type(n) is int and n >= 0 for n in x) for x in (tp,fp,fn)),
                "Invalid occupied counts")
        positive = tuple(t + n for t, n in zip(tp, fn))
        free_tp, _, free_fn = dev["counts"]["free"]
        negative = tuple(t + n for t, n in zip(free_tp, free_fn))
        require(len(negative) == 4 and min(*positive, *negative) > 0, "Empty occupied/free support")
        if support is None:
            support = (positive, negative)
        require(support == (positive,negative), "Dev reference support differs between epochs")
        ious = [t/(t+p+n) for t,p,n in zip(tp,fp,fn)]
        require(len(dev["known_occ_iou"]) == 4 and all(math.isclose(a,b,rel_tol=0,abs_tol=1e-12)
                for a,b in zip(ious,dev["known_occ_iou"])), "Dev IoU/count mismatch")
        require(math.isclose(dev["selection_score"],sum(ious)/4,rel_tol=0,abs_tol=1e-12),
                "Frozen four-offset selection score mismatch")
        require(all(math.isfinite(n) and n >= 0 for n in (record["train_loss"],dev["loss"])), "Invalid loss")
        epoch = record["epoch"]
        require(record["global_step"] == epoch * math.ceil(sizes["train"] / config["batch_size"]),
                "Optimizer steps disagree with full training windows")
        rows.append(dict(model=group, epoch=epoch, global_step=record["global_step"], train_loss=record["train_loss"],
                         dev_loss=dev["loss"], learning_rate=record["learning_rate"], dev_windows=dev["windows"],
                         selection_score=dev["selection_score"], **{f"dev_occ_iou_{h}":v for h,v in zip(OFFSETS,ious)}))
    return rows, support


def frozen_architecture(release, group, config, sources):
    """Resolve the released model package and validate the exact code supplying its parameters."""
    import importlib
    import torch
    src = (release/"src").resolve(strict=True)
    sys.path.insert(0, str(src))
    try:
        names = ["mini_model"] if group == "M1" else ["mini_model","v24_attention","v24_model"]
        for name in names:
            key = f"src/perception_lab/world_model/{name}.py"
            expected = (release/key).resolve(strict=True)
            require(digest(expected) == sources[name+".py" if group=="M1" else key], f"Model source changed: {name}")
            module = importlib.import_module("perception_lab.world_model."+name)
            require(Path(module.__file__).resolve() == expected, f"Model import outside frozen release: {name}")
        with torch.device("meta"):
            if group == "M1":
                return module.MiniWorldModel("M1")
            return module.FullTransformer("T1",spatial=config["spatial"],temporal=config["temporal"])
    finally:
        sys.path.remove(str(src))


def parameter_counts(model, state):
    expected = model.state_dict()
    require(expected.keys() == state.keys() and all(v.shape == state[n].shape and v.dtype == state[n].dtype
            for n,v in expected.items()), "Best checkpoint differs from the frozen model state_dict signature")
    return dict(trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                total_parameters=sum(p.numel() for p in model.parameters()),
                buffer_elements=sum(b.numel() for b in model.buffers()))


def verify_run(directory, group, manifest_sha, sizes, release):
    import torch
    protocol = load(directory/"protocol.json")
    done = load(directory/"queue_complete.json")
    artifacts = {n: digest(directory/n) for n in ("best.pt", "latest.pt", "epochs.json")}
    require(artifacts == done["outputs"], f"{group} completion hashes disagree")
    config = protocol["config"]
    require(config["mode"] == "train" and config["group"] == group and protocol["manifest"] == manifest_sha,
            f"{group} training identity differs")
    source = protocol["sources"]
    shared_hashes = {}
    for name in SHARED:
        prefix = "scripts/" if name == "train_v23_full.py" else "src/perception_lab/world_model/"
        shared_hashes[name] = digest(release/(prefix+name))
        require(source.get(name if group=="M1" else prefix+name) == shared_hashes[name],
                f"{group} shared source mismatch for {name}")
    if group == "T1":
        require(done["protocol_sha256"] == digest(directory/"protocol.json"), "T1 protocol checksum mismatch")
        require(config["spatial"] and config["temporal"], "Canonical T1 requires both attention axes")
    records = load(directory/"epochs.json")
    rows, support = read_history(group, config, records, sizes)
    best = max(rows, key=lambda row: row["selection_score"])
    latest = torch.load(directory/"latest.pt",map_location="cpu",weights_only=True,mmap=True)
    require(latest["identity"] == protocol and latest["completed"] and latest["run_id"] == directory.name
            and latest["cursor"] == 0 and latest["epoch"] == len(records) and latest["global_step"] == rows[-1]["global_step"]
            and latest["history"] == records and latest["best_score"] == best["selection_score"],
            f"{group} latest checkpoint disagrees with completed history")
    state = torch.load(directory/"best.pt",map_location="cpu",weights_only=True,mmap=True)
    final = latest["model"]
    require(bool(state) and state.keys() == final.keys() and all(torch.is_tensor(v) and
            (v.shape,v.dtype)==(final[k].shape,final[k].dtype) for k,v in state.items()), "Best state_dict signature mismatch")
    if best["epoch"] == len(records):
        require(all(torch.equal(v,final[k]) for k,v in state.items()), "Final winning epoch differs from best weights")
    proof = dict(best_epoch=best["epoch"], best_dev_selection_score=best["selection_score"],
                 best_epoch_dev_loss=best["dev_loss"], artifacts_sha256=artifacts, shared_sources_sha256=shared_hashes,
                 protocol_sha256=digest(directory/"protocol.json"), completion_sha256=digest(directory/"queue_complete.json"),
                 **parameter_counts(frozen_architecture(release,group,config,source),state))
    return protocol, rows, support, proof


def draw(rows, out):
    """Portable static SVG for headless deployments without plotting packages."""
    colors = {"M1":"#0072b2","T1":"#b34e00"}
    n = max(r["epoch"] for r in rows)
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 345" role="img">',
             '<title>M1 and T1 train and development losses over epochs</title>',
             '<rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" fill="#222">']
    maximum = max(0.01, max(r[k] for r in rows for k in ("train_loss","dev_loss"))) * 1.05
    for left, key, title in ((64,"train_loss","Training loss"),(514,"dev_loss","Development loss")):
        parts.append(f'<text x="{left}" y="34" font-size="20">{title}</text>')
        for i in range(5):
            y = 272 - 212*i/4
            parts.extend([f'<line x1="{left}" x2="{left+344}" y1="{y}" y2="{y}" stroke="#ddd"/>',
                          f'<text x="{left-8}" y="{y+4}" text-anchor="end" font-size="12">{maximum*i/4:.2f}</text>'])
        for model, color in colors.items():
            xy = [(left+344*(r["epoch"]-1)/max(1,n-1), 272-212*r[key]/maximum) for r in rows if r["model"]==model]
            points = " ".join(f"{x:.2f},{y:.2f}" for x,y in xy)
            dashes = ' stroke-dasharray="8 3"' if model=="T1" else ""
            parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.6"{dashes}/>')
            parts.extend(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3" fill="{color}"/>' for x,y in xy)
        for tick in range(1,n+1):
            x = left+344*(tick-1)/max(1,n-1)
            parts.append(f'<text x="{x}" y="290" text-anchor="middle" font-size="12">{tick}</text>')
    parts.append('<text x="450" y="309" text-anchor="middle">Epoch</text>')
    for i, (model,color) in enumerate(colors.items()):
        parts.append(f'<text x="{322+125*i}" y="333" fill="{color}">{model} ({"CNN" if model=="M1" else "Transformer"})</text>')
    out.write_text("\n".join([*parts,"</g></svg>"]), encoding="utf8")


def compare(m1, t1, manifest, release, output):
    import torch
    torch.set_num_threads(1)
    hashes = {n:digest(manifest/n) for n in MEMBERS}
    audit = load(manifest/"audit.json")
    require(audit["dataset"]=="v1.0-trainval" and audit["payload_size_verified"], "Full verified manifest required")
    sizes = {k:audit["windows_by_split"][k]["windows"] for k in ("train","dev","val")}
    records, proofs, protocols, supports = [], {}, {}, {}
    for group,directory in (("M1",m1),("T1",t1)):
        protocols[group], rows, supports[group], proofs[group] = verify_run(directory,group,hashes,sizes,release)
        records.extend(rows)
    first, second = protocols["M1"], protocols["T1"]
    require(second["cnn_proof"]["M1"] == dict(protocol=proofs["M1"]["protocol_sha256"],
            completed=proofs["M1"]["completion_sha256"]), "T1 does not attest this M1 run")
    for k in ("gate","kernel","torch_version","effective_batch","gradient_accumulation"):
        require(first[k]==second[k], f"Mismatch in {k}")
    for k in ("seed","learning_rate","epochs","batch_size","workers","device"):
        require(first["config"][k]==second["config"][k],f"Configuration differs: {k}")
    require(supports["M1"]==supports["T1"],"Models have different dev ground-truth support")
    summary=dict(proof=proofs, windows=sizes, files_sha256=hashes, seed=first["config"]["seed"],
                 best_sha256={g:proof["artifacts_sha256"]["best.pt"] for g,proof in proofs.items()},
                 supervision_support_dev=dict(occupied=supports["M1"][0],free=supports["M1"][1],offsets=OFFSETS),
                 selection="First epoch attaining maximum development mean known-occupied IoU across offsets [0,2,6,10].",
                 official_val_score_sources_sha256={n:digest(release/"scripts"/n) for n in ("v23_full_bev_eval.py","mini_train.py")},
                 official_val_evaluated=False)
    output.mkdir(parents=True,exist_ok=False)
    with (output/"curves.csv").open("x",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    draw(records,output/"curves.svg")
    (output/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf8")
    report=["# M1 与 T1 训练与开发集对照", "",
            f"训练 {sizes['train']:,} 窗口，开发集 {sizes['dev']:,} 窗口，种子 {summary['seed']}。正式 Val 的 {sizes['val']:,} 窗口另行评分。",
            "", "| 模型 | 最佳 epoch | 可训练参数 / 全部参数 | 开发集选模均值 | 开发集 loss | +2 IoU | +6 IoU | +10 IoU |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in records:
        if row["epoch"]==proofs[row["model"]]["best_epoch"]:
            proof = proofs[row["model"]]
            report.append(f"| {row['model']} | {row['epoch']} | {proof['trainable_parameters']:,} / {proof['total_parameters']:,} | "
                          f"{row['selection_score']:.5f} | {row['dev_loss']:.5f} | "
                          f"{row['dev_occ_iou_2']:.5f} | {row['dev_occ_iou_6']:.5f} | {row['dev_occ_iou_10']:.5f} |")
    report.extend(["","选模使用 0、+2、+6、+10 扫已知区占据 IoU 的算术均值，分数相同时保留首次最大值。"
                   "0 扫仅评价当前缺损扇区，三个未来时距评价全网格中的已知区域。"
                   "best.pt 只保存模型张量。最佳轮次由冻结规则、epochs.json 和 latest.pt 训练历史交叉核对，"
                   "best.pt 的字节与完成回执交叉核对。","","![逐轮训练与开发损失](curves.svg)",
                   "","[逐轮 loss、选模分数及各时距 IoU](curves.csv) · [权重与评分源码指纹](summary.json)",""])
    (output/"report.md").write_text("\n".join(report),encoding="utf8")
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("m1","t1","manifest","release","output"):
        p.add_argument("--"+key,type=Path,required=True)
    args=p.parse_args()
    result=compare(**vars(args))
    print(json.dumps({k:v["best_epoch"] for k,v in result["proof"].items()}))
