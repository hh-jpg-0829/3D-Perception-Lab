"""Compare frozen official-val M1 and T1 forecast counts without running inference."""
import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path


HORIZONS = (2, 6, 10)
METHODS = ("M1", "T1")
TIMING_SCOPES = ("both_heads_with_transfer", "raw_or_cached_input_to_both_heads")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def json_rows(path):
    with path.open(encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def roster(manifest, freeze):
    for name in ("split.json", "inputs.jsonl", "targets.jsonl"):
        if sha(manifest / name) != freeze["manifest_sha256"][name]:
            raise ValueError(f"Frozen manifest digest changed: {name}")
    split = load(manifest / "split.json")
    scenes = set(split["val"])
    partitions = [scene for names in split.values() for scene in names]
    if len(set(partitions)) != len(partitions) or not scenes or "ALL" in scenes:
        raise ValueError("Invalid or overlapping scene split")
    inputs = {}
    seen = set()
    for row in json_rows(manifest / "inputs.jsonl"):
        token, scene = row["anchor"], row["scene"]
        if not token or token in seen or (scene in scenes) != (row["split"] == "val"):
            raise ValueError(f"Duplicate anchor or inconsistent val scene: {token}")
        seen.add(token)
        if row["split"] == "val":
            inputs[token] = scene
    expected = {}
    for row in json_rows(manifest / "targets.jsonl"):
        token, scene = row["anchor"], row["scene"]
        if (token in inputs) != (row["split"] == "val"):
            raise ValueError(f"Input/target split mismatch: {token}")
        if row["split"] != "val":
            continue
        targets = row["targets"]
        if (inputs[token] != scene or [t["offset"] for t in targets] != [0, *HORIZONS]
                or targets[0]["delta_us"] != 0):
            raise ValueError(f"Invalid forecast targets for {token}")
        last = 0
        for item in targets[1:]:
            key = (scene, token, item["offset"])
            if key in expected or item["delta_us"] <= last:
                raise ValueError(f"Duplicate or nonmonotonic forecast target: {key}")
            last = item["delta_us"]
            expected[key] = last / 1e6
    if not expected or len(expected) != len(HORIZONS) * len(inputs):
        raise ValueError("Missing validation targets")
    return scenes, expected


@dataclass(frozen=True)
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    cells: int = 0

    @property
    def iou(self):
        union = self.tp + self.fp + self.fn
        return self.tp / union if union else None

    def __add__(self, other):
        return Counts(self.tp + other.tp, self.fp + other.fp,
                      self.fn + other.fn, self.cells + other.cells)


def check_iou(value, counts):
    if counts.iou is None:
        if value not in (None, ""):
            raise ValueError("Empty union must have undefined IoU")
    elif value in (None, "") or not math.isclose(float(value), counts.iou, rel_tol=1e-12):
        raise ValueError("Stored IoU differs from confusion counts")


def frame_counts(path, method, seed, expected):
    domains = {"known_occ": {}, "known_free": {}}
    with path.open(newline="", encoding="utf8") as stream:
        for row in csv.DictReader(stream):
            if row["method"] != method or int(row["seed"]) != seed:
                raise ValueError("Mixed method/seed table")
            if row["task"] != "future" or row["domain"] not in domains:
                continue
            key = (row["scene"], row["anchor"], int(row["sweep_offset"]))
            rows = domains[row["domain"]]
            if (key not in expected or key in rows or row["keyframe"] != "1" or row["complete"] != "1"
                    or float(row["elapsed_seconds"]) != expected[key]):
                raise ValueError(f"Unexpected, duplicate or incomplete evaluation window: {key}")
            c = Counts(*(int(row[k]) for k in ("tp", "fp", "fn", "evaluated_cells")))
            if min(c.tp, c.fp, c.fn) < 0 or c.tp + c.fp + c.fn > c.cells:
                raise ValueError(f"Invalid confusion counts: {key}")
            check_iou(row["iou"], c)
            rows[key] = c
    for rows in domains.values():
        if rows.keys() != expected.keys():
            raise ValueError("Method lacks one or more frozen window/horizon rows")
    for key, occ in domains["known_occ"].items():
        free = domains["known_free"][key]
        if (occ.cells != free.cells or occ.fn != free.fp or occ.fp != free.fn
                or occ.tp + occ.fp + occ.fn + free.tp != occ.cells):
            raise ValueError(f"Known free and occupied counts are not complementary: {key}")
    return domains["known_occ"]


def official_latency(summary):
    timing = {}
    for scope in TIMING_SCOPES:
        values = summary.get("time_ms", {}).get(scope, {})
        for stat in ("mean", "p50", "p95"):
            value = values.get(stat)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid official batch-1 latency: {scope}/{stat}")
        if values["p95"] < values["p50"]:
            raise ValueError(f"Invalid latency percentiles: {scope}")
        timing[scope] = {stat: values[stat] for stat in ("mean", "p50", "p95")}
    inner, outer = (timing[k] for k in TIMING_SCOPES)
    if any(outer[stat] < inner[stat] for stat in inner):
        raise ValueError("Outer input-to-output latency shorter than both heads")
    return timing


def read_method(evaluation, freeze, proof, method, seed, expected):
    folder = evaluation / f"{method}_{seed}_clean"
    marker = load(folder / "complete.json")
    attempt = marker["attempt"]
    if marker["proof"] != proof or Path(attempt).name != attempt or not attempt.startswith("attempt_"):
        raise ValueError("Scoring attempt or shared freeze differs")
    dest = folder / attempt
    for name in ("frames.csv", "summary.json"):
        if sha(dest / name) != marker["sha256"][name]:
            raise ValueError(f"{method} completed file digest changed: {name}")
    summary = load(dest / "summary.json")
    identity = (method, "val", "clean", seed, .5, len(expected) // len(HORIZONS),
                freeze["candidates"][method][str(seed)], marker["sha256"]["frames.csv"])
    if tuple(summary[k] for k in ("method", "split", "intervention", "seed", "threshold", "frames",
                                  "weight_sha256", "raw_frame_csv_sha256")) != identity:
        raise ValueError(f"{method} checkpoint/roster/metric receipt mismatch")
    frames = frame_counts(dest / "frames.csv", method, seed, expected)
    totals = defaultdict(Counts)
    sizes = defaultdict(int)
    for (scene, _, horizon), counts in frames.items():
        for key in ((scene, horizon), ("ALL", horizon)):
            totals[key] += counts
            sizes[key] += 1
    verified = set()
    for row in summary["rows"]:
        if row["task"] != "future" or row["domain"] != "known_occ":
            continue
        key = (row["scene"], row["sweep_offset"])
        if key not in totals or key in verified:
            raise ValueError(f"Unexpected summary row: {key}")
        c = totals[key]
        if (c.tp, c.fp, c.fn, sizes[key]) != tuple(row[n] for n in ("tp","fp","fn","frames")):
            raise ValueError(f"Official summary disagrees with frame counts: {key}")
        check_iou(row["iou"], c)
        verified.add(key)
    if verified != totals.keys():
        raise ValueError("Missing official scene or overall summary")
    return frames, dict(attempt=str(dest.relative_to(evaluation)), files=marker["sha256"],
                        time_ms=official_latency(summary),
                        best_sha256=identity[-2], best_epoch=freeze["checkpoint_proof"][f"{method}/{seed}"]["best_epoch"])


def pair(a, b):
    if (a.cells, a.tp + a.fn) != (b.cells, b.tp + b.fn):
        raise ValueError("Methods have different known cells or positive reference support")
    return dict(known_cells=a.cells, occupied_truth_cells=a.tp+a.fn,
                M1_tp=a.tp, M1_fp=a.fp, M1_fn=a.fn, M1_iou=a.iou,
                T1_tp=b.tp, T1_fp=b.fp, T1_fn=b.fn, T1_iou=b.iou,
                T1_minus_M1_pp=None if a.iou is None or b.iou is None else 100 * (b.iou-a.iou))


def write_csv(path, rows, fields):
    with path.open("x", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def failures(windows):
    """Predeclared tails, with scene and anchor as deterministic tiebreakers."""
    for horizon in HORIZONS:
        subset = [r for r in windows if r["sweep_offset"] == horizon]
        for rule, key in (("lowest_M1", "M1_iou"), ("lowest_T1", "T1_iou"),
                          ("T1_regression", "T1_minus_M1_pp")):
            valid = [r for r in subset if r[key] is not None and (rule != "T1_regression" or r[key] < 0)]
            for rank, row in enumerate(sorted(valid, key=lambda r: (r[key], r["scene"], r["anchor"]))[:3], 1):
                yield dict(rule=rule, rank=rank, **row)


def artifact_link(label, path, output):
    try:
        target = Path(os.path.relpath(path.resolve(), output.resolve())).as_posix()
    except ValueError:  # Separately mounted Windows volumes.
        target = path.resolve().as_posix()
    return f"[{label}](<{target}>)"


def number(value, multiplier=100):
    return "—" if value is None else f"{value * multiplier:.3f}"


def report(output, evaluation, protocol, overall, cases):
    lines = ["# M1 与 T1 同窗验证", "",
             f"nuScenes Full 官方 Val，{protocol['scenes']} 个场景、{protocol['windows']:,} 个完整关键帧窗口，"
             f"种子 {protocol['seed']}。预测概率 ≥ 0.5 判为占据。在冻结射线监督下，对已知区求占据 IoU，Unknown 不参与。",
             "", "|未来扫次|M1 micro-IoU (%)|T1 micro-IoU (%)|T1 − M1 (pp)|",
             "|---:|---:|---:|---:|"]
    for r in overall:
        lines.append(f"|+{r['sweep_offset']}|{number(r['M1_iou'])}|{number(r['T1_iou'])}|{number(r['T1_minus_M1_pp'],1)}|")
    lines.extend(["", "每个扫次先累加 TP、FP、FN，再计算 IoU。分母为零的格群保留空值。"
                  "全部逐场景统计见 [scenes.csv](scenes.csv)，原始窗口和两种预测的计数见 [windows.csv](windows.csv)。",
                  "", "## 官方评分过程中的 Batch=1 延迟", "",
                  "|模型|双任务 P50 (ms)|双任务 P95 (ms)|读入至输出 P50 (ms)|读入至输出 P95 (ms)|",
                  "|---|---:|---:|---:|---:|"])
    for method, record in protocol["sources"].items():
        inner, outer = (record["time_ms"][k] for k in TIMING_SCOPES)
        lines.append(f"|{method}|{inner['p50']:.3f}|{inner['p95']:.3f}|{outer['p50']:.3f}|{outer['p95']:.3f}|")
    lines.extend(["", "每个窗口依次运行 future 和 posterior。双任务计时从输入张量传至 GPU 并同步后开始，"
                  "涵盖两次前向、输出转概率与 D2H 回传。读入至输出计时还包含原始或缓存数据读取、"
                  "窗口准备及 H2D。两者都在读取真值和统计 IoU 前结束；使用冻结评分器全体窗口的原始百分位。",
                  "", "## 最佳权重与原始证据", ""])
    for method, record in protocol["sources"].items():
        attempt = evaluation / record["attempt"]
        links = [artifact_link(name,attempt/name,output) for name in ("frames.csv","summary.json")]
        lines.append(f"- {method} 使用开发集冻结的第 {record['best_epoch']} 轮，best.pt SHA-256 "
                     f"`{record['best_sha256']}`。{' · '.join(links)}")
        for name, h in record["native_cases_sha256"].items():
            lines.append(f"  - {artifact_link(name,attempt/name,output)}　SHA-256 `{h}`")
    lines.extend(["", "## 已知区占据预测失败案例", "",
                  "下表列每档 T1 相对 M1 退化最大的一个窗口。完整清单还保留两种方法各自 IoU 最低的窗口，"
                  "每条规则每档最多三条。原生 case_lowest.npz 由各方法独立在 +10 扫选取，按具体 anchor 配对时请使用逐窗 CSV。",
                  "", "|扫次|场景|anchor|M1 IoU (%)|T1 IoU (%)|差值 (pp)|", "|---:|---|---|---:|---:|---:|"])
    for horizon in HORIZONS:
        record = next((r for r in cases if r["rule"]=="T1_regression" and r["rank"]==1 and r["sweep_offset"]==horizon),None)
        if record is None:
            lines.append(f"|+{horizon}|无已定义的负差值|—|—|—|—|")
        else:
            lines.append(f"|+{horizon}|{record['scene']}|`{record['anchor']}`|{number(record['M1_iou'])}|"
                         f"{number(record['T1_iou'])}|{number(record['T1_minus_M1_pp'],1)}|")
    lines.extend(["", "[全部案例和原始计数](failure_cases.csv) · [总体计数](horizons.csv) · "
                  "[冻结凭据与文件摘要](protocol.json) · "
                  +artifact_link("原始候选冻结文件",evaluation/"frozen_candidates.json",output)])
    (output/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")


def compare(evaluation, manifest, output, seed=20261204):
    frozen = evaluation / "frozen_candidates.json"
    proof, freeze = sha(frozen), load(frozen)
    if freeze["threshold"] != .5:
        raise ValueError("Unexpected occupancy threshold")
    scenes, expected = roster(manifest, freeze)
    models, sources = {}, {}
    for method in METHODS:
        models[method], sources[method] = read_method(evaluation, freeze, proof, method, seed, expected)
        attempt = evaluation / sources[method]["attempt"]
        sources[method]["native_cases_sha256"] = {p.name: sha(p) for p in
                    (attempt/"case_first.npz", attempt/"case_lowest.npz", attempt/"case_highest.npz") if p.is_file()}
    totals = defaultdict(lambda: [Counts(), Counts(), 0])
    windows = []
    for key in sorted(expected):
        scene, anchor, horizon = key
        a, b = (models[m][key] for m in METHODS)
        windows.append(dict(scene=scene, anchor=anchor, sweep_offset=horizon,
                            elapsed_seconds=expected[key], **pair(a,b)))
        for group in ((scene, horizon), ("ALL", horizon)):
            x, y, n = totals[group]
            totals[group] = [x+a, y+b, n+1]
    aggregates = []
    for scene in [*sorted(scenes), "ALL"]:
        for horizon in HORIZONS:
            a, b, n = totals[scene,horizon]
            aggregates.append(dict(scene=scene,sweep_offset=horizon,windows=n,**pair(a,b)))
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output/"windows.csv", windows, windows[0].keys())
    for filename, overall in (("scenes.csv",False), ("horizons.csv",True)):
        write_csv(output/filename,(r for r in aggregates if (r["scene"]=="ALL")==overall),aggregates[0].keys())
    cases = list(failures(windows))
    write_csv(output/"failure_cases.csv", cases, ["rule","rank",*windows[0]])
    protocol = dict(seed=seed,split="val",intervention="clean",task="future",domain="known_occ",
                    threshold=.5, offsets=HORIZONS, scenes=len(scenes),windows=len(expected)//3,
                    aggregation="micro IoU = sum(tp)/sum(tp+fp+fn); undefined empty unions left blank",
                    case_rule="Up to three lowest defined M1 IoUs, three lowest T1 IoUs, and three most negative paired deltas per horizon. Ties sorted by scene, anchor.",
                    freeze_sha256=proof, manifest_sha256=freeze["manifest_sha256"],scorer_sha256=freeze["scorer_sha256"],
                    historical_metric_sha256=freeze["historical_metric_sha256"],sources=sources,
                    best_sha256={m:sources[m]["best_sha256"] for m in METHODS},
                    best_epoch={m:sources[m]["best_epoch"] for m in METHODS})
    report(output,evaluation,protocol,[r for r in aggregates if r["scene"]=="ALL"],cases)
    (output/"protocol.json").write_text(json.dumps(protocol, indent=2, allow_nan=False)+"\n",encoding="utf8")
    return protocol


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("evaluation","manifest","output"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261204)
    args = parser.parse_args()
    print(json.dumps(compare(args.evaluation, args.manifest, args.output, args.seed), indent=2))
