"""Render Chinese Markdown from a verified V5 portable archive without unpacking it."""
import argparse
import csv
from decimal import Decimal
import io
import json
from pathlib import Path
import sys

if __package__:
    from . import v5_assemble_evidence as evidence
else:
    import v5_assemble_evidence as evidence

ARMS=evidence.ARMS
STRATA={"all":"全部","dynamic":"动态","static":"静态"}
COMPONENTS=("pytorch_fp32","trt_fp32","trt_fp16")
STATE={"not_assessed":"未判定","measured":"已测量","outside_threshold":"超出阈值","within_threshold":"阈值内"}
CLASSES=set("car truck bus trailer construction_vehicle pedestrian motorcycle bicycle traffic_cone barrier".split())


class Package:
    def __init__(self, files):
        self.files=files

    def get(self,key,sha=None):
        data=self.files[key]
        if sha and evidence.digest(data)!=sha:
            raise ValueError(f"Evidence checksum mismatch for {key}")
        return json.loads(data)

    def rows(self,key,sha):
        data=self.files[key]
        if evidence.digest(data)!=sha:
            raise ValueError(f"Score table hash mismatch for {key}")
        return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def number(v):
    if v in ("",None):
        return None
    d=Decimal(str(v))
    if not d.is_finite():
        raise ValueError(f"Nonfinite metric: {v}")
    return d


def fmt(v, *, percent=False, signed=False):
    d=number(v)
    if d is None:
        return "—"
    if percent:
        if not 0<=d<=1:
            raise ValueError(f"Invalid fraction: {v}")
        d*=100
    return format(d,"+.3f" if signed else ".3f")


def resume_number(value, signed=False):
    """Two significant digits for resume measurements; retain exact integer sample counts."""
    d=number(value)
    if d==0:
        return "0"
    rounded=d.quantize(Decimal(1).scaleb(d.adjusted()-1))
    if rounded.adjusted()>d.adjusted():
        rounded=rounded.quantize(Decimal(1).scaleb(rounded.adjusted()-1))
    return format(rounded,"+f" if signed else "f")


def table(headers,rows):
    def line(values):
        return "| "+" | ".join(str(x).replace("|","\\|").replace("\n"," ") for x in values)+" |"
    return [line(headers),line(["---"]*len(headers)),*(line(row) for row in rows),""]


def consistency(ok,msg):
    if not ok:
        raise ValueError(msg)


def stage0(p):
    smoke=p.get("canonical_smoke/summary.json")
    rep=p.get("determinism/det100_repro/summary.json")
    n=smoke["completed"]
    boxes=smoke["devkit_readback"]["boxes"]
    parity=rep["reference_file_hashes"]["smoke_predictions.json"]==rep["candidate_file_hashes"]["smoke_predictions.json"]
    out=["## Stage 0 · 冻结检测器的实测基线","",
         f"OpenPCDet CenterPoint 使用 0.20 m 动态柱和十扫输入。冻结冒烟覆盖 {n} 帧、{boxes:,} 个预测框。"
         f"确定性独立复跑比较 {rep['common_frames']} 帧，原始容差检查失败 {rep['original_frame_gate_failed']} 帧，"
         f"输入日志差异 {rep['input_log_hash_mismatches']} 项，两次预测 JSON 字节{'一致' if parity else '存在差异'}。",""]
    bullet=f"复现冻结 CenterPoint 下游检测流程，在 nuScenes 核验 {n} 帧、{boxes:,} 个预测框。"
    gate=p.get("clean_score/clean_metrics.json") if "clean_score/clean_metrics.json" in p.files else {}
    if gate.get("status")=="scored":
        receipt=p.get("clean_inference/summary.json",gate["inference_summary_sha256"])
        raw=p.get("clean_score/official/metrics_summary.json")
        vals=gate["official_fractions"]
        consistency((gate["samples"],gate["scenes"],receipt["completed"])==(6019,150,6019)
                    and (vals["mAP"],vals["NDS"])==(raw["mean_ap"],raw["nd_score"]),
                    "Formal Clean score scope differs from official metrics")
        consistency(gate["boxes"]==sum(gate["boxes_by_class"].values()),"Wrong Clean detection-count denominator")
        out+=table(["范围","场景 / 帧","输出框（过滤前）","mAP (%)","NDS (%)","对参考 ΔmAP / ΔNDS (pp)"],
                   [["官方 val · 原冻结 Clean",f"{gate['scenes']} / {gate['samples']}",f"{gate['boxes']:,}",
                     fmt(vals["mAP"],percent=True),fmt(vals["NDS"],percent=True),
                     " / ".join(fmt(gate["signed_delta_pp"][k],signed=True) for k in ("mAP","NDS"))]])
        out+=[f"模型库参考 mAP / NDS 为 {gate['reference_percent']['mAP']}% / {gate['reference_percent']['NDS']}%。"
              f"门槛为各自绝对差 ≤{gate['tolerance_pp']} 个百分点，实测{'通过' if gate['admit_next_stage'] else '未通过'}。"
              f"沿用冒烟结果 {receipt['reused_frozen_predictions']} 帧，另行推理 {receipt['fresh_frames']} 帧。",""]
        errors=gate["official_tp_errors"]
        out+=table(["mATE (m)","mASE","mAOE (rad)","mAVE (m/s)","mAAE"],
                   [[fmt(errors[k]) for k in ("mATE","mASE","mAOE","mAVE","mAAE")]])
        aps=gate["class_ap_fraction"]
        consistency(set(aps)==CLASSES and aps==raw["mean_dist_aps"],"Wrong Stage 0 class AP source")
        out+=table(["类别","官方 AP (%)","全量预测框（过滤前）"],
                   [[k,fmt(aps[k],percent=True),gate["boxes_by_class"].get(k,0)] for k in sorted(aps)])
        out+=["AP 使用官方类别范围与中心距离阈值。过滤前预测框数用于核对输出规模；逐类别 GT 数未随基线评分摘要归档。",""]
        bullet=(f"复现冻结 CenterPoint 下游检测，在 nuScenes val 的 {gate['samples']:,} 帧上实测 "
                f"mAP 约 {resume_number(100*number(vals['mAP']))}%、NDS 约 {resume_number(100*number(vals['NDS']))}%。")
    else:
        out+=["当前证据包未提供已完成的全量 Clean 官方评分。",""]
    line2=(f"建立确定性推理流程，两次独立运行各 {rep['common_frames']} 帧，预测 JSON 逐字节"
           f"{'一致' if parity else '存在差异'}。")
    return out,[bullet,line2]


def scene_counts(records, expected_scenes):
    groups={ref:{} for ref in (ARMS[2],ARMS[4])}
    counts=[]
    for r in records:
        ref=r["reference"]
        consistency(r["arm"]==ARMS[3] and ref in groups and r["scene"] not in groups[ref],"Duplicate or unpaired scene")
        d=number(r["mean_ap_delta_pp"])
        gt=int(r["dynamic_gt"])
        consistency((d is None)==(gt==0) and gt>=0,"Scene dynamic AP / GT support disagree")
        groups[ref][r["scene"]]=(d,gt,int(r["frames"]))
    a,b=groups.values()
    consistency(set(a)==set(b) and len(a)==expected_scenes and all(a[s][1:]==b[s][1:] for s in a),
                "Incomplete paired scene roster or incompatible GT")
    for ref,vals in groups.items():
        defined=[v[0] for v in vals.values() if v[0] is not None]
        counts.append([ref,len(defined),sum(x>0 for x in defined),sum(x==0 for x in defined),
                       sum(x<0 for x in defined),expected_scenes-len(defined)])
    paired=[s for s in a if a[s][0] is not None and b[s][0] is not None]
    return counts,sum(a[s][0]>0 and b[s][0]>0 for s in paired),len(paired)


def arm_section(p,scope):
    prefix=scope+"_scores/"
    score=p.get(prefix+"score_summary.json")
    lock=p.get(prefix+"score_lock.json",score["score_lock_sha256"])
    run=p.get(scope+"_inference/summary.json",lock["paired_summary_sha256"])
    arms=(*ARMS,"NN-1.5m") if scope=="pilot" else ARMS
    scenes,n=score["scenes"],score["frames"]
    consistency(score["scope"]==scope and score["status"]=="scored" and run["completed"]==n
                and run["total_scenes"]==scenes and run["failed_frames"]==run["unattempted"]==0
                and list(arms)==run["arms"] and scenes==(30 if scope=="pilot" else 150)
                and (scope!="full" or n==6019),"Arm population or coverage mismatch")
    rows={}
    for r in p.rows(prefix+"paired_results.csv",score["table_sha256"]["paired_results.csv"]):
        consistency(r["arm"] not in rows and r["scope"]==scope and int(r["frames"])==n,"Invalid aggregate row")
        rows[r["arm"]]=r
    consistency(set(rows)==set(arms),"Missing intervention")
    title="30 个运动丰富场景的预选试点" if scope=="pilot" else "完整官方 val"
    out=[f"## {title} · {n:,} 帧","",
         f"在同一组 {scenes} 场景内比较。各方法使用同一冻结检测器和确定性推理；Clean 逐帧重新推理。"
         +(" 试点包含完整验证集中的场景，两个范围存在重叠。" if scope=="pilot" else ""),"",
         "### 全图检测",""]
    full_rows=[]; sectors=[]; class_ap={}; unknown_by_arm=[]
    for arm in arms:
        r=rows[arm]
        root=prefix+"arms/"+arm+"/"
        receipt=p.get(root+"receipt.json",score["arm_receipt_sha256"][arm])
        def record(name):
            return p.get(root+name,receipt["files"][name])
        exp=record("export_receipt.json"); official=record("official/metrics_summary.json")
        consistency(exp["sample_tokens"]==n and number(r["map"])==number(official["mean_ap"])
                    and number(r["nds"])==number(official["nd_score"]),"Raw score or frame count disagrees")
        full_rows.append([arm,f"{exp['boxes']:,}",fmt(r["map"],percent=True),fmt(r["nds"],percent=True),
                          *(fmt(r[k]) for k in ("mATE","mASE","mAOE","mAVE","mAAE"))])
        class_ap[arm]=official["mean_dist_aps"]
        consistency(set(class_ap[arm])==CLASSES,"Expected all ten official detection classes")
        sec=record("sector/sector_metrics.json")
        consistency(sec["frames"]==n and sec["scenes"]==scenes and sec["half_angle_deg"]==15 and sec["radius_m"]==50
                    and sec["motion_cut_mps"]==.5 and sec["thresholds_m"]==[.5,1.,2.,4.],"Sector protocol differs")
        raw_groups=p.rows(root+"sector/class_thresholds.csv",receipt["files"]["sector/class_thresholds.csv"])
        for k,s_label in STRATA.items():
            group=[x for x in raw_groups if x["scene"]=="ALL" and x["stratum"]==k and number(x["threshold_m"])==2]
            gt=sum(int(x["gt"]) for x in group); tp=sum(int(x["matched"]) for x in group)
            support=sum(int(x["gt"])>0 for x in group)
            consistency(len(group)==len(CLASSES) and gt==int(r[k+"_gt"]) and support==int(r[k+"_supported_classes"])
                        and 0<=tp<=gt,"Invalid sector GT/TP/class denominator")
            sectors.append([arm,s_label,gt,support,tp,fmt(r[k+"_mean_ap"],percent=True),
                            fmt(r[k+"_recall_mean_threshold"],percent=True),fmt(r[k+"_ate_at_2m"])])
        unknown_by_arm.append(sec["unknown_gt_speed"])
    consistency(len(set(unknown_by_arm))==1,"Arms scored different unknown-speed GT")
    out+=table(["方法","预测框（过滤前）","mAP (%)","NDS (%)","mATE (m)","mASE","mAOE (rad)","mAVE (m/s)","mAAE"],full_rows)
    out+=["类别 AP 为官方多个中心距离阈值的均值。全图使用各类别的官方评价范围。下表分母为上列共同帧集合，各类别真值框数未单列。",""]
    out+=table(["类别 AP (%)",*arms],[[c,*(fmt(class_ap[a][c],percent=True) for a in arms)] for c in sorted(CLASSES)])
    out+=["### 前向扇区","",
          f"自定义区域 ±15°、半径 ≤50 m；真值水平速度 ≥0.5 m/s 计为动态。速度未知的真值有 {unknown_by_arm[0]} 个，"
          "计入全部层。AP 跨有真值的类别和四个阈值等权。Recall 以真值框数 × 4 为分母；ATE 以 <2 m 的 TP 数为分母。"
          "匹配距离使用全局水平中心距离。不同运动层共用未匹配预测作为误报。破折号表示该项无有效分母。",""]
    out+=table(["方法","层","真值框","有真值类别","TP (<2 m)","AP (%)","Recall (%)","ATE (m)"],sectors)
    contrasts=p.rows(prefix+"scene_comparisons.csv",score["table_sha256"]["scene_comparisons.csv"])
    counts,wins,valid=scene_counts(contrasts,scenes)
    out+=["### 逐场景动态 AP 差异","",
          "比较 Gated 减去表中参照，使用逐场景原始差值的符号，报告前不做四舍五入。",""]
    out+=table(["参照","有定义场景","高于","相等","低于","无动态真值场景"],counts)
    out+=[f"同时严格高于 Static 和 Shuffle 的场景为 {wins}/{valid}，全部场景为 {scenes}。这些是场景计数。",""]
    a,b,c=(number(rows[key]["dynamic_mean_ap"]) for key in (ARMS[3],ARMS[2],ARMS[4]))
    scope_label=f"{scenes} 场景{'试点' if scope=='pilot' else '全量验证'}"
    resume=f"自研雷达门控补点，在 {scope_label}中与静态补偿及速度置乱配对评估。动态 AP 差值缺少有效分母。"
    if all(x is not None for x in (a,b,c)):
        resume=(f"自研雷达门控补点，在 {scope_label}中，前向 30° 动态 AP 相对静态补偿、速度置乱分别变化 "
                f"{resume_number(100*(a-b),True)}、{resume_number(100*(a-c),True)} 个百分点。")
    return out,resume


def deployment(p):
    out=["## 部署与精度保持",""]
    receipts={k.split("/")[1]:p.get(k) for k in p.files if k.startswith("deployment/") and k.endswith("/receipt.json")}
    if not receipts:
        return out+["当前证据包未包含完成的部署实验。",""]
    times=[]; completed=[]
    for role in ("timing-torch","timing-trt-fp32","timing-trt-fp16","timing-ort"):
        r=receipts.get(role,{})
        if r.get("status")!="completed":
            continue
        consistency((r["warmup"],r["measured"])==(20,200),"Wrong timing sample denominator")
        completed.append(r)
        for key,label in (("dense","驻留 BEV 稠密段"),("end_to_end","读盘至全局检测框")):
            row=r[key]["wall"]
            times.append([r["backend"],label,r["measured"],*(fmt(row[x]) for x in ("mean","p50","p95","fps"))])
    if completed:
        for k in ("gpu","sm","subset_sha256","onnx_sha256","paired_sha256","paired_scores_sha256"):
            consistency(all(x[k]==completed[0][k] for x in completed),"Incompatible timing cohorts")
        out+=[f"设备 {completed[0]['gpu']}，每后端每条路径预热 20 次、单独测量 200 次。下列为同步 wall-clock，"
              "FPS 使用 1000 / 平均毫秒。稠密段反复运行同一驻留 BEV；端到端读取连续不同帧。",""]
        out+=table(["后端","范围","测量数","平均 ms","P50 ms","P95 ms","FPS"],times)
    score=receipts.get("score",{})
    if score.get("status")!="completed":
        out+=["固定子集的正式部署精度和 FP16 工程等价性待评分。",""]
        return out
    pred=receipts["predict"]
    consistency(pred["status"]=="completed" and pred["frames"]==score["frames"]>=500
                and pred["subset_sha256"]==score["subset_sha256"] and pred["scenes"]==score["scenes"],
                "Prediction/score subset mismatch")
    consistency(all(x["subset_sha256"]==score["subset_sha256"] for x in completed),"Speed and accuracy subsets differ")
    out+=[f"相同预测子集覆盖 {score['scenes']} 个完整场景、{score['frames']} 帧。下列为该子集的官方 devkit 算术。",""]
    values=score["scores_fraction"]; diffs=score["delta_percentage_points"]
    out+=table(["后端","mAP (%)","NDS (%)","ΔmAP 对 PyTorch (pp)","ΔNDS 对 PyTorch (pp)"],
               [[k,fmt(v["mAP"],percent=True),fmt(v["NDS"],percent=True),fmt(diffs[k]["mAP"],signed=True),
                 fmt(diffs[k]["NDS"],signed=True)] for k,v in values.items()])
    rows=[]
    for k,m in pred["raw_head_differences"].items():
        a=score["numerical_assessment"][k]
        consistency(m["elements"]>0,"Missing raw-head element denominator")
        rows.append([k,m["elements"],m["max_abs"],m["mean_abs"],m["cosine"],STATE[a["status"]]])
    out+=table(["后端","原始检测头元素数","最大绝对差","平均绝对差","余弦相似度","数值状态"],rows)
    eq=score["fp16_map_equivalence"]
    d=100*(number(values["trt_fp16"]["mAP"])-number(values["pytorch_fp32"]["mAP"]))
    consistency(number(eq["signed_delta_pp"])==d and eq["tolerance_pp"]==.2 and
                eq["status"]==("within_threshold" if abs(d)<Decimal(".2") else "outside_threshold"),
                "Inconsistent FP16 engineering tolerance")
    out+=[f"原始检测头数值门限注册状态为 {score['numeric_preregistration']}。FP16 的有符号 ΔmAP 为 "
          f"{fmt(d,signed=True)} 个百分点，|ΔmAP| 为 {fmt(abs(d))} 个百分点；按严格 <0.2 个百分点的"
          f"工程容差判为{STATE[eq['status']]}。",""]
    return out


def cases_section(p):
    key="figures/cases/figure_status.json"
    if key not in p.files:
        return ["## 个例与局限","","当前证据包未含渲染完成的三场景案例。",""]
    r=p.get(key)
    if r["status"]!="rendered":
        return ["## 个例与局限","",f"案例图状态为 {r['status']}。",""]
    details=p.get("figures/cases/figure_data.json",r["figure_data_sha256"])
    rows=[]
    for c in details["cases"]:
        measurements=c["arms"]
        n=len(measurements[ARMS[3]]["dynamic_gt"])
        consistency(n and all(len(x["dynamic_gt"])==n for x in measurements.values()),"Inconsistent case GT")
        vals=[measurements[a]["dynamic_tp_2m"] for a in ARMS[1:]]
        consistency(all(0<=v<=n for v in vals),"Impossible per-frame dynamic TP")
        diff=vals[2]-vals[1]
        description=(f"较静态少配对 {-diff} 个" if diff<0 else f"较静态多配对 {diff} 个" if diff>0 else "与静态配对数相同")
        rows.append([c["scene"],c["sample_token"],fmt(c["scene_dynamic_ap_delta_pp"],signed=True),
                     n,*vals,f"{description}，门控未配对 {n-vals[2]} 个"])
    return ["## 个例与局限","",
            "场景按 Gated−Static 的动态 AP 排名取低、中、高分位。帧内统计只看动态机动车，TP 使用 <2 m。"
            "每一列共享同帧点云和真值。此处仅描述观察到的配对差异。","",
            *table(["场景","样本","场景 ΔAP (pp)","GT","Dropout TP","Static TP","Gated TP","Shuffle TP","观察"],rows)]


def render(archive):
    package,identity=evidence.verify(archive)
    p=Package(package.files)
    status=p.get("package_status.json")
    doc=["# V5 真实实验汇总","",f"证据包 `{archive.name}`，SHA-256 `{identity['sha256']}`。"
         f"包阶段 `{status['phase']}`，独立审核 `{status['independent_review']}`，用户验收 `{status['user_acceptance']}`。",""]
    data,bullets=stage0(p)
    doc+=data
    for scope in ("pilot","full"):
        if scope+"_scores/score_summary.json" in p.files:
            rows,resume=arm_section(p,scope)
            doc+=rows
            if resume:
                bullets[1]=resume
        else:
            doc+=[f"**{'30 场景试点' if scope=='pilot' else '150 场景配对全量'}** · 本包尚无完成的评分。",""]
    doc+=deployment(p)+cases_section(p)+["## 两条简历表述","",*("- "+item for item in bullets),""]
    return "\n".join(doc)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive",type=Path)
    ap.add_argument("--output",type=Path,help="New Markdown file. Without this option, print to stdout.")
    args=ap.parse_args()
    md=render(args.archive)
    if args.output:
        with args.output.open("x",encoding="utf-8") as target:
            target.write(md)
    else:
        if hasattr(sys.stdout,"reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")
        print(md)


if __name__=="__main__":
    main()
