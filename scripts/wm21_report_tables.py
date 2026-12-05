"""Create readable tables from the frozen individual predictions and experiment receipts."""
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean,median


def read(path):
    with path.open(newline="",encoding="utf8") as f:
        return list(csv.DictReader(f))


def percent(val):
    return f"{100*float(val):.2f}" if val not in (None,"") else "—"


def mean_sd(row,metric):
    a,b=row.get(metric+"_mean"),row.get(metric+"_sd")
    return percent(a)+(" ± "+percent(b) if b else "")


def table(cols,rows):
    render=lambda vals: "| "+" | ".join(map(str,vals))+" |"
    return "\n".join([render(cols), render(["---"]*len(cols)),*[render(r) for r in rows]])


def paper(run,out):
    tables=run/"tables"
    raw=read(tables/"three_seed.csv")
    lines=["# LiDAR-WM-Lite V2.1 实测明细","",
           "占据和语义指标均为百分数。每个种子先汇总整条序列的 TP/FP/FN，随后计算三种子的等权均值和样本标准差。规则基线为单次确定性预测。横线表示没有对应的头、分母为零，或至少一个种子无法确定操作点。各组绝对计数、逐种子结果和非重叠 60 锚帧分组见 tables/。", ""]
    for split,title in (("test","01 开发诊断"),("validation","07 选模验证")):
        rows=[r for r in raw if r["split"]==split and r["weight"]==r["threshold"] and r["weight"] in ("best","rule") and r["variant"]!="empty_sector"]
        lines+=["## "+title,"",table(
            ["方法","+帧","全图 IoU","Precision","Recall","静态代理区 IoU","占据头新移动召回","已观测区占据 IoU","已观测区自由 IoU"],
            ([r["variant"],r["horizon"],*[mean_sd(r,k) for k in ("occ_iou","occ_precision","occ_recall","static_iou","new_occ_recall","known_occ_iou","known_free_iou")]] for r in rows)),"",
            "### 语义动态头","",table(["方法","+帧","动态 P","动态 R","动态 F1","动态头新移动召回","07 可定 P≥50% 门限的种子","冻结门限实际 P","冻结门限实际 R"],
            ([r["variant"],r["horizon"],*[mean_sd(r,k) for k in ("dyn_precision","dyn_recall","dyn_f1","dyn_new_recall")],
              r["fix_recall_defined"]+"/3",mean_sd(r,"fix_precision"),mean_sd(r,"fix_recall")] for r in rows if r.get("dyn_recall_mean"))),"",
            "### 同轨迹训练与阈值交叉","",table(["模型","评估权重","门限来源","+1 占据 IoU","+3 占据 IoU","+5 占据 IoU"],
            ([v,w,t,*[mean_sd(next(r for r in raw if r["split"]==split and r["variant"]==v and r["weight"]==w and r["threshold"]==t and r["horizon"]==h),"occ_iou") for h in ("1","3","5")]]
             for v in ("cnn","convgru","transformer") for w,t in (("epoch12","epoch12"),("best","epoch12"),("best","best"),("epoch12","best")))),""]
    latency=read(run/"timing/serial.csv")
    resources=defaultdict(list)
    for r in latency:
        resources[r["variant"]].append(r)
    lines+=["## 计算资源","",
            "每个权重测单窗 64 次，先预热 8 次。表中为各权重 P50、P95 的中位数和最大已分配显存。含缓存输入传输、所有输出头、阈值和回传。射线栅格化另计。","",
            table(["方法","参数","设备","单窗 P50 ms","单窗 P95 ms","峰值分配 MiB"],
                  ([v,rs[0]["params"],rs[0]["device"],f"{median(float(r['median_ms']) for r in rs):.3f}",
                    f"{median(float(r['p95_ms']) for r in rs):.3f}",
                    f"{max(float(r['peak_allocated_mib']) for r in rs):.1f}" if rs[0]["peak_allocated_mib"] else "—"] for v,rs in resources.items())),""]
    rr=read(run/"recovery/geometry.csv")
    summary=[]
    for method in ("corrupted","history","cnn","convgru","transformer","space2"):
        for width in ("15","30","60"):
            group=defaultdict(list)
            for row in rr:
                if row["width"]==width and (row["method"]==method or row["method"].rsplit("_",1)[0]==method):
                    group[row["method"]].append(row)
            def estimate(a):
                nref=sum(int(x["reference"]) for x in a)
                nout=sum(int(x["supplied"]) for x in a)
                rec=sum(int(x["matched_reference"]) for x in a)/nref if nref else None
                pre=sum(int(x["matched_proposals"]) for x in a)/nout if nout else None
                f=2*pre*rec/(rec+pre) if rec and pre else 0.
                cd=[float(x["cd_m"]) for x in a if x["cd_m"]]
                return pre,rec,f,mean(cd) if cd else None,len(cd)
            vals=[estimate(v) for v in group.values()]
            def avg(i):
                xs=[v[i] for v in vals if v[i] is not None]
                return mean(xs) if len(xs)==len(vals) and vals else None
            summary.append([method,width,len(vals),percent(avg(0)),percent(avg(1)),percent(avg(2)),
                            f"{avg(3):.3f}" if avg(3) is not None else "—",f"{int(avg(4))}/15"])
    lines+=["## 01 的三维补点原型","",
            "15 个预定锚帧。P/R/F 使用 0.30 m 双向最近邻门限，先汇总每个种子所有扇区内的点。CD 是双向最近邻欧氏距离均值的半和，以米计，先对非空窗口等权平均。预测掩码只筛选历史点候选。","",
            table(["方法","角宽°","种子或规则数","点 P","点 R","F-score","CD m","有定义 CD 的窗/种子"],summary),""]
    sectors=read(tables/"sectors_by_seed.csv")
    g=defaultdict(list)
    for row in sectors:
        if row["split"]=="test" and row["weight"]==row["threshold"] and row["weight"] in ("best","rule"):
            g[(row["variant"],int(row["width"]))].append(float(row["iou"]))
    lines+=["## 01 的模拟扇区 BEV IoU","",
            "592 个窗口，+1 帧，扇区外保留当时实测，表内分母仅包含扇区。","",
            table(["方法","15°","30°","60°"],([v,*[percent(mean(g[v,w])) for w in (15,30,60)]]
                                                 for v in sorted({k[0] for k in g}))),""]
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x",encoding="utf8") as f:
        f.write("\n".join(lines))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    paper(a.run,a.out)
