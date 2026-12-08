"""Render measured forecast, recovery, subregion and training results from completed runs."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(path):
    return json.loads(path.read_bytes())


def pretty(value):
    return "N/A" if value is None else f"{value:.4f}"


def render(forecasts,geometry,training,out,scope):
    out.mkdir(parents=True,exist_ok=False)
    scores=[(path,load(path/"summary.json")) for path in forecasts]
    if not scores or len({(s["split"],s["frames"]) for _,s in scores})!=1:
        raise ValueError("Cannot mix forecast splits or frame populations")
    runs={f"{s['method']}/{s['seed']}"+(" "+s.get("intervention","clean") if s.get("intervention","clean")!="clean" else ""):(p,s)
          for p,s in scores}
    if len(scores)!=len(runs):
        raise ValueError("Duplicate model/seed/intervention")
    clean={k:v for k,v in runs.items() if v[1].get("intervention","clean")=="clean"}
    figures=[]
    def finish(fig,name):
        fig.savefig(out/(name+".png"),dpi=150)
        plt.close(fig)
        figures.append(name+".png")
    def row(score,h,domain):
        return next(r for r in score["rows"] if r["scene"]=="ALL" and r["domain"]==domain and r["sweep_offset"]==h)
    fig,axes=plt.subplots(1,2,figsize=(11,5.4),layout="constrained")
    for ax,metric in zip(axes,("known_occ","known_free")):
        for name,(_,s) in clean.items():
            ax.plot([2,6,10],[row(s,h,metric)["iou"] for h in (2,6,10)],marker="o",label=name)
        ax.set(xlabel="Future LiDAR sweep offset",ylabel="Known-cell IoU",title=metric,xticks=[2,6,10],ylim=(0,1))
    axes[-1].legend(fontsize=7,ncols=2)
    finish(fig,"forecast")
    geom=load(geometry/"summary.json")
    for domain,name in (("all","recovery_30deg"),("dynamic","dynamic_recovery")):
        methods=sorted({r["method"] for r in geom if r["domain"]==domain})
        fig,ax=plt.subplots(figsize=(10,max(4,len(methods)*.29+1)),layout="constrained")
        for i,budget in enumerate((512,1024)):
            vals={r["method"]:r["fscore"] for r in geom if r["domain"]==domain and r["budget"]==budget}
            ax.scatter([vals.get(m) for m in methods],np.arange(len(methods))+.22*(i-.5),label=str(budget),marker=("o","x")[i])
        ax.set(yticks=range(len(methods)),yticklabels=methods,xlim=(0,1),xlabel="3D F-score at 0.30 m",
               title=f"{scope} · 30-degree missing sector · {domain}")
        ax.legend(title="Point budget")
        finish(fig,name)
    fig,ax=plt.subplots(figsize=(9,max(4,.24*len(runs)+1.4)),layout="constrained")
    for i,(name,(_,s)) in enumerate(runs.items()):
        ax.scatter(row(s,10,"known_occ")["iou"],i,color="#15689c")
    ax.set(yticks=range(len(runs)),yticklabels=list(runs),xlim=(0,1),xlabel="Known occupied IoU at +10",title=scope)
    finish(fig,"modality_controls")
    fig,ax=plt.subplots(figsize=(10,max(4,len(clean)*.32+1.4)),layout="constrained")
    for i,(name,(_,s)) in enumerate(clean.items()):
        data=[r["iou"] for r in s["rows"] if r["scene"]!="ALL" and r["sweep_offset"]==10 and r["domain"]=="known_occ" and r["iou"] is not None]
        ax.scatter(data,[i]*len(data),s=9,alpha=.55,color="#235977")
    ax.set(yticks=range(len(clean)),yticklabels=list(clean),xlim=(0,1),xlabel="Per-scene IoU at +10",title=scope)
    finish(fig,"scene_distribution")
    # Show both extremes from one prespecified method, without choosing a winner across methods.
    exemplar=next(((p,s) for method in ("T3","M7","T2","M1") for p,s in clean.values() if s["method"]==method),None)
    if exemplar:
        directory,score=exemplar
        for tag in ("highest","lowest","first"):
            with np.load(directory/f"case_{tag}.npz",allow_pickle=False) as example:
                fig,axes=plt.subplots(1,3,figsize=(11,4),layout="constrained")
                if tag=="first":
                    views=[("Observed hits",example["current"]),("Camera gate",example["camera_gate"]),("Radar gate",example["radar_gate"])]
                else:
                    target=np.where(example["future_occ"][-1],1,np.where(example["future_free"][-1],0,.45))
                    views=[("Current hits",example["current"]),("Future surface evidence",target),("Predicted occupied probability",example["future_prediction"][-1])]
                for ax,(title,grid) in zip(axes,views):
                    ax.imshow(grid.astype(float),origin="lower",extent=(-20,20,0,40),vmin=0,vmax=1,cmap="cividis",interpolation="nearest")
                    ax.set(xlabel="Left (m)",ylabel="Forward (m)",title=title)
                fig.suptitle(f"{score['method']} · {example['scene'].item()} · {tag} case · +10 IoU {example['iou'].item():.3f}")
                finish(fig,{"highest":"high_iou_case","lowest":"low_iou_case","first":"sensor_gates"}[tag])
    if training:
        fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
        for path in training:
            hist=load(path/"epochs.json")
            for ax,key in zip(axes,("train_loss","development")):
                ax.plot([r["epoch"] for r in hist],[r[key]["loss"] if key=="development" else r[key] for r in hist],label=path.name,marker=".")
                ax.set(xlabel="Epoch",ylabel="Loss",title=key)
        axes[-1].legend(fontsize=7)
        finish(fig,"training_curves")
    text=["# "+scope,"",f"未来预测比较使用相同的 {scores[0][1]['frames']} 个完整窗口。恢复母表及候选不足记录见原始逐帧 CSV。",
          "","|方法 / 种子 / 干预|+2 已知区占据 IoU|+6|+10|+10 已知区 Free IoU|+10 全图回波 IoU|","|---|---:|---:|---:|---:|---:|"]
    for label,(_,s) in runs.items():
        vals=[row(s,h,"known_occ")["iou"] for h in (2,6,10)]+[row(s,10,k)["iou"] for k in ("known_free","whole_echo")]
        text.append("|"+label+"|"+"|".join(map(pretty,vals))+"|")
    text+=["","## 三维恢复","","|方法|预算|区域|帧数|Precision|Recall|F-score|平均有定义 Chamfer（m）|","|---|---:|---|---:|---:|---:|---:|---:|"]
    for r in geom:
        text.append(f"|{r['method']}|{r['budget']}|{r['domain']}|{r['frames']}|"+"|".join(pretty(r[k]) for k in ("precision","recall","fscore","mean_defined_chamfer_m"))+"|")
    text+=["","## 实验图","",*[f"- [{f[:-4]}]({f})" for f in figures],"",
           "预测图中灰度中值表示缺少观测证据。高、低 IoU 案例按同一预定模型的 +10 已知区 IoU 选取。"
           "场景分布图每点代表一个场景。Full 与 mini 使用不同锚点，不宜将差值全部归因于训练数据量。"
           "冻结权重开关可检测输入敏感性，单次干预不能取代重新训练的因果实验。"]
    (out/"results.md").write_text("\n".join(text)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evaluation",type=Path,required=True)
    p.add_argument("--training",type=Path,nargs="*",default=[])
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    record=load(a.evaluation/"complete.json")
    render([a.evaluation/f for f in record["forecast"].values()],a.evaluation/record["geometry"],
           a.training,a.output,"nuScenes Full 官方验证集")
