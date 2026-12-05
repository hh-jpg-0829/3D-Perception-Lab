"""Assemble frozen development archives, select under a common FPR cap, and report paired contrasts."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

if __package__:
    from .v34_terrain_results import read_rows, write_rows, summarize
else:
    from v34_terrain_results import read_rows, write_rows, summarize


METRICS = ("expanded_iou","strict_iou","terrain_recall","fpr","strict_fpr")
SEQS = ("04","07")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select(group, plan):
    rule = plan["candidate_rule"]
    reference = rule["reference_model"],rule["reference_weight"]
    caps = {s:group[reference+(s,)]["fpr_mean"]*rule["max_expanded_fpr_ratio_each_drive"] for s in SEQS}
    decisions=[]
    for model in plan["models"]:
        for w in plan["weights"]:
            rows=[group[model,w,s] for s in SEQS]
            cap_ok=[r["fpr_mean"]<=caps[s] for r,s in zip(rows,SEQS)]
            decisions.append(dict(variant=model,weight=w,fpr_limit_04=caps["04"],fpr_limit_07=caps["07"],
                                  passes_04=cap_ok[0],passes_07=cap_ok[1],eligible=all(cap_ok),
                                  mean_iou=mean(r["expanded_iou_mean"] for r in rows),
                                  mean_fpr=mean(r["fpr_mean"] for r in rows)))
    eligible=[r for r in decisions if r["eligible"]]
    if not eligible:
        raise ValueError("No eligible arm, including the reference")
    chosen=min(eligible,key=lambda r:(-r["mean_iou"],r["mean_fpr"],r["weight"],r["variant"]))
    return decisions,chosen


def paired_values(scores, terms, seq, seeds, metric):
    return [100*sum(sign*scores[m,w,s,seq][metric] for sign,m,w in terms) for s in seeds]


def output_dir(variant, weight, seed, old, terrain, fresh):
    if variant=="P3":
        return terrain/f"w{weight}_{seed}"
    if weight==1:
        return old/f"{variant}_{seed}"
    return fresh/f"P0_w{weight}_{seed}"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","old-network","old-terrain"):
        parser.add_argument("--"+name,type=Path,required=True)
    a=parser.parse_args()
    plan=json.loads((a.root/"protocol.json").read_bytes())
    if digest(a.root/"protocol.json")!=json.loads((a.root/"freeze.json").read_bytes())["sha256"]:
        raise ValueError("Invalid selection freeze")
    out=a.root/"results"
    out.mkdir(exist_ok=False)
    arms=[(m,w) for m in plan["models"] for w in plan["weights"]]+[("P1",1),("P2",1)]
    scores,assets,supports={},{},{}
    seeds=plan["seeds"]
    for model,w in arms:
        for seed in seeds:
            d=output_dir(model,w,seed,a.old_network,a.old_terrain,a.root/"new_training")
            file=d/"best.pt"
            metadata=json.loads((d/"result.json").read_bytes())
            h=digest(file)
            if h!=metadata["checkpoint_sha256"] or seed!=metadata["seed"]:
                raise ValueError(f"Checkpoint/seed mismatch {d}")
            history=read_rows(d/"epochs.csv")
            if (len(history)!=10 or [int(r["epoch"]) for r in history]!=list(range(1,11))
                    or int(max(history,key=lambda r:float(r["val_iou"]))["epoch"])!=metadata["best_epoch"]):
                raise ValueError(f"Best checkpoint/epoch mismatch {d}")
            if model=="P0" and w!=1:
                old_rows=read_rows(a.old_terrain/f"w{w}_{seed}"/"sampling.csv")
                new_rows=read_rows(d/"sampling.csv")
                if len(new_rows)!=1600 or len(old_rows)!=1600 or any(
                    new!= {k:old[k] for k in new} for old,new in zip(old_rows,new_rows)
                ):
                    raise ValueError(f"Different point sampling / frame order compared with P3: {d}")
            assets[model,w,seed]=dict(variant=model, weight=w, seed=seed, path=file.resolve().as_posix(),sha256=h,
                reused=not(model=="P0" and w!=1),parameters=metadata["parameters"],best_epoch=metadata["best_epoch"],
                train_s=metadata["train_s"],peak_train_mib=metadata["peak_train_mib"],
                per_frame_sha256=digest(d/"per_frame.csv"),epochs_sha256=digest(d/"epochs.csv"),
                validation_masks_sha256=digest(d/"validation_masks.npz"),diagnosis_masks_sha256=digest(d/"diagnosis_masks.npz"))
            rows=read_rows(d/"per_frame.csv")
            if len(rows)!=231:
                raise ValueError(f"Unexpected number of evaluation frames {d}")
            for split,(seq,first,last) in plan["development_scoring"].items():
                subset=[r for r in rows if r["split"]==split]
                if [(r["sequence"],int(r["frame"])) for r in subset]!=[(seq,i) for i in range(first,last+1)]:
                    raise ValueError(f"Unpaired frame list {d}")
                for r in subset:
                    truth=tuple(int(r[f"{de}_tp"])+int(r[f"{de}_fn"]) for de in ("expanded","strict"))
                    key=seq,r["frame"]
                    support=truth+(int(r["roi_points"]),int(r["expanded_ignored"]),int(r["terrain"]))
                    if supports.setdefault(key,support)!=support:
                        raise ValueError(f"Different semantic ground support {d}/{key}")
                e=summarize(subset,"expanded")
                s=summarize(subset,"strict")
                scores[model,w,seed,seq]=dict(variant=model,weight=w,seed=seed,sequence=seq,frames=len(subset),
                                              expanded_iou=e["micro_iou"],strict_iou=s["micro_iou"],
                                              terrain_recall=e["terrain_recall"],fpr=e["fpr"],strict_fpr=s["fpr"],
                                              terrain_hits=e["terrain_tp"],terrain_n=e["terrain"],
                                              fp=e["fp"],negatives=e["actual_negatives"])
    group={}
    for m,w in arms:
        for seq in SEQS:
            r=dict(variant=m,weight=w,sequence=seq,seeds=len(seeds))
            for k in METRICS:
                values=[scores[m,w,s,seq][k] for s in seeds]
                r[k+"_mean"],r[k+"_sd"]=mean(values),stdev(values)
            group[m,w,seq]=r
    decisions,winner=select(group,plan)
    selected=[assets[winner["variant"],winner["weight"],s] for s in seeds]
    write_rows(out/"per_seed.csv",list(scores.values()))
    write_rows(out/"by_drive.csv",list(group.values()))
    write_rows(out/"assets.csv",list(assets.values()))
    write_rows(out/"selection_ledger.csv",decisions)
    selection=dict(**winner,threshold=plan["probability_threshold"],checkpoints=selected,
                   protocol_sha256=digest(a.root/"protocol.json"))
    (out/"selection.json").write_text(json.dumps(selection,indent=2),encoding="utf8")
    terms=[]
    for w in plan["weights"]:
        terms.append((f"P3-P0_at_w{w}",[(1,"P3",w),(-1,"P0",w)]))
        if w!=1:
            for m in ("P0","P3"):
                terms.append((f"{m}_w{w}-w1",[(1,m,w),(-1,m,1)]))
            terms.append((f"interaction_w{w}",[(1,"P3",w),(-1,"P3",1),(-1,"P0",w),(1,"P0",1)]))
    for plus,minus in (("P1","P0"),("P2","P0"),("P3","P1"),("P3","P2")):
        terms.append((f"{plus}-{minus}_at_w1",[(1,plus,1),(-1,minus,1)]))
    contrast,separate=[],[]
    for seq in SEQS:
        for name,t in terms:
            for metric in METRICS:
                values=paired_values(scores,t,seq,seeds,metric)
                contrast.append(dict(sequence=seq,contrast=name,metric=metric,mean_pp=mean(values),sd_pp=stdev(values)))
                separate.extend(dict(sequence=seq,contrast=name,metric=metric,seed=seed,pp=x)
                                for seed,x in zip(seeds,values))
    write_rows(out/"contrasts.csv",contrast)
    write_rows(out/"paired_contrasts.csv",separate)
    print(json.dumps({k:v for k,v in winner.items()}))


if __name__=="__main__":
    main()
