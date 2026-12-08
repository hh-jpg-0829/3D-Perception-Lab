"""Synthetic frozen attempts for the M1/T1 count-only validation comparison."""
import csv
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import v24_compare_paired_results as paired


def save(path, data):
    path.write_text(json.dumps(data),encoding="utf8")


def read_csv(path):
    with path.open(newline="",encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def make_input(tmp_path):
    manifest, evaluation = tmp_path/"manifest", tmp_path/"evaluation"
    manifest.mkdir()
    evaluation.mkdir()
    save(manifest/"split.json", {"train":["devtrain"],"dev":["validation"],"val":["A","B","no_valid_window"]})
    anchors = [("A","a1"),("A","a2"),("B","b1")]
    inputs = [dict(scene=s,anchor=a,split="val") for s,a in anchors]
    targets = [dict(r,targets=[dict(offset=h,delta_us=h*50000) for h in (0,*paired.HORIZONS)]) for r in inputs]
    for filename, data in (("inputs.jsonl",inputs),("targets.jsonl",targets)):
        (manifest/filename).write_text("".join(json.dumps(row)+"\n" for row in data),encoding="utf8")
    freeze = dict(threshold=.5,manifest_sha256={p.name:paired.sha(p) for p in manifest.iterdir()},
                  candidates={"M1":{"42":"a"*64},"T1":{"42":"b"*64}},
                  checkpoint_proof={"M1/42":{"best_epoch":2},"T1/42":{"best_epoch":1}},
                  scorer_sha256="c"*64,historical_metric_sha256="d"*64)
    frozen = evaluation/"frozen_candidates.json"
    save(frozen, freeze)
    for model in paired.METHODS:
        folder=evaluation/f"{model}_42_clean"
        attempt=folder/"attempt_test"
        attempt.mkdir(parents=True)
        data, summary_rows = [], []
        for horizon in paired.HORIZONS:
            by_scene = {}
            for scene, token in anchors:
                if horizon == 10:
                    tp,fp,fn,tn = 0,0,0,9
                elif token=="a1":
                    tp,fp,fn,tn = (3,1,1,5) if model=="M1" else (2,1,2,5)
                else:
                    tp,fp,fn,tn = 1,0,0,9
                for domain, counts in (("known_occ",(tp,fp,fn)), ("known_free",(tn,fn,fp))):
                    t,p,n=counts
                    data.append(dict(method=model,seed=42,scene=scene,anchor=token,keyframe=1,complete=1,
                        task="future",sweep_offset=horizon,elapsed_seconds=horizon*.05,domain=domain,
                        evaluated_cells=tp+fp+fn+tn,tp=t,fp=p,fn=n,iou=t/sum(counts) if sum(counts) else ""))
                    # Use the native integer timestamp difference -> float conversion.
                    data[-1]["elapsed_seconds"] = horizon*50000/1e6
                for s in (scene,"ALL"):
                    prev=by_scene.setdefault(s,[0,0,0,0])
                    for i, val in enumerate((tp,fp,fn,1)):
                        prev[i]+=val
            for scene,(t,p,n,frames) in by_scene.items():
                summary_rows.append(dict(scene=scene,task="future",sweep_offset=horizon,domain="known_occ",
                                   frames=frames,tp=t,fp=p,fn=n,iou=t/(t+p+n) if t+p+n else None))
        paired.write_csv(attempt/"frames.csv",data,data[0])
        save(attempt/"summary.json", dict(method=model,split="val",intervention="clean",seed=42,
             frames=3,threshold=.5,weight_sha256=freeze["candidates"][model]["42"],
             time_ms={"both_heads_with_transfer":{"mean":4,"p50":3,"p95":8},
                      "raw_or_cached_input_to_both_heads":{"mean":7,"p50":6,"p95":13}},
             raw_frame_csv_sha256=paired.sha(attempt/"frames.csv"),rows=summary_rows))
        save(folder/"complete.json",dict(proof=paired.sha(frozen),attempt=attempt.name,
             sha256={n:paired.sha(attempt/n) for n in ("frames.csv","summary.json")}))
    return evaluation, manifest


def test_protocol_count_pooling_ranks_and_undefined(tmp_path):
    e,m=make_input(tmp_path)
    output=tmp_path/"comparison"
    result=paired.compare(e,m,output,42)
    assert result["best_epoch"]=={"M1":2,"T1":1}
    assert result["best_sha256"]=={"M1":"a"*64,"T1":"b"*64}
    assert (result["windows"],result["scenes"])==(3,3)
    total=read_csv(output/"horizons.csv")
    assert float(total[0]["M1_iou"])==pytest.approx(5/7)
    assert float(total[0]["T1_iou"])==pytest.approx(4/7)
    assert float(total[0]["T1_minus_M1_pp"])==pytest.approx(-100/7)
    assert total[-1]["M1_iou"]==total[-1]["T1_minus_M1_pp"]==""
    per_scene=read_csv(output/"scenes.csv")
    assert len(per_scene)==9 and per_scene[-1]["windows"]=="0"
    failures=read_csv(output/"failure_cases.csv")
    assert [(r["anchor"],r["sweep_offset"]) for r in failures if r["rule"]=="T1_regression"]==[("a1","2"),("a1","6")]
    assert len(read_csv(output/"windows.csv"))==9
    report=(output/"report.md").read_text(encoding="utf8")
    assert "a1" in report and "../evaluation/M1_42_clean/attempt_test/frames.csv" in report
    assert "|T1|3.000|8.000|6.000|13.000|" in report
    assert result["sources"]["M1"]["time_ms"]["both_heads_with_transfer"]["mean"]==4
    with pytest.raises(FileExistsError):
        paired.compare(e,m,output,42)


@pytest.mark.parametrize("error",["mixed_seed","missing","duplicate","target_time","inconsistent_union","invalid_elapsed","reported_iou"])
def test_invalid_window_rows_rejected(tmp_path,error):
    e,m=make_input(tmp_path)
    _,expected=paired.roster(m,paired.load(e/"frozen_candidates.json"))
    data=read_csv(e/"M1_42_clean/attempt_test/frames.csv")
    if error=="mixed_seed":
        data[0]["seed"]=99
    elif error=="missing":
        data.pop()
    elif error=="duplicate":
        data.append(data[0])
    elif error=="target_time":
        data[0]["sweep_offset"]=10
    elif error=="invalid_elapsed":
        data[0]["elapsed_seconds"]="nan"
    elif error=="reported_iou":
        data[0]["iou"]=0
    else:
        data[0]["evaluated_cells"]=72
    path=tmp_path/"bad.csv"
    paired.write_csv(path,data,data[0])
    with pytest.raises(ValueError):
        paired.frame_counts(path,"M1",42,expected)


@pytest.mark.parametrize("change",["freeze","wrong_weight","wrong_split","score_bytes","wrong_scene_count","changed_manifest"])
def test_mixed_or_invalid_source_receipts(tmp_path, change):
    e,m=make_input(tmp_path)
    attempt=e/"T1_42_clean/attempt_test"
    marker=attempt.parent/"complete.json"
    r=paired.load(marker)
    if change=="freeze":
        r["proof"]="bad"
    elif change=="changed_manifest":
        (m/"inputs.jsonl").write_bytes((m/"inputs.jsonl").read_bytes()+b" ")
    elif change=="score_bytes":
        (attempt/"frames.csv").write_bytes(b"broken")
    else:
        path=attempt/"summary.json"
        stats=paired.load(path)
        if change=="wrong_weight":
            stats["weight_sha256"]="a"*64
        elif change=="wrong_scene_count":
            stats["rows"][0]["tp"]+=1
        else:
            stats["split"]="dev"
        save(path,stats)
        r["sha256"]["summary.json"]=paired.sha(path)
    save(marker,r)
    with pytest.raises(ValueError):
        paired.compare(e,m,tmp_path/"result",42)
    assert not (tmp_path/"result").exists()


def test_ref_positive_and_negative_counts_must_match():
    with pytest.raises(ValueError,match="reference"):
        paired.pair(paired.Counts(1,1,0,10),paired.Counts(1,0,1,10))
    a,b=paired.Counts(3,0,0,12),paired.Counts(1,5,2,12)
    assert paired.pair(a,b)["T1_iou"]==pytest.approx(1/8)


@pytest.mark.parametrize("value", [None, True, "10", float("nan"), float("inf"), -0.01, 1, 14])
def test_native_latency_must_be_finite_and_ordered(value):
    t={"both_heads_with_transfer":{"mean":4,"p50":3,"p95":value},
       "raw_or_cached_input_to_both_heads":{"mean":7,"p50":6,"p95":13}}
    with pytest.raises(ValueError,match="latency"):
        paired.official_latency({"time_ms":t})
