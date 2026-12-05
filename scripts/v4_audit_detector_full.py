"""Review the full frozen cross-talk sweep, including reused and fresh predictions (WSL CPU)."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from v4_audit_detector import (annotation_difference, archive, audit_confusions, load_annotations,
                               require, rows, sha, write_rows)


METHODS = ("no_processing", "sor", "ror", "range_fill")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("r2","reference","output"):
        parser.add_argument("--"+arg, required=True, type=Path)
    args = parser.parse_args()
    prior, run, scores = (args.r2/s for s in ("run","full_run","full_scores"))
    pre = json.loads((args.r2/"full_freeze/receipt.json").read_text(encoding="utf-8-sig"))
    freeze = archive(run/"freeze.json")
    reg = archive(prior/"freeze.json")
    old = archive(args.reference/"freeze.json")
    native = archive(scores/"receipt.json")
    require(not pre["prior_ap_files_present"] and pre["utc"] == freeze["preregistration_utc"], "registration")
    for filename,value in freeze["model_files"].items():
        require(value == reg["model_files"][filename] == old["files"][filename] == sha(Path(filename)),
                f"change in frozen model/split {filename}")
    require(freeze["reuse_120_source_sha256"]==sha(prior/"freeze.json"), "120-frame receipt")
    require(sha(run/"manifest.csv")==freeze["manifest_sha256"], "manifest hash")
    split, = [Path(k) for k in freeze["model_files"] if k.endswith("/val.txt")]
    ids = split.read_text().splitlines()
    require(len(ids) == len(set(ids)) == 3769 and ids == freeze["all_ids"], "authoritative split")
    require(ids == (args.reference/"frame_ids.txt").read_text().splitlines(), "v3.5 frame IDs")
    source = list(rows(run/"manifest.csv"))
    require(ids == [r["frame"] for r in source], "manifest ID order")
    checked_external = args.reference.parent.parent/"object_transfer/verified.csv"
    historical = {(r["id"],r["kind"]):r["sha256"] for r in rows(checked_external)}
    require(len(historical) == 15076, "historical input file count")
    for r in source:
        require(all(historical[r["frame"],kind] == r[kind+"_sha256"] for kind in (
            "velodyne","calib","image_2","label_2")), f"manifest input hash {r['frame']}")
    ref_ids = reg["all_ids"]
    require(ref_ids == [ids[i*len(ids)//120] for i in range(120)], "reused preliminary sample IDs")
    new_ids = set(ids) - set(ref_ids)
    for subdir, ext in (("per_frame","*.pkl"),("lineage","*.npz")):
        require({p.stem for p in (run/subdir).glob(ext)} == new_ids, f"fresh {subdir} keys")
    fresh = list(rows(run/"fresh_frames.csv"))
    fresh_map = {(r["frame"],r["method"]):r for r in fresh}
    require(len(fresh)==len(fresh_map)==14596 and set(fresh_map)=={(s,m) for s in new_ids for m in METHODS},
            "fresh coverage")
    require(all(r["condition"]=="cross_talk" and r["status"]=="ok" for r in fresh), "fresh failure")
    checks = []
    spots = [ids[i] for i in (0,1,len(ids)//2,len(ids)//2+1,len(ids)-1)]
    train = Path(old["training_dir"])
    clean_sha = sha(args.reference/"det_annos.pkl")
    require(clean_sha == freeze["clean_sha256"] == sha(run/"clean_no_processing.pkl"), "clean bytes")
    qualified = {}
    for stem in ids:
        for j,line in enumerate((train/"label_2"/(stem+".txt")).read_text().splitlines()):
            f = line.split()
            if (f[0] in ("Car","Pedestrian","Cyclist") and float(f[1])<=.3 and int(f[2])<=1
                    and float(f[7])-float(f[5])>25):
                qualified[stem,j] = f[0]
    check_hashes = 0
    for stem in spots:
        for kind,suffix in (("velodyne",".bin"),("image_2",".png"),("calib",".txt"),("label_2",".txt")):
            require(sha(train/kind/(stem+suffix)) == historical[stem,kind], f"spot source {stem}/{kind}")
            check_hashes += 1
        if stem in new_ids:
            n = (train/"velodyne"/(stem+".bin")).stat().st_size // 16
            with np.load(run/"lineage"/(stem+".npz"), allow_pickle=False) as z:
                require(int(z["seed"])==20261201+int(stem) and int(z["raw_count"])==n, "case seed")
                require(len(z["changed_rows"])==int(n*.006)
                        and np.isfinite(z["changed_xyzi"]).all() and not len(z["added_indices"])
                        and not len(z["deleted_indices"]), "case corruption lineage")
                for method in METHODS:
                    keep = np.unpackbits(z[method+"_keep_little"], bitorder="little", count=n)
                    synthetic = z[method+"_generated_xyzi"]
                    require(keep.sum()+len(synthetic)==int(fresh_map[stem,method]["output_points"])
                            and len(synthetic)==int(fresh_map[stem,method]["generated"]), "case recovery lineage")
    groups = [("clean","no_processing")]+[("cross_talk",m) for m in METHODS]
    fields = {}
    reused_exact = 0
    for cond,m in groups:
        key = f"{cond}_{m}"
        infile = run/(key+".pkl")
        require(sha(infile) == native["exported_sha256"][key], f"scoring input {key}")
        annos = load_annotations(infile)
        require([a["frame_id"] for a in annos]==ids, "frame order "+key)
        lookup = {}
        if cond=="cross_talk":
            prev = prior/(key+".pkl")
            require(sha(prev)==freeze["reuse_branch_sha256"][m], "previous predictions changed "+key)
            lookup = {a["frame_id"]:a for a in load_annotations(prev)}
        for stem,a in zip(ids,annos,strict=True):
            fields[stem,cond,m] = a["name"],a["score"]
            if stem in lookup:
                numeric, bits = annotation_difference(a,lookup[stem])
                require(not numeric and not bits, f"changed reused output {stem}/{m}")
                reused_exact += 1
            if stem in spots:
                if cond == "clean":
                    baseline = load_annotations(args.reference/"per_frame"/(stem+".pkl"))
                elif stem in new_ids:
                    baseline = load_annotations(run/"per_frame"/(stem+".pkl"))[m]
                else:
                    baseline = load_annotations(prior/"observations"/stem/"predictions.pkl")[key]
                numeric, bits = annotation_difference(a,baseline)
                require(not numeric and not bits, f"case annotation mismatch {stem}/{key}")
                checks.append(dict(frame=stem,condition=cond,method=m,boxes=len(a["score"]),
                                   origin="v35" if cond=="clean" else ("fresh" if stem in new_ids else "v4_subset"),
                                   numerical_diffs=0,byte_diffs=0))
    classes, op = audit_confusions(scores,ids,groups,fields,qualified)
    args.output.mkdir(parents=True,exist_ok=False)
    write_rows(args.output/"sample.csv",checks)
    write_rows(args.output/"operating_points.csv",op)
    receipt = dict(frames=len(ids),frame_method_predictions=len(fields),fresh_keys=len(fresh),
                   reused_cross_talk_checks=reused_exact,clean_full_pickle_exact=True,validation_source_hash_entries=len(historical),
                   spot_source_rehashes=check_hashes,spot_frame_indices=[0,1,1884,1885,3768],spot_ledger_branches=len(checks),
                   fixed_point_frame_class_ledgers=len(classes),operating_points=len(op),metrics_recounted=2*len(op),
                   eligible_moderate_gt=dict(Counter(qualified.values())), ap_reimplementation=False,
                   preregistration_utc=pre["utc"], freeze_sha256=sha(run/"freeze.json"),
                   scope="Independent lineage, frozen data IDs and P/R recount from official match outputs. R0 authored separately.",
                   scorer_sha256=sha(Path(__file__)),argv=sys.argv)
    (args.output/"receipt.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")
    print(json.dumps(receipt),flush=True)


if __name__=="__main__":
    main()
