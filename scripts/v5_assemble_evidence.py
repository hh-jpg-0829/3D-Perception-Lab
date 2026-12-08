"""Assemble and verify portable V5 evidence, without reading sensor data, GT or checkpoints.

Run 'pack --help' for the role directories. 'supplement' adds local reports and test logs
to a previously verified package in a NEW archive. SHA-256 values are for exact bytes.
All commands use only the standard library; no GPU, devkit or network is needed.
"""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import tarfile
import tempfile


LIMIT = 50_000_000  # decimal MB, strict
FILE_LIMIT = 20_000_000
UNPACK_LIMIT = 250_000_000
MANIFEST = "evidence_manifest.json"
ARMS = ("Clean", "Dropout", "Static-Comp", "Gated-Radar-Vel-Comp", "Radar-Shuffle-Ctrl")
SOURCES = ("archive_members", "smoke_manifest", "verify_smoke_raw", "centerpoint_smoke", "fullval_clean",
           "fullval_continue", "score_fullval", "repeatability", "determinism_probe", "pilot_manifest",
           "paired_inputs", "paired_detector", "paired_scores", "score_sector", "result_figures", "assemble_evidence")
SCRIPTS = {"v5_" + s + ".py" for s in SOURCES} | {"benchmark_tensorrt_v5.py","v5_stage2_runner.sh"}
TESTS = {"test_v5_" + s + ".py" for s in (*SOURCES, "tensorrt")}
FIGURES = {"main":"v5_fullval_radar_recovery_main.png", "cases":"v5_radar_qualitative_cases.png",
           "deployment":"v5_tensorrt_latency_accuracy.png"}
DEPLOY = {"export","build-fp32","build-fp16","timing-torch","timing-trt-fp32","timing-trt-fp16","timing-ort",
          "predict","score","compare-timing"}
METRICS = ("official/metrics_summary.json", "official/metrics_details.json", "official_eval.log")
ARM_FILES = (*METRICS, "export_receipt.json", "sector/sector_metrics.json", "sector/class_thresholds.csv",
             "sector/scene_metrics.csv", "sector_eval.log")
TABLES = ("paired_results.csv","class_metrics.csv","paired_deltas.csv","scene_comparisons.csv")
SMOKE = ("summary.json","frames.jsonl","config_resolved.json","pcdet_source_hashes.json","weight_audit.json",
         "smoke_predictions.json")
CANONICAL_PREDICTIONS_SHA = "4791ed43340f1bcaff1fc0b8a3170e57b3736258d3618625ab79b41e9cae8484"
SECRET = re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|"
                    rb"(?i:https?://[^/\s:@]+:[^@/\s]+@|[?&](?:token|access_token|signature|x-amz-signature)=[^&\s]+"
                    rb"|authorization:\s*(?:basic|bearer)\s+\S+|(?:password|api_key|secret_access_key)\s*[=:]\s*['\"]?[A-Za-z0-9/+_=-]{8,})")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)+"\n").encode()


def valid_member(name):
    """Positive allowlist for both archives we create and archives supplied to supplement."""
    parts = name.split("/")
    group, leaf = parts[0], parts[-1]
    if name in {MANIFEST, "package_status.json", "delivery_status.json", "README.md", "packer/v5_assemble_evidence.py",
                "data_receipts/summary.json", "data_receipts/materialization_report.json", "selected/clean_frames.json"}:
        return True
    if group=="source":
        return len(parts)==4 and parts[1].isdigit() and parts[2] in {"scripts","tests","flat"} and leaf in SCRIPTS|TESTS
    if group=="supplements":
        return len(parts)==2 and re.fullmatch("[0-9a-f]{64}\\.json",leaf)
    if group=="log":
        return len(parts)==2 and re.fullmatch(r"[\w-]+\.log",leaf) and not re.search("secret|credential|private|password|token|cookie",leaf,re.I)
    if group=="report":
        return len(parts)==2 and re.fullmatch(r"[vV]5_[\w-]+\.md",leaf)
    if group=="config":
        return len(parts)==2 and leaf in {"cbgs_dyn_pp_centerpoint.yaml","nuscenes_dataset.yaml","numeric_limits.json"}
    if group=="canonical_smoke":
        return len(parts)==2 and leaf in SMOKE
    if group=="canonical_inputs":
        return len(parts)==2 and leaf in {"smoke_anchors.csv","smoke_sweeps.csv","raw_files.csv"}
    if group=="determinism":
        return (name=="determinism/det100_job.sh" or len(parts)==3 and
                ((parts[1] in {"det100_a","det100_b"} and leaf in SMOKE) or
                 (parts[1]=="det100_repro" and leaf in {"summary.json","frames.csv","input_hashes.csv","boxes.csv"}) or
                 (parts[1]=="layer_deterministic_diff" and leaf in {"summary.json","differences.json"})))
    if group=="selected":
        return len(parts)==3 and re.fullmatch("scene-[0-9]{4}",parts[1]) and leaf=="receipt.json"
    if group in {"clean_inference","pilot_inference","full_inference"}:
        return len(parts)==2 and leaf in {"lock.json","summary.json","selected_frame_summaries.json"}
    if group=="clean_score":
        return "/".join(parts[1:]) in {"clean_metrics.json",*METRICS}
    if group=="pilot_manifest":
        return len(parts)==2 and leaf in {"manifest.json","front_alignment.csv","radar_frame_counts.csv","pilot_ranking.csv"}
    if group in {"pilot_scores","full_scores"}:
        return (len(parts)==2 and leaf in {"score_summary.json","score_lock.json","pilot_controls.json",*TABLES}
                or len(parts)>=4 and parts[1]=="arms" and parts[2] in (*ARMS,"NN-1.5m") and
                "/".join(parts[3:]) in {"receipt.json",*ARM_FILES})
    if group=="figures":
        return len(parts)==3 and parts[1] in FIGURES and leaf in {"figure_data.json","figure_status.json",FIGURES[parts[1]]}
    if group=="deployment" and len(parts)>=3 and parts[1] in DEPLOY:
        return (len(parts)==3 and leaf in {"receipt.json","subset.json","dense_timing.csv","end_to_end_timing.csv","shared_bev.csv"}
                or len(parts)==3 and parts[1]=="export" and leaf=="acceptance_protocol.json"
                or len(parts)==3 and parts[1]=="predict" and leaf in
                   {"trt_fp16_numerics.csv","trt_fp32_numerics.csv","ort_cuda_numerics.csv","numerical_csv_binding.json"}
                or len(parts)==4 and parts[1]=="score" and parts[2] in {"pytorch_fp32","trt_fp32","trt_fp16","ort_cuda"}
                and leaf=="metrics_summary.json")
    return False


def safe_path(root, name):
    parts = name.split("/")
    check(all(p not in ("", ".", "..") and "\\" not in p and ":" not in p for p in parts),
          f"Invalid relative evidence name: {name}")
    root = root.resolve(strict=True)
    path = root.joinpath(*parts)
    check(not any(p.is_symlink() for p in (path, *path.parents) if p == root or root in p.parents)
          and path.resolve().is_relative_to(root), f"Symlink in evidence path: {name}")
    return path


def check_content(name, data):
    if name.endswith(".png"):
        check(data.startswith(b"\x89PNG\r\n\x1a\n"), "Invalid PNG signature")
    else:
        check(b"\0" not in data and not SECRET.search(data), f"Unshareable binary or credential in {name}")
        data.decode("utf-8-sig")


def source_bytes(path):
    check(path.is_file() and not path.is_symlink() and path.stat().st_size <= FILE_LIMIT,
          f"Missing, linked or oversized evidence: {path.name}")
    data = path.read_bytes()
    check_content(path.name,data)
    return data


class Package:
    def __init__(self):
        self.files = {}
        self.total = 0

    def put(self, name, data, expected=None):
        check(valid_member(name) and name != MANIFEST and name not in self.files and len(data) <= FILE_LIMIT,
              f"Duplicate, reserved or oversized member: {name}")
        check(not expected or digest(data) == expected, f"Receipt checksum mismatch: {name}")
        self.total += len(data)
        check(self.total <= UNPACK_LIMIT, "Evidence exceeds uncompressed limit")
        self.files[name] = data

    def take(self, root, prefix, name, expected=None):
        data = source_bytes(safe_path(root, name))
        self.put(prefix+"/"+name, data, expected)
        return data

    def read(self, root, prefix, name, expected=None):
        return json.loads(self.take(root, prefix, name, expected))

    def write(self, out):
        check(out.name.endswith(".tar.gz"), "Expected a new .tar.gz output")
        if out.exists():
            raise FileExistsError(out)
        manifest = {k:{"bytes":len(v),"sha256":digest(v)} for k,v in sorted(self.files.items())}
        descriptors = json_bytes(dict(format="v5-portable-evidence-1",files=manifest))
        with tempfile.NamedTemporaryFile(dir=out.parent, delete=False, prefix=".v5-pack-") as f:
            tmp = Path(f.name)
        try:
            with tmp.open("wb") as raw, gzip.GzipFile(fileobj=raw,filename="",mode="wb",mtime=0,compresslevel=6) as gz:
                with tarfile.open(fileobj=gz,mode="w|") as tar:
                    for name,data in sorted({**self.files, MANIFEST:descriptors}.items()):
                        info = tarfile.TarInfo(name)
                        info.size = len(data)
                        tar.addfile(info,io.BytesIO(data))
            measured = verify(tmp)[1]
            if os.name == "nt":
                os.rename(tmp, out)  # Same-directory exclusive publication on Windows.
            else:
                os.link(tmp, out)
            return measured
        finally:
            tmp.unlink(missing_ok=True)


def verify(archive):
    check(archive.is_file() and not archive.is_symlink() and 0 < archive.stat().st_size < LIMIT,
          "Archive must be smaller than 50,000,000 bytes")
    p = Package()
    manifest = None
    with tarfile.open(archive,"r|gz") as tar:
        for member in tar:
            name = member.name
            check(member.isfile() and not member.issparse() and len(name)<250 and member.size<=FILE_LIMIT and
                  all(re.fullmatch(r"[\w.\-]+",s) and s not in (".","..") for s in name.split("/")),
                  f"Unexpected archive member: {name}")
            body = tar.extractfile(member).read()
            if name == MANIFEST:
                check(manifest is None, "Duplicate manifest")
                manifest = json.loads(body)
            else:
                check_content(name,body)
                p.put(name,body)
    expected = {k:dict(bytes=len(v),sha256=digest(v)) for k,v in p.files.items()}
    check(manifest == dict(format="v5-portable-evidence-1", files=expected) and "package_status.json" in p.files,
          "Manifest and actual evidence differ")
    with archive.open("rb") as stream:
        checksum = hashlib.file_digest(stream,"sha256").hexdigest()
    return p, dict(bytes=archive.stat().st_size,sha256=checksum,members=len(expected)+1)


def materialization(root, expected):
    names = ["v1.0-trainval_meta.csv", *(f"v1.0-trainval{i:02}_blobs.csv" for i in range(1,11))]
    records = {}
    sensor_files = set()
    for name in names:
        path = safe_path(root,name)
        with path.open("rb") as f:
            h = hashlib.file_digest(f,"sha256").hexdigest()
        check(expected is None or expected.get(name) == h, f"Changed data receipt: {name}")
        counts, sizes = Counter(), Counter()
        with path.open(encoding="utf-8-sig",newline="") as f:
            reader = csv.DictReader(f)
            check(reader.fieldnames == ["relative_filename","bytes","sha256","status"],
                  f"Wrong materialization CSV header: {name}")
            for r in reader:
                size = int(r["bytes"])
                check(size>0 and r["status"]=="WRITTEN" and re.fullmatch(r"[0-9a-f]{64}",r["sha256"]),
                      f"Unwritten or invalid data receipt row: {name}")
                if name.endswith("_blobs.csv"):
                    member = r["relative_filename"]
                    check(member and member not in sensor_files,f"Duplicate or missing sensor file in {name}")
                    sensor_files.add(member)
                counts[r["status"]] += 1
                sizes[r["status"]] += size
        if not counts:
            check(name.endswith("_blobs.csv") and expected is not None,
                  f"Empty metadata or unpinned materialization receipt: {name}")
        records[name] = dict(sha256=h,rows_by_status=dict(counts),member_bytes_by_status=dict(sizes))
    summary_path = safe_path(root,"summary.json")
    if expected is not None or summary_path.exists():
        raw = source_bytes(summary_path)
        summary = json.loads(raw)
        check(summary["required"] == summary["raw_written"] == len(sensor_files)
              and all(summary[k] == 0 for k in ("missing_in_archives","missing_from_disk","smoke_missing")),
              "Materialization sensor totals or missing counts differ")
        reports = [summary["metadata"], *summary["blobs"]]
        sources = {r["source"]:r for r in reports}
        wanted = {name[:-4]+".tgz" for name in records}
        check(len(reports) == len(sources) and set(sources) == wanted
              and summary["metadata"]["source"] == "v1.0-trainval_meta.tgz", "Materialization archive roster differs")
        for name,r in records.items():
            proof = sources[name[:-4]+".tgz"]
            check(proof["capacity_skips"] == 0 and proof["saved"] == sum(r["rows_by_status"].values())
                  and proof["bytes"] == sum(r["member_bytes_by_status"].values()),
                  f"Source counts, bytes or capacity skips differ: {name}")
            r["corroborated_archive"] = proof["source"]
            r["materialization_summary_sha256"] = digest(raw)
    return records


def selected_clean(p, root, summary):
    # Span the reused/fresh boundary as well as the last scene. Selection is independent of scores.
    scenes = sorted(summary["scene_sha256"])
    samples = []
    for scene in dict.fromkeys([scenes[0],scenes[min(2,len(scenes)-1)],scenes[-1]]):
        check(re.fullmatch("scene-[0-9]{4}",scene),"Invalid scene name")
        folder = safe_path(root,"scenes/"+scene)
        receipt = p.read(folder,"selected/"+scene,"receipt.json")
        path = safe_path(folder,"frames.jsonl.gz")
        with path.open("rb") as f:
            h = hashlib.file_digest(f,"sha256").hexdigest()
        check(h == summary["scene_sha256"][scene] == receipt["sha256"]
              and receipt["lock_sha256"] == summary["lock_sha256"],"Selected Clean shard changed")
        with gzip.open(path,"rt",encoding="utf8") as f:
            check(json.loads(next(f)) == {"lock_sha256":summary["lock_sha256"],"scene":scene},
                  "Selected Clean header differs")
            previous = None
            for line in f:
                rec = json.loads(line)
                if rec["origin"] == previous:
                    continue
                frame, boxes = rec["frame"], rec["predictions"]
                previous = rec["origin"]
                check(len(boxes)==frame["boxes"] and all(b["sample_token"]==frame["sample_token"] for b in boxes),
                      "Selected Clean box ledger differs")
                samples.append(dict(scene=scene, origin=previous, frame=frame,
                                    classes=dict(Counter(b["detection_name"] for b in boxes)),
                                    predictions_sha256=digest(json.dumps(boxes,sort_keys=True,separators=(",",":")).encode())))
    p.put("selected/clean_frames.json", json_bytes(samples))


def scores(p, scope, run, folder, pilot_digest):
    label = scope+"_scores"
    summary = p.read(run,scope+"_inference","summary.json")
    p.take(run,scope+"_inference","lock.json",summary["lock_sha256"])
    score = p.read(folder,label,"score_summary.json")
    lock = p.read(folder,label,"score_lock.json",score["score_lock_sha256"])
    check(score["status"]=="scored" and score["scope"]==scope and score["frames"]==summary["completed"]
          and scope==summary["scope"] and lock["paired_summary_sha256"]==digest(p.files[scope+"_inference/summary.json"])
          and lock["paired_lock_sha256"]==summary["lock_sha256"] and lock["pilot_manifest_sha256"]==pilot_digest,
          "Score and inference receipts differ")
    check(summary["status"]=="completed" and summary["failed_frames"]==summary["unattempted"]==0
          and len(summary["scene_sha256"])==score["scenes"]==(150 if scope=="full" else 30)
          and (scope!="full" or score["frames"]==6019),"Incomplete score coverage")
    arms = (*ARMS,"NN-1.5m") if scope=="pilot" else ARMS
    check(set(score["arm_receipt_sha256"])==set(arms) and summary["arms"]==list(arms),"Wrong arms in score bundle")
    ordered=sorted(summary["scene_sha256"])
    examples=[]
    for scene in dict.fromkeys((ordered[0],ordered[len(ordered)//2],ordered[-1])):
        check(re.fullmatch("scene-[0-9]{4}",scene),"Invalid paired scene name")
        d=safe_path(run,"scenes/"+scene)
        scene_bytes=source_bytes(safe_path(d,"receipt.json"))
        check(digest(scene_bytes)==summary["scene_sha256"][scene],"Paired scene receipt mismatch")
        receipt=json.loads(scene_bytes)
        token=receipt["sample_tokens"][len(receipt["sample_tokens"])//2]
        blob=safe_path(d,"frames.jsonl.gz")
        with blob.open("rb") as f:
            check(hashlib.file_digest(f,"sha256").hexdigest()==receipt["files"]["frames.jsonl.gz"],"Changed paired audit shard")
        with gzip.open(blob,"rt",encoding="utf8") as f:
            frame=next(r for r in map(json.loads,f) if r["sample_token"]==token)
        examples.append(dict(scene=scene, sample_token=token, source_shard_sha256=receipt["files"]["frames.jsonl.gz"],
                             lineage_npz_sha256=receipt["files"]["lineage/"+token+".npz"], audit_frame=frame))
    p.put(scope+"_inference/selected_frame_summaries.json",json_bytes(examples))
    for t in TABLES:
        p.take(folder,label,t,score["table_sha256"][t])
    for arm in arms:
        d = safe_path(folder,"arms/"+arm)
        prefix = label+"/arms/"+arm
        r = p.read(d,prefix,"receipt.json",score["arm_receipt_sha256"][arm])
        check(r["score_lock_sha256"]==score["score_lock_sha256"] and r["arm"]==arm, "Wrong arm score receipt")
        for name in ARM_FILES:
            p.take(d,prefix,name,r["files"][name])
    if scope=="pilot":
        pilot=p.read(folder,label,"pilot_controls.json")
        check(pilot["score_summary_sha256"]==digest(p.files[label+"/score_summary.json"])
              and pilot["pilot_manifest_sha256"]==pilot_digest,"Pilot approval belongs to another score")
    return dict(frames=score["frames"],scenes=score["scenes"],status=score["status"])


def role_paths(values, allowed):
    paths = {}
    for v in values:
        role, sep, directory = v.partition("=")
        check(sep and directory and role in allowed and role not in paths, f"Invalid or duplicate role: {role}")
        paths[role] = Path(directory)
    return paths


def extra(p, args):
    for flag in ("log","report"):
        for path in getattr(args,flag):
            name = path.name
            pattern = r"[\w-]+\.log" if flag=="log" else r"(?:v5_[\w-]+|V5_[\w-]+)\.md"
            check(re.fullmatch(pattern,name) and not re.search("secret|credential|private|password|token|cookie",name,re.I),
                  f"Disallowed {flag} filename")
            p.take(path.parent,flag,name)


def bind_numerical_csv(p, directory, rec, export_dir=None):
    prefix = "deployment/predict"
    roster = json.loads(p.files[prefix+"/subset.json"])
    identity = json.dumps(roster,separators=(",",":"),sort_keys=True,allow_nan=False).encode()
    check(digest(identity)==rec["subset_sha256"],"Changed numerical comparison subset")
    tokens = [t for scene in sorted(roster) for t in roster[scene]]
    check(len(set(tokens))==len(tokens)==rec["frames"],"Numerical comparison frame count differs")
    heads = [f"head{h}_{k}" for h in range(6) for k in ("hm","center","center_z","dim","rot","vel")]
    elements = {}
    if export_dir is not None:
        data = source_bytes(safe_path(export_dir,"receipt.json"))
        check(digest(data)==rec["export_receipt_sha256"],"Numerical comparison export receipt differs")
        export = json.loads(data)
        check(export["output_names"]==heads and export["protocol_sha256"]==rec["protocol_sha256"],
              "Different dense output heads or pre-registered protocol")
        elements = dict(zip(heads,map(math.prod,export["output_shapes"]),strict=True))
    backends = rec["raw_head_differences"]
    check({"trt_fp32","trt_fp16"} <= set(backends) <= {"trt_fp32","trt_fp16","ort_cuda"},
          "Missing or unknown numerical comparison backend")
    binding = dict(predict_receipt_sha256=digest(p.files[prefix+"/receipt.json"]),files={},
                   provenance="CSV digests measured during packaging. Recomputed aggregates are checked against the inference receipt.")
    fields = ["sample_token","output","elements","max_abs","sum_abs","dot","norm_a2","norm_b2"]
    for backend, observed in backends.items():
        name = backend+"_numerics.csv"
        data = p.take(directory,prefix,name)
        reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"),newline=""))
        check(reader.fieldnames==fields,"Unexpected numerical CSV columns")
        n = 0
        maximum = 0.
        # Each list has one scalar per sample/head, enabling the same sum implementation as the runner.
        absolute, dot, norm_a, norm_b = [], [], [], []
        for i,(token,head) in enumerate((t,h) for t in tokens for h in heads):
            row = next(reader,None)
            check(row and (row["sample_token"],row["output"])==(token,head),
                  f"Invalid sample/head at numerical CSV row {i+1}")
            count = int(row["elements"])
            m,s,d,a,b = (float(row[k]) for k in fields[3:])
            check(count>0 and count==elements.get(head,count) and all(map(math.isfinite,(m,s,d,a,b)))
                  and min(m,s,a,b)>=0,"Invalid numerical CSV moments")
            n += count
            maximum = max(m,maximum)
            absolute.append(s)
            dot.append(d)
            norm_a.append(a)
            norm_b.append(b)
        check(next(reader,None) is None,"Unexpected additional numerical CSV row")
        scale = math.sqrt(sum(norm_a)*sum(norm_b))
        reduced = dict(elements=n,max_abs=maximum,mean_abs=sum(absolute)/n,cosine=sum(dot)/scale if scale else None)
        check(set(reduced)==set(observed) and n==observed["elements"] and
              all((v is None and observed[k] is None) or
                  (v is not None and observed[k] is not None and math.isclose(v,observed[k],rel_tol=1e-11,abs_tol=1e-15))
                  for k,v in reduced.items() if k!="elements"),f"CSV differs from {backend} inference receipt metrics")
        binding["files"][name]=dict(sha256=digest(data),bytes=len(data),rows=len(tokens)*len(heads),recomputed=reduced)
    p.put(prefix+"/numerical_csv_binding.json",json_bytes(binding))


def finalize(p):
    state=json.loads(p.files["package_status.json"])
    check(state["phase"] in {"full","final"} and state.get("full",{}).get("frames")==6019 and
          all(state["deployment"].get(k)=="completed" for k in DEPLOY-{"timing-ort"}) and
          all(state["figures"].get(k)=="rendered" for k in FIGURES),"Final requires complete deployment and three figures")
    check("report/v5_nuscenes_fullval_radar_benchmark.md" in p.files and
          any(n.startswith("log/") and re.search(rb"\b\d+ passed\b",v) for n,v in p.files.items()),
          "Final requires the project report and actual pytest result log")
    p.put("delivery_status.json",json_bytes(dict(scope="full V5 evidence", archive_assembly="complete",
          model_equivalence="See deployment/score/receipt.json for measured tolerances",
          independent_review=state["independent_review"], user_acceptance=state["user_acceptance"])))


def pack(args):
    p = Package()
    p.take(Path(__file__).resolve().parent,"packer","v5_assemble_evidence.py")
    for i, root in enumerate(args.source):
        found = 0
        for base, names, sub in [(root/"scripts", SCRIPTS, "scripts"),(root/"tests",TESTS,"tests"),
                                 (root,SCRIPTS|TESTS,"flat")]:
            for name in sorted(names):
                if (base/name).is_file():
                    p.take(base,f"source/{i:02}/{sub}",name)
                    found += 1
        check(found, f"No V5 source in directory {i}")
    for cfg in args.config:
        check(cfg.name in {"cbgs_dyn_pp_centerpoint.yaml","nuscenes_dataset.yaml","numeric_limits.json"},
              "Unknown configuration filename")
        p.take(cfg.parent,"config",cfg.name)
    prefix = "canonical_smoke"
    for name in SMOKE:
        p.take(args.smoke,prefix,name)
    stock = json.loads(p.files[prefix+"/summary.json"])
    check(stock["status"]=="completed" and stock["completed"]==100 and stock["devkit_readback"]["sha256"]
          == digest(p.files[prefix+"/smoke_predictions.json"])==CANONICAL_PREDICTIONS_SHA,
          "Frozen 100 prediction receipt differs")
    rep = p.read(args.deterministic_root,"determinism","det100_repro/summary.json")
    for r, directory in (("reference","det100_a"),("candidate","det100_b")):
        for name in SMOKE:
            p.take(args.deterministic_root,"determinism",directory+"/"+name,rep[r+"_file_hashes"][name])
    for name in ("frames.csv","input_hashes.csv","boxes.csv"):
        p.take(args.deterministic_root,"determinism","det100_repro/"+name)
    layer = p.read(args.deterministic_root,"determinism","layer_deterministic_diff/summary.json")
    p.take(args.deterministic_root,"determinism","layer_deterministic_diff/differences.json")
    p.take(args.deterministic_root,"determinism","det100_job.sh")
    status = dict(phase=args.phase, smoke_boxes=stock["devkit_readback"]["boxes"], deterministic_frames_compared=rep["common_frames"],
                  deterministic_pair_pass=rep["all_compared_pass"], layer_diagnostic_pass=layer["passed"],
                  external_weights="Checkpoint and raw dataset stay on the experiment disk",
                  external_predictions="Full prediction shards and per-box match logs remain under their source receipts",
                  independent_review="pending",user_acceptance="pending")
    clean_lock = {}
    if args.clean_run:
        clean_lock = p.read(args.clean_run,"clean_inference","lock.json")
        pins=clean_lock["canonical_evidence_sha256"]
        for name,h in pins["smoke"].items():
            check(name in SMOKE and digest(p.files[prefix+"/"+name])==h,"Canonical smoke evidence differs")
        for directory,section in ((args.canonical or args.smoke.parent/"canonical_100","canonical"),
                                  (args.verified_inputs or args.smoke.parent/"verified_inputs_100","verified_inputs")):
            for name,h in pins[section].items():
                check(name in {"smoke_anchors.csv","smoke_sweeps.csv","raw_files.csv"},"Invalid canonical ledger")
                p.take(directory,"canonical_inputs",name,h)
        for fname,k in (("v5_fullval_continue.py","runner_sha256"),("v5_fullval_clean.py","strict_helper_sha256"),
                        ("v5_centerpoint_smoke.py","smoke_runner_sha256")):
            check(any(n.startswith("source/") and n.endswith("/"+fname) and digest(v)==clean_lock[k]
                      for n,v in p.files.items()),f"Missing exact frozen source: {fname}")
        if (args.clean_run/"summary.json").is_file():
            result = p.read(args.clean_run,"clean_inference","summary.json")
            check(result["lock_sha256"]==digest(p.files["clean_inference/lock.json"]) and
                  result["smoke_overlap"]["mode"]==clean_lock["mode"]=="reused_canonical_frozen_prefix"
                  and (result["completed"],result["fresh_frames"],result["reused_frozen_predictions"])==(6019,5919,100)
                  and result["smoke_overlap"]["frozen_predictions_sha256"]==stock["devkit_readback"]["sha256"],
                  "Canonical continuation source or frozen prefix mismatch")
            status["clean_provenance"]={k:result[k] for k in ("fresh_frames","reused_frozen_predictions","smoke_overlap","strict_repeatability")}
            selected_clean(p,args.clean_run,result)
    receipts = materialization(args.receipts,clean_lock.get("receipts_sha256"))
    p.put("data_receipts/summary.json",json_bytes(receipts))
    summary_hash = receipts["v1.0-trainval_meta.csv"].get("materialization_summary_sha256")
    if summary_hash:
        p.put("data_receipts/materialization_report.json",source_bytes(safe_path(args.receipts,"summary.json")),summary_hash)
    if args.clean_score:
        gate = p.read(args.clean_score,"clean_score","clean_metrics.json")
        if gate.get("status")=="scored":
            check("clean_inference/summary.json" in p.files and
                  gate["inference_summary_sha256"] == digest(p.files["clean_inference/summary.json"]),
                  "Unrelated Clean official score")
            for name in METRICS:
                p.take(args.clean_score,"clean_score",name)
        status["clean_gate"] = {k:gate[k] for k in ("status","admit_next_stage","official_fractions","signed_delta_pp","error") if k in gate}
    if args.phase != "stage0":
        check(status.get("clean_gate",{}).get("admit_next_stage"),"Pilot needs admitted official Clean")
        check(args.pilot_manifest and args.pilot_run and args.pilot_score,"Missing pilot artifacts")
        m=p.read(args.pilot_manifest.parent,"pilot_manifest",args.pilot_manifest.name)
        check(args.pilot_manifest.name=="manifest.json" and set(m["evidence_sha256"])==
              {"front_alignment.csv","radar_frame_counts.csv","pilot_ranking.csv"},"Wrong pilot evidence set")
        for name,h in m["evidence_sha256"].items():
            p.take(args.pilot_manifest.parent,"pilot_manifest",name,h)
        pilot_digest=digest(p.files["pilot_manifest/manifest.json"])
        status["pilot"]=scores(p,"pilot",args.pilot_run,args.pilot_score,pilot_digest)
        if args.phase in ("full","final"):
            check(args.full_run and args.full_score,"Missing full artifacts")
            status["full"]=scores(p,"full",args.full_run,args.full_score,pilot_digest)
    deployments=role_paths(args.deployment,DEPLOY)
    deployment_status={}
    for role, directory in deployments.items():
        label="deployment/"+role
        rec=p.read(directory,label,"receipt.json")
        check(rec["command"]==("benchmark" if role.startswith("timing-") else "build" if role.startswith("build-") else role),
              f"Wrong deployment command for {role}")
        if rec["status"]=="completed":
            check(digest(p.files["full_scores/score_summary.json"])==rec["paired_scores_sha256"] and
                  digest(p.files["full_scores/score_lock.json"])==rec["paired_score_lock_sha256"] and
                  digest(p.files["full_inference/summary.json"])==rec["paired_sha256"],
                  "Deployment belongs to another full-val score")
            backends={"timing-torch":"pytorch_fp32","timing-trt-fp32":"trt_fp32","timing-trt-fp16":"trt_fp16","timing-ort":"ort_cuda"}
            if role in backends:
                check(rec["backend"]==backends[role],"Wrong benchmark backend")
            if role.startswith("build-"):
                check(rec["precision"]==role[6:],"Wrong engine build precision")
        deployment_status[role]=rec["status"]
        for name in ("subset.json","dense_timing.csv","end_to_end_timing.csv","shared_bev.csv"):
            if (directory/name).is_file():
                p.take(directory,label,name)
        if role=="export" and rec.get("protocol_sha256"):
            p.take(directory,label,"acceptance_protocol.json",rec["protocol_sha256"])
        if role=="predict" and rec["status"]=="completed":
            bind_numerical_csv(p,directory,rec,deployments.get("export"))
        if role=="score":
            for backend in ("pytorch_fp32","trt_fp32","trt_fp16","ort_cuda"):
                name=backend+"/metrics_summary.json"
                if (directory/name).is_file():
                    p.take(directory,label,name)
    figures={}
    for role,directory in role_paths(args.figure,FIGURES).items():
        prefix="figures/"+role
        rec=p.read(directory,prefix,"figure_status.json")
        check(rec["command"]==role,"Wrong figure receipt role")
        figures[role]=rec["status"]
        if rec["status"]=="rendered":
            check(rec["figure"]==FIGURES[role],"Wrong figure in role")
            p.take(directory,prefix,rec["figure"],rec["sha256"])
            p.take(directory,prefix,"figure_data.json",rec["figure_data_sha256"])
    status["deployment"],status["figures"]=deployment_status,figures
    extra(p,args)
    p.put("package_status.json",json_bytes(status))
    if args.phase=="final":
        finalize(p)
    p.put("README.md", ("# V5 portable evidence\n\nThis archive covers "+args.phase+
          ". See package_status.json for measured coverage and unresolved stages. "
          "Stage 0 carries forward the canonical 100 predictions when the continuation receipt is present. "
          "The separate deterministic comparisons are under determinism/. "
          "Per-file sizes and SHA-256 values are in evidence_manifest.json. "
          "Full prediction shards, raw sensors, annotations, checkpoints and engines stay on the experiment disk. "
          "Run `python packer/v5_assemble_evidence.py verify ARCHIVE.tar.gz` to check its contents.\n").encode())
    return p.write(args.output)


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest="command",required=True)
    verify_cmd=sub.add_parser("verify")
    verify_cmd.add_argument("archive",type=Path)
    base=sub.add_parser("pack")
    base.add_argument("--phase",choices=("stage0","pilot","full","final"),required=True)
    base.add_argument("--source",type=Path,action="append",required=True,help="Frozen V5 flat directory or repo; repeatable")
    for name in ("smoke","deterministic-root","receipts","clean-run","clean-score","pilot-run","pilot-score",
                 "pilot-manifest","full-run","full-score","canonical","verified-inputs"):
        base.add_argument("--"+name,type=Path,required=name in ("smoke","deterministic-root","receipts"))
    base.add_argument("--config",action="append",type=Path,default=[])
    for option in ("deployment","figure"):
        base.add_argument("--"+option,action="append",default=[],metavar="ROLE=DIR")
    supp=sub.add_parser("supplement")
    supp.add_argument("--base",required=True,type=Path)
    supp.add_argument("--finalize",action="store_true",help="Complete a full cloud bundle with the local report and test log")
    for cmd in (base,supp):
        cmd.add_argument("--output",required=True,type=Path)
        for option in ("log","report"):
            cmd.add_argument("--"+option,type=Path,action="append",default=[])
    args=ap.parse_args(argv)
    if args.command=="verify":
        result=verify(args.archive)[1]
    elif args.command=="pack":
        result=pack(args)
    else:
        p,old=verify(args.base)
        extra(p,args)
        p.put("supplements/"+old["sha256"]+".json", json_bytes(old))
        if args.finalize:
            finalize(p)
        result=p.write(args.output)
    print(json.dumps(result,sort_keys=True))


if __name__=="__main__":
    main()
