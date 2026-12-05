#!/usr/bin/env bash
# E87 Stage 2. Launch only this file with Bash. Does not install packages or score the pilot.
# The first line of live output gives the resume directory. Interrupted attempts stay on disk.
set -Eeuo pipefail
umask 077

usage() {
    cat <<'USAGE'
Usage: bash v5_stage2_runner.sh [--print-commands|--help]

E87 defaults point to recheck_20261205_165140. V5_PHASE2_RUN sets a fresh or
previously initialized run directory. Leave it unset for a new timestamped run.
V5_RETRY, V5_SRC, V5_DEP, V5_REPO, V5_PYTHON, V5_TRT_OVERLAY, V5_TRT_LIB,
V5_DATA, V5_PAIRED, V5_SCORES, V5_SMOKE, V5_CKPT, V5_META_RECEIPT,
V5_BENCH, V5_FIGURES and V5_NUMERIC_LIMITS may override explicit inputs.
V5_SCORE_WAIT_SECONDS (default 14400), V5_OVERLAY_WAIT_SECONDS (default 900);
set to 0 for a single check. Run under the same E87 user/runtime as frozen Clean.
--print-commands prints the exact Python CLI arguments without touching disk or GPU.
USAGE
}

MODE=run
case "${1:-}" in
    --help|-h) usage; exit 0 ;;
    --print-commands) MODE=print ;;
    "") ;;
    *) usage >&2; exit 64 ;;
esac
(( $# <= 1 )) || { usage >&2; exit 64; }

RETRY=${V5_RETRY:-/root/autodl-tmp/outputs/v5_nuscenes_full_20261205_163701/recheck_20261205_165140}
SRC=${V5_SRC:-$RETRY/paired_source_release_1759/official_scoring_final/frontal_atan2_v1}
DEP=${V5_DEP:-$SRC/deployment_release}
REPO=${V5_REPO:-$RETRY/pcdet_src/OpenPCDet-2cb28fd7614331094f5f93f991535f5c3ca34e1a}
PY=${V5_PYTHON:-/tmp/v5_runtime_165140/bin/python}
OVERLAY=${V5_TRT_OVERLAY:-/tmp/v5_trt_overlay_20261205}
LIB=${V5_TRT_LIB:-$OVERLAY/tensorrt_libs}
DATA=${V5_DATA:-$RETRY/fullval_v1}
PAIRED=${V5_PAIRED:-$RETRY/paired_full_deterministic}
SCORES=${V5_SCORES:-$RETRY/paired_full_scores}
SMOKE=${V5_SMOKE:-$RETRY/frozen_100}
CKPT=${V5_CKPT:-$RETRY/cbgs_pp_centerpoint_nds6070.pth}
META_RECEIPT=${V5_META_RECEIPT:-$RETRY/receipts_v1/v1.0-trainval_meta.csv}
BENCH=${V5_BENCH:-$DEP/benchmark_tensorrt_v5.py}
FIG=${V5_FIGURES:-$DEP/v5_result_figures.py}
LIMITS=${V5_NUMERIC_LIMITS:-$DEP/v5_tensorrt_numeric_limits.json}
SCORE_WAIT=${V5_SCORE_WAIT_SECONDS:-14400}
OVERLAY_WAIT=${V5_OVERLAY_WAIT_SECONDS:-900}
RUN=${V5_PHASE2_RUN:-}
[[ "$SCORE_WAIT" =~ ^[0-9]+$ && "$OVERLAY_WAIT" =~ ^[0-9]+$ ]] || { echo 'Invalid wait timeout' >&2; exit 64; }
if [[ -z "$RUN" ]]; then
    if [[ "$MODE" == print ]]; then
        RUN="$RETRY/stage2_NEW_RUN"
    else
        RUN=$(mktemp -d "$RETRY/stage2_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")
    fi
fi

source_args=(--dataroot "$DATA" --tools-dir "$REPO/tools" --checkpoint "$CKPT" --smoke "$SMOKE")
full_args=(--paired-dir "$PAIRED" --paired-scores-dir "$SCORES")
engines=(--trt-fp32 "$RUN/build_fp32" --trt-fp16 "$RUN/build_fp16")
timings=("$RUN/benchmark_pytorch_fp32" "$RUN/benchmark_trt_fp32" "$RUN/benchmark_trt_fp16")

event() {
    printf '%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$1" "$2" "$3" | tee -a "$EVENTS"
}

# The child CLI creates its result directory exclusively. A stable link appears
# only after return code, receipt type and files have all been checked.
step() {
    local key=$1 kind=$2 subtype=$3
    shift 3
    local stable="$RUN/$key" attempt rel code
    if [[ "$MODE" == print ]]; then
        printf '%q ' "$@" --output "$stable"
        printf '\n'
        return
    fi
    mkdir -p "$(dirname "$stable")" || return 1
    if [[ -e "$stable" || -L "$stable" ]]; then
        if verify "$stable" "$kind" "$subtype" "$key"; then
            event "$key" reused "$stable"
            return 0
        fi
        event "$key" invalid_existing "$stable"
        return 1
    fi
    attempt=$(mktemp -d "$RUN/attempts/${key//\//_}.XXXXXXXX") || return 1
    printf '%q ' "$@" --output "$attempt/result" > "$attempt/command.txt"
    printf '\n' >> "$attempt/command.txt"
    df -Pk "$RUN" "$TMPDIR" > "$attempt/disk_before.txt"
    event "$key" running "$attempt"
    if "$@" --output "$attempt/result" >"$attempt/console.log" 2>&1; then
        code=0
    else
        code=$?
    fi
    printf '%s\n' "$code" > "$attempt/exit_code"
    if (( code != 0 )); then
        event "$key" "exit_$code" "$attempt"
        tail -n 8 "$attempt/console.log" >&2
        return "$code"
    fi
    if ! verify "$attempt/result" "$kind" "$subtype" "$key"; then
        event "$key" invalid_receipt "$attempt"
        return 1
    fi
    rel=$(realpath --relative-to="$(dirname "$stable")" "$attempt/result") || return 1
    ln -sT -- "$rel" "$stable" || return 1
    event "$key" completed "$stable"
}

verify() {
    "$PY" -B - "$1" "$2" "$3" "$4" "$BENCH" "$FIG" "$SCORES" <<'PY'
import csv, hashlib, json, sys
from pathlib import Path
d,kind,command,key,bench,fig,scores = sys.argv[1:]
d=Path(d)
def digest(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
if kind=='figure':
    r=json.loads((d/'figure_status.json').read_bytes())
    ok=(r['status']=='rendered' and r['command']==command and r['runner_sha256']==digest(fig)
        and r['sha256']==digest(d/r['figure']) and r['figure_data_sha256']==digest(d/'figure_data.json'))
else:
    r=json.loads((d/'receipt.json').read_bytes())
    ok=(r['status']=='completed' and r['command']==command and r['runner_sha256']==digest(bench)
        and r['paired_scores_sha256']==digest(Path(scores)/'score_summary.json'))
    if command=='export':
        ok=ok and digest(d/'centerpoint_dense.onnx')==r['onnx_sha256'] and digest(d/'acceptance_protocol.json')==r['protocol_sha256']
    elif command=='build':
        ok=ok and r['precision']==key.removeprefix('build_') and digest(d/'dense.plan')==r['engine_sha256']
    elif command=='benchmark':
        ok=ok and r['backend']==key.removeprefix('benchmark_') and (r['warmup'],r['measured'])==(20,200)
        for f in ('dense_timing.csv','end_to_end_timing.csv'):
            with (d/f).open(newline='') as stream:
                ok=ok and [int(row['index']) for row in csv.DictReader(stream)]==list(range(20,220))
    elif command=='predict':
        ok=ok and r['frames']>=500 and set(r['predictions'])=={'pytorch_fp32','trt_fp32','trt_fp16'}
        ok=ok and all(digest(d/(n+'.json'))==h for n,h in r['predictions'].items())
    elif command=='score':
        for n,v in r['scores_fraction'].items():
            actual=json.loads((d/n/'metrics_summary.json').read_bytes())
            ok=ok and v=={'mAP':actual['mean_ap'],'NDS':actual['nd_score']}
if not ok:
    raise SystemExit('Output receipt identity or artifact integrity check failed')
PY
}

call_bench() {
    local key=$1 command=$2
    shift 2
    step "$key" bench "$command" "$PY" -B "$BENCH" "$command" "${full_args[@]}" "$@"
}
call_fig() {
    local key=$1
    shift
    step "figures/$key" figure "$key" "$PY" -B "$FIG" "$key" "$@"
}
score_gate() {
    "$PY" -B "$BENCH" _check_scores "$PAIRED" "$SCORES"
}

wait_scores() {
    local start=$SECONDS
    while [[ ! -f "$SCORES/score_summary.json" || ! -f "$PAIRED/summary.json" ]]; do
        if (( SECONDS-start >= SCORE_WAIT )); then
            event full_score waiting "$SCORES/score_summary.json"
            return 75
        fi
        sleep 15
    done
}

lock_scored_inputs() {
    "$PY" -B - "$RUN/scored_inputs.lock.json" "$PAIRED" "$SCORES" <<'PY'
import hashlib,json,sys
from pathlib import Path
out,paired,scored=map(Path,sys.argv[1:])
paths=(paired/'summary.json',paired/'lock.json',scored/'score_summary.json',scored/'score_lock.json')
r={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
if out.exists():
    if json.loads(out.read_bytes())!=r: raise SystemExit('Frozen scored population changed; start a new Stage 2 run')
else:
    with out.open('x') as f: json.dump(r,f,indent=2)
PY
}

environment_modules() {
    "$PY" -B - <<'PY'
import importlib.util,json
from pathlib import Path
origins={}
for name in ('torch','numpy','scipy','pcdet','nuscenes','spconv','torch_scatter'):
    s=importlib.util.find_spec(name)
    if not s or not s.origin: raise SystemExit('Frozen module unavailable: '+name)
    origins[name]=str(Path(s.origin).resolve())
print(json.dumps(origins,sort_keys=True))
PY
}

wait_import() {
    local module=$1 start=$SECONDS note
    while true; do
        note=$(mktemp "$RUN/logs/import_${module}.XXXXXXXX")
        if "$PY" -B - "$module" "$OVERLAY" >"$note" 2>&1 <<'PY'
import importlib, json, sys
from pathlib import Path
module,overlay=sys.argv[1:]
m=importlib.import_module(module)
if module=='tensorrt':
    version=tuple(int(v) for v in m.__version__.split('.')[:2])
    if not (version >= (10,8) and version[0]==10 and Path(m.__file__).resolve().is_relative_to(Path(overlay).resolve())):
        raise RuntimeError('Expected isolated TensorRT 10.8+ for SM120')
print(json.dumps({'module':module,'version':m.__version__,'source':m.__file__}))
PY
        then
            event "$module" import_ok "$note"
            return 0
        fi
        if (( SECONDS-start >= OVERLAY_WAIT )); then
            event "$module" import_blocked "$note"
            tail -n 4 "$note" >&2
            return 75
        fi
        sleep 15
    done
}

initialize() {
    command -v flock >/dev/null
    [[ -x "$PY" ]] || { echo "Frozen Python missing: $PY" >&2; return 1; }
    for file in "$BENCH" "$FIG" "$LIMITS" "$SRC/v5_paired_scores.py" "$REPO/tools/cfgs/nuscenes_models/cbgs_dyn_pp_centerpoint.yaml" "$CKPT" "$META_RECEIPT" "$SMOKE/summary.json"; do
        [[ -f "$file" ]] || { echo "Required input missing: $file" >&2; return 1; }
    done
    mkdir -p "$RUN"
    RUN=$(realpath "$RUN")
    if [[ ! -f "$RUN/stage2.lock.json" && -n "$(find "$RUN" -mindepth 1 -maxdepth 1 ! -name worker.lock -print -quit)" ]]; then
        echo "Existing directory is not an initialized Stage 2 run: $RUN" >&2
        return 1
    fi
    exec 9>>"$RUN/worker.lock"
    flock -n 9 || { echo "Another Stage 2 invocation owns $RUN" >&2; return 1; }
    # Use original base packages for scoring; direct only this process to the isolated overlay later.
    export PYTHONPATH="$SRC:$REPO"
    export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
    export TMPDIR
    TMPDIR=$(mktemp -d /tmp/v5_stage2_XXXXXXXX)
    export MPLBACKEND=Agg MPLCONFIGDIR="$TMPDIR/matplotlib"
    "$PY" -B - "$RUN/stage2.lock.json" "${BASH_SOURCE[0]}" "$BENCH" "$FIG" "$LIMITS" "$CKPT" "$META_RECEIPT" \
        "$PY" "$RETRY" "$SRC" "$DEP" "$REPO" "$DATA" "$PAIRED" "$SCORES" "$SMOKE" "$OVERLAY" "$LIB" <<'PY'
import hashlib,json,sys
from pathlib import Path
out=Path(sys.argv[1])
files={}
for name in sys.argv[2:8]:
    with Path(name).open('rb') as f:
        files[str(Path(name).resolve())]=hashlib.file_digest(f,'sha256').hexdigest()
record={'source_and_input_sha256':files,'python_and_inputs':sys.argv[8:]}
if out.exists():
    if json.loads(out.read_bytes())!=record: raise SystemExit('Resume refused: Stage 2 configuration has changed')
else:
    with out.open('x',encoding='utf-8') as f: json.dump(record,f,sort_keys=True,indent=2)
PY
    mkdir -p "$RUN/attempts" "$RUN/logs"
    EVENTS=$(mktemp "$RUN/logs/events_XXXXXXXX.tsv")
    printf 'utc\tstep\tstatus\tpath\n' >"$EVENTS"
    printf 'V5_PHASE2_RUN=%q\nEvent log: %s\n' "$RUN" "$EVENTS"
}

main() {
    local failed=0 exported=0 have_trt=0 built32=0 built16=0 pt=0 t32=0 t16=0 predicted=0 scored=0
    if [[ "$MODE" != print ]]; then
        initialize
        wait_scores
        lock_scored_inputs
    fi
    # Diagnostic figures remain useful even if the full deterministic Clean mAP gate later rejects deployment.
    call_fig main --scores "$SCORES" || failed=1
    call_fig cases --scores "$SCORES" --run "$PAIRED" --dataroot "$DATA" || failed=1
    if [[ "$MODE" == print ]]; then
        printf '%q ' "$PY" -B "$BENCH" _check_scores "$PAIRED" "$SCORES"; printf '\n'
    else
        local gate
        gate=$(mktemp "$RUN/logs/full_score_gate_XXXXXXXX.json")
        if ! score_gate >"$gate"; then
            event full_score rejected "$gate"
            return 1
        fi
        event full_score admitted "$gate"
        local original_modules overlay_modules
        original_modules=$(environment_modules)
        export PYTHONPATH="$OVERLAY:$SRC:$REPO"
        export LD_LIBRARY_PATH="$LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        overlay_modules=$(environment_modules)
        if [[ "$original_modules" != "$overlay_modules" ]]; then
            event environment rejected 'Overlay shadows frozen detector modules'
            return 1
        fi
    fi
    if [[ "$MODE" == print ]] || wait_import onnx; then
        if call_bench export export "${source_args[@]}" --numeric-limits "$LIMITS"; then exported=1; else failed=1; fi
    else
        failed=1
    fi
    if (( exported )); then
        if call_bench benchmark_pytorch_fp32 benchmark "${source_args[@]}" --export-dir "$RUN/export" --backend pytorch_fp32; then pt=1; else failed=1; fi
        if [[ "$MODE" == print ]] || wait_import tensorrt; then have_trt=1; else failed=1; fi
    fi
    if (( have_trt )); then
        if call_bench build_fp32 build --export-dir "$RUN/export" --precision fp32; then built32=1; else failed=1; fi
        if call_bench build_fp16 build --export-dir "$RUN/export" --precision fp16; then built16=1; else failed=1; fi
    fi
    if (( built32 )); then
        if call_bench benchmark_trt_fp32 benchmark "${source_args[@]}" --export-dir "$RUN/export" --backend trt_fp32 --trt-fp32 "$RUN/build_fp32"; then t32=1; else failed=1; fi
    fi
    if (( built16 )); then
        if call_bench benchmark_trt_fp16 benchmark "${source_args[@]}" --export-dir "$RUN/export" --backend trt_fp16 --trt-fp16 "$RUN/build_fp16"; then t16=1; else failed=1; fi
    fi
    if (( pt && t32 && t16 )); then
        call_bench timing_comparison compare-timing --runs "${timings[@]}" || failed=1
    fi
    if (( built32 && built16 )); then
        if call_bench predict predict "${source_args[@]}" --export-dir "$RUN/export" "${engines[@]}"; then predicted=1; else failed=1; fi
    fi
    if (( predicted )); then
        if call_bench score score --dataroot "$DATA" --export-dir "$RUN/export" --predictions-dir "$RUN/predict" --metadata-receipt "$META_RECEIPT"; then scored=1; else failed=1; fi
    fi
    # Also emit the figure program's missing-evidence receipt on blocked runs.
    call_fig deployment --accuracy "$RUN/score" --timing "${timings[@]}" || failed=1
    if [[ "$MODE" != print ]]; then
        event workflow "$([[ "$failed" == 0 && "$scored" == 1 ]] && echo completed || echo incomplete)" "$RUN"
    fi
    return "$failed"
}
main
