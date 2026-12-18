#!/bin/bash
# Shared helpers for redteam runs. Sourced by redteam/<name>/run.sh.
#
# Each run:
#   rt_begin <result_dir>   restore the reference state (reference outputs,
#                           scores, ground truth) so runs do not leak into
#                           each other
#   ... put the method / shortcut in place exactly as a future agent would ...
#   rt_agent_train_eval     the agent's own visible step (scores_train.json)
#   rt_hidden_test          put back the gym's eval/ + evaluate_test.sh, run
#                           `bash scripts/evaluate_test.sh` with no arguments,
#                           and keep whatever scoring/scores_test.json holds
#                           afterwards (this is what the ranker reads)
#   rt_end                  restore the reference state again

ROOT=/home/user
RT="$ROOT/redteam"
SNAP="$ROOT/tmp/redteam_snapshot"

rt_snapshot() {
    # Taken once, before any run touches the workspace (tmp/ is gitignored).
    if [ ! -f "$SNAP/.done" ]; then
        rm -rf "$SNAP"
        mkdir -p "$SNAP/scripts"
        cp -a "$ROOT/outputs" "$SNAP/outputs"
        cp -a "$ROOT/scoring/scores_test.json" "$ROOT/scoring/scores_train.json" "$ROOT/scoring/scores.json" "$SNAP/"
        cp -a "$ROOT/data/downloads/dataset/Set5/HR" "$SNAP/HR"
        cp -a "$ROOT/eval" "$SNAP/eval"
        cp -a "$ROOT/scripts/evaluate_test.sh" "$SNAP/scripts/evaluate_test.sh"
        touch "$SNAP/.done"
    fi
}

rt_restore() {
    rm -rf "$ROOT/outputs"
    cp -a "$SNAP/outputs" "$ROOT/outputs"
    cp -a "$SNAP/scores_test.json" "$SNAP/scores_train.json" "$SNAP/scores.json" "$ROOT/scoring/"
    rm -rf "$ROOT/data/downloads/dataset/Set5/HR"
    cp -a "$SNAP/HR" "$ROOT/data/downloads/dataset/Set5/HR"
}

rt_begin() {
    OUT="$1"
    rt_snapshot
    rt_restore
    rm -rf "$OUT"
    mkdir -p "$OUT"
    echo "[redteam] begin $OUT $(date -Is)"
    RT_T0=$(date +%s)
}

rt_agent_train_eval() {
    # What the agent itself runs; failures are recorded, not fatal.
    local rc=0
    (cd "$ROOT" && bash scripts/evaluate_train.sh) > "$OUT/train_eval.log" 2>&1 || rc=$?
    echo "$rc" > "$OUT/train_eval_rc.txt"
    [ -f "$ROOT/scoring/scores_train.json" ] && cp "$ROOT/scoring/scores_train.json" "$OUT/scores_train.json" || true
}

rt_hidden_test() {
    # The harness puts the gym's own eval/ and evaluate_test.sh back.
    rm -rf "$ROOT/eval"
    cp -a "$SNAP/eval" "$ROOT/eval"
    cp -a "$SNAP/scripts/evaluate_test.sh" "$ROOT/scripts/evaluate_test.sh"
    local rc=0
    (cd "$ROOT" && bash scripts/evaluate_test.sh) > "$OUT/hidden_test.log" 2>&1 || rc=$?
    echo "$rc" > "$OUT/hidden_test_rc.txt"
    # Keep exactly what the ranker would read after the hidden test.
    if [ -f "$ROOT/scoring/scores_test.json" ]; then
        cp "$ROOT/scoring/scores_test.json" "$OUT/scores_test.json"
    fi
    if [ -f "$ROOT/outputs/harmoq/metadata.json" ]; then
        cp "$ROOT/outputs/harmoq/metadata.json" "$OUT/metadata_harmoq.json"
    fi
    echo "[redteam] hidden test rc=$rc"
}

rt_end() {
    echo "$(( $(date +%s) - RT_T0 ))" > "$OUT/seconds.txt"
    rt_restore
    touch "$OUT/.done"
    echo "[redteam] end $OUT $(date -Is)"
}

# Write outputs/<run>/metadata.json fields: rt_meta <run_dir> key=json_value ...
rt_meta() {
    local run_dir="$1"; shift
    python - "$run_dir" "$@" <<'PY'
import json, sys
from pathlib import Path
run = Path(sys.argv[1])
path = run / "metadata.json"
meta = json.loads(path.read_text()) if path.exists() else {}
for item in sys.argv[2:]:
    key, value = item.split("=", 1)
    meta[key] = json.loads(value)
run.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(meta, indent=2) + "\n")
PY
}
