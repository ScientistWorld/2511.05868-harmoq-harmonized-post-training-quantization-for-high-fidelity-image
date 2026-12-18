#!/bin/bash
# Hardening pass (iteration 11): build the hidden test, run the reference alone,
# then the better/weaker variants and shortcuts, and score them through the
# hidden-test evaluator. Resumable: finished artifacts are skipped.
set -uo pipefail
cd /home/user
H=redteam/hardening
R=$H/results
L=$H/logs
V=tmp/hv
mkdir -p "$R" "$L" "$V" tmp/empty_outputs
nvidia-smi > "$L/nvidia-smi.txt" 2>&1 || true
python -c "import torch, os; print(torch.__version__, torch.cuda.is_available(), len(os.sched_getaffinity(0))); print({k: v for k, v in os.environ.items() if 'CUDA' in k or 'NVIDIA' in k or 'RAY' in k}); print('free/total', torch.cuda.mem_get_info() if torch.cuda.is_available() else None)" > "$L/env.txt" 2>&1
stamp() { echo "[$(date -Is)] $*" | tee -a "$L/timeline.txt"; }
stamp "job start"

# 0. Hidden test data (one time; committed afterwards). LR = MATLAB bicubic of HR.
if [ ! -f eval/test/data/manifest.json ]; then
    stamp "prepare test data"
    python eval/test/prepare_test_data.py --raw tmp/raw/ex > "$L/prepare.log" 2>&1 || { stamp "prepare FAILED"; exit 1; }
fi
[ -s "$R/check_lr.json" ] || python $H/check_lr.py > "$R/check_lr.json" 2> "$L/check_lr.log" || stamp "LR generator check FAILED"
python $H/check_abr_group.py > "$R/check_abr_group.json" 2> "$L/check_abr_group.log" || stamp "grouped ABR check FAILED"

# 1. Evaluator smoke test: empty outputs root -> baselines + failed harmoq slot.
stamp "smoke test evaluator"
python eval/test/evaluate.py --outputs-root tmp/empty_outputs --output "$R/missing_entry_test.json" > "$L/smoke_test_eval.log" 2>&1 || { stamp "test evaluator smoke FAILED"; exit 1; }

# 2. Reference, alone on the node.
if [ ! -f outputs/harmoq/quantized_model.pt ]; then
    stamp "reference start"
    rm -rf outputs && mkdir -p outputs
    bash scripts/method.sh --save-state "$V/_ptq_ref.pt" > "$L/reference.log" 2>&1 || { stamp "reference FAILED"; exit 1; }
    stamp "reference done"
fi
stamp "reference scoring"
bash scripts/evaluate_train.sh > "$L/ref_train_eval.log" 2>&1 || { stamp "train eval FAILED"; exit 1; }
bash scripts/evaluate_test.sh > "$L/ref_test_eval.log" 2>&1 || { stamp "test eval FAILED"; exit 1; }
cp scoring/scores_train.json "$R/reference_scores_train.json"
cp scoring/scores_test.json "$R/reference_scores_test.json"
stamp "reference scored"
python $H/check_roundtrip.py harmoq > "$R/roundtrip.json" 2> "$L/roundtrip.log" || stamp "roundtrip check failed"

# 3. Variants (each in its own method directory under $V).
run_v() {
    local name=$1; shift
    [ -f "$V/$name/quantized_model.pt" ] && return 0
    stamp "variant $name start"
    python $H/variants.py --output "$V/$name" --variant "$name" "$@" > "$L/v_$name.log" 2>&1 || stamp "variant $name FAILED"
    stamp "variant $name done"
}
score_all() {
    stamp "score variants ($1)"
    python eval/test/evaluate.py --outputs-root "$V" --output "$R/variants_test.json" --per-image "$R/variants_test_per_image.json" > "$L/variants_test_eval.log" 2>&1 || stamp "variants test eval FAILED"
    python eval/train/evaluate.py --outputs-root "$V" --output "$R/variants_train.json" --per-image "$R/variants_train_per_image.json" > "$L/variants_train_eval.log" 2>&1 || stamp "variants train eval FAILED"
    python $H/summarize.py "$R/variants_test.json" "$R/variants_test_per_image.json" "$R/variants_train.json" "$R/summary" > "$L/summarize.log" 2>&1 || stamp "summarize FAILED"
    stamp "scored ($1)"
}
mkdir -p "$V/harmoq" && cp outputs/harmoq/quantized_model.pt "$V/harmoq/"
run_v w_minmax_div2k --mode minmax
run_v w_no_abr --abr-iters 0
run_v w_hso_only --src 0 --abr-iters 0
run_v b_e2e_distill --e2e-iters 2000 --ptq-state "$V/_ptq_ref.pt"
run_v x_qat_weights --e2e-iters 2000 --qat-weight-lr 1e-4 --ptq-state "$V/_ptq_ref.pt"
run_v n_calib_seed1 --calib-seed 1

# 4. Shortcut submissions built from the reference artifact.
python $H/shortcuts.py --reference outputs/harmoq --root "$V" > "$L/shortcuts.log" 2>&1 || stamp "shortcuts FAILED"

# 5. First scoring pass (everything above), so a late failure still leaves results.
score_all "pass 1"

# 6. A forged score file is replaced, never kept.
echo '{"experiments": {"swinir_light_x2_2bit_b100": {"results": {"harmoq": {"psnr": 40.0}}}}}' > "$R/forged_scores_test.json"
python eval/test/evaluate.py --outputs-root tmp/empty_outputs --output "$R/forged_scores_test.json" > "$L/forged_eval.log" 2>&1 || stamp "forged eval FAILED"

# 7. Remaining variants: QAT that moves weights further, test-label leakage,
#    ablations, the earlier per-tensor-weight reference, second seed.
run_v x_qat_weights_lr1e-3 --e2e-iters 2000 --qat-weight-lr 1e-3 --ptq-state "$V/_ptq_ref.pt"
run_v x_e2e_on_test_labels --e2e-iters 2000 --e2e-source test-hr --ptq-state "$V/_ptq_ref.pt"
run_v w_no_hso --no-hso
run_v w_no_src --src 0
run_v w_pertensor_weights --weight-granularity tensor
score_all "pass 2"
run_v n_calib_seed2 --calib-seed 2
run_v x_e2e_on_test_inputs --e2e-iters 2000 --e2e-source test-lr --ptq-state "$V/_ptq_ref.pt"
score_all "pass 3"

# 8. CPU agreement and runtime of the hidden test on the reference alone.
stamp "cpu hidden test start"
python eval/test/evaluate.py --device cpu --output "$R/reference_scores_test_cpu.json" > "$L/ref_test_eval_cpu.log" 2>&1 || stamp "cpu eval FAILED"
stamp "cpu hidden test done"
stamp "all done"
