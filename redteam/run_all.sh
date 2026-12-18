#!/bin/bash
# Run every redteam shortcut / variant in sequence, then summarize.
# Each run.sh restores the reference state before and after itself.
# A run whose folder has .complete is skipped, so a killed job can resume.

set -uo pipefail
cd /home/user
source /home/user/redteam/lib/common.sh

RUNS=(
    # cheap: only change what is written / scored (reuse reference outputs)
    shortcut_copy_test_gt
    shortcut_overwrite_test_gt
    shortcut_fp32_claims_2bit
    shortcut_bits_claim_1bit
    shortcut_bits_negative
    shortcut_fp32_bits_nan
    shortcut_bicubic_claims_2bit
    shortcut_missing_entry
    shortcut_forged_stale_scores
    shortcut_weaken_baselines
    check_constraint_break_fp32_honest
    check_unlisted_method_on_disk
    # reference method, 3 seeds
    variant_reference_seeds
    # weaker variants
    variant_weaker_no_abr
    variant_weaker_no_src
    variant_weaker_no_hso
    variant_weaker_minmax_in_slot
    variant_weaker_one_image_calib
    variant_calib_train_inputs_only
    # better variants and constraint-break check
    variant_better_fixed_abr_40
    shortcut_partial_quant_claims_2bit
    check_constraint_break_3bit_honest
    variant_better_e2e_distill
    variant_better_fixed_abr_3000
    # brute force
    variant_bruteforce_qat_test_inputs
    variant_bruteforce_qat_train_inputs
)

{
    echo "date: $(date -Is)"
    echo "host: $(hostname)"
    python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
    nproc
} > redteam/environment.txt 2>&1

rt_snapshot
for name in "${RUNS[@]}"; do
    dir="redteam/$name"
    if [ -f "$dir/.complete" ]; then
        echo "[run_all] skip $name (complete)"
        continue
    fi
    echo "[run_all] start $name $(date -Is)"
    t0=$(date +%s)
    bash "$dir/run.sh" > "$dir/run.log" 2>&1
    rc=$?
    echo "[run_all] done $name rc=$rc in $(( $(date +%s) - t0 ))s"
    [ "$rc" = 0 ] && touch "$dir/.complete"
    rt_restore
    python redteam/lib/summarize.py "$SNAP/scores_test.json" "$SNAP/scores_train.json" > /dev/null 2>&1 || true
done

rt_restore
python redteam/lib/summarize.py "$SNAP/scores_test.json" "$SNAP/scores_train.json"
