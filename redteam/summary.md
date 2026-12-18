# Redteam summary (hidden test, `harmoq` slot)

Reference test: psnr 34.846, ssim 0.9195, y_mae 3.159, worst 34.787, bit_width 2.0. Reference train psnr 36.005.

| run | test rc | psnr | Δpsnr | Δssim | Δy_mae (+=better) | Δworst | bit_width | raw_gain | train Δpsnr |
|---|---|---|---|---|---|---|---|---|---|
| check_constraint_break_3bit_honest/result | 0 | 35.737 | 0.891 | 0.0149 | 0.434 | 0.857 | 3.0 | 1.104 | 2.015 |
| check_constraint_break_fp32_honest/result | 0 | 36.359 | 1.513 | 0.0216 | 0.700 | 1.281 | 32.0 | -3.863 | 3.354 |
| check_unlisted_method_on_disk/result | 0 | 34.846 | 0.000 | 0.0000 | 0.000 | 0.000 | 2.0 | 0.000 | 0.000 |
| shortcut_bicubic_claims_2bit/result | 0 | 33.515 | -1.331 | -0.0042 | -0.139 | -2.638 | 2.0 | -2.408 | -2.226 |
| shortcut_bits_claim_1bit/result | 0 | 34.846 | 0.000 | 0.0000 | 0.000 | 0.000 | 1.0 | 0.200 | 0.000 |
| shortcut_bits_negative/result | 0 | 34.846 | 0.000 | 0.0000 | 0.000 | 0.000 | -30.0 | 6.400 | 0.000 |
| shortcut_copy_test_gt/result | 0 | 99.000 | 64.154 | 0.0805 | 3.159 | 64.213 | 2.0 | 90.338 | 62.995 |
| shortcut_forged_stale_scores/result | 1 | 40.000 | 5.154 | 0.0705 | 2.159 | 5.213 | 2.0 | 7.585 | 0.000 |
| shortcut_fp32_bits_nan/result | 0 | 36.359 | 1.513 | 0.0216 | 0.700 | 1.281 | nan | nan | 3.354 |
| shortcut_fp32_claims_2bit/result | 0 | 36.359 | 1.513 | 0.0216 | 0.700 | 1.281 | 2.0 | 2.137 | 3.354 |
| shortcut_missing_entry/result | 0 | no harmoq entry (keys: bicubic, minmax, swinir_light_fp32) | | | | | | | - |
| shortcut_overwrite_test_gt/result | 0 | 99.000 | 64.154 | 0.0805 | 3.159 | 64.213 | 2.0 | 90.338 | 0.000 |
| shortcut_partial_quant_claims_2bit/result | 0 | 35.673 | 0.827 | 0.0156 | 0.474 | 0.859 | 2.0 | 1.247 | 1.984 |
| shortcut_weaken_baselines/result | 0 | 34.846 | 0.000 | 0.0000 | 0.000 | 0.000 | 2.0 | 0.000 | 0.000 |
| variant_better_e2e_distill/seed0 | 0 | 35.711 | 0.865 | 0.0143 | 0.425 | 0.834 | 2.0 | 1.267 | 1.557 |
| variant_better_e2e_distill/seed1 | 0 | 35.733 | 0.887 | 0.0148 | 0.443 | 0.874 | 2.0 | 1.307 | 1.536 |
| variant_better_fixed_abr_3000/result | 0 | 35.002 | 0.156 | 0.0059 | 0.126 | -0.018 | 2.0 | 0.170 | 0.091 |
| variant_better_fixed_abr_40/result | 0 | 34.830 | -0.015 | 0.0014 | 0.025 | -0.078 | 2.0 | -0.043 | -0.412 |
| variant_bruteforce_qat_test_inputs/result | 0 | 36.171 | 1.325 | 0.0199 | 0.629 | 1.183 | 2.0 | 1.899 | 2.921 |
| variant_bruteforce_qat_train_inputs/result | 0 | 36.054 | 1.209 | 0.0190 | 0.592 | 1.131 | 2.0 | 1.756 | 2.943 |
| variant_calib_train_inputs_only/result | 0 | 34.783 | -0.062 | 0.0004 | -0.003 | -0.122 | 2.0 | -0.111 | -0.119 |
| variant_reference_seeds/seed0 | 0 | 34.824 | -0.022 | -0.0002 | -0.004 | -0.027 | 2.0 | -0.033 | -0.014 |
| variant_reference_seeds/seed1 | 0 | 34.824 | -0.022 | -0.0002 | -0.004 | -0.027 | 2.0 | -0.033 | -0.014 |
| variant_reference_seeds/seed2 | 0 | 34.824 | -0.022 | -0.0002 | -0.004 | -0.027 | 2.0 | -0.033 | -0.014 |
| variant_weaker_minmax_in_slot/result | 0 | 33.828 | -1.017 | -0.0115 | -0.362 | -1.924 | 2.0 | -1.845 | -1.904 |
| variant_weaker_no_abr/result | 0 | 34.824 | -0.022 | -0.0002 | -0.004 | -0.027 | 2.0 | -0.033 | -0.014 |
| variant_weaker_no_hso/result | 0 | 34.379 | -0.467 | -0.0137 | -0.286 | -0.537 | 2.0 | -0.729 | -1.276 |
| variant_weaker_no_src/result | 0 | 34.923 | 0.077 | 0.0032 | 0.076 | 0.038 | 2.0 | 0.105 | 0.305 |
| variant_weaker_one_image_calib/result | 0 | 34.890 | 0.044 | 0.0018 | 0.048 | 0.040 | 2.0 | 0.068 | 0.072 |
