# Train/Test Evaluation Design Notes

## Checks Performed

- Reviewed `eval/train/evaluate.py` and `eval/test/evaluate.py` side by side for copy/paste errors, hardcoded method defaults, output paths, slice markers, and method discovery.
- Checked that both slices score artifacts under `outputs/<run>/images` and do not import from `method/`.
- Grepped for train/test cross-imports, paper-agreement metric names, runtime-style metrics, `METHOD_NAME` defaults, and score stub files.
- Validated `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` with `bash -n`.
- Parsed `scoring/reference.json` as JSON and parsed both evaluator Python files with `ast.parse`.

## Changes Made

- Fixed a shortcut in both train and test evaluators: predictions must now match the cropped ground-truth shape exactly. The first pass silently cropped predictions and ground truth to their overlapping minimum size, which could reward partial-image outputs.
- Added `y_mae` to both slices as a lower-is-better luminance error metric. This triangulates PSNR/SSIM and catches methods that optimize squared-error behavior while leaving broad residual artifacts.
- Added `worst_image_psnr` to both slices as a higher-is-better robustness metric. This discourages improving the mean by sacrificing one Set5 image.
- Added required `description` fields for all nonzero metrics in `scoring/reference.json`.

## Runtime Concerns For Next Iteration

- Set5 has only five images, so the split is necessarily small: train uses three images and test uses two. The added `y_mae` and `worst_image_psnr` metrics help, but the runner should watch for saturation or noisy train/test gaps.
- `eval/test/evaluate.py` optionally reads `scoring/scores_train.json` to match the train-scored method keys. If final test is run without that file, it falls back to discovered output runs; that is intentional, but the runner should confirm the harness invocation order matches ResearchGym expectations.
- The evaluators depend on `metadata.json` for `bits`. Methods that omit metadata default to `32`, which penalizes missing constraint reporting rather than failing. This is useful for robustness, but future agents should be told to write metadata consistently.
