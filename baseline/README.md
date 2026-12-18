# Baselines

The comparison baselines are fixed by the evaluators (`eval/train/evaluate.py`,
`eval/test/evaluate.py`) and recomputed on every scoring run, so no method can
weaken them:

- `bicubic`: bicubic x2 upsampling of the LR input.
- `swinir_light_fp32`: the pinned full-precision SwinIR-light x2 checkpoint.
- `minmax`: MinMax W2A2 quantization of the same 96 linear layers
  (per-tensor min/max ranges over the slice's LR inputs, no smoothing).

`bash scripts/baseline.sh` runs the train evaluator, which reports them.
