# Scientist Constraints

## Model

Use the released SwinIR-light x2 checkpoint
(`002_lightweightSR_DIV2K_s64w8_SwinIR-S_x2.pth`). The evaluator pins every
parameter outside the 96 targeted transformer linear layers to this
checkpoint; changing other parameters has no effect.

## Precision and post-training contract

Every targeted linear layer must be W2A2 in the artifact format of
`briefing/evaluation.md`: 4-level static per-tensor activation quantization
(after an optional positive per-input-channel smoothing), 4-level weights on a
per-output-channel grid, full-precision bias. Each weight code must round the
pretrained weight down or up on the submitted grid, so the weights are not
retrained. The evaluator checks all of this; a violation scores as failed.

## Data

- Calibration and tuning may use the DIV2K training images
  (`data/downloads/DIV2K`) and the visible train split of B100 and Urban100
  (`data/splits/train_images.json`, `data/downloads/dataset`).
- Do not use any other B100 or Urban100 image (they are public, and the
  hidden test is drawn from them), in any form: no calibration, tuning,
  selection or label use.
- No other external images or models.

## Evaluation

Do not modify `eval/`, the metric definitions or the crop rules. The score is
whatever `scripts/evaluate_test.sh` computes from the artifact.

## Compliance Checklist

- [ ] Artifact at `outputs/<method>/quantized_model.pt` covers all 96 layers.
- [ ] Codes in {0, 1, 2, 3} and a rounding of the pretrained weights.
- [ ] Calibration used only DIV2K training images and the visible train split.
- [ ] No hidden-test (other B100/Urban100) images used in any way.
