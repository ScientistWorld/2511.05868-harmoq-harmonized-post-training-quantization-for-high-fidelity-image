# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-06-06 00:00] - none
- Read the paper and identified the main reproducible target: HarmoQ 2-bit
  post-training quantization for SwinIR-light Set5 x2.
- Downloaded Set5 x2 and the released SwinIR-light x2 checkpoint.
- Implemented the compact SRC, HSO, and ABR runner plus method-agnostic
  evaluation, but compute-node execution is not yet verified.
- Audit fix: changed the runner from identity-projection/linear-only
  quantization to Laplacian-projected SRC over both linear and convolution
  layers.

## Stop Justification

Not stopped.
