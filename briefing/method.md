# Paper's Method

## Key Contribution

HarmoQ is a post-training quantization method for image super-resolution
networks. The paper targets very low precision, especially 2-bit quantization,
where standard min/max clipping creates large activation and weight errors and
noticeably degrades image fidelity.

## Approach

The method applies three coordinated steps after loading a pretrained
full-precision super-resolution model:

1. Structural Residual Calibration estimates the interaction between activation
   quantization error and layer inputs, then applies a closed-form residual
   weight update to compensate for the expected error.
2. Harmonized Scale Optimization chooses a scaling factor that balances the
   effective quantization intervals of activations and weights before each
   quantized operation.
3. Adaptive Boundary Refinement optimizes clipping boundaries with projected
   gradient updates so the quantized layer output remains close to the
   full-precision output.

The compact reproduction implements these three computations for the
SwinIR-light x2 transformer linear operations used by the released HarmoQ
SwinIR path and evaluates the resulting quantized model on Set5.

## Main Claims

The primary claim is that a 2-bit quantized SwinIR-light model can recover much
of the quality lost by simple post-training quantization and approach the
full-precision model on Set5 x2.

Secondary claims in the paper cover additional SR backbones, scale factors, and
benchmark datasets, plus ablations of the individual calibration components.
Those are outside the first compact reproduction job but are natural extensions
for later runs.
