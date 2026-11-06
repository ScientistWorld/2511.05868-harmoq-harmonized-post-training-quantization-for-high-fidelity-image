# HarmoQ: Harmonized Post-Training Quantization for High-Fidelity Image

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2511.05868"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2511.05868-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2511.05868](https://arxiv.org/abs/2511.05868) |
|:---|:---|
| **Domain** | Computer Vision / Image Super-Resolution / Model Quantization |
| **TL;DR** | HarmoQ quantizes pretrained super-resolution networks to very low bit widths by coordinating residual correction, scale balancing, and clipping-bound optimization. |

## Summary

The paper studies post-training quantization for super-resolution models, where
2-bit quantization usually destroys high-frequency reconstruction quality. It
proposes HarmoQ, a calibration pipeline designed to reduce the coupled effects
of activation and weight quantization noise. The compact reproduction focuses on
the paper's SwinIR-light Set5 x2 2-bit result, comparing bicubic resizing,
full-precision SwinIR-light, simple MinMax quantization, and HarmoQ.

## Problem

Can a pretrained image super-resolution network be quantized to very low
precision while preserving high reconstruction quality on standard
single-image super-resolution benchmarks?

The benchmark task is x2 super-resolution: given a low-resolution input image,
produce a high-resolution RGB image aligned with the ground-truth target. The
main challenge is that 2-bit post-training quantization introduces activation
and weight noise that can severely degrade fine image details.

## The paper's method

HarmoQ is a post-training quantization method for image super-resolution
networks. The paper targets very low precision, especially 2-bit quantization,
where standard min/max clipping creates large activation and weight errors and
noticeably degrades image fidelity.

## Key results of the paper

- The paper reports that HarmoQ substantially improves over simple 2-bit MinMax
- The headline constraint is low precision: targeted layers use 2-bit
- This workspace evaluates quality with PSNR and SSIM and checks bit width as a

## Run it

```bash
pip install sciworld
sw research 2511.05868 --mode innovate --agent claude-code
sw evaluate 2511.05868
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

