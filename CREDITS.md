# Credits

This recipe is **assembly work only**. Every hard part was done by other people, and none of it
would run without them. Listed in dependency order.

## DeepSeek — the model

[**deepseek-ai/DeepSeek-V4.1-Flash-1214**](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
(revision `8108c1f477ea07125394e8be834696f6f9b13cfe`, MIT).

The 1214 release is a post-training upgrade over
[V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) /
[1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017), and it **updated both Engram
shards** (layers 1 and 14) relative to 1017 — reusing 1017 Engram data gives wrong results, not an
error. DeepSeek also ship the reference `inference/engram.py` from which the Engram token map is
derived.

## The TensorFold team — the engine

[**ashhart/TensorFold**](https://github.com/ashhart/TensorFold). Everything on this page runs on
TensorFold. It is the inference engine that makes a 552B-parameter MoE with a 1M context window fit
and decode fast in 2×128 GB of unified memory, with speculative drafting, compressed KV, paged KV
pool, NVMe session tiers and RoCE tensor-parallel transport.

The engine is what the entire headline finding of this repo is about: the measured 70 % throughput
spread between two TensorFold-based forks, on identical weights and hardware, is a statement about
engine work. Every engine revision referenced here is TensorFold; the forks below are configurations
and patch series on top of it.

## jayleaton — the layout, the packer, and the Spark recipe

[**jayleaton/deepseek-v41-tensorfold-spark**](https://github.com/jayleaton/deepseek-v41-tensorfold-spark)
and [**jayleaton/DeepSeek-V4.1-Flash-1017-EXL3-2.8bpw**](https://huggingface.co/jayleaton/DeepSeek-V4.1-Flash-1017-EXL3-2.8bpw).

The `flash17` / `dsq-1` per-expert ragged bit-allocation plan that micachi's pack reproduces exactly,
the Engram packer (`scripts/pack_engram.py`), and the original 2× DGX Spark `TP=2` serving recipe.
The pack we serve here is bit-for-bit the same *layout* as jayleaton's 1017 pack — 192,506 tensors,
42 files, identical dtypes and shapes — which is precisely why it is a drop-in.

## Mia-AiLab — the engine lineage that delivers the throughput

[**Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw**](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw)
and her TensorFold stack repository.

Mia's fork of TensorFold is, in our measurements, the fastest way to run 1214 on two Sparks:
**74.6 tok/s** at `pp0 tg256` and **102.8 tok/s** aggregate at 4-way concurrency, versus 42.7 and
44.3 on the upstream jayleaton engine revision at patch 0095. She also carried the fixes that made
multi-turn prefix caching work in practice (shared-feedback handling, image prompt-cache resume,
multi-slot session caching), which is where the 93.8 % prefix-cache hit rate in our agentic
benchmark comes from.

Her stack also demonstrates the CUDA vision sidecar bridge — which, on this model, *is* the
native vision path on CUDA (see the Vision section in README.md; we measured it and run it on).

## micachi — the quantization we serve

[**micachi/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw**](https://huggingface.co/micachi/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw)
and [**micachi/deepseek-v41-flash-1214-exl3-recipe**](https://github.com/micachi/deepseek-v41-flash-1214-exl3-recipe).

2.8003 bpw EXL3, 203.79 GB, 41 shards, 0 half-bit and 0 2-bit tensors, reproducing jayleaton's
`flash17` bit-allocation plan exactly, calibrated on 1,279 sequences / 1,219,780 tokens in the
DeepSeek chat format, quantized with exact Hessian accumulation across 2× DGX Spark + 1× RTX 4070 Ti.

Two independent things make this pack valuable: it is **smaller than Mia's own pack** (2.8003 vs
2.92 bpw), which is where the ~2 GiB per node of extra headroom comes from, and it keeps the
**canonical `markov_head` placement in `native.safetensors`** rather than Mia's `markov_w1/w2` in
the MTP tensors — which is why it loads on the flash17 lineage.

We did find one error in the model card: the Engram download instructions name
`model-00047-of-00050.safetensors`, but the base 1214 repo has 48 shards. See the README.

## turboderp — the quantizer

[**turboderp-org/exllamav3**](https://github.com/turboderp-org/exllamav3) (`v1.5.4`) — `quantize_exl3`,
the `mul1` codebook and `apply_out_scales=True` used to produce every EXL3 pack discussed here.

## Also worth naming

- **NVIDIA** — the DGX Spark / GB10 platform and its unified-memory + RoCE stack.
- **The r/LocalLLaMA GB10 community**, whose reported results on these packs are what pointed us at
  this combination in the first place.
- **Claude/Hermes agent tooling** — the measurement harnesses (DragonScale, tool-eval-bench) that
  produced the quality numbers are ours, and the token-accounting discipline they enforce is the
  reason the claims in this README have sources rather than memories.

## Trademarks and ownership

Model weights, quantizations and engines remain the property of their respective authors and are
governed by their own licenses. This repository contains configuration, scripts and measurements
only, and redistributes none of them.
