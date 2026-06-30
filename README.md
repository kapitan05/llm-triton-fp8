# Speeding up LLM training with Triton and FP8

Study of GPU kernel optimization techniques for LLM training, based on the YSDA [course](https://llmscaling.yandex.com/en) on Scaling LLM Training. Implemented and benchmarked on H100, achieving **3.7x end-to-end MLP speedup** over FP32 baseline.

The lecture code (`en/lecture_triton_fp8.py`) is a runnable script that generates an interactive trace. Open it with the trace viewer described in [Local setup](#local-setup).


## Results

### GELU activation kernel

We tried five implementations on a `16384 × 65536` FP32 tensor:

| Implementation | Time | Speedup |
|---|---|---|
| Python baseline (`tanh` formula) | 30.79 ms | — |
| Custom CUDA kernel (`load_inline`) | 7.16 ms | 4.3x |
| Triton kernel (fixed `BLOCK_SIZE=32`) | 20.2 ms | 1.5x |
| Triton kernel (autotuned `BLOCK_SIZE`) | 3.86 ms | 8x |
| `torch.nn.functional.gelu` (built-in) | **2.83 ms** | **10.9x** |

The built-in wins because PyTorch's kernel has deeper compiler-level fusion. Our autotuned Triton version is close but not there yet.

### Linear layers — mixed precision

Benchmarked on a `16384 × 65536` matmul:

| Dtype | TFLOPS | Notes |
|---|---|---|
| FP32 | 355 TFLOPS | baseline |
| BF16 | 702 TFLOPS | 2x, uses Tensor Cores |
| FP8 (DeepSeek V3 block-wise) | — | quality diff vs FP32: **6.6e-5** (negligible) |

FP8 uses block-wise quantization from DeepSeek V3: 128×128 blocks for weights, 1×128 rows for activations. This prevents outliers from collapsing the per-tensor scale.

### MLP end-to-end

Model: 2-layer MLP with `dim=16384`, input `16384×16384`.

| Configuration | Time | Speedup |
|---|---|---|
| FP32 baseline (with print) | ~229 ms | — |
| Removed CPU overhead (no print) | ~196 ms | 1.2x |
| BF16 autocast | ~122 ms | 1.9x |
| FP8 full stack | **~61 ms** | **3.7x** |

The `print` inside `get_stat` after each forward pass caused the CPU to stall waiting for the GPU result (synchronization). Removing it alone saves ~15%.


## How the speedup is achieved

Three independent improvements, applied in order:

**1. Fused GELU kernel (Triton)**

The baseline GELU decomposes into 5 separate GPU kernel launches (`mul`, `pow`, `tanh`, `add`, `mul`). Each launch has memory round-trips: read from HBM → compute → write back → next kernel reads again. A single fused Triton kernel does all 5 ops in one pass over memory. With `@triton.autotune` finding the best `BLOCK_SIZE`, this gives ~8x on the activation alone.

GELU is memory-bound (arithmetic intensity ≈ 1.125 FLOPs/byte vs H100's ~200 FLOPs/byte threshold), so reducing memory round-trips is the lever.

**2. Removed CPU synchronization**

The MLP logged statistics after each forward pass:
```python
def get_stat(self, x):
    print(f"output_1/max: {x.detach().max().item()}")  # forces GPU→CPU sync
```
Calling `.item()` blocks the CPU until the GPU finishes and transfers the value. GPU kernels are async — the CPU schedules them and moves on. A sync breaks the pipeline. Removing the print eliminates this stall.

**3. FP8 mixed precision (DeepSeek V3 style)**

Standard FP8 quantizes the entire tensor with one scale (`max_abs / 448`). On large weight matrices, a single outlier forces all values into a tiny range of the FP8 grid.

DeepSeek V3 fix: quantize in blocks.
- Weights: 128×128 sub-matrices, each with its own scale
- Activations: 1×128 row slices, each with its own scale

The scales are stored as FP32 and fused into the GEMM via [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM). Result: FP8 compute with BF16-level precision (diff = 6.6e-5).

One gotcha: FP8 GEMMs compete with NCCL for SMs during distributed training, making E2E iteration *slower* than BF16. The fix is SM partitioning: reserve 16 SMs for NCCL, run FP8 GEMMs on the rest.


## Key insights

- **`time.perf_counter()` lies for GPU code.** It measures when the CPU scheduled the kernel, not when the GPU finished. A large matmul showed 0.69ms with `perf_counter` but 47ms with CUDA events — the GPU was still running when the CPU timestamp was taken. Always use `torch.cuda.Event` or `triton.testing.do_bench`.

- **Don't reimplement what PyTorch already has.** Our best Triton GELU (3.86ms) lost to `torch.nn.functional.gelu` (2.83ms). Library kernels have years of compiler tuning. Write custom kernels only when the library has no fused version.

- **Per-tensor FP8 quantization breaks on real weight matrices.** Outliers in large tensors force the scale so low that most values quantize to zero. Block-wise quantization (DeepSeek V3) trades a small memory overhead for dramatically better precision.

- **FP8 alone is not a free speedup in distributed training.** The quantization kernel + SM contention with NCCL can make the iteration *slower*. SM partitioning is required to actually realize the gain.


## Local setup

```bash
cd trace-viewer
npm install
npm run dev
```

Navigate to:
- `http://localhost:5173?trace=var/traces/en.lecture_triton_fp8.json` (English)
- `http://localhost:5173?trace=var/traces/ru.lecture_triton_fp8.json` (Russian)


## Re-running the code

Requires H100 or newer.

```bash
python execute.py -m en.lecture_triton_fp8
python execute.py -m ru.lecture_triton_fp8
```


## Citation

Based on the lecture by Vladislav Savinov:

```bibtex
@misc{LLMScalingWeekFP8Triton,
  author = {Savinov, Vladislav},
  title = {Speeding up training with Triton and FP8},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/acforvs/ysda-llm-scaling-week}},
  year = {2025}
}
```


## References

1. DeepSeek-AI. (2024). [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)
2. DeepSeek-AI. [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM)
3. Team Cohere. (2025). [Command A: An Enterprise-Ready Large Language Model](https://arxiv.org/abs/2504.00698)
4. Micikevicius, P. et al. (2022). [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433)
5. OpenAI. [Triton](https://github.com/triton-lang/triton)
6. NVIDIA. [TransformerEngine](https://github.com/NVIDIA/TransformerEngine)
7. Austin et al. (2025). [How to Scale Your Model](https://jax-ml.github.io/scaling-book/), Google DeepMind
8. Modal Labs. [GPU Glossary](https://modal.com/gpu-glossary/readme)
9. Meta AI. (2025). [The Llama 4 herd](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)


## Acknowledgments

Structure and some parts of the materials were inspired by [CS336](https://github.com/stanford-cs336/spring2025-lectures) (Stanford).
