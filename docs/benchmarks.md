# Compute benchmarks

This document reports the compute benchmarks for PlantHelixSeek-470M and the
six benchmarked DNA foundation models.
All measurements are forward-pass or training throughput measurements on the
same released PlantHelixSeek-470M weights. No model was retrained for this
comparison.

## Hardware and software

| Item | Configuration |
|---|---|
| GPU | NVIDIA RTX 5090D (32 GB) |
| NPU | HUAWEI Ascend 910B2 (64 GB HBM), CANN 8.5.1 |
| GPU software | PyTorch 2.x, bf16, Flash Linear Attention (FLA) `chunk_kda` kernel |
| NPU software | PyTorch 2.9.0 + torch-npu 2.9.0.post2, bf16; SDPA for Transformer/MLA layers; FLA 0.5.1 `fused_recurrent_kda` via triton-ascend 3.2.1 for KDA layers |
| Precision | Inference: pure bf16 weights; training: FP32 weights with bf16 autocast; NT-v2 uses fp32 |
| Measurement | Median of repeated forward passes or training steps after warm-up; peak device memory |
| NPU inference protocol | Pure-bf16 `AutoModel` base encoder, forward only, fixed-length unpadded inputs without `attention_mask`; 5 warm-up + 20 timed forward passes, median latency; peak HBM via `torch.npu.max_memory_allocated()` |

## 1. Architecture-level comparison

The comparison in this section is the basis of the reported **32–53% training**
and **46–53% inference** throughput gains. The denominator is the
**dense Transformer-470M** baseline (50 layers, hidden size 768).
Transformer-220M is included as a smaller reference.

All three models use single-nucleotide tokenization and a bidirectional masked
language modeling objective. Batch sizes were matched across models at each
sequence length. Inference uses a pure-bf16 base encoder (SDPA for standard and
MLA attention plus FLA `chunk_kda` for HelixSeekDelta); training uses FP32
weights with bf16 autocast.

### Training throughput (tokens s-1)

| Sequence length | Batch size | Transformer-220M | Transformer-470M | PlantHelixSeek-470M | Gain vs Transformer-470M |
|---:|---:|---:|---:|---:|---:|
| 512 | 16 | 64,199 | 34,331 | 52,616.4 | +53.3% |
| 1,024 | 8 | 59,936 | 32,749 | 46,934.5 | +43.3% |
| 2,048 | 4 | 54,194 | 30,067 | 43,576.3 | +44.9% |
| 4,096 | 1 | 39,048 | 22,695 | 30,693.3 | +35.2% |
| 8,192 | 1 | 33,170 | 20,066 | 26,513.5 | +32.1% |

### Inference throughput (tokens s-1)

| Sequence length | Batch size | Transformer-220M | Transformer-470M | PlantHelixSeek-470M | Gain vs Transformer-470M |
|---:|---:|---:|---:|---:|---:|
| 512 | 32 | 270,078 | 139,242 | 212,357.8 | +52.5% |
| 1,024 | 32 | 241,390 | 126,466 | 187,540.6 | +48.3% |
| 2,048 | 32 | 201,453 | 111,745 | 163,315.9 | +46.2% |
| 4,096 | 8 | 176,598 | 98,850 | 145,855.5 | +47.6% |
| 8,192 | 1 | 119,999 | 72,011 | 106,664.6 | +48.1% |

### Peak memory (GiB) at batch size 1

| Task | Sequence length | Transformer-220M | Transformer-470M | PlantHelixSeek-470M |
|---|---|---:|---:|---:|
| Training | 512 | 3.923 | 8.818 | 6.149 |
| Training | 1,024 | 4.331 | 8.871 | 6.617 |
| Training | 2,048 | 5.910 | 11.101 | 8.325 |
| Training | 4,096 | 9.069 | 15.875 | 12.009 |
| Training | 8,192 | 15.388 | 25.322 | 19.486 |
| Inference | 512 | 0.408 | 0.950 | 0.905 |
| Inference | 1,024 | 0.418 | 0.966 | 0.915 |
| Inference | 2,048 | 0.438 | 0.994 | 0.935 |
| Inference | 4,096 | 0.477 | 1.053 | 0.975 |
| Inference | 8,192 | 0.555 | 1.170 | 1.053 |

At 8,192 tokens and batch size 1, PlantHelixSeek used 19.49 GiB of peak
training memory compared with 25.32 GiB for Transformer-470M. Training
throughput was 32.1% higher.

## 2. Cross-model inference comparison

All six models used their released checkpoints. NT-v2 uses 6-mers,
PlantDNAMamba2 uses BPE, and the other four models use single nucleotides.
Equal token counts can therefore represent different numbers of bases.
At each input length, we used the same batch size for all models tested.

NT-v2 ran in FP32. Its [model configuration](https://huggingface.co/InstaDeepAI/nucleotide-transformer-v2-500m-multi-species/blob/main/config.json)
sets `max_position_embeddings` to 2,050. The benchmark used the
[tokenizer’s input limit](https://huggingface.co/InstaDeepAI/nucleotide-transformer-v2-500m-multi-species/blob/main/tokenizer_config.json)
of 2,048 tokens and skipped the 4,096- and 8,192-token inputs before the
forward pass. The three tables mark these unmeasured cases as `n/a`.

### Throughput (tokens s-1)

| Sequence length | Batch size | PlantHelixSeek | GENERanno | NT-v2 | PlantCAD2 | PlantDNAMamba2 | PlantGFM |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 32 | 215,139 | 125,698 | 35,954 | 48,343 | 105,013 | 189,487 |
| 1,024 | 16 | 203,731 | 119,349 | 30,855 | 47,996 | 105,583 | 186,804 |
| 2,048 | 8 | 183,730 | 109,050 | 24,052 | 47,876 | 105,816 | 184,164 |
| 4,096 | 4 | 152,882 | 91,845 | n/a | 48,073 | 105,991 | 180,511 |
| 8,192 | 2 | 115,475 | 70,249 | n/a | 47,912 | 106,110 | 174,951 |

### Latency (ms per forward pass)

| Sequence length | Batch size | PlantHelixSeek | GENERanno | NT-v2 | PlantCAD2 | PlantDNAMamba2 | PlantGFM |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 32 | 76.2 | 130.3 | 455.7 | 338.9 | 156.0 | 86.5 |
| 1,024 | 16 | 80.4 | 137.3 | 531.0 | 341.4 | 155.2 | 87.7 |
| 2,048 | 8 | 89.2 | 150.2 | 681.2 | 342.2 | 154.8 | 89.0 |
| 4,096 | 4 | 107.2 | 178.4 | n/a | 340.8 | 154.6 | 90.8 |
| 8,192 | 2 | 141.9 | 233.2 | n/a | 342.0 | 154.4 | 93.6 |

### Peak device memory (MB)

| Sequence length | Batch size | PlantHelixSeek | GENERanno | NT-v2 | PlantCAD2 | PlantDNAMamba2 | PlantGFM |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 32 | 1,234 | 1,439 | 3,497 | 2,103 | 1,446 | 1,397 |
| 1,024 | 16 | 1,232 | 1,440 | 4,528 | 2,095 | 1,430 | 1,402 |
| 2,048 | 8 | 1,231 | 1,440 | 6,591 | 2,091 | 1,422 | 1,411 |
| 4,096 | 4 | 1,231 | 1,441 | n/a | 2,089 | 1,418 | 1,431 |
| 8,192 | 2 | 1,230 | 1,443 | n/a | 2,088 | 1,417 | 1,471 |

At 8,192 tokens and batch size 2, PlantHelixSeek uses 1,230 MB (1.20 GiB),
the lowest peak memory among the five models measured at this length.

## 3. GPU versus HUAWEI Ascend NPU

Both accelerators ran the same PlantHelixSeek-470M weights for forward-only
inference. The Ascend run used a pure-bf16 `AutoModel` base encoder with
fixed-length, unpadded inputs and no `attention_mask`. The last column divides
Ascend throughput by GPU throughput at the same sequence length and batch size.

[Download all 15 measurements](benchmark_data/gpu_npu_inference.csv)

| Tokens | Batch | RTX 5090D tokens/s | VRAM (GiB) | Ascend 910B2 tokens/s | HBM (GiB) | NPU/GPU |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 1 | 24,784 | 0.90 | 4,518 | 0.95 | 0.182 |
| 512 | 2 | 50,233 | 0.91 | 8,846 | 0.97 | 0.176 |
| 512 | 4 | 97,719 | 0.93 | 17,072 | 0.99 | 0.175 |
| 1,024 | 1 | 49,807 | 0.91 | 9,060 | 1.00 | 0.182 |
| 1,024 | 2 | 94,972 | 0.93 | 17,484 | 1.02 | 0.184 |
| 1,024 | 4 | 158,456 | 0.97 | 28,595 | 1.06 | 0.180 |
| 2,048 | 1 | 92,266 | 0.93 | 16,311 | 1.02 | 0.177 |
| 2,048 | 2 | 144,060 | 0.97 | 28,410 | 1.06 | 0.197 |
| 2,048 | 4 | 165,484 | 1.05 | 37,288 | 1.15 | 0.225 |
| 4,096 | 1 | 119,804 | 0.97 | 25,277 | 1.10 | 0.211 |
| 4,096 | 2 | 139,559 | 1.05 | 34,139 | 1.18 | 0.245 |
| 4,096 | 4 | 152,882 | 1.20 | 37,444 | 1.35 | 0.245 |
| 8,192 | 1 | 105,656 | 1.04 | 25,712 | 1.18 | 0.243 |
| 8,192 | 2 | 115,476 | 1.20 | 31,534 | 1.35 | 0.273 |
| 8,192 | 4 | 114,084 | 1.52 | 31,878 | 1.69 | 0.279 |

Only PlantHelixSeek-470M was measured on Ascend. The GPU measurements here and
the architecture comparison in Section 1 come from separate runs.

## 4. Model inclusion and exclusion

The efficiency comparison is an architecture-level comparison, not an
exhaustive comparison of all published plant DNA models. Models were included
if they have 225–493M parameters and can be executed on a 32-GB consumer GPU:

- PlantHelixSeek-470M
- GENERanno-493M
- NT-v2-493M (6-mer; fp32)
- PlantCAD2-Medium (311M published; the bidirectional checkpoint measured here
  contains 621M parameters in total across both strands)
- PlantDNAMamba2-325M (BPE)
- PlantGFM-225M

AgroNT (1B, 6-mer, 1,024-token context) and Evo 2 (7B/40B, 1M context) were
excluded because they fall outside this parameter/context/hardware regime.
Evo 2 (1B) is included only in the fine-tuning benchmark, not in the efficiency
comparison.

## 5. Reproducibility notes

- Throughput is reported as tokens per second for a forward pass (or a training
  step) after warm-up; latency is the median wall-clock time per forward pass.
- Absolute throughput depends on the kernel implementation, batch size and
  driver stack. Comparisons should therefore be made within a table, not across
  tables measured with different batch sizes.
- The architecture-level table (Section 1) uses pure-bf16 inference (AutoModel
  base encoder, SDPA for standard and MLA attention plus FLA `chunk_kda` for
  HelixSeekDelta) and FP32-weight + bf16-autocast training; the cross-model
  table (Section 2) uses the same pure-bf16 inference path with optimized FLA
  kernels. PlantHelixSeek at 8,192 tokens uses 1.053 GiB in Section 1 at batch
  size 1 and 1.20 GiB in Section 2 at batch size 2.
- The GPU/NPU table (Section 3) compares forward-only throughput at identical
  weights. NPU values were measured on HUAWEI Ascend 910B2 (CANN 8.5.1) with
  torch 2.9.0, torch-npu 2.9.0.post2, triton-ascend 3.2.1 and FLA 0.5.1, using
  the pure-bf16 `AutoModel` base encoder on fixed-length unpadded inputs
  without `attention_mask`, bf16 + SDPA for Transformer/MLA layers and
  `fused_recurrent_kda` for KDA layers. Each point is the median of 20 timed
  forward passes after 5 warm-up runs; peak HBM is
  `torch.npu.max_memory_allocated()`.
- Raw benchmark records are in [`docs/benchmark_data/`](benchmark_data/):
  `architecture_speed.csv` and `architecture_memory.csv` for Section 1, and
  `cross_model_inference_summary.csv` and `cross_model_training_summary.csv`
  for Section 2. Section 3 uses `gpu_npu_inference.csv`.

## References

- Kimi Linear: https://arxiv.org/abs/2510.26692
- Gated DeltaNet: https://arxiv.org/abs/2412.06464
- Switch Transformers: Fedus et al., JMLR 2022
- PlantCAD2: https://doi.org/10.1016/j.xgen.2026.101329
- GENERanno: https://doi.org/10.1101/2025.06.04.656
- PlantGFM: https://doi.org/10.1002/advs.75772
- NT-v2: https://doi.org/10.1038/s41592-025-02939-1
- AgroNT: https://doi.org/10.1038/s42003-024-06465-2
- Evo 2: https://doi.org/10.1038/s41586-026-10176-5
