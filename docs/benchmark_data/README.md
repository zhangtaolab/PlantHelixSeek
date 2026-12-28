# Benchmark data

Benchmark records for the tables in [docs/benchmarks.md](../benchmarks.md).

| File | Contents |
|---|---|
| `architecture_speed.csv` | Training and inference throughput (tokens s-1) for Transformer-220M, Transformer-470M and PlantHelixSeek-470M at 512-8,192 tokens. |
| `architecture_memory.csv` | Peak training and inference memory (GiB) for the same three models. |
| `cross_model_inference_summary.csv` | Inference latency, throughput and peak memory for the six-model comparison, across sequence lengths and batch sizes. |
| `cross_model_training_summary.csv` | Training latency, throughput and peak memory for the same models. |
| [`gpu_npu_inference.csv`](gpu_npu_inference.csv) | Forward-only throughput and peak memory on RTX 5090D and Ascend 910B2. |

## Columns

`architecture_speed.csv`: `task` (train or inference), `seq_len`, `batch_size`, `T-MLM-220M`, `T-MLM-470M`, `PlantHelixSeek-SDPA` (tokens s-1).

`architecture_memory.csv` uses `task` and `seq_len` with peak memory in GiB for each model at batch size 1.

`gpu_npu_inference.csv` gives input length in tokens, batch size, tokens per second and peak GiB for each device, and the NPU/GPU throughput ratio.

`cross_model_*_summary.csv`: `model`, `short`, `arch`, `tokenizer`, `dtype`, `num_params_m`, `token_len`, `batch_size`, `median_latency_ms`, `median_tokens_per_sec`, `peak_vram_mb`, `static_vram_mb`, `n_ok`.

## Protocol

The architecture and cross-model benchmarks measure forward passes or training steps after warm-up on an NVIDIA RTX 5090D (32 GB). Both benchmarks use the same BF16 inference path for PlantHelixSeek (SDPA for standard and MLA attention and FLA `chunk_kda` for HelixSeekDelta). Training uses FP32 weights with BF16 autocast. Compare results within each table, where batch sizes are matched at each input length.

NT-v2 ran in FP32. Both the training and inference benchmarks skipped 4,096 and 8,192 tokens before measurement because they exceeded the [NT-v2 input limit](../benchmarks.md#2-cross-model-inference-comparison) (`max_token_len=2048`). The two `cross_model_*` summaries omit these runs.

## Provenance

`architecture_*` files contain the three-model architecture-level benchmark records. `cross_model_*` files contain the six-model benchmark records.

The [GPU/NPU comparison](../benchmarks.md#3-gpu-versus-huawei-ascend-npu) combines the Ascend 910B2 measurements from commit `e08ac6a` with the RTX 5090D columns from `f7fd084`. Ratios use the reported integer throughput values.
