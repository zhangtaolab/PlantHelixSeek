<h1 align="center">
  <a href="docs/model_cards/PlantHelixSeek.md">
    <picture>
      <source media="(max-width: 680px)" srcset="picture/PlantHelixSeek-cover-mobile.jpg">
      <img width="100%" src="picture/PlantHelixSeek-cover.jpg" alt="PlantHelixSeek — A foundation model for plant DNA">
    </picture>
  </a>
</h1>

<p align="center">
  <a href="https://huggingface.co/zhangtaolab/PlantHelixSeek"><strong>Hugging&nbsp;Face</strong></a> &nbsp;·&nbsp;
  <a href="https://www.modelscope.cn/models/zhangtaolab/PlantHelixSeek"><strong>ModelScope</strong></a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick&nbsp;start</a> &nbsp;·&nbsp;
  <a href="#nvidia-gpu-and-huawei-ascend-npu">GPU&nbsp;&amp;&nbsp;NPU</a> &nbsp;·&nbsp;
  <a href="#benchmarks">Benchmarks</a> &nbsp;·&nbsp;
  <a href="#fine-tuned-models">Models</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

<img src="picture/PlantHelixSeek.png" align="right" width="106" alt="PlantHelixSeek logo">

**PlantHelixSeek** is a 470M-parameter DNA foundation model pretrained on **53 plant genomes**.
It combines three forms of attention with a sparse mixture of experts (MoE)
to process up to **8,192 bp** at single-nucleotide resolution.

The same checkpoint supports fine-tuning and inference on **NVIDIA GPUs (CUDA)**
and **Huawei Ascend NPUs (CANN)**. Across [11 prediction tasks](#fine-tuned-models),
the mean test scores on the two platforms differed by at most **0.002**.

<p>
  <a href="picture/PlantHelixSeek-architecture.svg">
    <picture>
      <source media="(max-width: 680px) and (prefers-reduced-motion: no-preference)" srcset="picture/PlantHelixSeek-encoder-mobile-animated.svg">
      <source media="(max-width: 680px)" srcset="picture/PlantHelixSeek-encoder-mobile.svg">
      <source media="(prefers-reduced-motion: no-preference)" srcset="picture/PlantHelixSeek-encoder-animated.svg">
      <img width="100%" src="picture/PlantHelixSeek-encoder.svg" alt="HelixSeek has 470M parameters with about 240M active per token. The 39-layer encoder processes up to 8,192 bp and was pretrained on 16.38 billion nucleotides from 53 plant genomes.">
    </picture>
  </a>
</p>

## The foundation model

During pretraining, PlantHelixSeek predicts masked bases using the sequence on
both sides. The encoder produces a **512-dimensional vector for each nucleotide**.
You can [extract these vectors](#4-extract-per-base-embeddings-in-python),
[recover masked bases](#3-recover-masked-bases) or [fine-tune the encoder](#fine-tuned-models)
for a new task.

The **HelixSeek** encoder repeats a 13-layer unit three times. In each unit, a
Delta layer follows every third Transformer layer. A latent attention layer closes the unit.

| Layer | Count | How it processes the sequence |
|---|---:|---|
| Transformer | 27 | Bidirectional self-attention connects each base to every other base in the window. |
| HelixSeekDelta | 9 | Kimi Delta Attention combines local convolution with gated recurrent updates that scale linearly with sequence length. |
| HelixSeekMLA | 3 | Multi-head latent attention builds keys and values from a compact, 384-dimensional representation. |

The Transformer layers use dense feed-forward networks. In each Delta and MLA
layer, the MoE router sends each token to **2 of 8 experts**
and adds the output of **1 shared expert**. About **240M of 470M parameters**
are active per token.

<details>
<summary><strong>Detailed architecture and expert routing</strong></summary>

<p>
  <a href="picture/PlantHelixSeek-architecture.svg">
    <picture>
      <source media="(max-width: 680px)" srcset="picture/PlantHelixSeek-architecture-mobile.svg">
      <img src="picture/PlantHelixSeek-architecture.svg" alt="PlantHelixSeek has 470M parameters, about 240M active per token. Each of three 13-layer units repeats three Transformer layers and one Delta layer three times, then ends with one MLA layer.">
    </picture>
  </a>
</p>

[Full-size diagram](picture/PlantHelixSeek-architecture.svg) · [Layer dimensions and routing](docs/model_cards/PlantHelixSeek.md#architecture)

</details>

[Base model card](docs/model_cards/PlantHelixSeek.md) · [Model specifications](docs/model_cards/PlantHelixSeek.md#model-details) · [Pretraining corpus](docs/model_cards/PlantHelixSeek.md#training-data)

## NVIDIA GPU and Huawei Ascend NPU

Move the same checkpoint between CUDA and CANN without converting the weights.
Both platforms use the same tokenizer, [Transformers scripts](scripts/huggingface/)
and input files.

<p>
  <a href="picture/PlantHelixSeek-platforms.svg">
    <picture>
      <source media="(max-width: 680px)" srcset="picture/PlantHelixSeek-platforms-mobile.svg">
      <img width="100%" src="picture/PlantHelixSeek-platforms.svg" alt="At 8,192 tokens and batch size 1, the RTX 5090D reached 105,656 tokens/s and the Ascend 910B2 reached 25,712 tokens/s. The largest difference in mean scores across 11 tasks was 0.002.">
    </picture>
  </a>
</p>

Each point represents one task, averaged over three fine-tuning runs per platform.
The dashed line marks equal scores, and some points overlap.
**Nine of 11 tasks** matched to three decimal places. Open chromatin prediction
showed the largest difference (MCC of 0.514 on NVIDIA and 0.512 on Ascend).
[Compare all 11 scores](#fine-tuned-models).

| Platform | PyTorch setup | Inference option |
|---|---|---|
| [![NVIDIA GPU with CUDA](picture/nvidia-cuda.svg)](docs/installation.md#nvidia-gpu-cuda-12x) | [CUDA](docs/installation.md#nvidia-gpu-cuda-12x) | `--device cuda` |
| [![Huawei Ascend NPU with CANN](picture/ascend-cann.svg)](docs/installation.md#huawei-ascend-npu) | [CANN + torch-npu](docs/installation.md#huawei-ascend-npu) · [FLA](docs/installation.md#ascend-npu-override) | `--device npu` |

<details>
<summary><strong>Throughput and peak memory at 8,192 tokens for batch sizes 1, 2 and 4</strong></summary>

We measured forward passes of the base encoder with the same bfloat16 weights.

| Device and metric | Batch 1 | Batch 2 | Batch 4 |
|---|---:|---:|---:|
| RTX 5090D (tokens/s) | 105,656 | 115,476 | 114,084 |
| Ascend 910B2 (tokens/s) | 25,712 | 31,534 | 31,878 |
| RTX 5090D (GiB) | 1.04 | 1.20 | 1.52 |
| Ascend 910B2 (GiB) | 1.18 | 1.35 | 1.69 |

The Delta layers used Flash Linear Attention's `chunk_kda` kernel on NVIDIA
and `fused_recurrent_kda` via `triton-ascend` on Ascend. The first Ascend
inference call can take a few minutes while Triton compiles the kernels.

</details>

[All 15 configurations from 512 to 8,192 tokens](docs/benchmarks.md#3-gpu-versus-huawei-ascend-npu) · [Measurement protocol](docs/benchmarks.md#hardware-and-software) · [Download CSV](docs/benchmark_data/gpu_npu_inference.csv)

## Benchmarks

### Pretraining and masked-base recovery

The **16.38 billion nucleotides** in the pretraining corpus come from 52 flowering
plants and the liverwort *Marchantia polymorpha*. They include 7.81 billion nucleotides from gene
regions, 1.69 billion from cis-regulatory regions and 6.88 billion from
genomic background.

After one epoch, PlantHelixSeek recovered **47.5%** of masked bases,
compared with **32.4%** for the Transformer-only reference. Recovery rose
to **54.8%** after five epochs and **57.5%** after ten. Final perplexity was
**2.55**. [Validation details](docs/model_cards/PlantHelixSeek.md#validation)

### Training and inference efficiency

On an NVIDIA RTX 5090D, we compared PlantHelixSeek with a dense Transformer-470M
at five sequence lengths from 512 to 8,192 tokens. Batch sizes were matched
between models at each length.

<p>
  <a href="docs/benchmarks.md#1-architecture-level-comparison">
    <picture>
      <source media="(max-width: 680px)" srcset="picture/PlantHelixSeek-throughput-mobile.svg">
      <img width="100%" src="picture/PlantHelixSeek-throughput.svg" alt="On an RTX 5090D with matched batch sizes, PlantHelixSeek processed 32–53% more tokens per second during training and 46–53% more during inference than Transformer-470M.">
    </picture>
  </a>
</p>

At 8,192 tokens and batch size 1, peak training memory was **19.49 GiB**
for PlantHelixSeek and **25.32 GiB** for Transformer-470M. The architecture
comparison and the GPU/NPU measurements above come from separate runs.

<details>
<summary><strong>Inference throughput across six DNA foundation models</strong></summary>

This separate benchmark reports tokens per second at a shared batch size
for each input length on the RTX 5090D. Tokenizers differ across models,
so a token can cover different numbers of bases.

NT-v2 ran in FP32. Inputs of 4,096 and 8,192 tokens exceed both the model’s
configured position limit (2,050) and the tokenizer’s input limit (2,048),
so the benchmark skipped them (`n/a`).

| Sequence length | Batch size | PlantHelixSeek | GENERanno | NT-v2 | PlantCAD2 | PlantDNAMamba2 | PlantGFM |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 32 | 215,139 | 125,698 | 35,954 | 48,343 | 105,013 | 189,487 |
| 1,024 | 16 | 203,731 | 119,349 | 30,855 | 47,996 | 105,583 | 186,804 |
| 2,048 | 8 | 183,730 | 109,050 | 24,052 | 47,876 | 105,816 | 184,164 |
| 4,096 | 4 | 152,882 | 91,845 | n/a | 48,073 | 105,991 | 180,511 |
| 8,192 | 2 | 115,475 | 70,249 | n/a | 47,912 | 106,110 | 174,951 |

[Latency and memory by model](docs/benchmarks.md#2-cross-model-inference-comparison)

</details>

[Architecture comparison](docs/benchmarks.md#1-architecture-level-comparison) · [GPU and NPU results](#nvidia-gpu-and-huawei-ascend-npu) · [Benchmark data](docs/benchmark_data/README.md)

## Quick start

### 1. Set up your device

Use Python 3.12 or later. Run the examples from the repository root.

```bash
git clone https://github.com/zhangtaolab/PlantHelixSeek.git
cd PlantHelixSeek
python -m venv .venv
source .venv/bin/activate
```

Choose the installation commands for your accelerator.

<details>
<summary><strong>NVIDIA GPU · CUDA 12.x</strong></summary>

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

</details>

<details>
<summary><strong>Huawei Ascend 910B2 · CANN 9.0.0</strong></summary>

Activate the [CANN runtime](docs/installation.md#huawei-ascend-npu) first.
The final command installs the Ascend-compatible Flash Linear Attention
packages after the shared dependencies.

```bash
python -m pip install torch==2.9.0 torch-npu==2.9.0.post2
python -m pip install triton-ascend==3.2.1 pybind11 \
    --extra-index-url https://triton-ascend.osinfra.cn/pypi/simple
python -m pip install -r requirements.txt
python -m pip install flash-linear-attention==0.5.1 fla-core==0.5.1
```

</details>

For local debugging, see [CPU](docs/installation.md#cpu-only) and
[Apple Silicon](docs/installation.md#apple-silicon-macos-mps) setup.

### 2. Download and verify the base model

Download the checkpoint from Hugging Face or ModelScope, then verify it.

```bash
hf download zhangtaolab/PlantHelixSeek --local-dir models/PlantHelixSeek
```

<details>
<summary>Download from ModelScope instead</summary>

```bash
modelscope download --model zhangtaolab/PlantHelixSeek --local_dir models/PlantHelixSeek
```

</details>

```bash
python scripts/huggingface/verify_install.py --model_path models/PlantHelixSeek --device auto
```

The verification script loads the checkpoint and runs a masked-base prediction.
To select the device explicitly, replace `--device auto` with `--device cuda`
or `--device npu`.

### 3. Recover masked bases

```bash
python scripts/huggingface/inference.py \
    --model_path models/PlantHelixSeek \
    --device auto --torch_dtype bfloat16 \
    --input_file data/test_data/inference_example.jsonl \
    --output_file tmp/mask_recovery.jsonl
```

Each output record contains the reconstructed sequence (`predicted_sequence`)
and the ranked bases and probabilities for each masked position (`mask_predictions`).

### 4. Extract per-base embeddings in Python

Use `AutoModel` to access the encoder. This example omits special tokens so
the output positions line up with the 128 input bases.

```python
import torch
from transformers import AutoModel
from scripts.huggingface.common import get_device, load_tokenizer

path = "models/PlantHelixSeek"
device = get_device("auto")
tokenizer = load_tokenizer(path)
model = AutoModel.from_pretrained(
    path, trust_remote_code=True, torch_dtype=torch.bfloat16
).to(device).eval()

sequence = "ACGT" * 32
inputs = tokenizer(sequence, add_special_tokens=False, return_tensors="pt").to(device)
with torch.inference_mode():
    embeddings = model(**inputs).last_hidden_state

print(tuple(embeddings.shape))  # (1, 128, 512)
```

[Masked language modeling in Python](docs/usage.md#python-api) · [Sequence embeddings and scoring with DNALLM](scripts/dnallm/README.md) · [CLI reference](docs/usage.md#command-line-tools)

## Fine-tuned models

Choose a checkpoint for sequence classification, regression or
[genome-wide prediction](#genome-wide-applications).

<p>
  <a href="docs/model_cards/README.md">
    <picture>
      <source media="(max-width: 680px)" srcset="picture/PlantHelixSeek-applications-mobile.svg">
      <img width="100%" src="picture/PlantHelixSeek-applications.svg" alt="Eight classifiers and three regressors score sequences. PlantHelixSeek-Anno predicts gene structures and PlantHelixSeek-CRE produces regulatory tracks.">
    </picture>
  </a>
</p>

### Sequence classification and regression

We evaluated 11 models on 11 tasks across [nine dataset collections](docs/finetune_datasets.md#dataset-catalog).
PlantHelixSeek ranked **first on seven tasks** and **in the top three on all 11**,
based on the unrounded NVIDIA mean test scores in Supplemental Table 18.

The table compares **NVIDIA GPU** and **Huawei Ascend NPU** test scores
averaged over three fine-tuning runs (seeds 42, 43 and 44), as reported in
Figure 3 and Supplemental Figure 14.
The [released checkpoints](docs/finetune_datasets.md#test-results) on Hugging Face (HF)
and ModelScope (MS) use seed 42. Each task links to its model card and individual score.

| Task and metric | GPU | NPU | Weights |
|---|---:|---:|---|
| [Open chromatin](docs/model_cards/PlantHelixSeek-open_chromatin.md) (MCC) | 0.514 | 0.512 | [HF](https://huggingface.co/zhangtaolab/PlantHelixSeek-open_chromatin) · [MS](https://www.modelscope.cn/models/zhangtaolab/PlantHelixSeek-open_chromatin) |
| [Core promoter](docs/model_cards/PlantHelixSeek-core_promoter.md) (F1) | 0.828 | 0.828 | [HF](https://huggingface.co/zhangtaolab/PlantHelixSeek-core_promoter) · [MS](https://www.modelscope.cn/models/zhangtaolab/PlantHelixSeek-core_promoter) |
| [Sequence conservation](docs/model_cards/PlantHelixSeek-sequence_conservation.md) (F1) | 0.920 | 0.920 | [HF](https://huggingface.co/zhangtaolab/PlantHelixSeek-sequence_conservation) · [MS](https://www.modelscope.cn/models/zhangtaolab/PlantHelixSeek-sequence_conservation) |
| [lncRNA](docs/model_cards/PlantHelixSeek-lncRNA.md) (F1) | 0.906 | 0.906 | [HF](https://huggingface.co/zhangtaolab/PlantHelixSeek-lncRNA) · [MS](https://www.modelscope.cn/models/zhangtaolab/PlantHelixSeek-lncRNA) |
| [Translation on/off](docs/model_cards/PlantHelixSeek-translation_onoff.md) (F1) | 0.626 | 0.626 | [HF](https://huggingface.co/zhangtaolab/PlantHelixSeek-translation_onoff) · [MS](https://www.modelscope.cn/models/zhangtaolab/PlantHelixSeek-translation_onoff) |
| [Translation level](docs/model_cards/PlantHelixSeek-translation_absolute.md) (Spearman ρ) | 0.326 | 0.326 | [HF](https://huggingface.co/zhangtaolab/PlantHelixSeek-translation_absolute) · [MS](https://www.modelscope.cn/models/zhangtaolab/PlantHelixSeek-translation_absolute) |
| [H3K4me3](docs/model_cards/PlantHelixSeek-H3K4me3.md) (F1) | 0.912 | 0.913 | [HF](https://huggingface.co/zhangtaolab/PlantHelixSeek-H3K4me3) · [MS](https://www.modelscope.cn/models/zhangtaolab/PlantHelixSeek-H3K4me3) |
| [H3K27ac](docs/model_cards/PlantHelixSeek-H3K27ac.md) (F1) | 0.829 | 0.829 | [HF](https://huggingface.co/zhangtaolab/PlantHelixSeek-H3K27ac) · [MS](https://www.modelscope.cn/models/zhangtaolab/PlantHelixSeek-H3K27ac) |
| [H3K27me3](docs/model_cards/PlantHelixSeek-H3K27me3.md) (F1) | 0.792 | 0.792 | [HF](https://huggingface.co/zhangtaolab/PlantHelixSeek-H3K27me3) · [MS](https://www.modelscope.cn/models/zhangtaolab/PlantHelixSeek-H3K27me3) |
| [Promoter strength](docs/model_cards/PlantHelixSeek-promoter_strength.md) (Spearman ρ) | 0.886 | 0.886 | [HF](https://huggingface.co/zhangtaolab/PlantHelixSeek-promoter_strength) · [MS](https://www.modelscope.cn/models/zhangtaolab/PlantHelixSeek-promoter_strength) |
| [Terminator strength](docs/model_cards/PlantHelixSeek-terminator_strength.md) (Spearman ρ) | 0.856 | 0.856 | [HF](https://huggingface.co/zhangtaolab/PlantHelixSeek-terminator_strength) · [MS](https://www.modelscope.cn/models/zhangtaolab/PlantHelixSeek-terminator_strength) |

[Hugging Face collection](https://huggingface.co/collections/zhangtaolab/planthelixseek) · [Model cards](docs/model_cards/README.md) · [Dataset cards](docs/dataset_cards/README.md) · [Download datasets and checkpoints](docs/finetune_datasets.md#download) · [Training settings](docs/finetune_datasets.md#training-protocol)

<details>
<summary><strong>Fine-tune a classifier and run predictions on the bundled examples</strong></summary>

The sample dataset checks the training and prediction workflow. Use the
[full splits](docs/finetune_datasets.md#download) for benchmark runs.

```bash
python scripts/huggingface/finetune.py \
    --pretrained_model models/PlantHelixSeek \
    --dataset_dir data/test_data/finetune_example_data \
    --output_dir tmp/finetune_output \
    --device_target auto --tokens_length 512 --num_train_epochs 3

python scripts/huggingface/predict.py \
    --model_path tmp/finetune_output \
    --input_file data/test_data/predict_example.csv \
    --output_file tmp/predictions.csv \
    --device auto
```

</details>

### Genome-wide applications

Two additional checkpoints apply the same backbone to whole genomes. Both pipelines read FASTA files.

| Model | Prediction | Output | Weights | Data |
|---|---|---|---|---|
| [PlantHelixSeek-Anno](scripts/gene_annotation/README.md) | Gene structure | GFF3 | [HF](https://huggingface.co/zhangtaolab/PlantHelixSeek-Anno) · [MS](https://www.modelscope.cn/models/zhangtaolab/PlantHelixSeek-Anno) | [HF](https://huggingface.co/datasets/zhangtaolab/PlantHelixSeek-Anno) · [MS](https://www.modelscope.cn/datasets/zhangtaolab/PlantHelixSeek-Anno) |
| [PlantHelixSeek-CRE](scripts/cis_regulatory/README.md) | Cis-regulatory elements | BigWig, BED | [HF](https://huggingface.co/zhangtaolab/PlantHelixSeek-CRE) · [MS](https://www.modelscope.cn/models/zhangtaolab/PlantHelixSeek-CRE) | [HF](https://huggingface.co/datasets/zhangtaolab/PlantHelixSeek-CRE) · [MS](https://www.modelscope.cn/datasets/zhangtaolab/PlantHelixSeek-CRE) |

## Citation

<details>
<summary>BibTeX</summary>

```bibtex
@article{Wu2026PlantHelixSeek,
  title   = {PlantHelixSeek learns transferable genome representations that capture conserved genome grammar for functional interpretation across plant species},
  author  = {Wu, YueChao and He, Yao and Chen, Long and Liu, YongQiang and Wang, Tao and Zhao, Hai and Zhang, Yong and Zhang, Tao},
}
```

</details>

<details>
<summary>Acknowledgments</summary>

- **[Kimi Linear](https://arxiv.org/abs/2510.26692)** — Kimi Delta Attention (KDA)
- **[Gated DeltaNet](https://arxiv.org/abs/2412.06464)** — Gated delta rule for linear attention
- **[DeepSeek-V2](https://arxiv.org/abs/2405.04434)** — Multi-head Latent Attention (MLA)
- **[Switch Transformers](https://jmlr.org/papers/v23/21-0998.html)** — Sparse mixture-of-experts routing
- **[Flash Linear Attention (FLA)](https://github.com/fla-org/flash-linear-attention)** — Efficient chunkwise kernels for KDA layers
- **[Hugging Face Transformers](https://github.com/huggingface/transformers)** — Model loading, training, and inference framework
- **[DNALLM](https://github.com/zhangtaolab/dnallm)** — High-level DNA language model toolkit

</details>

## License and contact

[MIT](LICENSE) for code · [CC BY-NC 4.0](docs/model_cards/PlantHelixSeek.md#license) for model weights · [Contact the authors](mailto:wuyuechao@zhangtaolab.org) for commercial licensing
