---
license: cc-by-nc-4.0
library_name: transformers
language:
- en
tags:
- dna
- plant
- genomics
- language-model
- mixture-of-experts
pipeline_tag: fill-mask
base_model: []
---

# PlantHelixSeek

PlantHelixSeek is a 470M-parameter plant DNA foundation model pretrained with
masked language modeling (MLM) at single-nucleotide resolution on 53 plant
genomes. It is the base model for the PlantHelixSeek fine-tuned checkpoints.

## Model details

| Property | Value |
|---|---|
| Total parameters | 470M |
| Active parameters per token | 240M |
| Hidden size | 512 |
| Layers | 39 (27 Transformer + 9 HelixSeekDelta + 3 HelixSeekMLA) |
| Attention heads | 16 in Transformer, 8 in HelixSeekDelta, 16 in HelixSeekMLA |
| Experts per MoE layer | 8 routed experts (top-2 routing) + 1 shared expert |
| Maximum context | 8,192 bp |
| Vocabulary | 11 tokens (A, T, C, G, N and special tokens) |
| Tokenizer | SingleBase (one nucleotide per token) |
| Objective | bidirectional masked language modeling |
| Pretraining precision | bf16 mixed precision |

## Architecture

HelixSeek is the architecture. PlantHelixSeek is the checkpoint pretrained
on 53 plant genomes. Its encoder stacks three 13-layer units. Each unit
repeats three Transformer layers followed by one HelixSeekDelta layer three
times, then ends with one HelixSeekMLA layer.

| Layer | Attention | Feed-forward network |
|---|---|---|
| Transformer × 27 | Bidirectional self-attention, 16 heads of 32 dimensions | Dense |
| HelixSeekDelta × 9 | Kimi Delta Attention, 8 heads of 64 dimensions | Sparse MoE |
| HelixSeekMLA × 3 | Bidirectional latent attention, 16 heads with 96-dimensional queries and keys and 64-dimensional values | Sparse MoE |

The Delta layers apply causal depthwise convolutions before gated recurrent
updates. The Transformer and MLA layers supply bidirectional context. MLA
projects a 384-dimensional latent vector to per-head keys and values and
concatenates a shared 32-dimensional component to each key.

In the 12 MoE layers, a sigmoid router selects two of eight experts per token.
The router normalizes the two weights to sum to one. The layer adds
the output of an always-active shared expert to the weighted sum.
The dense feed-forward networks and the experts have an intermediate
size of 2,048. Final RMSNorm and the language modeling head produce
11 logits per position.

The architecture is implemented in the model repository and loaded through
`trust_remote_code=True`. The custom modules are registered through the
Hugging Face `auto_map` in `config.json`.

## Training data

The pretraining corpus contains 16.38 billion nucleotides from 53 plant
genomes: 52 angiosperms and the liverwort *Marchantia polymorpha*. The corpus
combines gene regions (7.81 billion nucleotides), cis-regulatory regions
(1.69 billion nucleotides) and genomic background (6.88 billion nucleotides).
Genomes and annotations were obtained from Ensembl Plants release 62.

## Validation

Masked-base recovery was evaluated at relative positions from 5% to 95%
of the sequence length. Both models have a measurement at epoch 1.

| Pretraining epoch | PlantHelixSeek | Transformer-only reference |
|---:|---:|---:|
| 1 | 47.5% | 32.4% |
| 5 | 54.8% | — |
| 10 | 57.5% | — |

The final perplexity was 2.55. Dashes indicate unreported measurements.

## Usage

```python
from transformers import AutoModelForMaskedLM, AutoTokenizer
import torch

model = AutoModelForMaskedLM.from_pretrained(
    "zhangtaolab/PlantHelixSeek", trust_remote_code=True
)
tokenizer = AutoTokenizer.from_pretrained(
    "zhangtaolab/PlantHelixSeek", trust_remote_code=True
)

seq = "ATCGGCTAAGCCT<mask>GTCAGTTACCGATCG"
inputs = tokenizer(seq, return_tensors="pt")
with torch.no_grad():
    logits = model(**inputs).logits
```

## License

CC-BY-NC 4.0 (research use; contact the authors for commercial licensing).
