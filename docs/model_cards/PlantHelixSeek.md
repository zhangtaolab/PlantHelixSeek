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
| Layers | 39 (27 Transformer + 9 HelixSeek-Delta + 3 HelixSeek-MLA) |
| Attention heads | 16 |
| Experts | 8 routed experts (top-2 routing) + 1 shared expert |
| Maximum context | 8,192 bp |
| Vocabulary | 11 tokens (A, T, C, G, N and special tokens) |
| Tokenizer | SingleBase (one nucleotide per token) |
| Objective | bidirectional masked language modeling |
| Precision | bf16 |

## Architecture

HelixSeek interleaves three layer types:

- **Transformer layers**: full self-attention for precise positional reasoning.
- **HelixSeek-Delta layers**: Delta Attention (KDA), a linear attention with a
  gated delta rule and O(n) complexity. Adapted from Kimi Linear
  (arXiv:2510.26692) and Gated DeltaNet (arXiv:2412.06464).
- **HelixSeek-MLA layers**: Multi-head Latent Attention (MLA) with KV-cache
  compression. Adapted from DeepSeek-V2 (arXiv:2405.04434) and Kimi Linear
  (arXiv:2510.26692).

The feed-forward network is a sparse mixture of experts with eight routed
experts (top-2 routing) and one shared expert, following Switch Transformers
(Fedus et al., JMLR 2022).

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

| Metric | Value |
|---|---|
| Final validation perplexity | 2.55 |
| Masked-base recovery, 5-95% of context | 57.5% |
| Masked-base recovery, Transformer-470M baseline | 32.4% |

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
