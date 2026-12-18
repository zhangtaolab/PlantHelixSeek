---
license: cc-by-nc-4.0
library_name: transformers
base_model: zhangtaolab/PlantHelixSeek
tags:
- dna
- plant
- genomics
- gene-annotation
- token-classification
pipeline_tag: token-classification
---

# PlantHelixSeek-Anno

Fine-tuned from [PlantHelixSeek](https://huggingface.co/zhangtaolab/PlantHelixSeek)
for nucleotide-resolution gene structure prediction. Each nucleotide is
assigned one of 17 BILOU labels covering CDS, intron, 5' UTR, 3' UTR and
intergenic regions.

## Task

- **Type**: token classification (17-class BILOU)
- **Labels**: `O`; `B/I/L/U-CDS`; `B/I/L/U-INTRON`; `B/I/L/U-UTR5`; `B/I/L/U-UTR3`
- **Input**: 8,192 bp windows with a 4,096 bp step

## Training data

Gene models from 13 plant species were converted from GFF3 annotations into
BILOU labels. Training and validation chromosomes were separated at the
chromosome level. Intergenic windows were down-sampled to approximately 15% of
the training set. See the manuscript Methods for the gene-filtering criteria.

## Usage

```python
from transformers import AutoModelForTokenClassification, AutoTokenizer

model = AutoModelForTokenClassification.from_pretrained(
    "zhangtaolab/PlantHelixSeek-Anno", trust_remote_code=True
)
tokenizer = AutoTokenizer.from_pretrained(
    "zhangtaolab/PlantHelixSeek-Anno", trust_remote_code=True
)
```

The genome-wide prediction and GFF3 decoding pipeline is in
[`scripts/gene_annotation/`](https://github.com/zhangtaolab/PlantHelixSeek/tree/dev/scripts/gene_annotation).

## License

CC-BY-NC 4.0 (research use; contact the authors for commercial licensing).
