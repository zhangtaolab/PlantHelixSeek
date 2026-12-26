---
license: cc-by-nc-4.0
library_name: transformers
base_model: zhangtaolab/PlantHelixSeek
tags:
- dna
- plant
- genomics
- language-model
- sequence-classification
pipeline_tag: text-classification
---

# PlantHelixSeek-lncRNA

Fine-tuned checkpoint of [PlantHelixSeek](https://huggingface.co/zhangtaolab/PlantHelixSeek) (470M parameters) for **binary classification of long non-coding RNAs**.

## Task

- **Type**: binary classification of long non-coding RNAs
- **Label**: 0 = coding, 1 = lncRNA
- **Input length**: up to 2,000 bp
- **Dataset**: [plant-multi-species-lncRNAs](https://huggingface.co/datasets/zhangtaolab/plant-multi-species-lncRNAs)
- **Training seed**: 42

## Dataset and splits

The checkpoint uses the released `train.csv`, `dev.csv` and `test.csv` splits of `plant-multi-species-lncRNAs` (40,248 / 5,028 / 5,032 sequences). The source of the dataset is described on its dataset card.

## Held-out test metrics

Metrics on the held-out `test.csv` split for the released checkpoint, which was fine-tuned with seed 42.

| Metric | Value |
|---|---:|
| f1 | 0.908 |
| AUROC | 0.945 |
| AUPRC | 0.947 |
| mcc | 0.782 |
| accuracy | 0.892 |

## Usage

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer

model = AutoModelForSequenceClassification.from_pretrained(
    "zhangtaolab/PlantHelixSeek-lncRNA", trust_remote_code=True
)
tokenizer = AutoTokenizer.from_pretrained(
    "zhangtaolab/PlantHelixSeek-lncRNA", trust_remote_code=True
)
```

Always pass `trust_remote_code=True`; the HelixSeek architecture is registered through the Hugging Face `auto_map` mechanism.

## License

CC-BY-NC 4.0 (research use; contact the authors for commercial licensing).
