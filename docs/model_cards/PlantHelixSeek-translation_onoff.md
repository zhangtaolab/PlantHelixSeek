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

# PlantHelixSeek-translation_onoff

Fine-tuned checkpoint of [PlantHelixSeek](https://huggingface.co/zhangtaolab/PlantHelixSeek) (470M parameters) for **binary classification of translation on/off state**.

## Task

- **Type**: binary classification of translation on/off state
- **Label**: 0 = off, 1 = on
- **Input length**: 500 bp
- **Dataset**: [cross_species_leaf_on_off_translation](https://huggingface.co/datasets/zhangtaolab/cross_species_leaf_on_off_translation)
- **Training seed**: 42

## Dataset and splits

The checkpoint uses the released `train.csv`, `dev.csv` and `test.csv` splits of `cross_species_leaf_on_off_translation` (21,894 / 5,492 / 39,035 sequences). The source of the dataset is described on its dataset card.

## Held-out test metrics

Metrics on the held-out `test.csv` split for the released checkpoint, which was fine-tuned with seed 42.

| Metric | Value |
|---|---:|
| f1 | 0.625 |
| AUROC | 0.685 |
| AUPRC | 0.582 |
| mcc | 0.260 |
| accuracy | 0.586 |

## Usage

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer

model = AutoModelForSequenceClassification.from_pretrained(
    "zhangtaolab/PlantHelixSeek-translation_onoff", trust_remote_code=True
)
tokenizer = AutoTokenizer.from_pretrained(
    "zhangtaolab/PlantHelixSeek-translation_onoff", trust_remote_code=True
)
```

Always pass `trust_remote_code=True`; the HelixSeek architecture is registered through the Hugging Face `auto_map` mechanism.

## License

CC-BY-NC 4.0 (research use; contact the authors for commercial licensing).
