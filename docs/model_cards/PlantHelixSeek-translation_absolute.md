---
license: cc-by-nc-4.0
library_name: transformers
base_model: zhangtaolab/PlantHelixSeek
tags:
- dna
- plant
- genomics
- language-model
- regression
---

# PlantHelixSeek-translation_absolute

Fine-tuned checkpoint of [PlantHelixSeek](https://huggingface.co/zhangtaolab/PlantHelixSeek) (470M parameters) for **regression of absolute translation level**.

## Task

- **Type**: regression of absolute translation level
- **Label**: continuous translation-level score
- **Input length**: 500 bp
- **Dataset**: [cross_species_leaf_absolute_translation](https://huggingface.co/datasets/zhangtaolab/cross_species_leaf_absolute_translation)
- **Training seed**: 42

## Dataset and splits

The checkpoint uses the released `train.csv`, `dev.csv` and `test.csv` splits of `cross_species_leaf_absolute_translation` (21,894 / 5,492 / 39,035 sequences). The source of the dataset is described on its dataset card.

## Held-out test metrics

Metrics on the held-out `test.csv` split for the released checkpoint, which was fine-tuned with seed 42.

| Metric | Value |
|---|---:|
| spearmanr | 0.326 |
| r2 | 0.045 |
| mae | 0.509 |
| mse | 0.455 |

## Usage

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer

model = AutoModelForSequenceClassification.from_pretrained(
    "zhangtaolab/PlantHelixSeek-translation_absolute", trust_remote_code=True
)
tokenizer = AutoTokenizer.from_pretrained(
    "zhangtaolab/PlantHelixSeek-translation_absolute", trust_remote_code=True
)
```

Always pass `trust_remote_code=True`; the HelixSeek architecture is registered through the Hugging Face `auto_map` mechanism.

## License

CC-BY-NC 4.0 (research use; contact the authors for commercial licensing).
