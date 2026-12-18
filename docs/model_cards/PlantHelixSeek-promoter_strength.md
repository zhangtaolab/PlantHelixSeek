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

# PlantHelixSeek-promoter_strength

Fine-tuned checkpoint of [PlantHelixSeek](https://huggingface.co/zhangtaolab/PlantHelixSeek) (470M parameters) for **regression of core-promoter strength**.

## Task

- **Type**: regression of core-promoter strength
- **Label**: continuous strength score
- **Input length**: 170 bp
- **Dataset**: [plant-multi-species-promoter-strength](https://huggingface.co/datasets/zhangtaolab/plant-multi-species-promoter-strength)

## Dataset and splits

The checkpoint uses the released `train.csv`, `dev.csv` and `test.csv` splits of `plant-multi-species-promoter-strength` (58,179 / 6,825 / 7,154 sequences). The source of the dataset is described on its dataset card.

## Held-out validation metrics

Metrics on the held-out `dev.csv` split (the split used for checkpoint selection).

| Metric | Value |
|---|---:|
| spearmanr | 0.881 |
| r2 | 0.778 |
| mae | 0.600 |
| mse | 0.609 |

## Usage

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer

model = AutoModelForSequenceClassification.from_pretrained(
    "zhangtaolab/PlantHelixSeek-promoter_strength", trust_remote_code=True
)
tokenizer = AutoTokenizer.from_pretrained(
    "zhangtaolab/PlantHelixSeek-promoter_strength", trust_remote_code=True
)
```

Always pass `trust_remote_code=True`; the HelixSeek architecture is registered through the Hugging Face `auto_map` mechanism.

## License

CC-BY-NC 4.0 (research use; contact the authors for commercial licensing).
