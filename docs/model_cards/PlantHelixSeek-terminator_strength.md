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

# PlantHelixSeek-terminator_strength

Fine-tuned checkpoint of [PlantHelixSeek](https://huggingface.co/zhangtaolab/PlantHelixSeek) (470M parameters) for **regression of terminator strength**.

## Task

- **Type**: regression of terminator strength
- **Label**: continuous strength score
- **Input length**: 170 bp
- **Dataset**: [plant-multi-species-terminator-strength](https://huggingface.co/datasets/zhangtaolab/plant-multi-species-terminator-strength)
- **Training seed**: 42

## Dataset and splits

The checkpoint uses the released `train.csv`, `dev.csv` and `test.csv` splits of `plant-multi-species-terminator-strength` (43,294 / 4,806 / 5,309 sequences). The source of the dataset is described on its dataset card.

## Held-out test metrics

Metrics on the held-out `test.csv` split for the released checkpoint, which was fine-tuned with seed 42.

| Metric | Value |
|---|---:|
| spearmanr | 0.855 |
| r2 | 0.769 |
| mae | 0.350 |
| mse | 0.207 |

## Usage

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer

model = AutoModelForSequenceClassification.from_pretrained(
    "zhangtaolab/PlantHelixSeek-terminator_strength", trust_remote_code=True
)
tokenizer = AutoTokenizer.from_pretrained(
    "zhangtaolab/PlantHelixSeek-terminator_strength", trust_remote_code=True
)
```

Always pass `trust_remote_code=True`; the HelixSeek architecture is registered through the Hugging Face `auto_map` mechanism.

## License

CC-BY-NC 4.0 (research use; contact the authors for commercial licensing).
