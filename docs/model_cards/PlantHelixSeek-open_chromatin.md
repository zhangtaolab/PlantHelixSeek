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

# PlantHelixSeek-open_chromatin

Fine-tuned checkpoint of [PlantHelixSeek](https://huggingface.co/zhangtaolab/PlantHelixSeek) (470M parameters) for **three-class classification of open-chromatin state**.

## Task

- **Type**: three-class classification of open-chromatin state
- **Label**: 0, 1, 2 (three chromatin classes)
- **Input length**: up to 3,000 bp
- **Dataset**: [plant-multi-species-open-chromatin](https://huggingface.co/datasets/zhangtaolab/plant-multi-species-open-chromatin)
- **Training seed**: 42

## Dataset and splits

The checkpoint uses the released `train.csv`, `dev.csv` and `test.csv` splits of `plant-multi-species-open-chromatin` (118,800 / 14,850 / 14,850 sequences). The source of the dataset is described on its dataset card.

## Held-out test metrics

Metrics on the held-out `test.csv` split for the released checkpoint, which was fine-tuned with seed 42.

| Metric | Value |
|---|---:|
| f1 | 0.673 |
| AUROC | 0.850 |
| AUPRC | 0.763 |
| mcc | 0.511 |
| accuracy | 0.673 |

## Usage

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer

model = AutoModelForSequenceClassification.from_pretrained(
    "zhangtaolab/PlantHelixSeek-open_chromatin", trust_remote_code=True
)
tokenizer = AutoTokenizer.from_pretrained(
    "zhangtaolab/PlantHelixSeek-open_chromatin", trust_remote_code=True
)
```

Always pass `trust_remote_code=True`; the HelixSeek architecture is registered through the Hugging Face `auto_map` mechanism.

## License

CC-BY-NC 4.0 (research use; contact the authors for commercial licensing).
