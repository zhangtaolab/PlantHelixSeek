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

# PlantHelixSeek-sequence_conservation

Fine-tuned checkpoint of [PlantHelixSeek](https://huggingface.co/zhangtaolab/PlantHelixSeek) (470M parameters) for **binary classification of conserved sequence**.

## Task

- **Type**: binary classification of conserved sequence
- **Label**: 0 = non-conserved, 1 = conserved
- **Input length**: 1,000 bp
- **Dataset**: [plant-multi-species-sequence-conservation](https://huggingface.co/datasets/zhangtaolab/plant-multi-species-sequence-conservation)

## Dataset and splits

The checkpoint uses the released `train.csv`, `dev.csv` and `test.csv` splits of `plant-multi-species-sequence-conservation` (56,320 / 7,040 / 7,040 sequences). The source of the dataset is described on its dataset card.

## Held-out validation metrics

Metrics on the held-out `dev.csv` split (the split used for checkpoint selection).

| Metric | Value |
|---|---:|
| f1 | 0.914 |
| AUROC | 0.969 |
| AUPRC | 0.970 |
| mcc | 0.828 |
| accuracy | 0.914 |

## Usage

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer

model = AutoModelForSequenceClassification.from_pretrained(
    "zhangtaolab/PlantHelixSeek-sequence_conservation", trust_remote_code=True
)
tokenizer = AutoTokenizer.from_pretrained(
    "zhangtaolab/PlantHelixSeek-sequence_conservation", trust_remote_code=True
)
```

Always pass `trust_remote_code=True`; the HelixSeek architecture is registered through the Hugging Face `auto_map` mechanism.

## License

CC-BY-NC 4.0 (research use; contact the authors for commercial licensing).
