# Using PlantHelixSeek

Complete [installation](installation.md) first. Run commands from the repository root.

## Checkpoints

```bash
# Base model
huggingface-cli download zhangtaolab/PlantHelixSeek --local-dir ./models/PlantHelixSeek

# Fine-tuned checkpoint (save under models/finetuned/)
huggingface-cli download zhangtaolab/PlantHelixSeek-lncRNA \
    --local-dir ./models/finetuned/PlantHelixSeek-lncRNA
```

ModelScope also hosts the checkpoints.

```bash
modelscope download --model zhangtaolab/PlantHelixSeek --local_dir ./models/PlantHelixSeek
modelscope download --model zhangtaolab/PlantHelixSeek-lncRNA --local_dir ./models/finetuned/PlantHelixSeek-lncRNA
```

The base model uses custom Transformers modules registered through `auto_map`.
Set `trust_remote_code=True` when loading the official checkpoint.

## Python API

```python
from transformers import AutoModelForMaskedLM, AutoTokenizer
import torch

# Load from local path or HuggingFace Hub
model_path = "models/PlantHelixSeek"  # or "zhangtaolab/PlantHelixSeek"
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
model = AutoModelForMaskedLM.from_pretrained(model_path, trust_remote_code=True)

# Select a device
if torch.cuda.is_available():
    device = torch.device("cuda")
elif getattr(torch, "npu", None) and torch.npu.is_available():
    device = torch.device("npu")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
model = model.to(device).eval()

# Mask recovery: predict masked nucleotides
seq = "ATCGGCTAAGCCT<mask>GTCAGTTACCGATCG"
inputs = tokenizer(seq, return_tensors="pt")
inputs = {k: v.to(device) for k, v in inputs.items()}
with torch.no_grad():
    logits = model(**inputs).logits

mask_pos = (inputs["input_ids"][0] == tokenizer.mask_token_id).nonzero()[0]
predicted = logits[0, mask_pos].argmax(-1)
print(tokenizer.convert_ids_to_tokens(predicted))
```

## Command-line tools

The [inference](../scripts/huggingface/inference.py), [prediction](../scripts/huggingface/predict.py)
and [verification](../scripts/huggingface/verify_install.py) scripts accept `--device`.
The [fine-tuning script](../scripts/huggingface/finetune.py) accepts `--device_target`.
Choose `auto`, `cuda`, `npu`, `mps` or `cpu`. Use CUDA or Ascend for accelerated inference.

### Mask recovery

```bash
python scripts/huggingface/inference.py \
    --model_path models/PlantHelixSeek \
    --input_file data/test_data/inference_example.jsonl \
    --output_file tmp/mask_recovery.jsonl \
    --top_k 5
```

### Fine-tuning and prediction

The bundled data is a small smoke test. For full experiments, see the
[dataset guide](finetune_datasets.md).

```bash
python scripts/huggingface/finetune.py \
    --pretrained_model models/PlantHelixSeek \
    --dataset_dir data/test_data/finetune_example_data \
    --output_dir tmp/finetune_output \
    --tokens_length 512 \
    --num_train_epochs 3
```

### Prediction

```bash
python scripts/huggingface/predict.py \
    --model_path tmp/finetune_output \
    --input_file data/test_data/predict_example.csv \
    --output_file tmp/predictions.csv
```

## DNALLM

The [DNALLM](https://github.com/zhangtaolab/dnallm) package provides higher-level
APIs for common DNA model operations — embeddings, scoring, mutagenesis, and
interpretability — with a single unified interface.

```bash
pip install dnallm
```

```python
from dnallm import DNAInference

inferencer = DNAInference(
    model_path="models/PlantHelixSeek",
    trust_remote_code=True,
    device="auto",
)

# 1. Extract embeddings (mean-pooled sequence representations)
emb = inferencer.get_embeddings(
    inputs=["ATCGGCTAAGCCTGTCAGTT", "GGCCCATTGCATGCAATGCAT"],
    reduce_strategy="mean",
)

# 2. Score sequences (cross-entropy loss — lower = more likely)
scores = inferencer.scoring(
    inputs=["ATCGGCTAAGCCTGTCAGTT", "GGCCCATTGCATGCAATGCAT"],
    score_type="loss",
)
```

```bash
# 3. Saturation mutagenesis scan (identify functional positions)
python scripts/dnallm/mutagenesis.py \
    --model_path tmp/finetune_output \
    --sequence ATCGGCTAAGCCTGTCAGTTACCGATCG \
    --output_dir tmp/mutagenesis

# 4. Model interpretability (Captum Integrated Gradients)
python scripts/dnallm/interpret.py \
    --model_path tmp/finetune_output \
    --sequence ATCGGCTAAGCCTGTCAGTTACCGATCG \
    --method integrated_gradients \
    --output_dir tmp/interpret
```

See [DNALLM examples](../scripts/dnallm/README.md) for the full list.
For masked-base recovery use the Transformers inference script above.
