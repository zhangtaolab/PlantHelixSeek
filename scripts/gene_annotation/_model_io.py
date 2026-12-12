"""Model and tokenizer loading for PlantHelixSeek-Anno.

PlantHelixSeek-Anno ships its own model code. We import that code directly via
`importlib` instead of going through HuggingFace dynamic modules, which avoids
the `~/.cache/huggingface/modules` cache being stale or half-populated between
runs. `transformers` remains the only hard dependency for the tokenizer.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIR = REPO_ROOT / "models" / "PlantHelixSeek-Anno"

LABEL_NAMES = {
    0: "O",
    1: "B-CDS", 2: "I-CDS", 3: "L-CDS", 4: "U-CDS",
    5: "B-INTRON", 6: "I-INTRON", 7: "L-INTRON", 8: "U-INTRON",
    9: "B-UTR5", 10: "I-UTR5", 11: "L-UTR5", 12: "U-UTR5",
    13: "B-UTR3", 14: "I-UTR3", 15: "L-UTR3", 16: "U-UTR3",
}
NUM_LABELS = 17
NUM_PHASE = 4


def load_tokenizer(model_dir: Path | str = DEFAULT_MODEL_DIR):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)


def _import_model_code(model_dir: Path):
    parent = str(model_dir.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    pkg = model_dir.name
    try:
        return (importlib.import_module(f"{pkg}.configuration"),
                importlib.import_module(f"{pkg}.model"))
    except ModuleNotFoundError:
        if str(model_dir) not in sys.path:
            sys.path.insert(0, str(model_dir))
        return importlib.import_module("configuration"), importlib.import_module("model")


def load_token_classifier(model_dir: Path | str = DEFAULT_MODEL_DIR,
                          dtype: torch.dtype = torch.bfloat16,
                          device="cuda",
                          attn_implementation: str = "sdpa"):
    model_dir = Path(model_dir)
    configuration, modeling = _import_model_code(model_dir)
    cfg = configuration.HelixSeekConfig.from_pretrained(str(model_dir))
    cfg.num_labels = NUM_LABELS
    cfg.id2label = {i: LABEL_NAMES[i] for i in range(NUM_LABELS)}
    cfg.label2id = {v: k for k, v in LABEL_NAMES.items()}
    model = modeling.HelixSeekForTokenClassification.from_pretrained(
        str(model_dir), config=cfg, torch_dtype=dtype,
        attn_implementation=attn_implementation,
    )
    model.config.use_cache = False
    if device is not None:
        model = model.to(device)
    model.eval()
    return model


class TokenClsWithPhase(nn.Module):
    """Token classifier plus a frozen 4-class reading-frame head."""

    def __init__(self, base: nn.Module, phase_head: nn.Linear):
        super().__init__()
        self.base = base
        self.phase_head = phase_head

    def forward(self, input_ids, attention_mask):
        out = self.base.model(input_ids=input_ids, attention_mask=attention_mask)
        hidden = out.last_hidden_state
        return self.base.classifier(hidden), self.phase_head(hidden)


def load_phase_head(path: Path | str, hidden_size: int = 512,
                    dtype: torch.dtype = torch.bfloat16, device="cuda") -> nn.Linear:
    from safetensors.torch import load_file
    state = load_file(str(path))
    weight = state.get("weight", state.get("phase_head.weight"))
    bias = state.get("bias", state.get("phase_head.bias"))
    if weight is None or bias is None:
        raise ValueError(f"phase head checkpoint {path} lacks weight/bias")
    head = nn.Linear(weight.shape[1], weight.shape[0])
    head.weight.data.copy_(weight.to(torch.float32))
    head.bias.data.copy_(bias.to(torch.float32))
    head = head.to(device=device, dtype=dtype).eval()
    return head


def build_inference_model(model_dir=DEFAULT_MODEL_DIR, phase_ckpt=None,
                          dtype=torch.bfloat16, device="cuda"):
    """Return (model, has_phase). With a phase head the model returns
    (logits, phase_logits), otherwise (logits, None)."""
    base = load_token_classifier(model_dir, dtype=dtype, device=device)
    if phase_ckpt is None:
        return _LogitsOnly(base), False
    head = load_phase_head(phase_ckpt, dtype=dtype, device=device)
    return TokenClsWithPhase(base, head), True


class _LogitsOnly(nn.Module):
    def __init__(self, base: nn.Module):
        super().__init__()
        self.base = base

    def forward(self, input_ids, attention_mask):
        return self.base(input_ids=input_ids, attention_mask=attention_mask).logits, None
