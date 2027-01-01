#!/usr/bin/env python3
"""Whole-genome sliding-window inference for PlantHelixSeek-Anno.

One script for every inference mode:

  --stitch avg      overlap-averaged probabilities (default, stride 4096)
  --stitch center   center-slice, no averaging (fast)

  --emit new        probs17 + phase                     -> splice graph decoder
  --emit repo       17-class probabilities + predictions -> pred_to_gff3.py
  --emit both       explicitly request both formats

The default export matches the stitch mode (avg: new, center: repo).

Runs single-process, sharded (--shard-id/--num-shards), or multi-GPU/NPU via
torchrun (one process per device, chromosomes round-robin). Optional CRF
(--use-crf/--crf-path, center mode only) and --genic-bias.

Each contig -> <output-dir>[/<species>]/<contig>.npz. Existing outputs are
skipped with --skip-existing.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import time
from contextlib import ExitStack
from datetime import timedelta
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

if __package__:
    from . import _model_io
    from .annotation_io import read_fasta, save_probabilities
else:
    import _model_io
    from annotation_io import read_fasta, save_probabilities

try:
    import torch_npu  # noqa: F401

    _HAS_TORCH_NPU = True
except ImportError:
    _HAS_TORCH_NPU = False

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}

WINDOW_SIZE_DEFAULT = 8192
WINDOW_STEP_DEFAULT = 4096
MODEL_INPUT_LENGTH = WINDOW_SIZE_DEFAULT + 2
COMPLEMENT_MAP = str.maketrans("ACGTacgt", "TGCAtgca")
_B_SWAP_L = np.array([0, 3, 2, 1, 4, 7, 6, 5, 8, 11, 10, 9, 12, 15, 14, 13, 16], dtype=np.int32)

logger = logging.getLogger(__name__)


def select_device(requested=None):
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if _HAS_TORCH_NPU and torch.npu.is_available():
        return torch.device("npu:0")
    return torch.device("cpu")


def setup_distributed(requested=None) -> tuple[int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        if torch.cuda.is_available():
            backend = "nccl"
        elif _HAS_TORCH_NPU and torch.npu.is_available():
            backend = "hccl"
        else:
            backend = "gloo"
        dist.init_process_group(backend=backend, timeout=timedelta(hours=12))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        elif _HAS_TORCH_NPU and torch.npu.is_available():
            torch.npu.set_device(local_rank)
            device = torch.device(f"npu:{local_rank}")
        else:
            device = torch.device("cpu")
        logger.info(
            "Distributed: rank=%d/%d device=%s backend=%s", rank, world_size, device, backend
        )
    else:
        rank, world_size = 0, 1
        device = select_device(requested)
        logger.info("Single-process: device=%s", device)
    return rank, world_size, device


def cleanup_distributed(world_size: int) -> None:
    if world_size > 1 and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def revcomp(seq: str) -> str:
    return seq.translate(COMPLEMENT_MAP)[::-1]


def window_starts(length: int, window: int, stride: int) -> list[int]:
    """Anchor the last window at the end, even for an unequal final step."""
    if length < 1 or not 0 < stride <= window:
        raise ValueError("Expected a nonempty sequence and 0 < stride <= window")
    last = max(length - window, 0)
    return [*range(0, last, stride), last]


def _keep_kda_mask(_layer, args, kwargs):
    """Keep KDA's packed-sequence path when SDPA runs without a mask."""
    if kwargs.get("attention_mask") is None:
        hidden = args[0] if args else kwargs["hidden_states"]
        kwargs["attention_mask"] = hidden.new_ones(hidden.shape[:2], dtype=torch.long)
    return args, kwargs


class AveragedPredictor:
    """Average overlapping windows and keep both heads in genomic order."""

    def __init__(
        self, model, tokenizer, device, dtype, batch_size, stride, *, legacy_attention_mask=False
    ):
        self.model = model
        self.device = device
        self.dtype = dtype
        self.batch_size = batch_size
        self.stride = stride
        self._kda_layers = []
        if device.type in ("cuda", "npu") and not legacy_attention_mask:
            backbone = getattr(getattr(model, "base", None), "model", None)
            self._kda_layers = [
                layer
                for layer in getattr(backbone, "layers", ())
                if getattr(layer, "is_linear_attn", False)
            ]
        self.vocab = np.full(256, tokenizer.convert_tokens_to_ids("N"), dtype=np.int64)
        for base in "ATCGN":
            self.vocab[ord(base)] = tokenizer.convert_tokens_to_ids(base)
        self.cls, self.eos = tokenizer.cls_token_id, tokenizer.eos_token_id
        if tokenizer("ATCGN")["input_ids"] != [self.cls, *self._encode("ATCGN"), self.eos]:
            raise ValueError("Expected the PlantHelixSeek-Anno nucleotide tokenizer")

    def _encode(self, seq):
        return self.vocab[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]

    @torch.inference_mode()
    def _strand(self, seq, offsets, reverse):
        width = WINDOW_SIZE_DEFAULT
        total = np.zeros((len(seq), _model_io.NUM_LABELS + _model_io.NUM_PHASE), dtype=np.float32)
        counts = np.zeros((len(seq), 1), dtype=np.float32)
        started = last_report = time.monotonic()
        use_amp = self.device.type == "cuda" and self.dtype != torch.float32
        with torch.autocast(self.device.type, dtype=self.dtype, enabled=use_amp):
            for i in range(0, len(offsets), self.batch_size):
                starts = offsets[i : i + self.batch_size]
                tokens = np.empty((len(starts), MODEL_INPUT_LENGTH), dtype=np.int64)
                tokens[:, 0], tokens[:, -1] = self.cls, self.eos
                for j, start in enumerate(starts):
                    sub = seq[start : start + width]
                    # Reverse the biological sequence before adding right padding.
                    if reverse:
                        sub = revcomp(sub)
                    tokens[j, 1:-1] = self._encode(sub.ljust(width, "N"))
                ids = torch.as_tensor(tokens, device=self.device)
                # All positions are visible, including the N bases on short windows.
                mask = None if self._kda_layers else torch.ones_like(ids)
                logits, phase = self.model(input_ids=ids, attention_mask=mask)
                probs = logits[:, 1:-1].float().softmax(-1)
                if phase is not None:
                    probs = torch.cat((probs, phase[:, 1:-1].float().softmax(-1)), dim=-1)
                batch = probs.cpu().numpy()
                if not np.isfinite(batch).all():
                    raise ValueError(f"Non-finite model probabilities at window {i}")
                for start, p in zip(starts, batch, strict=True):
                    n = min(width, len(seq) - start)
                    total[start : start + n, : p.shape[1]] += p[:n][::-1] if reverse else p[:n]
                    counts[start : start + n] += 1
                done = i + len(starts)
                now = time.monotonic()
                if done == len(offsets) or now - last_report >= 60:
                    logger.info(
                        "[%s] %d/%d windows, %.2f windows/s",
                        "rev" if reverse else "fwd",
                        done,
                        len(offsets),
                        done / max(0.001, now - started),
                    )
                    last_report = now

        total /= counts
        # Match the precision of the cached decoder input exactly.
        total = total.astype(np.float16)
        return total[:, : _model_io.NUM_LABELS], total[
            :, _model_io.NUM_LABELS :
        ] if phase is not None else None

    def __call__(self, seq):
        offsets = window_starts(len(seq), WINDOW_SIZE_DEFAULT, self.stride)
        # The checkpoint shares one mask across SDPA and KDA. Restore it only
        # for KDA while predicting this sequence, including both strands.
        with ExitStack() as hooks:
            for layer in self._kda_layers:
                hooks.enter_context(
                    layer.register_forward_pre_hook(_keep_kda_mask, with_kwargs=True)
                )
            return [self._strand(seq, offsets, reverse) for reverse in (False, True)]


def load_averaged_predictor(args, device):
    """Load the model once for all contigs and tiles."""
    checkpoint = args.phase_ckpt or args.model_path / "phase_head.safetensors"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing phase head {checkpoint}. Supply --phase-ckpt.")
    dtype = DTYPES[args.dtype]
    tokenizer = _model_io.load_tokenizer(args.model_path)
    model, has_phase = _model_io.build_inference_model(args.model_path, checkpoint, dtype, device)
    if not has_phase:
        raise ValueError("The splice graph decoder requires a phase head")
    model.requires_grad_(False)
    model.eval()
    return AveragedPredictor(
        model, tokenizer, device, dtype, args.batch_size, args.stride,
        legacy_attention_mask=getattr(args, "legacy_attention_mask", False),
    )


def aggregate_probs_to_features(probs_17: np.ndarray) -> np.ndarray:
    result = np.zeros(probs_17.shape[:-1] + (5,), dtype=np.float32)
    result[..., 0] = probs_17[..., 0]
    result[..., 1] = probs_17[..., 5:9].sum(axis=-1)
    result[..., 2] = probs_17[..., 9:13].sum(axis=-1)
    result[..., 3] = probs_17[..., 1:5].sum(axis=-1)
    result[..., 4] = probs_17[..., 13:17].sum(axis=-1)
    return result


def create_index_windows(sequence_length, window_size, stride):
    if window_size >= sequence_length:
        return np.array([[0, sequence_length, 0, sequence_length]])
    margin = int((window_size - stride) / 2)
    starts = np.arange(0, sequence_length - window_size + 1, stride)
    stops = starts + window_size
    v_starts = np.maximum(starts, starts + margin * (starts > 0))
    v_stops = np.minimum(stops, stops - margin * (stops < sequence_length))
    return np.column_stack((starts, stops, v_starts, v_stops))


def generate_windows(chrom_seq, window_size, stride):
    seq_len = len(chrom_seq)
    windows = []
    start = 0
    while start < seq_len:
        end = min(start + window_size, seq_len)
        subseq = chrom_seq[start:end]
        if len(subseq) < window_size:
            subseq = subseq + "N" * (window_size - len(subseq))
        windows.append((start, subseq, revcomp(subseq)))
        start += stride
        if end == seq_len:
            break
    return windows


def viterbi_batched_decode(crf, emissions, mask):
    trans = crf._constrained_transitions()
    B, T, K = emissions.shape
    device = emissions.device
    dp = crf.start_transitions.unsqueeze(0) + emissions[:, 0]
    backpointers = torch.zeros(B, T, K, dtype=torch.long, device=device)
    for t in range(1, T):
        scores = dp.unsqueeze(-1) + trans.unsqueeze(0)
        red = scores.max(dim=1)
        dp = torch.where(mask[:, t].unsqueeze(1), red.values + emissions[:, t], dp)
        backpointers[:, t] = red.indices
    dp = dp + crf.end_transitions.unsqueeze(0)
    best_last = torch.argmax(dp, dim=1)
    valid_lens = mask.sum(dim=1).tolist()
    bp_cpu = backpointers.cpu().numpy()
    best_last_cpu = best_last.cpu().tolist()
    results = []
    for b in range(B):
        vl = valid_lens[b]
        if vl == 0:
            results.append([])
            continue
        bp = bp_cpu[b]
        path = [0] * vl
        cur = int(best_last_cpu[b])
        path[-1] = cur
        for t in range(vl - 2, -1, -1):
            cur = int(bp[t + 1, cur])
            path[t] = cur
        results.append(path)
    return results


@torch.no_grad()
def predict_windows(model, tokenizer, seqs, device, crf, genic_bias):
    enc = tokenizer(seqs, return_tensors="pt", truncation=True,
                    padding="max_length", max_length=MODEL_INPUT_LENGTH)
    ids = enc["input_ids"].to(device)
    mask = enc["attention_mask"].to(device)
    logits, _ = model(input_ids=ids, attention_mask=mask)
    logits = logits[:, 1:WINDOW_SIZE_DEFAULT + 1, :]
    if genic_bias > 0.0:
        logits[:, :, 0] = logits[:, :, 0] - genic_bias
    probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
    labels = None
    if crf is not None:
        crf_mask = torch.ones(logits.shape[0], WINDOW_SIZE_DEFAULT,
                              dtype=torch.bool, device=device)
        labels = np.array(viterbi_batched_decode(crf, logits, crf_mask),
                          dtype=np.int32)
    return probs, labels


def process_center(chrom_seq, model, tokenizer, batch_size, device, crf,
                   genic_bias, window_size, stride):
    chrom_len = len(chrom_seq)
    fwd_probs = np.zeros((chrom_len, _model_io.NUM_LABELS), dtype=np.float32)
    rev_probs = np.zeros((chrom_len, _model_io.NUM_LABELS), dtype=np.float32)
    fwd_preds = np.zeros(chrom_len, dtype=np.int32)
    rev_preds = np.zeros(chrom_len, dtype=np.int32)
    fwd_covered = np.zeros(chrom_len, dtype=bool)
    rev_covered = np.zeros(chrom_len, dtype=bool)

    windows = generate_windows(chrom_seq, window_size, stride)
    index_windows = create_index_windows(chrom_len, window_size, stride)
    start_to_idx = {int(ws): i for i, (ws, _, _, _) in enumerate(index_windows)}

    for tag, probs_out, preds_out, covered_out in (
        ("+", fwd_probs, fwd_preds, fwd_covered),
        ("-", rev_probs, rev_preds, rev_covered),
    ):
        for batch_start in range(0, len(windows), batch_size):
            batch = windows[batch_start:batch_start + batch_size]
            seqs = [w[1] if tag == "+" else w[2] for w in batch]
            starts = [w[0] for w in batch]
            probs, labels = predict_windows(
                model, tokenizer, seqs, device, crf, genic_bias)
            for j, win_start in enumerate(starts):
                k = start_to_idx.get(win_start)
                if k is None:
                    vs, ve = win_start, win_start + min(window_size,
                                                        chrom_len - win_start)
                    local_start, local_end = 0, ve - vs
                else:
                    ws, we, vs, ve = index_windows[k]
                    local_start, local_end = vs - ws, ve - ws
                if local_end - local_start <= 0:
                    continue
                if covered_out[vs:ve].all():
                    continue
                if tag == "+":
                    probs_out[vs:ve] = probs[j, local_start:local_end, :]
                    if labels is not None:
                        preds_out[vs:ve] = labels[j, local_start:local_end]
                else:
                    probs_out[vs:ve] = probs[j, local_start:local_end, :][::-1, :]
                    if labels is not None:
                        preds_out[vs:ve] = labels[j, local_start:local_end][::-1]
                covered_out[vs:ve] = True

    if crf is not None:
        rev_probs = rev_probs[:, _B_SWAP_L]
        rev_preds = _B_SWAP_L[rev_preds]
    else:
        fwd_preds = np.argmax(fwd_probs, axis=1).astype(np.int32)
        rev_preds = np.argmax(rev_probs, axis=1).astype(np.int32)

    return (fwd_probs, rev_probs, fwd_preds, rev_preds,
            aggregate_probs_to_features(fwd_probs),
            aggregate_probs_to_features(rev_probs))


def find_fasta(species_dir: Path):
    for pattern in ["*.fna", "*.fa", "*.fasta", "*.fna.gz", "*.fa.gz"]:
        files = list(species_dir.glob(pattern))
        if files:
            return files[0]
    return None


def discover_species(species_dir: Path):
    species = []
    for entry in sorted(species_dir.iterdir()):
        if not entry.is_dir() or entry.name.startswith((".", "_")):
            continue
        fasta = find_fasta(entry)
        if fasta is not None:
            species.append((entry.name, fasta))
        else:
            logger.warning("No FASTA found for species: %s, skipping", entry.name)
    return species


def load_crf(args, device):
    if args.crf_path is None and not args.use_crf:
        return None
    if __package__:
        from .train_token_cls import GeneStructureCRF
    else:
        from train_token_cls import GeneStructureCRF

    crf = GeneStructureCRF(num_labels=_model_io.NUM_LABELS)
    if args.crf_path is not None:
        crf.load_state_dict(torch.load(args.crf_path, map_location="cpu", weights_only=True))
        logger.info("CRF loaded from %s", args.crf_path)
    else:
        logger.info("CRF Viterbi decoding enabled (default constraints)")
    return crf.to(device).eval()


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Sliding-window genome inference (single/multi-GPU, torchrun)."
    )
    ap.add_argument("--genome-fasta", type=Path, default=None)
    ap.add_argument("--species-dir", type=Path, default=None)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--model-path", type=Path, default=_model_io.DEFAULT_MODEL_DIR)
    ap.add_argument("--stitch", choices=["avg", "center"], default="avg")
    ap.add_argument(
        "--legacy-attention-mask",
        action="store_true",
        help="Use the original all-ones attention mask for averaged windows on GPU/NPU",
    )
    ap.add_argument(
        "--emit",
        choices=["new", "repo", "both"],
        help="default: new with phase predictions, repo otherwise",
    )
    ap.add_argument("--phase-ckpt", type=Path, default=None)
    ap.add_argument("--no-phase", action="store_true")
    ap.add_argument(
        "--window-size", type=int, choices=[WINDOW_SIZE_DEFAULT], default=WINDOW_SIZE_DEFAULT
    )
    ap.add_argument("--stride", type=int, default=WINDOW_STEP_DEFAULT)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument("--device", default=None)
    ap.add_argument("--chromosome", default=None)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument(
        "--use-crf", action="store_true", help="CRF Viterbi labels (requires --stitch center)"
    )
    ap.add_argument("--crf-path", type=Path, default=None)
    ap.add_argument("--genic-bias", type=float, default=0.0)
    args = ap.parse_args()
    if args.legacy_attention_mask and args.stitch != "avg":
        ap.error("--legacy-attention-mask requires --stitch avg")
    if args.batch_size <= 0 or not 0 < args.stride <= args.window_size:
        ap.error("Require --batch-size > 0 and 0 < --stride <= --window-size")
    if not 0 <= args.shard_id < args.num_shards:
        ap.error("Require 0 <= --shard-id < --num-shards")
    has_phase = args.stitch == "avg" and not args.no_phase
    if args.emit is None:
        args.emit = "new" if has_phase else "repo"
    if not has_phase and args.emit == "new":
        ap.error("Use --emit repo for predictions without a phase head.")
    args.model_path = args.model_path.resolve()
    return args


def export_contig(args, out_path, name, seq, predict):
    """Export a single contig without retaining large arrays between contigs."""
    heads = biluo = None
    if args.stitch == "center":
        fwd, rev, fwd_ids, rev_ids, fwd_feat, rev_feat = predict(seq)
        biluo = [(fwd, fwd_ids, fwd_feat), (rev, rev_ids, rev_feat)]
        if args.emit == "both":
            heads = [(p.astype(np.float16), None) for p in (fwd, rev)]
    else:
        seq = re.sub("[^ACGTN]", "N", seq)
        arrays = predict(seq)
        if args.emit in ("new", "both"):
            heads = arrays
        if args.emit in ("repo", "both"):
            biluo = []
            for p, _ in arrays:
                p = p.astype(np.float32)
                labels = np.argmax(p, axis=1).astype(np.int32)
                biluo.append((p, labels, aggregate_probs_to_features(p)))
    save_probabilities(out_path, name, seq, args.stride, args.stitch, heads=heads, biluo=biluo)


def main() -> None:
    args = parse_args()
    rank, world_size, device = setup_distributed(args.device)
    if args.use_crf and args.stitch != "center":
        raise SystemExit("--use-crf requires --stitch center")

    stride = args.stride
    need_phase = args.stitch == "avg" and not args.no_phase
    if need_phase:
        predictor = load_averaged_predictor(args, device)
    else:
        model, _ = _model_io.build_inference_model(
            args.model_path, None, DTYPES[args.dtype], device
        )
        tokenizer = _model_io.load_tokenizer(args.model_path)
        if args.stitch == "avg":
            predictor = AveragedPredictor(
                model, tokenizer, device, DTYPES[args.dtype], args.batch_size, stride,
                legacy_attention_mask=args.legacy_attention_mask,
            )
        else:
            predictor = partial(
                process_center,
                model=model,
                tokenizer=tokenizer,
                batch_size=args.batch_size,
                device=device,
                crf=load_crf(args, device),
                genic_bias=args.genic_bias,
                window_size=args.window_size,
                stride=stride,
            )
    logger.info(
        "model=%s stitch=%s emit=%s phase=%s dtype=%s stride=%d",
        args.model_path,
        args.stitch,
        args.emit,
        "yes" if need_phase else "no",
        args.dtype,
        stride,
    )

    if args.species_dir is not None:
        work_items = discover_species(args.species_dir)
    elif args.genome_fasta is not None:
        work_items = [(None, args.genome_fasta)]
    else:
        raise SystemExit("specify --genome-fasta or --species-dir")

    shard, nshard = (rank, world_size) if world_size > 1 else (args.shard_id, args.num_shards)

    for species_name, fasta_path in work_items:
        sequences = dict(read_fasta(fasta_path))
        chrom_names = sorted(sequences)
        if args.chromosome:
            chrom_names = [n for n in chrom_names if n == args.chromosome] or [
                n for n in chrom_names if args.chromosome in n
            ][:1]
        my_chroms = chrom_names[shard::nshard]
        out_dir = args.output_dir / species_name if species_name else args.output_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        if world_size > 1:
            dist.barrier()
        for chrom_name in my_chroms:
            seq = sequences[chrom_name]
            out_path = out_dir / f"{chrom_name}.npz"
            if args.skip_existing and out_path.exists():
                logger.info("  skip %s (exists)", out_path.name)
                continue
            logger.info("  [%s] %d bp", chrom_name, len(seq))
            export_contig(args, out_path, chrom_name, seq, predictor)
            logger.info("  saved %s", out_path)

    cleanup_distributed(world_size)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format=f"%(asctime)s [Rank {os.environ.get('RANK', '0')}] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    main()
