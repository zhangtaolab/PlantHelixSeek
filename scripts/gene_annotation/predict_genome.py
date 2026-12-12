#!/usr/bin/env python3
"""Whole-genome sliding-window inference for PlantHelixSeek-Anno.

One script for every inference mode:

  --stitch avg      overlap-averaged probabilities (default; best quality)
  --stitch center   center-slice, no averaging (fast)

  --emit new        probs17 + phase                     -> decode_hmm.py
  --emit repo       17-class probabilities + predictions -> pred_to_gff3.py
  --emit both       both of the above (default)

Runs single-process, sharded (--shard-id/--num-shards), or multi-GPU/NPU via
torchrun (one process per device, chromosomes round-robin). Optional CRF
(--use-crf/--crf-path, center mode only) and --genic-bias.

Each contig -> <output-dir>[/<species>]/<contig>.npz. Existing outputs are
skipped with --skip-existing.
"""
from __future__ import annotations

import argparse
import gzip
import logging
import os
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from Bio import SeqIO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _model_io import (DEFAULT_MODEL_DIR, NUM_LABELS, NUM_PHASE,  # noqa: E402
                       build_inference_model, load_phase_head, load_tokenizer)

try:
    import torch_npu  # noqa: F401
    _HAS_TORCH_NPU = True
except ImportError:
    _HAS_TORCH_NPU = False

from train_token_cls import GeneStructureCRF  # noqa: E402

WINDOW_SIZE_DEFAULT = 8192
WINDOW_STEP_DEFAULT = 4096
MODEL_INPUT_LENGTH = WINDOW_SIZE_DEFAULT + 2
COMPLEMENT_MAP = str.maketrans("ACGTacgt", "TGCAtgca")
_B_SWAP_L = np.array(
    [0, 3, 2, 1, 4, 7, 6, 5, 8, 11, 10, 9, 12, 15, 14, 13, 16], dtype=np.int32)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [Rank %(rank)d] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
_old_factory = logging.getLogRecordFactory()


def _record_factory(*args, **kwargs):
    record = _old_factory(*args, **kwargs)
    record.rank = getattr(_record_factory, "_rank", 0)
    return record


logging.setLogRecordFactory(_record_factory)
logger = logging.getLogger(__name__)


def setup_distributed() -> tuple[int, int, torch.device]:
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
        logger.info("Distributed: rank=%d/%d device=%s backend=%s",
                    rank, world_size, device, backend)
    else:
        rank, world_size = 0, 1
        if torch.cuda.is_available():
            device = torch.device("cuda:0")
        elif _HAS_TORCH_NPU and torch.npu.is_available():
            device = torch.device("npu:0")
        else:
            device = torch.device("cpu")
        logger.info("Single-process: device=%s", device)
    _record_factory._rank = rank
    return rank, world_size, device


def cleanup_distributed(world_size: int) -> None:
    if world_size > 1 and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def revcomp(seq: str) -> str:
    return seq.translate(COMPLEMENT_MAP)[::-1]


def read_fasta(path: Path) -> dict[str, str]:
    opener = gzip.open if str(path).endswith(".gz") else open
    sequences: dict[str, str] = {}
    with opener(path, "rt") as handle:
        for record in SeqIO.parse(handle, "fasta"):
            sequences[record.id] = str(record.seq).upper()
    return sequences


def window_starts(length: int, window: int, stride: int) -> list[int]:
    if length <= window:
        return [0]
    starts = list(range(0, length - window + 1, stride))
    if starts[-1] + window < length:
        starts.append(length - window)
    return starts


@torch.no_grad()
def _infer_batch(model, tokenizer, seqs, device, has_phase, amp_dtype):
    enc = tokenizer(seqs, return_tensors="pt", truncation=True,
                    padding="max_length", max_length=MODEL_INPUT_LENGTH)
    ids = enc["input_ids"].to(device)
    mask = enc["attention_mask"].to(device)
    with torch.autocast(device_type=device.type, dtype=amp_dtype,
                        enabled=amp_dtype is not None):
        logits, phase_logits = model(input_ids=ids, attention_mask=mask)
    probs = logits[:, 1:MODEL_INPUT_LENGTH - 1, :].float().softmax(-1).cpu().numpy()
    if phase_logits is None:
        phase = np.full(probs.shape[:-1] + (NUM_PHASE,), 0.25, dtype=np.float32)
    else:
        phase = phase_logits[:, 1:MODEL_INPUT_LENGTH - 1, :].float().softmax(
            -1).cpu().numpy()
    return probs, phase


def predict_contig(model, tokenizer, seq, device, has_phase, stride,
                   batch_size, amp_dtype, tag):
    length = len(seq)
    probs = np.zeros((length, NUM_LABELS), dtype=np.float32)
    phase = np.zeros((length, NUM_PHASE), dtype=np.float32) if has_phase else None
    weight = np.zeros(length, dtype=np.float32)
    starts = window_starts(length, WINDOW_SIZE_DEFAULT, stride)

    t0 = time.time()
    for bi in range(0, len(starts), batch_size):
        chunk = starts[bi:bi + batch_size]
        seqs = []
        for s in chunk:
            sub = seq[s:s + WINDOW_SIZE_DEFAULT]
            if len(sub) < WINDOW_SIZE_DEFAULT:
                sub = sub + "N" * (WINDOW_SIZE_DEFAULT - len(sub))
            seqs.append(revcomp(sub) if tag == "rev" else sub)
        p17, ph = _infer_batch(model, tokenizer, seqs, device, has_phase, amp_dtype)
        for j, s in enumerate(chunk):
            hi = min(length - s, WINDOW_SIZE_DEFAULT)
            if tag == "rev":
                probs[s:s + hi] += p17[j, :hi][::-1]
                if phase is not None:
                    phase[s:s + hi] += ph[j, :hi][::-1]
            else:
                probs[s:s + hi] += p17[j, :hi]
                if phase is not None:
                    phase[s:s + hi] += ph[j, :hi]
            weight[s:s + hi] += 1.0
        if (bi // batch_size) % 200 == 0:
            done = min(bi + batch_size, len(starts))
            rate = done / max(time.time() - t0, 1e-9)
            logger.info("  [%s] %d/%d  %.2f win/s  eta %.1f min",
                        tag, done, len(starts), rate,
                        (len(starts) - done) / max(rate, 1e-9) / 60)

    denom = np.maximum(weight, 1.0)[:, None]
    phase_out = (phase / denom).astype(np.float16) if phase is not None else None
    return (probs / denom).astype(np.float16), phase_out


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
    fwd_probs = np.zeros((chrom_len, NUM_LABELS), dtype=np.float32)
    rev_probs = np.zeros((chrom_len, NUM_LABELS), dtype=np.float32)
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
    crf = GeneStructureCRF(num_labels=NUM_LABELS)
    if args.crf_path is not None:
        crf.load_state_dict(torch.load(args.crf_path, map_location="cpu",
                                       weights_only=True))
        logger.info("CRF loaded from %s", args.crf_path)
    else:
        logger.info("CRF Viterbi decoding enabled (default constraints)")
    return crf.to(device).eval()


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Sliding-window genome inference (single/multi-GPU, torchrun).")
    ap.add_argument("--genome-fasta", type=Path, default=None)
    ap.add_argument("--species-dir", type=Path, default=None)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--stitch", choices=["avg", "center"], default="avg")
    ap.add_argument("--emit", choices=["new", "repo", "both"], default="both")
    ap.add_argument("--phase-ckpt", type=Path, default=None)
    ap.add_argument("--no-phase", action="store_true")
    ap.add_argument("--window-size", type=int, default=WINDOW_SIZE_DEFAULT)
    ap.add_argument("--stride", type=int, default=None,
                    help="default 2048 for --stitch avg, 4096 for --stitch center")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument("--device", default=None)
    ap.add_argument("--chromosome", default=None)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--use-crf", action="store_true",
                    help="CRF Viterbi labels (requires --stitch center)")
    ap.add_argument("--crf-path", type=Path, default=None)
    ap.add_argument("--genic-bias", type=float, default=0.0)
    return ap.parse_args()


def save_npz(out_path, name, length, emit, fwd17, rev17, fwd_ph, rev_ph,
             fwd_preds, rev_preds, fwd_feat, rev_feat):
    d = {"contig_name": np.array(name), "seq_len": np.array(length)}
    if emit in ("new", "both"):
        d["probs17_fwd"] = fwd17.astype(np.float16)
        d["probs17_rev"] = rev17.astype(np.float16)
        if fwd_ph is not None:
            d["phase_fwd"] = fwd_ph.astype(np.float16)
            d["phase_rev"] = rev_ph.astype(np.float16)
    if emit in ("repo", "both"):
        d["fwd_probabilities"] = fwd17.astype(np.float32)
        d["rev_probabilities"] = rev17.astype(np.float32)
        d["fwd_predictions"] = fwd_preds.astype(np.int32)
        d["rev_predictions"] = rev_preds.astype(np.int32)
        if fwd_feat is not None:
            d["fwd_feature_probs"] = fwd_feat
            d["rev_feature_probs"] = rev_feat
    np.savez_compressed(out_path, **d)


def main() -> None:
    args = parse_args()
    rank, world_size, device = setup_distributed()
    if args.device is not None and world_size == 1:
        device = torch.device(args.device)
    if args.use_crf and args.stitch != "center":
        raise SystemExit("--use-crf requires --stitch center")

    stride = args.stride if args.stride is not None else (
        2048 if args.stitch == "avg" else 4096)
    need_phase = args.stitch == "avg" and not args.no_phase
    phase_ckpt = args.phase_ckpt
    if need_phase and phase_ckpt is None:
        candidate = Path(args.model_path) / "phase_head.safetensors"
        phase_ckpt = candidate if candidate.exists() else None
    model, has_phase = build_inference_model(
        args.model_path, phase_ckpt if need_phase else None,
        {"bf16": torch.bfloat16, "fp16": torch.float16,
         "fp32": torch.float32}[args.dtype], device)
    tokenizer = load_tokenizer(args.model_path)
    amp_dtype = None
    if args.dtype != "fp32" and device.type == "cuda":
        amp_dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    crf = load_crf(args, device)
    logger.info("model=%s stitch=%s emit=%s phase=%s dtype=%s stride=%d",
                args.model_path, args.stitch, args.emit,
                "yes" if has_phase else "no", args.dtype, stride)

    if args.species_dir is not None:
        work_items = discover_species(args.species_dir)
    elif args.genome_fasta is not None:
        work_items = [(None, args.genome_fasta)]
    else:
        raise SystemExit("specify --genome-fasta or --species-dir")

    shard, nshard = (rank, world_size) if world_size > 1 else (
        args.shard_id, args.num_shards)

    for species_name, fasta_path in work_items:
        sequences = read_fasta(fasta_path)
        chrom_names = sorted(sequences)
        if args.chromosome:
            chrom_names = [n for n in chrom_names if n == args.chromosome] or \
                          [n for n in chrom_names if args.chromosome in n][:1]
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
            if args.stitch == "avg":
                fwd17, fwd_ph = predict_contig(
                    model, tokenizer, seq, device, has_phase, stride,
                    args.batch_size, amp_dtype, "fwd")
                rev17, rev_ph = predict_contig(
                    model, tokenizer, seq, device, has_phase, stride,
                    args.batch_size, amp_dtype, "rev")
                fwd32, rev32 = fwd17.astype(np.float32), rev17.astype(np.float32)
                fwd_preds = np.argmax(fwd32, axis=1).astype(np.int32)
                rev_preds = np.argmax(rev32, axis=1).astype(np.int32)
                fwd_feat = aggregate_probs_to_features(fwd32)
                rev_feat = aggregate_probs_to_features(rev32)
            else:
                (fwd17, rev17, fwd_preds, rev_preds,
                 fwd_feat, rev_feat) = process_center(
                    seq, model, tokenizer, args.batch_size, device, crf,
                    args.genic_bias, args.window_size, stride)
                fwd_ph = rev_ph = None
            save_npz(out_path, chrom_name, len(seq), args.emit,
                     fwd17, rev17, fwd_ph, rev_ph,
                     fwd_preds, rev_preds, fwd_feat, rev_feat)
            logger.info("  saved %s", out_path)

    cleanup_distributed(world_size)


if __name__ == "__main__":
    main()
