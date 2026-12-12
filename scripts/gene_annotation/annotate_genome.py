#!/usr/bin/env python3
"""One-command genome annotation with a switchable decoding pipeline.

  --pipeline biluo      (default) stride-2048 overlap-averaged probabilities ->
                        BILUO interval decoder (5-state genic gate, terminal ORF
                        repair). Best exon / partial / CDS+intron F1.
  --pipeline hmm        same averaged probabilities -> reading-frame head +
                        15-state phase-aware HMM. Best transcript F1, 100% valid ORFs.
  --pipeline biluo-fast single-pass, no averaging (stride 4096) -> BILUO decoder;
                        fastest path, and the only CRF-capable one.

All pipelines default to bf16 (metric-identical to fp32 at ~3x the speed); pass
--dtype fp32 for bit-exact reproduction. Every pipeline writes one
<output-dir>/annotation.gff3.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = HERE.parents[1] / "models" / "PlantHelixSeek-Anno"


def run(cmd: list[str]) -> None:
    print("$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def merge_gff3(gff_dir: Path, out: Path) -> int:
    parts = sorted(p for p in gff_dir.glob("*.gff3") if p.resolve() != out.resolve())
    if not parts:
        raise SystemExit(f"no per-contig GFF3 in {gff_dir}")
    total = 0
    with open(out, "w") as dst:
        dst.write("##gff-version 3\n")
        for i, p in enumerate(parts):
            for line in open(p):
                if line.startswith("#"):
                    if i == 0 and not line.startswith("##gff-version"):
                        dst.write(line)
                    continue
                total += 1
                dst.write(line)
    return total


def main() -> None:
    ap = argparse.ArgumentParser(description="Annotate a genome end to end.")
    ap.add_argument("--genome-fasta", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--pipeline", choices=["biluo", "hmm", "biluo-fast"],
                    default="biluo")
    ap.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--phase-ckpt", type=Path, default=None)
    ap.add_argument("--length-priors", type=Path, default=None)
    ap.add_argument("--stride", type=int, default=None,
                    help="defaults: 2048 (biluo/hmm) / 4096 (biluo-fast)")
    ap.add_argument("--window-size", type=int, default=8192)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--ig-boost", type=float, default=1.0, help="hmm only")
    ap.add_argument("--min-cds-len", type=int, default=300, help="hmm only")
    ap.add_argument("--skip-predict", action="store_true")
    ap.add_argument("--skip-decode", action="store_true")
    args = ap.parse_args()

    fast = args.pipeline == "biluo-fast"
    stride = args.stride if args.stride is not None else (4096 if fast else 2048)
    probs_dir = args.output_dir / "probs"
    gff = args.output_dir / "annotation.gff3"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_predict:
        cmd = [sys.executable, str(HERE / "predict_genome.py"),
               "--genome-fasta", str(args.genome_fasta),
               "--output-dir", str(probs_dir),
               "--model-path", str(args.model_path),
               "--stitch", "center" if fast else "avg",
               "--emit", "new" if args.pipeline == "hmm" else "repo",
               "--stride", str(stride), "--window-size", str(args.window_size),
               "--batch-size", str(args.batch_size), "--dtype", args.dtype,
               "--skip-existing"]
        if args.phase_ckpt:
            cmd += ["--phase-ckpt", str(args.phase_ckpt)]
        if args.pipeline != "hmm":
            cmd += ["--no-phase"]
        run(cmd)

    if args.pipeline == "hmm":
        if not args.skip_decode:
            cmd = [sys.executable, str(HERE / "decode_hmm.py"),
                   "--probs-dir", str(probs_dir),
                   "--genome-fasta", str(args.genome_fasta), "--out", str(gff),
                   "--model-path", str(args.model_path),
                   "--workers", str(args.workers),
                   "--ig-boost", str(args.ig_boost),
                   "--min-cds-len", str(args.min_cds_len)]
            if args.length_priors:
                cmd += ["--length-priors", str(args.length_priors)]
            run(cmd)
    else:
        if not args.skip_decode:
            gff_dir = args.output_dir / ("biluo_fast_gff" if fast else "biluo_gff")
            run([sys.executable, str(HERE / "pred_to_gff3.py"),
                 "--npz-dir", str(probs_dir),
                 "--genome-fasta", str(args.genome_fasta),
                 "--workers", str(args.workers),
                 "--output-dir", str(gff_dir)])
            n = merge_gff3(gff_dir, gff)
            print(f"merged {n} feature lines -> {gff}", flush=True)

    print(f"\nannotation -> {gff}  (pipeline={args.pipeline}, dtype={args.dtype})",
          flush=True)


if __name__ == "__main__":
    main()
