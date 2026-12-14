#!/usr/bin/env python3
"""One-command genome annotation.

  --pipeline hybrid       (default) HMM gene models plus structurally valid
                          BILUO-only genes decoded from the same
                          overlap-averaged probabilities (one inference pass).
  --pipeline hybrid-fast  HMM gene models plus structurally valid BILUO-only
                          genes from a separate center-slice pass (two
                          inference passes; best overall accuracy).
  --pipeline biluo-fast   center-slice probabilities decoded by the BILUO
                          interval decoder (fastest; sharpest boundaries but no
                          structural guarantee).

All pipelines default to bf16 and write one <output-dir>/annotation.gff3.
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
    ap.add_argument("--pipeline", choices=["hybrid", "hybrid-fast", "biluo-fast"],
                    default="hybrid")
    ap.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--phase-ckpt", type=Path, default=None)
    ap.add_argument("--length-priors", type=Path, default=None)
    ap.add_argument("--window-size", type=int, default=8192)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--ig-boost", type=float, default=1.0)
    ap.add_argument("--min-cds-len", type=int, default=300)
    ap.add_argument("--skip-predict", action="store_true")
    ap.add_argument("--skip-decode", action="store_true")
    args = ap.parse_args()

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    gff = out_dir / "annotation.gff3"

    def predict(probs: Path, stitch: str, emit: str, stride: int,
                phase: bool) -> None:
        cmd = [sys.executable, str(HERE / "predict_genome.py"),
               "--genome-fasta", str(args.genome_fasta),
               "--output-dir", str(probs),
               "--model-path", str(args.model_path),
               "--stitch", stitch, "--emit", emit, "--stride", str(stride),
               "--window-size", str(args.window_size),
               "--batch-size", str(args.batch_size), "--dtype", args.dtype,
               "--skip-existing"]
        if args.phase_ckpt:
            cmd += ["--phase-ckpt", str(args.phase_ckpt)]
        if not phase:
            cmd += ["--no-phase"]
        run(cmd)

    def decode_hmm(probs: Path, out: Path) -> None:
        cmd = [sys.executable, str(HERE / "decode_hmm.py"),
               "--probs-dir", str(probs),
               "--genome-fasta", str(args.genome_fasta), "--out", str(out),
               "--model-path", str(args.model_path),
               "--workers", str(args.workers),
               "--ig-boost", str(args.ig_boost),
               "--min-cds-len", str(args.min_cds_len)]
        if args.length_priors:
            cmd += ["--length-priors", str(args.length_priors)]
        run(cmd)

    def decode_biluo(probs: Path, tag: str, out: Path) -> None:
        gff_dir = out_dir / f"{tag}_gff"
        run([sys.executable, str(HERE / "pred_to_gff3.py"),
             "--npz-dir", str(probs),
             "--genome-fasta", str(args.genome_fasta),
             "--workers", str(args.workers),
             "--output-dir", str(gff_dir)])
        merge_gff3(gff_dir, out)

    def merge_genes(backbone: Path, extra: Path) -> None:
        run([sys.executable, str(HERE / "merge_genes.py"),
             "--hmm-gff", str(backbone), "--biluo-gff", str(extra),
             "--genome-fasta", str(args.genome_fasta), "--out", str(gff)])

    if args.pipeline == "biluo-fast":
        probs = out_dir / "probs"
        if not args.skip_predict:
            predict(probs, "center", "repo", 4096, False)
        if not args.skip_decode:
            decode_biluo(probs, "biluo_fast", gff)
    else:
        single = args.pipeline == "hybrid"
        probs_hmm = out_dir / ("probs" if single else "probs_hmm")
        probs_extra = probs_hmm if single else out_dir / "probs_fast"
        if not args.skip_predict:
            predict(probs_hmm, "avg", "both" if single else "new", 2048, True)
            if not single:
                predict(probs_extra, "center", "repo", 4096, False)
        if not args.skip_decode:
            hmm_gff = out_dir / "hmm.gff3"
            decode_hmm(probs_hmm, hmm_gff)
            tag = "biluo" if single else "biluo_fast"
            extra = out_dir / f"{tag}.gff3"
            decode_biluo(probs_extra, tag, extra)
            merge_genes(hmm_gff, extra)

    print(f"\nannotation -> {gff}  (pipeline={args.pipeline}, dtype={args.dtype})",
          flush=True)


if __name__ == "__main__":
    main()
