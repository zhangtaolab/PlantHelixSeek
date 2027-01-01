#!/usr/bin/env python3
"""Annotate a genome with the phase-aware splice graph or the BILUO decoder."""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Numba embeds module names in its on-disk cache. Keep the same local imports
# when invoked by script path and by python -m scripts.gene_annotation.annotate_genome.
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from annotation_io import atomic_output, read_fasta  # noqa: E402

DEFAULT_MODEL_DIR = HERE.parents[1] / "models" / "PlantHelixSeek-Anno"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--genome-fasta", type=Path, required=True, help="FASTA or gzipped FASTA")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument(
        "--pipeline",
        choices=["splice-graph", "biluo-fast"],
        default="splice-graph",
        help="Decoder (default: splice-graph)",
    )
    ap.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument("--device", help="PyTorch device (auto-detect by default)")
    ap.add_argument("--window-size", type=int, choices=[8192], default=8192)
    ap.add_argument("--workers", type=int, default=1, help="CPU decoding workers")
    cache = ap.add_mutually_exclusive_group()
    cache.add_argument(
        "--skip-predict", action="store_true", help="Decode existing output-dir/probs"
    )
    cache.add_argument("--skip-decode", action="store_true", help="Only write output-dir/probs")
    cache.add_argument(
        "--save-probs", action="store_true", help="Keep probabilities as well as GFF3"
    )

    graph = ap.add_argument_group("splice-graph options")
    graph.add_argument(
        "--legacy-attention-mask",
        action="store_true",
        help="Use the original all-ones attention mask for GPU/NPU inference",
    )
    graph.add_argument(
        "--stride",
        type=int,
        choices=[2048, 4096],
        default=4096,
        help="Sliding window step in bp (default: 4096)",
    )
    graph.add_argument("--phase-ckpt", type=Path, help="Override model-path/phase_head.safetensors")
    graph.add_argument(
        "--length-priors", type=Path, help="Override model-path/plant_length_priors.npz"
    )
    graph.add_argument(
        "--min-cds-len",
        type=int,
        default=180,
        help="Minimum total CDS length (single-exon minimum is at least 300)",
    )
    graph.add_argument(
        "--utr",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include adjacent terminal UTRs (default: enabled)",
    )
    args = ap.parse_args(argv)
    if args.workers < 1 or args.batch_size < 1 or args.min_cds_len < 1:
        ap.error("--workers, --batch-size and --min-cds-len must be positive")
    if args.pipeline == "biluo-fast" and (
        args.stride != 4096
        or args.legacy_attention_mask
        or args.phase_ckpt
        or args.length_priors
        or args.min_cds_len != 180
        or not args.utr
    ):
        ap.error("biluo-fast does not use splice-graph options and has a fixed 4096 bp stride")
    if not args.genome_fasta.is_file():
        ap.error(f"Input FASTA not found: {args.genome_fasta}")
    if args.genome_fasta.resolve() == (args.output_dir / "annotation.gff3").resolve():
        ap.error("The input FASTA cannot also be the output GFF3")
    args.model_path = args.model_path.resolve()
    return args


def splice_graph(args, output):
    from splice_graph.pipeline import annotate

    # Load lazily. Cached decoding and contigs without usable bases need no GPU.
    predictor = None

    def predict(seq):
        nonlocal predictor
        if predictor is None:
            import predict_genome

            device = predict_genome.select_device(args.device)
            predictor = predict_genome.load_averaged_predictor(args, device)
        return predictor(seq)

    annotate(args, predict, output)


def biluo_fast(args, output):
    """Keep center-slice inference and Viterbi decoding in separate processes."""
    probs = args.output_dir / "probs"
    parts = args.output_dir / "biluo_fast_gff"
    if not args.skip_predict:
        cmd = [
            sys.executable,
            str(HERE / "predict_genome.py"),
            "--genome-fasta",
            str(args.genome_fasta),
            "--output-dir",
            str(probs),
            "--model-path",
            str(args.model_path),
            "--stitch",
            "center",
            "--emit",
            "repo",
            "--stride",
            "4096",
            "--batch-size",
            str(args.batch_size),
            "--dtype",
            args.dtype,
            "--no-phase",
        ]
        if args.device:
            cmd.extend(["--device", args.device])
        subprocess.run(cmd, check=True)
    if args.skip_decode:
        return
    subprocess.run(
        [
            sys.executable,
            str(HERE / "pred_to_gff3.py"),
            "--npz-dir",
            str(probs),
            "--genome-fasta",
            str(args.genome_fasta),
            "--workers",
            str(args.workers),
            "--output-dir",
            str(parts),
            "--match-fasta",
        ],
        check=True,
    )
    output.write("##gff-version 3\n")
    # Ignore stale files left by unrelated runs. The per-contig BILUO decoder
    # starts at gene_1 each time, so scope identifiers in multi-contig output.
    names = sorted(name for name, _ in read_fasta(args.genome_fasta))
    for index, name in enumerate(names, 1):
        with (parts / f"{name}.gff3").open() as source:
            for line in source:
                if line.startswith("#"):
                    continue
                if len(names) > 1:
                    prefix, attrs = line.rsplit("\t", 1)
                    line = prefix + "\t" + attrs.replace("=gene_", f"=seq{index}.gene_")
                output.write(line)


def main(argv=None):
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    gff = args.output_dir / "annotation.gff3"
    try:
        with nullcontext() if args.skip_decode else atomic_output(gff) as output:
            if args.pipeline == "splice-graph":
                splice_graph(args, output)
            else:
                biluo_fast(args, output)
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"{Path(exc.cmd[1]).name} failed (exit {exc.returncode})") from exc
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f"Annotation failed: {exc}") from exc

    target = args.output_dir / "probs" if args.skip_decode else gff
    print(f"{args.pipeline} -> {target}", flush=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    main()
