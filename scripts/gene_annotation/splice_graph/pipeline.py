"""Bound the working set with overlapping tiles and keep one owner per CDS chain."""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

if "." in __package__:
    from ..annotation_io import load_average, read_fasta, save_probabilities
else:
    from annotation_io import load_average, read_fasta, save_probabilities

from .decoder import decode_block, resolve_overlaps
from .gff import write_contig
from .graph import PROFILES, load_priors

BLOCK = 16_777_216
HALO = 131_072


def tiles(n):
    """Yield (context start, context end, core start, core end)."""
    for start in range(0, n, BLOCK):
        end = min(start + BLOCK, n)
        yield max(0, start - HALO), min(n, end + HALO), start, end


def annotate_contig(name, seq, predictor, priors, pool, args):
    seq = re.sub("[^ACGTN]", "N", seq)
    cache = args.output_dir / "probs"
    whole = cache / f"{name}.npz"
    parts = cache / f"{name}.tiles"
    # A standalone predict_genome.py export may contain a whole long contig.
    previous = None
    if args.skip_predict and len(seq) > BLOCK and not parts.exists() and whole.is_file():
        previous = load_average(whole, name, seq, args.stride)

    genes = []
    for lo, hi, start, end in tiles(len(seq)):
        sub = seq[lo:hi]
        if not (args.skip_predict or args.skip_decode or args.save_probs) and (
            len(sub) < args.min_cds_len or sub.count("N") == len(sub)
        ):
            continue
        path = whole if len(seq) <= BLOCK else parts / f"{lo}-{hi}.npz"
        if previous is not None:
            arrays = [(p[lo:hi], h[lo:hi]) for p, h in previous]
        elif args.skip_predict:
            arrays = load_average(path, name, sub, args.stride, lo)
        else:
            print(f"{name} [{lo + 1},{hi}] stride={args.stride}", flush=True)
            arrays = predictor(sub)
            if args.skip_decode or args.save_probs:
                save_probabilities(path, name, sub, args.stride, "avg", offset=lo, heads=arrays)
        if not args.skip_decode:
            for gene in decode_block(
                sub, arrays, lo, priors, pool, with_utr=args.utr, min_cds=args.min_cds_len
            ):
                if start <= gene.midpoint < end:
                    genes.append(gene)
        del arrays
    return resolve_overlaps(genes)


def annotate(args, predictor, output):
    priors = (
        None
        if args.skip_decode
        else load_priors(args.length_priors or args.model_path / "plant_length_priors.npz")
    )
    # Parallelize only the five independent graphs. They share one event array,
    # so increasing --workers does not duplicate a model or a whole chromosome.
    workers = min(args.workers, len(PROFILES))
    threaded = workers > 1 and not args.skip_decode
    with ThreadPoolExecutor(workers) if threaded else nullcontext() as pool:
        count = 0
        if output is not None:
            output.write("##gff-version 3\n")
        for name, seq in read_fasta(args.genome_fasta):
            genes = annotate_contig(name, seq, predictor, priors, pool, args)
            if output is not None:
                count = write_contig(output, name, len(seq), genes, count)
                print(f"{name}\t{len(seq)} bp\t{len(genes)} genes", flush=True)
