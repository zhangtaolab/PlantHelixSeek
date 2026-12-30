"""Streaming FASTA input and atomic GFF3 or probability output."""

from __future__ import annotations

import gzip
import hashlib
import re
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from Bio.SeqIO.FastaIO import SimpleFastaParser

SEQID = re.compile(r"[a-zA-Z0-9.:^*$@!+_?%|=-]+")


def read_fasta(path):
    """Sequence IDs become GFF3 seqids and, when requested, cache filenames."""
    seen = set()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as handle:
        for header, bases in SimpleFastaParser(handle):
            name = header.split(maxsplit=1)[0] if header.strip() else ""
            if not SEQID.fullmatch(name) or name in (".", ".."):
                raise ValueError(f"Invalid FASTA sequence ID {name!r}")
            if name in seen or not bases:
                raise ValueError(f"Duplicate or empty FASTA record {name!r}")
            seen.add(name)
            yield name, bases.upper()
    if not seen:
        raise ValueError(f"No FASTA records in {path}")


@contextmanager
def atomic_output(path, mode="w"):
    """Publish only completed files, including on a failed multi-contig job."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = NamedTemporaryFile(mode, dir=path.parent, suffix=".part", delete=False)
    tmp = Path(handle.name)
    try:
        with handle:
            yield handle
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def sequence_hash(seq):
    return hashlib.sha256(seq.encode("ascii")).hexdigest()


def save_probabilities(path, name, seq, stride, stitch, *, offset=0, heads=None, biluo=None):
    """Write only the arrays required by the selected decoder(s)."""
    data = dict(
        contig_name=name,
        seq_len=len(seq),
        offset=offset,
        stride=stride,
        stitch=stitch,
        sequence_sha256=sequence_hash(seq),
    )
    if heads is not None:
        for tag, (p, h) in zip(("fwd", "rev"), heads, strict=True):
            data[f"probs17_{tag}"] = p
            if h is not None:
                data[f"phase_{tag}"] = h
    if biluo is not None:
        for tag, (p, labels, features) in zip(("fwd", "rev"), biluo, strict=True):
            data[f"{tag}_probabilities"] = p
            data[f"{tag}_predictions"] = labels
            data[f"{tag}_feature_probs"] = features
    with atomic_output(path, "wb") as out:
        np.savez_compressed(out, **data)


def check_metadata(data, path, name, seq, stride, stitch, offset=0):
    """Check available fields. Older exports record only name and length."""
    expected = dict(
        contig_name=name,
        seq_len=len(seq),
        stride=stride,
        offset=offset,
        stitch=stitch,
        sequence_sha256=sequence_hash(seq),
    )
    for key, value in expected.items():
        if key in data and data[key].item() != value:
            raise ValueError(f"{path}: {key} mismatch for {name}")


def load_average(path, name, seq, stride, offset=0):
    """Read a paired classification/phase cache, rejecting mismatched metadata."""
    if not path.is_file():
        raise FileNotFoundError(f"No probabilities at {path}. Run with --skip-decode first.")
    with np.load(path, allow_pickle=False) as data:
        check_metadata(data, path, name, seq, stride, "avg", offset)
        arrays = []
        for tag in ("fwd", "rev"):
            if f"probs17_{tag}" not in data or f"phase_{tag}" not in data:
                raise ValueError(f"{path}: splice-graph needs class and phase probabilities")
            p, h = data[f"probs17_{tag}"], data[f"phase_{tag}"]
            if p.shape != (len(seq), 17) or h.shape != (len(seq), 4):
                raise ValueError(f"{path}: invalid {tag} probability shapes")
            arrays.append((p, h))
    return arrays
