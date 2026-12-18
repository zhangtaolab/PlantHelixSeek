# PlantHelixSeek-Anno — Gene Structure Prediction

PlantHelixSeek-Anno is a token-classification model fine-tuned from PlantHelixSeek. It labels every nucleotide with one of 17 BILOU tags (CDS / intron / 5′UTR / 3′UTR / intergenic) and decodes them into standard GFF3 gene models.

> 中文文档见 [README.zh.md](README.zh.md)。

## Install

```bash
pip install -r requirements.txt   # run from the repository root
```

Install PyTorch separately for your platform (see the header of `requirements.txt`).

## Download model

```bash
huggingface-cli download zhangtaolab/PlantHelixSeek-Anno \
    --local-dir models/PlantHelixSeek-Anno
```

## Annotate a genome

```bash
python scripts/gene_annotation/annotate_genome.py \
    --genome-fasta genome.fa \
    --output-dir tmp/anno \
    --workers 8
```

| Output                       | Contents                                                              |
| ---------------------------- | --------------------------------------------------------------------- |
| `tmp/anno/annotation.gff3` | Gene models (`gene` / `mRNA` / `CDS` / `UTR`, with ID/Parent) |
| `tmp/anno/probs/`          | Intermediate per-contig arrays (safe to delete)                       |

## Options

| Flag               | Default                        | Description                                           |
| ------------------ | ------------------------------ | ----------------------------------------------------- |
| `--genome-fasta` | *(required)*                 | Input FASTA                                           |
| `--output-dir`   | *(required)*                 | Output directory                                      |
| `--model-path`   | `models/PlantHelixSeek-Anno` | Model directory                                  |
| `--pipeline`     | `hybrid`                     | `hybrid` / `hybrid-fast` / `biluo-fast`                                   |
| `--dtype`        | `bf16`                       | `bf16` / `fp16` / `fp32`                        |
| `--workers`      | `1`                          | Decoder processes                                     |
| `--window-size`  | `8192`                       | Window size                                           |
| `--batch-size`   | `8`                          | Inference batch size                                  |
| `--min-cds-len`  | `300`                        | Drop genes with shorter total CDS (`hybrid`, `hybrid-fast`) |
| `--ig-boost`     | `1.0`                        | Intergenic prior (`hybrid`, `hybrid-fast`; higher = fewer genes) |

### Pipelines

| Value                   | Decoder                                                                        |
| ----------------------- | ------------------------------------------------------------------------------ |
| `hybrid` *(default)* | HMM models + structurally valid BILUO-only genes (one inference pass) |
| `hybrid-fast` | HMM models + structurally valid BILUO-fast-only genes (two inference passes, best overall) |
| `biluo-fast`          | Single-pass, no averaging (fastest)                                            |

## Output format

Standard GFF3, one file per genome:

```
##gff-version 3
chr1  PlantHelixSeek-anno  gene   50801  52571  .  +  .  ID=gene_1
chr1  PlantHelixSeek-anno  mRNA   50801  52571  .  +  .  ID=gene_1.t1;Parent=gene_1
chr1  PlantHelixSeek-anno  CDS    ...
```

`--pipeline hybrid` and `--pipeline hybrid-fast` need `plant_length_priors.npz` in the model directory. If it is missing, generate it once with `build_length_priors.py --help`.
