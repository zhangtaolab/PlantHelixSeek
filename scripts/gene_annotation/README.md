# PlantHelixSeek-Anno gene structure prediction

[中文](README.zh.md)

PlantHelixSeek-Anno reads a plant genome in FASTA format and predicts genes, transcripts, exons and coding sequences (CDS). It writes the annotations to a GFF3 file.

## Install dependencies and download the model

Run the commands from the repository root. First, install PyTorch using the instructions at the top of [requirements.txt](../../requirements.txt). Skip the download if you already have the model.

```bash
python -m pip install -r requirements.txt
hf download zhangtaolab/PlantHelixSeek-Anno --local-dir models/PlantHelixSeek-Anno
```

## Annotate a genome

Try the [example sequence](../../data/gene_annotation/test_sequence.fa) included in the repository.

```bash
python scripts/gene_annotation/annotate_genome.py \
    --genome-fasta data/gene_annotation/test_sequence.fa \
    --output-dir tmp/anno
```

Find the results in **`tmp/anno/annotation.gff3`**.

To annotate your own genome, replace the path after `--genome-fasta` with your FASTA file. You can use a gzip-compressed file (`.gz`) and include multiple sequences. Each sequence must have a unique name, taken from the first field after `>` in its header.

## Common options

| Option | Usage |
| --- | --- |
| `--model-path` | Set the model directory. Defaults to `models/PlantHelixSeek-Anno` |
| `--device` | The device is selected automatically. Use `--device cuda:0` to select a GPU |
| `--batch-size` | Defaults to `8`. Try `4` or `2` if you run out of GPU memory |
| `--workers` | Set the number of CPU workers for decoding. Defaults to `1` |
| `--no-utr` | Omit untranslated regions (UTRs) from the output |

Run `python scripts/gene_annotation/annotate_genome.py --help` to see all options.

## Evaluate predictions

You can evaluate existing GFF3 files without a GPU or model weights. Replace `reference.gff3` with a reference annotation for the same genome assembly. Use matching sequence names in both files. Compressed `.gz` files are supported.

```bash
python scripts/gene_annotation/evaluate_gff3.py \
    --predicted tmp/anno/annotation.gff3 \
    --reference-gff3 reference.gff3 \
    --output-dir tmp/anno/evaluation
```

Open `summary.tsv` for overall results or `per_sequence.tsv` for individual sequences. Both tables report TP, FP, FN, precision, recall and F1. Matches must be on the same strand. Overall rates use counts pooled across sequences. Use `--predicted A=a.gff3 B=b.gff3` to compare multiple predictions.

### Reading the six F1 scores

**How can Transcript F1 be 0% when CDS Base F1 is 93.3%?** In this example, the prediction splits one reference transcript R into P1 and P2. Blocks represent CDS exons, connecting lines represent introns, and green marks the matches for each metric.

![On the same strand, P1 contains A and B. P2 contains the second half of C and all of D. Pairing transcripts matches two exons. Counting distinct exons matches three.](../../picture/PlantHelixSeek-Anno-evaluation.svg)

| Metric | What counts in this example |
| --- | --- |
| Transcript | One prediction must match the entire chain of CDS intervals in R. Neither P1 nor P2 does, so there are zero matches. |
| Transcript-aware Exon | Pair transcripts one-to-one to maximize the total number of exact exon matches. R pairs with P1 because it matches A and B, while P2 matches only D. The exons in P2 still count toward the prediction total. |
| CDS Exon | Compare the start and end of each distinct CDS exon. A, B and D match. C′ is shorter than C. |
| CDS Base | Count every shared CDS base, including the 60 bp that C′ shares with C. The total is 420 bp. |
| Intron | Count shared bases between adjacent CDS intervals in the same transcript. The gap between P1 and P2 is excluded, leaving 240 matching bases. |
| CDS + Intron | Combine CDS and introns, counting each base once per strand. The two matching spans cover 360 and 300 bp, for a total of 660 bp. |

### Choosing reference transcripts (`--eval-mode`)

`--eval-mode` changes which reference transcripts are used to score the same predictions. By default, the evaluator reports all three modes separately. Use `--eval-mode longest` for one mode or `--eval-mode longest any` for two.

Suppose a gene has two reference transcripts. The longer one contains CDS exons A–B–C and the shorter one contains A–C. The only prediction matches A–C exactly.

| Mode | What do you want to know? | How this example scores | Transcript F1 |
| --- | --- | --- | ---: |
| `longest` | Can the model recover the transcript with the greatest total CDS length per gene? | Only A–B–C is scored. A–C misses it. | 0% |
| `all` | Can the model recover every distinct reference CDS chain? | Identical chains count once. Here one of two chains matches. | 66.7% |
| `any` | Can the model recover at least one known isoform of each gene? | Either isoform counts, with at most one match per gene. The one gene is matched. | 100% |

In `any`, the one-match-per-gene rule applies only to **Transcript** and **Transcript-aware Exon**. For the latter, unmatched reference genes contribute the exons of their longest CDS isoform as false negatives. The other four metrics use all reference isoforms, so their scores are identical to `all`.
