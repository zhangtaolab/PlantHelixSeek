# PlantHelixSeek-Anno — 基因结构预测

PlantHelixSeek-Anno 是基于 PlantHelixSeek 微调的 token 分类模型。它为每个碱基打上 17 种 BILOU 标签之一（CDS / 内含子 / 5′UTR / 3′UTR / 基因间区），再解码为标准 GFF3 基因模型。

> English documentation: [README.md](README.md)

## 安装

```bash
pip install -r requirements.txt   # 在仓库根目录执行
```

PyTorch 请按平台单独安装（见 `requirements.txt` 文件头说明）。

## 下载模型

```bash
huggingface-cli download zhangtaolab/PlantHelixSeek-Anno \
    --local-dir models/PlantHelixSeek-Anno
```

## 注释基因组

```bash
python scripts/gene_annotation/annotate_genome.py \
    --genome-fasta genome.fa \
    --output-dir tmp/anno \
    --workers 8
```

| 输出 | 内容 |
| --- | --- |
| `tmp/anno/annotation.gff3` | 基因模型（`gene` / `mRNA` / `CDS` / `UTR`，含 ID/Parent） |
| `tmp/anno/probs/` | 每 contig 的中间结果（可删除） |

## 参数

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--genome-fasta` | *(必填)* | 输入 FASTA |
| `--output-dir` | *(必填)* | 输出目录 |
| `--model-path` | `models/PlantHelixSeek-Anno` | 模型目录 |
| `--pipeline` | `hybrid` | `hybrid` / `hybrid-fast` / `biluo-fast` |
| `--dtype` | `bf16` | `bf16` / `fp16` / `fp32` |
| `--workers` | `1` | 解码进程数 |
| `--window-size` | `8192` | 窗口大小 |
| `--batch-size` | `8` | 推理批大小 |
| `--min-cds-len` | `300` | 丢弃总 CDS 过短的基因（`hybrid`、`hybrid-fast`） |
| `--ig-boost` | `1.0` | 基因间区先验（`hybrid`、`hybrid-fast`；越大基因越少） |

### 管线

| 取值 | 解码方式 |
| --- | --- |
| `hybrid` *（默认）* | HMM 模型 + 通过结构校验的 BILUO 独有基因（单次推理） |
| `hybrid-fast` | HMM 模型 + 通过结构校验的 biluo-fast 独有基因（两次推理，综合最佳） |
| `biluo-fast` | 单次推理、不做平均（最快） |

## 输出格式

标准 GFF3，整基因组一个文件：

```
##gff-version 3
chr1  PlantHelixSeek-anno  gene   50801  52571  .  +  .  ID=gene_1
chr1  PlantHelixSeek-anno  mRNA   50801  52571  .  +  .  ID=gene_1.t1;Parent=gene_1
chr1  PlantHelixSeek-anno  CDS    ...
```

`--pipeline hybrid` 与 `--pipeline hybrid-fast` 需要模型目录下有 `plant_length_priors.npz`；若缺失，用 `build_length_priors.py --help` 生成一次。
