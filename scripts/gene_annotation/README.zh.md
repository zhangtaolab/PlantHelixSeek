# PlantHelixSeek-Anno 基因结构预测

[English](README.md)

PlantHelixSeek-Anno 读取植物基因组 FASTA 文件，预测基因、转录本、外显子和编码区（CDS），并将结果保存为 GFF3 文件。

## 安装和下载模型

请在仓库根目录运行以下命令。先按 [requirements.txt](../../requirements.txt) 开头的说明安装 PyTorch。已有模型时可以跳过下载。

```bash
python -m pip install -r requirements.txt
hf download zhangtaolab/PlantHelixSeek-Anno --local-dir models/PlantHelixSeek-Anno
```

## 运行预测

用仓库自带的[示例序列](../../data/gene_annotation/test_sequence.fa)试跑一次。

```bash
python scripts/gene_annotation/annotate_genome.py \
    --genome-fasta data/gene_annotation/test_sequence.fa \
    --output-dir tmp/anno
```

运行结束后，在 **`tmp/anno/annotation.gff3`** 查看结果。

使用自己的基因组时，把 `--genome-fasta` 后的路径换成你的 FASTA 文件。支持 `.gz` 压缩文件。文件中可以包含多条序列，每条序列的名称（标题行中 `>` 后的第一个字段）必须唯一。

## 常用参数

| 参数 | 用法 |
| --- | --- |
| `--model-path` | 指定模型目录，默认为 `models/PlantHelixSeek-Anno` |
| `--device` | 默认自动选择设备。可用 `--device cuda:0` 指定 GPU |
| `--batch-size` | 默认为 `8`。显存不足时可改为 `4` 或 `2` |
| `--workers` | 设置 CPU 解码并行数，默认为 `1` |
| `--no-utr` | 不输出非翻译区（UTR） |

运行 `python scripts/gene_annotation/annotate_genome.py --help` 查看全部参数。

## 评估预测结果

已有预测和参考 GFF3 时，可单独运行评估，无需 GPU 或模型权重。把 `reference.gff3` 换成同一版基因组的参考注释，确保两份文件的序列名称一致。支持 `.gz` 文件。

```bash
python scripts/gene_annotation/evaluate_gff3.py \
    --predicted tmp/anno/annotation.gff3 \
    --reference-gff3 reference.gff3 \
    --output-dir tmp/anno/evaluation
```

在 `summary.tsv` 查看汇总结果，在 `per_sequence.tsv` 查看每条序列的结果。两张表都列出 TP、FP、FN、精确率、召回率和 F1。评估时区分正负链，汇总时先累加各序列的计数，再计算比率。同时比较多个预测文件可用 `--predicted A=a.gff3 B=b.gff3`。

### 六项 F1 怎么看？

**为什么 Transcript F1 是 0%，CDS Base F1 却有 93.3%？** 下图中，参考转录本 R 被预测成了 P1 和 P2 两条。方块表示 CDS 外显子，连线表示内含子，绿色标出每项指标命中的部分。

![同一条链上的示例。P1 包含 A、B，P2 包含 C 的后半段和 D。按转录本配对命中两个外显子，按独立外显子计数命中三个。](../../picture/PlantHelixSeek-Anno-evaluation-zh.svg)

| 指标 | 图中如何计数 |
| --- | --- |
| Transcript | 一条预测必须完整匹配 R 的全部 CDS 区间。P1 和 P2 都只预测了一部分，命中 0 条。 |
| Transcript-aware Exon | 转录本一对一配对，让边界完全匹配的外显子总数最多。R 与 P1 配对命中 A、B，和 P2 配对只能命中 D，所以选 P1。未配对的 P2 仍计入预测总数。 |
| CDS Exon | 把 CDS 外显子去重后逐个比较起止坐标。A、B、D 都命中，C′ 比 C 短，未命中。 |
| CDS Base | 逐碱基比较 CDS。C′ 与 C 重叠的 60 bp 也算命中，共命中 420 bp。 |
| Intron | 只看同一转录本相邻 CDS 之间的碱基。P1 和 P2 之间的空隙不算内含子，共命中 240 bp。 |
| CDS + Intron | 将 CDS 和内含子合并后逐碱基比较，同一位置只计一次。图中两段分别命中 360 和 300 bp，共 660 bp。 |

### 如何选择参考转录本（`--eval-mode`）

`--eval-mode` 只改变评估时选用的参考转录本，预测结果保持不变。省略该参数会分别输出三种模式的结果。可以用 `--eval-mode longest` 只看一种，也可以用 `--eval-mode longest any` 同时看两种。

假设一个基因有两条参考转录本，长的包含 A–B–C 三个 CDS 外显子，短的只包含 A–C。模型只预测了一条，恰好与短的完全一致。

| 模式 | 适合回答的问题 | 本例如何计数 | Transcript F1 |
| --- | --- | --- | ---: |
| `longest` | 能否预测出每个基因中 CDS 总长度最长的转录本？ | 只比较 A–B–C，未命中 | 0% |
| `all` | 能否找全参考注释中的不同 CDS 链？ | 相同的 CDS 链只计一次。本例有两条，命中一条 | 66.7% |
| `any` | 每个基因能否至少预测对一种已知转录本？ | 匹配任一条即可，每个基因最多命中一次。本例命中一个基因 | 100% |

`any` 的一对一配对规则只用于 **Transcript** 和 **Transcript-aware Exon**。计算后者时，未匹配的参考基因按 CDS 总长度最长的转录本计入漏检。其余四项都使用全部参考转录本，因此结果与 `all` 相同。
