---
license: cc-by-nc-4.0
tags:
- plant
- genomics
---

# Cis-regulatory-element benchmark data

This directory contains example input for the `PlantHelixSeek-CRE` pipeline.

The training data cover 16 plant species in PlantCADB. After filtering, there
were 893,337 positive and 1,610,585 background windows, a ratio of 1 to 1.80.
See the [CRE model card](../../docs/model_cards/PlantHelixSeek-CRE.md).

The full training and benchmark data are distributed through the PlantHelixSeek
collection on Hugging Face (https://huggingface.co/collections/zhangtaolab/planthelixseek)
and ModelScope. The pipeline code is in `scripts/` of this repository.

## Citation

Wu Y, He Y, Chen L, Liu Y, Wang T, Zhao H, Zhang Y, Zhang T. PlantHelixSeek
learns transferable genome representations that capture conserved genome
grammar for functional interpretation across plant species. Molecular Plant,
2026. Manuscript MOLECULAR-PLANT-D-26-00999 (DOI to be assigned).

## License

CC-BY-NC 4.0 (research use; contact the authors for commercial licensing).
