# AttnRoute-MoE

**Attention-Prior Routing for Mixture-of-Experts Vision Transformers**  
Hanyu (Olivia) Yu

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21635491.svg)](https://doi.org/10.5281/zenodo.21635491)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Code, experiment logs, and figures for the AttnRoute-MoE paper.

---

## Overview

AttnRoute-MoE uses three scalar signals from the self-attention matrix
(entropy, cross-head variance, CLS-similarity) as a routing prior that
anneals to zero during training, leaving a standard MoE at inference.
**Key finding:** Routing diversity — not semantic content — is the primary
factor in preventing expert collapse early in training.

---

## Repository structure
experiments/logs/    JSON logs for all experiments \
experiments/results/ Figures and tables for the paper \
models/              Model class definitions (AttnRouteMoEBlock, etc.) \
training/            Training scripts \
utils/               Figure generation, analysis utilities \
data/                Data loading utilities (Tiny ImageNet)

## Setup

```bash
pip install torch torchvision transformers numpy matplotlib
# Tiny ImageNet: download from http://cs231n.stanford.edu/tiny-imagenet-200.zip
```

## Reproducing experiments

| Experiment | Description |
|---|---|
| E1 Dense | Dense ViT-B baseline | 
| E2 V-MoE | V-MoE baseline (3 seeds) | 
| E3 Expert Choice | Comparison Method | 
| E4 Version B | AttnRoute-MoE T50% (3 seeds) |
| E4b Version B | AttnRoute-MoE T25% |
| E7 Entropy only | Signal dropout ablation | 
| E8 E = 8 | E=8, k=2 (single seed, preliminary) |
| E10 Version A | AttnRoute-MoE, W_r removed |
| E10b Random Prior | Random prior ablation |
| E17 Specialization | Expert routing analysis |

All training was run on Google Colab (A100 GPU).

## Citation

If you use this paper (or this code), please cite:

```bibtex
@misc{yu2026attnroute,
  title   = {AttnRoute-MoE: Attention-Prior Routing for
             Mixture-of-Experts Vision Transformers},
  author  = {Yu, Hanyu},
  year    = {2026},
  doi     = {10.5281/zenodo.21635491},
  url     = {https://doi.org/10.5281/zenodo.21635491}
}
```

## License

MIT — see [LICENSE](LICENSE).
