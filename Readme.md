# Dink-Net Implementation

Implementation of **Dink-Net: Neural Clustering on Large Graphs** (ICML 2023).

## Files

| File | Purpose |
|---|---|
| `dinknet.py` | Core model — GCNEncoder, losses, DinkNet, DinkNetTrainer |
| `baseline_comparison.py` | Runs Dink-Net vs K-Means, Spectral, GMM |
| `requirements.txt` | Python dependencies |

## Quick Start

```bash
pip install -r requirements.txt

# Run Dink-Net on Cora only
python dinknet.py

# Run full comparison table (Dink-Net vs 3 baselines)
python baseline_comparison.py
```

## Datasets Used in the Paper

| Dataset | Nodes | Edges | Features | Classes |
|---|---|---|---|---|
| Cora | 2,708 | 5,278 | 1,433 | 7 |
| CiteSeer | 3,327 | 4,614 | 3,703 | 6 |
| Amazon-Photo | 7,650 | 119,081 | 745 | 8 |
| ogbn-arxiv | 169,343 | 1,166,243 | 128 | 40 |
| Reddit | 232,965 | 23,213,838 | 602 | 41 |
| ogbn-products | 2,449,029 | 61,859,140 | 100 | 47 |
| ogbn-papers100M | 111M | 1.6B | 128 | 172 |

## Key Equations

- **Discrimination Loss** (pre-training): `L = (1/N) Σ [log(1/g_i) + log(1/(1-g'_i))]`
- **Dilation Loss** (push centres apart): `L = -1/[K(K-1)] Σ Σ ‖Ci - Cj‖²`
- **Shrink Loss** (pull samples to centres): `L = 1/(BK) Σ Σ ‖Hi - Cj‖²`
- **Total Loss**: `L = L_dilation + L_shrink + α·L_discri`
- **Inference**: `ŷ_i = argmin_j ‖H_i - C_j‖₂`