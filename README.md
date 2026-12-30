<div align="center">

<h1>TFM-Rank: Efficient In-Context Learning to Rank<br>with Tabular Foundation Models</h1>

<p>
  <a href="https://stephen-smj.github.io/TFM-Rank/"><img src="https://img.shields.io/badge/Project-Website-1E40AF?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project Website"></a>
  <a href="https://arxiv.org/abs/2612.46070"><img src="https://img.shields.io/badge/arXiv-2612.46070-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv 2612.46070"></a>
  <a href="https://github.com/Stephen-SMJ/TFM-Rank"><img src="https://img.shields.io/badge/GitHub-Code-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub"></a>
  <a href="https://huggingface.co/Stephen-SMJ/TFM-Rank-Adapters"><img src="https://img.shields.io/badge/Hugging%20Face-Adapters-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Hugging Face"></a>
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.2+">
  <img src="https://img.shields.io/badge/Backbones-TabPFN%20%7C%20TabICLv2%20%7C%20LimiX-6D28D9?style=flat-square" alt="Backbones">
</p>

<p>
  <strong>Adaptive Query Clustering</strong> · <strong>Anchored Compression</strong> · <strong>Shared Ranking Adapter</strong> · <strong>Training-Free TFM-Rank Lite</strong>
</p>

</div>

---

<div align="center">
  <img src="assets/figure1_pareto.png" alt="TFM-Rank Pareto frontier across 28 configurations" width="88%">
  <br>
  <em>
    <strong>Figure 1.</strong> Mean NDCG@10 versus end-to-end runtime (160 queries) across 28 configurations, 8 search and recommendation benchmarks, and 7 context budgets (128 to 8,192 rows). <strong>TFM-Rank</strong> ranks first overall (<strong>0.7167</strong> NDCG@10) and <strong>TFM-Rank Lite</strong> achieves <strong>48.7&times;</strong> speedup over per-query retrieval, placing both variants on the Pareto frontier.
  </em>
</div>

---

## Highlights

- **Ranking accuracy and efficiency:** Across 8 benchmarks (MSLR-WEB30K, Yahoo! Set 1, Istella, Amazon ESCI US/ES/JP, MovieLens 1M, Jester) and 7 budgets, **TFM-Rank** ranks first among 28 configurations (`0.7167` mean NDCG@10), outperforming MixturePFN at **5.5&times;** lower runtime and per-query retrieval by **+2.63 NDCG@10 points** at **7.3&times;** lower runtime.
- **Training-free variant:** **TFM-Rank Lite** omits adapter training while reaching `0.7082` mean NDCG@10, achieving a **48.7&times;** end-to-end speedup over per-query retrieval and **36.3&times;** over MixturePFN.
- **Small-budget performance:** With 128 context rows per request, TFM-Rank reaches `0.6951` mean NDCG@10, comparable to per-query retrieval using 1,024 rows (`0.6940`).
- **Cross-backbone generalization:** Both TFM-Rank and TFM-Rank Lite outperform per-query retrieval and random selection in all **42/42** backbone-budget combinations across TabPFN-2.6, TabPFN-3, TabPFN-3.5, TabICLv2, LimiX-16M, and LimiX-2.
- **Single-GPU scalability:** Warm serving latency stays at **26.7–67.6 ms** (**22&times;–64&times;** faster than per-query retrieval), scaling to **7.29 million historical candidates** (23,107 queries on Istella) on a single RTX 4090.

---

## Method Overview

<div align="center">
  <img src="assets/figure2_overview.png" alt="Overview of TFM-Rank" width="96%">
  <br>
  <em>
    <strong>Figure 2.</strong> Overview of <strong>TFM-Rank</strong>. Historical queries are clustered and compressed via Anchored Compression into reusable cached contexts. Incoming queries route to their nearest cluster center, and a lightweight shared adapter refines the frozen TFM's scores using NDCG@10-weighted pairwise preferences. <strong>TFM-Rank Lite</strong> omits the adapter.
  </em>
</div>

<br>

TFM-Rank resolves the accuracy–efficiency trade-off of in-context learning to rank with three modular components:

1. **Adaptive Query Clustering & Routing (`tfm_rank/routing.py`):** Summarizes each query by its candidate feature distribution, partitions historical queries into $C^\star \in \{1,2,3,4\}$ clusters selected via validation NDCG@10, and routes every incoming list to its nearest cluster center so all candidates share a cached context.
2. **Anchored Compression (`tfm_rank/routing.py`):** Allocates balanced per-query quotas within each cluster's $B$-row budget and retains both highest- and lowest-grade items per list, guaranteeing preservation of within-query relevance contrasts.
3. **Shared Ranking Adapter (`tfm_rank/adapter.py`):** Trains a single zero-initialized 16-unit SiLU residual head ($16{,}400$ parameters for 1,024-dim TabPFN-3.5 embeddings) across all clusters using leakage-free two-fold cross-fitting and NDCG@10-weighted RankNet loss, capturing preferences from historical items outside the $B$-row context window.

---

## Key Results

### Cross-Backbone Generalization (8 Benchmarks &times; 7 Budgets)

| Backbone | TFM-Rank | TFM-Rank Lite | Per-Query Retrieval | Random | Speedup vs. Per-Query (Rank / Lite) |
|---|---:|---:|---:|---:|---:|
| **TabPFN-2.6** | **0.7083** | 0.7050 | 0.6900 | 0.6773 | `5.1x` / `43.4x` |
| **TabPFN-3** | **0.7103** | 0.7022 | 0.6761 | 0.6741 | `5.5x` / `43.3x` |
| **TabPFN-3.5** | **0.7167** | 0.7082 | 0.6904 | 0.6764 | `7.5x` / `55.7x` |
| **TabICLv2** | **0.7105** | 0.7015 | 0.6833 | 0.6711 | `4.7x` / `50.8x` |
| **LimiX-16M** | **0.7057** | 0.6939 | 0.6768 | 0.6562 | `2.1x` / `34.5x` |
| **LimiX-2** | **0.7138** | 0.7107 | 0.6806 | 0.6599 | `2.2x` / `30.8x` |
| **Mean (42 combinations)** | **0.7109** | **0.7036** | 0.6829 | 0.6692 | **`2.8x` / `36.1x`** |

---

## Installation & Quick Start

### 1. Install

```bash
git clone https://github.com/Stephen-SMJ/TFM-Rank.git
cd TFM-Rank

# Core package (Python 3.11+)
python -m pip install -e .

# Optional: install TabPFN-3.5 backbone dependency
python -m pip install -e '.[tabpfn]'
```

### 2. Run the Instant CPU Demo & Unit Tests

```bash
# Run TFM-Rank and TFM-Rank Lite on a synthetic ranking benchmark
python run.py --demo
python run.py --demo --lite

# Run the full unit test suite
python -m unittest discover -s tests -v
```

### 3. Run with TabPFN-3.5

Provide a local **TabPFN-3.5 regression** checkpoint (`.safetensors`):

```bash
# Synthetic demo with TabPFN-3.5
python run.py --demo --checkpoint /path/to/tabpfn-3.5-regressor.safetensors --device cuda

# Custom ranking dataset (.npz)
python run.py \
  --data data/split.npz \
  --checkpoint /path/to/tabpfn-3.5-regressor.safetensors \
  --device cuda \
  --budget 1024 \
  --seed 17 \
  --search \
  --save predictions.npz
```

- Pass `--search` for web or product search tasks (uses Spearman deduplication + signed-log routing features).
- Omit `--search` for recommendation tasks (uses standardized query-mean routing features).
- Pass `--lite` to run the training-free **TFM-Rank Lite** variant.

---

## Python API

```python
from tfm_rank import Queries, TabPFN35, TFMRank, ndcg10

# Replace with your own contiguous query-grouped arrays (or try: python run.py --demo)
history = Queries(X_train, qid_train, y_train)
validation = Queries(X_val, qid_val, y_val)
test = Queries(X_test, qid_test, y_test)

# Initialize TabPFN-3.5 backbone and fit TFM-Rank (set lite=True for TFM-Rank Lite)
backbone = TabPFN35("/path/to/tabpfn-3.5-regressor.safetensors", device="cuda")
ranker = TFMRank(backbone, budget=1024, search=True, seed=17, device="cuda")
ranker.fit(history, validation)

# Score unseen candidate lists (reuses cached contexts with no refitting)
scores = ranker.predict(test.X, test.qid)
print(f"Test NDCG@10: {ndcg10(test, scores):.4f}")
```

### Custom Dataset Format (`.npz`)

Prepare a single `.npz` archive containing disjoint `train`, `val`, and `test` splits with finite numeric features, contiguous query groups, and integer relevance grades in `[0, 30]`:

| Split | Features `(n_rows, n_features)` | Query IDs `(n_rows,)` | Relevance Grades `(n_rows,)` |
|---|---|---|---|
| **History** | `X_train` | `qid_train` | `y_train` |
| **Validation** | `X_val` | `qid_val` | `y_val` |
| **Test** | `X_test` | `qid_test` | `y_test` |

---

## Repository Structure

| Path | Description |
|---|---|
| [`tfm_rank/routing.py`](tfm_rank/routing.py) | Query feature geometry, $k$-means clustering, nearest-center routing, and Anchored Compression |
| [`tfm_rank/backbone.py`](tfm_rank/backbone.py) | Frozen TabPFN-3.5 cached context fitting and pre-projection representation capture |
| [`tfm_rank/adapter.py`](tfm_rank/adapter.py) | Leakage-free two-fold cross-fitting, NDCG@10-weighted RankNet loss, and shared residual adapter |
| [`tfm_rank/ranker.py`](tfm_rank/ranker.py) | Adaptive cluster-count selection, cached online inference, and tie-aware NDCG@10 |
| [`run.py`](run.py) | CLI entry point, synthetic demo, and prediction exporter |
| [`tests/`](tests/) | Unit tests covering Anchored Compression, leakage-free cross-fitting, zero-init adapter, and caching |
| [`docs/`](docs/) | Static academic project website (deployed via GitHub Pages `/docs`) |

---

## Citation

If you find **TFM-Rank** useful in your research, please consider citing our work:

```bibtex
@misc{sun2026tfmrankefficientincontextlearning,
      title={TFM-Rank: Efficient In-Context Learning to Rank with Tabular Foundation Models},
      author={Maojun Sun and Yancheng Yuan and Binyan Jiang and Ruijian Han and Jian Huang},
      year={2026},
      eprint={2612.46070},
      archivePrefix={arXiv},
      primaryClass={cs.IR},
      url={https://arxiv.org/abs/2612.46070},
}
```
