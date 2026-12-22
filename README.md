# TFM-Rank

TFM-Rank reuses a small set of fitted tabular models to rank candidate lists.
It clusters historical queries, compresses each cluster into a labeled context,
and routes an incoming list to one fitted model. A shared adapter learns a
score correction from within-query preferences. **TFM-Rank Lite** uses the same
contexts and routes and skips the adapter.

This repository contains the core method and a single-split evaluation entry
point. It does not redistribute benchmark data, model weights, or training
artifacts. Dataset preparation, the baseline suite and timing harness are outside
its scope.

## Quick start

Use Python 3.11 in a fresh environment. These checks run on CPU without weights
or network access after installation.

```bash
python -m pip install -e .
python run.py --demo
python run.py --demo --lite
python -m unittest discover -s tests -v
```

The demo generates 48 query lists and uses Ridge to exercise the interfaces.
Its score is a smoke test. To run the paper backbone on the same generated
lists, provide a compatible local **TabPFN-3.5 regression** checkpoint.

```bash
python -m pip install -e '.[tabpfn]'
python run.py --demo --checkpoint /path/to/model.safetensors
```

The backbone wrapper targets the output projection in the TabPFN package
version pinned in `pyproject.toml`. It averages the input representations of
four ensemble members and preserves the native regression score. Obtain the
checkpoint separately under the provider's terms. No API key is required by
this repository.

## Run on your own data

Prepare one NPZ archive. Each split contains a feature matrix, an array of
query IDs, and relevance grades. The ID and grade arrays must be one-dimensional.

| Split | Numeric features, shape (rows, features) | Query IDs | Integer grades |
|---|---|---|---|
| History | `X_train` | `qid_train` | `y_train` |
| Validation | `X_val` | `qid_val` | `y_val` |
| Test | `X_test` | `qid_test` | `y_test` |

Use finite features with the same columns in every split. Supply disjoint
query IDs of the same type across splits. Store IDs as integers or fixed-width
strings. Keep each list contiguous in its original candidate order. A history
needs at least two lists, each containing at least two candidates. Grades run
from 0 to 30 with larger values preferred. Use a budget that gives TabPFN at
least two distinct grades in each fitted context.

```bash
python run.py --data data/split.npz --checkpoint /path/to/model.safetensors \
    --device cuda --budget 1024 --seed 17 --search --save predictions.npz
```

Use `--search` for web or product search. It removes highly correlated columns
and applies a signed log transformation for routing only. Omit the flag for
recommendation tasks, where routing uses standardized query means. Both paths
normalize query vectors and pass the original features to the backbone. Add
`--lite` to skip adapter training. The optional output contains the original
`qid`, a `score` for each input row, and its one-based `rank` within its query.
Evaluation averages NDCG@10 over queries with nonzero ideal gain and uses the
expected gain across tied scores. The exported ranking resolves ties stably.

## Reuse a fitted ranker

```python
from tfm_rank import Queries, TabPFN35, TFMRank

history = Queries(X_train, qid_train, y_train)
validation = Queries(X_val, qid_val, y_val)
backbone = TabPFN35(checkpoint, device="cuda")
ranker = TFMRank(backbone, budget=1024, seed=17, device="cuda", search=True)
ranker.fit(history, validation)
scores = ranker.predict(X_test, qid_test)
```

Call `predict` repeatedly with complete, unlabeled lists. Each call returns
scores in input order. Rank in descending order **within each query**.

## Experimental protocol

- **Budget.** B is an even row limit per context. With C clusters the deployed
  bank holds C contexts of B rows each. A request accesses one. Short clusters
  borrow nearby historical lists. Each retained list gets at least two rows.
  The sampler preserves the highest and lowest grades when they differ.
- **Selection.** At setup, validation NDCG@10 selects C from 1 through 4 before
  adapter training. Ties favor fewer clusters. The code skips counts that exceed
  the number of distinct query vectors. It rebuilds the winning bank after the
  sweep to limit peak memory. To fix C in an ablation, pass e.g. `counts=(1,)`.
- **Supervision.** Every historical list with multiple grades is eligible,
  including rows omitted by compression. For a list represented in any context,
  a two-fold split excludes its entire query from the context used to generate
  training features. Other lists reuse the deployed predictors. The centers stay
  fixed. When a fold contains fewer than B rows, all its rows are used.
- **Adaptation.** One zero-output 16-unit residual head is shared across the bank.
  Training uses NDCG@10-weighted RankNet with a correction penalty. Validation
  selects among steps 16, 48 and 128. Test grades are used only for evaluation.
- **Paper settings.** The main runs use B in {128, 256, 512, 1024, 2048, 4096, 8192},
  three history draws (17, 29, 43), 356 validation lists and 160 test lists.
  Supply the corresponding history split for each draw. The seed controls
  sampling, clustering and training within a supplied split.

## Code map

| File | Responsibility |
|---|---|
| [routing.py](tfm_rank/routing.py) | Query geometry, clustering, nearest-center routing and Anchored Compression |
| [backbone.py](tfm_rank/backbone.py) | Fitted TabPFN-3.5 state, native predictions and candidate embeddings |
| [adapter.py](tfm_rank/adapter.py) | Query exclusion, weighted RankNet, adapter optimization and checkpoint selection |
| [ranker.py](tfm_rank/ranker.py) | Validation, reusable inference and tie-aware NDCG@10 |
| [run.py](run.py) | CLI, synthetic example and ranking export |
