# MIPT GNN 2026

Graph-based classification for the MIPT GNN 2026 competition. The final solution blends three two-hop graph Transformers with CatBoost, using separate weights for each label type.

- [Final solution notebook](notebooks/gnn_transformer_ensemble.ipynb) — training, evaluation, and submission export.
- [Baseline notebook](notebooks/gnn_mt_baseline_2026.ipynb) — the original reference implementation.

## Result

The final ensemble scored **0.767624 pooled out-of-fold ROC-AUC** in five-fold cross-validation grouped by node. The final notebook includes per-label scores and the earlier single-split results.

## Run locally

Download the competition archive with `kaggle competitions download -c mipt-gnn-2026` using a Kaggle account with competition access. Extract it into `data/01_raw/mipt-gnn-2026/`. This directory should contain `df_nodes.parquet`, `df_edges.parquet`, `train.csv`, `test.csv`, and `sample_submission.csv`.

From the repository root, start JupyterLab.

```sh
uv sync
uv run jupyter lab
```

Open the final solution notebook and run all cells. Allow about 3–5 hours for a fresh CPU run. The notebook writes predictions to `data/07_model_output/submission_gnn.csv`.

Run the tests with `uv run --extra dev pytest`.
