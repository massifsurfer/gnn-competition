"""Configurations, resumable runs and equal-weight graph model comparisons."""

import hashlib
import json
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import polars as pl
import torch
from sklearn.metrics import roc_auc_score


@dataclass(frozen=True)
class Variant:
    family: str
    hops: int
    direction: str
    edge_mode: str

    @property
    def name(self):
        return f"{self.family}_{self.hops}h_{self.direction}_{self.edge_mode}"


VARIANTS = (
    Variant("transformer", 2, "incoming", "compressed"),
    Variant("transformer", 3, "incoming", "compressed"),
    Variant("graphsage", 2, "incoming", "gate"),
    Variant("graphsage", 3, "incoming", "gate"),
    Variant("graphsage", 2, "bidirectional", "gate"),
    Variant("graphconv", 2, "incoming", "weighted"),
    Variant("graphconv", 3, "incoming", "weighted"),
    Variant("graphconv", 2, "incoming", "none"),
)


def experiment_id(data_dir, notebook, settings):
    """Hash inputs and executable code. Saved notebook outputs are irrelevant."""
    digest = hashlib.sha256()
    for name in ("train.csv", "test.csv", "df_nodes.parquet", "df_edges.parquet"):
        with (data_dir / name).open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    digest.update(Path(__file__).read_bytes())
    digest.update(json.dumps([settings, code], sort_keys=True).encode())
    return digest.hexdigest()[:20]


def aligned_scores(tasks, predictions):
    """Return probabilities in requested task order, requiring an exact ID match."""
    ids = tasks["task_id"]
    keys = predictions["task_id"]
    if (
        len(keys) != len(ids)
        or ids.null_count()
        or keys.null_count()
        or ids.n_unique() != len(ids)
        or keys.n_unique() != len(keys)
    ):
        raise ValueError("Expected exactly one prediction per task ID.")
    if ids.equals(keys):
        scores = predictions["score"]
    else:
        scores = tasks.select("task_id").join(
            predictions.select("task_id", "score"),
            on="task_id",
            how="left",
            validate="1:1",
            maintain_order="left",
        )["score"]
    values = scores.to_numpy().astype(np.float64, copy=False)
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("Missing task ID or invalid probability.")
    return values


def save_run(path, settings, result):
    """Publish a single complete checkpoint after scoring the restored model."""
    model, history, validation, test = result
    record = {
        "settings": settings,
        "state_dict": model.state_dict(),
        "history": history,
        "best_epoch": max(history, key=lambda row: row["val_auc"])["epoch"],
        "validation": validation.select("task_id", "score").to_dict(as_series=False),
        "test": None
        if test is None
        else test.select("task_id", "score").to_dict(as_series=False),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with temp:
            torch.save(record, temp)
        Path(temp.name).replace(path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def load_scores(path, settings, validation_tasks, test_tasks):
    """A failed or interrupted fit has no published checkpoint."""
    if not path.is_file():
        return None
    record = torch.load(path, map_location="cpu", weights_only=True)
    if record["settings"] != settings or not record["state_dict"]:
        return None
    val = aligned_scores(validation_tasks, pl.DataFrame(record["validation"]))
    test = None
    if test_tasks is not None:
        if record["test"] is None:
            return None
        test = aligned_scores(test_tasks, pl.DataFrame(record["test"]))
    return val, test, record["history"]


def candidates(variants, seeds):
    """Map each candidate to its equally weighted (variant, seed) members."""
    if not seeds or not variants or len(set(seeds)) != len(seeds):
        raise ValueError("Choose at least one variant and distinct seeds.")
    if len({v.name for v in variants}) != len(variants):
        raise ValueError("Duplicate graph variant.")
    families = {}
    members = {}
    for v in variants:
        families.setdefault(v.family, []).append(v.name)
        members[v.name] = tuple((v.name, seed) for seed in seeds)
        for key in members[v.name]:
            yield f"{v.name}@{key[1]}", (key,)
        if len(seeds) > 1:
            yield v.name, members[v.name]

    # All variants have the same seed count, so averaging the flattened
    # members is equivalent to averaging each variant and then the variants.
    for count in (2, 3):
        for group in combinations(families.values(), count):
            for names in product(*group):
                yield (
                    " + ".join(names),
                    tuple(key for name in names for key in members[name]),
                )


def blend(scores, members):
    return np.mean([scores[key] for key in members], axis=0, dtype=np.float64)


def rank_candidates(variants, seeds, truth, scores):
    expected = {(v.name, seed) for v in variants for seed in seeds}
    if set(scores) != expected:
        raise ValueError("Predictions do not match the requested variants and seeds.")
    recipes = dict(candidates(variants, seeds))
    rows = []
    for name, members in recipes.items():
        auc = roc_auc_score(truth["y"].to_numpy(), blend(scores, members))
        rows.append({"candidate": name, "models": len(members), "val_auc": float(auc)})
    # Prefer fewer models on an exact tie and give remaining ties a stable order.
    board = pl.DataFrame(rows).sort(
        ["val_auc", "models", "candidate"], descending=[True, False, False]
    )
    return board, recipes[board["candidate"][0]]
