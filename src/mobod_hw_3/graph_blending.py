"""Select graph prediction blends by grouped cross-validation."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold


def grouped_folds(tasks, count, seed):
    """Keep every task for an index together, stratifying by task and label."""
    labels = np.char.add(
        tasks["label_type"].to_numpy().astype(str), tasks["y"].to_numpy().astype(str)
    )
    nodes = tasks["index"].to_numpy()
    cv = StratifiedGroupKFold(n_splits=count, shuffle=True, random_state=seed)
    folds = list(cv.split(nodes, labels, groups=nodes))
    binary = {0, 1}
    if set(tasks["y"]) != binary:
        raise ValueError("Pooled ROC-AUC requires both classes.")
    if not np.array_equal(
        np.sort(np.concatenate([held for _, held in folds])), np.arange(len(nodes))
    ):
        raise ValueError("Expected one held-out prediction for every labeled task.")
    for train, held in folds:
        if np.intersect1d(nodes[train], nodes[held]).size:
            raise ValueError("A node appears on both sides of a fold.")
        if any(set(tasks["y"][rows]) != binary for rows in (train, held)):
            raise ValueError("Each fold needs both classes for pooled ROC-AUC.")
    return folds


def _weights(scores, labels, prior, penalty):
    """Fit nonnegative weights that sum to one by penalized log loss."""

    def objective(weights):
        probabilities = np.clip(scores @ weights, 1e-6, 1 - 1e-6)
        loss = -np.mean(
            labels * np.log(probabilities) + (1 - labels) * np.log1p(-probabilities)
        )
        return loss + penalty * np.sum((weights - prior) ** 2)

    result = minimize(
        objective,
        prior,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * len(prior),
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
    )
    if not result.success:
        raise RuntimeError(f"Blend optimization failed: {result.message}")
    weights = np.maximum(result.x, 0)
    return weights / weights.sum()


@dataclass
class BlendRecipe:
    method: str
    members: tuple[str, ...]
    weights: np.ndarray | None = None
    sorted_scores: np.ndarray | None = None
    task_weights: dict | None = None
    stacker: LogisticRegression | None = None
    task_types: tuple[str, ...] = ()

    def predict(self, scores, tasks):
        if self.stacker is not None:
            return self.stacker.predict_proba(self.stack_inputs(scores, tasks))[:, 1]
        if self.sorted_scores is not None:
            # Apply the reference ranks to both validation and test probabilities.
            def percentile(ref, values):
                left = np.searchsorted(ref, values, side="left")
                right = np.searchsorted(ref, values, side="right")
                return (left + right) / (2 * len(ref))

            scores = np.column_stack(
                [
                    percentile(ref, values)
                    for ref, values in zip(self.sorted_scores.T, scores.T, strict=True)
                ]
            )
        result = scores @ self.weights
        for task, weights in (self.task_weights or {}).items():
            mask = tasks == task
            result[mask] = scores[mask] @ weights
        return np.clip(result, 0, 1)

    def stack_inputs(self, scores, tasks):
        logits = logit(np.clip(scores, 1e-5, 1 - 1e-5))
        task_indicators = tasks[:, None] == np.asarray(self.task_types)
        return np.column_stack((logits, task_indicators))


def fit_recipe(method, members, scores, tasks, labels):
    equal = np.full(len(members), 1 / len(members))
    recipe = BlendRecipe(method, members, weights=equal)
    if method == "rank":
        recipe.sorted_scores = np.sort(scores, axis=0)
    if method in ("weighted", "task_weighted"):
        recipe.weights = _weights(scores, labels, equal, penalty=0.001)
    if method == "task_weighted":
        recipe.task_weights = {}
        for task in np.unique(tasks):
            mask = tasks == task
            positives = int(labels[mask].sum())
            negatives = int(mask.sum()) - positives
            if positives and negatives:
                recipe.task_weights[task] = _weights(
                    scores[mask],
                    labels[mask],
                    recipe.weights,
                    penalty=5 / min(positives, negatives),
                )
    if method == "stack":
        recipe.task_types = tuple(np.unique(tasks))
        recipe.stacker = LogisticRegression(C=0.2, max_iter=500).fit(
            recipe.stack_inputs(scores, tasks), labels
        )
    return recipe


def compare_blends(truth, predictions, folds):
    """Score fixed and learned blends without fitting a recipe on its scoring rows."""
    names = tuple(predictions)
    tasks, labels = truth["label_type"].to_numpy(), truth["y"].to_numpy()
    settings = [
        ("equal", members)
        for n in range(1, len(names) + 1)
        for members in combinations(names, n)
    ]
    settings.extend(
        (method, names) for method in ("rank", "weighted", "task_weighted", "stack")
    )
    leaderboard = []
    by_candidate = {}
    for method, members in settings:
        scores = np.column_stack([predictions[name] for name in members])
        if method == "equal":
            oof = scores.mean(axis=1)
        else:
            oof = np.full(len(labels), np.nan)
            for train, held in folds:
                recipe = fit_recipe(
                    method, members, scores[train], tasks[train], labels[train]
                )
                oof[held] = recipe.predict(scores[held], tasks[held])
        candidate = " + ".join(members)
        by_candidate[method, candidate] = oof
        leaderboard.append(
            {
                "candidate": candidate,
                "method": method,
                "models": len(members),
                "val_auc": roc_auc_score(labels, oof),
            }
        )
    board = pl.DataFrame(leaderboard).sort(
        ["val_auc", "models", "method", "candidate"],
        descending=[True, False, False, False],
    )
    winner = board.row(0, named=True)
    method = winner["method"]
    members = tuple(winner["candidate"].split(" + "))
    scores = np.column_stack([predictions[name] for name in members])
    oof = by_candidate[method, winner["candidate"]]
    return board, fit_recipe(method, members, scores, tasks, labels), oof
