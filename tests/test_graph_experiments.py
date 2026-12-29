"""Exercise the graph notebook with a small directed graph and isolated outputs."""

import io
import json
import unittest
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import joblib
import numpy as np
import polars as pl
import torch

from mobod_hw_3.graph_experiments import (
    VARIANTS,
    aligned_scores,
    blend,
    candidates,
    experiment_id,
    rank_candidates,
)

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/gnn_transformer_ensemble.ipynb"
SEEDS = (420, 421, 422)


def make_data(folder, shared_nodes=False):
    nodes = np.arange(60)
    pl.DataFrame(
        {
            "index": nodes,
            "node_feature_1": nodes % 2,
            "node_feature_2": np.cos(nodes),
            "node_feature_3": np.sin(nodes),
        }
    ).write_parquet(folder / "df_nodes.parquet")
    pl.DataFrame(
        {
            "index1": np.tile(nodes, 3),
            "index2": np.concatenate([(nodes + k) % len(nodes) for k in (0, 1, 2)]),
            "edge_feature_1": np.tile(np.cos(nodes), 3),
        }
    ).write_parquet(folder / "df_edges.parquet")
    tasks = pl.DataFrame(
        {
            "task_id": nodes + 100,
            "index": nodes,
            "label_type": [f"label_{3 + i % 4}" for i in nodes],
            "y": (nodes // 4) % 2,
        }
    )
    train = tasks.head(48)
    if shared_nodes:
        extra = train.filter(pl.col("label_type") == "label_3").with_columns(
            pl.lit("label_4").alias("label_type"), pl.col("task_id") + 1000
        )
        train = pl.concat([train, extra])
    train.write_csv(folder / "train.csv")
    test = tasks.tail(12).drop("y")
    test.write_csv(folder / "test.csv")
    test.select("task_id").reverse().write_csv(folder / "sample_submission.csv")


class GraphExperimentsTest(unittest.TestCase):
    def run_notebook(self, folder, **overrides):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        make_data(folder, shared_nodes=overrides.get("PIPELINE") == "extended")
        cells = json.loads(NOTEBOOK.read_text())["cells"]
        ctx = {}
        settings = dict(
            PIPELINE="legacy",
            DATA_DIR=folder,
            CACHE_ROOT=folder / "cache",
            SUBMISSION_PATH=folder / "output.csv",
            MAX_EPOCHS=1,
            DEVICE=torch.device("cpu"),
            HIDDEN_SIZE=8,
            BATCH_SIZE=16,
            display=lambda _: None,
        )
        settings.update(overrides)
        for cell in cells:
            if cell["cell_type"] != "code":
                continue
            exec(compile("".join(cell["source"]), cell["id"], "exec"), ctx)
            if "DATA_DIR" in ctx and "node_file" not in ctx:
                ctx.update(settings)
                torch.set_num_threads(1)
        return ctx

    def test_all_recipes(self):
        recipes = dict(candidates(VARIANTS, SEEDS))
        counts = Counter(len(members) for members in recipes.values())
        self.assertEqual(counts, {1: 24, 3: 8, 6: 21, 9: 18})
        for members in recipes.values():
            self.assertEqual(len(set(members)), len(members))
            families = {name.split("_")[0] for name, _ in members}
            self.assertEqual(len(families), len({name for name, _ in members}))
        triple = next(m for m in recipes.values() if len(m) == 3 * len(SEEDS))
        scores = {key: np.array([i / 10]) for i, key in enumerate(triple)}
        np.testing.assert_allclose(blend(scores, triple), [0.4])
        with self.assertRaises(ValueError):
            rank_candidates(VARIANTS, SEEDS, pl.DataFrame(), scores)

    def test_alignment(self):
        tasks = pl.DataFrame({"task_id": [1, 2]})
        scores = pl.DataFrame({"task_id": [2, 1], "score": [0.2, 0.7]})
        np.testing.assert_allclose(aligned_scores(tasks, scores), [0.7, 0.2])
        for ids, values in [
            ([1], [0.1]),
            ([1, 1], [0.1, 0.2]),
            ([1, 3], [0.1, 0.2]),
            ([1, 2], [0.1, np.nan]),
            ([1, 2], [0.1, np.inf]),
        ]:
            with self.assertRaises(ValueError):
                aligned_scores(tasks, pl.DataFrame({"task_id": ids, "score": values}))

    def test_notebook_resume_and_export(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            ctx = self.run_notebook(folder)
            folder_id, settings = ctx["run_dir"], ctx["settings"]
            self.assertEqual(ctx["leaderboard"]["candidate"].n_unique(), 71)
            self.assertEqual(len(list(folder_id.glob("*.pt"))), 24)
            self.assertNotEqual(
                folder_id.name,
                experiment_id(folder, NOTEBOOK, dict(settings, hidden=16)),
            )
            actual = pl.read_csv(folder / "output.csv")
            self.assertTrue(
                actual["task_id"].equals(ctx["test_tasks"]["task_id"].reverse())
            )
            members = [ctx["test_scores"][key] for key in ctx["winner"]]
            np.testing.assert_allclose(actual["score"], np.mean(members, axis=0)[::-1])
            # Simulate interruption after 23 complete runs. Only the missing run may fit.
            missing = next(folder_id.glob("*.pt"))
            missing.rename(folder / "unfinished.tmp")
            ctx["fit"] = Mock(wraps=ctx["fit"])
            restored, _, _ = ctx["run_experiment"](folder_id, settings)
            ctx["fit"].assert_called_once()
            for key, values in restored.items():
                np.testing.assert_allclose(values, ctx["validation_scores"][key])
            ctx["Neighborhood"] = Mock(
                side_effect=AssertionError("unexpected graph load")
            )
            ctx["run_experiment"](folder_id, settings)
            ctx["Neighborhood"].assert_not_called()

    def test_layers_relations_and_weights(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            ctx = self.run_notebook(
                Path(tmp),
                EXPERIMENTS=VARIANTS[:1],
                MODEL_SEEDS=(420,),
                WRITE_SUBMISSION=False,
                CALIBRATION_FOLDS=2,
                CALIBRATION_EPOCHS=1,
            )
            self.assertFalse(ctx["SUBMISSION_PATH"].exists())
            for variant in VARIANTS:
                graph = ctx["Neighborhood"](variant.hops, variant.direction)
                model = ctx["build_model"](graph, variant, graph.train, 420)
                self.assertEqual(len(model.layers), variant.hops)
                batch = graph.make_batch(graph.train[0])
                _, index, relations, attrs, sizes = batch
                reverse = relations >= len(ctx["NODE_TYPES"]) ** 2
                self.assertEqual(
                    bool(reverse.any()), variant.direction == "bidirectional"
                )
                self.assertFalse((index[0, reverse] == index[1, reverse]).any())
                self.assertEqual(len(sizes), variant.hops)
                output = model.eval()(*batch)
                self.assertEqual(output.shape, (sizes[-1], 4))
                self.assertTrue(torch.isfinite(output).all())
                weights = model.encode_edges(relations, attrs)
                if variant.edge_mode == "none":
                    self.assertIsNone(weights)
                elif variant.edge_mode in {"gate", "weighted"}:
                    torch.testing.assert_close(weights, torch.ones_like(weights))
                    output.sum().backward()
                    self.assertGreater(model.gate.weight.grad.abs().sum().item(), 0)

    def test_extended_cross_validation_resume_and_recipe(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            ctx = self.run_notebook(
                folder,
                PIPELINE="extended",
                FINAL_EPOCHS=1,
                CATBOOST_ITERATIONS=3,
            )
            run_dir = ctx["run_dir"]
            self.assertEqual(len(list(run_dir.glob("fold_*.pt"))), 45)
            self.assertEqual(len(list(run_dir.glob("catboost_*.pt"))), 5)
            self.assertEqual(
                sum(pl.read_csv(p).height for p in run_dir.glob("tuning_*.csv")), 12
            )
            oof = pl.read_parquet(run_dir / "out_of_fold.parquet")
            self.assertEqual(oof.height, ctx["train_tasks"].height)
            self.assertEqual(
                oof.group_by("index").agg(pl.col("fold").n_unique())["fold"].max(), 1
            )
            recipe = joblib.load(run_dir / "winner.joblib")
            scores = [
                recipe.predict(
                    pl.read_parquet(p).select(*recipe.members).to_numpy(),
                    ctx["test_tasks"]["label_type"].to_numpy(),
                )
                for p in sorted(run_dir.glob("test_fold_*.parquet"))
            ]
            self.assertEqual(len(scores), ctx["CV_FOLDS"])
            np.testing.assert_allclose(
                pl.read_csv(folder / "output.csv")["score"],
                np.mean(scores, axis=0)[::-1],
            )

            # Retry the final stage with one GNN checkpoint missing.
            next(run_dir.glob("fold_*.pt")).rename(folder / "unfinished.tmp")
            ctx["cv_gnn_run"] = Mock(wraps=ctx["cv_gnn_run"])
            ctx["graph_factory"] = Mock(wraps=ctx["graph_factory"])
            oof_retry, _ = ctx["run_finalists"](
                run_dir,
                ctx["folds"],
                ctx["finalists"],
                ctx["train_tasks"],
                ctx["test_tasks"],
                (ctx["MODEL_SEEDS"], ctx["CATBOOST_ITERATIONS"], 1),
                ctx["graph_factory"],
                ctx["cv_gnn_run"],
                Mock(side_effect=AssertionError("unexpected feature reload")),
            )
            ctx["cv_gnn_run"].assert_called_once()
            ctx["graph_factory"].assert_called_once()
            for name, values in oof_retry.items():
                np.testing.assert_allclose(values, ctx["oof"][name])
