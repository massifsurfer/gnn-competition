"""Screen graph configurations and train resumable five-fold finalists."""

import hashlib
import json
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import optuna
import polars as pl
import torch
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score

from mobod_hw_3.graph_experiments import Variant, aligned_scores, load_scores
from mobod_hw_3.graph_model_options import ModelOptions

LEGACY_ID = "33731505522968dfe7bc"
LEGACY_DATA = "31be0c801e00bd057563abe6eb61413a88a5d076546ac5db16f8df16886962dc"
LEGACY_SEEDS = (420, 421, 422)
LEGACY_SETTINGS = dict(
    split=402,
    seeds=LEGACY_SEEDS,
    batch_size=200,
    structure=True,
    pooling=True,
    hidden=64,
    heads=2,
    edge_width=16,
    dropout=0.4,
    attention_dropout=0.2,
    edge_dropout=0.1,
    lr=0.0005,
    weight_decay=0.001,
    smoothing=0.01,
    epochs=12,
    patience=5,
    calibration_folds=0,
    calibration_epochs=6,
    include_test=True,
    device="cpu",
    torch_version="2.11.0+cpu",
)
TARGET_AUC = 0.785
GNNS = (
    Variant("pna", 2, "incoming", "compressed"),
    Variant("gatv2", 2, "incoming", "compressed"),
)


def training_cache(cache_root, data_dir, notebook, training_cells, settings):
    """Fingerprint the training inputs independently of blend and export cells."""
    digest = hashlib.sha256()
    for name in ("train.csv", "test.csv", "df_nodes.parquet", "df_edges.parquet"):
        with (data_dir / name).open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
    data_digest = digest.hexdigest()
    code = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    for cell in code:
        if cell["id"] in training_cells:
            digest.update("".join(cell["source"]).encode())
    for name in (
        "graph_cv.py",
        "graph_features.py",
        "graph_experiments.py",
        "graph_model_options.py",
    ):
        digest.update(Path(__file__).with_name(name).read_bytes())
    packages = (
        "numpy",
        "polars",
        "pyarrow",
        "scikit-learn",
        "torch-geometric",
        "catboost",
    )
    digest.update(json.dumps([version(package) for package in packages]).encode())
    digest.update(json.dumps(settings, sort_keys=True).encode())
    folder = cache_root / f"cv_{digest.hexdigest()[:20]}"
    folder.mkdir(parents=True, exist_ok=True)
    return folder, data_digest


def _file(folder, config):
    key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:24]
    return folder / f"{config['stage']}_{key}.pt"


def _predict_cached(folder, config, truth, test, train):
    path = _file(folder, config)
    if path.is_file():
        record = torch.load(path, map_location="cpu", weights_only=True)
        if record["config"] != config:
            raise ValueError(f"Training configuration mismatch in {path}")
        print(f"Reusing {path.name}", flush=True)
    else:
        state, validation, test_predictions = train()
        record = {
            "config": config,
            "state": state,
            "validation": validation.select("task_id", "score").to_dict(
                as_series=False
            ),
            "test": None
            if test_predictions is None
            else test_predictions.select("task_id", "score").to_dict(as_series=False),
        }
        with TemporaryDirectory(dir=folder) as tmp:
            staged = Path(tmp) / "complete.pt"
            torch.save(record, staged)
            staged.replace(path)

    val = aligned_scores(truth, pl.DataFrame(record["validation"]))
    score_test = (
        None if test is None else aligned_scores(test, pl.DataFrame(record["test"]))
    )
    return val, score_test


def legacy_predictions(root, data_digest, variants, seed, truth, test):
    if data_digest != LEGACY_DATA or seed != LEGACY_SEEDS[0]:
        return {}
    result = {}
    for variant in variants:
        for run_seed in LEGACY_SEEDS:
            path = root / LEGACY_ID / f"{variant.name}_{run_seed}.pt"
            config = dict(LEGACY_SETTINGS, variant=asdict(variant), seed=run_seed)
            cached = load_scores(path, config, truth, test)
            if cached is not None:
                result[variant.name, run_seed] = cached[0]
    return result


def _name(variant, options):
    return variant.name + options.suffix


def _by_neighborhood(configurations):
    groups = {}
    for variant, options in configurations:
        groups.setdefault((variant.hops, variant.direction), []).append(
            (variant, options)
        )
    return groups.items()


def _score_config(folder, variant, options, seed, fold, truth, test, train):
    stage = "screen" if fold is None else "fold"
    config = dict(
        stage=stage,
        fold=fold,
        seed=seed,
        variant=asdict(variant),
        options=asdict(options),
    )
    return _predict_cached(folder, config, truth, test, train)


def screen_models(folder, variants, options, settings, graph_factory, gnn_run, splits):
    """Use matching single-seed pool scores, tuning the three strongest initial configs."""
    train, held, legacy = splits
    labels = held["y"].to_numpy()
    seed, trials, finalists = settings
    configs = [(v, options) for v in (*variants, *GNNS)]
    two_hops = 2
    transformer = next(
        v for v in variants if v.family == "transformer" and v.hops == two_hops
    )
    sage = next(
        v for v in variants if v.family == "graphsage" and v.direction == "incoming"
    )
    changes = (
        {"jumping": True},
        {"task_heads": True},
        {"jumping": True, "task_heads": True},
    )
    configs.extend(
        (v, ModelOptions(**(asdict(options) | extra)))
        for v in (transformer, sage)
        for extra in changes
    )

    scores = {}
    studies = {}

    def score(graph, variant, opts):
        values, _ = _score_config(
            folder,
            variant,
            opts,
            seed,
            None,
            held,
            None,
            lambda: gnn_run(graph(), variant, opts, seed, (train, held, None), True),
        )
        return roc_auc_score(labels, values)

    def with_graph(hops, direction):
        graph = None

        def load():
            nonlocal graph
            if graph is None:
                graph = graph_factory(hops, direction, (train, held))
            return graph

        return load

    def ranked():
        return sorted(scores, key=lambda pair: (-scores[pair], _name(*pair)))

    for (hops, direction), entries in _by_neighborhood(configs):
        graph = with_graph(hops, direction)
        for v, opts in entries:
            prior = legacy.get((v.name, seed)) if opts == ModelOptions() else None
            scores[v, opts] = (
                roc_auc_score(labels, prior)
                if prior is not None
                else score(graph, v, opts)
            )
        graph = None

    shortlist = ranked()[:finalists]
    budgets = {
        entry: trials // len(shortlist) + (i < trials % len(shortlist))
        for i, entry in enumerate(shortlist)
    }

    def tune(trial, graph, variant, opts):
        hidden = trial.suggest_categorical("hidden", [opts.hidden, opts.hidden * 2])
        updated = ModelOptions(
            **(
                asdict(opts)
                | {
                    "lr": trial.suggest_float("lr", 0.00025, 0.002, log=True),
                    "hidden": hidden,
                    "dropout": trial.suggest_float("dropout", 0.15, 0.5, step=0.05),
                    "weight_decay": trial.suggest_float(
                        "weight_decay", 0.0001, 0.005, log=True
                    ),
                    "heads": trial.suggest_categorical(
                        "heads", [opts.heads, opts.heads * 2]
                    )
                    if variant.family in ("transformer", "gatv2")
                    and opts.hidden % (opts.heads * 2) == 0
                    else opts.heads,
                }
            )
        )
        scores[variant, updated] = score(graph, variant, updated)
        return scores[variant, updated]

    for (hops, direction), entries in _by_neighborhood(shortlist):
        graph = with_graph(hops, direction)
        for v, opts in entries:
            if budgets[v, opts] == 0:
                continue
            study = optuna.create_study(
                direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed)
            )
            study.optimize(
                lambda trial: tune(trial, graph, v, opts), n_trials=budgets[v, opts]
            )
            studies[_name(v, opts)] = study.trials_dataframe()
        graph = None

    board = pl.DataFrame(
        [
            {"candidate": _name(v, opts), "screen_auc": scores[v, opts]}
            for v, opts in ranked()
        ]
    )
    return ranked()[:finalists], board, studies


def _attach_features(tasks, features):
    return (
        tasks.select("index", "label_type")
        .join(features, on="index", how="left", validate="m:1", maintain_order="left")
        .drop("index")
        .to_pandas()
    )


def catboost_run(train, held, test, iterations, threads, features):
    model = CatBoostClassifier(
        loss_function="Logloss",
        iterations=iterations,
        depth=5,
        learning_rate=0.05,
        cat_features=["label_type"],
        thread_count=threads,
        random_seed=420,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(_attach_features(train, features), train["y"].to_numpy())

    def predict(tasks):
        if tasks is None:
            return None
        scores = model.predict_proba(_attach_features(tasks, features))[:, 1]
        return tasks.select("task_id").with_columns(pl.Series("score", scores))

    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.cbm"
        model.save_model(str(path))
        state = path.read_bytes()
    return state, predict(held), predict(test)


def run_finalists(
    folder,
    folds,
    finalists,
    tasks,
    test,
    settings,
    graph_factory,
    gnn_run,
    feature_factory,
):
    seeds, iterations, threads = settings
    fold_tasks = [(tasks[train], tasks[held], test) for train, held in folds]
    # Build batches from each held-out partition once. Other partitions supply training batches.
    partitions = tuple(held for _, held, _ in fold_tasks) + (
        (test,) if test is not None else ()
    )
    names = [_name(*config) for config in finalists] + ["catboost"]
    oof = {name: np.full(tasks.height, np.nan) for name in names}
    test_predictions = [{name: None for name in names} for _ in folds]

    for (hops, direction), entries in _by_neighborhood(finalists):

        def train_gnn(variant, opts, seed, fold):
            nonlocal graph
            if graph is None:
                graph = graph_factory(hops, direction, partitions)
            train_groups = [i for i in range(len(folds)) if i != fold]
            return gnn_run(
                graph,
                variant,
                opts,
                seed,
                fold_tasks[fold],
                False,
                (train_groups, fold, len(folds)),
            )

        graph = None
        for variant, opts in entries:
            name = _name(variant, opts)
            for fold, (_, rows) in enumerate(folds):
                _, held, _ = fold_tasks[fold]
                scores = [
                    _score_config(
                        folder,
                        variant,
                        opts,
                        seed,
                        fold,
                        held,
                        test,
                        lambda: train_gnn(variant, opts, seed, fold),
                    )
                    for seed in seeds
                ]
                oof[name][rows] = np.mean([v for v, _ in scores], axis=0)
                if test is not None:
                    test_predictions[fold][name] = np.mean(
                        [t for _, t in scores], axis=0
                    )
        graph = None

    features = None

    def train_catboost(train, held):
        nonlocal features
        if features is None:
            features = feature_factory()
        return catboost_run(train, held, test, iterations, threads, features)

    for fold, (_, rows) in enumerate(folds):
        train, held, _ = fold_tasks[fold]
        config = dict(stage="catboost", fold=fold, iterations=iterations)
        val, test_scores = _predict_cached(
            folder, config, held, test, lambda: train_catboost(train, held)
        )
        oof["catboost"][rows] = val
        test_predictions[fold]["catboost"] = test_scores
    if any(not np.isfinite(values).all() for values in oof.values()):
        raise ValueError("Incomplete out-of-fold predictions.")
    return oof, test_predictions
