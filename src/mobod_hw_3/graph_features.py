"""Memory bounded tabular features for nodes with prediction tasks."""

import numpy as np
import polars as pl
import pyarrow.parquet as pq


def _columns(path, prefix):
    return [name for name in pq.read_schema(path).names if name.startswith(prefix)]


def _row_blocks(path, columns, rows):
    parquet = pq.ParquetFile(path)
    for start in range(0, len(columns), 16):
        names = columns[start : start + 16]
        values = np.empty((len(rows), len(names)), dtype=np.float32)
        offset = 0
        for batch in parquet.iter_batches(columns=names, batch_size=65536):
            lo, hi = np.searchsorted(rows, [offset, offset + batch.num_rows])
            if hi > lo:
                for i, col in enumerate(batch.columns):
                    values[lo:hi, i] = col.to_numpy(zero_copy_only=False)[
                        rows[lo:hi] - offset
                    ]
            offset += batch.num_rows
        yield names, values


def _summarize(features, name, values, group, size, edge=False):
    valid = np.isfinite(values)
    values = values[valid].astype(np.float64)
    group = group[valid]
    count = np.bincount(group, minlength=size)
    denominator = np.where(count, count, np.nan)
    mean = np.bincount(group, weights=values, minlength=size) / denominator
    features[f"{name}_mean"] = mean.astype(np.float32)
    if edge:
        second = np.bincount(group, weights=values**2, minlength=size) / denominator
        maximum = np.full(size, -np.inf)
        np.maximum.at(maximum, group, values)
        maximum[count == 0] = np.nan
        features[f"{name}_std"] = np.sqrt(np.maximum(second - mean**2, 0)).astype(
            np.float32
        )
        features[f"{name}_max"] = maximum.astype(np.float32)


def _incident(centers, neighbors, targets):
    positions = np.searchsorted(targets, centers)
    bounded = np.minimum(positions, len(targets) - 1)
    rows = np.flatnonzero((positions < len(targets)) & (targets[bounded] == centers))
    return rows, positions[rows], neighbors[rows]


def build_tabular_features(data_dir, task_nodes):
    """Use label-free node and directed one-hop statistics for CatBoost."""
    nodes_file = data_dir / "df_nodes.parquet"
    edges_file = data_dir / "df_edges.parquet"
    targets = np.unique(task_nodes)
    node_ids = pl.read_parquet(nodes_file, columns=["index"])["index"].to_numpy()
    order = np.argsort(node_ids)
    ids = node_ids[order]
    edges = pl.read_parquet(edges_file, columns=["index1", "index2"])
    source, destination = (edges[c].to_numpy() for c in ("index1", "index2"))
    incident = {
        "in": _incident(destination, source, targets),
        "out": _incident(source, destination, targets),
    }
    size = len(targets)
    features = {"index": targets}
    for direction, (_, groups, _) in incident.items():
        features[f"{direction}_degree"] = np.bincount(groups, minlength=size).astype(
            np.float32
        )

    node_keys = np.unique(
        np.concatenate((targets, *(rows[2] for rows in incident.values())))
    )
    positions = np.searchsorted(ids, node_keys)
    if np.any(positions == len(ids)) or not np.array_equal(ids[positions], node_keys):
        raise ValueError("Missing node rows for tabular features.")
    node_rows = order[positions]
    row_order = np.argsort(node_rows)
    target_positions = np.searchsorted(node_keys, targets)
    neighbor_positions = {
        direction: np.searchsorted(node_keys, rows[2])
        for direction, rows in incident.items()
    }
    restore_order = np.argsort(row_order)
    for names, values in _row_blocks(
        nodes_file, _columns(nodes_file, "node_feature_"), node_rows[row_order]
    ):
        for name, col in zip(names, values[restore_order].T, strict=True):
            own = col[target_positions]
            missing = ~np.isfinite(own)
            features[name] = np.where(missing, np.nan, own)
            if missing.any() and not missing.all():
                features[f"{name}_missing"] = missing.astype(np.float32)
            for direction, (_, groups, _) in incident.items():
                _summarize(
                    features,
                    f"{direction}_neighbor_{name}",
                    col[neighbor_positions[direction]],
                    groups,
                    size,
                )

    edge_rows = np.union1d(incident["in"][0], incident["out"][0])
    edge_positions = {
        d: np.searchsorted(edge_rows, rows[0]) for d, rows in incident.items()
    }
    for names, values in _row_blocks(
        edges_file, _columns(edges_file, "edge_feature_"), edge_rows
    ):
        for name, col in zip(names, values.T, strict=True):
            for direction, (_, groups, _) in incident.items():
                _summarize(
                    features,
                    f"{direction}_{name}",
                    col[edge_positions[direction]],
                    groups,
                    size,
                    edge=True,
                )
    return pl.DataFrame(features)
