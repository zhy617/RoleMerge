"""Model-agnostic helpers for materializing grouped MoE tensors.

The actual tensor names differ across MoE checkpoints. This module therefore
operates on arrays already resolved by a model adapter.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np


def _group_indices(group: Sequence[int], n_experts: int | None = None) -> list[int]:
    indices = [int(index) for index in group]
    if not indices:
        raise ValueError("group must not be empty")
    if len(set(indices)) != len(indices):
        raise ValueError("group contains duplicate expert indices")
    if any(index < 0 for index in indices):
        raise ValueError("expert indices must be nonnegative")
    if n_experts is not None and any(index >= n_experts for index in indices):
        raise ValueError(f"expert index is outside [0, {n_experts})")
    return indices


def normalized_group_weights(
    group: Sequence[int], traffic: Sequence[float] | None = None
) -> np.ndarray:
    indices = _group_indices(group, len(traffic) if traffic is not None else None)
    if traffic is None:
        return np.full((len(indices),), 1.0 / len(indices), dtype=np.float64)
    values = np.asarray([traffic[idx] for idx in indices], dtype=np.float64)
    if not np.isfinite(values).all() or np.any(values < 0.0):
        raise ValueError("traffic must contain finite nonnegative values")
    total = float(values.sum())
    if total <= 0.0:
        return np.full((len(indices),), 1.0 / len(indices), dtype=np.float64)
    return values / total


def weighted_average_experts(
    expert_tensors: Mapping[int, Mapping[str, np.ndarray]],
    group: Sequence[int],
    traffic: Sequence[float] | None = None,
) -> dict[str, np.ndarray]:
    """Average all tensor fields for one merged expert group."""

    indices = _group_indices(group)
    missing = [index for index in indices if index not in expert_tensors]
    if missing:
        raise KeyError(f"missing expert tensors for indices {missing}")
    weights = normalized_group_weights(group, traffic)
    key_sets = [set(expert_tensors[index]) for index in indices]
    keys = sorted(key_sets[0])
    if any(key_set != key_sets[0] for key_set in key_sets[1:]):
        raise ValueError(
            "all experts in a group must expose identical tensor fields"
        )
    merged: dict[str, np.ndarray] = {}
    for key in keys:
        arrays = [np.asarray(expert_tensors[index][key]) for index in indices]
        shape = arrays[0].shape
        if any(array.shape != shape for array in arrays):
            raise ValueError(f"shape mismatch for tensor {key}")
        if any(not np.issubdtype(array.dtype, np.number) for array in arrays):
            raise ValueError(f"tensor {key} must be numeric")
        if any(not np.isfinite(array).all() for array in arrays):
            raise ValueError(f"tensor {key} contains non-finite values")
        acc = np.zeros(shape, dtype=np.result_type(*arrays, np.float32))
        for weight, array in zip(weights, arrays):
            acc += float(weight) * array.astype(acc.dtype, copy=False)
        merged[key] = acc
    return merged


def translate_router_rows(
    router_weight: np.ndarray,
    groups: Sequence[Sequence[int]],
    traffic: Sequence[float] | None = None,
) -> np.ndarray:
    """Translate old expert-router rows to grouped rows by weighted average."""

    rows = np.asarray(router_weight)
    if rows.ndim != 2:
        raise ValueError("router_weight must be a 2-D array")
    if not np.issubdtype(rows.dtype, np.number) or not np.isfinite(rows).all():
        raise ValueError("router_weight must contain finite numeric values")
    out = []
    for group in groups:
        indices = _group_indices(group, rows.shape[0])
        weights = normalized_group_weights(group, traffic)
        out.append(np.sum(rows[np.asarray(indices)] * weights[:, None], axis=0))
    return np.stack(out, axis=0).astype(rows.dtype, copy=False)


def materialize_layer(
    expert_tensors: Mapping[int, Mapping[str, np.ndarray]],
    router_weight: np.ndarray,
    groups: Sequence[Sequence[int]],
    traffic: Sequence[float] | None = None,
) -> tuple[list[dict[str, np.ndarray]], np.ndarray]:
    """Materialize one paper-defined grouped MoE layer.

    The same within-group routing-frequency weights are used for expert tensors
    and router rows. Callers provide the source arrays and write the returned
    arrays using the checkpoint's parameter layout.
    """

    rows = np.asarray(router_weight)
    if rows.ndim != 2:
        raise ValueError("router_weight must be a 2-D array")
    canonical = [_group_indices(group, rows.shape[0]) for group in groups]
    covered = sorted(index for group in canonical for index in group)
    if covered != list(range(rows.shape[0])):
        raise ValueError("groups must partition every original expert exactly once")
    if set(expert_tensors) != set(range(rows.shape[0])):
        raise ValueError(
            "expert_tensors must contain every original expert exactly once"
        )
    merged_experts = [
        weighted_average_experts(expert_tensors, group, traffic)
        for group in canonical
    ]
    merged_router = translate_router_rows(rows, canonical, traffic)
    return merged_experts, merged_router

