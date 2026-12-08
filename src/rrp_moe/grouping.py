"""Deterministic RoleMerge grouping from phase-separated route profiles."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np


def canonical_groups(groups: Iterable[Iterable[int]]) -> list[list[int]]:
    rows = [sorted(int(x) for x in group) for group in groups]
    rows.sort(key=lambda group: (group[0] if group else -1, len(group), tuple(group)))
    return rows


def canonical_sha256(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _bucket_vector(bucket: dict[str, Any], n_experts: int) -> np.ndarray:
    if bucket.get("valid") is False:
        raise ValueError("bucket is marked invalid")
    values = bucket.get("expert_counts")
    if values is None:
        raise ValueError("bucket must contain expert_counts")
    out = np.asarray(values, dtype=np.float64)
    if out.shape != (n_experts,):
        raise ValueError(f"expected {n_experts} experts, got shape {out.shape}")
    if not np.isfinite(out).all():
        raise ValueError("bucket contains non-finite values")
    if np.any(out < 0.0):
        raise ValueError("bucket contains negative values")
    return out


def load_route_profiles(
    profile_root: Path, tasks: Sequence[str]
) -> dict[str, dict[str, Any]]:
    profiles: dict[str, dict[str, Any]] = {}
    for task in tasks:
        candidates = [
            profile_root / f"mm_{task}" / "route_profile.json",
            profile_root / task / "route_profile.json",
        ]
        path = next((item for item in candidates if item.is_file()), None)
        if path is None:
            raise FileNotFoundError(f"missing route profile for task {task}")
        profiles[task] = json.loads(path.read_text(encoding="utf-8"))
    return profiles


def route_role_matrix(
    profiles: dict[str, dict[str, Any]],
    layer_id: str,
    tasks: Sequence[str],
    buckets: Sequence[str],
) -> tuple[np.ndarray, list[str], int]:
    required_phases = {"image_tokens", "question_tokens", "answer_decode_tokens"}
    if len(buckets) != 3 or set(buckets) != required_phases:
        raise ValueError(
            "the paper-defined Routing Role Profile requires exactly "
            "image_tokens, question_tokens, and answer_decode_tokens"
        )
    task_layers: list[tuple[str, dict[str, Any], int]] = []
    n_experts: int | None = None
    for task in tasks:
        layer = (profiles[task].get("layers") or {}).get(str(layer_id))
        if layer is None:
            raise KeyError(f"profile task {task} is missing layer {layer_id}")
        n_current = int(layer.get("n_experts", 0))
        if n_current <= 0:
            inferred = None
            for bucket in (layer.get("buckets") or {}).values():
                values = bucket.get("expert_counts")
                if values is not None:
                    inferred = len(values)
                    break
            n_current = int(inferred or 0)
        if n_current <= 0:
            raise ValueError(f"cannot infer expert count for {task}/layer {layer_id}")
        if n_experts is None:
            n_experts = n_current
        elif n_experts != n_current:
            raise ValueError(f"expert count mismatch at layer {layer_id}")
        task_layers.append((task, layer, n_current))

    assert n_experts is not None
    vectors: list[np.ndarray] = []
    labels: list[str] = []
    for phase_name in buckets:
        phase_vector = np.zeros(n_experts, dtype=np.float64)
        for task, layer, n_current in task_layers:
            layer_buckets = layer.get("buckets") or {}
            if phase_name not in layer_buckets:
                raise KeyError(f"missing bucket {phase_name} in {task}/layer {layer_id}")
            phase_vector += _bucket_vector(layer_buckets[phase_name], n_current)
        if float(phase_vector.sum()) <= 0.0:
            raise ValueError(f"empty phase {phase_name} at layer {layer_id}")
        vectors.append(phase_vector)
        labels.append(str(phase_name))
    return np.stack(vectors, axis=1), labels, n_experts


def ib_distance(matrix: np.ndarray) -> np.ndarray:
    """Agglomerative information-bottleneck singleton distance.

    Columns are the image, question, and answer phases aggregated across the
    calibration tasks. Each phase is normalized separately and receives equal
    prior mass, so long visual sequences do not dominate shorter question or
    answer phases.
    """

    mat = np.asarray(matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] < 2 or mat.shape[1] < 2:
        raise ValueError(f"invalid role matrix shape {mat.shape}")
    if not np.isfinite(mat).all() or np.any(mat < 0.0):
        raise ValueError("role matrix must contain finite nonnegative values")
    col_sum = mat.sum(axis=0, keepdims=True)
    col_sum[col_sum <= 0.0] = 1.0
    joint = (mat / col_sum) / float(mat.shape[1])
    mass = joint.sum(axis=1)
    cond = np.divide(joint, mass[:, None], out=np.zeros_like(joint), where=mass[:, None] > 0)
    dist = np.zeros((mat.shape[0], mat.shape[0]), dtype=np.float64)
    for i in range(mat.shape[0]):
        for j in range(i + 1, mat.shape[0]):
            denom = float(mass[i] + mass[j])
            if denom <= 0.0:
                value = 0.0
            else:
                mix = (mass[i] * cond[i] + mass[j] * cond[j]) / denom
                left = np.sum(cond[i] * np.log(np.maximum(cond[i], 1e-12) / np.maximum(mix, 1e-12)))
                right = np.sum(cond[j] * np.log(np.maximum(cond[j], 1e-12) / np.maximum(mix, 1e-12)))
                value = float(mass[i] * left + mass[j] * right)
            dist[i, j] = dist[j, i] = value
    maximum = float(dist.max())
    if maximum > 0.0:
        dist /= maximum
    return dist


def _answer_columns(labels: Sequence[str]) -> list[int]:
    return [idx for idx, label in enumerate(labels) if "answer_decode_tokens" in str(label)]


def answer_collision(group: Sequence[int], matrix: np.ndarray, labels: Sequence[str]) -> float:
    cols = _answer_columns(labels)
    if len(group) <= 1 or not cols:
        return 0.0
    answer_mass = np.maximum(np.asarray(matrix, dtype=np.float64)[:, cols].sum(axis=1), 0.0)
    total = float(answer_mass.sum())
    if total <= 0.0:
        return 0.0
    p_answer = answer_mass / total
    selected = p_answer[np.asarray(list(group), dtype=np.int64)]
    score = float(selected.sum() / (float(selected.max()) + 1e-12) - 1.0)
    return max(score, 0.0)


def answer_concentration(matrix: np.ndarray, labels: Sequence[str]) -> float:
    """Entropy-normalized answer concentration kappa for one MoE layer."""

    cols = _answer_columns(labels)
    mat = np.maximum(np.asarray(matrix, dtype=np.float64), 0.0)
    n_experts = int(mat.shape[0])
    if not cols or n_experts <= 1:
        return 0.0
    answer_mass = mat[:, cols].sum(axis=1)
    total = float(answer_mass.sum())
    if total <= 0.0:
        return 0.0
    p_answer = answer_mass / total
    positive = p_answer[p_answer > 0.0]
    entropy = -float(np.sum(positive * np.log(positive)))
    value = 1.0 - entropy / math.log(n_experts)
    return float(np.clip(value, 0.0, 1.0))


def _collision_scale(matrix: np.ndarray, labels: Sequence[str]) -> float:
    values = [
        answer_collision((i, j), matrix, labels)
        for i in range(matrix.shape[0])
        for j in range(i + 1, matrix.shape[0])
    ]
    positive = [value for value in values if value > 0.0 and math.isfinite(value)]
    return float(np.median(positive)) if positive else 1.0


def _single_link(left: Sequence[int], right: Sequence[int], dist: np.ndarray) -> float:
    return float(np.min(dist[np.ix_(list(left), list(right))]))


def greedy_answer_aware_groups(
    matrix: np.ndarray,
    labels: Sequence[str],
    target_groups: int,
    collision_weight: float = 0.03,
) -> tuple[list[list[int]], dict[str, Any]]:
    """Greedily merge experts with role distance plus answer-collision penalty."""

    if not math.isfinite(collision_weight) or collision_weight < 0.0:
        raise ValueError("collision_weight must be finite and nonnegative")
    if len(labels) != np.asarray(matrix).shape[1]:
        raise ValueError("labels must match the role-matrix columns")
    role_dist = ib_distance(matrix)
    n_experts = int(role_dist.shape[0])
    if not (1 <= target_groups <= n_experts):
        raise ValueError(f"target_groups must be in [1,{n_experts}], got {target_groups}")
    clusters: list[tuple[int, ...]] = [(idx,) for idx in range(n_experts)]
    risks = {cluster: 0.0 for cluster in clusters}
    scale = _collision_scale(matrix, labels)
    history: list[dict[str, Any]] = []
    while len(clusters) > target_groups:
        best_key: tuple[float, float, float, int, tuple[int, ...]] | None = None
        best_pair: tuple[int, int] | None = None
        best_row: dict[str, Any] | None = None
        for i, left in enumerate(clusters):
            for j in range(i + 1, len(clusters)):
                right = clusters[j]
                merged = tuple(sorted(left + right))
                role = _single_link(left, right, role_dist)
                risk = answer_collision(merged, matrix, labels)
                delta = risk - risks[left] - risks[right]
                penalty = delta / scale
                objective = role + collision_weight * penalty
                tie_penalty = penalty if collision_weight > 0 else 0.0
                key = (objective, role, tie_penalty, len(merged), merged)
                if best_key is None or key < best_key:
                    best_key = key
                    best_pair = (i, j)
                    best_row = {
                        "left": list(left),
                        "right": list(right),
                        "merged": list(merged),
                        "role_distance": role,
                        "collision_delta": float(delta),
                        "objective": float(objective),
                    }
        if best_pair is None or best_row is None:
            raise RuntimeError("no merge candidate found")
        i, j = best_pair
        left, right = clusters[i], clusters[j]
        merged = tuple(best_row["merged"])
        clusters = [
            cluster
            for idx, cluster in enumerate(clusters)
            if idx not in {i, j}
        ]
        clusters.append(merged)
        risks[merged] = answer_collision(merged, matrix, labels)
        risks.pop(left, None)
        risks.pop(right, None)
        history.append(best_row)
    groups = canonical_groups(clusters)
    return groups, {
        "solver": "rrp_moe_greedy_single_link",
        "collision_weight": float(collision_weight),
        "collision_scale": float(scale),
        "merge_steps": len(history),
        "merge_history": history,
    }


def _layer_ids(profiles: dict[str, dict[str, Any]], tasks: Sequence[str]) -> list[str]:
    if not tasks:
        raise ValueError("profile_tasks must not be empty")
    layer_sets = {
        task: set(str(item) for item in (profiles[task].get("layers") or {}).keys())
        for task in tasks
    }
    expected = layer_sets[tasks[0]]
    if not expected:
        raise ValueError(f"profile task {tasks[0]} has no layers")
    for task in tasks[1:]:
        current = layer_sets[task]
        if current != expected:
            missing = sorted(expected - current)
            extra = sorted(current - expected)
            raise ValueError(
                f"profile layer mismatch for task {task}: "
                f"missing={missing}, extra={extra}"
            )

    def sort_key(item: str) -> tuple[int, int | str]:
        return (0, int(item)) if item.isdigit() else (1, item)

    return sorted(expected, key=sort_key)


def topology_sha256(layers: Sequence[dict[str, Any]]) -> str:
    return canonical_sha256(
        [
            {
                "layer_index": row["layer_index"],
                "n_experts_old": row["n_experts_old"],
                "n_experts_new": row["n_experts_new"],
                "groups": canonical_groups(row["groups"]),
            }
            for row in layers
        ]
    )


def _layer_name(
    profiles: dict[str, dict[str, Any]], tasks: Sequence[str], layer_id: str
) -> str | None:
    values: list[str | None] = []
    for task in tasks:
        layer = (profiles[task].get("layers") or {}).get(str(layer_id)) or {}
        value = layer.get("module_name")
        values.append(str(value) if value else None)
    names = {value for value in values if value is not None}
    if len(names) > 1 or (names and any(value is None for value in values)):
        raise ValueError(
            f"profile module-name mismatch at layer {layer_id}: {values}"
        )
    return next(iter(names), None)


def build_merge_plan(
    profile_root: Path,
    profile_tasks: Sequence[str],
    profile_buckets: Sequence[str],
    keep_ratio: float,
    collision_weight: float,
    model_id: str,
) -> dict[str, Any]:
    if not profile_tasks:
        raise ValueError("profile_tasks must not be empty")
    if len(set(profile_tasks)) != len(profile_tasks):
        raise ValueError("profile_tasks must not contain duplicates")
    if not math.isfinite(keep_ratio) or not (0.0 < keep_ratio <= 1.0):
        raise ValueError("keep_ratio must be finite and in (0, 1]")
    if not math.isfinite(collision_weight) or collision_weight < 0.0:
        raise ValueError("collision_weight must be finite and nonnegative")
    if not str(model_id).strip():
        raise ValueError("model_id must not be empty")

    profiles = load_route_profiles(profile_root, profile_tasks)
    prepared_layers: list[
        tuple[int, str, str | None, np.ndarray, list[str], int]
    ] = []
    for layer_index, layer_id in enumerate(_layer_ids(profiles, profile_tasks)):
        matrix, labels, n_experts = route_role_matrix(
            profiles, layer_id, profile_tasks, profile_buckets
        )
        prepared_layers.append(
            (
                layer_index,
                layer_id,
                _layer_name(profiles, profile_tasks, layer_id),
                matrix,
                labels,
                n_experts,
            )
        )

    epsilon = 1e-12
    concentrations = [
        max(answer_concentration(matrix, labels), epsilon)
        for _, _, _, matrix, labels, _ in prepared_layers
    ]
    mean_concentration = float(np.mean(concentrations)) if concentrations else 1.0

    layers: list[dict[str, Any]] = []
    for (
        (
            layer_index,
            layer_id,
            layer_name,
            matrix,
            labels,
            n_experts,
        ),
        concentration,
    ) in zip(
        prepared_layers,
        concentrations,
    ):
        target = max(1, int(round(n_experts * keep_ratio)))
        layer_collision_weight = collision_weight * concentration / mean_concentration
        groups, info = greedy_answer_aware_groups(
            matrix, labels, target, layer_collision_weight
        )
        routing_traffic = matrix.sum(axis=1)
        layer_row = {
            "layer_index": layer_index,
            "profile_layer_id": (
                int(layer_id) if str(layer_id).isdigit() else layer_id
            ),
            "n_experts_old": n_experts,
            "n_experts_new": len(groups),
            "groups": groups,
            "routing_traffic": [float(value) for value in routing_traffic],
            "profile_labels": labels,
            "cluster_info": {
                "solver": info["solver"],
                "base_collision_weight": float(collision_weight),
                "collision_weight": info["collision_weight"],
                "answer_concentration": float(concentration),
                "mean_answer_concentration": mean_concentration,
                "collision_scale": info["collision_scale"],
            },
        }
        if layer_name is not None:
            layer_row["layer_name"] = layer_name
        layers.append(layer_row)
    plan = {
        "schema": "rrp_moe_merge_plan_v1",
        "model_id": model_id,
        "keep_ratio": float(keep_ratio),
        "profile_tasks": list(profile_tasks),
        "profile_buckets": list(profile_buckets),
        "collision_weight": float(collision_weight),
        "layers": layers,
    }
    plan["topology_sha256"] = topology_sha256(layers)
    return plan

