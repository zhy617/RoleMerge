"""RoleMerge core package."""

from .grouping import build_merge_plan, greedy_answer_aware_groups, ib_distance
from .materialization import materialize_layer

__all__ = [
    "build_merge_plan",
    "greedy_answer_aware_groups",
    "ib_distance",
    "materialize_layer",
]

