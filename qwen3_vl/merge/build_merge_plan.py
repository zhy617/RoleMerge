#!/usr/bin/env python3
"""Build a deterministic RoleMerge plan from phase-separated route profiles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rrp_moe.grouping import build_merge_plan


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    plan = build_merge_plan(
        profile_root=args.profile_root,
        profile_tasks=config["profile_tasks"],
        profile_buckets=config["profile_buckets"],
        keep_ratio=float(config["keep_ratio"]),
        collision_weight=float(config["collision_weight"]),
        model_id=str(config["model_id"]),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "pass",
        "output": str(args.output),
        "layers": len(plan["layers"]),
        "topology_sha256": plan["topology_sha256"],
    }, indent=2))


if __name__ == "__main__":
    main()

