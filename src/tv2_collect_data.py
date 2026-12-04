#!/usr/bin/env python3
"""Collect building-agnostic rollout datasets from reference teacher baselines.

Run on CPU to record (feature -> teacher_action) pairs across the training
scenarios without consuming Kaggle GPU quota. Saves compressed arrays into
``data/tv2_rollout.npz`` (gitignored) ready for PyTorch MLP training on GPU.

Example usage (from ``starter-kit/`` with ``.venv`` active):
    python ../src/tv2_collect_data.py --teacher best --steps 8640 --stride 2
    python ../src/tv2_collect_data.py --teacher pid_water --buildings building_train_1 --weathers fairbanks_1 --steps 288
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
STARTER_KIT_ROOT = REPO_ROOT / "starter-kit"
KAGGLE_COMP_ROOT = Path("/kaggle/input/competitions/neurips-2026-smart-buildings")

for p in (SCRIPT_DIR, REPO_ROOT, STARTER_KIT_ROOT, KAGGLE_COMP_ROOT):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from smart_buildings.evaluate import (  # noqa: E402
    POLICY_MAP,
    create_building_meta_data,
    get_policy_action,
    initialize_policy,
    load_hybrid_environment,
    resolve_config_dirs,
    validate_action,
)
try:  # noqa: E402
    from src.tv2_learned import BuildingFeatureExtractor
except ImportError:  # noqa: E402
    from tv2_learned import BuildingFeatureExtractor

TEACHER_CANDIDATES = ("pid_water", "pid", "fixed_setpoint", "bang_bang")


def _default_scenarios_dir() -> Path:
    local_dir = STARTER_KIT_ROOT / "smart_buildings" / "training_scenarios"
    if local_dir.exists():
        return local_dir
    kaggle_dir = KAGGLE_COMP_ROOT / "smart_buildings" / "training_scenarios"
    if kaggle_dir.exists():
        return kaggle_dir
    return local_dir


def _default_output_path() -> Path:
    if Path("/kaggle/working").exists() and not STARTER_KIT_ROOT.exists():
        return Path("/kaggle/working/tv2_rollout.npz")
    return REPO_ROOT / "data" / "tv2_rollout.npz"


def _find_baseline_returns(explicit_path: Path | None) -> Path | None:
    candidates = [
        explicit_path,
        STARTER_KIT_ROOT / "baseline_returns.json",
        SCRIPT_DIR / "baseline_returns.json",
        KAGGLE_COMP_ROOT / "baseline_returns.json",
    ]
    for cand in candidates:
        if cand is not None and cand.exists():
            return cand
    return None


def choose_teacher_name(
    scenario_key: str,
    requested_teacher: str,
    baseline_returns: dict[str, dict[str, float]],
) -> str:
    """Pick the highest-reward baseline for this scenario when teacher='best'."""
    if requested_teacher != "best":
        return requested_teacher
    returns = baseline_returns.get(scenario_key)
    if not returns:
        return "pid_water"
    available = {k: float(v) for k, v in returns.items() if k in TEACHER_CANDIDATES}
    if not available:
        return "pid_water"
    return max(available, key=available.get)  # least negative = highest reward


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Collect TV2 rollout training data from teacher baselines.",
    )
    parser.add_argument(
        "--teacher",
        default="best",
        choices=["best", *TEACHER_CANDIDATES],
        help="Teacher baseline to imitate ('best' picks best per scenario from baseline_returns.json).",
    )
    parser.add_argument(
        "--scenarios-dir",
        type=Path,
        default=_default_scenarios_dir(),
        help="Directory containing generated scenarios.",
    )
    parser.add_argument(
        "--baseline-returns",
        type=Path,
        default=None,
        help="Optional path to baseline_returns.json.",
    )
    parser.add_argument(
        "--buildings",
        nargs="+",
        default=None,
        help="Optional building filter (e.g. building_train_1).",
    )
    parser.add_argument(
        "--weathers",
        nargs="+",
        default=None,
        help="Optional weather filter (e.g. fairbanks_1).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=8640,
        help="Rollout steps per scenario (default: 8640).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Record every N-th step to control dataset size (default: 1).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_default_output_path(),
        help="Output .npz path (default: data/tv2_rollout.npz or /kaggle/working/tv2_rollout.npz).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.stride < 1:
        raise ValueError("--stride must be >= 1")

    baseline_returns_path = _find_baseline_returns(args.baseline_returns)
    baseline_returns: dict[str, dict[str, float]] = {}
    if baseline_returns_path is not None:
        with open(baseline_returns_path) as f:
            baseline_returns = json.load(f)
        print(f"Loaded baseline returns from {baseline_returns_path}", flush=True)

    config_dirs = resolve_config_dirs(
        scenarios_dir=args.scenarios_dir,
        buildings=args.buildings,
        weathers=args.weathers,
        generate_scenarios=False,
    )
    if not config_dirs:
        raise FileNotFoundError(f"No matching scenarios found under {args.scenarios_dir}")

    x_zone_chunks: list[np.ndarray] = []
    y_zone_chunks: list[np.ndarray] = []
    b_zone_chunks: list[np.ndarray] = []
    x_ahu_chunks: list[np.ndarray] = []
    y_ahu_chunks: list[np.ndarray] = []
    b_ahu_chunks: list[np.ndarray] = []
    x_plant_chunks: list[np.ndarray] = []
    y_plant_chunks: list[np.ndarray] = []
    b_plant_chunks: list[np.ndarray] = []
    building_to_id: dict[str, int] = {}

    t_start = time.time()
    total_steps_recorded = 0

    print(
        f"Collecting TV2 rollouts on {len(config_dirs)} scenario(s), "
        f"steps={args.steps}, stride={args.stride}, teacher={args.teacher}...",
        flush=True,
    )

    for idx, config_dir in enumerate(config_dirs, start=1):
        building_name = config_dir.parent.name
        if building_name not in building_to_id:
            building_to_id[building_name] = len(building_to_id)
        b_id = building_to_id[building_name]

        scenario_key = f"{building_name}/{config_dir.name}"
        teacher_key = choose_teacher_name(scenario_key, args.teacher, baseline_returns)

        env = load_hybrid_environment(config_dir / "config.gin")
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0

        meta = create_building_meta_data(env, config_dir)
        action_spec = env.action_spec()
        teacher = initialize_policy(POLICY_MAP[teacher_key], meta, action_spec)
        extractor = BuildingFeatureExtractor(meta)

        obs, _ = env.reset()
        extractor.reset()

        ep_reward = 0.0
        steps_ran = 0
        t_ep = time.time()

        for step in range(args.steps):
            raw_action = get_policy_action(teacher, obs)
            action = validate_action(raw_action, action_spec)
            feats = extractor.extract(obs)

            if step % args.stride == 0:
                y_zone, y_ahu, y_plant = extractor.extract_targets_from_action(action)
                n_z = len(feats["zone_features"])
                n_a = len(feats["ahu_features"])
                if n_z > 0:
                    x_zone_chunks.append(feats["zone_features"])
                    y_zone_chunks.append(y_zone)
                    b_zone_chunks.append(np.full(n_z, b_id, dtype=np.int32))
                if n_a > 0:
                    x_ahu_chunks.append(feats["ahu_features"])
                    y_ahu_chunks.append(y_ahu)
                    b_ahu_chunks.append(np.full(n_a, b_id, dtype=np.int32))
                x_plant_chunks.append(feats["plant_features"][None, :])
                y_plant_chunks.append(y_plant[None, :])
                b_plant_chunks.append(np.array([b_id], dtype=np.int32))
                total_steps_recorded += 1

            obs, reward, terminated, truncated, _ = env.step(action)
            ep_reward += float(reward)
            steps_ran += 1
            if terminated or truncated:
                break

        print(
            f"[{idx}/{len(config_dirs)}] {scenario_key:<30} "
            f"teacher={teacher_key:<14} steps={steps_ran} "
            f"return={ep_reward:>10.2f} ({time.time() - t_ep:.1f}s)",
            flush=True,
        )

    x_zone = np.concatenate(x_zone_chunks, axis=0).astype(np.float32)
    y_zone = np.concatenate(y_zone_chunks, axis=0).astype(np.float32)
    b_zone = np.concatenate(b_zone_chunks, axis=0).astype(np.int32)
    x_ahu = np.concatenate(x_ahu_chunks, axis=0).astype(np.float32)
    y_ahu = np.concatenate(y_ahu_chunks, axis=0).astype(np.float32)
    b_ahu = np.concatenate(b_ahu_chunks, axis=0).astype(np.int32)
    x_plant = np.concatenate(x_plant_chunks, axis=0).astype(np.float32)
    y_plant = np.concatenate(y_plant_chunks, axis=0).astype(np.float32)
    b_plant = np.concatenate(b_plant_chunks, axis=0).astype(np.int32)
    building_names = np.array(
        [name for name, _ in sorted(building_to_id.items(), key=lambda kv: kv[1])]
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        X_zone=x_zone,
        y_zone=y_zone,
        b_zone=b_zone,
        X_ahu=x_ahu,
        y_ahu=y_ahu,
        b_ahu=b_ahu,
        X_plant=x_plant,
        y_plant=y_plant,
        b_plant=b_plant,
        building_names=building_names,
    )
    size_mb = args.output.stat().st_size / (1024 * 1024)
    print(
        f"\nSaved {args.output} ({size_mb:.2f} MB) in {time.time() - t_start:.1f}s | "
        f"recorded_steps={total_steps_recorded}\n"
        f"  Zone : X={x_zone.shape}, y={y_zone.shape}\n"
        f"  AHU  : X={x_ahu.shape}, y={y_ahu.shape}\n"
        f"  Plant: X={x_plant.shape}, y={y_plant.shape}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
