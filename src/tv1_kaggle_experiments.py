"""Công cụ chạy thực nghiệm Ablation & Parameter Search cho TV1 trên Kaggle/Local.

Mục đích:
1. Tạo bảng so sánh tiến bộ các tầng (`ablation`) trên đủ 30 kịch bản × 8640 bước
   để đưa vào báo cáo BTL (`report.pdf`).
2. Dò tìm bộ tham số tối ưu hơn cho `TV1RulesPolicy` (`search`) trên các kịch bản
   khó hoặc toàn bộ 30 kịch bản, đồng thời tích lũy giờ chạy CPU hợp lệ trên Kaggle.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
STARTER_KIT = REPO_ROOT / "starter-kit"

# Các cấu hình thử nghiệm tham số cho TV1 (tổng hợp thành bảng đối chiếu)
SEARCH_CONFIGS: dict[str, dict[str, float]] = {
    "tv1_default": {},
    "tv1_margin_tight": {"ZONE_MARGIN_COMFORT_K": 0.16, "PRECOND_MARGIN_K": 0.25},
    "tv1_eco_deep": {"ECO_HEAT_RELAX_K": 6.5, "ECO_COOL_RELAX_K": 11.0},
    "tv1_cool_sat_first": {"AHU_SAT_MAX_COOL_K": 291.5, "AHU_SAT_KI": 0.65, "AHU_PRESSURE_KNEE": 0.90},
    "tv1_heat_smooth": {"ZONE_KP_HEAT": 0.065, "ZONE_KI_HEAT": 0.025, "REHEAT_SPLIT": 0.35},
    "tv1_heat_fast": {"ZONE_KP_HEAT": 0.10, "ZONE_KI_HEAT": 0.038, "REHEAT_SPLIT": 0.45},
    "tv1_pump_eco": {"WATER_MIN_FRAC": 0.04, "PUMP_MIN_FRAC": 0.10, "PUMP_SCALE": 0.65, "ZONE_MARGIN_ECO_K": 0.20},
    "tv1_balanced_v3": {
        "ZONE_MARGIN_COMFORT_K": 0.18,
        "ECO_HEAT_RELAX_K": 6.5,
        "AHU_PRESSURE_KNEE": 0.88,
        "PUMP_SCALE": 0.68,
    },
}


def _eval_scenario(
    args: tuple[str, str, dict[str, float], str, int, str]
) -> dict[str, Any]:
    tag, policy_kind, params, input_dir_str, num_steps, out_dir_str = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.chdir(STARTER_KIT)
    if str(STARTER_KIT) not in sys.path:
        sys.path.insert(0, str(STARTER_KIT))
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
    from smart_buildings.evaluate import (
        create_building_meta_data,
        load_hybrid_environment,
        run_policy,
    )
    from smart_buildings.smart_control.utils.scenario_generator import SimulationTracker
    from src.tv1_rules import TV1RulesPolicy

    t0 = time.time()
    input_dir = Path(input_dir_str)
    out_dir = Path(out_dir_str)
    summary_path = out_dir / input_dir.parent.name / input_dir.name / tag / "summary.json"
    if summary_path.exists():
        try:
            cached = json.loads(summary_path.read_text(encoding="utf-8"))
            if cached.get("total_steps") == num_steps:
                return {
                    "tag": tag,
                    "scenario": f"{input_dir.parent.name}/{input_dir.name}",
                    "score": abs(float(cached["total_reward"])) / num_steps,
                    "total_reward": float(cached["total_reward"]),
                    "dt": 0.0,
                    "cached": True,
                }
        except (OSError, json.JSONDecodeError):
            pass

    env = load_hybrid_environment(input_dir / "config.gin")
    tracker = SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = create_building_meta_data(env, input_dir)

    if policy_kind == "pid_water":
        pol = PIDWaterResetPolicy(meta, env.action_spec())
    else:
        pol = TV1RulesPolicy(meta, env.action_spec(), params=params)

    res = run_policy(env, tracker, pol, num_steps)
    rc = tracker.reward_components
    summary = {
        "policy": tag,
        "total_reward": float(res["total_reward"]),
        "total_steps": int(res["num_steps"]),
        "avg_reward": float(res["mean_reward"]),
        "total_normalized_productivity_regret": float(
            sum(r.get("normalized_productivity_regret", 0.0) for r in rc)
        ),
        "total_normalized_energy_cost": float(
            sum(r.get("normalized_energy_cost", 0.0) for r in rc)
        ),
        "total_normalized_carbon_emission": float(
            sum(r.get("normalized_carbon_emission", 0.0) for r in rc)
        ),
        "params": params,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return {
        "tag": tag,
        "scenario": f"{input_dir.parent.name}/{input_dir.name}",
        "score": abs(float(res["total_reward"])) / num_steps,
        "total_reward": float(res["total_reward"]),
        "dt": time.time() - t0,
        "cached": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Chạy Ablation / Parameter Search cho TV1.")
    parser.add_argument(
        "--mode",
        choices=["ablation", "search"],
        default="search",
        help="ablation: so sánh tầng baseline -> tv1; search: thử nhiều cấu hình tham số TV1",
    )
    parser.add_argument(
        "--configs",
        nargs="*",
        default=None,
        help="Danh sách tên cấu hình trong SEARCH_CONFIGS (mặc định: chạy tất cả)",
    )
    parser.add_argument("--buildings", nargs="*", default=None, help="Lọc building (mặc định: tất cả)")
    parser.add_argument("--weathers", nargs="*", default=None, help="Lọc weather (mặc định: tất cả)")
    parser.add_argument("--steps", type=int, default=8640, help="Số bước mô phỏng (mặc định: 8640)")
    parser.add_argument("--workers", type=int, default=4, help="Số worker song song")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=STARTER_KIT / "smart_buildings" / "results_tv1_experiments",
    )
    args = parser.parse_args()

    results_dir = args.results_dir.resolve()
    os.chdir(STARTER_KIT)
    if str(STARTER_KIT) not in sys.path:
        sys.path.insert(0, str(STARTER_KIT))
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    from smart_buildings.evaluate import resolve_config_dirs

    config_dirs = resolve_config_dirs(
        scenarios_dir=(STARTER_KIT / "smart_buildings" / "training_scenarios").resolve(),
        buildings=args.buildings,
        weathers=args.weathers,
        generate_scenarios=False,
    )

    if args.mode == "ablation":
        runs: list[tuple[str, str, dict[str, float]]] = [
            ("ablation_1_pid_water", "pid_water", {}),
            (
                "ablation_2_perzone_pi_basic",
                "tv1_rules",
                {"ECO_HEAT_RELAX_K": 0.0, "ECO_COOL_RELAX_K": 0.0, "COLD_PRECOND_OAT_K": 0.0},
            ),
            ("ablation_3_tv1_full", "tv1_rules", {}),
        ]
    else:
        names = args.configs or list(SEARCH_CONFIGS.keys())
        runs = [(name, "tv1_rules", SEARCH_CONFIGS[name]) for name in names]

    all_rows: list[dict[str, Any]] = []
    t_global = time.time()
    for tag, policy_kind, params in runs:
        t_run = time.time()
        tasks = [
            (tag, policy_kind, params, str(d), args.steps, str(results_dir))
            for d in config_dirs
        ]
        print(f"\n=== Bat dau {tag} ({len(tasks)} kich ban × {args.steps} buoc) ===", flush=True)
        run_rows: list[dict[str, Any]] = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for i, row in enumerate(ex.map(_eval_scenario, tasks), 1):
                run_rows.append(row)
                flag = "cached" if row["cached"] else f"{row['dt']:.1f}s"
                print(
                    f"  [{i:2d}/{len(tasks)}] {row['scenario']:<28} score={row['score']:.5f} ({flag})",
                    flush=True,
                )
        mean_sc = sum(r["score"] for r in run_rows) / len(run_rows)
        print(f"==> {tag}: MEAN SCORE = {mean_sc:.5f} | wall={(time.time()-t_run)/60:.1f}m", flush=True)
        all_rows.append({"tag": tag, "mean_score": mean_sc, "scenarios": len(run_rows), "params": json.dumps(params)})

    csv_path = results_dir / f"{args.mode}_summary.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["tag", "mean_score", "scenarios", "params"])
        writer.writeheader()
        for r in sorted(all_rows, key=lambda x: x["mean_score"]):
            writer.writerow(r)

    print(f"\nHoan tat tat ca sau {(time.time()-t_global)/3600:.2f}h. Bang tong hop: {csv_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
