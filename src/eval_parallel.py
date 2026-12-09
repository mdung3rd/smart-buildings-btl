"""Chạy đánh giá song song nhiều kịch bản cho evaluate.py (tương thích Windows/Linux/Kaggle)."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
STARTER_KIT = REPO_ROOT / "starter-kit"


def _run_one(args: tuple[str, str, str, int, bool]) -> tuple[str, float, float, float]:
    policy_key, input_dir_str, results_dir_str, num_steps, save_video = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.chdir(STARTER_KIT)
    if str(STARTER_KIT) not in sys.path:
        sys.path.insert(0, str(STARTER_KIT))
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    from smart_buildings.evaluate import evaluate_config_dir

    t0 = time.time()
    input_dir = Path(input_dir_str)
    results_dir = Path(results_dir_str)
    summaries = evaluate_config_dir(
        results_dir=results_dir,
        input_dir=input_dir,
        policy_keys=[policy_key],
        num_steps=num_steps,
        save_video=save_video,
    )
    summary = summaries[policy_key]
    key = f"{input_dir.parent.name}/{input_dir.name}"
    total_reward = float(summary["total_reward"])
    return key, abs(total_reward) / num_steps, total_reward, time.time() - t0


def main() -> int:
    parser = argparse.ArgumentParser(description="Chạy song song 30 kịch bản Smart Buildings.")
    parser.add_argument("--policy", default="tv1_rules", help="Tên policy trong POLICY_MAP")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=STARTER_KIT / "smart_buildings" / "results_tv1_full",
        help="Thư mục lưu kết quả (mặc định: starter-kit/smart_buildings/results_tv1_full)",
    )
    parser.add_argument(
        "--scenarios-dir",
        type=Path,
        default=STARTER_KIT / "smart_buildings" / "training_scenarios",
        help="Thư mục chứa 30 kịch bản",
    )
    parser.add_argument("--buildings", nargs="*", default=None, help="Lọc theo building (mặc định: tất cả)")
    parser.add_argument("--weathers", nargs="*", default=None, help="Lọc theo weather (mặc định: tất cả)")
    parser.add_argument("--steps", type=int, default=8640, help="Số bước mỗi kịch bản (mặc định: 8640)")
    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 2),
        help="Số worker chạy song song (Kaggle CPU nên để 4; máy cá nhân có thể tăng 8-12)",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Chạy lại toàn bộ kể cả kịch bản đã có summary.json đủ số bước",
    )
    parser.add_argument("--save-video", action="store_true", help="Lưu video mô phỏng")
    args = parser.parse_args()

    # Resolve trước khi đổi cwd sang STARTER_KIT để đường dẫn tương đối luôn đúng
    results_dir = args.results_dir.resolve()
    scenarios_dir = args.scenarios_dir.resolve()

    os.chdir(STARTER_KIT)
    if str(STARTER_KIT) not in sys.path:
        sys.path.insert(0, str(STARTER_KIT))
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    from smart_buildings.evaluate import resolve_config_dirs

    config_dirs = resolve_config_dirs(
        scenarios_dir=scenarios_dir,
        buildings=args.buildings,
        weathers=args.weathers,
        generate_scenarios=False,
    )
    if not config_dirs:
        raise RuntimeError(f"Không tìm thấy config.gin khớp bộ lọc trong {scenarios_dir}")

    pending: list[tuple[str, str, str, int, bool]] = []
    for d in config_dirs:
        summary_file = results_dir / d.parent.name / d.name / args.policy / "summary.json"
        if not args.no_resume and summary_file.exists():
            try:
                data = json.loads(summary_file.read_text(encoding="utf-8"))
                if data.get("total_steps") == args.steps:
                    continue
            except (OSError, json.JSONDecodeError):
                pass
        pending.append((args.policy, str(d), str(results_dir), args.steps, args.save_video))

    print(
        f"Policy={args.policy} | Tong kich ban={len(config_dirs)} | Can chay={len(pending)} "
        f"| steps={args.steps} | workers={args.workers}",
        flush=True,
    )
    results_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    if pending:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as executor:
            futs = [executor.submit(_run_one, task) for task in pending]
            for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                key, sc, rew, dt = fut.result()
                print(
                    f"[{idx:2d}/{len(pending)}] {key:<28} score={sc:.5f} reward={rew:9.2f} ({dt:.1f}s)",
                    flush=True,
                )

    print(f"Hoan tat sau {(time.time() - t_start) / 60:.1f} phut. Ket qua tai: {results_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
