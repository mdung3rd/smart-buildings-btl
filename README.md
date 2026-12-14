# NeurIPS 2026 Smart Buildings — Bài tập lớn Học máy

- **Cuộc thi Kaggle:** [NeurIPS 2026 Smart Buildings](https://www.kaggle.com/competitions/neurips-2026-smart-buildings/)
- **Môn học:** INT3405E2 — Học máy
- **Đội Kaggle:** `INT3405E2_GoodTeam`

## Thành viên và phân công

| Thành viên | Họ và tên | Nhánh | Hướng thực hiện chính |
|---|---|---|---|
| TV1 | Đào Trọng Vinh | `tv1-rules` | Luật điều khiển vật lý (`src/tv1_rules.py`): Per-zone PI bất đối xứng, thermal-capacity matching, Trim-and-Respond SAT; chạy ablation và tìm tham số trên 30 kịch bản. |
| TV2 | Đỗ Huy Hiếu | `tv2-learned` | Học có giám sát MLP (`0.06707`), sau đó chuyển sang Residual PPO và 2D Safe Supervisory PPO trên nền Zone-PI (`src/tv2_learned.py`, `src/tv2_train_rl.py`). |
| TV3 | Bùi Mạnh Dũng | `tv3` | Per-zone PI kết hợp Residual Neural 8 trọng số dùng chung theo AHU, tối ưu CMA-ES bằng NumPy thuần và các cải tiến nhiệt động lực học/hiện diện (`starter-kit/smart_buildings/baselines/tv3_policy.py`). |

## Tóm tắt kết quả Public Leaderboard

Điểm dưới đây là các mốc đã xác nhận trên Kaggle (thấp hơn là tốt hơn):

| Phương án | Public LB | Giờ Kaggle đã log | Ghi chú |
|---|---:|---:|---|
| Baseline `pid_water` | 0.07414 | — | Mốc starter kit |
| TV1 (`TV1RulesPolicy` v5) | 0.01299 | 50.49h (CPU) | Thuần luật vật lý |
| TV2 (`TV2LearnedPolicy` RL v6) | 0.01202 | 75.18h (CPU/GPU) | 2D Safe Supervisory PPO trên `zone_pi_v6` |
| TV3 (`TV3NeuralV6` v1) | 0.01137 | 54.90h (CPU) | Nền `TV3NeuralV5-CMA-ES` (`0.01153`) + cắt ngày nghỉ lễ tự hiệu chỉnh & chốt trễ dưới `0°C` |

## Yêu cầu môi trường & Cài đặt

- **Python:** 3.12 (quản lý bằng `uv`)
- **Cài đặt:**
  ```powershell
  cd starter-kit
  uv sync --python 3.12
  ```
- **Kích hoạt môi trường ảo:**
  - Windows (PowerShell):
    ```powershell
    .venv\Scripts\Activate.ps1
    ```
  - Linux / macOS:
    ```bash
    source .venv/bin/activate
    ```

## Cách chạy thử

Từ thư mục `starter-kit` (sau khi kích hoạt `.venv`):

- Chạy thử môi trường mô phỏng:
  ```bash
  python -m smart_buildings.run_environment --building building_train_1 --weather fairbanks_1
  ```
- Đánh giá một policy (ví dụ `pid`, `tv3_neural_v5_cmaes`, `tv3_neural_v6`):
  ```bash
  python -m smart_buildings.evaluate --policies tv3_neural_v5_cmaes --buildings building_train_1 --weathers fairbanks_1
  ```

> **Lưu ý:** Chạy với `--steps` nhỏ chỉ dùng làm smoke test kiểm tra code chạy thông, không dùng để so sánh trực tiếp với `starter-kit/baseline_returns.json`. Việc so sánh với mốc của ban tổ chức cần chạy đủ **8640 bước** (30 ngày).

## Cấu trúc thư mục

- `starter-kit/`: Mã nguồn starter kit của cuộc thi và các policy đặt trong `smart_buildings/baselines/` (nhánh TV3 nằm tại `tv3_policy.py`).
- `src/`: Mã nguồn các nhánh TV1 (`tv1_rules.py`, `tv1_kaggle_experiments.py`) và TV2 (`tv2_learned.py`, `tv2_train.py`, `tv2_train_rl.py`).
- `notebooks/`: Các notebook chạy thực nghiệm, tối ưu trên Kaggle và notebook submit độc lập.
- `results_logs/`: Nhật ký theo dõi kết quả submit (`submissions_log.csv`) và thời gian chạy (`runtime_log.csv`).
- `docs/`: Ghi chú kỹ thuật và tổng hợp thực nghiệm.

## Link dữ liệu (Google Drive)

_[Điền sau]_

## Nguồn & Bản quyền

- Starter kit và policy nền `PIDWaterResetPolicy` phát hành theo giấy phép **Apache-2.0**, xây dựng trên **Smart Buildings Simulator** của Google (xem [`starter-kit/LICENSE`](starter-kit/LICENSE) và [`starter-kit/NOTICE`](starter-kit/NOTICE)).
- Trong quá trình nghiên cứu, nhóm có tham khảo ý tưởng điều khiển Per-zone PI (`zt`) từ notebook công khai [`malyshevdanil/smart-buildings-probe-zt-best`](https://www.kaggle.com/code/malyshevdanil/smart-buildings-probe-zt-best) (Apache-2.0); phần cài đặt, tối ưu và thực nghiệm riêng của từng thành viên được tổ chức theo từng nhánh trong bảng phân công phía trên.
