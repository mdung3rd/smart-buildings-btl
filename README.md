# NeurIPS 2026 Smart Buildings — Bài tập lớn Học máy

- **Cuộc thi Kaggle:** [NeurIPS 2026 Smart Buildings](https://www.kaggle.com/competitions/neurips-2026-smart-buildings/)
- **Môn học:** INT3405E2 — Học máy
- **Đội Kaggle:** `INT3405E2_GoodTeam`

## Thành viên, phân công và nhánh phát triển

Mỗi thành viên phát triển và lưu toàn bộ mã nguồn, thực nghiệm, nhật ký chạy (`results_logs/`) trên một nhánh riêng để giữ nguyên lịch sử commit độc lập:

| Thành viên | Họ và tên (MSSV) | Nhánh GitHub | Mã nguồn chính |
|---|---|---|---|
| TV1 | Đào Trọng Vinh (`24021677`) | [`tv1-rules`](https://github.com/mdung3rd/smart-buildings-btl/tree/tv1-rules) | `src/tv1_rules.py`, `src/tv1_kaggle_experiments.py`, `src/eval_parallel.py`, `notebooks/tv1_eval_30_scenarios.ipynb` — Luật vật lý thuần (Per-zone PI bất đối xứng, thermal-capacity matching, Trim-and-Respond SAT). |
| TV2 | Đỗ Huy Hiếu (`24021470`) | [`tv2-learned`](https://github.com/mdung3rd/smart-buildings-btl/tree/tv2-learned) | `src/tv2_learned.py`, `src/tv2_collect_data.py`, `src/tv2_train.py`, `src/tv2_train_rl.py` — BC-MLP (`0.06707`), Residual PPO và 2D Safe Supervisory PPO trên nền Zone-PI. |
| TV3 | Bùi Mạnh Dũng (`24021422`) | [`tv3`](https://github.com/mdung3rd/smart-buildings-btl/tree/tv3) | `starter-kit/smart_buildings/baselines/tv3_policy.py`, `notebooks/tv3_*.ipynb` — Per-zone PI + Residual Neural 8 trọng số dùng chung theo AHU, tối ưu CMA-ES bằng NumPy thuần và các cải tiến nhiệt động lực học/hiện diện. |

## Tóm tắt kết quả Public Leaderboard

Điểm dưới đây là các mốc đã xác nhận trên Kaggle (thấp hơn là tốt hơn; tổng thời gian chạy đã ghi log của nhóm là **180.57 giờ** qua 42 lượt chạy):

| Phương án | Public LB | Giảm lỗi vs `pid_water` | Giờ Kaggle đã log | Ghi chú |
|---|---:|---:|---:|---|
| Baseline `pid_water` | `0.07414` | — | — | Mốc starter kit |
| TV2 (`TV2 MLP v2`, v4) | `0.06707` | `-9.54%` | *(trong 75.18h)* | Behavior Cloning 3 tầng MLP |
| TV1 (`TV1RulesPolicy`, v5) | `0.01299` | `-82.48%` | `50.49h` (CPU) | Thuần luật vật lý |
| TV2 (`TV2LearnedPolicy`, RL v6) | `0.01202` | `-83.79%` | `75.18h` (CPU/GPU) | 2D Safe Supervisory PPO trên `zone_pi_v6` |
| TV3 (`TV3NeuralV5-CMA-ES`, v2) | `0.01153` | `-84.45%` | *(trong 54.90h)* | 6 cải tiến nhiệt động lực học + CMA-ES vòng 3 |
| TV3 (`TV3NeuralV6`, v1) | **`0.01137`** | **`-84.66%`** | `54.90h` (CPU) | Nền `V5-CMA-ES` + cắt ngày nghỉ lễ tự hiệu chỉnh & chốt trễ dưới `0°C` |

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

Chuyển sang nhánh tương ứng (`git checkout tv1-rules`, `git checkout tv2-learned`, hoặc `git checkout tv3`), sau đó từ thư mục `starter-kit` (đã kích hoạt `.venv`):

- Chạy thử môi trường mô phỏng:
  ```bash
  python -m smart_buildings.run_environment --building building_train_1 --weather fairbanks_1
  ```
- Đánh giá một policy đã đăng ký trong `evaluate.py` (ví dụ `pid_water`, `tv1_rules`, `tv2_learned`, `tv3_neural_v6`):
  ```bash
  python -m smart_buildings.evaluate --policies pid_water --buildings building_train_1 --weathers fairbanks_1
  ```

> **Lưu ý:** Chạy với `--steps` nhỏ chỉ dùng làm smoke test kiểm tra code chạy thông, không dùng để so sánh trực tiếp với `starter-kit/baseline_returns.json`. Việc so sánh với mốc của ban tổ chức cần chạy đủ **8640 bước** (30 ngày).

## Cấu trúc chung trên các nhánh

- `starter-kit/`: Mã nguồn starter kit của cuộc thi và các policy nền (nhánh `tv3` đặt tại `starter-kit/smart_buildings/baselines/tv3_policy.py`).
- `src/`: Mã nguồn các nhánh `tv1-rules` và `tv2-learned`.
- `notebooks/`: Các notebook chạy thực nghiệm, tối ưu trên Kaggle và notebook submit độc lập.
- `results_logs/`: Nhật ký theo dõi kết quả submit (`submissions_log.csv`) và thời gian chạy (`runtime_log.csv`).
- `docs/`: Ghi chú kỹ thuật, biểu đồ học và tổng hợp thực nghiệm.

## Nguồn & Bản quyền

- Starter kit và policy nền `PIDWaterResetPolicy` phát hành theo giấy phép **Apache-2.0**, xây dựng trên **Smart Buildings Simulator** của Google (xem [`starter-kit/LICENSE`](starter-kit/LICENSE) và [`starter-kit/NOTICE`](starter-kit/NOTICE)).
- Trong quá trình nghiên cứu, nhóm có tham khảo ý tưởng điều khiển Per-zone PI (`zt`) từ notebook công khai [`malyshevdanil/smart-buildings-probe-zt-best`](https://www.kaggle.com/code/malyshevdanil/smart-buildings-probe-zt-best) (Apache-2.0); toàn bộ phần cài đặt, tối ưu và thực nghiệm riêng của từng thành viên được lưu kèm lịch sử commit đầy đủ trên từng nhánh phía trên.
