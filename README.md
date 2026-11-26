# NeurIPS 2026 Smart Buildings — Bài tập lớn Học máy

- **Cuộc thi Kaggle:** [NeurIPS 2026 Smart Buildings](https://www.kaggle.com/competitions/neurips-2026-smart-buildings/)
- **Tên đội Kaggle:** _[Điền sau]_

## Thành viên và vai trò

| Thành viên | Họ và tên | Vai trò |
|---|---|---|
| TV1 | _[Điền sau]_ | _[Điền sau]_ |
| TV2 | _[Điền sau]_ | _[Điền sau]_ |
| TV3 | _[Điền sau]_ | _[Điền sau]_ |

## Yêu cầu môi trường & Cài đặt

- **Python:** 3.12 (quản lý bằng `uv`)
- **Cài đặt môi trường:**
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

Từ thư mục `starter-kit` (sau khi đã kích hoạt `.venv`):

- Chạy thử môi trường mô phỏng:
  ```bash
  python -m smart_buildings.run_environment --building building_train_1 --weather fairbanks_1
  ```
- Đánh giá baseline `pid`:
  ```bash
  python -m smart_buildings.evaluate --policies pid --buildings building_train_1 --weathers fairbanks_1
  ```

> **Lưu ý:** Chạy với số bước nhỏ (`--steps` nhỏ) chỉ dùng để smoke test kiểm tra code chạy thông, **không** dùng để so sánh với `starter-kit/baseline_returns.json`. Việc so sánh điểm với baseline của ban tổ chức chỉ hợp lệ khi chạy đủ **8640 bước**.

## Cấu trúc thư mục

- `starter-kit/`: Mã nguồn starter kit của cuộc thi (không sửa trực tiếp trừ khi có chủ trương của nhóm).
- `notebooks/`: Các notebook thử nghiệm và phân tích dữ liệu.
- `src/`: Mã nguồn mô hình / policy của nhóm.
- `results_logs/`: Nhật ký nhỏ do nhóm tự ghi (`submissions_log.csv`, `runtime_log.csv`).
- `docs/`: Tài liệu tham khảo và ghi chú của nhóm.

## Quy tắc làm việc nhóm

- Repository ở chế độ **Private**. Tuyệt đối **không chia sẻ code ra ngoài nhóm** (tuân thủ luật cuộc thi).
- Không đưa lên Git các file/thư mục nặng hoặc môi trường: `.venv`, `results/`, `data/`, `*.csv` (trừ `results_logs/*.csv`), `*.pkl`, `*.pt`, `*.zip`.
- Mỗi thành viên làm việc trên nhánh riêng (`tv1-...`, `tv2-...`, `tv3-...`), sau đó tạo Pull Request / kiểm tra rồi gộp vào `main`.

## Link dữ liệu (Google Drive)

_[Điền sau]_

## Nguồn & Bản quyền

Starter kit được phát hành theo giấy phép **Apache-2.0**, xây dựng trên **Smart Buildings Simulator** của Google. Chi tiết xem tại [`starter-kit/LICENSE`](starter-kit/LICENSE) và [`starter-kit/NOTICE`](starter-kit/NOTICE).
