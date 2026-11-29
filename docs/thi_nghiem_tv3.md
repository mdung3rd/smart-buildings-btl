# Thí nghiệm hướng TV3: bật/tắt hai công tắc của pid_water

## Thiết lập

- **Mốc so sánh:** `pid_water` (`PIDWaterResetPolicy`, baseline của ban tổ chức).
- **Hai công tắc (hằng số cấp lớp):**
  - `USE_SENSOR_BAND`: đọc dải nhiệt độ thoải mái từ cảm biến của từng vùng thay vì dựng theo giờ.
  - `USE_WORST_ZONE`: AHU điều khiển theo vùng lệch xa nhất thay vì nhiệt độ trung bình.
- **Phương án:** `tv3_band` (chỉ bật `USE_SENSOR_BAND`), `tv3_worst` (chỉ bật `USE_WORST_ZONE`), `tv3` (bật cả hai). Code ở `starter-kit/smart_buildings/baselines/tv3_policy.py`.
- **Điều kiện chạy:** máy cá nhân, 2016 bước (7 ngày), 3 scenario: `building_train_1/fairbanks_1`, `building_train_4/phoenix_8`, `building_train_8/singapore_7`.
- **Lưu ý:** reward luôn âm, càng gần 0 càng tốt. Kết quả 2016 bước không so sánh được với `baseline_returns.json`.

## Kết quả

Đơn vị: total reward.

| Phương án | fairbanks_1 | phoenix_8 | singapore_7 | Tổng 3 scenario |
| --- | ---: | ---: | ---: | ---: |
| `pid_water` | -763.39 | -32.96 | -156.08 | -952.43 |
| `tv3_band` | -765.94 | -32.86 | -157.21 | -956.01 |
| `tv3_worst` | -759.56 | -26.57 | -151.35 | -937.48 |
| `tv3` (cả hai) | -761.21 | -26.16 | -166.23 | -953.60 |

## Nhận xét

- `USE_SENSOR_BAND` gần như không tác dụng (dao động quanh mốc: -0.3%, +0.3%, -0.7%).
- `USE_WORST_ZONE` tốt hơn `pid_water` ở cả 3 scenario (+0.5%, +19.4%, +3.0%).
- Bật cả hai làm `singapore_7` kém đi (-166.23 so với -151.35 khi chỉ bật `USE_WORST_ZONE`); chưa rõ cơ chế.
- Ứng viên hiện tại: `tv3_worst`.

## Hạn chế và việc tiếp theo

- Chỉ 3 scenario, 7 ngày; chưa biết các chênh lệch dưới 1% có phải nhiễu hay không.
- Cần xác nhận ứng viên tốt nhất ở 8640 bước trên nhiều scenario hơn trước khi dùng cho bài nộp.


## 5 khí hậu trên building_train_1 (2016 bước)

Đơn vị: total reward. Trong ngoặc của `tv3_rh1` và `tv3_rh05` là mức thay đổi % so với `tv3_worst` (dương là gần 0 hơn, tức tốt hơn).

| Scenario | `pid_water` | `tv3_worst` | `tv3_l1` | `tv3_rh1` | `tv3_rh05` | Policy tốt nhất |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `building_train_1 / atlanta_2` | -39.30 | -33.40 | -92.21 | **-30.70** (+8.08%) | -33.29 (+0.33%) | `tv3_rh1` |
| `building_train_1 / denver_7` | -54.94 | **-13.10** | -214.05 | -43.03 (-228.47%) | -30.01 (-129.08%) | `tv3_worst` |
| `building_train_1 / fairbanks_1` | -763.39 | -759.56 | **-648.77** | -686.25 (+9.65%) | -677.16 (+10.85%) | `tv3_l1` |
| `building_train_1 / phoenix_5` | -243.25 | **-228.39** | -351.54 | -243.25 (-6.51%) | -252.09 (-10.38%) | `tv3_worst` |
| `building_train_1 / singapore_8` | **-73.34** | -85.80 | -172.15 | -96.63 (-12.62%) | -93.34 (-8.79%) | `pid_water` |
| **Tổng 5 scenario** | -1174.22 | -1120.25 | -1478.72 | -1099.86 (+1.82%) | **-1085.89** (+3.07%) | `tv3_rh05` |
