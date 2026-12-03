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

## Fairbanks trên 6 tòa nhà (2016 bước)

Đơn vị: total reward. Trong ngoặc của `tv3_rh05` là mức thay đổi % so với `tv3_worst` (dương là gần 0 hơn, tức tốt hơn).

| Scenario | `pid_water` | `tv3_worst` | `tv3_rh05` | `tv3_rh05` so với `tv3_worst` (%) | Policy tốt nhất |
| --- | ---: | ---: | ---: | ---: | --- |
| `building_train_1 / fairbanks_1` | -763.39 | -759.56 | **-677.16** | +10.85% | `tv3_rh05` |
| `building_train_2 / fairbanks_2` | **-274.30** | -292.88 | -356.33 | -21.66% | `pid_water` |
| `building_train_4 / fairbanks_4` | -64.12 | **-18.97** | -22.66 | -19.45% | `tv3_worst` |
| `building_train_5 / fairbanks_5` | -27.84 | **-15.90** | -18.13 | -14.03% | `tv3_worst` |
| `building_train_7 / fairbanks_7` | -114.74 | **-60.19** | -64.75 | -7.58% | `tv3_worst` |
| `building_train_8 / fairbanks_8` | **-161.71** | -255.47 | -272.50 | -6.67% | `pid_water` |
| **Tổng 6 scenario** | -1406.10 | **-1402.97** | -1411.53 | -0.61% | `tv3_worst` |

## tv3_worst so với pid_water trên 30 scenario (2016 bước)

Đơn vị: total reward. Chênh % tính theo `(tv3_worst - pid_water) / |pid_water| × 100%` (dương là `tv3_worst` gần 0 hơn, tức tốt hơn).

- **Tổng 30 scenario:** `pid_water` = **-3640.96**, `tv3_worst` = -3745.20 (chênh **-2.86%**).
- **Số scenario `tv3_worst` tốt hơn `pid_water`:** `15 / 30`.
- **Tổng thời gian chạy:** `125.88` phút (`7,553.05` giây).

### Tổng theo từng trạm thời tiết (5 trạm)

| Trạm thời tiết | `pid_water` | `tv3_worst` | Chênh % |
| --- | ---: | ---: | ---: |
| `atlanta` | **-380.55** | -401.68 | -5.55% |
| `denver` | -414.21 | **-359.93** | +13.10% |
| `fairbanks` | -1406.10 | **-1402.97** | +0.22% |
| `phoenix` | **-865.55** | -884.30 | -2.17% |
| `singapore` | **-574.55** | -696.32 | -21.19% |

### Kết quả chi tiết 30 scenario

| Scenario | `pid_water` | `tv3_worst` | Chênh % | Policy tốt hơn |
| --- | ---: | ---: | ---: | --- |
| `building_train_1 / atlanta_2` | -39.30 | **-33.40** | +15.01% | `tv3_worst` |
| `building_train_2 / atlanta_3` | -40.18 | **-24.39** | +39.30% | `tv3_worst` |
| `building_train_4 / atlanta_5` | **-56.28** | -69.62 | -23.70% | `pid_water` |
| `building_train_5 / atlanta_6` | **-96.48** | -159.55 | -65.37% | `pid_water` |
| `building_train_7 / atlanta_8` | -102.09 | **-59.39** | +41.83% | `tv3_worst` |
| `building_train_8 / atlanta_1` | **-46.22** | -55.33 | -19.71% | `pid_water` |
| `building_train_1 / denver_7` | -54.94 | **-13.10** | +76.16% | `tv3_worst` |
| `building_train_2 / denver_8` | -95.93 | **-74.59** | +22.25% | `tv3_worst` |
| `building_train_4 / denver_2` | -98.48 | **-40.71** | +58.66% | `tv3_worst` |
| `building_train_5 / denver_3` | **-86.98** | -98.81 | -13.60% | `pid_water` |
| `building_train_7 / denver_5` | **-32.79** | -43.26 | -31.93% | `pid_water` |
| `building_train_8 / denver_6` | **-45.09** | -89.46 | -98.40% | `pid_water` |
| `building_train_1 / fairbanks_1` | -763.39 | **-759.56** | +0.50% | `tv3_worst` |
| `building_train_2 / fairbanks_2` | **-274.30** | -292.88 | -6.77% | `pid_water` |
| `building_train_4 / fairbanks_4` | -64.12 | **-18.97** | +70.41% | `tv3_worst` |
| `building_train_5 / fairbanks_5` | -27.84 | **-15.90** | +42.89% | `tv3_worst` |
| `building_train_7 / fairbanks_7` | -114.74 | **-60.19** | +47.54% | `tv3_worst` |
| `building_train_8 / fairbanks_8` | **-161.71** | -255.47 | -57.98% | `pid_water` |
| `building_train_1 / phoenix_5` | -243.25 | **-228.39** | +6.11% | `tv3_worst` |
| `building_train_2 / phoenix_6` | **-186.65** | -194.44 | -4.17% | `pid_water` |
| `building_train_4 / phoenix_8` | -32.96 | **-26.57** | +19.39% | `tv3_worst` |
| `building_train_5 / phoenix_1` | -64.81 | **-62.03** | +4.29% | `tv3_worst` |
| `building_train_7 / phoenix_3` | **-52.04** | -83.72 | -60.88% | `pid_water` |
| `building_train_8 / phoenix_4` | **-285.84** | -289.15 | -1.16% | `pid_water` |
| `building_train_1 / singapore_8` | **-73.34** | -85.80 | -16.99% | `pid_water` |
| `building_train_2 / singapore_1` | -46.72 | **-46.34** | +0.81% | `tv3_worst` |
| `building_train_4 / singapore_3` | **-77.92** | -92.37 | -18.54% | `pid_water` |
| `building_train_5 / singapore_4` | **-158.99** | -225.73 | -41.98% | `pid_water` |
| `building_train_7 / singapore_6` | **-61.50** | -94.73 | -54.03% | `pid_water` |
| `building_train_8 / singapore_7` | -156.08 | **-151.35** | +3.03% | `tv3_worst` |

## Kaggle, 8640 bước, phần 0 (6 scenario Atlanta): pid_water vs tv3_worst

Đơn vị: total reward. Chênh % tính theo `(tv3_worst - pid_water) / |pid_water| × 100%` (dương nghĩa là `tv3_worst` tốt hơn, tức gần 0 hơn).

| Tòa nhà / thời tiết | `pid_water` | `tv3_worst` | Chênh % | Policy tốt hơn |
| --- | ---: | ---: | ---: | --- |
| `building_train_1 / atlanta_2` | -212.35 | **-156.44** | +26.33% | `tv3_worst` |
| `building_train_2 / atlanta_3` | -172.55 | **-111.43** | +35.42% | `tv3_worst` |
| `building_train_4 / atlanta_5` | **-255.79** | -324.13 | -26.72% | `pid_water` |
| `building_train_5 / atlanta_6` | **-262.24** | -443.61 | -69.16% | `pid_water` |
| `building_train_7 / atlanta_8` | -408.00 | **-302.59** | +25.84% | `tv3_worst` |
| `building_train_8 / atlanta_1` | **-258.39** | -354.91 | -37.35% | `pid_water` |
| **Tổng 6 scenario** | **-1569.32** | -1693.11 | -7.89% | `pid_water` |

- Số scenario `tv3_worst` thắng: `3 / 6` (`building_train_1 / atlanta_2`, `building_train_2 / atlanta_3`, `building_train_7 / atlanta_8`).
- Tổng `tv3_worst` (`-1693.11`) kém `pid_water` (`-1569.32`) khoảng `7.9%` (`-7.89%`).
- Tổng thời gian chạy: `189.96` phút (`3.17` giờ).
- Ghi chú: hướng thắng/thua của 6 tòa nhà này trùng với kết quả 2016 bước chạy trên máy cá nhân.

## Kaggle, 8640 bước, phần 1 (6 scenario Denver): pid_water vs tv3_worst

Đơn vị: total reward. Chênh % tính theo `(tv3_worst - pid_water) / |pid_water| × 100%` (dương nghĩa là `tv3_worst` tốt hơn, tức gần 0 hơn).

| Tòa nhà / thời tiết | `pid_water` | `tv3_worst` | Chênh % | Policy tốt hơn |
| --- | ---: | ---: | ---: | --- |
| `building_train_1 / denver_7` | -267.40 | **-72.17** | +73.01% | `tv3_worst` |
| `building_train_2 / denver_8` | -356.90 | **-249.84** | +30.00% | `tv3_worst` |
| `building_train_4 / denver_2` | -465.60 | **-274.25** | +41.10% | `tv3_worst` |
| `building_train_5 / denver_3` | -370.40 | **-282.32** | +23.78% | `tv3_worst` |
| `building_train_7 / denver_5` | **-310.19** | -409.09 | -31.88% | `pid_water` |
| `building_train_8 / denver_6` | **-176.65** | -246.55 | -39.57% | `pid_water` |
| **Tổng 6 scenario** | -1947.14 | **-1534.22** | +21.21% | `tv3_worst` |

- Tổng thời gian chạy phần 1 (Denver): `188.72` phút (`3.15` giờ).

### Cộng dồn phần 0 và 1 (12 scenario)

- `pid_water`: `-3516.46`
- `tv3_worst`: **-3227.33** (+8.22%)
- Số scenario `tv3_worst` thắng: `7 / 12`
- Ghi chú: Trên 30 scenario, 27 cùng hướng thắng/thua với kết quả 2016 bước và 3 đổi hướng: `building_train_5/denver_3` (2016: -13.60%, 8640: +23.78%), `building_train_8/phoenix_4` (2016: -1.16%, 8640: +8.39%), `building_train_2/singapore_1` (2016: +0.81%, 8640: -6.04%).

## Kaggle, 8640 bước, phần 2 (6 scenario Fairbanks): pid_water vs tv3_worst

Đơn vị: total reward. Chênh % tính theo `(tv3_worst - pid_water) / |pid_water| × 100%` (dương nghĩa là `tv3_worst` tốt hơn, tức gần 0 hơn).

| Tòa nhà / thời tiết | `pid_water` | `tv3_worst` | Chênh % | Policy tốt hơn |
| --- | ---: | ---: | ---: | --- |
| `building_train_1 / fairbanks_1` | -2607.41 | **-2555.37** | +2.00% | `tv3_worst` |
| `building_train_2 / fairbanks_2` | **-780.80** | -862.67 | -10.49% | `pid_water` |
| `building_train_4 / fairbanks_4` | -284.49 | **-79.35** | +72.11% | `tv3_worst` |
| `building_train_5 / fairbanks_5` | -145.84 | **-62.88** | +56.88% | `tv3_worst` |
| `building_train_7 / fairbanks_7` | -461.09 | **-386.00** | +16.29% | `tv3_worst` |
| `building_train_8 / fairbanks_8` | **-962.65** | -1354.36 | -40.69% | `pid_water` |
| **Tổng 6 scenario** | **-5242.28** | -5300.63 | -1.11% | `pid_water` |

- Tổng thời gian chạy phần 2 (Fairbanks): `196.96` phút (`3.28` giờ).

### Cộng dồn phần 0, 1, 2 (18 scenario)

- `pid_water`: `-8758.74`
- `tv3_worst`: **-8527.96** (+2.63%)
- Số scenario `tv3_worst` thắng: `11 / 18`

### Kết quả theo tòa nhà qua 3 trạm

| Tòa nhà | Atlanta | Denver | Fairbanks | Số trạm `tv3_worst` thắng |
| --- | --- | --- | --- | ---: |
| `building_train_1` | Thắng (+26.33%) | Thắng (+73.01%) | Thắng (+2.00%) | 3 / 3 |
| `building_train_2` | Thắng (+35.42%) | Thắng (+30.00%) | Thua (-10.49%) | 2 / 3 |
| `building_train_4` | Thua (-26.72%) | Thắng (+41.10%) | Thắng (+72.11%) | 2 / 3 |
| `building_train_5` | Thua (-69.16%) | Thắng (+23.78%) | Thắng (+56.88%) | 2 / 3 |
| `building_train_7` | Thắng (+25.84%) | Thua (-31.88%) | Thắng (+16.29%) | 2 / 3 |
| `building_train_8` | Thua (-37.35%) | Thua (-39.57%) | Thua (-40.69%) | 0 / 3 |

## Kaggle, 8640 bước, phần 3 (6 scenario Phoenix): pid_water vs tv3_worst

Đơn vị: total reward. Chênh % tính theo `(tv3_worst - pid_water) / |pid_water| × 100%` (dương nghĩa là `tv3_worst` tốt hơn, tức gần 0 hơn).

| Tòa nhà / thời tiết | `pid_water` | `tv3_worst` | Chênh % | Policy tốt hơn |
| --- | ---: | ---: | ---: | --- |
| `building_train_1 / phoenix_5` | -1092.93 | **-1010.16** | +7.57% | `tv3_worst` |
| `building_train_2 / phoenix_6` | **-587.39** | -661.82 | -12.67% | `pid_water` |
| `building_train_4 / phoenix_8` | -261.28 | **-88.24** | +66.23% | `tv3_worst` |
| `building_train_5 / phoenix_1` | -285.17 | **-164.61** | +42.28% | `tv3_worst` |
| `building_train_7 / phoenix_3` | **-372.88** | -513.39 | -37.68% | `pid_water` |
| `building_train_8 / phoenix_4` | -1317.90 | **-1207.34** | +8.39% | `tv3_worst` |
| **Tổng 6 scenario** | -3917.55 | **-3645.56** | +6.94% | `tv3_worst` |

- Tổng thời gian chạy phần 3 (Phoenix): `185.64` phút (`3.09` giờ).

### Cộng dồn phần 0, 1, 2, 3 (24 scenario)

- `pid_water`: `-12676.29`
- `tv3_worst`: **-12173.52** (+3.97%)
- Số scenario `tv3_worst` thắng: `15 / 24`

### Kết quả theo tòa nhà qua 4 trạm

| Tòa nhà | Atlanta | Denver | Fairbanks | Phoenix | Số trạm `tv3_worst` thắng |
| --- | --- | --- | --- | --- | ---: |
| `building_train_1` | Thắng (+26.33%) | Thắng (+73.01%) | Thắng (+2.00%) | Thắng (+7.57%) | 4 / 4 |
| `building_train_2` | Thắng (+35.42%) | Thắng (+30.00%) | Thua (-10.49%) | Thua (-12.67%) | 2 / 4 |
| `building_train_4` | Thua (-26.72%) | Thắng (+41.10%) | Thắng (+72.11%) | Thắng (+66.23%) | 3 / 4 |
| `building_train_5` | Thua (-69.16%) | Thắng (+23.78%) | Thắng (+56.88%) | Thắng (+42.28%) | 3 / 4 |
| `building_train_7` | Thắng (+25.84%) | Thua (-31.88%) | Thắng (+16.29%) | Thua (-37.68%) | 2 / 4 |
| `building_train_8` | Thua (-37.35%) | Thua (-39.57%) | Thua (-40.69%) | Thắng (+8.39%) | 1 / 4 |

- Ghi chú: ở 2016 bước `building_train_8 / phoenix_4` thua `pid_water` 1.16%, còn ở 8640 bước thắng 8.39%; các cặp khác giữ nguyên hướng.

## Kaggle, 8640 bước, phần 4 (6 scenario Singapore): pid_water vs tv3_worst

Đơn vị: total reward. Chênh % tính theo `(tv3_worst - pid_water) / |pid_water| × 100%` (dương nghĩa là `tv3_worst` tốt hơn, tức gần 0 hơn).

| Tòa nhà / thời tiết | `pid_water` | `tv3_worst` | Chênh % | Policy tốt hơn |
| --- | ---: | ---: | ---: | --- |
| `building_train_1 / singapore_8` | **-254.55** | -265.30 | -4.22% | `pid_water` |
| `building_train_2 / singapore_1` | **-230.78** | -244.72 | -6.04% | `pid_water` |
| `building_train_4 / singapore_3` | **-301.80** | -363.64 | -20.49% | `pid_water` |
| `building_train_5 / singapore_4` | **-700.87** | -791.24 | -12.89% | `pid_water` |
| `building_train_7 / singapore_6` | **-300.68** | -445.69 | -48.23% | `pid_water` |
| `building_train_8 / singapore_7` | -535.32 | **-531.09** | +0.79% | `tv3_worst` |
| **Tổng 6 scenario** | **-2324.00** | -2641.68 | -13.67% | `pid_water` |

- Tổng thời gian chạy phần 4 (Singapore): `187.19` phút (`3.12` giờ).

## Tổng hợp 30 scenario ở 8640 bước (Kaggle)

- **Tổng 30 scenario:** `pid_water` = `-15000.29`, `tv3_worst` = **-14815.20** (`+1.23%`).
- **Số scenario `tv3_worst` thắng:** `16 / 30`.
- **Tổng thời gian chạy 5 phần:** `948.47` phút (`15.81` giờ).

### Tổng theo trạm thời tiết (5 trạm)

| Trạm thời tiết | `pid_water` | `tv3_worst` | Chênh % | Số scenario thắng | Thời gian (phút) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `atlanta` (phần 0) | **-1569.32** | -1693.11 | -7.89% | 3 / 6 | 189.96 |
| `denver` (phần 1) | -1947.14 | **-1534.22** | +21.21% | 4 / 6 | 188.72 |
| `fairbanks` (phần 2) | **-5242.28** | -5300.63 | -1.11% | 4 / 6 | 196.96 |
| `phoenix` (phần 3) | -3917.55 | **-3645.56** | +6.94% | 4 / 6 | 185.64 |
| `singapore` (phần 4) | **-2324.00** | -2641.68 | -13.67% | 1 / 6 | 187.19 |
| **Tổng 5 trạm** | -15000.29 | **-14815.20** | +1.23% | 16 / 30 | 948.47 |

### Tổng theo tòa nhà (6 tòa nhà, cộng qua 5 trạm)

| Tòa nhà | `pid_water` | `tv3_worst` | Chênh % | Số trạm thắng |
| --- | ---: | ---: | ---: | ---: |
| `building_train_1` | -4434.64 | **-4059.44** | +8.46% | 4 / 5 |
| `building_train_2` | **-2128.42** | -2130.48 | -0.10% | 2 / 5 |
| `building_train_4` | -1568.96 | **-1129.61** | +28.00% | 3 / 5 |
| `building_train_5` | -1764.52 | **-1744.66** | +1.13% | 3 / 5 |
| `building_train_7` | **-1852.84** | -2056.76 | -11.01% | 2 / 5 |
| `building_train_8` | **-3250.91** | -3694.25 | -13.64% | 2 / 5 |
| **Tổng 6 tòa nhà** | -15000.29 | **-14815.20** | +1.23% | 16 / 30 |

## Kaggle, 8640 bước, tv3_q50, phần 0 (6 scenario Atlanta)

Đơn vị: total reward. `pid_water` và `tv3_worst` lấy từ `results_logs/kaggle_8640_phan0_atlanta.csv`; `tv3_q50` lấy từ `results_logs/kaggle_8640_q50_phan0_atlanta.csv`. Chênh % tính theo `(tv3_q50 - pid_water) / |pid_water| × 100%` (dương nghĩa là `tv3_q50` tốt hơn, tức gần 0 hơn).

| Tòa nhà / thời tiết | `pid_water` | `tv3_worst` | `tv3_q50` | `tv3_q50` so với `pid_water` (%) | Policy tốt nhất |
| --- | ---: | ---: | ---: | ---: | --- |
| `building_train_1 / atlanta_2` | -212.35 | **-156.44** | -190.81 | +10.14% | `tv3_worst` |
| `building_train_2 / atlanta_3` | -172.55 | **-111.43** | -170.00 | +1.48% | `tv3_worst` |
| `building_train_4 / atlanta_5` | **-255.79** | -324.13 | -258.88 | -1.21% | `pid_water` |
| `building_train_5 / atlanta_6` | -262.24 | -443.61 | **-221.31** | +15.61% | `tv3_q50` |
| `building_train_7 / atlanta_8` | -408.00 | -302.59 | **-260.44** | +36.17% | `tv3_q50` |
| `building_train_8 / atlanta_1` | -258.39 | -354.91 | **-229.64** | +11.13% | `tv3_q50` |
| **Tổng 6 scenario** | -1569.32 | -1693.11 | **-1331.08** | +15.18% | `tv3_q50` |

- Số scenario `tv3_q50` thắng `pid_water`: `5 / 6`.
- Tổng thời gian chạy `tv3_q50` phần 0 (Atlanta): `86.19` phút (`1.44` giờ).

## Kaggle, 8640 bước, tv3_q50, phần 2 (6 scenario Fairbanks)

Đơn vị: total reward. `pid_water` và `tv3_worst` lấy từ `results_logs/kaggle_8640_phan2_fairbanks.csv`; `tv3_q50` lấy từ `results_logs/kaggle_8640_q50_phan2_fairbanks.csv`. Chênh % tính theo `(tv3_q50 - pid_water) / |pid_water| × 100%` (dương nghĩa là `tv3_q50` tốt hơn, tức gần 0 hơn).

| Tòa nhà / thời tiết | `pid_water` | `tv3_worst` | `tv3_q50` | `tv3_q50` so với `pid_water` (%) | Policy tốt nhất |
| --- | ---: | ---: | ---: | ---: | --- |
| `building_train_1 / fairbanks_1` | -2607.41 | **-2555.37** | -2659.19 | -1.99% | `tv3_worst` |
| `building_train_2 / fairbanks_2` | -780.80 | -862.67 | **-649.10** | +16.87% | `tv3_q50` |
| `building_train_4 / fairbanks_4` | -284.49 | **-79.35** | -160.00 | +43.76% | `tv3_worst` |
| `building_train_5 / fairbanks_5` | -145.84 | **-62.88** | -145.08 | +0.52% | `tv3_worst` |
| `building_train_7 / fairbanks_7` | -461.09 | -386.00 | **-294.19** | +36.20% | `tv3_q50` |
| `building_train_8 / fairbanks_8` | -962.65 | -1354.36 | **-956.29** | +0.66% | `tv3_q50` |
| **Tổng 6 scenario** | -5242.28 | -5300.63 | **-4863.85** | +7.22% | `tv3_q50` |

- Số scenario `tv3_q50` thắng `pid_water`: `5 / 6`.
- Tổng thời gian chạy `tv3_q50` phần 2 (Fairbanks): `92.11` phút (`1.54` giờ).

### Cộng dồn tv3_q50 phần 0 và 2 (12 scenario, Atlanta và Fairbanks)

- `pid_water`: `-6811.60`
- `tv3_worst`: `-6993.74`
- `tv3_q50`: **-6194.93** (`+9.05%` so với `pid_water`)
- Số scenario `tv3_q50` thắng `pid_water`: `10 / 12`
