# Tòa nhà sinh thêm (dải seed 700–709)

- **Thư mục đầu ra của bộ sinh:**
  - `python -m smart_buildings.run_floor_generator --start-seed 700 --count 10` ghi 16 file (`.yaml` và `.pdf`) vào `starter-kit/smart_buildings/buildings/`.
  - `python -m smart_buildings.run_scenario_generator --buildings ... --weathers denver_7` ghi 8 bộ file scenario (`config.yaml`, `config.gin`, `floor_plan.npy`, `zone_map.npy`) vào `starter-kit/smart_buildings/training_scenarios/<tòa nhà>/denver_7/`.
- **Các tòa nhà được tạo (8 tòa):** `building_0700.yaml`, `building_0701.yaml`, `building_0702.yaml`, `building_0703.yaml`, `building_0704.yaml`, `building_0705.yaml`, `building_0706.yaml`, `building_0707.yaml`.
- **Các seed bị bỏ qua (2 seed):** `708` (2 vùng < 20.0 m²: `room_112` 4.68 m², `room_81` 10.92 m²), `709` (1 vùng < 20.0 m²: `room_1` 4.00 m²).

## Thông số các tòa nhà sinh thêm (sắp theo `num_floors` tăng dần)

| Tòa nhà | `num_floors` | `width` | `height` | `num_ahus` (YAML) | `num_ahus` thực tế / Số vùng (`config.gin`) | Tổng diện tích sàn (m²) | `facade U` (W/m²K) | `envelope capacity` (MJ/m³K) |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `building_0701` | 2 | 543 | 427 | 4 | 11 AHU / 106 vùng | 17301.64 | 1.94 | 0.37 |
| `building_0702` | 2 | 455 | 334 | 5 | 5 AHU / 22 vùng | 9048.04 | 1.32 | 0.68 |
| `building_0703` | 2 | 425 | 381 | 3 | 4 AHU / 38 vùng | 8275.44 | 1.86 | 1.80 |
| `building_0700` | 3 | 485 | 349 | 5 | 5 AHU / 49 vùng | 19022.16 | 2.06 | 1.23 |
| `building_0705` | 3 | 532 | 302 | 7 | 7 AHU / 60 vùng | 12739.64 | 1.58 | 0.74 |
| `building_0704` | 4 | 590 | 483 | 4 | 10 AHU / 99 vùng | 32401.72 | 1.22 | 2.21 |
| `building_0706` | 4 | 535 | 469 | 7 | 7 AHU / 64 vùng | 28785.96 | 1.41 | 0.45 |
| `building_0707` | 4 | 409 | 455 | 3 | 5 AHU / 42 vùng | 21281.72 | 1.49 | 0.92 |

## Thống kê theo số tầng (`num_floors`)

- `num_floors = 2`: **3** tòa (`building_0701`, `building_0702`, `building_0703`)
- `num_floors = 3`: **2** tòa (`building_0700`, `building_0705`)
- `num_floors >= 4`: **3** tòa (`building_0704`, `building_0706`, `building_0707`, tất cả đều `num_floors = 4`)

## pid_water vs tv3_worst trên 8 tòa sinh thêm (denver_7, 2016 bước)

Đơn vị: total reward. Chênh % tính theo `(tv3_worst - pid_water) / |pid_water| × 100%` (dương nghĩa là `tv3_worst` gần 0 hơn, tức tốt hơn).

| Tòa nhà | `num_floors` | Số AHU / Số vùng | `pid_water` | `tv3_worst` | `tv3_worst` so với `pid_water` (%) | Thời gian (phút) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `building_0701` | 2 | 11 AHU / 106 vùng | -56.07 | **-27.03** | +51.79% | 12.29 |
| `building_0702` | 2 | 5 AHU / 22 vùng | -84.11 | **-37.98** | +54.84% | 5.30 |
| `building_0703` | 2 | 4 AHU / 38 vùng | -144.30 | **-37.56** | +73.97% | 5.28 |
| **Tổng nhóm 2 tầng (3 tòa)** | **2** | — | -284.48 | **-102.57** | **+63.94%** | **22.87** |
| `building_0700` | 3 | 5 AHU / 49 vùng | -103.85 | **-44.67** | +56.99% | 10.26 |
| `building_0705` | 3 | 7 AHU / 60 vùng | -93.93 | **-32.39** | +65.52% | 7.67 |
| **Tổng nhóm 3 tầng (2 tòa)** | **3** | — | -197.78 | **-77.06** | **+61.04%** | **17.93** |
| `building_0704` | 4 | 10 AHU / 99 vùng | -66.16 | **-38.24** | +42.20% | 17.83 |
| `building_0706` | 4 | 7 AHU / 64 vùng | -88.35 | **-50.49** | +42.85% | 14.88 |
| `building_0707` | 4 | 5 AHU / 42 vùng | -81.77 | **-44.55** | +45.52% | 10.66 |
| **Tổng nhóm 4 tầng (3 tòa)** | **4** | — | -236.28 | **-133.28** | **+43.59%** | **43.37** |
| **Tổng cả 8 tòa** | — | — | -718.54 | **-312.91** | **+56.45%** | **84.17** |

## pid_water vs tv3_worst trên 8 tòa sinh thêm (singapore_8, 2016 bước)

Đơn vị: total reward. Chênh % tính theo `(tv3_worst - pid_water) / |pid_water| × 100%` (dương nghĩa là `tv3_worst` gần 0 hơn, tức tốt hơn).

| Tòa nhà | `num_floors` | Số AHU / Số vùng | `pid_water` | `tv3_worst` | `tv3_worst` so với `pid_water` (%) | Thời gian (phút) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `building_0701` | 2 | 11 AHU / 106 vùng | -61.20 | **-60.04** | +1.90% | 12.88 |
| `building_0702` | 2 | 5 AHU / 22 vùng | -85.88 | **-75.76** | +11.78% | 5.47 |
| `building_0703` | 2 | 4 AHU / 38 vùng | **-83.21** | -88.71 | -6.61% | 5.08 |
| `building_0700` | 3 | 5 AHU / 49 vùng | -109.25 | **-97.21** | +11.02% | 10.32 |
| `building_0705` | 3 | 7 AHU / 60 vùng | -71.12 | **-62.48** | +12.15% | 7.65 |
| `building_0704` | 4 | 10 AHU / 99 vùng | -91.44 | **-78.38** | +14.28% | 17.79 |
| `building_0706` | 4 | 7 AHU / 64 vùng | -113.82 | **-100.82** | +11.42% | 15.07 |
| `building_0707` | 4 | 5 AHU / 42 vùng | -121.44 | **-110.33** | +9.15% | 10.75 |
| **Tổng cả 8 tòa** | — | — | -737.36 | **-673.73** | **+8.63%** | **85.01** |

### So sánh tổng 8 tòa sinh thêm theo khí hậu (2016 bước)

| Khí hậu | `pid_water` | `tv3_worst` | `tv3_worst` so với `pid_water` (%) | Số tòa `tv3_worst` thắng | Thời gian (phút) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `denver_7` | -718.54 | **-312.91** | +56.45% | 8 / 8 | 84.17 |
| `singapore_8` | -737.36 | **-673.73** | +8.63% | 7 / 8 | 85.01 |
| `fairbanks_1` | **-5218.46** | -5625.48 | -7.80% | 1 / 8 | 84.18 |

## pid_water vs tv3_worst trên 8 tòa sinh thêm (fairbanks_1, 2016 bước)

Đơn vị: total reward. Chênh % tính theo `(tv3_worst - pid_water) / |pid_water| × 100%` (dương nghĩa là `tv3_worst` gần 0 hơn, tức tốt hơn).

| Tòa nhà | `num_floors` | Số AHU / Số vùng | `pid_water` | `tv3_worst` | `tv3_worst` so với `pid_water` (%) | Thời gian (phút) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `building_0701` | 2 | 11 AHU / 106 vùng | **-601.62** | -634.90 | -5.53% | 11.10 |
| `building_0702` | 2 | 5 AHU / 22 vùng | -496.64 | **-493.92** | +0.55% | 5.00 |
| `building_0703` | 2 | 4 AHU / 38 vùng | **-908.62** | -931.69 | -2.54% | 4.84 |
| `building_0700` | 3 | 5 AHU / 49 vùng | **-792.65** | -866.68 | -9.34% | 10.18 |
| `building_0705` | 3 | 7 AHU / 60 vùng | **-648.87** | -689.48 | -6.26% | 7.60 |
| `building_0704` | 4 | 10 AHU / 99 vùng | **-485.93** | -570.18 | -17.34% | 18.01 |
| `building_0706` | 4 | 7 AHU / 64 vùng | **-564.95** | -663.61 | -17.46% | 16.28 |
| `building_0707` | 4 | 5 AHU / 42 vùng | **-719.18** | -775.02 | -7.76% | 11.17 |
| **Tổng cả 8 tòa** | — | — | **-5218.46** | -5625.48 | **-7.80%** | **84.18** |

## tv1_rules và tv3_q50 trên 8 tòa sinh thêm (fairbanks_1, denver_7, singapore_8, 2016 bước)

- **Nguồn dữ liệu:**
  - `pid_water` ở `2016` bước: lấy từ ba bảng `pid_water vs tv3_worst` ở trên trong `docs/toa_nha_sinh_them.md` (không chạy lại).
  - `tv3_q50` và `tv1_rules` ở `2016` bước: chạy trực tiếp với `--policies tv1_rules tv3_q50 --steps 2016` theo thứ tự `fairbanks_1`, `denver_7`, `singapore_8` (kiểm chứng toàn bộ `24 / 24` cặp đều có `total_steps = 2016` trong `summary.json` cho cả hai policy).
- Quy ước chênh `%`: `(A - B) / |B| × 100%` (dương nghĩa là `A` gần `0` hơn, tức tốt hơn).

### 1. Khí hậu `fairbanks_1` (8 tòa, `2016` bước)

| Tòa nhà | `num_floors` | Số AHU / Số vùng | `pid_water` | `tv3_q50` | `tv1_rules` | `tv1_rules` so với `pid_water` (%) | `tv1_rules` so với `tv3_q50` (%) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `building_0701` | 2 | 11 AHU / 106 vùng | -601.62 | -499.08 | **-144.08** | +76.05% | +71.13% |
| `building_0702` | 2 | 5 AHU / 22 vùng | -496.64 | -513.61 | **-205.07** | +58.71% | +60.07% |
| `building_0703` | 2 | 4 AHU / 38 vùng | -908.62 | -886.90 | **-326.81** | +64.03% | +63.15% |
| `building_0700` | 3 | 5 AHU / 49 vùng | -792.65 | -838.26 | **-304.84** | +61.54% | +63.63% |
| `building_0705` | 3 | 7 AHU / 60 vùng | -648.87 | -668.62 | **-206.09** | +68.24% | +69.18% |
| `building_0704` | 4 | 10 AHU / 99 vùng | -485.93 | -511.72 | **-141.44** | +70.89% | +72.36% |
| `building_0706` | 4 | 7 AHU / 64 vùng | -564.95 | -624.21 | **-230.34** | +59.23% | +63.10% |
| `building_0707` | 4 | 5 AHU / 42 vùng | -719.18 | -768.53 | **-288.06** | +59.95% | +62.52% |
| **Tổng 8 tòa** | — | — | -5218.46 | -5310.93 | **-1846.73** | **+64.61%** | **+65.23%** |

- Số tòa thắng `pid_water`: `tv3_q50` thắng `2 / 8`, `tv1_rules` thắng `8 / 8` (`tv1_rules` cũng thắng `tv3_q50` ở `8 / 8`).
- Tổng thời gian chạy `fairbanks_1` (`8` lệnh): `6,648.25` giây (`110.80` phút / `1.85` giờ).

### 2. Khí hậu `denver_7` (8 tòa, `2016` bước)

| Tòa nhà | `num_floors` | Số AHU / Số vùng | `pid_water` | `tv3_q50` | `tv1_rules` | `tv1_rules` so với `pid_water` (%) | `tv1_rules` so với `tv3_q50` (%) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `building_0701` | 2 | 11 AHU / 106 vùng | -56.07 | -40.50 | **-24.13** | +56.96% | +40.42% |
| `building_0702` | 2 | 5 AHU / 22 vùng | -84.11 | -64.14 | **-37.66** | +55.23% | +41.28% |
| `building_0703` | 2 | 4 AHU / 38 vùng | -144.30 | -51.48 | **-34.65** | +75.99% | +32.69% |
| `building_0700` | 3 | 5 AHU / 49 vùng | -103.85 | -71.24 | **-43.33** | +58.28% | +39.18% |
| `building_0705` | 3 | 7 AHU / 60 vùng | -93.93 | -59.63 | **-29.78** | +68.30% | +50.06% |
| `building_0704` | 4 | 10 AHU / 99 vùng | -66.16 | -56.73 | **-37.47** | +43.36% | +33.95% |
| `building_0706` | 4 | 7 AHU / 64 vùng | -88.35 | -69.30 | **-49.63** | +43.83% | +28.38% |
| `building_0707` | 4 | 5 AHU / 42 vùng | -81.77 | -77.18 | **-43.90** | +46.31% | +43.12% |
| **Tổng 8 tòa** | — | — | -718.54 | -490.20 | **-300.55** | **+58.17%** | **+38.69%** |

- Số tòa thắng `pid_water`: `tv3_q50` thắng `8 / 8`, `tv1_rules` thắng `8 / 8` (`tv1_rules` cũng thắng `tv3_q50` ở `8 / 8`).
- Tổng thời gian chạy `denver_7` (`8` lệnh hoàn chỉnh): `5,701.35` giây (`95.02` phút / `1.58` giờ; chưa tính lượt chạy bị ngắt giữa chừng trước resume ở `building_0705`).

### 3. Khí hậu `singapore_8` (8 tòa, `2016` bước)

| Tòa nhà | `num_floors` | Số AHU / Số vùng | `pid_water` | `tv3_q50` | `tv1_rules` | `tv1_rules` so với `pid_water` (%) | `tv1_rules` so với `tv3_q50` (%) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `building_0701` | 2 | 11 AHU / 106 vùng | -61.20 | -63.26 | **-54.30** | +11.27% | +14.16% |
| `building_0702` | 2 | 5 AHU / 22 vùng | -85.88 | -90.35 | **-78.99** | +8.02% | +12.57% |
| `building_0703` | 2 | 4 AHU / 38 vùng | **-83.21** | -85.77 | -84.47 | -1.51% | +1.52% |
| `building_0700` | 3 | 5 AHU / 49 vùng | -109.25 | -111.13 | **-96.73** | +11.46% | +12.96% |
| `building_0705` | 3 | 7 AHU / 60 vùng | -71.12 | -74.21 | **-59.23** | +16.72% | +20.19% |
| `building_0704` | 4 | 10 AHU / 99 vùng | -91.44 | -94.38 | **-78.72** | +13.91% | +16.59% |
| `building_0706` | 4 | 7 AHU / 64 vùng | -113.82 | -115.35 | **-100.78** | +11.46% | +12.63% |
| `building_0707` | 4 | 5 AHU / 42 vùng | -121.44 | -121.60 | **-110.15** | +9.30% | +9.42% |
| **Tổng 8 tòa** | — | — | -737.36 | -756.05 | **-663.37** | **+10.03%** | **+12.26%** |

- Số tòa thắng `pid_water`: `tv3_q50` thắng `0 / 8`, `tv1_rules` thắng `7 / 8` (`tv1_rules` thắng `tv3_q50` ở `8 / 8`).
- Tổng thời gian chạy `singapore_8` (`8` lệnh): `5,213.82` giây (`86.90` phút / `1.45` giờ).

### 4. Bảng gộp ba khí hậu (24 scenario, `2016` bước)

| Khí hậu | `pid_water` | `tv3_q50` | `tv1_rules` | `tv3_q50` so với `pid_water` (%) | `tv1_rules` so với `pid_water` (%) | `tv1_rules` so với `tv3_q50` (%) | Thắng `pid_water` (`tv3_q50` / `tv1_rules`) | Thời gian (phút) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `fairbanks_1` | -5218.46 | -5310.93 | **-1846.73** | -1.77% | +64.61% | +65.23% | 2/8 / 8/8 | 110.80 |
| `denver_7` | -718.54 | -490.20 | **-300.55** | +31.78% | +58.17% | +38.69% | 8/8 / 8/8 | 95.02 |
| `singapore_8` | -737.36 | -756.05 | **-663.37** | -2.53% | +10.03% | +12.26% | 0/8 / 7/8 | 86.90 |
| **Tổng 3 khí hậu (24 scenario)** | -6674.36 | -6557.18 | **-2810.65** | **+1.76%** | **+57.89%** | **+57.14%** | **10/24 / 23/24** | **292.72** |

- Số scenario `tv1_rules` thắng `tv3_q50` trên cả 24 scenario: **24 / 24**.
- *(Ghi chú làm tròn: tổng giá trị gốc chưa làm tròn trong `summary.json` trên 24 scenario là `-6557.21` cho `tv3_q50` và `-2810.64` cho `tv1_rules`; tổng thời gian 24 lệnh hoàn chỉnh là `17,563.42` giây / `292.72` phút / `4.88` giờ.)*
