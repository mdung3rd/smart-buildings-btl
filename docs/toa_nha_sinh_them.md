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
