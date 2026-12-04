# Phân tích chi tiết 6 scenario (2016 bước): `pid_water` vs `tv3_worst`

Tài liệu chỉ tổng hợp số liệu đọc trực tiếp từ kết quả đánh giá tại `starter-kit/smart_buildings/results/` (không chạy mô phỏng, không suy đoán nguyên nhân).

---

## 1. Cấu trúc thư mục kết quả (`building_train_5/atlanta_6/pid_water/`)

### Danh sách toàn bộ file

| Tên file | Dung lượng | Thời gian sửa đổi |
| --- | ---: | --- |
| `ahu.png` | 174,621 B (0.1665 MB) | 2026-11-29 19:05:36 |
| `ahu_log.csv` | 567,745 B (0.5414 MB) | 2026-11-29 19:05:36 |
| `overview.png` | 466,653 B (0.4450 MB) | 2026-11-29 19:05:35 |
| `reward_components.csv` | 232,569 B (0.2218 MB) | 2026-11-29 19:05:36 |
| `rewards.png` | 178,463 B (0.1702 MB) | 2026-11-29 19:05:35 |
| `summary.json` | 620 B (0.0006 MB) | 2026-11-29 19:05:36 |
| `timeseries.csv` | 3,005,430 B (2.8662 MB) | 2026-11-29 19:05:36 |

### Cấu trúc các file dữ liệu

- **`summary.json`** (JSON object, 17 khóa): ghi rõ `"total_steps": 2016`. Toàn bộ nội dung (19 dòng):
  ```json
  {
    "policy": "pid_water",
    "total_reward": -96.48472499688796,
    "total_steps": 2016,
    "avg_reward": -0.04785948660559919,
    "avg_occupancy": 31.268353174603174,
    "avg_zone_temp": 297.031229165195,
    "productivity_weight": 0.6,
    "energy_weight": 0.2,
    "carbon_weight": 0.2,
    "total_normalized_productivity_regret": -102.16836215464173,
    "total_normalized_energy_cost": 128.04011880140752,
    "total_normalized_carbon_emission": 47.87841960102378,
    "seconds_per_step": 0.07150817307687941,
    "n_discrete_action": 9,
    "n_continuous_action": 184,
    "num_zone_temp_features": 79,
    "num_ahus": 8
  }
  ```
- **`reward_components.csv`** (CSV, `2016` hàng, `10` cột):
  - `timestamp` (`object`), `agent_reward` (`float64`), `productivity_reward` (`float64`), `electricity_energy_cost` (`float64`), `natural_gas_energy_cost` (`float64`), `carbon_emitted` (`float64`), `normalized_productivity_regret` (`float64`), `normalized_energy_cost` (`float64`), `normalized_carbon_emission` (`float64`), `total_occupancy` (`float64`).
- **`ahu_log.csv`** (CSV, `2016` hàng, `27` cột cho tòa 8 AHU):
  - `timestamp` (`object`), `outside_air` (`float64`), `recirculation_temp` (`float64`), `ahu_supply_temps_0..7` (`float64`), `ahu_run_cmds_0..7` (`int64`), `ahu_flow_rates_0..7` (`float64`).
- **`timeseries.csv`** (CSV, `2016` hàng, `82` cột cho tòa 79 vùng):
  - `timestamp` (`object`), `reward` (`float64`), `occupancy` (`float64`), `zone_0_temp..zone_78_temp` (`float64`).

---

## 2. Xác nhận 6 scenario (12 thư mục) và nguồn/công thức

Cả 12 thư mục (`pid_water` và `tv3_worst` cho 6 scenario) đều tồn tại và `summary.json` đều ghi `total_steps = 2016`:
1. `building_train_5 / atlanta_6` (nhóm thua): `pid_water = -96.48`, `tv3_worst = -159.55`
2. `building_train_8 / fairbanks_8` (nhóm thua): `pid_water = -161.71`, `tv3_worst = -255.47`
3. `building_train_8 / denver_6` (nhóm thua): `pid_water = -45.09`, `tv3_worst = -89.46`
4. `building_train_7 / phoenix_3` (nhóm thua): `pid_water = -52.04`, `tv3_worst = -83.72`
5. `building_train_4 / fairbanks_4` (nhóm thắng): `pid_water = -64.12`, `tv3_worst = -18.97`
6. `building_train_1 / denver_7` (nhóm thắng): `pid_water = -54.94`, `tv3_worst = -13.10`

### File đã đọc, công thức và chỉ số không tính được

- **File đã đọc:** `summary.json`, `reward_components.csv`, `timeseries.csv`, `ahu_log.csv` trong cả 12 thư mục thuộc `starter-kit/smart_buildings/results/<tòa nhà>/<thời tiết>/<policy>/`, cùng `starter-kit/smart_buildings/smart_control/simulator/setpoint_schedule.py` và `config.gin`.
- **Công thức đã dùng:**
  - Thành phần reward có trọng số:
    - `Tiện nghi = 0.6 × total_normalized_productivity_regret`
    - `Năng lượng = -0.2 × total_normalized_energy_cost`
    - `Carbon = -0.2 × total_normalized_carbon_emission`
    - `Tổng reward = Tiện nghi + Năng lượng + Carbon` (khớp `total_reward` trong `summary.json`).
  - Dải nhiệt độ theo `SetpointSchedule`: `[294.0, 297.0] K` khi Thứ 2–Thứ 6 và `hour ∈ [6, 19)` (timestamp naive/UTC trong CSV); `[289.0, 298.0] K` ở các bước còn lại. Độ lệch ngoài dải tại bước `t`, vùng `z`: `dev(t, z) = max(0, lo_t - T_{t,z}, T_{t,z} - hi_t)`. Tổng số bước-vùng ngoài dải tính trên toàn bộ `2016 × N_vùng` và riêng trên các bước có người (`total_occupancy > 0`).
  - Tỷ lệ AHU chạy (%): trung bình `ahu_run_cmds_i × 100%` trên 2016 bước; trung bình toàn tòa là trung bình cộng các AHU.
  - Chia 7 ngày: ngày `k` (`k = 1..7`) gồm 288 bước `[288*(k-1), 288*k)`, reward ngày là tổng cột `reward` trong `timeseries.csv`.
- **Các chỉ số KHÔNG tính được vì thiếu dữ liệu trong log:**
  - `Nhiệt độ nước nóng trung bình` (`supply_water_temperature` không có trong `ahu_log.csv` hay `timeseries.csv`; `ahu_supply_temps_*` là nhiệt độ khí cấp của AHU).
  - `Áp suất quạt trung bình` (`fan_static_pressure` không được ghi vào CSV).
  - `Độ mở van sưởi trung bình` (`reheat_valve` không được ghi vào CSV).

---

## 3. Phân tích chi tiết từng scenario

### 3a. Tổng reward và 3 thành phần có trọng số

| Scenario | Nhóm | Policy | Tổng reward | Tiện nghi (`0.6×`) | Năng lượng (`0.2×`) | Carbon (`0.2×`) | Thành phần chiếm phần lớn chênh lệch |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `building_train_5 / atlanta_6` | Thua | `pid_water` | -96.48 | -61.30 (63.5%) | -25.61 (26.5%) | -9.58 (9.9%) | Tiện nghi `53.1%` (`-33.51`), Năng lượng `31.2%` (`-19.67`) |
| `building_train_5 / atlanta_6` | Thua | `tv3_worst` | -159.55 | -94.81 (59.4%) | -45.28 (28.4%) | -19.46 (12.2%) | — |
| `building_train_8 / fairbanks_8` | Thua | `pid_water` | -161.71 | -69.54 (43.0%) | -33.78 (20.9%) | -58.39 (36.1%) | Carbon `60.0%` (`-56.24`), Năng lượng `51.0%` (`-47.83`); Tiện nghi tăng `+10.30` |
| `building_train_8 / fairbanks_8` | Thua | `tv3_worst` | -255.47 | -59.24 (23.2%) | -81.61 (31.9%) | -114.62 (44.9%) | — |
| `building_train_8 / denver_6` | Thua | `pid_water` | -45.09 | -32.10 (71.2%) | -10.53 (23.3%) | -2.46 (5.4%) | Tiện nghi `42.0%` (`-18.63`), Năng lượng `37.3%` (`-16.55`) |
| `building_train_8 / denver_6` | Thua | `tv3_worst` | -89.46 | -50.73 (56.7%) | -27.07 (30.3%) | -11.66 (13.0%) | — |
| `building_train_7 / phoenix_3` | Thua | `pid_water` | -52.04 | -35.23 (67.7%) | -13.32 (25.6%) | -3.49 (6.7%) | Tiện nghi `46.2%` (`-14.64`), Năng lượng `36.3%` (`-11.51`) |
| `building_train_7 / phoenix_3` | Thua | `tv3_worst` | -83.72 | -49.87 (59.6%) | -24.83 (29.7%) | -9.02 (10.8%) | — |
| `building_train_4 / fairbanks_4` | Thắng | `pid_water` | -64.12 | -61.57 (96.0%) | -1.60 (2.5%) | -0.95 (1.5%) | Tiện nghi `111.6%` (`+50.41`) |
| `building_train_4 / fairbanks_4` | Thắng | `tv3_worst` | -18.97 | -11.16 (58.9%) | -4.88 (25.7%) | -2.92 (15.4%) | — |
| `building_train_1 / denver_7` | Thắng | `pid_water` | -54.94 | -53.81 (97.9%) | -0.88 (1.6%) | -0.25 (0.5%) | Tiện nghi `111.4%` (`+46.60`) |
| `building_train_1 / denver_7` | Thắng | `tv3_worst` | -13.10 | -7.21 (55.0%) | -3.73 (28.4%) | -2.17 (16.6%) | — |

### 3b. Nhiệt độ từng vùng so với dải tiện nghi

| Scenario | Policy | Số vùng ngoài dải | Bước-vùng ngoài dải (toàn tập / có người) | Số bước ≥1 vùng ngoài dải | Độ lệch max (K) | Top 5 vùng tổng độ lệch lớn nhất (`tên: Σ độ lệch K / số bước ngoài dải / max K`) |
| --- | --- | ---: | --- | ---: | ---: | --- |
| `building_train_5 / atlanta_6` | `pid_water` | 79 / 79 | 57,082 / 38,395 | 1600 / 2016 | 8.34 | `zone_66` (859.4 / 715 / 8.34), `zone_27` (826.5 / 1105 / 4.62), `zone_53` (824.7 / 807 / 7.13), `zone_32` (812.3 / 858 / 6.03), `zone_76` (806.8 / 742 / 8.10) |
| `building_train_5 / atlanta_6` | `tv3_worst` | 79 / 79 | 38,880 / 36,036 | 1212 / 2016 | 7.01 | `zone_66` (1843.1 / 639 / 7.01), `zone_76` (1745.8 / 623 / 6.71), `zone_17` (1686.3 / 603 / 6.32), `zone_15` (1632.3 / 661 / 6.29), `zone_5` (1556.0 / 613 / 6.35) |
| `building_train_8 / fairbanks_8` | `pid_water` | 30 / 30 | 28,067 / 15,006 | 1877 / 2016 | 10.71 | `zone_25` (4376.9 / 1514 / 10.71), `zone_0` (4099.3 / 1525 / 9.34), `zone_7` (2973.3 / 1439 / 8.37), `zone_4` (2690.6 / 1430 / 7.88), `zone_19` (2531.7 / 1485 / 7.67) |
| `building_train_8 / fairbanks_8` | `tv3_worst` | 30 / 30 | 24,073 / 12,752 | 1801 / 2016 | 8.36 | `zone_20` (2300.4 / 957 / 8.36), `zone_7` (1831.0 / 974 / 7.51), `zone_4` (1721.0 / 968 / 7.84), `zone_25` (1657.0 / 979 / 7.65), `zone_17` (1616.1 / 944 / 6.91) |
| `building_train_8 / denver_6` | `pid_water` | 30 / 30 | 20,648 / 13,884 | 1524 / 2016 | 2.00 | `zone_16` (599.4 / 1041 / 2.00), `zone_2` (538.3 / 1072 / 1.84), `zone_3` (505.1 / 956 / 1.64), `zone_6` (477.5 / 968 / 1.41), `zone_10` (420.1 / 921 / 1.27) |
| `building_train_8 / denver_6` | `tv3_worst` | 30 / 30 | 11,997 / 10,670 | 1155 / 2016 | 8.45 | `zone_20` (1739.5 / 575 / 8.45), `zone_7` (714.9 / 290 / 7.51), `zone_25` (692.2 / 407 / 6.95), `zone_4` (585.8 / 309 / 7.05), `zone_26` (568.5 / 323 / 6.96) |
| `building_train_7 / phoenix_3` | `pid_water` | 36 / 36 | 25,961 / 16,527 | 1626 / 2016 | 6.81 | `zone_28` (1104.0 / 1013 / 4.44), `zone_25` (880.7 / 1163 / 2.59), `zone_14` (794.3 / 1073 / 3.01), `zone_31` (662.4 / 961 / 5.30), `zone_19` (652.3 / 920 / 2.79) |
| `building_train_7 / phoenix_3` | `tv3_worst` | 36 / 36 | 16,164 / 14,585 | 1117 / 2016 | 6.82 | `zone_0` (1084.7 / 585 / 6.82), `zone_10` (975.8 / 520 / 5.60), `zone_33` (883.6 / 693 / 5.24), `zone_19` (827.2 / 570 / 4.59), `zone_9` (787.9 / 601 / 4.33) |
| `building_train_4 / fairbanks_4` | `pid_water` | 54 / 54 | 32,302 / 24,621 | 1821 / 2016 | 8.43 | `zone_37` (2382.7 / 1524 / 3.91), `zone_17` (2205.1 / 1522 / 3.82), `zone_38` (1872.4 / 1493 / 3.54), `zone_15` (1785.7 / 912 / 8.43), `zone_23` (1599.6 / 1609 / 3.07) |
| `building_train_4 / fairbanks_4` | `tv3_worst` | 54 / 54 | 12,573 / 12,290 | 948 / 2016 | 6.43 | `zone_15` (330.5 / 484 / 5.76), `zone_29` (274.6 / 327 / 6.43), `zone_3` (246.2 / 554 / 0.94), `zone_53` (228.1 / 500 / 0.93), `zone_37` (215.5 / 532 / 0.88) |
| `building_train_1 / denver_7` | `pid_water` | 39 / 39 | 19,748 / 15,959 | 1587 / 2016 | 4.05 | `zone_38` (2417.7 / 1531 / 4.05), `zone_14` (1949.6 / 1338 / 3.66), `zone_29` (1836.3 / 1475 / 3.49), `zone_13` (1548.4 / 1226 / 3.34), `zone_37` (1043.2 / 993 / 2.45) |
| `building_train_1 / denver_7` | `tv3_worst` | 38 / 39 | 7,227 / 7,203 | 779 / 2016 | 3.81 | `zone_38` (229.0 / 582 / 0.89), `zone_29` (228.8 / 597 / 0.91), `zone_14` (196.3 / 556 / 0.88), `zone_37` (134.0 / 478 / 0.79), `zone_0` (132.6 / 299 / 3.73) |

### 3c. Hành vi thiết bị (từ `ahu_log.csv`)

| Scenario | Policy | Tỷ lệ AHU chạy TB (%) | Tỷ lệ chạy từng AHU (%) | Nhiệt độ khí cấp AHU TB (K) | Lưu lượng khí AHU TB |
| --- | --- | ---: | --- | ---: | ---: |
| `building_train_5 / atlanta_6` | `pid_water` | 32.32% | `[33.4, 33.2, 31.9, 32.6, 30.4, 31.0, 33.4, 32.7]` | 296.18 | 1.56 |
| `building_train_5 / atlanta_6` | `tv3_worst` | 44.80% | `[45.0, 44.3, 44.4, 49.0, 37.4, 41.0, 44.2, 53.2]` | 295.20 | 2.56 |
| `building_train_8 / fairbanks_8` | `pid_water` | 35.71% | `[23.5, 42.2, 41.5]` | 283.84 | 2.15 |
| `building_train_8 / fairbanks_8` | `tv3_worst` | 87.90% | `[87.3, 88.3, 88.0]` | 283.83 | 4.65 |
| `building_train_8 / denver_6` | `pid_water` | 29.22% | `[28.5, 31.0, 28.2]` | 295.52 | 0.80 |
| `building_train_8 / denver_6` | `tv3_worst` | 42.15% | `[37.0, 42.3, 47.1]` | 294.39 | 1.57 |
| `building_train_7 / phoenix_3` | `pid_water` | 26.05% | `[29.8, 23.2, 27.5, 23.7]` | 296.03 | 0.90 |
| `building_train_7 / phoenix_3` | `tv3_worst` | 40.17% | `[42.4, 33.2, 41.4, 43.7]` | 294.90 | 1.44 |
| `building_train_4 / fairbanks_4` | `pid_water` | 10.90% | `[7.8, 13.2, 7.5, 15.8, 8.0, 13.0]` | 292.23 | 0.34 |
| `building_train_4 / fairbanks_4` | `tv3_worst` | 37.47% | `[36.5, 35.0, 44.0, 34.0, 38.6, 36.6]` | 291.42 | 0.55 |
| `building_train_1 / denver_7` | `pid_water` | 6.23% | `[7.9, 2.8, 3.8, 10.4]` | 292.71 | 0.16 |
| `building_train_1 / denver_7` | `tv3_worst` | 35.07% | `[35.3, 34.7, 35.8, 34.5]` | 291.77 | 0.46 |

### 3d. Reward từng ngày (7 ngày × 288 bước)

| Scenario | Policy | Ngày 1 | Ngày 2 | Ngày 3 | Ngày 4 | Ngày 5 | Ngày 6 | Ngày 7 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `building_train_5 / atlanta_6` | `pid_water` | 0.00 | -7.07 | -8.57 | -10.25 | -40.54 | -29.57 | -0.48 |
| `building_train_5 / atlanta_6` | `tv3_worst` | 0.00 | -7.77 | -27.46 | -33.69 | -47.30 | -42.74 | -0.59 |
| `building_train_8 / fairbanks_8` | `pid_water` | -2.00 | -19.60 | -25.20 | -24.57 | -28.76 | -41.31 | -20.26 |
| `building_train_8 / fairbanks_8` | `tv3_worst` | -7.47 | -27.84 | -37.31 | -39.04 | -46.83 | -53.77 | -43.21 |
| `building_train_8 / denver_6` | `pid_water` | 0.00 | -8.21 | -10.04 | -7.70 | -9.14 | -8.96 | -1.04 |
| `building_train_8 / denver_6` | `tv3_worst` | 0.00 | -16.01 | -32.92 | -5.30 | -24.65 | -8.52 | -2.06 |
| `building_train_7 / phoenix_3` | `pid_water` | -0.62 | -14.55 | -8.46 | -8.91 | -10.71 | -8.80 | 0.00 |
| `building_train_7 / phoenix_3` | `tv3_worst` | -1.54 | -22.61 | -11.94 | -13.21 | -18.95 | -15.47 | 0.00 |
| `building_train_4 / fairbanks_4` | `pid_water` | -0.22 | -6.67 | -12.76 | -14.66 | -13.68 | -16.12 | -0.01 |
| `building_train_4 / fairbanks_4` | `tv3_worst` | -0.33 | -4.45 | -2.88 | -4.04 | -3.43 | -3.78 | -0.05 |
| `building_train_1 / denver_7` | `pid_water` | 0.00 | -3.00 | -8.89 | -11.04 | -15.56 | -16.45 | 0.00 |
| `building_train_1 / denver_7` | `tv3_worst` | 0.00 | -0.97 | -2.45 | -2.51 | -2.74 | -4.43 | 0.00 |

---

## 4. Bảng tổng hợp chênh lệch (`tv3_worst − pid_water`)

### Nhóm thua (`tv3_worst` thấp hơn `pid_water`)

| Scenario | Δ Tổng reward | Δ Tiện nghi | Δ Năng lượng | Δ Carbon | Δ Bước-vùng ngoài dải (toàn tập / có người) | Δ Nhiệt độ nước nóng TB | Δ Tỷ lệ AHU chạy | Ngày chênh lệch lớn nhất |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | --- |
| `building_train_5 / atlanta_6` | -63.07 | -33.51 | -19.67 | -9.89 | -18,202 / -2,359 | Không có trong log | +12.49 điểm % | Ngày 4 (-23.44) |
| `building_train_8 / fairbanks_8` | -93.77 | +10.30 | -47.83 | -56.24 | -3,994 / -2,254 | Không có trong log | +52.18 điểm % | Ngày 7 (-22.95) |
| `building_train_8 / denver_6` | -44.38 | -18.63 | -16.55 | -9.21 | -8,651 / -3,214 | Không có trong log | +12.93 điểm % | Ngày 3 (-22.88) |
| `building_train_7 / phoenix_3` | -31.68 | -14.64 | -11.51 | -5.53 | -9,797 / -1,942 | Không có trong log | +14.11 điểm % | Ngày 5 (-8.24) |

### Nhóm thắng (`tv3_worst` cao hơn `pid_water`)

| Scenario | Δ Tổng reward | Δ Tiện nghi | Δ Năng lượng | Δ Carbon | Δ Bước-vùng ngoài dải (toàn tập / có người) | Δ Nhiệt độ nước nóng TB | Δ Tỷ lệ AHU chạy | Ngày chênh lệch lớn nhất |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | --- |
| `building_train_4 / fairbanks_4` | +45.16 | +50.41 | -3.28 | -1.97 | -19,729 / -12,331 | Không có trong log | +26.56 điểm % | Ngày 6 (+12.34) |
| `building_train_1 / denver_7` | +41.83 | +46.60 | -2.85 | -1.92 | -12,521 / -8,756 | Không có trong log | +28.84 điểm % | Ngày 5 (+12.81) |

## Thử quy tắc phân vị (tv3_q50/75/90), 6 scenario, 2016 bước

- **Bước 0 (kiểm tra code):** `tv3_q100` trên `building_train_1 / denver_7` đạt reward `-13.10` (khớp đúng `-13.10` của `tv3_worst`; thời gian `1.94` phút).

### Bảng 1: Total reward (trong ngoặc là chênh % so với `tv3_worst`, dương là gần 0 hơn)

| Scenario | Nhóm | `pid_water` | `tv3_worst` | `tv3_q50` | `tv3_q75` | `tv3_q90` | Policy tốt nhất |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `building_train_5 / atlanta_6` | Thua | -96.48 | -159.55 | **-80.68** (+49.43%) | -126.63 (+20.63%) | -145.94 (+8.53%) | `tv3_q50` |
| `building_train_8 / fairbanks_8` | Thua | -161.71 | -255.47 | **-159.06** (+37.74%) | -220.99 (+13.50%) | -243.32 (+4.76%) | `tv3_q50` |
| `building_train_8 / denver_6` | Thua | -45.09 | -89.46 | -45.24 (+49.43%) | **-38.16** (+57.34%) | -59.49 (+33.50%) | `tv3_q75` |
| `building_train_7 / phoenix_3` | Thua | -52.04 | -83.72 | **-49.44** (+40.95%) | -78.83 (+5.84%) | -87.14 (-4.09%) | `tv3_q50` |
| `building_train_4 / fairbanks_4` | Thắng | -64.12 | **-18.97** | -40.64 (-114.23%) | -22.10 (-16.50%) | -19.05 (-0.42%) | `tv3_worst` |
| `building_train_1 / denver_7` | Thắng | -54.94 | **-13.10** | -35.47 (-170.76%) | -18.57 (-41.76%) | -14.18 (-8.24%) | `tv3_worst` |
| **Tổng nhóm thua (4 scenario)** | — | -355.32 | -588.20 | **-334.42** (+43.15%) | -464.61 (+21.01%) | -535.89 (+8.89%) | `tv3_q50` |
| **Tổng nhóm thắng (2 scenario)** | — | -119.06 | **-32.07** | -76.11 (-137.32%) | -40.67 (-26.82%) | -33.23 (-3.62%) | `tv3_worst` |
| **Tổng cả 6 scenario** | — | -474.38 | -620.27 | **-410.53** (+33.81%) | -505.28 (+18.54%) | -569.12 (+8.25%) | `tv3_q50` |

### Bảng 2: Tỷ lệ AHU chạy trung bình (%) từ `ahu_log.csv`

| Scenario | Nhóm | `pid_water` | `tv3_worst` | `tv3_q50` | `tv3_q75` | `tv3_q90` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `building_train_5 / atlanta_6` | Thua | 32.32% | 44.80% | 32.75% | 34.82% | 38.17% |
| `building_train_8 / fairbanks_8` | Thua | 35.71% | 87.90% | 40.11% | 73.51% | 83.10% |
| `building_train_8 / denver_6` | Thua | 29.22% | 42.15% | 30.41% | 33.18% | 36.13% |
| `building_train_7 / phoenix_3` | Thua | 26.05% | 40.17% | 28.55% | 33.46% | 36.25% |
| `building_train_4 / fairbanks_4` | Thắng | 10.90% | 37.47% | 22.07% | 28.81% | 31.39% |
| `building_train_1 / denver_7` | Thắng | 6.23% | 35.07% | 14.73% | 27.16% | 31.50% |

### Thời gian chạy từng lệnh

- Bước 0 (`tv3_q100`, `building_train_1 / denver_7`): `1.94` phút
- `building_train_5 / atlanta_6`: `7.93` phút
- `building_train_8 / fairbanks_8`: `3.26` phút
- `building_train_8 / denver_6`: `3.20` phút
- `building_train_7 / phoenix_3`: `3.62` phút
- `building_train_4 / fairbanks_4`: `7.47` phút
- `building_train_1 / denver_7`: `5.55` phút

## tv3_q50 trên 30 scenario (2016 bước)

- **Nguồn dữ liệu:**
  - `pid_water` và `tv3_worst`: lấy từ bảng 30 scenario (2016 bước) trong `docs/thi_nghiem_tv3.md`. Kiểm chéo 6 scenario (`building_train_1/atlanta_2`, `building_train_2/denver_8`, `building_train_4/fairbanks_4`, `building_train_5/phoenix_1`, `building_train_7/singapore_6`, `building_train_8/atlanta_1`) với `starter-kit/smart_buildings/results/<tòa>/<thời tiết>/pid_water/summary.json`: tất cả đều có `total_steps = 2016` và `total_reward` khớp hoàn toàn (lệch `0.00`).
  - `tv3_q50`: 6 scenario đánh dấu `(*)` lấy từ mục trước trong `docs/phan_tich_thua.md`; 24 scenario còn lại chạy trực tiếp ở `2016` bước (và đã đối chiếu khớp `tv3_q50/summary.json`).
- **Tổng thời gian chạy 24 scenario mới:** `54.00` phút (`3,240.08` giây).
- **Tổng kết toàn bộ 30 scenario:**
  - `pid_water`: `-3640.96`
  - `tv3_worst`: `-3745.20`
  - `tv3_q50`: **-3085.64** (`+15.25%` so với `pid_water`, `+17.61%` so với `tv3_worst`)
- **Số scenario `tv3_q50` thắng `pid_water`:**
  - Cả 30 scenario: `26 / 30`
  - 24 scenario mới: `21 / 24`
  - 6 scenario `(*)`: `5 / 6`

### Bảng đủ 30 scenario (2016 bước)

| Scenario | `pid_water` | `tv3_worst` | `tv3_q50` | `tv3_q50` so với `pid_water` (%) | `tv3_q50` so với `tv3_worst` (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `building_train_1 / atlanta_2` | -39.30 | **-33.40** | -35.07 | +10.76% | -5.00% |
| `building_train_2 / atlanta_3` | -40.18 | **-24.39** | -37.21 | +7.39% | -52.56% |
| `building_train_4 / atlanta_5` | **-56.28** | -69.62 | -58.60 | -4.12% | +15.83% |
| `building_train_5 / atlanta_6` (*) | -96.48 | -159.55 | **-80.68** | +16.38% | +49.43% |
| `building_train_7 / atlanta_8` | -102.09 | -59.39 | **-54.36** | +46.75% | +8.47% |
| `building_train_8 / atlanta_1` | -46.22 | -55.33 | **-43.27** | +6.38% | +21.80% |
| `building_train_1 / denver_7` (*) | -54.94 | **-13.10** | -35.47 | +35.44% | -170.76% |
| `building_train_2 / denver_8` | -95.93 | -74.59 | **-57.66** | +39.89% | +22.70% |
| `building_train_4 / denver_2` | -98.48 | **-40.71** | -55.41 | +43.73% | -36.11% |
| `building_train_5 / denver_3` | -86.98 | -98.81 | **-49.46** | +43.14% | +49.94% |
| `building_train_7 / denver_5` | -32.79 | -43.26 | **-30.05** | +8.36% | +30.54% |
| `building_train_8 / denver_6` (*) | **-45.09** | -89.46 | -45.24 | -0.33% | +49.43% |
| `building_train_1 / fairbanks_1` | -763.39 | -759.56 | **-758.92** | +0.59% | +0.08% |
| `building_train_2 / fairbanks_2` | -274.30 | -292.88 | **-259.64** | +5.34% | +11.35% |
| `building_train_4 / fairbanks_4` (*) | -64.12 | **-18.97** | -40.64 | +36.62% | -114.23% |
| `building_train_5 / fairbanks_5` | -27.84 | **-15.90** | -28.63 | -2.84% | -80.06% |
| `building_train_7 / fairbanks_7` | -114.74 | -60.19 | **-56.27** | +50.96% | +6.51% |
| `building_train_8 / fairbanks_8` (*) | -161.71 | -255.47 | **-159.06** | +1.64% | +37.74% |
| `building_train_1 / phoenix_5` | -243.25 | **-228.39** | -237.44 | +2.39% | -3.96% |
| `building_train_2 / phoenix_6` | -186.65 | -194.44 | **-155.02** | +16.95% | +20.27% |
| `building_train_4 / phoenix_8` | -32.96 | **-26.57** | -28.31 | +14.11% | -6.55% |
| `building_train_5 / phoenix_1` | -64.81 | -62.03 | **-47.99** | +25.95% | +22.63% |
| `building_train_7 / phoenix_3` (*) | -52.04 | -83.72 | **-49.44** | +5.00% | +40.95% |
| `building_train_8 / phoenix_4` | -285.84 | -289.15 | **-247.27** | +13.49% | +14.48% |
| `building_train_1 / singapore_8` | -73.34 | -85.80 | **-61.93** | +15.56% | +27.82% |
| `building_train_2 / singapore_1` | -46.72 | **-46.34** | -49.46 | -5.86% | -6.73% |
| `building_train_4 / singapore_3` | -77.92 | -92.37 | **-63.91** | +17.98% | +30.81% |
| `building_train_5 / singapore_4` | -158.99 | -225.73 | **-123.63** | +22.24% | +45.23% |
| `building_train_7 / singapore_6` | -61.50 | -94.73 | **-49.40** | +19.67% | +47.85% |
| `building_train_8 / singapore_7` | -156.08 | -151.35 | **-86.20** | +44.77% | +43.05% |
| **Tổng 30 scenario** | -3640.96 | -3745.20 | **-3085.64** | +15.25% | +17.61% |

### Tổng theo trạm thời tiết (5 trạm)

| Trạm thời tiết | `pid_water` | `tv3_worst` | `tv3_q50` | `tv3_q50` so với `pid_water` (%) | `tv3_q50` so với `tv3_worst` (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `atlanta` | -380.55 | -401.68 | **-309.19** | +18.75% | +23.03% |
| `denver` | -414.21 | -359.93 | **-273.29** | +34.02% | +24.07% |
| `fairbanks` | -1406.10 | -1402.97 | **-1303.16** | +7.32% | +7.11% |
| `phoenix` | -865.55 | -884.30 | **-765.47** | +11.56% | +13.44% |
| `singapore` | -574.55 | -696.32 | **-434.53** | +24.37% | +37.60% |

### Tổng theo tòa nhà (6 tòa nhà)

| Tòa nhà | `pid_water` | `tv3_worst` | `tv3_q50` | `tv3_q50` so với `pid_water` (%) | `tv3_q50` so với `tv3_worst` (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `building_train_1` | -1174.22 | **-1120.25** | -1128.83 | +3.87% | -0.77% |
| `building_train_2` | -643.78 | -632.64 | **-558.99** | +13.17% | +11.64% |
| `building_train_4` | -329.76 | -248.24 | **-246.87** | +25.14% | +0.55% |
| `building_train_5` | -435.10 | -562.02 | **-330.39** | +24.07% | +41.21% |
| `building_train_7` | -363.16 | -341.29 | **-239.52** | +34.05% | +29.82% |
| `building_train_8` | -694.94 | -840.76 | **-581.04** | +16.39% | +30.89% |

## Thử phân vị thấp hơn (tv3_q25, tv3_q35) trên 30 scenario (2016 bước)

- **Nguồn dữ liệu:**
  - `pid_water`, `tv3_worst` và `tv3_q50`: lấy trực tiếp từ mục `## tv3_q50 trên 30 scenario (2016 bước)` ở trên (không chạy lại). Tham chiếu `tv3_worst`: tổng 30 scenario = `-3745.20` (`-2.86%` so với `pid_water`), thắng `pid_water` ở `15 / 30` scenario.
  - `tv3_q25` và `tv3_q35`: chạy tuần tự 30 lệnh cho 30 cặp gốc trong `starter-kit/smart_buildings/training_set.yaml` ở `2016` bước (`--policies tv3_q25 tv3_q35`), kiểm chứng `total_steps = 2016` và đối chiếu khớp `summary.json`.
- **Bước 0 (kiểm tra chạy được):** `tv3_q25` trên `building_train_1 / denver_7` (`288` bước) đạt reward `0.00`, thời gian `37.65` giây (`0.63` phút).

### Tổng kết 30 scenario (2016 bước)

| Policy | Tổng 30 scenario | Chênh % so với `pid_water` | Số scenario thắng `pid_water` |
| --- | ---: | ---: | ---: |
| `pid_water` | -3640.96 | 0.00% | — |
| `tv3_q50` | -3085.64 | +15.25% | 26 / 30 |
| `tv3_q25` | -3214.13 | +11.72% | 13 / 30 |
| `tv3_q35` | **-3049.26** | **+16.25%** | 18 / 30 |

*(Ghi chú làm tròn: tổng trực tiếp giá trị gốc chưa làm tròn trong `summary.json` của `tv3_q35` là `-3049.24`, mức chênh so với `pid_water` vẫn là `+16.25%`.)*

### Bảng đủ 30 scenario (2016 bước)

Trong 3 policy `tv3_q` (`tv3_q50`, `tv3_q25`, `tv3_q35`), số scenario đứng nhất lần lượt là: `tv3_q50` (`22`), `tv3_q25` (`5`), `tv3_q35` (`3`).

| Scenario | `pid_water` | `tv3_q50` | `tv3_q25` | `tv3_q35` | Policy tốt nhất (trong 3 `tv3_q`) |
| --- | ---: | ---: | ---: | ---: | --- |
| `building_train_1 / atlanta_2` | -39.30 | **-35.07** | -79.86 | -50.14 | `tv3_q50` |
| `building_train_2 / atlanta_3` | -40.18 | **-37.21** | -52.10 | -42.42 | `tv3_q50` |
| `building_train_4 / atlanta_5` | -56.28 | **-58.60** | -61.60 | -59.72 | `tv3_q50` |
| `building_train_5 / atlanta_6` | -96.48 | -80.68 | **-60.06** | -71.60 | `tv3_q25` |
| `building_train_7 / atlanta_8` | -102.09 | **-54.36** | -102.68 | -65.24 | `tv3_q50` |
| `building_train_8 / atlanta_1` | -46.22 | **-43.27** | -72.18 | -55.96 | `tv3_q50` |
| `building_train_1 / denver_7` | -54.94 | **-35.47** | -70.18 | -50.28 | `tv3_q50` |
| `building_train_2 / denver_8` | -95.93 | **-57.66** | -75.34 | -63.09 | `tv3_q50` |
| `building_train_4 / denver_2` | -98.48 | **-55.41** | -120.76 | -83.15 | `tv3_q50` |
| `building_train_5 / denver_3` | -86.98 | **-49.46** | -91.80 | -67.84 | `tv3_q50` |
| `building_train_7 / denver_5` | -32.79 | **-30.05** | -43.97 | -36.69 | `tv3_q50` |
| `building_train_8 / denver_6` | -45.09 | **-45.24** | -52.93 | -50.09 | `tv3_q50` |
| `building_train_1 / fairbanks_1` | -763.39 | -758.92 | **-630.81** | -728.28 | `tv3_q25` |
| `building_train_2 / fairbanks_2` | -274.30 | -259.64 | -241.84 | **-235.90** | `tv3_q35` |
| `building_train_4 / fairbanks_4` | -64.12 | **-40.64** | -105.97 | -70.97 | `tv3_q50` |
| `building_train_5 / fairbanks_5` | -27.84 | **-28.63** | -44.20 | -35.43 | `tv3_q50` |
| `building_train_7 / fairbanks_7` | -114.74 | **-56.27** | -95.61 | -66.99 | `tv3_q50` |
| `building_train_8 / fairbanks_8` | -161.71 | -159.06 | -186.27 | **-138.63** | `tv3_q35` |
| `building_train_1 / phoenix_5` | -243.25 | -237.44 | **-129.38** | -175.62 | `tv3_q25` |
| `building_train_2 / phoenix_6` | -186.65 | -155.02 | **-138.00** | -141.29 | `tv3_q25` |
| `building_train_4 / phoenix_8` | -32.96 | **-28.31** | -42.72 | -35.96 | `tv3_q50` |
| `building_train_5 / phoenix_1` | -64.81 | **-47.99** | -84.85 | -67.80 | `tv3_q50` |
| `building_train_7 / phoenix_3` | -52.04 | **-49.44** | -56.06 | -52.68 | `tv3_q50` |
| `building_train_8 / phoenix_4` | -285.84 | -247.27 | -176.11 | **-169.06** | `tv3_q35` |
| `building_train_1 / singapore_8` | -73.34 | **-61.93** | -64.74 | -63.18 | `tv3_q50` |
| `building_train_2 / singapore_1` | -46.72 | **-49.46** | -52.63 | -53.55 | `tv3_q50` |
| `building_train_4 / singapore_3` | -77.92 | **-63.91** | -67.36 | -65.12 | `tv3_q50` |
| `building_train_5 / singapore_4` | -158.99 | -123.63 | **-59.91** | -105.42 | `tv3_q25` |
| `building_train_7 / singapore_6` | -61.50 | **-49.40** | -53.49 | -50.76 | `tv3_q50` |
| `building_train_8 / singapore_7` | -156.08 | **-86.20** | -100.72 | -96.40 | `tv3_q50` |

### Tổng theo trạm thời tiết (5 trạm)

| Trạm thời tiết | `pid_water` | `tv3_q50` | `tv3_q25` | `tv3_q35` | Tốt nhất (trong 3 `tv3_q`) |
| --- | ---: | ---: | ---: | ---: | --- |
| `atlanta` | -380.55 | **-309.19** | -428.48 | -345.08 | `tv3_q50` |
| `denver` | -414.21 | **-273.29** | -454.98 | -351.14 | `tv3_q50` |
| `fairbanks` | -1406.10 | -1303.16 | -1304.70 | **-1276.20** | `tv3_q35` |
| `phoenix` | -865.55 | -765.47 | **-627.12** | -642.41 | `tv3_q25` |
| `singapore` | -574.55 | -434.53 | **-398.85** | -434.43 | `tv3_q25` |

### Tổng theo tòa nhà (6 tòa nhà)

| Tòa nhà | `pid_water` | `tv3_q50` | `tv3_q25` | `tv3_q35` | Tốt nhất (trong 3 `tv3_q`) |
| --- | ---: | ---: | ---: | ---: | --- |
| `building_train_1` | -1174.22 | -1128.83 | **-974.97** | -1067.50 | `tv3_q25` |
| `building_train_2` | -643.78 | -558.99 | -559.91 | **-536.25** | `tv3_q35` |
| `building_train_4` | -329.76 | **-246.87** | -398.41 | -314.92 | `tv3_q50` |
| `building_train_5` | -435.10 | **-330.39** | -340.82 | -348.09 | `tv3_q50` |
| `building_train_7` | -363.16 | **-239.52** | -351.81 | -272.36 | `tv3_q50` |
| `building_train_8` | -694.94 | -581.04 | -588.21 | **-510.14** | `tv3_q35` |

### Tỷ lệ AHU chạy trung bình (%) trên 30 scenario

Tính từ trung bình các cột `ahu_run_cmds_*` trong `ahu_log.csv` ở 2016 bước:

- `tv3_q25`: **25.36%** (trung bình cộng trên 30 scenario; nếu gộp toàn bộ `342,720` giá trị `ahu_run_cmds_*` của cả 30 scenario là **24.61%**)
- `tv3_q35`: **29.48%** (trung bình cộng trên 30 scenario; nếu gộp toàn bộ `342,720` giá trị `ahu_run_cmds_*` của cả 30 scenario là **28.33%**)

### Tổng thời gian chạy

- Bước 0 (`tv3_q25`, `building_train_1 / denver_7`, `288` bước): `37.65` giây (`0.63` phút).
- Bước 1 (`tv3_q25` và `tv3_q35`, 30 lệnh, `2016` bước):
  - Tổng `Measure-Command` cả 30 lệnh: `17,905.71` giây (`298.43` phút / `4.97` giờ), trong đó lệnh 1 (`building_train_1 / atlanta_2`) ghi nhận `9,582.17` giây (`159.70` phút) vì máy tính vào trạng thái nghỉ giữa phiên chạy.
  - Tổng `Measure-Command` 29 lệnh còn lại (cặp 2–30, không tính cặp 1 có thời gian máy nghỉ): `8,323.54` giây (`138.73` phút / `2.31` giờ).

## Thành phần điểm phạt của tv3_q50 trên 30 scenario (2016 bước)

- **File đã đọc:**
  - Danh sách 30 cặp scenario gốc: `starter-kit/smart_buildings/training_set.yaml`
  - Kết quả từng scenario (`30` cặp × `2` policy = `60` file): `starter-kit/smart_buildings/results/<tòa nhà>/<thời tiết>/tv3_q50/summary.json` và `starter-kit/smart_buildings/results/<tòa nhà>/<thời tiết>/pid_water/summary.json`
- **Kiểm tra dữ liệu & độ khớp:**
  - Toàn bộ `30 / 30` scenario ở cả `tv3_q50` và `pid_water` đều có `total_steps = 2016` (không có scenario nào bị thiếu hoặc khác `2016`).
  - Sai lệch lớn nhất của tổng 3 thành phần so với `total_reward`: `0.000001` (`tv3_q50`) và `0.000000` (`pid_water`), đều nhỏ hơn ngưỡng `0.01`.
- **Công thức đã dùng:**
  - `Tiện nghi = 0.6 × total_normalized_productivity_regret`
  - `Năng lượng = -0.2 × total_normalized_energy_cost`
  - `Carbon = -0.2 × total_normalized_carbon_emission`
  - `Điểm tương đương leaderboard = trung bình(|total_reward / 2016|)` trên 30 scenario.

### 1. Tổng từng thành phần trên 30 scenario & điểm tương đương leaderboard (`2016` bước)

| Policy | Tổng `total_reward` | Tiện nghi (`0.6`) | Năng lượng (`-0.2`) | Carbon (`-0.2`) | Điểm tương đương leaderboard (`mean(\|total_reward / 2016\|)`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `tv3_q50` | **-3085.64** | -1733.82 (`56.19%`) | -719.67 (`23.32%`) | -632.16 (`20.49%`) | **0.051019** (`0.0510`) |
| `pid_water` | -3640.96 | -2226.08 (`61.14%`) | -770.49 (`21.16%`) | -644.39 (`17.70%`) | 0.060201 (`0.0602`) |

### 2. Top 10 scenario có điểm phạt lớn nhất của `tv3_q50` (`2016` bước)

- Tổng điểm phạt của 10 scenario này: **-2171.77 / -3085.64** (**70.38%** tổng điểm phạt của cả 30 scenario).
- Cơ cấu thành phần trong tổng 10 scenario này: Tiện nghi `-1030.36` (`47.44%`), Năng lượng `-581.57` (`26.78%`), Carbon `-559.85` (`25.78%`).

| Hạng | Scenario | `total_reward` | % của tổng 30 scenario | Tiện nghi (`0.6`) | Năng lượng (`-0.2`) | Carbon (`-0.2`) | Tỷ lệ Tiện nghi / Năng lượng / Carbon (%) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | `building_train_1 / fairbanks_1` | -758.92 | 24.60% | -232.55 | -204.19 | -322.17 | 30.64% / 26.91% / 42.45% |
| 2 | `building_train_2 / fairbanks_2` | -259.64 | 8.41% | -130.34 | -52.90 | -76.40 | 50.20% / 20.37% / 29.43% |
| 3 | `building_train_8 / phoenix_4` | -247.27 | 8.01% | -143.75 | -74.33 | -29.19 | 58.14% / 30.06% / 11.81% |
| 4 | `building_train_1 / phoenix_5` | -237.44 | 7.69% | -137.98 | -74.00 | -25.46 | 58.11% / 31.17% / 10.72% |
| 5 | `building_train_8 / fairbanks_8` | -159.06 | 5.15% | -65.96 | -33.97 | -59.13 | 41.47% / 21.36% / 37.18% |
| 6 | `building_train_2 / phoenix_6` | -155.02 | 5.02% | -95.16 | -45.15 | -14.72 | 61.38% / 29.12% / 9.49% |
| 7 | `building_train_5 / singapore_4` | -123.63 | 4.01% | -76.28 | -33.96 | -13.39 | 61.70% / 27.47% / 10.83% |
| 8 | `building_train_8 / singapore_7` | -86.20 | 2.79% | -54.60 | -23.49 | -8.11 | 63.35% / 27.24% / 9.41% |
| 9 | `building_train_5 / atlanta_6` | -80.68 | 2.61% | -52.61 | -21.07 | -7.01 | 65.20% / 26.11% / 8.69% |
| 10 | `building_train_4 / singapore_3` | -63.91 | 2.07% | -41.12 | -18.52 | -4.27 | 64.34% / 28.98% / 6.68% |
| **Tổng 10** | — | **-2171.77** | **70.38%** | **-1030.36** | **-581.57** | **-559.85** | **47.44% / 26.78% / 25.78%** |

### 3. Top 10 scenario có điểm phạt lớn nhất của `pid_water` (`2016` bước)

- Tổng điểm phạt của 10 scenario này: **-2447.03 / -3640.96** (**67.21%** tổng điểm phạt của cả 30 scenario).
- Cơ cấu thành phần trong tổng 10 scenario này: Tiện nghi `-1279.63` (`52.29%`), Năng lượng `-591.47` (`24.17%`), Carbon `-575.94` (`23.54%`).

| Hạng | Scenario | `total_reward` | % của tổng 30 scenario | Tiện nghi (`0.6`) | Năng lượng (`-0.2`) | Carbon (`-0.2`) | Tỷ lệ Tiện nghi / Năng lượng / Carbon (%) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | `building_train_1 / fairbanks_1` | -763.39 | 20.97% | -231.34 | -206.79 | -325.26 | 30.30% / 27.09% / 42.61% |
| 2 | `building_train_8 / phoenix_4` | -285.84 | 7.85% | -166.96 | -84.19 | -34.69 | 58.41% / 29.45% / 12.14% |
| 3 | `building_train_2 / fairbanks_2` | -274.30 | 7.53% | -173.75 | -40.26 | -60.29 | 63.34% / 14.68% / 21.98% |
| 4 | `building_train_1 / phoenix_5` | -243.25 | 6.68% | -138.79 | -77.45 | -27.01 | 57.06% / 31.84% / 11.10% |
| 5 | `building_train_2 / phoenix_6` | -186.65 | 5.13% | -112.59 | -54.75 | -19.31 | 60.32% / 29.33% / 10.34% |
| 6 | `building_train_8 / fairbanks_8` | -161.71 | 4.44% | -69.54 | -33.78 | -58.39 | 43.00% / 20.89% / 36.11% |
| 7 | `building_train_5 / singapore_4` | -158.99 | 4.37% | -97.32 | -43.19 | -18.48 | 61.21% / 27.17% / 11.62% |
| 8 | `building_train_8 / singapore_7` | -156.08 | 4.29% | -95.69 | -41.84 | -18.54 | 61.31% / 26.81% / 11.88% |
| 9 | `building_train_7 / fairbanks_7` | -114.74 | 3.15% | -103.38 | -4.37 | -6.99 | 90.10% / 3.81% / 6.09% |
| 10 | `building_train_7 / atlanta_8` | -102.09 | 2.80% | -90.27 | -4.83 | -6.99 | 88.42% / 4.73% / 6.84% |
| **Tổng 10** | — | **-2447.03** | **67.21%** | **-1279.63** | **-591.47** | **-575.94** | **52.29% / 24.17% / 23.54%** |

## tv1_rules trên 30 scenario (2016 bước)

- **Nguồn dữ liệu:**
  - `pid_water` và `tv3_q50` (cột `total_reward` ở `2016` bước): lấy từ bảng `"tv3_q50 trên 30 scenario (2016 bước)"` trong `docs/phan_tich_thua.md` (không chạy lại).
  - `tv1_rules`: chạy tuần tự 30 lệnh cho 30 cặp gốc trong `starter-kit/smart_buildings/training_set.yaml` ở `2016` bước (`--policies tv1_rules`), đối chiếu `total_steps = 2016` cho cả `30 / 30` scenario ở cả `tv1_rules` và `tv3_q50`.
- **Bước 0 (kiểm tra chạy được):** `tv1_rules` trên `building_train_1 / denver_7` (`288` bước) đạt reward `-0.05`, thời gian `38.98` giây (`0.65` phút).

### 1. Tổng kết 30 scenario (`2016` bước)

| Policy | Tổng 30 scenario | Chênh % so với `pid_water` | Số scenario thắng `pid_water` | Số scenario thắng `tv3_q50` |
| --- | ---: | ---: | ---: | ---: |
| `pid_water` | -3640.96 | 0.00% | — | — |
| `tv3_q50` | -3085.64 | +15.25% | 26 / 30 | — |
| `tv1_rules` | **-2630.10** | **+27.76%** | 19 / 30 | 14 / 30 |

- Chênh % tổng `tv1_rules` so với `tv3_q50`: **+14.76%** (`(-2630.10 - (-3085.64)) / |-3085.64| × 100%`).
- *(Ghi chú làm tròn: tổng giá trị gốc chưa làm tròn trong `summary.json` của `tv1_rules` là `-2630.12`, chênh so với `pid_water` là `+27.76%` và so với `tv3_q50` là `+14.76%`.)*

### 2. Bảng đủ 30 scenario (`2016` bước)

| Scenario | `pid_water` | `tv3_q50` | `tv1_rules` | `tv1_rules` so với `pid_water` (%) | `tv1_rules` so với `tv3_q50` (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `building_train_1 / atlanta_2` | -39.30 | -35.07 | **-11.27** | +71.32% | +67.86% |
| `building_train_2 / atlanta_3` | -40.18 | -37.21 | **-20.87** | +48.06% | +43.91% |
| `building_train_4 / atlanta_5` | -56.28 | -58.60 | **-55.65** | +1.12% | +5.03% |
| `building_train_5 / atlanta_6` | -96.48 | **-80.68** | -114.38 | -18.55% | -41.77% |
| `building_train_7 / atlanta_8` | -102.09 | **-54.36** | -61.77 | +39.49% | -13.63% |
| `building_train_8 / atlanta_1` | -46.22 | **-43.27** | -51.57 | -11.58% | -19.18% |
| `building_train_1 / denver_7` | -54.94 | -35.47 | **-14.25** | +74.06% | +59.83% |
| `building_train_2 / denver_8` | -95.93 | **-57.66** | -96.15 | -0.23% | -66.75% |
| `building_train_4 / denver_2` | -98.48 | -55.41 | **-50.86** | +48.35% | +8.21% |
| `building_train_5 / denver_3` | -86.98 | **-49.46** | -139.30 | -60.15% | -181.64% |
| `building_train_7 / denver_5` | -32.79 | -30.05 | **-29.19** | +10.98% | +2.86% |
| `building_train_8 / denver_6` | **-45.09** | -45.24 | -60.34 | -33.82% | -33.38% |
| `building_train_1 / fairbanks_1` | -763.39 | -758.92 | **-240.96** | +68.44% | +68.25% |
| `building_train_2 / fairbanks_2` | -274.30 | -259.64 | **-168.75** | +38.48% | +35.01% |
| `building_train_4 / fairbanks_4` | -64.12 | -40.64 | **-29.30** | +54.30% | +27.90% |
| `building_train_5 / fairbanks_5` | -27.84 | -28.63 | **-13.09** | +52.98% | +54.28% |
| `building_train_7 / fairbanks_7` | -114.74 | **-56.27** | -56.58 | +50.69% | -0.55% |
| `building_train_8 / fairbanks_8` | -161.71 | **-159.06** | -210.81 | -30.36% | -32.53% |
| `building_train_1 / phoenix_5` | -243.25 | -237.44 | **-182.14** | +25.12% | +23.29% |
| `building_train_2 / phoenix_6` | -186.65 | **-155.02** | -163.62 | +12.34% | -5.55% |
| `building_train_4 / phoenix_8` | -32.96 | -28.31 | **-20.70** | +37.20% | +26.88% |
| `building_train_5 / phoenix_1` | -64.81 | **-47.99** | -67.37 | -3.95% | -40.38% |
| `building_train_7 / phoenix_3` | -52.04 | **-49.44** | -71.68 | -37.74% | -44.98% |
| `building_train_8 / phoenix_4` | -285.84 | -247.27 | **-172.79** | +39.55% | +30.12% |
| `building_train_1 / singapore_8` | -73.34 | **-61.93** | -86.87 | -18.45% | -40.27% |
| `building_train_2 / singapore_1` | -46.72 | -49.46 | **-41.37** | +11.45% | +16.36% |
| `building_train_4 / singapore_3` | -77.92 | **-63.91** | -75.45 | +3.17% | -18.06% |
| `building_train_5 / singapore_4` | -158.99 | **-123.63** | -162.55 | -2.24% | -31.48% |
| `building_train_7 / singapore_6` | -61.50 | **-49.40** | -71.30 | -15.93% | -44.33% |
| `building_train_8 / singapore_7` | -156.08 | **-86.20** | -89.17 | +42.87% | -3.45% |

### 3. Tổng theo trạm thời tiết (5 trạm)

| Trạm thời tiết | `pid_water` | `tv3_q50` | `tv1_rules` | `tv1_rules` so với `pid_water` (%) | `tv1_rules` so với `tv3_q50` (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `atlanta` | -380.55 | **-309.19** | -315.51 | +17.09% | -2.04% |
| `denver` | -414.21 | **-273.29** | -390.09 | +5.82% | -42.74% |
| `fairbanks` | -1406.10 | -1303.16 | **-719.49** | +48.83% | +44.79% |
| `phoenix` | -865.55 | -765.47 | **-678.30** | +21.63% | +11.39% |
| `singapore` | -574.55 | **-434.53** | -526.71 | +8.33% | -21.21% |

### 4. Tổng theo tòa nhà (6 tòa nhà)

| Tòa nhà | `pid_water` | `tv3_q50` | `tv1_rules` | `tv1_rules` so với `pid_water` (%) | `tv1_rules` so với `tv3_q50` (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `building_train_1` | -1174.22 | -1128.83 | **-535.49** | +54.40% | +52.56% |
| `building_train_2` | -643.78 | -558.99 | **-490.76** | +23.77% | +12.21% |
| `building_train_4` | -329.76 | -246.87 | **-231.96** | +29.66% | +6.04% |
| `building_train_5` | -435.10 | **-330.39** | -496.69 | -14.16% | -50.33% |
| `building_train_7` | -363.16 | **-239.52** | -290.52 | +20.00% | -21.29% |
| `building_train_8` | -694.94 | **-581.04** | -584.68 | +15.87% | -0.63% |

### 5. Thành phần điểm phạt, tỷ lệ AHU chạy & điểm tương đương leaderboard (`tv1_rules` vs `tv3_q50`, 30 scenario)

Đọc từ `summary.json` và `ahu_log.csv` (`ahu_run_cmds_*`) của `tv1_rules` và `tv3_q50` trên cả 30 scenario ở `2016` bước (`Tiện nghi = 0.6 × total_normalized_productivity_regret`, `Năng lượng = -0.2 × total_normalized_energy_cost`, `Carbon = -0.2 × total_normalized_carbon_emission`):

| Policy | Tổng `total_reward` | Tiện nghi (`0.6`) | Năng lượng (`-0.2`) | Carbon (`-0.2`) | Tỷ lệ AHU chạy TB (30 scenario / gộp toàn bộ ô) | Điểm tương đương leaderboard (`mean(\|total_reward / 2016\|)`) |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| `tv1_rules` | **-2630.12** | -1528.50 (`58.12%`) | -619.36 (`23.55%`) | -482.25 (`18.34%`) | `59.73%` (`59.54%`) | **0.043487** (`0.0435`) |
| `tv3_q50` | -3085.64 | -1733.82 (`56.19%`) | -719.67 (`23.32%`) | -632.16 (`20.49%`) | `33.08%` (`31.92%`) | 0.051019 (`0.0510`) |

### 6. Tổng thời gian chạy

- Bước 0 (`tv1_rules`, `building_train_1 / denver_7`, `288` bước): `38.98` giây (`0.65` phút).
- Bước 1 (`tv1_rules`, 30 lệnh, `2016` bước):
  - Tổng `Measure-Command` cả 30 lệnh: `7,272.21` giây (`121.20` phút / `2.02` giờ), trong đó lệnh 8 (`building_train_2 / fairbanks_2`) ghi nhận `3,459.44` giây (`57.66` phút) do máy tính vào trạng thái nghỉ giữa phiên chạy.
  - Tổng `Measure-Command` 29 lệnh còn lại (không tính lệnh 8 có thời gian máy nghỉ): `3,812.77` giây (`63.55` phút / `1.06` giờ).
