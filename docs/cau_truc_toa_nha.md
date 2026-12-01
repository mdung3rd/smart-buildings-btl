# Cấu trúc 6 tòa nhà tập huấn (`building_train_1, 2, 4, 5, 7, 8`)

Tài liệu tổng hợp thông số đọc trực tiếp từ `starter-kit/smart_buildings/buildings/*.yaml` và `starter-kit/smart_buildings/training_scenarios/<tòa nhà>/atlanta_<n>/{config.yaml, config.gin, floor_plan.npy}` (không suy đoán nguyên nhân).

---

## 1. Danh sách khóa cấp 1 và cấp 2 của `building_train_1.yaml`

Đọc từ `starter-kit/smart_buildings/buildings/building_train_1.yaml`:

- `name` *(cấp 1)*
- `seed` *(cấp 1)*
- `floor_plan` *(cấp 1)*:
  - `width`
  - `height`
  - `num_floors`
  - `min_room_size`
  - `max_room_size`
  - `building_shape`
  - `shape_ratio`
  - `composite_coverage`
  - `composite_style`
- `ahu` *(cấp 1)*:
  - `num_ahus`
  - `max_zones_per_ahu`
- `simulation` *(cấp 1)*:
  - `start_timestamp`
  - `num_days_in_episode`
  - `occupants_per_zone`
- `materials` *(cấp 1)*:
  - `exterior_cv_conductivity`
  - `exterior_cv_density`
  - `interior_mass_cv_density`
  - `interior_wall_cv_conductivity`
  - `interior_wall_cv_density`
  - `exterior_cv_heat_capacity`

*(Ghi chú: các file `buildings/*.yaml` không ghi trực tiếp tổng số vùng và diện tích trung bình mỗi vùng; số vùng thực tế nằm trong `ahu_N_rooms` của `config.gin`, còn diện tích sàn trong nhà tính từ số ô `0.0` trong `floor_plan.npy` nhân `0.04 m²/ô` theo `control_volume_cm = 20` trong `config.gin`.)*

---

## 2. Bảng chi tiết từng tòa nhà

### 2a. Thông số mặt bằng, AHU, số vùng và diện tích

Các thông số dùng chung trên cả 6 tòa: `building_shape = composite`, `composite_style = architectural`, `max_zones_per_ahu = 10`, `control_volume_cm = 20` (1 ô = 0.2 m × 0.2 m = 0.04 m²), `floor_height_cm = 300.0`, `ahu.max_air_flow_rate = 20.0`, `vav_max_air_flowrate = 2.0`, `vav_reheat_water_flowrate = 0.108`.

| Tòa nhà | Scenario đọc (`atlanta_*`) | `width` | `height` | `num_floors` | `min_room_size` | `max_room_size` | `composite_coverage` | `shape_ratio` | `num_ahus` (YAML & GIN) | Số vùng thực tế (GIN) | Phân bố vùng theo AHU (GIN) | `occupants_per_zone` | Số ô sàn (`floor_plan.npy == 0`) | Tổng diện tích sàn (m²) | Diện tích TB / vùng (m²) | `max_electricity_rate` (W) | `max_natural_gas_rate` (W) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `building_train_1` | `atlanta_2` | 373 | 188 | 3 | 33 | 48 | 0.7310 | 0.3414 | 4 | 39 | `[10, 10, 9, 10]` | 2 | 141779 | 5671.16 | 145.41 | 320000.0 | 820000.0 |
| `building_train_2` | `atlanta_3` | 420 | 301 | 2 | 27 | 39 | 0.8022 | 0.2942 | 9 | 85 | `[6, 9, 10, 10, 10, 10, 10, 10, 10]` | 2 | 230977 | 9239.08 | 108.70 | 720000.0 | 1845000.0 |
| `building_train_4` | `atlanta_5` | 430 | 211 | 3 | 35 | 51 | 0.7751 | 0.3525 | 6 | 54 | `[6, 10, 9, 9, 10, 10]` | 1 | 197523 | 7900.92 | 146.31 | 480000.0 | 1230000.0 |
| `building_train_5` | `atlanta_6` | 340 | 199 | 4 | 25 | 36 | 0.6680 | 0.3375 | 8 | 79 | `[9, 10, 10, 10, 10, 10, 10, 10]` | 2 | 173736 | 6949.44 | 87.97 | 640000.0 | 1640000.0 |
| `building_train_7` | `atlanta_8` | 325 | 218 | 2 | 25 | 36 | 0.6670 | 0.3646 | 4 | 36 | `[7, 10, 10, 9]` | 1 | 87070 | 3482.80 | 96.74 | 320000.0 | 820000.0 |
| `building_train_8` | `atlanta_1` | 318 | 198 | 2 | 27 | 39 | 0.6513 | 0.3840 | 3 | 30 | `[10, 10, 10]` | 2 | 77127 | 3085.08 | 102.84 | 240000.0 | 615000.0 |

### 2b. Thông số vỏ công trình và vật liệu (`materials` và `config.gin`)

Các thông số vật liệu dùng chung trong `config.yaml` / `config.gin` của cả 6 tòa (`construction: medium_concrete`): `interior_cv_conductivity = 50.0`, `interior_cv_density = 1.2`, `interior_cv_heat_capacity = 1005.0`, `interior_mass_cv_conductivity = 15.0`, `interior_mass_cv_heat_capacity = 1000.0`, `interior_wall_cv_heat_capacity = 900.0`.

| Tòa nhà | `exterior_cv_conductivity` | `exterior_cv_density` | `exterior_cv_heat_capacity` | `interior_mass_cv_density` | `interior_wall_cv_conductivity` | `interior_wall_cv_density` | `effective facade U` (`config.gin`, W/m²K) | `envelope capacity` (`config.gin`, MJ/m³K) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `building_train_1` | 0.2119 | 1967.2446 | 951.3387 | 32.2919 | 0.5362 | 414.9743 | 1.30 | 1.87 |
| `building_train_2` | 0.3385 | 577.6431 | 905.5571 | 14.3595 | 0.5149 | 179.5965 | 1.68 | 0.52 |
| `building_train_4` | 0.1820 | 474.8436 | 896.9743 | 23.3826 | 0.4635 | 484.1102 | 1.18 | 0.43 |
| `building_train_5` | 0.3041 | 1187.2131 | 866.0221 | 28.0107 | 0.4974 | 643.0546 | 1.59 | 1.03 |
| `building_train_7` | 0.5479 | 414.8160 | 972.1497 | 35.6803 | 0.4775 | 155.0786 | 2.08 | 0.40 |
| `building_train_8` | 0.2703 | 1138.8883 | 842.5389 | 11.4679 | 0.5807 | 336.4363 | 1.49 | 0.96 |

---

## 3. Bảng tổng hợp cuối cùng (sắp theo mức chênh % giảm dần, in đậm min & max từng cột số)

Chênh % là mức cải thiện của `tv3_worst` so với `pid_water` trên tổng 5 trạm ở 8640 bước (dương nghĩa là `tv3_worst` gần 0 hơn). Giá trị nhỏ nhất và lớn nhất của mỗi cột số được **in đậm**.

| Tòa nhà | Chênh % (8640) | `width` | `height` | `num_floors` | `min_room_size` | `max_room_size` | `composite_coverage` | `shape_ratio` | `num_ahus` | Số vùng | TB vùng / AHU | `occupants_per_zone` | Tổng DT (m²) | DT TB / vùng (m²) | `ext_k` | `ext_rho` | `ext_cp` | `int_mass_rho` | `int_wall_k` | `int_wall_rho` | `facade U` (W/m²K) | `envelope cap` (MJ/m³K) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `building_train_4` | **+28.00%** | **430** | 211 | 3 | **35** | **51** | 0.7751 | 0.3525 | 6 | 54 | **9.00** | **1** | 7900.92 | **146.31** | **0.1820** | 474.8436 | 896.9743 | 23.3826 | **0.4635** | 484.1102 | **1.18** | 0.43 |
| `building_train_1` | +8.46% | 373 | **188** | 3 | 33 | 48 | 0.7310 | 0.3414 | 4 | 39 | 9.75 | **2** | 5671.16 | 145.41 | 0.2119 | **1967.2446** | 951.3387 | 32.2919 | 0.5362 | 414.9743 | 1.30 | **1.87** |
| `building_train_5` | +1.13% | 340 | 199 | **4** | **25** | **36** | 0.6680 | 0.3375 | 8 | 79 | 9.88 | **2** | 6949.44 | **87.97** | 0.3041 | 1187.2131 | 866.0221 | 28.0107 | 0.4974 | **643.0546** | 1.59 | 1.03 |
| `building_train_2` | -0.10% | 420 | **301** | **2** | 27 | 39 | **0.8022** | **0.2942** | **9** | **85** | 9.44 | **2** | **9239.08** | 108.70 | 0.3385 | 577.6431 | 905.5571 | 14.3595 | 0.5149 | 179.5965 | 1.68 | 0.52 |
| `building_train_7` | -11.01% | 325 | 218 | **2** | **25** | **36** | 0.6670 | 0.3646 | 4 | 36 | **9.00** | **1** | 3482.80 | 96.74 | **0.5479** | **414.8160** | **972.1497** | **35.6803** | 0.4775 | **155.0786** | **2.08** | **0.40** |
| `building_train_8` | **-13.64%** | **318** | 198 | **2** | 27 | 39 | **0.6513** | **0.3840** | **3** | **30** | **10.00** | **2** | **3085.08** | 102.84 | 0.2703 | 1138.8883 | **842.5389** | **11.4679** | **0.5807** | 336.4363 | 1.49 | 0.96 |
