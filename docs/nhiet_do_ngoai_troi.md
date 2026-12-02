# Nhiệt độ ngoài trời trên 30 scenario tập huấn

## 1. Cấu trúc dữ liệu thời tiết

### File YAML thời tiết (`starter-kit/smart_buildings/weather/fairbanks_1.yaml`)

File chứa 4 khóa cấp 1:
- `name`: tên preset thời tiết (`fairbanks_1`)
- `weather_csv`: đường dẫn tương đối tới file CSV trạm (`csv/fairbanks.csv`)
- `convection_coefficient`: hệ số đối lưu không khí (`8.8`)
- `start_timestamp`: mốc bắt đầu cửa sổ mô phỏng (`2023-01-01 06:00`, múi giờ UTC; mỗi episode kéo dài 30 ngày = 720 giờ liên tiếp `[start_timestamp, start_timestamp + 30 days)`)

### File CSV trạm (`starter-kit/smart_buildings/weather/csv/fairbanks.csv`, 5 dòng đầu)

```csv
,Time,StationName,Location,TempC,DewPointC,WindspeedKmph,Humidity,TempF
0,20230101-0000,Fairbanks.Intl.AP,"Fairbanks.Intl.AP, USA",-10.0,-12.8,9.360000000000001,78.0,14.0
1,20230101-0100,Fairbanks.Intl.AP,"Fairbanks.Intl.AP, USA",-5.6,-8.3,14.76,79.0,21.92
2,20230101-0200,Fairbanks.Intl.AP,"Fairbanks.Intl.AP, USA",-5.6,-8.3,14.76,79.0,21.92
3,20230101-0300,Fairbanks.Intl.AP,"Fairbanks.Intl.AP, USA",-3.3,-7.8,9.360000000000001,68.0,26.060000000000002
```

Các cột của file CSV:
- Cột chỉ số không tên (`Unnamed: 0`, số thứ tự giờ từ `0` đến `8759`)
- `Time`: thời gian theo định dạng `%Y%m%d-%H%M` (UTC, bước 1 giờ)
- `StationName`: tên trạm
- `Location`: địa điểm trạm
- `TempC`: nhiệt độ ngoài trời theo độ C (°C)
- `DewPointC`: điểm sương (°C)
- `WindspeedKmph`: tốc độ gió (km/h)
- `Humidity`: độ ẩm tương đối (%)
- `TempF`: nhiệt độ ngoài trời theo độ F (°F; đây là cột được `ReplayWeatherController` đọc trong mô phỏng; kiểm tra trên cả 5 file CSV trạm cho thấy `TempC` khớp `(TempF - 32) × 5 / 9` với sai số tối đa `7.11e-15`)

---

## 2. Nguồn file đã đọc và công thức tính

- **Danh sách 30 scenario:** `starter-kit/smart_buildings/training_set.yaml`
- **Cửa sổ thời gian từng scenario:** `starter-kit/smart_buildings/weather/<thời tiết>.yaml` (30 file)
- **Chuỗi nhiệt độ theo giờ:** `starter-kit/smart_buildings/weather/csv/{atlanta,denver,fairbanks,phoenix,singapore}.csv` (mỗi cửa sổ 30 ngày gồm đúng `720` hàng có `Time ∈ [start_timestamp, start_timestamp + 30 ngày)`)
- **Kết quả reward 8640 bước (`pid_water` và `tv3_worst`):** 5 file `results_logs/kaggle_8640_phan0_atlanta.csv`, `kaggle_8640_phan1_denver.csv`, `kaggle_8640_phan2_fairbanks.csv`, `kaggle_8640_phan3_phoenix.csv`, `kaggle_8640_phan4_singapore.csv`

**Công thức đã dùng:**
- Quy đổi độ C từ `TempF`: `T_C = (TempF - 32) × 5 / 9` (khớp `TempC` trong CSV)
- Tỷ lệ giờ dưới ngưỡng `θ` (°C): `(số hàng có T_C < θ) / 720 × 100%`
- Chênh % 8640 bước của `tv3_worst` so với `pid_water`: `(tv3_worst - pid_water) / |pid_water| × 100%` (dương nghĩa là `tv3_worst` gần 0 hơn, tức tốt hơn)
- Hệ số tương quan Pearson: `r(X, Y) = Σ((x_i - x̄)(y_i - ȳ)) / sqrt(Σ(x_i - x̄)² × Σ(y_i - ȳ)²)` tính trên `n = 30` scenario (giá trị chưa làm tròn)

---

## 3. Thống kê nhiệt độ ngoài trời và chênh % 8640 bước (sắp theo nhiệt độ trung bình tăng dần)

| Tòa nhà | Thời tiết | Trạm | Nhiệt độ TB (°C) | Nhỏ nhất (°C) | Lớn nhất (°C) | % giờ < -6.8°C | % giờ < 5°C | Chênh % 8640 (`tv3_worst` vs `pid_water`) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `building_train_1` | `fairbanks_1` | `fairbanks` | -21.41 | -42.00 | 1.10 | 88.19% | 100.00% | +2.00% |
| `building_train_8` | `fairbanks_8` | `fairbanks` | -10.63 | -23.90 | 2.20 | 73.89% | 100.00% | -40.69% |
| `building_train_2` | `fairbanks_2` | `fairbanks` | -8.18 | -25.60 | 4.40 | 55.42% | 100.00% | -10.49% |
| `building_train_4` | `denver_2` | `denver` | 5.04 | -10.60 | 20.00 | 1.81% | 55.14% | +41.10% |
| `building_train_2` | `denver_8` | `denver` | 6.09 | -12.80 | 26.70 | 1.94% | 49.58% | +30.00% |
| `building_train_7` | `fairbanks_7` | `fairbanks` | 6.40 | -2.80 | 16.70 | 0.00% | 37.50% | +16.29% |
| `building_train_8` | `atlanta_1` | `atlanta` | 9.58 | -1.70 | 22.20 | 0.00% | 22.36% | -37.35% |
| `building_train_7` | `atlanta_8` | `atlanta` | 9.66 | -3.30 | 22.20 | 0.00% | 16.25% | +25.84% |
| `building_train_5` | `denver_3` | `denver` | 11.50 | -2.80 | 28.90 | 0.00% | 22.36% | +23.78% |
| `building_train_4` | `fairbanks_4` | `fairbanks` | 12.48 | 1.60 | 22.80 | 0.00% | 5.56% | +72.11% |
| `building_train_1` | `denver_7` | `denver` | 12.94 | 0.20 | 28.30 | 0.00% | 6.11% | +73.01% |
| `building_train_5` | `phoenix_1` | `phoenix` | 13.92 | 0.40 | 26.10 | 0.00% | 6.11% | +42.28% |
| `building_train_4` | `phoenix_8` | `phoenix` | 14.40 | 2.50 | 27.80 | 0.00% | 2.92% | +66.23% |
| `building_train_1` | `atlanta_2` | `atlanta` | 14.51 | -3.90 | 29.40 | 0.00% | 12.92% | +26.33% |
| `building_train_5` | `fairbanks_5` | `fairbanks` | 18.91 | 10.60 | 28.90 | 0.00% | 0.00% | +56.88% |
| `building_train_2` | `atlanta_3` | `atlanta` | 20.81 | 8.00 | 30.60 | 0.00% | 0.00% | +35.42% |
| `building_train_8` | `denver_6` | `denver` | 22.10 | 10.60 | 36.10 | 0.00% | 0.00% | -39.57% |
| `building_train_7` | `denver_5` | `denver` | 24.18 | 12.80 | 37.20 | 0.00% | 0.00% | -31.88% |
| `building_train_5` | `atlanta_6` | `atlanta` | 25.44 | 13.30 | 33.90 | 0.00% | 0.00% | -69.16% |
| `building_train_1` | `singapore_8` | `singapore` | 26.90 | 23.00 | 33.10 | 0.00% | 0.00% | -4.22% |
| `building_train_7` | `phoenix_3` | `phoenix` | 26.99 | 15.00 | 39.40 | 0.00% | 0.00% | -37.68% |
| `building_train_4` | `atlanta_5` | `atlanta` | 26.99 | 20.00 | 35.00 | 0.00% | 0.00% | -26.72% |
| `building_train_2` | `singapore_1` | `singapore` | 27.33 | 23.50 | 33.00 | 0.00% | 0.00% | -6.04% |
| `building_train_8` | `singapore_7` | `singapore` | 27.52 | 24.00 | 33.00 | 0.00% | 0.00% | +0.79% |
| `building_train_7` | `singapore_6` | `singapore` | 28.12 | 23.00 | 33.00 | 0.00% | 0.00% | -48.23% |
| `building_train_4` | `singapore_3` | `singapore` | 28.60 | 23.00 | 33.70 | 0.00% | 0.00% | -20.49% |
| `building_train_5` | `singapore_4` | `singapore` | 28.73 | 23.10 | 33.70 | 0.00% | 0.00% | -12.89% |
| `building_train_2` | `phoenix_6` | `phoenix` | 33.15 | 23.90 | 42.80 | 0.00% | 0.00% | -12.67% |
| `building_train_8` | `phoenix_4` | `phoenix` | 34.37 | 23.30 | 43.30 | 0.00% | 0.00% | +8.39% |
| `building_train_1` | `phoenix_5` | `phoenix` | 36.82 | 25.00 | 46.10 | 0.00% | 0.00% | +7.57% |

---

## 4. Hệ số tương quan Pearson (30 scenario)

- Giữa `Nhiệt độ TB (°C)` và `Chênh % 8640`: **`-0.204093`**
- Giữa `% giờ < 5°C` và `Chênh % 8640`: **`-0.032547`**
