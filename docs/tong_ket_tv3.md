# Tổng kết đóng góp nhánh TV3 — Smart Buildings (NeurIPS 2026)

- **Thành viên:** TV3 — Bùi Mạnh Dũng (`mdung3rd`, nhánh git `tv3`)
- **Đội Kaggle:** `INT3405E2_GoodTeam`
- **Ngày cập nhật cuối:** 14/12/2026
- **Kết quả Public LB tốt nhất nhánh TV3 (& cao nhất toàn đội):** **`TV3NeuralV6 - Version 1` — Public LB `0,01137`** (giảm **84,66%** so với mốc `pid_water` `0,07414` và **+1,39%** so với `TV3NeuralV5-CMA-ES` `0,01153`, qua **12 bước cải tiến đơn điệu liên tiếp**, 100% tự thiết kế trên nền `PIDWaterResetPolicy`).
- **Kiểm chứng 4 cổng offline của `TV3NeuralV6` (`2.016` bước):** **+1,52% Dev**, **+0,41% Holdout (0 thua)**, **+1,84% `building_0700` unseen**, và **+5,72% thời tiết cực hạn `minneapolis` (0 thua)** — khớp sát mức tăng thực tế **+1,39%** trên Kaggle Public LB.
- **Tổng thời gian chạy Kaggle đã ghi log (`results_logs/runtime_log.csv`):** **`54,90 giờ` CPU** (vượt chỉ tiêu 40 giờ/người; chưa kể các phiên Commit submit ngắn ~0,22h/lần).

---

## 1. Tóm tắt bài toán & thách thức cốt lõi

- **Bài toán:** Thiết kế **một policy điều khiển HVAC duy nhất** cho các tòa nhà thương mại chưa từng thấy (số tầng, số AHU, số vùng VAV và thời tiết thay đổi tự do). Mỗi episode dài 30 ngày = 8.640 bước (5 phút/bước).
- **Hàm thưởng mỗi bước ($\le 0$, càng gần 0 càng tốt):**
  $$\text{reward} = 0{,}6 \cdot \text{productivity\_regret} - 0{,}2 \cdot \text{energy\_cost} - 0{,}2 \cdot \text{carbon\_emission}$$
- **Thước đo Leaderboard (càng thấp càng tốt):** trung bình trên các scenario ẩn của $|\text{mean}(\text{reward})|$.
- **Ba thách thức kỹ thuật chính mà TV3 đã phát hiện từ dữ liệu mô phỏng:**
  1. **Dao động nhiệt độ do bộ điều khiển P thuần:** `pid_water` mở full damper ở sai số 2 K làm nhiệt độ vùng dao động 2–4 K liên tục, khiến phạt tiện nghi chiếm phần lớn tổn thất.
  2. **Phân bố lỗi cực lệch & bẫy tổng quát hóa:** 1 scenario cực lạnh (`building_train_1/fairbanks_1`) chiếm ~24% tổng phạt của 30 scenario; một cải tiến nhỏ trên 30 tòa gốc (`tv3_q50`, +15,3%) có thể mất hoàn toàn lợi thế khi sang 8 tòa tự sinh lớn hơn (`+1,8%`).
  3. **Bất biến kích thước không gian trạng thái/hành động:** Số vùng VAV (22–106) và số AHU (3–11) thay đổi theo từng tòa ⇒ mọi thành phần học máy phải **dùng chung trọng số theo từng vùng/AHU**, không được phụ thuộc kích thước vector cố định.

---

## 2. Hành trình 10 bước tiến bộ đơn điệu trên Public Leaderboard

| # | Bài nộp (`mdung3rd`) | Nâng cấp kỹ thuật chính | Public Score | So với bước trước | So với `pid_water` |
|---|---|---|---:|---:|---:|
| 1 | `pid_water` | Mốc baseline starter-kit (Apache-2.0) | 0,07414 | — | — |
| 2 | `tv3-pidwater-worstzone` | Bật `USE_WORST_ZONE = True` | 0,06867 | +7,4% | +7,4% |
| 3 | `tv3_q50 - Version 8` | Tổng hợp AHU bằng trung vị phân vị 50% | 0,06577 | +4,2% | +11,3% |
| 4 | `TV3ZonePIv2 - Version 2` | Per-Zone PI + Economic Target + Weekend Setback + Cooling Hold + OAT Kelvin | 0,01771 | **+73,1%** | +76,1% |
| 5 | `TV3ZonePICMAES - Version 1` | Tối ưu đồng thời 8 tham số bằng **CMA-ES** (vòng 1) | 0,01597 | **+9,8%** | +78,5% |
| 6 | `TV3ZonePIv3 - Version 2` | Bật `USE_SENSOR_BAND` + Deep Setback (đêm -8K / cuối tuần -15K) + Precond 2h | 0,01466 | **+8,2%** | +80,2% |
| 7 | `TV3ZonePIv3CMAES - Version 1` | Tối ưu đồng thời 10 tham số bằng **CMA-ES** (vòng 2, 6 Dev + 6 Holdout) | 0,01401 | **+4,4%** | +81,1% |
| 8 | `TV3NeuralLiteBest - Version 2` | + **Residual Neural Policy 8 trọng số dùng chung AHU** (học bằng CMA-ES) | 0,01381 | **+1,4%** | +81,4% |
| **9** | **`TV3NeuralV4 - Version 2`** | **+ Sửa bơm/quạt ngoài giờ & chống xung đột AHU hỗn tải** | **0,01309** | **+5,2%** | **+82,3%** |
| **10** | `TV3NeuralV5 - Version 2` | + 6 cải tiến vật lý (tắt ngoài giờ, precond bất đối xứng, gió lạnh 285K, sửa economizer, bơm 5–16 bar, biên 0,15K) | 0,01191 | **+9,0%** | +83,9% |
| **11** | **`TV3NeuralV5-CMA-ES - Version 2`** | **+ CMA-ES vòng 3 tinh chỉnh đồng thời 10 tham số trên nền `TV3NeuralV5` (Dev +3,93% 6/6, Holdout +2,49% 6/6)** | **0,01153** | **+3,2%** | **+84,4%** |
| **12** | **`TV3NeuralV6 - Version 1`** | **+ Tự hiệu chỉnh cắt ngày nghỉ lễ (`_occ_night_min`) & chốt trễ precond dưới `0°C` (`oat_k < 273,15 K`)** | **0,01137** | **+1,4%** | **+84,7%** |

---

## 3. Kiến trúc hệ thống cuối cùng (`TV3NeuralV5`)

Toàn bộ mã nguồn nằm trong `starter-kit/smart_buildings/baselines/tv3_policy.py` và notebook độc lập `notebooks/tv3_neural_v5_submit.ipynb`, gồm **5 tầng** kế thừa từ `PIDWaterResetPolicy`:

1. **Tầng điều khiển theo từng vùng (Per-Zone PI + Economic Target):**
   - Mỗi VAV chạy vòng PI riêng ($u = K_p e + K_i \int e$, tích phân có điều kiện chống wind-up) với $K_p = 0{,}12377$, $K_i = 0{,}00847$.
   - Mục tiêu nhiệt độ từng vùng tự dịch chuyển về biên tiết kiệm năng lượng dựa trên trung bình trượt EMA 1 ngày của $u$ (`ZONE_SHIFT_K = 1,1`, giữ biên an toàn `ZONE_MARGIN_K = 0,57278 K`).
   - Đọc đúng dải cảm biến `USE_SENSOR_BAND = True` trong giờ có người; dùng `comfort_temp_window` khi khởi động trước 2 giờ (`PRECOND_HOURS = 2`).
2. **Tầng tối ưu hóa học máy đa tham số (CMA-ES thuần NumPy, 2 vòng):**
   - Tự cài đặt thuật toán tiến hóa **CMA-ES** (Hansen 2016) bằng NumPy thuần, tối ưu trực tiếp theo reward simulator trên tập Dev và kiểm chứng mù trên tập Holdout tách biệt.
   - **Phát hiện vật lý nổi bật của CMA-ES vòng 2:** tự động đưa `PRESSURE_BOOST_GAIN` về `0,0` (giữ áp suất quạt ở sàn 200 Pa khi ổn định), tối ưu setback đêm ngày thường `5,08 K` và cuối tuần `18,0 K`, giảm `WATER_REHEAT_GAIN` từ `2,06 → 1,26` để tiết kiệm gas/carbon.
3. **Tầng Residual Neural Policy dùng chung cho mọi AHU (8 trọng số):**
   - Khởi tạo ở $W = 0$ trùng khít tuyệt đối (`max_diff = 0,0`) với `TV3ZonePIv3CMAES` (`0,01401`).
   - Đầu vào 4 đặc trưng vật lý chuẩn hóa của từng AHU: `[mean_u, max_heat_exc/5, max_cool_exc/5, (oat_k - 290)/20]`.
   - Đầu ra 2 điều chỉnh phi tuyến (`tanh`) cho **nhiệt độ gió cấp (`du_ahu`)** và **áp suất quạt (`p_cmd`)**:
     - Trọng số học được `-0,30237` trên nhiệt độ ngoài trời tự hạ gió cấp khi trời nóng và nâng khi trời lạnh.
     - Trọng số `+0,14446` trên độ lệch lạnh tệ nhất chỉ tăng áp suất quạt khi có vùng tụt sâu ngoài dải tiện nghi.
4. **Tầng xử lý ngoài giờ & chống xung đột AHU hỗn tải (`TV3NeuralV4` → `TV3NeuralV5`):**
   - Giảm 50% độ mở damper (`MIXED_DAMPER_SCALE = 0,50`) cho vùng có nhu cầu ngược chiều với nhiệt gió cấp AHU (`u_ahu`), tránh lãng phí năng lượng đối kháng.
5. **Tầng tối ưu nhiệt động lực học trực tiếp từ phương trình simulator (`TV3NeuralV5`):**
   - **Tắt hoàn toàn HVAC ngoài giờ** (đêm & cuối tuần khi `occupancy = 0`, triệt tiêu điện chạy đêm không có lợi ích tiện nghi ở khí hậu nóng).
   - **Preconditioning bất đối xứng theo tải:** chỉ hoãn sưởi buổi sáng theo công thức `lead_h = min(2, max_heat_gap / 5,0 + 0,15)` hướng tới `lo + 0,15 K`; giữ làm mát sớm buổi sáng (tận dụng giá điện 16¢/kWh lúc 4–6h và nhiệt dung sàn bê tông).
   - **Gió cấp lạnh sâu 285 K (`u_ahu = -1,0`) khi làm mát trời nóng (`oat_k > mean_zone_t`)** để giảm lưu lượng gió nóng ngoài trời (30% sàn gió tươi) hút vào; và chốt `u_ahu = +1,0` khi thuần sưởi để chiller không bao giờ bật nhầm.
   - **Sửa lỗi trần 294 K của economizer (`_econ_recirc_v5`):** cho phép gió mát ngoài trời miễn phí trộn thẳng xuống tới nhiệt độ gió cấp mục tiêu `target` bất cứ khi nào `inside > target`.
   - **Điều chỉnh áp suất bơm nước nóng 5–16 bar theo tải sưởi cực đại** (`WATER_DP_MIN_BAR = 5,0`, `WATER_DP_SPAN_BAR = 11,0`) thay vì ép cứng `20 bar`, giảm mạnh công suất bơm ($\propto dP^{1{,}5}$).
   - **Ôm sát biên tiện nghi miễn phí hơn:** `ZONE_MARGIN_K = 0,15 K`, `ZONE_SHIFT_K = 1,45 K`.

---

## 4. Quy trình thực nghiệm & bằng chứng chống Overfit

| Thí nghiệm (2016 bước) | Kết quả Dev | Kết quả Holdout / Tòa tự sinh | Quyết định |
|---|---:|---:|---|
| `TV3ZonePI` vs `tv3_q50` | **+75,1%** (5/5) | **+56,6%** trên 6 tòa tự sinh (6/6) | **Chấp nhận** (khắc phục sụp đổ của `q50`) |
| `TV3ZonePICMAES` (8 tham số) vs `TV3ZonePIv2` | **+6,49%** (4/5) | **+2,39%** Holdout (3/5) · **+11,4%** trên 6 tòa tự sinh | **Chấp nhận** → Public LB `0,01771 → 0,01597` |
| `TV3ZonePIv3CMAES` (10 tham số) vs `TV3ZonePIv3` | **+8,63%** (6/6) | **+5,83%** Holdout (5/6) · **+14,7%** trên 3 tòa tự sinh | **Chấp nhận** → Public LB `0,01466 → 0,01401` |
| `TV3NeuralPI` (**26 trọng số** / 4 Dev) vs `zpi3_cmaes` | +2,76% (2/4) | **-2,84%** Holdout (1/6 — **overfit**) | **Loại bỏ tại cổng Holdout** (không nộp) |
| `TV3NeuralLiteBest` (**8 trọng số** / 8 Dev) vs `zpi3_cmaes` | **+0,58%** (4/8) | **+0,66%** Holdout (**5/6 thắng**) | **Chấp nhận** → Public LB `0,01401 → 0,01381` |
| `TV3NeuralV4` vs `TV3NeuralLiteBest` | **+1,03%** (5/5) | **+0,5%** trên `0700/fairbanks_1` (**6/6 thắng, 0 thua**) | **Chấp nhận** → Public LB `0,01381 → 0,01309` |
| `TV3NeuralV5` vs `TV3NeuralV4` | **+9,95%** (5/5 khí hậu, 1.008b) | **+5,89%** trên 8 Holdout/tòa lớn/`0700` (**7/8 thắng**, 2.016b) | **Chấp nhận** → Public LB `0,01309 → 0,01191` |
| `TV3NeuralV6` vs `TV3NeuralV5CMAES` (`0,01153`) | **+1,52%** (`0,01472 → 0,01450`, 6 Dev) | **+0,41%** Hold (`0` thua) · **+1,84%** `0700` (`+2,38%` Fairbanks) · **+5,72%** Minneapolis (`+8,34%` & `+1,12%`) | **Chấp nhận** → Public LB `0,01153 → 0,01137` |

> **Bài học tổng quát hóa khi audit trên `building_0700` unseen (`U=2,06 W/m²K`, 1089×487 lưới):** các phương án thắng trên `building_train_*` nhưng **bị loại bỏ thẳng** nhờ kiểm tra unseen:
> - Bỏ `p_boost` (`no_pboost`): thắng `+0,62%` trên tòa nhỏ nhưng **sập `-13,00%`** trên `building_0700/fairbanks_1`.
> - Kẹp tích phân vùng khi nóng (`warm_cool_aw`): gây **sập `-21,46%`** trên `building_0700/singapore_8` (`prod` xấu gấp 5,7 lần).
> - Chỉ giữ 2 cơ chế thuần vật lý: (1) tự hiệu chỉnh `_occ_night_min` từ `num_occupants` (0 misfire trên 1.075 ngày làm việc, bắt 59 ngày lễ = 5,2% ngày thường) và (2) `precond_latch` giới hạn dưới `273,15 K` (`0°C`) để xóa lỗ tại `denver_3`/`atlanta`/`phoenix_1`.

---

## 5. Tổng hợp thời gian chạy Kaggle (`results_logs/runtime_log.csv`)

| Giai đoạn | Notebook Kaggle | Số lượt | Thời gian (giờ, CPU) |
|---|---|---:|---:|
| Đo baseline 8.640 bước (`pid_water` vs `tv3_worst`, 5 trạm) | `tv3-evaluate-do-gio` | 5 | 15,81 |
| Đo `tv3_q50` 8.640 bước (Atlanta, Fairbanks) | `tv3-evaluate-do-gio` | 2 | 2,98 |
| Tối ưu CMA-ES vòng 1 (8 tham số) | `tv3_cmaes_kaggle` | 1 | 7,83 |
| Tối ưu CMA-ES vòng 2 (10 tham số) | `tv3_cmaes_v3_kaggle` | 1 | 10,02 |
| Huấn luyện `TV3NeuralPI` (26 trọng số — bị chặn tại Holdout) | `tv3_neural_cmaes_kaggle` | 1 | 5,69 |
| Huấn luyện `TV3NeuralLite` (8 trọng số — vượt Holdout) | `tv3_neural_lite_kaggle` | 1 | 5,73 |
| Tối ưu `TV3NeuralV5` CMA-ES vòng 3 (10 tham số, 6 Dev + 6 Holdout) | `tv3_cmaes_v5_kaggle` | 1 | 6,84 |
| **Tổng cộng đã ghi log (chưa tính các phiên Commit submit)** | | **12** | **54,90 giờ** *(≥ 40h)* |

---

## 6. Ghi nguồn & Minh bạch học thuật (Credit)

- **Baseline & Simulator:** Sử dụng trực tiếp `PIDWaterResetPolicy` và môi trường đánh giá từ starter kit chính thức của cuộc thi *NeurIPS 2026 Smart Buildings Foundation Model Competition* (giấy phép **Apache-2.0**).
- **Ý tưởng nguyên lý HVAC:** Tham khảo các nguyên lý điều khiển HVAC phổ thông (Per-zone PI chống wind-up, dịch mục tiêu tiết kiệm, cooling-run hold, hạ sưởi cuối tuần) từ tài liệu bài toán và thảo luận công khai trên Kaggle; **100% mã nguồn policy và thuật toán CMA-ES được tự thiết kế và cài đặt lại hoàn toàn từ đầu** trên nhánh `tv3`, không sao chép codebase của bất kỳ đội/cá nhân nào khác.
- **Thuật toán tối ưu hóa:** Tự cài đặt `PureNumpyCMAES` theo tài liệu chuẩn *The CMA Evolution Strategy: A Tutorial* (Nikolaus Hansen, 2016).

---

## 7. Checklist đóng gói nộp bài (trước hạn 14/12/2026)

- [ ] **Tick 2 Final Submissions trên Kaggle:** chọn **`TV3NeuralV6 - Version 1` (`0,01137`)** + **`TV2 Smart Buildings - Version 14` (`0,01202`)** để tối ưu cả điểm số lẫn đa dạng kiến trúc trên 67% tập Private LB.
- [ ] **Code (`code.zip`):** nén mã nguồn (không kèm `results/`, `.venv/`, hay dữ liệu nặng `building_07*`).
- [ ] **Notebooks (`notebooks.zip`):** gồm các notebook huấn luyện CMA-ES và notebook submit độc lập trong `notebooks/`.
- [ ] **Google Drive (nếu cần):** chỉ tải dữ liệu tự sinh (tòa `building_0700..0707`, log kết quả nặng) và gắn link vào `README.md` + báo cáo.
- [ ] **Báo cáo PDF:** đưa bảng tiến bộ 11 bước, bảng kiểm chứng Dev/Holdout/tòa tự sinh, biểu đồ hội tụ CMA-ES, bảng log giờ Kaggle (54,90h) và mục Credit ở trên.
