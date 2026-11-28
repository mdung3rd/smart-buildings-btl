"""TV1: Rule-based HVAC Control Policy (Đào Trọng Vinh).

Hướng tiếp cận của TV1:
- Thiết kế hệ luật điều khiển dựa trên vật lý của hệ thống HVAC.
- Kế thừa và mở rộng từ PIDWaterResetPolicy (baseline mạnh nhất của BTC:
  kết hợp Worst-zone AHU tracking, Economizer hồi khí, Proportional Reheat và Demand Water Reset).
- Cải tiến:
  1. USE_SENSOR_BAND = True: bám sát trực tiếp ngưỡng comfort của từng zone từ sensor
     thay vì tính áng chừng theo giờ, tránh bị phạt sai số biên.
  2. Pre-conditioning (khởi động sớm trước giờ comfort): nâng/hạ nhiệt trước 30-60 phút
     khi sắp đến giờ làm việc để tránh phạt bậc 2 (quadratic penalty) khi người bắt đầu vào phòng.
  3. Tối ưu nhiệt độ nước nóng (water reset) và van reheat chống lãng phí năng lượng ban đêm.
"""

from collections.abc import Mapping
from typing import Any
import numpy as np

from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy


class TV1RulesPolicy(PIDWaterResetPolicy):
    """Rule-based HVAC policy for Member 1."""

    name = "tv1_rules"

    # 1. Bật đọc dải comfort từ sensor thực tế của từng zone
    USE_SENSOR_BAND = True

    # 2. Các tham số luật vật lý
    RESET_FULL_K = 3.5              # Nhạy hơn với độ lệch nhiệt độ (mặc định 4.0)
    RESET_EFFORT_WEIGHT = 1.0
    RESET_EFFORT_QUANTILE = 0.25    # Quartile kiểm soát bão hòa quạt

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any,
    ) -> None:
        super().__init__(building_meta_data, action_spec)

        # Trích xuất thêm các sensor đặc thù nếu cần (occupancy, comfort flags, v.v.)
        obs_names = building_meta_data.get("observation_field_names", [])
        self.obs_name_to_idx = {name: i for i, name in enumerate(obs_names)}

        # Cờ báo hiệu sắp đến giờ làm việc (nếu có trong observation)
        self.comfort_mode_soon_idx = self.obs_name_to_idx.get("comfort_mode_soon_flag")
        self.occupancy_idx = self.obs_name_to_idx.get("occupancy_sensor")

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Tính toán action hybrid cho bước hiện tại dựa trên hệ luật."""
        # 1. Lấy action cơ sở từ hệ PID + Economizer + Proportional Reheat + Water Reset
        action = super().get_action(obs)

        # 2. Áp dụng các quy tắc tối ưu vật lý riêng của TV1:
        # Kiểm tra xem có đang ngoài giờ làm việc hay không
        hour, day = self._get_hour_and_day(obs)
        is_workday = day < 5
        is_work_hours = is_workday and (self.morning_start_hour <= hour < self.evening_start_hour)

        # Cờ dự đoán sắp tới giờ làm việc (pre-conditioning 1 tiếng trước giờ làm việc)
        is_pre_conditioning = is_workday and (hour == self.morning_start_hour - 1)
        if self.comfort_mode_soon_idx is not None and obs[self.comfort_mode_soon_idx] > 0.5:
            is_pre_conditioning = True

        # Nếu trong giai đoạn Pre-conditioning vào sáng sớm:
        # Bật quạt nhẹ hoặc tăng lưu lượng để chuẩn bị đưa nhiệt độ vào band
        if is_pre_conditioning and not is_work_hours:
            cont = action["continuous_action"]
            # Đảm bảo van reheat và cấp nhiệt nhẹ nhàng thức dậy
            if self.water_temp_idx is not None and cont[self.water_temp_idx] <= -0.5:
                # Đặt nhiệt độ nước nóng sẵn sàng ở mức ấm (~0.0 là mức giữa)
                cont[self.water_temp_idx] = np.float32(-0.2)

        # Trả về action đã được tối ưu
        return action
