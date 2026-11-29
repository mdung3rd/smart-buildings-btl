"""TV1: Rule-based & Physical Optimization HVAC Policy (Đào Trọng Vinh).

Cải tiến dựa trên PIDWaterResetPolicy:
1. USE_SENSOR_BAND = True: Bám sát ngưỡng comfort thực tế từ cảm biến.
2. Smart Worst-Zone Tracking:
   - Trong giờ làm việc: Điều khiển theo Worst Zone để tránh bị phạt nặng bậc 2 (>5K).
   - Ngoài giờ (đêm / cuối tuần): Điều khiển theo Average Zone để AHU không bị bật tắt
     vô ích chỉ vì 1 zone rìa, tiết kiệm tối đa điện quạt và gas.
3. Pre-conditioning 2 chiều:
   - Sáng sớm nếu trời lạnh: Mồi nhiệt nước ấm trước giờ làm việc.
   - Sáng sớm nếu trời nóng: Mồi gió mát trước giờ làm việc.
4. Unoccupied Night Setback: Ép quạt về mức tối thiểu khi tòa nhà trong dải an toàn.
"""

from collections.abc import Mapping
from typing import Any
import numpy as np

from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy


class TV1RulesPolicy(PIDWaterResetPolicy):
    """Rule-based HVAC policy for Member 1."""

    name = "tv1_rules"

    # Đọc dải comfort trực tiếp từ sensor của từng zone
    USE_SENSOR_BAND = True

    # Tham số reset nước nóng
    RESET_FULL_K = 3.5
    RESET_EFFORT_WEIGHT = 1.0
    RESET_EFFORT_QUANTILE = 0.25

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any,
    ) -> None:
        super().__init__(building_meta_data, action_spec)

        self.obs_names = building_meta_data.get("observation_field_names", [])
        self.obs_map = {name: i for i, name in enumerate(self.obs_names)}
        self.comfort_mode_soon_idx = self.obs_map.get("comfort_mode_soon_flag")

    def _ahu_error(self, obs: np.ndarray, ctrl, low: float, high: float) -> float:
        """Kiểm soát thông minh: Giờ làm việc ưu tiên Worst Zone, ngoài giờ ưu tiên Average."""
        hour, day = self._get_hour_and_day(obs)
        is_work_hour = day < 5 and self.morning_start_hour <= hour < self.evening_start_hour

        if is_work_hour:
            return self._worst_zone_error(obs, ctrl, low, high)
        temps = [self._denormalize_zone_temp(obs[j]) for j in ctrl["zone_obs_indices"]]
        return self._deadband_error(float(np.mean(temps)), low, high)

    def _get_cooling_shortfall(self, obs: np.ndarray, low: float, high: float) -> float:
        """Đo mức độ bị quá nhiệt (nóng) trung bình của các zone."""
        shortfalls = []
        for ctrl in self.ahu_controllers:
            for vav_id, obs_idx, _ in ctrl["zones"]:
                _lo, hi = self._zone_band(obs, vav_id, low, high)
                temp = self._denormalize_zone_temp(obs[obs_idx])
                shortfalls.append(max(0.0, temp - hi))
        return float(np.mean(shortfalls)) if shortfalls else 0.0

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        action = super().get_action(obs)
        cont = action["continuous_action"]
        disc = action["discrete_action"]

        hour, day = self._get_hour_and_day(obs)
        is_workday = day < 5
        is_work_hours = is_workday and (self.morning_start_hour <= hour < self.evening_start_hour)

        # Cờ chuẩn bị trước giờ làm việc 1 tiếng (hoặc theo sensor)
        is_pre_cond = is_workday and (hour == self.morning_start_hour - 1)
        if self.comfort_mode_soon_idx is not None and obs[self.comfort_mode_soon_idx] > 0.5:
            is_pre_cond = True

        comfort_low, comfort_high = self.comfort_temp_window

        # 1. Pre-conditioning sáng sớm (chỉ ngày làm việc và trước giờ làm)
        if is_pre_cond and not is_work_hours:
            heat_shortfall = self._heating_shortfall(obs, comfort_low, comfort_high)
            cool_shortfall = self._get_cooling_shortfall(obs, comfort_low, comfort_high)

            # Trường hợp A: Trời lạnh, mồi nhiệt sưởi
            if heat_shortfall > 0.3:
                if self.water_temp_idx is not None:
                    cont[self.water_temp_idx] = np.maximum(cont[self.water_temp_idx], np.float32(0.0))
                if self.water_pressure_idx is not None:
                    cont[self.water_pressure_idx] = np.maximum(cont[self.water_pressure_idx], np.float32(-0.5))
                if 0 <= self.water_discrete_idx < self.n_discrete:
                    disc[self.water_discrete_idx] = 1

            # Trường hợp B: Trời nóng, mồi làm mát
            elif cool_shortfall > 0.3:
                for ctrl in self.ahu_controllers:
                    cont[ctrl["temp_idx"]] = np.minimum(cont[ctrl["temp_idx"]], np.float32(-0.2))
                    if ctrl["pressure_idx"] is not None:
                        cont[ctrl["pressure_idx"]] = np.maximum(cont[ctrl["pressure_idx"]], np.float32(-0.5))
                    disc[ctrl["run_discrete_idx"]] = 1

        # 2. Ban đêm và cuối tuần (Unoccupied Night Setback)
        if not is_work_hours and not is_pre_cond:
            eco_low, eco_high = self.eco_temp_window
            heat_err = self._heating_shortfall(obs, eco_low, eco_high)
            cool_err = self._get_cooling_shortfall(obs, eco_low, eco_high)

            # Nếu toàn bộ tòa nhà đang an toàn trong eco-band:
            if heat_err == 0.0 and cool_err == 0.0:
                for p_idx in self.pressure_indices:
                    if p_idx is not None:
                        cont[p_idx] = np.float32(-1.0)

        return {"continuous_action": cont, "discrete_action": disc}
