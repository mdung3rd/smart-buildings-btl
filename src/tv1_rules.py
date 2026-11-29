"""TV1: Rule-based & Physical Optimization HVAC Policy (Đào Trọng Vinh).

Cải tiến dựa trên PIDWaterResetPolicy:
1. USE_SENSOR_BAND = True: Bám sát ngưỡng comfort thực tế từ cảm biến.
2. Smart Worst-Zone Tracking:
   - Trong giờ làm việc: Điều khiển theo Worst Zone để tránh phạt nặng (>5K).
   - Ngoài giờ (đêm / cuối tuần): Điều khiển theo Average Zone để tránh bật/tắt
     vô ích do vài zone lẻ, tiết kiệm điện quạt và nhiệt năng.
3. Pre-conditioning 2 chiều độc lập (sưởi nước nóng & làm mát AHU):
   - Trước giờ làm việc: Mồi nhiệt sưởi nếu thiếu nhiệt, mồi làm mát nếu dư nhiệt,
     có xét thêm nhiệt độ ngoài trời nếu có trong observation.
4. Unoccupied Night Setback an toàn:
   - Khi toàn bộ tòa nhà nằm gọn trong vùng an toàn (eco band), ép áp suất/quạt
     về mức tối thiểu và tắt các thiết bị chạy không cần thiết.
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

    # Ngưỡng kích hoạt pre-conditioning và setback
    PRECOND_MEAN_THRESHOLD = 0.25
    PRECOND_MAX_THRESHOLD = 1.0
    EXTREME_COLD_OUTDOOR_C = 5.0
    EXTREME_HOT_OUTDOOR_C = 32.0

    _OUTDOOR_TEMP_KEYS = (
        "outdoor_temperature",
        "outdoor_temp",
        "outside_temperature",
        "outside_temp",
        "ambient_temp",
        "t_out",
    )

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any,
    ) -> None:
        super().__init__(building_meta_data, action_spec)

        obs_names = building_meta_data.get("observation_field_names", [])
        self.obs_map = {name: i for i, name in enumerate(obs_names)}
        self.comfort_mode_soon_idx = self.obs_map.get("comfort_mode_soon_flag")
        self.outdoor_temp_idx = next(
            (self.obs_map[k] for k in self._OUTDOOR_TEMP_KEYS if k in self.obs_map),
            None,
        )

    def _get_outdoor_temp(self, obs: np.ndarray) -> float | None:
        if self.outdoor_temp_idx is None:
            return None
        val = float(obs[self.outdoor_temp_idx])
        if not np.isfinite(val):
            return None
        # Nếu giá trị nằm trong khoảng chuẩn hóa [-1, 1] thì giải chuẩn hóa theo hàm của base class
        if -1.5 <= val <= 1.5 and hasattr(self, "_denormalize_zone_temp"):
            return float(self._denormalize_zone_temp(val))
        return val

    def _ahu_error(self, obs: np.ndarray, ctrl, low: float, high: float) -> float:
        """Giờ làm việc bám Worst Zone; ngoài giờ bám Average Zone."""
        hour, day = self._get_hour_and_day(obs)
        is_work_hour = (
            day < 5 and self.morning_start_hour <= hour < self.evening_start_hour
        )

        if is_work_hour:
            return float(self._worst_zone_error(obs, ctrl, low, high))

        zone_obs_indices = ctrl.get("zone_obs_indices", [])
        if not zone_obs_indices:
            return 0.0
        temps = [float(self._denormalize_zone_temp(obs[j])) for j in zone_obs_indices]
        return float(self._deadband_error(float(np.mean(temps)), low, high))

    def _get_cooling_stats(
        self, obs: np.ndarray, low: float, high: float
    ) -> tuple[float, float]:
        """Trả về (mean_shortfall, max_shortfall) của mức quá nhiệt theo từng zone."""
        shortfalls: list[float] = []
        for ctrl in getattr(self, "ahu_controllers", []):
            for vav_id, obs_idx, _ in ctrl.get("zones", []):
                _lo, hi = self._zone_band(obs, vav_id, low, high)
                temp = float(self._denormalize_zone_temp(obs[obs_idx]))
                shortfalls.append(max(0.0, temp - float(hi)))

        if not shortfalls:
            return 0.0, 0.0
        arr = np.asarray(shortfalls, dtype=np.float32)
        return float(np.mean(arr)), float(np.max(arr))

    def _get_heating_stats(
        self, obs: np.ndarray, low: float, high: float
    ) -> tuple[float, float]:
        """Trả về (mean_shortfall, max_shortfall) của mức thiếu nhiệt sưởi theo từng zone."""
        shortfalls: list[float] = []
        for ctrl in getattr(self, "ahu_controllers", []):
            for vav_id, obs_idx, _ in ctrl.get("zones", []):
                lo, _hi = self._zone_band(obs, vav_id, low, high)
                temp = float(self._denormalize_zone_temp(obs[obs_idx]))
                shortfalls.append(max(0.0, float(lo) - temp))

        if not shortfalls:
            return float(self._heating_shortfall(obs, low, high)), float(
                self._heating_shortfall(obs, low, high)
            )
        arr = np.asarray(shortfalls, dtype=np.float32)
        return float(np.mean(arr)), float(np.max(arr))

    def _set_discrete_safe(self, disc: np.ndarray, idx: int | None, val: int) -> None:
        if idx is not None and 0 <= idx < len(disc):
            disc[idx] = np.int32(val)

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        action = super().get_action(obs)
        cont = np.asarray(action["continuous_action"], dtype=np.float32).copy()
        disc = np.asarray(action["discrete_action"], dtype=np.int32).copy()

        hour, day = self._get_hour_and_day(obs)
        is_workday = day < 5
        is_work_hours = (
            is_workday and (self.morning_start_hour <= hour < self.evening_start_hour)
        )

        pre_cond_hour = (self.morning_start_hour - 1) % 24
        is_pre_cond = is_workday and (hour == pre_cond_hour) and not is_work_hours
        if (
            self.comfort_mode_soon_idx is not None
            and not is_work_hours
            and obs[self.comfort_mode_soon_idx] > 0.5
        ):
            is_pre_cond = True

        comfort_low, comfort_high = self.comfort_temp_window
        outdoor_temp = self._get_outdoor_temp(obs)

        # 1. Pre-conditioning 2 chiều trước giờ làm việc
        if is_pre_cond:
            heat_mean, heat_max = self._get_heating_stats(obs, comfort_low, comfort_high)
            cool_mean, cool_max = self._get_cooling_stats(obs, comfort_low, comfort_high)

            need_pre_heat = (
                heat_mean > self.PRECOND_MEAN_THRESHOLD
                or heat_max > self.PRECOND_MAX_THRESHOLD
                or (
                    outdoor_temp is not None
                    and outdoor_temp <= self.EXTREME_COLD_OUTDOOR_C
                    and heat_max > 0.1
                )
            )
            need_pre_cool = (
                cool_mean > self.PRECOND_MEAN_THRESHOLD
                or cool_max > self.PRECOND_MAX_THRESHOLD
                or (
                    outdoor_temp is not None
                    and outdoor_temp >= self.EXTREME_HOT_OUTDOOR_C
                    and cool_max > 0.1
                )
            )

            if need_pre_heat:
                if getattr(self, "water_temp_idx", None) is not None:
                    cont[self.water_temp_idx] = np.maximum(
                        cont[self.water_temp_idx], np.float32(0.1)
                    )
                if getattr(self, "water_pressure_idx", None) is not None:
                    cont[self.water_pressure_idx] = np.maximum(
                        cont[self.water_pressure_idx], np.float32(-0.4)
                    )
                self._set_discrete_safe(
                    disc, getattr(self, "water_discrete_idx", None), 1
                )

            if need_pre_cool:
                for ctrl in getattr(self, "ahu_controllers", []):
                    t_idx = ctrl.get("temp_idx")
                    p_idx = ctrl.get("pressure_idx")
                    r_idx = ctrl.get("run_discrete_idx")
                    if t_idx is not None and 0 <= t_idx < len(cont):
                        cont[t_idx] = np.minimum(cont[t_idx], np.float32(-0.25))
                    if p_idx is not None and 0 <= p_idx < len(cont):
                        cont[p_idx] = np.maximum(cont[p_idx], np.float32(-0.5))
                    self._set_discrete_safe(disc, r_idx, 1)

        # 2. Ban đêm và cuối tuần (Unoccupied Night Setback)
        elif not is_work_hours:
            eco_low, eco_high = self.eco_temp_window
            heat_mean, heat_max = self._get_heating_stats(obs, eco_low, eco_high)
            cool_mean, cool_max = self._get_cooling_stats(obs, eco_low, eco_high)

            # Toàn bộ các zone đang nằm gọn trong vùng an toàn eco-band
            if heat_max <= 1e-6 and cool_max <= 1e-6:
                for p_idx in getattr(self, "pressure_indices", []):
                    if p_idx is not None and 0 <= p_idx < len(cont):
                        cont[p_idx] = np.float32(-1.0)
                for ctrl in getattr(self, "ahu_controllers", []):
                    self._set_discrete_safe(disc, ctrl.get("run_discrete_idx"), 0)
                if heat_mean <= 1e-6:
                    self._set_discrete_safe(
                        disc, getattr(self, "water_discrete_idx", None), 0
                    )

        cont = np.clip(cont, np.float32(-1.0), np.float32(1.0))
        return {"continuous_action": cont, "discrete_action": disc}