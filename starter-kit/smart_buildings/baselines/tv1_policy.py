"""Policy luật điều khiển của TV1 (nhánh tv1), dùng để chạy thử cục bộ.

Nguồn: notebook tv1-rules-version2 của thành viên TV1 (cùng đội). Ghi nguồn khi dùng trong báo cáo.
Kế thừa PIDWaterResetPolicy của ban tổ chức (Apache-2.0).
"""
from collections.abc import Mapping
from typing import Any

import numpy as np

from smart_buildings.baselines.pid_plus import (
    ECON_K_PER_PA,
    MIN_STATIC_PRESSURE_PA,
    PIDWaterResetPolicy,
    STATIC_PRESSURE_MAX_PA,
    SUPPLY_AIR_MAX_K,
    SUPPLY_AIR_MIN_K,
)


class TV1RulesPolicy(PIDWaterResetPolicy):
    """Physics-grounded rule-based HVAC policy for Member 1."""

    name = "tv1_rules"

    USE_SENSOR_BAND = True

    # Zone reheat & damper tuning
    REHEAT_FULL_K = 1.5
    HEATING_DAMPER_START_K = 0.4
    HEATING_DAMPER_FULL_K = 3.0
    HEATING_MAX_PRESSURE_NORM = -0.5  # <= 500 Pa when AHU is purely heating

    # Hot-water reset tuning
    RESET_FULL_K = 3.0
    RESET_MAX_ZONE_FULL_K = 3.5
    RESET_EFFORT_WEIGHT = 1.0
    RESET_EFFORT_QUANTILE = 0.25

    # Pre-conditioning tuning
    PRECOND_MARGIN_K = 0.25
    EARLY_PRECOND_SLACK_K = 1.5

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any,
    ) -> None:
        super().__init__(building_meta_data, action_spec)

        self.obs_map = {name: i for i, name in enumerate(self.field_names)}
        self.comfort_mode_now_idx = self.obs_map.get("comfort_mode_now")
        self.comfort_mode_soon_idx = self.obs_map.get("comfort_mode_soon")
        self.num_occupants_idx = self.obs_map.get("num_occupants")
        self.water_temp_sensor_idx = self.obs_map.get(
            "hws_supply_water_temperature_sensor"
        )

        sat_meta = self.observation_normalization_metadata.get(
            "supply_air_temperature_sensor"
        )
        self._sat_mean = sat_meta["sample_mean"] if sat_meta else 290.0
        self._sat_std = sat_meta["sample_std"] if sat_meta else 5.0

        for ctrl in self.ahu_controllers:
            ahu_id = ctrl["ahu_id"]
            ctrl["sat_idx"] = self.obs_map.get(
                f"ahs_{ahu_id}_supply_air_temperature_sensor"
            )

        self._last_ahu_pressure: dict[int, float] = {
            i: -1.0 for i in range(len(self.ahu_controllers))
        }

    def reset(self) -> None:
        super().reset()
        self._last_ahu_pressure = {
            i: -1.0 for i in range(len(getattr(self, "ahu_controllers", [])))
        }

    def _read_kelvin(
        self, obs: np.ndarray, idx: int | None, mean: float, std: float
    ) -> float | None:
        if idx is None or idx >= len(obs):
            return None
        val = float(obs[idx])
        if not np.isfinite(val):
            return None
        # Nếu giá trị nằm trong thang chuẩn hóa (~[-10, 10]) thì giải chuẩn hóa về Kelvin.
        if -15.0 <= val <= 15.0:
            return val * std + mean
        return val

    def _get_schedule_targets(
        self, obs: np.ndarray
    ) -> tuple[bool, bool, tuple[float, float], bool]:
        """Trả về (is_comfort_now, is_precond, (low, high), use_sensor_band)."""
        hour, day = self._get_hour_and_day(obs)
        is_weekday = day < 5

        if self.comfort_mode_now_idx is not None:
            is_comfort_now = float(obs[self.comfort_mode_now_idx]) > 0.5
        else:
            is_comfort_now = is_weekday and (
                self.morning_start_hour <= hour < self.evening_start_hour
            )

        if is_comfort_now:
            return True, False, self.comfort_temp_window, True

        if self.comfort_mode_soon_idx is not None:
            is_comfort_soon = float(obs[self.comfort_mode_soon_idx]) > 0.5
        else:
            pre_hour = (self.morning_start_hour - 1) % 24
            is_comfort_soon = is_weekday and (hour == pre_hour)

        c_low, c_high = self.comfort_temp_window
        if is_comfort_soon:
            m = self.PRECOND_MARGIN_K
            if c_high - c_low > 2.0 * m:
                return False, True, (c_low + m, c_high - m), False
            return False, True, (c_low, c_high), False

        early_hour = (self.morning_start_hour - 2) % 24
        if is_weekday and hour == early_hour:
            return (
                False,
                True,
                (c_low - self.EARLY_PRECOND_SLACK_K, c_high + 1.0),
                False,
            )

        return False, False, self.eco_temp_window, True

    def _effective_zone_band(
        self,
        obs: np.ndarray,
        vav_id: str,
        low: float,
        high: float,
        use_sensor_band: bool,
    ) -> tuple[float, float]:
        if use_sensor_band:
            return self._zone_band(obs, vav_id, low, high)
        return low, high

    def _ahu_zone_errors(
        self,
        obs: np.ndarray,
        ctrl: Mapping[str, Any],
        low: float,
        high: float,
        use_sensor_band: bool,
    ) -> list[float]:
        errors: list[float] = []
        for vav_id, obs_idx, _ in ctrl["zones"]:
            lo, hi = self._effective_zone_band(obs, vav_id, low, high, use_sensor_band)
            temp = self._denormalize_zone_temp(float(obs[obs_idx]))
            errors.append(self._deadband_error(temp, lo, hi))
        return errors

    def _compute_ahu_error(
        self,
        obs: np.ndarray,
        ctrl: Mapping[str, Any],
        low: float,
        high: float,
        use_sensor_band: bool,
        is_comfort_active: bool,
    ) -> float:
        """Tính lỗi điều khiển AHU, tránh xung đột khi trong AHU vừa có zone nóng vừa có zone lạnh."""
        errors = self._ahu_zone_errors(obs, ctrl, low, high, use_sensor_band)
        if not errors:
            return 0.0

        cool_errs = [-e for e in errors if e < 0.0]  # magnitude > 0
        heat_errs = [e for e in errors if e > 0.0]   # magnitude > 0

        if not cool_errs and not heat_errs:
            return 0.0

        # Ngoài giờ (eco thuần túy): nếu mọi zone chỉ lệch rất nhẹ thì bỏ qua,
        # nhưng nếu có zone tụt sâu khỏi eco band thì vẫn bám worst-zone để sáng hôm sau hồi kịp.
        if not is_comfort_active:
            max_c = max(cool_errs, default=0.0)
            max_h = max(heat_errs, default=0.0)
            if max_c > 0.0 and (max_c >= max_h or max_c >= 0.5):
                return -float(max_c)
            if max_h > 0.0:
                return float(max_h)
            return 0.0

        # Trong giờ làm việc hoặc pre-conditioning:
        max_cool = max(cool_errs, default=0.0)
        max_heat = max(heat_errs, default=0.0)

        if max_cool > 0.0 and max_heat == 0.0:
            return -float(max_cool)
        if max_heat > 0.0 and max_cool == 0.0:
            return float(max_heat)

        # Mixed load: vừa có zone quá nóng vừa có zone quá lạnh trên cùng một AHU.
        # AHU chỉ có thể làm mát; các zone lạnh có reheat coil riêng ở đầu VAV.
        sum_cool = float(sum(cool_errs))
        sum_heat = float(sum(heat_errs))
        if max_cool >= 0.4 or sum_cool >= 0.35 * sum_heat:
            return -float(max_cool)

        # Nhu cầu sưởi áp đảo và zone nóng chỉ quá nhiệt rất nhẹ (< 0.4 K):
        # giữ AHU chạy chế độ không làm mát để cấp lưu lượng gió cho reheat coil.
        return float(max_heat)

    def _command_zones_smart(
        self,
        continuous: np.ndarray,
        ctrl: Mapping[str, Any],
        obs: np.ndarray,
        low: float,
        high: float,
        use_sensor_band: bool,
        ahu_u: float,
        ahu_running: bool,
    ) -> tuple[bool, list[float]]:
        """Điều khiển damper và reheat valve theo vật lý thực tế của từng zone."""
        any_zone_heat = False
        zone_heat_shortfalls: list[float] = []

        sat_k = self._read_kelvin(obs, ctrl.get("sat_idx"), self._sat_mean, self._sat_std)
        water_k = self._read_kelvin(obs, self.water_temp_sensor_idx, 330.0, 20.0)
        if water_k is not None and water_k < 250.0:
            water_k = None

        for vav_id, obs_idx, action_indices in ctrl["zones"]:
            if not action_indices:
                continue

            lo, hi = self._effective_zone_band(obs, vav_id, low, high, use_sensor_band)
            zone_temp = self._denormalize_zone_temp(float(obs[obs_idx]))
            zone_error = self._deadband_error(zone_temp, lo, hi)

            damper_idx = action_indices.get("supply_air_damper_percentage_command")
            reheat_idx = action_indices.get("reheat_valve_percentage_command")

            if zone_error < 0.0:
                # Zone quá nóng -> cần làm mát: tắt hoàn toàn reheat.
                cool_mag = -zone_error
                air_is_cooler = True
                if not ahu_running or ahu_u > 0.25:
                    air_is_cooler = False
                elif sat_k is not None and sat_k >= zone_temp - 0.2:
                    air_is_cooler = False

                damper = (
                    min(1.0, cool_mag / self.zone_damper_full_k)
                    if air_is_cooler
                    else 0.0
                )
                if damper_idx is not None:
                    continuous[damper_idx] = np.float32(2.0 * damper - 1.0)
                if reheat_idx is not None:
                    continuous[reheat_idx] = np.float32(-1.0)

            elif zone_error > 0.0:
                # Zone quá lạnh -> cần sưởi: mở van reheat tỷ lệ theo độ thiếu nhiệt.
                any_zone_heat = True
                zone_heat_shortfalls.append(zone_error)
                reheat = min(1.0, zone_error / self.REHEAT_FULL_K)

                # Tránh mở to damper hút gió lạnh từ AHU nếu AHU đang làm mát
                # hoặc nếu độ thiếu nhiệt nhỏ (mở sàn 10% đủ để coil đẩy gió ra ~308 K).
                ahu_is_cooling = ahu_running and ahu_u < -0.05
                water_is_hot = water_k is None or water_k >= 325.0
                if ahu_is_cooling or not water_is_hot:
                    damper = 0.0
                else:
                    damper = min(
                        1.0,
                        max(0.0, zone_error - self.HEATING_DAMPER_START_K)
                        / self.HEATING_DAMPER_FULL_K,
                    )

                if damper_idx is not None:
                    continuous[damper_idx] = np.float32(2.0 * damper - 1.0)
                if reheat_idx is not None:
                    continuous[reheat_idx] = np.float32(2.0 * reheat - 1.0)

            else:
                # Zone nằm gọn trong dải cho phép -> đóng về sàn thông gió (10%) & tắt reheat.
                zone_heat_shortfalls.append(0.0)
                if damper_idx is not None:
                    continuous[damper_idx] = np.float32(-1.0)
                if reheat_idx is not None:
                    continuous[reheat_idx] = np.float32(-1.0)

        return any_zone_heat, zone_heat_shortfalls

    def _recirculation_with_pressure(
        self,
        obs: np.ndarray,
        ctrl: Mapping[str, Any],
        u: float,
        low: float,
        pressure_norm: float,
    ) -> float:
        """Economizer tỷ lệ có tính đến áp suất quạt thực tế đang cấp."""
        oat_idx = ctrl.get("oat_idx")
        if u >= 0.0 or oat_idx is None:
            return 1.0

        outside = float(obs[oat_idx])
        inside = float(
            np.mean(
                [self._denormalize_zone_temp(float(obs[j])) for j in ctrl["zone_obs_indices"]]
            )
        )
        if not np.isfinite(outside) or outside >= inside:
            return 1.0

        pressure_pa = (pressure_norm + 1.0) * 0.5 * STATIC_PRESSURE_MAX_PA
        pressure_pa = max(pressure_pa, MIN_STATIC_PRESSURE_PA)
        breakeven_k = pressure_pa * ECON_K_PER_PA
        if (inside - outside) <= breakeven_k:
            return 1.0

        target = SUPPLY_AIR_MIN_K + (u + 1.0) * 0.5 * (
            SUPPLY_AIR_MAX_K - SUPPLY_AIR_MIN_K
        )
        target = max(target, low)
        if inside <= target:
            return 1.0

        f = (inside - target) / (inside - outside)
        recirculation = float(np.clip(1.0 - f, 0.0, 1.0))
        return 2.0 * recirculation - 1.0

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        is_comfort_now, is_precond, (low_temp, high_temp), use_sensor_band = (
            self._get_schedule_targets(obs)
        )
        is_comfort_active = is_comfort_now or is_precond

        continuous = np.zeros(self.n_continuous, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)

        for idx in self.recirculation_indices:
            continuous[idx] = np.float32(1.0)

        any_zone_heating = False
        all_heat_shortfalls: list[float] = []
        max_heat_shortfall = 0.0
        self._last_efforts: list[float] = []

        for i, ctrl in enumerate(self.ahu_controllers):
            if not ctrl["zone_obs_indices"]:
                continue

            error = self._compute_ahu_error(
                obs, ctrl, low_temp, high_temp, use_sensor_band, is_comfort_active
            )

            # Xem có bất kỳ zone nào dưới ngưỡng nóng/lạnh không (dù AHU chọn chiều ngược lại)
            zone_errs = self._ahu_zone_errors(
                obs, ctrl, low_temp, high_temp, use_sensor_band
            )
            has_any_zone_demand = any(abs(e) > 0.0 for e in zone_errs)

            state = self.pid_state[i]
            if error == 0.0 and not has_any_zone_demand:
                state["integral"] *= 0.5
                state["prev_error"] = 0.0
                continuous[ctrl["temp_idx"]] = np.float32(-1.0)
                if ctrl["pressure_idx"] is not None:
                    continuous[ctrl["pressure_idx"]] = np.float32(-1.0)
                if ctrl.get("recirc_idx") is not None:
                    continuous[ctrl["recirc_idx"]] = np.float32(1.0)
                discrete[ctrl["run_discrete_idx"]] = np.int32(0)
                self._last_ahu_pressure[i] = -1.0

                self._command_zones_smart(
                    continuous,
                    ctrl,
                    obs,
                    low_temp,
                    high_temp,
                    use_sensor_band,
                    ahu_u=0.0,
                    ahu_running=False,
                )
                continue

            state["integral"] = float(
                np.clip(
                    state["integral"] + error, -self.integral_limit, self.integral_limit
                )
            )
            derivative = error - state["prev_error"]
            state["prev_error"] = error

            u = float(
                np.clip(
                    self.kp * error + self.ki * state["integral"] + self.kd * derivative,
                    -1.0,
                    1.0,
                )
            )

            if error > 0.0:
                # Đang sưởi thuần trên AHU: tắt hẳn làm mát (đặt temp_idx = +1.0 = 305 K)
                # và giữ áp suất quạt thấp để không thổi quá tải gió lạnh vào VAV reheat.
                continuous[ctrl["temp_idx"]] = np.float32(1.0)
                pressure = float(
                    np.clip(
                        -1.0 + 0.5 * max(0.0, abs(u) - 0.3) / 0.7,
                        -1.0,
                        self.HEATING_MAX_PRESSURE_NORM,
                    )
                )
                self._last_efforts.append(u)
            else:
                # Đang làm mát (hoặc mixed-load): điều khiển temp_idx bằng PID,
                # giữ áp suất quạt tỷ lệ theo độ lớn lực điều khiển làm mát.
                continuous[ctrl["temp_idx"]] = np.float32(u)
                pressure = float(np.clip(2.0 * abs(u) - 1.0, -1.0, 1.0))

            if ctrl["pressure_idx"] is not None:
                continuous[ctrl["pressure_idx"]] = np.float32(pressure)
            self._last_ahu_pressure[i] = pressure
            discrete[ctrl["run_discrete_idx"]] = np.int32(1)

            if ctrl.get("recirc_idx") is not None:
                continuous[ctrl["recirc_idx"]] = np.float32(
                    self._recirculation_with_pressure(obs, ctrl, u, low_temp, pressure)
                )

            z_heat, z_shortfalls = self._command_zones_smart(
                continuous,
                ctrl,
                obs,
                low_temp,
                high_temp,
                use_sensor_band,
                ahu_u=u,
                ahu_running=True,
            )
            if z_heat:
                any_zone_heating = True
                max_heat_shortfall = max(max_heat_shortfall, max(z_shortfalls, default=0.0))
            all_heat_shortfalls.extend(z_shortfalls)

        # Điều khiển hệ thống nước nóng dựa trên nhu cầu sưởi thực tế ở từng zone
        if any_zone_heating:
            mean_shortfall = (
                float(np.mean(all_heat_shortfalls)) if all_heat_shortfalls else 0.0
            )
            demand_frac = max(
                mean_shortfall / self.RESET_FULL_K,
                max_heat_shortfall / self.RESET_MAX_ZONE_FULL_K,
            )
            saturation = 0.0
            if self._last_efforts and self.RESET_EFFORT_WEIGHT:
                heating_efforts = [max(0.0, e) for e in self._last_efforts]
                saturation = self.RESET_EFFORT_WEIGHT * float(
                    np.quantile(heating_efforts, self.RESET_EFFORT_QUANTILE)
                )
            water_frac = float(np.clip(max(demand_frac, saturation), 0.0, 1.0))
            pump_frac = float(np.clip(max(0.35, max_heat_shortfall / 1.5), 0.35, 1.0))

            if self.water_temp_idx is not None:
                continuous[self.water_temp_idx] = np.float32(2.0 * water_frac - 1.0)
            if self.water_pressure_idx is not None:
                continuous[self.water_pressure_idx] = np.float32(2.0 * pump_frac - 1.0)
            if 0 <= self.water_discrete_idx < self.n_discrete:
                discrete[self.water_discrete_idx] = np.int32(1)
        else:
            if self.water_temp_idx is not None:
                continuous[self.water_temp_idx] = np.float32(-1.0)
            if self.water_pressure_idx is not None:
                continuous[self.water_pressure_idx] = np.float32(-1.0)
            if 0 <= self.water_discrete_idx < self.n_discrete:
                discrete[self.water_discrete_idx] = np.int32(0)

        continuous = np.clip(continuous, np.float32(-1.0), np.float32(1.0))
        return {"continuous_action": continuous, "discrete_action": discrete}
