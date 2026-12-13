"""TV1: Per-zone PI + Physics-grounded HVAC Control Policy (Đào Trọng Vinh).

Nguồn kế thừa (Credit — Apache-2.0):
- Ý tưởng vòng điều khiển PI riêng cho từng phòng (`per-zone PI`, tham khảo
  hướng tiếp cận `zt` từ notebook công khai `malyshevdanil`, Apache-2.0).
- Khung tích hợp môi trường, `observation_normalization`, và bộ economizer tỷ lệ
  từ `PIDWaterResetPolicy` (`starter-kit/smart_buildings/baselines/pid_plus.py`,
  Apache-2.0).

Phần thiết kế & cải tiến của TV1 (Đào Trọng Vinh):
1. Per-zone PI bất đối xứng + Edge-hugging target + Anti-windup:
   - Mỗi VAV giữ một trạng thái tích phân riêng bám sát biên trong của dải
     nhiệt độ mục tiêu (làm mát bám cận trên, sưởi bám cận dưới) để đạt 100%
     điểm comfort nhưng tiết kiệm tối đa điện/gas.
   - Hệ số P/I vừa phải theo bước mô phỏng 5 phút (`ZONE_KP_HEAT=0.08`,
     `ZONE_KI_HEAT=0.03`, `ZONE_KP_COOL=0.07`, `ZONE_KI_COOL=0.025`) để dập
     hoàn toàn dao động nhiệt ở cả mùa hè nóng lẫn mùa đông cực lạnh.
2. Thermal-capacity matching cho sưởi VAV dựa trên nhiệt độ gió trộn thực tế:
   - Tự tính `T_sup_actual = min(T_mixed, T_sat_setpoint)` và lưu lượng gió tối
     ưu `flow*` từ công suất coil nước nóng để gió xả luôn đạt ~308 K, tránh
     thổi quá nhiều gió lạnh vào phòng sưởi.
3. Static Pressure Reset tách biệt làm mát vs sưởi & Trim-and-Respond `T_sup`.
4. Quản lý chế độ đêm/cuối tuần & Pre-conditioning đa chặng:
   - Khi không có người (`not is_comfort_active`) và phòng đang nằm gọn trong
     dải eco nới rộng (`ECO_HEAT_RELAX_K`, `ECO_COOL_RELAX_K`), xả nhanh tích
     phân ban ngày để tắt hẳn AHU/chiller thay vì chạy điều hòa suốt đêm.
   - Khi trời lạnh (`OAT < COLD_PRECOND_OAT_K`), mồi sưởi sớm 2–3 giờ trước giờ
     làm việc để các phòng kịp đạt ngưỡng comfort trước khi nhân viên đến.
5. Đóng gói sạch sẽ hỗ trợ `params` để TV3 (Dũng) tối ưu tham số và TV2 (Hiếu)
   dùng trực tiếp làm nền cho `Residual PPO`.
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
    """Per-zone PI + Physics-grounded Rule-based HVAC Policy (TV1)."""

    name = "tv1_rules"

    USE_SENSOR_BAND = True

    # --- 1. Per-zone PI bất đối xứng (TV3 có thể tối ưu qua `params`) ---
    ZONE_KP_COOL = 0.07
    ZONE_KI_COOL = 0.025
    ZONE_KP_HEAT = 0.08
    ZONE_KI_HEAT = 0.030
    ZONE_INTEGRAL_DECAY = 0.998
    ZONE_INTEGRAL_LIMIT = 1.0
    ZONE_MARGIN_COMFORT_K = 0.22
    ZONE_MARGIN_ECO_K = 0.25

    # --- 2. Tách tầng sưởi & làm mát trên VAV ---
    REHEAT_SPLIT = 0.40          # u_zone in [0, 0.40] -> mở reheat; > 0.40 mở thêm lưu lượng gió
    ZONE_IDLE_THRESH = 0.015

    # --- 3. Điều khiển AHU (Trim-and-Respond T_sup & Static Pressure Reset) ---
    AHU_SAT_MAX_COOL_K = 293.0
    AHU_SAT_KP = 1.5
    AHU_SAT_KI = 0.55
    AHU_PRESSURE_KNEE = 0.88     # Giữ quạt 200 Pa khi làm mát đến khi cool_u vượt 88%
    AHU_OFF_THRESH = 0.02

    # --- 4. Pre-conditioning & Night Setback ---
    PRECOND_MARGIN_K = 0.35
    COLD_PRECOND_OAT_K = 273.15  # Dưới 0 C mồi sưởi sớm 2h; dưới -5 C mồi sớm 3h
    COLD_PRECOND_DEEP_OAT_K = 268.15
    ECO_HEAT_RELAX_K = 6.2       # Đêm/cuối tuần không có người -> hạ sàn sưởi để AHU tự trôi
    ECO_COOL_RELAX_K = 10.0      # Đêm/cuối tuần không có người -> nới trần làm mát để tắt chiller

    # --- 5. Hệ thống nước nóng & hằng số vật lý coil ---
    WATER_HEAT_THRESH = 0.015
    WATER_MIN_FRAC = 0.06
    PUMP_MIN_FRAC = 0.12
    PUMP_SCALE = 0.70            # Giảm áp suất bơm theo tải vì công suất bơm ~ dP^1.5
    MAX_DISCHARGE_AIR_K = 308.15
    DEFAULT_VAV_MAX_AIR_FLOW = 2.0
    WATER_FLOW_FACTOR_DEFAULT = 0.108
    AIR_CAP_FACTOR = 1.2 * 1005.0
    WATER_CAP_FACTOR = 4184.0 * 1000.0 / 3600.0
    MAX_RECIRCULATION = 0.70

    TUNABLE_PARAMS = (
        "ZONE_KP_COOL",
        "ZONE_KI_COOL",
        "ZONE_KP_HEAT",
        "ZONE_KI_HEAT",
        "ZONE_INTEGRAL_DECAY",
        "ZONE_MARGIN_COMFORT_K",
        "ZONE_MARGIN_ECO_K",
        "REHEAT_SPLIT",
        "AHU_SAT_MAX_COOL_K",
        "AHU_SAT_KP",
        "AHU_SAT_KI",
        "AHU_PRESSURE_KNEE",
        "PRECOND_MARGIN_K",
        "COLD_PRECOND_OAT_K",
        "COLD_PRECOND_DEEP_OAT_K",
        "ECO_HEAT_RELAX_K",
        "ECO_COOL_RELAX_K",
        "WATER_MIN_FRAC",
        "PUMP_MIN_FRAC",
        "PUMP_SCALE",
    )

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any,
        params: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        merged_params: dict[str, Any] = {}
        if params:
            merged_params.update(params)
        for key in list(kwargs.keys()):
            if key in self.TUNABLE_PARAMS or hasattr(self, key):
                merged_params[key] = kwargs.pop(key)

        super().__init__(building_meta_data, action_spec, **kwargs)

        for key, value in merged_params.items():
            if key in self.TUNABLE_PARAMS or hasattr(self, key):
                setattr(self, key, float(value))

        self.obs_map = {name: i for i, name in enumerate(self.field_names)}
        self.comfort_mode_now_idx = self.obs_map.get("comfort_mode_now")
        self.comfort_mode_soon_idx = self.obs_map.get("comfort_mode_soon")
        self.water_temp_sensor_idx = self.obs_map.get(
            "hws_supply_water_temperature_sensor"
        )

        self.vav_flow_idx: dict[str, int | None] = {}
        for ctrl in self.ahu_controllers:
            for vav_id, _, _ in ctrl["zones"]:
                self.vav_flow_idx[vav_id] = self.obs_map.get(
                    f"{vav_id}_supply_air_flowrate_setpoint"
                )

        self._init_zone_pi_state()

    def _init_zone_pi_state(self) -> None:
        self.zone_integrals: dict[str, float] = {}
        for ctrl in getattr(self, "ahu_controllers", []):
            for vav_id, _, _ in ctrl["zones"]:
                self.zone_integrals[vav_id] = 0.0
        self.ahu_sat_drop: list[float] = [
            0.0 for _ in getattr(self, "ahu_controllers", [])
        ]
        self._last_water_frac = 0.0
        self._last_pump_frac = 0.0

    def reset(self) -> None:
        super().reset()
        self._init_zone_pi_state()

    def _get_vav_max_flow(self, obs: np.ndarray, vav_id: str) -> float:
        idx = self.vav_flow_idx.get(vav_id)
        if idx is not None and idx < len(obs):
            val = float(obs[idx])
            if np.isfinite(val) and 0.05 <= val <= 50.0:
                return val
        return self.DEFAULT_VAV_MAX_AIR_FLOW

    def _get_min_oat(self, obs: np.ndarray) -> float | None:
        oats = []
        for ctrl in self.ahu_controllers:
            oat_idx = ctrl.get("oat_idx")
            if oat_idx is not None and oat_idx < len(obs):
                val = float(obs[oat_idx])
                if np.isfinite(val):
                    oats.append(val)
        return float(min(oats)) if oats else None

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

        # Mồi sưởi đa chặng vào sáng sớm khi thời tiết lạnh để tránh thiếu nhiệt lúc 06:00
        min_oat = self._get_min_oat(obs)
        h1 = (self.morning_start_hour - 2) % 24
        h2 = (self.morning_start_hour - 3) % 24
        if is_weekday and min_oat is not None and min_oat < self.COLD_PRECOND_OAT_K:
            if hour == h1:
                return False, True, (c_low - 0.10, c_high + 1.5), False
            if hour == h2 and min_oat < self.COLD_PRECOND_DEEP_OAT_K:
                return False, True, (c_low - 1.00, c_high + 2.0), False

        e_low, e_high = self.eco_temp_window
        return (
            False,
            False,
            (e_low - self.ECO_HEAT_RELAX_K, e_high + self.ECO_COOL_RELAX_K),
            False,
        )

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

    def _update_zone_pi(
        self,
        vav_id: str,
        zone_temp: float,
        lo: float,
        hi: float,
        margin: float,
        is_comfort_active: bool = True,
    ) -> tuple[float, float]:
        """Cập nhật vòng PI riêng cho từng zone (u > 0: sưởi, u < 0: làm mát)."""
        eff_margin = min(margin, max(0.0, 0.35 * (hi - lo)))
        target_lo = lo + eff_margin
        target_hi = hi - eff_margin

        if zone_temp < target_lo:
            err = target_lo - zone_temp
            kp = self.ZONE_KP_HEAT
            ki = self.ZONE_KI_HEAT
        elif zone_temp > target_hi:
            err = target_hi - zone_temp
            kp = self.ZONE_KP_COOL
            ki = self.ZONE_KI_COOL
        else:
            err = 0.0
            kp = self.ZONE_KP_COOL
            ki = self.ZONE_KI_COOL

        integ = self.zone_integrals.get(vav_id, 0.0)
        if not is_comfort_active and err == 0.0:
            # Ngoài giờ và nằm gọn trong dải eco: xả nhanh tích phân ban ngày để tắt hẳn AHU
            integ = integ * 0.5
        elif err != 0.0 and (integ * err < 0.0):
            integ = integ * 0.70 + ki * err
        else:
            integ = integ * self.ZONE_INTEGRAL_DECAY + ki * err
        integ = float(
            np.clip(integ, -self.ZONE_INTEGRAL_LIMIT, self.ZONE_INTEGRAL_LIMIT)
        )
        self.zone_integrals[vav_id] = integ

        u = float(np.clip(kp * err + integ, -1.0, 1.0))
        if not is_comfort_active and err == 0.0 and abs(u) < 0.15:
            u = 0.0
        raw_err = self._deadband_error(zone_temp, lo, hi)
        return u, raw_err

    def _recirculation_with_pressure(
        self,
        obs: np.ndarray,
        ctrl: Mapping[str, Any],
        target_sat_k: float,
        low: float,
        pressure_norm: float,
    ) -> float:
        """Economizer tỷ lệ có tính breakeven áp suất quạt."""
        oat_idx = ctrl.get("oat_idx")
        if oat_idx is None:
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

        target = max(target_sat_k, low)
        if inside <= target:
            return 1.0

        f = (inside - target) / (inside - outside)
        recirculation = float(np.clip(1.0 - f, 0.0, 1.0))
        return 2.0 * recirculation - 1.0

    def _actual_supply_air_temp(
        self,
        obs: np.ndarray,
        ctrl: Mapping[str, Any],
        target_sat_k: float,
        recirc_norm: float,
        zone_temps: list[float],
    ) -> float:
        """Ước lượng nhiệt độ gió trộn thực tế đi vào các hộp VAV."""
        t_ret = float(np.mean(zone_temps)) if zone_temps else 294.0
        oat_idx = ctrl.get("oat_idx")
        if oat_idx is None or oat_idx >= len(obs) or not np.isfinite(obs[oat_idx]):
            return target_sat_k
        t_out = float(obs[oat_idx])
        recirc_frac = min(self.MAX_RECIRCULATION, max(0.0, 0.5 * (recirc_norm + 1.0)))
        t_mixed = recirc_frac * t_ret + (1.0 - recirc_frac) * t_out
        return float(min(t_mixed, target_sat_k))

    def _optimal_heating_flow(
        self,
        sat_actual_k: float,
        water_k: float,
        reheat: float,
        pump_frac: float,
        vav_max_flow: float,
    ) -> float:
        """Lưu lượng gió tối ưu (m3/s) để coil đạt tối đa nhiệt mà gió xả vẫn đạt ~308 K."""
        if water_k <= sat_actual_k or sat_actual_k >= self.MAX_DISCHARGE_AIR_K - 0.5:
            return 0.0
        dp_bar = max(0.5, 20.0 * pump_frac)
        c_water = (
            self.WATER_CAP_FACTOR
            * self.WATER_FLOW_FACTOR_DEFAULT
            * reheat
            * float(np.sqrt(dp_bar))
        )
        c_air_opt = (
            c_water
            * (water_k - sat_actual_k)
            / max(1.0, self.MAX_DISCHARGE_AIR_K - sat_actual_k)
        )
        flow_opt = 0.90 * c_air_opt / self.AIR_CAP_FACTOR
        return float(np.clip(flow_opt, 0.0, vav_max_flow))

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        is_comfort_now, is_precond, (low_temp, high_temp), use_sensor_band = (
            self._get_schedule_targets(obs)
        )
        is_comfort_active = is_comfort_now or is_precond
        margin = (
            self.ZONE_MARGIN_COMFORT_K if is_comfort_active else self.ZONE_MARGIN_ECO_K
        )

        continuous = np.zeros(self.n_continuous, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)

        for idx in self.recirculation_indices:
            continuous[idx] = np.float32(1.0)

        water_k = 335.0
        if self.water_temp_sensor_idx is not None and self.water_temp_sensor_idx < len(obs):
            wk = float(obs[self.water_temp_sensor_idx])
            if np.isfinite(wk) and wk > 250.0:
                water_k = wk

        all_heat_u: list[float] = []
        max_heat_u = 0.0
        max_heat_raw_err = 0.0
        any_heat_demand = False

        pressure_floor_ratio = float(
            np.sqrt(MIN_STATIC_PRESSURE_PA / STATIC_PRESSURE_MAX_PA)
        )

        for i, ctrl in enumerate(self.ahu_controllers):
            if not ctrl["zone_obs_indices"]:
                continue

            zone_signals: list[tuple[str, float, float, float, float, dict[str, int]]] = []
            zone_temps: list[float] = []
            max_cool_u = 0.0
            ahu_max_heat_u = 0.0
            worst_cool_over = 0.0
            worst_heat_under = 0.0

            for vav_id, obs_idx, action_indices in ctrl["zones"]:
                zone_temp = self._denormalize_zone_temp(float(obs[obs_idx]))
                zone_temps.append(zone_temp)
                lo, hi = self._effective_zone_band(
                    obs, vav_id, low_temp, high_temp, use_sensor_band
                )
                u_z, raw_err = self._update_zone_pi(
                    vav_id, zone_temp, lo, hi, margin, is_comfort_active=is_comfort_active
                )
                vav_max_flow = self._get_vav_max_flow(obs, vav_id)
                zone_signals.append(
                    (vav_id, zone_temp, u_z, raw_err, vav_max_flow, action_indices)
                )

                if u_z < -self.ZONE_IDLE_THRESH:
                    max_cool_u = max(max_cool_u, -u_z)
                elif u_z > self.ZONE_IDLE_THRESH:
                    ahu_max_heat_u = max(ahu_max_heat_u, u_z)

                if raw_err < 0.0:
                    worst_cool_over = max(worst_cool_over, -raw_err)
                elif raw_err > 0.0:
                    worst_heat_under = max(worst_heat_under, raw_err)

            ahu_needs_cool = (worst_cool_over > 0.0) or (
                max_cool_u > self.AHU_OFF_THRESH and worst_heat_under < 0.5
            )
            ahu_needs_heat = ahu_max_heat_u > self.AHU_OFF_THRESH

            if not ahu_needs_cool and not ahu_needs_heat:
                self.ahu_sat_drop[i] *= 0.8
                continuous[ctrl["temp_idx"]] = np.float32(-1.0)
                if ctrl["pressure_idx"] is not None:
                    continuous[ctrl["pressure_idx"]] = np.float32(-1.0)
                if ctrl.get("recirc_idx") is not None:
                    continuous[ctrl["recirc_idx"]] = np.float32(1.0)
                discrete[ctrl["run_discrete_idx"]] = np.int32(0)

                for _, _, _, _, _, action_indices in zone_signals:
                    d_idx = action_indices.get("supply_air_damper_percentage_command")
                    r_idx = action_indices.get("reheat_valve_percentage_command")
                    if d_idx is not None:
                        continuous[d_idx] = np.float32(-1.0)
                    if r_idx is not None:
                        continuous[r_idx] = np.float32(-1.0)
                continue

            discrete[ctrl["run_discrete_idx"]] = np.int32(1)
            max_drop = self.AHU_SAT_MAX_COOL_K - SUPPLY_AIR_MIN_K

            if ahu_needs_cool:
                if worst_cool_over > 0.0:
                    delta_drop = self.AHU_SAT_KI * min(3.0, worst_cool_over + 0.5)
                elif max_cool_u > 0.60:
                    delta_drop = self.AHU_SAT_KI * (max_cool_u - 0.50)
                elif max_cool_u < 0.30:
                    delta_drop = -0.20
                else:
                    delta_drop = 0.0

                self.ahu_sat_drop[i] = float(
                    np.clip(self.ahu_sat_drop[i] + delta_drop, 0.0, max_drop)
                )
                target_sat_k = float(
                    np.clip(
                        self.AHU_SAT_MAX_COOL_K
                        - self.ahu_sat_drop[i]
                        - self.AHU_SAT_KP * worst_cool_over,
                        SUPPLY_AIR_MIN_K,
                        SUPPLY_AIR_MAX_K,
                    )
                )
                temp_norm = float(
                    np.clip(
                        2.0 * (target_sat_k - SUPPLY_AIR_MIN_K)
                        / (SUPPLY_AIR_MAX_K - SUPPLY_AIR_MIN_K)
                        - 1.0,
                        -1.0,
                        1.0,
                    )
                )
            else:
                self.ahu_sat_drop[i] *= 0.8
                target_sat_k = SUPPLY_AIR_MAX_K
                temp_norm = 1.0

            continuous[ctrl["temp_idx"]] = np.float32(temp_norm)

            recirc_est = (
                self._recirculation_with_pressure(obs, ctrl, target_sat_k, low_temp, -0.8)
                if ahu_needs_cool
                else 1.0
            )
            sat_actual_k = self._actual_supply_air_temp(
                obs, ctrl, target_sat_k, recirc_est, zone_temps
            )

            cool_excess = (
                max(0.0, max_cool_u - self.AHU_PRESSURE_KNEE)
                / max(1e-6, 1.0 - self.AHU_PRESSURE_KNEE)
                if ahu_needs_cool
                else 0.0
            )
            cool_pressure_pa = MIN_STATIC_PRESSURE_PA + cool_excess * (
                STATIC_PRESSURE_MAX_PA - MIN_STATIC_PRESSURE_PA
            )

            heat_pressure_pa = MIN_STATIC_PRESSURE_PA
            zone_heat_flows: dict[str, tuple[float, float]] = {}

            for vav_id, _, u_z, raw_err, vav_max_flow, _ in zone_signals:
                if u_z > self.ZONE_IDLE_THRESH:
                    any_heat_demand = True
                    all_heat_u.append(u_z)
                    max_heat_u = max(max_heat_u, u_z)
                    if raw_err > 0.0:
                        max_heat_raw_err = max(max_heat_raw_err, raw_err)

                    reheat = min(1.0, u_z / self.REHEAT_SPLIT)
                    if ahu_needs_cool and worst_cool_over > 0.3 and raw_err <= 0.2:
                        flow_target = 0.0
                    elif u_z > self.REHEAT_SPLIT:
                        flow_opt = self._optimal_heating_flow(
                            sat_actual_k=sat_actual_k,
                            water_k=water_k,
                            reheat=reheat,
                            pump_frac=max(self.PUMP_MIN_FRAC, self._last_pump_frac),
                            vav_max_flow=vav_max_flow,
                        )
                        frac = (u_z - self.REHEAT_SPLIT) / (1.0 - self.REHEAT_SPLIT)
                        flow_target = frac * flow_opt
                    else:
                        flow_target = 0.0

                    if flow_target > vav_max_flow * pressure_floor_ratio:
                        req_p = STATIC_PRESSURE_MAX_PA * (flow_target / vav_max_flow) ** 2
                        heat_pressure_pa = max(
                            heat_pressure_pa,
                            float(np.clip(req_p, MIN_STATIC_PRESSURE_PA, STATIC_PRESSURE_MAX_PA)),
                        )
                    zone_heat_flows[vav_id] = (flow_target, reheat)

            pressure_pa = max(cool_pressure_pa, heat_pressure_pa)
            pressure_norm = float(
                np.clip(2.0 * (pressure_pa / STATIC_PRESSURE_MAX_PA) - 1.0, -0.8, 1.0)
            )
            sqrt_p_ratio = float(np.sqrt(pressure_pa / STATIC_PRESSURE_MAX_PA))

            for vav_id, zone_temp, u_z, _, vav_max_flow, action_indices in zone_signals:
                d_idx = action_indices.get("supply_air_damper_percentage_command")
                r_idx = action_indices.get("reheat_valve_percentage_command")

                if u_z < -self.ZONE_IDLE_THRESH:
                    cool_u = -u_z
                    air_can_cool = ahu_needs_cool and (sat_actual_k < zone_temp - 0.15)
                    damper = (
                        min(1.0, cool_u / self.AHU_PRESSURE_KNEE)
                        if air_can_cool
                        else 0.0
                    )
                    reheat = 0.0
                elif vav_id in zone_heat_flows:
                    flow_target, reheat = zone_heat_flows[vav_id]
                    flow_at_p = max(1e-6, vav_max_flow * sqrt_p_ratio)
                    damper = float(np.clip(flow_target / flow_at_p, 0.0, 1.0))
                else:
                    damper = 0.0
                    reheat = 0.0

                if d_idx is not None:
                    continuous[d_idx] = np.float32(2.0 * damper - 1.0)
                if r_idx is not None:
                    continuous[r_idx] = np.float32(2.0 * reheat - 1.0)

            if ctrl["pressure_idx"] is not None:
                continuous[ctrl["pressure_idx"]] = np.float32(pressure_norm)

            if ctrl.get("recirc_idx") is not None:
                if ahu_needs_cool:
                    recirc = self._recirculation_with_pressure(
                        obs, ctrl, target_sat_k, low_temp, pressure_norm
                    )
                else:
                    recirc = 1.0
                continuous[ctrl["recirc_idx"]] = np.float32(recirc)

        if any_heat_demand and max_heat_u > self.WATER_HEAT_THRESH:
            mean_heat_u = float(np.mean(all_heat_u)) if all_heat_u else 0.0
            water_frac = float(
                np.clip(
                    max(
                        self.WATER_MIN_FRAC,
                        0.80 * max_heat_u + 0.20 * mean_heat_u,
                        min(1.0, max_heat_raw_err / 2.5),
                    ),
                    0.0,
                    1.0,
                )
            )
            pump_frac = float(
                np.clip(
                    max(
                        self.PUMP_MIN_FRAC,
                        self.PUMP_SCALE * max_heat_u,
                        min(1.0, max_heat_raw_err / 2.0),
                    ),
                    0.0,
                    1.0,
                )
            )
            self._last_water_frac = water_frac
            self._last_pump_frac = pump_frac
            if self.water_temp_idx is not None:
                continuous[self.water_temp_idx] = np.float32(2.0 * water_frac - 1.0)
            if self.water_pressure_idx is not None:
                continuous[self.water_pressure_idx] = np.float32(2.0 * pump_frac - 1.0)
            if 0 <= self.water_discrete_idx < self.n_discrete:
                discrete[self.water_discrete_idx] = np.int32(1)
        else:
            self._last_water_frac = 0.0
            self._last_pump_frac = 0.0
            if self.water_temp_idx is not None:
                continuous[self.water_temp_idx] = np.float32(-1.0)
            if self.water_pressure_idx is not None:
                continuous[self.water_pressure_idx] = np.float32(-1.0)
            if 0 <= self.water_discrete_idx < self.n_discrete:
                discrete[self.water_discrete_idx] = np.int32(0)

        continuous = np.clip(continuous, np.float32(-1.0), np.float32(1.0))
        return {"continuous_action": continuous, "discrete_action": discrete}
