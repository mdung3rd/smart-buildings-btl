"""Hướng TV3: dò tham số và nâng cấp điều khiển trên nền pid_water của ban tổ chức (Apache-2.0)."""
from typing import Any

import numpy as np

from smart_buildings.baselines.pid_plus import (
    ECON_K_PER_PA,
    MIN_STATIC_PRESSURE_PA,
    PIDWorstZonePolicy,
    PIDEconomizerPolicy,
    PIDProportionalReheatPolicy,
    PIDWaterResetPolicy,
    STATIC_PRESSURE_MAX_PA,
    SUPPLY_AIR_MAX_K,
    SUPPLY_AIR_MIN_K,
)

class TV3Policy(PIDWaterResetPolicy):
    # Ứng viên 1: bật 2 công tắc, giữ nguyên các số khác
    USE_SENSOR_BAND = True
    USE_WORST_ZONE = True

    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)

    @property
    def name(self) -> str:
        return "tv3"
    
class TV3BandOnly(PIDWaterResetPolicy):
    USE_SENSOR_BAND = True
    USE_WORST_ZONE = False

    @property
    def name(self) -> str:
        return "tv3_band"


class TV3WorstOnly(PIDWaterResetPolicy):
    USE_SENSOR_BAND = False
    USE_WORST_ZONE = True

    @property
    def name(self) -> str:
        return "tv3_worst"

class TV3Reset2(PIDWaterResetPolicy):
    USE_WORST_ZONE = True
    RESET_FULL_K = 2.0

    @property
    def name(self) -> str:
        return "tv3_reset2"


class TV3Reset8(PIDWaterResetPolicy):
    USE_WORST_ZONE = True
    RESET_FULL_K = 8.0

    @property
    def name(self) -> str:
        return "tv3_reset8"

class TV3Layer1(PIDWorstZonePolicy):
    """Chỉ vòng PID theo vùng tệ nhất; không kinh tế gió, van sưởi bật/tắt, không reset nước."""

    @property
    def name(self) -> str:
        return "tv3_l1"


class TV3Layer2(PIDEconomizerPolicy):
    """Layer1 + kinh tế gió."""
    USE_WORST_ZONE = True

    @property
    def name(self) -> str:
        return "tv3_l2"


class TV3Layer3(PIDProportionalReheatPolicy):
    """Layer2 + van sưởi theo tỷ lệ (chưa reset nước)."""
    USE_WORST_ZONE = True

    @property
    def name(self) -> str:
        return "tv3_l3"

class TV3Reheat1(PIDWaterResetPolicy):
    USE_WORST_ZONE = True
    REHEAT_FULL_K = 1.0

    @property
    def name(self) -> str:
        return "tv3_rh1"


class TV3Reheat05(PIDWaterResetPolicy):
    USE_WORST_ZONE = True
    REHEAT_FULL_K = 0.5

    @property
    def name(self) -> str:
        return "tv3_rh05"

class TV3Quantile(PIDWaterResetPolicy):
    """pid_water, nhưng AHU quyết định theo độ lệch ở phân vị q của các vùng
    (xếp theo độ lớn), thay vì vùng lệch nhiều nhất."""
    WORST_QUANTILE = 0.75

    def _ahu_error(self, obs, ctrl, low, high):
        errs = []
        for vav_id, obs_idx, _ in ctrl["zones"]:
            lo, hi = self._zone_band(obs, vav_id, low, high)
            errs.append(self._deadband_error(
                self._denormalize_zone_temp(obs[obs_idx]), lo, hi))
        if not errs:
            return 0.0
        errs.sort(key=abs)
        k = int(round(self.WORST_QUANTILE * (len(errs) - 1)))
        return errs[k]

    @property
    def name(self) -> str:
        return "tv3_q"


class TV3Q50(TV3Quantile):
    WORST_QUANTILE = 0.50

    @property
    def name(self) -> str:
        return "tv3_q50"


class TV3Q75(TV3Quantile):
    WORST_QUANTILE = 0.75

    @property
    def name(self) -> str:
        return "tv3_q75"


class TV3Q90(TV3Quantile):
    WORST_QUANTILE = 0.90

    @property
    def name(self) -> str:
        return "tv3_q90"


class TV3Q100(TV3Quantile):
    WORST_QUANTILE = 1.00   

    @property
    def name(self) -> str:
        return "tv3_q100"

class TV3Q25(TV3Quantile):
    WORST_QUANTILE = 0.25

    @property
    def name(self) -> str:
        return "tv3_q25"


class TV3Q35(TV3Quantile):
    WORST_QUANTILE = 0.35

    @property
    def name(self) -> str:
        return "tv3_q35"


class TV3ZonePI(TV3Q50):
    """Bước 1 (Tầng 1): mở rộng TV3Q50 bằng vòng PI riêng cho từng vùng trong giờ làm việc.

    - Giờ làm việc (gồm PRECOND_HOURS giờ làm ấm/mát trước):
      + Mỗi VAV chạy vòng PI riêng theo độ lệch so với tâm dải tiện nghi (chống wind-up).
      + Damper mở theo |u|, van reheat mở theo max(0, u).
      + AHU duy trì chạy, nhiệt gió cấp lấy theo phân vị SUPPLY_QUANTILE của u các vùng,
        áp suất quạt giữ ở mức thấp WORK_PRESSURE_NORM.
      + Hệ nước nóng chỉ bật khi có vùng cần sưởi, nhiệt độ nước tỷ lệ theo nhu cầu reheat.
    - Ngoài giờ làm việc (đêm & cuối tuần): giảm dần bộ tích phân và dùng lại logic TV3Q50.
    """

    ZONE_KP: float = 0.10
    ZONE_KI: float = 0.005
    ZONE_INT_LIMIT: float = 200.0
    PRECOND_HOURS: int = 1
    WORK_PRESSURE_NORM: float = -1.0
    SUPPLY_QUANTILE: float = 0.50
    WATER_REHEAT_GAIN: float = 1.5
    WATER_MAX_WEIGHT: float = 0.5
    NIGHT_INT_DECAY: float = 0.90

    @property
    def name(self) -> str:
        return "tv3_zpi"

    def reset(self) -> None:
        super().reset()
        self._zone_int: dict[str, float] = {}

    def get_action(self, obs: np.ndarray) -> dict[str, Any]:
        hour, day = self._get_hour_and_day(obs)
        is_weekday = day < 5
        start_h = max(0, self.morning_start_hour - self.PRECOND_HOURS)
        is_active_work = is_weekday and (start_h <= hour < self.evening_start_hour)

        if not is_active_work:
            for vav_id in self._zone_int:
                self._zone_int[vav_id] *= self.NIGHT_INT_DECAY
            return super().get_action(obs)

        low_temp, high_temp = self.comfort_temp_window
        continuous = np.zeros(self.n_continuous, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)

        for idx in self.recirculation_indices:
            continuous[idx] = 1.0

        all_zone_us: list[float] = []

        for ctrl in self.ahu_controllers:
            if not ctrl["zones"]:
                continue

            ahu_zone_us: list[float] = []
            for vav_id, obs_idx, action_indices in ctrl["zones"]:
                temp = self._denormalize_zone_temp(float(obs[obs_idx]))
                if hour >= self.morning_start_hour:
                    lo, hi = self._zone_band(obs, vav_id, low_temp, high_temp)
                else:
                    # Giai đoạn khởi động trước: luôn kéo về comfort_temp_window (cảm biến lúc này vẫn ở dải eco)
                    lo, hi = low_temp, high_temp
                target = 0.5 * (lo + hi)
                err = target - temp  # > 0: cần sưởi, < 0: cần làm mát

                integ = self._zone_int.get(vav_id, 0.0)
                u_raw = self.ZONE_KP * err + self.ZONE_KI * integ
                u = float(np.clip(u_raw, -1.0, 1.0))

                # Tích phân có điều kiện (chống wind-up khi đầu ra đã bão hòa cùng chiều)
                if not ((u_raw >= 1.0 and err > 0.0) or (u_raw <= -1.0 and err < 0.0)):
                    integ = float(
                        np.clip(integ + err, -self.ZONE_INT_LIMIT, self.ZONE_INT_LIMIT)
                    )
                self._zone_int[vav_id] = integ

                if action_indices:
                    damper_idx = action_indices.get("supply_air_damper_percentage_command")
                    if damper_idx is not None:
                        continuous[damper_idx] = np.float32(2.0 * abs(u) - 1.0)
                    reheat_idx = action_indices.get("reheat_valve_percentage_command")
                    if reheat_idx is not None:
                        continuous[reheat_idx] = np.float32(2.0 * max(0.0, u) - 1.0)

                ahu_zone_us.append(u)
                all_zone_us.append(u)

            u_ahu = float(np.quantile(ahu_zone_us, self.SUPPLY_QUANTILE))
            continuous[ctrl["temp_idx"]] = np.float32(np.clip(u_ahu, -1.0, 1.0))
            if ctrl["pressure_idx"] is not None:
                continuous[ctrl["pressure_idx"]] = np.float32(self.WORK_PRESSURE_NORM)
            if ctrl.get("recirc_idx") is not None:
                continuous[ctrl["recirc_idx"]] = np.float32(1.0)
            discrete[ctrl["run_discrete_idx"]] = 1

        reheat_demands = [max(0.0, u) for u in all_zone_us]
        max_rh = max(reheat_demands) if reheat_demands else 0.0
        mean_rh = float(np.mean(reheat_demands)) if reheat_demands else 0.0
        any_heat = max_rh > 0.01

        if self.water_temp_idx is not None:
            if any_heat:
                frac = float(
                    np.clip(
                        max(self.WATER_REHEAT_GAIN * mean_rh, self.WATER_MAX_WEIGHT * max_rh),
                        0.0,
                        1.0,
                    )
                )
                continuous[self.water_temp_idx] = np.float32(2.0 * frac - 1.0)
            else:
                continuous[self.water_temp_idx] = np.float32(-1.0)
        if self.water_pressure_idx is not None:
            continuous[self.water_pressure_idx] = np.float32(1.0 if any_heat else -1.0)
        if 0 <= self.water_discrete_idx < self.n_discrete:
            discrete[self.water_discrete_idx] = 1 if any_heat else 0

        return {"continuous_action": continuous, "discrete_action": discrete}


class TV3ZonePIv2(TV3ZonePI):
    """Bước 3 (Tầng 1): mở rộng TV3ZonePI thêm 3 cơ chế tiết kiệm năng lượng tự viết:

    1. Dịch mục tiêu tiết kiệm theo từng vùng (EMA của u đẩy target về biên rẻ của dải tiện nghi).
    2. Hạ ngưỡng sưởi cuối tuần (WEEKEND_HEAT_SETBACK_K) vì thứ 7/CN không có người.
    3. Giữ AHU đang làm mát chạy ổn định ngoài giờ (COOL_HOLD_STEPS) + giải chuẩn hóa
       nhiệt độ ngoài trời (Kelvin) cho economizer.
    """

    ZONE_SHIFT_K: float = 0.6
    ZONE_MARGIN_K: float = 0.3
    ZONE_EMA_STEPS: int = 144
    WEEKEND_HEAT_SETBACK_K: float = 6.0
    COOL_HOLD_STEPS: int = 288

    @property
    def name(self) -> str:
        return "tv3_zpi2"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        oat_meta = self.observation_normalization_metadata.get(
            "outside_air_temperature_sensor"
        )
        if oat_meta is not None:
            self._oat_mean = float(oat_meta["sample_mean"])
            self._oat_std = float(oat_meta["sample_std"])
        else:
            self._oat_mean = None
            self._oat_std = None

    def reset(self) -> None:
        super().reset()
        self._zone_u_ema: dict[str, float] = {}
        self._cool_hold_rem: dict[int, int] = {}
        self._cool_hold_cmd: dict[int, tuple[float, float, float]] = {}

    def _denormalize_oat(self, raw_val: float) -> float:
        if not np.isfinite(raw_val):
            return raw_val
        if raw_val < 150.0 and self._oat_mean is not None and self._oat_std is not None:
            return raw_val * self._oat_std + self._oat_mean
        return raw_val

    def _econ_recirc(
        self, obs: np.ndarray, ctrl: dict[str, Any], u: float, low: float, pressure_norm: float
    ) -> float:
        oat_idx = ctrl.get("oat_idx")
        if u >= 0.0 or oat_idx is None:
            return 1.0
        outside = self._denormalize_oat(float(obs[oat_idx]))
        inside = float(
            np.mean([self._denormalize_zone_temp(float(obs[j])) for j in ctrl["zone_obs_indices"]])
        )
        if not np.isfinite(outside) or outside >= inside:
            return 1.0
        pressure_pa = max(
            (pressure_norm + 1.0) * 0.5 * STATIC_PRESSURE_MAX_PA,
            MIN_STATIC_PRESSURE_PA,
        )
        if (inside - outside) <= pressure_pa * ECON_K_PER_PA:
            return 1.0
        target = SUPPLY_AIR_MIN_K + (u + 1.0) * 0.5 * (SUPPLY_AIR_MAX_K - SUPPLY_AIR_MIN_K)
        target = max(target, low)
        if inside <= target:
            return 1.0
        f = (inside - target) / (inside - outside)
        recirc = float(np.clip(1.0 - f, 0.0, 1.0))
        return float(2.0 * recirc - 1.0)

    def _recirculation(self, obs, ctrl, u: float, low: float, high: float) -> float:
        return self._econ_recirc(obs, ctrl, u, low, self._commanded_pressure(u))

    def get_action(self, obs: np.ndarray) -> dict[str, Any]:
        hour, day = self._get_hour_and_day(obs)
        is_weekday = day < 5
        start_h = max(0, self.morning_start_hour - self.PRECOND_HOURS)
        is_active_work = is_weekday and (start_h <= hour < self.evening_start_hour)

        if not is_active_work:
            for vav_id in self._zone_int:
                self._zone_int[vav_id] *= self.NIGHT_INT_DECAY

            orig_eco = self.eco_temp_window
            if not is_weekday and self.WEEKEND_HEAT_SETBACK_K > 0.0:
                self.eco_temp_window = (
                    orig_eco[0] - self.WEEKEND_HEAT_SETBACK_K,
                    orig_eco[1],
                )
            try:
                action = TV3Q50.get_action(self, obs)
            finally:
                self.eco_temp_window = orig_eco

            if self.COOL_HOLD_STEPS > 0:
                cont = action["continuous_action"]
                disc = action["discrete_action"]
                for i, ctrl in enumerate(self.ahu_controllers):
                    if not ctrl["zone_obs_indices"]:
                        continue
                    r_idx = ctrl["run_discrete_idx"]
                    t_idx = ctrl["temp_idx"]
                    p_idx = ctrl["pressure_idx"]
                    rc_idx = ctrl.get("recirc_idx")
                    is_on = int(disc[r_idx]) == 1
                    u_cmd = float(cont[t_idx])
                    if is_on and u_cmd < 0.0:
                        p_val = float(cont[p_idx]) if p_idx is not None else -1.0
                        rc_val = float(cont[rc_idx]) if rc_idx is not None else 1.0
                        self._cool_hold_cmd[i] = (u_cmd, p_val, rc_val)
                        self._cool_hold_rem[i] = self.COOL_HOLD_STEPS
                    elif is_on and u_cmd >= 0.0:
                        self._cool_hold_rem[i] = 0
                    elif self._cool_hold_rem.get(i, 0) > 0 and i in self._cool_hold_cmd:
                        u_h, p_h, rc_h = self._cool_hold_cmd[i]
                        disc[r_idx] = 1
                        cont[t_idx] = np.float32(u_h)
                        if p_idx is not None:
                            cont[p_idx] = np.float32(p_h)
                        if rc_idx is not None:
                            cont[rc_idx] = np.float32(rc_h)
                        self._cool_hold_rem[i] -= 1
            return action

        # Giờ làm việc: reset cooling hold, chạy Per-zone PI + dịch mục tiêu tiết kiệm
        self._cool_hold_rem.clear()
        low_temp, high_temp = self.comfort_temp_window
        continuous = np.zeros(self.n_continuous, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        for idx in self.recirculation_indices:
            continuous[idx] = 1.0

        alpha = 1.0 / max(1, self.ZONE_EMA_STEPS)
        all_zone_us: list[float] = []

        for ctrl in self.ahu_controllers:
            if not ctrl["zones"]:
                continue

            ahu_zone_us: list[float] = []
            for vav_id, obs_idx, action_indices in ctrl["zones"]:
                temp = self._denormalize_zone_temp(float(obs[obs_idx]))
                if hour >= self.morning_start_hour:
                    lo, hi = self._zone_band(obs, vav_id, low_temp, high_temp)
                else:
                    # Giai đoạn khởi động trước: luôn kéo về comfort_temp_window (cảm biến lúc này vẫn ở dải eco)
                    lo, hi = low_temp, high_temp
                mid = 0.5 * (lo + hi)
                ema = self._zone_u_ema.get(vav_id, 0.0)
                shift = -self.ZONE_SHIFT_K * float(np.clip(ema, -1.0, 1.0))
                lo_lim = min(mid, lo + self.ZONE_MARGIN_K)
                hi_lim = max(mid, hi - self.ZONE_MARGIN_K)
                target = float(np.clip(mid + shift, lo_lim, hi_lim))

                err = target - temp
                integ = self._zone_int.get(vav_id, 0.0)
                u_raw = self.ZONE_KP * err + self.ZONE_KI * integ
                u = float(np.clip(u_raw, -1.0, 1.0))

                if not ((u_raw >= 1.0 and err > 0.0) or (u_raw <= -1.0 and err < 0.0)):
                    integ = float(
                        np.clip(integ + err, -self.ZONE_INT_LIMIT, self.ZONE_INT_LIMIT)
                    )
                self._zone_int[vav_id] = integ
                self._zone_u_ema[vav_id] = (1.0 - alpha) * ema + alpha * u

                if action_indices:
                    damper_idx = action_indices.get("supply_air_damper_percentage_command")
                    if damper_idx is not None:
                        continuous[damper_idx] = np.float32(2.0 * abs(u) - 1.0)
                    reheat_idx = action_indices.get("reheat_valve_percentage_command")
                    if reheat_idx is not None:
                        continuous[reheat_idx] = np.float32(2.0 * max(0.0, u) - 1.0)

                ahu_zone_us.append(u)
                all_zone_us.append(u)

            u_ahu = float(np.quantile(ahu_zone_us, self.SUPPLY_QUANTILE))
            continuous[ctrl["temp_idx"]] = np.float32(np.clip(u_ahu, -1.0, 1.0))
            if ctrl["pressure_idx"] is not None:
                continuous[ctrl["pressure_idx"]] = np.float32(self.WORK_PRESSURE_NORM)
            if ctrl.get("recirc_idx") is not None:
                continuous[ctrl["recirc_idx"]] = np.float32(
                    self._econ_recirc(obs, ctrl, u_ahu, low_temp, self.WORK_PRESSURE_NORM)
                )
            discrete[ctrl["run_discrete_idx"]] = 1

        reheat_demands = [max(0.0, u) for u in all_zone_us]
        max_rh = max(reheat_demands) if reheat_demands else 0.0
        mean_rh = float(np.mean(reheat_demands)) if reheat_demands else 0.0
        any_heat = max_rh > 0.01

        if self.water_temp_idx is not None:
            if any_heat:
                frac = float(
                    np.clip(
                        max(self.WATER_REHEAT_GAIN * mean_rh, self.WATER_MAX_WEIGHT * max_rh),
                        0.0,
                        1.0,
                    )
                )
                continuous[self.water_temp_idx] = np.float32(2.0 * frac - 1.0)
            else:
                continuous[self.water_temp_idx] = np.float32(-1.0)
        if self.water_pressure_idx is not None:
            continuous[self.water_pressure_idx] = np.float32(1.0 if any_heat else -1.0)
        if 0 <= self.water_discrete_idx < self.n_discrete:
            discrete[self.water_discrete_idx] = 1 if any_heat else 0

        return {"continuous_action": continuous, "discrete_action": discrete}


class TV3ZonePICMAES(TV3ZonePIv2):
    """Bước 5 (Tầng 2): TV3ZonePIv2 với 8 tham số tối ưu tự động bằng CMA-ES trên tập dò 5 khí hậu."""

    ZONE_KP: float = 0.14866
    ZONE_KI: float = 0.01545
    ZONE_SHIFT_K: float = 0.55996
    ZONE_MARGIN_K: float = 0.47032
    SUPPLY_QUANTILE: float = 0.39785
    WATER_REHEAT_GAIN: float = 2.06134
    WATER_MAX_WEIGHT: float = 0.86149
    COOL_HOLD_STEPS: int = 113

    @property
    def name(self) -> str:
        return "tv3_zpi_cmaes"


class TV3ZonePIv3(TV3ZonePICMAES):
    """Bước 7: Khắc phục 3 điểm nghẽn từ log của tv3_zpi_cmaes:

    1. Bật USE_SENSOR_BAND = True để bám đúng dải tiện nghi cảm biến của từng vùng.
    2. Hạ mạnh ngưỡng sưởi nhà trống ban đêm (NIGHT_HEAT_SETBACK_K) và cuối tuần
       (WEEKEND_HEAT_SETBACK_K) để cắt tiêu hao UNOCC, kết hợp khởi động sớm PRECOND_HOURS = 2.
    3. Tăng áp suất quạt có điều kiện khi có vùng lệch sâu ngoài dải tiện nghi (đủ lưu lượng
       gió qua cuộn reheat cho tòa lớn mùa đông), bình thường vẫn giữ mức thấp WORK_PRESSURE_NORM.
    """

    USE_SENSOR_BAND: bool = True
    PRECOND_HOURS: int = 2
    NIGHT_HEAT_SETBACK_K: float = 8.0
    WEEKEND_HEAT_SETBACK_K: float = 15.0
    PRESSURE_BOOST_DEADBAND_K: float = 0.5
    PRESSURE_BOOST_GAIN: float = 0.25
    PRESSURE_BOOST_MAX: float = 0.2

    @property
    def name(self) -> str:
        return "tv3_zpi3"

    def get_action(self, obs: np.ndarray) -> dict[str, Any]:
        hour, day = self._get_hour_and_day(obs)
        is_weekday = day < 5
        start_h = max(0, self.morning_start_hour - self.PRECOND_HOURS)
        is_active_work = is_weekday and (start_h <= hour < self.evening_start_hour)

        if not is_active_work:
            for vav_id in self._zone_int:
                self._zone_int[vav_id] *= self.NIGHT_INT_DECAY

            orig_eco = self.eco_temp_window
            orig_use_sensor = self.USE_SENSOR_BAND
            setback = self.NIGHT_HEAT_SETBACK_K if is_weekday else self.WEEKEND_HEAT_SETBACK_K
            if setback > 0.0:
                self.eco_temp_window = (orig_eco[0] - setback, orig_eco[1])
                self.USE_SENSOR_BAND = False
            try:
                action = TV3Q50.get_action(self, obs)
            finally:
                self.eco_temp_window = orig_eco
                self.USE_SENSOR_BAND = orig_use_sensor

            if self.COOL_HOLD_STEPS > 0:
                cont = action["continuous_action"]
                disc = action["discrete_action"]
                for i, ctrl in enumerate(self.ahu_controllers):
                    if not ctrl["zone_obs_indices"]:
                        continue
                    r_idx = ctrl["run_discrete_idx"]
                    t_idx = ctrl["temp_idx"]
                    p_idx = ctrl["pressure_idx"]
                    rc_idx = ctrl.get("recirc_idx")
                    is_on = int(disc[r_idx]) == 1
                    u_cmd = float(cont[t_idx])
                    if is_on and u_cmd < 0.0:
                        p_val = float(cont[p_idx]) if p_idx is not None else -1.0
                        rc_val = float(cont[rc_idx]) if rc_idx is not None else 1.0
                        self._cool_hold_cmd[i] = (u_cmd, p_val, rc_val)
                        self._cool_hold_rem[i] = self.COOL_HOLD_STEPS
                    elif is_on and u_cmd >= 0.0:
                        self._cool_hold_rem[i] = 0
                    elif self._cool_hold_rem.get(i, 0) > 0 and i in self._cool_hold_cmd:
                        u_h, p_h, rc_h = self._cool_hold_cmd[i]
                        disc[r_idx] = 1
                        cont[t_idx] = np.float32(u_h)
                        if p_idx is not None:
                            cont[p_idx] = np.float32(p_h)
                        if rc_idx is not None:
                            cont[rc_idx] = np.float32(rc_h)
                        self._cool_hold_rem[i] -= 1
            return action

        self._cool_hold_rem.clear()
        low_temp, high_temp = self.comfort_temp_window
        continuous = np.zeros(self.n_continuous, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        for idx in self.recirculation_indices:
            continuous[idx] = 1.0

        alpha = 1.0 / max(1, self.ZONE_EMA_STEPS)
        all_zone_us: list[float] = []

        for ctrl in self.ahu_controllers:
            if not ctrl["zones"]:
                continue

            ahu_zone_us: list[float] = []
            max_band_excursion = 0.0

            for vav_id, obs_idx, action_indices in ctrl["zones"]:
                temp = self._denormalize_zone_temp(float(obs[obs_idx]))
                if hour >= self.morning_start_hour:
                    lo, hi = self._zone_band(obs, vav_id, low_temp, high_temp)
                else:
                    # Giai đoạn khởi động trước: luôn kéo về comfort_temp_window (cảm biến lúc này vẫn ở dải eco)
                    lo, hi = low_temp, high_temp
                # Đo mức lệch thực sự ra ngoài dải tiện nghi [lo, hi]
                excursion = abs(self._deadband_error(temp, lo, hi))
                if excursion > max_band_excursion:
                    max_band_excursion = excursion

                mid = 0.5 * (lo + hi)
                ema = self._zone_u_ema.get(vav_id, 0.0)
                shift = -self.ZONE_SHIFT_K * float(np.clip(ema, -1.0, 1.0))
                lo_lim = min(mid, lo + self.ZONE_MARGIN_K)
                hi_lim = max(mid, hi - self.ZONE_MARGIN_K)
                target = float(np.clip(mid + shift, lo_lim, hi_lim))

                err = target - temp
                integ = self._zone_int.get(vav_id, 0.0)
                u_raw = self.ZONE_KP * err + self.ZONE_KI * integ
                u = float(np.clip(u_raw, -1.0, 1.0))

                if not ((u_raw >= 1.0 and err > 0.0) or (u_raw <= -1.0 and err < 0.0)):
                    integ = float(
                        np.clip(integ + err, -self.ZONE_INT_LIMIT, self.ZONE_INT_LIMIT)
                    )
                self._zone_int[vav_id] = integ
                self._zone_u_ema[vav_id] = (1.0 - alpha) * ema + alpha * u

                if action_indices:
                    damper_idx = action_indices.get("supply_air_damper_percentage_command")
                    if damper_idx is not None:
                        continuous[damper_idx] = np.float32(2.0 * abs(u) - 1.0)
                    reheat_idx = action_indices.get("reheat_valve_percentage_command")
                    if reheat_idx is not None:
                        continuous[reheat_idx] = np.float32(2.0 * max(0.0, u) - 1.0)

                ahu_zone_us.append(u)
                all_zone_us.append(u)

            u_ahu = float(np.quantile(ahu_zone_us, self.SUPPLY_QUANTILE))
            continuous[ctrl["temp_idx"]] = np.float32(np.clip(u_ahu, -1.0, 1.0))

            # Áp suất quạt: giữ mức thấp khi ổn định, chỉ tăng khi có vùng lệch sâu ngoài dải
            p_cmd = self.WORK_PRESSURE_NORM
            if max_band_excursion > self.PRESSURE_BOOST_DEADBAND_K:
                boost = self.PRESSURE_BOOST_GAIN * (
                    max_band_excursion - self.PRESSURE_BOOST_DEADBAND_K
                )
                p_cmd = float(
                    np.clip(self.WORK_PRESSURE_NORM + boost, -1.0, self.PRESSURE_BOOST_MAX)
                )

            if ctrl["pressure_idx"] is not None:
                continuous[ctrl["pressure_idx"]] = np.float32(p_cmd)
            if ctrl.get("recirc_idx") is not None:
                continuous[ctrl["recirc_idx"]] = np.float32(
                    self._econ_recirc(obs, ctrl, u_ahu, low_temp, p_cmd)
                )
            discrete[ctrl["run_discrete_idx"]] = 1

        reheat_demands = [max(0.0, u) for u in all_zone_us]
        max_rh = max(reheat_demands) if reheat_demands else 0.0
        mean_rh = float(np.mean(reheat_demands)) if reheat_demands else 0.0
        any_heat = max_rh > 0.01

        if self.water_temp_idx is not None:
            if any_heat:
                frac = float(
                    np.clip(
                        max(self.WATER_REHEAT_GAIN * mean_rh, self.WATER_MAX_WEIGHT * max_rh),
                        0.0,
                        1.0,
                    )
                )
                continuous[self.water_temp_idx] = np.float32(2.0 * frac - 1.0)
            else:
                continuous[self.water_temp_idx] = np.float32(-1.0)
        if self.water_pressure_idx is not None:
            continuous[self.water_pressure_idx] = np.float32(1.0 if any_heat else -1.0)
        if 0 <= self.water_discrete_idx < self.n_discrete:
            discrete[self.water_discrete_idx] = 1 if any_heat else 0

        return {"continuous_action": continuous, "discrete_action": discrete}


class TV3ZonePIv3CMAES(TV3ZonePIv3):
    """Bước 9 (Tầng 2 vòng 2): TV3ZonePIv3 với 10 tham số tối ưu bằng CMA-ES trên 6 scenario (Dev +5.8% Holdout)."""

    ZONE_KP: float = 0.12377
    ZONE_KI: float = 0.00847
    ZONE_SHIFT_K: float = 1.1
    ZONE_MARGIN_K: float = 0.57278
    SUPPLY_QUANTILE: float = 0.31873
    WATER_REHEAT_GAIN: float = 1.2636
    COOL_HOLD_STEPS: int = 118
    NIGHT_HEAT_SETBACK_K: float = 5.08286
    WEEKEND_HEAT_SETBACK_K: float = 18.0
    PRESSURE_BOOST_GAIN: float = 0.0

    @property
    def name(self) -> str:
        return "tv3_zpi3_cmaes"


class TV3NeuralPI(TV3ZonePIv3CMAES):
    """Hướng 1 (Residual Neural Policy dùng chung cho mọi AHU + Plant, học bằng CMA-ES).

    - Không phụ thuộc số vùng hay số AHU của tòa nhà (bất biến theo kiến trúc tòa).
    - Khởi tạo W = 0 trùng khớp 100% với TV3ZonePIv3CMAES (mốc 0,01401).
    - 26 trọng số học tự động:
      + W_ahu (2x8 = 16): điều chỉnh động nhiệt gió cấp (du_ahu) và áp suất quạt (p_cmd)
        theo tải PI, mức lệch nóng/lạnh tệ nhất, nhiệt độ ngoài trời, giờ trong ngày và quy mô AHU.
      + W_water (6): điều chỉnh động nhiệt độ nước nóng toàn tòa.
      + W_night (4): điều chỉnh động ngưỡng hạ sưởi ban đêm/cuối tuần.
    """

    N_WEIGHTS: int = 26
    NEURAL_WEIGHTS: tuple[float, ...] = (0.0,) * 26

    @property
    def name(self) -> str:
        return "tv3_neural"

    def _init_weights(self) -> None:
        w = np.asarray(self.NEURAL_WEIGHTS, dtype=np.float64)
        if w.shape != (self.N_WEIGHTS,):
            raise ValueError(f"Expected {self.N_WEIGHTS} weights, got {w.shape}")
        self._w_ahu = w[:16].reshape(2, 8)
        self._w_water = w[16:22]
        self._w_night = w[22:26]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._init_weights()

    def _mean_oat_k(self, obs: np.ndarray) -> float:
        oats = []
        for ctrl in self.ahu_controllers:
            oat_idx = ctrl.get("oat_idx")
            if oat_idx is not None:
                v = self._denormalize_oat(float(obs[oat_idx]))
                if np.isfinite(v):
                    oats.append(v)
        return float(np.mean(oats)) if oats else 290.0

    def get_action(self, obs: np.ndarray) -> dict[str, Any]:
        hour, day = self._get_hour_and_day(obs)
        is_weekday = day < 5
        start_h = max(0, self.morning_start_hour - self.PRECOND_HOURS)
        is_active_work = is_weekday and (start_h <= hour < self.evening_start_hour)

        if not is_active_work:
            for vav_id in self._zone_int:
                self._zone_int[vav_id] *= self.NIGHT_INT_DECAY

            orig_eco = self.eco_temp_window
            orig_use_sensor = self.USE_SENSOR_BAND
            base_setback = self.NIGHT_HEAT_SETBACK_K if is_weekday else self.WEEKEND_HEAT_SETBACK_K

            oat_k = self._mean_oat_k(obs)
            temps = [
                self._denormalize_zone_temp(float(obs[idx]))
                for ctrl in self.ahu_controllers
                for idx in ctrl["zone_obs_indices"]
            ]
            mean_shortfall = (
                float(np.mean([max(0.0, orig_eco[0] - t) for t in temps])) if temps else 0.0
            )
            phi_night = np.array(
                [
                    1.0,
                    1.0 if is_weekday else -1.0,
                    float(np.clip((oat_k - 280.0) / 20.0, -2.0, 1.0)),
                    float(np.clip(mean_shortfall / 5.0, 0.0, 2.0)),
                ],
                dtype=np.float64,
            )
            d_setback = 5.0 * float(np.tanh(self._w_night @ phi_night))
            setback = float(np.clip(base_setback + d_setback, 0.0, 20.0))

            if setback > 0.0:
                self.eco_temp_window = (orig_eco[0] - setback, orig_eco[1])
                self.USE_SENSOR_BAND = False
            try:
                action = TV3Q50.get_action(self, obs)
            finally:
                self.eco_temp_window = orig_eco
                self.USE_SENSOR_BAND = orig_use_sensor

            if self.COOL_HOLD_STEPS > 0:
                cont = action["continuous_action"]
                disc = action["discrete_action"]
                for i, ctrl in enumerate(self.ahu_controllers):
                    if not ctrl["zone_obs_indices"]:
                        continue
                    r_idx = ctrl["run_discrete_idx"]
                    t_idx = ctrl["temp_idx"]
                    p_idx = ctrl["pressure_idx"]
                    rc_idx = ctrl.get("recirc_idx")
                    is_on = int(disc[r_idx]) == 1
                    u_cmd = float(cont[t_idx])
                    if is_on and u_cmd < 0.0:
                        p_val = float(cont[p_idx]) if p_idx is not None else -1.0
                        rc_val = float(cont[rc_idx]) if rc_idx is not None else 1.0
                        self._cool_hold_cmd[i] = (u_cmd, p_val, rc_val)
                        self._cool_hold_rem[i] = self.COOL_HOLD_STEPS
                    elif is_on and u_cmd >= 0.0:
                        self._cool_hold_rem[i] = 0
                    elif self._cool_hold_rem.get(i, 0) > 0 and i in self._cool_hold_cmd:
                        u_h, p_h, rc_h = self._cool_hold_cmd[i]
                        disc[r_idx] = 1
                        cont[t_idx] = np.float32(u_h)
                        if p_idx is not None:
                            cont[p_idx] = np.float32(p_h)
                        if rc_idx is not None:
                            cont[rc_idx] = np.float32(rc_h)
                        self._cool_hold_rem[i] -= 1
            return action

        self._cool_hold_rem.clear()
        low_temp, high_temp = self.comfort_temp_window
        continuous = np.zeros(self.n_continuous, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        for idx in self.recirculation_indices:
            continuous[idx] = 1.0

        alpha = 1.0 / max(1, self.ZONE_EMA_STEPS)
        all_zone_us: list[float] = []
        hod_sin = float(obs[self.hod_sin_index])
        hod_cos = float(obs[self.hod_cos_index])

        for ctrl in self.ahu_controllers:
            if not ctrl["zones"]:
                continue

            ahu_zone_us: list[float] = []
            max_heat_exc = 0.0
            max_cool_exc = 0.0

            for vav_id, obs_idx, action_indices in ctrl["zones"]:
                temp = self._denormalize_zone_temp(float(obs[obs_idx]))
                if hour >= self.morning_start_hour:
                    lo, hi = self._zone_band(obs, vav_id, low_temp, high_temp)
                else:
                    lo, hi = low_temp, high_temp

                db_err = self._deadband_error(temp, lo, hi)
                if db_err > max_heat_exc:
                    max_heat_exc = db_err
                if -db_err > max_cool_exc:
                    max_cool_exc = -db_err

                mid = 0.5 * (lo + hi)
                ema = self._zone_u_ema.get(vav_id, 0.0)
                shift = -self.ZONE_SHIFT_K * float(np.clip(ema, -1.0, 1.0))
                lo_lim = min(mid, lo + self.ZONE_MARGIN_K)
                hi_lim = max(mid, hi - self.ZONE_MARGIN_K)
                target = float(np.clip(mid + shift, lo_lim, hi_lim))

                err = target - temp
                integ = self._zone_int.get(vav_id, 0.0)
                u_raw = self.ZONE_KP * err + self.ZONE_KI * integ
                u = float(np.clip(u_raw, -1.0, 1.0))

                if not ((u_raw >= 1.0 and err > 0.0) or (u_raw <= -1.0 and err < 0.0)):
                    integ = float(
                        np.clip(integ + err, -self.ZONE_INT_LIMIT, self.ZONE_INT_LIMIT)
                    )
                self._zone_int[vav_id] = integ
                self._zone_u_ema[vav_id] = (1.0 - alpha) * ema + alpha * u

                if action_indices:
                    damper_idx = action_indices.get("supply_air_damper_percentage_command")
                    if damper_idx is not None:
                        continuous[damper_idx] = np.float32(2.0 * abs(u) - 1.0)
                    reheat_idx = action_indices.get("reheat_valve_percentage_command")
                    if reheat_idx is not None:
                        continuous[reheat_idx] = np.float32(2.0 * max(0.0, u) - 1.0)

                ahu_zone_us.append(u)
                all_zone_us.append(u)

            oat_idx = ctrl.get("oat_idx")
            oat_k = self._denormalize_oat(float(obs[oat_idx])) if oat_idx is not None else 290.0
            if not np.isfinite(oat_k):
                oat_k = 290.0

            phi_ahu = np.array(
                [
                    1.0,
                    float(np.clip(np.mean(ahu_zone_us), -1.0, 1.0)),
                    float(np.clip(max_heat_exc / 5.0, 0.0, 2.0)),
                    float(np.clip(max_cool_exc / 5.0, 0.0, 2.0)),
                    float(np.clip((oat_k - 290.0) / 20.0, -2.0, 2.0)),
                    hod_sin,
                    hod_cos,
                    float(np.clip((len(ctrl["zones"]) - 10.0) / 10.0, -1.0, 1.0)),
                ],
                dtype=np.float64,
            )
            ahu_out = self._w_ahu @ phi_ahu
            du_ahu = 0.5 * float(np.tanh(ahu_out[0]))
            u_ahu = float(np.clip(np.quantile(ahu_zone_us, self.SUPPLY_QUANTILE) + du_ahu, -1.0, 1.0))
            continuous[ctrl["temp_idx"]] = np.float32(u_ahu)

            # W = 0 -> p_cmd = WORK_PRESSURE_NORM (-1.0); chỉ tăng áp suất khi mạng học thấy cần
            p_boost = max(0.0, 1.5 * float(np.tanh(ahu_out[1])))
            p_cmd = float(np.clip(self.WORK_PRESSURE_NORM + p_boost, -1.0, 1.0))

            if ctrl["pressure_idx"] is not None:
                continuous[ctrl["pressure_idx"]] = np.float32(p_cmd)
            if ctrl.get("recirc_idx") is not None:
                continuous[ctrl["recirc_idx"]] = np.float32(
                    self._econ_recirc(obs, ctrl, u_ahu, low_temp, p_cmd)
                )
            discrete[ctrl["run_discrete_idx"]] = 1

        reheat_demands = [max(0.0, u) for u in all_zone_us]
        max_rh = max(reheat_demands) if reheat_demands else 0.0
        mean_rh = float(np.mean(reheat_demands)) if reheat_demands else 0.0
        any_heat = max_rh > 0.01

        if self.water_temp_idx is not None:
            if any_heat:
                oat_mean = self._mean_oat_k(obs)
                phi_water = np.array(
                    [
                        1.0,
                        mean_rh,
                        max_rh,
                        float(np.clip((oat_mean - 280.0) / 20.0, -2.0, 1.0)),
                        hod_sin,
                        hod_cos,
                    ],
                    dtype=np.float64,
                )
                d_water = 0.4 * float(np.tanh(self._w_water @ phi_water))
                base_frac = max(self.WATER_REHEAT_GAIN * mean_rh, self.WATER_MAX_WEIGHT * max_rh)
                frac = float(np.clip(base_frac + d_water, 0.0, 1.0))
                continuous[self.water_temp_idx] = np.float32(2.0 * frac - 1.0)
            else:
                continuous[self.water_temp_idx] = np.float32(-1.0)
        if self.water_pressure_idx is not None:
            continuous[self.water_pressure_idx] = np.float32(1.0 if any_heat else -1.0)
        if 0 <= self.water_discrete_idx < self.n_discrete:
            discrete[self.water_discrete_idx] = 1 if any_heat else 0

        return {"continuous_action": continuous, "discrete_action": discrete}


class TV3NeuralLite(TV3NeuralPI):
    """Phiên bản Neural gọn (8 trọng số): chỉ học 2 đầu ra cho mỗi AHU từ 4 đặc trưng cốt lõi
    [mean_u, max_heat_exc/5, max_cool_exc/5, (oat_k-290)/20], giữ nguyên nước nóng & setback
    của TV3ZonePIv3CMAES để tránh overfit.
    """

    N_WEIGHTS: int = 8
    NEURAL_WEIGHTS: tuple[float, ...] = (0.0,) * 8

    @property
    def name(self) -> str:
        return "tv3_neural_lite"

    def _init_weights(self) -> None:
        w = np.asarray(self.NEURAL_WEIGHTS, dtype=np.float64)
        if w.shape != (self.N_WEIGHTS,):
            raise ValueError(f"Expected {self.N_WEIGHTS} weights, got {w.shape}")
        self._w_ahu = np.zeros((2, 8), dtype=np.float64)
        self._w_ahu[:, 1:5] = w.reshape(2, 4)
        self._w_water = np.zeros(6, dtype=np.float64)
        self._w_night = np.zeros(4, dtype=np.float64)


class TV3NeuralLiteBest(TV3NeuralLite):
    """TV3NeuralLite với 8 trọng số học bằng CMA-ES trên 8 kịch bản Dev (Holdout +0,66%, thắng 5/6)."""

    NEURAL_WEIGHTS: tuple[float, ...] = (
        -0.08883,
        0.12062,
        -0.02871,
        -0.30237,
        -0.105,
        0.14446,
        -0.0511,
        -0.03272,
    )

    @property
    def name(self) -> str:
        return "tv3_neural_lite_best"


class TV3NeuralV4(TV3NeuralLiteBest):
    """Bản nâng cấp cuối trên TV3NeuralLiteBest (0,01381) với 2 cải tiến vật lý sạch:

    1. Tối ưu ngoài giờ làm việc (~65% số bước):
       - Hạ áp suất quạt ngoài giờ về mức sàn OFF_HOURS_PRESSURE_NORM (-1,0) thay vì để TV3Q50 đẩy lên 2000 Pa.
       - Chỉ bật bơm nước nóng ngoài giờ khi thực sự có AHU đang sưởi (sửa lỗi TV3Q50 bật bơm khi đang làm mát).
       - Bỏ cooling hold nếu nhiệt độ ngoài trời đã mát hơn comfort_low.
    2. Chống xung đột AHU hỗn tải (mixed-load anti-fighting):
       - Khi gió cấp AHU ngược chiều với nhu cầu của vùng (ví dụ AHU đang làm mát nhưng vùng cần sưởi nhẹ),
         giảm độ mở damper theo MIXED_DAMPER_SCALE để tránh tốn năng lượng đối kháng.
    """

    OFF_HOURS_PRESSURE_NORM: float = -1.0
    MIXED_AHU_DEADBAND: float = 0.15
    MIXED_DAMPER_SCALE: float = 0.50

    @property
    def name(self) -> str:
        return "tv3_neural_v4"

    def get_action(self, obs: np.ndarray) -> dict[str, Any]:
        hour, day = self._get_hour_and_day(obs)
        is_weekday = day < 5
        start_h = max(0, self.morning_start_hour - self.PRECOND_HOURS)
        is_active_work = is_weekday and (start_h <= hour < self.evening_start_hour)

        if not is_active_work:
            for vav_id in self._zone_int:
                self._zone_int[vav_id] *= self.NIGHT_INT_DECAY

            orig_eco = self.eco_temp_window
            orig_use_sensor = self.USE_SENSOR_BAND
            setback = self.NIGHT_HEAT_SETBACK_K if is_weekday else self.WEEKEND_HEAT_SETBACK_K
            if setback > 0.0:
                self.eco_temp_window = (orig_eco[0] - setback, orig_eco[1])
                self.USE_SENSOR_BAND = False
            try:
                action = TV3Q50.get_action(self, obs)
            finally:
                self.eco_temp_window = orig_eco
                self.USE_SENSOR_BAND = orig_use_sensor

            cont = action["continuous_action"]
            disc = action["discrete_action"]
            oat_k = self._mean_oat_k(obs)
            allow_cool_hold = self.COOL_HOLD_STEPS > 0 and oat_k >= self.comfort_temp_window[0]
            any_night_heat = False

            for i, ctrl in enumerate(self.ahu_controllers):
                if not ctrl["zone_obs_indices"]:
                    continue
                r_idx = ctrl["run_discrete_idx"]
                t_idx = ctrl["temp_idx"]
                p_idx = ctrl["pressure_idx"]
                rc_idx = ctrl.get("recirc_idx")
                is_on = int(disc[r_idx]) == 1
                u_cmd = float(cont[t_idx])

                if is_on and p_idx is not None:
                    cont[p_idx] = np.float32(self.OFF_HOURS_PRESSURE_NORM)

                if allow_cool_hold:
                    if is_on and u_cmd < 0.0:
                        rc_val = float(cont[rc_idx]) if rc_idx is not None else 1.0
                        self._cool_hold_cmd[i] = (u_cmd, self.OFF_HOURS_PRESSURE_NORM, rc_val)
                        self._cool_hold_rem[i] = self.COOL_HOLD_STEPS
                    elif is_on and u_cmd >= 0.0:
                        self._cool_hold_rem[i] = 0
                    elif self._cool_hold_rem.get(i, 0) > 0 and i in self._cool_hold_cmd:
                        u_h, p_h, rc_h = self._cool_hold_cmd[i]
                        disc[r_idx] = 1
                        cont[t_idx] = np.float32(u_h)
                        if p_idx is not None:
                            cont[p_idx] = np.float32(p_h)
                        if rc_idx is not None:
                            cont[rc_idx] = np.float32(rc_h)
                        self._cool_hold_rem[i] -= 1
                        is_on = True
                        u_cmd = u_h
                else:
                    self._cool_hold_rem[i] = 0

                if is_on and u_cmd > 0.0:
                    any_night_heat = True

            # Chỉ bật bơm nước nóng ngoài giờ khi thực sự có AHU đang sưởi
            if not any_night_heat:
                if self.water_temp_idx is not None:
                    cont[self.water_temp_idx] = np.float32(-1.0)
                if self.water_pressure_idx is not None:
                    cont[self.water_pressure_idx] = np.float32(-1.0)
                if 0 <= self.water_discrete_idx < self.n_discrete:
                    disc[self.water_discrete_idx] = 0

            return action

        # Giờ làm việc + khởi động trước
        self._cool_hold_rem.clear()
        low_temp, high_temp = self.comfort_temp_window
        continuous = np.zeros(self.n_continuous, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        for idx in self.recirculation_indices:
            continuous[idx] = 1.0

        alpha = 1.0 / max(1, self.ZONE_EMA_STEPS)
        all_zone_us: list[float] = []
        hod_sin = float(obs[self.hod_sin_index])
        hod_cos = float(obs[self.hod_cos_index])

        for ctrl in self.ahu_controllers:
            if not ctrl["zones"]:
                continue

            ahu_zone_us: list[float] = []
            zone_cmds: list[tuple[dict[str, int], float]] = []
            max_heat_exc = 0.0
            max_cool_exc = 0.0

            for vav_id, obs_idx, action_indices in ctrl["zones"]:
                temp = self._denormalize_zone_temp(float(obs[obs_idx]))
                if hour >= self.morning_start_hour:
                    lo, hi = self._zone_band(obs, vav_id, low_temp, high_temp)
                else:
                    lo, hi = low_temp, high_temp

                db_err = self._deadband_error(temp, lo, hi)
                if db_err > max_heat_exc:
                    max_heat_exc = db_err
                if -db_err > max_cool_exc:
                    max_cool_exc = -db_err

                mid = 0.5 * (lo + hi)
                ema = self._zone_u_ema.get(vav_id, 0.0)
                shift = -self.ZONE_SHIFT_K * float(np.clip(ema, -1.0, 1.0))
                lo_lim = min(mid, lo + self.ZONE_MARGIN_K)
                hi_lim = max(mid, hi - self.ZONE_MARGIN_K)
                target = float(np.clip(mid + shift, lo_lim, hi_lim))

                err = target - temp
                integ = self._zone_int.get(vav_id, 0.0)
                u_raw = self.ZONE_KP * err + self.ZONE_KI * integ
                u = float(np.clip(u_raw, -1.0, 1.0))

                if not ((u_raw >= 1.0 and err > 0.0) or (u_raw <= -1.0 and err < 0.0)):
                    integ = float(
                        np.clip(integ + err, -self.ZONE_INT_LIMIT, self.ZONE_INT_LIMIT)
                    )
                self._zone_int[vav_id] = integ
                self._zone_u_ema[vav_id] = (1.0 - alpha) * ema + alpha * u

                ahu_zone_us.append(u)
                all_zone_us.append(u)
                if action_indices:
                    zone_cmds.append((action_indices, u))

            oat_idx = ctrl.get("oat_idx")
            oat_k = self._denormalize_oat(float(obs[oat_idx])) if oat_idx is not None else 290.0
            if not np.isfinite(oat_k):
                oat_k = 290.0

            phi_ahu = np.array(
                [
                    1.0,
                    float(np.clip(np.mean(ahu_zone_us), -1.0, 1.0)),
                    float(np.clip(max_heat_exc / 5.0, 0.0, 2.0)),
                    float(np.clip(max_cool_exc / 5.0, 0.0, 2.0)),
                    float(np.clip((oat_k - 290.0) / 20.0, -2.0, 2.0)),
                    hod_sin,
                    hod_cos,
                    float(np.clip((len(ctrl["zones"]) - 10.0) / 10.0, -1.0, 1.0)),
                ],
                dtype=np.float64,
            )
            ahu_out = self._w_ahu @ phi_ahu
            du_ahu = 0.5 * float(np.tanh(ahu_out[0]))
            u_ahu = float(
                np.clip(np.quantile(ahu_zone_us, self.SUPPLY_QUANTILE) + du_ahu, -1.0, 1.0)
            )
            continuous[ctrl["temp_idx"]] = np.float32(u_ahu)

            # Ghi lệnh VAV có chống xung đột ngược chiều với gió cấp u_ahu
            for action_indices, u in zone_cmds:
                damper = abs(u)
                if (u_ahu < -self.MIXED_AHU_DEADBAND and 0.0 < u < 0.5) or (
                    u_ahu > self.MIXED_AHU_DEADBAND and u < 0.0
                ):
                    damper *= self.MIXED_DAMPER_SCALE
                damper_idx = action_indices.get("supply_air_damper_percentage_command")
                if damper_idx is not None:
                    continuous[damper_idx] = np.float32(2.0 * damper - 1.0)
                reheat_idx = action_indices.get("reheat_valve_percentage_command")
                if reheat_idx is not None:
                    continuous[reheat_idx] = np.float32(2.0 * max(0.0, u) - 1.0)

            p_boost = max(0.0, 1.5 * float(np.tanh(ahu_out[1])))
            p_cmd = float(np.clip(self.WORK_PRESSURE_NORM + p_boost, -1.0, 1.0))

            if ctrl["pressure_idx"] is not None:
                continuous[ctrl["pressure_idx"]] = np.float32(p_cmd)
            if ctrl.get("recirc_idx") is not None:
                continuous[ctrl["recirc_idx"]] = np.float32(
                    self._econ_recirc(obs, ctrl, u_ahu, low_temp, p_cmd)
                )
            discrete[ctrl["run_discrete_idx"]] = 1

        reheat_demands = [max(0.0, u) for u in all_zone_us]
        max_rh = max(reheat_demands) if reheat_demands else 0.0
        mean_rh = float(np.mean(reheat_demands)) if reheat_demands else 0.0
        any_heat = max_rh > 0.01

        if self.water_temp_idx is not None:
            if any_heat:
                frac = float(
                    np.clip(
                        max(self.WATER_REHEAT_GAIN * mean_rh, self.WATER_MAX_WEIGHT * max_rh),
                        0.0,
                        1.0,
                    )
                )
                continuous[self.water_temp_idx] = np.float32(2.0 * frac - 1.0)
            else:
                continuous[self.water_temp_idx] = np.float32(-1.0)
        if self.water_pressure_idx is not None:
            continuous[self.water_pressure_idx] = np.float32(1.0 if any_heat else -1.0)
        if 0 <= self.water_discrete_idx < self.n_discrete:
            discrete[self.water_discrete_idx] = 1 if any_heat else 0

        return {"continuous_action": continuous, "discrete_action": discrete}



class TV3NeuralV5(TV3NeuralV4):
    """Bản chốt cuối TV3NeuralV5 trên nền TV3NeuralV4 (0,01309), tích hợp 6 cải tiến
    vật lý-nhiệt động lực học đã kiểm chứng ablation độc lập (12/13 kịch bản thắng;
    +9,95% Dev 5 khí hậu và +5,89% trên 8 kịch bản Holdout/tòa lớn/tòa sinh mới):

    1. Tắt hoàn toàn thiết bị ngoài giờ (đêm & cuối tuần khi occupancy = 0).
    2. Preconditioning bất đối xứng theo thời điểm (chỉ hoãn sưởi buổi sáng theo
       độ hụt nhiệt max_heat_gap / 5.0 + 0.15h và đặt đích lo + 0.15 K; giữ đủ 2h
       làm mát sớm buổi sáng ở khí hậu nóng để tận dụng giờ điện rẻ 16c/kWh).
    3. Cấp gió lạnh sâu (u_ahu = -1.0 -> 285 K) khi làm mát trong thời tiết nóng
       (oat_k > mean_zone_t) để giảm lưu lượng gió nóng ngoài trời hút vào; và chốt
       u_ahu = +1.0 khi thuần sưởi để chiller không bao giờ bật nhầm.
    4. Sửa trần 294 K trong economizer: cho phép gió mát ngoài trời miễn phí trộn
       xuống thẳng nhiệt độ gió cấp mục tiêu target (bất cứ khi nào inside > target).
    5. Điều chỉnh áp suất bơm nước nóng theo tải (5–16 bar thay vì ép cứng 20 bar)
       để giảm điện bơm (tỷ lệ theo dP^1.5) mà không làm thiếu nhiệt cuộn reheat.
    6. Ôm sát biên tiện nghi miễn phí hơn (ZONE_MARGIN_K = 0.15 K, ZONE_SHIFT_K = 1.45 K).
    """

    ZONE_MARGIN_K: float = 0.15
    ZONE_SHIFT_K: float = 1.45
    HEAT_PRECOND_RATE_K_PER_H: float = 5.0
    HEAT_PRECOND_BUF_H: float = 0.15
    WATER_DP_MIN_BAR: float = 5.0
    WATER_DP_SPAN_BAR: float = 11.0

    @property
    def name(self) -> str:
        return "tv3_neural_v5"

    def _get_hour_float(self, obs: np.ndarray) -> float:
        hod_sin = float(obs[self.hod_sin_index])
        hod_cos = float(obs[self.hod_cos_index])
        ang = float(np.arctan2(hod_sin, hod_cos))
        if ang < 0.0:
            ang += 2.0 * np.pi
        return (ang / (2.0 * np.pi)) * 24.0

    def _econ_recirc_v5(
        self, obs: np.ndarray, ctrl: dict[str, Any], u: float, pressure_norm: float
    ) -> float:
        oat_idx = ctrl.get("oat_idx")
        if oat_idx is None:
            return 1.0
        outside = self._denormalize_oat(float(obs[oat_idx]))
        inside = float(
            np.mean([self._denormalize_zone_temp(float(obs[j])) for j in ctrl["zone_obs_indices"]])
        )
        if not np.isfinite(outside) or outside >= inside:
            return 1.0
        pressure_pa = max(
            (pressure_norm + 1.0) * 0.5 * STATIC_PRESSURE_MAX_PA,
            MIN_STATIC_PRESSURE_PA,
        )
        if (inside - outside) <= pressure_pa * ECON_K_PER_PA:
            return 1.0
        target = SUPPLY_AIR_MIN_K + (u + 1.0) * 0.5 * (SUPPLY_AIR_MAX_K - SUPPLY_AIR_MIN_K)
        if inside <= target:
            return 1.0
        f = (inside - target) / (inside - outside)
        recirc = float(np.clip(1.0 - f, 0.0, 1.0))
        return float(2.0 * recirc - 1.0)

    def _keep_active_work(
        self,
        obs: np.ndarray,
        hour_f: float,
        is_work_hour: bool,
        is_active_work: bool,
    ) -> bool:
        """Hook xác nhận có duy trì chế độ giờ làm việc hay không."""
        return is_active_work

    def _should_precondition(
        self,
        ahu_i: int,
        max_heat_gap: float,
        max_cool_gap: float,
        hrs_to_start: float,
        oat_k: float,
    ) -> bool:
        """Hook quyết định bật tiền điều hòa cho từng AHU trong cửa sổ sáng."""
        if max_cool_gap > 0.1:
            return True
        if max_heat_gap <= 0.05:
            return False
        pre_rate = max(1e-6, self.HEAT_PRECOND_RATE_K_PER_H)
        lead_h = min(
            float(self.PRECOND_HOURS),
            max_heat_gap / pre_rate + self.HEAT_PRECOND_BUF_H,
        )
        return hrs_to_start <= lead_h

    def get_action(self, obs: np.ndarray) -> dict[str, Any]:
        hour, day = self._get_hour_and_day(obs)
        is_weekday = day < 5
        start_h = max(0, self.morning_start_hour - self.PRECOND_HOURS)
        is_work_hour = is_weekday and (self.morning_start_hour <= hour < self.evening_start_hour)
        is_precond_window = is_weekday and (start_h <= hour < self.morning_start_hour)
        is_active_work = is_work_hour or is_precond_window
        hour_f = self._get_hour_float(obs)
        is_active_work = self._keep_active_work(obs, hour_f, is_work_hour, is_active_work)

        # 1. Ngoài giờ làm việc (đêm & cuối tuần, occupancy = 0): tắt hoàn toàn HVAC
        if not is_active_work:
            for vav_id in self._zone_int:
                self._zone_int[vav_id] *= self.NIGHT_INT_DECAY
            continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
            discrete = np.zeros(self.n_discrete, dtype=np.int32)
            for idx in self.recirculation_indices:
                continuous[idx] = 1.0
            return {"continuous_action": continuous, "discrete_action": discrete}

        self._cool_hold_rem.clear()
        low_temp, high_temp = self.comfort_temp_window
        continuous = np.zeros(self.n_continuous, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        for idx in self.recirculation_indices:
            continuous[idx] = 1.0

        alpha = 1.0 / max(1, self.ZONE_EMA_STEPS)
        all_zone_us: list[float] = []
        hod_sin = float(obs[self.hod_sin_index])
        hod_cos = float(obs[self.hod_cos_index])

        for ahu_i, ctrl in enumerate(self.ahu_controllers):
            if not ctrl["zones"]:
                continue

            oat_idx = ctrl.get("oat_idx")
            oat_k = self._denormalize_oat(float(obs[oat_idx])) if oat_idx is not None else 290.0
            if not np.isfinite(oat_k):
                oat_k = 290.0

            # 2. Preconditioning bất đối xứng: hoãn sưởi sáng vừa đủ thời gian, giữ làm mát sớm
            if is_precond_window and oat_k < low_temp:
                hrs_to_start = self.morning_start_hour - hour_f
                max_heat_gap = 0.0
                max_cool_gap = 0.0
                for _, obs_idx, _ in ctrl["zones"]:
                    t = self._denormalize_zone_temp(float(obs[obs_idx]))
                    if low_temp - t > max_heat_gap:
                        max_heat_gap = low_temp - t
                    if t - high_temp > max_cool_gap:
                        max_cool_gap = t - high_temp
                need_pre = self._should_precondition(
                    ahu_i, max_heat_gap, max_cool_gap, hrs_to_start, oat_k
                )

                if not need_pre:
                    continuous[ctrl["temp_idx"]] = np.float32(-1.0)
                    if ctrl["pressure_idx"] is not None:
                        continuous[ctrl["pressure_idx"]] = np.float32(-1.0)
                    for vav_id, _, action_indices in ctrl["zones"]:
                        self._zone_int[vav_id] = (
                            self._zone_int.get(vav_id, 0.0) * self.NIGHT_INT_DECAY
                        )
                        if action_indices:
                            d_idx = action_indices.get("supply_air_damper_percentage_command")
                            r_idx = action_indices.get("reheat_valve_percentage_command")
                            if d_idx is not None:
                                continuous[d_idx] = np.float32(-1.0)
                            if r_idx is not None:
                                continuous[r_idx] = np.float32(-1.0)
                    continue

            ahu_zone_us: list[float] = []
            zone_cmds: list[tuple[dict[str, int], float]] = []
            zone_temps: list[float] = []
            max_heat_exc = 0.0
            max_cool_exc = 0.0

            for vav_id, obs_idx, action_indices in ctrl["zones"]:
                temp = self._denormalize_zone_temp(float(obs[obs_idx]))
                zone_temps.append(temp)
                if is_work_hour:
                    lo, hi = self._zone_band(obs, vav_id, low_temp, high_temp)
                else:
                    lo, hi = low_temp, high_temp

                db_err = self._deadband_error(temp, lo, hi)
                if db_err > max_heat_exc:
                    max_heat_exc = db_err
                if -db_err > max_cool_exc:
                    max_cool_exc = -db_err

                mid = 0.5 * (lo + hi)
                if is_precond_window and oat_k < low_temp and temp < lo:
                    target = lo + 0.15
                else:
                    ema = self._zone_u_ema.get(vav_id, 0.0)
                    shift = -self.ZONE_SHIFT_K * float(np.clip(ema, -1.0, 1.0))
                    lo_lim = min(mid, lo + self.ZONE_MARGIN_K)
                    hi_lim = max(mid, hi - self.ZONE_MARGIN_K)
                    target = float(np.clip(mid + shift, lo_lim, hi_lim))

                err = target - temp
                integ = self._zone_int.get(vav_id, 0.0)
                u_raw = self.ZONE_KP * err + self.ZONE_KI * integ
                u = float(np.clip(u_raw, -1.0, 1.0))

                if not ((u_raw >= 1.0 and err > 0.0) or (u_raw <= -1.0 and err < 0.0)):
                    integ = float(
                        np.clip(integ + err, -self.ZONE_INT_LIMIT, self.ZONE_INT_LIMIT)
                    )
                self._zone_int[vav_id] = integ
                self._zone_u_ema[vav_id] = (1.0 - alpha) * self._zone_u_ema.get(vav_id, 0.0) + alpha * u

                ahu_zone_us.append(u)
                all_zone_us.append(u)
                if action_indices:
                    zone_cmds.append((action_indices, u))

            mean_zone_t = float(np.mean(zone_temps)) if zone_temps else 295.0

            phi_ahu = np.array(
                [
                    1.0,
                    float(np.clip(np.mean(ahu_zone_us), -1.0, 1.0)),
                    float(np.clip(max_heat_exc / 5.0, 0.0, 2.0)),
                    float(np.clip(max_cool_exc / 5.0, 0.0, 2.0)),
                    float(np.clip((oat_k - 290.0) / 20.0, -2.0, 2.0)),
                    hod_sin,
                    hod_cos,
                    float(np.clip((len(ctrl["zones"]) - 10.0) / 10.0, -1.0, 1.0)),
                ],
                dtype=np.float64,
            )
            ahu_out = self._w_ahu @ phi_ahu
            du_ahu = 0.5 * float(np.tanh(ahu_out[0]))
            u_ahu = float(
                np.clip(np.quantile(ahu_zone_us, self.SUPPLY_QUANTILE) + du_ahu, -1.0, 1.0)
            )

            # 3. Gió lạnh sâu 285K khi làm mát trời nóng; khóa +1.0 khi thuần sưởi để tắt chiller
            if (
                min(ahu_zone_us) < -0.02
                and float(np.mean(ahu_zone_us)) < -0.05
                and oat_k > mean_zone_t
            ):
                u_ahu = -1.0
            elif min(ahu_zone_us) >= -0.01:
                u_ahu = 1.0

            continuous[ctrl["temp_idx"]] = np.float32(u_ahu)

            # Ghi lệnh VAV có chống xung đột ngược chiều với gió cấp u_ahu
            for action_indices, u in zone_cmds:
                damper = abs(u)
                if (u_ahu < -self.MIXED_AHU_DEADBAND and 0.0 < u < 0.5) or (
                    u_ahu > self.MIXED_AHU_DEADBAND and u < 0.0
                ):
                    damper *= self.MIXED_DAMPER_SCALE
                damper_idx = action_indices.get("supply_air_damper_percentage_command")
                if damper_idx is not None:
                    continuous[damper_idx] = np.float32(2.0 * damper - 1.0)
                reheat_idx = action_indices.get("reheat_valve_percentage_command")
                if reheat_idx is not None:
                    continuous[reheat_idx] = np.float32(2.0 * max(0.0, u) - 1.0)

            p_boost = max(0.0, 1.5 * float(np.tanh(ahu_out[1])))
            p_cmd = float(np.clip(self.WORK_PRESSURE_NORM + p_boost, -1.0, 1.0))

            if ctrl["pressure_idx"] is not None:
                continuous[ctrl["pressure_idx"]] = np.float32(p_cmd)
            # 4. Economizer làm mát tự do đầy đủ xuống tới target
            if ctrl.get("recirc_idx") is not None:
                continuous[ctrl["recirc_idx"]] = np.float32(
                    self._econ_recirc_v5(obs, ctrl, u_ahu, p_cmd)
                )
            discrete[ctrl["run_discrete_idx"]] = 1

        reheat_demands = [max(0.0, u) for u in all_zone_us]
        max_rh = max(reheat_demands) if reheat_demands else 0.0
        mean_rh = float(np.mean(reheat_demands)) if reheat_demands else 0.0
        any_heat = max_rh > 0.01

        if self.water_temp_idx is not None:
            if any_heat:
                frac = float(
                    np.clip(
                        max(self.WATER_REHEAT_GAIN * mean_rh, self.WATER_MAX_WEIGHT * max_rh),
                        0.0,
                        1.0,
                    )
                )
                continuous[self.water_temp_idx] = np.float32(2.0 * frac - 1.0)
            else:
                continuous[self.water_temp_idx] = np.float32(-1.0)
        # 5. Điều chỉnh áp suất bơm nước nóng 5–16 bar theo tải sưởi cực đại
        if self.water_pressure_idx is not None:
            if any_heat:
                dp_bar = self.WATER_DP_MIN_BAR + self.WATER_DP_SPAN_BAR * max_rh
                dp_norm = float(np.clip(2.0 * (dp_bar / 20.0) - 1.0, -0.9, 1.0))
                continuous[self.water_pressure_idx] = np.float32(dp_norm)
            else:
                continuous[self.water_pressure_idx] = np.float32(-1.0)
        if 0 <= self.water_discrete_idx < self.n_discrete:
            discrete[self.water_discrete_idx] = 1 if any_heat else 0

        return {"continuous_action": continuous, "discrete_action": discrete}



class TV3NeuralV5CMAES(TV3NeuralV5):
    """TV3NeuralV5 với 10 tham số tối ưu đồng thời bằng CMA-ES Vòng 3 (6,84h CPU).

    Kiểm chứng 2.016 bước so với TV3NeuralV5 (0,01191):
    - Dev (6 kịch bản):     +3,93% (thắng 6/6)
    - Holdout (6 tòa riêng): +2,49% (thắng 6/6)
    """

    ZONE_KP: float = 0.08671
    ZONE_KI: float = 0.02074
    ZONE_SHIFT_K: float = 2.0
    ZONE_MARGIN_K: float = 0.13871
    SUPPLY_QUANTILE: float = 0.23653
    WATER_REHEAT_GAIN: float = 1.6205
    WATER_MAX_WEIGHT: float = 1.16924
    HEAT_PRECOND_RATE_K_PER_H: float = 9.47287
    WATER_DP_MIN_BAR: float = 4.7192
    MIXED_DAMPER_SCALE: float = 0.34441

    @property
    def name(self) -> str:
        return "tv3_neural_v5_cmaes"


class TV3NeuralV6(TV3NeuralV5CMAES):
    """TV3NeuralV6 trên nền TV3NeuralV5CMAES (0,01153), bổ sung hai cải tiến đã
    kiểm chứng trên đủ 4 cổng đánh giá (Dev +1,52%, Holdout +0,41% / 0 thua,
    tòa unseen building_0700 +1,84%, thời tiết cực hạn Minneapolis +5,72% / 0 thua):

    1. Tự hiệu chỉnh ngưỡng trống người ban đêm (_occ_night_min theo đúng cảm biến
       num_occupants, miễn nhiễm occupancy_normalization_constant = 0 hay 125) và
       tắt HVAC vào các ngày nghỉ lễ trong tuần hoặc khi tòa trống hoàn toàn sau
       morning_start_hour + 1.0h (đánh thức tức thì ngay khi có người bước vào).
    2. Chốt trễ (hysteresis latch) cho cửa sổ preconditioning dưới ngưỡng đóng băng
       (oat_k < 273,15 K và max_heat_gap >= 1,5 K), giữ AHU chạy liên tục tới khi
       max_heat_gap <= 0,0 K để triệt tiêu bật/tắt nhấp nhô (chatter) ở vùng rét sâu
       mà không gây quá nhiệt ở buổi sáng ôn hòa/nóng.
    """

    FREEZE_LATCH_OAT_K: float = 273.15
    PRECOND_LATCH_GAP_K: float = 1.5
    HOLIDAY_CONFIRM_DELAY_H: float = 1.0
    OCC_TOL: float = 1e-4

    @property
    def name(self) -> str:
        return "tv3_neural_v6"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._occ_idx: int | None = None
        self._occ_night_min: float | None = None
        self._precond_latched: set[int] = set()
        super().__init__(*args, **kwargs)
        self._update_occ_idx()

    def _update_occ_idx(self) -> None:
        names = list(getattr(self, "field_names", ()))
        self._occ_idx = names.index("num_occupants") if "num_occupants" in names else None

    def reset(self) -> None:
        super().reset()
        self._update_occ_idx()
        self._occ_night_min = None
        self._precond_latched = set()

    def _keep_active_work(
        self,
        obs: np.ndarray,
        hour_f: float,
        is_work_hour: bool,
        is_active_work: bool,
    ) -> bool:
        occ_val: float | None = None
        idx = self._occ_idx
        if idx is not None and 0 <= idx < len(obs):
            value = float(obs[idx])
            if np.isfinite(value):
                occ_val = value

        if not is_active_work:
            if occ_val is not None and (
                self._occ_night_min is None or occ_val < self._occ_night_min
            ):
                self._occ_night_min = occ_val
            self._precond_latched.clear()
        elif (
            is_work_hour
            and self._occ_night_min is not None
            and occ_val is not None
            and hour_f >= (self.morning_start_hour + self.HOLIDAY_CONFIRM_DELAY_H)
            and occ_val <= (self._occ_night_min + self.OCC_TOL)
        ):
            is_active_work = False
            self._precond_latched.clear()

        return is_active_work

    def _should_precondition(
        self,
        ahu_i: int,
        max_heat_gap: float,
        max_cool_gap: float,
        hrs_to_start: float,
        oat_k: float,
    ) -> bool:
        if max_cool_gap > 0.1:
            return True
        if ahu_i in self._precond_latched:
            if max_heat_gap <= 0.0:
                self._precond_latched.discard(ahu_i)
                return False
            return True
        if max_heat_gap <= 0.05:
            return False

        pre_rate = max(1e-6, self.HEAT_PRECOND_RATE_K_PER_H)
        lead_h = min(
            float(self.PRECOND_HOURS),
            max_heat_gap / pre_rate + self.HEAT_PRECOND_BUF_H,
        )
        need_pre = hrs_to_start <= lead_h
        if (
            need_pre
            and max_heat_gap >= self.PRECOND_LATCH_GAP_K
            and oat_k < self.FREEZE_LATCH_OAT_K
        ):
            self._precond_latched.add(ahu_i)
        return need_pre
