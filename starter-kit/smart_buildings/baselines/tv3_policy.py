"""Hướng TV3: dò tham số và nâng cấp điều khiển trên nền pid_water của ban tổ chức (Apache-2.0)."""
from typing import Any

import numpy as np

from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
from smart_buildings.baselines.pid_plus import (
    PIDWorstZonePolicy,
    PIDEconomizerPolicy,
    PIDProportionalReheatPolicy,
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
                lo, hi = self._zone_band(obs, vav_id, low_temp, high_temp)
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