"""Hướng TV3: dò tham số trên nền pid_water của ban tổ chức (Apache-2.0)."""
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