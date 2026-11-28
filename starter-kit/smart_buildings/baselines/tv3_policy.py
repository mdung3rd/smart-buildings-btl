"""Hướng TV3: dò tham số trên nền pid_water của ban tổ chức (Apache-2.0)."""
from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy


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