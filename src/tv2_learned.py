"""TV2 Learned HVAC Control Policy, Zone-PI Base Controller & Feature Extractor.

Credits (Apache-2.0):
    - ``PIDWaterResetPolicy`` from competition starter-kit.
    - ``ZonePIBasePolicy`` adapts the per-zone PI + cooling-run hold +
      demand-based SAT + economic target + weekend setback design from
      ``malyshevdanil/smart-buildings-probe-zt-best``.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_WEIGHTS_PATH = Path(__file__).resolve().parent / "tv2_weights.npz"

ZONE_FEATURE_NAMES: tuple[str, ...] = (
    "zone_temp_norm_k", "heat_shortfall_norm", "cool_excess_norm",
    "deadband_err_norm", "delta_temp_k", "oat_norm_k",
    "is_comfort_hour", "hod_sin", "hod_cos", "dow_sin", "dow_cos",
)
AHU_FEATURE_NAMES: tuple[str, ...] = (
    "mean_err_norm", "max_heat_err_norm", "max_cool_err_norm",
    "worst_signed_err_norm", "frac_zones_cold", "frac_zones_hot",
    "mean_temp_norm_k", "mean_delta_temp_k", "oat_minus_indoor_norm",
    "oat_norm_k", "is_comfort_hour", "hod_sin", "hod_cos", "dow_sin",
)
PLANT_FEATURE_NAMES: tuple[str, ...] = (
    "mean_heat_shortfall_norm", "max_heat_shortfall_norm",
    "q75_heat_shortfall_norm", "frac_zones_cold", "frac_zones_out_of_band",
    "mean_cool_excess_norm", "mean_oat_norm_k",
    "is_comfort_hour", "hod_sin", "hod_cos", "dow_sin",
)


def _import_pid_water():
    """Import starter-kit PIDWaterResetPolicy on both local Windows and Kaggle."""
    for cand in (
        Path(__file__).resolve().parents[1] / "starter-kit",
        Path("/kaggle/input/competitions/neurips-2026-smart-buildings"),
    ):
        if cand.exists() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
    from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy

    return PIDWaterResetPolicy


def _build_zone_pi_class():
    """Build compact single-class per-zone PI base controller over pid_water."""
    PIDWaterResetPolicy = _import_pid_water()
    from smart_buildings.baselines.pid_plus import (
        ECON_K_PER_PA,
        MIN_STATIC_PRESSURE_PA,
        SUPPLY_AIR_MAX_K,
        SUPPLY_AIR_MIN_K,
    )

    class ZonePIBasePolicy(PIDWaterResetPolicy):
        """Per-zone PI in work hours + cooling hold + demand SAT + weekend setback."""

        USE_SENSOR_BAND = True
        USE_WORST_ZONE = False
        KP, KI = 0.1, 0.005
        HOLD_STEPS = 288
        NIGHT_HEAT_DROP_K = 2.0
        WEEKEND_EXTRA_DROP_K = 6.0
        EXTREME_BELOW_C, MILD_BELOW_C = -15.0, 12.0
        BASE_PRESTART_H, EXTREME_PRESTART_H, EMA_STEPS = 2, 4, 288
        MILD_SHIFT_K = 0.5
        ZONE_SHIFT_K, ZONE_EMA_STEPS, ZONE_SHIFT_FULL_U = 0.6, 144, 0.2
        DEMAND_QUANTILE, COLD_SAT, MIN_DAMPER = 0.5, -0.7, 0.1

        @property
        def name(self) -> str:
            if self.v5_mode and self.mix_sat:
                return "zone_pi_v6"
            if self.v5_mode:
                return "zone_pi_v5"
            if self.off_hours_shutdown and self.econ_fix:
                return "zone_pi_v4"
            return "zone_pi_off" if self.off_hours_shutdown else "zone_pi"

        def __init__(
            self,
            building_meta_data: Mapping[str, Any],
            action_spec: Any,
            off_hours_shutdown: bool = False,
            econ_fix: bool = False,
            v5_mode: bool = False,
            mix_sat: bool = False,
        ) -> None:
            self.off_hours_shutdown = bool(off_hours_shutdown)
            self.econ_fix = bool(econ_fix)
            self.v5_mode = bool(v5_mode)
            self.mix_sat = bool(mix_sat)
            if self.v5_mode:
                self.MIN_DAMPER = 0.0
            super().__init__(building_meta_data, action_spec)
            stats = self.observation_normalization_metadata.get("outside_air_temperature_sensor", {})
            self._oat_mean = float(stats.get("sample_mean", 0.0))
            self._oat_std = float(stats.get("sample_std", 1.0))
            self._oat_any = next((c["oat_idx"] for c in self.ahu_controllers if c.get("oat_idx") is not None), None)
            self.reset()

        def reset(self) -> None:
            """Reset integral, EMA, target offsets, and cooling-hold states between episodes."""
            super().reset()
            self._water_integral = 0.0
            self._zone_integral: dict[str, float] = {}
            self._zone_u: dict[str, float] = {}
            self._u_ema: dict[str, float] = {}
            self._zone_target_offsets: dict[str, float] = {}
            self._oat_ema: float | None = None
            self._on_steps = [0] * self.n_ahu
            self._last_on: list[np.ndarray | None] = [None] * self.n_ahu
            self._pi_active = False
            self._prestart_h = self.BASE_PRESTART_H
            self._mild_shift_k = 0.0
            self._max_heat = 0.0
            self._cur_vav: str | None = None

        def set_zone_target_offsets(self, vav_ids: list[str], offsets_k: np.ndarray) -> None:
            self._zone_target_offsets = {v: float(o) for v, o in zip(vav_ids, offsets_k)}

        def clear_zone_target_offsets(self) -> None:
            self._zone_target_offsets = {}

        def _oat_kelvin(self, raw_val: float) -> float:
            val = float(raw_val)
            return val if val > 150.0 else val * self._oat_std + self._oat_mean

        def _weekend_drop(self, obs: np.ndarray) -> float:
            if self._pi_active:
                return 0.0
            _, day = self._get_hour_and_day(obs)
            return self.WEEKEND_EXTRA_DROP_K if day >= 5 else 0.0

        def _zone_band(self, obs: np.ndarray, vav_id: str, low: float, high: float):
            lo, hi = super()._zone_band(obs, vav_id, low, high)
            if not self._pi_active:
                lo -= self.NIGHT_HEAT_DROP_K + self._weekend_drop(obs)
            return lo, hi

        def _ahu_error(self, obs: np.ndarray, ctrl, low: float, high: float) -> float:
            if not self._pi_active:
                low -= self.NIGHT_HEAT_DROP_K + self._weekend_drop(obs)
            return super()._ahu_error(obs, ctrl, low, high)

        def _recirculation(self, obs: np.ndarray, ctrl, u: float, low: float, high: float) -> float:
            idx = ctrl.get("oat_idx")
            if idx is None:
                return 1.0
            fixed = obs.copy()
            fixed[idx] = self._oat_kelvin(obs[idx])
            return super()._recirculation(fixed, ctrl, u, low, high)

        def _zone_target(self, obs: np.ndarray, lo: float, hi: float) -> float:
            target = 0.5 * (lo + hi)
            if self._mild_shift_k > 0.0 and self._oat_any is not None:
                if self._oat_kelvin(obs[self._oat_any]) < target:
                    target -= min(self._mild_shift_k, 0.4 * (hi - lo))
            ema = self._u_ema.get(self._cur_vav) if self._cur_vav is not None else None
            if ema is not None:
                frac = float(np.clip(ema / self.ZONE_SHIFT_FULL_U, -1.0, 1.0))
                target += min(self.ZONE_SHIFT_K, 0.4 * (hi - lo)) * frac
            base_target = float(np.clip(target, lo + 0.3, hi - 0.3))
            offset = self._zone_target_offsets.get(self._cur_vav, 0.0) if self._cur_vav is not None else 0.0
            if offset != 0.0:
                margin = 0.20 if self.v5_mode else 0.10
                return float(np.clip(base_target + offset, lo + margin, hi - margin))
            return base_target

        def _command_zones(self, continuous, zones, obs, low, high) -> None:
            if not self._pi_active:
                for vav_id, _, _ in zones:
                    self._zone_integral[vav_id] = 0.0
                return super()._command_zones(continuous, zones, obs, low, high)

            lo_c, hi_c = self.comfort_temp_window
            for vav_id, obs_idx, act_idx in zones:
                if not act_idx:
                    continue
                lo, hi = super()._zone_band(obs, vav_id, lo_c, hi_c)
                if hi - lo > (hi_c - lo_c) + 1e-6:
                    lo, hi = lo_c, hi_c
                self._cur_vav = vav_id
                err = self._denormalize_zone_temp(obs[obs_idx]) - self._zone_target(obs, lo, hi)
                integral = self._zone_integral.get(vav_id, 0.0)
                u_raw = self.KP * err + self.KI * integral
                if abs(u_raw) < 1.0 or np.sign(err) != np.sign(u_raw):
                    limit = 1.0 / self.KI
                    integral = float(np.clip(integral + err, -limit, limit))
                self._zone_integral[vav_id] = integral
                u = float(np.clip(self.KP * err + self.KI * integral, -1.0, 1.0))
                self._max_heat = max(self._max_heat, -u)
                self._zone_u[vav_id] = u
                if (d_idx := act_idx.get("supply_air_damper_percentage_command")) is not None:
                    damper = self.MIN_DAMPER + (1.0 - self.MIN_DAMPER) * abs(u)
                    continuous[d_idx] = 2.0 * damper - 1.0
                if (r_idx := act_idx.get("reheat_valve_percentage_command")) is not None:
                    continuous[r_idx] = 2.0 * max(0.0, -u) - 1.0

        def get_action(self, obs: np.ndarray) -> dict[str, Any]:
            if self._oat_any is not None:
                oat_c = self._oat_kelvin(obs[self._oat_any]) - 273.15
                self._oat_ema = oat_c if self._oat_ema is None else self._oat_ema + (oat_c - self._oat_ema) / self.EMA_STEPS
            extreme = self._oat_ema is not None and self._oat_ema < self.EXTREME_BELOW_C
            mild = self._oat_ema is not None and not extreme and self._oat_ema < self.MILD_BELOW_C
            self._prestart_h = self.EXTREME_PRESTART_H if extreme else self.BASE_PRESTART_H
            self._mild_shift_k = self.MILD_SHIFT_K if mild else 0.0

            hour, day = self._get_hour_and_day(obs)
            self._pi_active = day < 5 and (self.morning_start_hour - self._prestart_h) <= hour < self.evening_start_hour
            self._max_heat = 0.0
            self._zone_u = {}

            action = super().get_action(obs)
            if self.off_hours_shutdown and not self._pi_active:
                cont = np.full(self.n_continuous, -1.0, dtype=np.float32)
                for idx in self.recirculation_indices:
                    cont[idx] = 1.0
                disc = np.zeros(self.n_discrete, dtype=np.int32)
                self._on_steps = [0] * self.n_ahu
                self._last_on = [None] * self.n_ahu
                self._zone_target_offsets = {}
                action = {"continuous_action": cont, "discrete_action": disc}
                for k, dt in (("continuous_action", np.float32), ("discrete_action", np.int32)):
                    sp = self.action_spec[k]
                    action[k] = np.clip(action[k], sp.low, sp.high).astype(dt)
                return action

            cont, disc = action["continuous_action"], action["discrete_action"]
            forced: list[int] = []

            if self._pi_active:
                if self.water_temp_idx is not None and self._max_heat > 0.0:
                    cont[self.water_temp_idx] = max(cont[self.water_temp_idx], np.float32(2.0 * self._max_heat - 1.0))
                    if self.water_pressure_idx is not None:
                        cont[self.water_pressure_idx] = 1.0
                for i, ctrl in enumerate(self.ahu_controllers):
                    cold_sat = self.COLD_SAT
                    if self.v5_mode and ctrl.get("oat_idx") is not None:
                        oat_c = self._oat_kelvin(obs[ctrl["oat_idx"]]) - 273.15
                        cold_sat = self.COLD_SAT - 0.3 * float(np.clip((oat_c - 18.0) / 8.0, 0.0, 1.0))
                    if ctrl["pressure_idx"] is not None and disc[ctrl["run_discrete_idx"]]:
                        cont[ctrl["pressure_idx"]] = -1.0
                    if ctrl["zone_obs_indices"] and not disc[ctrl["run_discrete_idx"]]:
                        forced.append(i)
                        disc[ctrl["run_discrete_idx"]] = 1
                        cont[ctrl["temp_idx"]] = np.float32(cold_sat)
                        if ctrl["pressure_idx"] is not None:
                            cont[ctrl["pressure_idx"]] = -1.0
                    us = [self._zone_u[v] for v, _, _ in ctrl["zones"] if v in self._zone_u]
                    if us and disc[ctrl["run_discrete_idx"]]:
                        d = float(np.quantile(us, self.DEMAND_QUANTILE))
                        if self.mix_sat:
                            frac = float(np.clip((d + 0.15) / 0.30, 0.0, 1.0))
                            cont[ctrl["temp_idx"]] = np.float32((1.0 - frac) * 1.0 + frac * cold_sat)
                        else:
                            cont[ctrl["temp_idx"]] = np.float32(cold_sat if d > 0.0 else 1.0)
                if 0 <= self.water_discrete_idx < self.n_discrete:
                    disc[self.water_discrete_idx] = 1
                for v, u in self._zone_u.items():
                    prev = self._u_ema.get(v, u)
                    self._u_ema[v] = prev + (u - prev) / self.ZONE_EMA_STEPS
                if self.econ_fix:
                    breakeven_k = MIN_STATIC_PRESSURE_PA * ECON_K_PER_PA
                    for ctrl in self.ahu_controllers:
                        r_idx, o_idx = ctrl.get("recirc_idx"), ctrl.get("oat_idx")
                        if r_idx is None or o_idx is None or not disc[ctrl["run_discrete_idx"]] or not ctrl["zone_obs_indices"]:
                            continue
                        outside = self._oat_kelvin(obs[o_idx])
                        inside = float(np.mean([self._denormalize_zone_temp(obs[j]) for j in ctrl["zone_obs_indices"]]))
                        sat_k = SUPPLY_AIR_MIN_K + (float(cont[ctrl["temp_idx"]]) + 1.0) * 0.5 * (
                            SUPPLY_AIR_MAX_K - SUPPLY_AIR_MIN_K
                        )
                        if np.isfinite(outside) and sat_k < inside and (inside - outside) > breakeven_k:
                            f = (inside - sat_k) / (inside - outside)
                            cont[r_idx] = np.float32(2.0 * float(np.clip(1.0 - f, 0.0, 1.0)) - 1.0)
                        else:
                            cont[r_idx] = np.float32(1.0)

            for i, ctrl in enumerate(self.ahu_controllers):
                if not ctrl["zone_obs_indices"]:
                    continue
                run = ctrl["run_discrete_idx"]
                idx = [j for j in (ctrl["temp_idx"], ctrl["pressure_idx"], ctrl.get("recirc_idx")) if j is not None]
                last = self._last_on[i]
                if not disc[run] and 0 < self._on_steps[i] < self.HOLD_STEPS and last is not None and last[0] < 0.0:
                    disc[run] = 1
                    cont[idx] = last
                if disc[run]:
                    self._on_steps[i] += 1
                    self._last_on[i] = cont[idx].copy()
                    if i in forced:
                        self._last_on[i][0] = 0.0
                else:
                    self._on_steps[i] = 0

            for k, dt in (("continuous_action", np.float32), ("discrete_action", np.int32)):
                sp = self.action_spec[k]
                action[k] = np.clip(action[k], sp.low, sp.high).astype(dt)
            return action

    return ZonePIBasePolicy


def create_base_policy(base_mode: str, building_meta_data: Mapping[str, Any], action_spec: Any):
    """Instantiate a base controller by mode ('zone_pi_v6', 'zone_pi_v5', 'zone_pi_v4', 'zone_pi_off', 'zone_pi', or 'pid_water')."""
    if base_mode == "zone_pi_v6":
        return _build_zone_pi_class()(building_meta_data, action_spec, off_hours_shutdown=True, econ_fix=True, v5_mode=True, mix_sat=True)
    if base_mode == "zone_pi_v5":
        return _build_zone_pi_class()(building_meta_data, action_spec, off_hours_shutdown=True, econ_fix=True, v5_mode=True)
    if base_mode == "zone_pi_v4":
        return _build_zone_pi_class()(building_meta_data, action_spec, off_hours_shutdown=True, econ_fix=True)
    if base_mode == "zone_pi_off":
        return _build_zone_pi_class()(building_meta_data, action_spec, off_hours_shutdown=True)
    if base_mode == "zone_pi":
        return _build_zone_pi_class()(building_meta_data, action_spec, off_hours_shutdown=False)
    if base_mode == "pid_water":
        return _import_pid_water()(building_meta_data, action_spec)
    raise ValueError(f"Unsupported base_mode: {base_mode}")


def _numeric_suffix(name: str) -> int:
    match = re.search(r"(\d+)", name)
    return int(match.group(1)) if match else 0


def _cyclic_to_index(sin_val: float, cos_val: float, period: int) -> int:
    angle = float(np.arctan2(sin_val, cos_val))
    return int(np.floor(period * (angle if angle >= 0.0 else angle + 2.0 * np.pi) / (2.0 * np.pi))) % period


def _deadband_error(temp_k: float, low_k: float, high_k: float) -> float:
    return (low_k - temp_k) if temp_k < low_k else ((high_k - temp_k) if temp_k > high_k else 0.0)


class BuildingFeatureExtractor:
    """Extracts fixed-dim Zone (11), AHU (14), Plant (11) features and combines residuals."""

    def __init__(self, building_meta_data: Mapping[str, Any]) -> None:
        self.metadata = building_meta_data
        self.field_names = list(building_meta_data["observation_field_names"])
        name_to_idx = {name: i for i, name in enumerate(self.field_names)}

        self.comfort_window = tuple(float(x) for x in building_meta_data["comfort_temp_window"])
        self.eco_window = tuple(float(x) for x in building_meta_data["eco_temp_window"])
        self.morning_start_hour = int(building_meta_data["morning_start_hour"])
        self.evening_start_hour = int(building_meta_data["evening_start_hour"])
        self.n_discrete = int(building_meta_data["n_discrete_action"])
        self.n_continuous = int(building_meta_data["n_continuous_action"])
        self.temp_indices = list(building_meta_data["temp_indices"])
        self.pressure_indices = list(building_meta_data["pressure_indices"])
        self.recirculation_indices = list(building_meta_data["recirculation_indices"])
        self.water_indices = list(building_meta_data["water_indices"])
        self.zone_action_indices = building_meta_data["zone_action_indices"]
        self.ahu_zone_assignments = building_meta_data["ahu_zone_assignments"]

        zone_norm = building_meta_data["observation_normalization_metadata"]["zone_air_temperature_sensor"]
        self.zone_temp_mean = float(zone_norm["sample_mean"])
        self.zone_temp_std = float(zone_norm["sample_std"])

        self.hod_sin_idx = name_to_idx.get("hod_sin_000")
        self.hod_cos_idx = name_to_idx.get("hod_cos_000")
        self.dow_sin_idx = name_to_idx.get("dow_sin_000")
        self.dow_cos_idx = name_to_idx.get("dow_cos_000")
        self.comfort_mode_now_idx = name_to_idx.get("comfort_mode_now")

        ahu_ids = sorted(self.ahu_zone_assignments.keys(), key=_numeric_suffix)[: len(self.temp_indices)]
        self.n_ahu = len(ahu_ids)
        self.ahu_entries: list[dict[str, Any]] = []
        self.zone_entries: list[dict[str, Any]] = []

        for i, ahu_id in enumerate(ahu_ids):
            oat_idx = name_to_idx.get(f"ahs_{ahu_id}_outside_air_temperature_sensor")
            z_list: list[int] = []
            for room in self.ahu_zone_assignments[ahu_id]:
                vav_id = room.replace("room_", "VAV_")
                temp_obs_idx = name_to_idx.get(f"{vav_id}_zone_air_temperature_sensor")
                if temp_obs_idx is None:
                    continue
                act_map = self.zone_action_indices.get(vav_id, {})
                z_list.append(len(self.zone_entries))
                self.zone_entries.append(
                    {
                        "vav_id": vav_id,
                        "ahu_pos": i,
                        "temp_obs_idx": temp_obs_idx,
                        "heat_sp_idx": name_to_idx.get(f"{vav_id}_zone_air_heating_temperature_setpoint_sensor"),
                        "cool_sp_idx": name_to_idx.get(f"{vav_id}_zone_air_cooling_temperature_setpoint_sensor"),
                        "oat_obs_idx": oat_idx,
                        "damper_act_idx": act_map.get("supply_air_damper_percentage_command"),
                        "reheat_act_idx": act_map.get("reheat_valve_percentage_command"),
                    }
                )
            self.ahu_entries.append(
                {
                    "ahu_id": ahu_id,
                    "temp_act_idx": self.temp_indices[i],
                    "pressure_act_idx": self.pressure_indices[i] if i < len(self.pressure_indices) else None,
                    "recirc_act_idx": self.recirculation_indices[i] if i < len(self.recirculation_indices) else None,
                    "run_discrete_idx": i if i < self.n_discrete else None,
                    "oat_obs_idx": oat_idx,
                    "zone_list_indices": z_list,
                }
            )

        self.water_temp_act_idx = self.water_indices[0] if self.water_indices else None
        self.water_pressure_act_idx = self.pressure_indices[-1] if len(self.pressure_indices) > self.n_ahu else None
        self.water_discrete_idx = self.n_discrete - 1 if self.n_discrete > 0 else None
        self._prev_zone_temps: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_zone_temps = None

    def _denormalize_zone_temp(self, norm_val: float) -> float:
        return float(norm_val) * self.zone_temp_std + self.zone_temp_mean

    def _get_time_signals(self, obs: np.ndarray) -> tuple[float, float, float, float, float]:
        hod_sin = float(obs[self.hod_sin_idx]) if self.hod_sin_idx is not None else 0.0
        hod_cos = float(obs[self.hod_cos_idx]) if self.hod_cos_idx is not None else 1.0
        dow_sin = float(obs[self.dow_sin_idx]) if self.dow_sin_idx is not None else 0.0
        dow_cos = float(obs[self.dow_cos_idx]) if self.dow_cos_idx is not None else 1.0
        hour, day = _cyclic_to_index(hod_sin, hod_cos, 24), _cyclic_to_index(dow_sin, dow_cos, 7)
        if self.comfort_mode_now_idx is not None and np.isfinite(obs[self.comfort_mode_now_idx]):
            is_comfort = 1.0 if float(obs[self.comfort_mode_now_idx]) > 0.5 else 0.0
        else:
            is_comfort = 1.0 if (day < 5 and self.morning_start_hour <= hour < self.evening_start_hour) else 0.0
        return is_comfort, hod_sin, hod_cos, dow_sin, dow_cos

    def extract(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        is_comfort, hod_sin, hod_cos, dow_sin, dow_cos = self._get_time_signals(obs)
        sched_lo, sched_hi = self.comfort_window if is_comfort > 0.5 else self.eco_window

        n_z = len(self.zone_entries)
        zone_feats = np.zeros((n_z, len(ZONE_FEATURE_NAMES)), dtype=np.float32)
        temps_k = np.zeros(n_z, dtype=np.float32)
        errs_k = np.zeros(n_z, dtype=np.float32)
        heats_k = np.zeros(n_z, dtype=np.float32)
        cools_k = np.zeros(n_z, dtype=np.float32)

        for zi, z in enumerate(self.zone_entries):
            t_k = self._denormalize_zone_temp(obs[z["temp_obs_idx"]])
            temps_k[zi] = t_k
            lo, hi = sched_lo, sched_hi
            if z["heat_sp_idx"] is not None and z["cool_sp_idx"] is not None:
                s_lo, s_hi = float(obs[z["heat_sp_idx"]]), float(obs[z["cool_sp_idx"]])
                if np.isfinite(s_lo) and np.isfinite(s_hi) and s_hi > s_lo:
                    lo, hi = s_lo, s_hi
            err, h_sf, c_ex = _deadband_error(t_k, lo, hi), max(0.0, lo - t_k), max(0.0, t_k - hi)
            errs_k[zi], heats_k[zi], cools_k[zi] = err, h_sf, c_ex
            prev_t = float(self._prev_zone_temps[zi]) if self._prev_zone_temps is not None else t_k
            oat_k = float(obs[z["oat_obs_idx"]]) if z["oat_obs_idx"] is not None and np.isfinite(obs[z["oat_obs_idx"]]) else 290.0
            zone_feats[zi] = (
                (t_k - 295.0) / 10.0, h_sf / 5.0, c_ex / 5.0, err / 5.0,
                float(np.clip(t_k - prev_t, -5.0, 5.0)), (oat_k - 290.0) / 20.0,
                is_comfort, hod_sin, hod_cos, dow_sin, dow_cos,
            )

        dt_arr = temps_k - self._prev_zone_temps if self._prev_zone_temps is not None else np.zeros_like(temps_k)
        self._prev_zone_temps = temps_k.copy()

        ahu_feats = np.zeros((len(self.ahu_entries), len(AHU_FEATURE_NAMES)), dtype=np.float32)
        oats: list[float] = []
        for ai, ahu in enumerate(self.ahu_entries):
            zis = ahu["zone_list_indices"]
            oat_k = float(obs[ahu["oat_obs_idx"]]) if ahu["oat_obs_idx"] is not None and np.isfinite(obs[ahu["oat_obs_idx"]]) else 290.0
            oats.append(oat_k)
            if not zis:
                ahu_feats[ai, 9:] = ((oat_k - 290.0) / 20.0, is_comfort, hod_sin, hod_cos, dow_sin)
                continue
            ae, ah, ac, at = errs_k[zis], heats_k[zis], cools_k[zis], temps_k[zis]
            worst = float(ae[int(np.argmax(np.abs(ae)))])
            mean_t = float(np.mean(at))
            ahu_feats[ai] = (
                float(np.mean(ae)) / 5.0, float(np.max(ah)) / 5.0, float(np.max(ac)) / 5.0,
                worst / 5.0, float(np.mean(ah > 0.0)), float(np.mean(ac > 0.0)),
                (mean_t - 295.0) / 10.0, float(np.clip(np.mean(dt_arr[zis]), -5.0, 5.0)),
                (oat_k - mean_t) / 20.0, (oat_k - 290.0) / 20.0, is_comfort, hod_sin, hod_cos, dow_sin,
            )

        mean_oat = float(np.mean(oats)) if oats else 290.0
        if n_z > 0:
            plant_feats = np.array(
                [
                    float(np.mean(heats_k)) / 5.0, float(np.max(heats_k)) / 5.0,
                    float(np.quantile(heats_k, 0.75)) / 5.0, float(np.mean(heats_k > 0.0)),
                    float(np.mean(np.abs(errs_k) > 0.0)), float(np.mean(cools_k)) / 5.0,
                    (mean_oat - 290.0) / 20.0, is_comfort, hod_sin, hod_cos, dow_sin,
                ],
                dtype=np.float32,
            )
        else:
            plant_feats = np.zeros(len(PLANT_FEATURE_NAMES), dtype=np.float32)

        return {"zone_features": zone_feats, "ahu_features": ahu_feats, "plant_features": plant_feats}

    def extract_targets_from_action(self, action: Mapping[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cont, disc = action["continuous_action"], action["discrete_action"]
        y_zone = np.array(
            [
                [
                    float(cont[z["damper_act_idx"]]) if z["damper_act_idx"] is not None else -1.0,
                    float(cont[z["reheat_act_idx"]]) if z["reheat_act_idx"] is not None else -1.0,
                ]
                for z in self.zone_entries
            ],
            dtype=np.float32,
        ).reshape(-1, 2)
        y_ahu = np.array(
            [
                [
                    float(cont[a["temp_act_idx"]]),
                    float(cont[a["pressure_act_idx"]]) if a["pressure_act_idx"] is not None else -1.0,
                    float(cont[a["recirc_act_idx"]]) if a["recirc_act_idx"] is not None else 1.0,
                    float(disc[a["run_discrete_idx"]]) if a["run_discrete_idx"] is not None else 0.0,
                ]
                for a in self.ahu_entries
            ],
            dtype=np.float32,
        ).reshape(-1, 4)
        y_plant = np.array(
            [
                float(cont[self.water_temp_act_idx]) if self.water_temp_act_idx is not None else -1.0,
                float(cont[self.water_pressure_act_idx]) if self.water_pressure_act_idx is not None else -1.0,
                float(disc[self.water_discrete_idx]) if self.water_discrete_idx is not None else 0.0,
            ],
            dtype=np.float32,
        )
        return y_zone, y_ahu, y_plant

    def append_base_action_features(
        self, feats: dict[str, np.ndarray], base_action: Mapping[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        """Append base policy continuous commands so residual MLPs see the baseline proposal."""
        y_z, y_a, y_p = self.extract_targets_from_action(base_action)
        zf, af, pf = feats["zone_features"], feats["ahu_features"], feats["plant_features"]
        z_out = (
            np.concatenate([zf, y_z], axis=1)
            if len(zf) > 0
            else np.zeros((0, len(ZONE_FEATURE_NAMES) + 2), np.float32)
        )
        a_out = (
            np.concatenate([af, y_a[:, :3]], axis=1)
            if len(af) > 0
            else np.zeros((0, len(AHU_FEATURE_NAMES) + 3), np.float32)
        )
        p_out = np.concatenate([pf, y_p[:2]], axis=0)
        return {
            "zone_features": z_out.astype(np.float32),
            "ahu_features": a_out.astype(np.float32),
            "plant_features": p_out.astype(np.float32),
        }

    def apply_residual_to_base(
        self,
        base_action: Mapping[str, np.ndarray],
        res_zone: np.ndarray,
        res_ahu: np.ndarray,
        res_plant: np.ndarray,
        res_scale_cont: float = 0.4,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Add bounded continuous residuals on running units while preserving safe base switches."""
        cont = np.asarray(base_action["continuous_action"], dtype=np.float32).copy()
        disc = np.asarray(base_action["discrete_action"], dtype=np.int32).copy()

        ahu_on = [bool(a["run_discrete_idx"] is not None and disc[a["run_discrete_idx"]] == 1) for a in self.ahu_entries]
        for zi, z in enumerate(self.zone_entries):
            if not ahu_on[z["ahu_pos"]]:
                continue
            if z["damper_act_idx"] is not None:
                cont[z["damper_act_idx"]] += res_scale_cont * float(res_zone[zi, 0])
            if z["reheat_act_idx"] is not None:
                cont[z["reheat_act_idx"]] += res_scale_cont * float(res_zone[zi, 1])

        for ai, ahu in enumerate(self.ahu_entries):
            if not ahu_on[ai]:
                continue
            cont[ahu["temp_act_idx"]] += res_scale_cont * float(res_ahu[ai, 0])
            if ahu["pressure_act_idx"] is not None:
                cont[ahu["pressure_act_idx"]] += res_scale_cont * float(res_ahu[ai, 1])
            if ahu["recirc_act_idx"] is not None:
                cont[ahu["recirc_act_idx"]] += res_scale_cont * float(res_ahu[ai, 2])

        pump_on = self.water_discrete_idx is not None and disc[self.water_discrete_idx] == 1
        if pump_on:
            if self.water_temp_act_idx is not None:
                cont[self.water_temp_act_idx] += res_scale_cont * float(res_plant[0])
            if self.water_pressure_act_idx is not None:
                cont[self.water_pressure_act_idx] += res_scale_cont * float(res_plant[1])

        return np.clip(cont, -1.0, 1.0).astype(np.float32), disc


class _NumpyMLP:
    """Inference-only ReLU MLP backed by .npz arrays."""

    def __init__(self, weights: Mapping[str, np.ndarray], prefix: str) -> None:
        self.x_mean = weights[f"{prefix}_x_mean"].astype(np.float32)
        self.x_std = np.maximum(weights[f"{prefix}_x_std"].astype(np.float32), 1e-6)
        self.layers: list[tuple[np.ndarray, np.ndarray]] = []
        i = 0
        while f"{prefix}_W{i}" in weights:
            self.layers.append((weights[f"{prefix}_W{i}"].astype(np.float32), weights[f"{prefix}_b{i}"].astype(np.float32)))
            i += 1
        if not self.layers:
            raise ValueError(f"No MLP layers found for prefix '{prefix}'.")

    def forward(self, x: np.ndarray) -> np.ndarray:
        single = x.ndim == 1
        h = ((x[None, :] if single else x).astype(np.float32) - self.x_mean) / self.x_std
        for idx, (w, b) in enumerate(self.layers):
            h = h @ w + b
            if idx < len(self.layers) - 1:
                h = np.maximum(h, 0.0)
        return h[0] if single else h


class TV2LearnedPolicy:
    """TV2 building-agnostic learned policy (pure MLP or Residual RL over base)."""

    name = "tv2_learned"

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Mapping[str, Any],
        weights_path: str | Path | None = None,
    ) -> None:
        self.extractor = BuildingFeatureExtractor(building_meta_data)
        c_sp, d_sp = action_spec["continuous_action"], action_spec["discrete_action"]
        self.n_continuous, self.n_discrete = int(c_sp.shape[0]), int(d_sp.shape[0])
        self.cont_low, self.cont_high = np.asarray(c_sp.low, np.float32), np.asarray(c_sp.high, np.float32)
        self.disc_low, self.disc_high = np.asarray(d_sp.low, np.int32), np.asarray(d_sp.high, np.int32)

        resolved = Path(weights_path) if weights_path is not None else DEFAULT_WEIGHTS_PATH
        self.has_weights, self.base_mode, self.res_scale_cont = False, "none", 0.25
        self.use_base_action_feats = False
        self.target_scale_k = 0.0
        self.sat_scale = 0.0
        self._zone_vav_ids = [z["vav_id"] for z in self.extractor.zone_entries]
        self.base_policy: Any = None
        self.zone_mlp = self.ahu_mlp = self.plant_mlp = None

        if resolved.exists():
            data = np.load(resolved)
            self.zone_mlp = _NumpyMLP(data, "zone")
            self.ahu_mlp = _NumpyMLP(data, "ahu")
            self.plant_mlp = _NumpyMLP(data, "plant")
            self.has_weights = True
            if "base_mode" in data.files:
                self.base_mode = str(np.asarray(data["base_mode"]).item())
            if "res_scale_cont" in data.files:
                self.res_scale_cont = float(np.asarray(data["res_scale_cont"]).item())
            if "use_base_action_feats" in data.files:
                self.use_base_action_feats = bool(int(np.asarray(data["use_base_action_feats"]).item()))
            if "target_scale_k" in data.files:
                self.target_scale_k = float(np.asarray(data["target_scale_k"]).item())
            if "sat_scale" in data.files:
                self.sat_scale = float(np.asarray(data["sat_scale"]).item())
            if self.base_mode != "none":
                self.base_policy = create_base_policy(self.base_mode, building_meta_data, action_spec)
        else:
            print(f"[TV2LearnedPolicy] Weights not found at {resolved}; using fallback.", flush=True)

    def reset(self) -> None:
        self.extractor.reset()
        if hasattr(self.base_policy, "reset"):
            self.base_policy.reset()

    def _predict_ml(self, feats: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self.zone_mlp and self.ahu_mlp and self.plant_mlp
        zf, af, pf = feats["zone_features"], feats["ahu_features"], feats["plant_features"]
        z_out = self.zone_mlp.layers[-1][1].shape[0]
        a_out = self.ahu_mlp.layers[-1][1].shape[0]
        yz = self.zone_mlp.forward(zf) if len(zf) > 0 else np.zeros((0, z_out), np.float32)
        ya = self.ahu_mlp.forward(af) if len(af) > 0 else np.zeros((0, a_out), np.float32)
        return yz, ya, self.plant_mlp.forward(pf)

    def _predict_fallback(self, feats: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        zf, af, pf = feats["zone_features"], feats["ahu_features"], feats["plant_features"]
        yz = np.zeros((len(zf), 2), np.float32)
        if len(zf) > 0:
            yz[:, 0] = 2.0 * np.clip(np.abs(zf[:, 3] * 5.0) / 2.0, 0.0, 1.0) - 1.0
            yz[:, 1] = 2.0 * np.clip((zf[:, 1] * 5.0) / 2.0, 0.0, 1.0) - 1.0
        ya = np.zeros((len(af), 4), np.float32)
        if len(af) > 0:
            u = np.clip(0.5 * (af[:, 3] * 5.0), -1.0, 1.0)
            on = (np.abs(af[:, 3] * 5.0) > 0.0).astype(np.float32)
            ya[:, 0], ya[:, 1] = np.where(on > 0.5, u, -1.0), np.where(on > 0.5, np.clip(2.0 * np.abs(u) - 1.0, -1.0, 1.0), -1.0)
            ya[:, 2], ya[:, 3] = 1.0, on
        any_h = bool(len(af) > 0 and np.any(af[:, 3] > 0.0))
        any_on = bool(len(ya) > 0 and np.any(ya[:, 3] >= 0.5))
        w_frac = float(np.clip((float(pf[0]) * 5.0) / 4.0, 0.0, 1.0)) if any_h else 0.0
        yp = np.array([2.0 * w_frac - 1.0 if any_h else -1.0, 1.0 if any_on else -1.0, 1.0 if any_on else 0.0], np.float32)
        return yz, ya, yp

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        feats = self.extractor.extract(obs)
        if self.has_weights and self.base_policy is not None:
            base_action = self.base_policy.get_action(obs)
            if getattr(self.base_policy, "_pi_active", True):
                ml_feats = (
                    self.extractor.append_base_action_features(feats, base_action)
                    if self.use_base_action_feats
                    else feats
                )
                raw_z, raw_a, raw_p = self._predict_ml(ml_feats)
                res_z = np.tanh(raw_z[:, :2]) if len(raw_z) > 0 else raw_z
                res_a = np.tanh(raw_a) if len(raw_a) > 0 else raw_a
                cont, disc = self.extractor.apply_residual_to_base(
                    base_action, res_z, res_a, np.tanh(raw_p), res_scale_cont=self.res_scale_cont,
                )
                if self.sat_scale > 0.0 and len(res_a) > 0:
                    for ai, ahu in enumerate(self.extractor.ahu_entries):
                        if ahu["run_discrete_idx"] is not None and disc[ahu["run_discrete_idx"]] == 1:
                            cont[ahu["temp_act_idx"]] = float(
                                np.clip(cont[ahu["temp_act_idx"]] + self.sat_scale * float(res_a[ai, 0]), -1.0, 1.0)
                            )
                if (
                    self.target_scale_k > 0.0
                    and len(raw_z) > 0
                    and raw_z.shape[1] >= 3
                    and hasattr(self.base_policy, "set_zone_target_offsets")
                ):
                    self.base_policy.set_zone_target_offsets(
                        self._zone_vav_ids, np.tanh(raw_z[:, 2]) * self.target_scale_k
                    )
            else:
                cont = np.asarray(base_action["continuous_action"], dtype=np.float32).copy()
                disc = np.asarray(base_action["discrete_action"], dtype=np.int32).copy()
                if hasattr(self.base_policy, "clear_zone_target_offsets"):
                    self.base_policy.clear_zone_target_offsets()
        else:
            yz, ya, yp = self._predict_ml(feats) if self.has_weights else self._predict_fallback(feats)
            cont = np.full(self.n_continuous, -1.0, dtype=np.float32)
            for rc in self.extractor.recirculation_indices:
                cont[rc] = 1.0
            disc = np.zeros(self.n_discrete, dtype=np.int32)
            for zi, z in enumerate(self.extractor.zone_entries):
                if z["damper_act_idx"] is not None:
                    cont[z["damper_act_idx"]] = yz[zi, 0]
                if z["reheat_act_idx"] is not None:
                    cont[z["reheat_act_idx"]] = yz[zi, 1]
            for ai, ahu in enumerate(self.extractor.ahu_entries):
                on = 1 if ya[ai, 3] >= 0.5 else 0
                if ahu["run_discrete_idx"] is not None:
                    disc[ahu["run_discrete_idx"]] = on
                cont[ahu["temp_act_idx"]] = ya[ai, 0] if on else -1.0
                if ahu["pressure_act_idx"] is not None:
                    cont[ahu["pressure_act_idx"]] = ya[ai, 1] if on else -1.0
                if ahu["recirc_act_idx"] is not None:
                    cont[ahu["recirc_act_idx"]] = ya[ai, 2]
            p_on = 1 if yp[2] >= 0.5 else 0
            if self.extractor.water_discrete_idx is not None:
                disc[self.extractor.water_discrete_idx] = p_on
            if self.extractor.water_temp_act_idx is not None:
                cont[self.extractor.water_temp_act_idx] = yp[0] if p_on else -1.0
            if self.extractor.water_pressure_act_idx is not None:
                cont[self.extractor.water_pressure_act_idx] = yp[1] if p_on else -1.0

        cont = np.clip(np.nan_to_num(cont, nan=0.0, posinf=1.0, neginf=-1.0), self.cont_low, self.cont_high).astype(np.float32)
        disc = np.clip(disc, self.disc_low, self.disc_high).astype(np.int32)
        return {"continuous_action": cont, "discrete_action": disc}
