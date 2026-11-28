"""TV2 Learned HVAC Control Policy and Building-Agnostic Feature Extractor.

This module implements:
1. ``BuildingFeatureExtractor``: converts variable-size building observations
   into fixed-size feature matrices at three levels:
   - Per-Zone (VAV): 11 features -> predicts [damper, reheat] (2 targets)
   - Per-AHU: 14 features -> predicts [supply_temp, pressure, recirc, run] (4 targets)
   - Plant (Hot Water): 11 features -> predicts [water_temp, water_pressure, pump_run] (3 targets)
2. ``_NumpyMLP``: pure-NumPy inference for a trained multi-layer perceptron
   exported from PyTorch (.npz), so submission notebooks need no extra runtime
   dependencies and incur zero torch import overhead.
3. ``TV2LearnedPolicy``: competition-compatible policy class implementing
   ``__init__(building_meta_data, action_spec)`` and ``get_action(obs)``.
   Loads ``tv2_weights.npz`` when available; otherwise runs a safe built-in
   proportional fallback controller so the pipeline can be tested and submitted
   immediately.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_WEIGHTS_PATH = Path(__file__).resolve().parent / "tv2_weights.npz"

ZONE_FEATURE_NAMES: tuple[str, ...] = (
    "zone_temp_norm_k",
    "heat_shortfall_norm",
    "cool_excess_norm",
    "deadband_err_norm",
    "delta_temp_k",
    "oat_norm_k",
    "is_comfort_hour",
    "hod_sin",
    "hod_cos",
    "dow_sin",
    "dow_cos",
)

AHU_FEATURE_NAMES: tuple[str, ...] = (
    "mean_err_norm",
    "max_heat_err_norm",
    "max_cool_err_norm",
    "worst_signed_err_norm",
    "frac_zones_cold",
    "frac_zones_hot",
    "mean_temp_norm_k",
    "mean_delta_temp_k",
    "oat_minus_indoor_norm",
    "oat_norm_k",
    "is_comfort_hour",
    "hod_sin",
    "hod_cos",
    "dow_sin",
)

PLANT_FEATURE_NAMES: tuple[str, ...] = (
    "mean_heat_shortfall_norm",
    "max_heat_shortfall_norm",
    "q75_heat_shortfall_norm",
    "frac_zones_cold",
    "frac_zones_out_of_band",
    "mean_cool_excess_norm",
    "mean_oat_norm_k",
    "is_comfort_hour",
    "hod_sin",
    "hod_cos",
    "dow_sin",
)


def _numeric_suffix(name: str) -> int:
    match = re.search(r"(\d+)", name)
    return int(match.group(1)) if match else 0


def _cyclic_to_index(sin_val: float, cos_val: float, period: int) -> int:
    angle = float(np.arctan2(sin_val, cos_val))
    if angle < 0.0:
        angle += 2.0 * np.pi
    return int(np.floor(period * angle / (2.0 * np.pi))) % period


def _deadband_error(temp_k: float, low_k: float, high_k: float) -> float:
    """Positive if too cold (needs heating), negative if too hot (needs cooling)."""
    if temp_k < low_k:
        return low_k - temp_k
    if temp_k > high_k:
        return high_k - temp_k
    return 0.0


class BuildingFeatureExtractor:
    """Extracts fixed-dimension features and action targets for any building."""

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

        norm_meta = building_meta_data["observation_normalization_metadata"]
        zone_norm = norm_meta["zone_air_temperature_sensor"]
        self.zone_temp_mean = float(zone_norm["sample_mean"])
        self.zone_temp_std = float(zone_norm["sample_std"])

        self.hod_sin_idx = name_to_idx.get("hod_sin_000")
        self.hod_cos_idx = name_to_idx.get("hod_cos_000")
        self.dow_sin_idx = name_to_idx.get("dow_sin_000")
        self.dow_cos_idx = name_to_idx.get("dow_cos_000")

        ahu_ids = sorted(self.ahu_zone_assignments.keys(), key=_numeric_suffix)
        self.n_ahu = min(len(self.temp_indices), len(ahu_ids))
        ahu_ids = ahu_ids[: self.n_ahu]

        self.ahu_entries: list[dict[str, Any]] = []
        self.zone_entries: list[dict[str, Any]] = []

        for i, ahu_id in enumerate(ahu_ids):
            oat_idx = name_to_idx.get(f"ahs_{ahu_id}_outside_air_temperature_sensor")
            ahu_zone_list_indices: list[int] = []

            for room in self.ahu_zone_assignments[ahu_id]:
                vav_id = room.replace("room_", "VAV_")
                temp_obs_idx = name_to_idx.get(f"{vav_id}_zone_air_temperature_sensor")
                if temp_obs_idx is None:
                    continue

                heat_sp_idx = name_to_idx.get(
                    f"{vav_id}_zone_air_heating_temperature_setpoint_sensor"
                )
                cool_sp_idx = name_to_idx.get(
                    f"{vav_id}_zone_air_cooling_temperature_setpoint_sensor"
                )
                act_map = self.zone_action_indices.get(vav_id, {})
                zone_list_idx = len(self.zone_entries)
                ahu_zone_list_indices.append(zone_list_idx)

                self.zone_entries.append(
                    {
                        "vav_id": vav_id,
                        "ahu_pos": i,
                        "temp_obs_idx": temp_obs_idx,
                        "heat_sp_idx": heat_sp_idx,
                        "cool_sp_idx": cool_sp_idx,
                        "oat_obs_idx": oat_idx,
                        "damper_act_idx": act_map.get("supply_air_damper_percentage_command"),
                        "reheat_act_idx": act_map.get("reheat_valve_percentage_command"),
                    }
                )

            self.ahu_entries.append(
                {
                    "ahu_id": ahu_id,
                    "temp_act_idx": self.temp_indices[i],
                    "pressure_act_idx": (
                        self.pressure_indices[i] if i < len(self.pressure_indices) else None
                    ),
                    "recirc_act_idx": (
                        self.recirculation_indices[i]
                        if i < len(self.recirculation_indices)
                        else None
                    ),
                    "run_discrete_idx": i if i < self.n_discrete else None,
                    "oat_obs_idx": oat_idx,
                    "zone_list_indices": ahu_zone_list_indices,
                }
            )

        self.water_temp_act_idx = self.water_indices[0] if self.water_indices else None
        self.water_pressure_act_idx = (
            self.pressure_indices[-1] if len(self.pressure_indices) > self.n_ahu else None
        )
        self.water_discrete_idx = self.n_discrete - 1 if self.n_discrete > 0 else None

        self._prev_zone_temps: np.ndarray | None = None

    def reset(self) -> None:
        """Reset step-to-step temperature history at episode start."""
        self._prev_zone_temps = None

    def _denormalize_zone_temp(self, norm_val: float) -> float:
        return float(norm_val) * self.zone_temp_std + self.zone_temp_mean

    def _get_time_signals(self, obs: np.ndarray) -> tuple[float, float, float, float, float]:
        hod_sin = float(obs[self.hod_sin_idx]) if self.hod_sin_idx is not None else 0.0
        hod_cos = float(obs[self.hod_cos_idx]) if self.hod_cos_idx is not None else 1.0
        dow_sin = float(obs[self.dow_sin_idx]) if self.dow_sin_idx is not None else 0.0
        dow_cos = float(obs[self.dow_cos_idx]) if self.dow_cos_idx is not None else 1.0

        hour = _cyclic_to_index(hod_sin, hod_cos, 24)
        day = _cyclic_to_index(dow_sin, dow_cos, 7)
        is_comfort = (
            1.0
            if (day < 5 and self.morning_start_hour <= hour < self.evening_start_hour)
            else 0.0
        )
        return is_comfort, hod_sin, hod_cos, dow_sin, dow_cos

    def extract(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Extract (zone_features, ahu_features, plant_features) from obs."""
        is_comfort, hod_sin, hod_cos, dow_sin, dow_cos = self._get_time_signals(obs)
        sched_low, sched_high = self.comfort_window if is_comfort > 0.5 else self.eco_window

        n_zones = len(self.zone_entries)
        zone_feats = np.zeros((n_zones, len(ZONE_FEATURE_NAMES)), dtype=np.float32)

        zone_temps_k = np.zeros(n_zones, dtype=np.float32)
        zone_errors_k = np.zeros(n_zones, dtype=np.float32)
        zone_heat_shortfalls = np.zeros(n_zones, dtype=np.float32)
        zone_cool_excesses = np.zeros(n_zones, dtype=np.float32)

        for z_idx, z in enumerate(self.zone_entries):
            temp_k = self._denormalize_zone_temp(obs[z["temp_obs_idx"]])
            zone_temps_k[z_idx] = temp_k

            lo, hi = sched_low, sched_high
            if z["heat_sp_idx"] is not None and z["cool_sp_idx"] is not None:
                s_lo = float(obs[z["heat_sp_idx"]])
                s_hi = float(obs[z["cool_sp_idx"]])
                if np.isfinite(s_lo) and np.isfinite(s_hi) and s_hi > s_lo:
                    lo, hi = s_lo, s_hi

            err = _deadband_error(temp_k, lo, hi)
            heat_sf = max(0.0, lo - temp_k)
            cool_ex = max(0.0, temp_k - hi)

            zone_errors_k[z_idx] = err
            zone_heat_shortfalls[z_idx] = heat_sf
            zone_cool_excesses[z_idx] = cool_ex

            prev_t = (
                float(self._prev_zone_temps[z_idx])
                if self._prev_zone_temps is not None
                else temp_k
            )
            delta_t = float(np.clip(temp_k - prev_t, -5.0, 5.0))

            oat_k = (
                float(obs[z["oat_obs_idx"]])
                if z["oat_obs_idx"] is not None and np.isfinite(obs[z["oat_obs_idx"]])
                else 290.0
            )

            zone_feats[z_idx] = (
                (temp_k - 295.0) / 10.0,
                heat_sf / 5.0,
                cool_ex / 5.0,
                err / 5.0,
                delta_t,
                (oat_k - 290.0) / 20.0,
                is_comfort,
                hod_sin,
                hod_cos,
                dow_sin,
                dow_cos,
            )

        delta_temps = (
            zone_temps_k - self._prev_zone_temps
            if self._prev_zone_temps is not None
            else np.zeros_like(zone_temps_k)
        )
        self._prev_zone_temps = zone_temps_k.copy()

        n_ahus = len(self.ahu_entries)
        ahu_feats = np.zeros((n_ahus, len(AHU_FEATURE_NAMES)), dtype=np.float32)
        oat_readings: list[float] = []

        for a_idx, ahu in enumerate(self.ahu_entries):
            z_indices = ahu["zone_list_indices"]
            oat_k = (
                float(obs[ahu["oat_obs_idx"]])
                if ahu["oat_obs_idx"] is not None and np.isfinite(obs[ahu["oat_obs_idx"]])
                else 290.0
            )
            oat_readings.append(oat_k)

            if not z_indices:
                ahu_feats[a_idx] = (
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                    (oat_k - 290.0) / 20.0, is_comfort, hod_sin, hod_cos, dow_sin,
                )
                continue

            errs = zone_errors_k[z_indices]
            heats = zone_heat_shortfalls[z_indices]
            cools = zone_cool_excesses[z_indices]
            temps = zone_temps_k[z_indices]
            dtemps = delta_temps[z_indices]

            mean_err = float(np.mean(errs))
            max_heat = float(np.max(heats))
            max_cool = float(np.max(cools))
            worst_idx = int(np.argmax(np.abs(errs)))
            worst_signed = float(errs[worst_idx])
            frac_cold = float(np.mean(heats > 0.0))
            frac_hot = float(np.mean(cools > 0.0))
            mean_temp = float(np.mean(temps))
            mean_dt = float(np.clip(np.mean(dtemps), -5.0, 5.0))

            ahu_feats[a_idx] = (
                mean_err / 5.0,
                max_heat / 5.0,
                max_cool / 5.0,
                worst_signed / 5.0,
                frac_cold,
                frac_hot,
                (mean_temp - 295.0) / 10.0,
                mean_dt,
                (oat_k - mean_temp) / 20.0,
                (oat_k - 290.0) / 20.0,
                is_comfort,
                hod_sin,
                hod_cos,
                dow_sin,
            )

        mean_oat = float(np.mean(oat_readings)) if oat_readings else 290.0
        if n_zones > 0:
            plant_feats = np.array(
                [
                    float(np.mean(zone_heat_shortfalls)) / 5.0,
                    float(np.max(zone_heat_shortfalls)) / 5.0,
                    float(np.quantile(zone_heat_shortfalls, 0.75)) / 5.0,
                    float(np.mean(zone_heat_shortfalls > 0.0)),
                    float(np.mean(np.abs(zone_errors_k) > 0.0)),
                    float(np.mean(zone_cool_excesses)) / 5.0,
                    (mean_oat - 290.0) / 20.0,
                    is_comfort,
                    hod_sin,
                    hod_cos,
                    dow_sin,
                ],
                dtype=np.float32,
            )
        else:
            plant_feats = np.zeros(len(PLANT_FEATURE_NAMES), dtype=np.float32)

        return {
            "zone_features": zone_feats,
            "ahu_features": ahu_feats,
            "plant_features": plant_feats,
        }

    def extract_targets_from_action(
        self, action: Mapping[str, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract aligned (y_zone, y_ahu, y_plant) teacher targets from an action dict."""
        cont = action["continuous_action"]
        disc = action["discrete_action"]

        y_zone = np.zeros((len(self.zone_entries), 2), dtype=np.float32)
        for z_idx, z in enumerate(self.zone_entries):
            d_idx = z["damper_act_idx"]
            r_idx = z["reheat_act_idx"]
            y_zone[z_idx, 0] = float(cont[d_idx]) if d_idx is not None else -1.0
            y_zone[z_idx, 1] = float(cont[r_idx]) if r_idx is not None else -1.0

        y_ahu = np.zeros((len(self.ahu_entries), 4), dtype=np.float32)
        for a_idx, ahu in enumerate(self.ahu_entries):
            t_idx = ahu["temp_act_idx"]
            p_idx = ahu["pressure_act_idx"]
            rc_idx = ahu["recirc_act_idx"]
            d_idx = ahu["run_discrete_idx"]
            y_ahu[a_idx, 0] = float(cont[t_idx])
            y_ahu[a_idx, 1] = float(cont[p_idx]) if p_idx is not None else -1.0
            y_ahu[a_idx, 2] = float(cont[rc_idx]) if rc_idx is not None else 1.0
            y_ahu[a_idx, 3] = float(disc[d_idx]) if d_idx is not None else 0.0

        y_plant = np.array(
            [
                float(cont[self.water_temp_act_idx])
                if self.water_temp_act_idx is not None
                else -1.0,
                float(cont[self.water_pressure_act_idx])
                if self.water_pressure_act_idx is not None
                else -1.0,
                float(disc[self.water_discrete_idx])
                if self.water_discrete_idx is not None
                else 0.0,
            ],
            dtype=np.float32,
        )
        return y_zone, y_ahu, y_plant


class _NumpyMLP:
    """Lightweight inference-only MLP backed by weights exported in .npz."""

    def __init__(self, weights: Mapping[str, np.ndarray], prefix: str) -> None:
        self.x_mean = weights[f"{prefix}_x_mean"].astype(np.float32)
        self.x_std = np.maximum(weights[f"{prefix}_x_std"].astype(np.float32), 1e-6)
        self.layers: list[tuple[np.ndarray, np.ndarray]] = []
        layer_idx = 0
        while f"{prefix}_W{layer_idx}" in weights:
            w = weights[f"{prefix}_W{layer_idx}"].astype(np.float32)
            b = weights[f"{prefix}_b{layer_idx}"].astype(np.float32)
            self.layers.append((w, b))
            layer_idx += 1
        if not self.layers:
            raise ValueError(f"No MLP layers found in weights for prefix '{prefix}'.")

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Run forward pass on shape (N, D) or (D,) and return (N, Out) or (Out,)."""
        single = x.ndim == 1
        h = x[None, :] if single else x
        h = (h.astype(np.float32) - self.x_mean) / self.x_std
        for idx, (w, b) in enumerate(self.layers):
            h = h @ w + b
            if idx < len(self.layers) - 1:
                h = np.maximum(h, 0.0)
        return h[0] if single else h


class TV2LearnedPolicy:
    """TV2 building-agnostic learned HVAC control policy."""

    name = "tv2_learned"

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Mapping[str, Any],
        weights_path: str | Path | None = None,
    ) -> None:
        self.metadata = building_meta_data
        self.action_spec = action_spec
        self.extractor = BuildingFeatureExtractor(building_meta_data)

        cont_spec = action_spec["continuous_action"]
        disc_spec = action_spec["discrete_action"]
        self.n_continuous = int(cont_spec.shape[0])
        self.n_discrete = int(disc_spec.shape[0])
        self.cont_low = np.asarray(cont_spec.low, dtype=np.float32)
        self.cont_high = np.asarray(cont_spec.high, dtype=np.float32)
        self.disc_low = np.asarray(disc_spec.low, dtype=np.int32)
        self.disc_high = np.asarray(disc_spec.high, dtype=np.int32)

        resolved_weights = Path(weights_path) if weights_path is not None else DEFAULT_WEIGHTS_PATH
        self.has_weights = False
        self.zone_mlp: _NumpyMLP | None = None
        self.ahu_mlp: _NumpyMLP | None = None
        self.plant_mlp: _NumpyMLP | None = None

        if resolved_weights.exists():
            data = np.load(resolved_weights)
            self.zone_mlp = _NumpyMLP(data, "zone")
            self.ahu_mlp = _NumpyMLP(data, "ahu")
            self.plant_mlp = _NumpyMLP(data, "plant")
            self.has_weights = True
        else:
            print(
                f"[TV2LearnedPolicy] Weights not found at {resolved_weights}; "
                "using built-in proportional fallback mode.",
                flush=True,
            )

    def reset(self) -> None:
        self.extractor.reset()

    def _predict_with_ml(
        self, feats: dict[str, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self.zone_mlp is not None
        assert self.ahu_mlp is not None
        assert self.plant_mlp is not None

        zone_f = feats["zone_features"]
        ahu_f = feats["ahu_features"]
        plant_f = feats["plant_features"]

        y_zone = (
            self.zone_mlp.forward(zone_f)
            if len(zone_f) > 0
            else np.zeros((0, 2), dtype=np.float32)
        )
        y_ahu = (
            self.ahu_mlp.forward(ahu_f)
            if len(ahu_f) > 0
            else np.zeros((0, 4), dtype=np.float32)
        )
        y_plant = self.plant_mlp.forward(plant_f)
        return y_zone, y_ahu, y_plant

    def _predict_fallback(
        self, feats: dict[str, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Transparent proportional fallback before weights are trained on GPU."""
        zone_f = feats["zone_features"]
        ahu_f = feats["ahu_features"]
        plant_f = feats["plant_features"]

        # zone_f[:, 3] = deadband_err / 5.0; zone_f[:, 1] = heat_shortfall / 5.0
        y_zone = np.zeros((len(zone_f), 2), dtype=np.float32)
        if len(zone_f) > 0:
            err_k = zone_f[:, 3] * 5.0
            heat_k = zone_f[:, 1] * 5.0
            damper = np.clip(np.abs(err_k) / 2.0, 0.0, 1.0)
            reheat = np.clip(heat_k / 2.0, 0.0, 1.0)
            y_zone[:, 0] = 2.0 * damper - 1.0
            y_zone[:, 1] = 2.0 * reheat - 1.0

        # ahu_f[:, 3] = worst_signed_err / 5.0
        y_ahu = np.zeros((len(ahu_f), 4), dtype=np.float32)
        if len(ahu_f) > 0:
            worst_err_k = ahu_f[:, 3] * 5.0
            u = np.clip(0.5 * worst_err_k, -1.0, 1.0)
            active = (np.abs(worst_err_k) > 0.0).astype(np.float32)
            y_ahu[:, 0] = np.where(active > 0.5, u, -1.0)
            y_ahu[:, 1] = np.where(active > 0.5, np.clip(2.0 * np.abs(u) - 1.0, -1.0, 1.0), -1.0)
            y_ahu[:, 2] = 1.0
            y_ahu[:, 3] = active

        # plant_f[0] = mean_heat_shortfall / 5.0
        mean_heat_k = float(plant_f[0]) * 5.0
        any_heating = bool(np.any(ahu_f[:, 3] > 0.0)) if len(ahu_f) > 0 else False
        any_active = bool(np.any(y_ahu[:, 3] >= 0.5)) if len(y_ahu) > 0 else False
        water_frac = float(np.clip(mean_heat_k / 4.0, 0.0, 1.0)) if any_heating else 0.0
        y_plant = np.array(
            [
                2.0 * water_frac - 1.0 if any_heating else -1.0,
                1.0 if any_active else -1.0,
                1.0 if any_active else 0.0,
            ],
            dtype=np.float32,
        )
        return y_zone, y_ahu, y_plant

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        feats = self.extractor.extract(obs)
        if self.has_weights:
            y_zone, y_ahu, y_plant = self._predict_with_ml(feats)
        else:
            y_zone, y_ahu, y_plant = self._predict_fallback(feats)

        # Initialize unused continuous slots to -1.0 (not 0.0 midpoint) and
        # recirculation slots to 1.0 so uncommanded actuators never sit half-open.
        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        for rc_idx in self.extractor.recirculation_indices:
            continuous[rc_idx] = 1.0
        discrete = np.zeros(self.n_discrete, dtype=np.int32)

        for z_idx, z in enumerate(self.extractor.zone_entries):
            if z["damper_act_idx"] is not None:
                continuous[z["damper_act_idx"]] = float(np.clip(y_zone[z_idx, 0], -1.0, 1.0))
            if z["reheat_act_idx"] is not None:
                continuous[z["reheat_act_idx"]] = float(np.clip(y_zone[z_idx, 1], -1.0, 1.0))

        for a_idx, ahu in enumerate(self.extractor.ahu_entries):
            continuous[ahu["temp_act_idx"]] = float(np.clip(y_ahu[a_idx, 0], -1.0, 1.0))
            if ahu["pressure_act_idx"] is not None:
                continuous[ahu["pressure_act_idx"]] = float(np.clip(y_ahu[a_idx, 1], -1.0, 1.0))
            if ahu["recirc_act_idx"] is not None:
                continuous[ahu["recirc_act_idx"]] = float(np.clip(y_ahu[a_idx, 2], -1.0, 1.0))
            if ahu["run_discrete_idx"] is not None:
                discrete[ahu["run_discrete_idx"]] = 1 if y_ahu[a_idx, 3] >= 0.5 else 0

        if self.extractor.water_temp_act_idx is not None:
            continuous[self.extractor.water_temp_act_idx] = float(np.clip(y_plant[0], -1.0, 1.0))
        if self.extractor.water_pressure_act_idx is not None:
            continuous[self.extractor.water_pressure_act_idx] = float(np.clip(y_plant[1], -1.0, 1.0))
        if self.extractor.water_discrete_idx is not None:
            discrete[self.extractor.water_discrete_idx] = 1 if y_plant[2] >= 0.5 else 0

        continuous = np.nan_to_num(continuous, nan=0.0, posinf=1.0, neginf=-1.0)
        continuous = np.clip(continuous, self.cont_low, self.cont_high).astype(np.float32)
        discrete = np.clip(discrete, self.disc_low, self.disc_high).astype(np.int32)

        return {
            "continuous_action": continuous,
            "discrete_action": discrete,
        }
