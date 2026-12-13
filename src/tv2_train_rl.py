#!/usr/bin/env python3
"""Simple Residual PPO v6 trainer over ZonePI_v6 + 2D Safe Supervisory RL.

Upgrades over RL v5:
1. Default base ``zone_pi_v6`` adds smooth Mixed-AHU SAT transition on top of ``zone_pi_v5``
   (cuts shoulder-season atlanta/denver losses further without regressing extreme climates).
2. In supervisory mode (``--res-scale 0.0``), PPO locks brittle damper/reheat/pressure/recirc/water
   channels and learns ONLY 2 safe high-level signals: ``zone_target_delta_K`` (+-0.6 K inside
   deadband) and ``ahu_sat_delta`` (+-0.25 on running AHUs via ``--sat-scale``).

Example usage:
    # Fast smoke test (~30s on Kaggle)
    python src/tv2_train_rl.py --num-envs 2 --episode-steps 40 --eval-steps 40 --rollout-steps 20 --total-steps 80 --eval-every 1 --critic-warmup 1

    # Full RL v6 run (~6.5h CPU)
    python /kaggle/input/datasets/hieudohuy/tv2-smart-buildings-src/tv2_train_rl.py --num-envs 4 --total-steps 550000
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import re
import sys
import tempfile
import time
from collections import deque
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.distributions import Normal

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
STARTER_KIT_ROOT = REPO_ROOT / "starter-kit"
KAGGLE_COMP_ROOT = Path("/kaggle/input/competitions/neurips-2026-smart-buildings")

for _p in (SCRIPT_DIR, REPO_ROOT, STARTER_KIT_ROOT, KAGGLE_COMP_ROOT):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from smart_buildings.evaluate import (  # noqa: E402
    create_building_meta_data,
    load_hybrid_environment,
    resolve_config_dirs,
    validate_action,
)

try:  # noqa: E402
    from src.tv2_learned import (
        AHU_FEATURE_NAMES,
        PLANT_FEATURE_NAMES,
        ZONE_FEATURE_NAMES,
        BuildingFeatureExtractor,
        TV2LearnedPolicy,
        create_base_policy,
    )
    from src.tv2_train import SimpleMLP
except ImportError:  # noqa: E402
    from tv2_learned import (
        AHU_FEATURE_NAMES,
        PLANT_FEATURE_NAMES,
        ZONE_FEATURE_NAMES,
        BuildingFeatureExtractor,
        TV2LearnedPolicy,
        create_base_policy,
    )
    from tv2_train import SimpleMLP


def _ensure_scenario_cwd() -> None:
    if not Path("smart_buildings").exists():
        for root in (STARTER_KIT_ROOT, KAGGLE_COMP_ROOT):
            if (root / "smart_buildings").exists():
                os.chdir(root)
                return


def _default_scenarios_dir() -> Path:
    local = STARTER_KIT_ROOT / "smart_buildings" / "training_scenarios"
    kaggle = KAGGLE_COMP_ROOT / "smart_buildings" / "training_scenarios"
    return local if local.exists() or not kaggle.exists() else kaggle


def _default_weather_dir() -> Path:
    local = STARTER_KIT_ROOT / "smart_buildings" / "weather"
    kaggle = KAGGLE_COMP_ROOT / "smart_buildings" / "weather"
    return local if local.exists() or not kaggle.exists() else kaggle


def _expand_weather_scenarios(
    train_dirs: list[Path], weather_dir: Path, out_root: Path
) -> list[tuple[Path, Path]]:
    """Create (config.gin, template_meta_dir) pairs across all weather YAMLs per train building."""
    weather_files = sorted(weather_dir.glob("*.yaml")) if weather_dir.exists() else []
    if not weather_files:
        return [(d / "config.gin", d) for d in train_dirs]

    tmpl_by_bldg: dict[str, Path] = {}
    for d in train_dirs:
        tmpl_by_bldg.setdefault(d.parent.name, d)

    weather_specs = [yaml.safe_load(wf.read_text(encoding="utf-8")) for wf in weather_files]
    specs: list[tuple[Path, Path]] = []
    for bldg, tmpl_dir in tmpl_by_bldg.items():
        base_gin = (tmpl_dir / "config.gin").read_text(encoding="utf-8")
        for w in weather_specs:
            w_name = w["name"]
            text = re.sub(r"^convection_coefficient\s*=.*$", f"convection_coefficient = {w['convection_coefficient']}", base_gin, flags=re.M)
            text = re.sub(r"^weather_csv_path\s*=.*$", f"weather_csv_path = 'smart_buildings/weather/{w['weather_csv']}'", text, flags=re.M)
            text = re.sub(r"^start_timestamp\s*=.*$", f"start_timestamp = '{w['start_timestamp']}'", text, flags=re.M)
            text = re.sub(r"^label\s*=.*$", f"label = '{bldg}/{w_name}'", text, flags=re.M)
            gin_path = out_root / bldg / w_name / "config.gin"
            gin_path.parent.mkdir(parents=True, exist_ok=True)
            gin_path.write_text(text, encoding="utf-8")
            specs.append((gin_path, tmpl_dir))
    return specs


def _is_kaggle() -> bool:
    return Path("/kaggle/working").exists() and not STARTER_KIT_ROOT.exists()


class ResidualActorCritic(nn.Module):
    """3-level continuous Residual Actor (Zone+target, AHU, Plant) + Critic."""

    def __init__(
        self,
        hidden_dim: int = 64,
        res_scale: float = 0.0,
        target_scale_k: float = 0.6,
        sat_scale: float = 0.25,
    ) -> None:
        super().__init__()
        self.res_scale = float(res_scale)
        self.target_scale_k = float(target_scale_k)
        self.sat_scale = float(sat_scale)
        self.supervisory_mode = self.res_scale <= 0.0
        z_dim = len(ZONE_FEATURE_NAMES) + 2
        a_dim = len(AHU_FEATURE_NAMES) + 3
        p_dim = len(PLANT_FEATURE_NAMES) + 2
        self.zone_actor = SimpleMLP(z_dim, 3, hidden_dim=hidden_dim)
        self.ahu_actor = SimpleMLP(a_dim, 3, hidden_dim=hidden_dim)
        self.plant_actor = SimpleMLP(p_dim, 2, hidden_dim=hidden_dim)
        for mlp in (self.zone_actor, self.ahu_actor, self.plant_actor):
            nn.init.orthogonal_(mlp.fc2.weight, gain=1e-3)
            nn.init.zeros_(mlp.fc2.bias)

        self.register_buffer(
            "zone_scale",
            torch.tensor([self.res_scale, self.res_scale, self.target_scale_k], dtype=torch.float32),
        )
        self.zone_log_std = nn.Parameter(torch.tensor([-2.5, -2.5, -2.3], dtype=torch.float32))
        self.ahu_log_std = nn.Parameter(torch.full((3,), -2.5))
        self.plant_log_std = nn.Parameter(torch.full((2,), -2.5))
        self.critic = SimpleMLP(p_dim + a_dim, 1, hidden_dim=hidden_dim)

    def dist(
        self,
        mlp: SimpleMLP,
        log_std: torch.Tensor,
        x: torch.Tensor,
        scale: torch.Tensor | float | None = None,
    ) -> Normal:
        sc = self.res_scale if scale is None else scale
        return Normal(torch.tanh(mlp(x)) * sc, torch.exp(log_std.clamp(-3.5, -1.0)))

    def value(self, pf: torch.Tensor, am: torch.Tensor) -> torch.Tensor:
        return self.critic(torch.cat([pf, am], dim=-1)).squeeze(-1)

    @torch.no_grad()
    def act(self, s: dict[str, np.ndarray], device: torch.device) -> dict[str, Any]:
        zf = torch.from_numpy(s["zone_f"]).to(device)
        af = torch.from_numpy(s["ahu_f"]).to(device)
        pf = torch.from_numpy(s["plant_f"]).to(device).unsqueeze(0)
        am = af.mean(dim=0, keepdim=True) if len(af) > 0 else torch.zeros((1, len(AHU_FEATURE_NAMES) + 3), device=device)
        val = float(self.value(pf, am).item())

        def sample_level(mlp, log_std, x, mask_np, scale):
            if len(x) == 0:
                return np.zeros((0, log_std.numel()), np.float32), 0.0
            d = self.dist(mlp, log_std, x, scale=scale)
            a = d.sample()
            m = torch.from_numpy(mask_np).to(device)
            lp = float((d.log_prob(a).mean(-1) * m).sum() / m.sum().clamp(min=1.0))
            return a.cpu().numpy().astype(np.float32), lp

        if self.supervisory_mode:
            def sample_col(mlp, log_std, col, x, mask_np, scale):
                if len(x) == 0:
                    return np.zeros((0, 3), np.float32), 0.0
                mean = torch.tanh(mlp(x)[:, col : col + 1]) * scale
                d = Normal(mean, torch.exp(log_std[col : col + 1].clamp(-3.5, -1.0)))
                a = d.sample()
                m = torch.from_numpy(mask_np).to(device)
                lp = float((d.log_prob(a).mean(-1) * m).sum() / m.sum().clamp(min=1.0))
                out = np.zeros((len(x), 3), np.float32)
                out[:, col] = a[:, 0].cpu().numpy().astype(np.float32)
                return out, lp

            za, z_lp = sample_col(self.zone_actor, self.zone_log_std, 2, zf, s["z_mask"], self.target_scale_k)
            if self.sat_scale > 0.0:
                aa, a_lp = sample_col(self.ahu_actor, self.ahu_log_std, 0, af, s["a_mask"], self.sat_scale)
            else:
                aa, a_lp = np.zeros((len(af), 3), np.float32), 0.0
            pa = np.zeros(2, np.float32)
            p_lp = 0.0
        else:
            za, z_lp = sample_level(self.zone_actor, self.zone_log_std, zf, s["z_mask"], self.zone_scale)
            aa, a_lp = sample_level(self.ahu_actor, self.ahu_log_std, af, s["a_mask"], self.res_scale)
            pd = self.dist(self.plant_actor, self.plant_log_std, pf)
            pa = pd.sample().squeeze(0).cpu().numpy().astype(np.float32)
            p_lp = float(pd.log_prob(torch.from_numpy(pa).to(device).unsqueeze(0)).mean().item()) if s["p_mask"] > 0.5 else 0.0
        return {"z_act": za, "a_act": aa, "p_act": pa, "z_logp": z_lp, "a_logp": a_lp, "p_logp": p_lp, "value": val}


class _Runner:
    """Single-worker building simulator wrapper cycling across scenarios."""

    def __init__(
        self,
        scenario_specs: list[tuple[Path, Path]],
        ep_steps: int,
        base_mode: str,
        target_scale_k: float,
        seed: int,
    ) -> None:
        self.scenario_specs = scenario_specs
        self.ep_steps = ep_steps
        self.base_mode = base_mode
        self.target_scale_k = float(target_scale_k)
        self.rng = np.random.default_rng(seed)
        self.env = self.spec = self.base = self.ext = self.obs = self.base_act = None
        self.zone_vav_ids: list[str] = []
        self.last_pi_active = True
        self.steps = 0
        self.ep_ret = 0.0

    def _pack(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        self.base_act = self.base.get_action(obs)
        self.last_pi_active = bool(getattr(self.base, "_pi_active", True))
        f = self.ext.append_base_action_features(self.ext.extract(obs), self.base_act)
        af, disc = f["ahu_features"], self.base_act["discrete_action"]
        am = af.mean(axis=0) if len(af) > 0 else np.zeros(len(AHU_FEATURE_NAMES) + 3, np.float32)
        if self.last_pi_active:
            a_on = np.array(
                [1.0 if (a["run_discrete_idx"] is not None and disc[a["run_discrete_idx"]] == 1) else 0.0 for a in self.ext.ahu_entries],
                np.float32,
            )
            z_on = np.array([a_on[z["ahu_pos"]] for z in self.ext.zone_entries], np.float32)
            p_on = np.float32(1.0 if (self.ext.water_discrete_idx is not None and disc[self.ext.water_discrete_idx] == 1) else 0.0)
        else:
            a_on = np.zeros(len(self.ext.ahu_entries), np.float32)
            z_on = np.zeros(len(self.ext.zone_entries), np.float32)
            p_on = np.float32(0.0)
        return {
            "zone_f": f["zone_features"], "ahu_f": af, "plant_f": f["plant_features"],
            "ahu_mean_f": am.astype(np.float32), "z_mask": z_on, "a_mask": a_on, "p_mask": p_on,
        }

    def reset(self) -> dict[str, np.ndarray]:
        _ensure_scenario_cwd()
        gin_path, meta_dir = self.scenario_specs[int(self.rng.integers(0, len(self.scenario_specs)))]
        self.env = load_hybrid_environment(gin_path)
        self.env.metrics_path = None
        self.env._occupancy_normalization_constant = 125.0
        meta = create_building_meta_data(self.env, meta_dir)
        self.spec = self.env.action_spec()
        self.base = create_base_policy(self.base_mode, meta, self.spec)
        self.ext = BuildingFeatureExtractor(meta)
        self.zone_vav_ids = [z["vav_id"] for z in self.ext.zone_entries]
        self.obs, _ = self.env.reset()
        self.steps, self.ep_ret = 0, 0.0
        return self._pack(self.obs)

    def step(self, act: dict[str, Any]) -> tuple[dict[str, np.ndarray], float, bool, float | None]:
        if self.last_pi_active:
            za = act["z_act"]
            cont, disc = self.ext.apply_residual_to_base(self.base_act, za[:, :2], act["a_act"], act["p_act"], res_scale_cont=1.0)
            if self.target_scale_k > 0.0 and len(za) > 0 and za.shape[1] >= 3 and hasattr(self.base, "set_zone_target_offsets"):
                self.base.set_zone_target_offsets(self.zone_vav_ids, np.clip(za[:, 2], -self.target_scale_k, self.target_scale_k))
        else:
            cont = np.asarray(self.base_act["continuous_action"], np.float32)
            disc = np.asarray(self.base_act["discrete_action"], np.int32)
            if hasattr(self.base, "clear_zone_target_offsets"):
                self.base.clear_zone_target_offsets()
        obs, r, term, trunc, _ = self.env.step(validate_action({"continuous_action": cont, "discrete_action": disc}, self.spec))
        self.obs = obs
        self.steps += 1
        self.ep_ret += float(r)
        done = bool(term or trunc or self.steps >= self.ep_steps)
        score = abs(self.ep_ret / max(self.steps, 1)) if done else None
        return (self.reset() if done else self._pack(obs)), float(r), done, score


def _worker(
    conn: Any, scenario_specs: list[tuple[Path, Path]], ep_steps: int, mode: str, target_scale_k: float, seed: int
) -> None:
    r = _Runner(scenario_specs, ep_steps, mode, target_scale_k, seed)
    while (msg := conn.recv())[0] != "close":
        conn.send(r.reset() if msg[0] == "reset" else r.step(msg[1]))
    conn.close()


class _VecEnv:
    """Runs 1 local env or N forked/spawned worker processes."""

    def __init__(
        self, scenario_specs: list[tuple[Path, Path]], n: int, ep_steps: int, mode: str, target_scale_k: float, seed: int
    ) -> None:
        self.local = _Runner(scenario_specs, ep_steps, mode, target_scale_k, seed) if n == 1 else None
        self.conns, self.procs = [], []
        if n > 1:
            ctx = mp.get_context("spawn" if os.name == "nt" else "fork")
            for i in range(n):
                p_c, c_c = ctx.Pipe()
                p = ctx.Process(
                    target=_worker, args=(c_c, scenario_specs, ep_steps, mode, target_scale_k, seed + i * 101), daemon=True
                )
                p.start()
                c_c.close()
                self.conns.append(p_c)
                self.procs.append(p)

    def reset(self) -> list[dict[str, np.ndarray]]:
        if self.local:
            return [self.local.reset()]
        for c in self.conns:
            c.send(("reset", None))
        return [c.recv() for c in self.conns]

    def step(self, acts: list[dict[str, Any]]) -> list[tuple[dict[str, np.ndarray], float, bool, float | None]]:
        if self.local:
            return [self.local.step(acts[0])]
        for c, a in zip(self.conns, acts):
            c.send(("step", a))
        return [c.recv() for c in self.conns]

    def close(self) -> None:
        for c in self.conns:
            try:
                c.send(("close", None))
            except OSError:
                pass
        for p in self.procs:
            p.join(timeout=2.0)


def _ppo_loss(new_lp: torch.Tensor, old_lp: torch.Tensor, adv: torch.Tensor, clip_eps: float) -> tuple[torch.Tensor, float]:
    log_ratio = (new_lp - old_lp).clamp(-10.0, 10.0)
    ratio = torch.exp(log_ratio)
    loss = -torch.min(ratio * adv, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv).mean()
    with torch.no_grad():
        approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
    return loss, approx_kl


def _var_level_loss(agent, actor, log_std, scale, buf, mb_idx, f_key, a_key, m_key, lp_key, mb_adv, clip_eps, dev):
    xs, acts, ms, sidx, cnts = [], [], [], [], []
    for li, bi in enumerate(mb_idx):
        x = buf[bi][f_key]
        cnts.append(len(x))
        if len(x) > 0:
            xs.append(x)
            acts.append(buf[bi][a_key])
            ms.append(buf[bi][m_key])
            sidx.append(np.full(len(x), li, np.int64))
    if not xs:
        z = torch.tensor(0.0, device=dev)
        return z, z, 0.0
    xt, at = torch.from_numpy(np.concatenate(xs)).to(dev), torch.from_numpy(np.concatenate(acts)).to(dev)
    mt, st = torch.from_numpy(np.concatenate(ms)).to(dev), torch.from_numpy(np.concatenate(sidx)).to(dev)
    dist = agent.dist(actor, log_std, xt, scale=scale)
    per_row = dist.log_prob(at).mean(-1) * mt
    sum_lp = torch.zeros(len(mb_idx), device=dev).scatter_add_(0, st, per_row)
    sum_m = torch.zeros(len(mb_idx), device=dev).scatter_add_(0, st, mt)
    old_lp = torch.tensor([buf[i][lp_key] for i in mb_idx], dtype=torch.float32, device=dev)
    loss, approx_kl = _ppo_loss(sum_lp / sum_m.clamp(min=1.0), old_lp, mb_adv, clip_eps)
    active = mt > 0.5
    ent = dist.entropy()[active].mean() if active.any() else torch.tensor(0.0, device=dev)
    return loss, ent, approx_kl


def _col_level_loss(actor, log_std, col: int, scale: float, buf: list[dict], mb_idx, f_key: str, a_key: str, m_key: str, lp_key: str, mb_adv, clip_eps: float, dev):
    xs, acts, ms, sidx = [], [], [], []
    for li, bi in enumerate(mb_idx):
        x = buf[bi][f_key]
        if len(x) > 0:
            xs.append(x)
            acts.append(buf[bi][a_key][:, col : col + 1])
            ms.append(buf[bi][m_key])
            sidx.append(np.full(len(x), li, np.int64))
    if not xs:
        z = torch.tensor(0.0, device=dev)
        return z, z, 0.0
    xt = torch.from_numpy(np.concatenate(xs)).to(dev)
    at = torch.from_numpy(np.concatenate(acts)).to(dev)
    mt = torch.from_numpy(np.concatenate(ms)).to(dev)
    st = torch.from_numpy(np.concatenate(sidx)).to(dev)
    mean = torch.tanh(actor(xt)[:, col : col + 1]) * scale
    dist = Normal(mean, torch.exp(log_std[col : col + 1].clamp(-3.5, -1.0)))
    per_row = dist.log_prob(at).mean(-1) * mt
    sum_lp = torch.zeros(len(mb_idx), device=dev).scatter_add_(0, st, per_row)
    sum_m = torch.zeros(len(mb_idx), device=dev).scatter_add_(0, st, mt)
    old_lp = torch.tensor([buf[i][lp_key] for i in mb_idx], dtype=torch.float32, device=dev)
    loss, approx_kl = _ppo_loss(sum_lp / sum_m.clamp(min=1.0), old_lp, mb_adv, clip_eps)
    active = mt > 0.5
    ent = dist.entropy()[active].mean() if active.any() else torch.tensor(0.0, device=dev)
    return loss, ent, approx_kl


def ppo_update(
    agent: ResidualActorCritic,
    opt: torch.optim.Optimizer,
    buf: list[dict],
    next_v: list[float],
    args,
    dev,
    warmup_critic: bool = False,
) -> tuple[float, float]:
    n_envs, t_steps = len(next_v), len(buf) // len(next_v)
    rews = np.array([b["reward"] * args.reward_scale for b in buf], np.float32).reshape(t_steps, n_envs)
    dones = np.array([b["done"] for b in buf], np.float32).reshape(t_steps, n_envs)
    vals = np.array([b["value"] for b in buf], np.float32).reshape(t_steps, n_envs)

    advs, gae, nv = np.zeros_like(rews), np.zeros(n_envs, np.float32), np.array(next_v, np.float32)
    for t in reversed(range(t_steps)):
        nt = 1.0 - dones[t]
        delta = rews[t] + args.gamma * (nv if t == t_steps - 1 else vals[t + 1]) * nt - vals[t]
        gae = delta + args.gamma * args.gae_lambda * nt * gae
        advs[t] = gae
    rets, adv_f = (advs + vals).reshape(-1), advs.reshape(-1)
    adv_f = (adv_f - adv_f.mean()) / (adv_f.std() + 1e-8)

    ploss_h, vloss_h = [], []
    for _ in range(args.ppo_epochs):
        epoch_kls: list[float] = []
        perm = np.random.permutation(len(buf))
        for s in range(0, len(buf), args.minibatch_size):
            mb = perm[s : s + args.minibatch_size]
            mb_ret = torch.tensor(rets[mb], dtype=torch.float32, device=dev)
            mb_pf = torch.from_numpy(np.stack([buf[i]["plant_f"] for i in mb])).to(dev)
            mb_am = torch.from_numpy(np.stack([buf[i]["ahu_mean_f"] for i in mb])).to(dev)
            v_loss = F.smooth_l1_loss(agent.value(mb_pf, mb_am), mb_ret, beta=1.0)
            if warmup_critic:
                opt.zero_grad()
                (args.vf_coef * v_loss).backward()
                nn.utils.clip_grad_norm_(agent.critic.parameters(), 0.5)
                opt.step()
                ploss_h.append(0.0)
                vloss_h.append(float(v_loss.item()))
                continue

            mb_adv = torch.tensor(adv_f[mb], dtype=torch.float32, device=dev)
            if agent.supervisory_mode:
                loss_z, ent_z, kl_z = _col_level_loss(
                    agent.zone_actor, agent.zone_log_std, 2, agent.target_scale_k,
                    buf, mb, "zone_f", "z_act", "z_mask", "z_logp", mb_adv, args.clip_eps, dev,
                )
                if agent.sat_scale > 0.0:
                    loss_a, ent_a, kl_a = _col_level_loss(
                        agent.ahu_actor, agent.ahu_log_std, 0, agent.sat_scale,
                        buf, mb, "ahu_f", "a_act", "a_mask", "a_logp", mb_adv, args.clip_eps, dev,
                    )
                    pol_loss, ent_sum, kl_max = loss_z + loss_a, ent_z + ent_a, max(kl_z, kl_a)
                else:
                    pol_loss, ent_sum, kl_max = loss_z, ent_z, kl_z
                loss = pol_loss + args.vf_coef * v_loss - args.ent_coef * ent_sum
            else:
                mb_pa = torch.from_numpy(np.stack([buf[i]["p_act"] for i in mb])).to(dev)
                mb_pm = torch.tensor([buf[i]["p_mask"] for i in mb], dtype=torch.float32, device=dev)
                mb_old_plp = torch.tensor([buf[i]["p_logp"] for i in mb], dtype=torch.float32, device=dev)

                pd = agent.dist(agent.plant_actor, agent.plant_log_std, mb_pf)
                loss_p, kl_p = _ppo_loss(pd.log_prob(mb_pa).mean(-1) * mb_pm, mb_old_plp, mb_adv, args.clip_eps)
                p_act = mb_pm > 0.5
                ent_p = pd.entropy()[p_act].mean() if p_act.any() else torch.tensor(0.0, device=dev)
                loss_z, ent_z, kl_z = _var_level_loss(agent, agent.zone_actor, agent.zone_log_std, agent.zone_scale, buf, mb, "zone_f", "z_act", "z_mask", "z_logp", mb_adv, args.clip_eps, dev)
                loss_a, ent_a, kl_a = _var_level_loss(agent, agent.ahu_actor, agent.ahu_log_std, agent.res_scale, buf, mb, "ahu_f", "a_act", "a_mask", "a_logp", mb_adv, args.clip_eps, dev)

                pol_loss = loss_z + loss_a + loss_p
                loss = pol_loss + args.vf_coef * v_loss - args.ent_coef * (ent_z + ent_a + ent_p)
                kl_max = max(kl_z, kl_a, kl_p)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
            opt.step()
            ploss_h.append(float(pol_loss.item()))
            vloss_h.append(float(v_loss.item()))
            epoch_kls.append(kl_max)
        if not warmup_critic and args.target_kl > 0.0 and epoch_kls and float(np.mean(epoch_kls)) > args.target_kl:
            break
    return float(np.mean(ploss_h)), float(np.mean(vloss_h))


def _eval_one_scenario(task: tuple[Path, str, Path | None, int]) -> tuple[str, float]:
    """Deterministically evaluate either base controller or exported RL weights on 1 scenario."""
    cfg, base_mode, weights_path, eval_steps = task
    _ensure_scenario_cwd()
    env = load_hybrid_environment(cfg / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = create_building_meta_data(env, cfg)
    spec = env.action_spec()
    pol = (
        create_base_policy(base_mode, meta, spec)
        if weights_path is None
        else TV2LearnedPolicy(meta, spec, weights_path=weights_path)
    )
    obs, _ = env.reset()
    ep_ret, steps = 0.0, 0
    for _ in range(eval_steps):
        act = validate_action(pol.get_action(obs), spec)
        obs, r, term, trunc, _ = env.step(act)
        ep_ret += float(r)
        steps += 1
        if term or trunc:
            break
    return f"{cfg.parent.name}/{cfg.name}", abs(ep_ret / max(steps, 1))


def evaluate_scenarios(
    val_dirs: list[Path],
    base_mode: str,
    weights_path: Path | None,
    eval_steps: int,
    num_workers: int,
) -> tuple[float, float, dict[str, float]]:
    """Score deterministic rollouts across held-out scenarios."""
    tasks = [(cfg, base_mode, weights_path, eval_steps) for cfg in val_dirs]
    if num_workers > 1 and len(tasks) > 1:
        ctx = mp.get_context("spawn" if os.name == "nt" else "fork")
        with ctx.Pool(min(num_workers, len(tasks))) as eval_pool:
            results = eval_pool.map(_eval_one_scenario, tasks)
    else:
        results = [_eval_one_scenario(t) for t in tasks]
    scores = dict(results)
    vals = list(scores.values())
    return float(np.mean(vals)), float(np.max(vals)), scores


def save_rl_weights(agent: ResidualActorCritic, base_mode: str, path: Path) -> None:
    payload: dict[str, Any] = {
        "base_mode": np.array(base_mode),
        "res_scale_cont": np.array(agent.res_scale, np.float32),
        "sat_scale": np.array(agent.sat_scale if agent.supervisory_mode else 0.0, np.float32),
        "target_scale_k": np.array(agent.target_scale_k, np.float32),
        "use_base_action_feats": np.array(1, np.int32),
    }
    specs = (
        ("zone", agent.zone_actor, len(ZONE_FEATURE_NAMES) + 2),
        ("ahu", agent.ahu_actor, len(AHU_FEATURE_NAMES) + 3),
        ("plant", agent.plant_actor, len(PLANT_FEATURE_NAMES) + 2),
    )
    for prefix, mlp, dim in specs:
        st = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in mlp.state_dict().items()}
        payload.update({
            f"{prefix}_x_mean": np.zeros(dim, np.float32),
            f"{prefix}_x_std": np.ones(dim, np.float32),
            f"{prefix}_W0": st["fc0.weight"].T,
            f"{prefix}_b0": st["fc0.bias"],
            f"{prefix}_W1": st["fc1.weight"].T,
            f"{prefix}_b1": st["fc1.bias"],
            f"{prefix}_W2": st["fc2.weight"].T,
            f"{prefix}_b2": st["fc2.bias"],
        })
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)


def load_actor_weights(agent: ResidualActorCritic, weights_path: Path) -> None:
    """Warm-start RL actors from an existing .npz checkpoint (supports 2->3 zone out)."""
    data = np.load(weights_path)
    dev = next(agent.parameters()).device
    for prefix, mlp in (("zone", agent.zone_actor), ("ahu", agent.ahu_actor), ("plant", agent.plant_actor)):
        w0 = torch.from_numpy(data[f"{prefix}_W0"].T.astype(np.float32)).to(dev)
        if w0.shape != mlp.fc0.weight.shape:
            raise ValueError(f"Checkpoint {prefix}_W0 shape {tuple(w0.shape)} != {tuple(mlp.fc0.weight.shape)}")
        with torch.no_grad():
            mlp.fc0.weight.copy_(w0)
            mlp.fc0.bias.copy_(torch.from_numpy(data[f"{prefix}_b0"].astype(np.float32)).to(dev))
            mlp.fc1.weight.copy_(torch.from_numpy(data[f"{prefix}_W1"].T.astype(np.float32)).to(dev))
            mlp.fc1.bias.copy_(torch.from_numpy(data[f"{prefix}_b1"].astype(np.float32)).to(dev))
            w2 = torch.from_numpy(data[f"{prefix}_W2"].T.astype(np.float32)).to(dev)
            b2 = torch.from_numpy(data[f"{prefix}_b2"].astype(np.float32)).to(dev)
            n_copy = min(w2.shape[0], mlp.fc2.weight.shape[0])
            mlp.fc2.weight[:n_copy].copy_(w2[:n_copy])
            mlp.fc2.bias[:n_copy].copy_(b2[:n_copy])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Train compact TV2 Residual PPO v6.")
    p.add_argument("--scenarios-dir", type=Path, default=_default_scenarios_dir())
    p.add_argument("--buildings", nargs="+", default=None)
    p.add_argument("--weathers", nargs="+", default=None)
    p.add_argument("--no-expand-weather", action="store_true")
    p.add_argument("--val-building", type=str, default="building_train_8")
    p.add_argument("--eval-every", type=int, default=15)
    p.add_argument("--eval-steps", type=int, default=2016)
    p.add_argument("--base-mode", choices=["zone_pi_v6", "zone_pi_v5", "zone_pi_v4", "zone_pi_off", "zone_pi", "pid_water"], default="zone_pi_v6")
    p.add_argument("--init-weights", type=Path, default=None)
    p.add_argument("--output", type=Path, default=Path("/kaggle/working/tv2_weights_rl.npz") if _is_kaggle() else SCRIPT_DIR / "tv2_weights_rl.npz")
    p.add_argument("--plot-out", type=Path, default=Path("/kaggle/working/tv2_rl_curves.png") if _is_kaggle() else REPO_ROOT / "docs" / "tv2_rl_curves.png")
    p.add_argument("--num-envs", type=int, default=1)
    p.add_argument("--episode-steps", type=int, default=2016)
    p.add_argument("--rollout-steps", type=int, default=512)
    p.add_argument("--total-steps", type=int, default=550000)
    p.add_argument("--critic-warmup", type=int, default=10)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--minibatch-size", type=int, default=128)
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-eps", type=float, default=0.15)
    p.add_argument("--target-kl", type=float, default=0.02)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-coef", type=float, default=0.001)
    p.add_argument("--reward-scale", type=float, default=10.0)
    p.add_argument("--res-scale", type=float, default=0.0)
    p.add_argument("--sat-scale", type=float, default=0.25)
    p.add_argument("--target-scale-k", type=float, default=0.6)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    _ensure_scenario_cwd()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg_dirs = resolve_config_dirs(args.scenarios_dir, args.buildings, args.weathers, generate_scenarios=False)
    if not cfg_dirs:
        raise FileNotFoundError(f"No scenarios found under {args.scenarios_dir}")

    val_name = "" if args.val_building.lower() == "none" else args.val_building
    val_dirs = [d for d in cfg_dirs if val_name and d.parent.name == val_name]
    train_dirs = [d for d in cfg_dirs if d not in val_dirs]
    if not val_dirs or not train_dirs:
        train_dirs, val_dirs = cfg_dirs, []
    if args.no_expand_weather or args.weathers:
        train_specs = [(d / "config.gin", d) for d in train_dirs]
    else:
        train_specs = _expand_weather_scenarios(
            train_dirs, _default_weather_dir(), Path(tempfile.gettempdir()) / "tv2_scenarios"
        )
    eval_steps = args.eval_steps
    num_updates = max(1, args.total_steps // (args.rollout_steps * args.num_envs))
    warmup = min(max(0, args.critic_warmup), max(0, num_updates - 1))
    mode_tag = "supervisory_2d" if (args.res_scale <= 0.0 and args.sat_scale > 0.0) else ("target_only" if args.res_scale <= 0.0 else "full")

    print(
        f"TV2 Residual PPO v6 ({mode_tag}) | base={args.base_mode} | device={dev} | "
        f"train={len(train_specs)} val={len(val_dirs)} ({val_name or 'off'}) | "
        f"envs={args.num_envs} ep={args.episode_steps} warmup={warmup} kl={args.target_kl} | res={args.res_scale} sat={args.sat_scale} target_k={args.target_scale_k} | steps={args.total_steps:,}",
        flush=True,
    )

    agent = ResidualActorCritic(
        hidden_dim=args.hidden_dim, res_scale=args.res_scale, target_scale_k=args.target_scale_k, sat_scale=args.sat_scale
    ).to(dev)
    if args.init_weights is not None:
        load_actor_weights(agent, args.init_weights)
        print(f"Warm-started actor weights from {args.init_weights}", flush=True)
    opt = torch.optim.Adam(agent.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.LinearLR(
        opt, start_factor=1.0, end_factor=0.2, total_iters=max(1, num_updates - warmup)
    )

    best_path = args.output.with_name(f"{args.output.stem}_best{args.output.suffix}")
    base_val_mean = base_val_max = None
    best_score = float("inf")
    if val_dirs:
        base_val_mean, base_val_max, base_per_sc = evaluate_scenarios(val_dirs, args.base_mode, None, eval_steps, args.num_envs)
        best_score = base_val_mean
        save_rl_weights(agent, args.base_mode, best_path)
        detail = " ".join(f"{k.split('/')[-1]}={v:.4f}" for k, v in base_per_sc.items())
        print(f"[Base Held-out] mean={base_val_mean:.5f} max={base_val_max:.5f} | {detail}", flush=True)

    pool = _VecEnv(train_specs, args.num_envs, args.episode_steps, args.base_mode, args.target_scale_k, args.seed)
    states = pool.reset()
    min_eps, scores = min(10, len(train_specs)), deque(maxlen=max(10, len(train_specs)))
    logs: dict[str, list[float]] = {"upd": [], "score": [], "val_upd": [], "val_score": [], "ploss": [], "vloss": []}
    t0 = time.time()

    try:
        for upd in range(1, num_updates + 1):
            buf = []
            for _ in range(args.rollout_steps):
                acts = [agent.act(s, dev) for s in states]
                nxt = []
                for s, a, (ns, r, done, fin_sc) in zip(states, acts, pool.step(acts)):
                    buf.append({**s, **a, "reward": r, "done": done})
                    if fin_sc is not None:
                        scores.append(fin_sc)
                    nxt.append(ns)
                states = nxt

            with torch.no_grad():
                nv = [
                    float(agent.value(torch.from_numpy(s["plant_f"]).to(dev).unsqueeze(0), torch.from_numpy(s["ahu_mean_f"]).to(dev).unsqueeze(0)).item())
                    for s in states
                ]
            is_warmup = upd <= warmup
            pl, vl = ppo_update(agent, opt, buf, nv, args, dev, warmup_critic=is_warmup)
            if not is_warmup:
                sched.step()

            mean_sc = float(np.mean(scores)) if scores else float("nan")
            max_sc = float(np.max(scores)) if scores else float("nan")
            if upd % 5 == 0 or upd == num_updates:
                save_rl_weights(agent, args.base_mode, args.output)

            val_str = ""
            if val_dirs and (upd % max(1, args.eval_every) == 0 or upd == num_updates):
                save_rl_weights(agent, args.base_mode, args.output)
                v_mean, v_max, _ = evaluate_scenarios(val_dirs, args.base_mode, args.output, eval_steps, args.num_envs)
                logs["val_upd"].append(upd)
                logs["val_score"].append(v_mean)
                delta = v_mean - base_val_mean
                improved = ""
                if v_mean < best_score and v_max <= base_val_max * 1.15:
                    best_score = v_mean
                    save_rl_weights(agent, args.base_mode, best_path)
                    improved = " *BEST*"
                val_str = f" | val={v_mean:.5f}({delta:+.5f}) vmax={v_max:.5f}{improved}"
            elif not val_dirs and len(scores) >= min_eps and mean_sc < best_score:
                best_score = mean_sc
                save_rl_weights(agent, args.base_mode, best_path)

            logs["upd"].append(upd)
            logs["score"].append(mean_sc)
            logs["ploss"].append(pl)
            logs["vloss"].append(vl)
            tag = " [WARMUP]" if is_warmup else ""
            print(
                f"[Upd {upd:03d}/{num_updates}] steps={upd * args.rollout_steps * args.num_envs:,} | "
                f"tr_mean={mean_sc:.5f} tr_max={max_sc:.5f} best={best_score:.5f}{val_str} | "
                f"pl={pl:.4f} vl={vl:.4f}{tag} ({(time.time() - t0) / 60:.1f}m)",
                flush=True,
            )

        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
        if val_dirs and logs["val_upd"]:
            axes[0].plot(logs["val_upd"], logs["val_score"], "o-", lw=2, label="RL v6 (Held-out)")
            axes[0].axhline(base_val_mean, color="tab:orange", ls="--", lw=1.5, label=f"Base ({base_val_mean:.5f})")
            axes[0].set_title("Held-out Building Score")
            axes[0].legend()
        else:
            axes[0].plot(logs["upd"], logs["score"], lw=2)
            axes[0].set_title("Episode |Mean Reward|")
        axes[1].plot(logs["upd"], logs["ploss"], lw=2, color="tab:orange")
        axes[1].set_title("Policy Loss")
        axes[2].plot(logs["upd"], logs["vloss"], lw=2, color="tab:green")
        axes[2].set_title("Value Loss")
        for ax in axes:
            ax.set_xlabel("Update")
            ax.grid(alpha=0.3)
        plt.tight_layout()
        args.plot_out.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(args.plot_out, dpi=150)
        plt.close(fig)
    finally:
        pool.close()

    print(f"Done! Weights: {args.output} ({args.output.stat().st_size / 1024:.1f} KB) | Best: {best_path} ({best_score:.5f}) | Plot: {args.plot_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
