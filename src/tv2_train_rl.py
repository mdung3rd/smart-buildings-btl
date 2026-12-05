#!/usr/bin/env python3
"""Simple Residual PPO trainer built on TV2 features and ZonePIBasePolicy.

Trains 3 tiny continuous residual MLPs (Zone, AHU, Plant) directly from building
reward using PPO, starting from ``zone_pi`` (or ``pid_water``) and keeping the
base controller's safe on/off equipment switches untouched.

Example usage:
    # Fast smoke test (~20s on Kaggle)
    python src/tv2_train_rl.py --num-envs 2 --episode-steps 40 --rollout-steps 20 --total-steps 80

    # Real training run on Kaggle
    python /kaggle/input/datasets/hieudohuy/tv2-smart-buildings-src/tv2_train_rl.py \
        --num-envs 4 --episode-steps 2016 --rollout-steps 512 --total-steps 200000
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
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
        create_base_policy,
    )
    from src.tv2_train import SimpleMLP
except ImportError:  # noqa: E402
    from tv2_learned import (
        AHU_FEATURE_NAMES,
        PLANT_FEATURE_NAMES,
        ZONE_FEATURE_NAMES,
        BuildingFeatureExtractor,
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


def _is_kaggle() -> bool:
    return Path("/kaggle/working").exists() and not STARTER_KIT_ROOT.exists()


class ResidualActorCritic(nn.Module):
    """3-level continuous Residual Actor (Zone, AHU, Plant) + Critic."""

    def __init__(self, hidden_dim: int = 64, res_scale: float = 0.4) -> None:
        super().__init__()
        self.res_scale = float(res_scale)
        z_dim, a_dim, p_dim = len(ZONE_FEATURE_NAMES), len(AHU_FEATURE_NAMES), len(PLANT_FEATURE_NAMES)
        self.zone_actor = SimpleMLP(z_dim, 2, hidden_dim=hidden_dim)
        self.ahu_actor = SimpleMLP(a_dim, 3, hidden_dim=hidden_dim)
        self.plant_actor = SimpleMLP(p_dim, 2, hidden_dim=hidden_dim)
        for mlp in (self.zone_actor, self.ahu_actor, self.plant_actor):
            nn.init.orthogonal_(mlp.fc2.weight, gain=0.01)
            nn.init.zeros_(mlp.fc2.bias)

        self.zone_log_std = nn.Parameter(torch.full((2,), -1.5))
        self.ahu_log_std = nn.Parameter(torch.full((3,), -1.5))
        self.plant_log_std = nn.Parameter(torch.full((2,), -1.5))
        self.critic = SimpleMLP(p_dim + a_dim, 1, hidden_dim=hidden_dim)

    def dist(self, mlp: SimpleMLP, log_std: torch.Tensor, x: torch.Tensor) -> Normal:
        return Normal(torch.tanh(mlp(x)) * self.res_scale, torch.exp(log_std.clamp(-3.0, 0.3)))

    def value(self, pf: torch.Tensor, am: torch.Tensor) -> torch.Tensor:
        return self.critic(torch.cat([pf, am], dim=-1)).squeeze(-1)

    @torch.no_grad()
    def act(self, s: dict[str, np.ndarray], device: torch.device) -> dict[str, Any]:
        zf = torch.from_numpy(s["zone_f"]).to(device)
        af = torch.from_numpy(s["ahu_f"]).to(device)
        pf = torch.from_numpy(s["plant_f"]).to(device).unsqueeze(0)
        am = af.mean(dim=0, keepdim=True) if len(af) > 0 else torch.zeros((1, len(AHU_FEATURE_NAMES)), device=device)
        val = float(self.value(pf, am).item())

        def sample_level(mlp, log_std, x, mask_np):
            if len(x) == 0:
                return np.zeros((0, log_std.numel()), np.float32), 0.0
            d = self.dist(mlp, log_std, x)
            a = d.sample()
            m = torch.from_numpy(mask_np).to(device)
            lp = float((d.log_prob(a).mean(-1) * m).sum() / m.sum().clamp(min=1.0))
            return a.cpu().numpy().astype(np.float32), lp

        za, z_lp = sample_level(self.zone_actor, self.zone_log_std, zf, s["z_mask"])
        aa, a_lp = sample_level(self.ahu_actor, self.ahu_log_std, af, s["a_mask"])
        pd = self.dist(self.plant_actor, self.plant_log_std, pf)
        pa = pd.sample().squeeze(0)
        p_lp = float(pd.log_prob(pa.unsqueeze(0)).mean().item()) if s["p_mask"] > 0.5 else 0.0
        return {
            "z_act": za, "a_act": aa, "p_act": pa.cpu().numpy().astype(np.float32),
            "z_logp": z_lp, "a_logp": a_lp, "p_logp": p_lp, "value": val,
        }


class _Runner:
    """Single-worker building simulator wrapper cycling across scenarios."""

    def __init__(self, config_dirs: list[Path], ep_steps: int, base_mode: str, seed: int) -> None:
        self.config_dirs, self.ep_steps, self.base_mode = config_dirs, ep_steps, base_mode
        self.rng = np.random.default_rng(seed)
        self.env = self.spec = self.base = self.ext = self.obs = self.base_act = None
        self.steps = self.ep_ret = 0.0

    def _pack(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        self.base_act = self.base.get_action(obs)
        f = self.ext.extract(obs)
        af, disc = f["ahu_features"], self.base_act["discrete_action"]
        am = af.mean(axis=0) if len(af) > 0 else np.zeros(len(AHU_FEATURE_NAMES), np.float32)
        a_on = np.array([1.0 if (a["run_discrete_idx"] is not None and disc[a["run_discrete_idx"]] == 1) else 0.0 for a in self.ext.ahu_entries], np.float32)
        z_on = np.array([a_on[z["ahu_pos"]] for z in self.ext.zone_entries], np.float32)
        p_on = np.float32(1.0 if (self.ext.water_discrete_idx is not None and disc[self.ext.water_discrete_idx] == 1) else 0.0)
        return {"zone_f": f["zone_features"], "ahu_f": af, "plant_f": f["plant_features"], "ahu_mean_f": am.astype(np.float32), "z_mask": z_on, "a_mask": a_on, "p_mask": p_on}

    def reset(self) -> dict[str, np.ndarray]:
        _ensure_scenario_cwd()
        cfg = self.config_dirs[int(self.rng.integers(0, len(self.config_dirs)))]
        self.env = load_hybrid_environment(cfg / "config.gin")
        self.env.metrics_path = None
        self.env._occupancy_normalization_constant = 125.0
        meta = create_building_meta_data(self.env, cfg)
        self.spec = self.env.action_spec()
        self.base = create_base_policy(self.base_mode, meta, self.spec)
        self.ext = BuildingFeatureExtractor(meta)
        self.obs, _ = self.env.reset()
        self.steps, self.ep_ret = 0, 0.0
        return self._pack(self.obs)

    def step(self, act: dict[str, Any]) -> tuple[dict[str, np.ndarray], float, bool, float | None]:
        cont, disc = self.ext.apply_residual_to_base(self.base_act, act["z_act"], act["a_act"], act["p_act"], res_scale_cont=1.0)
        obs, r, term, trunc, _ = self.env.step(validate_action({"continuous_action": cont, "discrete_action": disc}, self.spec))
        self.obs = obs
        self.steps += 1
        self.ep_ret += float(r)
        done = bool(term or trunc or self.steps >= self.ep_steps)
        score = abs(self.ep_ret / max(self.steps, 1)) if done else None
        return (self.reset() if done else self._pack(obs)), float(r), done, score


def _worker(conn: Any, cfg_dirs: list[Path], ep_steps: int, mode: str, seed: int) -> None:
    r = _Runner(cfg_dirs, ep_steps, mode, seed)
    while (msg := conn.recv())[0] != "close":
        conn.send(r.reset() if msg[0] == "reset" else r.step(msg[1]))
    conn.close()


class _VecEnv:
    """Runs 1 local env or N forked/spawned worker processes."""

    def __init__(self, cfg_dirs: list[Path], n: int, ep_steps: int, mode: str, seed: int) -> None:
        self.local = _Runner(cfg_dirs, ep_steps, mode, seed) if n == 1 else None
        self.conns, self.procs = [], []
        if n > 1:
            ctx = mp.get_context("spawn" if os.name == "nt" else "fork")
            for i in range(n):
                p_c, c_c = ctx.Pipe()
                p = ctx.Process(target=_worker, args=(c_c, cfg_dirs, ep_steps, mode, seed + i * 101), daemon=True)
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


def _ppo_loss(new_lp: torch.Tensor, old_lp: torch.Tensor, adv: torch.Tensor, clip_eps: float) -> torch.Tensor:
    ratio = torch.exp((new_lp - old_lp).clamp(-10.0, 10.0))
    return -torch.min(ratio * adv, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv).mean()


def _var_level_loss(agent, actor, log_std, buf, mb_idx, f_key, a_key, m_key, lp_key, mb_adv, clip_eps, dev):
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
        return z, z
    xt, at = torch.from_numpy(np.concatenate(xs)).to(dev), torch.from_numpy(np.concatenate(acts)).to(dev)
    mt, st = torch.from_numpy(np.concatenate(ms)).to(dev), torch.from_numpy(np.concatenate(sidx)).to(dev)
    dist = agent.dist(actor, log_std, xt)
    per_row = dist.log_prob(at).mean(-1) * mt
    sum_lp = torch.zeros(len(mb_idx), device=dev).scatter_add_(0, st, per_row)
    sum_m = torch.zeros(len(mb_idx), device=dev).scatter_add_(0, st, mt)
    old_lp = torch.tensor([buf[i][lp_key] for i in mb_idx], dtype=torch.float32, device=dev)
    loss = _ppo_loss(sum_lp / sum_m.clamp(min=1.0), old_lp, mb_adv, clip_eps)
    active = mt > 0.5
    ent = dist.entropy()[active].mean() if active.any() else torch.tensor(0.0, device=dev)
    return loss, ent


def ppo_update(agent: ResidualActorCritic, opt: torch.optim.Optimizer, buf: list[dict], next_v: list[float], args, dev) -> tuple[float, float]:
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
        perm = np.random.permutation(len(buf))
        for s in range(0, len(buf), args.minibatch_size):
            mb = perm[s : s + args.minibatch_size]
            mb_adv = torch.tensor(adv_f[mb], dtype=torch.float32, device=dev)
            mb_ret = torch.tensor(rets[mb], dtype=torch.float32, device=dev)
            mb_pf = torch.from_numpy(np.stack([buf[i]["plant_f"] for i in mb])).to(dev)
            mb_am = torch.from_numpy(np.stack([buf[i]["ahu_mean_f"] for i in mb])).to(dev)
            mb_pa = torch.from_numpy(np.stack([buf[i]["p_act"] for i in mb])).to(dev)
            mb_pm = torch.tensor([buf[i]["p_mask"] for i in mb], dtype=torch.float32, device=dev)
            mb_old_plp = torch.tensor([buf[i]["p_logp"] for i in mb], dtype=torch.float32, device=dev)

            pd = agent.dist(agent.plant_actor, agent.plant_log_std, mb_pf)
            loss_p = _ppo_loss(pd.log_prob(mb_pa).mean(-1) * mb_pm, mb_old_plp, mb_adv, args.clip_eps)
            p_act = mb_pm > 0.5
            ent_p = pd.entropy()[p_act].mean() if p_act.any() else torch.tensor(0.0, device=dev)
            v_loss = 0.5 * ((agent.value(mb_pf, mb_am) - mb_ret) ** 2).mean()
            loss_z, ent_z = _var_level_loss(agent, agent.zone_actor, agent.zone_log_std, buf, mb, "zone_f", "z_act", "z_mask", "z_logp", mb_adv, args.clip_eps, dev)
            loss_a, ent_a = _var_level_loss(agent, agent.ahu_actor, agent.ahu_log_std, buf, mb, "ahu_f", "a_act", "a_mask", "a_logp", mb_adv, args.clip_eps, dev)

            pol_loss = loss_z + loss_a + loss_p
            loss = pol_loss + args.vf_coef * v_loss - args.ent_coef * (ent_z + ent_a + ent_p)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
            opt.step()
            ploss_h.append(float(pol_loss.item()))
            vloss_h.append(float(v_loss.item()))
    return float(np.mean(ploss_h)), float(np.mean(vloss_h))


def save_rl_weights(agent: ResidualActorCritic, base_mode: str, path: Path) -> None:
    payload: dict[str, Any] = {"base_mode": np.array(base_mode), "res_scale_cont": np.array(agent.res_scale, np.float32)}
    for prefix, mlp, dim in (("zone", agent.zone_actor, len(ZONE_FEATURE_NAMES)), ("ahu", agent.ahu_actor, len(AHU_FEATURE_NAMES)), ("plant", agent.plant_actor, len(PLANT_FEATURE_NAMES))):
        st = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in mlp.state_dict().items()}
        payload.update({
            f"{prefix}_x_mean": np.zeros(dim, np.float32), f"{prefix}_x_std": np.ones(dim, np.float32),
            f"{prefix}_W0": st["fc0.weight"].T, f"{prefix}_b0": st["fc0.bias"],
            f"{prefix}_W1": st["fc1.weight"].T, f"{prefix}_b1": st["fc1.bias"],
            f"{prefix}_W2": st["fc2.weight"].T, f"{prefix}_b2": st["fc2.bias"],
        })
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Train compact TV2 Residual PPO.")
    p.add_argument("--scenarios-dir", type=Path, default=_default_scenarios_dir())
    p.add_argument("--buildings", nargs="+", default=None)
    p.add_argument("--weathers", nargs="+", default=None)
    p.add_argument("--base-mode", choices=["zone_pi", "pid_water"], default="zone_pi")
    p.add_argument("--output", type=Path, default=Path("/kaggle/working/tv2_weights_rl.npz") if _is_kaggle() else SCRIPT_DIR / "tv2_weights_rl.npz")
    p.add_argument("--plot-out", type=Path, default=Path("/kaggle/working/tv2_rl_curves.png") if _is_kaggle() else REPO_ROOT / "docs" / "tv2_rl_curves.png")
    p.add_argument("--num-envs", type=int, default=1)
    p.add_argument("--episode-steps", type=int, default=2016)
    p.add_argument("--rollout-steps", type=int, default=256)
    p.add_argument("--total-steps", type=int, default=200000)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--minibatch-size", type=int, default=128)
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-coef", type=float, default=0.005)
    p.add_argument("--reward-scale", type=float, default=10.0)
    p.add_argument("--res-scale", type=float, default=0.4)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    _ensure_scenario_cwd()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg_dirs = resolve_config_dirs(args.scenarios_dir, args.buildings, args.weathers, generate_scenarios=False)
    if not cfg_dirs:
        raise FileNotFoundError(f"No scenarios found under {args.scenarios_dir}")

    print(f"TV2 Residual PPO | base={args.base_mode} | device={dev} | scenarios={len(cfg_dirs)} | envs={args.num_envs} | total_steps={args.total_steps:,}", flush=True)
    pool = _VecEnv(cfg_dirs, args.num_envs, args.episode_steps, args.base_mode, args.seed)
    agent = ResidualActorCritic(hidden_dim=args.hidden_dim, res_scale=args.res_scale).to(dev)
    num_updates = max(1, args.total_steps // (args.rollout_steps * args.num_envs))
    opt = torch.optim.Adam(agent.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.LinearLR(opt, start_factor=1.0, end_factor=0.05, total_iters=num_updates)

    states = pool.reset()
    min_eps, scores = min(10, len(cfg_dirs)), deque(maxlen=max(10, len(cfg_dirs)))
    best_score, best_path = float("inf"), args.output.with_name(f"{args.output.stem}_best{args.output.suffix}")
    logs: dict[str, list[float]] = {"upd": [], "score": [], "ploss": [], "vloss": []}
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
                nv = [float(agent.value(torch.from_numpy(s["plant_f"]).to(dev).unsqueeze(0), torch.from_numpy(s["ahu_mean_f"]).to(dev).unsqueeze(0)).item()) for s in states]
            pl, vl = ppo_update(agent, opt, buf, nv, args, dev)
            sched.step()

            mean_sc = float(np.mean(scores)) if scores else float("nan")
            max_sc = float(np.max(scores)) if scores else float("nan")
            if len(scores) >= min_eps and mean_sc < best_score:
                best_score = mean_sc
                save_rl_weights(agent, args.base_mode, best_path)
            if upd % 5 == 0 or upd == num_updates:
                save_rl_weights(agent, args.base_mode, args.output)
            logs["upd"].append(upd)
            logs["score"].append(mean_sc)
            logs["ploss"].append(pl)
            logs["vloss"].append(vl)
            print(f"[Upd {upd:03d}/{num_updates}] steps={upd*args.rollout_steps*args.num_envs:,} | mean={mean_sc:.5f} worst={max_sc:.5f} best={best_score:.5f} | pl={pl:.4f} vl={vl:.4f} ({(time.time()-t0)/60:.1f}m)", flush=True)

        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
        for ax, key, title in zip(axes, ("score", "ploss", "vloss"), ("Episode |Mean Reward|", "Policy Loss", "Value Loss")):
            ax.plot(logs["upd"], logs[key], lw=2)
            ax.set_title(title)
            ax.set_xlabel("Update")
            ax.grid(alpha=0.3)
        plt.tight_layout()
        args.plot_out.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(args.plot_out, dpi=150)
        plt.close(fig)
    finally:
        pool.close()

    print(f"Done! Weights: {args.output} ({args.output.stat().st_size / 1024:.1f} KB) | Plot: {args.plot_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
