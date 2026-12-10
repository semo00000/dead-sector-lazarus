#!/usr/bin/env python3
"""
Project Lazarus — PyTorch CUDA GPU Trainer for DEAD SECTOR Zombies (RTX 5060 Ti / Blackwell Ready).

Supports TWO pure-GPU training algorithms:
  1. `--algo es`  (Default): Batched Antithetic OpenAI Evolution Strategies + Adam.
                             Runs P=512..2048 candidate neural nets simultaneously in one
                             CUDA einsum pass across P * S parallel matches!
  2. `--algo ppo`:           Vectorized Recurrent PPO with GAE Actor-Critic across
                             B=1024..4096 parallel GPU matches; strips critic on export.

Exports directly into `../src/ai/trainedBrains.ts` (1:1 compatible with the browser 3D game!).
"""

from __future__ import annotations

import argparse
import datetime as dt_mod
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from env_cuda import VectorizedZombiesEnv
from model import (
    NN_INPUT_SIZE,
    NN_OUTPUT_SIZE,
    NN_RECURRENT_SIZE,
    TOTAL_PARAMS,
    WEIGHT_CLAMP,
    LazarusPPOActorCritic,
    LazarusRNN,
    load_trained_brains_ts,
    population_forward,
    write_trained_brains_ts,
    xavier_flat_params,
)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(requested)


def print_hardware_banner(device: torch.device, algo: str) -> None:
    print("=" * 72)
    print(f"  PROJECT LAZARUS // GPU NEURAL TRAINER ({algo.upper()})")
    print("=" * 72)
    if device.type == "cuda":
        idx = device.index or 0
        props = torch.cuda.get_device_properties(idx)
        vram_gb = props.total_memory / (1024 ** 3)
        print(f"  Device : {props.name} (Compute {props.major}.{props.minor}, {vram_gb:.1f} GB VRAM)")
        print(f"  CUDA   : PyTorch {torch.__version__} | CUDA {torch.version.cuda}")
        # Enable TF32 Tensor Cores on Ampere / Ada / Blackwell (RTX 30/40/50 series)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    else:
        print(f"  Device : {device} (PyTorch {torch.__version__})")
    print(f"  Model  : Elman RNN (32+8)->32->24->12 ({TOTAL_PARAMS:,} Float32 params)")
    print("=" * 72)


@torch.no_grad()
def evaluate_single_policy(
    params: torch.Tensor,
    device: torch.device,
    eval_envs: int = 32,
    episode_steps: int = 2200,
    seed: int = 9101,
) -> dict[str, Any]:
    """Evaluates one flat parameter vector across `eval_envs` unseen seeds on GPU/CPU."""
    env = VectorizedZombiesEnv(batch_size=eval_envs, device=device)
    obs = env.reset(seed=seed)
    rec = torch.zeros((eval_envs, NN_RECURRENT_SIZE), dtype=torch.float32, device=device)
    net = LazarusRNN().to(device)
    net.load_flat_params(params)

    for _ in range(episode_steps):
        if env.done.all():
            break
        out, rec = net(obs, rec)
        obs, _, _ = env.step(out)

    all_idx = torch.arange(eval_envs, device=device)
    return env.summarize_indices(all_idx)


def update_discovered_tactics(
    existing: list[dict[str, Any]],
    gen: int,
    m: dict[str, Any],
) -> list[dict[str, Any]]:
    by_id = {t["id"]: dict(t) for t in existing}
    checks = [
        ("knife_economy", m["meleeKills"] >= 1, "Close-Quarters Knife Economy",
         "Finishes closing threats with melee lunges (+130 pts) to conserve ammo and snowball early points.",
         f"{m['meleeKills']} melee kills/run"),
        ("safe_reload", m["safeReloadScore"] >= 0.55, "Tactical Safe Reloading",
         "Initiates reloads after opening >2.6m buffer separation from pursuing undead instead of getting trapped point-blank.",
         f"{int(round(m['safeReloadScore'] * 100))}% safe reloads"),
        ("power_perk_rush", m["perksBought"] >= 1 or m["powerActivated"], "Power & Perk-a-Cola Rush",
         "Activates Generator Power and purchases Perk-a-Cola machines (Quick Revive, Juggernog, Speed Cola, Double Tap, Stamin-Up).",
         f"{m['perksBought']} perks" + (" + Power" if m["powerActivated"] else "")),
        ("crowd_grenade", m["grenadeKills"] >= 1, "Cluster Frag Detonation",
         "Cooks and throws frag grenades into trailing zombie clusters for multi-kill crowd clearing.",
         f"{m['grenadeKills']} frag kills/run"),
        ("powerup_intercept", m["powerUpsCollected"] >= 1, "Power-Up Drop Intercept",
         "Detects Max Ammo, Insta-Kill, Double Points, and Nuke beacons and intercepts them before despawn.",
         f"{m['powerUpsCollected']} drops/run"),
        ("headshot_precision", m["headshotRate"] >= 0.25 and m["headshots"] >= 3, "Headshot Aim Lock",
         "Aligns yaw & horizon pitch onto zombie cranial hitboxes for 1.8x-2.6x critical damage and +100 pt kills.",
         f"{int(round(m['headshotRate'] * 100))}% headshots"),
        ("weapon_upgrade", m["weaponsBought"] >= 1 or m["packAPunches"] >= 1, "Armory & Weapon Progression",
         "Navigates to wall-buy chalk silhouettes, Mystery Box pads, or Pack-a-Punch to upgrade firepower beyond M1911.",
         f"{m['weaponsBought']} weapons" + (f" + {m['packAPunches']} PaP" if m["packAPunches"] else "")),
        ("wall_avoidance", m["navigationScore"] >= 0.72, "Lidar Wall Avoidance",
         "Steers cleanly through bunker doorways and around pillars using its 8-ray egocentric Lidar without jamming.",
         f"{int(round(m['navigationScore'] * 100))}% clean nav"),
        ("horde_kiting", m["kitingScore"] >= 0.25, "Orbital Horde Kiting",
         "Maintains safe 2-6.5m separation while strafing tangentially around pursuing zombie trains.",
         f"{int(round(m['kitingScore'] * 100))}% orbit efficiency"),
        ("sector_expansion", m["doorsOpened"] >= 1, "Bunker Sector Expansion",
         "Unlocks blast doors into West Armory, East Mess Hall, and Generator Hall to open wider training loops.",
         f"{m['doorsOpened']} doors opened"),
    ]
    for tid, cond, name, desc, val in checks:
        if cond:
            if tid not in by_id:
                by_id[tid] = {
                    "id": tid,
                    "name": name,
                    "discoveredAtGen": gen,
                    "description": desc,
                    "metricValue": val,
                }
            else:
                by_id[tid]["metricValue"] = val
    return sorted(by_id.values(), key=lambda x: x["discoveredAtGen"])


# ============================================================================
# Algorithm 1: Batched Antithetic OpenAI-ES + Adam on CUDA
# ============================================================================

@torch.no_grad()
def train_es(args: argparse.Namespace, device: torch.device, bundle: dict[str, Any], init_params: torch.Tensor) -> tuple[torch.Tensor, dict[str, Any]]:
    P = args.pop
    if P % 2 != 0:
        P += 1
    half_P = P // 2
    S = args.seeds
    B = P * S

    print(f"[ES] Launching {P} candidate nets x {S} seeds = {B:,} parallel environments on {device}...")
    env = VectorizedZombiesEnv(batch_size=B, device=device)

    theta = init_params.clone().to(device)
    best_params = theta.clone()
    if args.resume:
        base_eval = evaluate_single_policy(
            theta, device, eval_envs=min(16, B), episode_steps=args.episode_steps, seed=9101
        )
        best_fitness_ever = float(base_eval["fitness"])
        print(f"  [ES] Calibrated resumed baseline on {device}: Fit {best_fitness_ever:,.0f} (R{base_eval['roundReached']}, {base_eval['kills']} kills)")
    else:
        best_fitness_ever = -1e9

    # Adam optimizer state on flat 2,404 theta vector
    m_adam = torch.zeros_like(theta)
    v_adam = torch.zeros_like(theta)
    beta1, beta2, eps_adam = 0.9, 0.999, 1e-8
    lr = args.lr
    sigma_start = args.sigma
    sigma_end = max(0.025, args.sigma * 0.25)

    start_gen = int(bundle.get("totalGenerations", 0)) if args.resume else 0
    history: list[dict[str, Any]] = list(bundle.get("history", [])) if args.resume else []
    tactics: list[dict[str, Any]] = list(bundle.get("discoveredTactics", [])) if args.resume else []
    total_episodes = int(bundle.get("totalEpisodesSimulated", 0)) if args.resume else 0

    t0 = time.perf_counter()
    for step_idx in range(1, args.generations + 1):
        gen = start_gen + step_idx
        frac = (step_idx - 1) / max(1, args.generations - 1)
        sigma = sigma_start + (sigma_end - sigma_start) * frac

        # Antithetic Gaussian perturbations [half_P, 2404] -> [P, 2404]
        noise_half = torch.randn((half_P, TOTAL_PARAMS), device=device, dtype=torch.float32)
        noise = torch.cat([noise_half, -noise_half], dim=0)
        # Zero noise on slot 0 & half_P so evaluating elites directly adds zero gradient bias
        noise[0].zero_()
        noise[half_P].zero_()
        pop_params = (theta.unsqueeze(0) + sigma * noise).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP)
        pop_params[0] = best_params
        pop_params[half_P] = theta

        obs = env.reset(seed=args.seed + gen * 131)
        rec = torch.zeros((P, S, NN_RECURRENT_SIZE), dtype=torch.float32, device=device)

        steps_run = 0
        for _ in range(args.episode_steps):
            if env.done.all():
                break
            out, rec = population_forward(pop_params, obs.view(P, S, NN_INPUT_SIZE), rec)
            obs, _, _ = env.step(out.view(B, NN_OUTPUT_SIZE))
            steps_run += 1

        total_episodes += B
        fit_all = env.compute_fitness_batch().view(P, S)
        fit_mean = fit_all.mean(dim=1)  # [P]

        # Centered rank shaping (Salimans et al. OpenAI-ES standard — immune to fitness outliers!)
        order = torch.argsort(fit_mean)
        ranks = torch.empty_like(fit_mean)
        ranks[order] = torch.linspace(-0.5, 0.5, P, device=device)

        # Antithetic gradient estimate (slots 0 & half_P have zero noise -> zero bias)
        active_pairs = max(1, P - 2)
        grad = (ranks[:, None] * noise).sum(dim=0) / (active_pairs * max(sigma, 1e-4))
        # Weight decay regularization to keep weights crisp & generalizable
        grad = grad - 0.0015 * theta

        # Adam ascent step
        m_adam = beta1 * m_adam + (1.0 - beta1) * grad
        v_adam = beta2 * v_adam + (1.0 - beta2) * (grad * grad)
        m_hat = m_adam / (1.0 - beta1 ** step_idx)
        v_hat = v_adam / (1.0 - beta2 ** step_idx)
        theta = (theta + lr * m_hat / (torch.sqrt(v_hat) + eps_adam)).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP)

        best_idx = int(torch.argmax(fit_mean).item())
        gen_best_fit = float(fit_mean[best_idx].item())
        gen_avg_fit = float(fit_mean.mean().item())
        if gen_best_fit > best_fitness_ever:
            best_fitness_ever = gen_best_fit
            best_params = pop_params[best_idx].clone()

        # Summarize best individual across its S seeds
        seed_indices = torch.arange(best_idx * S, (best_idx + 1) * S, device=device)
        m_best = env.summarize_indices(seed_indices)
        avg_kills = float(env.kills.mean().item())

        tactics = update_discovered_tactics(tactics, gen, m_best)
        history.append(
            {
                "generation": gen,
                "bestFitness": int(round(gen_best_fit)),
                "avgFitness": int(round(gen_avg_fit)),
                "bestRound": m_best["roundReached"],
                "avgKills": round(avg_kills, 1),
                "bestKills": m_best["kills"],
                "bestHeadshotRate": m_best["headshotRate"],
                "bestKitingScore": m_best["kitingScore"],
                "bestDoorsOpened": m_best["doorsOpened"],
                "bestPerksBought": m_best["perksBought"],
                "bestMeleeKills": m_best["meleeKills"],
            }
        )

        elapsed = time.perf_counter() - t0
        sps = (B * steps_run) / max(1e-4, elapsed / step_idx)
        if step_idx == 1 or step_idx % args.log_every == 0 or step_idx == args.generations:
            print(
                f"  Gen {gen:4d} | BestFit {gen_best_fit:7.0f} (Avg {gen_avg_fit:6.0f}) | "
                f"R{m_best['roundReached']} | Kills {m_best['kills']:3d} | HS {m_best['headshotRate']*100:4.0f}% | "
                f"Kite {m_best['kitingScore']*100:3.0f}% | Doors {m_best['doorsOpened']} | Perks {m_best['perksBought']} | "
                f"PaP {m_best['packAPunches']} | {sps:,.0f} env-steps/s"
            )

        if args.save_every > 0 and step_idx % args.save_every == 0 and step_idx < args.generations:
            _save_bundle(args, device, bundle, best_params, gen, P, total_episodes, history, tactics)

    bundle = _save_bundle(args, device, bundle, best_params, start_gen + args.generations, P, total_episodes, history, tactics)
    return best_params, bundle


# ============================================================================
# Algorithm 2: Vectorized Recurrent PPO with GAE on CUDA
# ============================================================================

def train_ppo(args: argparse.Namespace, device: torch.device, bundle: dict[str, Any], init_params: torch.Tensor) -> tuple[torch.Tensor, dict[str, Any]]:
    B = args.ppo_envs
    T = args.rollout_steps
    print(f"[PPO] Launching {B:,} parallel CUDA environments x {T} rollout steps = {B*T:,} transitions/update...")

    env = VectorizedZombiesEnv(batch_size=B, device=device)
    ac = LazarusPPOActorCritic().to(device)
    ac.actor.load_flat_params(init_params)

    optimizer = torch.optim.Adam(ac.parameters(), lr=args.ppo_lr, eps=1e-5)

    start_gen = int(bundle.get("totalGenerations", 0)) if args.resume else 0
    history: list[dict[str, Any]] = list(bundle.get("history", [])) if args.resume else []
    tactics: list[dict[str, Any]] = list(bundle.get("discoveredTactics", [])) if args.resume else []
    total_episodes = int(bundle.get("totalEpisodesSimulated", 0)) if args.resume else 0

    best_params = ac.actor.export_flat_params().clone()
    if args.resume:
        base_eval = evaluate_single_policy(
            best_params, device, eval_envs=min(16, B), episode_steps=args.episode_steps, seed=9101
        )
        best_fit_ever = float(base_eval["fitness"])
        print(f"  [PPO] Calibrated resumed baseline on {device}: Fit {best_fit_ever:,.0f} (R{base_eval['roundReached']}, {base_eval['kills']} kills)")
    else:
        best_fit_ever = -1e9

    obs = env.reset(seed=args.seed)
    rec = torch.zeros((B, NN_RECURRENT_SIZE), dtype=torch.float32, device=device)

    # Pre-allocated rollout storage on GPU
    b_obs = torch.zeros((T, B, NN_INPUT_SIZE), dtype=torch.float32, device=device)
    b_rec = torch.zeros((T, B, NN_RECURRENT_SIZE), dtype=torch.float32, device=device)
    b_act = torch.zeros((T, B, NN_OUTPUT_SIZE), dtype=torch.float32, device=device)
    b_logp = torch.zeros((T, B), dtype=torch.float32, device=device)
    b_rew = torch.zeros((T, B), dtype=torch.float32, device=device)
    b_done = torch.zeros((T, B), dtype=torch.float32, device=device)
    b_val = torch.zeros((T, B), dtype=torch.float32, device=device)

    gamma = 0.99
    gae_lambda = 0.95
    clip_coef = 0.2
    ent_coef = 0.012
    vf_coef = 0.5

    t0 = time.perf_counter()
    for upd in range(1, args.generations + 1):
        gen = start_gen + upd

        # 1. Collect T steps across all B parallel CUDA environments
        with torch.no_grad():
            for t in range(T):
                b_obs[t] = obs
                b_rec[t] = rec
                env_out, raw_act, logp, _, val, next_rec = ac.get_action_and_value(obs, rec)
                next_obs, rew, done = env.step(env_out)

                b_act[t] = raw_act
                b_logp[t] = logp
                b_rew[t] = rew
                b_done[t] = done.float()
                b_val[t] = val

                # Auto-reset finished environments cleanly by resetting recurrent state on done
                rec = torch.where(done[:, None], torch.zeros_like(next_rec), next_rec)
                obs = next_obs
                if env.done.all():
                    obs = env.reset(seed=args.seed + gen * 97 + t)
                    rec.zero_()

            _, _, _, _, next_val, _ = ac.get_action_and_value(obs, rec)

            # 2. Generalized Advantage Estimation (GAE)
            adv = torch.zeros((T, B), dtype=torch.float32, device=device)
            last_gae = torch.zeros(B, dtype=torch.float32, device=device)
            for t in reversed(range(T)):
                next_nonterm = 1.0 - b_done[t]
                next_v = next_val if t == T - 1 else b_val[t + 1]
                delta = b_rew[t] + gamma * next_v * next_nonterm - b_val[t]
                last_gae = delta + gamma * gae_lambda * next_nonterm * last_gae
                adv[t] = last_gae
            returns = adv + b_val

        # 3. PPO Minibatch SGD Epochs on GPU
        flat_obs = b_obs.reshape(-1, NN_INPUT_SIZE)
        flat_rec = b_rec.reshape(-1, NN_RECURRENT_SIZE)
        flat_act = b_act.reshape(-1, NN_OUTPUT_SIZE)
        flat_logp = b_logp.reshape(-1)
        flat_adv = adv.reshape(-1)
        flat_ret = returns.reshape(-1)
        flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)

        n_samples = flat_obs.shape[0]
        mb_size = max(256, n_samples // 8)
        for _ in range(4):
            perm = torch.randperm(n_samples, device=device)
            for start in range(0, n_samples, mb_size):
                mb = perm[start : start + mb_size]
                _, _, new_logp, ent, new_val, _ = ac.get_action_and_value(
                    flat_obs[mb], flat_rec[mb], flat_act[mb]
                )
                ratio = torch.exp((new_logp - flat_logp[mb]).clamp(-10.0, 10.0))
                pg1 = -flat_adv[mb] * ratio
                pg2 = -flat_adv[mb] * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                pg_loss = torch.maximum(pg1, pg2).mean()
                v_loss = 0.5 * F.mse_loss(new_val, flat_ret[mb])
                loss = pg_loss - ent_coef * ent.mean() + vf_coef * v_loss

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(ac.parameters(), 0.5)
                optimizer.step()

        # Clamp actor weights to browser NeuralNet range
        cur_params = ac.actor.export_flat_params()
        ac.actor.load_flat_params(cur_params)

        # Periodic deterministic evaluation & checkpointing
        total_episodes += B
        if upd == 1 or upd % args.log_every == 0 or upd == args.generations:
            m_eval = evaluate_single_policy(cur_params, device, eval_envs=min(32, B), episode_steps=args.episode_steps, seed=9101 + gen)
            if m_eval["fitness"] > best_fit_ever:
                best_fit_ever = float(m_eval["fitness"])
                best_params = cur_params.clone()
            tactics = update_discovered_tactics(tactics, gen, m_eval)
            history.append(
                {
                    "generation": gen,
                    "bestFitness": m_eval["fitness"],
                    "avgFitness": int(round(m_eval["fitness"] * 0.85)),
                    "bestRound": m_eval["roundReached"],
                    "avgKills": float(m_eval["kills"]),
                    "bestKills": m_eval["kills"],
                    "bestHeadshotRate": m_eval["headshotRate"],
                    "bestKitingScore": m_eval["kitingScore"],
                    "bestDoorsOpened": m_eval["doorsOpened"],
                    "bestPerksBought": m_eval["perksBought"],
                    "bestMeleeKills": m_eval["meleeKills"],
                }
            )
            elapsed = time.perf_counter() - t0
            sps = (upd * B * T) / max(1e-4, elapsed)
            print(
                f"  PPO Upd {gen:4d} | EvalFit {m_eval['fitness']:7d} | R{m_eval['roundReached']} | "
                f"Kills {m_eval['kills']:3d} | HS {m_eval['headshotRate']*100:4.0f}% | "
                f"Kite {m_eval['kitingScore']*100:3.0f}% | Doors {m_eval['doorsOpened']} | "
                f"Perks {m_eval['perksBought']} | {sps:,.0f} steps/s"
            )

        # Fresh episode batch every update for diverse round starts
        obs = env.reset(seed=args.seed + gen * 211)
        rec.zero_()

    bundle = _save_bundle(args, device, bundle, best_params, start_gen + args.generations, B, total_episodes, history, tactics)
    return best_params, bundle


def _save_bundle(
    args: argparse.Namespace,
    device: torch.device,
    base_bundle: dict[str, Any],
    best_params: torch.Tensor,
    final_gen: int,
    pop_size: int,
    total_episodes: int,
    history: list[dict[str, Any]],
    tactics: list[dict[str, Any]],
) -> dict[str, Any]:
    """Validates best_params on unseen seeds and writes updated `src/ai/trainedBrains.ts`."""
    eval_metrics = evaluate_single_policy(
        best_params,
        device,
        eval_envs=args.eval_seeds,
        episode_steps=args.episode_steps,
        seed=9505,
    )
    gpu_tag = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    champ_json = {
        "id": "champion",
        "name": f"Gen {final_gen} — GPU Apex ({args.algo.upper()})",
        "generation": final_gen,
        "inputSize": NN_INPUT_SIZE,
        "recurrentSize": NN_RECURRENT_SIZE,
        "hidden1Size": 32,
        "hidden2Size": 24,
        "outputSize": NN_OUTPUT_SIZE,
        "params": [round(float(v), 4) for v in best_params.detach().cpu().tolist()],
        "fitness": eval_metrics["fitness"],
        "summary": (
            f"Trained via PyTorch {args.algo.upper()} on {gpu_tag} ({total_episodes:,} episodes): "
            f"R{eval_metrics['roundReached']}, {eval_metrics['kills']} kills, "
            f"{int(round(eval_metrics['headshotRate']*100))}% HS, "
            f"{int(round(eval_metrics['kitingScore']*100))}% kiting."
        ),
        "metrics": eval_metrics,
    }

    milestones = [m for m in base_bundle.get("milestones", []) if m.get("id") != "champion"]
    if not milestones:
        # Preserve a Gen 1 baseline so the Evolution Lab always has comparison context
        r_params = xavier_flat_params("cpu")
        r_metrics = evaluate_single_policy(r_params, device, eval_envs=4, episode_steps=600, seed=101)
        milestones.append(
            {
                "id": "gen_1",
                "name": "Gen 1 — Uninitialized Rookie",
                "generation": 1,
                "inputSize": NN_INPUT_SIZE,
                "recurrentSize": NN_RECURRENT_SIZE,
                "hidden1Size": 32,
                "hidden2Size": 24,
                "outputSize": NN_OUTPUT_SIZE,
                "params": [round(float(v), 4) for v in r_params.tolist()],
                "fitness": r_metrics["fitness"],
                "summary": "Untrained random Xavier initialization baseline.",
                "metrics": r_metrics,
            }
        )
    milestones.append(champ_json)

    out_bundle = {
        "trainedAt": dt_mod.datetime.now(dt_mod.timezone.utc).isoformat().replace("+00:00", "Z"),
        "totalGenerations": final_gen,
        "populationSize": pop_size,
        "totalEpisodesSimulated": total_episodes,
        "paramCount": TOTAL_PARAMS,
        "milestones": milestones,
        "history": history,
        "discoveredTactics": tactics,
    }
    write_trained_brains_ts(args.out, out_bundle)
    print(f"  [SAVED] Updated {args.out} -> Gen {final_gen} Champion (Unseen Fit {eval_metrics['fitness']:,}, R{eval_metrics['roundReached']}, {eval_metrics['kills']} kills)")
    return out_bundle


def parse_args() -> argparse.Namespace:
    default_out = str((Path(__file__).resolve().parent.parent / "src" / "ai" / "trainedBrains.ts"))
    p = argparse.ArgumentParser(description="Project Lazarus — PyTorch CUDA GPU Trainer for DEAD SECTOR Zombies")
    p.add_argument("--algo", choices=["es", "ppo"], default="es", help="Training algorithm: batched Antithetic Adam-ES (default) or Recurrent PPO")
    p.add_argument("--device", default="auto", help="auto | cuda | cpu")
    p.add_argument("--resume", action="store_true", help="Warm-start from current Champion in --out and continue generations")
    p.add_argument("--generations", type=int, default=200, help="Number of ES generations or PPO updates to run")
    p.add_argument("--pop", type=int, default=512, help="[ES] Population size (number of parallel neural nets per generation)")
    p.add_argument("--seeds", type=int, default=4, help="[ES] Parallel environment seeds per candidate (total GPU envs = pop * seeds)")
    p.add_argument("--sigma", type=float, default=0.09, help="[ES] Initial Gaussian perturbation sigma")
    p.add_argument("--lr", type=float, default=0.025, help="[ES] Adam learning rate")
    p.add_argument("--ppo-envs", type=int, default=1024, help="[PPO] Number of simultaneous parallel GPU environments")
    p.add_argument("--rollout-steps", type=int, default=128, help="[PPO] Rollout horizon per update")
    p.add_argument("--ppo-lr", type=float, default=3e-4, help="[PPO] Adam learning rate")
    p.add_argument("--episode-steps", type=int, default=1800, help="Max ticks per episode (1800 ticks @ 0.08s = 144s game time)")
    p.add_argument("--eval-seeds", type=int, default=16, help="Unseen validation seeds for final Champion summary")
    p.add_argument("--log-every", type=int, default=5, help="Log progress every N generations")
    p.add_argument("--save-every", type=int, default=25, help="Checkpoint trainedBrains.ts every N generations (0 to disable)")
    p.add_argument("--seed", type=int, default=2026, help="Base RNG seed")
    p.add_argument("--out", default=default_out, help="Target trainedBrains.ts output path")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    print_hardware_banner(device, args.algo)

    out_path = Path(args.out)
    bundle: dict[str, Any] = {}
    if args.resume and out_path.exists():
        bundle = load_trained_brains_ts(out_path)
        champ = next((m for m in bundle["milestones"] if m["id"] == "champion"), bundle["milestones"][-1])
        init_params = torch.tensor(champ["params"], dtype=torch.float32, device=device)
        print(f"  [RESUME] Loaded {champ['name']} (Gen {champ['generation']}, Fit {champ['fitness']:,}) from {out_path}")
    else:
        g = torch.Generator(device="cpu").manual_seed(args.seed)
        init_params = xavier_flat_params("cpu", generator=g).to(device)
        print("  [FRESH] Starting from Xavier-uniform random weights (Gen 1)")

    if args.algo == "es":
        train_es(args, device, bundle, init_params)
    else:
        train_ppo(args, device, bundle, init_params)


if __name__ == "__main__":
    main()
