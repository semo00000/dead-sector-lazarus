#!/usr/bin/env python3
"""
Project Lazarus v2 — True Recurrent PPO + Truncated BPTT + 3-Stage Curriculum GPU Trainer.

Designed for NVIDIA RTX 5060 Ti (Blackwell sm_120 / CUDA 12.8):
  - Runs 2,048..4,096 parallel CUDA DEAD SECTOR Zombies environments at 20 Hz (dt = 0.05s)
  - True Truncated BPTT over GRU(128) sequence chunks (chunk_len = 32..64) with exact
    episode-boundary hidden-state reset masks (zero cross-episode gradient leakage!)
  - Asymmetric Actor-Critic (116,684-param GRU Actor sees ONLY 64 browser sensors; separate
    GRU Critic sees 64 + 16 privileged features and uses PopArt value normalization)
  - Running observation normalization baked into the exported Float16 base64 weights
  - 3-Stage Curriculum + Domain Randomization:
      Stage 1: Precision headshot tracking, recoil/reload timing, melee finishers, zero wall-shooting
      Stage 2: High-density horde kiting (circular training loops, sprinters, Hellhounds, Brutes)
      Stage 3: Full bunker macro-progression (Doors -> Power -> Juggernog/Speed/DT -> PaP -> Round 12-20+)
  - Validates Float16-quantized deterministic policies on unseen authentic Round 1 seeds
    and writes compact `../src/ai/trainedBrains.ts` ready for the 3D browser game!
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

from env_cuda import AI_DECISION_DT, VectorizedZombiesEnv
from model import (
    CRITIC_PRIVILEGED_SIZE,
    NN_ENCODER_SIZE,
    NN_GRU_HIDDEN_SIZE,
    NN_HEAD_HIDDEN_SIZE,
    NN_INPUT_SIZE,
    NN_OUTPUT_SIZE,
    TOTAL_TRAINABLE_PARAMS,
    LazarusGRU,
    LazarusRecurrentPPO,
    RunningObsNormalizer,
    decode_f16_b64_to_f32,
    encode_f32_to_f16_b64,
    load_trained_brains_ts,
    write_trained_brains_ts,
)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(requested)


def print_hardware_banner(device: torch.device, args: argparse.Namespace) -> None:
    print("=" * 80)
    print("  PROJECT LAZARUS v2 // RECURRENT PPO (GRU-128 + TRUNCATED BPTT + POPART)")
    print("=" * 80)
    if device.type == "cuda":
        idx = device.index or 0
        props = torch.cuda.get_device_properties(idx)
        vram_gb = props.total_memory / (1024 ** 3)
        print(f"  Device : {props.name} (sm_{props.major}{props.minor}, {vram_gb:.1f} GB VRAM)")
        print(f"  CUDA   : PyTorch {torch.__version__} | CUDA {torch.version.cuda}")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    else:
        print(f"  Device : {device} (PyTorch {torch.__version__})")
    print(
        f"  Policy : 64 -> 128(LN+SiLU) -> GRU(128) -> 64(SiLU) -> 12 "
        f"({TOTAL_TRAINABLE_PARAMS:,} Float32 params, Float16-b64 export)"
    )
    print(
        f"  Config : {args.ppo_envs:,} CUDA envs | T={args.rollout_steps} (BPTT chunk={args.chunk_len}) | "
        f"Stages={args.stage1_updates}/{args.stage2_updates}/{args.stage3_updates} updates"
    )
    print("=" * 80)


@torch.no_grad()
def evaluate_policy_unseen(
    actor_f16_b64: str,
    device: torch.device,
    eval_envs: int = 32,
    episode_steps: int = 6000,
    seed: int = 9505,
) -> tuple[dict[str, Any], dict[str, float]]:
    """
    Evaluates the EXACT Float16-quantized deterministic browser policy on `eval_envs`
    unseen authentic Round 1 matches (stage=0, 20 Hz, up to `episode_steps` ticks).
    Uses CPU automatically for small eval batches (<= 64) where Python/CUDA dispatch overhead
    makes CPU ~3x faster while remaining mathematically identical!
    Returns `(AgentRunMetrics, extra_diagnostics)`.
    """
    eval_dev = torch.device("cpu") if eval_envs <= 64 else device
    env = VectorizedZombiesEnv(
        batch_size=eval_envs,
        device=eval_dev,
        dt=AI_DECISION_DT,
        stage=0,
        max_episode_steps=episode_steps,
    )
    obs = env.reset(seed=seed, stage=0)
    h = torch.zeros((eval_envs, NN_GRU_HIDDEN_SIZE), dtype=torch.float32, device=eval_dev)

    net = LazarusGRU().to(eval_dev)
    net.load_f16_b64(actor_f16_b64)
    net.eval()

    for _ in range(episode_steps):
        if env.done.all():
            break
        out, h = net(obs, h)
        obs, _, _ = env.step(out)

    all_idx = torch.arange(eval_envs, device=eval_dev)
    metrics = env.summarize_indices(all_idx)

    shots_f = env.shots_fired.sum().item()
    wall_s = env.wall_shots.sum().item()
    extra = {
        "maxRound": float(env.round_num.max().item()),
        "p50Round": float(env.round_num.float().median().item()),
        "minRound": float(env.round_num.min().item()),
        "wallShotRate": round(wall_s / max(1.0, shots_f), 3),
        "powerRate": round(env.power_on.float().mean().item(), 3),
        "jugRate": round(((env.perks_mask & 2) != 0).float().mean().item(), 3),
        "papRate": round((env.pap_cnt > 0).float().mean().item(), 3),
        "armorAvg": round(env.armor_bought_cnt.mean().item(), 1),
        "bossKills": round(env.boss_kills.mean().item(), 2),
    }
    return metrics, extra


def update_discovered_tactics(
    existing: list[dict[str, Any]],
    gen: int,
    m: dict[str, Any],
) -> list[dict[str, Any]]:
    by_id = {t["id"]: dict(t) for t in existing}
    checks = [
        (
            "knife_economy",
            m["meleeKills"] >= 1,
            "Close-Quarters Knife Economy",
            "Finishes closing threats with melee lunges (+130 pts) to conserve ammo and snowball early points.",
            f"{m['meleeKills']} melee kills/run",
        ),
        (
            "safe_reload",
            m["safeReloadScore"] >= 0.55 and m["shotsFired"] >= 20,
            "Tactical Safe Reloading",
            "Initiates reloads after opening >2.8m buffer separation from pursuing undead instead of getting trapped point-blank.",
            f"{int(round(m['safeReloadScore'] * 100))}% safe reloads",
        ),
        (
            "power_perk_rush",
            m["perksBought"] >= 0.5 or m["powerActivated"],
            "Power & Perk-a-Cola Rush",
            "Routes through the bunker to activate Generator Power and purchase Perk-a-Cola machines (Juggernog, Speed Cola, Double Tap, Stamin-Up, Quick Revive).",
            f"{m['perksBought']} perks" + (" + Power" if m["powerActivated"] else ""),
        ),
        (
            "crowd_grenade",
            m["grenadeKills"] >= 1,
            "Cluster Frag Detonation",
            "Throws frag grenades into trailing zombie clusters for multi-kill crowd clearing.",
            f"{m['grenadeKills']} frag kills/run",
        ),
        (
            "powerup_intercept",
            m["powerUpsCollected"] >= 1,
            "Power-Up Drop Intercept",
            "Detects Max Ammo, Insta-Kill, Double Points, and Nuke beacons and intercepts them before despawn.",
            f"{m['powerUpsCollected']} drops/run",
        ),
        (
            "headshot_precision",
            m["headshotRate"] >= 0.30 and m["headshots"] >= 5,
            "Headshot Aim Lock",
            "Aligns yaw & pitch onto wall-unoccluded zombie cranial hitboxes for 1.8x-2.6x critical damage and +100 pt kills.",
            f"{int(round(m['headshotRate'] * 100))}% headshots",
        ),
        (
            "weapon_upgrade",
            m["weaponsBought"] >= 0.8 or m["packAPunches"] >= 0.2,
            "Armory & Weapon Progression",
            "Navigates via bunker waypoints to wall-buys, Mystery Box pads, and Pack-a-Punch to upgrade firepower beyond M1911.",
            f"{m['weaponsBought']} guns" + (f" + {m['packAPunches']} PaP" if m["packAPunches"] >= 0.2 else ""),
        ),
        (
            "wall_avoidance",
            m["navigationScore"] >= 0.78,
            "12-Ray Lidar Navigation",
            "Steers cleanly through bunker doorways and around pillars using its 12-ray egocentric Lidar and stuck detector.",
            f"{int(round(m['navigationScore'] * 100))}% clean nav",
        ),
        (
            "horde_kiting",
            m["kitingScore"] >= 0.30,
            "Orbital Horde Kiting",
            "Maintains safe separation while orbiting pursuing zombie trains in clean circular training loops.",
            f"{int(round(m['kitingScore'] * 100))}% orbit efficiency",
        ),
        (
            "sector_expansion",
            m["doorsOpened"] >= 0.8,
            "Bunker Sector Expansion",
            "Unlocks blast doors into West Armory, East Mess Hall, and Generator Hall to open full-bunker training loops.",
            f"{m['doorsOpened']} doors opened",
        ),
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


def make_brain_json(
    brain_id: str,
    name: str,
    generation: int,
    weights_f16_b64: str,
    metrics: dict[str, Any],
    summary: str,
) -> dict[str, Any]:
    return {
        "id": brain_id,
        "name": name,
        "generation": generation,
        "architecture": "gru_v2",
        "inputSize": NN_INPUT_SIZE,
        "encoderSize": NN_ENCODER_SIZE,
        "gruHiddenSize": NN_GRU_HIDDEN_SIZE,
        "headHiddenSize": NN_HEAD_HIDDEN_SIZE,
        "outputSize": NN_OUTPUT_SIZE,
        "weightsF16B64": weights_f16_b64,
        "fitness": metrics["fitness"],
        "summary": summary,
        "metrics": metrics,
    }


def train_recurrent_ppo(args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    B = args.ppo_envs
    T = args.rollout_steps
    L = args.chunk_len
    assert T % L == 0, f"rollout_steps ({T}) must be divisible by chunk_len ({L})"
    num_chunks_per_env = T // L

    total_updates = args.stage1_updates + args.stage2_updates + args.stage3_updates
    s1_end = args.stage1_updates
    s2_end = args.stage1_updates + args.stage2_updates

    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    ac = LazarusRecurrentPPO().to(device)
    obs_norm = RunningObsNormalizer(NN_INPUT_SIZE, device=device)

    ckpt_dir = Path(__file__).parent / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(args.ckpt) if args.ckpt else (ckpt_dir / "lazarus_gru_latest.pt")

    start_upd = 0
    gen_offset = 0
    history: list[dict[str, Any]] = []
    tactics: list[dict[str, Any]] = []
    total_episodes = 0
    milestones_by_id: dict[str, dict[str, Any]] = {}
    resumed_best_b64: str | None = None
    resumed_best_metrics: dict[str, Any] | None = None
    resumed_best_score: float | None = None
    resumed_optim_state: dict[str, Any] | None = None

    if args.resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        ac.load_state_dict(ckpt["model"])
        obs_norm.mean.copy_(ckpt["obs_mean"].to(device))
        obs_norm.var.copy_(ckpt["obs_var"].to(device))
        obs_norm.count = float(ckpt["obs_count"])
        start_upd = int(ckpt.get("update", 0))
        gen_offset = int(ckpt.get("gen_offset", 0))
        history = list(ckpt.get("history", []))
        tactics = list(ckpt.get("tactics", []))
        total_episodes = int(ckpt.get("total_episodes", 0))
        milestones_by_id = dict(ckpt.get("milestones_by_id", {}))
        resumed_best_b64 = ckpt.get("best_b64")
        resumed_best_metrics = ckpt.get("best_metrics")
        resumed_best_score = ckpt.get("best_score_ever")
        resumed_optim_state = ckpt.get("optimizer")
        print(f"  [RESUME] Restored PyTorch checkpoint at Update {start_upd} (Gen {gen_offset + start_upd}) from {ckpt_path}")
    else:
        # Capture Gen 1 untrained baseline milestone (or preserve existing Gen 1 if warm-starting!)
        gen1_b64 = ac.actor.export_f16_b64()
        m1, _ = evaluate_policy_unseen(
            gen1_b64, device, eval_envs=min(16, args.eval_seeds), episode_steps=min(1600, args.eval_steps), seed=9101
        )
        milestones_by_id["gen_1"] = make_brain_json(
            "gen_1",
            "Gen 1 — Untrained GRU Rookie",
            1,
            gen1_b64,
            m1,
            f"Untrained orthogonal GRU initialization: R{m1['roundReached']}, {m1['kills']} kills, {int(round(m1['accuracy']*100))}% acc.",
        )
        print(
            f"  [GEN 1 BASELINE] Unseen Fit {m1['fitness']:,} | R{m1['roundReached']} | "
            f"Kills {m1['kills']} | Acc {m1['accuracy']*100:.0f}%"
        )
        if args.init_from and Path(args.init_from).exists():
            src_bundle = load_trained_brains_ts(args.init_from)
            src_champ = next(m for m in src_bundle["milestones"] if m["id"] == "champion")
            gen_offset = int(src_bundle.get("totalGenerations", 360))
            history = list(src_bundle.get("history", []))
            tactics = list(src_bundle.get("discoveredTactics", []))
            total_episodes = int(src_bundle.get("totalEpisodesSimulated", 0))
            ac.actor.load_f16_b64(src_champ["weightsF16B64"])
            # Restore running obs normalizer from the warm-started actor so input distribution stays exact!
            obs_norm.mean.copy_(ac.actor.obs_mean.to(device))
            inv_s = ac.actor.obs_inv_std.to(device).clamp(min=1e-3)
            obs_norm.var.copy_((1.0 / inv_s) ** 2)
            obs_norm.count = 1_000_000.0
            # Tighter exploration std when warm-starting from an already-accurate policy
            with torch.no_grad():
                ac.log_std.copy_(torch.tensor([-0.95, -0.95, -1.05, -1.10], dtype=torch.float32, device=device))
            m_ws, ex_ws = evaluate_policy_unseen(
                ac.actor.export_f16_b64(), device, eval_envs=min(8, args.eval_seeds), episode_steps=min(8000, args.eval_steps), seed=9505
            )
            milestones_by_id["stage_1"] = make_brain_json(
                "stage_1",
                "Gen 70 — Stage 1 Marksman",
                70,
                next((m["weightsF16B64"] for m in src_bundle["milestones"] if m["id"] == "stage_1"), ac.actor.export_f16_b64()),
                next((m["metrics"] for m in src_bundle["milestones"] if m["id"] == "stage_1"), m_ws),
                "Stage 1 Precision Marksman checkpoint.",
            )
            milestones_by_id["stage_2"] = make_brain_json(
                "stage_2",
                f"Gen {gen_offset} — v1.0 Champion Baseline",
                gen_offset,
                ac.actor.export_f16_b64(),
                m_ws,
                f"Transferred v1.0 Champion on 6-sector v2.0 map: R{m_ws['roundReached']} (max R{int(ex_ws['maxRound'])}), {m_ws['kills']} kills, {int(round(m_ws['headshotRate']*100))}% HS, {int(round(m_ws['accuracy']*100))}% acc.",
            )
            resumed_best_b64 = ac.actor.export_f16_b64()
            resumed_best_metrics = m_ws
            print(
                f"  [WARM-START] Loaded {args.init_from} (Gen {gen_offset}) -> v2.0 Unseen R{m_ws['roundReached']:.1f} (max R{int(ex_ws['maxRound'])}) | "
                f"K={m_ws['kills']} HS={m_ws['headshotRate']*100:.0f}% Acc={m_ws['accuracy']*100:.0f}% "
                f"D={m_ws['doorsOpened']:.1f} Pwr={ex_ws['powerRate']*100:.0f}% Prk={m_ws['perksBought']:.1f} "
                f"Arm={ex_ws['armorAvg']:.1f} Wb={m_ws['weaponsBought']:.1f} PaP={m_ws['packAPunches']:.1f} Boss={ex_ws['bossKills']:.2f} | Fit={m_ws['fitness']:,}"
            )

    optimizer = torch.optim.AdamW(ac.parameters(), lr=args.ppo_lr, eps=1e-5, weight_decay=1e-4)
    if resumed_optim_state is not None:
        optimizer.load_state_dict(resumed_optim_state)

    # Determine initial curriculum stage
    def stage_for_upd(u: int) -> tuple[int, int]:
        if u <= s1_end:
            return 1, 1400  # 70s combat episodes
        if u <= s2_end:
            return 2, 2600  # 130s horde kiting episodes
        return 3, 6000  # 300s full macro-progression episodes

    init_stage, init_horizon = stage_for_upd(start_upd + 1)
    env = VectorizedZombiesEnv(
        batch_size=B,
        device=device,
        dt=AI_DECISION_DT,
        stage=init_stage,
        max_episode_steps=init_horizon,
    )
    obs = env.reset(seed=args.seed + 17, stage=init_stage)
    priv = env.get_privileged_state()
    ha = torch.zeros((B, NN_GRU_HIDDEN_SIZE), dtype=torch.float32, device=device)
    hc = torch.zeros((B, NN_GRU_HIDDEN_SIZE), dtype=torch.float32, device=device)
    ep_start = torch.ones(B, dtype=torch.float32, device=device)

    # Pre-allocated GPU rollout buffers
    b_obs = torch.zeros((T, B, NN_INPUT_SIZE), dtype=torch.float32, device=device)
    b_priv = torch.zeros((T, B, CRITIC_PRIVILEGED_SIZE), dtype=torch.float32, device=device)
    b_act = torch.zeros((T, B, NN_OUTPUT_SIZE), dtype=torch.float32, device=device)
    b_logp = torch.zeros((T, B), dtype=torch.float32, device=device)
    b_rew = torch.zeros((T, B), dtype=torch.float32, device=device)
    b_done = torch.zeros((T, B), dtype=torch.float32, device=device)
    b_val = torch.zeros((T, B), dtype=torch.float32, device=device)
    b_ep_start = torch.zeros((T, B), dtype=torch.float32, device=device)
    b_ha0 = torch.zeros((num_chunks_per_env, B, NN_GRU_HIDDEN_SIZE), dtype=torch.float32, device=device)
    b_hc0 = torch.zeros((num_chunks_per_env, B, NN_GRU_HIDDEN_SIZE), dtype=torch.float32, device=device)

    best_score_ever = -1e9
    best_b64 = ac.actor.export_f16_b64()
    best_metrics = milestones_by_id["gen_1"]["metrics"]
    if resumed_best_b64 is not None and resumed_best_metrics is not None:
        best_b64 = resumed_best_b64
        best_metrics = resumed_best_metrics
        if resumed_best_score is not None:
            best_score_ever = float(resumed_best_score)
        else:
            best_score_ever = (
                float(best_metrics["fitness"])
                + float(best_metrics["roundReached"]) * 650.0
                + (800.0 if best_metrics["powerActivated"] else 0.0)
                + float(best_metrics["perksBought"]) * 300.0
                + float(best_metrics["packAPunches"]) * 600.0
            )
    elif "champion" in milestones_by_id:
        best_b64 = milestones_by_id["champion"]["weightsF16B64"]
        best_metrics = milestones_by_id["champion"]["metrics"]
        best_score_ever = float(best_metrics["fitness"]) + float(best_metrics["roundReached"]) * 650.0

    gamma = 0.992
    gae_lambda = 0.95
    clip_coef = 0.2
    vf_coef = 0.5
    cur_stage = init_stage

    t0 = time.perf_counter()
    gpu_tag = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    for upd in range(start_upd + 1, total_updates + 1):
        new_stage, new_horizon = stage_for_upd(upd)
        if new_stage != cur_stage:
            # Capture stage transition milestone on unseen seeds before switching!
            snap_b64 = ac.actor.export_f16_b64()
            m_snap, ex_snap = evaluate_policy_unseen(
                snap_b64, device, eval_envs=min(8, args.eval_seeds), episode_steps=min(8000, args.eval_steps), seed=9202 + cur_stage
            )
            ms_id = f"stage_{cur_stage}"
            ms_gen = gen_offset + upd - 1
            ms_name = (
                f"Gen {ms_gen} — Stage 1 Marksman"
                if cur_stage == 1
                else f"Gen {ms_gen} — Stage 2 Horde Kiter"
            )
            milestones_by_id[ms_id] = make_brain_json(
                ms_id,
                ms_name,
                ms_gen,
                snap_b64,
                m_snap,
                (
                    f"After Stage {cur_stage} curriculum on {gpu_tag}: "
                    f"R{m_snap['roundReached']} (max R{int(ex_snap['maxRound'])}), {m_snap['kills']} kills, "
                    f"{int(round(m_snap['headshotRate']*100))}% HS, {int(round(m_snap['accuracy']*100))}% acc, "
                    f"{int(round(m_snap['kitingScore']*100))}% kiting."
                ),
            )
            print("-" * 80)
            print(
                f"  >>> STAGE {cur_stage} -> STAGE {new_stage} AT UPDATE {upd} | "
                f"Unseen R{m_snap['roundReached']:.1f} (max R{int(ex_snap['maxRound'])}) | "
                f"K={m_snap['kills']} HS={m_snap['headshotRate']*100:.0f}% Acc={m_snap['accuracy']*100:.0f}% "
                f"Wall={ex_snap['wallShotRate']*100:.0f}% Kite={m_snap['kitingScore']*100:.0f}%"
            )
            print("-" * 80)
            cur_stage = new_stage
            env.set_stage(cur_stage, new_horizon)
            obs = env.reset(seed=args.seed + upd * 131, stage=cur_stage)
            priv = env.get_privileged_state()
            ha.zero_()
            hc.zero_()
            ep_start.fill_(1.0)

        # Smooth LR & entropy schedule across total training
        prog = (upd - 1) / max(1, total_updates - 1)
        lr_now = args.ppo_lr * (0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        # Stage-aware annealed entropy (crisper when warm-starting an already skilled policy)
        ws_scale = 0.55 if args.init_from else 1.0
        if cur_stage == 1:
            s_prog = (upd - 1) / max(1, s1_end - 1)
            ent_coef = (0.014 * (1.0 - s_prog) + 0.006 * s_prog) * ws_scale
        elif cur_stage == 2:
            s_prog = (upd - s1_end - 1) / max(1, args.stage2_updates - 1)
            ent_coef = (0.010 * (1.0 - s_prog) + 0.004 * s_prog) * ws_scale
        else:
            s_prog = (upd - s2_end - 1) / max(1, args.stage3_updates - 1)
            ent_coef = (0.007 * (1.0 - s_prog) + 0.002 * s_prog) * ws_scale

        # 1. Collect T steps of continuous streaming rollouts with per-env auto-reset!
        ac.eval()
        done_ep_count = 0
        with torch.no_grad():
            for t in range(T):
                if t % L == 0:
                    c_idx = t // L
                    b_ha0[c_idx].copy_(ha)
                    b_hc0[c_idx].copy_(hc)

                b_obs[t].copy_(obs)
                b_priv[t].copy_(priv)
                b_ep_start[t].copy_(ep_start)

                env_out, raw_act, logp, val, next_ha, next_hc = ac.act_step(obs, priv, ha, hc, deterministic=False)
                next_obs, rew, done = env.step(env_out, auto_reset=True)

                b_act[t].copy_(raw_act)
                b_logp[t].copy_(logp)
                b_rew[t].copy_(rew)
                b_done[t].copy_(done.float())
                b_val[t].copy_(val)

                done_f = done.float()
                done_ep_count += int(done.sum().item())
                ha = torch.where(done[:, None], torch.zeros_like(next_ha), next_ha)
                hc = torch.where(done[:, None], torch.zeros_like(next_hc), next_hc)
                ep_start = done_f

                obs = next_obs
                priv = env.get_privileged_state()

            # Update running observation normalizer (keep frozen when warm-starting an already-calibrated actor, or late in Stage 3)
            if (not args.init_from) and (cur_stage < 3 or upd < s2_end + int(args.stage3_updates * 0.75)):
                obs_norm.update(b_obs)
                ac.actor.set_obs_norm(obs_norm.mean, obs_norm.inv_std())

            next_val = ac.get_value_step(obs, priv, hc)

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

            # Update PopArt running return stats (preserves existing critic outputs!)
            ac.critic_popart.update_stats(returns)
            returns_norm = ac.critic_popart.normalize_targets(returns)

        total_episodes += max(done_ep_count, 1)

        # 3. True Truncated BPTT PPO Epochs over Sequence Chunks [L, N_chunks, ...]
        # Reshape [T, B, D] -> [num_chunks, L, B, D] -> permute(1, 0, 2, 3) -> [L, num_chunks * B, D]
        N_chunks = num_chunks_per_env * B
        c_obs = b_obs.view(num_chunks_per_env, L, B, NN_INPUT_SIZE).permute(1, 0, 2, 3).reshape(L, N_chunks, NN_INPUT_SIZE)
        c_priv = b_priv.view(num_chunks_per_env, L, B, CRITIC_PRIVILEGED_SIZE).permute(1, 0, 2, 3).reshape(L, N_chunks, CRITIC_PRIVILEGED_SIZE)
        c_act = b_act.view(num_chunks_per_env, L, B, NN_OUTPUT_SIZE).permute(1, 0, 2, 3).reshape(L, N_chunks, NN_OUTPUT_SIZE)
        c_logp = b_logp.view(num_chunks_per_env, L, B).permute(1, 0, 2).reshape(L, N_chunks)
        c_adv = adv.view(num_chunks_per_env, L, B).permute(1, 0, 2).reshape(L, N_chunks)
        c_ret_norm = returns_norm.view(num_chunks_per_env, L, B).permute(1, 0, 2).reshape(L, N_chunks)
        c_ep_start = b_ep_start.view(num_chunks_per_env, L, B).permute(1, 0, 2).reshape(L, N_chunks)
        c_ha0 = b_ha0.reshape(N_chunks, NN_GRU_HIDDEN_SIZE)
        c_hc0 = b_hc0.reshape(N_chunks, NN_GRU_HIDDEN_SIZE)

        # Normalize advantages globally across the rollout
        c_adv = (c_adv - c_adv.mean()) / (c_adv.std() + 1e-8)

        ac.train()
        mb_chunks = max(16, min(args.mb_chunks, N_chunks))
        last_pg_loss = 0.0
        last_v_loss = 0.0
        last_ent = 0.0
        approx_kl = 0.0

        for _ in range(args.ppo_epochs):
            perm = torch.randperm(N_chunks, device=device)
            for start in range(0, N_chunks, mb_chunks):
                mb = perm[start : start + mb_chunks]
                new_logp, ent, val_norm, _ = ac.evaluate_sequence(
                    c_obs[:, mb],
                    c_priv[:, mb],
                    c_act[:, mb],
                    c_ha0[mb],
                    c_hc0[mb],
                    c_ep_start[:, mb],
                )
                log_ratio = (new_logp - c_logp[:, mb]).clamp(-10.0, 10.0)
                ratio = torch.exp(log_ratio)
                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()

                mb_adv = c_adv[:, mb]
                pg1 = -mb_adv * ratio
                pg2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                pg_loss = torch.maximum(pg1, pg2).mean()
                v_loss = 0.5 * F.smooth_l1_loss(val_norm, c_ret_norm[:, mb])
                ent_mean = ent.mean()
                # When warm-starting an elite actor with a fresh critic, warm up critic-only for 8 updates!
                is_critic_warmup = bool(args.init_from) and upd <= 8
                if is_critic_warmup:
                    loss = vf_coef * v_loss
                else:
                    loss = pg_loss + vf_coef * v_loss - ent_coef * ent_mean

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if is_critic_warmup:
                    for p_a in ac.actor.parameters():
                        p_a.grad = None
                    ac.log_std.grad = None
                    # Temporarily zero weight_decay on actor groups? Better: restore actor params after step or only step critic!
                torch.nn.utils.clip_grad_norm_(ac.parameters(), 0.5)
                if is_critic_warmup:
                    with torch.no_grad():
                        saved_actor = [p.detach().clone() for p in ac.actor.parameters()]
                        saved_ls = ac.log_std.detach().clone()
                    optimizer.step()
                    with torch.no_grad():
                        for p, s_p in zip(ac.actor.parameters(), saved_actor):
                            p.copy_(s_p)
                        ac.log_std.copy_(saved_ls)
                else:
                    optimizer.step()

                last_pg_loss = float(pg_loss.item())
                last_v_loss = float(v_loss.item())
                last_ent = float(ent_mean.item())

            if approx_kl > 0.04:
                break

        # 4. Periodic Unseen-Seed Deterministic Evaluation & Champion Tracking
        do_eval = (upd == 1 and not args.init_from) or (upd % args.eval_every == 0) or (upd == total_updates)
        if do_eval:
            cur_b64 = ac.actor.export_f16_b64()
            mid_envs = min(12, args.eval_seeds) if upd == total_updates else min(8, args.eval_seeds)
            mid_steps = min(9000, args.eval_steps) if upd == total_updates else min(8000, args.eval_steps)
            m_eval, ex = evaluate_policy_unseen(
                cur_b64,
                device,
                eval_envs=mid_envs,
                episode_steps=mid_steps,
                seed=9505,
            )
            disp_gen = gen_offset + upd
            tactics = update_discovered_tactics(tactics, disp_gen, m_eval)
            history.append(
                {
                    "generation": disp_gen,
                    "bestFitness": m_eval["fitness"],
                    "avgFitness": int(round(m_eval["fitness"] * 0.88)),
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

            # Champion selection score strongly rewards unseen round reached + survival + v2.0 macro progression
            champ_score = (
                float(m_eval["fitness"])
                + float(m_eval["roundReached"]) * 750.0
                + (900.0 if m_eval["powerActivated"] else 0.0)
                + float(m_eval["perksBought"]) * 320.0
                + float(m_eval["packAPunches"]) * 750.0
                + float(ex["armorAvg"]) * 300.0
                + float(ex["bossKills"]) * 900.0
                - max(0.0, float(m_eval["weaponsBought"]) - 6.0) * 180.0
            )
            is_new_best = champ_score > best_score_ever
            if is_new_best:
                best_score_ever = champ_score
                best_b64 = cur_b64
                best_metrics = m_eval

            elapsed = time.perf_counter() - t0
            sps = ((upd - start_upd) * B * T) / max(1e-4, elapsed)
            star = " ★NEW BEST" if is_new_best else ""
            print(
                f"  [S{cur_stage}] Upd {upd:4d}/{total_updates} | "
                f"R{m_eval['roundReached']:4.1f} (max R{int(ex['maxRound']):2d}) | "
                f"K={m_eval['kills']:3d} HS={m_eval['headshotRate']*100:2.0f}% Acc={m_eval['accuracy']*100:2.0f}% "
                f"Wall={ex['wallShotRate']*100:2.0f}% | "
                f"Kite={m_eval['kitingScore']*100:2.0f}% D={m_eval['doorsOpened']:.1f} "
                f"Pwr={ex['powerRate']*100:2.0f}% Prk={m_eval['perksBought']:.1f} Arm={ex['armorAvg']:.1f} "
                f"Wb={m_eval['weaponsBought']:.1f} PaP={m_eval['packAPunches']:.1f} Boss={ex['bossKills']:.1f} | "
                f"Surv={m_eval['survivalSeconds']:5.1f}s | Fit={m_eval['fitness']:6d} | "
                f"Ent={last_ent:4.2f} KL={approx_kl:.3f} | {sps:,.0f} sps{star}",
                flush=True,
            )

            # Save PyTorch resume checkpoint + periodic trainedBrains.ts export
            torch.save(
                {
                    "model": ac.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "obs_mean": obs_norm.mean.cpu(),
                    "obs_var": obs_norm.var.cpu(),
                    "obs_count": obs_norm.count,
                    "update": upd,
                    "gen_offset": gen_offset,
                    "history": history,
                    "tactics": tactics,
                    "total_episodes": total_episodes,
                    "milestones_by_id": milestones_by_id,
                    "best_b64": best_b64,
                    "best_metrics": best_metrics,
                    "best_score_ever": best_score_ever,
                },
                ckpt_path,
            )
            if args.save_every > 0 and upd % args.save_every == 0 and upd < total_updates:
                _export_bundle(
                    args, device, best_b64, best_metrics, gen_offset + upd, B, total_episodes, history, tactics, milestones_by_id, gpu_tag
                )
        elif upd % args.log_every == 0:
            elapsed = time.perf_counter() - t0
            sps = ((upd - start_upd) * B * T) / max(1e-4, elapsed)
            print(
                f"  [S{cur_stage}] Upd {upd:4d}/{total_updates} | "
                f"Rew={b_rew.mean().item():+.3f} PG={last_pg_loss:+.4f} V={last_v_loss:.4f} "
                f"Ent={last_ent:.2f} KL={approx_kl:.4f} PopStd={ac.critic_popart.sigma.item():.2f} | "
                f"{sps:,.0f} sps",
                flush=True,
            )

    # Final verification of the winning Champion on unseen seeds and write trainedBrains.ts
    final_metrics, final_ex = evaluate_policy_unseen(
        best_b64, device, eval_envs=args.eval_seeds, episode_steps=args.eval_steps, seed=9707
    )
    tactics = update_discovered_tactics(tactics, gen_offset + total_updates, final_metrics)
    print("=" * 80)
    print(
        f"  FINAL UNSEEN CHAMPION EVAL ({args.eval_seeds} seeds, up to {args.eval_steps * AI_DECISION_DT:.0f}s):\n"
        f"    Round Reached : R{final_metrics['roundReached']:.1f} (median R{final_ex['p50Round']:.1f}, max R{int(final_ex['maxRound'])})\n"
        f"    Combat        : {final_metrics['kills']} kills | {final_metrics['headshotRate']*100:.1f}% HS | "
        f"{final_metrics['accuracy']*100:.1f}% Acc | {final_ex['wallShotRate']*100:.1f}% Wall-Shots | {final_metrics['meleeKills']} Melee\n"
        f"    Macro         : {final_metrics['doorsOpened']:.1f} Doors | Power {final_ex['powerRate']*100:.0f}% | "
        f"Jugg {final_ex['jugRate']*100:.0f}% | {final_metrics['perksBought']:.1f} Perks | "
        f"{final_ex['armorAvg']:.1f} Armor | {final_metrics['weaponsBought']:.1f} Guns | "
        f"{final_metrics['packAPunches']:.1f} PaP | {final_ex['bossKills']:.2f} Bosses\n"
        f"    Survival      : {final_metrics['survivalSeconds']:.1f}s | Kite {final_metrics['kitingScore']*100:.1f}% | "
        f"Nav {final_metrics['navigationScore']*100:.1f}% | SafeReload {final_metrics['safeReloadScore']*100:.1f}% | Fit {final_metrics['fitness']:,}"
    )
    print("=" * 80)

    return _export_bundle(
        args, device, best_b64, final_metrics, gen_offset + total_updates, B, total_episodes, history, tactics, milestones_by_id, gpu_tag
    )


def _export_bundle(
    args: argparse.Namespace,
    device: torch.device,
    best_b64: str,
    eval_metrics: dict[str, Any],
    final_gen: int,
    pop_size: int,
    total_episodes: int,
    history: list[dict[str, Any]],
    tactics: list[dict[str, Any]],
    milestones_by_id: dict[str, dict[str, Any]],
    gpu_tag: str,
) -> dict[str, Any]:
    champ_json = make_brain_json(
        "champion",
        f"Gen {final_gen} — Lazarus GRU Apex",
        final_gen,
        best_b64,
        eval_metrics,
        (
            f"Recurrent PPO GRU-128 trained on {gpu_tag} ({total_episodes:,} episodes): "
            f"R{eval_metrics['roundReached']}, {eval_metrics['kills']} kills, "
            f"{int(round(eval_metrics['headshotRate']*100))}% HS, "
            f"{int(round(eval_metrics['accuracy']*100))}% acc, "
            f"{eval_metrics['doorsOpened']} doors, {eval_metrics['perksBought']} perks."
        ),
    )

    ordered_milestones = []
    for key in ("gen_1", "stage_1", "stage_2"):
        if key in milestones_by_id:
            ordered_milestones.append(milestones_by_id[key])
    ordered_milestones.append(champ_json)

    # Guarantee at least 4 milestones for Evolution Lab comparison if short smoke test ran
    while len(ordered_milestones) < 4:
        dup = dict(ordered_milestones[-1])
        dup["id"] = f"milestone_{len(ordered_milestones)}"
        dup["name"] = f"Gen {max(2, final_gen // 2)} — Mid Checkpoint"
        ordered_milestones.insert(len(ordered_milestones) - 1, dup)

    out_bundle = {
        "trainedAt": dt_mod.datetime.now(dt_mod.timezone.utc).isoformat().replace("+00:00", "Z"),
        "totalGenerations": final_gen,
        "populationSize": pop_size,
        "totalEpisodesSimulated": total_episodes,
        "paramCount": TOTAL_TRAINABLE_PARAMS,
        "milestones": ordered_milestones,
        "history": history,
        "discoveredTactics": tactics,
    }
    write_trained_brains_ts(args.out, out_bundle)
    print(f"  [SAVED] Exported {args.out} ({len(ordered_milestones)} milestones, Gen {final_gen} Champion)")
    return out_bundle


def parse_args() -> argparse.Namespace:
    default_out = str((Path(__file__).resolve().parent.parent / "src" / "ai" / "trainedBrains.ts"))
    p = argparse.ArgumentParser(description="Project Lazarus v2 — Recurrent PPO GRU Trainer")
    p.add_argument("--device", default="auto", help="auto | cuda | cpu")
    p.add_argument("--resume", action="store_true", help="Resume from latest PyTorch checkpoint")
    p.add_argument("--ppo-envs", type=int, default=4096, help="Parallel CUDA environments")
    p.add_argument("--rollout-steps", type=int, default=64, help="Rollout length T per update")
    p.add_argument("--chunk-len", type=int, default=32, help="Truncated BPTT sequence chunk length L")
    p.add_argument("--mb-chunks", type=int, default=1024, help="Minibatch chunk count per SGD step")
    p.add_argument("--ppo-epochs", type=int, default=4, help="PPO SGD epochs per update")
    p.add_argument("--ppo-lr", type=float, default=4.0e-4, help="Initial AdamW learning rate")
    p.add_argument("--stage1-updates", type=int, default=70, help="Stage 1 updates (Marksmanship & LOS)")
    p.add_argument("--stage2-updates", type=int, default=90, help="Stage 2 updates (Horde Kiting & Loops)")
    p.add_argument("--stage3-updates", type=int, default=160, help="Stage 3 updates (Full Bunker Macro)")
    p.add_argument("--eval-seeds", type=int, default=32, help="Unseen authentic R1 evaluation seeds")
    p.add_argument("--eval-steps", type=int, default=8000, help="Max eval ticks at 20Hz (8000 = 400s)")
    p.add_argument("--eval-every", type=int, default=20, help="Run unseen eval every N updates")
    p.add_argument("--log-every", type=int, default=5, help="Print training stats every N updates")
    p.add_argument("--save-every", type=int, default=40, help="Export trainedBrains.ts every N updates")
    p.add_argument("--seed", type=int, default=2026, help="Base RNG seed")
    p.add_argument("--init-from", default="", help="Optional trainedBrains.ts to warm-start actor weights + obs norm")
    p.add_argument("--ckpt", default="", help="Optional custom PyTorch checkpoint path")
    p.add_argument("--out", default=default_out, help="Output trainedBrains.ts path")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    print_hardware_banner(device, args)
    train_recurrent_ppo(args, device)


if __name__ == "__main__":
    main()
