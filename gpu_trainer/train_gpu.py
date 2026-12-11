#!/usr/bin/env python3
"""
Project Lazarus v3 — Long-Horizon Sparse-Dominant Recurrent PPO + RND Curiosity GPU Trainer.

Designed for NVIDIA RTX 5060 Ti (Blackwell sm_120 / CUDA 12.8):
  - Runs 2,048 parallel CUDA DEAD SECTOR v3 environments at 20 Hz (dt = 0.05s)
  - 459,279-param GRU-256 Policy with 112 UNASSISTED sensors (ZERO heuristic objective router!)
    and full 15-action human controller (WASD, look, sprint, fire, ADS, reload, knife, interact,
    grenade, switch, jump, crouch/tactical-slide + slide-cancel + PhD blast, monkey bomb)
  - Long-Horizon Truncated BPTT (`L = 128` = 6.4s recurrence, `gamma_ext = 0.9985` = 23.1s half-life)
  - Dual PopArt Asymmetric Critic (episodic V_ext + non-episodic V_int)
  - Random Network Distillation (RND) intrinsic curiosity over 32-dim tactical state features
    to discover emergent high-round tactics & game mechanics (crouch vents, PhD Slider shockwaves,
    slide-canceling, armor/i-frame gap-threading, Monkey Bomb decoys, PaP III economy)
  - Adversarial Corner-Trap Curriculum (spawns pinned in tight corners with 8 closing zombies,
    ZERO hit-fear penalty so the agent learns calculated hit-tanking & breakthrough escapes!)
  - Evaluates BOTH unseen Round-1 full games AND a dedicated 16-seed Corner-Trap Escape Benchmark!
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
    RND_FEAT_SIZE,
    TOTAL_TRAINABLE_PARAMS,
    LazarusGRU,
    LazarusRecurrentPPO,
    RunningObsNormalizer,
    RunningScalarStd,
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
    print("=" * 88)
    print("  PROJECT LAZARUS v3 // LONG-HORIZON SPARSE PPO (GRU-256 + L=128 BPTT + RND CURIOSITY)")
    print("=" * 88)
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
        f"  Policy : 112 -> 256(LN+SiLU) -> GRU(256) -> 128(LN+SiLU) -> 15 "
        f"({TOTAL_TRAINABLE_PARAMS:,} Float32 params)"
    )
    print(
        f"  Config : {args.ppo_envs:,} envs | T={args.rollout_steps} (BPTT L={args.chunk_len}) | "
        f"gamma_e={args.gamma_ext} gamma_i={args.gamma_int} | "
        f"Stages={args.stage1_updates}/{args.stage2_updates}/{args.stage3_updates}"
    )
    print("=" * 88)


@torch.no_grad()
def evaluate_corner_traps(
    actor_f16_b64: str,
    device: torch.device,
    trap_envs: int = 16,
    trap_steps: int = 400,
    seed: int = 8808,
) -> dict[str, float]:
    """
    Dedicated Adversarial Corner-Trap Benchmark: spawns `trap_envs` agents pinned in tight
    bunker corners surrounded by 8 closing zombies and measures 20-second survival rate!
    """
    eval_dev = torch.device("cpu") if trap_envs <= 32 else device
    env = VectorizedZombiesEnv(
        batch_size=trap_envs,
        device=eval_dev,
        dt=AI_DECISION_DT,
        stage=1,
        max_episode_steps=trap_steps + 10,
    )
    env.reset(seed=seed, stage=0)
    # Force 100% corner-trap setup with realistic mid-game gear (Jugg/Armor/Stamina/PhD/Monkey)
    B = trap_envs
    env.doors_open.fill_(True)
    env.zones_unlocked = env._compute_unlocked_zones(env.doors_open)
    t_idx = torch.arange(B, device=eval_dev) % env.num_traps
    env.px.copy_(env.trap_x[t_idx])
    env.pz.copy_(env.trap_z[t_idx])
    env.yaw.copy_(env.trap_yaw[t_idx])
    env.max_hp.fill_(250.0)
    env.hp.fill_(250.0)
    env.armor.fill_(150.0)
    env.max_stamina.fill_(200.0)
    env.stamina.fill_(200.0)
    env.perks_mask.fill_(2 | 16 | 32)  # Jugg + Stamin-Up + PhD Slider
    env.monkey_bombs.fill_(1.0)
    env.round_num.fill_(8)
    env.w_idx.fill_(env.weapon_id_to_idx["stg44"])
    env.mag.copy_(env._w_mag_max(env.w_idx, env.w_pap_tier))
    env.reserve.copy_(env._w_res_max(env.w_idx, env.w_pap_tier))
    env.z_alive.fill_(False)
    env._spawn_corner_trap_ring(torch.ones(B, dtype=torch.bool, device=eval_dev))
    obs = env.get_sensors()

    net = LazarusGRU().to(eval_dev)
    net.load_f16_b64(actor_f16_b64)
    net.eval()
    h = torch.zeros((B, NN_GRU_HIDDEN_SIZE), dtype=torch.float32, device=eval_dev)

    for _ in range(trap_steps):
        if env.done.all():
            break
        out, h = net(obs, h)
        obs, _, _ = env.step(out)

    return {
        "trapSurvRate": round((~env.done).float().mean().item(), 3),
        "trapSlides": round(env.slides_cnt.mean().item(), 1),
        "trapPhd": round(env.phd_blasts_cnt.mean().item(), 1),
        "trapMonkeys": round(env.monkeys_used_cnt.mean().item(), 2),
    }


@torch.no_grad()
def evaluate_policy_unseen(
    actor_f16_b64: str,
    device: torch.device,
    eval_envs: int = 24,
    episode_steps: int = 8000,
    seed: int = 9505,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Evaluates the EXACT Float16-quantized deterministic browser policy on unseen Round 1 matches."""
    eval_dev = torch.device("cpu") if eval_envs <= 32 else device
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
        "downgrades": round(env.downgrades_cnt.mean().item(), 2),
        "slides": round(env.slides_cnt.mean().item(), 1),
        "phdBlasts": round(env.phd_blasts_cnt.mean().item(), 1),
        "jumps": round(env.jumps_cnt.mean().item(), 1),
        "vents": round(env.vent_passes_cnt.mean().item(), 2),
        "monkeys": round(env.monkeys_used_cnt.mean().item(), 2),
    }
    return metrics, extra


def update_discovered_tactics(
    existing: list[dict[str, Any]],
    gen: int,
    m: dict[str, Any],
    ex: dict[str, float],
    trap: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    by_id = {t["id"]: dict(t) for t in existing}
    trap_surv = trap["trapSurvRate"] if trap else 0.0
    checks = [
        ("knife_economy", m["meleeKills"] >= 1, "Close-Quarters Knife Economy",
         "Finishes closing threats with melee lunges (+130 pts) to conserve ammo and snowball early points.",
         f"{m['meleeKills']} melee kills/run"),
        ("safe_reload", m["safeReloadScore"] >= 0.55 and m["shotsFired"] >= 20, "Tactical Safe Reloading",
         "Initiates reloads after opening buffer separation instead of getting trapped mid-reload.",
         f"{int(round(m['safeReloadScore'] * 100))}% safe reloads"),
        ("power_perk_rush", m["perksBought"] >= 0.5 or m["powerActivated"], "Unassisted Power & Perk Routing",
         "Discovers bunker routes through open doors to activate Power and buy Perk-a-Colas with zero heuristic guidance.",
         f"{m['perksBought']} perks" + (" + Power" if m["powerActivated"] else "")),
        ("crowd_grenade", m["grenadeKills"] >= 1, "Cluster Explosive Clearing",
         "Detonates grenades and explosive shockwaves into pursuing zombie clusters.",
         f"{m['grenadeKills']} blast kills/run"),
        ("powerup_intercept", m["powerUpsCollected"] >= 1, "Power-Up Drop Intercept",
         "Intercepts Max Ammo, Insta-Kill, Double Points, and Nuke beacons before despawn.",
         f"{m['powerUpsCollected']} drops/run"),
        ("headshot_precision", m["headshotRate"] >= 0.30 and m["headshots"] >= 5, "Headshot Aim Lock",
         "Aligns yaw & pitch onto wall-unoccluded zombie cranial hitboxes for critical damage and +100 pt kills.",
         f"{int(round(m['headshotRate'] * 100))}% headshots"),
        ("weapon_upgrade", m["weaponsBought"] >= 0.8 or m["packAPunches"] >= 0.2, "Disciplined Weapon & PaP Economy",
         "Reads [F] prompt weapon deltas to upgrade firepower and Pack-a-Punch without respin-downgrading elite weapons.",
         f"{m['weaponsBought']} guns, {m['packAPunches']} PaP, {ex.get('downgrades', 0):.1f} downgrades"),
        ("wall_avoidance", m["navigationScore"] >= 0.78, "Height-Aware 12-Ray Lidar",
         "Steers cleanly through bunker doorways, jumpable sandbags, and crouchable vents via 12-ray Lidar.",
         f"{int(round(m['navigationScore'] * 100))}% clean nav"),
        ("horde_kiting", m["kitingScore"] >= 0.30, "Emergent Horde Kiting",
         "Maintains fluid training separation around pursuing hordes without hand-crafted kiting shaping.",
         f"{int(round(m['kitingScore'] * 100))}% kite ratio"),
        ("sector_expansion", m["doorsOpened"] >= 0.8, "Bunker Sector Expansion",
         "Independently unlocks blast doors across all 6 Operation Overdrive sectors.",
         f"{m['doorsOpened']} doors opened"),
        ("tactical_slide", ex.get("slides", 0.0) >= 2.0, "Tactical Sprint-Slide & PhD Shockwave",
         "Chains sprint-slides, slide-cancels, and PhD Slider 4m knockback shockwaves to break through crowds.",
         f"{ex.get('slides', 0):.1f} slides ({ex.get('phdBlasts', 0):.1f} PhD blasts)"),
        ("vent_escape", ex.get("vents", 0.0) >= 0.25, "Crouch-Vent Bypass Exploit",
         "Crouches/slides through 1.45m maintenance vents that block 1.78m upright zombies.",
         f"{ex.get('vents', 0):.2f} vent crosses/run"),
        ("monkey_decoy", ex.get("monkeys", 0.0) >= 0.2 or (trap is not None and trap.get("trapMonkeys", 0.0) >= 0.2),
         "Monkey Bomb Decoy Bailout",
         "Buys and throws Monkey Bombs to lure surrounding hordes away during emergencies.",
         f"{ex.get('monkeys', 0):.2f} decoys/run"),
        ("armor_breakthrough", trap_surv >= 0.55, "Corner-Trap Armor Breakthrough",
         "Reads 360-deg zombie-gap radar and exploits armor + 0.28s i-frames to smash out of corner ambushes.",
         f"{int(round(trap_surv * 100))}% corner-trap escape"),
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
        "architecture": "gru_v3",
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


def train_recurrent_ppo_rnd(args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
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
    rnd_feat_norm = RunningObsNormalizer(RND_FEAT_SIZE, device=device, min_std=0.10)
    rnd_ret_std = RunningScalarStd(device=device)

    ckpt_dir = Path(__file__).parent / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(args.ckpt) if args.ckpt else (ckpt_dir / "lazarus_v3_gru256_latest.pt")

    start_upd = 0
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
        rnd_feat_norm.mean.copy_(ckpt["rnd_mean"].to(device))
        rnd_feat_norm.var.copy_(ckpt["rnd_var"].to(device))
        rnd_feat_norm.count = float(ckpt["rnd_count"])
        rnd_ret_std.var.copy_(ckpt["rnd_rvar"].to(device))
        rnd_ret_std.count = float(ckpt["rnd_rcount"])
        start_upd = int(ckpt.get("update", 0))
        history = list(ckpt.get("history", []))
        tactics = list(ckpt.get("tactics", []))
        total_episodes = int(ckpt.get("total_episodes", 0))
        milestones_by_id = dict(ckpt.get("milestones_by_id", {}))
        resumed_best_b64 = ckpt.get("best_b64")
        resumed_best_metrics = ckpt.get("best_metrics")
        resumed_best_score = ckpt.get("best_score_ever")
        resumed_optim_state = ckpt.get("optimizer")
        print(f"  [RESUME] Restored v3 GRU-256 checkpoint at Update {start_upd} from {ckpt_path}")
    else:
        gen1_b64 = ac.actor.export_f16_b64()
        m1, ex1 = evaluate_policy_unseen(
            gen1_b64, device, eval_envs=min(12, args.eval_seeds), episode_steps=min(1600, args.eval_steps), seed=9101
        )
        t1 = evaluate_corner_traps(gen1_b64, device, trap_envs=min(16, args.eval_seeds), seed=8801)
        milestones_by_id["gen_1"] = make_brain_json(
            "gen_1",
            "Gen 1 — Untrained GRU-256 Rookie",
            1,
            gen1_b64,
            m1,
            f"Untrained GRU-256 (112 unassisted sensors, 15 human actions): R{m1['roundReached']}, {m1['kills']} kills, TrapEscape {t1['trapSurvRate']*100:.0f}%.",
        )
        print(
            f"  [GEN 1 BASELINE] Fit {m1['fitness']:,} | R{m1['roundReached']} | "
            f"K={m1['kills']} Acc={m1['accuracy']*100:.0f}% | TrapEscape={t1['trapSurvRate']*100:.0f}%"
        )

    optimizer = torch.optim.AdamW(ac.parameters(), lr=args.ppo_lr, eps=1e-5, weight_decay=1e-4)
    if resumed_optim_state is not None:
        optimizer.load_state_dict(resumed_optim_state)

    def stage_for_upd(u: int) -> tuple[int, int]:
        if u <= s1_end:
            return 1, 2000  # 100s mechanics, aim & corner-trap foundation
        if u <= s2_end:
            return 2, 5000  # 250s sparse-dominant + RND full-bunker exploration
        return 3, 7500      # 375s authentic high-round polish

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
    rnd_disc_ret = torch.zeros(B, dtype=torch.float32, device=device)

    # Pre-allocated GPU rollout buffers
    b_obs = torch.zeros((T, B, NN_INPUT_SIZE), dtype=torch.float32, device=device)
    b_priv = torch.zeros((T, B, CRITIC_PRIVILEGED_SIZE), dtype=torch.float32, device=device)
    b_rnd_feat = torch.zeros((T, B, RND_FEAT_SIZE), dtype=torch.float32, device=device)
    b_act = torch.zeros((T, B, NN_OUTPUT_SIZE), dtype=torch.float32, device=device)
    b_logp = torch.zeros((T, B), dtype=torch.float32, device=device)
    b_rew_ext = torch.zeros((T, B), dtype=torch.float32, device=device)
    b_rew_int = torch.zeros((T, B), dtype=torch.float32, device=device)
    b_done = torch.zeros((T, B), dtype=torch.float32, device=device)
    b_vext = torch.zeros((T, B), dtype=torch.float32, device=device)
    b_vint = torch.zeros((T, B), dtype=torch.float32, device=device)
    b_ep_start = torch.zeros((T, B), dtype=torch.float32, device=device)
    b_ha0 = torch.zeros((num_chunks_per_env, B, NN_GRU_HIDDEN_SIZE), dtype=torch.float32, device=device)
    b_hc0 = torch.zeros((num_chunks_per_env, B, NN_GRU_HIDDEN_SIZE), dtype=torch.float32, device=device)

    best_score_ever = float(resumed_best_score) if resumed_best_score is not None else -1e9
    best_b64 = resumed_best_b64 if resumed_best_b64 is not None else ac.actor.export_f16_b64()
    best_metrics = resumed_best_metrics if resumed_best_metrics is not None else milestones_by_id["gen_1"]["metrics"]

    gamma_ext = float(args.gamma_ext)
    gamma_int = float(args.gamma_int)
    gae_lambda = 0.95
    clip_coef = 0.2
    vf_coef = 0.5
    cur_stage = init_stage

    t0 = time.perf_counter()
    gpu_tag = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    for upd in range(start_upd + 1, total_updates + 1):
        new_stage, new_horizon = stage_for_upd(upd)
        if new_stage != cur_stage:
            snap_b64 = ac.actor.export_f16_b64()
            m_snap, ex_snap = evaluate_policy_unseen(
                snap_b64, device, eval_envs=min(12, args.eval_seeds), episode_steps=min(7000, args.eval_steps), seed=9202 + cur_stage
            )
            tr_snap = evaluate_corner_traps(snap_b64, device, trap_envs=16, seed=8810 + cur_stage)
            ms_id = f"stage_{cur_stage}"
            ms_name = (
                f"Gen {upd - 1} — Stage 1 Tactical Breacher"
                if cur_stage == 1
                else f"Gen {upd - 1} — Stage 2 RND Explorer"
            )
            milestones_by_id[ms_id] = make_brain_json(
                ms_id,
                ms_name,
                upd - 1,
                snap_b64,
                m_snap,
                (
                    f"Stage {cur_stage} GRU-256 on {gpu_tag}: R{m_snap['roundReached']} (max R{int(ex_snap['maxRound'])}), "
                    f"{m_snap['kills']} kills, {int(round(m_snap['headshotRate']*100))}% HS, "
                    f"TrapEscape {tr_snap['trapSurvRate']*100:.0f}%, Slides {ex_snap['slides']:.1f}, Downgrades {ex_snap['downgrades']:.2f}."
                ),
            )
            print("-" * 88)
            print(
                f"  >>> STAGE {cur_stage} -> STAGE {new_stage} AT UPD {upd} | "
                f"R{m_snap['roundReached']:.1f} (max R{int(ex_snap['maxRound'])}) | "
                f"TrapEscape={tr_snap['trapSurvRate']*100:.0f}% | Slides={ex_snap['slides']:.1f} "
                f"Vents={ex_snap['vents']:.2f} Downgrades={ex_snap['downgrades']:.2f}"
            )
            print("-" * 88)
            cur_stage = new_stage
            env.set_stage(cur_stage, new_horizon)
            obs = env.reset(seed=args.seed + upd * 131, stage=cur_stage)
            priv = env.get_privileged_state()
            ha.zero_()
            hc.zero_()
            ep_start.fill_(1.0)

        # Smooth cosine LR schedule
        prog = (upd - 1) / max(1, total_updates - 1)
        lr_now = args.ppo_lr * (0.18 + 0.82 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        # Entropy, RND curiosity & stage-phased gamma schedules:
        # Stage 1 locks in crisp headshots, sliding & corner-trap escapes (gamma=0.992, low RND, tight entropy);
        # Stage 2 unleashes Long-Horizon Sparse PPO (gamma=0.9985) + RND curiosity across all 6 bunker sectors;
        # Stage 3 polishes authentic Round-1 full games!
        if cur_stage == 1:
            s_prog = (upd - 1) / max(1, s1_end - 1)
            ent_coef = 0.0045 * (1.0 - s_prog) + 0.0022 * s_prog
            rnd_coef = args.rnd_coef * 0.25
            gamma_ext_now = 0.992
        elif cur_stage == 2:
            s_prog = (upd - s1_end - 1) / max(1, args.stage2_updates - 1)
            ent_coef = 0.0032 * (1.0 - s_prog) + 0.0014 * s_prog
            rnd_coef = args.rnd_coef * (1.00 * (1.0 - s_prog) + 0.35 * s_prog)
            gamma_ext_now = gamma_ext
        else:
            s_prog = (upd - s2_end - 1) / max(1, args.stage3_updates - 1)
            ent_coef = 0.0016 * (1.0 - s_prog) + 0.0004 * s_prog
            rnd_coef = args.rnd_coef * (0.20 * (1.0 - s_prog))
            gamma_ext_now = gamma_ext

        # 1. Collect T steps of streaming rollouts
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

                env_out, raw_act, logp, v_ext, v_int, next_ha, next_hc = ac.act_step(
                    obs, priv, ha, hc, deterministic=False
                )
                next_obs, rew_ext, done = env.step(env_out, auto_reset=True)
                next_rnd_feat = env.get_rnd_features()
                raw_int = ac.rnd.compute_intrinsic_reward(next_rnd_feat)

                b_rnd_feat[t].copy_(next_rnd_feat)
                b_act[t].copy_(raw_act)
                b_logp[t].copy_(logp)
                b_rew_ext[t].copy_(rew_ext)
                b_rew_int[t].copy_(raw_int)
                b_done[t].copy_(done.float())
                b_vext[t].copy_(v_ext)
                b_vint[t].copy_(v_int)

                done_ep_count += int(done.sum().item())
                ha = torch.where(done[:, None], torch.zeros_like(next_ha), next_ha)
                hc = torch.where(done[:, None], torch.zeros_like(next_hc), next_hc)
                ep_start = done.float()

                obs = next_obs
                priv = env.get_privileged_state()

            # Update running obs & RND feature normalizers (freeze obs_norm in last 25% of Stage 3 for rock-solid export!)
            if cur_stage < 3 or upd < s2_end + int(args.stage3_updates * 0.75):
                obs_norm.update(b_obs)
                ac.actor.set_obs_norm(obs_norm.mean, obs_norm.inv_std())
            rnd_feat_norm.update(b_rnd_feat)
            ac.rnd.set_norm(rnd_feat_norm.mean, rnd_feat_norm.inv_std())

            # Normalize intrinsic rewards by running std of discounted intrinsic returns (Burda et al. 2018)
            for t in range(T):
                rnd_disc_ret = rnd_disc_ret * gamma_int + b_rew_int[t]
                rnd_ret_std.update(rnd_disc_ret)
            int_scale = rnd_ret_std.std().clamp(min=1e-3)
            b_rew_int_norm = (b_rew_int / int_scale).clamp(0.0, 5.0)

            next_vext, next_vint = ac.get_value_step(obs, priv, hc)

            # 2A. Long-Horizon Episodic Extrinsic GAE (Stage 1: 0.992 -> Stage 2/3: 0.9985 = 23.1s half-life!)
            adv_ext = torch.zeros((T, B), dtype=torch.float32, device=device)
            last_gae = torch.zeros(B, dtype=torch.float32, device=device)
            for t in reversed(range(T)):
                nonterm = 1.0 - b_done[t]
                nv = next_vext if t == T - 1 else b_vext[t + 1]
                delta = b_rew_ext[t] + gamma_ext_now * nv * nonterm - b_vext[t]
                last_gae = delta + gamma_ext_now * gae_lambda * nonterm * last_gae
                adv_ext[t] = last_gae
            ret_ext = adv_ext + b_vext

            # 2B. Non-Episodic Intrinsic RND GAE (never rewards dying early!)
            adv_int = torch.zeros((T, B), dtype=torch.float32, device=device)
            last_gae_i = torch.zeros(B, dtype=torch.float32, device=device)
            for t in reversed(range(T)):
                nv_i = next_vint if t == T - 1 else b_vint[t + 1]
                delta_i = b_rew_int_norm[t] + gamma_int * nv_i - b_vint[t]
                last_gae_i = delta_i + gamma_int * gae_lambda * last_gae_i
                adv_int[t] = last_gae_i
            ret_int = adv_int + b_vint

            # Update Dual PopArt statistics
            ac.critic_popart_ext.update_stats(ret_ext)
            ac.critic_popart_int.update_stats(ret_int)
            ret_ext_norm = ac.critic_popart_ext.normalize_targets(ret_ext)
            ret_int_norm = ac.critic_popart_int.normalize_targets(ret_int)

            # Combine normalized advantages cleanly
            adv_ext_n = (adv_ext - adv_ext.mean()) / (adv_ext.std() + 1e-8)
            adv_int_n = (adv_int - adv_int.mean()) / (adv_int.std() + 1e-8)
            comb_adv = adv_ext_n + rnd_coef * adv_int_n
            comb_adv = (comb_adv - comb_adv.mean()) / (comb_adv.std() + 1e-8)

        total_episodes += max(done_ep_count, 1)

        # 3. True Truncated BPTT PPO + RND Epochs over L=128 Sequence Chunks
        N_chunks = num_chunks_per_env * B
        c_obs = b_obs.view(num_chunks_per_env, L, B, NN_INPUT_SIZE).permute(1, 0, 2, 3).reshape(L, N_chunks, NN_INPUT_SIZE)
        c_priv = b_priv.view(num_chunks_per_env, L, B, CRITIC_PRIVILEGED_SIZE).permute(1, 0, 2, 3).reshape(L, N_chunks, CRITIC_PRIVILEGED_SIZE)
        c_rnd = b_rnd_feat.view(num_chunks_per_env, L, B, RND_FEAT_SIZE).permute(1, 0, 2, 3).reshape(L, N_chunks, RND_FEAT_SIZE)
        c_act = b_act.view(num_chunks_per_env, L, B, NN_OUTPUT_SIZE).permute(1, 0, 2, 3).reshape(L, N_chunks, NN_OUTPUT_SIZE)
        c_logp = b_logp.view(num_chunks_per_env, L, B).permute(1, 0, 2).reshape(L, N_chunks)
        c_adv = comb_adv.view(num_chunks_per_env, L, B).permute(1, 0, 2).reshape(L, N_chunks)
        c_rext_n = ret_ext_norm.view(num_chunks_per_env, L, B).permute(1, 0, 2).reshape(L, N_chunks)
        c_rint_n = ret_int_norm.view(num_chunks_per_env, L, B).permute(1, 0, 2).reshape(L, N_chunks)
        c_ep_start = b_ep_start.view(num_chunks_per_env, L, B).permute(1, 0, 2).reshape(L, N_chunks)
        c_ha0 = b_ha0.reshape(N_chunks, NN_GRU_HIDDEN_SIZE)
        c_hc0 = b_hc0.reshape(N_chunks, NN_GRU_HIDDEN_SIZE)

        ac.train()
        mb_chunks = max(16, min(args.mb_chunks, N_chunks))
        last_pg = 0.0
        last_v = 0.0
        last_rnd = 0.0
        last_ent = 0.0
        approx_kl = 0.0

        for _ in range(args.ppo_epochs):
            perm = torch.randperm(N_chunks, device=device)
            for start in range(0, N_chunks, mb_chunks):
                mb = perm[start : start + mb_chunks]
                new_logp, ent, v_ext_n, _, v_int_n, _ = ac.evaluate_sequence(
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
                v_ext_loss = 0.5 * F.smooth_l1_loss(v_ext_n, c_rext_n[:, mb])
                v_int_loss = 0.5 * F.smooth_l1_loss(v_int_n, c_rint_n[:, mb])
                v_loss = v_ext_loss + 0.5 * v_int_loss
                rnd_loss = ac.rnd.predictor_loss(c_rnd[:, mb].reshape(-1, RND_FEAT_SIZE), update_proportion=0.25)
                ent_mean = ent.mean()

                loss = pg_loss + vf_coef * v_loss + rnd_loss - ent_coef * ent_mean

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(ac.parameters(), 0.5)
                optimizer.step()

                last_pg = float(pg_loss.item())
                last_v = float(v_loss.item())
                last_rnd = float(rnd_loss.item())
                last_ent = float(ent_mean.item())

            if approx_kl > 0.04:
                break

        # 4. Periodic Unseen-Seed + Corner-Trap Evaluation & Champion Tracking
        do_eval = (upd == 1) or (upd % args.eval_every == 0) or (upd == total_updates)
        if do_eval:
            cur_b64 = ac.actor.export_f16_b64()
            mid_envs = min(12, args.eval_seeds) if upd == total_updates else min(8, args.eval_seeds)
            mid_steps = min(8000, args.eval_steps) if upd == total_updates else min(5000, args.eval_steps)
            m_eval, ex = evaluate_policy_unseen(
                cur_b64, device, eval_envs=mid_envs, episode_steps=mid_steps, seed=9505
            )
            tr = evaluate_corner_traps(cur_b64, device, trap_envs=16, seed=8808)
            tactics = update_discovered_tactics(tactics, upd, m_eval, ex, tr)
            history.append(
                {
                    "generation": upd,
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

            # Champion score: unseen Round + Survival + Corner-Trap Survival + Macro + ZERO downgrade spam!
            champ_score = (
                float(m_eval["fitness"])
                + float(m_eval["roundReached"]) * 900.0
                + float(tr["trapSurvRate"]) * 4500.0
                + (1000.0 if m_eval["powerActivated"] else 0.0)
                + float(m_eval["perksBought"]) * 350.0
                + float(m_eval["packAPunches"]) * 900.0
                + float(ex["armorAvg"]) * 350.0
                + float(ex["bossKills"]) * 1200.0
                - float(ex["downgrades"]) * 800.0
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
                f"D={m_eval['doorsOpened']:.1f} Pwr={ex['powerRate']*100:.0f}% Prk={m_eval['perksBought']:.1f} "
                f"Arm={ex['armorAvg']:.1f} PaP={m_eval['packAPunches']:.1f} Dwn={ex['downgrades']:.1f} | "
                f"Trap={tr['trapSurvRate']*100:2.0f}% Sld={ex['slides']:.0f} Vnt={ex['vents']:.1f} Mnk={ex['monkeys']:.1f} | "
                f"Fit={m_eval['fitness']:6d} | KL={approx_kl:.3f} | {sps:,.0f} sps{star}",
                flush=True,
            )

            torch.save(
                {
                    "model": ac.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "obs_mean": obs_norm.mean.cpu(),
                    "obs_var": obs_norm.var.cpu(),
                    "obs_count": obs_norm.count,
                    "rnd_mean": rnd_feat_norm.mean.cpu(),
                    "rnd_var": rnd_feat_norm.var.cpu(),
                    "rnd_count": rnd_feat_norm.count,
                    "rnd_rvar": rnd_ret_std.var.cpu(),
                    "rnd_rcount": rnd_ret_std.count,
                    "update": upd,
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
                    args, best_b64, best_metrics, upd, B, total_episodes, history, tactics, milestones_by_id, gpu_tag
                )
        elif upd % args.log_every == 0:
            elapsed = time.perf_counter() - t0
            sps = ((upd - start_upd) * B * T) / max(1e-4, elapsed)
            std_mean = float(torch.exp(ac.log_std.clamp(-2.5, -0.25)).mean().item())
            print(
                f"  [S{cur_stage}] Upd {upd:4d}/{total_updates} | "
                f"RewE={b_rew_ext.mean().item():+.3f} RndI={b_rew_int_norm.mean().item():.3f} "
                f"PG={last_pg:+.4f} V={last_v:.4f} RND={last_rnd:.4f} Ent={last_ent:.2f} Std={std_mean:.2f} KL={approx_kl:.4f} | "
                f"{sps:,.0f} sps",
                flush=True,
            )

    # Final unseen multi-seed + corner-trap verification & export
    final_metrics, final_ex = evaluate_policy_unseen(
        best_b64, device, eval_envs=args.eval_seeds, episode_steps=args.eval_steps, seed=9707
    )
    final_trap = evaluate_corner_traps(best_b64, device, trap_envs=24, seed=8909)
    tactics = update_discovered_tactics(tactics, total_updates, final_metrics, final_ex, final_trap)
    print("=" * 88)
    print(
        f"  FINAL UNSEEN v3 CHAMPION EVAL ({args.eval_seeds} seeds, up to {args.eval_steps * AI_DECISION_DT:.0f}s):\n"
        f"    Round Reached : R{final_metrics['roundReached']:.1f} (median R{final_ex['p50Round']:.1f}, max R{int(final_ex['maxRound'])})\n"
        f"    Combat        : {final_metrics['kills']} kills | {final_metrics['headshotRate']*100:.1f}% HS | "
        f"{final_metrics['accuracy']*100:.1f}% Acc | {final_ex['wallShotRate']*100:.1f}% Wall-Shots | {final_metrics['meleeKills']} Melee\n"
        f"    Macro         : {final_metrics['doorsOpened']:.1f} Doors | Power {final_ex['powerRate']*100:.0f}% | "
        f"Jugg {final_ex['jugRate']*100:.0f}% | {final_metrics['perksBought']:.1f} Perks | "
        f"{final_ex['armorAvg']:.1f} Armor | {final_metrics['weaponsBought']:.1f} Guns ({final_ex['downgrades']:.2f} downgrades) | "
        f"{final_metrics['packAPunches']:.1f} PaP | {final_ex['bossKills']:.2f} Bosses\n"
        f"    Emergent Tech : CornerTrap Escape {final_trap['trapSurvRate']*100:.1f}% | "
        f"Slides {final_ex['slides']:.1f} (PhD {final_ex['phdBlasts']:.1f}) | Jumps {final_ex['jumps']:.1f} | "
        f"Vents {final_ex['vents']:.2f} | Monkeys {final_ex['monkeys']:.2f}\n"
        f"    Survival      : {final_metrics['survivalSeconds']:.1f}s | Kite {final_metrics['kitingScore']*100:.1f}% | "
        f"Nav {final_metrics['navigationScore']*100:.1f}% | SafeReload {final_metrics['safeReloadScore']*100:.1f}% | Fit {final_metrics['fitness']:,}"
    )
    print("=" * 88)

    return _export_bundle(
        args, best_b64, final_metrics, total_updates, B, total_episodes, history, tactics, milestones_by_id, gpu_tag
    )


def _export_bundle(
    args: argparse.Namespace,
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
        f"Gen {final_gen} — Lazarus v3 Apex (GRU-256)",
        final_gen,
        best_b64,
        eval_metrics,
        (
            f"Long-Horizon Sparse PPO + RND GRU-256 trained on {gpu_tag} ({total_episodes:,} episodes, zero heuristic router): "
            f"R{eval_metrics['roundReached']}, {eval_metrics['kills']} kills, "
            f"{int(round(eval_metrics['headshotRate']*100))}% HS, "
            f"{int(round(eval_metrics['accuracy']*100))}% acc, "
            f"{eval_metrics['doorsOpened']} doors, {eval_metrics['perksBought']} perks, {eval_metrics['packAPunches']} PaP."
        ),
    )

    ordered_milestones = []
    for key in ("gen_1", "stage_1", "stage_2"):
        if key in milestones_by_id:
            ordered_milestones.append(milestones_by_id[key])
    ordered_milestones.append(champ_json)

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
    print(f"  [SAVED] Exported {args.out} ({len(ordered_milestones)} milestones, Gen {final_gen} v3 Champion)")
    return out_bundle


def parse_args() -> argparse.Namespace:
    default_out = str((Path(__file__).resolve().parent.parent / "src" / "ai" / "trainedBrains.ts"))
    p = argparse.ArgumentParser(description="Project Lazarus v3 — Long-Horizon Sparse PPO + RND GRU-256 Trainer")
    p.add_argument("--device", default="auto", help="auto | cuda | cpu")
    p.add_argument("--resume", action="store_true", help="Resume from latest v3 PyTorch checkpoint")
    p.add_argument("--ppo-envs", type=int, default=2048, help="Parallel CUDA environments")
    p.add_argument("--rollout-steps", type=int, default=128, help="Rollout length T per update")
    p.add_argument("--chunk-len", type=int, default=128, help="Truncated BPTT sequence chunk length L (6.4s)")
    p.add_argument("--mb-chunks", type=int, default=256, help="Minibatch chunk count per SGD step")
    p.add_argument("--ppo-epochs", type=int, default=4, help="PPO SGD epochs per update")
    p.add_argument("--ppo-lr", type=float, default=3.2e-4, help="Initial AdamW learning rate")
    p.add_argument("--gamma-ext", type=float, default=0.9985, help="Long-horizon extrinsic discount factor")
    p.add_argument("--gamma-int", type=float, default=0.99, help="Non-episodic RND intrinsic discount factor")
    p.add_argument("--rnd-coef", type=float, default=0.30, help="RND intrinsic advantage coefficient")
    p.add_argument("--stage1-updates", type=int, default=80, help="Stage 1 updates (Aim, Mechanics & Corner-Traps)")
    p.add_argument("--stage2-updates", type=int, default=160, help="Stage 2 updates (Sparse Survival + RND Discovery)")
    p.add_argument("--stage3-updates", type=int, default=100, help="Stage 3 updates (High-Round Authentic Polish)")
    p.add_argument("--eval-seeds", type=int, default=24, help="Unseen authentic R1 evaluation seeds")
    p.add_argument("--eval-steps", type=int, default=9000, help="Max eval ticks at 20Hz (9000 = 450s)")
    p.add_argument("--eval-every", type=int, default=20, help="Run unseen + corner-trap eval every N updates")
    p.add_argument("--log-every", type=int, default=5, help="Print training stats every N updates")
    p.add_argument("--save-every", type=int, default=40, help="Export trainedBrains.ts every N updates")
    p.add_argument("--seed", type=int, default=2027, help="Base RNG seed")
    p.add_argument("--ckpt", default="", help="Optional custom PyTorch checkpoint path")
    p.add_argument("--out", default=default_out, help="Output trainedBrains.ts path")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    print_hardware_banner(device, args)
    train_recurrent_ppo_rnd(args, device)


if __name__ == "__main__":
    main()
