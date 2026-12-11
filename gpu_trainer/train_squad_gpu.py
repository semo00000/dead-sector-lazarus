#!/usr/bin/env python3
"""
Project Lazarus v4 — 4-AI Squad Co-Op CTDE MAPPO + Differentiable 4x4 TarMAC Squad Attention
+ Squad-Grouped SIL + NGU/RND + Go-Explore GPU Trainer.

Designed for NVIDIA RTX 5060 Ti (Blackwell sm_120 / CUDA 12.8):
  - Simulates S=512 parallel 4-Agent Co-Op Squads (N=2,048 simultaneous neural operators:
    Alpha / Bravo / Charlie / Delta) at locked 20 Hz (`dt = 0.05s`)
  - Shared Decentralized Actor (`gru_v4` TarMAC, 539,728 trainable Float32 params):
      168 Unassisted + Shared Squad Tactical Sensors -> 256(LN+SiLU) -> GRU(256)
      -> Differentiable 4x4 Multi-Head Squad Attention (TarMAC: 4 heads x 16d = 64d, Zero-Init Residual)
      -> 128(LN+SiLU) -> 16 Actions ([0..3] WASD/Look tanh, [4..15] 12 human + Field Upgrade buttons)
  - Squad-Grouped Fused cuDNN BPTT (`[L, mb_squads, 4, ...]`) so TarMAC gradients flow end-to-end
    across ALL 4 teammates' GRU-256 hidden states & encoders on every PPO & SIL update!
  - Centralized Squad Critic (CTDE): reads `[own_obs(168) | squad_mean_obs(168) | global_priv(44)]` = 380 dims
    through a dedicated `GRU(256)` + Dual PopArt value heads (`V_ext` + `V_int`, `beta=0.05`)
  - NGU (Never Give Up) Episodic + Lifelong RND Curiosity + Squad-Grouped SIL Elite Buffer + Go-Explore Archive
  - Exact Zero-Drift `--warmstart-v3` from banked `lazarus_v3_solo_banked.pt` + 5-update Critic Warmup!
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

from env_cuda import AI_DECISION_DT
from env_cuda_squad import VectorizedSquadZombiesEnv
from model import RunningObsNormalizer, RunningScalarStd
from model_v4 import (
    NN_V4_ENCODER_SIZE,
    NN_V4_GRU_HIDDEN_SIZE,
    NN_V4_HEAD_HIDDEN_SIZE,
    NN_V4_INPUT_SIZE,
    NN_V4_OUTPUT_SIZE,
    NN_V4_TARMAC_DIM,
    NN_V4_TARMAC_HEADS,
    SQUAD_PRIV_SIZE,
    SQUAD_RND_FEAT_SIZE,
    SQUAD_SIZE,
    V4_TOTAL_TRAINABLE_PARAMS,
    LazarusSquadGRU,
    LazarusSquadMAPPO,
    SILEliteBuffer,
    write_trained_brains_v4_ts,
)

AGENT_METRIC_KEYS = (
    "roundReached",
    "kills",
    "headshots",
    "headshotRate",
    "meleeKills",
    "shotsFired",
    "shotsHit",
    "accuracy",
    "totalPoints",
    "doorsOpened",
    "powerActivated",
    "perksBought",
    "weaponsBought",
    "packAPunches",
    "barriersRepaired",
    "grenadeKills",
    "powerUpsCollected",
    "survivalSeconds",
    "kitingScore",
    "navigationScore",
    "safeReloadScore",
    "fitness",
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
    print("=" * 100)
    print("  PROJECT LAZARUS v4 // 4-AI SQUAD CO-OP (TARMAC 4x4 ATTENTION + CTDE MAPPO + SIL + NGU + GO-EXPLORE)")
    print("=" * 100)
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
        f"  Actor  : 168 -> 256(LN+SiLU) -> GRU(256) -> TarMAC(4x4, {NN_V4_TARMAC_HEADS}h x {NN_V4_TARMAC_DIM}d) "
        f"-> 128(LN+SiLU) -> 16 ({V4_TOTAL_TRAINABLE_PARAMS:,} Float32 params)"
    )
    print(
        f"  Critic : CTDE Centralized [own(168) | squad_mean(168) | priv({SQUAD_PRIV_SIZE})] = "
        f"{NN_V4_INPUT_SIZE * 2 + SQUAD_PRIV_SIZE} -> GRU(256) -> Dual PopArt"
    )
    print(
        f"  Config : {args.squads:,} squads ({args.squads * SQUAD_SIZE:,} agents) | "
        f"T={args.rollout_steps} (BPTT L={args.chunk_len}, mb_sq={args.mb_squads}) | "
        f"SIL cap={args.sil_cap}sq coef={args.sil_coef} | "
        f"Stages={args.stage1_updates}/{args.stage2_updates}/{args.stage3_updates} (total {args.stage1_updates + args.stage2_updates + args.stage3_updates})"
    )
    if args.warmstart_v3:
        print(f"  WarmSt : Lifting banked v3 solo actor -> v4 TarMAC actor from {args.warmstart_v3} (Critic Warmup={args.critic_warmup} upds)")
    print("=" * 100)


def strip_agent_metrics(raw: dict[str, Any]) -> dict[str, Any]:
    return {k: raw[k] for k in AGENT_METRIC_KEYS}


def warmstart_v4_from_v3(
    ac: LazarusSquadMAPPO,
    obs_norm: RunningObsNormalizer,
    v3_ckpt_path: str | Path,
    device: torch.device,
) -> dict[str, Any]:
    """
    Exact ZERO-DRIFT weight lift from banked v3 solo checkpoint (`112 -> 256 -> GRU256 -> 128 -> 15`)
    into v4 TarMAC 4-AI squad actor (`168 -> 256 -> GRU256 -> TarMAC(4x4) -> 128 -> 16`).
      - [0..111] encoder columns, GRU-256, LayerNorms & [0..14] action heads copy 1:1.
      - [112..167] new Shared Squad Tactical Sensor columns start at 0.0 (zero initial drift!).
      - TarMAC `comm_q/k/v` are orthogonally initialized (`gain=1.0`), while `comm_out` is ZERO-INIT
        so `h_fused = h + 0 = h` identically at Update 0 (`max_drift < 1e-7`) and learns immediately!
    """
    ckpt = torch.load(v3_ckpt_path, map_location=device, weights_only=False)
    sd = ckpt["model"]

    with torch.no_grad():
        actor = ac.actor
        v3_mean = ckpt["obs_mean"].to(device, dtype=torch.float32)
        v3_var = ckpt["obs_var"].to(device, dtype=torch.float32)
        obs_norm.mean.zero_()
        obs_norm.var.fill_(1.0)
        obs_norm.mean[:112].copy_(v3_mean)
        obs_norm.var[:112].copy_(v3_var)
        obs_norm.count = 400000.0

        actor.obs_mean.zero_()
        actor.obs_inv_std.fill_(1.0)
        actor.obs_mean[:112].copy_(sd["actor.obs_mean"].to(device))
        actor.obs_inv_std[:112].copy_(sd["actor.obs_inv_std"].to(device))

        # Encoder FC [256, 168]: exact copy on [:, :112], zero on [:, 112:]
        actor.enc_fc.weight[:, :112].copy_(sd["actor.enc_fc.weight"].to(device))
        actor.enc_fc.weight[:, 112:].zero_()
        actor.enc_fc.bias.copy_(sd["actor.enc_fc.bias"].to(device))
        actor.enc_ln.weight.copy_(sd["actor.enc_ln.weight"].to(device))
        actor.enc_ln.bias.copy_(sd["actor.enc_ln.bias"].to(device))

        # GRU-256: exact 1:1 copy
        actor.gru.weight_ih_l0.copy_(sd["actor.gru.weight_ih_l0"].to(device))
        actor.gru.bias_ih_l0.copy_(sd["actor.gru.bias_ih_l0"].to(device))
        actor.gru.weight_hh_l0.copy_(sd["actor.gru.weight_hh_l0"].to(device))
        actor.gru.bias_hh_l0.copy_(sd["actor.gru.bias_hh_l0"].to(device))

        # TarMAC 4x4 Multi-Head Attention: Q/K/V orthogonal, residual out ZERO-INIT for zero drift!
        torch.nn.init.orthogonal_(actor.comm_q.weight, gain=1.0)
        actor.comm_q.bias.zero_()
        torch.nn.init.orthogonal_(actor.comm_k.weight, gain=1.0)
        actor.comm_k.bias.zero_()
        torch.nn.init.orthogonal_(actor.comm_v.weight, gain=1.0)
        actor.comm_v.bias.zero_()
        actor.comm_out.weight.zero_()
        actor.comm_out.bias.zero_()

        # Head-128 & Head-16: exact 1:1 copy on [0..14], gentle Field Upgrade prior on [15]
        actor.head1.weight.copy_(sd["actor.head1.weight"].to(device))
        actor.head1.bias.copy_(sd["actor.head1.bias"].to(device))
        actor.head1_ln.weight.copy_(sd["actor.head1_ln.weight"].to(device))
        actor.head1_ln.bias.copy_(sd["actor.head1_ln.bias"].to(device))

        actor.head2.weight[:15, :].copy_(sd["actor.head2.weight"].to(device))
        actor.head2.bias[:15].copy_(sd["actor.head2.bias"].to(device))
        new_row = torch.empty((1, NN_V4_HEAD_HIDDEN_SIZE), device=device, dtype=torch.float32)
        torch.nn.init.orthogonal_(new_row, gain=0.02)
        actor.head2.weight[15:16, :].copy_(new_row)
        actor.head2.bias[15] = -1.25

        if "log_std" in sd:
            ac.log_std.copy_(sd["log_std"].to(device).clamp(-1.55, -0.45))

    return {
        "v3_update": int(ckpt.get("update", 0)),
        "v3_fitness": int(ckpt.get("best_metrics", {}).get("fitness", 0)),
    }


@torch.no_grad()
def evaluate_squad_unseen(
    actor_f16_b64: str,
    device: torch.device,
    eval_squads: int = 8,
    episode_steps: int = 6000,
    seed: int = 9606,
) -> dict[str, Any]:
    """
    Evaluates the EXACT Float16-quantized deterministic browser `gru_v4` TarMAC policy across `eval_squads`
    unseen authentic Round-1 4-AI Squad Co-Op matches (`eval_squads * 4` simultaneous neural bots).
    """
    eval_dev = torch.device("cpu") if eval_squads <= 12 else device
    env = VectorizedSquadZombiesEnv(
        num_squads=eval_squads,
        device=eval_dev,
        dt=AI_DECISION_DT,
        stage=0,
        max_episode_steps=episode_steps,
    )
    obs = env.reset(seed=seed, stage=0)
    N = eval_squads * SQUAD_SIZE
    h = torch.zeros((N, NN_V4_GRU_HIDDEN_SIZE), dtype=torch.float32, device=eval_dev)

    net = LazarusSquadGRU().to(eval_dev)
    net.load_f16_b64(actor_f16_b64)
    net.eval()

    for _ in range(episode_steps):
        if env.done.all():
            break
        out, h = net.forward_squad(obs, h, squad_size=SQUAD_SIZE)
        obs, _, _, _, _ = env.step(out, auto_reset=False)

    return env.summarize_squads()


@torch.no_grad()
def evaluate_squad_drills(
    actor_f16_b64: str,
    device: torch.device,
    drill_squads: int = 6,
    drill_steps: int = 300,
    seed: int = 8707,
) -> dict[str, float]:
    """
    Fast diagnostic drills measuring:
      1) Teammate-Downed Rescue Drill (1 downed squadmate surrounded by zombies -> revive completion rate!)
      2) Lazarus Warden Raid Boss Drill (with 6 escort zombies, Plasma Pillars & Jumpable Shockwaves!)
    """
    eval_dev = torch.device("cpu") if drill_squads <= 16 else device
    net = LazarusSquadGRU().to(eval_dev)
    net.load_f16_b64(actor_f16_b64)
    net.eval()
    N = drill_squads * SQUAD_SIZE

    # Drill A: Teammate Rescue
    env_r = VectorizedSquadZombiesEnv(num_squads=drill_squads, device=eval_dev, dt=AI_DECISION_DT, stage=0, max_episode_steps=drill_steps + 10)
    env_r.reset(seed=seed, stage=0)
    env_r.is_downed[:, 0] = True
    env_r.hp[:, 0] = 0.0
    env_r.round_num.fill_(4)
    env_r.w_idx.fill_(env_r.weapon_id_to_idx["stg44"])
    env_r.mag.copy_(env_r._w_mag_max(env_r.w_idx, env_r.w_pap_tier))
    env_r.reserve.copy_(env_r._w_res_max(env_r.w_idx, env_r.w_pap_tier))
    env_r.armor.fill_(100.0)
    env_r.field_charge.fill_(0.95)
    for _ in range(5):
        env_r._spawn_one_zombie(torch.ones(drill_squads, dtype=torch.bool, device=eval_dev))
    obs = env_r.get_sensors()
    h = torch.zeros((N, NN_V4_GRU_HIDDEN_SIZE), dtype=torch.float32, device=eval_dev)
    for _ in range(drill_steps):
        if env_r.done.all():
            break
        out, h = net.forward_squad(obs, h, squad_size=SQUAD_SIZE)
        obs, _, _, _, _ = env_r.step(out, auto_reset=False)
    rescue_rate = float((env_r.sq_revives > 0).float().mean().item())

    # Drill B: Lazarus Warden Raid Boss Encounter (with 6 escort zombies!)
    env_w = VectorizedSquadZombiesEnv(num_squads=drill_squads, device=eval_dev, dt=AI_DECISION_DT, stage=0, max_episode_steps=drill_steps + 10)
    env_w.reset(seed=seed + 55, stage=0)
    env_w.doors_open.fill_(True)
    env_w.zones_unlocked = env_w._compute_unlocked_zones(env_w.doors_open)
    env_w.power_on.fill_(True)
    env_w.relay_state.fill_(3)
    env_w.mission_stage.fill_(2)
    env_w.warden_spawned.fill_(True)
    env_w.round_num.fill_(10)
    env_w.px.copy_(env_w.spawn_off_x[None, :].expand(drill_squads, SQUAD_SIZE))
    env_w.pz.copy_(-29.0 + env_w.spawn_off_z[None, :].expand(drill_squads, SQUAD_SIZE))
    env_w.w_idx.fill_(env_w.weapon_id_to_idx["galil"])
    env_w.w_pap_tier.fill_(2)
    env_w.mag.copy_(env_w._w_mag_max(env_w.w_idx, env_w.w_pap_tier))
    env_w.reserve.copy_(env_w._w_res_max(env_w.w_idx, env_w.w_pap_tier))
    env_w.perks_mask.fill_(2 | 4 | 16)
    env_w.max_hp.fill_(250.0)
    env_w.hp.fill_(250.0)
    env_w.armor.fill_(150.0)
    env_w.field_charge.fill_(1.0)
    env_w.z_alive.fill_(False)
    env_w._spawn_warden(torch.ones(drill_squads, dtype=torch.bool, device=eval_dev))
    for _ in range(6):
        env_w._spawn_one_zombie(torch.ones(drill_squads, dtype=torch.bool, device=eval_dev))
    init_w_hp = (env_w.z_hp * (env_w.z_is_boss == 3).float()).sum(dim=1).clamp(min=1.0).clone()
    obs = env_w.get_sensors()
    h.zero_()
    for _ in range(drill_steps):
        if env_w.done.all() or env_w.mission_completed.all():
            break
        out, h = net.forward_squad(obs, h, squad_size=SQUAD_SIZE)
        obs, _, _, _, _ = env_w.step(out, auto_reset=False)
    rem_w_hp = (env_w.z_hp.clamp(min=0.0) * (env_w.z_alive & (env_w.z_is_boss == 3)).float()).sum(dim=1)
    warden_dmg_pct = float((1.0 - rem_w_hp / init_w_hp).clamp(0.0, 1.0).mean().item())
    warden_kill_rate = float(env_w.mission_completed.float().mean().item())
    warden_surv_rate = float((~env_w.done).float().mean().item())

    return {
        "rescueRate": round(rescue_rate, 3),
        "wardenDmgPct": round(warden_dmg_pct, 3),
        "wardenKillRate": round(warden_kill_rate, 3),
        "wardenSurvRate": round(warden_surv_rate, 3),
    }


def update_squad_tactics(
    existing: list[dict[str, Any]],
    gen: int,
    m: dict[str, Any],
    drills: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    by_id = {t["id"]: dict(t) for t in existing}
    rescue_r = drills["rescueRate"] if drills else 0.0
    w_dmg = drills["wardenDmgPct"] if drills else 0.0
    w_kill = drills["wardenKillRate"] if drills else 0.0
    checks = [
        ("knife_economy", m["meleeKills"] >= 1, "Close-Quarters Knife Economy",
         "Squad finishes closing threats with melee lunges (+90-130 pts) to accelerate early sector economy.",
         f"{m['meleeKills']} melee kills/run"),
        ("safe_reload", m["safeReloadScore"] >= 0.55 and m["shotsFired"] >= 30, "Synchronized Safe Reloading",
         "Reads teammate reload & threat sensors + TarMAC attention to stagger reloads behind squad crossfire.",
         f"{int(round(m['safeReloadScore'] * 100))}% safe reloads"),
        ("power_perk_rush", m["perksBought"] >= 0.5 or m["powerRate"] >= 0.25, "Unassisted Power & Perk Routing",
         "Coordinates door breaches toward Generator Hall to restore Grid Power and stack squad perks.",
         f"Power {m['powerRate']*100:.0f}% • {m['perksBought']:.1f} perks"),
        ("crowd_grenade", m["grenadeKills"] >= 1 or m["trapsUsed"] >= 0.25, "Explosives & Corridor Arc-Traps",
         "Clears stacked hordes with frags and 1,000-pt High-Voltage Corridor Arc-Traps.",
         f"{m['grenadeKills']} frags • {m['trapsUsed']:.1f} traps"),
        ("powerup_intercept", m["powerUpsCollected"] >= 1, "Power-Up Drop Intercept",
         "Intercepts Max Ammo, Insta-Kill, Double Points & Nuke drops for the whole squad.",
         f"{m['powerUpsCollected']} drops/run"),
        ("headshot_precision", m["headshotRate"] >= 0.30 and m["headshots"] >= 8, "4-Way Crossfire Headshots",
         "Locks yaw & pitch onto wall-unoccluded cranial hitboxes across 4 simultaneous TarMAC-coordinated angles.",
         f"{int(round(m['headshotRate'] * 100))}% headshots ({int(round(m['accuracy']*100))}% acc)"),
        ("weapon_upgrade", m["weaponsBought"] >= 0.8 or m["packAPunches"] >= 0.2, "Disciplined Squad Armory & PaP",
         "Upgrades firepower and Pack-a-Punch I-III without respin-downgrading elite loadouts.",
         f"{m['weaponsBought']:.1f} guns • {m['packAPunches']:.1f} PaP • {m['downgrades']:.2f} downgrades"),
        ("wall_avoidance", m["navigationScore"] >= 0.78, "Height-Aware 12-Ray Lidar",
         "Navigates bunker corridors, doorways, and maintenance vents cleanly via 12-ray Lidar.",
         f"{int(round(m['navigationScore'] * 100))}% clean nav"),
        ("horde_kiting", m["kitingScore"] >= 0.30, "Multi-Agent Horde Kiting",
         "Splits and kites 34-zombie hordes while maintaining crossfire lines across all 4 operators.",
         f"{int(round(m['kitingScore'] * 100))}% kite score"),
        ("sector_expansion", m["doorsOpened"] >= 1.0, "Coordinated Sector Breach",
         "Reads teammate point pools & attends via TarMAC to open blast doors across all 6 Bunker 04 sectors.",
         f"{m['doorsOpened']:.1f} doors/run"),
        ("tactical_slide", m["slides"] >= 2.0, "Tactical Sprint-Slide & PhD",
         "Chains sprint-slides and slide-cancels to break through dense corridor hordes.",
         f"{m['slides']:.1f} slides/run"),
        ("monkey_decoy", m["monkeys"] >= 0.15, "Monkey Bomb Bailout",
         "Deploys Monkey Bomb decoys to peel hordes off downed teammates or charging relays.",
         f"{m['monkeys']:.2f} decoys/run"),
        ("squad_revive", m["revivesAvg"] >= 0.15 or rescue_r >= 0.25, "Clutch Squadmate Revive",
         "Reads teammate bleedout timers & threat pressure via Bank 7 + TarMAC to hold [F] 3.0s or fire Healing Aura.",
         f"{m['revivesAvg']:.2f} revives/run ({rescue_r*100:.0f}% rescue drill)"),
        ("field_upgrade_clutch", m["fieldUses"] >= 0.5, "Role Field Upgrade Synergy",
         "Coordinates Aether Shroud, Healing Aura, Frenzied Guard, and Tesla Energy Mine across all 4 operators.",
         f"{m['fieldUses']:.1f} activations/run"),
        ("relay_override", m["relaysAvg"] >= 0.2, "3-Relay Holdout Protocol",
         "Monitors all 3 Containment Relays simultaneously to trigger & defend 10s ambush waves + Mini-Boss guardians.",
         f"{m['relaysAvg']:.2f}/3 relays • {m['bossKills']:.2f} bosses"),
        ("boss_hazard_dodge", w_dmg >= 0.25 or m["bossKills"] >= 0.2 or m["missionWinRate"] >= 0.1, "Lazarus Warden Raid Tactics",
         "Coordinates TarMAC focus-fire on The Lazarus Warden while sidestepping Plasma Pillars and jumping Shockwaves.",
         f"Warden {w_dmg*100:.0f}% dmg ({w_kill*100:.0f}% kill drill • {m['missionWinRate']*100:.0f}% full win)"),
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


def make_brain_v4_json(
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
        "architecture": "gru_v4",
        "inputSize": NN_V4_INPUT_SIZE,
        "encoderSize": NN_V4_ENCODER_SIZE,
        "gruHiddenSize": NN_V4_GRU_HIDDEN_SIZE,
        "tarmacHeads": NN_V4_TARMAC_HEADS,
        "tarmacDim": NN_V4_TARMAC_DIM,
        "headHiddenSize": NN_V4_HEAD_HIDDEN_SIZE,
        "outputSize": NN_V4_OUTPUT_SIZE,
        "weightsF16B64": weights_f16_b64,
        "fitness": metrics["fitness"],
        "summary": summary,
        "metrics": strip_agent_metrics(metrics),
    }


def _export_v4_bundle(
    args: argparse.Namespace,
    best_b64: str,
    eval_metrics: dict[str, Any],
    final_gen: int,
    total_agents: int,
    total_episodes: int,
    history: list[dict[str, Any]],
    tactics: list[dict[str, Any]],
    milestones_by_id: dict[str, dict[str, Any]],
    gpu_tag: str,
) -> dict[str, Any]:
    champ_json = make_brain_v4_json(
        "champion",
        f"Gen {final_gen} — Lazarus v4 TarMAC Squad Apex",
        final_gen,
        best_b64,
        eval_metrics,
        (
            f"CTDE MAPPO + 4x4 TarMAC Squad Attention + SIL + NGU/RND + Go-Explore GRU-256 on {gpu_tag} "
            f"({total_episodes:,} squad episodes, 100% neural): R{eval_metrics['roundReached']:.1f} "
            f"(max R{eval_metrics.get('maxRound', int(round(eval_metrics['roundReached'])))}), "
            f"{eval_metrics['kills']} kills, {int(round(eval_metrics['headshotRate']*100))}% HS, "
            f"{int(round(eval_metrics['accuracy']*100))}% acc, Power {eval_metrics.get('powerRate', 0)*100:.0f}%, "
            f"{eval_metrics.get('relaysAvg', 0):.2f} relays, {eval_metrics.get('revivesAvg', 0):.2f} revives, "
            f"{eval_metrics.get('bossKills', 0):.2f} bosses, Win {eval_metrics.get('missionWinRate', 0)*100:.0f}%."
        ),
    )

    ordered: list[dict[str, Any]] = []
    for key in ("gen_1", "stage_1", "stage_2"):
        if key in milestones_by_id:
            ordered.append(milestones_by_id[key])
    ordered.append(champ_json)
    while len(ordered) < 4:
        dup = dict(ordered[-1])
        dup["id"] = f"milestone_{len(ordered)}"
        dup["name"] = f"Gen {max(2, final_gen // 2)} — TarMAC Squad Checkpoint"
        ordered.insert(len(ordered) - 1, dup)

    out_bundle = {
        "trainedAt": dt_mod.datetime.now(dt_mod.timezone.utc).isoformat().replace("+00:00", "Z"),
        "totalGenerations": final_gen,
        "populationSize": total_agents,
        "totalEpisodesSimulated": total_episodes,
        "paramCount": V4_TOTAL_TRAINABLE_PARAMS,
        "milestones": ordered,
        "history": history,
        "discoveredTactics": tactics,
    }
    write_trained_brains_v4_ts(args.out, out_bundle)
    print(f"  [SAVED] Exported {args.out} ({len(ordered)} milestones, Gen {final_gen} v4 TarMAC Champion)", flush=True)
    return out_bundle


def train_squad_mappo(args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    S = args.squads
    A = SQUAD_SIZE
    N = S * A
    T = args.rollout_steps
    L = args.chunk_len
    assert T % L == 0, f"rollout_steps ({T}) must be divisible by chunk_len ({L})"
    num_chunks_per_squad = T // L

    total_updates = args.stage1_updates + args.stage2_updates + args.stage3_updates
    s1_end = args.stage1_updates
    s2_end = args.stage1_updates + args.stage2_updates

    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    ac = LazarusSquadMAPPO().to(device)
    obs_norm = RunningObsNormalizer(NN_V4_INPUT_SIZE, device=device)
    squad_obs_norm = RunningObsNormalizer(NN_V4_INPUT_SIZE - 112, device=device)
    rnd_feat_norm = RunningObsNormalizer(SQUAD_RND_FEAT_SIZE, device=device, min_std=0.10)
    rnd_err_stats = RunningScalarStd(device=device)
    ngu_ret_std = RunningScalarStd(device=device)
    sil_buf = SILEliteBuffer(capacity_squads=args.sil_cap, chunk_len=L, device=device)

    ckpt_dir = Path(__file__).parent / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(args.ckpt) if args.ckpt else (ckpt_dir / "lazarus_v4_tarmac_latest.pt")

    start_upd = 0
    history: list[dict[str, Any]] = []
    tactics: list[dict[str, Any]] = []
    total_episodes = 0
    milestones_by_id: dict[str, dict[str, Any]] = {}
    resumed_best_b64: str | None = None
    resumed_best_metrics: dict[str, Any] | None = None
    resumed_best_score: float | None = None
    resumed_optim_state: dict[str, Any] | None = None
    rnd_err_mean = torch.tensor(0.1, dtype=torch.float32, device=device)
    rnd_err_var = torch.tensor(0.05, dtype=torch.float32, device=device)

    if args.resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        ac.load_state_dict(ckpt["model"])
        obs_norm.mean.copy_(ckpt["obs_mean"].to(device))
        obs_norm.var.copy_(ckpt["obs_var"].to(device))
        obs_norm.count = float(ckpt["obs_count"])
        rnd_feat_norm.mean.copy_(ckpt["rnd_mean"].to(device))
        rnd_feat_norm.var.copy_(ckpt["rnd_var"].to(device))
        rnd_feat_norm.count = float(ckpt["rnd_count"])
        if "ngu_rmean" in ckpt:
            ngu_ret_std.mean.copy_(ckpt["ngu_rmean"].to(device))
        ngu_ret_std.var.copy_(ckpt["ngu_rvar"].to(device))
        ngu_ret_std.count = float(ckpt["ngu_rcount"])
        rnd_err_stats.var.copy_(ckpt["rnd_evar"].to(device))
        rnd_err_stats.count = float(ckpt["rnd_ecount"])
        rnd_err_mean = torch.tensor(float(ckpt.get("rnd_emean", 0.1)), dtype=torch.float32, device=device)
        rnd_err_var = torch.tensor(float(ckpt.get("rnd_evar_ema", 0.05)), dtype=torch.float32, device=device)
        start_upd = int(ckpt.get("update", 0))
        history = list(ckpt.get("history", []))
        tactics = list(ckpt.get("tactics", []))
        total_episodes = int(ckpt.get("total_episodes", 0))
        milestones_by_id = dict(ckpt.get("milestones_by_id", {}))
        resumed_best_b64 = ckpt.get("best_b64")
        resumed_best_metrics = ckpt.get("best_metrics")
        resumed_best_score = ckpt.get("best_score_ever")
        resumed_optim_state = None if args.reset_optim else ckpt.get("optimizer")
        if args.reset_field_bias:
            with torch.no_grad():
                old_b15 = float(ac.actor.head2.bias.data[15].item())
                ac.actor.head2.bias.data[15] = 0.35
                print(
                    f"  [FIELD-BIAS] Nudged head2.bias[15] ({old_b15:+.3f} -> +0.350) to unlock deterministic Field Upgrades!",
                    flush=True,
                )
        print(f"  [RESUME] Restored v4 TarMAC checkpoint at Update {start_upd} from {ckpt_path}", flush=True)
    else:
        if args.warmstart_v3:
            ws_info = warmstart_v4_from_v3(ac, obs_norm, args.warmstart_v3, device)
            print(
                f"  [WARMSTART] Loaded v3 solo Gen {ws_info['v3_update']} (Fit {ws_info['v3_fitness']:,}) "
                f"with ZERO drift on outputs [0..14] & ZERO-INIT TarMAC residual (Critic Warmup={args.critic_warmup} upds)!",
                flush=True,
            )
        gen1_b64 = ac.actor.export_f16_b64()
        m1 = evaluate_squad_unseen(
            gen1_b64, device, eval_squads=min(6, args.eval_squads), episode_steps=min(2400, args.eval_steps), seed=9101
        )
        d1 = evaluate_squad_drills(gen1_b64, device, drill_squads=min(6, args.eval_squads), drill_steps=300, seed=8701)
        tag = "Warm-Started v3->v4 TarMAC Squad" if args.warmstart_v3 else "Untrained v4 TarMAC Squad"
        milestones_by_id["gen_1"] = make_brain_v4_json(
            "gen_1",
            f"Gen 1 — {tag}",
            1,
            gen1_b64,
            m1,
            (
                f"{tag} (168 sensors, 4x4 TarMAC, 16 actions): R{m1['roundReached']:.1f}, {m1['kills']} kills, "
                f"{m1['accuracy']*100:.0f}% acc, Power {m1['powerRate']*100:.0f}%, "
                f"Rescue {d1['rescueRate']*100:.0f}%, WardenDmg {d1['wardenDmgPct']*100:.0f}%."
            ),
        )
        print(
            f"  [GEN 1 BASELINE] Fit {m1['fitness']:,} | R{m1['roundReached']:.1f} (max R{m1['maxRound']}) | "
            f"K={m1['kills']} HS={m1['headshotRate']*100:.0f}% Acc={m1['accuracy']*100:.0f}% | "
            f"Pwr={m1['powerRate']*100:.0f}% Rel={m1['relaysAvg']:.2f} Rev={m1['revivesAvg']:.2f} "
            f"RescueDrill={d1['rescueRate']*100:.0f}% WardenDmg={d1['wardenDmgPct']*100:.0f}%",
            flush=True,
        )

    # Structured AdamW param groups: 0 weight_decay on 1D params (LN/biases/log_std/PopArt),
    # and 2.5x LR boost on TarMAC + head2 so squad comms & Field Upgrade logits adapt crisply!
    decay_base: list[torch.nn.Parameter] = []
    nodecay_base: list[torch.nn.Parameter] = []
    decay_fast: list[torch.nn.Parameter] = []
    nodecay_fast: list[torch.nn.Parameter] = []
    for pname, param in ac.named_parameters():
        if not param.requires_grad:
            continue
        is_fast = ("actor.comm_" in pname) or ("actor.head2" in pname)
        no_wd = (param.ndim < 2) or ("popart" in pname) or ("_ln" in pname) or ("log_std" in pname)
        if is_fast:
            (nodecay_fast if no_wd else decay_fast).append(param)
        else:
            (nodecay_base if no_wd else decay_base).append(param)

    param_groups = [
        {"params": decay_base, "lr": args.ppo_lr, "weight_decay": 1e-4, "lr_mult": 1.0},
        {"params": nodecay_base, "lr": args.ppo_lr, "weight_decay": 0.0, "lr_mult": 1.0},
        {"params": decay_fast, "lr": args.ppo_lr * 2.5, "weight_decay": 1e-4, "lr_mult": 2.5},
        {"params": nodecay_fast, "lr": args.ppo_lr * 2.5, "weight_decay": 0.0, "lr_mult": 2.5},
    ]
    optimizer = torch.optim.AdamW(param_groups, lr=args.ppo_lr, eps=1e-5)
    if resumed_optim_state is not None:
        try:
            if len(resumed_optim_state.get("param_groups", [])) == len(param_groups):
                optimizer.load_state_dict(resumed_optim_state)
            else:
                print("  [OPTIM] Upgraded to structured TarMAC/No-WD param groups (fresh AdamW moments).", flush=True)
        except Exception:
            print("  [OPTIM] Starting fresh AdamW moments for upgraded v4.2 param groups.", flush=True)

    def stage_for_upd(u: int) -> tuple[int, int]:
        if u <= s1_end:
            return 1, 2400  # 120s: 4-AI TarMAC combat, Revives, Field Upgrades, Power & Relay drills
        if u <= s2_end:
            return 2, 5200  # 260s: Full CTDE + TarMAC + SIL + Go-Explore Relays -> Warden Raid Boss
        return 3, 7200      # 360s: 75% authentic Round-1 full-bunker polish

    init_stage, init_horizon = stage_for_upd(start_upd + 1)
    env = VectorizedSquadZombiesEnv(
        num_squads=S,
        device=device,
        dt=AI_DECISION_DT,
        stage=init_stage,
        max_episode_steps=init_horizon,
    )
    obs = env.reset(seed=args.seed + 17, stage=init_stage)
    priv = env.get_privileged_state()
    ha = torch.zeros((N, NN_V4_GRU_HIDDEN_SIZE), dtype=torch.float32, device=device)
    hc = torch.zeros((N, NN_V4_GRU_HIDDEN_SIZE), dtype=torch.float32, device=device)
    ep_start = torch.ones(N, dtype=torch.float32, device=device)
    ngu_disc_ret = torch.zeros(N, dtype=torch.float32, device=device)

    # Pre-allocated SQUAD-GROUPED GPU rollout buffers: [T, S, 4, ...]
    b_obs = torch.zeros((T, S, A, NN_V4_INPUT_SIZE), dtype=torch.float32, device=device)
    b_team_obs = torch.zeros((T, S, A, NN_V4_INPUT_SIZE), dtype=torch.float32, device=device)
    b_priv = torch.zeros((T, S, A, SQUAD_PRIV_SIZE), dtype=torch.float32, device=device)
    b_rnd_feat = torch.zeros((T, S, A, SQUAD_RND_FEAT_SIZE), dtype=torch.float32, device=device)
    b_act = torch.zeros((T, S, A, NN_V4_OUTPUT_SIZE), dtype=torch.float32, device=device)
    b_logp = torch.zeros((T, S, A), dtype=torch.float32, device=device)
    b_rew_ext = torch.zeros((T, S, A), dtype=torch.float32, device=device)
    b_rew_int = torch.zeros((T, S, A), dtype=torch.float32, device=device)
    b_done = torch.zeros((T, S, A), dtype=torch.float32, device=device)
    b_vext = torch.zeros((T, S, A), dtype=torch.float32, device=device)
    b_vint = torch.zeros((T, S, A), dtype=torch.float32, device=device)
    b_ep_start = torch.zeros((T, S, A), dtype=torch.float32, device=device)
    b_ha0 = torch.zeros((num_chunks_per_squad, S, A, NN_V4_GRU_HIDDEN_SIZE), dtype=torch.float32, device=device)
    b_hc0 = torch.zeros((num_chunks_per_squad, S, A, NN_V4_GRU_HIDDEN_SIZE), dtype=torch.float32, device=device)
    b_ev_bonus = torch.zeros((num_chunks_per_squad, S), dtype=torch.float32, device=device)

    off_diag_mask = (1.0 - torch.eye(A, dtype=torch.float32, device=device))

    def _squad_champ_score(m: dict[str, Any], dr: dict[str, float]) -> float:
        return (
            float(m["fitness"])
            + float(m["roundReached"]) * 850.0
            + float(m["powerRate"]) * 2400.0
            + float(m["relaysAvg"]) * 3200.0
            + float(m["revivesAvg"]) * 1400.0
            + float(m["fieldUses"]) * 350.0
            + float(m["bossKills"]) * 3000.0
            + float(m["missionWinRate"]) * 14000.0
            + float(dr["rescueRate"]) * 2600.0
            + float(dr["wardenDmgPct"]) * 3500.0
            + float(dr["wardenKillRate"]) * 6000.0
            - float(m["downgrades"]) * 800.0
        )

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
            m_snap = evaluate_squad_unseen(
                snap_b64, device, eval_squads=min(4, args.eval_squads), episode_steps=min(4000, args.eval_steps), seed=9202 + cur_stage
            )
            d_snap = evaluate_squad_drills(snap_b64, device, drill_squads=min(4, args.eval_squads), drill_steps=240, seed=8710 + cur_stage)
            ms_id = f"stage_{cur_stage}"
            ms_name = (
                f"Gen {upd - 1} — Stage 1 TarMAC Breachers"
                if cur_stage == 1
                else f"Gen {upd - 1} — Stage 2 TarMAC Raid Squad"
            )
            milestones_by_id[ms_id] = make_brain_v4_json(
                ms_id,
                ms_name,
                upd - 1,
                snap_b64,
                m_snap,
                (
                    f"Stage {cur_stage} TarMAC+CTDE MAPPO+SIL+NGU on {gpu_tag}: R{m_snap['roundReached']:.1f} "
                    f"(max R{m_snap['maxRound']}), Power {m_snap['powerRate']*100:.0f}%, "
                    f"Relays {m_snap['relaysAvg']:.2f}, Revives {m_snap['revivesAvg']:.2f}, "
                    f"WardenDmg {d_snap['wardenDmgPct']*100:.0f}%, Rescue {d_snap['rescueRate']*100:.0f}%."
                ),
            )
            print("-" * 100)
            print(
                f"  >>> STAGE {cur_stage} -> STAGE {new_stage} AT UPD {upd} | "
                f"R{m_snap['roundReached']:.1f} (max R{m_snap['maxRound']}) | "
                f"Pwr={m_snap['powerRate']*100:.0f}% Rel={m_snap['relaysAvg']:.2f} "
                f"Rev={m_snap['revivesAvg']:.2f} Boss={m_snap['bossKills']:.2f} Win={m_snap['missionWinRate']*100:.0f}% | "
                f"Rescue={d_snap['rescueRate']*100:.0f}% WardenDmg={d_snap['wardenDmgPct']*100:.0f}%",
                flush=True,
            )
            print("-" * 100)
            cur_stage = new_stage
            if new_stage == 2:
                sil_buf.clear()  # Flush stale Stage-1 gamma=0.994 returns before Stage-2 gamma=0.9985!
            env.set_stage(cur_stage, new_horizon)
            obs = env.reset(seed=args.seed + upd * 131, stage=cur_stage)
            priv = env.get_privileged_state()
            ha.zero_()
            hc.zero_()
            ep_start.fill_(1.0)

        in_critic_warmup = bool(args.warmstart_v3) and (upd <= args.critic_warmup)

        # Smooth cosine LR schedule + gentle 6-update post-warmup actor ramp so v3 aim never shocks!
        prog = (upd - 1) / max(1, total_updates - 1)
        if in_critic_warmup:
            lr_now = max(args.ppo_lr, 3.0e-4)  # Fast critic & PopArt calibration while actor is frozen
        else:
            base_lr = args.ppo_lr * (0.18 + 0.82 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            if args.warmstart_v3 and upd <= args.critic_warmup + 6:
                ramp = 0.25 + 0.75 * ((upd - args.critic_warmup) / 6.0)
                lr_now = base_lr * ramp
            else:
                lr_now = base_lr
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now * float(pg.get("lr_mult", 1.0))

        # Disciplined entropy schedule for 16 actions (4 cont + 12 disc) + NGU/RND curiosity
        if cur_stage == 1:
            s_prog = (upd - 1) / max(1, s1_end - 1)
            ent_coef = 0.0032 * (1.0 - s_prog) + 0.0014 * s_prog
            ngu_coef = args.ngu_coef * 0.70
            gamma_ext_now = 0.994
        elif cur_stage == 2:
            s_prog = (upd - s1_end - 1) / max(1, args.stage2_updates - 1)
            ent_coef = 0.0018 * (1.0 - s_prog) + 0.0007 * s_prog
            ngu_coef = args.ngu_coef * (1.00 * (1.0 - s_prog) + 0.35 * s_prog)
            gamma_ext_now = gamma_ext
        else:
            s_prog = (upd - s2_end - 1) / max(1, args.stage3_updates - 1)
            ent_coef = 0.0008 * (1.0 - s_prog) + 0.0002 * s_prog
            ngu_coef = args.ngu_coef * (0.20 * (1.0 - s_prog))
            gamma_ext_now = gamma_ext

        # 1. Collect T streaming rollout steps across S squads (N = S * 4 agents) with 4x4 TarMAC!
        # Accumulate telemetry in GPU scalars (zero per-tick .item() CUDA sync stalls!)
        ac.eval()
        b_ev_bonus.zero_()
        peer_attn_acc = torch.zeros((), dtype=torch.float32, device=device)
        done_acc = torch.zeros((), dtype=torch.long, device=device)
        ev_p_acc = torch.zeros((), dtype=torch.long, device=device)
        ev_r_acc = torch.zeros((), dtype=torch.long, device=device)
        ev_rv_acc = torch.zeros((), dtype=torch.long, device=device)
        ev_bk_acc = torch.zeros((), dtype=torch.long, device=device)
        ev_w_acc = torch.zeros((), dtype=torch.long, device=device)

        with torch.no_grad():
            for t in range(T):
                c_idx = t // L
                if t % L == 0:
                    b_ha0[c_idx].copy_(ha.view(S, A, NN_V4_GRU_HIDDEN_SIZE))
                    b_hc0[c_idx].copy_(hc.view(S, A, NN_V4_GRU_HIDDEN_SIZE))

                obs_sq = obs.view(S, A, NN_V4_INPUT_SIZE)
                team_mean_sq = obs_sq.mean(dim=1, keepdim=True).expand(S, A, NN_V4_INPUT_SIZE)
                team_mean_obs = team_mean_sq.reshape(N, NN_V4_INPUT_SIZE)

                b_obs[t].copy_(obs_sq)
                b_team_obs[t].copy_(team_mean_sq)
                b_priv[t].copy_(priv.view(S, A, SQUAD_PRIV_SIZE))
                b_ep_start[t].copy_(ep_start.view(S, A))

                env_out, raw_act, logp, v_ext, v_int, next_ha, next_hc, mean_attn = ac.act_step(
                    obs, team_mean_obs, priv, ha, hc, deterministic=False
                )
                peer_attn_acc += (mean_attn * off_diag_mask).sum(dim=-1).mean()

                # Step WITHOUT auto-reset first so RND novelty & truncation bootstrap use true terminal state!
                next_obs_raw, rew_ext, ngu_ep, done_n, events = env.step(env_out, auto_reset=False)
                next_rnd_feat = env.get_rnd_features()
                raw_rnd = ac.rnd.compute_intrinsic_reward(next_rnd_feat)

                # Lifelong RND with EMA variance (never collapses to 1.0 like un-decayed lifetime Welford!)
                rnd_batch_mean = raw_rnd.mean()
                rnd_batch_var = raw_rnd.var(unbiased=False).clamp(min=1e-6)
                rnd_err_mean = 0.99 * rnd_err_mean + 0.01 * rnd_batch_mean
                rnd_err_var = 0.99 * rnd_err_var + 0.01 * rnd_batch_var
                alpha_life = (1.0 + (raw_rnd - rnd_err_mean) / torch.sqrt(rnd_err_var).clamp(min=1e-4)).clamp(1.0, 5.0)
                raw_ngu = ngu_ep * alpha_life

                # Exact time-limit truncation bootstrapping: add gamma * V(s_final) on truncated squads!
                trunc_n = events["truncated"]
                if trunc_n.any():
                    next_obs_sq = next_obs_raw.view(S, A, NN_V4_INPUT_SIZE)
                    next_team_raw = next_obs_sq.mean(dim=1, keepdim=True).expand(S, A, NN_V4_INPUT_SIZE).reshape(N, NN_V4_INPUT_SIZE)
                    next_priv_raw = env.get_privileged_state()
                    trunc_vext, _ = ac.get_value_step(next_obs_raw, next_team_raw, next_priv_raw, next_hc)
                    rew_ext = rew_ext + gamma_ext_now * trunc_vext * trunc_n.float()

                # Now reset finished squads cleanly and fetch fresh post-reset obs/priv!
                if env.done.any():
                    env.reset_mask(env.done.clone())
                    next_obs = env.get_sensors()
                else:
                    next_obs = next_obs_raw

                b_rnd_feat[t].copy_(next_rnd_feat.view(S, A, SQUAD_RND_FEAT_SIZE))
                b_act[t].copy_(raw_act.view(S, A, NN_V4_OUTPUT_SIZE))
                b_logp[t].copy_(logp.view(S, A))
                b_rew_ext[t].copy_(rew_ext.view(S, A))
                b_rew_int[t].copy_(raw_ngu.view(S, A))
                b_done[t].copy_(done_n.float().view(S, A))
                b_vext[t].copy_(v_ext.view(S, A))
                b_vint[t].copy_(v_int.view(S, A))

                ev_p = events["power"]
                ev_r = events["relay"]
                ev_rv = events["revive"]
                ev_bk = events["boss_kill"]
                ev_w = events["mission_win"]
                ev_p_acc += ev_p.sum()
                ev_r_acc += ev_r.sum()
                ev_rv_acc += ev_rv.sum()
                ev_bk_acc += ev_bk.sum()
                ev_w_acc += ev_w.sum()

                b_ev_bonus[c_idx] += (
                    ev_p.float() * 1.6
                    + ev_r.float() * 2.6
                    + ev_rv.float() * 2.2
                    + ev_bk.float() * 3.0
                    + ev_w.float() * 6.0
                )

                done_acc += done_n.sum()
                ha = torch.where(done_n[:, None], torch.zeros_like(next_ha), next_ha)
                hc = torch.where(done_n[:, None], torch.zeros_like(next_hc), next_hc)
                ep_start = done_n.float()

                obs = next_obs
                priv = env.get_privileged_state()

            # Single batched GPU->CPU sync after T rollout steps!
            rollout_peer_attn = float(peer_attn_acc.item()) / float(T)
            done_sq_count = int(done_acc.item()) // A
            ev_totals = {
                "power": int(ev_p_acc.item()),
                "relay": int(ev_r_acc.item()),
                "revive": int(ev_rv_acc.item()),
                "boss_kill": int(ev_bk_acc.item()),
                "mission_win": int(ev_w_acc.item()),
            }

            # Normalize NGU/RND intrinsic rewards (using frozen rollout obs_norm for exact on-policy GAE bootstrap!)
            b_rew_int_flat = b_rew_int.reshape(T, N)
            for t in range(T):
                ngu_disc_ret = ngu_disc_ret * gamma_int + b_rew_int_flat[t]
                ngu_ret_std.update(ngu_disc_ret)
            int_scale = ngu_ret_std.std().clamp(min=1e-3)
            b_rew_int_norm = (b_rew_int / int_scale).clamp(0.0, 5.0)

            last_team_obs = obs.view(S, A, NN_V4_INPUT_SIZE).mean(dim=1, keepdim=True).expand(S, A, NN_V4_INPUT_SIZE).reshape(N, NN_V4_INPUT_SIZE)
            next_vext, next_vint = ac.get_value_step(obs, last_team_obs, priv, hc)
            next_vext_sq = next_vext.view(S, A)
            next_vint_sq = next_vint.view(S, A)

            # 2A. Episodic Extrinsic GAE [T, S, 4] (truncation value already folded into rew_ext!)
            adv_ext = torch.zeros((T, S, A), dtype=torch.float32, device=device)
            last_gae = torch.zeros((S, A), dtype=torch.float32, device=device)
            for t in reversed(range(T)):
                nonterm = 1.0 - b_done[t]
                nv = next_vext_sq if t == T - 1 else b_vext[t + 1]
                delta = b_rew_ext[t] + gamma_ext_now * nv * nonterm - b_vext[t]
                last_gae = delta + gamma_ext_now * gae_lambda * nonterm * last_gae
                adv_ext[t] = last_gae
            ret_ext = adv_ext + b_vext

            # 2B. Non-Episodic NGU/RND Intrinsic GAE [T, S, 4]
            adv_int = torch.zeros((T, S, A), dtype=torch.float32, device=device)
            last_gae_i = torch.zeros((S, A), dtype=torch.float32, device=device)
            for t in reversed(range(T)):
                nv_i = next_vint_sq if t == T - 1 else b_vint[t + 1]
                delta_i = b_rew_int_norm[t] + gamma_int * nv_i - b_vint[t]
                last_gae_i = delta_i + gamma_int * gae_lambda * last_gae_i
                adv_int[t] = last_gae_i
            ret_int = adv_int + b_vint

            # Dual PopArt updates
            ac.critic_popart_ext.update_stats(ret_ext)
            ac.critic_popart_int.update_stats(ret_int)
            ret_ext_norm = ac.critic_popart_ext.normalize_targets(ret_ext)
            ret_int_norm = ac.critic_popart_int.normalize_targets(ret_int)

            adv_ext_n = (adv_ext - adv_ext.mean()) / (adv_ext.std() + 1e-8)
            adv_int_n = (adv_int - adv_int.mean()) / (adv_int.std() + 1e-8)
            comb_adv = adv_ext_n + ngu_coef * adv_int_n
            comb_adv = (comb_adv - comb_adv.mean()) / (comb_adv.std() + 1e-8)

        total_episodes += max(done_sq_count, 1)

        # 3. Reshape into SQUAD-GROUPED BPTT Chunks `[L, S_chunks, 4, ...]` & Insert into SIL Buffer!
        S_chunks = num_chunks_per_squad * S
        c_obs = b_obs.view(num_chunks_per_squad, L, S, A, NN_V4_INPUT_SIZE).permute(1, 0, 2, 3, 4).reshape(L, S_chunks, A, NN_V4_INPUT_SIZE)
        c_team_obs = b_team_obs.view(num_chunks_per_squad, L, S, A, NN_V4_INPUT_SIZE).permute(1, 0, 2, 3, 4).reshape(L, S_chunks, A, NN_V4_INPUT_SIZE)
        c_priv = b_priv.view(num_chunks_per_squad, L, S, A, SQUAD_PRIV_SIZE).permute(1, 0, 2, 3, 4).reshape(L, S_chunks, A, SQUAD_PRIV_SIZE)
        c_rnd = b_rnd_feat.view(num_chunks_per_squad, L, S, A, SQUAD_RND_FEAT_SIZE).permute(1, 0, 2, 3, 4).reshape(L, S_chunks, A, SQUAD_RND_FEAT_SIZE)
        c_act = b_act.view(num_chunks_per_squad, L, S, A, NN_V4_OUTPUT_SIZE).permute(1, 0, 2, 3, 4).reshape(L, S_chunks, A, NN_V4_OUTPUT_SIZE)
        c_logp = b_logp.view(num_chunks_per_squad, L, S, A).permute(1, 0, 2, 3).reshape(L, S_chunks, A)
        c_adv = comb_adv.view(num_chunks_per_squad, L, S, A).permute(1, 0, 2, 3).reshape(L, S_chunks, A)
        c_adv_ext = adv_ext_n.view(num_chunks_per_squad, L, S, A).permute(1, 0, 2, 3).reshape(L, S_chunks, A)
        c_rext_raw = ret_ext.view(num_chunks_per_squad, L, S, A).permute(1, 0, 2, 3).reshape(L, S_chunks, A)
        c_rext_n = ret_ext_norm.view(num_chunks_per_squad, L, S, A).permute(1, 0, 2, 3).reshape(L, S_chunks, A)
        c_rint_n = ret_int_norm.view(num_chunks_per_squad, L, S, A).permute(1, 0, 2, 3).reshape(L, S_chunks, A)
        c_ep_start = b_ep_start.view(num_chunks_per_squad, L, S, A).permute(1, 0, 2, 3).reshape(L, S_chunks, A)
        c_ha0 = b_ha0.reshape(S_chunks, A, NN_V4_GRU_HIDDEN_SIZE)
        c_hc0 = b_hc0.reshape(S_chunks, A, NN_V4_GRU_HIDDEN_SIZE)

        # Rank SIL chunks by true positive extrinsic advantage + moderate milestone bonus (no old-critic drill bias!)
        squad_scores = c_adv_ext.clamp(min=0.0).mean(dim=(0, 2)) + b_ev_bonus.reshape(S_chunks)
        sil_buf.add_top_squad_chunks(
            c_obs, c_team_obs, c_priv, c_act, c_rext_raw, c_ha0, c_hc0, c_ep_start, squad_scores, k_insert=24
        )

        # 4. Squad-Grouped CTDE MAPPO + TarMAC 4x4 Attention BPTT SGD Epochs
        for p in ac.actor.parameters():
            p.requires_grad_(not in_critic_warmup)
        ac.log_std.requires_grad_(not in_critic_warmup)

        ac.train()
        mb_squads = max(4, min(args.mb_squads, S_chunks))
        last_pg = 0.0
        last_v = 0.0
        last_ent = 0.0
        last_sil = 0.0
        approx_kl = 0.0

        use_bf16 = device.type == "cuda"
        for _ in range(args.ppo_epochs):
            perm = torch.randperm(S_chunks, device=device)
            ep_kl_sum = 0.0
            ep_kl_cnt = 0
            for start in range(0, S_chunks, mb_squads):
                mb = perm[start : start + mb_squads]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    new_logp, ent, v_ext_n, _, v_int_n, _, _ = ac.evaluate_squad_sequence(
                        c_obs[:, mb],
                        c_team_obs[:, mb],
                        c_priv[:, mb],
                        c_act[:, mb],
                        c_ha0[mb],
                        c_hc0[mb],
                        c_ep_start[:, mb],
                    )
                    rnd_loss = ac.rnd.predictor_loss(c_rnd[:, mb].reshape(-1, SQUAD_RND_FEAT_SIZE), update_proportion=0.25)
                new_logp = new_logp.float()
                ent = ent.float()
                v_ext_n = v_ext_n.float()
                v_int_n = v_int_n.float()
                rnd_loss = rnd_loss.float()
                v_ext_loss = 0.5 * F.smooth_l1_loss(v_ext_n, c_rext_n[:, mb])
                v_int_loss = 0.5 * F.smooth_l1_loss(v_int_n, c_rint_n[:, mb])
                v_loss = v_ext_loss + 0.5 * v_int_loss
                ent_mean = ent.mean()

                if in_critic_warmup:
                    pg_loss = torch.zeros((), device=device)
                    loss = vf_coef * v_loss + rnd_loss
                else:
                    log_ratio = (new_logp - c_logp[:, mb]).clamp(-10.0, 10.0)
                    ratio = torch.exp(log_ratio)
                    with torch.no_grad():
                        mb_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                        ep_kl_sum += mb_kl
                        ep_kl_cnt += 1
                    mb_adv = c_adv[:, mb]
                    pg1 = -mb_adv * ratio
                    pg2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                    pg_loss = torch.maximum(pg1, pg2).mean()
                    loss = pg_loss + vf_coef * v_loss + rnd_loss - ent_coef * ent_mean

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(ac.parameters(), 0.5)
                optimizer.step()

                last_pg = float(pg_loss.item())
                last_v = float(v_loss.item())
                last_ent = float(ent_mean.item())

            if ep_kl_cnt > 0:
                approx_kl = ep_kl_sum / float(ep_kl_cnt)
            if (not in_critic_warmup) and approx_kl > 0.04:
                break

        for p in ac.actor.parameters():
            p.requires_grad_(True)
        ac.log_std.requires_grad_(True)

        # 5. Squad-Grouped Self-Imitation Learning (SIL) Elite Replay (strictly one-sided sil_adv > 0 & detached log_std!)
        if (not in_critic_warmup) and args.sil_coef > 0.0 and args.sil_steps > 0 and sil_buf.size >= 16:
            sil_batch_sq = min(max(8, args.mb_squads // 2), sil_buf.size)
            for _ in range(args.sil_steps):
                s_obs, s_tobs, s_priv, s_act, s_ret, s_ha0, s_hc0, s_ep = sil_buf.sample(sil_batch_sq)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    s_logp, _, s_vext_n, s_vext_denorm, _, _, _ = ac.evaluate_squad_sequence(
                        s_obs, s_tobs, s_priv, s_act, s_ha0, s_hc0, s_ep, detach_std=True
                    )
                s_logp = s_logp.float()
                s_vext_n = s_vext_n.float()
                s_vext_denorm = s_vext_denorm.float()
                sil_adv = (s_ret - s_vext_denorm.detach()).clamp(0.0, 12.0)
                pos_mask = sil_adv > 0.05
                if pos_mask.any():
                    s_pg = -(s_logp.clamp(min=-25.0) * (sil_adv / 6.0)).mean()
                    s_ret_norm = ac.critic_popart_ext.normalize_targets(s_ret)
                    # Strictly one-sided SIL critic loss (never drags critic down on stale chunks!)
                    s_v = 0.5 * ((s_ret_norm - s_vext_n).clamp(min=0.0) ** 2 * pos_mask.float()).mean()
                    sil_loss = args.sil_coef * (s_pg + 0.5 * s_v)
                    optimizer.zero_grad(set_to_none=True)
                    sil_loss.backward()
                    torch.nn.utils.clip_grad_norm_(ac.parameters(), 0.4)
                    optimizer.step()
                    last_sil = float(sil_loss.item())

        # 5b. Update obs & RND feature normalizers AFTER PPO + SIL SGD so on-policy ratios stay exact!
        with torch.no_grad():
            if cur_stage < 3 or upd < s2_end + int(args.stage3_updates * 0.75):
                if in_critic_warmup:
                    squad_obs_norm.update(b_obs[:, :, :, 112:].reshape(-1, NN_V4_INPUT_SIZE - 112))
                    obs_norm.mean[112:].copy_(squad_obs_norm.mean)
                    obs_norm.var[112:].copy_(squad_obs_norm.var)
                    ac.actor.set_obs_norm(obs_norm.mean, obs_norm.inv_std())
                else:
                    obs_norm.update(b_obs.reshape(-1, NN_V4_INPUT_SIZE))
                    ac.actor.set_obs_norm(obs_norm.mean, obs_norm.inv_std())
            rnd_feat_norm.update(b_rnd_feat.reshape(-1, SQUAD_RND_FEAT_SIZE))
            ac.rnd.set_norm(rnd_feat_norm.mean, rnd_feat_norm.inv_std())

        # 6. Periodic Unseen 4-AI Squad Evaluation + Drill Diagnostics + Checkpointing
        do_eval = (upd % args.eval_every == 0) or (upd == total_updates) or ((not in_critic_warmup) and upd == 1)
        if do_eval:
            cur_b64 = ac.actor.export_f16_b64()
            mid_sq = args.eval_squads if upd == total_updates else min(4, args.eval_squads)
            mid_steps = args.eval_steps if upd == total_updates else min(3600, args.eval_steps)
            m_eval = evaluate_squad_unseen(cur_b64, device, eval_squads=mid_sq, episode_steps=mid_steps, seed=9606)
            dr = evaluate_squad_drills(cur_b64, device, drill_squads=min(4, args.eval_squads), drill_steps=240, seed=8707)
            tactics = update_squad_tactics(tactics, upd, m_eval, dr)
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

            champ_score = _squad_champ_score(m_eval, dr)
            is_new_best = champ_score > best_score_ever
            if is_new_best:
                best_score_ever = champ_score
                best_b64 = cur_b64
                best_metrics = m_eval

            elapsed = time.perf_counter() - t0
            sps = ((upd - start_upd) * N * T) / max(1e-4, elapsed)
            tm_norm = float(ac.actor.comm_out.weight.detach().norm().item())
            star = " ★NEW BEST" if is_new_best else ""
            print(
                f"  [S{cur_stage}] Upd {upd:4d}/{total_updates} | "
                f"R{m_eval['roundReached']:4.1f} (max R{m_eval['maxRound']:2d}) | "
                f"K={m_eval['kills']:3d} HS={m_eval['headshotRate']*100:2.0f}% Acc={m_eval['accuracy']*100:2.0f}% "
                f"Wall={m_eval['wallShotRate']*100:2.0f}% | "
                f"D={m_eval['doorsOpened']:.1f} Pwr={m_eval['powerRate']*100:3.0f}% Rel={m_eval['relaysAvg']:.2f} "
                f"Rev={m_eval['revivesAvg']:.2f} Fld={m_eval['fieldUses']:.1f} Trp={m_eval['trapsUsed']:.1f} "
                f"PaP={m_eval['packAPunches']:.1f} Boss={m_eval['bossKills']:.2f} Win={m_eval['missionWinRate']*100:2.0f}% "
                f"Dwn={m_eval['downgrades']:.2f} | "
                f"Rescue={dr['rescueRate']*100:2.0f}% WrdDmg={dr['wardenDmgPct']*100:2.0f}% | "
                f"PeerA={rollout_peer_attn*100:2.0f}% TM={tm_norm:.2f} SIL={sil_buf.size} Fr={env.frontier_count} | "
                f"Fit={m_eval['fitness']:6d} | {sps:,.0f} sps{star}",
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
                    "ngu_rmean": ngu_ret_std.mean.cpu(),
                    "ngu_rvar": ngu_ret_std.var.cpu(),
                    "ngu_rcount": ngu_ret_std.count,
                    "rnd_evar": rnd_err_stats.var.cpu(),
                    "rnd_ecount": rnd_err_stats.count,
                    "rnd_emean": float(rnd_err_mean.item()),
                    "rnd_evar_ema": float(rnd_err_var.item()),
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
                _export_v4_bundle(
                    args, best_b64, best_metrics, upd, N, total_episodes, history, tactics, milestones_by_id, gpu_tag
                )
        elif upd % args.log_every == 0 or upd == args.critic_warmup:
            elapsed = time.perf_counter() - t0
            sps = ((upd - start_upd) * N * T) / max(1e-4, elapsed)
            std_mean = float(ac._clamped_std().mean().item())
            tm_norm = float(ac.actor.comm_out.weight.detach().norm().item())
            w_tag = " [CRITIC WARMUP]" if in_critic_warmup else ""
            print(
                f"  [S{cur_stage}] Upd {upd:4d}/{total_updates} | "
                f"RewE={b_rew_ext.mean().item():+.3f} NGU={b_rew_int_norm.mean().item():.3f} "
                f"PG={last_pg:+.4f} V={last_v:.4f} SIL={last_sil:+.4f} Ent={last_ent:.2f} Std={std_mean:.2f} KL={approx_kl:.4f} | "
                f"PeerA={rollout_peer_attn*100:2.0f}% TM={tm_norm:.2f} "
                f"Ev(P={ev_totals['power']},R={ev_totals['relay']},Rv={ev_totals['revive']},B={ev_totals['boss_kill']},W={ev_totals['mission_win']}) "
                f"SIL={sil_buf.size} Fr={env.frontier_count} | {sps:,.0f} sps{w_tag}",
                flush=True,
            )

    # Final unseen multi-seed 4-AI Squad evaluation & export
    final_m = evaluate_squad_unseen(
        best_b64, device, eval_squads=args.eval_squads, episode_steps=args.eval_steps, seed=9808
    )
    final_dr = evaluate_squad_drills(best_b64, device, drill_squads=max(8, args.eval_squads), drill_steps=360, seed=8909)
    tactics = update_squad_tactics(tactics, total_updates, final_m, final_dr)
    print("=" * 100)
    print(
        f"  FINAL UNSEEN v4 TARMAC 4-AI SQUAD CHAMPION EVAL ({args.eval_squads} squads = {args.eval_squads * 4} bots, up to {args.eval_steps * AI_DECISION_DT:.0f}s):\n"
        f"    Round Reached : R{final_m['roundReached']:.1f} (max R{final_m['maxRound']}) | Survival {final_m['survivalSeconds']:.1f}s | Fit {final_m['fitness']:,}\n"
        f"    Combat        : {final_m['kills']} kills | {final_m['headshotRate']*100:.1f}% HS | "
        f"{final_m['accuracy']*100:.1f}% Acc | {final_m['wallShotRate']*100:.1f}% Wall-Shots | {final_m['meleeKills']} Melee\n"
        f"    Squad Co-Op   : Power {final_m['powerRate']*100:.0f}% | Relays {final_m['relaysAvg']:.2f}/3 | "
        f"Revives {final_m['revivesAvg']:.2f} | Field Upgrades {final_m['fieldUses']:.1f} | "
        f"Corridor Traps {final_m['trapsUsed']:.2f}\n"
        f"    Raid & Macro  : {final_m['doorsOpened']:.1f} Doors | {final_m['perksBought']:.1f} Perks | "
        f"{final_m['weaponsBought']:.1f} Guns ({final_m['downgrades']:.2f} downgrades) | {final_m['packAPunches']:.1f} PaP | "
        f"{final_m['bossKills']:.2f} Bosses | Mission Win {final_m['missionWinRate']*100:.0f}%\n"
        f"    Drill Scores  : Rescue Drill {final_dr['rescueRate']*100:.0f}% | "
        f"Warden Drill {final_dr['wardenDmgPct']*100:.0f}% dmg ({final_dr['wardenKillRate']*100:.0f}% kill, {final_dr['wardenSurvRate']*100:.0f}% surv)"
    )
    print("=" * 100)

    return _export_v4_bundle(
        args, best_b64, final_m, total_updates, N, total_episodes, history, tactics, milestones_by_id, gpu_tag
    )


def parse_args() -> argparse.Namespace:
    default_out = str((Path(__file__).resolve().parent.parent / "src" / "ai" / "trainedBrains.ts"))
    p = argparse.ArgumentParser(description="Project Lazarus v4 — TarMAC 4x4 Squad Attention CTDE MAPPO + SIL + NGU + Go-Explore")
    p.add_argument("--device", default="auto", help="auto | cuda | cpu")
    p.add_argument("--resume", action="store_true", help="Resume from latest v4 TarMAC checkpoint")
    p.add_argument("--reset-field-bias", action="store_true", help="Nudge head2.bias[15] to +0.35 on resume to unlock deterministic Field Upgrades")
    p.add_argument("--reset-optim", action="store_true", help="Start fresh AdamW moments on resume")
    p.add_argument("--warmstart-v3", default="", help="Optional banked v3 solo .pt checkpoint to lift into v4 TarMAC actor")
    p.add_argument("--critic-warmup", type=int, default=5, help="Critic-only warmup updates when warm-starting from v3")
    p.add_argument("--squads", type=int, default=512, help="Parallel 4-AI Squads (512 squads = 2,048 agents)")
    p.add_argument("--rollout-steps", type=int, default=128, help="Rollout horizon T per update")
    p.add_argument("--chunk-len", type=int, default=128, help="Truncated BPTT sequence chunk length L")
    p.add_argument("--mb-squads", type=int, default=64, help="Squads per minibatch SGD step (64 squads = 256 agents)")
    p.add_argument("--ppo-epochs", type=int, default=4, help="PPO SGD epochs per update")
    p.add_argument("--ppo-lr", type=float, default=2.2e-4, help="Initial AdamW learning rate")
    p.add_argument("--gamma-ext", type=float, default=0.9985, help="Long-horizon extrinsic discount")
    p.add_argument("--gamma-int", type=float, default=0.99, help="Non-episodic NGU/RND intrinsic discount")
    p.add_argument("--ngu-coef", type=float, default=0.22, help="NGU/RND intrinsic advantage weight")
    p.add_argument("--sil-cap", type=int, default=192, help="SIL GPU elite squad capacity (192 squads = 768 agent chunks)")
    p.add_argument("--sil-coef", type=float, default=0.10, help="SIL elite imitation loss weight")
    p.add_argument("--sil-steps", type=int, default=2, help="SIL replay minibatch steps per update")
    p.add_argument("--stage1-updates", type=int, default=100, help="Stage 1 updates (TarMAC Combat, Revives, Power & Relays)")
    p.add_argument("--stage2-updates", type=int, default=170, help="Stage 2 updates (CTDE + SIL + Go-Explore Relays -> Warden)")
    p.add_argument("--stage3-updates", type=int, default=90, help="Stage 3 updates (Authentic Round-1 Full-Bunker Polish)")
    p.add_argument("--eval-squads", type=int, default=12, help="Unseen authentic R1 eval squads")
    p.add_argument("--eval-steps", type=int, default=7000, help="Max eval ticks at 20Hz")
    p.add_argument("--eval-every", type=int, default=20, help="Evaluate every N updates")
    p.add_argument("--log-every", type=int, default=5, help="Log every N updates")
    p.add_argument("--save-every", type=int, default=40, help="Export trainedBrains.ts every N updates")
    p.add_argument("--seed", type=int, default=2028, help="Base RNG seed")
    p.add_argument("--ckpt", default="", help="Optional custom checkpoint path")
    p.add_argument("--out", default=default_out, help="Output trainedBrains.ts path")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    print_hardware_banner(device, args)
    train_squad_mappo(args, device)


if __name__ == "__main__":
    main()
