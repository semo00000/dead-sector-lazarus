"""
Project Lazarus v4 — Vectorized 4-AI Squad Co-Op CUDA Simulator (`env_cuda_squad.py`).

Simulates `S` parallel 4-Agent Co-Op Squads (`N = S * 4` simultaneous neural operators:
Alpha / Bravo / Charlie / Delta) at locked 20 Hz (`dt = 0.05s`) on RTX 5060 Ti (CUDA 12.8):
  - Exact 144-dim Local Unassisted Sensors per operator matching `src/ai/Sensors.ts` 1:1
  - Exact 20-dim Outputs: 15 human actions + Field Upgrade (#15) + 4-float Learned Neural Comms (#16..19)
  - Full Co-Op Mechanics: Downed bleed-out (30s) & 3.0s Teammate Revive, 4 unique Field Upgrades
    (Aether Shroud, Healing Aura, Frenzied Guard, Tesla Energy Mine), Shared Doors & Power,
    3 Containment Override Relays (10s ambush holds + Panzer/Tesla guardians), 2 Corridor Arc-Traps,
    and THE LAZARUS WARDEN (3-Phase Finale Raid Boss with Telegraphed Plasma Pillars & Jumpable Shockwave!)
  - Balanced Squad Difficulty Scaling (`MAX_Z = 34`, `1.45x` wave count, `1.15x` zombie HP, `1.45-1.55x` boss HP)
  - Built-in NGU (Never Give Up) Per-Episode State Visit Novelty (`1 / sqrt(N_ep)`)
  - Built-in Go-Explore Frontier State Snapshot Archive (stratified across Power / Relays / Warden / Rescue!)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch

from env_cuda import (
    ADS_MULT,
    AI_DECISION_DT,
    AI_PITCH_DAMPING,
    BASE_WALK_SPEED,
    BEACON_MAX_RANGE,
    CEILING_Y,
    PLAYER_CROUCH_EYE_OFFSET as CROUCH_EYE_OFFSET,
    CROUCH_HEIGHT,
    CROUCH_MULT,
    DROP_MAX_RANGE,
    GRAVITY,
    HEAD_ALIGN_MAX_RANGE,
    HEALTH_REGEN_DELAY,
    HIT_GRACE_DURATION,
    JUMP_VELOCITY,
    LIDAR_MAX_RANGE,
    MAX_AIM_PITCH_RATE,
    MAX_CLOSING_VEL_NORM,
    MAX_MONKEY_BOMBS,
    MAX_PLAYER_ARMOR,
    MAX_PLAYER_VEL_NORM,
    MAX_POWERUPS,
    MAX_TURN_YAW_RATE,
    MAX_ZOMBIE_SPEED_NORM,
    MONKEY_BLAST_DAMAGE,
    MONKEY_BLAST_RADIUS,
    MONKEY_FUSE_DURATION,
    NEAR_ZOMBIE_MAX_RANGE,
    NUM_ZONES,
    PERK_BIT,
    PLAYER_EYE_OFFSET,
    PLAYER_RADIUS,
    POINTS_LOG_DENOM,
    SLIDE_CANCEL_SPRINT_MIN,
    SLIDE_COOLDOWN,
    SLIDE_DURATION,
    PLAYER_SLIDE_EYE_OFFSET as SLIDE_EYE_OFFSET,
    SLIDE_HEIGHT,
    SLIDE_INIT_SPEED,
    SLIDE_INIT_SPEED_STAMIN,
    SLIDE_STAMINA_COST,
    SPRINT_MULT,
    STANDING_HEIGHT,
    WEAPON_QUALITY_BASE,
    ZGAP_MAX_RANGE,
    ZONE_TO_IDX,
)
from model_v4 import NN_V4_INPUT_SIZE, SQUAD_PRIV_SIZE, SQUAD_RND_FEAT_SIZE, SQUAD_SIZE

MAX_ZOMBIES_SQ = 34
MAX_HELLHOUNDS_SQ = 10
BLEEDOUT_DURATION = 30.0
REVIVE_CHANNEL_TIME = 3.0
REVIVE_REACH = 2.65
NGU_TABLE_BUCKETS = 256
FRONTIER_CAPACITY = 192

SQUAD_SPAWN_OFFSETS = (
    (0.0, 0.0),
    (-1.8, 0.8),
    (1.8, 0.8),
    (0.0, 1.9),
)


class VectorizedSquadZombiesEnv:
    """
    Pure-PyTorch CUDA 4-AI Squad Co-Op simulator (`S` parallel squads = `S * 4` agents).
    All agent state tensors have shape `[S, 4]` (flattened cleanly to `[N]` where `N = S * 4` for the GRU policy),
    while shared world tensors (doors, power, relays, traps, zombies, boss hazards) have shape `[S, ...]`.
    """

    def __init__(
        self,
        num_squads: int,
        device: torch.device | str = "cuda",
        dt: float = AI_DECISION_DT,
        stage: int = 1,
        max_episode_steps: int = 3600,
    ) -> None:
        self.S = int(num_squads)
        self.A = SQUAD_SIZE
        self.N = self.S * self.A
        self.device = torch.device(device)
        self.dt = float(dt)
        self.stage = int(stage)
        self.max_episode_steps = int(max_episode_steps)

        data = json.loads((Path(__file__).parent / "map_export.json").read_text(encoding="utf-8"))
        self.map_data = data
        dev = self.device

        # Static + Door + Door-Linked Crouch Vent Grate colliders (exact 1:1 parity with MapBuilder.ts!)
        walls = data["walls"]
        doors = data["doors"]
        vents = data.get("ventGrates", [])
        self.num_doors = len(doors)
        self.num_vents = len(vents)
        self.vent_door_idx = (
            torch.tensor([int(v["linkedDoorIdx"]) for v in vents], dtype=torch.long, device=dev)
            if self.num_vents > 0
            else torch.zeros(0, dtype=torch.long, device=dev)
        )
        self.door_bits = (1 << torch.arange(self.num_doors, device=dev, dtype=torch.long))
        self.door_zA = torch.tensor([ZONE_TO_IDX[d["connects"][0]] for d in doors], dtype=torch.long, device=dev)
        self.door_zB = torch.tensor([ZONE_TO_IDX[d["connects"][1]] for d in doors], dtype=torch.long, device=dev)
        self.door_x = torch.tensor([float(d["x"]) for d in doors], dtype=torch.float32, device=dev)
        self.door_z = torch.tensor([float(d["z"]) for d in doors], dtype=torch.float32, device=dev)
        self.door_cost = torch.tensor([float(d["cost"]) for d in doors], dtype=torch.float32, device=dev)

        walk_cols = [w for w in walls if w["maxY"] > 0.2]
        self.num_walk_walls = len(walk_cols)
        all_walk = walk_cols + doors + vents
        self.wcol_min_x = torch.tensor([c["minX"] for c in all_walk], dtype=torch.float32, device=dev)
        self.wcol_max_x = torch.tensor([c["maxX"] for c in all_walk], dtype=torch.float32, device=dev)
        self.wcol_min_y = torch.tensor([c["minY"] for c in all_walk], dtype=torch.float32, device=dev)
        self.wcol_max_y = torch.tensor([c["maxY"] for c in all_walk], dtype=torch.float32, device=dev)
        self.wcol_min_z = torch.tensor([c["minZ"] for c in all_walk], dtype=torch.float32, device=dev)
        self.wcol_max_z = torch.tensor([c["maxZ"] for c in all_walk], dtype=torch.float32, device=dev)

        bul_cols = [w for w in walls if w.get("blocksBullets", True) and w["maxY"] >= 0.4]
        self.num_bul_walls = len(bul_cols)
        all_bul = bul_cols + doors + vents
        self.bcol_min_x = torch.tensor([c["minX"] for c in all_bul], dtype=torch.float32, device=dev)
        self.bcol_max_x = torch.tensor([c["maxX"] for c in all_bul], dtype=torch.float32, device=dev)
        self.bcol_min_y = torch.tensor([c["minY"] for c in all_bul], dtype=torch.float32, device=dev)
        self.bcol_max_y = torch.tensor([c["maxY"] for c in all_bul], dtype=torch.float32, device=dev)
        self.bcol_min_z = torch.tensor([c["minZ"] for c in all_bul], dtype=torch.float32, device=dev)
        self.bcol_max_z = torch.tensor([c["maxZ"] for c in all_bul], dtype=torch.float32, device=dev)

        # Relays (3) & Corridor Traps (2)
        relays = data["overrideRelays"]
        self.num_relays = len(relays)
        self.relay_x = torch.tensor([float(r["x"]) for r in relays], dtype=torch.float32, device=dev)
        self.relay_z = torch.tensor([float(r["z"]) for r in relays], dtype=torch.float32, device=dev)
        self.relay_zone = torch.tensor([ZONE_TO_IDX[r["zone"]] for r in relays], dtype=torch.long, device=dev)
        self.relay_dur = torch.tensor([float(r["chargeDuration"]) for r in relays], dtype=torch.float32, device=dev)

        traps = data["corridorTraps"]
        self.num_traps = len(traps)
        self.ctrap_sx = torch.tensor([float(t["switchX"]) for t in traps], dtype=torch.float32, device=dev)
        self.ctrap_sz = torch.tensor([float(t["switchZ"]) for t in traps], dtype=torch.float32, device=dev)
        self.ctrap_minx = torch.tensor([float(t["minX"]) for t in traps], dtype=torch.float32, device=dev)
        self.ctrap_maxx = torch.tensor([float(t["maxX"]) for t in traps], dtype=torch.float32, device=dev)
        self.ctrap_minz = torch.tensor([float(t["minZ"]) for t in traps], dtype=torch.float32, device=dev)
        self.ctrap_maxz = torch.tensor([float(t["maxZ"]) for t in traps], dtype=torch.float32, device=dev)
        self.ctrap_cost = torch.tensor([float(t["cost"]) for t in traps], dtype=torch.float32, device=dev)
        self.ctrap_dur = torch.tensor([float(t["duration"]) for t in traps], dtype=torch.float32, device=dev)
        self.ctrap_cd = torch.tensor([float(t["cooldown"]) for t in traps], dtype=torch.float32, device=dev)

        # Nav graph (58 nodes — zombie pathfinding ONLY, never given to actor!)
        ng = data["navGraph"]
        self.num_nav_nodes = len(ng["nodes"])
        self.nav_x = torch.tensor([n["x"] for n in ng["nodes"]], dtype=torch.float32, device=dev)
        self.nav_z = torch.tensor([n["z"] for n in ng["nodes"]], dtype=torch.float32, device=dev)
        self.nav_zone = torch.tensor([n["zoneIdx"] for n in ng["nodes"]], dtype=torch.long, device=dev)
        self.nav_next_hop = torch.tensor(ng["nextHop"], dtype=torch.long, device=dev)
        self.zone_node_mask = torch.zeros((NUM_ZONES, self.num_nav_nodes), dtype=torch.bool, device=dev)
        for z_idx in range(NUM_ZONES):
            for n_id in ng["zoneNodeIndices"][z_idx]:
                self.zone_node_mask[z_idx, n_id] = True

        # Barriers & Hellhound spawns
        barriers = data["barriers"]
        self.num_barriers = len(barriers)
        self.bar_zone = torch.tensor([ZONE_TO_IDX[b["zone"]] for b in barriers], dtype=torch.long, device=dev)
        self.bar_spawn_x = torch.tensor([b["insidePos"]["x"] for b in barriers], dtype=torch.float32, device=dev)
        self.bar_spawn_z = torch.tensor([b["insidePos"]["z"] for b in barriers], dtype=torch.float32, device=dev)

        hh_spawns = data["hellhoundSpawns"]
        self.num_hh_spawns = len(hh_spawns)
        self.hh_spawn_zone = torch.tensor([ZONE_TO_IDX[h["zone"]] for h in hh_spawns], dtype=torch.long, device=dev)
        self.hh_spawn_x = torch.tensor([h["x"] for h in hh_spawns], dtype=torch.float32, device=dev)
        self.hh_spawn_z = torch.tensor([h["z"] for h in hh_spawns], dtype=torch.float32, device=dev)

        # Weapons table
        weapons_dict: dict[str, Any] = data["weapons"]
        self.weapon_ids = list(weapons_dict.keys())
        self.weapon_id_to_idx = {wid: i for i, wid in enumerate(self.weapon_ids)}
        self.w_dmg = torch.tensor([weapons_dict[w]["damage"] for w in self.weapon_ids], dtype=torch.float32, device=dev)
        self.w_pap_dmg = torch.tensor([weapons_dict[w]["papDamage"] for w in self.weapon_ids], dtype=torch.float32, device=dev)
        self.w_hs_mult = torch.tensor([weapons_dict[w]["headshotMultiplier"] for w in self.weapon_ids], dtype=torch.float32, device=dev)
        self.w_rpm = torch.tensor([weapons_dict[w]["rpm"] for w in self.weapon_ids], dtype=torch.float32, device=dev)
        self.w_pap_rpm = torch.tensor([weapons_dict[w]["papRpm"] for w in self.weapon_ids], dtype=torch.float32, device=dev)
        self.w_mag = torch.tensor([weapons_dict[w]["magSize"] for w in self.weapon_ids], dtype=torch.float32, device=dev)
        self.w_pap_mag = torch.tensor([weapons_dict[w]["papMagSize"] for w in self.weapon_ids], dtype=torch.float32, device=dev)
        self.w_res = torch.tensor([weapons_dict[w]["maxReserve"] for w in self.weapon_ids], dtype=torch.float32, device=dev)
        self.w_pap_res = torch.tensor([weapons_dict[w]["papMaxReserve"] for w in self.weapon_ids], dtype=torch.float32, device=dev)
        self.w_reload = torch.tensor([weapons_dict[w]["reloadTime"] for w in self.weapon_ids], dtype=torch.float32, device=dev)
        self.w_pellets = torch.tensor([weapons_dict[w]["pellets"] for w in self.weapon_ids], dtype=torch.float32, device=dev)
        self.w_pen = torch.tensor([weapons_dict[w]["penetration"] for w in self.weapon_ids], dtype=torch.long, device=dev)
        self.w_pap_pen = torch.tensor([weapons_dict[w]["papPenetration"] for w in self.weapon_ids], dtype=torch.long, device=dev)
        self.w_hip_spread = torch.tensor([weapons_dict[w]["hipSpread"] for w in self.weapon_ids], dtype=torch.float32, device=dev)
        self.w_ads_spread = torch.tensor([weapons_dict[w]["adsSpread"] for w in self.weapon_ids], dtype=torch.float32, device=dev)
        self.w_recoil_p = torch.tensor([weapons_dict[w]["recoilPitch"] for w in self.weapon_ids], dtype=torch.float32, device=dev)
        self.w_move = torch.tensor([weapons_dict[w]["moveSpeedMult"] for w in self.weapon_ids], dtype=torch.float32, device=dev)
        self.w_range = torch.tensor([weapons_dict[w]["range"] for w in self.weapon_ids], dtype=torch.float32, device=dev)
        self.w_base_qual = torch.tensor([WEAPON_QUALITY_BASE.get(w, 0.30) for w in self.weapon_ids], dtype=torch.float32, device=dev)
        self.w_is_thunder = torch.tensor([weapons_dict[w]["weaponClass"] == "wonder_thunder" for w in self.weapon_ids], dtype=torch.bool, device=dev)
        self.w_splash_r = torch.tensor([weapons_dict[w].get("splashRadius", 0.0) for w in self.weapon_ids], dtype=torch.float32, device=dev)
        self.w_pap_splash_r = torch.tensor([weapons_dict[w].get("papSplashRadius", 0.0) for w in self.weapon_ids], dtype=torch.float32, device=dev)
        self.w_splash_d = torch.tensor([weapons_dict[w].get("splashDamage", 0.0) for w in self.weapon_ids], dtype=torch.float32, device=dev)
        self.w_pap_splash_d = torch.tensor([weapons_dict[w].get("papSplashDamage", 0.0) for w in self.weapon_ids], dtype=torch.float32, device=dev)

        self.good_weapons = torch.tensor(
            [self.weapon_id_to_idx[w] for w in ("mp40", "stg44", "ak74u", "galil", "ppsh41", "rpk", "mg42", "raygun")],
            dtype=torch.long,
            device=dev,
        )

        # Unified interactable object table (Doors, Power, Perks, PaP, Wall-Buys, Armor Bench, Ammo Cache, Relays, Corridor Traps)
        # Kind codes: 0=door, 1=power, 2=perk, 3=pap, 4=wallbuy, 6=armor_bench, 7=ammo_cache, 8=relay, 9=corridor_trap
        obj_x, obj_z, obj_kind, obj_cost, obj_zone, obj_sub, obj_reach = [], [], [], [], [], [], []
        for di, d in enumerate(doors):
            obj_x.append(d["x"]); obj_z.append(d["z"]); obj_kind.append(0)
            obj_cost.append(d["cost"]); obj_zone.append(ZONE_TO_IDX[d["connects"][0]]); obj_sub.append(di); obj_reach.append(3.15)
        ps = data["powerSwitch"]
        obj_x.append(ps["x"]); obj_z.append(ps["z"]); obj_kind.append(1)
        obj_cost.append(0.0); obj_zone.append(ZONE_TO_IDX[ps["zone"]]); obj_sub.append(0); obj_reach.append(2.9)
        perks_cfg = data["perks"]
        for pm in data["perkMachines"]:
            pinfo = perks_cfg[pm["id"]]
            obj_x.append(pm["x"]); obj_z.append(pm["z"]); obj_kind.append(2)
            obj_cost.append(pinfo["cost"]); obj_zone.append(ZONE_TO_IDX[pm["zone"]]); obj_sub.append(PERK_BIT[pm["id"]]); obj_reach.append(2.85)
        pap = data["packAPunch"]
        obj_x.append(pap["x"]); obj_z.append(pap["z"]); obj_kind.append(3)
        obj_cost.append(pap["cost"]); obj_zone.append(ZONE_TO_IDX[pap["zone"]]); obj_sub.append(0); obj_reach.append(2.9)
        for wb in data["wallBuys"]:
            obj_x.append(wb["x"]); obj_z.append(wb["z"]); obj_kind.append(4)
            obj_cost.append(wb["cost"]); obj_zone.append(ZONE_TO_IDX[wb["zone"]]); obj_sub.append(self.weapon_id_to_idx[wb["weaponId"]]); obj_reach.append(2.85)
        for ab in data["armorBenches"]:
            obj_x.append(ab["x"]); obj_z.append(ab["z"]); obj_kind.append(6)
            obj_cost.append(1000.0); obj_zone.append(ZONE_TO_IDX[ab["zone"]]); obj_sub.append(0); obj_reach.append(2.85)
        for ac in data["ammoCaches"]:
            obj_x.append(ac["x"]); obj_z.append(ac["z"]); obj_kind.append(7)
            obj_cost.append(500.0); obj_zone.append(ZONE_TO_IDX[ac["zone"]]); obj_sub.append(0); obj_reach.append(2.85)
        for ri, r in enumerate(relays):
            obj_x.append(r["x"]); obj_z.append(r["z"]); obj_kind.append(8)
            obj_cost.append(0.0); obj_zone.append(ZONE_TO_IDX[r["zone"]]); obj_sub.append(ri); obj_reach.append(2.9)
        for ti, t in enumerate(traps):
            obj_x.append(t["switchX"]); obj_z.append(t["switchZ"]); obj_kind.append(9)
            obj_cost.append(t["cost"]); obj_zone.append(ZONE_TO_IDX[t["zone"]]); obj_sub.append(ti); obj_reach.append(2.8)

        self.num_objs = len(obj_x)
        self.obj_x = torch.tensor(obj_x, dtype=torch.float32, device=dev)
        self.obj_z = torch.tensor(obj_z, dtype=torch.float32, device=dev)
        self.obj_kind = torch.tensor(obj_kind, dtype=torch.long, device=dev)
        self.obj_cost = torch.tensor(obj_cost, dtype=torch.float32, device=dev)
        self.obj_zone = torch.tensor(obj_zone, dtype=torch.long, device=dev)
        self.obj_sub = torch.tensor(obj_sub, dtype=torch.long, device=dev)
        self.obj_reach = torch.tensor(obj_reach, dtype=torch.float32, device=dev)
        self.obj_is_door = self.obj_kind == 0
        self.obj_sub_door = self.obj_sub.clamp(0, self.num_doors - 1)
        self.obj_sub_wpn = self.obj_sub.clamp(0, len(self.weapon_ids) - 1)
        self.obj_sub_relay = self.obj_sub.clamp(0, self.num_relays - 1)
        self.obj_sub_trap = self.obj_sub.clamp(0, self.num_traps - 1)
        perk_req = torch.zeros(self.num_objs, dtype=torch.bool, device=dev)
        for oi in range(self.num_objs):
            if obj_kind[oi] == 2 and obj_sub[oi] != PERK_BIT["quick_revive"]:
                perk_req[oi] = True
        self.obj_perk_needs_pwr = perk_req

        # 12 Lidar ray angles
        lidar_ang = torch.arange(12, dtype=torch.float32, device=dev) * (math.pi / 6.0)
        self.lidar_cos = torch.cos(lidar_ang)
        self.lidar_sin = torch.sin(lidar_ang)

        # Role one-hot constant [4, 4] and peer index table [4, 3]
        self.role_onehot = torch.eye(4, dtype=torch.float32, device=dev)
        self.peer_idx = torch.tensor(
            [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]],
            dtype=torch.long,
            device=dev,
        )
        self.spawn_off_x = torch.tensor([o[0] for o in SQUAD_SPAWN_OFFSETS], dtype=torch.float32, device=dev)
        self.spawn_off_z = torch.tensor([o[1] for o in SQUAD_SPAWN_OFFSETS], dtype=torch.float32, device=dev)

        # Row indices & cached constant wall masks (zero per-tick allocs!)
        self.s_idx = torch.arange(self.S, device=dev)
        self.n_idx = torch.arange(self.N, device=dev)
        self._ones_walk_m = torch.ones((self.S, self.num_walk_walls), dtype=torch.bool, device=dev)
        self._ones_bul_m = torch.ones((self.S, self.num_bul_walls), dtype=torch.bool, device=dev)

        # Stratified Go-Explore Frontier Archive (fixed per-tier pools: 64 Power/Revive, 64 Relay-Done, 64 Warden!)
        self.frontier_count = 0
        self.frontier_valid = torch.zeros(FRONTIER_CAPACITY, dtype=torch.bool, device=dev)
        self.frontier_tier = torch.zeros(FRONTIER_CAPACITY, dtype=torch.long, device=dev)
        self.fr_tier_cursor = [0, 0, 0]
        self.fr_px = torch.zeros((FRONTIER_CAPACITY, 4), dtype=torch.float32, device=dev)
        self.fr_pz = torch.zeros((FRONTIER_CAPACITY, 4), dtype=torch.float32, device=dev)
        self.fr_yaw = torch.zeros((FRONTIER_CAPACITY, 4), dtype=torch.float32, device=dev)
        self.fr_points = torch.zeros((FRONTIER_CAPACITY, 4), dtype=torch.float32, device=dev)
        self.fr_w_idx = torch.zeros((FRONTIER_CAPACITY, 4), dtype=torch.long, device=dev)
        self.fr_w_pap = torch.zeros((FRONTIER_CAPACITY, 4), dtype=torch.long, device=dev)
        self.fr_w2_idx = torch.full((FRONTIER_CAPACITY, 4), -1, dtype=torch.long, device=dev)
        self.fr_w2_pap = torch.zeros((FRONTIER_CAPACITY, 4), dtype=torch.long, device=dev)
        self.fr_perks = torch.zeros((FRONTIER_CAPACITY, 4), dtype=torch.long, device=dev)
        self.fr_armor = torch.zeros((FRONTIER_CAPACITY, 4), dtype=torch.float32, device=dev)
        self.fr_doors = torch.zeros((FRONTIER_CAPACITY, self.num_doors), dtype=torch.bool, device=dev)
        self.fr_power = torch.zeros(FRONTIER_CAPACITY, dtype=torch.bool, device=dev)
        self.fr_relay_state = torch.zeros((FRONTIER_CAPACITY, self.num_relays), dtype=torch.long, device=dev)
        self.fr_relay_boss_cnt = torch.zeros(FRONTIER_CAPACITY, dtype=torch.long, device=dev)
        self.fr_mission_stage = torch.zeros(FRONTIER_CAPACITY, dtype=torch.long, device=dev)
        self.fr_round = torch.ones(FRONTIER_CAPACITY, dtype=torch.long, device=dev)

        self.reset(seed=2028, stage=stage)

    # ========================================================================
    # Weapon Power & Stat Helpers (exact 1:1 parity with src/config/weapons.ts!)
    # ========================================================================

    def _w_power(self, w_idx: torch.Tensor, pap_tier: torch.Tensor) -> torch.Tensor:
        return (self.w_base_qual[w_idx] * 0.70 + pap_tier.clamp(0, 3).float() * 0.10).clamp(0.0, 1.0)

    def _w_mag_max(self, w_idx: torch.Tensor, pap_tier: torch.Tensor) -> torch.Tensor:
        m_mult = torch.where(pap_tier >= 3, 1.35, torch.where(pap_tier == 2, 1.20, 1.0))
        return torch.where(pap_tier > 0, (self.w_pap_mag[w_idx] * m_mult).round(), self.w_mag[w_idx])

    def _w_res_max(self, w_idx: torch.Tensor, pap_tier: torch.Tensor) -> torch.Tensor:
        r_mult = torch.where(pap_tier >= 3, 1.35, torch.where(pap_tier == 2, 1.20, 1.0))
        return torch.where(pap_tier > 0, (self.w_pap_res[w_idx] * r_mult).round(), self.w_res[w_idx])

    def _w_damage(self, w_idx: torch.Tensor, pap_tier: torch.Tensor) -> torch.Tensor:
        t_mult = torch.where(pap_tier >= 3, 2.45, torch.where(pap_tier == 2, 1.65, 1.0))
        return torch.where(pap_tier > 0, self.w_pap_dmg[w_idx] * t_mult, self.w_dmg[w_idx])

    def _w_rpm(self, w_idx: torch.Tensor, pap_tier: torch.Tensor) -> torch.Tensor:
        rpm_mult = torch.where(pap_tier >= 3, 1.14, torch.where(pap_tier == 2, 1.07, 1.0))
        return torch.where(pap_tier > 0, self.w_pap_rpm[w_idx] * rpm_mult, self.w_rpm[w_idx])

    def _w_pap_cost(self, pap_tier: torch.Tensor) -> torch.Tensor:
        return torch.where(pap_tier == 0, 5000.0, torch.where(pap_tier == 1, 12000.0, 25000.0))

    def _eye_y(self) -> torch.Tensor:
        return self.py + torch.where(
            self.is_downed,
            torch.full_like(self.py, 0.55),
            torch.where(
                self.is_sliding,
                torch.full_like(self.py, SLIDE_EYE_OFFSET),
                torch.where(self.is_crouching, torch.full_like(self.py, CROUCH_EYE_OFFSET), torch.full_like(self.py, PLAYER_EYE_OFFSET)),
            ),
        )

    def _player_height(self) -> torch.Tensor:
        return torch.where(
            self.is_downed,
            torch.full_like(self.py, 0.90),
            torch.where(
                self.is_sliding,
                torch.full_like(self.py, SLIDE_HEIGHT),
                torch.where(self.is_crouching, torch.full_like(self.py, CROUCH_HEIGHT), torch.full_like(self.py, STANDING_HEIGHT)),
            ),
        )

    def set_stage(self, stage: int, max_episode_steps: int | None = None) -> None:
        self.stage = int(stage)
        if max_episode_steps is not None:
            self.max_episode_steps = int(max_episode_steps)

    # ========================================================================
    # Reset, Go-Explore Frontier Replay & Adversarial Scenarios
    # ========================================================================

    def reset(self, seed: int = 2028, stage: int | None = None) -> torch.Tensor:
        if stage is not None:
            self.stage = int(stage)
        torch.manual_seed(seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        S, A, dev = self.S, self.A, self.device
        # Per-agent tensors [S, 4]
        self.px = torch.zeros((S, A), dtype=torch.float32, device=dev)
        self.py = torch.zeros((S, A), dtype=torch.float32, device=dev)
        self.pz = torch.zeros((S, A), dtype=torch.float32, device=dev)
        self.vx = torch.zeros((S, A), dtype=torch.float32, device=dev)
        self.vy = torch.zeros((S, A), dtype=torch.float32, device=dev)
        self.vz = torch.zeros((S, A), dtype=torch.float32, device=dev)
        self.yaw = torch.zeros((S, A), dtype=torch.float32, device=dev)
        self.pitch = torch.zeros((S, A), dtype=torch.float32, device=dev)
        self.stuck_level = torch.zeros((S, A), dtype=torch.float32, device=dev)

        self.is_grounded = torch.ones((S, A), dtype=torch.bool, device=dev)
        self.is_sprinting = torch.zeros((S, A), dtype=torch.bool, device=dev)
        self.is_crouching = torch.zeros((S, A), dtype=torch.bool, device=dev)
        self.is_sliding = torch.zeros((S, A), dtype=torch.bool, device=dev)
        self.slide_timer = torch.zeros((S, A), dtype=torch.float32, device=dev)
        self.slide_cd = torch.zeros((S, A), dtype=torch.float32, device=dev)
        self.slide_dir_x = torch.zeros((S, A), dtype=torch.float32, device=dev)
        self.slide_dir_z = torch.full((S, A), -1.0, dtype=torch.float32, device=dev)
        self.phd_blast_used = torch.zeros((S, A), dtype=torch.bool, device=dev)

        self.prev_jump = torch.zeros((S, A), dtype=torch.bool, device=dev)
        self.prev_crouch = torch.zeros((S, A), dtype=torch.bool, device=dev)
        self.prev_sprint = torch.zeros((S, A), dtype=torch.bool, device=dev)
        self.prev_monkey = torch.zeros((S, A), dtype=torch.bool, device=dev)
        self.prev_field = torch.zeros((S, A), dtype=torch.bool, device=dev)

        self.hp = torch.full((S, A), 100.0, dtype=torch.float32, device=dev)
        self.max_hp = torch.full((S, A), 100.0, dtype=torch.float32, device=dev)
        self.armor = torch.zeros((S, A), dtype=torch.float32, device=dev)
        self.hit_grace_t = torch.zeros((S, A), dtype=torch.float32, device=dev)
        self.dmg_cd = torch.full((S, A), 10.0, dtype=torch.float32, device=dev)
        self.stamina = torch.full((S, A), 100.0, dtype=torch.float32, device=dev)
        self.max_stamina = torch.full((S, A), 100.0, dtype=torch.float32, device=dev)
        self.sprint_exhausted = torch.zeros((S, A), dtype=torch.bool, device=dev)
        self.sprint_regen_delay = torch.zeros((S, A), dtype=torch.float32, device=dev)

        self.is_downed = torch.zeros((S, A), dtype=torch.bool, device=dev)
        self.bleedout_t = torch.full((S, A), BLEEDOUT_DURATION, dtype=torch.float32, device=dev)
        self.revive_prog = torch.zeros((S, A), dtype=torch.float32, device=dev)

        self.points = torch.full((S, A), 500.0, dtype=torch.float32, device=dev)
        self.total_points = torch.full((S, A), 500.0, dtype=torch.float32, device=dev)
        self.perks_mask = torch.zeros((S, A), dtype=torch.long, device=dev)

        self.w_idx = torch.zeros((S, A), dtype=torch.long, device=dev)
        self.w_pap_tier = torch.zeros((S, A), dtype=torch.long, device=dev)
        self.w2_idx = torch.full((S, A), -1, dtype=torch.long, device=dev)
        self.w2_pap_tier = torch.zeros((S, A), dtype=torch.long, device=dev)
        self.mag = torch.zeros((S, A), dtype=torch.float32, device=dev)
        self.reserve = torch.zeros((S, A), dtype=torch.float32, device=dev)
        self.w2_mag = torch.zeros((S, A), dtype=torch.float32, device=dev)
        self.w2_res = torch.zeros((S, A), dtype=torch.float32, device=dev)
        self.best_weapon_power = torch.zeros((S, A), dtype=torch.float32, device=dev)

        self.reload_t = torch.zeros((S, A), dtype=torch.float32, device=dev)
        self.reload_start_low = torch.zeros((S, A), dtype=torch.bool, device=dev)
        self.fire_cd = torch.zeros((S, A), dtype=torch.float32, device=dev)
        self.knife_cd = torch.zeros((S, A), dtype=torch.float32, device=dev)
        self.interact_cd = torch.zeros((S, A), dtype=torch.float32, device=dev)
        self.grenade_cd = torch.zeros((S, A), dtype=torch.float32, device=dev)
        self.switch_cd = torch.zeros((S, A), dtype=torch.float32, device=dev)
        self.grenades = torch.full((S, A), 2.0, dtype=torch.float32, device=dev)
        self.monkey_bombs = torch.zeros((S, A), dtype=torch.float32, device=dev)

        # Field Upgrades
        self.field_charge = torch.full((S, A), 0.25, dtype=torch.float32, device=dev)
        self.field_active_t = torch.zeros((S, A), dtype=torch.float32, device=dev)

        # NGU Per-Episode Visit Table [S, 4, 256]
        self.ep_visits = torch.zeros((S, A, NGU_TABLE_BUCKETS), dtype=torch.float32, device=dev)
        self.last_ngu_r = torch.zeros((S, A), dtype=torch.float32, device=dev)
        self.last_head_align = torch.zeros((S, A), dtype=torch.float32, device=dev)

        # Shared Squad World State [S]
        self.done = torch.zeros(S, dtype=torch.bool, device=dev)
        self.ep_steps = torch.zeros(S, dtype=torch.long, device=dev)
        self.survival_t = torch.zeros(S, dtype=torch.float32, device=dev)
        self.doors_open = torch.zeros((S, self.num_doors), dtype=torch.bool, device=dev)
        self.zones_unlocked = torch.zeros((S, NUM_ZONES), dtype=torch.bool, device=dev)
        self.power_on = torch.zeros(S, dtype=torch.bool, device=dev)
        self.mission_stage = torch.zeros(S, dtype=torch.long, device=dev)  # 0=Power,1=Relays,2=Warden,3=Done
        self.mission_completed = torch.zeros(S, dtype=torch.bool, device=dev)
        self.warden_spawned = torch.zeros(S, dtype=torch.bool, device=dev)

        # 3 Relays [S, 3]: state 0=locked, 1=ready, 2=charging, 3=done
        self.relay_state = torch.zeros((S, self.num_relays), dtype=torch.long, device=dev)
        self.relay_prog = torch.zeros((S, self.num_relays), dtype=torch.float32, device=dev)
        self.relay_boss_cnt = torch.zeros(S, dtype=torch.long, device=dev)

        # 2 Corridor Traps [S, 2]
        self.ctrap_act_t = torch.zeros((S, self.num_traps), dtype=torch.float32, device=dev)
        self.ctrap_cd_t = torch.zeros((S, self.num_traps), dtype=torch.float32, device=dev)

        # Shared Monkey Bomb & Raid Boss Hazard Rings
        self.monkey_timer = torch.zeros(S, dtype=torch.float32, device=dev)
        self.monkey_x = torch.zeros(S, dtype=torch.float32, device=dev)
        self.monkey_z = torch.zeros(S, dtype=torch.float32, device=dev)
        self.pillar_t = torch.zeros(S, dtype=torch.float32, device=dev)
        self.pillar_x = torch.zeros(S, dtype=torch.float32, device=dev)
        self.pillar_z = torch.zeros(S, dtype=torch.float32, device=dev)
        self.shock_t = torch.zeros(S, dtype=torch.float32, device=dev)
        self.shock_x = torch.zeros(S, dtype=torch.float32, device=dev)
        self.shock_z = torch.zeros(S, dtype=torch.float32, device=dev)
        self.boss_sp_cd = torch.full((S,), 4.5, dtype=torch.float32, device=dev)

        # Wave & Zombies [S, MAX_ZOMBIES_SQ]
        self.round_num = torch.ones(S, dtype=torch.long, device=dev)
        self.z_to_spawn = torch.full((S,), 9, dtype=torch.long, device=dev)
        self.boss_to_spawn = torch.zeros(S, dtype=torch.long, device=dev)
        self.spawn_cd = torch.full((S,), 0.6, dtype=torch.float32, device=dev)
        self.between_round_t = torch.zeros(S, dtype=torch.float32, device=dev)

        self.z_alive = torch.zeros((S, MAX_ZOMBIES_SQ), dtype=torch.bool, device=dev)
        self.z_x = torch.zeros((S, MAX_ZOMBIES_SQ), dtype=torch.float32, device=dev)
        self.z_z = torch.zeros((S, MAX_ZOMBIES_SQ), dtype=torch.float32, device=dev)
        self.z_vx = torch.zeros((S, MAX_ZOMBIES_SQ), dtype=torch.float32, device=dev)
        self.z_vz = torch.zeros((S, MAX_ZOMBIES_SQ), dtype=torch.float32, device=dev)
        self.z_kb_x = torch.zeros((S, MAX_ZOMBIES_SQ), dtype=torch.float32, device=dev)
        self.z_kb_z = torch.zeros((S, MAX_ZOMBIES_SQ), dtype=torch.float32, device=dev)
        self.z_hp = torch.zeros((S, MAX_ZOMBIES_SQ), dtype=torch.float32, device=dev)
        self.z_max_hp = torch.ones((S, MAX_ZOMBIES_SQ), dtype=torch.float32, device=dev)
        self.z_speed = torch.zeros((S, MAX_ZOMBIES_SQ), dtype=torch.float32, device=dev)
        self.z_head_y = torch.full((S, MAX_ZOMBIES_SQ), 1.64, dtype=torch.float32, device=dev)
        self.z_height = torch.full((S, MAX_ZOMBIES_SQ), 1.78, dtype=torch.float32, device=dev)
        self.z_radius = torch.full((S, MAX_ZOMBIES_SQ), 0.36, dtype=torch.float32, device=dev)
        self.z_atk_dmg = torch.full((S, MAX_ZOMBIES_SQ), 45.0, dtype=torch.float32, device=dev)
        self.z_atk_rng = torch.full((S, MAX_ZOMBIES_SQ), 1.52, dtype=torch.float32, device=dev)
        self.z_atk_cd = torch.zeros((S, MAX_ZOMBIES_SQ), dtype=torch.float32, device=dev)
        self.z_is_boss = torch.zeros((S, MAX_ZOMBIES_SQ), dtype=torch.long, device=dev)  # 0=reg,1=panzer,2=tesla,3=warden
        self.z_boss_phase = torch.ones((S, MAX_ZOMBIES_SQ), dtype=torch.long, device=dev)
        self.z_is_hound = torch.zeros((S, MAX_ZOMBIES_SQ), dtype=torch.bool, device=dev)

        # Powerups [S, MAX_POWERUPS]
        self.pu_active = torch.zeros((S, MAX_POWERUPS), dtype=torch.bool, device=dev)
        self.pu_x = torch.zeros((S, MAX_POWERUPS), dtype=torch.float32, device=dev)
        self.pu_z = torch.zeros((S, MAX_POWERUPS), dtype=torch.float32, device=dev)
        self.pu_type = torch.zeros((S, MAX_POWERUPS), dtype=torch.long, device=dev)
        self.pu_timer = torch.zeros((S, MAX_POWERUPS), dtype=torch.float32, device=dev)
        self.insta_kill_t = torch.zeros(S, dtype=torch.float32, device=dev)
        self.double_pts_t = torch.zeros(S, dtype=torch.float32, device=dev)

        # Telemetry per squad [S]
        self.sq_kills = torch.zeros(S, dtype=torch.float32, device=dev)
        self.sq_headshots = torch.zeros(S, dtype=torch.float32, device=dev)
        self.sq_shots = torch.zeros(S, dtype=torch.float32, device=dev)
        self.sq_hits = torch.zeros(S, dtype=torch.float32, device=dev)
        self.sq_wall_shots = torch.zeros(S, dtype=torch.float32, device=dev)
        self.sq_revives = torch.zeros(S, dtype=torch.float32, device=dev)
        self.sq_field_uses = torch.zeros(S, dtype=torch.float32, device=dev)
        self.sq_doors_cnt = torch.zeros(S, dtype=torch.float32, device=dev)
        self.sq_perks_cnt = torch.zeros(S, dtype=torch.float32, device=dev)
        self.sq_pap_cnt = torch.zeros(S, dtype=torch.float32, device=dev)
        self.sq_relays_cnt = torch.zeros(S, dtype=torch.float32, device=dev)
        self.sq_boss_kills = torch.zeros(S, dtype=torch.float32, device=dev)
        self.sq_traps_used = torch.zeros(S, dtype=torch.float32, device=dev)
        self.sq_slides = torch.zeros(S, dtype=torch.float32, device=dev)
        self.sq_downgrades = torch.zeros(S, dtype=torch.float32, device=dev)
        self.sq_monkeys = torch.zeros(S, dtype=torch.float32, device=dev)
        self.sq_melee_kills = torch.zeros(S, dtype=torch.float32, device=dev)
        self.sq_grenade_kills = torch.zeros(S, dtype=torch.float32, device=dev)
        self.sq_pu_cnt = torch.zeros(S, dtype=torch.float32, device=dev)
        self.sq_weapons_cnt = torch.zeros(S, dtype=torch.float32, device=dev)

        self.reset_mask(torch.ones(S, dtype=torch.bool, device=dev))
        return self.get_sensors()

    @torch.no_grad()
    def record_frontier_states(self, mask: torch.Tensor, tier: int) -> None:
        """Vectorized stratified Go-Explore Frontier Archive (ZERO per-slot .item() GPU sync stalls!)."""
        idxs = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        n_cand = int(idxs.numel())
        if n_cand == 0:
            return
        pool_sz = FRONTIER_CAPACITY // 3  # 64 slots per tier: [0..63] T1, [64..127] T2, [128..191] T3
        t_idx = max(0, min(2, tier - 1))
        base = t_idx * pool_sz
        take = min(n_cand, 12, pool_sz)
        src = idxs[torch.randperm(n_cand, device=self.device)[:take]]
        cur = self.fr_tier_cursor[t_idx]
        slots = base + ((torch.arange(take, device=self.device) + cur) % pool_sz)
        self.fr_tier_cursor[t_idx] = (cur + take) % pool_sz

        self.frontier_valid[slots] = True
        self.frontier_tier[slots] = tier
        self.fr_px[slots] = self.px[src]
        self.fr_pz[slots] = self.pz[src]
        self.fr_yaw[slots] = self.yaw[src]
        self.fr_points[slots] = self.points[src]
        self.fr_w_idx[slots] = self.w_idx[src]
        self.fr_w_pap[slots] = self.w_pap_tier[src]
        self.fr_w2_idx[slots] = self.w2_idx[src]
        self.fr_w2_pap[slots] = self.w2_pap_tier[src]
        self.fr_perks[slots] = self.perks_mask[src]
        self.fr_armor[slots] = self.armor[src]
        self.fr_doors[slots] = self.doors_open[src]
        self.fr_power[slots] = self.power_on[src]
        self.fr_relay_state[slots] = self.relay_state[src]
        self.fr_relay_boss_cnt[slots] = self.relay_boss_cnt[src]
        self.fr_mission_stage[slots] = self.mission_stage[src]
        self.fr_round[slots] = self.round_num[src]
        self.frontier_count = int(self.frontier_valid.sum().item())

    def reset_mask(self, mask: torch.Tensor) -> None:
        if not mask.any():
            return
        S, A, dev = self.S, self.A, self.device
        sp = self.map_data["playerSpawn"]
        m1911 = self.weapon_id_to_idx["m1911"]

        new_px = float(sp["x"]) + self.spawn_off_x[None, :].expand(S, A).clone()
        new_pz = float(sp["z"]) + self.spawn_off_z[None, :].expand(S, A).clone()
        new_yaw = torch.full((S, A), float(self.map_data["playerSpawnYaw"]), dtype=torch.float32, device=dev)
        new_pts = torch.full((S, A), 500.0, dtype=torch.float32, device=dev)
        new_w = torch.full((S, A), m1911, dtype=torch.long, device=dev)
        new_pap = torch.zeros((S, A), dtype=torch.long, device=dev)
        new_w2 = torch.full((S, A), -1, dtype=torch.long, device=dev)
        new_w2_pap = torch.zeros((S, A), dtype=torch.long, device=dev)
        new_perks = torch.zeros((S, A), dtype=torch.long, device=dev)
        new_armor = torch.zeros((S, A), dtype=torch.float32, device=dev)
        new_doors = torch.zeros((S, self.num_doors), dtype=torch.bool, device=dev)
        new_power = torch.zeros(S, dtype=torch.bool, device=dev)
        new_rstate = torch.zeros((S, self.num_relays), dtype=torch.long, device=dev)
        new_rboss = torch.zeros(S, dtype=torch.long, device=dev)
        new_mstage = torch.zeros(S, dtype=torch.long, device=dev)
        new_round = torch.ones(S, dtype=torch.long, device=dev)
        new_downed = torch.zeros((S, A), dtype=torch.bool, device=dev)
        spawn_warden_now = torch.zeros(S, dtype=torch.bool, device=dev)

        if self.stage in (1, 2, 3):
            mode_r = torch.rand(S, device=dev)
            # Authentic R1 vs Go-Explore Frontier Replay vs Tactical Mission/Boss/Rescue Drills!
            # Stage 1: 40% Auth R1, 20% Frontier, 25% Power->Relay/Boss Drill, 15% Rescue-Downed Drill
            # Stage 2: 50% Auth R1, 25% Frontier, 15% Relay/Warden Drill, 10% Rescue Drill
            # Stage 3: 75% Auth R1, 15% Frontier, 10% Warden/Rescue Polish
            p_auth = 0.40 if self.stage == 1 else (0.50 if self.stage == 2 else 0.75)
            p_fr = 0.20 if self.stage == 1 else (0.25 if self.stage == 2 else 0.15)
            p_drill = 0.25 if self.stage == 1 else (0.15 if self.stage == 2 else 0.06)

            use_fr = (mode_r >= p_auth) & (mode_r < p_auth + p_fr) & (self.frontier_count >= 8)
            use_drill = (mode_r >= p_auth + p_fr) & (mode_r < p_auth + p_fr + p_drill)
            use_rescue = mode_r >= (p_auth + p_fr + p_drill)

            # 1. Stratified Go-Explore Frontier State Restore (uniform across populated valid slots!)
            if (mask & use_fr).any() and self.frontier_count > 0:
                valid_slots = torch.nonzero(self.frontier_valid, as_tuple=False).squeeze(-1)
                f_pick = valid_slots[torch.randint(0, valid_slots.numel(), (S,), device=dev)]
                new_px = torch.where(use_fr[:, None], self.fr_px[f_pick], new_px)
                new_pz = torch.where(use_fr[:, None], self.fr_pz[f_pick], new_pz)
                new_yaw = torch.where(use_fr[:, None], self.fr_yaw[f_pick], new_yaw)
                new_pts = torch.where(use_fr[:, None], self.fr_points[f_pick], new_pts)
                new_w = torch.where(use_fr[:, None], self.fr_w_idx[f_pick], new_w)
                new_pap = torch.where(use_fr[:, None], self.fr_w_pap[f_pick], new_pap)
                new_w2 = torch.where(use_fr[:, None], self.fr_w2_idx[f_pick], new_w2)
                new_w2_pap = torch.where(use_fr[:, None], self.fr_w2_pap[f_pick], new_w2_pap)
                new_perks = torch.where(use_fr[:, None], self.fr_perks[f_pick], new_perks)
                new_armor = torch.where(use_fr[:, None], self.fr_armor[f_pick], new_armor)
                new_doors = torch.where(use_fr[:, None], self.fr_doors[f_pick], new_doors)
                new_power = torch.where(use_fr, self.fr_power[f_pick], new_power)
                new_rstate = torch.where(use_fr[:, None], self.fr_relay_state[f_pick], new_rstate)
                new_rboss = torch.where(use_fr, self.fr_relay_boss_cnt[f_pick], new_rboss)
                new_mstage = torch.where(use_fr, self.fr_mission_stage[f_pick], new_mstage)
                new_round = torch.where(use_fr, self.fr_round[f_pick], new_round)
                spawn_warden_now = use_fr & (new_mstage == 2)

            # 2. Structured Mid/Endgame Mission Drills (Generator Power / Relays / Warden Boss Arena!)
            if (mask & use_drill).any():
                sub = torch.rand(S, device=dev)
                d_power = use_drill & (sub < 0.35)      # Spawn in Armory/Generator ready to flip Power
                d_relay = use_drill & (sub >= 0.35) & (sub < 0.72)  # Power ON, ready to overload Relays
                d_warden = use_drill & (sub >= 0.72)    # All 3 Relays done, Warden Boss in North Reactor Yard!

                # Open relevant doors cleanly
                all_d = torch.ones((S, self.num_doors), dtype=torch.bool, device=dev)
                new_doors = torch.where(use_drill[:, None], all_d, new_doors)
                new_power = torch.where(d_relay | d_warden, torch.ones(S, dtype=torch.bool, device=dev), new_power)
                new_mstage = torch.where(d_warden, torch.full_like(new_mstage, 2), torch.where(d_relay, torch.ones_like(new_mstage), new_mstage))

                # Relay states: ready for d_relay, all done for d_warden
                ready_r = torch.ones((S, self.num_relays), dtype=torch.long, device=dev)
                done_r = torch.full((S, self.num_relays), 3, dtype=torch.long, device=dev)
                new_rstate = torch.where(d_relay[:, None], ready_r, torch.where(d_warden[:, None], done_r, new_rstate))

                # Spawn coordinates for drills
                gen_px = torch.full((S, A), 2.5, device=dev) + self.spawn_off_x[None, :]
                gen_pz = torch.full((S, A), -12.0, device=dev) + self.spawn_off_z[None, :]
                ry_px = torch.full((S, A), 0.0, device=dev) + self.spawn_off_x[None, :]
                ry_pz = torch.full((S, A), -29.0, device=dev) + self.spawn_off_z[None, :]
                new_px = torch.where(d_power[:, None] | d_relay[:, None], gen_px, torch.where(d_warden[:, None], ry_px, new_px))
                new_pz = torch.where(d_power[:, None] | d_relay[:, None], gen_pz, torch.where(d_warden[:, None], ry_pz, new_pz))

                # Realistic mid/endgame squad gear (PaP I-II guns, Jugg, Armor, Points)
                wp = self.good_weapons[torch.randint(0, len(self.good_weapons), (S, A), device=dev)]
                new_w = torch.where(use_drill[:, None], wp, new_w)
                new_pap = torch.where(d_warden[:, None], torch.full((S, A), 2, dtype=torch.long, device=dev), torch.where(d_relay[:, None], torch.ones((S, A), dtype=torch.long, device=dev), new_pap))
                new_perks = torch.where(use_drill[:, None], torch.full((S, A), PERK_BIT["juggernog"] | PERK_BIT["speed_cola"] | PERK_BIT["stamin_up"], dtype=torch.long, device=dev), new_perks)
                new_armor = torch.where(use_drill[:, None], torch.full((S, A), MAX_PLAYER_ARMOR, device=dev), new_armor)
                new_pts = torch.where(use_drill[:, None], torch.full((S, A), 4500.0, device=dev), new_pts)
                new_round = torch.where(d_warden, torch.full_like(new_round, 10), torch.where(use_drill, torch.randint(4, 9, (S,), device=dev), new_round))
                spawn_warden_now = spawn_warden_now | d_warden

            # 3. Clutch Teammate-Downed Rescue Drill (1 squadmate downed surrounded by closing zombies!)
            if (mask & use_rescue).any():
                victim = torch.randint(0, A, (S,), device=dev)
                v_mask = use_rescue[:, None] & (torch.arange(A, device=dev)[None, :] == victim[:, None])
                new_downed = torch.where(v_mask, torch.ones_like(new_downed), new_downed)
                wp = self.good_weapons[torch.randint(0, len(self.good_weapons), (S, A), device=dev)]
                new_w = torch.where(use_rescue[:, None], wp, new_w)
                new_armor = torch.where(use_rescue[:, None], torch.full((S, A), 100.0, device=dev), new_armor)
                new_round = torch.where(use_rescue, torch.randint(3, 8, (S,), device=dev), new_round)

        m2 = mask[:, None]
        self.px = torch.where(m2, new_px, self.px)
        self.py = torch.where(m2, torch.zeros_like(self.py), self.py)
        self.pz = torch.where(m2, new_pz, self.pz)
        self.vx = torch.where(m2, torch.zeros_like(self.vx), self.vx)
        self.vy = torch.where(m2, torch.zeros_like(self.vy), self.vy)
        self.vz = torch.where(m2, torch.zeros_like(self.vz), self.vz)
        self.yaw = torch.where(m2, new_yaw, self.yaw)
        self.pitch = torch.where(m2, torch.zeros_like(self.pitch), self.pitch)
        self.stuck_level = torch.where(m2, torch.zeros_like(self.stuck_level), self.stuck_level)

        self.is_grounded = torch.where(m2, torch.ones_like(self.is_grounded), self.is_grounded)
        self.is_sprinting = torch.where(m2, torch.zeros_like(self.is_sprinting), self.is_sprinting)
        self.is_crouching = torch.where(m2, torch.zeros_like(self.is_crouching), self.is_crouching)
        self.is_sliding = torch.where(m2, torch.zeros_like(self.is_sliding), self.is_sliding)
        self.slide_timer = torch.where(m2, torch.zeros_like(self.slide_timer), self.slide_timer)
        self.slide_cd = torch.where(m2, torch.zeros_like(self.slide_cd), self.slide_cd)
        self.phd_blast_used = torch.where(m2, torch.zeros_like(self.phd_blast_used), self.phd_blast_used)
        self.prev_jump = torch.where(m2, torch.zeros_like(self.prev_jump), self.prev_jump)
        self.prev_crouch = torch.where(m2, torch.zeros_like(self.prev_crouch), self.prev_crouch)
        self.prev_sprint = torch.where(m2, torch.zeros_like(self.prev_sprint), self.prev_sprint)
        self.prev_monkey = torch.where(m2, torch.zeros_like(self.prev_monkey), self.prev_monkey)
        self.prev_field = torch.where(m2, torch.zeros_like(self.prev_field), self.prev_field)

        has_jugg = (new_perks & PERK_BIT["juggernog"]) != 0
        has_stam = (new_perks & PERK_BIT["stamin_up"]) != 0
        new_max_hp = torch.where(has_jugg, 250.0, 100.0)
        new_max_st = torch.where(has_stam, 200.0, 100.0)
        self.max_hp = torch.where(m2, new_max_hp, self.max_hp)
        self.hp = torch.where(m2, torch.where(new_downed, torch.zeros_like(new_max_hp), new_max_hp), self.hp)
        self.armor = torch.where(m2, new_armor, self.armor)
        self.hit_grace_t = torch.where(m2, torch.zeros_like(self.hit_grace_t), self.hit_grace_t)
        self.dmg_cd = torch.where(m2, torch.full_like(self.dmg_cd, 10.0), self.dmg_cd)
        self.max_stamina = torch.where(m2, new_max_st, self.max_stamina)
        self.stamina = torch.where(m2, new_max_st, self.stamina)
        self.sprint_exhausted = torch.where(m2, torch.zeros_like(self.sprint_exhausted), self.sprint_exhausted)
        self.sprint_regen_delay = torch.where(m2, torch.zeros_like(self.sprint_regen_delay), self.sprint_regen_delay)

        self.is_downed = torch.where(m2, new_downed, self.is_downed)
        self.bleedout_t = torch.where(m2, torch.full_like(self.bleedout_t, BLEEDOUT_DURATION), self.bleedout_t)
        self.revive_prog = torch.where(m2, torch.zeros_like(self.revive_prog), self.revive_prog)

        self.points = torch.where(m2, new_pts, self.points)
        self.total_points = torch.where(m2, new_pts, self.total_points)
        self.perks_mask = torch.where(m2, new_perks, self.perks_mask)

        self.w_idx = torch.where(m2, new_w, self.w_idx)
        self.w_pap_tier = torch.where(m2, new_pap, self.w_pap_tier)
        self.w2_idx = torch.where(m2, new_w2, self.w2_idx)
        self.w2_pap_tier = torch.where(m2, new_w2_pap, self.w2_pap_tier)
        safe_w2 = new_w2.clamp(min=0)
        self.w2_mag = torch.where(m2, torch.where(new_w2 >= 0, self._w_mag_max(safe_w2, new_w2_pap), 0.0), self.w2_mag)
        self.w2_res = torch.where(m2, torch.where(new_w2 >= 0, self._w_res_max(safe_w2, new_w2_pap), 0.0), self.w2_res)
        self.mag = torch.where(m2, self._w_mag_max(new_w, new_pap), self.mag)
        self.reserve = torch.where(m2, self._w_res_max(new_w, new_pap), self.reserve)
        self.best_weapon_power = torch.where(m2, self._w_power(new_w, new_pap), self.best_weapon_power)

        self.reload_t = torch.where(m2, torch.zeros_like(self.reload_t), self.reload_t)
        self.reload_start_low = torch.where(m2, torch.zeros_like(self.reload_start_low), self.reload_start_low)
        self.fire_cd = torch.where(m2, torch.zeros_like(self.fire_cd), self.fire_cd)
        self.knife_cd = torch.where(m2, torch.zeros_like(self.knife_cd), self.knife_cd)
        self.interact_cd = torch.where(m2, torch.zeros_like(self.interact_cd), self.interact_cd)
        self.grenade_cd = torch.where(m2, torch.zeros_like(self.grenade_cd), self.grenade_cd)
        self.switch_cd = torch.where(m2, torch.zeros_like(self.switch_cd), self.switch_cd)
        self.grenades = torch.where(m2, torch.full_like(self.grenades, 2.0), self.grenades)
        self.monkey_bombs = torch.where(m2, torch.where(new_round[:, None] >= 4, torch.ones_like(self.monkey_bombs), torch.zeros_like(self.monkey_bombs)), self.monkey_bombs)
        self.field_charge = torch.where(m2, torch.where(new_round[:, None] >= 3, torch.full_like(self.field_charge, 0.85), torch.full_like(self.field_charge, 0.25)), self.field_charge)
        self.field_active_t = torch.where(m2, torch.zeros_like(self.field_active_t), self.field_active_t)
        self.ep_visits = torch.where(mask[:, None, None], torch.zeros_like(self.ep_visits), self.ep_visits)

        # Shared world resets
        self.done = torch.where(mask, torch.zeros_like(self.done), self.done)
        self.ep_steps = torch.where(mask, torch.zeros_like(self.ep_steps), self.ep_steps)
        self.survival_t = torch.where(mask, torch.zeros_like(self.survival_t), self.survival_t)
        self.doors_open = torch.where(mask[:, None], new_doors, self.doors_open)
        self.zones_unlocked = torch.where(mask[:, None], self._compute_unlocked_zones(self.doors_open), self.zones_unlocked)
        self.power_on = torch.where(mask, new_power, self.power_on)
        self.mission_stage = torch.where(mask, new_mstage, self.mission_stage)
        self.mission_completed = torch.where(mask, torch.zeros_like(self.mission_completed), self.mission_completed)
        self.warden_spawned = torch.where(mask, spawn_warden_now, self.warden_spawned)
        self.relay_state = torch.where(mask[:, None], new_rstate, self.relay_state)
        self.relay_prog = torch.where(mask[:, None], torch.zeros_like(self.relay_prog), self.relay_prog)
        self.relay_boss_cnt = torch.where(mask, new_rboss, self.relay_boss_cnt)
        self.ctrap_act_t = torch.where(mask[:, None], torch.zeros_like(self.ctrap_act_t), self.ctrap_act_t)
        self.ctrap_cd_t = torch.where(mask[:, None], torch.zeros_like(self.ctrap_cd_t), self.ctrap_cd_t)

        self.monkey_timer = torch.where(mask, torch.zeros_like(self.monkey_timer), self.monkey_timer)
        self.pillar_t = torch.where(mask, torch.zeros_like(self.pillar_t), self.pillar_t)
        self.shock_t = torch.where(mask, torch.zeros_like(self.shock_t), self.shock_t)
        self.boss_sp_cd = torch.where(mask, torch.full_like(self.boss_sp_cd, 4.0), self.boss_sp_cd)

        self.round_num = torch.where(mask, new_round, self.round_num)
        r_f = new_round.float()
        wave_cnt = torch.where(new_round == 1, 8, (7 + new_round * 4).clamp(max=68))
        self.z_to_spawn = torch.where(mask, wave_cnt, self.z_to_spawn)
        self.boss_to_spawn = torch.where(mask, torch.zeros_like(self.boss_to_spawn), self.boss_to_spawn)
        self.spawn_cd = torch.where(mask, torch.full_like(self.spawn_cd, 0.45), self.spawn_cd)
        self.between_round_t = torch.where(mask, torch.zeros_like(self.between_round_t), self.between_round_t)

        self.z_alive = torch.where(mask[:, None], torch.zeros_like(self.z_alive), self.z_alive)
        self.z_is_boss = torch.where(mask[:, None], torch.zeros_like(self.z_is_boss), self.z_is_boss)
        self.z_boss_phase = torch.where(mask[:, None], torch.ones_like(self.z_boss_phase), self.z_boss_phase)
        self.z_kb_x = torch.where(mask[:, None], torch.zeros_like(self.z_kb_x), self.z_kb_x)
        self.z_kb_z = torch.where(mask[:, None], torch.zeros_like(self.z_kb_z), self.z_kb_z)
        self.pu_active = torch.where(mask[:, None], torch.zeros_like(self.pu_active), self.pu_active)
        self.insta_kill_t = torch.where(mask, torch.zeros_like(self.insta_kill_t), self.insta_kill_t)
        self.double_pts_t = torch.where(mask, torch.zeros_like(self.double_pts_t), self.double_pts_t)

        for attr in (
            "sq_kills", "sq_headshots", "sq_shots", "sq_hits", "sq_wall_shots",
            "sq_revives", "sq_field_uses", "sq_doors_cnt", "sq_perks_cnt", "sq_pap_cnt",
            "sq_relays_cnt", "sq_boss_kills", "sq_traps_used", "sq_slides", "sq_downgrades",
            "sq_monkeys", "sq_melee_kills", "sq_grenade_kills", "sq_pu_cnt", "sq_weapons_cnt",
        ):
            t = getattr(self, attr)
            setattr(self, attr, torch.where(mask, torch.zeros_like(t), t))

        # Spawn Lazarus Warden immediately for Warden drill / frontier restores!
        w_sp = mask & spawn_warden_now
        if w_sp.any():
            self._spawn_warden(w_sp)

        # Spawn immediate starter zombies for non-R1 drills/rescues so action starts Tick 1!
        imm = mask & (new_round > 1)
        if imm.any():
            for _ in range(5):
                self._spawn_one_zombie(imm)

    def _compute_unlocked_zones(self, doors_open: torch.Tensor) -> torch.Tensor:
        z = torch.zeros((self.S, NUM_ZONES), dtype=torch.bool, device=self.device)
        z[:, 0] = True
        for _ in range(NUM_ZONES):
            for di in range(self.num_doors):
                za, zb = self.door_zA[di], self.door_zB[di]
                op = doors_open[:, di]
                a_on, b_on = z[:, za], z[:, zb]
                z[:, za] = a_on | (op & b_on)
                z[:, zb] = b_on | (op & a_on)
        return z

    def _get_zone_idx(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return torch.where(
            z < -24.0,
            torch.full_like(x, 4, dtype=torch.long),
            torch.where(
                x < -26.0,
                torch.full_like(x, 5, dtype=torch.long),
                torch.where(
                    x < -12.0,
                    torch.ones_like(x, dtype=torch.long),
                    torch.where(
                        x > 12.0,
                        torch.full_like(x, 2, dtype=torch.long),
                        torch.where(z < 2.0, torch.full_like(x, 3, dtype=torch.long), torch.zeros_like(x, dtype=torch.long)),
                    ),
                ),
            ),
        )

    def _door_mask_int(self) -> torch.Tensor:
        return (self.doors_open.long() * self.door_bits[None, :]).sum(dim=1)

    def _active_walk_mask_n(self) -> torch.Tensor:
        if self.num_vents > 0:
            sm = torch.cat([self._ones_walk_m, ~self.doors_open, ~self.doors_open[:, self.vent_door_idx]], dim=1)
        else:
            sm = torch.cat([self._ones_walk_m, ~self.doors_open], dim=1)
        return sm[:, None, :].expand(self.S, self.A, -1).reshape(self.N, -1)

    def _active_bul_mask_n(self) -> torch.Tensor:
        if self.num_vents > 0:
            sm = torch.cat([self._ones_bul_m, ~self.doors_open, ~self.doors_open[:, self.vent_door_idx]], dim=1)
        else:
            sm = torch.cat([self._ones_bul_m, ~self.doors_open], dim=1)
        return sm[:, None, :].expand(self.S, self.A, -1).reshape(self.N, -1)

    # ========================================================================
    # Height-Aware 12-Ray Lidar & 3D Wall Raycast (batched over all N=S*4 agents!)
    # ========================================================================

    def _cast_lidar_12(self, px: torch.Tensor, py: torch.Tensor, pz: torch.Tensor, fx: torch.Tensor, fz: torch.Tensor, rx: torch.Tensor, rz: torch.Tensor, is_sl: torch.Tensor, is_cr: torch.Tensor) -> torch.Tensor:
        dx = fx[:, None] * self.lidar_cos[None, :] + rx[:, None] * self.lidar_sin[None, :]
        dz = fz[:, None] * self.lidar_cos[None, :] + rz[:, None] * self.lidar_sin[None, :]
        ox, oz = px[:, None, None], pz[:, None, None]
        dx_b, dz_b = dx[:, :, None], dz[:, :, None]

        has_x = dx_b.abs() > 1e-8
        has_z = dz_b.abs() > 1e-8
        inv_x = torch.where(has_x, 1.0 / torch.where(has_x, dx_b, torch.ones_like(dx_b)), torch.zeros_like(dx_b))
        inv_z = torch.where(has_z, 1.0 / torch.where(has_z, dz_b, torch.ones_like(dz_b)), torch.zeros_like(dz_b))

        t1x = (self.wcol_min_x[None, None, :] - ox) * inv_x
        t2x = (self.wcol_max_x[None, None, :] - ox) * inv_x
        tx_min = torch.where(has_x, torch.minimum(t1x, t2x), torch.full_like(t1x, -1e9))
        tx_max = torch.where(has_x, torch.maximum(t1x, t2x), torch.full_like(t1x, 1e9))
        ok_x = has_x | ((ox >= self.wcol_min_x[None, None, :]) & (ox <= self.wcol_max_x[None, None, :]))

        t1z = (self.wcol_min_z[None, None, :] - oz) * inv_z
        t2z = (self.wcol_max_z[None, None, :] - oz) * inv_z
        tz_min = torch.where(has_z, torch.minimum(t1z, t2z), torch.full_like(t1z, -1e9))
        tz_max = torch.where(has_z, torch.maximum(t1z, t2z), torch.full_like(t1z, 1e9))
        ok_z = has_z | ((oz >= self.wcol_min_z[None, None, :]) & (oz <= self.wcol_max_z[None, None, :]))

        t_enter = torch.maximum(tx_min, tz_min)
        t_exit = torch.minimum(tx_max, tz_max)

        lidar_min_y = (py + 0.40)[:, None]
        lidar_max_y = (py + torch.where(is_sl, 1.08, torch.where(is_cr, 1.25, 1.90)))[:, None]
        y_overlap = (self.wcol_max_y[None, :] > lidar_min_y) & (self.wcol_min_y[None, :] < lidar_max_y)
        active = (self._active_walk_mask_n() & y_overlap)[:, None, :]

        hit = active & ok_x & ok_z & (t_enter <= t_exit) & (t_exit >= 0.0) & (t_enter < LIDAR_MAX_RANGE)
        hit_dist = torch.where(hit, t_enter.clamp(min=0.0), torch.full_like(t_enter, LIDAR_MAX_RANGE))
        return (hit_dist.min(dim=2).values / LIDAR_MAX_RANGE).clamp(0.0, 1.0)

    def _raycast_3d_walls(self, ox: torch.Tensor, oy: torch.Tensor, oz: torch.Tensor, dx: torch.Tensor, dy: torch.Tensor, dz: torch.Tensor, max_t: torch.Tensor) -> torch.Tensor:
        ox_b, oy_b, oz_b = ox[:, :, None], oy[:, :, None], oz[:, :, None]
        dx_b, dy_b, dz_b = dx[:, :, None], dy[:, :, None], dz[:, :, None]
        mt_b = max_t[:, :, None]

        has_x, has_y, has_z = dx_b.abs() > 1e-8, dy_b.abs() > 1e-8, dz_b.abs() > 1e-8
        inv_x = torch.where(has_x, 1.0 / torch.where(has_x, dx_b, torch.ones_like(dx_b)), torch.zeros_like(dx_b))
        inv_y = torch.where(has_y, 1.0 / torch.where(has_y, dy_b, torch.ones_like(dy_b)), torch.zeros_like(dy_b))
        inv_z = torch.where(has_z, 1.0 / torch.where(has_z, dz_b, torch.ones_like(dz_b)), torch.zeros_like(dz_b))

        t1x, t2x = (self.bcol_min_x[None, None, :] - ox_b) * inv_x, (self.bcol_max_x[None, None, :] - ox_b) * inv_x
        tx_min = torch.where(has_x, torch.minimum(t1x, t2x), torch.full_like(t1x, -1e9))
        tx_max = torch.where(has_x, torch.maximum(t1x, t2x), torch.full_like(t1x, 1e9))
        ok_x = has_x | ((ox_b >= self.bcol_min_x[None, None, :]) & (ox_b <= self.bcol_max_x[None, None, :]))

        t1y, t2y = (self.bcol_min_y[None, None, :] - oy_b) * inv_y, (self.bcol_max_y[None, None, :] - oy_b) * inv_y
        ty_min = torch.where(has_y, torch.minimum(t1y, t2y), torch.full_like(t1y, -1e9))
        ty_max = torch.where(has_y, torch.maximum(t1y, t2y), torch.full_like(t1y, 1e9))
        ok_y = has_y | ((oy_b >= self.bcol_min_y[None, None, :]) & (oy_b <= self.bcol_max_y[None, None, :]))

        t1z, t2z = (self.bcol_min_z[None, None, :] - oz_b) * inv_z, (self.bcol_max_z[None, None, :] - oz_b) * inv_z
        tz_min = torch.where(has_z, torch.minimum(t1z, t2z), torch.full_like(t1z, -1e9))
        tz_max = torch.where(has_z, torch.maximum(t1z, t2z), torch.full_like(t1z, 1e9))
        ok_z = has_z | ((oz_b >= self.bcol_min_z[None, None, :]) & (oz_b <= self.bcol_max_z[None, None, :]))

        t_enter = torch.maximum(torch.maximum(tx_min, ty_min), tz_min)
        t_exit = torch.minimum(torch.minimum(tx_max, ty_max), tz_max)
        active = self._active_bul_mask_n()[:, None, :]
        hit = active & ok_x & ok_y & ok_z & (t_enter <= t_exit) & (t_exit >= 0.0) & (t_enter < mt_b)
        wall_t = torch.where(hit, t_enter.clamp(min=0.0), mt_b).min(dim=2).values
        t_floor = torch.where(dy < -1e-6, -oy / torch.where(dy < -1e-6, dy, -torch.ones_like(dy)), max_t)
        return torch.minimum(wall_t, t_floor.clamp(min=0.0))

    # ========================================================================
    # Exact 144-Dim Decentralized Sensors (`[N, 144]` where `N = S * 4`)
    # ========================================================================

    def get_sensors(self) -> torch.Tensor:
        S, A, N, dev = self.S, self.A, self.N, self.device
        s = torch.zeros((N, NN_V4_INPUT_SIZE), dtype=torch.float32, device=dev)

        px = self.px.reshape(N)
        py = self.py.reshape(N)
        pz = self.pz.reshape(N)
        vx = self.vx.reshape(N)
        vz = self.vz.reshape(N)
        yaw = self.yaw.reshape(N)
        pitch = self.pitch.reshape(N)
        eye_y = self._eye_y().reshape(N)
        is_sl = self.is_sliding.reshape(N)
        is_cr = self.is_crouching.reshape(N)
        is_gr = self.is_grounded.reshape(N)
        is_dn = self.is_downed.reshape(N)
        w_idx = self.w_idx.reshape(N)
        w_pap = self.w_pap_tier.reshape(N)
        perks = self.perks_mask.reshape(N)

        sin_y, cos_y = torch.sin(yaw), torch.cos(yaw)
        fwd_x, fwd_z = -sin_y, -cos_y
        right_x, right_z = cos_y, -sin_y
        cos_p, sin_p = torch.cos(pitch), torch.sin(pitch)
        look_x, look_y, look_z = fwd_x * cos_p, sin_p, fwd_z * cos_p

        # Bank 0 (0..19): Self vitals, armor, stance, resources & kinesthetics
        cur_mag_max = self._w_mag_max(w_idx, w_pap).clamp(min=1.0)
        cur_res_max = self._w_res_max(w_idx, w_pap).clamp(min=1.0)
        s[:, 0] = (self.hp.reshape(N) / self.max_hp.reshape(N).clamp(min=1.0)).clamp(0.0, 1.0)
        s[:, 1] = (self.armor.reshape(N) / MAX_PLAYER_ARMOR).clamp(0.0, 1.0)
        s[:, 2] = (self.hit_grace_t.reshape(N) > 0.0).float()
        s[:, 3] = (self.stamina.reshape(N) / self.max_stamina.reshape(N).clamp(min=1.0)).clamp(0.0, 1.0)
        s[:, 4] = (self.mag.reshape(N) / cur_mag_max).clamp(0.0, 1.0)
        s[:, 5] = (self.reserve.reshape(N) / cur_res_max).clamp(0.0, 1.0)
        s[:, 6] = (self.reload_t.reshape(N) > 0.0).float()
        s[:, 7] = (self.grenades.reshape(N) / 4.0).clamp(0.0, 1.0)
        s[:, 8] = (self.monkey_bombs.reshape(N) / MAX_MONKEY_BOMBS).clamp(0.0, 1.0)
        s[:, 9] = (torch.log1p(self.points.reshape(N).clamp(min=0.0) / 250.0) / POINTS_LOG_DENOM).clamp(0.0, 1.0)
        s[:, 10] = ((vx * right_x + vz * right_z) / MAX_PLAYER_VEL_NORM).clamp(-1.0, 1.0)
        s[:, 11] = ((vx * fwd_x + vz * fwd_z) / MAX_PLAYER_VEL_NORM).clamp(-1.0, 1.0)
        s[:, 12] = (pitch / 0.85).clamp(-1.0, 1.0)
        s[:, 13] = self.stuck_level.reshape(N).clamp(0.0, 1.0)
        s[:, 14] = is_sl.float()
        s[:, 15] = is_cr.float()
        s[:, 16] = is_gr.float()
        s[:, 17] = ((~is_sl) & (self.slide_cd.reshape(N) <= 0.0) & (self.stamina.reshape(N) >= SLIDE_STAMINA_COST)).float()
        s[:, 18] = ((perks & PERK_BIT["juggernog"]) != 0).float()
        s[:, 19] = ((perks & PERK_BIT["phd_slider"]) != 0).float()

        # Expand shared squad zombies [S, Z] -> [N, Z] for per-operator perception
        za = self.z_alive[:, None, :].expand(S, A, MAX_ZOMBIES_SQ).reshape(N, MAX_ZOMBIES_SQ)
        zx = self.z_x[:, None, :].expand(S, A, MAX_ZOMBIES_SQ).reshape(N, MAX_ZOMBIES_SQ)
        zz = self.z_z[:, None, :].expand(S, A, MAX_ZOMBIES_SQ).reshape(N, MAX_ZOMBIES_SQ)
        zvx = self.z_vx[:, None, :].expand(S, A, MAX_ZOMBIES_SQ).reshape(N, MAX_ZOMBIES_SQ)
        zvz = self.z_vz[:, None, :].expand(S, A, MAX_ZOMBIES_SQ).reshape(N, MAX_ZOMBIES_SQ)
        zspd = self.z_speed[:, None, :].expand(S, A, MAX_ZOMBIES_SQ).reshape(N, MAX_ZOMBIES_SQ)
        zhy = self.z_head_y[:, None, :].expand(S, A, MAX_ZOMBIES_SQ).reshape(N, MAX_ZOMBIES_SQ)
        zrad = self.z_radius[:, None, :].expand(S, A, MAX_ZOMBIES_SQ).reshape(N, MAX_ZOMBIES_SQ)

        z_dx = zx - px[:, None]
        z_dz = zz - pz[:, None]
        z_d2 = z_dx * z_dx + z_dz * z_dz
        z_dist = torch.sqrt(z_d2.clamp(min=1e-8))

        # Bank 1 (20..43): Top-3 nearest zombies + strict 3D wall-occluded LOS
        masked_d2 = torch.where(za, z_d2, torch.full_like(z_d2, 1e9))
        top3_d2, top3_idx = torch.topk(masked_d2, k=3, dim=1, largest=False)
        top3_valid = top3_d2 < 1e8

        z_dy = zhy - eye_y[:, None]
        dist3d_sq = z_d2 + z_dy * z_dy
        dist3d = torch.sqrt(dist3d_sq.clamp(min=1e-8))
        proj = z_dx * look_x[:, None] + z_dy * look_y[:, None] + z_dz * look_z[:, None]
        in_cone = za & (z_dist <= HEAD_ALIGN_MAX_RANGE) & (proj > 0.0) & ((proj / dist3d) > 0.25)
        perp_sq = (dist3d_sq - proj * proj).clamp(min=0.0)
        sigma = 0.34 + zrad * 0.22
        align_all = torch.where(in_cone, torch.exp(-perp_sq / (sigma * sigma)), torch.zeros_like(perp_sq))
        top2_align_val, top2_align_idx = torch.topk(align_all, k=2, dim=1, largest=True)

        los_idx = torch.cat([top3_idx, top2_align_idx], dim=1)
        l_tx = torch.gather(zx, 1, los_idx)
        l_ty = torch.gather(zhy, 1, los_idx)
        l_tz = torch.gather(zz, 1, los_idx)
        ox_l = px[:, None].expand(N, 5)
        oy_l = eye_y[:, None].expand(N, 5)
        oz_l = pz[:, None].expand(N, 5)
        ldx, ldy, ldz = l_tx - ox_l, l_ty - oy_l, l_tz - oz_l
        ld3 = torch.sqrt((ldx * ldx + ldy * ldy + ldz * ldz).clamp(min=1e-8))
        chk_t = (ld3 - 0.18).clamp(min=0.0)
        wt = self._raycast_3d_walls(ox_l, oy_l, oz_l, ldx / ld3, ldy / ld3, ldz / ld3, chk_t)
        los_flags = (chk_t <= 0.15) | (wt >= chk_t - 1e-4)
        top3_los = los_flags[:, :3] & top3_valid
        best_head_align = torch.where(los_flags[:, 3:], top2_align_val, torch.zeros_like(top2_align_val)).max(dim=1).values.clamp(0.0, 1.0)
        self.last_head_align = best_head_align.view(S, A)

        t_dx = torch.gather(z_dx, 1, top3_idx)
        t_dz = torch.gather(z_dz, 1, top3_idx)
        t_dist = torch.sqrt(top3_d2.clamp(min=1e-8))
        inv_t = torch.where(t_dist > 1e-4, 1.0 / t_dist, torch.zeros_like(t_dist))
        t_right = ((t_dx * right_x[:, None] + t_dz * right_z[:, None]) * inv_t).clamp(-1.0, 1.0)
        t_fwd = ((t_dx * fwd_x[:, None] + t_dz * fwd_z[:, None]) * inv_t).clamp(-1.0, 1.0)
        t_yerr = (torch.atan2(-t_right, t_fwd) / math.pi).clamp(-1.0, 1.0)
        t_perr = (torch.atan2(torch.gather(zhy, 1, top3_idx) - eye_y[:, None], t_dist.clamp(min=0.25)) - pitch[:, None]).clamp(-1.0, 1.0)
        t_spd = (torch.gather(zspd, 1, top3_idx) / MAX_ZOMBIE_SPEED_NORM).clamp(0.0, 1.0)
        rel_vx = torch.gather(zvx, 1, top3_idx) - vx[:, None]
        rel_vz = torch.gather(zvz, 1, top3_idx) - vz[:, None]
        t_cls = torch.where(t_dist > 0.1, (-((rel_vx * t_dx + rel_vz * t_dz) / t_dist.clamp(min=0.1)) / MAX_CLOSING_VEL_NORM).clamp(-1.0, 1.0), 0.0)

        s[:, 20:44] = torch.stack(
            [
                torch.where(top3_valid, (t_dist / NEAR_ZOMBIE_MAX_RANGE).clamp(0.0, 1.0), 1.0),
                torch.where(top3_valid, t_right, 0.0),
                torch.where(top3_valid, t_fwd, 0.0),
                torch.where(top3_valid, t_yerr, 0.0),
                torch.where(top3_valid, t_perr, 0.0),
                top3_los.float(),
                torch.where(top3_valid, t_spd, 0.0),
                torch.where(top3_valid, t_cls, 0.0),
            ],
            dim=2,
        ).reshape(N, 24)

        # Bank 2 (44..55): Height-aware 12-ray Lidar
        s[:, 44:56] = self._cast_lidar_12(px, py, pz, fwd_x, fwd_z, right_x, right_z, is_sl, is_cr)

        # Bank 3 (56..67): 360-deg 12-sector Zombie-Gap Radar
        in_gap = za & (z_d2 <= ZGAP_MAX_RANGE * ZGAP_MAX_RANGE)
        z_lr = z_dx * right_x[:, None] + z_dz * right_z[:, None]
        z_lf = z_dx * fwd_x[:, None] + z_dz * fwd_z[:, None]
        ang = torch.atan2(z_lr, z_lf)
        ang = torch.where(ang < 0.0, ang + 2.0 * math.pi, ang)
        sec_idx = (torch.floor((ang + math.pi / 12.0) * (6.0 / math.pi)).long() % 12).clamp(0, 11)
        prox = (1.0 - (z_dist / ZGAP_MAX_RANGE).clamp(0.0, 1.0)).clamp(min=0.0)
        zgap = torch.zeros((N, 12), dtype=torch.float32, device=dev)
        zgap.scatter_add_(1, sec_idx, torch.where(in_gap, prox * torch.sqrt(prox.clamp(min=0.0)), 0.0))
        s[:, 56:68] = zgap.clamp(0.0, 1.0)

        # Bank 4 (68..79): Combat, loadout & world state
        pwr_n = self.power_on[:, None].expand(S, A).reshape(N)
        rnd_n = self.round_num[:, None].expand(S, A).reshape(N)
        boss_act = (self.z_alive & (self.z_is_boss > 0)).any(dim=1)[:, None].expand(S, A).reshape(N)
        mnk_act = (self.monkey_timer > 0.0)[:, None].expand(S, A).reshape(N)

        s[:, 68] = best_head_align
        s[:, 69] = ((za & (z_d2 <= 16.0)).float().sum(dim=1) / 6.0).clamp(0.0, 1.0)
        s[:, 70] = ((za & (z_d2 <= 81.0)).float().sum(dim=1) / 12.0).clamp(0.0, 1.0)
        s[:, 71] = pwr_n.float()
        s[:, 72] = self._w_power(w_idx, w_pap)
        s[:, 73] = (w_pap.float() / 3.0).clamp(0.0, 1.0)
        w2_i = self.w2_idx.reshape(N)
        alt_ok = (w2_i >= 0) & ((self.w2_mag.reshape(N) + self.w2_res.reshape(N)) > 0.0)
        s[:, 74] = torch.where(alt_ok, self._w_power(w2_i.clamp(min=0), self.w2_pap_tier.reshape(N)), 0.0)
        pcnt = torch.zeros(N, dtype=torch.float32, device=dev)
        for bit in PERK_BIT.values():
            pcnt = pcnt + ((perks & bit) != 0).float()
        s[:, 75] = (pcnt / 8.0).clamp(0.0, 1.0)
        s[:, 76] = boss_act.float()
        s[:, 77] = mnk_act.float()
        s[:, 78] = (rnd_n.float() / 25.0).clamp(0.0, 1.0)
        s[:, 79] = 0.0

        # Bank 5 (80..91): Exact [F] Prompt-In-Front-Of-Me (incl. Revive, Relay, Power, Doors, Perks, PaP, Armor, Wall, Trap)
        p_zone = self._get_zone_idx(px, pz)
        un_z = self.zones_unlocked[:, None, :].expand(S, A, NUM_ZONES).reshape(N, NUM_ZONES).clone()
        un_z[self.n_idx, p_zone] = True
        d_op_n = self.doors_open[:, None, :].expand(S, A, self.num_doors).reshape(N, self.num_doors)
        rs_n = self.relay_state[:, None, :].expand(S, A, self.num_relays).reshape(N, self.num_relays)
        ta_n = self.ctrap_act_t[:, None, :].expand(S, A, self.num_traps).reshape(N, self.num_traps)
        tc_n = self.ctrap_cd_t[:, None, :].expand(S, A, self.num_traps).reshape(N, self.num_traps)

        odx = self.obj_x[None, :] - px[:, None]
        odz = self.obj_z[None, :] - pz[:, None]
        od2 = odx * odx + odz * odz
        od = torch.sqrt(od2.clamp(min=1e-8))

        k_mat = self.obj_kind[None, :]
        zone_ok = un_z[:, self.obj_zone]
        d_av = (~d_op_n[:, self.obj_sub_door]) & (un_z[:, self.door_zA[self.obj_sub_door]] | un_z[:, self.door_zB[self.obj_sub_door]])
        pwr_av = (~pwr_n[:, None]) & zone_ok
        perk_av = zone_ok & ((perks[:, None] & self.obj_sub[None, :]) == 0) & (pwr_n[:, None] | (~self.obj_perk_needs_pwr[None, :]))
        pap_av = zone_ok & pwr_n[:, None] & (w_pap[:, None] < 3)
        wb_own = (w_idx[:, None] == self.obj_sub_wpn[None, :]) | (w2_i[:, None] == self.obj_sub_wpn[None, :])
        wb_av = zone_ok
        arm_av = zone_ok & ((self.armor.reshape(N)[:, None] < MAX_PLAYER_ARMOR) | (self.monkey_bombs.reshape(N)[:, None] < MAX_MONKEY_BOMBS))
        ammo_av = zone_ok & (self.reserve.reshape(N)[:, None] < cur_res_max[:, None] * 0.85)
        rel_av = zone_ok & pwr_n[:, None] & (rs_n[:, self.obj_sub_relay] == 1)
        trp_av = zone_ok & pwr_n[:, None] & (ta_n[:, self.obj_sub_trap] <= 0.0) & (tc_n[:, self.obj_sub_trap] <= 0.0)

        valid_obj = torch.where(
            k_mat == 0, d_av,
            torch.where(k_mat == 1, pwr_av,
            torch.where(k_mat == 2, perk_av,
            torch.where(k_mat == 3, pap_av,
            torch.where(k_mat == 4, wb_av,
            torch.where(k_mat == 6, arm_av,
            torch.where(k_mat == 7, ammo_av,
            torch.where(k_mat == 8, rel_av, trp_av)))))))
        )

        dyn_cost = self.obj_cost[None, :].expand(N, -1).clone()
        dyn_cost = torch.where(k_mat == 3, self._w_pap_cost(w_pap)[:, None], dyn_cost)
        dyn_cost = torch.where((k_mat == 4) & wb_own, dyn_cost * 0.5, dyn_cost)

        same_z_or_door = self.obj_is_door[None, :] | (self.obj_zone[None, :] == p_zone[:, None])
        in_reach = valid_obj & same_z_or_door & (od <= self.obj_reach[None, :])
        best_od, best_oi = torch.where(in_reach, od, torch.full_like(od, 1e9)).min(dim=1)
        has_pr = best_od < 1e8

        # Check downed (non-bled-out) squadmate revive priority within 2.65m!
        mate_x = self.px[:, self.peer_idx]  # [S, 4, 3]
        mate_z = self.pz[:, self.peer_idx]
        mate_dn = self.is_downed[:, self.peer_idx]
        mate_revivable = (self.is_downed & (self.bleedout_t > 0.0))[:, self.peer_idx]
        mdx_m = mate_x.reshape(N, 3) - px[:, None]
        mdz_m = mate_z.reshape(N, 3) - pz[:, None]
        md_m = torch.sqrt((mdx_m * mdx_m + mdz_m * mdz_m).clamp(min=1e-8))
        can_rev_mate = (~is_dn) & (mate_revivable.reshape(N, 3) & (md_m <= REVIVE_REACH)).any(dim=1)

        pr_cost = torch.where(can_rev_mate, torch.zeros(N, device=dev), dyn_cost[self.n_idx, best_oi])
        pr_kind = torch.where(can_rev_mate, torch.full((N,), 10, dtype=torch.long, device=dev), self.obj_kind[best_oi])
        pr_has = has_pr | can_rev_mate
        pr_aff = pr_has & (self.points.reshape(N) >= pr_cost)
        cand_w_pwr = self._w_power(self.obj_sub_wpn[best_oi], torch.zeros(N, dtype=torch.long, device=dev))
        cur_w_pwr = self._w_power(w_idx, w_pap)
        wpn_delta = torch.where(
            (pr_kind == 4) & (~wb_own[self.n_idx, best_oi]),
            torch.where(w2_i < 0, (cand_w_pwr - cur_w_pwr).clamp(min=0.25), cand_w_pwr - cur_w_pwr),
            torch.where(pr_kind == 3, torch.full((N,), 0.12, device=dev), torch.zeros(N, device=dev)),
        )

        s[:, 80] = pr_has.float()
        s[:, 81] = pr_aff.float()
        s[:, 82] = torch.where(pr_has, (torch.log1p(pr_cost.clamp(min=0.0) / 250.0) / POINTS_LOG_DENOM).clamp(0.0, 1.0), 0.0)
        s[:, 83] = (pr_has & (pr_kind == 0)).float()
        s[:, 84] = (pr_has & ((pr_kind == 1) | (pr_kind == 8))).float()  # Power or Relay!
        s[:, 85] = (pr_has & (pr_kind == 2)).float()
        s[:, 86] = (pr_has & (pr_kind == 3)).float()
        s[:, 87] = (pr_has & (pr_kind == 6)).float()
        s[:, 88] = (pr_has & ((pr_kind == 7) | ((pr_kind == 4) & wb_own[self.n_idx, best_oi]))).float()
        s[:, 89] = (pr_has & (pr_kind == 4) & (~wb_own[self.n_idx, best_oi])).float()
        s[:, 90] = (pr_has & ((pr_kind == 10) | (pr_kind == 9))).float()  # Revive / Trap!
        s[:, 91] = torch.where(pr_has, wpn_delta.clamp(-1.0, 1.0), 0.0)

        # Bank 6 (92..111): GPS, 6 door bits & closest Euclidean beacons
        s[:, 92] = (px / 40.0).clamp(-1.0, 1.0)
        s[:, 93] = ((pz + 12.0) / 36.0).clamp(-1.0, 1.0)
        s[:, 94] = sin_y
        s[:, 95] = cos_y
        s[:, 96:102] = d_op_n.float()

        # Nearest Power-Up Drop (102..104)
        pua = self.pu_active[:, None, :].expand(S, A, MAX_POWERUPS).reshape(N, MAX_POWERUPS)
        pux = self.pu_x[:, None, :].expand(S, A, MAX_POWERUPS).reshape(N, MAX_POWERUPS) - px[:, None]
        puz = self.pu_z[:, None, :].expand(S, A, MAX_POWERUPS).reshape(N, MAX_POWERUPS) - pz[:, None]
        pd2 = torch.where(pua, pux * pux + puz * puz, torch.full_like(pux, 1e9))
        p_d2, p_i = pd2.min(dim=1)
        has_pu = p_d2 < 1e8
        pd_v = torch.sqrt(p_d2.clamp(min=1e-8))
        inv_p = torch.where(pd_v > 1e-4, 1.0 / pd_v, 0.0)
        s[:, 102] = torch.where(has_pu, (pd_v / DROP_MAX_RANGE).clamp(0.0, 1.0), 1.0)
        s[:, 103] = torch.where(has_pu, ((pux[self.n_idx, p_i] * right_x + puz[self.n_idx, p_i] * right_z) * inv_p).clamp(-1.0, 1.0), 0.0)
        s[:, 104] = torch.where(has_pu, ((pux[self.n_idx, p_i] * fwd_x + puz[self.n_idx, p_i] * fwd_z) * inv_p).clamp(-1.0, 1.0), 0.0)

        # Nearest Border Door (105..107)
        dd2 = torch.where(valid_obj[:, : self.num_doors], od2[:, : self.num_doors], torch.full((N, self.num_doors), 1e9, device=dev))
        d_d2, d_i = dd2.min(dim=1)
        has_d = d_d2 < 1e8
        dd_v = torch.sqrt(d_d2.clamp(min=1e-8))
        inv_d = torch.where(dd_v > 1e-4, 1.0 / dd_v, 0.0)
        s[:, 105] = torch.where(has_d, (dd_v / BEACON_MAX_RANGE).clamp(0.0, 1.0), 1.0)
        s[:, 106] = torch.where(has_d, ((odx[self.n_idx, d_i] * right_x + odz[self.n_idx, d_i] * right_z) * inv_d).clamp(-1.0, 1.0), 0.0)
        s[:, 107] = torch.where(has_d, ((odx[self.n_idx, d_i] * fwd_x + odz[self.n_idx, d_i] * fwd_z) * inv_d).clamp(-1.0, 1.0), 0.0)

        # Nearest Available Station (108..110) — exact 1:1 parity with SquadManager.ts (excludes doors, wall-buys & traps!)
        st_valid = valid_obj & (~self.obj_is_door[None, :]) & (k_mat != 4) & (k_mat != 9)
        sd2 = torch.where(st_valid, od2, torch.full_like(od2, 1e9))
        s_d2, s_i = sd2.min(dim=1)
        has_st = s_d2 < 1e8
        sd_v = torch.sqrt(s_d2.clamp(min=1e-8))
        inv_s = torch.where(sd_v > 1e-4, 1.0 / sd_v, 0.0)
        s[:, 108] = torch.where(has_st, (sd_v / BEACON_MAX_RANGE).clamp(0.0, 1.0), 1.0)
        s[:, 109] = torch.where(has_st, ((odx[self.n_idx, s_i] * right_x + odz[self.n_idx, s_i] * right_z) * inv_s).clamp(-1.0, 1.0), 0.0)
        s[:, 110] = torch.where(has_st, ((odx[self.n_idx, s_i] * fwd_x + odz[self.n_idx, s_i] * fwd_z) * inv_s).clamp(-1.0, 1.0), 0.0)
        s[:, 111] = (py / 1.5).clamp(0.0, 1.0)

        # Bank 7 (112..149): Role One-Hot, Self Field/Downed/Zone & 3 Teammates x 10 Shared Tactical Sensors
        s[:, 112:116] = self.role_onehot[None, :, :].expand(S, A, 4).reshape(N, 4)
        s[:, 116] = self.field_charge.reshape(N).clamp(0.0, 1.0)
        s[:, 117] = (self.field_active_t.reshape(N) > 0.0).float()
        s[:, 118] = is_dn.float()
        s[:, 119] = (p_zone.float() / 5.0).clamp(0.0, 1.0)

        mate_hp = (self.hp / self.max_hp.clamp(min=1.0))[:, self.peer_idx].reshape(N, 3)
        mate_dn_f = mate_dn.reshape(N, 3)
        inv_m = torch.where(md_m > 1e-4, 1.0 / md_m, 0.0)
        m_right = ((mdx_m * right_x[:, None] + mdz_m * right_z[:, None]) * inv_m).clamp(-1.0, 1.0)
        m_fwd = ((mdx_m * fwd_x[:, None] + mdz_m * fwd_z[:, None]) * inv_m).clamp(-1.0, 1.0)
        m_stat = torch.where(mate_dn_f, torch.full_like(mate_hp, -1.0), mate_hp.clamp(0.0, 1.0))
        m_pts = (torch.log1p(self.points.clamp(min=0.0) / 250.0) / POINTS_LOG_DENOM).clamp(0.0, 1.0)[:, self.peer_idx].reshape(N, 3)
        m_fchg = self.field_charge.clamp(0.0, 1.0)[:, self.peer_idx].reshape(N, 3)
        m_fact = (self.field_active_t > 0.0).float()[:, self.peer_idx].reshape(N, 3)
        m_rld = (self.reload_t > 0.0).float()[:, self.peer_idx].reshape(N, 3)
        op_threat = ((za & (z_d2 <= 25.0)).float().sum(dim=1) / 6.0).clamp(0.0, 1.0).view(S, A)
        m_threat = op_threat[:, self.peer_idx].reshape(N, 3)
        m_bleed = torch.where(self.is_downed, (self.bleedout_t / BLEEDOUT_DURATION).clamp(0.0, 1.0), 0.0)[:, self.peer_idx].reshape(N, 3)

        s[:, 120:150] = torch.stack(
            [(md_m / 45.0).clamp(0.0, 1.0), m_right, m_fwd, m_stat, m_pts, m_fchg, m_fact, m_rld, m_threat, m_bleed],
            dim=2,
        ).reshape(N, 30)

        # Bank 8 (150..167): 3-Step Mission, All 3 Containment Relays, Boss Phase/HP & Raid Boss Hazards
        ms_n = self.mission_stage[:, None].expand(S, A).reshape(N)
        s[:, 150] = (ms_n.float() / 3.0).clamp(0.0, 1.0)

        # Pure Euclidean Mission Objective Target (Power -> Next Uncompleted Relay -> Warden Boss/Reactor)
        ps_x, ps_z = float(self.map_data["powerSwitch"]["x"]), float(self.map_data["powerSwitch"]["z"])
        r_unfin = (self.relay_state == 2) | (self.relay_state == 1)
        r_prio = torch.where(self.relay_state == 2, 2.0, torch.where(self.relay_state == 1, 1.0, 0.0))
        r_pick = r_prio.argmax(dim=1)
        has_rel_t = r_unfin.any(dim=1)
        is_w = self.z_alive & (self.z_is_boss > 0)
        has_b = is_w.any(dim=1)
        b_idx = is_w.float().argmax(dim=1)
        bx = self.z_x[self.s_idx, b_idx]
        bz = self.z_z[self.s_idx, b_idx]
        b_hp_r = torch.where(
            has_b,
            (self.z_hp[self.s_idx, b_idx] / self.z_max_hp[self.s_idx, b_idx].clamp(min=1.0)).clamp(0.0, 1.0),
            0.0,
        )

        tgt_x_s = torch.where(~self.power_on, torch.full((S,), ps_x, device=dev), torch.where(has_rel_t, self.relay_x[r_pick], torch.where(has_b, bx, torch.zeros(S, device=dev))))
        tgt_z_s = torch.where(~self.power_on, torch.full((S,), ps_z, device=dev), torch.where(has_rel_t, self.relay_z[r_pick], torch.where(has_b, bz, torch.full((S,), -35.5, device=dev))))
        odx_m = tgt_x_s[:, None].expand(S, A).reshape(N) - px
        odz_m = tgt_z_s[:, None].expand(S, A).reshape(N) - pz
        od_m = torch.sqrt((odx_m * odx_m + odz_m * odz_m).clamp(min=1e-8))
        inv_om = torch.where(od_m > 1e-4, 1.0 / od_m, 0.0)
        s[:, 151] = (od_m / 45.0).clamp(0.0, 1.0)
        s[:, 152] = ((odx_m * right_x + odz_m * right_z) * inv_om).clamp(-1.0, 1.0)
        s[:, 153] = ((odx_m * fwd_x + odz_m * fwd_z) * inv_om).clamp(-1.0, 1.0)

        # All 3 Containment Override Relays: [state/3, progress, dist/45] each (154..162)
        r_st_n = (self.relay_state.float() / 3.0).clamp(0.0, 1.0)[:, None, :].expand(S, A, 3).reshape(N, 3)
        r_pr_n = self.relay_prog.clamp(0.0, 1.0)[:, None, :].expand(S, A, 3).reshape(N, 3)
        r_ds_n = (torch.sqrt(((px[:, None] - self.relay_x[None, :]) ** 2 + (pz[:, None] - self.relay_z[None, :]) ** 2).clamp(min=1e-8)) / 45.0).clamp(0.0, 1.0)
        s[:, 154:163] = torch.stack([r_st_n, r_pr_n, r_ds_n], dim=2).reshape(N, 9)

        # Boss phase, Boss HP ratio, Ground Hazard Ring, Jumpable Shockwave Ring & Trap Ready (163..167)
        max_bphase = torch.where(is_w, self.z_boss_phase, torch.zeros_like(self.z_boss_phase)).max(dim=1).values
        s[:, 163] = (max_bphase[:, None].expand(S, A).reshape(N).float() / 3.0).clamp(0.0, 1.0)
        s[:, 164] = b_hp_r[:, None].expand(S, A).reshape(N)

        pil_act = (self.pillar_t > 0.0)[:, None].expand(S, A).reshape(N)
        pil_d = torch.sqrt(((px - self.pillar_x[:, None].expand(S, A).reshape(N)) ** 2 + (pz - self.pillar_z[:, None].expand(S, A).reshape(N)) ** 2).clamp(min=1e-8))
        pil_prog = (1.0 - (self.pillar_t[:, None].expand(S, A).reshape(N) / 1.15).clamp(0.0, 1.0))
        s[:, 165] = torch.where(pil_act & (pil_d <= 3.9), (0.4 + 0.6 * pil_prog).clamp(0.0, 1.0), 0.0)

        shk_act = (self.shock_t > 0.0)[:, None].expand(S, A).reshape(N)
        shk_d = torch.sqrt(((px - self.shock_x[:, None].expand(S, A).reshape(N)) ** 2 + (pz - self.shock_z[:, None].expand(S, A).reshape(N)) ** 2).clamp(min=1e-8))
        shk_r = (1.0 - (self.shock_t[:, None].expand(S, A).reshape(N) / 0.90).clamp(0.0, 1.0)) * 15.0
        gap_shk = shk_d - shk_r
        s[:, 166] = torch.where(shk_act & (gap_shk > -1.0) & (gap_shk < 4.5), (1.0 - gap_shk.abs() / 4.5).clamp(0.0, 1.0), 0.0)

        tr_d = torch.sqrt(((px[:, None] - self.ctrap_sx[None, :]) ** 2 + (pz[:, None] - self.ctrap_sz[None, :]) ** 2).clamp(min=1e-8))
        tr_ok = (ta_n <= 0.0) & (tc_n <= 0.0) & (self.points.reshape(N)[:, None] >= self.ctrap_cost[None, :]) & (tr_d < 8.0)
        s[:, 167] = tr_ok.any(dim=1).float()
        return s

    def get_privileged_state(self) -> torch.Tensor:
        """44-dim global squad/boss/relay privileged state for Centralized CTDE Critic [N, 44]."""
        S, A, dev = self.S, self.A, self.device
        p = torch.zeros((S, SQUAD_PRIV_SIZE), dtype=torch.float32, device=dev)
        alive_z = self.z_alive.float().sum(dim=1)
        is_w = self.z_alive & (self.z_is_boss > 0)
        has_b = is_w.any(dim=1)
        b_idx = is_w.float().argmax(dim=1)
        b_hp_r = torch.where(
            has_b,
            (self.z_hp[self.s_idx, b_idx] / self.z_max_hp[self.s_idx, b_idx].clamp(min=1.0)).clamp(0.0, 1.0),
            0.0,
        )
        p[:, 0] = (self.round_num.float() / 20.0).clamp(0.0, 2.0)
        p[:, 1] = alive_z / float(MAX_ZOMBIES_SQ)
        p[:, 2] = ((alive_z + self.z_to_spawn.float()) / 85.0).clamp(0.0, 1.5)
        p[:, 3] = torch.log1p((self.z_hp * self.z_alive.float()).sum(dim=1).clamp(min=0.0) / 1000.0) / 6.0
        p[:, 4] = self.zones_unlocked.float().sum(dim=1) / float(NUM_ZONES)
        p[:, 5:11] = self.doors_open.float()
        p[:, 11] = self.power_on.float()
        p[:, 12] = self.mission_stage.float() / 3.0
        p[:, 13:16] = self.relay_state.float() / 3.0
        p[:, 16:19] = self.relay_prog
        p[:, 19] = self.mission_completed.float()
        p[:, 20:24] = (self.hp / self.max_hp.clamp(min=1.0)).clamp(0.0, 1.0)
        p[:, 24:28] = self.is_downed.float()
        p[:, 28:32] = self.field_charge.clamp(0.0, 1.0)
        p[:, 32] = has_b.float()
        p[:, 33] = b_hp_r
        p[:, 34] = (self.pillar_t > 0.0).float()
        p[:, 35] = (self.shock_t > 0.0).float()
        p[:, 36:40] = (torch.log1p(self.points.clamp(min=0.0) / 250.0) / POINTS_LOG_DENOM).clamp(0.0, 1.0)
        p[:, 40:44] = (self.bleedout_t / BLEEDOUT_DURATION).clamp(0.0, 1.0) * self.is_downed.float()
        return p[:, None, :].expand(S, A, SQUAD_PRIV_SIZE).reshape(self.N, SQUAD_PRIV_SIZE)

    def get_rnd_features(self) -> torch.Tensor:
        """40-dim rich exploration state vector for Lifelong RND (modulated by Episodic NGU!) [N, 40]."""
        S, A, N, dev = self.S, self.A, self.N, self.device
        f = torch.zeros((N, SQUAD_RND_FEAT_SIZE), dtype=torch.float32, device=dev)
        px, py, pz = self.px.reshape(N), self.py.reshape(N), self.pz.reshape(N)
        pz_idx = self._get_zone_idx(px, pz)
        f[:, 0] = (px / 40.0).clamp(-1.0, 1.0)
        f[:, 1] = ((pz + 12.0) / 36.0).clamp(-1.0, 1.0)
        f[:, 2] = (py / 1.5).clamp(0.0, 1.0)
        f[:, 3:9] = self.doors_open[:, None, :].expand(S, A, self.num_doors).reshape(N, self.num_doors).float()
        for zi in range(NUM_ZONES):
            f[:, 9 + zi] = (pz_idx == zi).float()
        f[:, 15] = self.is_sliding.reshape(N).float()
        f[:, 16] = self.is_crouching.reshape(N).float()
        f[:, 17] = (~self.is_grounded.reshape(N)).float()
        f[:, 18] = self.power_on[:, None].expand(S, A).reshape(N).float()
        f[:, 19] = self.mission_stage[:, None].expand(S, A).reshape(N).float() / 3.0
        f[:, 20:23] = self.relay_state[:, None, :].expand(S, A, 3).reshape(N, 3).float() / 3.0
        f[:, 23:26] = self.relay_prog[:, None, :].expand(S, A, 3).reshape(N, 3)
        f[:, 26] = self.w_pap_tier.reshape(N).float() / 3.0
        f[:, 27] = self._w_power(self.w_idx.reshape(N), self.w_pap_tier.reshape(N))
        f[:, 28] = (self.armor.reshape(N) / MAX_PLAYER_ARMOR).clamp(0.0, 1.0)
        f[:, 29] = (self.field_active_t.reshape(N) > 0.0).float()
        f[:, 30] = self.is_downed.reshape(N).float()
        f[:, 31] = self.is_downed.any(dim=1)[:, None].expand(S, A).reshape(N).float()
        f[:, 32] = (self.z_alive & (self.z_is_boss > 0)).any(dim=1)[:, None].expand(S, A).reshape(N).float()
        f[:, 33] = (self.round_num[:, None].expand(S, A).reshape(N).float() / 25.0).clamp(0.0, 1.5)
        f[:, 34] = (self.monkey_timer > 0.0)[:, None].expand(S, A).reshape(N).float()
        f[:, 35] = (self.ctrap_act_t > 0.0).any(dim=1)[:, None].expand(S, A).reshape(N).float()
        f[:, 36:40] = self.role_onehot[None, :, :].expand(S, A, 4).reshape(N, 4)
        return f

    # ========================================================================
    # Main Simulation Step (20 Hz, `outputs` shape `[N, 20]`)
    # Returns: `(next_obs [N, 144], reward [N], ngu_episodic [N], done_agent [N], step_events dict)`
    # ========================================================================

    def step(self, outputs: torch.Tensor, auto_reset: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        S, A, N, dev = self.S, self.A, self.N, self.device
        dt = self.dt

        alive_sq = ~self.done  # [S]
        alive_ag = alive_sq[:, None] & (~self.is_downed)  # [S, 4]
        alive_n = alive_ag.reshape(N)
        sq_reward = torch.zeros(S, dtype=torch.float32, device=dev)
        ind_reward = torch.zeros((S, A), dtype=torch.float32, device=dev)

        # Breakthrough event flags for Go-Explore Frontier Archive + SIL Priority
        ev_power = torch.zeros(S, dtype=torch.bool, device=dev)
        ev_relay = torch.zeros(S, dtype=torch.bool, device=dev)
        ev_revive = torch.zeros(S, dtype=torch.bool, device=dev)
        ev_boss_kill = torch.zeros(S, dtype=torch.bool, device=dev)
        ev_mission_win = torch.zeros(S, dtype=torch.bool, device=dev)

        # Decode 16 neural outputs (4 continuous move/aim + 12 discrete buttons; TarMAC handles squad comms!)
        out = outputs.reshape(S, A, 16)
        move_fwd = out[:, :, 0].clamp(-1.0, 1.0)
        move_str = out[:, :, 1].clamp(-1.0, 1.0)
        turn_yaw = out[:, :, 2].clamp(-1.0, 1.0) * MAX_TURN_YAW_RATE
        aim_pitch = out[:, :, 3].clamp(-1.0, 1.0) * MAX_AIM_PITCH_RATE

        w_sprint = out[:, :, 4] > 0.5
        w_fire = out[:, :, 5] > 0.5
        w_ads = out[:, :, 6] > 0.5
        w_reload = out[:, :, 7] > 0.5
        w_knife = out[:, :, 8] > 0.5
        w_interact = out[:, :, 9] > 0.5
        w_grenade = out[:, :, 10] > 0.5
        w_switch = out[:, :, 11] > 0.5
        w_jump = out[:, :, 12] > 0.5
        w_crouch = out[:, :, 13] > 0.5
        w_monkey = out[:, :, 14] > 0.5
        w_field = out[:, :, 15] > 0.5

        jump_press = w_jump & (~self.prev_jump)
        crouch_press = w_crouch & (~self.prev_crouch)
        sprint_press = w_sprint & (~self.prev_sprint)
        monkey_press = w_monkey & (~self.prev_monkey)
        field_press = w_field & (~self.prev_field)
        self.prev_jump, self.prev_crouch, self.prev_sprint, self.prev_monkey, self.prev_field = w_jump, w_crouch, w_sprint, w_monkey, w_field

        # 1. Timers & Health Regen & Field Upgrade passive charge
        self.ep_steps += alive_sq.long()
        self.survival_t += alive_sq.float() * dt
        self.fire_cd = (self.fire_cd - dt).clamp(min=0.0)
        self.knife_cd = (self.knife_cd - dt).clamp(min=0.0)
        self.interact_cd = (self.interact_cd - dt).clamp(min=0.0)
        self.grenade_cd = (self.grenade_cd - dt).clamp(min=0.0)
        self.switch_cd = (self.switch_cd - dt).clamp(min=0.0)
        self.hit_grace_t = (self.hit_grace_t - dt).clamp(min=0.0)
        self.slide_cd = (self.slide_cd - dt).clamp(min=0.0)
        self.dmg_cd = self.dmg_cd + dt
        self.insta_kill_t = (self.insta_kill_t - dt).clamp(min=0.0)
        self.double_pts_t = (self.double_pts_t - dt).clamp(min=0.0)

        self.field_active_t = (self.field_active_t - dt).clamp(min=0.0)
        self.field_charge = torch.where(
            alive_ag & (self.field_active_t <= 0.0),
            (self.field_charge + dt * 0.022).clamp(max=1.0),
            self.field_charge,
        )

        # Downed bleed-out countdown
        self.bleedout_t = torch.where(alive_sq[:, None] & self.is_downed, (self.bleedout_t - dt).clamp(min=0.0), self.bleedout_t)
        # Regen when standing
        has_qr = (self.perks_mask & PERK_BIT["quick_revive"]) != 0
        regen_ok = alive_ag & (self.dmg_cd >= torch.where(has_qr, 2.1, HEALTH_REGEN_DELAY)) & (self.hp < self.max_hp)
        self.hp = torch.where(regen_ok, (self.hp + self.max_hp * 0.48 * dt).clamp(max=self.max_hp), self.hp)

        # 2. Look & Movement (Standing + Crawl when downed + Sprint-Slide + Jump + 3D Height-Aware Collisions)
        self.yaw = torch.where(alive_sq[:, None], self.yaw + turn_yaw * dt, self.yaw)
        self.yaw = torch.atan2(torch.sin(self.yaw), torch.cos(self.yaw))
        self.pitch = torch.where(alive_sq[:, None], (self.pitch + (aim_pitch - self.pitch * AI_PITCH_DAMPING) * dt).clamp(-0.85, 0.65), self.pitch)

        sin_y, cos_y = torch.sin(self.yaw), torch.cos(self.yaw)
        fwd_x, fwd_z = -sin_y, -cos_y
        right_x, right_z = cos_y, -sin_y
        has_stamin = (self.perks_mask & PERK_BIT["stamin_up"]) != 0
        has_phd = (self.perks_mask & PERK_BIT["phd_slider"]) != 0

        # Aether Shroud cloak speed boost for Alpha (col 0)
        is_cloaked = torch.zeros((S, A), dtype=torch.bool, device=dev)
        is_cloaked[:, 0] = self.field_active_t[:, 0] > 0.0
        cloak_boost = torch.where(is_cloaked, 1.30, 1.0)

        # Tactical Sprint-Slide
        start_sl = alive_ag & crouch_press & (~self.is_sliding) & self.is_sprinting & self.is_grounded & (self.slide_cd <= 0.0) & (self.stamina >= SLIDE_STAMINA_COST)
        if start_sl.any():
            vlen = torch.sqrt(self.vx * self.vx + self.vz * self.vz + 1e-8)
            self.slide_dir_x = torch.where(start_sl, torch.where(vlen > 0.25, self.vx / vlen, fwd_x), self.slide_dir_x)
            self.slide_dir_z = torch.where(start_sl, torch.where(vlen > 0.25, self.vz / vlen, fwd_z), self.slide_dir_z)
            self.is_sliding = self.is_sliding | start_sl
            self.is_crouching = self.is_crouching | start_sl
            self.is_sprinting = self.is_sprinting & (~start_sl)
            self.slide_timer = torch.where(start_sl, SLIDE_DURATION, self.slide_timer)
            self.phd_blast_used = torch.where(start_sl, torch.zeros_like(self.phd_blast_used), self.phd_blast_used)
            self.stamina = torch.where(start_sl, (self.stamina - SLIDE_STAMINA_COST).clamp(min=0.0), self.stamina)
            self.sq_slides += start_sl.float().sum(dim=1)

        was_sl = self.is_sliding & (~start_sl)
        headroom = self._has_headroom_n().view(S, A)
        sc_jump = alive_ag & was_sl & jump_press & self.is_grounded & headroom
        sc_spr = alive_ag & was_sl & (~sc_jump) & sprint_press & ((SLIDE_DURATION - self.slide_timer) >= SLIDE_CANCEL_SPRINT_MIN) & (~self.sprint_exhausted) & (self.stamina > 0.01) & headroom
        self.slide_timer = torch.where(was_sl & (~sc_jump) & (~sc_spr), (self.slide_timer - dt).clamp(min=0.0), self.slide_timer)
        sl_end = was_sl & (sc_jump | sc_spr | (self.slide_timer <= 0.0))
        self.is_sliding = self.is_sliding & (~sl_end)
        self.slide_cd = torch.where(sl_end, SLIDE_COOLDOWN, self.slide_cd)
        self.vy = torch.where(sc_jump, JUMP_VELOCITY, self.vy)
        self.is_grounded = torch.where(sc_jump, torch.zeros_like(self.is_grounded), self.is_grounded)

        not_sl = ~self.is_sliding
        self.is_crouching = torch.where(self.is_sliding, torch.ones_like(self.is_crouching), torch.where(alive_ag & w_crouch, torch.ones_like(self.is_crouching), torch.where(headroom, torch.zeros_like(self.is_crouching), self.is_crouching)))
        can_spr = alive_ag & not_sl & (~w_ads) & (w_sprint | sc_spr) & ((move_fwd > 0.2) | sc_spr) & (~self.sprint_exhausted) & (self.stamina > 0.01) & ((~self.is_crouching) | headroom)
        self.is_crouching = torch.where(can_spr & headroom, torch.zeros_like(self.is_crouching), self.is_crouching)
        self.is_sprinting = can_spr & (~self.is_crouching)
        self.sprint_regen_delay = torch.where(self.is_sprinting, 0.55, (self.sprint_regen_delay - dt).clamp(min=0.0))
        self.stamina = torch.where(self.is_sprinting, (self.stamina - 24.0 * dt).clamp(min=0.0), torch.where((~self.is_sliding) & (self.sprint_regen_delay <= 0.0), (self.stamina + torch.where(has_stamin, 36.0, 26.0) * dt).clamp(max=self.max_stamina), self.stamina))
        self.sprint_exhausted = torch.where(self.stamina <= 0.01, torch.ones_like(self.sprint_exhausted), torch.where(self.stamina >= 20.0, torch.zeros_like(self.sprint_exhausted), self.sprint_exhausted))

        base_spd = BASE_WALK_SPEED * self.w_move[self.w_idx] * torch.where(has_stamin, 1.18, 1.0) * cloak_boost
        walk_spd = torch.where(self.is_downed, 1.15, torch.where(self.is_sprinting, base_spd * SPRINT_MULT, torch.where(self.is_crouching, base_spd * CROUCH_MULT, torch.where(w_ads, base_spd * ADS_MULT, base_spd))))
        wish_x = fwd_x * move_fwd + right_x * move_str
        wish_z = fwd_z * move_fwd + right_z * move_str
        wish_m = torch.sqrt(wish_x * wish_x + wish_z * wish_z + 1e-8)
        has_m = (move_fwd.abs() > 0.05) | (move_str.abs() > 0.05)
        tx = torch.where(has_m, (wish_x / wish_m.clamp(min=1e-4)) * walk_spd, 0.0)
        tz = torch.where(has_m, (wish_z / wish_m.clamp(min=1e-4)) * walk_spd, 0.0)
        blend = 1.0 - torch.exp(-torch.where(self.is_grounded, torch.where(has_m, 18.0, 15.0), 5.5) * dt)
        sl_spd = base_spd * CROUCH_MULT + (torch.where(has_stamin, SLIDE_INIT_SPEED_STAMIN, SLIDE_INIT_SPEED) * cloak_boost - base_spd * CROUCH_MULT) * (self.slide_timer / SLIDE_DURATION).clamp(0.0, 1.0)
        self.vx = torch.where(alive_sq[:, None], torch.where(self.is_sliding, self.slide_dir_x * sl_spd, self.vx + (tx - self.vx) * blend), 0.0)
        self.vz = torch.where(alive_sq[:, None], torch.where(self.is_sliding, self.slide_dir_z * sl_spd, self.vz + (tz - self.vz) * blend), 0.0)

        do_jmp = alive_ag & not_sl & jump_press & self.is_grounded
        self.is_crouching = torch.where(do_jmp & headroom, torch.zeros_like(self.is_crouching), self.is_crouching)
        self.vy = torch.where(do_jmp, JUMP_VELOCITY, self.vy)
        self.is_grounded = torch.where(do_jmp, torch.zeros_like(self.is_grounded), self.is_grounded)
        self.vy = torch.where(alive_sq[:, None], self.vy + GRAVITY * dt, 0.0)

        old_px, old_pz = self.px.clone(), self.pz.clone()
        nx, ny, nz, gr = self._move_collide_3d_n(self.vx.reshape(N) * dt, self.vy.reshape(N) * dt, self.vz.reshape(N) * dt, self._player_height().reshape(N))
        self.px = torch.where(alive_sq[:, None], nx.view(S, A), self.px)
        self.py = torch.where(alive_sq[:, None], ny.view(S, A), self.py)
        self.pz = torch.where(alive_sq[:, None], nz.view(S, A), self.pz)
        self.is_grounded = torch.where(alive_sq[:, None], gr.view(S, A), self.is_grounded)
        self.vy = torch.where(self.is_grounded & (self.vy < 0.0), 0.0, self.vy)

        disp = torch.sqrt(((self.px - old_px) ** 2 + (self.pz - old_pz) ** 2).clamp(min=1e-12))
        is_stk = alive_ag & (torch.sqrt(move_fwd * move_fwd + move_str * move_str) > 0.25) & ((disp / dt) < 0.8)
        self.stuck_level = torch.where(is_stk, (self.stuck_level + dt * 1.2).clamp(max=1.0), (self.stuck_level - dt * 2.5).clamp(min=0.0))
        ind_reward -= (alive_ag & (self.stuck_level > 0.35)).float() * 0.04

        # 3. NGU Per-Episode Visit Count Intrinsic Novelty!
        pz_idx = self._get_zone_idx(self.px, self.pz)
        qx = ((self.px + 42.0) / 8.0).long().clamp(0, 9)
        qz = ((self.pz + 48.0) / 8.0).long().clamp(0, 9)
        bucket = ((pz_idx * 43 + qx * 11 + qz + self.mission_stage[:, None] * 61) % NGU_TABLE_BUCKETS).clamp(0, NGU_TABLE_BUCKETS - 1)
        cur_cnt = torch.gather(self.ep_visits, 2, bucket[:, :, None]).squeeze(-1)
        new_cnt = cur_cnt + alive_ag.float()
        self.ep_visits.scatter_(2, bucket[:, :, None], new_cnt[:, :, None])
        ngu_ep = torch.where(alive_ag, 1.0 / torch.sqrt(new_cnt.clamp(min=1.0)), 0.0)
        self.last_ngu_r = ngu_ep

        # 4. Weapon Switch & Reloading
        do_sw = alive_ag & w_switch & (self.switch_cd <= 0.0) & (self.w2_idx >= 0)
        if do_sw.any():
            ind_reward -= (do_sw & (self.reload_t > 0.0)).float() * 0.50
            oi, op, om, or_ = self.w_idx.clone(), self.w_pap_tier.clone(), self.mag.clone(), self.reserve.clone()
            self.w_idx = torch.where(do_sw, self.w2_idx, self.w_idx)
            self.w_pap_tier = torch.where(do_sw, self.w2_pap_tier, self.w_pap_tier)
            self.mag = torch.where(do_sw, self.w2_mag, self.mag)
            self.reserve = torch.where(do_sw, self.w2_res, self.reserve)
            self.w2_idx, self.w2_pap_tier, self.w2_mag, self.w2_res = torch.where(do_sw, oi, self.w2_idx), torch.where(do_sw, op, self.w2_pap_tier), torch.where(do_sw, om, self.w2_mag), torch.where(do_sw, or_, self.w2_res)
            self.reload_t = torch.where(do_sw, 0.0, self.reload_t)
            self.switch_cd = torch.where(do_sw, 0.55, self.switch_cd)

        cur_mag_max = self._w_mag_max(self.w_idx, self.w_pap_tier)
        was_rel = self.reload_t > 0.0
        self.reload_t = (self.reload_t - dt).clamp(min=0.0)
        fin_rel = alive_ag & was_rel & (self.reload_t <= 0.0)
        if fin_rel.any():
            take = torch.minimum((cur_mag_max - self.mag).clamp(min=0.0), self.reserve)
            self.mag = torch.where(fin_rel, self.mag + take, self.mag)
            self.reserve = torch.where(fin_rel, self.reserve - take, self.reserve)
            ind_reward += (fin_rel & self.reload_start_low).float() * 0.35
            self.reload_start_low = torch.where(fin_rel, torch.zeros_like(self.reload_start_low), self.reload_start_low)
        st_rel = alive_ag & (self.reload_t <= 0.0) & (self.reserve > 0.0) & ((w_reload & (self.mag < cur_mag_max)) | (w_fire & (self.mag <= 0.0)))
        if st_rel.any():
            r_dur = self.w_reload[self.w_idx] * torch.where((self.perks_mask & PERK_BIT["speed_cola"]) != 0, 0.5, 1.0)
            self.reload_t = torch.where(st_rel, r_dur, self.reload_t)
            self.reload_start_low = torch.where(st_rel, (self.mag / cur_mag_max.clamp(min=1.0)) < 0.40, self.reload_start_low)

        # 5. Field Upgrades (Alpha Cloak, Bravo Healing Aura + Instant Revive, Charlie Frenzied Guard, Delta Tesla Mine!)
        # Level-triggered because `field_charge` immediately resets to 0.0 on activation.
        # Impact-gated rewards prevent empty-room spam while giving a crisp combat signal so logit[15] climbs > 0!
        has_combat = self.z_alive.any(dim=1)[:, None]
        z_d2_all = (self.z_x[:, None, :] - self.px[:, :, None]) ** 2 + (self.z_z[:, None, :] - self.pz[:, :, None]) ** 2
        near_threat = (self.z_alive[:, None, :] & (z_d2_all <= 9.0 * 9.0)).any(dim=2)  # [S, 4]
        ind_reward -= (alive_ag & (self.field_charge >= 1.0) & (~w_field) & near_threat).float() * 0.20
        do_field = alive_ag & w_field & (self.field_charge >= 1.0)
        # Track all zombies alive BEFORE combat step so ANY kill source (Mine/Gun/Knife/Frag/Monkey/Trap) credits bosses & Warden!
        pre_combat_boss_alive = self.z_alive & (self.z_is_boss > 0)
        pre_combat_warden_alive = self.z_alive & (self.z_is_boss == 3)
        if do_field.any():
            self.field_charge = torch.where(do_field, 0.0, self.field_charge)
            self.sq_field_uses += do_field.float().sum(dim=1)
            # Alpha (0): Aether Shroud 5s (impact-gated: threat nearby or damaged!)
            a_f = do_field[:, 0]
            self.field_active_t[:, 0] = torch.where(a_f, 5.0, self.field_active_t[:, 0])
            a_useful = a_f & (near_threat[:, 0] | (self.hp[:, 0] < self.max_hp[:, 0] * 0.85))
            ind_reward[:, 0] += a_useful.float() * 12.0 + a_f.float() * 1.5
            # Bravo (1): Healing Aura (squad full HP + instant revive downed non-bled-out teammates within 14m!)
            b_f = do_field[:, 1]
            if b_f.any():
                self.field_active_t[:, 1] = torch.where(b_f, 2.5, self.field_active_t[:, 1])
                bd = torch.sqrt(((self.px - self.px[:, 1:2]) ** 2 + (self.pz - self.pz[:, 1:2]) ** 2).clamp(min=1e-8))
                rev_b = b_f[:, None] & self.is_downed & (self.bleedout_t > 0.0) & (bd <= 14.0)
                missing_hp_frac = torch.where(
                    ~self.is_downed, (1.0 - self.hp / self.max_hp.clamp(min=1.0)).clamp(0.0, 1.0), 0.0
                ).sum(dim=1)
                self.is_downed = self.is_downed & (~rev_b)
                self.hp = torch.where(b_f[:, None] & (~self.is_downed), self.max_hp, self.hp)
                self.hit_grace_t = torch.where(rev_b, 1.5, self.hit_grace_t)
                rcnt = rev_b.float().sum(dim=1)
                self.sq_revives += rcnt
                ev_revive = ev_revive | (rcnt > 0.0)
                sq_reward += rcnt * 42.0 + b_f.float() * missing_hp_frac * 8.0
                ind_reward[:, 1] += rcnt * 32.0 + b_f.float() * (1.5 + missing_hp_frac * 10.0)
            # Charlie (2): Frenzied Guard (full 150 Armor + 7s taunt + slow!)
            c_f = do_field[:, 2]
            arm_gain = ((MAX_PLAYER_ARMOR - self.armor[:, 2]).clamp(min=0.0) / MAX_PLAYER_ARMOR)
            self.field_active_t[:, 2] = torch.where(c_f, 7.0, self.field_active_t[:, 2])
            self.armor[:, 2] = torch.where(c_f, MAX_PLAYER_ARMOR, self.armor[:, 2])
            c_useful = c_f & (near_threat[:, 2] | (arm_gain > 0.25))
            ind_reward[:, 2] += c_useful.float() * (6.0 + arm_gain * 8.0) + c_f.float() * 1.5
            # Delta (3): Tesla Energy Mine (6.2m 2400-dmg arc blast — rewarded for real kills/hits!)
            d_f = do_field[:, 3]
            if d_f.any():
                self.field_active_t[:, 3] = torch.where(d_f, 2.8, self.field_active_t[:, 3])
                md2 = (self.z_x - self.px[:, 3:4]) ** 2 + (self.z_z - self.pz[:, 3:4]) ** 2
                in_em = d_f[:, None] & self.z_alive & (md2 <= 6.2 * 6.2)
                prev_al = self.z_alive.clone()
                self.z_hp = torch.where(in_em, self.z_hp - 2400.0, self.z_hp)
                ek = prev_al & in_em & (self.z_hp <= 0.0)
                self.z_alive = self.z_alive & (~ek)
                kcnt = ek.float().sum(dim=1)
                self.sq_kills += kcnt
                self.points[:, 3] += kcnt * 60.0
                self._maybe_spawn_powerup(ek)
                ind_reward[:, 3] += kcnt * 4.5 + (d_f & (kcnt > 0.0)).float() * 6.0 + d_f.float() * 1.0

        # 6. Firing (All 4 operators simultaneously in parallel with strict 3D wall-occluded raycast!)
        pts_mult = torch.where(self.double_pts_t > 0.0, 2.0, 1.0)[:, None]
        insta = self.insta_kill_t > 0.0
        do_fire = alive_ag & w_fire & (self.fire_cd <= 0.0) & (self.reload_t <= 0.0) & (self.mag >= 1.0)
        if do_fire.any():
            has_dt2 = (self.perks_mask & PERK_BIT["double_tap"]) != 0
            has_dsh = (self.perks_mask & PERK_BIT["deadshot"]) != 0
            rpm = self._w_rpm(self.w_idx, self.w_pap_tier) * torch.where(has_dt2, 1.33, 1.0)
            self.fire_cd = torch.where(do_fire, 60.0 / rpm.clamp(min=30.0), self.fire_cd)
            self.mag = torch.where(do_fire, (self.mag - 1.0).clamp(min=0.0), self.mag)
            self.sq_shots += do_fire.float().sum(dim=1)

            dsh_c = torch.where(has_dsh, 0.60, 1.0)
            spr = torch.where(w_ads, self.w_ads_spread[self.w_idx], self.w_hip_spread[self.w_idx]) * dsh_c
            eyaw = self.yaw + torch.randn((S, A), device=dev) * spr * 0.55
            epit = (self.pitch + torch.randn((S, A), device=dev) * spr * 0.55).clamp(-1.4, 1.4)
            lx = (-torch.sin(eyaw) * torch.cos(epit)).reshape(N)
            ly = torch.sin(epit).reshape(N)
            lz = (-torch.cos(eyaw) * torch.cos(epit)).reshape(N)
            eye_n = self._eye_y().reshape(N)
            w_rng_n = self.w_range[self.w_idx].reshape(N)

            self.pitch = torch.where(do_fire, (self.pitch + self.w_recoil_p[self.w_idx] * 0.18 * dsh_c).clamp(-0.85, 0.65), self.pitch)
            wall_t = self._raycast_3d_walls(self.px.reshape(N)[:, None], eye_n[:, None], self.pz.reshape(N)[:, None], lx[:, None], ly[:, None], lz[:, None], w_rng_n[:, None]).squeeze(1).view(S, A)

            # Ray vs all S zombies for each of the 4 operators [S, 4, Z]
            zdx = self.z_x[:, None, :] - self.px[:, :, None]
            zdz = self.z_z[:, None, :] - self.pz[:, :, None]
            zdy_h = self.z_head_y[:, None, :] - self._eye_y()[:, :, None]
            zdy_b = self.z_head_y[:, None, :] * 0.62 - self._eye_y()[:, :, None]
            lx3, ly3, lz3 = lx.view(S, A, 1), ly.view(S, A, 1), lz.view(S, A, 1)
            proj_h = zdx * lx3 + zdy_h * ly3 + zdz * lz3
            proj_b = zdx * lx3 + zdy_b * ly3 + zdz * lz3
            perp_h = torch.sqrt(((zdx * zdx + zdz * zdz + zdy_h * zdy_h) - proj_h * proj_h).clamp(min=0.0))
            perp_b = torch.sqrt(((zdx * zdx + zdz * zdz + zdy_b * zdy_b) - proj_b * proj_b).clamp(min=0.0))

            h_rad = torch.where(self.z_is_boss[:, None, :] > 0, 0.48, 0.28)
            b_rad = self.z_radius[:, None, :] + 0.08
            wlim = wall_t[:, :, None]
            za3 = self.z_alive[:, None, :]
            hit_h = za3 & (proj_h > 0.05) & (proj_h < wlim) & (perp_h <= h_rad) & do_fire[:, :, None]
            hit_b = za3 & (proj_b > 0.05) & (proj_b < wlim) & (perp_b <= b_rad) & do_fire[:, :, None]
            any_h = hit_h | hit_b

            # Pick closest zombie hit per operator [S, 4]
            best_d, best_z = torch.where(any_h, proj_b, torch.full_like(proj_b, 1e9)).min(dim=2)
            did_hit = do_fire & (best_d < 1e8)
            is_hs_hit = did_hit & torch.gather(hit_h, 2, best_z[:, :, None]).squeeze(2)

            base_d = self._w_damage(self.w_idx, self.w_pap_tier) * torch.where(has_dt2, 2.0, 1.0)
            pel_f = torch.where(self.w_pellets[self.w_idx] > 1.0, (self.w_pellets[self.w_idx] * 0.65).clamp(min=1.0), 1.0)
            hs_m = self.w_hs_mult[self.w_idx] * torch.where(has_dsh, 1.35, 1.0)
            shot_dmg = base_d * pel_f * torch.where(is_hs_hit, hs_m, 1.0)
            # Cap insta-kill on bosses
            tgt_is_boss = torch.gather(self.z_is_boss, 1, best_z) > 0
            shot_dmg = torch.where(insta[:, None] & (~tgt_is_boss), 99999.0, shot_dmg)

            # Accumulate damage from all 4 operators onto shared zombies [S, Z] via scatter_add_
            dmg_mat = torch.zeros_like(self.z_hp)
            dmg_mat.scatter_add_(1, best_z, torch.where(did_hit, shot_dmg, 0.0))
            prev_al = self.z_alive.clone()
            self.z_hp = self.z_hp - dmg_mat
            killed_z = prev_al & (self.z_hp <= 0.0) & (dmg_mat > 0.0)
            self.z_alive = self.z_alive & (~killed_z)

            # Credit kills & shots (unified boss/Warden kill check runs post-combat below for ALL damage sources!)
            op_got_kill = did_hit & torch.gather(killed_z, 1, best_z)
            op_hs_kill = op_got_kill & is_hs_hit
            tot_k = killed_z.float().sum(dim=1)

            self.sq_hits += did_hit.float().sum(dim=1)
            self.sq_kills += tot_k
            self.sq_headshots += op_hs_kill.float().sum(dim=1)
            # Authentic Power-Up drop chance (~14% on zombie kill -> Max Ammo, Insta-Kill, Double Points, Nuke!)
            self._maybe_spawn_powerup(killed_z)

            pts_g = (did_hit.float() * 15.0 + op_got_kill.float() * 60.0 + op_hs_kill.float() * 40.0) * pts_mult
            self.points += pts_g
            self.total_points += pts_g
            self.field_charge = (self.field_charge + op_got_kill.float() * 0.09).clamp(max=1.0)

            # Boss damage, clean squad kills & strict anti-wall-spray aim discipline!
            boss_dmg_s = (dmg_mat * (self.z_is_boss > 0).float()).sum(dim=1)
            sq_reward += (boss_dmg_s / 600.0).clamp(max=6.0) + tot_k * 0.40

            missed = do_fire & (~did_hit)
            wall_s = missed & (wall_t < self.w_range[self.w_idx] - 0.5)
            self.sq_wall_shots += wall_s.float().sum(dim=1)

            ind_reward += did_hit.float() * 0.45 + is_hs_hit.float() * 0.80 + op_got_kill.float() * 2.5 + op_hs_kill.float() * 2.2
            ind_reward -= missed.float() * 0.26 + (wall_s & (self.last_head_align < 0.22)).float() * 0.65

        # 7. Melee Knife, Frag Grenades, Monkey Bombs
        do_kn = alive_ag & w_knife & (self.knife_cd <= 0.0)
        if do_kn.any():
            self.knife_cd = torch.where(do_kn, 0.52, self.knife_cd)
            zdx = self.z_x[:, None, :] - self.px[:, :, None]
            zdz = self.z_z[:, None, :] - self.pz[:, :, None]
            zd2 = zdx * zdx + zdz * zdz
            in_m = self.z_alive[:, None, :] & (zd2 <= 2.45 * 2.45) & do_kn[:, :, None]
            md2, mz = torch.where(in_m, zd2, torch.full_like(zd2, 1e9)).min(dim=2)
            hit_m = do_kn & (md2 < 1e8)
            mz_is_boss = torch.gather(self.z_is_boss, 1, mz) > 0
            dmg_m = torch.zeros_like(self.z_hp)
            m_amt = torch.where(insta[:, None] & (~mz_is_boss), 99999.0, 150.0)
            dmg_m.scatter_add_(1, mz, torch.where(hit_m, m_amt, 0.0))
            prev_al = self.z_alive.clone()
            self.z_hp -= dmg_m
            mk = prev_al & (self.z_hp <= 0.0) & (dmg_m > 0.0)
            self.z_alive = self.z_alive & (~mk)
            mk_c = mk.float().sum(dim=1)
            self.sq_kills += mk_c
            self.sq_melee_kills += mk_c
            self._maybe_spawn_powerup(mk)
            op_mk = hit_m & torch.gather(mk, 1, mz)
            self.points += (hit_m.float() * 10.0 + op_mk.float() * 120.0) * pts_mult
            self.field_charge = (self.field_charge + op_mk.float() * 0.12).clamp(max=1.0)
            ind_reward += hit_m.float() * 0.35 + op_mk.float() * 2.8

        do_gr = alive_ag & w_grenade & (self.grenade_cd <= 0.0) & (self.grenades >= 1.0)
        if do_gr.any():
            self.grenades = torch.where(do_gr, self.grenades - 1.0, self.grenades)
            self.grenade_cd = torch.where(do_gr, 2.4, self.grenade_cd)
            gx = self.px + fwd_x * 4.2
            gz = self.pz + fwd_z * 4.2
            gd2 = (self.z_x[:, None, :] - gx[:, :, None]) ** 2 + (self.z_z[:, None, :] - gz[:, :, None]) ** 2
            in_g = (do_gr[:, :, None] & self.z_alive[:, None, :] & (gd2 <= 5.2 * 5.2)).any(dim=1)
            prev_al = self.z_alive.clone()
            self.z_hp = torch.where(in_g, self.z_hp - 1150.0, self.z_hp)
            gk = prev_al & in_g & (self.z_hp <= 0.0)
            self.z_alive = self.z_alive & (~gk)
            gcnt = gk.float().sum(dim=1)
            self.sq_kills += gcnt
            self.sq_grenade_kills += gcnt
            sq_reward += gcnt * 2.2

        do_mnk = alive_ag & monkey_press & (self.monkey_bombs >= 1.0) & (self.monkey_timer[:, None] <= 0.0)
        if do_mnk.any():
            first_m = do_mnk.float().argmax(dim=1)
            any_m = do_mnk.any(dim=1)
            self.monkey_bombs[self.s_idx, first_m] = torch.where(any_m, (self.monkey_bombs[self.s_idx, first_m] - 1.0).clamp(min=0.0), self.monkey_bombs[self.s_idx, first_m])
            self.monkey_x = torch.where(any_m, self.px[self.s_idx, first_m] + fwd_x[self.s_idx, first_m] * 4.5, self.monkey_x)
            self.monkey_z = torch.where(any_m, self.pz[self.s_idx, first_m] + fwd_z[self.s_idx, first_m] * 4.5, self.monkey_z)
            self.monkey_timer = torch.where(any_m, MONKEY_FUSE_DURATION, self.monkey_timer)
            self.sq_monkeys += any_m.float()

        was_mnk = self.monkey_timer > 0.0
        self.monkey_timer = (self.monkey_timer - dt).clamp(min=0.0)
        det_mnk = alive_sq & was_mnk & (self.monkey_timer <= 0.0)
        if det_mnk.any():
            md2 = (self.z_x - self.monkey_x[:, None]) ** 2 + (self.z_z - self.monkey_z[:, None]) ** 2
            in_mb = det_mnk[:, None] & self.z_alive & (md2 <= MONKEY_BLAST_RADIUS * MONKEY_BLAST_RADIUS)
            prev_al = self.z_alive.clone()
            self.z_hp = torch.where(in_mb, self.z_hp - MONKEY_BLAST_DAMAGE, self.z_hp)
            mk = prev_al & in_mb & (self.z_hp <= 0.0)
            self.z_alive = self.z_alive & (~mk)
            self.sq_kills += mk.float().sum(dim=1)
            sq_reward += mk.float().sum(dim=1) * 2.5

        # 8. Teammate Revive Channeling + World Interactions (Doors, Power, Relays, Traps, Perks, PaP, Armor, Wall-Buys)
        r_sq, r_ind, ev_p, ev_r, ev_rv = self._process_coop_interactions(alive_ag, w_interact, dt)
        sq_reward += r_sq
        ind_reward += r_ind
        ev_power = ev_power | ev_p
        ev_relay = ev_relay | ev_r
        ev_revive = ev_revive | ev_rv

        # 9. Relay Charging Progress + Warden Spawn + Corridor Traps Frying Zombies
        r_rel_sq, ev_rel_done = self._update_relays_and_traps(alive_sq, dt)
        sq_reward += r_rel_sq
        ev_relay = ev_relay | ev_rel_done

        # 9b. Power-Up Drop Timers & Squad Collection (Max Ammo, Insta-Kill, Double Points, Nuke!)
        sq_reward += self._update_powerups(alive_sq, alive_ag, dt)

        # 9c. Unified Post-Combat Boss Kill & Lazarus Warden Victory Check (handles Gun, Mine, Knife, Frag, Monkey & Trap kills!)
        boss_killed_any = pre_combat_boss_alive & (~self.z_alive)
        if boss_killed_any.any():
            bk_cnt = boss_killed_any.float().sum(dim=1)
            self.sq_boss_kills += bk_cnt
            ev_boss_kill = ev_boss_kill | (bk_cnt > 0.0)
            sq_reward += bk_cnt * 45.0
        warden_killed_any = (pre_combat_warden_alive & (~self.z_alive)).any(dim=1)
        win_now = alive_sq & warden_killed_any & (~self.mission_completed)
        if win_now.any():
            self.mission_completed = self.mission_completed | win_now
            self.mission_stage = torch.where(win_now, 3, self.mission_stage)
            self.points += win_now[:, None].float() * 5000.0
            self.hp = torch.where(win_now[:, None], self.max_hp, self.hp)
            self.armor = torch.where(win_now[:, None], MAX_PLAYER_ARMOR, self.armor)
            sq_reward += win_now.float() * 320.0
            ev_mission_win = ev_mission_win | win_now

        # 10. Zombies, Multi-Target Squad Aggro, Warden Plasma Pillars & Jumpable Shockwave Ring!
        z_sq_r, z_ind_r = self._update_squad_zombies(alive_sq, is_cloaked, dt)
        sq_reward += z_sq_r
        ind_reward += z_ind_r

        # 11. Pure alive survival tick & Stratified Go-Explore Frontier Snapshots!
        # (Snapshot Tier 2 ONLY on Relay COMPLETION `ev_rel_done`, never on Relay start!)
        sq_reward += alive_sq.float() * 0.04
        if self.stage > 0:
            if ev_power.any():
                self.record_frontier_states(ev_power, tier=1)
            if ev_rel_done.any():
                self.record_frontier_states(ev_rel_done, tier=2)
            if ev_boss_kill.any() or (self.mission_stage == 2).any():
                w_front = alive_sq & (self.mission_stage == 2) & (torch.rand(S, device=dev) < 0.03)
                if w_front.any():
                    self.record_frontier_states(w_front, tier=3)
            if ev_revive.any():
                self.record_frontier_states(ev_revive, tier=1)

        # Combine 62% Shared Squad Reward + 38% Individual Credit per operator!
        total_r = (sq_reward[:, None] * 0.62 + ind_reward * 0.38).reshape(N)

        # Separate true termination (squad wipe) from episode horizon truncation (for clean GAE bootstrapping!)
        terminated_sq = self.done.clone()
        truncated_sq = torch.zeros_like(self.done)
        if self.stage > 0 and self.max_episode_steps > 0:
            truncated_sq = (~terminated_sq) & (self.ep_steps >= self.max_episode_steps)
            self.done = terminated_sq | truncated_sq

        done_sq = self.done.clone() if auto_reset else self.done
        if auto_reset and done_sq.any():
            self.reset_mask(done_sq)

        next_obs = self.get_sensors()
        done_n = done_sq[:, None].expand(S, A).reshape(N)
        term_n = terminated_sq[:, None].expand(S, A).reshape(N)
        trunc_n = truncated_sq[:, None].expand(S, A).reshape(N)
        events = {
            "power": ev_power,
            "relay": ev_rel_done,
            "revive": ev_revive,
            "boss_kill": ev_boss_kill,
            "mission_win": ev_mission_win,
            "terminated": term_n,
            "truncated": trunc_n,
        }
        return next_obs, total_r, self.last_ngu_r.reshape(N), done_n, events

    # ========================================================================
    # Co-Op Interactions, Relays, Corridor Traps & Squad Zombies
    # ========================================================================

    def _process_coop_interactions(self, alive_ag: torch.Tensor, w_interact: torch.Tensor, dt: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        S, A, dev = self.S, self.A, self.device
        sq_r = torch.zeros(S, dtype=torch.float32, device=dev)
        ind_r = torch.zeros((S, A), dtype=torch.float32, device=dev)
        ev_pwr = torch.zeros(S, dtype=torch.bool, device=dev)
        ev_rel = torch.zeros(S, dtype=torch.bool, device=dev)
        ev_rev = torch.zeros(S, dtype=torch.bool, device=dev)

        # 1. Continuous Teammate Revive Channeling (3.0s within 2.65m — ONLY non-bled-out teammates, decays when abandoned!)
        is_reviving_op = torch.zeros((S, A), dtype=torch.bool, device=dev)
        being_rev = torch.zeros((S, A), dtype=torch.bool, device=dev)
        want_rev = alive_ag & w_interact
        revivable_mate = self.is_downed & (self.bleedout_t > 0.0)
        if want_rev.any() and revivable_mate.any():
            # Pairwise [S, 4_rescuer, 4_target]
            dx = self.px[:, None, :] - self.px[:, :, None]
            dz = self.pz[:, None, :] - self.pz[:, :, None]
            d = torch.sqrt((dx * dx + dz * dz).clamp(min=1e-8))
            eye_m = torch.eye(A, dtype=torch.bool, device=dev)[None, :, :]
            pair_ok = want_rev[:, :, None] & revivable_mate[:, None, :] & (~eye_m) & (d <= REVIVE_REACH)
            being_rev = pair_ok.any(dim=1)  # [S, 4]
            is_reviving_op = pair_ok.any(dim=2)  # [S, 4]
            self.revive_prog = torch.where(being_rev, (self.revive_prog + dt / REVIVE_CHANNEL_TIME).clamp(max=1.0), self.revive_prog)
            ind_r += is_reviving_op.float() * 0.55  # smooth channel feedback
            comp = revivable_mate & (self.revive_prog >= 1.0)
            if comp.any():
                self.is_downed = self.is_downed & (~comp)
                self.hp = torch.where(comp, self.max_hp, self.hp)
                self.hit_grace_t = torch.where(comp, 1.5, self.hit_grace_t)
                self.revive_prog = torch.where(comp, 0.0, self.revive_prog)
                rcnt = comp.float().sum(dim=1)
                self.sq_revives += rcnt
                ev_rev = ev_rev | (rcnt > 0.0)
                sq_r += rcnt * 46.0
                rescuer_m = (pair_ok & comp[:, None, :]).any(dim=2)
                self.points += rescuer_m.float() * 250.0
                self.field_charge = (self.field_charge + rescuer_m.float() * 0.25).clamp(max=1.0)
                ind_r += rescuer_m.float() * 38.0
        # Decay abandoned revive progress cleanly (matches SquadManager.ts!)
        self.revive_prog = torch.where(self.is_downed & (~being_rev), (self.revive_prog - dt * 0.45).clamp(min=0.0), self.revive_prog)

        # 2. Discrete Station/Door/Power/Relay/Trap/Perk/PaP/Armor/Wall-Buy Presses (blocked while channeling a revive!)
        do_int = alive_ag & w_interact & (~is_reviving_op) & (self.interact_cd <= 0.0)
        if not do_int.any():
            return sq_r, ind_r, ev_pwr, ev_rel, ev_rev

        N = self.N
        px, pz = self.px.reshape(N), self.pz.reshape(N)
        p_zone = self._get_zone_idx(px, pz)
        un_z = self.zones_unlocked[:, None, :].expand(S, A, NUM_ZONES).reshape(N, NUM_ZONES).clone()
        un_z[self.n_idx, p_zone] = True
        d_op_n = self.doors_open[:, None, :].expand(S, A, self.num_doors).reshape(N, self.num_doors)
        rs_n = self.relay_state[:, None, :].expand(S, A, self.num_relays).reshape(N, self.num_relays)
        ta_n = self.ctrap_act_t[:, None, :].expand(S, A, self.num_traps).reshape(N, self.num_traps)
        tc_n = self.ctrap_cd_t[:, None, :].expand(S, A, self.num_traps).reshape(N, self.num_traps)
        pwr_n = self.power_on[:, None].expand(S, A).reshape(N)
        perks = self.perks_mask.reshape(N)
        w_idx = self.w_idx.reshape(N)
        w_pap = self.w_pap_tier.reshape(N)
        w2_i = self.w2_idx.reshape(N)
        pts_n = self.points.reshape(N)

        od = torch.sqrt(((self.obj_x[None, :] - px[:, None]) ** 2 + (self.obj_z[None, :] - pz[:, None]) ** 2).clamp(min=1e-8))
        k_mat = self.obj_kind[None, :]
        zone_ok = un_z[:, self.obj_zone]
        d_av = (~d_op_n[:, self.obj_sub_door]) & (un_z[:, self.door_zA[self.obj_sub_door]] | un_z[:, self.door_zB[self.obj_sub_door]])
        wb_own = (w_idx[:, None] == self.obj_sub_wpn[None, :]) | (w2_i[:, None] == self.obj_sub_wpn[None, :])
        valid = torch.where(
            k_mat == 0, d_av,
            torch.where(k_mat == 1, (~pwr_n[:, None]) & zone_ok,
            torch.where(k_mat == 2, zone_ok & ((perks[:, None] & self.obj_sub[None, :]) == 0) & (pwr_n[:, None] | (~self.obj_perk_needs_pwr[None, :])),
            torch.where(k_mat == 3, zone_ok & pwr_n[:, None] & (w_pap[:, None] < 3),
            torch.where(k_mat == 4, zone_ok,
            torch.where(k_mat == 6, zone_ok & ((self.armor.reshape(N)[:, None] < MAX_PLAYER_ARMOR) | (self.monkey_bombs.reshape(N)[:, None] < MAX_MONKEY_BOMBS)),
            torch.where(k_mat == 7, zone_ok,
            torch.where(k_mat == 8, zone_ok & pwr_n[:, None] & (rs_n[:, self.obj_sub_relay] == 1),
            zone_ok & pwr_n[:, None] & (ta_n[:, self.obj_sub_trap] <= 0.0) & (tc_n[:, self.obj_sub_trap] <= 0.0))))))))
        )
        cost = self.obj_cost[None, :].expand(N, -1).clone()
        cost = torch.where(k_mat == 3, self._w_pap_cost(w_pap)[:, None], cost)
        cost = torch.where((k_mat == 4) & wb_own, cost * 0.5, cost)
        same_z = self.obj_is_door[None, :] | (self.obj_zone[None, :] == p_zone[:, None])
        ok = valid & same_z & (od <= self.obj_reach[None, :]) & (pts_n[:, None] >= cost) & do_int.reshape(N)[:, None]
        if not ok.any():
            return sq_r, ind_r, ev_pwr, ev_rel, ev_rev

        best_d, best_o = torch.where(ok, od, torch.full_like(od, 1e9)).min(dim=1)
        act = best_d < 1e8
        act_sa = act.view(S, A)
        kind = self.obj_kind[best_o].view(S, A)
        sub = self.obj_sub[best_o].view(S, A)
        c_sa = cost[self.n_idx, best_o].view(S, A)

        # Deduplicate simultaneous multi-agent purchases of the SAME Door (kind 0) or Corridor Trap (kind 9)
        # so only ONE operator pays the cost!
        is_shared_buy = act_sa & ((kind == 0) | (kind == 9))
        if is_shared_buy.any():
            for op_i in range(1, A):
                dup = is_shared_buy[:, op_i] & (
                    is_shared_buy[:, :op_i]
                    & (kind[:, :op_i] == kind[:, op_i : op_i + 1])
                    & (sub[:, :op_i] == sub[:, op_i : op_i + 1])
                ).any(dim=1)
                act_sa[:, op_i] = act_sa[:, op_i] & (~dup)

        self.points = torch.where(act_sa, (self.points - c_sa).clamp(min=0.0), self.points)
        self.interact_cd = torch.where(act_sa, 0.55, self.interact_cd)

        # Shared Doors (kind 0)
        is_door = act_sa & (kind == 0)
        if is_door.any():
            for di in range(self.num_doors):
                dm = (is_door & (sub == di)).any(dim=1) & (~self.doors_open[:, di])
                if dm.any():
                    self.doors_open[:, di] = self.doors_open[:, di] | dm
                    self.sq_doors_cnt += dm.float()
                    sq_r += dm.float() * 24.0
            self.zones_unlocked = self._compute_unlocked_zones(self.doors_open)

        # Shared Power Switch (kind 1) -> unlocks all 3 Containment Relays!
        is_pwr = (act_sa & (kind == 1)).any(dim=1) & (~self.power_on)
        if is_pwr.any():
            self.power_on = self.power_on | is_pwr
            self.mission_stage = torch.where(is_pwr & (self.mission_stage == 0), 1, self.mission_stage)
            self.relay_state = torch.where(is_pwr[:, None] & (self.relay_state == 0), 1, self.relay_state)
            sq_r += is_pwr.float() * 75.0
            ev_pwr = ev_pwr | is_pwr

        # Relays Start Charge (kind 8)
        is_rel = act_sa & (kind == 8)
        if is_rel.any():
            for ri in range(self.num_relays):
                rm = (is_rel & (sub == ri)).any(dim=1) & (self.relay_state[:, ri] == 1)
                if rm.any():
                    self.relay_state[:, ri] = torch.where(rm, 2, self.relay_state[:, ri])
                    self.relay_prog[:, ri] = torch.where(rm, 0.0, self.relay_prog[:, ri])
                    self.relay_boss_cnt += rm.long()
                    sq_r += rm.float() * 8.0  # small start credit; big +95 payoff ONLY on clean completion!
                    ev_rel = ev_rel | rm
                    # Spawn ambush (without stealing from round wave!) + Panzer on Relay #2, Tesla on Relay #3!
                    for _ in range(4):
                        self._spawn_one_zombie(rm, decrement_wave=False)
                    p_boss = rm & (self.relay_boss_cnt == 2)
                    t_boss = rm & (self.relay_boss_cnt == 3)
                    if p_boss.any():
                        self._spawn_mini_boss(p_boss, boss_code=1)
                    if t_boss.any():
                        self._spawn_mini_boss(t_boss, boss_code=2)

        # Corridor Traps (kind 9) — small trigger reward; big payoff comes from actual trap kills!
        is_trp = act_sa & (kind == 9)
        if is_trp.any():
            for ti in range(self.num_traps):
                tm = (is_trp & (sub == ti)).any(dim=1) & (self.ctrap_act_t[:, ti] <= 0.0) & (self.ctrap_cd_t[:, ti] <= 0.0)
                if tm.any():
                    self.ctrap_act_t[:, ti] = torch.where(tm, self.ctrap_dur[ti], self.ctrap_act_t[:, ti])
                    self.sq_traps_used += tm.float()
                    sq_r += tm.float() * 3.5

        # Perks (kind 2)
        is_pk = act_sa & (kind == 2)
        if is_pk.any():
            self.perks_mask = torch.where(is_pk, self.perks_mask | sub, self.perks_mask)
            gj = is_pk & (sub == PERK_BIT["juggernog"])
            gs = is_pk & (sub == PERK_BIT["stamin_up"])
            self.max_hp = torch.where(gj, 250.0, self.max_hp)
            self.hp = torch.where(gj, self.max_hp, self.hp)
            self.max_stamina = torch.where(gs, 200.0, self.max_stamina)
            self.stamina = torch.where(gs, self.max_stamina, self.stamina)
            self.sq_perks_cnt += is_pk.float().sum(dim=1)
            ind_r += is_pk.float() * 16.0 + gj.float() * 24.0

        # Pack-a-Punch I -> II -> III (kind 3)
        is_pap = act_sa & (kind == 3)
        if is_pap.any():
            self.w_pap_tier = torch.where(is_pap, (self.w_pap_tier + 1).clamp(max=3), self.w_pap_tier)
            self.mag = torch.where(is_pap, self._w_mag_max(self.w_idx, self.w_pap_tier), self.mag)
            self.reserve = torch.where(is_pap, self._w_res_max(self.w_idx, self.w_pap_tier), self.reserve)
            self.best_weapon_power = torch.maximum(self.best_weapon_power, torch.where(is_pap, self._w_power(self.w_idx, self.w_pap_tier), 0.0))
            self.sq_pap_cnt += is_pap.float().sum(dim=1)
            ind_r += is_pap.float() * 48.0
            sq_r += is_pap.float().sum(dim=1) * 18.0

        # Wall-Buys (kind 4) — disciplined: rewards upgrades, penalizes downgrades!
        is_wb = act_sa & (kind == 4)
        if is_wb.any():
            sw = sub.clamp(0, len(self.weapon_ids) - 1)
            own1 = is_wb & (self.w_idx == sw)
            own2 = is_wb & (self.w2_idx == sw)
            new_g = is_wb & (~own1) & (~own2)
            self.reserve = torch.where(own1, self._w_res_max(self.w_idx, self.w_pap_tier), self.reserve)
            safe_w2_wb = self.w2_idx.clamp(min=0)
            self.w2_res = torch.where(own2, self._w_res_max(safe_w2_wb, self.w2_pap_tier), self.w2_res)
            cur_p = self._w_power(self.w_idx, self.w_pap_tier)
            new_p = self._w_power(sw, torch.zeros_like(sw))
            fill2 = new_g & (self.w2_idx < 0)
            upg = new_g & (new_p > self.best_weapon_power + 0.04)
            dwn = new_g & (~fill2) & (new_p < cur_p - 0.03)
            self.w2_idx = torch.where(fill2, self.w_idx, self.w2_idx)
            self.w2_pap_tier = torch.where(fill2, self.w_pap_tier, self.w2_pap_tier)
            self.w2_mag = torch.where(fill2, self.mag, self.w2_mag)
            self.w2_res = torch.where(fill2, self.reserve, self.w2_res)
            self.w_idx = torch.where(new_g, sw, self.w_idx)
            self.w_pap_tier = torch.where(new_g, 0, self.w_pap_tier)
            self.mag = torch.where(new_g, self.w_mag[sw], self.mag)
            self.reserve = torch.where(new_g, self.w_res[sw], self.reserve)
            self.best_weapon_power = torch.maximum(self.best_weapon_power, torch.where(new_g, new_p, 0.0))
            self.sq_weapons_cnt += new_g.float().sum(dim=1)
            self.sq_downgrades += dwn.float().sum(dim=1)
            ind_r += upg.float() * 14.0 - dwn.float() * 40.0

        # Armor Bench (kind 6) & Ammo Cache (kind 7)
        is_arm = act_sa & (kind == 6)
        if is_arm.any():
            b_arm = is_arm & (self.armor < MAX_PLAYER_ARMOR)
            b_mnk = is_arm & (~b_arm) & (self.monkey_bombs < MAX_MONKEY_BOMBS)
            low_a = self.armor < MAX_PLAYER_ARMOR * 0.60
            self.armor = torch.where(b_arm, MAX_PLAYER_ARMOR, self.armor)
            self.monkey_bombs = torch.where(b_mnk, MAX_MONKEY_BOMBS, self.monkey_bombs)
            ind_r += (b_arm & low_a).float() * 14.0 + b_mnk.float() * 10.0

        is_am = act_sa & (kind == 7)
        if is_am.any():
            max_r = self._w_res_max(self.w_idx, self.w_pap_tier)
            low_r = is_am & (self.reserve < max_r * 0.40)
            self.reserve = torch.where(is_am, max_r, self.reserve)
            ind_r += low_r.float() * 8.0

        return sq_r, ind_r, ev_pwr, ev_rel, ev_rev

    def _update_relays_and_traps(self, alive_sq: torch.Tensor, dt: float) -> tuple[torch.Tensor, torch.Tensor]:
        sq_r = torch.zeros(self.S, dtype=torch.float32, device=self.device)
        ev_done = torch.zeros(self.S, dtype=torch.bool, device=self.device)

        # Relay charging whenever >=1 standing operator defends within 10.5m
        for ri in range(self.num_relays):
            chg = alive_sq & (self.relay_state[:, ri] == 2)
            if chg.any():
                d_op = torch.sqrt(((self.px - self.relay_x[ri]) ** 2 + (self.pz - self.relay_z[ri]) ** 2).clamp(min=1e-8))
                defended = chg & ((~self.is_downed) & (d_op <= 10.5)).any(dim=1)
                self.relay_prog[:, ri] = torch.where(defended, (self.relay_prog[:, ri] + dt / self.relay_dur[ri]).clamp(max=1.0), self.relay_prog[:, ri])
                sq_r += defended.float() * 0.12
                done_r = defended & (self.relay_prog[:, ri] >= 1.0)
                if done_r.any():
                    self.relay_state[:, ri] = torch.where(done_r, 3, self.relay_state[:, ri])
                    self.sq_relays_cnt += done_r.float()
                    self.points += done_r[:, None].float() * 1000.0
                    self.field_charge = (self.field_charge + done_r[:, None].float() * 0.35).clamp(max=1.0)
                    sq_r += done_r.float() * 95.0
                    ev_done = ev_done | done_r

        # All 3 Relays done -> Spawn THE LAZARUS WARDEN in North Reactor Yard!
        all_done = alive_sq & (self.mission_stage == 1) & (self.relay_state == 3).all(dim=1)
        if all_done.any():
            self.mission_stage = torch.where(all_done, 2, self.mission_stage)
            self.warden_spawned = self.warden_spawned | all_done
            # Open Reactor Yard door (index 4) if still closed
            if self.num_doors >= 5:
                self.doors_open[:, 4] = self.doors_open[:, 4] | all_done
                self.zones_unlocked = self._compute_unlocked_zones(self.doors_open)
            self._spawn_warden(all_done)
            sq_r += all_done.float() * 60.0

        # Corridor Traps frying zombies inside doorway zap boxes
        for ti in range(self.num_traps):
            act_t = alive_sq & (self.ctrap_act_t[:, ti] > 0.0)
            if act_t.any():
                in_box = act_t[:, None] & self.z_alive & (self.z_x >= self.ctrap_minx[ti]) & (self.z_x <= self.ctrap_maxx[ti]) & (self.z_z >= self.ctrap_minz[ti]) & (self.z_z <= self.ctrap_maxz[ti])
                dmg = torch.where(self.z_is_boss > 0, 420.0 * dt, 1800.0 * dt)
                prev_al = self.z_alive.clone()
                self.z_hp = torch.where(in_box, self.z_hp - dmg, self.z_hp)
                tk = prev_al & in_box & (self.z_hp <= 0.0)
                self.z_alive = self.z_alive & (~tk)
                kcnt = tk.float().sum(dim=1)
                self.sq_kills += kcnt
                self._maybe_spawn_powerup(tk)
                sq_r += kcnt * 2.5
            was_a = self.ctrap_act_t[:, ti] > 0.0
            self.ctrap_act_t[:, ti] = (self.ctrap_act_t[:, ti] - dt).clamp(min=0.0)
            just_off = was_a & (self.ctrap_act_t[:, ti] <= 0.0)
            self.ctrap_cd_t[:, ti] = torch.where(just_off, self.ctrap_cd[ti], (self.ctrap_cd_t[:, ti] - dt).clamp(min=0.0))

        return sq_r, ev_done

    def _spawn_one_zombie(self, can_spawn: torch.Tensor, decrement_wave: bool = True) -> None:
        free_z = (~self.z_alive).float().argmax(dim=1)
        can = can_spawn & (~self.z_alive).any(dim=1)
        if not can.any():
            return
        rows = self.s_idx
        r_f = self.round_num.float()
        is_dog = (self.round_num >= 5) & ((self.round_num % 5) == 0)
        bar_ok = self.zones_unlocked[:, self.bar_zone].float()
        b_idx = (torch.rand((self.S, self.num_barriers), device=self.device) * bar_ok).argmax(dim=1)
        sx = self.bar_spawn_x[b_idx]
        sz = self.bar_spawn_z[b_idx]
        base_hp = (150.0 + (r_f - 1.0) * 95.0).clamp(max=4200.0) * 1.08  # fair calibrated 4-AI squad HP scaling
        z_hp = torch.where(is_dog, (base_hp * 0.42).clamp(min=120.0), base_hp)
        z_spd = torch.where(is_dog, (4.7 + r_f * 0.08).clamp(max=5.7), (2.2 + r_f * 0.12).clamp(max=4.5))

        self.z_alive[rows, free_z] = torch.where(can, True, self.z_alive[rows, free_z])
        self.z_x[rows, free_z] = torch.where(can, sx, self.z_x[rows, free_z])
        self.z_z[rows, free_z] = torch.where(can, sz, self.z_z[rows, free_z])
        self.z_hp[rows, free_z] = torch.where(can, z_hp, self.z_hp[rows, free_z])
        self.z_max_hp[rows, free_z] = torch.where(can, z_hp, self.z_max_hp[rows, free_z])
        self.z_speed[rows, free_z] = torch.where(can, z_spd, self.z_speed[rows, free_z])
        self.z_head_y[rows, free_z] = torch.where(can, torch.where(is_dog, 0.72, 1.64), self.z_head_y[rows, free_z])
        self.z_height[rows, free_z] = torch.where(can, torch.where(is_dog, 0.90, 1.78), self.z_height[rows, free_z])
        self.z_radius[rows, free_z] = torch.where(can, 0.36, self.z_radius[rows, free_z])
        self.z_atk_dmg[rows, free_z] = torch.where(can, torch.where(is_dog, 38.0, 45.0), self.z_atk_dmg[rows, free_z])
        self.z_atk_rng[rows, free_z] = torch.where(can, 1.55, self.z_atk_rng[rows, free_z])
        self.z_atk_cd[rows, free_z] = torch.where(can, 0.4, self.z_atk_cd[rows, free_z])
        self.z_is_boss[rows, free_z] = torch.where(can, 0, self.z_is_boss[rows, free_z])
        self.z_boss_phase[rows, free_z] = torch.where(can, 1, self.z_boss_phase[rows, free_z])
        self.z_is_hound[rows, free_z] = torch.where(can, is_dog, self.z_is_hound[rows, free_z])
        if decrement_wave:
            self.z_to_spawn = torch.where(can, (self.z_to_spawn - 1).clamp(min=0), self.z_to_spawn)

    def _spawn_mini_boss(self, mask: torch.Tensor, boss_code: int) -> None:
        free_z = (~self.z_alive).float().argmax(dim=1)
        can = mask & (~self.z_alive).any(dim=1)
        if not can.any():
            return
        rows = self.s_idx
        hp = (1600.0 + self.round_num.float() * 320.0) * 1.25
        self.z_alive[rows, free_z] = torch.where(can, True, self.z_alive[rows, free_z])
        self.z_x[rows, free_z] = torch.where(can, 0.0, self.z_x[rows, free_z])
        self.z_z[rows, free_z] = torch.where(can, -12.0, self.z_z[rows, free_z])
        self.z_hp[rows, free_z] = torch.where(can, hp, self.z_hp[rows, free_z])
        self.z_max_hp[rows, free_z] = torch.where(can, hp, self.z_max_hp[rows, free_z])
        self.z_speed[rows, free_z] = torch.where(can, 2.65, self.z_speed[rows, free_z])
        self.z_head_y[rows, free_z] = torch.where(can, 2.25, self.z_head_y[rows, free_z])
        self.z_height[rows, free_z] = torch.where(can, 2.55, self.z_height[rows, free_z])
        self.z_radius[rows, free_z] = torch.where(can, 0.72, self.z_radius[rows, free_z])
        self.z_atk_dmg[rows, free_z] = torch.where(can, 48.0, self.z_atk_dmg[rows, free_z])
        self.z_atk_rng[rows, free_z] = torch.where(can, 2.25, self.z_atk_rng[rows, free_z])
        self.z_atk_cd[rows, free_z] = torch.where(can, 0.5, self.z_atk_cd[rows, free_z])
        self.z_is_boss[rows, free_z] = torch.where(can, boss_code, self.z_is_boss[rows, free_z])
        self.z_boss_phase[rows, free_z] = torch.where(can, 1, self.z_boss_phase[rows, free_z])
        self.z_is_hound[rows, free_z] = torch.where(can, False, self.z_is_hound[rows, free_z])

    def _spawn_warden(self, mask: torch.Tensor) -> None:
        free_z = (~self.z_alive).float().argmax(dim=1)
        can = mask & (~self.z_alive).any(dim=1)
        if not can.any():
            return
        rows = self.s_idx
        hp = (6800.0 + self.round_num.float() * 480.0).clamp(max=24000.0) * 1.35
        self.z_alive[rows, free_z] = torch.where(can, True, self.z_alive[rows, free_z])
        self.z_x[rows, free_z] = torch.where(can, 0.0, self.z_x[rows, free_z])
        self.z_z[rows, free_z] = torch.where(can, -38.5, self.z_z[rows, free_z])
        self.z_hp[rows, free_z] = torch.where(can, hp, self.z_hp[rows, free_z])
        self.z_max_hp[rows, free_z] = torch.where(can, hp, self.z_max_hp[rows, free_z])
        self.z_speed[rows, free_z] = torch.where(can, 2.85, self.z_speed[rows, free_z])
        self.z_head_y[rows, free_z] = torch.where(can, 2.75, self.z_head_y[rows, free_z])
        self.z_height[rows, free_z] = torch.where(can, 3.15, self.z_height[rows, free_z])
        self.z_radius[rows, free_z] = torch.where(can, 0.88, self.z_radius[rows, free_z])
        self.z_atk_dmg[rows, free_z] = torch.where(can, 68.0, self.z_atk_dmg[rows, free_z])
        self.z_atk_rng[rows, free_z] = torch.where(can, 2.55, self.z_atk_rng[rows, free_z])
        self.z_atk_cd[rows, free_z] = torch.where(can, 0.5, self.z_atk_cd[rows, free_z])
        self.z_is_boss[rows, free_z] = torch.where(can, 3, self.z_is_boss[rows, free_z])
        self.z_boss_phase[rows, free_z] = torch.where(can, 1, self.z_boss_phase[rows, free_z])
        self.z_is_hound[rows, free_z] = torch.where(can, False, self.z_is_hound[rows, free_z])

    def _update_squad_zombies(self, alive_sq: torch.Tensor, is_cloaked: torch.Tensor, dt: float) -> tuple[torch.Tensor, torch.Tensor]:
        S, A, dev = self.S, self.A, self.device
        sq_r = torch.zeros(S, dtype=torch.float32, device=dev)
        ind_r = torch.zeros((S, A), dtype=torch.float32, device=dev)

        # Round transitions
        alive_cnt = self.z_alive.sum(dim=1)
        rc = alive_sq & (self.z_to_spawn <= 0) & (alive_cnt == 0)
        self.between_round_t = torch.where(rc & (self.between_round_t <= 0.0), 2.5, self.between_round_t)
        was_b = self.between_round_t > 0.0
        self.between_round_t = (self.between_round_t - dt).clamp(min=0.0)
        nxt = alive_sq & was_b & (self.between_round_t <= 0.0)
        if nxt.any():
            self.round_num = torch.where(nxt, self.round_num + 1, self.round_num)
            wcnt = (7 + self.round_num * 4).clamp(max=68)
            self.z_to_spawn = torch.where(nxt, wcnt, self.z_to_spawn)
            self.grenades = torch.where(nxt[:, None], (self.grenades + 2.0).clamp(max=4.0), self.grenades)
            # True CoD Zombies Co-Op Rule: any downed/bled-out teammates respawn cleanly on next round start!
            resp = nxt[:, None] & self.is_downed
            if resp.any():
                sp = self.map_data["playerSpawn"]
                self.is_downed = self.is_downed & (~resp)
                self.hp = torch.where(resp, self.max_hp, self.hp)
                self.bleedout_t = torch.where(resp, BLEEDOUT_DURATION, self.bleedout_t)
                self.revive_prog = torch.where(resp, 0.0, self.revive_prog)
                self.hit_grace_t = torch.where(resp, 1.5, self.hit_grace_t)
                self.px = torch.where(resp, float(sp["x"]) + self.spawn_off_x[None, :], self.px)
                self.pz = torch.where(resp, float(sp["z"]) + self.spawn_off_z[None, :], self.pz)
            sq_r += nxt.float() * (36.0 + self.round_num.float() * 11.0)

        self.spawn_cd = (self.spawn_cd - dt).clamp(min=0.0)
        can_sp = alive_sq & (self.z_to_spawn > 0) & (alive_cnt < MAX_ZOMBIES_SQ) & (self.spawn_cd <= 0.0)
        if can_sp.any():
            self._spawn_one_zombie(can_sp)
            self.spawn_cd = torch.where(can_sp, (1.1 - self.round_num.float() * 0.06).clamp(min=0.35), self.spawn_cd)

        # Multi-target Squad Aggro (closest non-downed, non-cloaked operator; Charlie Frenzied Guard 4x aggro!)
        valid_t = (~self.is_downed) & (~is_cloaked)  # [S, 4]
        prio = torch.ones((S, A), dtype=torch.float32, device=dev)
        prio[:, 2] = torch.where(self.field_active_t[:, 2] > 0.0, 4.0, 1.0)
        d_za = torch.sqrt(((self.px[:, :, None] - self.z_x[:, None, :]) ** 2 + (self.pz[:, :, None] - self.z_z[:, None, :]) ** 2).clamp(min=1e-8))
        score_za = torch.where(valid_t[:, :, None], d_za / prio[:, :, None], torch.full_like(d_za, 1e9))
        tgt_op = score_za.argmin(dim=1)  # [S, Z]
        tgt_px = torch.gather(self.px, 1, tgt_op)
        tgt_pz = torch.gather(self.pz, 1, tgt_op)

        lured = (self.monkey_timer > 0.0)[:, None]
        ch_x = torch.where(lured, self.monkey_x[:, None], tgt_px)
        ch_z = torch.where(lured, self.monkey_z[:, None], tgt_pz)

        # Nav-graph chase
        cz = self._get_zone_idx(ch_x, ch_z)
        zz = self._get_zone_idx(self.z_x, self.z_z)
        # Nearest nav node lookup
        c_d2 = (ch_x[:, :, None] - self.nav_x[None, None, :]) ** 2 + (ch_z[:, :, None] - self.nav_z[None, None, :]) ** 2
        c_node = torch.where(self.zone_node_mask[cz], c_d2, torch.full_like(c_d2, 1e9)).argmin(dim=2)
        z_d2 = (self.z_x[:, :, None] - self.nav_x[None, None, :]) ** 2 + (self.z_z[:, :, None] - self.nav_z[None, None, :]) ** 2
        z_node = torch.where(self.zone_node_mask[zz], z_d2, torch.full_like(z_d2, 1e9)).argmin(dim=2)
        hop = self.nav_next_hop[self._door_mask_int()[:, None].expand(S, MAX_ZOMBIES_SQ), z_node, c_node].clamp(min=0)

        dx_c, dz_c = ch_x - self.z_x, ch_z - self.z_z
        dist_c = torch.sqrt((dx_c * dx_c + dz_c * dz_c).clamp(min=1e-8))
        direct = (zz == cz) & ((dist_c <= 6.5) | (z_node == c_node))
        tx = torch.where(direct, ch_x, self.nav_x[hop])
        tz = torch.where(direct, ch_z, self.nav_z[hop])
        dxt, dzt = tx - self.z_x, tz - self.z_z
        dt_len = torch.sqrt((dxt * dxt + dzt * dzt).clamp(min=1e-8))

        # Frenzied Guard 8.5m slow field around Charlie (col 2)
        c_act = self.field_active_t[:, 2] > 0.0
        dc_z = torch.sqrt(((self.z_x - self.px[:, 2:3]) ** 2 + (self.z_z - self.pz[:, 2:3]) ** 2).clamp(min=1e-8))
        slow_m = torch.where(c_act[:, None] & (self.z_is_boss == 0) & (dc_z <= 8.5), 0.52, 1.0)

        mv = self.z_alive & alive_sq[:, None] & (dist_c > 1.0)
        sx = torch.where(mv, (dxt / dt_len) * self.z_speed * slow_m * dt, 0.0)
        sz = torch.where(mv, (dzt / dt_len) * self.z_speed * slow_m * dt, 0.0)
        ox, oz = self.z_x, self.z_z
        nx, nz = self._slide_resolve_zombies(ox, oz, sx, sz)
        self.z_vx = torch.where(self.z_alive, (nx - ox) / dt, 0.0)
        self.z_vz = torch.where(self.z_alive, (nz - oz) / dt, 0.0)
        self.z_x, self.z_z = torch.where(mv, nx, ox), torch.where(mv, nz, oz)

        # Warden Boss 3-Phase transitions + Telegraphed Plasma Pillar & Jumpable Shockwave Ring!
        is_warden = self.z_alive & (self.z_is_boss == 3)
        if is_warden.any():
            hp_f = self.z_hp / self.z_max_hp.clamp(min=1.0)
            self.z_boss_phase = torch.where(is_warden & (hp_f < 0.33), 3, torch.where(is_warden & (hp_f < 0.66), 2, self.z_boss_phase))
            has_w = is_warden.any(dim=1)
            w_col = is_warden.float().argmax(dim=1)
            w_phase = self.z_boss_phase[self.s_idx, w_col]
            wx = self.z_x[self.s_idx, w_col]
            wz = self.z_z[self.s_idx, w_col]
            self.boss_sp_cd = (self.boss_sp_cd - dt).clamp(min=0.0)

            trig_sp = alive_sq & has_w & (self.boss_sp_cd <= 0.0) & (self.pillar_t <= 0.0) & (self.shock_t <= 0.0)
            if trig_sp.any():
                use_shk = trig_sp & (w_phase >= 2) & (torch.rand(S, device=dev) < 0.45)
                use_pil = trig_sp & (~use_shk)
                # Random alive uncloaked operator (never permanently locked to Alpha!)
                pick_op = (valid_t.float() * (0.2 + torch.rand((S, A), device=dev))).argmax(dim=1)
                self.pillar_t = torch.where(use_pil, 1.15, self.pillar_t)
                self.pillar_x = torch.where(use_pil, self.px[self.s_idx, pick_op], self.pillar_x)
                self.pillar_z = torch.where(use_pil, self.pz[self.s_idx, pick_op], self.pillar_z)
                self.shock_t = torch.where(use_shk, 0.90, self.shock_t)
                self.shock_x = torch.where(use_shk, wx, self.shock_x)
                self.shock_z = torch.where(use_shk, wz, self.shock_z)
                self.boss_sp_cd = torch.where(trig_sp, 5.5, self.boss_sp_cd)

        # Resolve Plasma Pillar strike & Jumpable Shockwave Ring hits
        hit_dmg_op = torch.zeros((S, A), dtype=torch.float32, device=dev)
        was_pil = self.pillar_t > 0.0
        self.pillar_t = (self.pillar_t - dt).clamp(min=0.0)
        pil_hit = alive_sq & was_pil & (self.pillar_t <= 0.0)
        if pil_hit.any():
            pd = torch.sqrt(((self.px - self.pillar_x[:, None]) ** 2 + (self.pz - self.pillar_z[:, None]) ** 2).clamp(min=1e-8))
            in_p = pil_hit[:, None] & valid_t & (pd <= 3.4)
            hit_dmg_op = torch.maximum(hit_dmg_op, torch.where(in_p, 52.0, 0.0))

        was_shk = self.shock_t > 0.0
        self.shock_t = (self.shock_t - dt).clamp(min=0.0)
        if was_shk.any():
            ring_r = (1.0 - (self.shock_t / 0.90).clamp(0.0, 1.0)) * 15.0
            sd = torch.sqrt(((self.px - self.shock_x[:, None]) ** 2 + (self.pz - self.shock_z[:, None]) ** 2).clamp(min=1e-8))
            # JUMPING (py >= 0.45m) clears the shockwave cleanly!
            in_shk = was_shk[:, None] & valid_t & ((sd - ring_r[:, None]).abs() <= 1.1) & (self.py < 0.45)
            hit_dmg_op = torch.maximum(hit_dmg_op, torch.where(in_shk, 44.0, 0.0))

        # Standard zombie melee hits per operator
        self.z_atk_cd = (self.z_atk_cd - dt).clamp(min=0.0)
        d_melee = torch.sqrt(((self.px[:, :, None] - self.z_x[:, None, :]) ** 2 + (self.pz[:, :, None] - self.z_z[:, None, :]) ** 2).clamp(min=1e-8))
        can_hit = (
            self.z_alive[:, None, :]
            & valid_t[:, :, None]
            & (~lured[:, :, None])
            & (self.hit_grace_t[:, :, None] <= 0.0)
            & (d_melee <= self.z_atk_rng[:, None, :])
            & (self.z_atk_cd[:, None, :] <= 0.0)
            & (self.py[:, :, None] < 2.2)
        )
        if can_hit.any():
            any_z_hit = can_hit.any(dim=1)
            self.z_atk_cd = torch.where(any_z_hit, 1.10, self.z_atk_cd)
            m_dmg = torch.where(can_hit, self.z_atk_dmg[:, None, :], 0.0).max(dim=2).values
            hit_dmg_op = torch.maximum(hit_dmg_op, m_dmg)

        got_hit = (hit_dmg_op > 0.0) & (self.hit_grace_t <= 0.0) & (~self.is_downed)
        if got_hit.any():
            self.hit_grace_t = torch.where(got_hit, HIT_GRACE_DURATION, self.hit_grace_t)
            absorb = torch.minimum(self.armor, hit_dmg_op * 0.60)
            self.armor = torch.where(got_hit, (self.armor - absorb).clamp(min=0.0), self.armor)
            self.hp = torch.where(got_hit, (self.hp - (hit_dmg_op - absorb)).clamp(min=0.0), self.hp)
            self.dmg_cd = torch.where(got_hit, 0.0, self.dmg_cd)

            # ZERO per-hit fear penalty! Only going DOWNED or full SQUAD WIPE penalized!
            went_dn = got_hit & (self.hp <= 0.0)
            if went_dn.any():
                self.is_downed = self.is_downed | went_dn
                self.bleedout_t = torch.where(went_dn, BLEEDOUT_DURATION, self.bleedout_t)
                self.revive_prog = torch.where(went_dn, 0.0, self.revive_prog)
                ind_r -= went_dn.float() * 32.0

        # True CoD Zombies Co-Op Rule: Squad Wipe ONLY when ALL 4 operators are down/dead simultaneously!
        # (If 1 teammate bleeds out to 0s, they lose perks & spectate until next round while the other 3 keep fighting!)
        just_bled = alive_sq[:, None] & self.is_downed & (self.bleedout_t <= 0.0) & (self.perks_mask != 0)
        if just_bled.any():
            self.perks_mask = torch.where(just_bled, torch.zeros_like(self.perks_mask), self.perks_mask)
            self.max_hp = torch.where(just_bled, 100.0, self.max_hp)
            self.max_stamina = torch.where(just_bled, 100.0, self.max_stamina)
            ind_r -= just_bled.float() * 18.0
        wiped = alive_sq & self.is_downed.all(dim=1)
        if wiped.any():
            self.done = self.done | wiped
            sq_r -= wiped.float() * 135.0

        return sq_r, ind_r

    def _maybe_spawn_powerup(self, killed_z: torch.Tensor) -> None:
        any_k = killed_z.any(dim=1)
        if not any_k.any():
            return
        free_slot = (~self.pu_active).float().argmax(dim=1)
        has_free = (~self.pu_active).any(dim=1)
        roll = any_k & has_free & (torch.rand(self.S, device=self.device) < 0.14)
        if not roll.any():
            return
        k_col = killed_z.float().argmax(dim=1)
        kx = self.z_x[self.s_idx, k_col]
        kz = self.z_z[self.s_idx, k_col]
        # 0=Max Ammo, 1=Insta-Kill, 2=Double Points, 3=Nuke
        ptype = torch.randint(0, 4, (self.S,), device=self.device)
        rows = self.s_idx
        self.pu_active[rows, free_slot] = torch.where(roll, True, self.pu_active[rows, free_slot])
        self.pu_x[rows, free_slot] = torch.where(roll, kx, self.pu_x[rows, free_slot])
        self.pu_z[rows, free_slot] = torch.where(roll, kz, self.pu_z[rows, free_slot])
        self.pu_type[rows, free_slot] = torch.where(roll, ptype, self.pu_type[rows, free_slot])
        self.pu_timer[rows, free_slot] = torch.where(roll, 24.0, self.pu_timer[rows, free_slot])

    def _update_powerups(self, alive_sq: torch.Tensor, alive_ag: torch.Tensor, dt: float) -> torch.Tensor:
        sq_r = torch.zeros(self.S, dtype=torch.float32, device=self.device)
        if not self.pu_active.any():
            return sq_r
        self.pu_timer = torch.where(self.pu_active, (self.pu_timer - dt).clamp(min=0.0), self.pu_timer)
        self.pu_active = self.pu_active & (self.pu_timer > 0.0)

        # Pairwise distance [S, 4_agents, MAX_POWERUPS]
        d2 = (self.px[:, :, None] - self.pu_x[:, None, :]) ** 2 + (self.pz[:, :, None] - self.pu_z[:, None, :]) ** 2
        touch = alive_sq[:, None, None] & alive_ag[:, :, None] & self.pu_active[:, None, :] & (d2 <= 1.85 * 1.85)
        picked = touch.any(dim=1)  # [S, MAX_POWERUPS]
        if not picked.any():
            return sq_r
        self.pu_active = self.pu_active & (~picked)
        p_cnt = picked.float().sum(dim=1)
        self.sq_pu_cnt += p_cnt

        # Apply global squad effects
        got_ammo = (picked & (self.pu_type == 0)).any(dim=1)
        if got_ammo.any():
            self.mag = torch.where(got_ammo[:, None], self._w_mag_max(self.w_idx, self.w_pap_tier), self.mag)
            self.reserve = torch.where(got_ammo[:, None], self._w_res_max(self.w_idx, self.w_pap_tier), self.reserve)
            has_w2 = self.w2_idx >= 0
            self.w2_mag = torch.where(got_ammo[:, None] & has_w2, self._w_mag_max(self.w2_idx.clamp(min=0), self.w2_pap_tier), self.w2_mag)
            self.w2_res = torch.where(got_ammo[:, None] & has_w2, self._w_res_max(self.w2_idx.clamp(min=0), self.w2_pap_tier), self.w2_res)
            self.grenades = torch.where(got_ammo[:, None], torch.full_like(self.grenades, 4.0), self.grenades)
            sq_r += got_ammo.float() * 16.0

        got_insta = (picked & (self.pu_type == 1)).any(dim=1)
        if got_insta.any():
            self.insta_kill_t = torch.where(got_insta, 25.0, self.insta_kill_t)
            sq_r += got_insta.float() * 12.0

        got_dbl = (picked & (self.pu_type == 2)).any(dim=1)
        if got_dbl.any():
            self.double_pts_t = torch.where(got_dbl, 25.0, self.double_pts_t)
            sq_r += got_dbl.float() * 12.0

        got_nuke = (picked & (self.pu_type == 3)).any(dim=1)
        if got_nuke.any():
            nuked = got_nuke[:, None] & self.z_alive & (self.z_is_boss == 0)
            self.z_alive = self.z_alive & (~nuked)
            self.sq_kills += nuked.float().sum(dim=1)
            self.points += got_nuke[:, None].float() * 400.0
            self.total_points += got_nuke[:, None].float() * 400.0
            sq_r += got_nuke.float() * 16.0

        return sq_r

    # ========================================================================
    # 3D Collision Helpers (N=S*4 agents & S*Z zombies)
    # ========================================================================

    def _has_headroom_n(self) -> torch.Tensor:
        N = self.N
        px, py, pz = self.px.reshape(N), self.py.reshape(N), self.pz.reshape(N)
        r = PLAYER_RADIUS - 0.02
        active = self._active_walk_mask_n()
        hit = (
            active
            & ((px[:, None] + r) > self.wcol_min_x[None, :])
            & ((px[:, None] - r) < self.wcol_max_x[None, :])
            & ((pz[:, None] + r) > self.wcol_min_z[None, :])
            & ((pz[:, None] - r) < self.wcol_max_z[None, :])
            & ((py + STANDING_HEIGHT)[:, None] > self.wcol_min_y[None, :])
            & ((py + SLIDE_HEIGHT * 0.9)[:, None] < self.wcol_max_y[None, :])
        )
        return (~hit.any(dim=1)) & ((py + STANDING_HEIGHT) <= CEILING_Y)

    def _move_collide_3d_n(self, dx: torch.Tensor, dy: torch.Tensor, dz: torch.Tensor, height: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        N = self.N
        px, py, pz = self.px.reshape(N), self.py.reshape(N), self.pz.reshape(N)
        active = self._active_walk_mask_n()
        r = PLAYER_RADIUS
        col_xz = active & (((py + height - 0.04)[:, None] > self.wcol_min_y[None, :]) & ((py + 0.08)[:, None] < self.wcol_max_y[None, :]))

        cx = px + dx
        hx = col_xz & ((cx[:, None] + r) > self.wcol_min_x[None, :]) & ((cx[:, None] - r) < self.wcol_max_x[None, :]) & ((pz[:, None] + r) > self.wcol_min_z[None, :]) & ((pz[:, None] - r) < self.wcol_max_z[None, :])
        nx = torch.where(hx.any(dim=1), px, cx).clamp(-39.4, 25.4)

        cz = pz + dz
        hz = col_xz & ((nx[:, None] + r) > self.wcol_min_x[None, :]) & ((nx[:, None] - r) < self.wcol_max_x[None, :]) & ((cz[:, None] + r) > self.wcol_min_z[None, :]) & ((cz[:, None] - r) < self.wcol_max_z[None, :])
        nz = torch.where(hz.any(dim=1), pz, cz).clamp(-45.4, 21.4)

        ny = (py + dy).clamp(min=0.0)
        grounded = (py + dy) <= 0.0
        ny = torch.where((ny + height) > CEILING_Y, CEILING_Y - height, ny)
        return nx, ny, nz, grounded

    def _slide_resolve_zombies(self, zx: torch.Tensor, zz: torch.Tensor, dx: torch.Tensor, dz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.num_vents > 0:
            active_col = torch.cat([self._ones_walk_m, ~self.doors_open, ~self.doors_open[:, self.vent_door_idx]], dim=1)[:, None, :]
        else:
            active_col = torch.cat([self._ones_walk_m, ~self.doors_open], dim=1)[:, None, :]
        r = self.z_radius[:, :, None]
        z_y_ok = (self.wcol_max_y[None, None, :] > 0.12) & (self.wcol_min_y[None, None, :] < self.z_height[:, :, None])
        col = active_col & z_y_ok

        cx = zx + dx
        hx = col & ((cx[:, :, None] + r) > self.wcol_min_x[None, None, :]) & ((cx[:, :, None] - r) < self.wcol_max_x[None, None, :]) & ((zz[:, :, None] + r) > self.wcol_min_z[None, None, :]) & ((zz[:, :, None] - r) < self.wcol_max_z[None, None, :])
        nx = torch.where(hx.any(dim=2), zx, cx).clamp(-39.4, 25.4)

        cz = zz + dz
        hz = col & ((nx[:, :, None] + r) > self.wcol_min_x[None, None, :]) & ((nx[:, :, None] - r) < self.wcol_max_x[None, None, :]) & ((cz[:, :, None] + r) > self.wcol_min_z[None, None, :]) & ((cz[:, :, None] - r) < self.wcol_max_z[None, None, :])
        nz = torch.where(hz.any(dim=2), zz, cz).clamp(-45.4, 21.4)
        return nx, nz

    # ========================================================================
    # Squad Evaluation Summary
    # ========================================================================

    def summarize_squads(self) -> dict[str, Any]:
        kills = self.sq_kills.mean().item()
        hs = self.sq_headshots.mean().item()
        shots = self.sq_shots.mean().item()
        hits = self.sq_hits.mean().item()
        wall_s = self.sq_wall_shots.mean().item()
        rnd = self.round_num.float().mean().item()
        win_rate = self.mission_completed.float().mean().item()
        pwr_rate = self.power_on.float().mean().item()
        relays = self.sq_relays_cnt.mean().item()
        revives = self.sq_revives.mean().item()
        boss_k = self.sq_boss_kills.mean().item()
        pap = self.sq_pap_cnt.mean().item()
        doors = self.sq_doors_cnt.mean().item()
        perks = self.sq_perks_cnt.mean().item()
        surv = self.survival_t.mean().item()
        fields = self.sq_field_uses.mean().item()
        traps = self.sq_traps_used.mean().item()
        dwn = self.sq_downgrades.mean().item()
        fit = (
            (rnd ** 1.6) * 380.0
            + kills * 45.0
            + hs * 30.0
            + doors * 320.0
            + pwr_rate * 1800.0
            + relays * 2200.0
            + revives * 900.0
            + pap * 750.0
            + boss_k * 2400.0
            + win_rate * 12000.0
            + surv * 2.0
            - dwn * 250.0
        )
        return {
            "roundReached": round(rnd, 1),
            "maxRound": int(self.round_num.max().item()),
            "kills": int(round(kills)),
            "headshots": int(round(hs)),
            "headshotRate": round(hs / max(1.0, kills), 3),
            "meleeKills": int(round(self.sq_melee_kills.mean().item())),
            "shotsFired": int(round(shots)),
            "shotsHit": int(round(hits)),
            "accuracy": round(hits / max(1.0, shots), 3),
            "wallShotRate": round(wall_s / max(1.0, shots), 3),
            "totalPoints": int(round(self.total_points.sum(dim=1).mean().item())),
            "doorsOpened": round(doors, 1),
            "powerActivated": bool(pwr_rate >= 0.5),
            "powerRate": round(pwr_rate, 3),
            "relaysAvg": round(relays, 2),
            "revivesAvg": round(revives, 2),
            "fieldUses": round(fields, 1),
            "trapsUsed": round(traps, 2),
            "bossKills": round(boss_k, 2),
            "missionWinRate": round(win_rate, 3),
            "perksBought": round(perks, 1),
            "weaponsBought": round(self.sq_weapons_cnt.mean().item(), 1),
            "packAPunches": round(pap, 1),
            "downgrades": round(dwn, 2),
            "slides": round(self.sq_slides.mean().item(), 1),
            "monkeys": round(self.sq_monkeys.mean().item(), 2),
            "barriersRepaired": 0,
            "grenadeKills": int(round(self.sq_grenade_kills.mean().item())),
            "powerUpsCollected": int(round(self.sq_pu_cnt.mean().item())),
            "survivalSeconds": round(surv, 1),
            "kitingScore": round(min(1.0, (surv / 240.0) * 0.6 + (self.sq_slides.mean().item() / 20.0) * 0.4), 2),
            "navigationScore": round(min(1.0, doors / 5.0 * 0.6 + pwr_rate * 0.4), 2),
            "safeReloadScore": round(min(1.0, hits / max(1.0, shots) * 0.6 + (1.0 - wall_s / max(1.0, shots)) * 0.4), 2),
            "fitness": int(round(max(0.0, fit))),
        }
