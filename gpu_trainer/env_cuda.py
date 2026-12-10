"""
Project Lazarus v2 — High-Fidelity Pure-CUDA Vectorized DEAD SECTOR Zombies Simulator.

Runs B = 1,024 .. 4,096 simultaneous Call of Duty Zombies matches in parallel on an NVIDIA GPU
(RTX 5060 Ti Blackwell / CUDA 12.8) with ZERO Python loops over the batch dimension!

Exact 1:1 parity with the browser 3D game (`GameEngine.ts`, `Sensors.ts`, `bunkerNavGraph.ts`):
  - Locked 20 Hz tick cadence (`dt = 0.05s`)
  - Exact 64-dim egocentric sensor vector (vitals, kinesthetics, stuck detector, Top-3 nearest
    zombies x 8 features, 3D wall-occluded LOS, 12-ray egocentric Lidar, 38-node nav-graph
    path-routed objective bearing, nearest power-up drop)
  - Full 3D ray-AABB wall occlusion for BOTH aiming (`hasLOS`, `bestHeadAlign`) and shooting
    (bullets stop at walls/pillars/closed doors; explicit wall-shooting penalties & metrics)
  - Real 38-node Bunker Nav Graph zombie pathfinding + AABB wall-sliding collision (zombies
    never clip through walls or closed doors!)
  - Realistic weapon ballistics (recoil, hip/ADS spread, penetration, shotguns, splash,
    Thundergun), 3.2s Mystery Box & Pack-a-Punch state machines, exact Interactables.ts facing
    & zone rules, Quick Revive self-revive, Hellhounds (R5/10/15), Armored Brutes (R8/12+)
  - 3-stage curriculum + domain randomization + per-env partial auto-reset (`reset_mask`)
  - 16-dim privileged critic state for Asymmetric Recurrent PPO (stripped on browser export)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch

from model import CRITIC_PRIVILEGED_SIZE, NN_INPUT_SIZE

# Exact constants synced 1:1 with src/ai/Sensors.ts & src/engine/PlayerController.ts (v2.0 Operation Overdrive)
AI_DECISION_DT = 0.05
PLAYER_EYE_OFFSET = 1.65
PLAYER_RADIUS = 0.38
BASE_WALK_SPEED = 5.15
SPRINT_MULT = 1.52
ADS_MULT = 0.62
MAX_TURN_YAW_RATE = 4.6
MAX_AIM_PITCH_RATE = 2.6
AI_PITCH_DAMPING = 2.8
HEALTH_REGEN_DELAY = 3.0
MAX_PLAYER_ARMOR = 150.0
ARMOR_REFILL_COST = 1000.0
MAX_ACTIVE_HELLHOUNDS = 6

LIDAR_MAX_RANGE = 14.0
NEAR_ZOMBIE_MAX_RANGE = 24.0
HEAD_ALIGN_MAX_RANGE = 22.0
THREAT_REPULSION_MAX_RANGE = 14.0
OBJ_MAX_RANGE = 32.0
DROP_MAX_RANGE = 24.0
POINTS_LOG_DENOM = math.log1p(10000.0 / 250.0)
MAX_PLAYER_VEL_NORM = 8.0
MAX_PITCH_NORM = 0.85
MAX_ZOMBIE_SPEED_NORM = 6.0
MAX_CLOSING_VEL_NORM = 8.0

MAX_ZOMBIES = 24
MAX_POWERUPS = 4

ZONE_TO_IDX = {
    "courtyard": 0,
    "armory": 1,
    "corridor": 2,
    "generator": 3,
    "reactor_yard": 4,
    "containment_lab": 5,
}
NUM_ZONES = len(ZONE_TO_IDX)
PERK_BIT = {
    "quick_revive": 1 << 0,
    "juggernog": 1 << 1,
    "speed_cola": 1 << 2,
    "double_tap": 1 << 3,
    "stamin_up": 1 << 4,
    "phd_slider": 1 << 5,
    "deadshot": 1 << 6,
    "mule_kick": 1 << 7,
}

WEAPON_QUALITY_BASE = {
    "m1911": 0.05,
    "olympia": 0.25,
    "m14": 0.32,
    "stakeout": 0.48,
    "mp40": 0.56,
    "ak74u": 0.60,
    "stg44": 0.64,
    "l96a1": 0.68,
    "ppsh41": 0.73,
    "galil": 0.76,
    "rpk": 0.78,
    "mg42": 0.81,
    "raygun": 0.90,
    "raygun_mk2": 0.93,
    "thundergun": 0.94,
    "wunderwaffe": 0.96,
}


class VectorizedZombiesEnv:
    """
    Fully GPU-resident batched DEAD SECTOR Zombies simulator (20 Hz, 64-dim sensors).
    """

    def __init__(
        self,
        batch_size: int,
        device: torch.device | str = "cuda",
        dt: float = AI_DECISION_DT,
        map_json_path: str | Path | None = None,
        stage: int = 0,
        max_episode_steps: int = 3600,
    ) -> None:
        self.B = int(batch_size)
        self.device = torch.device(device)
        self.dt = float(dt)
        self.stage = int(stage)  # 0=pure eval, 1=marksmanship, 2=kiting, 3=macro progression
        self.max_episode_steps = int(max_episode_steps)

        if map_json_path is None:
            map_json_path = Path(__file__).parent / "map_export.json"
        self.map_data = json.loads(Path(map_json_path).read_text(encoding="utf-8"))

        self._build_static_tensors()
        self.reset()

    def set_stage(self, stage: int, max_episode_steps: int | None = None) -> None:
        self.stage = int(stage)
        if max_episode_steps is not None:
            self.max_episode_steps = int(max_episode_steps)

    def _build_static_tensors(self) -> None:
        dev = self.device
        md = self.map_data

        # 1. Walking/Lidar colliders (maxY >= 0.4 and minY <= 2.0) + 4 doors
        walk_walls = [w for w in md["walls"] if w["maxY"] >= 0.4 and w["minY"] <= 2.0]
        doors = md["doors"]
        self.num_walk_walls = len(walk_walls)
        self.num_doors = len(doors)
        self.num_walk_cols = self.num_walk_walls + self.num_doors

        self.wcol_min_x = torch.tensor([w["minX"] for w in walk_walls] + [d["minX"] for d in doors], dtype=torch.float32, device=dev)
        self.wcol_max_x = torch.tensor([w["maxX"] for w in walk_walls] + [d["maxX"] for d in doors], dtype=torch.float32, device=dev)
        self.wcol_min_z = torch.tensor([w["minZ"] for w in walk_walls] + [d["minZ"] for d in doors], dtype=torch.float32, device=dev)
        self.wcol_max_z = torch.tensor([w["maxZ"] for w in walk_walls] + [d["maxZ"] for d in doors], dtype=torch.float32, device=dev)

        # 2. Bullet-blocking 3D colliders (blocksBullets and maxY >= 0.4) + 4 doors
        bul_walls = [w for w in md["walls"] if w.get("blocksBullets", True) and w["maxY"] >= 0.4]
        self.num_bul_walls = len(bul_walls)
        self.num_bul_cols = self.num_bul_walls + self.num_doors

        self.bcol_min_x = torch.tensor([w["minX"] for w in bul_walls] + [d["minX"] for d in doors], dtype=torch.float32, device=dev)
        self.bcol_max_x = torch.tensor([w["maxX"] for w in bul_walls] + [d["maxX"] for d in doors], dtype=torch.float32, device=dev)
        self.bcol_min_y = torch.tensor([w["minY"] for w in bul_walls] + [d["minY"] for d in doors], dtype=torch.float32, device=dev)
        self.bcol_max_y = torch.tensor([w["maxY"] for w in bul_walls] + [d["maxY"] for d in doors], dtype=torch.float32, device=dev)
        self.bcol_min_z = torch.tensor([w["minZ"] for w in bul_walls] + [d["minZ"] for d in doors], dtype=torch.float32, device=dev)
        self.bcol_max_z = torch.tensor([w["maxZ"] for w in bul_walls] + [d["maxZ"] for d in doors], dtype=torch.float32, device=dev)

        # 3. 12-Ray Lidar local direction cosines/sines (0°, 30°, ..., 330°)
        angles = torch.arange(12, dtype=torch.float32, device=dev) * (math.pi / 6.0)
        self.lidar_cos = torch.cos(angles)  # [12]
        self.lidar_sin = torch.sin(angles)  # [12]

        # 4. 38-Node Bunker Nav Graph tables (1:1 from bunkerNavGraph.ts!)
        ng = md["navGraph"]
        self.num_nav_nodes = len(ng["nodes"])
        self.nav_x = torch.tensor([n["x"] for n in ng["nodes"]], dtype=torch.float32, device=dev)
        self.nav_z = torch.tensor([n["z"] for n in ng["nodes"]], dtype=torch.float32, device=dev)
        self.nav_zone = torch.tensor([n["zoneIdx"] for n in ng["nodes"]], dtype=torch.long, device=dev)  # -1 for door nodes
        self.nav_next_hop = torch.tensor(ng["nextHop"], dtype=torch.long, device=dev)  # [16, 38, 38]
        self.nav_dist = torch.tensor(ng["dist"], dtype=torch.float32, device=dev)  # [16, 38, 38]
        self.door_approach_a = torch.tensor([p[0] for p in ng["doorApproachNodes"]], dtype=torch.long, device=dev)
        self.door_approach_b = torch.tensor([p[1] for p in ng["doorApproachNodes"]], dtype=torch.long, device=dev)

        # Zone-to-nav-node mask [NUM_ZONES, N] for nearest-node-in-zone lookup
        self.zone_node_mask = torch.zeros((NUM_ZONES, self.num_nav_nodes), dtype=torch.bool, device=dev)
        for z_idx in range(NUM_ZONES):
            for n_id in ng["zoneNodeIndices"][z_idx]:
                self.zone_node_mask[z_idx, n_id] = True

        # Safe random spawn points per zone (all non-door nav nodes!)
        non_door_mask = self.nav_zone >= 0
        self.spawn_pts_x = self.nav_x[non_door_mask].clone()
        self.spawn_pts_z = self.nav_z[non_door_mask].clone()
        self.spawn_pts_zone = self.nav_zone[non_door_mask].clone()
        self.num_spawn_pts = int(self.spawn_pts_x.numel())

        # Door metadata
        self.door_x = torch.tensor([d["x"] for d in doors], dtype=torch.float32, device=dev)
        self.door_z = torch.tensor([d["z"] for d in doors], dtype=torch.float32, device=dev)
        self.door_cost = torch.tensor([d["cost"] for d in doors], dtype=torch.float32, device=dev)
        self.door_zA = torch.tensor([ZONE_TO_IDX[d["connects"][0]] for d in doors], dtype=torch.long, device=dev)
        self.door_zB = torch.tensor([ZONE_TO_IDX[d["connects"][1]] for d in doors], dtype=torch.long, device=dev)

        # Barrier inside spawn points (10 barriers) & Hellhound spawns (18 points)
        barriers = md["barriers"]
        self.num_barriers = len(barriers)
        self.bar_spawn_x = torch.tensor([b["insidePos"]["x"] for b in barriers], dtype=torch.float32, device=dev)
        self.bar_spawn_z = torch.tensor([b["insidePos"]["z"] for b in barriers], dtype=torch.float32, device=dev)
        self.bar_zone = torch.tensor([ZONE_TO_IDX[b["zone"]] for b in barriers], dtype=torch.long, device=dev)

        hh_spawns = md["hellhoundSpawns"]
        self.num_hh_spawns = len(hh_spawns)
        self.hh_spawn_x = torch.tensor([h["x"] for h in hh_spawns], dtype=torch.float32, device=dev)
        self.hh_spawn_z = torch.tensor([h["z"] for h in hh_spawns], dtype=torch.float32, device=dev)
        self.hh_spawn_zone = torch.tensor([ZONE_TO_IDX[h["zone"]] for h in hh_spawns], dtype=torch.long, device=dev)

        # Weapon catalog indexed 0..11
        self.weapon_ids = list(md["weapons"].keys())
        self.weapon_id_to_idx = {wid: i for i, wid in enumerate(self.weapon_ids)}
        ws = [md["weapons"][wid] for wid in self.weapon_ids]
        self.w_dmg = torch.tensor([w["damage"] for w in ws], dtype=torch.float32, device=dev)
        self.w_pap_dmg = torch.tensor([w["papDamage"] for w in ws], dtype=torch.float32, device=dev)
        self.w_hs_mult = torch.tensor([w["headshotMultiplier"] for w in ws], dtype=torch.float32, device=dev)
        self.w_rpm = torch.tensor([w["rpm"] for w in ws], dtype=torch.float32, device=dev)
        self.w_pap_rpm = torch.tensor([w["papRpm"] for w in ws], dtype=torch.float32, device=dev)
        self.w_mag = torch.tensor([w["magSize"] for w in ws], dtype=torch.float32, device=dev)
        self.w_pap_mag = torch.tensor([w["papMagSize"] for w in ws], dtype=torch.float32, device=dev)
        self.w_res = torch.tensor([w["maxReserve"] for w in ws], dtype=torch.float32, device=dev)
        self.w_pap_res = torch.tensor([w["papMaxReserve"] for w in ws], dtype=torch.float32, device=dev)
        self.w_reload = torch.tensor([w["reloadTime"] for w in ws], dtype=torch.float32, device=dev)
        self.w_pellets = torch.tensor([w["pellets"] for w in ws], dtype=torch.float32, device=dev)
        self.w_pen = torch.tensor([w.get("penetration", 1) for w in ws], dtype=torch.float32, device=dev)
        self.w_pap_pen = torch.tensor([w.get("papPenetration", 2) for w in ws], dtype=torch.float32, device=dev)
        self.w_range = torch.tensor([w["range"] for w in ws], dtype=torch.float32, device=dev)
        self.w_move = torch.tensor([w["moveSpeedMult"] for w in ws], dtype=torch.float32, device=dev)
        self.w_recoil_p = torch.tensor([w.get("recoilPitch", 0.02) for w in ws], dtype=torch.float32, device=dev)
        self.w_hip_spread = torch.tensor([w.get("hipSpread", 0.03) for w in ws], dtype=torch.float32, device=dev)
        self.w_ads_spread = torch.tensor([w.get("adsSpread", 0.008) for w in ws], dtype=torch.float32, device=dev)
        self.w_splash_r = torch.tensor([w.get("splashRadius", 0.0) for w in ws], dtype=torch.float32, device=dev)
        self.w_pap_splash_r = torch.tensor([w.get("papSplashRadius", w.get("splashRadius", 0.0)) for w in ws], dtype=torch.float32, device=dev)
        self.w_splash_d = torch.tensor([w.get("splashDamage", 0.0) for w in ws], dtype=torch.float32, device=dev)
        self.w_pap_splash_d = torch.tensor([w.get("papSplashDamage", w.get("splashDamage", 0.0)) for w in ws], dtype=torch.float32, device=dev)
        self.w_is_thunder = torch.tensor([w.get("weaponClass") == "wonder_thunder" for w in ws], dtype=torch.bool, device=dev)
        self.w_is_wonder = torch.tensor(
            [w.get("weaponClass") in ("wonder_ray", "wonder_ray_burst", "wonder_thunder", "wonder_waffle") for w in ws],
            dtype=torch.bool,
            device=dev,
        )
        self.w_chain = torch.tensor([w.get("chainTargets", 0) for w in ws], dtype=torch.long, device=dev)
        self.w_pap_chain = torch.tensor([w.get("papChainTargets", w.get("chainTargets", 0)) for w in ws], dtype=torch.long, device=dev)
        self.w_quality = torch.tensor([WEAPON_QUALITY_BASE.get(wid, 0.3) for wid in self.weapon_ids], dtype=torch.float32, device=dev)
        self.box_pool_idx = torch.tensor([self.weapon_id_to_idx[wid] for wid in md["mysteryBoxPool"]], dtype=torch.long, device=dev)

        # Stage 1 & 2 randomized weapon pools (including v2.0 weapons!)
        self.s1_weapons = torch.tensor(
            [self.weapon_id_to_idx[w] for w in ["m1911", "m14", "mp40", "ak74u", "stg44", "stakeout", "ppsh41"]],
            dtype=torch.long,
            device=dev,
        )
        self.s2_weapons = torch.tensor(
            [self.weapon_id_to_idx[w] for w in ["mp40", "ak74u", "stg44", "ppsh41", "galil", "rpk", "mg42", "raygun", "raygun_mk2", "wunderwaffe"]],
            dtype=torch.long,
            device=dev,
        )

        # Unified tactical interactables table (6-sector v2.0 Operation Overdrive):
        #   kind codes: 0=door, 1=power, 2=perk, 3=pap, 4=wallbuy, 5=box, 6=armor_bench, 7=ammo_cache
        obj_x, obj_z, obj_cost, obj_prio, obj_zone, obj_kind, obj_sub, obj_goal_node = [], [], [], [], [], [], [], []

        def nearest_node_cpu(x: float, z: float, zone_idx: int) -> int:
            best_i = 0
            best_d2 = 1e18
            for n in ng["nodes"]:
                if n["zoneIdx"] != zone_idx:
                    continue
                d2 = (n["x"] - x) ** 2 + (n["z"] - z) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    best_i = n["id"]
            return best_i

        for i, d in enumerate(doors):
            obj_x.append(d["x"])
            obj_z.append(d["z"])
            obj_cost.append(float(d["cost"]))
            obj_prio.append(0.85)
            obj_zone.append(ZONE_TO_IDX[d["connects"][0]])
            obj_kind.append(0)
            obj_sub.append(i)
            obj_goal_node.append(ng["doorApproachNodes"][i][0])

        ps = md["powerSwitch"]
        ps_z = ZONE_TO_IDX[ps["zone"]]
        obj_x.append(ps["x"])
        obj_z.append(ps["z"])
        obj_cost.append(0.0)
        obj_prio.append(1.0)
        obj_zone.append(ps_z)
        obj_kind.append(1)
        obj_sub.append(0)
        obj_goal_node.append(nearest_node_cpu(ps["x"], ps["z"], ps_z))

        perk_prios = {"juggernog": 0.96, "speed_cola": 0.82, "double_tap": 0.80, "quick_revive": 0.68, "stamin_up": 0.68}
        self.perk_req_power: list[bool] = []
        self.perk_bits: list[int] = []
        for pm in md["perkMachines"]:
            spec = md["perks"][pm["id"]]
            z_idx = ZONE_TO_IDX[pm["zone"]]
            obj_x.append(pm["x"])
            obj_z.append(pm["z"])
            obj_cost.append(float(spec["cost"]))
            obj_prio.append(perk_prios.get(pm["id"], 0.68))
            obj_zone.append(z_idx)
            obj_kind.append(2)
            obj_sub.append(PERK_BIT[pm["id"]])
            obj_goal_node.append(nearest_node_cpu(pm["x"], pm["z"], z_idx))
            self.perk_req_power.append(bool(spec["requiresPower"]))
            self.perk_bits.append(PERK_BIT[pm["id"]])

        pap = md["packAPunch"]
        pap_z = ZONE_TO_IDX[pap["zone"]]
        obj_x.append(pap["x"])
        obj_z.append(pap["z"])
        obj_cost.append(float(pap["cost"]))
        obj_prio.append(0.95)
        obj_zone.append(pap_z)
        obj_kind.append(3)
        obj_sub.append(0)
        obj_goal_node.append(nearest_node_cpu(pap["x"], pap["z"], pap_z))

        for wb in md["wallBuys"]:
            z_idx = ZONE_TO_IDX[wb["zone"]]
            obj_x.append(wb["x"])
            obj_z.append(wb["z"])
            obj_cost.append(float(wb["cost"]))
            obj_prio.append(0.78)
            obj_zone.append(z_idx)
            obj_kind.append(4)
            obj_sub.append(self.weapon_id_to_idx[wb["weaponId"]])
            obj_goal_node.append(nearest_node_cpu(wb["x"], wb["z"], z_idx))

        for idx, pad in enumerate(md["mysteryBoxPads"]):
            z_idx = ZONE_TO_IDX[pad["zone"]]
            obj_x.append(pad["x"])
            obj_z.append(pad["z"])
            obj_cost.append(950.0)
            obj_prio.append(0.72)
            obj_zone.append(z_idx)
            obj_kind.append(5)
            obj_sub.append(idx)
            obj_goal_node.append(nearest_node_cpu(pad["x"], pad["z"], z_idx))

        for idx, bench in enumerate(md.get("armorBenches", [])):
            z_idx = ZONE_TO_IDX[bench["zone"]]
            obj_x.append(bench["x"])
            obj_z.append(bench["z"])
            obj_cost.append(ARMOR_REFILL_COST)
            obj_prio.append(0.84)
            obj_zone.append(z_idx)
            obj_kind.append(6)
            obj_sub.append(idx)
            obj_goal_node.append(nearest_node_cpu(bench["x"], bench["z"], z_idx))

        for idx, cache in enumerate(md.get("ammoCaches", [])):
            z_idx = ZONE_TO_IDX[cache["zone"]]
            obj_x.append(cache["x"])
            obj_z.append(cache["z"])
            obj_cost.append(1000.0)
            obj_prio.append(0.78)
            obj_zone.append(z_idx)
            obj_kind.append(7)
            obj_sub.append(idx)
            obj_goal_node.append(nearest_node_cpu(cache["x"], cache["z"], z_idx))

        self.num_objs = len(obj_x)
        self.obj_x = torch.tensor(obj_x, dtype=torch.float32, device=dev)
        self.obj_z = torch.tensor(obj_z, dtype=torch.float32, device=dev)
        self.obj_cost = torch.tensor(obj_cost, dtype=torch.float32, device=dev)
        self.obj_prio = torch.tensor(obj_prio, dtype=torch.float32, device=dev)
        self.obj_zone = torch.tensor(obj_zone, dtype=torch.long, device=dev)
        self.obj_kind = torch.tensor(obj_kind, dtype=torch.long, device=dev)
        self.obj_sub = torch.tensor(obj_sub, dtype=torch.long, device=dev)
        self.obj_goal_node = torch.tensor(obj_goal_node, dtype=torch.long, device=dev)

        # Precomputed masks for zero-loop vectorized `_compute_obj_availability()` [N_OBJ]
        self.obj_is_door = self.obj_kind == 0
        self.obj_is_power = self.obj_kind == 1
        self.obj_is_perk = self.obj_kind == 2
        self.obj_is_pap = self.obj_kind == 3
        self.obj_is_wb = self.obj_kind == 4
        self.obj_is_box = self.obj_kind == 5
        self.obj_is_armor = self.obj_kind == 6
        self.obj_is_ammo = self.obj_kind == 7
        self.obj_sub_door = self.obj_sub.clamp(0, self.num_doors - 1)
        self.obj_sub_w = self.obj_sub.clamp(0, len(self.weapon_ids) - 1)
        self.obj_perk_req_pow = torch.zeros(self.num_objs, dtype=torch.bool, device=dev)
        self.obj_is_qr = torch.zeros(self.num_objs, dtype=torch.bool, device=dev)
        perk_start = self.num_doors + 1
        for p_i in range(len(self.perk_bits)):
            self.obj_perk_req_pow[perk_start + p_i] = self.perk_req_power[p_i]
            self.obj_is_qr[perk_start + p_i] = self.perk_bits[p_i] == PERK_BIT["quick_revive"]
        self.door_bits = torch.tensor([1 << i for i in range(self.num_doors)], dtype=torch.long, device=dev)
        self.row_idx = torch.arange(self.B, dtype=torch.long, device=dev)

    # ========================================================================
    # 3-Tier Pack-a-Punch Weapon Stat Helpers (1:1 with src/config/weapons.ts)
    # ========================================================================

    def _w_mag_max(self, w_idx: torch.Tensor, tier: torch.Tensor) -> torch.Tensor:
        base = self.w_mag[w_idx]
        pap = self.w_pap_mag[w_idx]
        t2 = torch.maximum(pap, torch.round(pap * 1.2))
        t3 = torch.maximum(pap, torch.round(pap * 1.35))
        return torch.where(tier <= 0, base, torch.where(tier == 1, pap, torch.where(tier == 2, t2, t3)))

    def _w_res_max(self, w_idx: torch.Tensor, tier: torch.Tensor) -> torch.Tensor:
        base = self.w_res[w_idx]
        pap = self.w_pap_res[w_idx]
        t2 = torch.round(pap * 1.2)
        t3 = torch.round(pap * 1.35)
        return torch.where(tier <= 0, base, torch.where(tier == 1, pap, torch.where(tier == 2, t2, t3)))

    def _w_damage(self, w_idx: torch.Tensor, tier: torch.Tensor) -> torch.Tensor:
        base = self.w_dmg[w_idx]
        pap = self.w_pap_dmg[w_idx]
        return torch.where(tier <= 0, base, torch.where(tier == 1, pap, torch.where(tier == 2, torch.round(pap * 1.65), torch.round(pap * 2.45))))

    def _w_rpm_val(self, w_idx: torch.Tensor, tier: torch.Tensor) -> torch.Tensor:
        base = self.w_rpm[w_idx]
        pap = self.w_pap_rpm[w_idx]
        return torch.where(tier <= 0, base, torch.where(tier == 1, pap, torch.where(tier == 2, torch.round(pap * 1.07), torch.round(pap * 1.14))))

    def _w_pen_val(self, w_idx: torch.Tensor, tier: torch.Tensor) -> torch.Tensor:
        base = self.w_pen[w_idx]
        pap = self.w_pap_pen[w_idx]
        return torch.where(tier <= 0, base, pap + (tier - 1).clamp(min=0).float())

    def _w_splash_dmg(self, w_idx: torch.Tensor, tier: torch.Tensor) -> torch.Tensor:
        base = self.w_splash_d[w_idx]
        pap = self.w_pap_splash_d[w_idx]
        return torch.where(tier <= 0, base, torch.where(tier == 1, pap, torch.where(tier == 2, torch.round(pap * 1.55), torch.round(pap * 2.25))))

    def _pap_next_cost(self, tier: torch.Tensor) -> torch.Tensor:
        return torch.where(tier <= 0, 5000.0, torch.where(tier == 1, 12000.0, 25000.0))

    def _ammo_cache_cost(self, w_idx: torch.Tensor, tier: torch.Tensor) -> torch.Tensor:
        is_w = self.w_is_wonder[w_idx]
        w_cost = torch.where(tier >= 2, 6000.0, 4500.0)
        std_cost = torch.where(tier <= 0, 1000.0, torch.where(tier == 1, 2500.0, torch.where(tier == 2, 3500.0, 4500.0)))
        return torch.where(is_w, w_cost, std_cost)

    # ========================================================================
    # Full Reset & Partial Per-Env Auto-Reset (Curriculum + Domain Randomization)
    # ========================================================================

    def reset(self, seed: int | None = None, stage: int | None = None) -> torch.Tensor:
        if seed is not None:
            torch.manual_seed(seed)
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(seed)
        if stage is not None:
            self.stage = int(stage)

        B = self.B
        dev = self.device

        # Allocate all state tensors once, then initialize all B envs via reset_mask
        self.px = torch.zeros(B, dtype=torch.float32, device=dev)
        self.pz = torch.zeros(B, dtype=torch.float32, device=dev)
        self.prev_px = torch.zeros(B, dtype=torch.float32, device=dev)
        self.prev_pz = torch.zeros(B, dtype=torch.float32, device=dev)
        self.yaw = torch.zeros(B, dtype=torch.float32, device=dev)
        self.pitch = torch.zeros(B, dtype=torch.float32, device=dev)
        self.vx = torch.zeros(B, dtype=torch.float32, device=dev)
        self.vz = torch.zeros(B, dtype=torch.float32, device=dev)
        self.stuck_level = torch.zeros(B, dtype=torch.float32, device=dev)
        self.prev_cmd_mag = torch.zeros(B, dtype=torch.float32, device=dev)

        self.hp = torch.full((B,), 100.0, dtype=torch.float32, device=dev)
        self.max_hp = torch.full((B,), 100.0, dtype=torch.float32, device=dev)
        self.armor = torch.zeros(B, dtype=torch.float32, device=dev)
        self.stamina = torch.full((B,), 100.0, dtype=torch.float32, device=dev)
        self.max_stamina = torch.full((B,), 100.0, dtype=torch.float32, device=dev)
        self.sprint_exhausted = torch.zeros(B, dtype=torch.bool, device=dev)
        self.sprint_regen_delay = torch.zeros(B, dtype=torch.float32, device=dev)
        self.dmg_cd = torch.full((B,), 10.0, dtype=torch.float32, device=dev)
        self.points = torch.full((B,), 500.0, dtype=torch.float32, device=dev)
        self.total_points = torch.full((B,), 500.0, dtype=torch.float32, device=dev)
        self.done = torch.zeros(B, dtype=torch.bool, device=dev)
        self.ep_steps = torch.zeros(B, dtype=torch.long, device=dev)

        # Weapons (2 active slots + 3-tier Pack-a-Punch 0..3)
        self.w_idx = torch.zeros(B, dtype=torch.long, device=dev)
        self.w_pap_tier = torch.zeros(B, dtype=torch.long, device=dev)
        self.w2_idx = torch.full((B,), -1, dtype=torch.long, device=dev)
        self.w2_pap_tier = torch.zeros(B, dtype=torch.long, device=dev)
        self.mag = torch.zeros(B, dtype=torch.float32, device=dev)
        self.reserve = torch.zeros(B, dtype=torch.float32, device=dev)
        self.w2_mag = torch.zeros(B, dtype=torch.float32, device=dev)
        self.w2_res = torch.zeros(B, dtype=torch.float32, device=dev)
        self.best_weapon_tier = torch.zeros(B, dtype=torch.float32, device=dev)

        self.reload_t = torch.zeros(B, dtype=torch.float32, device=dev)
        self.fire_cd = torch.zeros(B, dtype=torch.float32, device=dev)
        self.knife_cd = torch.zeros(B, dtype=torch.float32, device=dev)
        self.interact_cd = torch.zeros(B, dtype=torch.float32, device=dev)
        self.grenade_cd = torch.zeros(B, dtype=torch.float32, device=dev)
        self.switch_cd = torch.zeros(B, dtype=torch.float32, device=dev)
        self.grenades = torch.full((B,), 2.0, dtype=torch.float32, device=dev)

        # World progression + Box/PaP state machines
        self.perks_mask = torch.zeros(B, dtype=torch.long, device=dev)
        self.qr_uses = torch.zeros(B, dtype=torch.long, device=dev)
        self.doors_open = torch.zeros((B, self.num_doors), dtype=torch.bool, device=dev)
        self.zones_unlocked = torch.zeros((B, NUM_ZONES), dtype=torch.bool, device=dev)
        self.power_on = torch.zeros(B, dtype=torch.bool, device=dev)
        self.active_box_pad = torch.zeros(B, dtype=torch.long, device=dev)
        self.box_state = torch.zeros(B, dtype=torch.long, device=dev)  # 0=idle, 1=rolling, 2=ready
        self.box_timer = torch.zeros(B, dtype=torch.float32, device=dev)
        self.box_rolled_w = torch.zeros(B, dtype=torch.long, device=dev)
        self.pap_state = torch.zeros(B, dtype=torch.long, device=dev)  # 0=idle, 1=upgrading, 2=ready
        self.pap_timer = torch.zeros(B, dtype=torch.float32, device=dev)
        self.pap_stored_w = torch.zeros(B, dtype=torch.long, device=dev)
        self.pap_stored_tier = torch.zeros(B, dtype=torch.long, device=dev)

        # Round & Zombies [B, MAX_ZOMBIES] (including Panzer Soldat=1, Tesla Abomination=2)
        self.round_num = torch.ones(B, dtype=torch.long, device=dev)
        self.z_to_spawn = torch.full((B,), 6, dtype=torch.long, device=dev)
        self.brutes_to_spawn = torch.zeros(B, dtype=torch.long, device=dev)
        self.boss_to_spawn = torch.zeros(B, dtype=torch.long, device=dev)  # 0=none, 1=panzer, 2=tesla
        self.spawn_cd = torch.full((B,), 0.8, dtype=torch.float32, device=dev)
        self.between_round_t = torch.zeros(B, dtype=torch.float32, device=dev)

        self.z_alive = torch.zeros((B, MAX_ZOMBIES), dtype=torch.bool, device=dev)
        self.z_x = torch.zeros((B, MAX_ZOMBIES), dtype=torch.float32, device=dev)
        self.z_z = torch.zeros((B, MAX_ZOMBIES), dtype=torch.float32, device=dev)
        self.z_vx = torch.zeros((B, MAX_ZOMBIES), dtype=torch.float32, device=dev)
        self.z_vz = torch.zeros((B, MAX_ZOMBIES), dtype=torch.float32, device=dev)
        self.z_hp = torch.zeros((B, MAX_ZOMBIES), dtype=torch.float32, device=dev)
        self.z_max_hp = torch.full((B, MAX_ZOMBIES), 150.0, dtype=torch.float32, device=dev)
        self.z_speed = torch.full((B, MAX_ZOMBIES), 1.85, dtype=torch.float32, device=dev)
        self.z_head_y = torch.full((B, MAX_ZOMBIES), 1.64, dtype=torch.float32, device=dev)
        self.z_radius = torch.full((B, MAX_ZOMBIES), 0.36, dtype=torch.float32, device=dev)
        self.z_atk_dmg = torch.full((B, MAX_ZOMBIES), 45.0, dtype=torch.float32, device=dev)
        self.z_atk_rng = torch.full((B, MAX_ZOMBIES), 1.52, dtype=torch.float32, device=dev)
        self.z_atk_cd = torch.zeros((B, MAX_ZOMBIES), dtype=torch.float32, device=dev)
        self.z_is_hound = torch.zeros((B, MAX_ZOMBIES), dtype=torch.bool, device=dev)
        self.z_is_brute = torch.zeros((B, MAX_ZOMBIES), dtype=torch.bool, device=dev)
        self.z_is_boss = torch.zeros((B, MAX_ZOMBIES), dtype=torch.long, device=dev)  # 0/1/2

        # Power-Ups [B, MAX_POWERUPS]
        self.pu_active = torch.zeros((B, MAX_POWERUPS), dtype=torch.bool, device=dev)
        self.pu_x = torch.zeros((B, MAX_POWERUPS), dtype=torch.float32, device=dev)
        self.pu_z = torch.zeros((B, MAX_POWERUPS), dtype=torch.float32, device=dev)
        self.pu_type = torch.zeros((B, MAX_POWERUPS), dtype=torch.long, device=dev)
        self.pu_timer = torch.zeros((B, MAX_POWERUPS), dtype=torch.float32, device=dev)
        self.insta_kill_t = torch.zeros(B, dtype=torch.float32, device=dev)
        self.double_pts_t = torch.zeros(B, dtype=torch.float32, device=dev)

        # Behavioral telemetry + potential-based shaping trackers
        self.survival_t = torch.zeros(B, dtype=torch.float32, device=dev)
        self.kills = torch.zeros(B, dtype=torch.float32, device=dev)
        self.headshots = torch.zeros(B, dtype=torch.float32, device=dev)
        self.melee_kills = torch.zeros(B, dtype=torch.float32, device=dev)
        self.grenade_kills = torch.zeros(B, dtype=torch.float32, device=dev)
        self.shots_fired = torch.zeros(B, dtype=torch.float32, device=dev)
        self.shots_hit = torch.zeros(B, dtype=torch.float32, device=dev)
        self.wall_shots = torch.zeros(B, dtype=torch.float32, device=dev)
        self.doors_opened_cnt = torch.zeros(B, dtype=torch.float32, device=dev)
        self.perks_bought_cnt = torch.zeros(B, dtype=torch.float32, device=dev)
        self.weapons_bought_cnt = torch.zeros(B, dtype=torch.float32, device=dev)
        self.pap_cnt = torch.zeros(B, dtype=torch.float32, device=dev)
        self.armor_bought_cnt = torch.zeros(B, dtype=torch.float32, device=dev)
        self.boss_kills = torch.zeros(B, dtype=torch.float32, device=dev)
        self.pu_collected_cnt = torch.zeros(B, dtype=torch.float32, device=dev)
        self.kite_good_ticks = torch.zeros(B, dtype=torch.float32, device=dev)
        self.kite_threat_ticks = torch.zeros(B, dtype=torch.float32, device=dev)
        self.nav_clean_ticks = torch.zeros(B, dtype=torch.float32, device=dev)
        self.nav_move_ticks = torch.zeros(B, dtype=torch.float32, device=dev)
        self.safe_reloads = torch.zeros(B, dtype=torch.float32, device=dev)
        self.total_reloads = torch.zeros(B, dtype=torch.float32, device=dev)
        self.reload_start_safe = torch.zeros(B, dtype=torch.bool, device=dev)
        self.reload_start_low = torch.zeros(B, dtype=torch.bool, device=dev)

        # Potential-based objective shaping & loop-coverage ring buffer (last 8 visited 3m cells)
        self.prev_obj_dist = torch.full((B,), 32.0, dtype=torch.float32, device=dev)
        self.prev_obj_idx = torch.full((B,), -1, dtype=torch.long, device=dev)
        self.recent_cells = torch.full((B, 8), -1, dtype=torch.long, device=dev)
        self.recent_cell_ptr = torch.zeros(B, dtype=torch.long, device=dev)

        # Cached sensor outputs for privileged state & shaping
        self.last_best_head_align = torch.zeros(B, dtype=torch.float32, device=dev)
        self.last_z1_los = torch.zeros(B, dtype=torch.float32, device=dev)
        self.last_lidar_open = torch.full((B,), 12.0, dtype=torch.float32, device=dev)

        all_mask = torch.ones(B, dtype=torch.bool, device=dev)
        self.reset_mask(all_mask)
        return self.get_sensors()

    def reset_mask(self, mask: torch.Tensor) -> None:
        """
        Resets ONLY environments where `mask == True` on GPU with ZERO host sync!
        Applies stage-specific domain randomization (Stage 1 / 2 / 3) or exact Round 1 (Stage 0).
        """
        if not mask.any():
            return

        B = self.B
        dev = self.device
        sp = self.map_data["playerSpawn"]
        m1911 = self.weapon_id_to_idx["m1911"]

        # Default authentic Round 1 state
        new_px = torch.full((B,), float(sp["x"]), dtype=torch.float32, device=dev)
        new_pz = torch.full((B,), float(sp["z"]), dtype=torch.float32, device=dev)
        new_yaw = torch.full((B,), float(self.map_data["playerSpawnYaw"]), dtype=torch.float32, device=dev)
        new_pitch = torch.zeros(B, dtype=torch.float32, device=dev)

        new_w_idx = torch.full((B,), m1911, dtype=torch.long, device=dev)
        new_w_pap_tier = torch.zeros(B, dtype=torch.long, device=dev)
        new_w2_idx = torch.full((B,), -1, dtype=torch.long, device=dev)
        new_w2_pap_tier = torch.zeros(B, dtype=torch.long, device=dev)
        new_points = torch.full((B,), 500.0, dtype=torch.float32, device=dev)
        new_perks = torch.zeros(B, dtype=torch.long, device=dev)
        new_doors = torch.zeros((B, self.num_doors), dtype=torch.bool, device=dev)
        new_power = torch.zeros(B, dtype=torch.bool, device=dev)
        new_round = torch.ones(B, dtype=torch.long, device=dev)
        new_z_to_spawn = torch.full((B,), 6, dtype=torch.long, device=dev)
        new_max_hp = torch.full((B,), 100.0, dtype=torch.float32, device=dev)
        new_armor = torch.zeros(B, dtype=torch.float32, device=dev)
        new_max_stam = torch.full((B,), 100.0, dtype=torch.float32, device=dev)

        if self.stage == 1:
            # Stage 1: Precision marksmanship, headshots, reload timing, melee, zero wall-shooting across all 6 sectors
            open_roll = torch.rand(B, device=dev)
            new_doors[:, 0] = open_roll > 0.45
            new_doors[:, 1] = open_roll > 0.65
            new_doors[:, 2] = open_roll > 0.75
            if self.num_doors >= 6:
                new_doors[:, 4] = new_doors[:, 2] & (open_roll > 0.82)
                new_doors[:, 5] = new_doors[:, 0] & (open_roll > 0.86)

            z_un = self._compute_unlocked_zones(new_doors)
            node_ok = z_un[:, self.spawn_pts_zone].float()
            sp_idx = (torch.rand((B, self.num_spawn_pts), device=dev) * node_ok).argmax(dim=1)
            new_px = self.spawn_pts_x[sp_idx]
            new_pz = self.spawn_pts_z[sp_idx]
            new_yaw = (torch.rand(B, device=dev) * 2.0 - 1.0) * math.pi

            w_pick = self.s1_weapons[torch.randint(0, len(self.s1_weapons), (B,), device=dev)]
            new_w_idx = w_pick
            r_roll = torch.rand(B, device=dev)
            new_round = torch.where(
                r_roll < 0.15,
                torch.full((B,), 5, dtype=torch.long, device=dev),
                torch.randint(1, 4, (B,), device=dev),
            )
            new_z_to_spawn = torch.where(new_round == 5, torch.full((B,), 9, dtype=torch.long, device=dev), 6 + new_round * 3)
            new_points = torch.randint(500, 1800, (B,), device=dev).float()

        elif self.stage == 2:
            # Stage 2: High-density 6-sector horde kiting, circular training loops, sprinters, Hellhounds & Panzer Boss!
            d_roll = torch.rand((B, self.num_doors), device=dev)
            new_doors[:, 0] = d_roll[:, 0] < 0.72
            new_doors[:, 1] = d_roll[:, 1] < 0.62
            new_doors[:, 2] = new_doors[:, 0] & (d_roll[:, 2] < 0.68)
            new_doors[:, 3] = new_doors[:, 1] & (d_roll[:, 3] < 0.65)
            if self.num_doors >= 6:
                gen_ok = new_doors[:, 2] | new_doors[:, 3]
                new_doors[:, 4] = gen_ok & (d_roll[:, 4] < 0.65)  # North Reactor Yard
                new_doors[:, 5] = new_doors[:, 0] & (d_roll[:, 5] < 0.60)  # Containment Lab

            z_un = self._compute_unlocked_zones(new_doors)
            node_ok = z_un[:, self.spawn_pts_zone].float()
            sp_idx = (torch.rand((B, self.num_spawn_pts), device=dev) * node_ok).argmax(dim=1)
            new_px = self.spawn_pts_x[sp_idx]
            new_pz = self.spawn_pts_z[sp_idx]
            new_yaw = (torch.rand(B, device=dev) * 2.0 - 1.0) * math.pi

            new_w_idx = self.s2_weapons[torch.randint(0, len(self.s2_weapons), (B,), device=dev)]
            pap_r = torch.rand(B, device=dev)
            new_w_pap_tier = torch.where(pap_r < 0.12, torch.full((B,), 2, dtype=torch.long, device=dev), torch.where(pap_r < 0.35, torch.ones(B, dtype=torch.long, device=dev), torch.zeros(B, dtype=torch.long, device=dev)))
            new_w2_idx = self.s1_weapons[torch.randint(0, len(self.s1_weapons), (B,), device=dev)]
            new_round = torch.randint(3, 13, (B,), device=dev)  # Rounds 3..12 (Hounds R5/10, Panzer R8, Tesla R12!)
            is_dog = (new_round % 5) == 0
            new_z_to_spawn = torch.where(is_dog, torch.full((B,), 10, dtype=torch.long, device=dev), 14 + (new_round - 3) * 5)
            got_jug = torch.rand(B, device=dev) < 0.60
            got_stam = torch.rand(B, device=dev) < 0.40
            got_dsh = torch.rand(B, device=dev) < 0.35
            new_perks = torch.where(got_jug, new_perks | PERK_BIT["juggernog"], new_perks)
            new_perks = torch.where(got_stam, new_perks | PERK_BIT["stamin_up"], new_perks)
            new_perks = torch.where(got_dsh, new_perks | PERK_BIT["deadshot"], new_perks)
            new_max_hp = torch.where(got_jug, torch.full_like(new_max_hp, 250.0), new_max_hp)
            new_max_stam = torch.where(got_stam, torch.full_like(new_max_stam, 200.0), new_max_stam)
            new_armor = torch.where(torch.rand(B, device=dev) < 0.55, torch.full_like(new_armor, MAX_PLAYER_ARMOR), new_armor)
            new_power = z_un[:, 3] & (torch.rand(B, device=dev) < 0.65)
            new_points = torch.randint(1000, 6000, (B,), device=dev).float()

        elif self.stage == 3:
            # Stage 3: Full 6-sector Operation Overdrive macro-progression!
            # 60% authentic Round 1 match start (exact browser match!),
            # 40% randomized mid/late-game progression starts (R4..20, all 6 sectors, Armor, 8 Perks, 3-Tier PaP, Bosses)
            warm = torch.rand(B, device=dev) < 0.40

            r1_px = float(sp["x"]) + (torch.rand(B, device=dev) - 0.5) * 1.2
            r1_pz = float(sp["z"]) + (torch.rand(B, device=dev) - 0.5) * 1.2
            r1_yaw = (torch.rand(B, device=dev) - 0.5) * 0.6

            d_roll = torch.rand((B, self.num_doors), device=dev)
            w_doors = torch.zeros_like(new_doors)
            w_doors[:, 0] = d_roll[:, 0] < 0.78
            w_doors[:, 1] = d_roll[:, 1] < 0.55
            w_doors[:, 2] = w_doors[:, 0] & (d_roll[:, 2] < 0.68)
            w_doors[:, 3] = w_doors[:, 1] & (d_roll[:, 3] < 0.58)
            if self.num_doors >= 6:
                gen_ok = w_doors[:, 2] | w_doors[:, 3]
                w_doors[:, 4] = gen_ok & (d_roll[:, 4] < 0.62)  # North Reactor Yard
                w_doors[:, 5] = w_doors[:, 0] & (d_roll[:, 5] < 0.58)  # Containment Lab
            new_doors = torch.where(warm[:, None], w_doors, new_doors)

            z_un = self._compute_unlocked_zones(new_doors)
            node_ok = z_un[:, self.spawn_pts_zone].float()
            sp_idx = (torch.rand((B, self.num_spawn_pts), device=dev) * node_ok).argmax(dim=1)
            new_px = torch.where(warm, self.spawn_pts_x[sp_idx], r1_px)
            new_pz = torch.where(warm, self.spawn_pts_z[sp_idx], r1_pz)
            new_yaw = torch.where(warm, (torch.rand(B, device=dev) * 2.0 - 1.0) * math.pi, r1_yaw)

            w_w_idx = self.s2_weapons[torch.randint(0, len(self.s2_weapons), (B,), device=dev)]
            new_w_idx = torch.where(warm, w_w_idx, new_w_idx)
            pap_r = torch.rand(B, device=dev)
            w_tier = torch.where(pap_r < 0.14, torch.full((B,), 2, dtype=torch.long, device=dev), torch.where(pap_r < 0.42, torch.ones(B, dtype=torch.long, device=dev), torch.zeros(B, dtype=torch.long, device=dev)))
            new_w_pap_tier = torch.where(warm, w_tier, new_w_pap_tier)
            new_w2_idx = torch.where(warm, torch.full((B,), m1911, dtype=torch.long, device=dev), new_w2_idx)
            w_round = torch.randint(4, 21, (B,), device=dev)
            new_round = torch.where(warm, w_round, new_round)
            is_dog = (new_round >= 5) & ((new_round % 5) == 0)
            w_zcnt = torch.where(is_dog, (6 + (new_round // 5) * 3).clamp(max=18), (24 + (new_round - 4) * 5).clamp(max=60))
            new_z_to_spawn = torch.where(warm, w_zcnt, new_z_to_spawn)

            w_power = warm & z_un[:, 3] & (torch.rand(B, device=dev) < 0.65)
            new_power = w_power
            w_jug = warm & w_power & (torch.rand(B, device=dev) < 0.55)
            w_spd = warm & w_power & (torch.rand(B, device=dev) < 0.35)
            w_dsh = warm & w_power & (torch.rand(B, device=dev) < 0.35)
            w_dt2 = warm & w_power & (torch.rand(B, device=dev) < 0.35)
            new_perks = torch.where(w_jug, new_perks | PERK_BIT["juggernog"], new_perks)
            new_perks = torch.where(w_spd, new_perks | PERK_BIT["speed_cola"], new_perks)
            new_perks = torch.where(w_dsh, new_perks | PERK_BIT["deadshot"], new_perks)
            new_perks = torch.where(w_dt2, new_perks | PERK_BIT["double_tap"], new_perks)
            new_max_hp = torch.where(w_jug, torch.full_like(new_max_hp, 250.0), new_max_hp)
            new_armor = torch.where(warm & (torch.rand(B, device=dev) < 0.55), torch.full_like(new_armor, MAX_PLAYER_ARMOR), new_armor)
            new_points = torch.where(warm, torch.randint(1500, 14500, (B,), device=dev).float(), new_points)

        # Apply masked updates
        new_zones = self._compute_unlocked_zones(new_doors)
        self.px = torch.where(mask, new_px, self.px)
        self.pz = torch.where(mask, new_pz, self.pz)
        self.prev_px = torch.where(mask, new_px, self.prev_px)
        self.prev_pz = torch.where(mask, new_pz, self.prev_pz)
        self.yaw = torch.where(mask, new_yaw, self.yaw)
        self.pitch = torch.where(mask, new_pitch, self.pitch)
        self.vx = torch.where(mask, torch.zeros_like(self.vx), self.vx)
        self.vz = torch.where(mask, torch.zeros_like(self.vz), self.vz)
        self.stuck_level = torch.where(mask, torch.zeros_like(self.stuck_level), self.stuck_level)
        self.prev_cmd_mag = torch.where(mask, torch.zeros_like(self.prev_cmd_mag), self.prev_cmd_mag)

        self.max_hp = torch.where(mask, new_max_hp, self.max_hp)
        self.hp = torch.where(mask, new_max_hp, self.hp)
        self.armor = torch.where(mask, new_armor, self.armor)
        self.max_stamina = torch.where(mask, new_max_stam, self.max_stamina)
        self.stamina = torch.where(mask, new_max_stam, self.stamina)
        self.sprint_exhausted = torch.where(mask, torch.zeros_like(self.sprint_exhausted), self.sprint_exhausted)
        self.sprint_regen_delay = torch.where(mask, torch.zeros_like(self.sprint_regen_delay), self.sprint_regen_delay)
        self.dmg_cd = torch.where(mask, torch.full_like(self.dmg_cd, 10.0), self.dmg_cd)
        self.points = torch.where(mask, new_points, self.points)
        self.total_points = torch.where(mask, new_points, self.total_points)
        self.done = torch.where(mask, torch.zeros_like(self.done), self.done)
        self.ep_steps = torch.where(mask, torch.zeros_like(self.ep_steps), self.ep_steps)

        self.w_idx = torch.where(mask, new_w_idx, self.w_idx)
        self.w_pap_tier = torch.where(mask, new_w_pap_tier, self.w_pap_tier)
        self.w2_idx = torch.where(mask, new_w2_idx, self.w2_idx)
        self.w2_pap_tier = torch.where(mask, new_w2_pap_tier, self.w2_pap_tier)
        new_mag = self._w_mag_max(new_w_idx, new_w_pap_tier)
        new_res = self._w_res_max(new_w_idx, new_w_pap_tier)
        self.mag = torch.where(mask, new_mag, self.mag)
        self.reserve = torch.where(mask, new_res, self.reserve)
        safe_w2 = new_w2_idx.clamp(min=0)
        self.w2_mag = torch.where(mask, torch.where(new_w2_idx >= 0, self.w_mag[safe_w2], torch.zeros_like(self.w2_mag)), self.w2_mag)
        self.w2_res = torch.where(mask, torch.where(new_w2_idx >= 0, self.w_res[safe_w2], torch.zeros_like(self.w2_res)), self.w2_res)
        self.best_weapon_tier = torch.where(mask, (self.w_quality[new_w_idx] + (new_w_pap_tier > 0).float() * 0.25).clamp(max=1.0), self.best_weapon_tier)

        self.reload_t = torch.where(mask, torch.zeros_like(self.reload_t), self.reload_t)
        self.reload_start_safe = torch.where(mask, torch.zeros_like(self.reload_start_safe), self.reload_start_safe)
        self.reload_start_low = torch.where(mask, torch.zeros_like(self.reload_start_low), self.reload_start_low)
        self.fire_cd = torch.where(mask, torch.zeros_like(self.fire_cd), self.fire_cd)
        self.knife_cd = torch.where(mask, torch.zeros_like(self.knife_cd), self.knife_cd)
        self.interact_cd = torch.where(mask, torch.zeros_like(self.interact_cd), self.interact_cd)
        self.grenade_cd = torch.where(mask, torch.zeros_like(self.grenade_cd), self.grenade_cd)
        self.switch_cd = torch.where(mask, torch.zeros_like(self.switch_cd), self.switch_cd)
        self.grenades = torch.where(mask, torch.full_like(self.grenades, 2.0), self.grenades)

        self.perks_mask = torch.where(mask, new_perks, self.perks_mask)
        self.qr_uses = torch.where(mask, torch.zeros_like(self.qr_uses), self.qr_uses)
        self.doors_open = torch.where(mask[:, None], new_doors, self.doors_open)
        self.zones_unlocked = torch.where(mask[:, None], new_zones, self.zones_unlocked)
        self.power_on = torch.where(mask, new_power, self.power_on)
        self.active_box_pad = torch.where(mask, torch.zeros_like(self.active_box_pad), self.active_box_pad)
        self.box_state = torch.where(mask, torch.zeros_like(self.box_state), self.box_state)
        self.box_timer = torch.where(mask, torch.zeros_like(self.box_timer), self.box_timer)
        self.pap_state = torch.where(mask, torch.zeros_like(self.pap_state), self.pap_state)
        self.pap_timer = torch.where(mask, torch.zeros_like(self.pap_timer), self.pap_timer)
        self.pap_stored_tier = torch.where(mask, torch.zeros_like(self.pap_stored_tier), self.pap_stored_tier)

        self.round_num = torch.where(mask, new_round, self.round_num)
        self.z_to_spawn = torch.where(mask, new_z_to_spawn, self.z_to_spawn)
        is_dog_r = (new_round >= 5) & ((new_round % 5) == 0)
        is_panzer_r = (~is_dog_r) & (new_round >= 8) & ((new_round % 8) == 0)
        is_tesla_r = (~is_dog_r) & (new_round >= 12) & ((new_round % 8) == 4)
        new_boss = torch.where(is_panzer_r, torch.ones_like(new_round), torch.where(is_tesla_r, torch.full_like(new_round, 2), torch.zeros_like(new_round)))
        self.boss_to_spawn = torch.where(mask, new_boss, self.boss_to_spawn)
        new_brutes = torch.where(
            (~is_dog_r) & (new_boss == 0) & (new_round >= 10),
            torch.where(new_round >= 16, torch.full_like(new_round, 2), torch.ones_like(new_round)),
            torch.zeros_like(new_round),
        )
        self.brutes_to_spawn = torch.where(mask, new_brutes, self.brutes_to_spawn)
        self.spawn_cd = torch.where(mask, torch.full_like(self.spawn_cd, 0.25 if self.stage in (1, 2) else 0.8), self.spawn_cd)
        self.between_round_t = torch.where(mask, torch.zeros_like(self.between_round_t), self.between_round_t)

        # Clear zombies & power-ups for reset envs
        m2 = mask[:, None]
        self.z_alive = torch.where(m2, torch.zeros_like(self.z_alive), self.z_alive)
        self.z_is_boss = torch.where(m2, torch.zeros_like(self.z_is_boss), self.z_is_boss)
        self.z_vx = torch.where(m2, torch.zeros_like(self.z_vx), self.z_vx)
        self.z_vz = torch.where(m2, torch.zeros_like(self.z_vz), self.z_vz)
        self.pu_active = torch.where(m2, torch.zeros_like(self.pu_active), self.pu_active)
        self.insta_kill_t = torch.where(mask, torch.zeros_like(self.insta_kill_t), self.insta_kill_t)
        self.double_pts_t = torch.where(mask, torch.zeros_like(self.double_pts_t), self.double_pts_t)

        # Reset telemetry
        for attr in (
            "survival_t", "kills", "headshots", "melee_kills", "grenade_kills",
            "shots_fired", "shots_hit", "wall_shots", "doors_opened_cnt",
            "perks_bought_cnt", "weapons_bought_cnt", "pap_cnt", "armor_bought_cnt", "boss_kills", "pu_collected_cnt",
            "kite_good_ticks", "kite_threat_ticks", "nav_clean_ticks", "nav_move_ticks",
            "safe_reloads", "total_reloads",
        ):
            t = getattr(self, attr)
            setattr(self, attr, torch.where(mask, torch.zeros_like(t), t))

        self.prev_obj_dist = torch.where(mask, torch.full_like(self.prev_obj_dist, 32.0), self.prev_obj_dist)
        self.prev_obj_idx = torch.where(mask, torch.full_like(self.prev_obj_idx, -1), self.prev_obj_idx)
        self.recent_cells = torch.where(m2, torch.full_like(self.recent_cells, -1), self.recent_cells)
        self.recent_cell_ptr = torch.where(mask, torch.zeros_like(self.recent_cell_ptr), self.recent_cell_ptr)

        # For Stage 1 & 2, pre-spawn initial targets immediately so combat starts on tick 1!
        if self.stage == 1:
            self._prespawn_zombies(mask, count=3)
        elif self.stage == 2:
            self._prespawn_zombies(mask, count=8)

    def _prespawn_zombies(self, mask: torch.Tensor, count: int) -> None:
        """Spawns `count` immediate zombies in unlocked zones for Stage 1/2 training."""
        for _ in range(count):
            can = mask & (self.z_to_spawn > 0) & (self.z_alive.sum(dim=1) < MAX_ZOMBIES)
            if not can.any():
                break
            self._spawn_one_zombie_batch(can)

    def _compute_unlocked_zones(self, doors_open: torch.Tensor) -> torch.Tensor:
        """Exact BFS reachability from courtyard across all bunker doors."""
        B = doors_open.shape[0]
        z = torch.zeros((B, NUM_ZONES), dtype=torch.bool, device=doors_open.device)
        z[:, 0] = True  # courtyard
        for _ in range(NUM_ZONES):
            for di in range(self.num_doors):
                za = self.door_zA[di]
                zb = self.door_zB[di]
                op = doors_open[:, di]
                a_on = z[:, za]
                b_on = z[:, zb]
                z[:, za] = a_on | (op & b_on)
                z[:, zb] = b_on | (op & a_on)
        return z

    def _door_mask_int(self) -> torch.Tensor:
        """Returns 6-bit integer door mask [B] matching MAP_DATA.doors bit order."""
        return (self.doors_open.long() * self.door_bits[None, :]).sum(dim=1)

    def _get_zone_idx(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Matches getZoneAt(x, z) in src/config/mapData.ts 1:1."""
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

    def _nearest_nav_node_in_zone(self, x: torch.Tensor, z: torch.Tensor, zone_idx: torch.Tensor) -> torch.Tensor:
        """Finds nearest bunker nav graph node inside `zone_idx` (works for [B] or [B, Z])."""
        d2 = (x.unsqueeze(-1) - self.nav_x) ** 2 + (z.unsqueeze(-1) - self.nav_z) ** 2
        valid = self.zone_node_mask[zone_idx]
        d2 = torch.where(valid, d2, torch.full_like(d2, 1e9))
        return d2.argmin(dim=-1)

    def _active_walk_mask(self) -> torch.Tensor:
        wall_m = torch.ones((self.B, self.num_walk_walls), dtype=torch.bool, device=self.device)
        return torch.cat([wall_m, ~self.doors_open], dim=1)

    def _active_bul_mask(self) -> torch.Tensor:
        wall_m = torch.ones((self.B, self.num_bul_walls), dtype=torch.bool, device=self.device)
        return torch.cat([wall_m, ~self.doors_open], dim=1)

    # ========================================================================
    # 12-Ray Egocentric Lidar & Exact 3D Wall-Occluded Line-of-Sight Kernels
    # ========================================================================

    def _cast_lidar_12(
        self,
        fwd_x: torch.Tensor,
        fwd_z: torch.Tensor,
        right_x: torch.Tensor,
        right_z: torch.Tensor,
    ) -> torch.Tensor:
        """Pure CUDA 12-ray egocentric Lidar (every 30° clockwise from forward). Returns [B, 12]."""
        # [B, 12]
        dx = fwd_x[:, None] * self.lidar_cos[None, :] + right_x[:, None] * self.lidar_sin[None, :]
        dz = fwd_z[:, None] * self.lidar_cos[None, :] + right_z[:, None] * self.lidar_sin[None, :]

        ox = self.px[:, None, None]
        oz = self.pz[:, None, None]
        dx_b = dx[:, :, None]
        dz_b = dz[:, :, None]

        has_x = dx_b.abs() > 1e-8
        has_z = dz_b.abs() > 1e-8
        inv_x = torch.where(has_x, 1.0 / torch.where(has_x, dx_b, torch.ones_like(dx_b)), torch.zeros_like(dx_b))
        inv_z = torch.where(has_z, 1.0 / torch.where(has_z, dz_b, torch.ones_like(dz_b)), torch.zeros_like(dz_b))

        t1x = (self.wcol_min_x[None, None, :] - ox) * inv_x
        t2x = (self.wcol_max_x[None, None, :] - ox) * inv_x
        tx_min = torch.where(has_x, torch.minimum(t1x, t2x), torch.full_like(t1x, -1e9))
        tx_max = torch.where(has_x, torch.maximum(t1x, t2x), torch.full_like(t1x, 1e9))
        in_x = (ox >= self.wcol_min_x[None, None, :]) & (ox <= self.wcol_max_x[None, None, :])
        ok_x = has_x | in_x

        t1z = (self.wcol_min_z[None, None, :] - oz) * inv_z
        t2z = (self.wcol_max_z[None, None, :] - oz) * inv_z
        tz_min = torch.where(has_z, torch.minimum(t1z, t2z), torch.full_like(t1z, -1e9))
        tz_max = torch.where(has_z, torch.maximum(t1z, t2z), torch.full_like(t1z, 1e9))
        in_z = (oz >= self.wcol_min_z[None, None, :]) & (oz <= self.wcol_max_z[None, None, :])
        ok_z = has_z | in_z

        t_enter = torch.maximum(tx_min, tz_min)
        t_exit = torch.minimum(tx_max, tz_max)

        active = self._active_walk_mask()[:, None, :]
        hit = active & ok_x & ok_z & (t_enter <= t_exit) & (t_exit >= 0.0) & (t_enter < LIDAR_MAX_RANGE)
        hit_dist = torch.where(hit, t_enter.clamp(min=0.0), torch.full_like(t_enter, LIDAR_MAX_RANGE))
        min_dist = hit_dist.min(dim=2).values  # [B, 12]
        return (min_dist / LIDAR_MAX_RANGE).clamp(0.0, 1.0)

    def _raycast_3d_walls(
        self,
        ox: torch.Tensor,
        oy: torch.Tensor,
        oz: torch.Tensor,
        dx: torch.Tensor,
        dy: torch.Tensor,
        dz: torch.Tensor,
        max_t: torch.Tensor,
    ) -> torch.Tensor:
        """
        Exact 3D ray-AABB slab distance against all active bullet-blocking colliders + ground plane.
        Shapes: ox, oy, oz, dx, dy, dz, max_t are `[B, K]` (unit directions!).
        Returns: `wall_t [B, K]` (distance to nearest blocking wall, clamped to `max_t`).
        """
        ox_b = ox[:, :, None]
        oy_b = oy[:, :, None]
        oz_b = oz[:, :, None]
        dx_b = dx[:, :, None]
        dy_b = dy[:, :, None]
        dz_b = dz[:, :, None]
        mt_b = max_t[:, :, None]

        has_x = dx_b.abs() > 1e-8
        has_y = dy_b.abs() > 1e-8
        has_z = dz_b.abs() > 1e-8

        inv_x = torch.where(has_x, 1.0 / torch.where(has_x, dx_b, torch.ones_like(dx_b)), torch.zeros_like(dx_b))
        inv_y = torch.where(has_y, 1.0 / torch.where(has_y, dy_b, torch.ones_like(dy_b)), torch.zeros_like(dy_b))
        inv_z = torch.where(has_z, 1.0 / torch.where(has_z, dz_b, torch.ones_like(dz_b)), torch.zeros_like(dz_b))

        t1x = (self.bcol_min_x[None, None, :] - ox_b) * inv_x
        t2x = (self.bcol_max_x[None, None, :] - ox_b) * inv_x
        tx_min = torch.where(has_x, torch.minimum(t1x, t2x), torch.full_like(t1x, -1e9))
        tx_max = torch.where(has_x, torch.maximum(t1x, t2x), torch.full_like(t1x, 1e9))
        ok_x = has_x | ((ox_b >= self.bcol_min_x[None, None, :]) & (ox_b <= self.bcol_max_x[None, None, :]))

        t1y = (self.bcol_min_y[None, None, :] - oy_b) * inv_y
        t2y = (self.bcol_max_y[None, None, :] - oy_b) * inv_y
        ty_min = torch.where(has_y, torch.minimum(t1y, t2y), torch.full_like(t1y, -1e9))
        ty_max = torch.where(has_y, torch.maximum(t1y, t2y), torch.full_like(t1y, 1e9))
        ok_y = has_y | ((oy_b >= self.bcol_min_y[None, None, :]) & (oy_b <= self.bcol_max_y[None, None, :]))

        t1z = (self.bcol_min_z[None, None, :] - oz_b) * inv_z
        t2z = (self.bcol_max_z[None, None, :] - oz_b) * inv_z
        tz_min = torch.where(has_z, torch.minimum(t1z, t2z), torch.full_like(t1z, -1e9))
        tz_max = torch.where(has_z, torch.maximum(t1z, t2z), torch.full_like(t1z, 1e9))
        ok_z = has_z | ((oz_b >= self.bcol_min_z[None, None, :]) & (oz_b <= self.bcol_max_z[None, None, :]))

        t_enter = torch.maximum(torch.maximum(tx_min, ty_min), tz_min)
        t_exit = torch.minimum(torch.minimum(tx_max, ty_max), tz_max)

        active = self._active_bul_mask()[:, None, :]
        hit = active & ok_x & ok_y & ok_z & (t_enter <= t_exit) & (t_exit >= 0.0) & (t_enter < mt_b)
        hit_t = torch.where(hit, t_enter.clamp(min=0.0), mt_b)
        wall_t = hit_t.min(dim=2).values  # [B, K]

        # Also intersect floor plane y = 0 when aiming downward
        t_floor = torch.where(dy < -1e-6, -oy / torch.where(dy < -1e-6, dy, -torch.ones_like(dy)), max_t)
        wall_t = torch.minimum(wall_t, t_floor.clamp(min=0.0))
        return wall_t

    def _has_head_los_3d(self, tx: torch.Tensor, ty: torch.Tensor, tz: torch.Tensor) -> torch.Tensor:
        """
        Checks exact 3D eye-to-head LOS for K targets `[B, K]` simultaneously.
        Matches `hasHeadLineOfSight3D` in `src/ai/Sensors.ts` 1:1.
        """
        B, K = tx.shape
        ox = self.px[:, None].expand(B, K)
        oy = torch.full((B, K), PLAYER_EYE_OFFSET, dtype=torch.float32, device=self.device)
        oz = self.pz[:, None].expand(B, K)
        dx = tx - ox
        dy = ty - oy
        dz = tz - oz
        dist3d = torch.sqrt((dx * dx + dy * dy + dz * dz).clamp(min=1e-8))
        check_t = (dist3d - 0.18).clamp(min=0.0)
        inv_d = 1.0 / dist3d
        wall_t = self._raycast_3d_walls(ox, oy, oz, dx * inv_d, dy * inv_d, dz * inv_d, check_t)
        return (check_t <= 0.15) | (wall_t >= check_t - 1e-4)

    # ========================================================================
    # Tactical Objectives & Exact 64-Dim Sensors + 16-Dim Privileged Critic State
    # ========================================================================

    def _compute_obj_availability(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Zero-loop pure-CUDA vectorized availability/cost/priority across all [B, 20] interactables."""
        B = self.B
        cost = self.obj_cost[None, :].expand(B, -1)
        prio = self.obj_prio[None, :].expand(B, -1)
        zone_ok = self.zones_unlocked[:, self.obj_zone]  # [B, 20]

        # Doors (kind == 0)
        d_open = self.doors_open[:, self.obj_sub_door]
        d_za = self.zones_unlocked[:, self.door_zA[self.obj_sub_door]]
        d_zb = self.zones_unlocked[:, self.door_zB[self.obj_sub_door]]
        door_av = (~d_open) & (d_za ^ d_zb)
        door_pr = torch.where(self.power_on[:, None], 0.55, 0.85)

        # Power Switch (kind == 1)
        pow_av = (~self.power_on[:, None]) & zone_ok

        # Perks (kind == 2)
        perk_owned = (self.perks_mask[:, None] & self.obj_sub[None, :]) != 0
        perk_pow_ok = (~self.obj_perk_req_pow[None, :]) | self.power_on[:, None]
        perk_qr_ok = (~self.obj_is_qr[None, :]) | (self.qr_uses[:, None] < 3)
        perk_av = zone_ok & perk_pow_ok & (~perk_owned) & perk_qr_ok

        # Pack-a-Punch (kind == 3, 3-Tier I/II/III matching GameEngine.ts 1:1!)
        pap_ready = (self.pap_state == 2)[:, None]
        pap_idle = (self.pap_state == 0)[:, None]
        pap_av = self.power_on[:, None] & zone_ok & (pap_ready | (pap_idle & (self.w_pap_tier[:, None] < 3)))
        pap_next_c = self._pap_next_cost(self.w_pap_tier)[:, None]
        pap_cost = torch.where(pap_ready, 0.0, pap_next_c)
        pap_pr = torch.where(pap_ready, 0.99, prio)

        # Wall-Buys (kind == 4)
        holds_1 = self.w_idx[:, None] == self.obj_sub_w[None, :]
        holds_2 = self.w2_idx[:, None] == self.obj_sub_w[None, :]
        wb_owned = holds_1 | holds_2
        max_r = self._w_res_max(self.w_idx, self.w_pap_tier)[:, None]
        low_ammo = self.reserve[:, None] < (max_r * 0.45)
        wb_av = zone_ok & ((~wb_owned) | (holds_1 & low_ammo))
        wb_ammo_cost = torch.where(holds_1 & (self.w_pap_tier[:, None] > 0), 4500.0, cost * 0.5)
        wb_cost = torch.where(wb_owned, wb_ammo_cost, cost)
        has_mule = ((self.perks_mask & PERK_BIT["mule_kick"]) != 0)[:, None]
        slots_full = (self.w2_idx >= 0)[:, None] & (~has_mule)
        wb_pr = torch.where(wb_owned, 0.55, torch.where(slots_full, 0.45, 0.78))

        # Mystery Box Pads (kind == 5)
        box_ready = (self.box_state == 2)[:, None]
        box_idle = (self.box_state == 0)[:, None]
        box_active = self.active_box_pad[:, None] == self.obj_sub[None, :]
        box_av = zone_ok & box_active & (box_ready | box_idle)
        box_cost = torch.where(box_ready, 0.0, cost)
        box_pr = torch.where(box_ready, 0.99, prio)

        # Armor Benches (kind == 6: available when armor < 50% maxArmor = 75, matching GameEngine.ts!)
        armor_av = zone_ok & (self.armor[:, None] < MAX_PLAYER_ARMOR * 0.5)

        # Ammo Cache Crates (kind == 7: available when reserve < 35% maxReserve, matching GameEngine.ts!)
        ammo_av = zone_ok & (self.reserve[:, None] < (max_r * 0.35))
        ammo_cost = self._ammo_cache_cost(self.w_idx, self.w_pap_tier)[:, None]

        avail = (
            (self.obj_is_door[None, :] & door_av)
            | (self.obj_is_power[None, :] & pow_av)
            | (self.obj_is_perk[None, :] & perk_av)
            | (self.obj_is_pap[None, :] & pap_av)
            | (self.obj_is_wb[None, :] & wb_av)
            | (self.obj_is_box[None, :] & box_av)
            | (self.obj_is_armor[None, :] & armor_av)
            | (self.obj_is_ammo[None, :] & ammo_av)
        )
        dyn_cost = torch.where(
            self.obj_is_pap[None, :], pap_cost,
            torch.where(
                self.obj_is_wb[None, :], wb_cost,
                torch.where(
                    self.obj_is_box[None, :], box_cost,
                    torch.where(self.obj_is_ammo[None, :], ammo_cost, cost),
                ),
            ),
        )
        dyn_prio = torch.where(
            self.obj_is_door[None, :], door_pr,
            torch.where(
                self.obj_is_pap[None, :], pap_pr,
                torch.where(self.obj_is_wb[None, :], wb_pr, torch.where(self.obj_is_box[None, :], box_pr, prio)),
            ),
        )
        return avail, dyn_cost, dyn_prio

    def _select_and_route_best_obj(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Selects the best tactical objective and routes it through the exact 38-node Bunker Nav Graph.
        Returns: (has_obj, best_oidx, wp_x, wp_z, routed_dist, afford_sig, best_prio).
        """
        B = self.B
        dev = self.device
        row_idx = torch.arange(B, device=dev)

        avail, dyn_cost, dyn_prio = self._compute_obj_availability()
        odx = self.obj_x[None, :] - self.px[:, None]
        odz = self.obj_z[None, :] - self.pz[:, None]
        odist = torch.sqrt((odx * odx + odz * odz).clamp(min=1e-8))
        affordable = self.points[:, None] >= dyn_cost

        obj_score = dyn_prio / (1.0 + odist * 0.08)
        obj_score = torch.where(affordable, obj_score * 1.65, obj_score)
        obj_score = obj_score * 1.35
        obj_score = torch.where(affordable & (odist <= 3.15), obj_score * 2.0, obj_score)
        obj_score = torch.where(avail, obj_score, torch.zeros_like(obj_score))

        best_oscore, best_oidx = obj_score.max(dim=1)
        has_obj = best_oscore > 0.0

        tx = self.obj_x[best_oidx]
        tz = self.obj_z[best_oidx]
        direct_dist = odist[row_idx, best_oidx]
        b_aff = affordable[row_idx, best_oidx]
        b_prio = dyn_prio[row_idx, best_oidx]
        is_door_obj = self.obj_kind[best_oidx] == 0

        # Exact 1:1 nav-graph routing matching `routeToTarget()` in `src/ai/bunkerNavGraph.ts`!
        p_zone = self._get_zone_idx(self.px, self.pz)
        dmask = self._door_mask_int()  # [B] in 0..15
        start_node = self._nearest_nav_node_in_zone(self.px, self.pz, p_zone)  # [B]

        # Goal node: for door objectives pick closer approach side; for others use precomputed zone node
        d_sub = self.obj_sub[best_oidx].clamp(0, self.num_doors - 1)
        side_a = self.door_approach_a[d_sub]
        side_b = self.door_approach_b[d_sub]
        dist_a = self.nav_dist[dmask, start_node, side_a]
        dist_b = self.nav_dist[dmask, start_node, side_b]
        door_goal = torch.where(dist_a <= dist_b, side_a, side_b)
        goal_node = torch.where(is_door_obj, door_goal, self.obj_goal_node[best_oidx])

        goal_zone = self.nav_zone[goal_node]
        same_zone = goal_zone == p_zone

        graph_dist = self.nav_dist[dmask, start_node, goal_node]
        hop1 = self.nav_next_hop[dmask, start_node, goal_node].clamp(min=0)

        sx = self.nav_x[start_node]
        sz = self.nav_z[start_node]
        hx = self.nav_x[hop1]
        hz = self.nav_z[hop1]
        d_to_start = torch.sqrt(((sx - self.px) ** 2 + (sz - self.pz) ** 2).clamp(min=1e-8))
        d_to_hop = torch.sqrt(((hx - self.px) ** 2 + (hz - self.pz) ** 2).clamp(min=1e-8))
        seg_len = torch.sqrt(((hx - sx) ** 2 + (hz - sz) ** 2).clamp(min=1e-8))

        advance_hop = (hop1 != start_node) & ((d_to_start <= 2.2) | (d_to_hop <= seg_len + 0.5))
        chosen_id = torch.where(advance_hop, hop1, start_node)

        use_direct = (same_zone & ((direct_dist <= 6.5) | (start_node == goal_node))) | (graph_dist >= 5e5)
        wp_x = torch.where(use_direct, tx, self.nav_x[chosen_id])
        wp_z = torch.where(use_direct, tz, self.nav_z[chosen_id])

        wp_dist = torch.sqrt(((wp_x - self.px) ** 2 + (wp_z - self.pz) ** 2).clamp(min=1e-8))
        rem_graph = self.nav_dist[dmask, chosen_id, goal_node]
        rem_graph = torch.where(rem_graph < 5e5, rem_graph, torch.zeros_like(rem_graph))
        tail_dist = torch.sqrt(((tx - self.nav_x[goal_node]) ** 2 + (tz - self.nav_z[goal_node]) ** 2).clamp(min=1e-8))
        routed_dist = torch.where(use_direct, direct_dist, wp_dist + rem_graph + tail_dist)

        reach = torch.where(is_door_obj, torch.full((B,), 3.15, device=dev), torch.full((B,), 2.85, device=dev))
        afford_sig = torch.where(
            b_aff & (direct_dist <= reach),
            torch.ones(B, device=dev),
            torch.where(b_aff, torch.full((B,), 0.5, device=dev), torch.zeros(B, device=dev)),
        )
        return has_obj, best_oidx, wp_x, wp_z, routed_dist, afford_sig, b_prio

    def get_sensors(self) -> torch.Tensor:
        """Computes exact 64-dim egocentric sensor tensor [B, 64] matching src/ai/Sensors.ts 1:1."""
        B = self.B
        dev = self.device
        row_idx = torch.arange(B, device=dev)
        s = torch.zeros((B, NN_INPUT_SIZE), dtype=torch.float32, device=dev)

        cur_mag_size = self._w_mag_max(self.w_idx, self.w_pap_tier)
        cur_max_res = self._w_res_max(self.w_idx, self.w_pap_tier)

        # Egocentric basis
        sin_y = torch.sin(self.yaw)
        cos_y = torch.cos(self.yaw)
        fwd_x = -sin_y
        fwd_z = -cos_y
        right_x = cos_y
        right_z = -sin_y

        cos_p = torch.cos(self.pitch)
        look_x = fwd_x * cos_p
        look_y = torch.sin(self.pitch)
        look_z = fwd_z * cos_p

        # Bank 0 (0..11): Self vitals, weapon resources & kinesthetics
        s[:, 0] = (self.hp / self.max_hp.clamp(min=1.0)).clamp(0.0, 1.0)
        s[:, 1] = ((self.perks_mask & PERK_BIT["juggernog"]) != 0).float()
        s[:, 2] = (self.stamina / self.max_stamina.clamp(min=1.0)).clamp(0.0, 1.0)
        s[:, 3] = (self.mag / cur_mag_size.clamp(min=1.0)).clamp(0.0, 1.0)
        s[:, 4] = (self.reserve / cur_max_res.clamp(min=1.0)).clamp(0.0, 1.0)
        s[:, 5] = (self.reload_t > 0.0).float()
        s[:, 6] = (self.grenades / 4.0).clamp(0.0, 1.0)
        s[:, 7] = (torch.log1p(self.points.clamp(min=0.0) / 250.0) / POINTS_LOG_DENOM).clamp(0.0, 1.0)
        s[:, 8] = ((self.vx * right_x + self.vz * right_z) / MAX_PLAYER_VEL_NORM).clamp(-1.0, 1.0)
        s[:, 9] = ((self.vx * fwd_x + self.vz * fwd_z) / MAX_PLAYER_VEL_NORM).clamp(-1.0, 1.0)
        s[:, 10] = (self.pitch / MAX_PITCH_NORM).clamp(-1.0, 1.0)
        s[:, 11] = self.stuck_level.clamp(0.0, 1.0)

        # Bank 1 (12..35): Top-3 nearest living zombies x 8 features + fused 3D LOS for Top-3 nearest & Top-3 aligned
        z_dx = self.z_x - self.px[:, None]  # [B, 24]
        z_dz = self.z_z - self.pz[:, None]
        z_dist_sq = z_dx * z_dx + z_dz * z_dz
        z_dist = torch.sqrt(z_dist_sq.clamp(min=1e-8))
        inv_z_dist = torch.where(z_dist > 1e-4, 1.0 / z_dist, torch.zeros_like(z_dist))

        masked_d2 = torch.where(self.z_alive, z_dist_sq, torch.full_like(z_dist_sq, 1e9))
        top3_d2, top3_idx = torch.topk(masked_d2, k=3, dim=1, largest=False)  # [B, 3]
        top3_valid = top3_d2 < 1e8

        # Head alignment candidates across all living zombies in cone
        z_dy = self.z_head_y - PLAYER_EYE_OFFSET
        dist3d_sq = z_dist_sq + z_dy * z_dy
        dist3d = torch.sqrt(dist3d_sq.clamp(min=1e-8))
        proj = z_dx * look_x[:, None] + z_dy * look_y[:, None] + z_dz * look_z[:, None]
        in_cone = self.z_alive & (z_dist <= HEAD_ALIGN_MAX_RANGE) & (proj > 0.0) & ((proj / dist3d) > 0.25)
        perp_sq = (dist3d_sq - proj * proj).clamp(min=0.0)
        sigma = 0.34 + self.z_radius * 0.22
        align_all = torch.where(in_cone, torch.exp(-perp_sq / (sigma * sigma)), torch.zeros_like(perp_sq))
        top3_align_val, top3_align_idx = torch.topk(align_all, k=3, dim=1, largest=True)

        # Fused 6-ray 3D LOS check: [Top-3 nearest | Top-3 best-aligned]
        los_idx = torch.cat([top3_idx, top3_align_idx], dim=1)  # [B, 6]
        los_tx = torch.gather(self.z_x, 1, los_idx)
        los_ty = torch.gather(self.z_head_y, 1, los_idx)
        los_tz = torch.gather(self.z_z, 1, los_idx)
        los_flags = self._has_head_los_3d(los_tx, los_ty, los_tz)  # [B, 6]
        top3_los = los_flags[:, :3] & top3_valid
        align_los = los_flags[:, 3:]

        best_head_align = torch.where(align_los, top3_align_val, torch.zeros_like(top3_align_val)).max(dim=1).values.clamp(0.0, 1.0)
        self.last_best_head_align = best_head_align
        self.last_z1_los = top3_los[:, 0].float()

        # Fill Top-3 zombie features (12..35)
        t_dx = torch.gather(z_dx, 1, top3_idx)
        t_dz = torch.gather(z_dz, 1, top3_idx)
        t_dist = torch.sqrt(top3_d2.clamp(min=1e-8))
        inv_t = torch.where(t_dist > 1e-4, 1.0 / t_dist, torch.zeros_like(t_dist))
        t_right = ((t_dx * right_x[:, None] + t_dz * right_z[:, None]) * inv_t).clamp(-1.0, 1.0)
        t_fwd = ((t_dx * fwd_x[:, None] + t_dz * fwd_z[:, None]) * inv_t).clamp(-1.0, 1.0)
        t_yaw_err = (torch.atan2(-t_right, t_fwd) / math.pi).clamp(-1.0, 1.0)

        t_head_y = torch.gather(self.z_head_y, 1, top3_idx)
        t_target_pitch = torch.atan2(t_head_y - PLAYER_EYE_OFFSET, t_dist.clamp(min=0.25))
        t_pitch_err = (t_target_pitch - self.pitch[:, None]).clamp(-1.0, 1.0)

        t_spd = (torch.gather(self.z_speed, 1, top3_idx) / MAX_ZOMBIE_SPEED_NORM).clamp(0.0, 1.0)
        t_zvx = torch.gather(self.z_vx, 1, top3_idx)
        t_zvz = torch.gather(self.z_vz, 1, top3_idx)
        rel_vx = t_zvx - self.vx[:, None]
        rel_vz = t_zvz - self.vz[:, None]
        t_closing = torch.where(
            t_dist > 0.1,
            (-((rel_vx * t_dx + rel_vz * t_dz) / t_dist.clamp(min=0.1)) / MAX_CLOSING_VEL_NORM).clamp(-1.0, 1.0),
            torch.zeros_like(t_dist),
        )

        # Vectorized packing of Top-3 zombie features (12..35) in one op!
        f_dist = torch.where(top3_valid, (t_dist / NEAR_ZOMBIE_MAX_RANGE).clamp(0.0, 1.0), 1.0)
        f_right = torch.where(top3_valid, t_right, 0.0)
        f_fwd = torch.where(top3_valid, t_fwd, 0.0)
        f_yerr = torch.where(top3_valid, t_yaw_err, 0.0)
        f_perr = torch.where(top3_valid, t_pitch_err, 0.0)
        f_los = top3_los.float()
        f_spd = torch.where(top3_valid, t_spd, 0.0)
        f_cls = torch.where(top3_valid, t_closing, 0.0)
        s[:, 12:36] = torch.stack([f_dist, f_right, f_fwd, f_yerr, f_perr, f_los, f_spd, f_cls], dim=2).reshape(B, 24)

        # Bank 2 (36..43): Horde context & progression status
        s[:, 36] = best_head_align
        s[:, 37] = ((self.z_alive & (z_dist_sq <= 16.0)).float().sum(dim=1) / 5.0).clamp(0.0, 1.0)
        s[:, 38] = ((self.z_alive & (z_dist_sq <= 81.0)).float().sum(dim=1) / 10.0).clamp(0.0, 1.0)

        in_rep = self.z_alive & (z_dist_sq <= THREAT_REPULSION_MAX_RANGE * THREAT_REPULSION_MAX_RANGE)
        local_r = (z_dx * right_x[:, None] + z_dz * right_z[:, None]) * inv_z_dist
        local_f = (z_dx * fwd_x[:, None] + z_dz * fwd_z[:, None]) * inv_z_dist
        w_rep = torch.where(in_rep, 1.0 / (z_dist_sq + 0.6), torch.zeros_like(z_dist_sq))
        rep_r = -(local_r * w_rep).sum(dim=1)
        rep_f = -(local_f * w_rep).sum(dim=1)
        rep_mag = torch.sqrt(rep_r * rep_r + rep_f * rep_f + 1e-12)
        rep_scale = torch.where(rep_mag > 1e-5, torch.tanh(rep_mag * 1.4) / rep_mag, torch.zeros_like(rep_mag))
        s[:, 39] = (rep_r * rep_scale).clamp(-1.0, 1.0)
        s[:, 40] = (rep_f * rep_scale).clamp(-1.0, 1.0)

        s[:, 41] = self.power_on.float()
        s[:, 42] = (self.w_quality[self.w_idx] + (self.w_pap_tier > 0).float() * 0.25).clamp(0.0, 1.0)
        s[:, 43] = ((self.w2_idx >= 0) & ((self.w2_mag + self.w2_res) > 0.0)).float()

        # Bank 3 (44..55): 12-ray egocentric Lidar
        lidar12 = self._cast_lidar_12(fwd_x, fwd_z, right_x, right_z)
        s[:, 44:56] = lidar12
        self.last_lidar_open = (lidar12 > 0.22).float().sum(dim=1)

        # Bank 4 (56..60): Path-routed objective bearing via Bunker Nav Graph
        has_obj, best_oidx, wp_x, wp_z, routed_dist, afford_sig, b_prio = self._select_and_route_best_obj()
        wdx = wp_x - self.px
        wdz = wp_z - self.pz
        wp_d = torch.sqrt((wdx * wdx + wdz * wdz).clamp(min=1e-8))
        inv_wp = torch.where(wp_d > 1e-4, 1.0 / wp_d, torch.zeros_like(wp_d))

        s[:, 56] = torch.where(has_obj, (routed_dist / OBJ_MAX_RANGE).clamp(0.0, 1.0), torch.ones(B, device=dev))
        s[:, 57] = torch.where(has_obj, ((wdx * right_x + wdz * right_z) * inv_wp).clamp(-1.0, 1.0), torch.zeros(B, device=dev))
        s[:, 58] = torch.where(has_obj, ((wdx * fwd_x + wdz * fwd_z) * inv_wp).clamp(-1.0, 1.0), torch.zeros(B, device=dev))
        s[:, 59] = torch.where(has_obj, afford_sig, torch.zeros(B, device=dev))
        s[:, 60] = torch.where(has_obj, b_prio.clamp(0.0, 1.0), torch.zeros(B, device=dev))

        # Store latest routed dist & target for potential-based progress shaping
        self._cur_obj_has = has_obj
        self._cur_obj_idx = best_oidx
        self._cur_obj_dist = routed_dist
        self._cur_obj_aff = afford_sig >= 0.5
        self._cur_obj_prio = b_prio

        # Bank 4 (61..63): Nearest Power-Up drop
        pdx = self.pu_x - self.px[:, None]
        pdz = self.pu_z - self.pz[:, None]
        pd2 = torch.where(self.pu_active, pdx * pdx + pdz * pdz, torch.full_like(pdx, 1e9))
        p_near_d2, p_idx = pd2.min(dim=1)
        has_pu = p_near_d2 < 1e8
        np_dx = pdx[row_idx, p_idx]
        np_dz = pdz[row_idx, p_idx]
        np_d = torch.sqrt(p_near_d2.clamp(min=1e-8))
        inv_np = torch.where(np_d > 1e-4, 1.0 / np_d, torch.zeros_like(np_d))

        s[:, 61] = torch.where(has_pu, (np_d / DROP_MAX_RANGE).clamp(0.0, 1.0), torch.ones(B, device=dev))
        s[:, 62] = torch.where(has_pu, ((np_dx * right_x + np_dz * right_z) * inv_np).clamp(-1.0, 1.0), torch.zeros(B, device=dev))
        s[:, 63] = torch.where(has_pu, ((np_dx * fwd_x + np_dz * fwd_z) * inv_np).clamp(-1.0, 1.0), torch.zeros(B, device=dev))

        return s

    def get_privileged_state(self) -> torch.Tensor:
        """16-dim privileged state vector for the Asymmetric PPO Value Critic (discarded on export)."""
        B = self.B
        dev = self.device
        p = torch.zeros((B, CRITIC_PRIVILEGED_SIZE), dtype=torch.float32, device=dev)
        alive_cnt = self.z_alive.float().sum(dim=1)
        rem_wave = alive_cnt + self.z_to_spawn.float()
        tot_z_hp = (self.z_hp * self.z_alive.float()).sum(dim=1)
        p[:, 0] = (self.round_num.float() / 20.0).clamp(0.0, 2.0)
        p[:, 1] = alive_cnt / float(MAX_ZOMBIES)
        p[:, 2] = (rem_wave / 60.0).clamp(0.0, 1.5)
        p[:, 3] = torch.log1p(tot_z_hp.clamp(min=0.0) / 500.0) / 6.0
        p[:, 4] = self.zones_unlocked.float().sum(dim=1) / float(NUM_ZONES)
        p[:, 5] = self.doors_open.float().sum(dim=1) / float(self.num_doors)
        p[:, 6] = self.perks_bought_cnt / 8.0
        p[:, 7] = self.w_pap_tier.float() / 3.0
        p[:, 8] = self.best_weapon_tier
        p[:, 9] = ((self.round_num >= 5) & ((self.round_num % 5) == 0)).float()
        p[:, 10] = (self.z_alive & (self.z_is_brute | (self.z_is_boss > 0))).any(dim=1).float()
        p[:, 11] = (self.armor / MAX_PLAYER_ARMOR).clamp(0.0, 1.0)
        p[:, 12] = (self.pap_state == 2).float()
        p[:, 13] = (self.insta_kill_t > 0.0).float()
        p[:, 14] = float(self.stage) / 3.0
        p[:, 15] = (self.ep_steps.float() / max(1.0, float(self.max_episode_steps))).clamp(0.0, 1.0)
        return p

    # ========================================================================
    # Batched Sliding Collisions (Player & Zombies)
    # ========================================================================

    def _slide_resolve_player(self, x: torch.Tensor, z: torch.Tensor, dx: torch.Tensor, dz: torch.Tensor, radius: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        active_col = self._active_walk_mask()  # [B, C]
        r = radius

        cand_x = x + dx
        hit_x = (
            active_col
            & ((cand_x[:, None] + r) > self.wcol_min_x[None, :])
            & ((cand_x[:, None] - r) < self.wcol_max_x[None, :])
            & ((z[:, None] + r) > self.wcol_min_z[None, :])
            & ((z[:, None] - r) < self.wcol_max_z[None, :])
        )
        blocked_x = hit_x.any(dim=1)
        nx = torch.where(blocked_x, x, cand_x).clamp(-39.4, 25.4)

        cand_z = z + dz
        hit_z = (
            active_col
            & ((nx[:, None] + r) > self.wcol_min_x[None, :])
            & ((nx[:, None] - r) < self.wcol_max_x[None, :])
            & ((cand_z[:, None] + r) > self.wcol_min_z[None, :])
            & ((cand_z[:, None] - r) < self.wcol_max_z[None, :])
        )
        blocked_z = hit_z.any(dim=1)
        nz = torch.where(blocked_z, z, cand_z).clamp(-45.4, 21.4)

        return nx, nz, (blocked_x | blocked_z)

    def _slide_resolve_zombies(self, zx: torch.Tensor, zz: torch.Tensor, dx: torch.Tensor, dz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Batched separate-axis AABB collision for all [B, MAX_ZOMBIES] zombies simultaneously!"""
        active_col = self._active_walk_mask()[:, None, :]  # [B, 1, C]
        r = self.z_radius[:, :, None]  # [B, Z, 1]

        cand_x = zx + dx
        hit_x = (
            active_col
            & ((cand_x[:, :, None] + r) > self.wcol_min_x[None, None, :])
            & ((cand_x[:, :, None] - r) < self.wcol_max_x[None, None, :])
            & ((zz[:, :, None] + r) > self.wcol_min_z[None, None, :])
            & ((zz[:, :, None] - r) < self.wcol_max_z[None, None, :])
        )
        nx = torch.where(hit_x.any(dim=2), zx, cand_x).clamp(-39.4, 25.4)

        cand_z = zz + dz
        hit_z = (
            active_col
            & ((nx[:, :, None] + r) > self.wcol_min_x[None, None, :])
            & ((nx[:, :, None] - r) < self.wcol_max_x[None, None, :])
            & ((cand_z[:, :, None] + r) > self.wcol_min_z[None, None, :])
            & ((cand_z[:, :, None] - r) < self.wcol_max_z[None, None, :])
        )
        nz = torch.where(hit_z.any(dim=2), zz, cand_z).clamp(-45.4, 21.4)
        return nx, nz

    # ========================================================================
    # Main Simulation Step (20 Hz, Exact Sim Fidelity + Anti-Hack Rewards)
    # ========================================================================

    def step(self, outputs: torch.Tensor, auto_reset: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = self.B
        dev = self.device
        dt = self.dt
        row_idx = torch.arange(B, device=dev)

        alive_env = ~self.done
        alive_f = alive_env.float()
        reward = torch.zeros(B, dtype=torch.float32, device=dev)

        # Decode actions (clean 0.5 Bernoulli thresholds matching Sensors.ts 1:1!)
        move_fwd = outputs[:, 0].clamp(-1.0, 1.0)
        move_str = outputs[:, 1].clamp(-1.0, 1.0)
        turn_yaw_raw = outputs[:, 2].clamp(-1.0, 1.0)
        aim_pitch_raw = outputs[:, 3].clamp(-1.0, 1.0)
        turn_yaw = turn_yaw_raw * MAX_TURN_YAW_RATE
        aim_pitch = aim_pitch_raw * MAX_AIM_PITCH_RATE

        wants_sprint = outputs[:, 4] > 0.5
        wants_fire = outputs[:, 5] > 0.5
        wants_ads = outputs[:, 6] > 0.5
        wants_reload = outputs[:, 7] > 0.5
        wants_knife = outputs[:, 8] > 0.5
        wants_interact = outputs[:, 9] > 0.5
        wants_grenade = outputs[:, 10] > 0.5
        wants_switch = outputs[:, 11] > 0.5

        # 1. Camera Look & Vestibular Horizon Stabilization (matches PlayerController.ts 1:1)
        self.yaw = torch.where(alive_env, self.yaw + turn_yaw * dt, self.yaw)
        # Keep yaw wrapped in [-pi, pi]
        self.yaw = torch.atan2(torch.sin(self.yaw), torch.cos(self.yaw))
        self.pitch = torch.where(
            alive_env,
            (self.pitch + (aim_pitch - self.pitch * AI_PITCH_DAMPING) * dt).clamp(-0.85, 0.65),
            self.pitch,
        )

        # 2. Timers, Machine State Machines & Health Regeneration
        self.ep_steps = self.ep_steps + alive_env.long()
        self.survival_t = self.survival_t + alive_f * dt
        self.fire_cd = (self.fire_cd - dt).clamp(min=0.0)
        self.knife_cd = (self.knife_cd - dt).clamp(min=0.0)
        self.interact_cd = (self.interact_cd - dt).clamp(min=0.0)
        self.grenade_cd = (self.grenade_cd - dt).clamp(min=0.0)
        self.switch_cd = (self.switch_cd - dt).clamp(min=0.0)
        self.insta_kill_t = (self.insta_kill_t - dt).clamp(min=0.0)
        self.double_pts_t = (self.double_pts_t - dt).clamp(min=0.0)
        self.dmg_cd = self.dmg_cd + dt

        # Mystery Box 3.2s roll -> 10s ready -> idle
        self.box_timer = (self.box_timer - dt).clamp(min=0.0)
        box_fin_roll = alive_env & (self.box_state == 1) & (self.box_timer <= 0.0)
        self.box_state = torch.where(box_fin_roll, torch.full_like(self.box_state, 2), self.box_state)
        self.box_timer = torch.where(box_fin_roll, torch.full_like(self.box_timer, 10.0), self.box_timer)
        box_expire = alive_env & (self.box_state == 2) & (self.box_timer <= 0.0)
        self.box_state = torch.where(box_expire, torch.zeros_like(self.box_state), self.box_state)

        # Pack-a-Punch 3.2s upgrade -> 14s ready -> idle
        self.pap_timer = (self.pap_timer - dt).clamp(min=0.0)
        pap_fin_upg = alive_env & (self.pap_state == 1) & (self.pap_timer <= 0.0)
        self.pap_state = torch.where(pap_fin_upg, torch.full_like(self.pap_state, 2), self.pap_state)
        self.pap_timer = torch.where(pap_fin_upg, torch.full_like(self.pap_timer, 14.0), self.pap_timer)
        pap_expire = alive_env & (self.pap_state == 2) & (self.pap_timer <= 0.0)
        self.pap_state = torch.where(pap_expire, torch.zeros_like(self.pap_state), self.pap_state)

        has_qr_regen = (self.perks_mask & PERK_BIT["quick_revive"]) != 0
        regen_delay = torch.where(has_qr_regen, torch.full_like(self.dmg_cd, 2.0), torch.full_like(self.dmg_cd, HEALTH_REGEN_DELAY))
        regen_ok = alive_env & (self.dmg_cd >= regen_delay) & (self.hp < self.max_hp)
        self.hp = torch.where(regen_ok, (self.hp + self.max_hp * 0.48 * dt).clamp(max=self.max_hp), self.hp)

        # 3. Movement, Sprint Stamina & Sliding AABB Collisions (matches PlayerController.ts 1:1)
        has_stamin = (self.perks_mask & PERK_BIT["stamin_up"]) != 0
        sprinting = alive_env & wants_sprint & (~wants_ads) & (move_fwd > 0.2) & (~self.sprint_exhausted) & (self.stamina > 0.01)
        self.sprint_regen_delay = torch.where(sprinting, torch.full_like(self.sprint_regen_delay, 0.55), (self.sprint_regen_delay - dt).clamp(min=0.0))
        can_regen_stam = (~sprinting) & (self.sprint_regen_delay <= 0.0)
        self.stamina = torch.where(
            sprinting,
            (self.stamina - 24.0 * dt).clamp(min=0.0),
            torch.where(can_regen_stam, (self.stamina + torch.where(has_stamin, 36.0, 26.0) * dt).clamp(max=self.max_stamina), self.stamina),
        )
        self.sprint_exhausted = torch.where(self.stamina <= 0.01, torch.ones_like(self.sprint_exhausted), self.sprint_exhausted)
        self.sprint_exhausted = torch.where(self.stamina >= 20.0, torch.zeros_like(self.sprint_exhausted), self.sprint_exhausted)

        w_mult = self.w_move[self.w_idx]
        speed = BASE_WALK_SPEED * w_mult * torch.where(has_stamin, 1.18, 1.0)
        speed = torch.where(sprinting, speed * SPRINT_MULT, torch.where(wants_ads, speed * ADS_MULT, speed))

        sin_y = torch.sin(self.yaw)
        cos_y = torch.cos(self.yaw)
        fwd_x, fwd_z = -sin_y, -cos_y
        right_x, right_z = cos_y, -sin_y

        wish_x = fwd_x * move_fwd + right_x * move_str
        wish_z = fwd_z * move_fwd + right_z * move_str
        wish_mag = torch.sqrt(wish_x * wish_x + wish_z * wish_z + 1e-8)
        has_move = (move_fwd.abs() > 0.05) | (move_str.abs() > 0.05)
        tx = torch.where(has_move, (wish_x / wish_mag.clamp(min=1e-4)) * speed, torch.zeros_like(wish_x))
        tz = torch.where(has_move, (wish_z / wish_mag.clamp(min=1e-4)) * speed, torch.zeros_like(wish_z))

        resp = torch.where(has_move, torch.full((B,), 18.0, device=dev), torch.full((B,), 15.0, device=dev))
        blend = 1.0 - torch.exp(-resp * dt)
        self.vx = torch.where(alive_env, self.vx + (tx - self.vx) * blend, torch.zeros_like(self.vx))
        self.vz = torch.where(alive_env, self.vz + (tz - self.vz) * blend, torch.zeros_like(self.vz))

        old_px, old_pz = self.px.clone(), self.pz.clone()
        nx, nz, blocked = self._slide_resolve_player(self.px, self.pz, self.vx * dt, self.vz * dt, PLAYER_RADIUS)
        self.px = torch.where(alive_env, nx, self.px)
        self.pz = torch.where(alive_env, nz, self.pz)

        # Exact 20 Hz stuck detector (matches GameEngine.ts & HeadlessSim.ts 1:1)
        disp = torch.sqrt(((self.px - old_px) ** 2 + (self.pz - old_pz) ** 2).clamp(min=1e-12))
        cmd_mag = torch.sqrt(move_fwd * move_fwd + move_str * move_str)
        is_stuck_now = alive_env & (cmd_mag > 0.25) & ((disp / dt) < 0.8)
        self.stuck_level = torch.where(
            is_stuck_now,
            (self.stuck_level + dt * 1.2).clamp(max=1.0),
            (self.stuck_level - dt * 2.5).clamp(min=0.0),
        )
        self.prev_cmd_mag = cmd_mag

        moving = alive_env & (wish_mag > 0.15)
        self.nav_move_ticks += moving.float()
        self.nav_clean_ticks += (moving & (~blocked)).float()

        # Anti-wall-humping / stuck penalty
        reward -= (alive_env & (self.stuck_level > 0.30)).float() * 0.08
        reward -= (moving & blocked).float() * 0.025

        # 4. Weapon Switch (anti-reload-cancel-hack: penalize cancelling active reload or switching into empty gun!)
        do_switch = alive_env & wants_switch & (self.switch_cd <= 0.0) & (self.w2_idx >= 0)
        if do_switch.any():
            canceled_reload = do_switch & (self.reload_t > 0.0)
            switched_to_empty = do_switch & (self.w2_mag <= 0.0)
            old_i, old_pt, old_m, old_r = self.w_idx.clone(), self.w_pap_tier.clone(), self.mag.clone(), self.reserve.clone()
            self.w_idx = torch.where(do_switch, self.w2_idx, self.w_idx)
            self.w_pap_tier = torch.where(do_switch, self.w2_pap_tier, self.w_pap_tier)
            self.mag = torch.where(do_switch, self.w2_mag, self.mag)
            self.reserve = torch.where(do_switch, self.w2_res, self.reserve)
            self.w2_idx = torch.where(do_switch, old_i, self.w2_idx)
            self.w2_pap_tier = torch.where(do_switch, old_pt, self.w2_pap_tier)
            self.w2_mag = torch.where(do_switch, old_m, self.w2_mag)
            self.w2_res = torch.where(do_switch, old_r, self.w2_res)
            self.reload_t = torch.where(do_switch, torch.zeros_like(self.reload_t), self.reload_t)
            self.reload_start_safe = torch.where(do_switch, torch.zeros_like(self.reload_start_safe), self.reload_start_safe)
            self.reload_start_low = torch.where(do_switch, torch.zeros_like(self.reload_start_low), self.reload_start_low)
            self.switch_cd = torch.where(do_switch, torch.full_like(self.switch_cd, 0.55), self.switch_cd)
            reward -= canceled_reload.float() * 0.90
            reward -= switched_to_empty.float() * 0.35
            reward -= (do_switch & (old_m > 0.0)).float() * 0.12

        # 5. Reloading (Speed Cola 2x reload speed; reward ONLY on reload COMPLETION, never start!)
        cur_mag_max = self._w_mag_max(self.w_idx, self.w_pap_tier)
        has_speed = (self.perks_mask & PERK_BIT["speed_cola"]) != 0
        was_reloading = self.reload_t > 0.0
        self.reload_t = (self.reload_t - dt).clamp(min=0.0)
        fin_reload = alive_env & was_reloading & (self.reload_t <= 0.0)
        if fin_reload.any():
            need = (cur_mag_max - self.mag).clamp(min=0.0)
            take = torch.minimum(need, self.reserve)
            self.mag = torch.where(fin_reload, self.mag + take, self.mag)
            self.reserve = torch.where(fin_reload, self.reserve - take, self.reserve)
            self.total_reloads += fin_reload.float()
            self.safe_reloads += (fin_reload & self.reload_start_safe).float()
            reward += (fin_reload & self.reload_start_low & self.reload_start_safe).float() * 0.70
            reward += (fin_reload & self.reload_start_low & (~self.reload_start_safe)).float() * 0.25
            self.reload_start_safe = torch.where(fin_reload, torch.zeros_like(self.reload_start_safe), self.reload_start_safe)
            self.reload_start_low = torch.where(fin_reload, torch.zeros_like(self.reload_start_low), self.reload_start_low)

        z_dx = self.z_x - self.px[:, None]
        z_dz = self.z_z - self.pz[:, None]
        z_d2 = torch.where(self.z_alive, z_dx * z_dx + z_dz * z_dz, torch.full_like(z_dx, 1e9))
        near_d = torch.sqrt(z_d2.min(dim=1).values.clamp(min=1e-8))

        manual_reload = wants_reload & (self.mag < cur_mag_max)
        auto_reload = wants_fire & (self.mag <= 0.0)
        start_reload = alive_env & (self.reload_t <= 0.0) & (self.reserve > 0.0) & (manual_reload | auto_reload)
        if start_reload.any():
            r_dur = self.w_reload[self.w_idx] * torch.where(has_speed, 0.5, 1.0)
            self.reload_t = torch.where(start_reload, r_dur, self.reload_t)
            is_safe_r = start_reload & (near_d > 2.8)
            mag_frac = self.mag / cur_mag_max.clamp(min=1.0)
            self.reload_start_safe = torch.where(start_reload, is_safe_r, self.reload_start_safe)
            self.reload_start_low = torch.where(start_reload, mag_frac < 0.40, self.reload_start_low)
            # Zero reward on start (anti-farm!); penalize panic or near-full reload spam
            reward -= (start_reload & (near_d < 2.0) & (self.mag > 0.0)).float() * 0.25
            reward -= (start_reload & (mag_frac > 0.70)).float() * 0.30

        # Mild nudge against sitting on an empty magazine when reserve ammo is available and not reloading
        idle_empty = alive_env & (self.mag <= 0.0) & (self.reserve > 0.0) & (self.reload_t <= 0.0)
        reward -= idle_empty.float() * 0.06

        # 6. Firing with EXPLICIT 3D WALL-OCCLUDED RAYCAST + 3-Tier PaP + Deadshot/PhD/Mule + Wunderwaffe Chain!
        pts_mult = torch.where(self.double_pts_t > 0.0, 2.0, 1.0)
        insta = self.insta_kill_t > 0.0
        has_dt2 = (self.perks_mask & PERK_BIT["double_tap"]) != 0
        has_dsh = (self.perks_mask & PERK_BIT["deadshot"]) != 0
        has_phd = (self.perks_mask & PERK_BIT["phd_slider"]) != 0
        has_mule = (self.perks_mask & PERK_BIT["mule_kick"]) != 0
        do_fire = alive_env & wants_fire & (self.fire_cd <= 0.0) & (self.reload_t <= 0.0) & (self.mag >= 1.0)
        if do_fire.any():
            rpm = self._w_rpm_val(self.w_idx, self.w_pap_tier) * torch.where(has_dt2, 1.33, 1.0)
            self.fire_cd = torch.where(do_fire, 60.0 / rpm.clamp(min=30.0), self.fire_cd)
            self.mag = torch.where(do_fire, (self.mag - 1.0).clamp(min=0.0), self.mag)
            self.shots_fired += do_fire.float()

            # Weapon spread jitter (ADS tighter than hipfire; Deadshot Daiquiri -40% spread & recoil!)
            dsh_ctrl = torch.where(has_dsh, 0.60, 1.0)
            spread = torch.where(wants_ads, self.w_ads_spread[self.w_idx], self.w_hip_spread[self.w_idx]) * dsh_ctrl
            sp_yaw = torch.randn(B, device=dev) * spread * 0.55
            sp_pit = torch.randn(B, device=dev) * spread * 0.55
            eff_yaw = self.yaw + sp_yaw
            eff_pit = (self.pitch + sp_pit).clamp(-1.4, 1.4)

            cos_ep = torch.cos(eff_pit)
            lx = -torch.sin(eff_yaw) * cos_ep
            ly = torch.sin(eff_pit)
            lz = -torch.cos(eff_yaw) * cos_ep

            # Apply authentic permanent recoil climb (PlayerController.applyRecoil: +recoilPitch * 0.18 * Deadshot)
            self.pitch = torch.where(
                do_fire,
                (self.pitch + self.w_recoil_p[self.w_idx] * 0.18 * dsh_ctrl).clamp(-0.85, 0.65),
                self.pitch,
            )

            # 3D wall distance along exact bullet ray! Bullets NEVER pierce walls/doors!
            w_rng = self.w_range[self.w_idx]
            wall_t = self._raycast_3d_walls(
                self.px[:, None],
                torch.full((B, 1), PLAYER_EYE_OFFSET, dtype=torch.float32, device=dev),
                self.pz[:, None],
                lx[:, None],
                ly[:, None],
                lz[:, None],
                w_rng[:, None],
            ).squeeze(1)  # [B]

            z_dy_head = self.z_head_y - PLAYER_EYE_OFFSET
            z_dy_body = self.z_head_y * 0.62 - PLAYER_EYE_OFFSET

            proj_h = z_dx * lx[:, None] + z_dy_head * ly[:, None] + z_dz * lz[:, None]
            proj_b = z_dx * lx[:, None] + z_dy_body * ly[:, None] + z_dz * lz[:, None]
            d3_h = z_dx * z_dx + z_dz * z_dz + z_dy_head * z_dy_head
            d3_b = z_dx * z_dx + z_dz * z_dz + z_dy_body * z_dy_body
            perp_h = torch.sqrt((d3_h - proj_h * proj_h).clamp(min=0.0))
            perp_b = torch.sqrt((d3_b - proj_b * proj_b).clamp(min=0.0))

            # Exact hitbox radii matching ZombieManager.ts (boss weakpoint head radius slightly larger!)
            is_shotgun = (self.w_pellets[self.w_idx] > 1.0)[:, None]
            is_thunder = self.w_is_thunder[self.w_idx]
            base_head_r = torch.where(
                self.z_is_boss > 0,
                torch.full_like(perp_h, 0.42),
                torch.where(self.z_is_brute, torch.full_like(perp_h, 0.34), torch.full_like(perp_h, 0.26)),
            )
            head_rad = torch.where(is_shotgun, base_head_r + 0.12, base_head_r)
            body_rad = torch.where(is_shotgun, self.z_radius + 0.24, self.z_radius + 0.04)

            # STRICT WALL OCCLUSION: proj MUST be < wall_t!
            wall_lim = wall_t[:, None]
            hit_head = self.z_alive & (proj_h > 0.05) & (proj_h < wall_lim) & (perp_h <= head_rad)
            hit_body = self.z_alive & (proj_b > 0.05) & (proj_b < wall_lim) & (perp_b <= body_rad)

            # Thundergun wide cone blast (still blocked by walls via wall_lim)
            if is_thunder.any():
                cos_cone = proj_b / torch.sqrt(d3_b.clamp(min=1e-6))
                thunder_hit = is_thunder[:, None] & self.z_alive & (proj_b > 0.05) & (proj_b < wall_lim) & (cos_cone > 0.88)
                hit_body = hit_body | thunder_hit

            any_hit = (hit_head | hit_body) & do_fire[:, None]

            # Penetration support (standard=1, PaP I/II/III=2..5, sniper=4..8, Thundergun=24)
            hit_order = torch.where(any_hit, proj_b, torch.full_like(proj_b, 1e9))
            best_d, best_z = hit_order.min(dim=1)
            did_hit = do_fire & (best_d < 1e8)

            pen = self._w_pen_val(self.w_idx, self.w_pap_tier)
            top_d, top_z = torch.topk(hit_order, k=3, dim=1, largest=False)  # [B, 3]
            pen_ranks = torch.arange(3, device=dev)[None, :]
            valid_top = (top_d < 1e8) & (pen_ranks < pen[:, None])

            base_dmg = self._w_damage(self.w_idx, self.w_pap_tier)
            base_dmg = base_dmg * torch.where(has_dt2 & (~is_thunder), 2.0, 1.0)
            pellet_factor = torch.where(
                self.w_pellets[self.w_idx] > 1.0,
                (self.w_pellets[self.w_idx] * (1.0 - (best_d / 18.0).clamp(0.0, 0.7))).clamp(min=1.0),
                torch.ones(B, device=dev),
            )

            z_hit_mask = torch.zeros_like(self.z_alive)
            z_hs_mask = torch.zeros_like(self.z_alive)
            if is_thunder.any():
                z_hit_mask = torch.where(is_thunder[:, None], any_hit, z_hit_mask)
            for k in range(3):
                zk = top_z[:, k]
                vk = valid_top[:, k] & (~is_thunder)
                z_hit_mask[row_idx, zk] = z_hit_mask[row_idx, zk] | vk
                z_hs_mask[row_idx, zk] = z_hs_mask[row_idx, zk] | (vk & hit_head[row_idx, zk])

            # Deadshot Daiquiri: +35% headshot & boss weakpoint damage!
            hs_mult = self.w_hs_mult[self.w_idx] * torch.where(has_dsh, 1.35, 1.0)
            dmg_per_z = base_dmg[:, None] * pellet_factor[:, None] * torch.where(z_hs_mask, hs_mult[:, None], torch.ones_like(z_dx))

            # Wunderwaffe DG-2 Chain Lightning (arcs to nearby living zombies within 5.5m!)
            chain_lim = torch.where(self.w_pap_tier > 0, self.w_pap_chain[self.w_idx] + (self.w_pap_tier - 1).clamp(min=0) * 2, self.w_chain[self.w_idx])
            has_chain = did_hit & (chain_lim > 0)
            if has_chain.any():
                cx_t = self.z_x[row_idx, best_z][:, None]
                cz_t = self.z_z[row_idx, best_z][:, None]
                cd2 = (self.z_x - cx_t) ** 2 + (self.z_z - cz_t) ** 2
                in_chain = has_chain[:, None] & self.z_alive & (cd2 <= 5.5 * 5.5)
                dmg_per_z = torch.where(in_chain, torch.maximum(dmg_per_z, base_dmg[:, None]), dmg_per_z)
                z_hit_mask = z_hit_mask | in_chain

            # Insta-Kill (never insta-kills full-HP Panzer/Tesla bosses; deals heavy bonus instead!)
            is_boss_col = self.z_is_boss > 0
            dmg_per_z = torch.where(insta[:, None] & (~is_boss_col), torch.full_like(dmg_per_z, 99999.0), dmg_per_z)

            # Explosive splash for Ray Gun / PaP M1911 (PhD Slider grants self-explosive immunity!)
            sp_rad = torch.where(self.w_pap_tier > 0, self.w_pap_splash_r[self.w_idx], self.w_splash_r[self.w_idx])
            sp_dmg = self._w_splash_dmg(self.w_idx, self.w_pap_tier)
            has_splash = do_fire & (sp_rad > 0.1)
            if has_splash.any():
                imp_t = torch.where(did_hit, best_d, wall_t)
                imp_x = self.px + lx * imp_t
                imp_z = self.pz + lz * imp_t
                sd2 = (self.z_x - imp_x[:, None]) ** 2 + (self.z_z - imp_z[:, None]) ** 2
                in_sp = has_splash[:, None] & self.z_alive & (sd2 <= (sp_rad[:, None] ** 2))
                sp_fall = (1.0 - torch.sqrt(sd2.clamp(min=0.0)) / sp_rad[:, None].clamp(min=0.5)).clamp(min=0.25)
                dmg_per_z = torch.where(in_sp, dmg_per_z + sp_dmg[:, None] * sp_fall, dmg_per_z)
                z_hit_mask = z_hit_mask | in_sp
                did_hit = did_hit | in_sp.any(dim=1)
                self_sp_d = torch.sqrt(((imp_x - self.px) ** 2 + (imp_z - self.pz) ** 2).clamp(min=1e-8))
                self_hurt = has_splash & (~has_phd) & (self_sp_d < 2.1)
                self.hp = torch.where(self_hurt, (self.hp - (1.0 - self_sp_d / 2.1) * 20.0).clamp(min=1.0), self.hp)

            prev_alive = self.z_alive.clone()
            self.z_hp = torch.where(z_hit_mask, self.z_hp - dmg_per_z, self.z_hp)
            killed_mask = prev_alive & z_hit_mask & (self.z_hp <= 0.0)
            self.z_alive = self.z_alive & (~killed_mask)

            kill_cnt = killed_mask.float().sum(dim=1)
            hs_kill_cnt = (killed_mask & z_hs_mask).float().sum(dim=1)
            boss_kill_cnt = (killed_mask & is_boss_col).float().sum(dim=1)
            body_kill_cnt = kill_cnt - hs_kill_cnt
            nonfatal_hits = (z_hit_mask & (~killed_mask)).float().sum(dim=1)
            hs_hit_any = (z_hit_mask & z_hs_mask).any(dim=1)

            pts_gain = (nonfatal_hits * 10.0 + body_kill_cnt * 60.0 + hs_kill_cnt * 100.0 + boss_kill_cnt * 1000.0) * pts_mult
            self.points += pts_gain
            self.total_points += pts_gain
            self.shots_hit += did_hit.float()
            self.kills += kill_cnt
            self.headshots += hs_kill_cnt
            self.boss_kills += boss_kill_cnt

            # Mule Kick: 20% chance on kill to recover ammo!
            mule_proc = has_mule & (kill_cnt > 0.0) & (torch.rand(B, device=dev) < 0.20)
            if mule_proc.any():
                max_r_now = self._w_res_max(self.w_idx, self.w_pap_tier)
                self.reserve = torch.where(mule_proc, (self.reserve + (cur_mag_max * 0.25).clamp(min=2.0)).clamp(max=max_r_now), self.reserve)

            # Track & strongly penalize shooting walls / firing blindly with no LOS!
            missed = do_fire & (~did_hit)
            hit_close_wall = missed & (wall_t < w_rng - 0.5)
            self.wall_shots += hit_close_wall.float()

            reward += did_hit.float() * 0.35 + hs_hit_any.float() * 0.55
            reward += body_kill_cnt * 2.2 + hs_kill_cnt * 4.2 + boss_kill_cnt * 18.0
            reward -= missed.float() * 0.16
            reward -= (hit_close_wall & (self.last_best_head_align < 0.15)).float() * 0.18

            # Random 9% Power-Up drop on kill (guaranteed drop on Boss kill!)
            did_kill = (kill_cnt > 0.0)
            self._maybe_spawn_powerup(did_kill, self.z_x[row_idx, best_z], self.z_z[row_idx, best_z])

        # 7. Melee Knife (150 dmg, +130 kill pts!)
        do_knife = alive_env & wants_knife & (self.knife_cd <= 0.0)
        if do_knife.any():
            self.knife_cd = torch.where(do_knife, torch.full_like(self.knife_cd, 0.52), self.knife_cd)
            cos_to_z = (z_dx * fwd_x[:, None] + z_dz * fwd_z[:, None]) / torch.sqrt((z_dx * z_dx + z_dz * z_dz).clamp(min=1e-8))
            in_melee = self.z_alive & (z_d2 <= 2.45 * 2.45) & (cos_to_z > 0.45) & do_knife[:, None]
            m_d2, m_z = torch.where(in_melee, z_d2, torch.full_like(z_d2, 1e9)).min(dim=1)
            did_melee = do_knife & (m_d2 < 1e8)
            m_mask = torch.zeros_like(self.z_alive)
            m_mask[row_idx, m_z] = did_melee
            m_dmg = torch.where(insta, 99999.0, 150.0)
            self.z_hp = torch.where(m_mask, self.z_hp - m_dmg[:, None], self.z_hp)
            m_killed = m_mask & (self.z_hp <= 0.0)
            did_m_kill = m_killed.any(dim=1)
            self.z_alive = self.z_alive & (~m_killed)
            m_pts = torch.where(did_m_kill, 130.0, torch.where(did_melee, 10.0, 0.0)) * pts_mult
            self.points += m_pts
            self.total_points += m_pts
            self.kills += did_m_kill.float()
            self.melee_kills += did_m_kill.float()
            reward += did_melee.float() * 0.30 + did_m_kill.float() * 3.2
            # Small penalty for slashing empty air
            reward -= (do_knife & (~did_melee)).float() * 0.12

        # 8. Frag Grenade (clamped against walls via raycast!)
        do_grenade = alive_env & wants_grenade & (self.grenade_cd <= 0.0) & (self.grenades >= 1.0)
        if do_grenade.any():
            self.grenades = torch.where(do_grenade, self.grenades - 1.0, self.grenades)
            self.grenade_cd = torch.where(do_grenade, torch.full_like(self.grenade_cd, 2.4), self.grenade_cd)
            # Clip throw distance by forward wall distance so grenades bounce off walls instead of phasing through
            g_wall = self._raycast_3d_walls(
                self.px[:, None],
                torch.full((B, 1), 1.4, device=dev),
                self.pz[:, None],
                fwd_x[:, None],
                torch.zeros((B, 1), device=dev),
                fwd_z[:, None],
                torch.full((B, 1), 5.5, device=dev),
            ).squeeze(1)
            g_dist = (g_wall - 0.6).clamp(min=0.5)
            gx = self.px + fwd_x * g_dist
            gz = self.pz + fwd_z * g_dist
            gd2 = (self.z_x - gx[:, None]) ** 2 + (self.z_z - gz[:, None]) ** 2
            in_blast = self.z_alive & (gd2 <= 5.2 * 5.2) & do_grenade[:, None]
            blast_dmg = torch.where(
                insta[:, None],
                torch.full_like(gd2, 99999.0),
                1150.0 * (1.0 - torch.sqrt(gd2.clamp(min=0.0)) / 5.5).clamp(min=0.25),
            )
            self.z_hp = torch.where(in_blast, self.z_hp - blast_dmg, self.z_hp)
            g_killed = in_blast & (self.z_hp <= 0.0)
            self.z_alive = self.z_alive & (~g_killed)
            g_cnt = g_killed.float().sum(dim=1)
            self.kills += g_cnt
            self.grenade_kills += g_cnt
            self.points += g_cnt * 60.0 * pts_mult
            self.total_points += g_cnt * 60.0 * pts_mult
            # Self-damage if thrown right into a wall in front of face
            self_g_hurt = do_grenade & (g_dist < 2.2)
            self.hp = torch.where(self_g_hurt, (self.hp - 30.0).clamp(min=1.0), self.hp)
            reward += g_cnt * 3.0 - (do_grenade & (g_cnt <= 0.0)).float() * 0.45 - self_g_hurt.float() * 2.0

        # 9. Interactables (strict same-zone, reach, and facing parity with Interactables.ts!)
        do_interact = alive_env & wants_interact & (self.interact_cd <= 0.0)
        if do_interact.any():
            reward += self._process_interactions(do_interact, fwd_x, fwd_z)

        # 10. Power-Up Pickups & Despawn
        self.pu_timer = (self.pu_timer - dt).clamp(min=0.0)
        self.pu_active = self.pu_active & (self.pu_timer > 0.0)
        pu_d2 = (self.pu_x - self.px[:, None]) ** 2 + (self.pu_z - self.pz[:, None]) ** 2
        picked = alive_env[:, None] & self.pu_active & (pu_d2 <= 1.9 * 1.9)
        if picked.any():
            for slot in range(MAX_POWERUPS):
                pk = picked[:, slot]
                if not pk.any():
                    continue
                pt = self.pu_type[:, slot]
                self.pu_active[:, slot] = self.pu_active[:, slot] & (~pk)
                self.pu_collected_cnt += pk.float()
                reward += pk.float() * 5.0

                is_max = pk & (pt == 0)
                is_insta = pk & (pt == 1)
                is_dbl = pk & (pt == 2)
                is_nuke = pk & (pt == 3)

                if is_max.any():
                    self.mag = torch.where(is_max, cur_mag_max, self.mag)
                    max_r = self._w_res_max(self.w_idx, self.w_pap_tier)
                    self.reserve = torch.where(is_max, max_r, self.reserve)
                    self.grenades = torch.where(is_max, torch.full_like(self.grenades, 4.0), self.grenades)
                self.insta_kill_t = torch.where(is_insta, torch.full_like(self.insta_kill_t, 30.0), self.insta_kill_t)
                self.double_pts_t = torch.where(is_dbl, torch.full_like(self.double_pts_t, 30.0), self.double_pts_t)
                if is_nuke.any():
                    n_cnt = (self.z_alive & is_nuke[:, None]).float().sum(dim=1)
                    self.z_alive = torch.where(is_nuke[:, None], torch.zeros_like(self.z_alive), self.z_alive)
                    self.kills += n_cnt
                    self.points += torch.where(is_nuke, 400.0 * pts_mult, 0.0)
                    self.total_points += torch.where(is_nuke, 400.0 * pts_mult, 0.0)

        # 11. Zombie Spawning, Nav-Graph Chasing, Wall-Sliding Collisions & Player Damage
        reward += self._update_zombies(alive_env, dt)

        # 12. Next Sensors + Stage-Aware Anti-Hack Behavioral Shaping
        next_obs = self.get_sensors()

        # Post-step kiting, orbital motion, anti-cornering & anti-spinning metrics
        z_dx2 = self.z_x - self.px[:, None]
        z_dz2 = self.z_z - self.pz[:, None]
        z_d2_post = torch.where(self.z_alive, z_dx2 * z_dx2 + z_dz2 * z_dz2, torch.full_like(z_dx2, 1e9))
        near_d_post = torch.sqrt(z_d2_post.min(dim=1).values.clamp(min=1e-8))
        under_threat = alive_env & (near_d_post < 8.5)
        spd_now = torch.sqrt(self.vx * self.vx + self.vz * self.vz + 1e-8)

        # Tangential/orbital velocity around nearby zombie centroid (true circular kiting!)
        in_mid = self.z_alive & (z_d2_post <= 100.0)
        mid_cnt = in_mid.float().sum(dim=1).clamp(min=1.0)
        cx = (self.z_x * in_mid.float()).sum(dim=1) / mid_cnt
        cz = (self.z_z * in_mid.float()).sum(dim=1) / mid_cnt
        cdx = cx - self.px
        cdz = cz - self.pz
        cd = torch.sqrt((cdx * cdx + cdz * cdz).clamp(min=1e-6))
        # |cross(vel, dirToCentroid)| / speed = sin(orbit angle), high when strafing/looping around horde!
        orbital = ((self.vx * cdz - self.vz * cdx).abs() / (spd_now * cd).clamp(min=1e-4)).clamp(0.0, 1.0)

        open_space = self.last_lidar_open >= 4.0
        good_kite = under_threat & (near_d_post >= 2.1) & (near_d_post <= 7.2) & (spd_now >= 2.3) & open_space
        self.kite_threat_ticks += under_threat.float()
        self.kite_good_ticks += good_kite.float()

        # Anti-corner-camping, anti-spinning & horizon pitch discipline (no ceiling/floor staring between waves!)
        cornered = under_threat & (near_d_post < 6.0) & ((self.last_lidar_open <= 2.0) | (spd_now < 0.9))
        wild_spin = alive_env & (turn_yaw_raw.abs() > 0.85) & (self.last_best_head_align < 0.1) & (near_d_post > 6.0)
        no_target_view = alive_env & (self.last_z1_los < 0.5) & (self.last_best_head_align < 0.05) & (near_d_post > 5.0)
        bad_idle_pitch = no_target_view & (self.pitch.abs() > 0.22)
        reward -= cornered.float() * (0.10 if self.stage == 2 else 0.05)
        reward -= wild_spin.float() * 0.015
        reward -= torch.where(bad_idle_pitch, (self.pitch.abs() - 0.22) * 0.04, torch.zeros_like(reward))

        # Loop coverage bonus (visiting fresh 3m cells while kiting prevents micro-oscillation)
        cell_x = ((self.px + 30.0) / 3.0).long().clamp(0, 19)
        cell_z = ((self.pz + 30.0) / 3.0).long().clamp(0, 19)
        cur_cell = cell_x * 20 + cell_z
        seen_recently = (self.recent_cells == cur_cell[:, None]).any(dim=1)
        moved_new_cell = alive_env & (~seen_recently) & (spd_now > 1.8)
        if moved_new_cell.any():
            ptr = self.recent_cell_ptr
            self.recent_cells[row_idx, ptr] = torch.where(moved_new_cell, cur_cell, self.recent_cells[row_idx, ptr])
            self.recent_cell_ptr = torch.where(moved_new_cell, (ptr + 1) % 8, ptr)

        if self.stage == 1:
            # Stage 1: sharp LOS aim shaping + light survival + movement
            reward += alive_f * 0.015
            reward += (alive_env & (self.last_best_head_align > 0.3)).float() * self.last_best_head_align * 0.045
            reward += good_kite.float() * 0.025
        elif self.stage == 2:
            # Stage 2: orbital horde kiting + circular loop coverage + clean LOS aim
            reward += alive_f * 0.02
            reward += good_kite.float() * (0.03 + 0.03 * orbital)
            reward += (moved_new_cell & under_threat).float() * 0.06
            reward += (alive_env & (self.last_best_head_align > 0.35)).float() * self.last_best_head_align * 0.03
        elif self.stage == 3:
            # Stage 3: Full bunker macro-progression with strict potential-based nav-graph shaping!
            reward += alive_f * 0.02
            reward += good_kite.float() * (0.02 + 0.025 * orbital)
            reward += (moved_new_cell & under_threat).float() * 0.04
            reward += (alive_env & (self.last_best_head_align > 0.40)).float() * self.last_best_head_align * 0.02

            # Potential-based shaping toward affordable high-priority objectives (cannot be farmed!)
            same_target = (
                alive_env
                & self._cur_obj_has
                & self._cur_obj_aff
                & (self._cur_obj_prio >= 0.72)
                & (self._cur_obj_idx == self.prev_obj_idx)
                & (near_d_post > 2.0)
            )
            delta_d = (self.prev_obj_dist - self._cur_obj_dist).clamp(-0.4, 0.4)
            reward += torch.where(same_target, delta_d * 0.35, torch.zeros_like(reward))

        self.prev_obj_idx = torch.where(self._cur_obj_has, self._cur_obj_idx, torch.full_like(self.prev_obj_idx, -1))
        self.prev_obj_dist = torch.where(self._cur_obj_has, self._cur_obj_dist, torch.full_like(self.prev_obj_dist, 32.0))

        # Episode horizon truncation flag (only during training stages 1..3)
        if self.stage > 0 and self.max_episode_steps > 0:
            self.done = self.done | (self.ep_steps >= self.max_episode_steps)

        done_out = self.done
        if auto_reset:
            done_out = self.done.clone()
            if done_out.any():
                self.reset_mask(done_out)
                next_obs = self.get_sensors()

        return next_obs, reward, done_out

    def _maybe_spawn_powerup(self, did_kill: torch.Tensor, x: torch.Tensor, z: torch.Tensor) -> None:
        drop_roll = did_kill & (torch.rand(self.B, device=self.device) < 0.09)
        if not drop_roll.any():
            return
        free_slot = (~self.pu_active).float().argmax(dim=1)
        has_free = (~self.pu_active).any(dim=1)
        do_drop = drop_roll & has_free
        if not do_drop.any():
            return
        rows = torch.arange(self.B, device=self.device)
        ptype = torch.randint(0, 4, (self.B,), device=self.device)
        self.pu_active[rows, free_slot] = torch.where(do_drop, torch.ones(self.B, dtype=torch.bool, device=self.device), self.pu_active[rows, free_slot])
        self.pu_x[rows, free_slot] = torch.where(do_drop, x, self.pu_x[rows, free_slot])
        self.pu_z[rows, free_slot] = torch.where(do_drop, z, self.pu_z[rows, free_slot])
        self.pu_type[rows, free_slot] = torch.where(do_drop, ptype, self.pu_type[rows, free_slot])
        self.pu_timer[rows, free_slot] = torch.where(do_drop, torch.full((self.B,), 24.0, device=self.device), self.pu_timer[rows, free_slot])

    def _process_interactions(self, do_interact: torch.Tensor, fwd_x: torch.Tensor, fwd_z: torch.Tensor) -> torch.Tensor:
        B = self.B
        dev = self.device
        reward = torch.zeros(B, dtype=torch.float32, device=dev)
        avail, dyn_cost, dyn_prio = self._compute_obj_availability()

        odx = self.obj_x[None, :] - self.px[:, None]
        odz = self.obj_z[None, :] - self.pz[:, None]
        od2 = odx * odx + odz * odz
        od = torch.sqrt(od2.clamp(min=1e-8))

        # Exact Interactables.ts parity: same zone for non-doors, reach 3.15 doors / 2.85 others, facing dot >= 0.1 if dist > 1.35!
        p_zone = self._get_zone_idx(self.px, self.pz)
        is_door_col = self.obj_kind[None, :] == 0
        zone_match = is_door_col | (self.obj_zone[None, :] == p_zone[:, None])
        max_reach = torch.where(is_door_col, torch.full_like(od, 3.15), torch.full_like(od, 2.85))
        dot_fwd = (odx * fwd_x[:, None] + odz * fwd_z[:, None]) / od.clamp(min=1e-4)
        facing_ok = (od <= 1.35) | (dot_fwd >= 0.1)

        in_reach = avail & zone_match & (od <= max_reach) & facing_ok & (self.points[:, None] >= dyn_cost) & do_interact[:, None]
        if not in_reach.any():
            return reward

        score = torch.where(in_reach, dyn_prio / (1.0 + od2), torch.zeros_like(od2))
        best_s, best_o = score.max(dim=1)
        act = best_s > 0.0
        rows = torch.arange(B, device=dev)
        cost = dyn_cost[rows, best_o]
        kind = self.obj_kind[best_o]
        sub = self.obj_sub[best_o]

        self.points = torch.where(act, self.points - cost, self.points)
        self.interact_cd = torch.where(act, torch.full_like(self.interact_cd, 0.55), self.interact_cd)

        # Kind 0: Door
        is_door = act & (kind == 0)
        if is_door.any():
            for di in range(self.num_doors):
                dm = is_door & (sub == di)
                if dm.any():
                    self.doors_open[:, di] = self.doors_open[:, di] | dm
            self.zones_unlocked = self._compute_unlocked_zones(self.doors_open)
            self.doors_opened_cnt += is_door.float()
            # Extra bonus for first 2 doors that unlock Generator Hall
            early_door = is_door & (self.doors_opened_cnt <= 2.0)
            reward += is_door.float() * 14.0 + early_door.float() * 8.0

        # Kind 1: Power Switch
        is_pow = act & (kind == 1)
        if is_pow.any():
            self.power_on = self.power_on | is_pow
            reward += is_pow.float() * 42.0

        # Kind 2: Perk-a-Cola (all 8 v2.0 perks!)
        is_perk = act & (kind == 2)
        if is_perk.any():
            self.perks_mask = torch.where(is_perk, self.perks_mask | sub, self.perks_mask)
            got_jug = is_perk & (sub == PERK_BIT["juggernog"])
            got_spd = is_perk & (sub == PERK_BIT["speed_cola"])
            got_dt2 = is_perk & (sub == PERK_BIT["double_tap"])
            got_stam = is_perk & (sub == PERK_BIT["stamin_up"])
            got_dsh = is_perk & (sub == PERK_BIT["deadshot"])
            got_mule = is_perk & (sub == PERK_BIT["mule_kick"])
            got_phd = is_perk & (sub == PERK_BIT["phd_slider"])
            self.max_hp = torch.where(got_jug, torch.full_like(self.max_hp, 250.0), self.max_hp)
            self.hp = torch.where(got_jug, self.max_hp, self.hp)
            self.max_stamina = torch.where(got_stam, torch.full_like(self.max_stamina, 200.0), self.max_stamina)
            self.stamina = torch.where(got_stam, self.max_stamina, self.stamina)
            self.perks_bought_cnt += is_perk.float()
            reward += (
                is_perk.float() * 16.0
                + got_jug.float() * 34.0
                + (got_spd | got_dt2 | got_stam | got_dsh).float() * 12.0
                + (got_mule | got_phd).float() * 8.0
            )

        # Kind 3: Pack-a-Punch 3-Tier I -> II -> III (authentic 2-step deposit -> 3.2s -> claim!)
        is_pap = act & (kind == 3)
        if is_pap.any():
            claiming = is_pap & (self.pap_state == 2)
            depositing = is_pap & (self.pap_state == 0)
            if depositing.any():
                self.pap_state = torch.where(depositing, torch.ones_like(self.pap_state), self.pap_state)
                self.pap_timer = torch.where(depositing, torch.full_like(self.pap_timer, 3.2), self.pap_timer)
                self.pap_stored_w = torch.where(depositing, self.w_idx, self.pap_stored_w)
                self.pap_stored_tier = torch.where(depositing, (self.w_pap_tier + 1).clamp(max=3), self.pap_stored_tier)
                reward += (depositing & (self.pap_cnt < 4.0)).float() * 5.0
            if claiming.any():
                pw = self.pap_stored_w
                pt = self.pap_stored_tier
                self.w_idx = torch.where(claiming, pw, self.w_idx)
                self.w_pap_tier = torch.where(claiming, pt, self.w_pap_tier)
                self.mag = torch.where(claiming, self._w_mag_max(pw, pt), self.mag)
                self.reserve = torch.where(claiming, self._w_res_max(pw, pt), self.reserve)
                self.reload_t = torch.where(claiming, torch.zeros_like(self.reload_t), self.reload_t)
                self.pap_state = torch.where(claiming, torch.zeros_like(self.pap_state), self.pap_state)
                self.pap_cnt += claiming.float()
                self.best_weapon_tier = torch.maximum(
                    self.best_weapon_tier,
                    torch.where(claiming, (self.w_quality[pw] + 0.25).clamp(max=1.0), self.best_weapon_tier),
                )
                tier_bonus = torch.where(pt >= 3, 70.0, torch.where(pt == 2, 55.0, 44.0))
                reward += torch.where(claiming & (self.pap_cnt <= 4.0), tier_bonus, torch.zeros_like(reward))

        # Kind 4: Wall-Buy (STRICT protected weapon economy: never overwrite PaP / top-tier guns with cheap wall-buys!)
        is_wb = act & (kind == 4)
        if is_wb.any():
            safe_sub_w = sub.clamp(0, len(self.weapon_ids) - 1)
            already_1 = is_wb & (self.w_idx == safe_sub_w)
            already_2 = is_wb & (self.w2_idx == safe_sub_w)
            new_gun = is_wb & (~already_1) & (~already_2)
            max_r1 = self._w_res_max(self.w_idx, self.w_pap_tier)
            low_res_before = self.reserve < (max_r1 * 0.35)
            self.reserve = torch.where(already_1, max_r1, self.reserve)

            cur_w_qual = self.w_quality[self.w_idx] + (self.w_pap_tier > 0).float() * 0.30
            new_tier = self.w_quality[safe_sub_w]
            is_upgrade = new_gun & (new_tier > self.best_weapon_tier + 0.05)
            lost_elite = new_gun & (self.w2_idx >= 0) & ((self.w_pap_tier > 0) | (cur_w_qual >= 0.68)) & (new_tier < cur_w_qual - 0.05)

            fill_s2 = new_gun & (self.w2_idx < 0)
            self.w2_idx = torch.where(fill_s2, self.w_idx, self.w2_idx)
            self.w2_pap_tier = torch.where(fill_s2, self.w_pap_tier, self.w2_pap_tier)
            self.w2_mag = torch.where(fill_s2, self.mag, self.w2_mag)
            self.w2_res = torch.where(fill_s2, self.reserve, self.w2_res)

            self.w_idx = torch.where(new_gun, safe_sub_w, self.w_idx)
            self.w_pap_tier = torch.where(new_gun, torch.zeros_like(self.w_pap_tier), self.w_pap_tier)
            self.mag = torch.where(new_gun, self.w_mag[safe_sub_w], self.mag)
            self.reserve = torch.where(new_gun, self.w_res[safe_sub_w], self.reserve)
            self.reload_t = torch.where(new_gun, torch.zeros_like(self.reload_t), self.reload_t)
            self.weapons_bought_cnt += new_gun.float()
            self.best_weapon_tier = torch.maximum(self.best_weapon_tier, torch.where(new_gun, new_tier, self.best_weapon_tier))
            reward += (
                is_upgrade.float() * 14.0
                + (already_1 & low_res_before).float() * 5.0
                - (new_gun & (~is_upgrade)).float() * 7.5
                - lost_elite.float() * 12.0
            )

        # Kind 5: Mystery Box (anti-farm + protect PaP / Wonder Weapons!)
        is_box = act & (kind == 5)
        if is_box.any():
            claiming = is_box & (self.box_state == 2)
            rolling = is_box & (self.box_state == 0)
            if rolling.any():
                pick = self.box_pool_idx[torch.randint(0, len(self.box_pool_idx), (B,), device=dev)]
                self.box_state = torch.where(rolling, torch.ones_like(self.box_state), self.box_state)
                self.box_timer = torch.where(rolling, torch.full_like(self.box_timer, 3.2), self.box_timer)
                self.box_rolled_w = torch.where(rolling, pick, self.box_rolled_w)
                reward -= (rolling & (self.best_weapon_tier >= 0.72)).float() * 3.5
            if claiming.any():
                pick = self.box_rolled_w
                cur_w_qual = self.w_quality[self.w_idx] + (self.w_pap_tier > 0).float() * 0.30
                new_tier = self.w_quality[pick]
                is_upgrade = claiming & (new_tier > self.best_weapon_tier + 0.05)
                lost_elite = claiming & (self.w2_idx >= 0) & ((self.w_pap_tier > 0) | (cur_w_qual >= 0.85)) & (new_tier < cur_w_qual - 0.05)
                fill_s2 = claiming & (self.w2_idx < 0)
                self.w2_idx = torch.where(fill_s2, self.w_idx, self.w2_idx)
                self.w2_pap_tier = torch.where(fill_s2, self.w_pap_tier, self.w2_pap_tier)
                self.w2_mag = torch.where(fill_s2, self.mag, self.w2_mag)
                self.w2_res = torch.where(fill_s2, self.reserve, self.w2_res)

                self.w_idx = torch.where(claiming, pick, self.w_idx)
                self.w_pap_tier = torch.where(claiming, torch.zeros_like(self.w_pap_tier), self.w_pap_tier)
                self.mag = torch.where(claiming, self.w_mag[pick], self.mag)
                self.reserve = torch.where(claiming, self.w_res[pick], self.reserve)
                self.reload_t = torch.where(claiming, torch.zeros_like(self.reload_t), self.reload_t)
                self.box_state = torch.where(claiming, torch.zeros_like(self.box_state), self.box_state)
                self.weapons_bought_cnt += claiming.float()
                self.best_weapon_tier = torch.maximum(self.best_weapon_tier, torch.where(claiming, new_tier, self.best_weapon_tier))
                reward += is_upgrade.float() * 16.0 - (claiming & (~is_upgrade) & (self.best_weapon_tier >= 0.65)).float() * 5.0 - lost_elite.float() * 12.0

        # Kind 6: Armor & Tactical Bench (1000 pts -> refill 150 Ballistic Armor absorbing 60% damage!)
        is_armor = act & (kind == 6)
        if is_armor.any():
            low_armor = is_armor & (self.armor < MAX_PLAYER_ARMOR * 0.5)
            self.armor = torch.where(is_armor, torch.full_like(self.armor, MAX_PLAYER_ARMOR), self.armor)
            self.armor_bought_cnt += is_armor.float()
            reward += low_armor.float() * 20.0

        # Kind 7: Ammo Cache Crate (refills full reserve for ANY active gun including Wonder / PaP Tier III!)
        is_ammo = act & (kind == 7)
        if is_ammo.any():
            max_r1 = self._w_res_max(self.w_idx, self.w_pap_tier)
            low_r = is_ammo & (self.reserve < max_r1 * 0.35)
            self.reserve = torch.where(is_ammo, max_r1, self.reserve)
            reward += low_r.float() * 9.0

        return reward

    def _spawn_one_zombie_batch(self, can_spawn: torch.Tensor) -> None:
        """Spawns 1 zombie/hellhound/brute into an unlocked zone for each env in `can_spawn`."""
        B = self.B
        dev = self.device
        free_z = (~self.z_alive).float().argmax(dim=1)
        rows = torch.arange(B, device=dev)

        r_f = self.round_num.float()
        is_dog = (self.round_num >= 5) & ((self.round_num % 5) == 0)
        is_panzer = (~is_dog) & (self.boss_to_spawn == 1)
        is_tesla = (~is_dog) & (self.boss_to_spawn == 2)
        is_boss = is_panzer | is_tesla
        boss_code = torch.where(is_panzer, torch.ones_like(self.round_num), torch.where(is_tesla, torch.full_like(self.round_num, 2), torch.zeros_like(self.round_num)))
        is_brute = (~is_dog) & (~is_boss) & (self.brutes_to_spawn > 0) & ((self.z_to_spawn <= self.brutes_to_spawn) | (torch.rand(B, device=dev) < 0.25))

        # Barrier spawn (weighted toward closer unlocked barriers)
        bar_ok = self.zones_unlocked[:, self.bar_zone].float()
        bar_d = torch.sqrt(((self.bar_spawn_x[None, :] - self.px[:, None]) ** 2 + (self.bar_spawn_z[None, :] - self.pz[:, None]) ** 2).clamp(min=1.0))
        bar_w = bar_ok / (4.0 + bar_d * 0.8)
        b_idx = (torch.rand((B, self.num_barriers), device=dev) * bar_w).argmax(dim=1)
        sx_std = self.bar_spawn_x[b_idx]
        sz_std = self.bar_spawn_z[b_idx]

        # Hellhound & Boss open-arena spawn (at least 6m away inside unlocked zones)
        hh_ok = self.zones_unlocked[:, self.hh_spawn_zone].float()
        hh_d = torch.sqrt(((self.hh_spawn_x[None, :] - self.px[:, None]) ** 2 + (self.hh_spawn_z[None, :] - self.pz[:, None]) ** 2).clamp(min=0.5))
        hh_w = hh_ok * torch.where(hh_d >= 6.0, torch.ones_like(hh_d), torch.full_like(hh_d, 0.05))
        h_idx = (torch.rand((B, self.num_hh_spawns), device=dev) * hh_w).argmax(dim=1)
        sx_hh = self.hh_spawn_x[h_idx]
        sz_hh = self.hh_spawn_z[h_idx]

        sx = torch.where(is_dog | is_boss, sx_hh, sx_std)
        sz = torch.where(is_dog | is_boss, sz_hh, sz_std)

        mid_hp = 950.0 * torch.pow(torch.full_like(r_f, 1.085), (r_f - 9.0).clamp(min=0.0, max=16.0))
        late_hp = (3505.0 + (r_f - 25.0).clamp(min=0.0) * 199.5).clamp(max=5500.0)
        base_hp = torch.where(
            self.round_num <= 9,
            150.0 + (r_f - 1.0) * 100.0,
            torch.where(self.round_num <= 25, mid_hp, late_hp),
        )
        # Authentic Panzer Soldat (hp + 25% armor) & Tesla Abomination (hp + 20% armor)
        panzer_hp = (2800.0 + r_f * 480.0).clamp(max=18000.0) * 1.25
        tesla_hp = (3400.0 + r_f * 540.0).clamp(max=22000.0) * 1.20
        z_hp_new = torch.where(
            is_panzer, panzer_hp,
            torch.where(
                is_tesla, tesla_hp,
                torch.where(is_dog, (base_hp * 0.48).clamp(min=120.0), torch.where(is_brute, base_hp * 2.1, base_hp)),
            ),
        )

        # Authentic ZombieManager.ts v2.0 archetype speed distribution
        roll = torch.rand(B, device=dev)
        walker_spd = 1.65 + torch.rand(B, device=dev) * 0.40
        runner_spd = 2.75 + torch.rand(B, device=dev) * 0.45
        sprinter_spd = 3.65 + torch.rand(B, device=dev) * 0.48
        std_spd = torch.where(
            self.round_num <= 1, walker_spd,
            torch.where(
                self.round_num == 2, torch.where(roll < 0.25, runner_spd, walker_spd),
                torch.where(
                    self.round_num == 3, torch.where(roll < 0.08, sprinter_spd, torch.where(roll < 0.58, runner_spd, walker_spd)),
                    torch.where(
                        self.round_num == 4, torch.where(roll < 0.22, sprinter_spd, torch.where(roll < 0.78, runner_spd, walker_spd)),
                        torch.where(roll < 0.60, sprinter_spd, torch.where(roll < 0.93, runner_spd, walker_spd)),
                    ),
                ),
            ),
        )
        hh_spd = 5.3 + (r_f * 0.04).clamp(max=1.0) + torch.rand(B, device=dev) * 0.40
        brute_spd = 2.05 + ((r_f - 8.0).clamp(min=0.0) * 0.04).clamp(max=0.55)
        z_spd_new = torch.where(
            is_panzer, torch.full_like(r_f, 2.45),
            torch.where(
                is_tesla, torch.full_like(r_f, 2.65),
                torch.where(is_dog, hh_spd, torch.where(is_brute, brute_spd, std_spd)),
            ),
        )

        z_head_new = torch.where(
            is_panzer, torch.full_like(r_f, 2.15),
            torch.where(
                is_tesla, torch.full_like(r_f, 2.32),
                torch.where(is_dog, torch.full_like(r_f, 0.72), torch.where(is_brute, torch.full_like(r_f, 2.08), torch.full_like(r_f, 1.64))),
            ),
        )
        z_rad_new = torch.where(
            is_panzer, torch.full_like(r_f, 0.72),
            torch.where(
                is_tesla, torch.full_like(r_f, 0.78),
                torch.where(is_dog, torch.full_like(r_f, 0.44), torch.where(is_brute, torch.full_like(r_f, 0.56), torch.full_like(r_f, 0.36))),
            ),
        )
        z_dmg_new = torch.where(
            is_panzer, torch.full_like(r_f, 55.0),
            torch.where(
                is_tesla, torch.full_like(r_f, 60.0),
                torch.where(is_brute, torch.full_like(r_f, 65.0), torch.full_like(r_f, 45.0)),
            ),
        )
        z_rng_new = torch.where(
            is_panzer, torch.full_like(r_f, 2.10),
            torch.where(
                is_tesla, torch.full_like(r_f, 2.25),
                torch.where(is_dog, torch.full_like(r_f, 1.65), torch.where(is_brute, torch.full_like(r_f, 1.78), torch.full_like(r_f, 1.48))),
            ),
        )

        self.z_alive[rows, free_z] = torch.where(can_spawn, torch.ones(B, dtype=torch.bool, device=dev), self.z_alive[rows, free_z])
        self.z_x[rows, free_z] = torch.where(can_spawn, sx, self.z_x[rows, free_z])
        self.z_z[rows, free_z] = torch.where(can_spawn, sz, self.z_z[rows, free_z])
        self.z_vx[rows, free_z] = torch.where(can_spawn, torch.zeros(B, device=dev), self.z_vx[rows, free_z])
        self.z_vz[rows, free_z] = torch.where(can_spawn, torch.zeros(B, device=dev), self.z_vz[rows, free_z])
        self.z_hp[rows, free_z] = torch.where(can_spawn, z_hp_new, self.z_hp[rows, free_z])
        self.z_max_hp[rows, free_z] = torch.where(can_spawn, z_hp_new, self.z_max_hp[rows, free_z])
        self.z_speed[rows, free_z] = torch.where(can_spawn, z_spd_new, self.z_speed[rows, free_z])
        self.z_head_y[rows, free_z] = torch.where(can_spawn, z_head_new, self.z_head_y[rows, free_z])
        self.z_radius[rows, free_z] = torch.where(can_spawn, z_rad_new, self.z_radius[rows, free_z])
        self.z_atk_dmg[rows, free_z] = torch.where(can_spawn, z_dmg_new, self.z_atk_dmg[rows, free_z])
        self.z_atk_rng[rows, free_z] = torch.where(can_spawn, z_rng_new, self.z_atk_rng[rows, free_z])
        self.z_is_hound[rows, free_z] = torch.where(can_spawn, is_dog, self.z_is_hound[rows, free_z])
        self.z_is_brute[rows, free_z] = torch.where(can_spawn, is_brute, self.z_is_brute[rows, free_z])
        self.z_is_boss[rows, free_z] = torch.where(can_spawn, boss_code, self.z_is_boss[rows, free_z])
        self.z_atk_cd[rows, free_z] = torch.where(can_spawn, torch.zeros(B, device=dev), self.z_atk_cd[rows, free_z])

        # Boss spawns alongside the wave without consuming a normal zombie slot
        self.z_to_spawn = torch.where(can_spawn & (~is_boss), self.z_to_spawn - 1, self.z_to_spawn)
        self.boss_to_spawn = torch.where(can_spawn & is_boss, torch.zeros_like(self.boss_to_spawn), self.boss_to_spawn)
        self.brutes_to_spawn = torch.where(can_spawn & is_brute, (self.brutes_to_spawn - 1).clamp(min=0), self.brutes_to_spawn)

    def _update_zombies(self, alive_env: torch.Tensor, dt: float) -> torch.Tensor:
        B = self.B
        dev = self.device
        reward = torch.zeros(B, dtype=torch.float32, device=dev)

        # Round transitions
        alive_cnt = self.z_alive.sum(dim=1)
        round_clear = alive_env & (self.z_to_spawn <= 0) & (self.boss_to_spawn <= 0) & (alive_cnt == 0)
        starting_between = round_clear & (self.between_round_t <= 0.0)
        self.between_round_t = torch.where(starting_between, torch.full_like(self.between_round_t, 3.0), self.between_round_t)
        was_between = self.between_round_t > 0.0
        self.between_round_t = (self.between_round_t - dt).clamp(min=0.0)
        next_round = alive_env & was_between & (self.between_round_t <= 0.0)
        if next_round.any():
            self.round_num = torch.where(next_round, self.round_num + 1, self.round_num)
            r_f = self.round_num.float()
            is_dog = (self.round_num >= 5) & ((self.round_num % 5) == 0)
            dog_cnt = (6 + (self.round_num // 5) * 3).clamp(max=18)
            norm_cnt = torch.where(
                self.round_num == 1, torch.full_like(self.round_num, 6),
                torch.where(
                    self.round_num == 2, torch.full_like(self.round_num, 8),
                    torch.where(
                        self.round_num == 3, torch.full_like(self.round_num, 13),
                        torch.where(self.round_num == 4, torch.full_like(self.round_num, 18), (24 + (self.round_num - 4) * 5).clamp(max=60)),
                    ),
                ),
            )
            self.z_to_spawn = torch.where(next_round, torch.where(is_dog, dog_cnt, norm_cnt), self.z_to_spawn)
            is_panzer_r = (~is_dog) & (self.round_num >= 8) & ((self.round_num % 8) == 0)
            is_tesla_r = (~is_dog) & (self.round_num >= 12) & ((self.round_num % 8) == 4)
            new_boss = torch.where(is_panzer_r, torch.ones_like(self.round_num), torch.where(is_tesla_r, torch.full_like(self.round_num, 2), torch.zeros_like(self.round_num)))
            self.boss_to_spawn = torch.where(next_round, new_boss, self.boss_to_spawn)
            new_brutes = torch.where(
                (~is_dog) & (new_boss == 0) & (self.round_num >= 10),
                torch.where(self.round_num >= 16, torch.full_like(self.round_num, 2), torch.ones_like(self.round_num)),
                torch.zeros_like(self.round_num),
            )
            self.brutes_to_spawn = torch.where(next_round, new_brutes, self.brutes_to_spawn)
            self.grenades = torch.where(next_round, (self.grenades + 2.0).clamp(max=4.0), self.grenades)
            reward += next_round.float() * (22.0 + r_f * 6.0)

        # Spawn new zombies & scheduled round boss (MAX_ACTIVE_HELLHOUNDS = 6!)
        self.spawn_cd = (self.spawn_cd - dt).clamp(min=0.0)
        cap = torch.where((self.round_num >= 5) & ((self.round_num % 5) == 0), torch.full((B,), MAX_ACTIVE_HELLHOUNDS, device=dev), torch.full((B,), MAX_ZOMBIES, device=dev))
        can_spawn = alive_env & ((self.z_to_spawn > 0) | (self.boss_to_spawn > 0)) & (alive_cnt < cap) & (self.spawn_cd <= 0.0)
        if can_spawn.any():
            self._spawn_one_zombie_batch(can_spawn)
            spawn_interval = (1.5 - self.round_num.float() * 0.08).clamp(min=0.45)
            self.spawn_cd = torch.where(can_spawn, spawn_interval, self.spawn_cd)

        # Nav-Graph Zombie Steering + Boid Separation + AABB Wall Sliding (NO wall clipping!)
        p_zone = self._get_zone_idx(self.px, self.pz)  # [B]
        z_zone = self._get_zone_idx(self.z_x, self.z_z)  # [B, Z]
        p_node = self._nearest_nav_node_in_zone(self.px, self.pz, p_zone)  # [B]
        z_node = self._nearest_nav_node_in_zone(self.z_x, self.z_z, z_zone)  # [B, Z]
        dmask = self._door_mask_int()[:, None].expand(B, MAX_ZOMBIES)

        hop = self.nav_next_hop[dmask, z_node, p_node[:, None]].clamp(min=0)
        same_zone = z_zone == p_zone[:, None]
        dx_p = self.px[:, None] - self.z_x
        dz_p = self.pz[:, None] - self.z_z
        dist_p = torch.sqrt((dx_p * dx_p + dz_p * dz_p).clamp(min=1e-8))

        # Direct chase when in same zone and close (or same nav node); else follow nav-graph hop around pillars/doorways!
        direct_chase = same_zone & ((dist_p <= 6.5) | (z_node == p_node[:, None]))
        tgt_x = torch.where(direct_chase, self.px[:, None], self.nav_x[hop])
        tgt_z = torch.where(direct_chase, self.pz[:, None], self.nav_z[hop])

        dx_t = tgt_x - self.z_x
        dz_t = tgt_z - self.z_z
        dist_t = torch.sqrt((dx_t * dx_t + dz_t * dz_t).clamp(min=1e-8))
        dir_x = dx_t / dist_t
        dir_z = dz_t / dist_t

        # Pairwise boid separation [B, Z, Z]
        sep_dx = self.z_x[:, :, None] - self.z_x[:, None, :]
        sep_dz = self.z_z[:, :, None] - self.z_z[:, None, :]
        sep_d2 = sep_dx * sep_dx + sep_dz * sep_dz
        sep_mask = self.z_alive[:, :, None] & self.z_alive[:, None, :] & (sep_d2 > 1e-4) & (sep_d2 < 0.85)
        inv_sep = torch.where(sep_mask, 0.32 / sep_d2.clamp(min=0.05), torch.zeros_like(sep_d2))
        push_x = (sep_dx * inv_sep).sum(dim=2).clamp(-1.4, 1.4)
        push_z = (sep_dz * inv_sep).sum(dim=2).clamp(-1.4, 1.4)

        move_z = self.z_alive & alive_env[:, None] & (dist_p > 1.0)
        step_x = torch.where(move_z, (dir_x * self.z_speed + push_x) * dt, torch.zeros_like(self.z_x))
        step_z = torch.where(move_z, (dir_z * self.z_speed + push_z) * dt, torch.zeros_like(self.z_z))

        old_zx, old_zz = self.z_x, self.z_z
        new_zx, new_zz = self._slide_resolve_zombies(self.z_x, self.z_z, step_x, step_z)
        self.z_vx = torch.where(self.z_alive, (new_zx - old_zx) / dt, torch.zeros_like(self.z_vx))
        self.z_vz = torch.where(self.z_alive, (new_zz - old_zz) / dt, torch.zeros_like(self.z_vz))
        self.z_x = torch.where(move_z, new_zx, self.z_x)
        self.z_z = torch.where(move_z, new_zz, self.z_z)

        # Zombie melee attacks against player (must be in same zone / unobstructed close distance)
        self.z_atk_cd = (self.z_atk_cd - dt).clamp(min=0.0)
        dx_a = self.px[:, None] - self.z_x
        dz_a = self.pz[:, None] - self.z_z
        dist_a = torch.sqrt((dx_a * dx_a + dz_a * dz_a).clamp(min=1e-8))
        can_hit = self.z_alive & alive_env[:, None] & same_zone & (dist_a <= self.z_atk_rng) & (self.z_atk_cd <= 0.0)
        if can_hit.any():
            atk_cd_val = torch.where(self.z_is_hound, torch.full_like(self.z_atk_cd, 0.90), torch.where(self.z_is_brute, torch.full_like(self.z_atk_cd, 1.35), torch.full_like(self.z_atk_cd, 1.10)))
            self.z_atk_cd = torch.where(can_hit, atk_cd_val, self.z_atk_cd)
            hit_dmg = (can_hit.float() * self.z_atk_dmg).sum(dim=1)
            hits = can_hit.float().sum(dim=1)
            got_hit = hits > 0.0
            # Authentic v2.0 Armor Vest: absorbs 60% of incoming damage into ballistic armor plates!
            absorb = torch.minimum(self.armor, hit_dmg * 0.60)
            self.armor = torch.where(got_hit, (self.armor - absorb).clamp(min=0.0), self.armor)
            hp_dmg = hit_dmg - absorb
            self.hp = torch.where(got_hit, self.hp - hp_dmg, self.hp)
            self.dmg_cd = torch.where(got_hit, torch.zeros_like(self.dmg_cd), self.dmg_cd)
            reward -= hits * 3.0

            # Solo Quick Revive self-revive check!
            lethal = alive_env & (self.hp <= 0.0)
            has_qr = (self.perks_mask & PERK_BIT["quick_revive"]) != 0
            revived = lethal & has_qr & (self.qr_uses < 3)
            if revived.any():
                self.perks_mask = torch.where(revived, self.perks_mask & (~PERK_BIT["quick_revive"]), self.perks_mask)
                self.qr_uses = torch.where(revived, self.qr_uses + 1, self.qr_uses)
                self.hp = torch.where(revived, self.max_hp, self.hp)
                knock = revived[:, None] & self.z_alive & (dist_a < 6.5)
                kx = torch.where(knock, -(dx_a / dist_a) * 4.0, torch.zeros_like(dx_a))
                kz = torch.where(knock, -(dz_a / dist_a) * 4.0, torch.zeros_like(dz_a))
                self.z_x, self.z_z = self._slide_resolve_zombies(self.z_x, self.z_z, kx, kz)

            died = lethal & (~revived)
            self.done = self.done | died
            reward -= died.float() * 22.0

        return reward

    # ========================================================================
    # Pure Survival + Progression Fitness & Metrics Summary
    # ========================================================================

    def compute_fitness_batch(self) -> torch.Tensor:
        hs_rate = self.headshots / self.kills.clamp(min=1.0)
        kite_score = self.kite_good_ticks / self.kite_threat_ticks.clamp(min=1.0)
        nav_score = self.nav_clean_ticks / self.nav_move_ticks.clamp(min=1.0)
        safe_r = self.safe_reloads / self.total_reloads.clamp(min=1.0)
        acc = self.shots_hit / self.shots_fired.clamp(min=1.0)

        r_bonus = torch.pow(self.round_num.float(), 1.6) * 320.0
        fit = (
            r_bonus
            + self.kills * 72.0
            + self.headshots * 42.0
            + self.melee_kills * 48.0
            + self.grenade_kills * 36.0
            + self.total_points * 0.14
            + self.doors_opened_cnt * 240.0
            + self.power_on.float() * 480.0
            + self.perks_bought_cnt * 260.0
            + self.weapons_bought_cnt * 180.0
            + self.pap_cnt * 520.0
            + self.pu_collected_cnt * 110.0
            + self.survival_t * 1.8
            + kite_score * 240.0
            + nav_score * 120.0
            + safe_r * 90.0
            + hs_rate * 120.0
            + acc * 80.0
            - self.wall_shots * 2.5
        )
        return fit.clamp(min=0.0)

    def summarize_indices(self, indices: torch.Tensor) -> dict[str, Any]:
        idx = indices
        kills = self.kills[idx].mean().item()
        hs = self.headshots[idx].mean().item()
        shots_f = self.shots_fired[idx].mean().item()
        shots_h = self.shots_hit[idx].mean().item()
        kite = (self.kite_good_ticks[idx] / self.kite_threat_ticks[idx].clamp(min=1.0)).mean().item()
        nav = (self.nav_clean_ticks[idx] / self.nav_move_ticks[idx].clamp(min=1.0)).mean().item()
        sr = (self.safe_reloads[idx] / self.total_reloads[idx].clamp(min=1.0)).mean().item()
        fit = self.compute_fitness_batch()[idx].mean().item()

        return {
            "roundReached": round(self.round_num[idx].float().mean().item(), 1),
            "kills": int(round(kills)),
            "headshots": int(round(hs)),
            "headshotRate": round(hs / max(1.0, kills), 3),
            "meleeKills": int(round(self.melee_kills[idx].mean().item())),
            "shotsFired": int(round(shots_f)),
            "shotsHit": int(round(shots_h)),
            "accuracy": round(shots_h / max(1.0, shots_f), 3),
            "totalPoints": int(round(self.total_points[idx].mean().item())),
            "doorsOpened": round(self.doors_opened_cnt[idx].mean().item(), 1),
            "powerActivated": bool(self.power_on[idx].float().mean().item() >= 0.5),
            "perksBought": round(self.perks_bought_cnt[idx].mean().item(), 1),
            "weaponsBought": round(self.weapons_bought_cnt[idx].mean().item(), 1),
            "packAPunches": round(self.pap_cnt[idx].mean().item(), 1),
            "barriersRepaired": 0,
            "grenadeKills": int(round(self.grenade_kills[idx].mean().item())),
            "powerUpsCollected": int(round(self.pu_collected_cnt[idx].mean().item())),
            "survivalSeconds": round(self.survival_t[idx].mean().item(), 1),
            "kitingScore": round(kite, 3),
            "navigationScore": round(nav, 3),
            "safeReloadScore": round(sr, 3),
            "fitness": int(round(fit)),
        }
