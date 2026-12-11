"""
Project Lazarus v3 — Full-Physics Pure-CUDA Vectorized DEAD SECTOR Zombies Simulator.

Runs B = 1,024..4,096 simultaneous Call of Duty Zombies matches in parallel on an NVIDIA GPU
(RTX 5060 Ti Blackwell / CUDA 12.8) with ZERO Python loops over the batch dimension!

Exact 1:1 parity with `src/ai/Sensors.ts`, `src/engine/PlayerController.ts`, `src/engine/GameEngine.ts`:
  - Locked 20 Hz tick cadence (`dt = 0.05s`)
  - Exact 112-dim UNASSISTED sensor vector (ZERO heuristic objective router!):
      Bank 0 (0..19)   : Vitals, Ballistic Armor, Hit-Grace i-frames, Stamina, Ammo, Reload,
                         Grenades, Monkey Bombs, Points(25k), Vel(12m/s), Pitch, Stuck,
                         Sliding, Crouching, Grounded, SlideReady, Jugg, PhD Slider
      Bank 1 (20..43)  : Top-3 nearest living zombies x 8 (dist, bearing, yaw/pitch err, 3D LOS, speed, closing)
      Bank 2 (44..55)  : Height-aware 12-ray egocentric Lidar (reveals 1.45m crouch vents & clears 0.96m cover on jump!)
      Bank 3 (56..67)  : 360-deg 12-sector Zombie-Gap / Threat-Density Radar aligned 1:1 with Lidar rays
      Bank 4 (68..79)  : HeadAlign, CloseZ, MidZ, Power, WpnPower, PaP Tier, AltWpnPower, Perks, Boss, Monkey, Round, ClaimReady
      Bank 5 (80..91)  : Exact [F] Prompt-In-Front-Of-Me (hasPrompt, canAfford, cost, 8-way kind, weaponPowerDelta!)
      Bank 6 (92..111) : Bunker GPS (mapX, mapZ, sinYaw, cosYaw), 6 door open bits, raw proximity beacons
                         (nearest drop, nearest border door, nearest available station), elevation Y
  - Full 15-action human controller:
      Continuous [0..3]: moveForward, moveStrafe, turnYaw, aimPitch
      Discrete  [4..14]: sprint, fire, ads, reload, knife, interact, grenade, switchWeapon,
                         jump, crouchSlide, monkeyBomb
  - Full v2.0 Operation Overdrive physics & mechanics:
      * 3D height-aware AABB collision: 1.85m standing / 1.20m crouch / 1.05m slide vs 1.45m Maintenance Vents
      * Jump & Gravity (`JUMP_VELOCITY = 5.85`, `GRAVITY = -17.0`, vaulting 0.96m sandbags/crates)
      * Tactical Sprint-Slide (`10.6/11.8 m/s`, `0.68s`, Slide-Cancel into Jump or Sprint after `0.22s`)
      * PhD Slider 4.0m explosive shockwave (`450 + round * 95` dmg, `14.5` knockback impulse!)
      * Anti-windmill Hit-Grace i-frames (`0.28s`) + 60% Ballistic Armor Vest absorption
      * Monkey Bombs (`1000 pts` at Armor Bench -> 2 decoys, `5.5s` global zombie lure + `7.0m` 3500-dmg blast)
  - Sparse-Dominant Rewards (ZERO hit-fear penalty, ZERO bossy kiting/orbital shaping!)
  - Adversarial Corner-Trap Curriculum + 32-dim RND Curiosity feature extractor
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch

from model import CRITIC_PRIVILEGED_SIZE, NN_INPUT_SIZE, RND_FEAT_SIZE

# Exact constants synced 1:1 with src/ai/Sensors.ts & src/engine/PlayerController.ts
AI_DECISION_DT = 0.05
PLAYER_EYE_OFFSET = 1.65
PLAYER_CROUCH_EYE_OFFSET = 1.05
PLAYER_SLIDE_EYE_OFFSET = 0.82
PLAYER_RADIUS = 0.38
STANDING_HEIGHT = 1.85
CROUCH_HEIGHT = 1.20
SLIDE_HEIGHT = 1.05
CEILING_Y = 4.6

GRAVITY = -17.0
JUMP_VELOCITY = 5.85
BASE_WALK_SPEED = 5.15
SPRINT_MULT = 1.52
ADS_MULT = 0.62
CROUCH_MULT = 0.60
SLIDE_INIT_SPEED = 10.6
SLIDE_INIT_SPEED_STAMIN = 11.8
SLIDE_DURATION = 0.68
SLIDE_COOLDOWN = 0.85
SLIDE_STAMINA_COST = 18.0
SLIDE_CANCEL_SPRINT_MIN = 0.22

MAX_TURN_YAW_RATE = 4.6
MAX_AIM_PITCH_RATE = 2.6
AI_PITCH_DAMPING = 2.8
HEALTH_REGEN_DELAY = 3.0
HIT_GRACE_DURATION = 0.28
MAX_PLAYER_ARMOR = 150.0
ARMOR_REFILL_COST = 1000.0
MONKEY_BOMB_COST = 1000.0
MAX_MONKEY_BOMBS = 2.0
MONKEY_FUSE_DURATION = 5.5
MONKEY_BLAST_RADIUS = 7.0
MONKEY_BLAST_DAMAGE = 3500.0
MAX_ACTIVE_HELLHOUNDS = 6

LIDAR_MAX_RANGE = 14.0
ZGAP_MAX_RANGE = 10.0
NEAR_ZOMBIE_MAX_RANGE = 24.0
HEAD_ALIGN_MAX_RANGE = 22.0
BEACON_MAX_RANGE = 28.0
DROP_MAX_RANGE = 24.0
POINTS_LOG_DENOM = math.log1p(25000.0 / 250.0)
MAX_PLAYER_VEL_NORM = 12.0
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

# 12 verified tight corner / corridor trap anchors across all 6 sectors (x, z, outward_yaw, zone_idx)
CORNER_TRAP_ANCHORS = [
    (-10.4, 3.6, -2.35, 0),     # Courtyard NW corner -> facing SE
    (10.4, 20.4, 0.78, 0),      # Courtyard SE corner -> facing NW
    (-10.4, 20.4, -0.78, 0),    # Courtyard SW corner -> facing NE
    (-24.4, 16.4, -0.78, 1),    # Armory SW corner (right beside Crouch Vent A!)
    (-13.8, -8.4, 2.35, 1),     # Armory NE corner
    (13.8, 16.4, -0.78, 2),     # Mess Hall SW corner
    (13.8, -8.4, -2.35, 2),     # Mess Hall NW corner
    (0.0, -21.8, 3.14, 3),      # Generator PaP alcove -> facing South
    (-10.2, -22.2, -2.6, 3),    # Generator NW corner (right beside Crouch Vent B!)
    (16.2, -44.2, 2.35, 4),     # Reactor Yard NE corner
    (-38.2, -8.2, -2.35, 5),    # Containment Lab NW corner
    (-27.8, 16.2, 0.78, 5),     # Containment Lab SE corner (other side of Vent A!)
]


class VectorizedZombiesEnv:
    """Fully GPU-resident batched DEAD SECTOR v3 Zombies simulator (20 Hz, 112-dim sensors, 15 actions)."""

    def __init__(
        self,
        batch_size: int,
        device: torch.device | str = "cuda",
        dt: float = AI_DECISION_DT,
        map_json_path: str | Path | None = None,
        stage: int = 0,
        max_episode_steps: int = 6000,
    ) -> None:
        self.B = int(batch_size)
        self.device = torch.device(device)
        self.dt = float(dt)
        self.stage = int(stage)  # 0=pure eval, 1=mechanics+aim+traps, 2=sparse+RND+traps, 3=authentic polish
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

        # 1. ALL 3D walking/Lidar colliders with full Y bounds (so 1.45m vents & 0.96m jumpable cover work 1:1!)
        walk_walls = [w for w in md["walls"] if w["maxY"] >= 0.35]
        doors = md["doors"]
        self.num_walk_walls = len(walk_walls)
        self.num_doors = len(doors)
        self.num_walk_cols = self.num_walk_walls + self.num_doors

        self.wcol_min_x = torch.tensor([w["minX"] for w in walk_walls] + [d["minX"] for d in doors], dtype=torch.float32, device=dev)
        self.wcol_max_x = torch.tensor([w["maxX"] for w in walk_walls] + [d["maxX"] for d in doors], dtype=torch.float32, device=dev)
        self.wcol_min_y = torch.tensor([w["minY"] for w in walk_walls] + [d["minY"] for d in doors], dtype=torch.float32, device=dev)
        self.wcol_max_y = torch.tensor([w["maxY"] for w in walk_walls] + [d["maxY"] for d in doors], dtype=torch.float32, device=dev)
        self.wcol_min_z = torch.tensor([w["minZ"] for w in walk_walls] + [d["minZ"] for d in doors], dtype=torch.float32, device=dev)
        self.wcol_max_z = torch.tensor([w["maxZ"] for w in walk_walls] + [d["maxZ"] for d in doors], dtype=torch.float32, device=dev)

        # 2. Bullet-blocking 3D colliders
        bul_walls = [w for w in md["walls"] if w.get("blocksBullets", True) and w["maxY"] >= 0.4]
        self.num_bul_walls = len(bul_walls)
        self.num_bul_cols = self.num_bul_walls + self.num_doors

        self.bcol_min_x = torch.tensor([w["minX"] for w in bul_walls] + [d["minX"] for d in doors], dtype=torch.float32, device=dev)
        self.bcol_max_x = torch.tensor([w["maxX"] for w in bul_walls] + [d["maxX"] for d in doors], dtype=torch.float32, device=dev)
        self.bcol_min_y = torch.tensor([w["minY"] for w in bul_walls] + [d["minY"] for d in doors], dtype=torch.float32, device=dev)
        self.bcol_max_y = torch.tensor([w["maxY"] for w in bul_walls] + [d["maxY"] for d in doors], dtype=torch.float32, device=dev)
        self.bcol_min_z = torch.tensor([w["minZ"] for w in bul_walls] + [d["minZ"] for d in doors], dtype=torch.float32, device=dev)
        self.bcol_max_z = torch.tensor([w["maxZ"] for w in bul_walls] + [d["maxZ"] for d in doors], dtype=torch.float32, device=dev)

        # 3. 12-Ray Lidar cosines/sines (0°, 30°, ..., 330°)
        angles = torch.arange(12, dtype=torch.float32, device=dev) * (math.pi / 6.0)
        self.lidar_cos = torch.cos(angles)
        self.lidar_sin = torch.sin(angles)

        # 4. 58-Node Bunker Nav Graph (used ONLY for authentic zombie pathfinding & spawn selection!)
        ng = md["navGraph"]
        self.num_nav_nodes = len(ng["nodes"])
        self.nav_x = torch.tensor([n["x"] for n in ng["nodes"]], dtype=torch.float32, device=dev)
        self.nav_z = torch.tensor([n["z"] for n in ng["nodes"]], dtype=torch.float32, device=dev)
        self.nav_zone = torch.tensor([n["zoneIdx"] for n in ng["nodes"]], dtype=torch.long, device=dev)
        self.nav_next_hop = torch.tensor(ng["nextHop"], dtype=torch.long, device=dev)

        self.zone_node_mask = torch.zeros((NUM_ZONES, self.num_nav_nodes), dtype=torch.bool, device=dev)
        for z_idx in range(NUM_ZONES):
            for n_id in ng["zoneNodeIndices"][z_idx]:
                self.zone_node_mask[z_idx, n_id] = True

        non_door_mask = self.nav_zone >= 0
        self.spawn_pts_x = self.nav_x[non_door_mask].clone()
        self.spawn_pts_z = self.nav_z[non_door_mask].clone()
        self.spawn_pts_zone = self.nav_zone[non_door_mask].clone()
        self.num_spawn_pts = int(self.spawn_pts_x.numel())

        # Corner trap anchors
        self.trap_x = torch.tensor([c[0] for c in CORNER_TRAP_ANCHORS], dtype=torch.float32, device=dev)
        self.trap_z = torch.tensor([c[1] for c in CORNER_TRAP_ANCHORS], dtype=torch.float32, device=dev)
        self.trap_yaw = torch.tensor([c[2] for c in CORNER_TRAP_ANCHORS], dtype=torch.float32, device=dev)
        self.trap_zone = torch.tensor([c[3] for c in CORNER_TRAP_ANCHORS], dtype=torch.long, device=dev)
        self.num_traps = len(CORNER_TRAP_ANCHORS)

        # Door metadata
        self.door_x = torch.tensor([d["x"] for d in doors], dtype=torch.float32, device=dev)
        self.door_z = torch.tensor([d["z"] for d in doors], dtype=torch.float32, device=dev)
        self.door_cost = torch.tensor([d["cost"] for d in doors], dtype=torch.float32, device=dev)
        self.door_zA = torch.tensor([ZONE_TO_IDX[d["connects"][0]] for d in doors], dtype=torch.long, device=dev)
        self.door_zB = torch.tensor([ZONE_TO_IDX[d["connects"][1]] for d in doors], dtype=torch.long, device=dev)

        # Barriers & Hellhound spawns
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

        # Weapons catalog (16 v2.0 weapons)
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

        # Interactables table (NO heuristic priorities — pure physical positions, reach & kind codes!)
        # kind codes: 0=door, 1=power, 2=perk, 3=pap, 4=wallbuy, 5=box, 6=armor_bench, 7=ammo_cache
        obj_x, obj_z, obj_cost, obj_zone, obj_kind, obj_sub, obj_reach, obj_pbonus = [], [], [], [], [], [], [], []

        for i, d in enumerate(doors):
            obj_x.append(d["x"])
            obj_z.append(d["z"])
            obj_cost.append(float(d["cost"]))
            obj_zone.append(ZONE_TO_IDX[d["connects"][0]])
            obj_kind.append(0)
            obj_sub.append(i)
            obj_reach.append(3.15)
            obj_pbonus.append(0.0)

        ps = md["powerSwitch"]
        obj_x.append(ps["x"])
        obj_z.append(ps["z"])
        obj_cost.append(0.0)
        obj_zone.append(ZONE_TO_IDX[ps["zone"]])
        obj_kind.append(1)
        obj_sub.append(0)
        obj_reach.append(2.85)
        obj_pbonus.append(0.25)

        self.perk_req_power: list[bool] = []
        self.perk_bits: list[int] = []
        for pm in md["perkMachines"]:
            spec = md["perks"][pm["id"]]
            obj_x.append(pm["x"])
            obj_z.append(pm["z"])
            obj_cost.append(float(spec["cost"]))
            obj_zone.append(ZONE_TO_IDX[pm["zone"]])
            obj_kind.append(2)
            obj_sub.append(PERK_BIT[pm["id"]])
            obj_reach.append(2.85)
            obj_pbonus.append(0.0)
            self.perk_req_power.append(bool(spec["requiresPower"]))
            self.perk_bits.append(PERK_BIT[pm["id"]])

        pap = md["packAPunch"]
        obj_x.append(pap["x"])
        obj_z.append(pap["z"])
        obj_cost.append(float(pap["cost"]))
        obj_zone.append(ZONE_TO_IDX[pap["zone"]])
        obj_kind.append(3)
        obj_sub.append(0)
        obj_reach.append(3.10)
        obj_pbonus.append(0.10)

        for wb in md["wallBuys"]:
            obj_x.append(wb["x"])
            obj_z.append(wb["z"])
            obj_cost.append(float(wb["cost"]))
            obj_zone.append(ZONE_TO_IDX[wb["zone"]])
            obj_kind.append(4)
            obj_sub.append(self.weapon_id_to_idx[wb["weaponId"]])
            obj_reach.append(2.85)
            obj_pbonus.append(0.0)

        for idx, pad in enumerate(md["mysteryBoxPads"]):
            obj_x.append(pad["x"])
            obj_z.append(pad["z"])
            obj_cost.append(950.0)
            obj_zone.append(ZONE_TO_IDX[pad["zone"]])
            obj_kind.append(5)
            obj_sub.append(idx)
            obj_reach.append(3.05)
            obj_pbonus.append(0.10)

        for idx, bench in enumerate(md.get("armorBenches", [])):
            obj_x.append(bench["x"])
            obj_z.append(bench["z"])
            obj_cost.append(ARMOR_REFILL_COST)
            obj_zone.append(ZONE_TO_IDX[bench["zone"]])
            obj_kind.append(6)
            obj_sub.append(idx)
            obj_reach.append(2.85)
            obj_pbonus.append(0.0)

        for idx, cache in enumerate(md.get("ammoCaches", [])):
            obj_x.append(cache["x"])
            obj_z.append(cache["z"])
            obj_cost.append(1000.0)
            obj_zone.append(ZONE_TO_IDX[cache["zone"]])
            obj_kind.append(7)
            obj_sub.append(idx)
            obj_reach.append(2.85)
            obj_pbonus.append(0.0)

        self.num_objs = len(obj_x)
        self.obj_x = torch.tensor(obj_x, dtype=torch.float32, device=dev)
        self.obj_z = torch.tensor(obj_z, dtype=torch.float32, device=dev)
        self.obj_cost = torch.tensor(obj_cost, dtype=torch.float32, device=dev)
        self.obj_zone = torch.tensor(obj_zone, dtype=torch.long, device=dev)
        self.obj_kind = torch.tensor(obj_kind, dtype=torch.long, device=dev)
        self.obj_sub = torch.tensor(obj_sub, dtype=torch.long, device=dev)
        self.obj_reach = torch.tensor(obj_reach, dtype=torch.float32, device=dev)
        self.obj_pbonus = torch.tensor(obj_pbonus, dtype=torch.float32, device=dev)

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
    # Monotonic Weapon Power & 3-Tier PaP Stat Helpers (1:1 with Sensors.ts & weapons.ts)
    # ========================================================================

    def _w_power(self, w_idx: torch.Tensor, tier: torch.Tensor) -> torch.Tensor:
        return (self.w_quality[w_idx] * 0.70 + tier.clamp(0, 3).float() * 0.10).clamp(0.0, 1.0)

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

    def _eye_y(self) -> torch.Tensor:
        off = torch.where(
            self.is_sliding,
            torch.full_like(self.py, PLAYER_SLIDE_EYE_OFFSET),
            torch.where(self.is_crouching, torch.full_like(self.py, PLAYER_CROUCH_EYE_OFFSET), torch.full_like(self.py, PLAYER_EYE_OFFSET)),
        )
        return self.py + off

    def _player_height(self) -> torch.Tensor:
        return torch.where(
            self.is_sliding,
            torch.full_like(self.py, SLIDE_HEIGHT),
            torch.where(self.is_crouching, torch.full_like(self.py, CROUCH_HEIGHT), torch.full_like(self.py, STANDING_HEIGHT)),
        )

    # ========================================================================
    # Reset & Adversarial Corner-Trap Curriculum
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

        self.px = torch.zeros(B, dtype=torch.float32, device=dev)
        self.py = torch.zeros(B, dtype=torch.float32, device=dev)
        self.pz = torch.zeros(B, dtype=torch.float32, device=dev)
        self.yaw = torch.zeros(B, dtype=torch.float32, device=dev)
        self.pitch = torch.zeros(B, dtype=torch.float32, device=dev)
        self.vx = torch.zeros(B, dtype=torch.float32, device=dev)
        self.vy = torch.zeros(B, dtype=torch.float32, device=dev)
        self.vz = torch.zeros(B, dtype=torch.float32, device=dev)
        self.stuck_level = torch.zeros(B, dtype=torch.float32, device=dev)

        # Full human stance & movement state
        self.is_grounded = torch.ones(B, dtype=torch.bool, device=dev)
        self.is_sprinting = torch.zeros(B, dtype=torch.bool, device=dev)
        self.is_crouching = torch.zeros(B, dtype=torch.bool, device=dev)
        self.is_sliding = torch.zeros(B, dtype=torch.bool, device=dev)
        self.slide_timer = torch.zeros(B, dtype=torch.float32, device=dev)
        self.slide_cd = torch.zeros(B, dtype=torch.float32, device=dev)
        self.slide_dir_x = torch.zeros(B, dtype=torch.float32, device=dev)
        self.slide_dir_z = torch.full((B,), -1.0, dtype=torch.float32, device=dev)
        self.phd_blast_used = torch.zeros(B, dtype=torch.bool, device=dev)
        self.prev_jump = torch.zeros(B, dtype=torch.bool, device=dev)
        self.prev_crouch = torch.zeros(B, dtype=torch.bool, device=dev)
        self.prev_sprint = torch.zeros(B, dtype=torch.bool, device=dev)
        self.prev_monkey = torch.zeros(B, dtype=torch.bool, device=dev)

        self.hp = torch.full((B,), 100.0, dtype=torch.float32, device=dev)
        self.max_hp = torch.full((B,), 100.0, dtype=torch.float32, device=dev)
        self.armor = torch.zeros(B, dtype=torch.float32, device=dev)
        self.hit_grace_t = torch.zeros(B, dtype=torch.float32, device=dev)
        self.stamina = torch.full((B,), 100.0, dtype=torch.float32, device=dev)
        self.max_stamina = torch.full((B,), 100.0, dtype=torch.float32, device=dev)
        self.sprint_exhausted = torch.zeros(B, dtype=torch.bool, device=dev)
        self.sprint_regen_delay = torch.zeros(B, dtype=torch.float32, device=dev)
        self.dmg_cd = torch.full((B,), 10.0, dtype=torch.float32, device=dev)
        self.points = torch.full((B,), 500.0, dtype=torch.float32, device=dev)
        self.total_points = torch.full((B,), 500.0, dtype=torch.float32, device=dev)
        self.done = torch.zeros(B, dtype=torch.bool, device=dev)
        self.ep_steps = torch.zeros(B, dtype=torch.long, device=dev)
        self.is_trap_ep = torch.zeros(B, dtype=torch.bool, device=dev)

        # Weapons (2 active slots + 3-tier Pack-a-Punch)
        self.w_idx = torch.zeros(B, dtype=torch.long, device=dev)
        self.w_pap_tier = torch.zeros(B, dtype=torch.long, device=dev)
        self.w2_idx = torch.full((B,), -1, dtype=torch.long, device=dev)
        self.w2_pap_tier = torch.zeros(B, dtype=torch.long, device=dev)
        self.mag = torch.zeros(B, dtype=torch.float32, device=dev)
        self.reserve = torch.zeros(B, dtype=torch.float32, device=dev)
        self.w2_mag = torch.zeros(B, dtype=torch.float32, device=dev)
        self.w2_res = torch.zeros(B, dtype=torch.float32, device=dev)
        self.best_weapon_power = torch.zeros(B, dtype=torch.float32, device=dev)

        self.reload_t = torch.zeros(B, dtype=torch.float32, device=dev)
        self.fire_cd = torch.zeros(B, dtype=torch.float32, device=dev)
        self.knife_cd = torch.zeros(B, dtype=torch.float32, device=dev)
        self.interact_cd = torch.zeros(B, dtype=torch.float32, device=dev)
        self.grenade_cd = torch.zeros(B, dtype=torch.float32, device=dev)
        self.switch_cd = torch.zeros(B, dtype=torch.float32, device=dev)
        self.grenades = torch.full((B,), 2.0, dtype=torch.float32, device=dev)

        # Monkey Bombs
        self.monkey_bombs = torch.zeros(B, dtype=torch.float32, device=dev)
        self.monkey_timer = torch.zeros(B, dtype=torch.float32, device=dev)
        self.monkey_x = torch.zeros(B, dtype=torch.float32, device=dev)
        self.monkey_z = torch.zeros(B, dtype=torch.float32, device=dev)

        # World progression + Box/PaP state machines
        self.perks_mask = torch.zeros(B, dtype=torch.long, device=dev)
        self.qr_uses = torch.zeros(B, dtype=torch.long, device=dev)
        self.doors_open = torch.zeros((B, self.num_doors), dtype=torch.bool, device=dev)
        self.zones_unlocked = torch.zeros((B, NUM_ZONES), dtype=torch.bool, device=dev)
        self.power_on = torch.zeros(B, dtype=torch.bool, device=dev)
        self.active_box_pad = torch.zeros(B, dtype=torch.long, device=dev)
        self.box_state = torch.zeros(B, dtype=torch.long, device=dev)
        self.box_timer = torch.zeros(B, dtype=torch.float32, device=dev)
        self.box_rolled_w = torch.zeros(B, dtype=torch.long, device=dev)
        self.pap_state = torch.zeros(B, dtype=torch.long, device=dev)
        self.pap_timer = torch.zeros(B, dtype=torch.float32, device=dev)
        self.pap_stored_w = torch.zeros(B, dtype=torch.long, device=dev)
        self.pap_stored_tier = torch.zeros(B, dtype=torch.long, device=dev)

        # Round & Zombies
        self.round_num = torch.ones(B, dtype=torch.long, device=dev)
        self.z_to_spawn = torch.full((B,), 6, dtype=torch.long, device=dev)
        self.brutes_to_spawn = torch.zeros(B, dtype=torch.long, device=dev)
        self.boss_to_spawn = torch.zeros(B, dtype=torch.long, device=dev)
        self.spawn_cd = torch.full((B,), 0.8, dtype=torch.float32, device=dev)
        self.between_round_t = torch.zeros(B, dtype=torch.float32, device=dev)

        self.z_alive = torch.zeros((B, MAX_ZOMBIES), dtype=torch.bool, device=dev)
        self.z_x = torch.zeros((B, MAX_ZOMBIES), dtype=torch.float32, device=dev)
        self.z_z = torch.zeros((B, MAX_ZOMBIES), dtype=torch.float32, device=dev)
        self.z_vx = torch.zeros((B, MAX_ZOMBIES), dtype=torch.float32, device=dev)
        self.z_vz = torch.zeros((B, MAX_ZOMBIES), dtype=torch.float32, device=dev)
        self.z_kb_x = torch.zeros((B, MAX_ZOMBIES), dtype=torch.float32, device=dev)
        self.z_kb_z = torch.zeros((B, MAX_ZOMBIES), dtype=torch.float32, device=dev)
        self.z_hp = torch.zeros((B, MAX_ZOMBIES), dtype=torch.float32, device=dev)
        self.z_max_hp = torch.full((B, MAX_ZOMBIES), 150.0, dtype=torch.float32, device=dev)
        self.z_speed = torch.full((B, MAX_ZOMBIES), 1.85, dtype=torch.float32, device=dev)
        self.z_head_y = torch.full((B, MAX_ZOMBIES), 1.64, dtype=torch.float32, device=dev)
        self.z_height = torch.full((B, MAX_ZOMBIES), 1.78, dtype=torch.float32, device=dev)
        self.z_radius = torch.full((B, MAX_ZOMBIES), 0.36, dtype=torch.float32, device=dev)
        self.z_atk_dmg = torch.full((B, MAX_ZOMBIES), 45.0, dtype=torch.float32, device=dev)
        self.z_atk_rng = torch.full((B, MAX_ZOMBIES), 1.52, dtype=torch.float32, device=dev)
        self.z_atk_cd = torch.zeros((B, MAX_ZOMBIES), dtype=torch.float32, device=dev)
        self.z_is_hound = torch.zeros((B, MAX_ZOMBIES), dtype=torch.bool, device=dev)
        self.z_is_brute = torch.zeros((B, MAX_ZOMBIES), dtype=torch.bool, device=dev)
        self.z_is_boss = torch.zeros((B, MAX_ZOMBIES), dtype=torch.long, device=dev)

        # Power-Ups
        self.pu_active = torch.zeros((B, MAX_POWERUPS), dtype=torch.bool, device=dev)
        self.pu_x = torch.zeros((B, MAX_POWERUPS), dtype=torch.float32, device=dev)
        self.pu_z = torch.zeros((B, MAX_POWERUPS), dtype=torch.float32, device=dev)
        self.pu_type = torch.zeros((B, MAX_POWERUPS), dtype=torch.long, device=dev)
        self.pu_timer = torch.zeros((B, MAX_POWERUPS), dtype=torch.float32, device=dev)
        self.insta_kill_t = torch.zeros(B, dtype=torch.float32, device=dev)
        self.double_pts_t = torch.zeros(B, dtype=torch.float32, device=dev)

        # Telemetry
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
        self.downgrades_cnt = torch.zeros(B, dtype=torch.float32, device=dev)
        self.pap_cnt = torch.zeros(B, dtype=torch.float32, device=dev)
        self.armor_bought_cnt = torch.zeros(B, dtype=torch.float32, device=dev)
        self.slides_cnt = torch.zeros(B, dtype=torch.float32, device=dev)
        self.phd_blasts_cnt = torch.zeros(B, dtype=torch.float32, device=dev)
        self.monkeys_used_cnt = torch.zeros(B, dtype=torch.float32, device=dev)
        self.jumps_cnt = torch.zeros(B, dtype=torch.float32, device=dev)
        self.vent_passes_cnt = torch.zeros(B, dtype=torch.float32, device=dev)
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
        self.last_zone_idx = torch.zeros(B, dtype=torch.long, device=dev)

        # Cached sensor summaries
        self.last_best_head_align = torch.zeros(B, dtype=torch.float32, device=dev)
        self.last_has_prompt = torch.zeros(B, dtype=torch.float32, device=dev)
        self.last_prompt_afford = torch.zeros(B, dtype=torch.float32, device=dev)

        self.reset_mask(torch.ones(B, dtype=torch.bool, device=dev))
        return self.get_sensors()

    def reset_mask(self, mask: torch.Tensor) -> None:
        if not mask.any():
            return

        B = self.B
        dev = self.device
        sp = self.map_data["playerSpawn"]
        m1911 = self.weapon_id_to_idx["m1911"]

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
        new_monkeys = torch.zeros(B, dtype=torch.float32, device=dev)
        new_trap = torch.zeros(B, dtype=torch.bool, device=dev)

        if self.stage in (1, 2, 3):
            mode_r = torch.rand(B, device=dev)
            if self.stage == 1:
                # 25% Adversarial Corner-Traps, 55% multi-sector combat/mechanics, 20% authentic R1
                trap_m = mode_r < 0.25
                warm_m = (mode_r >= 0.25) & (mode_r < 0.80)
            elif self.stage == 2:
                # 22% Adversarial Corner-Traps, 33% Mid/Late-Game Boss & Economy starts, 45% Authentic R1!
                trap_m = mode_r < 0.22
                warm_m = (mode_r >= 0.22) & (mode_r < 0.55)
            else:
                # Stage 3 Polish: 15% Adversarial Corner-Traps, 20% Late-Game R8-20 Chaos, 65% Authentic R1!
                trap_m = mode_r < 0.15
                warm_m = (mode_r >= 0.15) & (mode_r < 0.35)

            new_trap = trap_m
            non_r1 = trap_m | warm_m

            # Authentic R1 jitter
            r1_px = float(sp["x"]) + (torch.rand(B, device=dev) - 0.5) * 1.2
            r1_pz = float(sp["z"]) + (torch.rand(B, device=dev) - 0.5) * 1.2
            r1_yaw = (torch.rand(B, device=dev) - 0.5) * 0.6

            # Randomized multi-sector doors for warm/trap envs
            d_roll = torch.rand((B, self.num_doors), device=dev)
            w_doors = torch.zeros_like(new_doors)
            w_doors[:, 0] = d_roll[:, 0] < 0.78
            w_doors[:, 1] = d_roll[:, 1] < 0.65
            w_doors[:, 2] = w_doors[:, 0] & (d_roll[:, 2] < 0.72)
            w_doors[:, 3] = w_doors[:, 1] & (d_roll[:, 3] < 0.65)
            if self.num_doors >= 6:
                gen_ok = w_doors[:, 2] | w_doors[:, 3]
                w_doors[:, 4] = gen_ok & (d_roll[:, 4] < 0.68)
                w_doors[:, 5] = w_doors[:, 0] & (d_roll[:, 5] < 0.65)
            new_doors = torch.where(non_r1[:, None], w_doors, new_doors)

            z_un = self._compute_unlocked_zones(new_doors)
            node_ok = z_un[:, self.spawn_pts_zone].float()
            sp_idx = (torch.rand((B, self.num_spawn_pts), device=dev) * node_ok).argmax(dim=1)
            warm_px = self.spawn_pts_x[sp_idx]
            warm_pz = self.spawn_pts_z[sp_idx]
            warm_yaw = (torch.rand(B, device=dev) * 2.0 - 1.0) * math.pi

            # Corner-Trap anchor selection (only from unlocked zones!)
            trap_ok = z_un[:, self.trap_zone].float()
            t_idx = (torch.rand((B, self.num_traps), device=dev) * trap_ok).argmax(dim=1)
            tr_px = self.trap_x[t_idx]
            tr_pz = self.trap_z[t_idx]
            tr_yaw = self.trap_yaw[t_idx] + (torch.rand(B, device=dev) - 0.5) * 0.5

            new_px = torch.where(trap_m, tr_px, torch.where(warm_m, warm_px, r1_px))
            new_pz = torch.where(trap_m, tr_pz, torch.where(warm_m, warm_pz, r1_pz))
            new_yaw = torch.where(trap_m, tr_yaw, torch.where(warm_m, warm_yaw, r1_yaw))

            w_pool = self.s1_weapons if self.stage == 1 else self.s2_weapons
            w_pick = w_pool[torch.randint(0, len(w_pool), (B,), device=dev)]
            new_w_idx = torch.where(non_r1, w_pick, new_w_idx)
            pap_r = torch.rand(B, device=dev)
            w_tier = torch.where(
                pap_r < 0.14,
                torch.full((B,), 2, dtype=torch.long, device=dev),
                torch.where(pap_r < 0.42, torch.ones(B, dtype=torch.long, device=dev), torch.zeros(B, dtype=torch.long, device=dev)),
            )
            if self.stage == 1:
                w_tier = torch.zeros(B, dtype=torch.long, device=dev)
            new_w_pap_tier = torch.where(non_r1, w_tier, new_w_pap_tier)
            new_w2_idx = torch.where(non_r1, self.s1_weapons[torch.randint(0, len(self.s1_weapons), (B,), device=dev)], new_w2_idx)

            r_hi = 7 if self.stage == 1 else 21
            r_lo = 2 if self.stage == 1 else 4
            w_round = torch.randint(r_lo, r_hi, (B,), device=dev)
            new_round = torch.where(non_r1, w_round, new_round)
            is_dog = (new_round >= 5) & ((new_round % 5) == 0)
            w_zcnt = torch.where(is_dog, (6 + (new_round // 5) * 3).clamp(max=18), (18 + (new_round - 2) * 5).clamp(max=60))
            new_z_to_spawn = torch.where(non_r1, w_zcnt, new_z_to_spawn)

            w_power = non_r1 & z_un[:, 3] & (torch.rand(B, device=dev) < 0.70)
            new_power = w_power

            # Give realistic perks + Armor + PhD Slider + Monkey Bombs in warm & corner-trap starts!
            got_jug = non_r1 & (torch.rand(B, device=dev) < torch.where(trap_m, 0.85, 0.60))
            got_stam = non_r1 & (torch.rand(B, device=dev) < 0.55)
            got_phd = non_r1 & (torch.rand(B, device=dev) < torch.where(trap_m, 0.55, 0.35))
            got_spd = non_r1 & (torch.rand(B, device=dev) < 0.40)
            got_dsh = non_r1 & (torch.rand(B, device=dev) < 0.40)
            got_dt2 = non_r1 & (torch.rand(B, device=dev) < 0.40)
            new_perks = torch.where(got_jug, new_perks | PERK_BIT["juggernog"], new_perks)
            new_perks = torch.where(got_stam, new_perks | PERK_BIT["stamin_up"], new_perks)
            new_perks = torch.where(got_phd, new_perks | PERK_BIT["phd_slider"], new_perks)
            new_perks = torch.where(got_spd, new_perks | PERK_BIT["speed_cola"], new_perks)
            new_perks = torch.where(got_dsh, new_perks | PERK_BIT["deadshot"], new_perks)
            new_perks = torch.where(got_dt2, new_perks | PERK_BIT["double_tap"], new_perks)
            new_max_hp = torch.where(got_jug, torch.full_like(new_max_hp, 250.0), new_max_hp)
            new_max_stam = torch.where(got_stam, torch.full_like(new_max_stam, 200.0), new_max_stam)
            new_armor = torch.where(
                non_r1 & (torch.rand(B, device=dev) < torch.where(trap_m, 0.85, 0.55)),
                torch.full_like(new_armor, MAX_PLAYER_ARMOR),
                new_armor,
            )
            new_monkeys = torch.where(
                non_r1 & (torch.rand(B, device=dev) < torch.where(trap_m, 0.50, 0.25)),
                torch.randint(1, 3, (B,), device=dev).float(),
                new_monkeys,
            )
            pts_hi = 4500 if self.stage == 1 else 18000
            new_points = torch.where(non_r1, torch.randint(1200, pts_hi, (B,), device=dev).float(), new_points)

        # Apply masked state updates
        new_zones = self._compute_unlocked_zones(new_doors)
        self.px = torch.where(mask, new_px, self.px)
        self.py = torch.where(mask, torch.zeros_like(self.py), self.py)
        self.pz = torch.where(mask, new_pz, self.pz)
        self.yaw = torch.where(mask, new_yaw, self.yaw)
        self.pitch = torch.where(mask, new_pitch, self.pitch)
        self.vx = torch.where(mask, torch.zeros_like(self.vx), self.vx)
        self.vy = torch.where(mask, torch.zeros_like(self.vy), self.vy)
        self.vz = torch.where(mask, torch.zeros_like(self.vz), self.vz)
        self.stuck_level = torch.where(mask, torch.zeros_like(self.stuck_level), self.stuck_level)

        self.is_grounded = torch.where(mask, torch.ones_like(self.is_grounded), self.is_grounded)
        self.is_sprinting = torch.where(mask, torch.zeros_like(self.is_sprinting), self.is_sprinting)
        self.is_crouching = torch.where(mask, torch.zeros_like(self.is_crouching), self.is_crouching)
        self.is_sliding = torch.where(mask, torch.zeros_like(self.is_sliding), self.is_sliding)
        self.slide_timer = torch.where(mask, torch.zeros_like(self.slide_timer), self.slide_timer)
        self.slide_cd = torch.where(mask, torch.zeros_like(self.slide_cd), self.slide_cd)
        self.phd_blast_used = torch.where(mask, torch.zeros_like(self.phd_blast_used), self.phd_blast_used)
        self.prev_jump = torch.where(mask, torch.zeros_like(self.prev_jump), self.prev_jump)
        self.prev_crouch = torch.where(mask, torch.zeros_like(self.prev_crouch), self.prev_crouch)
        self.prev_sprint = torch.where(mask, torch.zeros_like(self.prev_sprint), self.prev_sprint)
        self.prev_monkey = torch.where(mask, torch.zeros_like(self.prev_monkey), self.prev_monkey)

        self.max_hp = torch.where(mask, new_max_hp, self.max_hp)
        self.hp = torch.where(mask, new_max_hp, self.hp)
        self.armor = torch.where(mask, new_armor, self.armor)
        self.hit_grace_t = torch.where(mask, torch.zeros_like(self.hit_grace_t), self.hit_grace_t)
        self.max_stamina = torch.where(mask, new_max_stam, self.max_stamina)
        self.stamina = torch.where(mask, new_max_stam, self.stamina)
        self.sprint_exhausted = torch.where(mask, torch.zeros_like(self.sprint_exhausted), self.sprint_exhausted)
        self.sprint_regen_delay = torch.where(mask, torch.zeros_like(self.sprint_regen_delay), self.sprint_regen_delay)
        self.dmg_cd = torch.where(mask, torch.full_like(self.dmg_cd, 10.0), self.dmg_cd)
        self.points = torch.where(mask, new_points, self.points)
        self.total_points = torch.where(mask, new_points, self.total_points)
        self.done = torch.where(mask, torch.zeros_like(self.done), self.done)
        self.ep_steps = torch.where(mask, torch.zeros_like(self.ep_steps), self.ep_steps)
        self.is_trap_ep = torch.where(mask, new_trap, self.is_trap_ep)

        self.w_idx = torch.where(mask, new_w_idx, self.w_idx)
        self.w_pap_tier = torch.where(mask, new_w_pap_tier, self.w_pap_tier)
        self.w2_idx = torch.where(mask, new_w2_idx, self.w2_idx)
        self.w2_pap_tier = torch.where(mask, new_w2_pap_tier, self.w2_pap_tier)
        self.mag = torch.where(mask, self._w_mag_max(new_w_idx, new_w_pap_tier), self.mag)
        self.reserve = torch.where(mask, self._w_res_max(new_w_idx, new_w_pap_tier), self.reserve)
        safe_w2 = new_w2_idx.clamp(min=0)
        self.w2_mag = torch.where(mask, torch.where(new_w2_idx >= 0, self.w_mag[safe_w2], torch.zeros_like(self.w2_mag)), self.w2_mag)
        self.w2_res = torch.where(mask, torch.where(new_w2_idx >= 0, self.w_res[safe_w2], torch.zeros_like(self.w2_res)), self.w2_res)
        self.best_weapon_power = torch.where(mask, self._w_power(new_w_idx, new_w_pap_tier), self.best_weapon_power)

        self.reload_t = torch.where(mask, torch.zeros_like(self.reload_t), self.reload_t)
        self.reload_start_safe = torch.where(mask, torch.zeros_like(self.reload_start_safe), self.reload_start_safe)
        self.reload_start_low = torch.where(mask, torch.zeros_like(self.reload_start_low), self.reload_start_low)
        self.fire_cd = torch.where(mask, torch.zeros_like(self.fire_cd), self.fire_cd)
        self.knife_cd = torch.where(mask, torch.zeros_like(self.knife_cd), self.knife_cd)
        self.interact_cd = torch.where(mask, torch.zeros_like(self.interact_cd), self.interact_cd)
        self.grenade_cd = torch.where(mask, torch.zeros_like(self.grenade_cd), self.grenade_cd)
        self.switch_cd = torch.where(mask, torch.zeros_like(self.switch_cd), self.switch_cd)
        self.grenades = torch.where(mask, torch.full_like(self.grenades, 2.0), self.grenades)
        self.monkey_bombs = torch.where(mask, new_monkeys, self.monkey_bombs)
        self.monkey_timer = torch.where(mask, torch.zeros_like(self.monkey_timer), self.monkey_timer)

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
        self.spawn_cd = torch.where(mask, torch.full_like(self.spawn_cd, 0.35 if self.stage in (1, 2) else 0.8), self.spawn_cd)
        self.between_round_t = torch.where(mask, torch.zeros_like(self.between_round_t), self.between_round_t)
        self.last_zone_idx = torch.where(mask, self._get_zone_idx(new_px, new_pz), self.last_zone_idx)

        m2 = mask[:, None]
        self.z_alive = torch.where(m2, torch.zeros_like(self.z_alive), self.z_alive)
        self.z_is_boss = torch.where(m2, torch.zeros_like(self.z_is_boss), self.z_is_boss)
        self.z_vx = torch.where(m2, torch.zeros_like(self.z_vx), self.z_vx)
        self.z_vz = torch.where(m2, torch.zeros_like(self.z_vz), self.z_vz)
        self.z_kb_x = torch.where(m2, torch.zeros_like(self.z_kb_x), self.z_kb_x)
        self.z_kb_z = torch.where(m2, torch.zeros_like(self.z_kb_z), self.z_kb_z)
        self.pu_active = torch.where(m2, torch.zeros_like(self.pu_active), self.pu_active)
        self.insta_kill_t = torch.where(mask, torch.zeros_like(self.insta_kill_t), self.insta_kill_t)
        self.double_pts_t = torch.where(mask, torch.zeros_like(self.double_pts_t), self.double_pts_t)

        for attr in (
            "survival_t", "kills", "headshots", "melee_kills", "grenade_kills",
            "shots_fired", "shots_hit", "wall_shots", "doors_opened_cnt",
            "perks_bought_cnt", "weapons_bought_cnt", "downgrades_cnt", "pap_cnt",
            "armor_bought_cnt", "slides_cnt", "phd_blasts_cnt", "monkeys_used_cnt",
            "jumps_cnt", "vent_passes_cnt", "boss_kills", "pu_collected_cnt",
            "kite_good_ticks", "kite_threat_ticks", "nav_clean_ticks", "nav_move_ticks",
            "safe_reloads", "total_reloads",
        ):
            t = getattr(self, attr)
            setattr(self, attr, torch.where(mask, torch.zeros_like(t), t))

        # Spawn immediate corner-trap semicircle for trap envs!
        trap_reset = mask & new_trap
        if trap_reset.any():
            self._spawn_corner_trap_ring(trap_reset)

        # Spawn immediate combat targets for Stage 1 non-trap envs
        if self.stage == 1:
            non_trap_s1 = mask & (~new_trap)
            if non_trap_s1.any():
                self._prespawn_zombies(non_trap_s1, count=4)

    def _spawn_corner_trap_ring(self, trap_mask: torch.Tensor) -> None:
        """
        Spawns 8 fast zombies in a tightening semicircle (2.2m..4.8m) blocking the player's
        corner exit — forcing the policy to learn tactical hit-tanking (i-frames + armor),
        sprint-sliding / PhD blasting, jumping, or Monkey Bombing through escape gaps!
        """
        B = self.B
        dev = self.device
        ring_n = 8
        sin_y = torch.sin(self.yaw)
        cos_y = torch.cos(self.yaw)
        fwd_x, fwd_z = -sin_y, -cos_y
        right_x, right_z = cos_y, -sin_y

        r_f = self.round_num.float()
        base_hp = (150.0 + (r_f - 1.0) * 100.0).clamp(max=1800.0)
        z_spd = (2.6 + r_f * 0.14).clamp(max=4.6)

        for k in range(ring_n):
            # Spread across [-75°, +75°] in front of player's corner exit, leaving subtle dynamic gaps!
            ang = ((k / float(ring_n - 1)) - 0.5) * 2.6 + (torch.rand(B, device=dev) - 0.5) * 0.28
            rad = 2.3 + torch.rand(B, device=dev) * 2.4
            dir_x = fwd_x * torch.cos(ang) + right_x * torch.sin(ang)
            dir_z = fwd_z * torch.cos(ang) + right_z * torch.sin(ang)
            zx = (self.px + dir_x * rad).clamp(-39.0, 25.0)
            zz = (self.pz + dir_z * rad).clamp(-45.0, 21.0)

            self.z_alive[:, k] = torch.where(trap_mask, torch.ones(B, dtype=torch.bool, device=dev), self.z_alive[:, k])
            self.z_x[:, k] = torch.where(trap_mask, zx, self.z_x[:, k])
            self.z_z[:, k] = torch.where(trap_mask, zz, self.z_z[:, k])
            self.z_hp[:, k] = torch.where(trap_mask, base_hp, self.z_hp[:, k])
            self.z_max_hp[:, k] = torch.where(trap_mask, base_hp, self.z_max_hp[:, k])
            self.z_speed[:, k] = torch.where(trap_mask, z_spd, self.z_speed[:, k])
            self.z_head_y[:, k] = torch.where(trap_mask, torch.full((B,), 1.64, device=dev), self.z_head_y[:, k])
            self.z_height[:, k] = torch.where(trap_mask, torch.full((B,), 1.78, device=dev), self.z_height[:, k])
            self.z_radius[:, k] = torch.where(trap_mask, torch.full((B,), 0.36, device=dev), self.z_radius[:, k])
            self.z_atk_dmg[:, k] = torch.where(trap_mask, torch.full((B,), 45.0, device=dev), self.z_atk_dmg[:, k])
            self.z_atk_rng[:, k] = torch.where(trap_mask, torch.full((B,), 1.52, device=dev), self.z_atk_rng[:, k])
            self.z_atk_cd[:, k] = torch.where(trap_mask, torch.full((B,), 0.35, device=dev), self.z_atk_cd[:, k])
            self.z_is_hound[:, k] = torch.where(trap_mask, torch.zeros(B, dtype=torch.bool, device=dev), self.z_is_hound[:, k])
            self.z_is_brute[:, k] = torch.where(trap_mask, torch.zeros(B, dtype=torch.bool, device=dev), self.z_is_brute[:, k])
            self.z_is_boss[:, k] = torch.where(trap_mask, torch.zeros(B, dtype=torch.long, device=dev), self.z_is_boss[:, k])

        self.z_to_spawn = torch.where(trap_mask, (self.z_to_spawn - ring_n).clamp(min=2), self.z_to_spawn)

    def _prespawn_zombies(self, mask: torch.Tensor, count: int) -> None:
        for _ in range(count):
            can = mask & (self.z_to_spawn > 0) & (self.z_alive.sum(dim=1) < MAX_ZOMBIES)
            if not can.any():
                break
            self._spawn_one_zombie_batch(can)

    def _compute_unlocked_zones(self, doors_open: torch.Tensor) -> torch.Tensor:
        B = doors_open.shape[0]
        z = torch.zeros((B, NUM_ZONES), dtype=torch.bool, device=doors_open.device)
        z[:, 0] = True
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
        return (self.doors_open.long() * self.door_bits[None, :]).sum(dim=1)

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

    def _nearest_nav_node_in_zone(self, x: torch.Tensor, z: torch.Tensor, zone_idx: torch.Tensor) -> torch.Tensor:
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
    # Height-Aware 12-Ray Egocentric Lidar & Exact 3D Line-of-Sight Kernels
    # ========================================================================

    def _cast_lidar_12(
        self,
        fwd_x: torch.Tensor,
        fwd_z: torch.Tensor,
        right_x: torch.Tensor,
        right_z: torch.Tensor,
    ) -> torch.Tensor:
        """Pure CUDA height-aware 12-ray Lidar matching `Sensors.ts` `castLidar12()` 1:1."""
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
        ok_x = has_x | ((ox >= self.wcol_min_x[None, None, :]) & (ox <= self.wcol_max_x[None, None, :]))

        t1z = (self.wcol_min_z[None, None, :] - oz) * inv_z
        t2z = (self.wcol_max_z[None, None, :] - oz) * inv_z
        tz_min = torch.where(has_z, torch.minimum(t1z, t2z), torch.full_like(t1z, -1e9))
        tz_max = torch.where(has_z, torch.maximum(t1z, t2z), torch.full_like(t1z, 1e9))
        ok_z = has_z | ((oz >= self.wcol_min_z[None, None, :]) & (oz <= self.wcol_max_z[None, None, :]))

        t_enter = torch.maximum(tx_min, tz_min)
        t_exit = torch.minimum(tx_max, tz_max)

        # Height-aware filter: crouching/sliding reveals 1.45m vents; jumping clears 0.96m cover!
        lidar_min_y = (self.py + 0.40)[:, None]
        lidar_max_y = (
            self.py
            + torch.where(
                self.is_sliding,
                torch.full_like(self.py, 1.08),
                torch.where(self.is_crouching, torch.full_like(self.py, 1.25), torch.full_like(self.py, 1.90)),
            )
        )[:, None]
        y_overlap = (self.wcol_max_y[None, :] > lidar_min_y) & (self.wcol_min_y[None, :] < lidar_max_y)
        active = (self._active_walk_mask() & y_overlap)[:, None, :]

        hit = active & ok_x & ok_z & (t_enter <= t_exit) & (t_exit >= 0.0) & (t_enter < LIDAR_MAX_RANGE)
        hit_dist = torch.where(hit, t_enter.clamp(min=0.0), torch.full_like(t_enter, LIDAR_MAX_RANGE))
        min_dist = hit_dist.min(dim=2).values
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
        wall_t = hit_t.min(dim=2).values

        t_floor = torch.where(dy < -1e-6, -oy / torch.where(dy < -1e-6, dy, -torch.ones_like(dy)), max_t)
        wall_t = torch.minimum(wall_t, t_floor.clamp(min=0.0))
        return wall_t

    def _has_head_los_3d(self, tx: torch.Tensor, ty: torch.Tensor, tz: torch.Tensor) -> torch.Tensor:
        B, K = tx.shape
        ox = self.px[:, None].expand(B, K)
        oy = self._eye_y()[:, None].expand(B, K)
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
    # Unbiased Interactables State & Exact [F] Prompt-In-Front-Of-Me
    # ========================================================================

    def _compute_interactable_tables(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Pure-CUDA vectorized interactable tables matching GameEngine.ts & Interactables.ts 1:1.
        Returns:
          prompt_valid  [B, N]  valid for Bank 5 [F] prompt when in reach & same zone
          station_av    [B, N]  valid for Bank 6 unbiased nearest-station beacon
          dyn_cost      [B, N]
          wpn_delta     [B, N]  exact candidate - active weapon power delta (or empty-slot bonus)
          is_wb_ammo    [B, N]  True when wall-buy is already owned -> ammo_refill kind!
          dyn_pbonus    [B, N]
        """
        B = self.B
        dev = self.device
        p_zone = self._get_zone_idx(self.px, self.pz)
        # Reachable zones include door-unlocked zones PLUS current zone (Crouch Vent parity!)
        reachable = self.zones_unlocked.clone()
        reachable[self.row_idx, p_zone] = True
        zone_ok = reachable[:, self.obj_zone]

        cost = self.obj_cost[None, :].expand(B, -1)
        pbonus = self.obj_pbonus[None, :].expand(B, -1)
        active_power = self._w_power(self.w_idx, self.w_pap_tier)[:, None]
        has_empty_slot = (self.w2_idx < 0)[:, None]
        max_r = self._w_res_max(self.w_idx, self.w_pap_tier)[:, None]

        # Doors (kind == 0)
        d_open = self.doors_open[:, self.obj_sub_door]
        d_za = reachable[:, self.door_zA[self.obj_sub_door]]
        d_zb = reachable[:, self.door_zB[self.obj_sub_door]]
        door_av = (~d_open) & (d_za | d_zb)

        # Power (kind == 1)
        pow_av = (~self.power_on[:, None]) & zone_ok

        # Perks (kind == 2)
        perk_owned = (self.perks_mask[:, None] & self.obj_sub[None, :]) != 0
        perk_pow_ok = (~self.obj_perk_req_pow[None, :]) | self.power_on[:, None]
        perk_qr_ok = (~self.obj_is_qr[None, :]) | (self.qr_uses[:, None] < 3)
        perk_av = zone_ok & perk_pow_ok & (~perk_owned) & perk_qr_ok

        # Pack-a-Punch (kind == 3)
        pap_ready = (self.pap_state == 2)[:, None]
        pap_idle = (self.pap_state == 0)[:, None]
        pap_av = self.power_on[:, None] & zone_ok & (pap_ready | (pap_idle & (self.w_pap_tier[:, None] < 3)))
        pap_cost = torch.where(pap_ready, 0.0, self._pap_next_cost(self.w_pap_tier)[:, None])
        pap_pb = torch.where(pap_ready, 0.40, 0.10)

        # Wall-Buys (kind == 4)
        holds_1 = self.w_idx[:, None] == self.obj_sub_w[None, :]
        holds_2 = self.w2_idx[:, None] == self.obj_sub_w[None, :]
        wb_owned = holds_1 | holds_2
        wb_needs_ammo = (holds_1 & (self.reserve[:, None] < max_r)) | (holds_2 & (self.w2_res[:, None] < self._w_res_max(self.w2_idx.clamp(min=0), self.w2_pap_tier)[:, None]))
        wb_low_ammo = holds_1 & (self.reserve[:, None] < (max_r * 0.45))
        wb_prompt_av = zone_ok & ((~wb_owned) | wb_needs_ammo)
        wb_station_av = zone_ok & (wb_low_ammo | ((~wb_owned) & has_empty_slot))
        wb_ammo_cost = torch.where(holds_1 & (self.w_pap_tier[:, None] > 0), 4500.0, torch.floor(cost * 0.5))
        wb_cost = torch.where(wb_owned, wb_ammo_cost, cost)
        wb_pwr = self._w_power(self.obj_sub_w, torch.zeros_like(self.obj_sub_w))[None, :]
        wb_delta = torch.where(
            wb_owned,
            torch.zeros_like(wb_pwr),
            torch.where(has_empty_slot, torch.maximum(torch.full_like(wb_pwr, 0.35), wb_pwr), (wb_pwr - active_power).clamp(-1.0, 1.0)),
        )

        # Mystery Box (kind == 5)
        box_ready = (self.box_state == 2)[:, None]
        box_idle = (self.box_state == 0)[:, None]
        box_active = self.active_box_pad[:, None] == self.obj_sub[None, :]
        box_prompt_av = zone_ok & box_active & (box_ready | box_idle)
        box_station_av = zone_ok & box_active & (box_ready | (box_idle & has_empty_slot))
        box_cost = torch.where(box_ready, 0.0, cost)
        box_pb = torch.where(box_ready, 0.35, 0.10)
        rolled_pwr = self._w_power(self.box_rolled_w, torch.zeros_like(self.box_rolled_w))[:, None]
        box_delta_ready = torch.where(has_empty_slot, torch.maximum(torch.full_like(rolled_pwr, 0.40), rolled_pwr), (rolled_pwr - active_power).clamp(-1.0, 1.0))
        box_delta_idle = torch.where(has_empty_slot, torch.full_like(active_power, 0.45), (0.55 - active_power).clamp(-1.0, 1.0))
        box_delta = torch.where(box_ready, box_delta_ready, box_delta_idle)

        # Armor & Tactical Bench (kind == 6: Armor Plates -> Monkey Bombs!)
        needs_armor_any = self.armor[:, None] < MAX_PLAYER_ARMOR
        needs_monkey = self.monkey_bombs[:, None] < MAX_MONKEY_BOMBS
        armor_prompt_av = zone_ok & (needs_armor_any | needs_monkey)
        armor_station_av = zone_ok & ((self.armor[:, None] < MAX_PLAYER_ARMOR * 0.70) | needs_monkey)

        # Ammo Cache Crates (kind == 7)
        ammo_prompt_av = zone_ok & (self.reserve[:, None] < max_r)
        ammo_station_av = zone_ok & (self.reserve[:, None] < (max_r * 0.45))
        ammo_cost = self._ammo_cache_cost(self.w_idx, self.w_pap_tier)[:, None]

        prompt_valid = (
            (self.obj_is_door[None, :] & door_av)
            | (self.obj_is_power[None, :] & pow_av)
            | (self.obj_is_perk[None, :] & perk_av)
            | (self.obj_is_pap[None, :] & pap_av)
            | (self.obj_is_wb[None, :] & wb_prompt_av)
            | (self.obj_is_box[None, :] & box_prompt_av)
            | (self.obj_is_armor[None, :] & armor_prompt_av)
            | (self.obj_is_ammo[None, :] & ammo_prompt_av)
        )
        station_av = (
            (self.obj_is_power[None, :] & pow_av)
            | (self.obj_is_perk[None, :] & perk_av)
            | (self.obj_is_pap[None, :] & pap_av)
            | (self.obj_is_wb[None, :] & wb_station_av)
            | (self.obj_is_box[None, :] & box_station_av)
            | (self.obj_is_armor[None, :] & armor_station_av)
            | (self.obj_is_ammo[None, :] & ammo_station_av)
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
        wpn_delta = torch.where(
            self.obj_is_wb[None, :], wb_delta,
            torch.where(
                self.obj_is_box[None, :], box_delta,
                torch.where(self.obj_is_pap[None, :], torch.full_like(wb_delta, 0.15), torch.zeros_like(wb_delta)),
            ),
        )
        dyn_pbonus = torch.where(
            self.obj_is_pap[None, :], pap_pb,
            torch.where(self.obj_is_box[None, :], box_pb, pbonus),
        )
        is_wb_ammo = self.obj_is_wb[None, :] & wb_owned
        return prompt_valid, station_av, dyn_cost, wpn_delta, is_wb_ammo, dyn_pbonus

    def get_sensors(self) -> torch.Tensor:
        """Computes exact 112-dim unassisted egocentric sensor tensor [B, 112] matching `Sensors.ts` 1:1."""
        B = self.B
        dev = self.device
        row_idx = self.row_idx
        s = torch.zeros((B, NN_INPUT_SIZE), dtype=torch.float32, device=dev)

        cur_mag_size = self._w_mag_max(self.w_idx, self.w_pap_tier)
        cur_max_res = self._w_res_max(self.w_idx, self.w_pap_tier)
        eye_y = self._eye_y()

        sin_y = torch.sin(self.yaw)
        cos_y = torch.cos(self.yaw)
        fwd_x, fwd_z = -sin_y, -cos_y
        right_x, right_z = cos_y, -sin_y

        cos_p = torch.cos(self.pitch)
        look_x = fwd_x * cos_p
        look_y = torch.sin(self.pitch)
        look_z = fwd_z * cos_p

        # Bank 0 (0..19): Self vitals, armor, i-frames, stance, resources & kinesthetics
        s[:, 0] = (self.hp / self.max_hp.clamp(min=1.0)).clamp(0.0, 1.0)
        s[:, 1] = (self.armor / MAX_PLAYER_ARMOR).clamp(0.0, 1.0)
        s[:, 2] = (self.hit_grace_t > 0.0).float()
        s[:, 3] = (self.stamina / self.max_stamina.clamp(min=1.0)).clamp(0.0, 1.0)
        s[:, 4] = (self.mag / cur_mag_size.clamp(min=1.0)).clamp(0.0, 1.0)
        s[:, 5] = (self.reserve / cur_max_res.clamp(min=1.0)).clamp(0.0, 1.0)
        s[:, 6] = (self.reload_t > 0.0).float()
        s[:, 7] = (self.grenades / 4.0).clamp(0.0, 1.0)
        s[:, 8] = (self.monkey_bombs / MAX_MONKEY_BOMBS).clamp(0.0, 1.0)
        s[:, 9] = (torch.log1p(self.points.clamp(min=0.0) / 250.0) / POINTS_LOG_DENOM).clamp(0.0, 1.0)
        s[:, 10] = ((self.vx * right_x + self.vz * right_z) / MAX_PLAYER_VEL_NORM).clamp(-1.0, 1.0)
        s[:, 11] = ((self.vx * fwd_x + self.vz * fwd_z) / MAX_PLAYER_VEL_NORM).clamp(-1.0, 1.0)
        s[:, 12] = (self.pitch / MAX_PITCH_NORM).clamp(-1.0, 1.0)
        s[:, 13] = self.stuck_level.clamp(0.0, 1.0)
        s[:, 14] = self.is_sliding.float()
        s[:, 15] = self.is_crouching.float()
        s[:, 16] = self.is_grounded.float()
        s[:, 17] = ((self.slide_cd <= 0.0) & (self.stamina >= SLIDE_STAMINA_COST)).float()
        s[:, 18] = ((self.perks_mask & PERK_BIT["juggernog"]) != 0).float()
        s[:, 19] = ((self.perks_mask & PERK_BIT["phd_slider"]) != 0).float()

        # Bank 1 (20..43): Top-3 nearest living zombies x 8 features
        z_dx = self.z_x - self.px[:, None]
        z_dz = self.z_z - self.pz[:, None]
        z_dist_sq = z_dx * z_dx + z_dz * z_dz
        z_dist = torch.sqrt(z_dist_sq.clamp(min=1e-8))

        masked_d2 = torch.where(self.z_alive, z_dist_sq, torch.full_like(z_dist_sq, 1e9))
        top3_d2, top3_idx = torch.topk(masked_d2, k=3, dim=1, largest=False)
        top3_valid = top3_d2 < 1e8

        z_dy = self.z_head_y - eye_y[:, None]
        dist3d_sq = z_dist_sq + z_dy * z_dy
        dist3d = torch.sqrt(dist3d_sq.clamp(min=1e-8))
        proj = z_dx * look_x[:, None] + z_dy * look_y[:, None] + z_dz * look_z[:, None]
        in_cone = self.z_alive & (z_dist <= HEAD_ALIGN_MAX_RANGE) & (proj > 0.0) & ((proj / dist3d) > 0.25)
        perp_sq = (dist3d_sq - proj * proj).clamp(min=0.0)
        sigma = 0.34 + self.z_radius * 0.22
        align_all = torch.where(in_cone, torch.exp(-perp_sq / (sigma * sigma)), torch.zeros_like(perp_sq))
        top3_align_val, top3_align_idx = torch.topk(align_all, k=3, dim=1, largest=True)

        los_idx = torch.cat([top3_idx, top3_align_idx], dim=1)
        los_tx = torch.gather(self.z_x, 1, los_idx)
        los_ty = torch.gather(self.z_head_y, 1, los_idx)
        los_tz = torch.gather(self.z_z, 1, los_idx)
        los_flags = self._has_head_los_3d(los_tx, los_ty, los_tz)
        top3_los = los_flags[:, :3] & top3_valid
        align_los = los_flags[:, 3:]

        best_head_align = torch.where(align_los, top3_align_val, torch.zeros_like(top3_align_val)).max(dim=1).values.clamp(0.0, 1.0)
        self.last_best_head_align = best_head_align

        t_dx = torch.gather(z_dx, 1, top3_idx)
        t_dz = torch.gather(z_dz, 1, top3_idx)
        t_dist = torch.sqrt(top3_d2.clamp(min=1e-8))
        inv_t = torch.where(t_dist > 1e-4, 1.0 / t_dist, torch.zeros_like(t_dist))
        t_right = ((t_dx * right_x[:, None] + t_dz * right_z[:, None]) * inv_t).clamp(-1.0, 1.0)
        t_fwd = ((t_dx * fwd_x[:, None] + t_dz * fwd_z[:, None]) * inv_t).clamp(-1.0, 1.0)
        t_yaw_err = (torch.atan2(-t_right, t_fwd) / math.pi).clamp(-1.0, 1.0)

        t_head_y = torch.gather(self.z_head_y, 1, top3_idx)
        t_target_pitch = torch.atan2(t_head_y - eye_y[:, None], t_dist.clamp(min=0.25))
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

        f_dist = torch.where(top3_valid, (t_dist / NEAR_ZOMBIE_MAX_RANGE).clamp(0.0, 1.0), 1.0)
        f_right = torch.where(top3_valid, t_right, 0.0)
        f_fwd = torch.where(top3_valid, t_fwd, 0.0)
        f_yerr = torch.where(top3_valid, t_yaw_err, 0.0)
        f_perr = torch.where(top3_valid, t_pitch_err, 0.0)
        f_los = top3_los.float()
        f_spd = torch.where(top3_valid, t_spd, 0.0)
        f_cls = torch.where(top3_valid, t_closing, 0.0)
        s[:, 20:44] = torch.stack([f_dist, f_right, f_fwd, f_yerr, f_perr, f_los, f_spd, f_cls], dim=2).reshape(B, 24)

        # Bank 2 (44..55): Height-aware 12-ray Lidar
        s[:, 44:56] = self._cast_lidar_12(fwd_x, fwd_z, right_x, right_z)

        # Bank 3 (56..67): 360-deg 12-sector Zombie-Gap / Threat-Density Radar (exact 1:1 with Sensors.ts!)
        in_gap = self.z_alive & (z_dist_sq <= ZGAP_MAX_RANGE * ZGAP_MAX_RANGE)
        z_lr = z_dx * right_x[:, None] + z_dz * right_z[:, None]
        z_lf = z_dx * fwd_x[:, None] + z_dz * fwd_z[:, None]
        ang = torch.atan2(z_lr, z_lf)
        ang = torch.where(ang < 0.0, ang + 2.0 * math.pi, ang)
        sector_idx = (torch.floor((ang + math.pi / 12.0) * (6.0 / math.pi)).long() % 12).clamp(0, 11)
        prox = (1.0 - (z_dist / ZGAP_MAX_RANGE).clamp(0.0, 1.0)).clamp(min=0.0)
        gap_w = torch.where(in_gap, prox * torch.sqrt(prox.clamp(min=0.0)), torch.zeros_like(prox))
        zgap = torch.zeros((B, 12), dtype=torch.float32, device=dev)
        zgap.scatter_add_(1, sector_idx, gap_w)
        s[:, 56:68] = zgap.clamp(0.0, 1.0)

        # Bank 4 (68..79): Combat, loadout & world context
        s[:, 68] = best_head_align
        s[:, 69] = ((self.z_alive & (z_dist_sq <= 16.0)).float().sum(dim=1) / 6.0).clamp(0.0, 1.0)
        s[:, 70] = ((self.z_alive & (z_dist_sq <= 81.0)).float().sum(dim=1) / 12.0).clamp(0.0, 1.0)
        s[:, 71] = self.power_on.float()
        s[:, 72] = self._w_power(self.w_idx, self.w_pap_tier)
        s[:, 73] = (self.w_pap_tier.float() / 3.0).clamp(0.0, 1.0)
        alt_has_ammo = (self.w2_idx >= 0) & ((self.w2_mag + self.w2_res) > 0.0)
        s[:, 74] = torch.where(alt_has_ammo, self._w_power(self.w2_idx.clamp(min=0), self.w2_pap_tier), torch.zeros(B, device=dev))
        # Popcount of 8-bit perks_mask
        perks_cnt = torch.zeros(B, dtype=torch.float32, device=dev)
        for bit in PERK_BIT.values():
            perks_cnt = perks_cnt + ((self.perks_mask & bit) != 0).float()
        s[:, 75] = (perks_cnt / 8.0).clamp(0.0, 1.0)
        s[:, 76] = (self.z_alive & (self.z_is_boss > 0)).any(dim=1).float()
        s[:, 77] = (self.monkey_timer > 0.0).float()
        s[:, 78] = (self.round_num.float() / 25.0).clamp(0.0, 1.0)
        s[:, 79] = ((self.pap_state == 2) | (self.box_state == 2)).float()

        # Bank 5 (80..91): Exact [F] Prompt-In-Front-Of-Me
        prompt_valid, station_av, dyn_cost, wpn_delta, is_wb_ammo, dyn_pbonus = self._compute_interactable_tables()
        odx = self.obj_x[None, :] - self.px[:, None]
        odz = self.obj_z[None, :] - self.pz[:, None]
        od2 = odx * odx + odz * odz
        od = torch.sqrt(od2.clamp(min=1e-8))

        p_zone = self._get_zone_idx(self.px, self.pz)
        same_zone_ok = self.obj_is_door[None, :] | (self.obj_zone[None, :] == p_zone[:, None])
        dot_fwd = (odx * fwd_x[:, None] + odz * fwd_z[:, None]) / od.clamp(min=1e-4)
        facing_ok = (od <= 1.35) | (dot_fwd >= 0.1)
        in_prompt = prompt_valid & same_zone_ok & (od <= self.obj_reach[None, :]) & facing_ok
        p_score = torch.where(in_prompt, od - dot_fwd * 1.45 - dyn_pbonus, torch.full_like(od, 1e9))
        best_ps, best_pi = p_score.min(dim=1)
        has_pr = best_ps < 1e8

        pr_cost = dyn_cost[row_idx, best_pi]
        pr_afford = has_pr & (self.points >= pr_cost)
        pr_kind = self.obj_kind[best_pi]
        pr_is_wb_ammo = is_wb_ammo[row_idx, best_pi]
        pr_delta = wpn_delta[row_idx, best_pi]

        s[:, 80] = has_pr.float()
        s[:, 81] = pr_afford.float()
        s[:, 82] = torch.where(has_pr, (torch.log1p(pr_cost.clamp(min=0.0) / 250.0) / POINTS_LOG_DENOM).clamp(0.0, 1.0), 0.0)
        s[:, 83] = (has_pr & (pr_kind == 0)).float()  # door
        s[:, 84] = (has_pr & (pr_kind == 1)).float()  # power
        s[:, 85] = (has_pr & (pr_kind == 2)).float()  # perk
        s[:, 86] = (has_pr & (pr_kind == 3)).float()  # pap
        s[:, 87] = (has_pr & (pr_kind == 6)).float()  # armor_bench (Armor / Monkey Bombs)
        s[:, 88] = (has_pr & ((pr_kind == 7) | pr_is_wb_ammo)).float()  # ammo_refill
        s[:, 89] = (has_pr & (pr_kind == 4) & (~pr_is_wb_ammo)).float()  # wallbuy_gun
        s[:, 90] = (has_pr & (pr_kind == 5)).float()  # mysterybox
        s[:, 91] = torch.where(has_pr, pr_delta.clamp(-1.0, 1.0), 0.0)

        self.last_has_prompt = s[:, 80]
        self.last_prompt_afford = s[:, 81]

        # Bank 6 (92..111): Unbiased Bunker GPS, door bits & raw closest-geometry beacons
        s[:, 92] = (self.px / 40.0).clamp(-1.0, 1.0)
        s[:, 93] = ((self.pz + 12.0) / 36.0).clamp(-1.0, 1.0)
        s[:, 94] = sin_y
        s[:, 95] = cos_y
        s[:, 96:102] = self.doors_open.float()

        # Nearest Power-Up Drop (102..104)
        pdx = self.pu_x - self.px[:, None]
        pdz = self.pu_z - self.pz[:, None]
        pd2 = torch.where(self.pu_active, pdx * pdx + pdz * pdz, torch.full_like(pdx, 1e9))
        p_near_d2, p_idx = pd2.min(dim=1)
        has_pu = p_near_d2 < 1e8
        np_dx = pdx[row_idx, p_idx]
        np_dz = pdz[row_idx, p_idx]
        np_d = torch.sqrt(p_near_d2.clamp(min=1e-8))
        inv_np = torch.where(np_d > 1e-4, 1.0 / np_d, torch.zeros_like(np_d))
        s[:, 102] = torch.where(has_pu, (np_d / DROP_MAX_RANGE).clamp(0.0, 1.0), 1.0)
        s[:, 103] = torch.where(has_pu, ((np_dx * right_x + np_dz * right_z) * inv_np).clamp(-1.0, 1.0), 0.0)
        s[:, 104] = torch.where(has_pu, ((np_dx * fwd_x + np_dz * fwd_z) * inv_np).clamp(-1.0, 1.0), 0.0)

        # Nearest Closed Border Door (105..107) — purely closest Euclidean geometry!
        door_valid = prompt_valid[:, : self.num_doors]
        dd2 = torch.where(door_valid, od2[:, : self.num_doors], torch.full((B, self.num_doors), 1e9, device=dev))
        d_near_d2, d_idx = dd2.min(dim=1)
        has_d = d_near_d2 < 1e8
        nd_dx = odx[row_idx, d_idx]
        nd_dz = odz[row_idx, d_idx]
        nd_d = torch.sqrt(d_near_d2.clamp(min=1e-8))
        inv_nd = torch.where(nd_d > 1e-4, 1.0 / nd_d, torch.zeros_like(nd_d))
        s[:, 105] = torch.where(has_d, (nd_d / BEACON_MAX_RANGE).clamp(0.0, 1.0), 1.0)
        s[:, 106] = torch.where(has_d, ((nd_dx * right_x + nd_dz * right_z) * inv_nd).clamp(-1.0, 1.0), 0.0)
        s[:, 107] = torch.where(has_d, ((nd_dx * fwd_x + nd_dz * fwd_z) * inv_nd).clamp(-1.0, 1.0), 0.0)

        # Nearest Available Station (108..110) — purely closest Euclidean geometry!
        sd2 = torch.where(station_av, od2, torch.full_like(od2, 1e9))
        s_near_d2, s_idx = sd2.min(dim=1)
        has_st = s_near_d2 < 1e8
        ns_dx = odx[row_idx, s_idx]
        ns_dz = odz[row_idx, s_idx]
        ns_d = torch.sqrt(s_near_d2.clamp(min=1e-8))
        inv_ns = torch.where(ns_d > 1e-4, 1.0 / ns_d, torch.zeros_like(ns_d))
        s[:, 108] = torch.where(has_st, (ns_d / BEACON_MAX_RANGE).clamp(0.0, 1.0), 1.0)
        s[:, 109] = torch.where(has_st, ((ns_dx * right_x + ns_dz * right_z) * inv_ns).clamp(-1.0, 1.0), 0.0)
        s[:, 110] = torch.where(has_st, ((ns_dx * fwd_x + ns_dz * fwd_z) * inv_ns).clamp(-1.0, 1.0), 0.0)

        # Vertical elevation Y (111)
        s[:, 111] = (self.py / 1.5).clamp(0.0, 1.0)
        return s

    def get_privileged_state(self) -> torch.Tensor:
        """20-dim privileged state vector for the Asymmetric PPO Value Critic (discarded on export)."""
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
        p[:, 8] = self.best_weapon_power
        p[:, 9] = ((self.round_num >= 5) & ((self.round_num % 5) == 0)).float()
        p[:, 10] = (self.z_alive & (self.z_is_brute | (self.z_is_boss > 0))).any(dim=1).float()
        p[:, 11] = (self.armor / MAX_PLAYER_ARMOR).clamp(0.0, 1.0)
        p[:, 12] = (self.pap_state == 2).float()
        p[:, 13] = (self.insta_kill_t > 0.0).float()
        p[:, 14] = self.is_trap_ep.float()
        p[:, 15] = (self.ep_steps.float() / max(1.0, float(self.max_episode_steps))).clamp(0.0, 1.0)
        p[:, 16] = self.monkey_bombs / MAX_MONKEY_BOMBS
        p[:, 17] = (self.monkey_timer > 0.0).float()
        p[:, 18] = self.hit_grace_t / HIT_GRACE_DURATION
        p[:, 19] = (self.slides_cnt / 30.0).clamp(0.0, 1.0)
        return p

    def get_rnd_features(self) -> torch.Tensor:
        """32-dim rich exploration state vector for RND Intrinsic Curiosity (drives vent/slide/room/high-round discovery!)."""
        B = self.B
        dev = self.device
        f = torch.zeros((B, RND_FEAT_SIZE), dtype=torch.float32, device=dev)
        p_zone = self._get_zone_idx(self.px, self.pz)
        spd = torch.sqrt(self.vx * self.vx + self.vz * self.vz + 1e-8)

        f[:, 0] = (self.px / 40.0).clamp(-1.0, 1.0)
        f[:, 1] = ((self.pz + 12.0) / 36.0).clamp(-1.0, 1.0)
        f[:, 2] = (self.py / 1.5).clamp(0.0, 1.0)
        f[:, 3:9] = self.doors_open.float()
        for zi in range(NUM_ZONES):
            f[:, 9 + zi] = (p_zone == zi).float()
        f[:, 15] = self.is_sliding.float()
        f[:, 16] = self.is_crouching.float()
        f[:, 17] = (~self.is_grounded).float()
        f[:, 18] = (self.hit_grace_t > 0.0).float()
        f[:, 19] = self.power_on.float()
        f[:, 20] = (self.perks_bought_cnt / 8.0).clamp(0.0, 1.0)
        f[:, 21] = (self.w_pap_tier.float() / 3.0).clamp(0.0, 1.0)
        f[:, 22] = self._w_power(self.w_idx, self.w_pap_tier)
        f[:, 23] = (self.armor / MAX_PLAYER_ARMOR).clamp(0.0, 1.0)
        f[:, 24] = (self.monkey_timer > 0.0).float()
        f[:, 25] = (self.z_alive & (self.z_is_boss > 0)).any(dim=1).float()
        f[:, 26] = (self.round_num.float() / 25.0).clamp(0.0, 1.5)
        f[:, 27] = (self.z_alive.float().sum(dim=1) / float(MAX_ZOMBIES)).clamp(0.0, 1.0)
        f[:, 28] = self.last_has_prompt
        f[:, 29] = self.last_prompt_afford
        f[:, 30] = self.last_best_head_align
        f[:, 31] = (spd / MAX_PLAYER_VEL_NORM).clamp(0.0, 1.0)
        return f

    # ========================================================================
    # 3D Height-Aware Sliding Collisions (Player with Vents/Jumps + Zombies)
    # ========================================================================

    def _has_headroom_to_stand(self) -> torch.Tensor:
        r = PLAYER_RADIUS - 0.02
        check_min_y = (self.py + SLIDE_HEIGHT * 0.9)[:, None]
        check_max_y = (self.py + STANDING_HEIGHT)[:, None]
        active = self._active_walk_mask()
        hit = (
            active
            & ((self.px[:, None] + r) > self.wcol_min_x[None, :])
            & ((self.px[:, None] - r) < self.wcol_max_x[None, :])
            & ((self.pz[:, None] + r) > self.wcol_min_z[None, :])
            & ((self.pz[:, None] - r) < self.wcol_max_z[None, :])
            & (check_max_y > self.wcol_min_y[None, :])
            & (check_min_y < self.wcol_max_y[None, :])
        )
        return (~hit.any(dim=1)) & ((self.py + STANDING_HEIGHT) <= CEILING_Y)

    def _move_and_collide_player_3d(
        self,
        dx: torch.Tensor,
        dy: torch.Tensor,
        dz: torch.Tensor,
        height: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact 3D separate-axis AABB collision matching PlayerController.moveAndCollide() 1:1!"""
        active = self._active_walk_mask()
        r = PLAYER_RADIUS
        v_min_y = (self.py + 0.08)[:, None]
        v_max_y = (self.py + height - 0.04)[:, None]
        y_overlap = (v_max_y > self.wcol_min_y[None, :]) & (v_min_y < self.wcol_max_y[None, :])
        col_xz = active & y_overlap

        cand_x = self.px + dx
        hit_x = (
            col_xz
            & ((cand_x[:, None] + r) > self.wcol_min_x[None, :])
            & ((cand_x[:, None] - r) < self.wcol_max_x[None, :])
            & ((self.pz[:, None] + r) > self.wcol_min_z[None, :])
            & ((self.pz[:, None] - r) < self.wcol_max_z[None, :])
        )
        blocked_x = hit_x.any(dim=1)
        nx = torch.where(blocked_x, self.px, cand_x).clamp(-39.4, 25.4)

        cand_z = self.pz + dz
        hit_z = (
            col_xz
            & ((nx[:, None] + r) > self.wcol_min_x[None, :])
            & ((nx[:, None] - r) < self.wcol_max_x[None, :])
            & ((cand_z[:, None] + r) > self.wcol_min_z[None, :])
            & ((cand_z[:, None] - r) < self.wcol_max_z[None, :])
        )
        blocked_z = hit_z.any(dim=1)
        nz = torch.where(blocked_z, self.pz, cand_z).clamp(-45.4, 21.4)

        # Vertical Y resolution (floor, ceiling, landing on crates/sandbags!)
        prev_y = self.py
        ny = self.py + dy
        grounded = ny <= 0.0
        ny = ny.clamp(min=0.0)
        ceil_hit = (ny + height) > CEILING_Y
        ny = torch.where(ceil_hit, CEILING_Y - height, ny)

        xz_in = (
            active
            & ((nx[:, None] + r) > (self.wcol_min_x[None, :] + 0.01))
            & ((nx[:, None] - r) < (self.wcol_max_x[None, :] - 0.01))
            & ((nz[:, None] + r) > (self.wcol_min_z[None, :] + 0.01))
            & ((nz[:, None] - r) < (self.wcol_max_z[None, :] - 0.01))
            & ((ny[:, None] + height[:, None]) > self.wcol_min_y[None, :])
            & (ny[:, None] < self.wcol_max_y[None, :])
        )
        land_mask = xz_in & (dy[:, None] <= 0.0) & (prev_y[:, None] >= (self.wcol_max_y[None, :] - 0.16))
        if land_mask.any():
            top_y = torch.where(land_mask, self.wcol_max_y[None, :], torch.full_like(self.wcol_max_y[None, :], -1.0)).max(dim=1).values
            landed_box = top_y >= 0.0
            ny = torch.where(landed_box, top_y, ny)
            grounded = grounded | landed_box

        head_hit = xz_in & (dy[:, None] > 0.0) & ((prev_y + height)[:, None] <= (self.wcol_min_y[None, :] + 0.16))
        if head_hit.any():
            bot_y = torch.where(head_hit, self.wcol_min_y[None, :], torch.full_like(self.wcol_min_y[None, :], 99.0)).min(dim=1).values
            hit_ceil_box = bot_y < 50.0
            ny = torch.where(hit_ceil_box, (bot_y - height).clamp(min=0.0), ny)
            ceil_hit = ceil_hit | hit_ceil_box

        return nx, ny, nz, grounded, (blocked_x | blocked_z)

    def _slide_resolve_zombies(self, zx: torch.Tensor, zz: torch.Tensor, dx: torch.Tensor, dz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Height-aware AABB zombie collision: upright zombies (1.78m) are BLOCKED by 1.45m crouch vents!"""
        active_col = self._active_walk_mask()[:, None, :]  # [B, 1, C]
        r = self.z_radius[:, :, None]
        # Upright zombies (height 1.78m) hit vent headers (minY=1.45); Hellhounds (height 0.90m) fit under!
        z_y_ok = (self.wcol_max_y[None, None, :] > 0.12) & (self.wcol_min_y[None, None, :] < self.z_height[:, :, None])
        col = active_col & z_y_ok

        cand_x = zx + dx
        hit_x = (
            col
            & ((cand_x[:, :, None] + r) > self.wcol_min_x[None, None, :])
            & ((cand_x[:, :, None] - r) < self.wcol_max_x[None, None, :])
            & ((zz[:, :, None] + r) > self.wcol_min_z[None, None, :])
            & ((zz[:, :, None] - r) < self.wcol_max_z[None, None, :])
        )
        nx = torch.where(hit_x.any(dim=2), zx, cand_x).clamp(-39.4, 25.4)

        cand_z = zz + dz
        hit_z = (
            col
            & ((nx[:, :, None] + r) > self.wcol_min_x[None, None, :])
            & ((nx[:, :, None] - r) < self.wcol_max_x[None, None, :])
            & ((cand_z[:, :, None] + r) > self.wcol_min_z[None, None, :])
            & ((cand_z[:, :, None] - r) < self.wcol_max_z[None, None, :])
        )
        nz = torch.where(hit_z.any(dim=2), zz, cand_z).clamp(-45.4, 21.4)
        return nx, nz

    # ========================================================================
    # Main Simulation Step (20 Hz, Full Human Controller + Sparse-Dominant Rewards!)
    # ========================================================================

    def step(self, outputs: torch.Tensor, auto_reset: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = self.B
        dev = self.device
        dt = self.dt
        row_idx = self.row_idx

        alive_env = ~self.done
        reward = torch.zeros(B, dtype=torch.float32, device=dev)

        # Decode full 15-output human controller (clean 0.5 thresholds matching Sensors.ts 1:1!)
        move_fwd = outputs[:, 0].clamp(-1.0, 1.0)
        move_str = outputs[:, 1].clamp(-1.0, 1.0)
        turn_yaw = outputs[:, 2].clamp(-1.0, 1.0) * MAX_TURN_YAW_RATE
        aim_pitch = outputs[:, 3].clamp(-1.0, 1.0) * MAX_AIM_PITCH_RATE

        wants_sprint = outputs[:, 4] > 0.5
        wants_fire = outputs[:, 5] > 0.5
        wants_ads = outputs[:, 6] > 0.5
        wants_reload = outputs[:, 7] > 0.5
        wants_knife = outputs[:, 8] > 0.5
        wants_interact = outputs[:, 9] > 0.5
        wants_grenade = outputs[:, 10] > 0.5
        wants_switch = outputs[:, 11] > 0.5
        wants_jump = outputs[:, 12] > 0.5
        wants_crouch = outputs[:, 13] > 0.5
        wants_monkey = outputs[:, 14] > 0.5

        jump_press = wants_jump & (~self.prev_jump)
        crouch_press = wants_crouch & (~self.prev_crouch)
        sprint_press = wants_sprint & (~self.prev_sprint)
        monkey_press = wants_monkey & (~self.prev_monkey)
        self.prev_jump = wants_jump
        self.prev_crouch = wants_crouch
        self.prev_sprint = wants_sprint
        self.prev_monkey = wants_monkey

        # 1. Camera Look
        self.yaw = torch.where(alive_env, self.yaw + turn_yaw * dt, self.yaw)
        self.yaw = torch.atan2(torch.sin(self.yaw), torch.cos(self.yaw))
        self.pitch = torch.where(
            alive_env,
            (self.pitch + (aim_pitch - self.pitch * AI_PITCH_DAMPING) * dt).clamp(-0.85, 0.65),
            self.pitch,
        )

        # 2. Timers, Hit-Grace i-frames, Machine State Machines & Health Regen
        self.ep_steps = self.ep_steps + alive_env.long()
        self.survival_t = self.survival_t + alive_env.float() * dt
        self.fire_cd = (self.fire_cd - dt).clamp(min=0.0)
        self.knife_cd = (self.knife_cd - dt).clamp(min=0.0)
        self.interact_cd = (self.interact_cd - dt).clamp(min=0.0)
        self.grenade_cd = (self.grenade_cd - dt).clamp(min=0.0)
        self.switch_cd = (self.switch_cd - dt).clamp(min=0.0)
        self.hit_grace_t = (self.hit_grace_t - dt).clamp(min=0.0)
        self.slide_cd = (self.slide_cd - dt).clamp(min=0.0)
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

        has_qr = (self.perks_mask & PERK_BIT["quick_revive"]) != 0
        regen_delay = torch.where(has_qr, torch.full_like(self.dmg_cd, 2.1), torch.full_like(self.dmg_cd, HEALTH_REGEN_DELAY))
        regen_ok = alive_env & (self.dmg_cd >= regen_delay) & (self.hp < self.max_hp)
        self.hp = torch.where(regen_ok, (self.hp + self.max_hp * 0.48 * dt).clamp(max=self.max_hp), self.hp)

        # 3. Full Human Stance: Tactical Sprint-Slide, Slide-Cancel #1/#2, Crouch, Jump & 3D Collision
        has_stamin = (self.perks_mask & PERK_BIT["stamin_up"]) != 0
        has_phd = (self.perks_mask & PERK_BIT["phd_slider"]) != 0
        sin_y = torch.sin(self.yaw)
        cos_y = torch.cos(self.yaw)
        fwd_x, fwd_z = -sin_y, -cos_y
        right_x, right_z = cos_y, -sin_y

        # Initiate Tactical Sprint-Slide
        start_slide = (
            alive_env
            & crouch_press
            & (~self.is_sliding)
            & self.is_sprinting
            & self.is_grounded
            & (self.slide_cd <= 0.0)
            & (self.stamina >= SLIDE_STAMINA_COST)
        )
        if start_slide.any():
            v_len = torch.sqrt(self.vx * self.vx + self.vz * self.vz + 1e-8)
            s_dx = torch.where(v_len > 0.25, self.vx / v_len, fwd_x)
            s_dz = torch.where(v_len > 0.25, self.vz / v_len, fwd_z)
            self.slide_dir_x = torch.where(start_slide, s_dx, self.slide_dir_x)
            self.slide_dir_z = torch.where(start_slide, s_dz, self.slide_dir_z)
            self.is_sliding = self.is_sliding | start_slide
            self.is_crouching = self.is_crouching | start_slide
            self.is_sprinting = self.is_sprinting & (~start_slide)
            self.slide_timer = torch.where(start_slide, torch.full_like(self.slide_timer, SLIDE_DURATION), self.slide_timer)
            self.phd_blast_used = torch.where(start_slide, torch.zeros_like(self.phd_blast_used), self.phd_blast_used)
            self.stamina = torch.where(start_slide, (self.stamina - SLIDE_STAMINA_COST).clamp(min=0.0), self.stamina)
            self.sprint_regen_delay = torch.where(start_slide, torch.full_like(self.sprint_regen_delay, 0.55), self.sprint_regen_delay)
            init_spd = torch.where(has_stamin, SLIDE_INIT_SPEED_STAMIN, SLIDE_INIT_SPEED)
            self.vx = torch.where(start_slide, self.slide_dir_x * init_spd, self.vx)
            self.vz = torch.where(start_slide, self.slide_dir_z * init_spd, self.vz)
            self.slides_cnt += start_slide.float()

        # Active Slide Update & Slide-Cancel #1 (Jump) / #2 (Sprint after 0.22s)
        headroom = self._has_headroom_to_stand()
        was_sliding = self.is_sliding & (~start_slide)
        slide_elapsed = SLIDE_DURATION - self.slide_timer
        sc_jump = alive_env & was_sliding & jump_press & self.is_grounded & headroom
        sc_sprint = (
            alive_env
            & was_sliding
            & (~sc_jump)
            & sprint_press
            & (slide_elapsed >= SLIDE_CANCEL_SPRINT_MIN)
            & (~self.sprint_exhausted)
            & (self.stamina > 0.01)
            & headroom
        )
        self.slide_timer = torch.where(was_sliding & (~sc_jump) & (~sc_sprint), (self.slide_timer - dt).clamp(min=0.0), self.slide_timer)
        slide_end = was_sliding & (sc_jump | sc_sprint | (self.slide_timer <= 0.0))
        self.is_sliding = self.is_sliding & (~slide_end)
        self.slide_timer = torch.where(slide_end, torch.zeros_like(self.slide_timer), self.slide_timer)
        self.slide_cd = torch.where(slide_end, torch.full_like(self.slide_cd, SLIDE_COOLDOWN), self.slide_cd)
        self.vy = torch.where(sc_jump, torch.full_like(self.vy, JUMP_VELOCITY), self.vy)
        self.is_grounded = torch.where(sc_jump, torch.zeros_like(self.is_grounded), self.is_grounded)
        self.jumps_cnt += sc_jump.float()

        # PhD Slider Explosive Shockwave (4.0m radius, 450 + round*95 dmg, 14.5 knockback!)
        pts_mult = torch.where(self.double_pts_t > 0.0, 2.0, 1.0)
        insta = self.insta_kill_t > 0.0
        can_phd = alive_env & self.is_sliding & has_phd & (~self.phd_blast_used)
        if can_phd.any():
            z_dx_p = self.z_x - self.px[:, None]
            z_dz_p = self.z_z - self.pz[:, None]
            z_d2_p = z_dx_p * z_dx_p + z_dz_p * z_dz_p
            hit_near_z = (self.z_alive & (z_d2_p <= 1.65 * 1.65)).any(dim=1)
            do_phd = can_phd & hit_near_z
            if do_phd.any():
                self.phd_blast_used = self.phd_blast_used | do_phd
                self.phd_blasts_cnt += do_phd.float()
                in_phd = do_phd[:, None] & self.z_alive & (z_d2_p <= 4.0 * 4.0)
                zd_p = torch.sqrt(z_d2_p.clamp(min=1e-6))
                phd_dmg = (450.0 + self.round_num.float() * 95.0)[:, None]
                phd_dmg = torch.where(insta[:, None] & (self.z_is_boss == 0), torch.full_like(z_d2_p, 99999.0), phd_dmg)
                prev_al = self.z_alive.clone()
                self.z_hp = torch.where(in_phd, self.z_hp - phd_dmg, self.z_hp)
                # Violent radial knockback clears cornered zombies out of the way!
                kb_scale = torch.where(self.z_is_boss > 0, 0.35, 1.0) * 14.5
                self.z_kb_x = torch.where(in_phd, self.z_kb_x + (z_dx_p / zd_p) * kb_scale, self.z_kb_x)
                self.z_kb_z = torch.where(in_phd, self.z_kb_z + (z_dz_p / zd_p) * kb_scale, self.z_kb_z)
                phd_killed = prev_al & in_phd & (self.z_hp <= 0.0)
                self.z_alive = self.z_alive & (~phd_killed)
                pk_cnt = phd_killed.float().sum(dim=1)
                self.kills += pk_cnt
                self.grenade_kills += pk_cnt
                self.points += pk_cnt * 60.0 * pts_mult
                self.total_points += pk_cnt * 60.0 * pts_mult
                reward += pk_cnt * 2.6

        # Normal Crouch & Sprint transitions (when NOT sliding)
        not_sl = ~self.is_sliding
        want_cr = alive_env & not_sl & wants_crouch
        self.is_crouching = torch.where(
            self.is_sliding,
            torch.ones_like(self.is_crouching),
            torch.where(want_cr, torch.ones_like(self.is_crouching), torch.where(headroom, torch.zeros_like(self.is_crouching), self.is_crouching)),
        )
        can_sprint = (
            alive_env
            & not_sl
            & (~wants_ads)
            & (wants_sprint | sc_sprint)
            & ((move_fwd > 0.2) | sc_sprint)
            & (~self.sprint_exhausted)
            & (self.stamina > 0.01)
            & ((~self.is_crouching) | headroom)
        )
        self.is_crouching = torch.where(can_sprint & headroom, torch.zeros_like(self.is_crouching), self.is_crouching)
        self.is_sprinting = can_sprint & (~self.is_crouching)

        self.sprint_regen_delay = torch.where(self.is_sprinting, torch.full_like(self.sprint_regen_delay, 0.55), (self.sprint_regen_delay - dt).clamp(min=0.0))
        can_regen_stam = (~self.is_sprinting) & (~self.is_sliding) & (self.sprint_regen_delay <= 0.0)
        self.stamina = torch.where(
            self.is_sprinting,
            (self.stamina - 24.0 * dt).clamp(min=0.0),
            torch.where(can_regen_stam, (self.stamina + torch.where(has_stamin, 36.0, 26.0) * dt).clamp(max=self.max_stamina), self.stamina),
        )
        self.sprint_exhausted = torch.where(self.stamina <= 0.01, torch.ones_like(self.sprint_exhausted), self.sprint_exhausted)
        self.sprint_exhausted = torch.where(self.stamina >= 20.0, torch.zeros_like(self.sprint_exhausted), self.sprint_exhausted)

        # Velocity computation (Slide exponential decay vs Ground/Air movement)
        w_mult = self.w_move[self.w_idx]
        st_mult = torch.where(has_stamin, 1.18, 1.0)
        base_spd = BASE_WALK_SPEED * w_mult * st_mult

        # Slide speed decay
        sl_init = torch.where(has_stamin, SLIDE_INIT_SPEED_STAMIN, SLIDE_INIT_SPEED)
        sl_end = base_spd * CROUCH_MULT
        sl_prog = (1.0 - self.slide_timer / SLIDE_DURATION).clamp(0.0, 1.0)
        exp_floor = math.exp(-2.8)
        sl_ratio = (torch.exp(-2.8 * sl_prog) - exp_floor) / (1.0 - exp_floor)
        sl_spd = sl_end + (sl_init - sl_end) * sl_ratio
        st_x = self.slide_dir_x - self.slide_dir_z * move_str * 0.25
        st_z = self.slide_dir_z + self.slide_dir_x * move_str * 0.25
        st_len = torch.sqrt(st_x * st_x + st_z * st_z + 1e-8)
        sl_vx = (st_x / st_len) * sl_spd
        sl_vz = (st_z / st_len) * sl_spd

        # Walk / Sprint / Crouch / ADS velocity
        walk_spd = torch.where(
            self.is_sprinting,
            base_spd * SPRINT_MULT,
            torch.where(self.is_crouching, base_spd * CROUCH_MULT, torch.where(wants_ads, base_spd * ADS_MULT, base_spd)),
        )
        wish_x = fwd_x * move_fwd + right_x * move_str
        wish_z = fwd_z * move_fwd + right_z * move_str
        wish_mag = torch.sqrt(wish_x * wish_x + wish_z * wish_z + 1e-8)
        has_move = (move_fwd.abs() > 0.05) | (move_str.abs() > 0.05)
        tx = torch.where(has_move, (wish_x / wish_mag.clamp(min=1e-4)) * walk_spd, torch.zeros_like(wish_x))
        tz = torch.where(has_move, (wish_z / wish_mag.clamp(min=1e-4)) * walk_spd, torch.zeros_like(wish_z))

        resp = torch.where(self.is_grounded, torch.where(has_move, 18.0, 15.0), torch.full((B,), 5.5, device=dev))
        blend = 1.0 - torch.exp(-resp * dt)
        norm_vx = self.vx + (tx - self.vx) * blend
        norm_vz = self.vz + (tz - self.vz) * blend

        self.vx = torch.where(alive_env, torch.where(self.is_sliding, sl_vx, norm_vx), torch.zeros_like(self.vx))
        self.vz = torch.where(alive_env, torch.where(self.is_sliding, sl_vz, norm_vz), torch.zeros_like(self.vz))

        # Normal Jump (when grounded & not sliding)
        do_jump = alive_env & not_sl & jump_press & self.is_grounded
        self.is_crouching = torch.where(do_jump & headroom, torch.zeros_like(self.is_crouching), self.is_crouching)
        self.vy = torch.where(do_jump, torch.full_like(self.vy, JUMP_VELOCITY), self.vy)
        self.is_grounded = torch.where(do_jump, torch.zeros_like(self.is_grounded), self.is_grounded)
        self.jumps_cnt += do_jump.float()

        # Gravity + 3D Height-Aware Move & Collide
        self.vy = torch.where(alive_env, self.vy + GRAVITY * dt, torch.zeros_like(self.vy))
        old_px, old_pz = self.px.clone(), self.pz.clone()
        p_height = self._player_height()
        nx, ny, nz, grounded, blocked = self._move_and_collide_player_3d(self.vx * dt, self.vy * dt, self.vz * dt, p_height)
        self.px = torch.where(alive_env, nx, self.px)
        self.py = torch.where(alive_env, ny, self.py)
        self.pz = torch.where(alive_env, nz, self.pz)
        self.is_grounded = torch.where(alive_env, grounded, self.is_grounded)
        self.vy = torch.where(grounded & (self.vy < 0.0), torch.zeros_like(self.vy), self.vy)

        # Track crouch-vent zone crossings (telemetry only — zero hardcoded shaping!)
        cur_z_idx = self._get_zone_idx(self.px, self.pz)
        vent_cross = alive_env & (cur_z_idx != self.last_zone_idx) & (self.is_crouching | self.is_sliding)
        self.vent_passes_cnt += vent_cross.float()
        self.last_zone_idx = cur_z_idx

        # Exact 20 Hz stuck detector
        disp = torch.sqrt(((self.px - old_px) ** 2 + (self.pz - old_pz) ** 2).clamp(min=1e-12))
        cmd_mag = torch.sqrt(move_fwd * move_fwd + move_str * move_str)
        is_stuck_now = alive_env & (cmd_mag > 0.25) & ((disp / dt) < 0.8)
        self.stuck_level = torch.where(
            is_stuck_now,
            (self.stuck_level + dt * 1.2).clamp(max=1.0),
            (self.stuck_level - dt * 2.5).clamp(min=0.0),
        )
        moving = alive_env & (wish_mag > 0.15)
        self.nav_move_ticks += moving.float()
        self.nav_clean_ticks += (moving & (~blocked)).float()
        # Mild wall-humping hygiene ONLY when pressing WASD straight into a solid wall (zero hit-fear or corner-fear!)
        reward -= (alive_env & (self.stuck_level > 0.35)).float() * 0.04

        # 4. Weapon Switch
        do_switch = alive_env & wants_switch & (self.switch_cd <= 0.0) & (self.w2_idx >= 0)
        if do_switch.any():
            canceled_reload = do_switch & (self.reload_t > 0.0)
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
            self.switch_cd = torch.where(do_switch, torch.full_like(self.switch_cd, 0.55), self.switch_cd)
            reward -= canceled_reload.float() * 0.50

        # 5. Reloading (Speed Cola 2x reload speed)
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
            reward += (fin_reload & self.reload_start_low).float() * 0.40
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
            self.reload_start_safe = torch.where(start_reload, near_d > 2.8, self.reload_start_safe)
            self.reload_start_low = torch.where(start_reload, (self.mag / cur_mag_max.clamp(min=1.0)) < 0.40, self.reload_start_low)

        # 6. Firing with Strict 3D Wall-Occluded Raycast
        has_dt2 = (self.perks_mask & PERK_BIT["double_tap"]) != 0
        has_dsh = (self.perks_mask & PERK_BIT["deadshot"]) != 0
        has_mule = (self.perks_mask & PERK_BIT["mule_kick"]) != 0
        eye_y = self._eye_y()

        do_fire = alive_env & wants_fire & (self.fire_cd <= 0.0) & (self.reload_t <= 0.0) & (self.mag >= 1.0)
        if do_fire.any():
            rpm = self._w_rpm_val(self.w_idx, self.w_pap_tier) * torch.where(has_dt2, 1.33, 1.0)
            self.fire_cd = torch.where(do_fire, 60.0 / rpm.clamp(min=30.0), self.fire_cd)
            self.mag = torch.where(do_fire, (self.mag - 1.0).clamp(min=0.0), self.mag)
            self.shots_fired += do_fire.float()

            dsh_ctrl = torch.where(has_dsh, 0.60, 1.0)
            spread = torch.where(wants_ads, self.w_ads_spread[self.w_idx], self.w_hip_spread[self.w_idx]) * dsh_ctrl
            eff_yaw = self.yaw + torch.randn(B, device=dev) * spread * 0.55
            eff_pit = (self.pitch + torch.randn(B, device=dev) * spread * 0.55).clamp(-1.4, 1.4)

            cos_ep = torch.cos(eff_pit)
            lx = -torch.sin(eff_yaw) * cos_ep
            ly = torch.sin(eff_pit)
            lz = -torch.cos(eff_yaw) * cos_ep

            self.pitch = torch.where(
                do_fire,
                (self.pitch + self.w_recoil_p[self.w_idx] * 0.18 * dsh_ctrl).clamp(-0.85, 0.65),
                self.pitch,
            )

            w_rng = self.w_range[self.w_idx]
            wall_t = self._raycast_3d_walls(
                self.px[:, None],
                eye_y[:, None],
                self.pz[:, None],
                lx[:, None],
                ly[:, None],
                lz[:, None],
                w_rng[:, None],
            ).squeeze(1)

            z_dy_head = self.z_head_y - eye_y[:, None]
            z_dy_body = self.z_head_y * 0.62 - eye_y[:, None]

            proj_h = z_dx * lx[:, None] + z_dy_head * ly[:, None] + z_dz * lz[:, None]
            proj_b = z_dx * lx[:, None] + z_dy_body * ly[:, None] + z_dz * lz[:, None]
            d3_h = z_dx * z_dx + z_dz * z_dz + z_dy_head * z_dy_head
            d3_b = z_dx * z_dx + z_dz * z_dz + z_dy_body * z_dy_body
            perp_h = torch.sqrt((d3_h - proj_h * proj_h).clamp(min=0.0))
            perp_b = torch.sqrt((d3_b - proj_b * proj_b).clamp(min=0.0))

            is_shotgun = (self.w_pellets[self.w_idx] > 1.0)[:, None]
            is_thunder = self.w_is_thunder[self.w_idx]
            base_head_r = torch.where(
                self.z_is_boss > 0,
                torch.full_like(perp_h, 0.42),
                torch.where(self.z_is_brute, torch.full_like(perp_h, 0.34), torch.full_like(perp_h, 0.26)),
            )
            head_rad = torch.where(is_shotgun, base_head_r + 0.12, base_head_r)
            body_rad = torch.where(is_shotgun, self.z_radius + 0.24, self.z_radius + 0.04)

            wall_lim = wall_t[:, None]
            hit_head = self.z_alive & (proj_h > 0.05) & (proj_h < wall_lim) & (perp_h <= head_rad)
            hit_body = self.z_alive & (proj_b > 0.05) & (proj_b < wall_lim) & (perp_b <= body_rad)

            if is_thunder.any():
                cos_cone = proj_b / torch.sqrt(d3_b.clamp(min=1e-6))
                hit_body = hit_body | (is_thunder[:, None] & self.z_alive & (proj_b > 0.05) & (proj_b < wall_lim) & (cos_cone > 0.88))

            any_hit = (hit_head | hit_body) & do_fire[:, None]
            hit_order = torch.where(any_hit, proj_b, torch.full_like(proj_b, 1e9))
            best_d, best_z = hit_order.min(dim=1)
            did_hit = do_fire & (best_d < 1e8)

            pen = self._w_pen_val(self.w_idx, self.w_pap_tier)
            top_d, top_z = torch.topk(hit_order, k=3, dim=1, largest=False)
            pen_ranks = torch.arange(3, device=dev)[None, :]
            valid_top = (top_d < 1e8) & (pen_ranks < pen[:, None])

            base_dmg = self._w_damage(self.w_idx, self.w_pap_tier) * torch.where(has_dt2 & (~is_thunder), 2.0, 1.0)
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

            hs_mult = self.w_hs_mult[self.w_idx] * torch.where(has_dsh, 1.35, 1.0)
            dmg_per_z = base_dmg[:, None] * pellet_factor[:, None] * torch.where(z_hs_mask, hs_mult[:, None], torch.ones_like(z_dx))

            # Wunderwaffe DG-2 Chain Lightning
            chain_lim = torch.where(self.w_pap_tier > 0, self.w_pap_chain[self.w_idx] + (self.w_pap_tier - 1).clamp(min=0) * 2, self.w_chain[self.w_idx])
            has_chain = did_hit & (chain_lim > 0)
            if has_chain.any():
                cx_t = self.z_x[row_idx, best_z][:, None]
                cz_t = self.z_z[row_idx, best_z][:, None]
                cd2 = (self.z_x - cx_t) ** 2 + (self.z_z - cz_t) ** 2
                in_chain = has_chain[:, None] & self.z_alive & (cd2 <= 5.5 * 5.5)
                dmg_per_z = torch.where(in_chain, torch.maximum(dmg_per_z, base_dmg[:, None]), dmg_per_z)
                z_hit_mask = z_hit_mask | in_chain

            is_boss_col = self.z_is_boss > 0
            dmg_per_z = torch.where(insta[:, None] & (~is_boss_col), torch.full_like(dmg_per_z, 99999.0), dmg_per_z)

            # Explosive splash (PhD Slider grants self-explosive immunity!)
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

            mule_proc = has_mule & (kill_cnt > 0.0) & (torch.rand(B, device=dev) < 0.20)
            if mule_proc.any():
                max_r_now = self._w_res_max(self.w_idx, self.w_pap_tier)
                self.reserve = torch.where(mule_proc, (self.reserve + (cur_mag_max * 0.25).clamp(min=2.0)).clamp(max=max_r_now), self.reserve)

            missed = do_fire & (~did_hit)
            hit_close_wall = missed & (wall_t < w_rng - 0.5)
            self.wall_shots += hit_close_wall.float()

            # Clean outcome-based combat rewards (gentle Stage 1 miss penalty so shooting unlocks fast, crisp S2/S3 wall-hygiene)
            miss_pen = 0.04 if self.stage == 1 else 0.12
            wall_pen = 0.07 if self.stage == 1 else 0.18
            reward += did_hit.float() * 0.42 + hs_hit_any.float() * 0.65
            reward += body_kill_cnt * 2.4 + hs_kill_cnt * 4.8 + boss_kill_cnt * 28.0
            reward -= missed.float() * miss_pen
            reward -= (hit_close_wall & (self.last_best_head_align < 0.15)).float() * wall_pen

            self._maybe_spawn_powerup(kill_cnt > 0.0, self.z_x[row_idx, best_z], self.z_z[row_idx, best_z])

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
            reward += did_melee.float() * 0.25 + did_m_kill.float() * 3.0

        # 8. Frag Grenade (clamped against walls!)
        do_grenade = alive_env & wants_grenade & (self.grenade_cd <= 0.0) & (self.grenades >= 1.0)
        if do_grenade.any():
            self.grenades = torch.where(do_grenade, self.grenades - 1.0, self.grenades)
            self.grenade_cd = torch.where(do_grenade, torch.full_like(self.grenade_cd, 2.4), self.grenade_cd)
            g_wall = self._raycast_3d_walls(
                self.px[:, None], torch.full((B, 1), 1.4, device=dev), self.pz[:, None],
                fwd_x[:, None], torch.zeros((B, 1), device=dev), fwd_z[:, None],
                torch.full((B, 1), 5.5, device=dev),
            ).squeeze(1)
            g_dist = (g_wall - 0.6).clamp(min=0.5)
            gx = self.px + fwd_x * g_dist
            gz = self.pz + fwd_z * g_dist
            gd2 = (self.z_x - gx[:, None]) ** 2 + (self.z_z - gz[:, None]) ** 2
            in_blast = self.z_alive & (gd2 <= 5.2 * 5.2) & do_grenade[:, None]
            blast_dmg = torch.where(insta[:, None], torch.full_like(gd2, 99999.0), 1150.0 * (1.0 - torch.sqrt(gd2.clamp(min=0.0)) / 5.5).clamp(min=0.25))
            self.z_hp = torch.where(in_blast, self.z_hp - blast_dmg, self.z_hp)
            g_killed = in_blast & (self.z_hp <= 0.0)
            self.z_alive = self.z_alive & (~g_killed)
            g_cnt = g_killed.float().sum(dim=1)
            self.kills += g_cnt
            self.grenade_kills += g_cnt
            self.points += g_cnt * 60.0 * pts_mult
            self.total_points += g_cnt * 60.0 * pts_mult
            self_g_hurt = do_grenade & (~has_phd) & (g_dist < 2.2)
            self.hp = torch.where(self_g_hurt, (self.hp - 30.0).clamp(min=1.0), self.hp)
            reward += g_cnt * 2.6

        # 9. Tactical Monkey Bomb Throw & Detonation (5.5s global zombie lure -> 7.0m 3500-dmg blast!)
        do_monkey = alive_env & monkey_press & (self.monkey_bombs >= 1.0) & (self.monkey_timer <= 0.0)
        if do_monkey.any():
            self.monkey_bombs = torch.where(do_monkey, self.monkey_bombs - 1.0, self.monkey_bombs)
            self.monkeys_used_cnt += do_monkey.float()
            m_wall = self._raycast_3d_walls(
                self.px[:, None], torch.full((B, 1), 1.4, device=dev), self.pz[:, None],
                fwd_x[:, None], torch.zeros((B, 1), device=dev), fwd_z[:, None],
                torch.full((B, 1), 6.5, device=dev),
            ).squeeze(1)
            m_dist = (m_wall - 0.6).clamp(min=0.5)
            self.monkey_x = torch.where(do_monkey, self.px + fwd_x * m_dist, self.monkey_x)
            self.monkey_z = torch.where(do_monkey, self.pz + fwd_z * m_dist, self.monkey_z)
            self.monkey_timer = torch.where(do_monkey, torch.full_like(self.monkey_timer, MONKEY_FUSE_DURATION), self.monkey_timer)

        was_monkey = self.monkey_timer > 0.0
        self.monkey_timer = (self.monkey_timer - dt).clamp(min=0.0)
        monkey_det = alive_env & was_monkey & (self.monkey_timer <= 0.0)
        if monkey_det.any():
            md2 = (self.z_x - self.monkey_x[:, None]) ** 2 + (self.z_z - self.monkey_z[:, None]) ** 2
            in_mb = monkey_det[:, None] & self.z_alive & (md2 <= MONKEY_BLAST_RADIUS * MONKEY_BLAST_RADIUS)
            m_dmg_b = torch.where(insta[:, None] & (self.z_is_boss == 0), torch.full_like(md2, 99999.0), torch.full_like(md2, MONKEY_BLAST_DAMAGE))
            prev_al_m = self.z_alive.clone()
            self.z_hp = torch.where(in_mb, self.z_hp - m_dmg_b, self.z_hp)
            mk_killed = prev_al_m & in_mb & (self.z_hp <= 0.0)
            self.z_alive = self.z_alive & (~mk_killed)
            mk_cnt = mk_killed.float().sum(dim=1)
            self.kills += mk_cnt
            self.grenade_kills += mk_cnt
            self.points += mk_cnt * 60.0 * pts_mult
            self.total_points += mk_cnt * 60.0 * pts_mult
            reward += mk_cnt * 2.6

        # 10. Interactables (strict same-zone, reach & facing parity with Interactables.ts!)
        do_interact = alive_env & wants_interact & (self.interact_cd <= 0.0)
        if do_interact.any():
            reward += self._process_interactions(do_interact, fwd_x, fwd_z)

        # 11. Power-Up Pickups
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
                reward += pk.float() * 4.0

                is_max = pk & (pt == 0)
                is_insta = pk & (pt == 1)
                is_dbl = pk & (pt == 2)
                is_nuke = pk & (pt == 3)

                if is_max.any():
                    self.mag = torch.where(is_max, cur_mag_max, self.mag)
                    self.reserve = torch.where(is_max, self._w_res_max(self.w_idx, self.w_pap_tier), self.reserve)
                    self.grenades = torch.where(is_max, torch.full_like(self.grenades, 4.0), self.grenades)
                self.insta_kill_t = torch.where(is_insta, torch.full_like(self.insta_kill_t, 30.0), self.insta_kill_t)
                self.double_pts_t = torch.where(is_dbl, torch.full_like(self.double_pts_t, 30.0), self.double_pts_t)
                if is_nuke.any():
                    n_cnt = (self.z_alive & is_nuke[:, None]).float().sum(dim=1)
                    self.z_alive = torch.where(is_nuke[:, None], torch.zeros_like(self.z_alive), self.z_alive)
                    self.kills += n_cnt
                    self.points += torch.where(is_nuke, 400.0 * pts_mult, 0.0)
                    self.total_points += torch.where(is_nuke, 400.0 * pts_mult, 0.0)

        # 12. Zombie Spawning, Monkey-Bomb Luring, Nav-Graph Chasing, Height-Aware Collisions & Player Damage
        reward += self._update_zombies(alive_env, dt)

        # 13. Telemetry + Stage 1 aim bootstrap + Single-Pass Auto-Reset & Next Sensors (zero double get_sensors!)
        z_dx2 = self.z_x - self.px[:, None]
        z_dz2 = self.z_z - self.pz[:, None]
        z_d2_post = torch.where(self.z_alive, z_dx2 * z_dx2 + z_dz2 * z_dz2, torch.full_like(z_dx2, 1e9))
        near_d_post = torch.sqrt(z_d2_post.min(dim=1).values.clamp(min=1e-8))
        under_threat = alive_env & (near_d_post < 8.5)
        spd_now = torch.sqrt(self.vx * self.vx + self.vz * self.vz + 1e-8)
        good_kite = under_threat & (near_d_post >= 2.0) & (near_d_post <= 7.5) & (spd_now >= 2.2)
        self.kite_threat_ticks += under_threat.float()
        self.kite_good_ticks += good_kite.float()

        # Episode horizon truncation
        if self.stage > 0 and self.max_episode_steps > 0:
            self.done = self.done | (self.ep_steps >= self.max_episode_steps)

        done_out = self.done
        if auto_reset:
            done_out = self.done.clone()
            if done_out.any():
                self.reset_mask(done_out)

        next_obs = self.get_sensors()

        # Pure survival tick signal (+0.015/step = +0.30/s) + Stage-1-only initial aim bootstrap (zero kiting/hit-fear shaping!)
        still_alive = alive_env & (~done_out)
        reward += still_alive.float() * 0.015
        if self.stage == 1:
            reward += (still_alive & (self.mag > 0.0) & (self.last_best_head_align > 0.25)).float() * self.last_best_head_align * 0.045

        return next_obs, reward, done_out

    def _maybe_spawn_powerup(self, did_kill: torch.Tensor, x: torch.Tensor, z: torch.Tensor) -> None:
        drop_roll = did_kill & (torch.rand(self.B, device=self.device) < 0.09)
        if not drop_roll.any():
            return
        free_slot = (~self.pu_active).float().argmax(dim=1)
        do_drop = drop_roll & (~self.pu_active).any(dim=1)
        if not do_drop.any():
            return
        rows = self.row_idx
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
        prompt_valid, _, dyn_cost, _, _, dyn_pbonus = self._compute_interactable_tables()

        odx = self.obj_x[None, :] - self.px[:, None]
        odz = self.obj_z[None, :] - self.pz[:, None]
        od = torch.sqrt((odx * odx + odz * odz).clamp(min=1e-8))

        p_zone = self._get_zone_idx(self.px, self.pz)
        zone_match = self.obj_is_door[None, :] | (self.obj_zone[None, :] == p_zone[:, None])
        dot_fwd = (odx * fwd_x[:, None] + odz * fwd_z[:, None]) / od.clamp(min=1e-4)
        facing_ok = (od <= 1.35) | (dot_fwd >= 0.1)

        in_reach = prompt_valid & zone_match & (od <= self.obj_reach[None, :]) & facing_ok & (self.points[:, None] >= dyn_cost) & do_interact[:, None]
        if not in_reach.any():
            return reward

        # Exact Interactables.ts selection: lowest (horizDist - dot*1.45 - prioBonus)!
        p_score = torch.where(in_reach, od - dot_fwd * 1.45 - dyn_pbonus, torch.full_like(od, 1e9))
        best_s, best_o = p_score.min(dim=1)
        act = best_s < 1e8
        rows = self.row_idx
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
            reward += is_door.float() * 14.0

        # Kind 1: Power Switch
        is_pow = act & (kind == 1)
        if is_pow.any():
            self.power_on = self.power_on | is_pow
            reward += is_pow.float() * 40.0

        # Kind 2: Perk-a-Cola (all 8 v2.0 perks!)
        is_perk = act & (kind == 2)
        if is_perk.any():
            self.perks_mask = torch.where(is_perk, self.perks_mask | sub, self.perks_mask)
            got_jug = is_perk & (sub == PERK_BIT["juggernog"])
            got_stam = is_perk & (sub == PERK_BIT["stamin_up"])
            got_phd = is_perk & (sub == PERK_BIT["phd_slider"])
            self.max_hp = torch.where(got_jug, torch.full_like(self.max_hp, 250.0), self.max_hp)
            self.hp = torch.where(got_jug, self.max_hp, self.hp)
            self.max_stamina = torch.where(got_stam, torch.full_like(self.max_stamina, 200.0), self.max_stamina)
            self.stamina = torch.where(got_stam, self.max_stamina, self.stamina)
            self.perks_bought_cnt += is_perk.float()
            reward += is_perk.float() * 18.0 + got_jug.float() * 24.0 + got_phd.float() * 10.0

        # Kind 3: Pack-a-Punch 3-Tier I -> II -> III
        is_pap = act & (kind == 3)
        if is_pap.any():
            claiming = is_pap & (self.pap_state == 2)
            depositing = is_pap & (self.pap_state == 0)
            if depositing.any():
                self.pap_state = torch.where(depositing, torch.ones_like(self.pap_state), self.pap_state)
                self.pap_timer = torch.where(depositing, torch.full_like(self.pap_timer, 3.2), self.pap_timer)
                self.pap_stored_w = torch.where(depositing, self.w_idx, self.pap_stored_w)
                self.pap_stored_tier = torch.where(depositing, (self.w_pap_tier + 1).clamp(max=3), self.pap_stored_tier)
                reward += (depositing & (self.pap_cnt < 5.0)).float() * 6.0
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
                new_pwr = self._w_power(pw, pt)
                self.best_weapon_power = torch.maximum(self.best_weapon_power, torch.where(claiming, new_pwr, self.best_weapon_power))
                tier_bonus = torch.where(pt >= 3, 85.0, torch.where(pt == 2, 62.0, 45.0))
                reward += torch.where(claiming & (self.pap_cnt <= 5.0), tier_bonus, torch.zeros_like(reward))

        # Kind 4: Wall-Buy (clean economy: upgrade or refill rewarded, self-downgrading penalized!)
        is_wb = act & (kind == 4)
        if is_wb.any():
            safe_sub_w = sub.clamp(0, len(self.weapon_ids) - 1)
            already_1 = is_wb & (self.w_idx == safe_sub_w)
            already_2 = is_wb & (self.w2_idx == safe_sub_w)
            new_gun = is_wb & (~already_1) & (~already_2)
            max_r1 = self._w_res_max(self.w_idx, self.w_pap_tier)
            low_res_before = self.reserve < (max_r1 * 0.40)
            self.reserve = torch.where(already_1, max_r1, self.reserve)

            cur_pwr = self._w_power(self.w_idx, self.w_pap_tier)
            new_pwr = self._w_power(safe_sub_w, torch.zeros_like(safe_sub_w))
            fill_s2 = new_gun & (self.w2_idx < 0)
            is_upgrade = new_gun & (new_pwr > self.best_weapon_power + 0.04)
            is_downgrade = new_gun & (~fill_s2) & (new_pwr < cur_pwr - 0.03)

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
            self.downgrades_cnt += is_downgrade.float()
            self.best_weapon_power = torch.maximum(self.best_weapon_power, torch.where(new_gun, new_pwr, self.best_weapon_power))
            reward += is_upgrade.float() * 12.0 + (already_1 & low_res_before).float() * 4.0 - is_downgrade.float() * 14.0

        # Kind 5: Mystery Box (strictly zero respin spam when holding top-tier/PaP gun!)
        is_box = act & (kind == 5)
        if is_box.any():
            claiming = is_box & (self.box_state == 2)
            rolling = is_box & (self.box_state == 0)
            if rolling.any():
                pick = self.box_pool_idx[torch.randint(0, len(self.box_pool_idx), (B,), device=dev)]
                self.box_state = torch.where(rolling, torch.ones_like(self.box_state), self.box_state)
                self.box_timer = torch.where(rolling, torch.full_like(self.box_timer, 3.2), self.box_timer)
                self.box_rolled_w = torch.where(rolling, pick, self.box_rolled_w)
                wasted_spin = rolling & (self.w2_idx >= 0) & (self._w_power(self.w_idx, self.w_pap_tier) >= 0.56)
                reward -= wasted_spin.float() * 6.0
            if claiming.any():
                pick = self.box_rolled_w
                cur_pwr = self._w_power(self.w_idx, self.w_pap_tier)
                new_pwr = self._w_power(pick, torch.zeros_like(pick))
                fill_s2 = claiming & (self.w2_idx < 0)
                is_upgrade = claiming & (new_pwr > self.best_weapon_power + 0.04)
                is_downgrade = claiming & (~fill_s2) & (new_pwr < cur_pwr - 0.03)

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
                self.downgrades_cnt += is_downgrade.float()
                self.best_weapon_power = torch.maximum(self.best_weapon_power, torch.where(claiming, new_pwr, self.best_weapon_power))
                reward += is_upgrade.float() * 14.0 - is_downgrade.float() * 14.0

        # Kind 6: Armor & Tactical Bench (1:1 Interactables.ts: Armor Plates first -> Monkey Bombs second!)
        is_armor_bench = act & (kind == 6)
        if is_armor_bench.any():
            buy_armor = is_armor_bench & (self.armor < MAX_PLAYER_ARMOR)
            buy_monkey = is_armor_bench & (~buy_armor) & (self.monkey_bombs < MAX_MONKEY_BOMBS)
            low_armor_before = self.armor < MAX_PLAYER_ARMOR * 0.60
            self.armor = torch.where(buy_armor, torch.full_like(self.armor, MAX_PLAYER_ARMOR), self.armor)
            self.armor_bought_cnt += buy_armor.float()
            self.monkey_bombs = torch.where(buy_monkey, torch.full_like(self.monkey_bombs, MAX_MONKEY_BOMBS), self.monkey_bombs)
            reward += (buy_armor & low_armor_before).float() * 16.0 + buy_monkey.float() * 10.0

        # Kind 7: Ammo Cache Crate
        is_ammo = act & (kind == 7)
        if is_ammo.any():
            max_r1 = self._w_res_max(self.w_idx, self.w_pap_tier)
            low_r = is_ammo & (self.reserve < max_r1 * 0.40)
            self.reserve = torch.where(is_ammo, max_r1, self.reserve)
            reward += low_r.float() * 8.0

        return reward

    def _spawn_one_zombie_batch(self, can_spawn: torch.Tensor) -> None:
        B = self.B
        dev = self.device
        free_z = (~self.z_alive).float().argmax(dim=1)
        rows = self.row_idx

        r_f = self.round_num.float()
        is_dog = (self.round_num >= 5) & ((self.round_num % 5) == 0)
        is_panzer = (~is_dog) & (self.boss_to_spawn == 1)
        is_tesla = (~is_dog) & (self.boss_to_spawn == 2)
        is_boss = is_panzer | is_tesla
        boss_code = torch.where(is_panzer, torch.ones_like(self.round_num), torch.where(is_tesla, torch.full_like(self.round_num, 2), torch.zeros_like(self.round_num)))
        is_brute = (~is_dog) & (~is_boss) & (self.brutes_to_spawn > 0) & ((self.z_to_spawn <= self.brutes_to_spawn) | (torch.rand(B, device=dev) < 0.25))

        bar_ok = self.zones_unlocked[:, self.bar_zone].float()
        bar_d = torch.sqrt(((self.bar_spawn_x[None, :] - self.px[:, None]) ** 2 + (self.bar_spawn_z[None, :] - self.pz[:, None]) ** 2).clamp(min=1.0))
        b_idx = (torch.rand((B, self.num_barriers), device=dev) * (bar_ok / (4.0 + bar_d * 0.8))).argmax(dim=1)
        sx_std = self.bar_spawn_x[b_idx]
        sz_std = self.bar_spawn_z[b_idx]

        hh_ok = self.zones_unlocked[:, self.hh_spawn_zone].float()
        hh_d = torch.sqrt(((self.hh_spawn_x[None, :] - self.px[:, None]) ** 2 + (self.hh_spawn_z[None, :] - self.pz[:, None]) ** 2).clamp(min=0.5))
        h_idx = (torch.rand((B, self.num_hh_spawns), device=dev) * hh_ok * torch.where(hh_d >= 6.0, 1.0, 0.05)).argmax(dim=1)
        sx_hh = self.hh_spawn_x[h_idx]
        sz_hh = self.hh_spawn_z[h_idx]

        sx = torch.where(is_dog | is_boss, sx_hh, sx_std)
        sz = torch.where(is_dog | is_boss, sz_hh, sz_std)

        mid_hp = 950.0 * torch.pow(torch.full_like(r_f, 1.085), (r_f - 9.0).clamp(min=0.0, max=16.0))
        late_hp = (3505.0 + (r_f - 25.0).clamp(min=0.0) * 199.5).clamp(max=5500.0)
        base_hp = torch.where(self.round_num <= 9, 150.0 + (r_f - 1.0) * 100.0, torch.where(self.round_num <= 25, mid_hp, late_hp))
        panzer_hp = (base_hp * 6.5).clamp(min=2400.0)
        tesla_hp = (base_hp * 8.0).clamp(min=3600.0)
        z_hp = torch.where(is_panzer, panzer_hp, torch.where(is_tesla, tesla_hp, torch.where(is_dog, (base_hp * 0.42).clamp(min=110.0), torch.where(is_brute, (base_hp * 3.2).clamp(min=950.0), base_hp))))

        sprinter_p = ((r_f - 2.0) * 0.14).clamp(0.0, 0.85)
        is_sprinter = torch.rand(B, device=dev) < sprinter_p
        norm_spd = torch.where(is_sprinter, (3.2 + r_f * 0.12).clamp(max=4.6), (1.75 + r_f * 0.10).clamp(max=3.4))
        z_spd = torch.where(is_panzer, 2.75, torch.where(is_tesla, 3.15, torch.where(is_dog, (4.7 + r_f * 0.08).clamp(max=5.7), torch.where(is_brute, (2.2 + r_f * 0.04).clamp(max=2.9), norm_spd))))

        z_head = torch.where(is_panzer, 2.15, torch.where(is_tesla, 2.32, torch.where(is_dog, 0.72, torch.where(is_brute, 2.08, 1.64))))
        z_hgt = torch.where(is_panzer | is_tesla, 2.40, torch.where(is_dog, 0.90, torch.where(is_brute, 2.20, 1.78)))
        z_rad = torch.where(is_panzer, 0.65, torch.where(is_tesla, 0.72, torch.where(is_dog, 0.34, torch.where(is_brute, 0.56, 0.36))))
        z_dmg = torch.where(is_panzer, 70.0, torch.where(is_tesla, 85.0, torch.where(is_dog, 38.0, torch.where(is_brute, 75.0, 45.0))))
        z_rng = torch.where(is_panzer, 2.45, torch.where(is_tesla, 2.65, torch.where(is_dog, 1.48, torch.where(is_brute, 1.90, 1.52))))

        self.z_alive[rows, free_z] = torch.where(can_spawn, torch.ones(B, dtype=torch.bool, device=dev), self.z_alive[rows, free_z])
        self.z_x[rows, free_z] = torch.where(can_spawn, sx, self.z_x[rows, free_z])
        self.z_z[rows, free_z] = torch.where(can_spawn, sz, self.z_z[rows, free_z])
        self.z_vx[rows, free_z] = torch.where(can_spawn, torch.zeros(B, device=dev), self.z_vx[rows, free_z])
        self.z_vz[rows, free_z] = torch.where(can_spawn, torch.zeros(B, device=dev), self.z_vz[rows, free_z])
        self.z_kb_x[rows, free_z] = torch.where(can_spawn, torch.zeros(B, device=dev), self.z_kb_x[rows, free_z])
        self.z_kb_z[rows, free_z] = torch.where(can_spawn, torch.zeros(B, device=dev), self.z_kb_z[rows, free_z])
        self.z_hp[rows, free_z] = torch.where(can_spawn, z_hp, self.z_hp[rows, free_z])
        self.z_max_hp[rows, free_z] = torch.where(can_spawn, z_hp, self.z_max_hp[rows, free_z])
        self.z_speed[rows, free_z] = torch.where(can_spawn, z_spd, self.z_speed[rows, free_z])
        self.z_head_y[rows, free_z] = torch.where(can_spawn, z_head, self.z_head_y[rows, free_z])
        self.z_height[rows, free_z] = torch.where(can_spawn, z_hgt, self.z_height[rows, free_z])
        self.z_radius[rows, free_z] = torch.where(can_spawn, z_rad, self.z_radius[rows, free_z])
        self.z_atk_dmg[rows, free_z] = torch.where(can_spawn, z_dmg, self.z_atk_dmg[rows, free_z])
        self.z_atk_rng[rows, free_z] = torch.where(can_spawn, z_rng, self.z_atk_rng[rows, free_z])
        self.z_atk_cd[rows, free_z] = torch.where(can_spawn, torch.full((B,), 0.4, device=dev), self.z_atk_cd[rows, free_z])
        self.z_is_hound[rows, free_z] = torch.where(can_spawn, is_dog, self.z_is_hound[rows, free_z])
        self.z_is_brute[rows, free_z] = torch.where(can_spawn, is_brute, self.z_is_brute[rows, free_z])
        self.z_is_boss[rows, free_z] = torch.where(can_spawn, boss_code, self.z_is_boss[rows, free_z])

        spawned_boss = can_spawn & is_boss
        self.boss_to_spawn = torch.where(spawned_boss, torch.zeros_like(self.boss_to_spawn), self.boss_to_spawn)
        self.z_to_spawn = torch.where(can_spawn & (~is_boss), (self.z_to_spawn - 1).clamp(min=0), self.z_to_spawn)
        self.brutes_to_spawn = torch.where(can_spawn & is_brute, (self.brutes_to_spawn - 1).clamp(min=0), self.brutes_to_spawn)

    def _update_zombies(self, alive_env: torch.Tensor, dt: float) -> torch.Tensor:
        B = self.B
        dev = self.device
        reward = torch.zeros(B, dtype=torch.float32, device=dev)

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
            # Dominant long-horizon round survival reward!
            reward += next_round.float() * (25.0 + r_f * 8.0)

        self.spawn_cd = (self.spawn_cd - dt).clamp(min=0.0)
        cap = torch.where((self.round_num >= 5) & ((self.round_num % 5) == 0), torch.full((B,), MAX_ACTIVE_HELLHOUNDS, device=dev), torch.full((B,), MAX_ZOMBIES, device=dev))
        can_spawn = alive_env & ((self.z_to_spawn > 0) | (self.boss_to_spawn > 0)) & (alive_cnt < cap) & (self.spawn_cd <= 0.0)
        if can_spawn.any():
            self._spawn_one_zombie_batch(can_spawn)
            spawn_interval = (1.5 - self.round_num.float() * 0.08).clamp(min=0.45)
            self.spawn_cd = torch.where(can_spawn, spawn_interval, self.spawn_cd)

        # Target selection: active Monkey Bomb lures ALL zombies away from player!
        lured = self.monkey_timer > 0.0
        chase_x = torch.where(lured, self.monkey_x, self.px)
        chase_z = torch.where(lured, self.monkey_z, self.pz)

        c_zone = self._get_zone_idx(chase_x, chase_z)
        z_zone = self._get_zone_idx(self.z_x, self.z_z)
        c_node = self._nearest_nav_node_in_zone(chase_x, chase_z, c_zone)
        z_node = self._nearest_nav_node_in_zone(self.z_x, self.z_z, z_zone)
        dmask = self._door_mask_int()[:, None].expand(B, MAX_ZOMBIES)

        hop = self.nav_next_hop[dmask, z_node, c_node[:, None]].clamp(min=0)
        same_zone_c = z_zone == c_zone[:, None]
        dx_c = chase_x[:, None] - self.z_x
        dz_c = chase_z[:, None] - self.z_z
        dist_c = torch.sqrt((dx_c * dx_c + dz_c * dz_c).clamp(min=1e-8))

        direct_chase = same_zone_c & ((dist_c <= 6.5) | (z_node == c_node[:, None]))
        tgt_x = torch.where(direct_chase, chase_x[:, None], self.nav_x[hop])
        tgt_z = torch.where(direct_chase, chase_z[:, None], self.nav_z[hop])

        dx_t = tgt_x - self.z_x
        dz_t = tgt_z - self.z_z
        dist_t = torch.sqrt((dx_t * dx_t + dz_t * dz_t).clamp(min=1e-8))
        dir_x = dx_t / dist_t
        dir_z = dz_t / dist_t

        sep_dx = self.z_x[:, :, None] - self.z_x[:, None, :]
        sep_dz = self.z_z[:, :, None] - self.z_z[:, None, :]
        sep_d2 = sep_dx * sep_dx + sep_dz * sep_dz
        sep_mask = self.z_alive[:, :, None] & self.z_alive[:, None, :] & (sep_d2 > 1e-4) & (sep_d2 < 0.85)
        inv_sep = torch.where(sep_mask, 0.32 / sep_d2.clamp(min=0.05), torch.zeros_like(sep_d2))
        push_x = (sep_dx * inv_sep).sum(dim=2).clamp(-1.4, 1.4)
        push_z = (sep_dz * inv_sep).sum(dim=2).clamp(-1.4, 1.4)

        # Decay PhD/explosive knockback velocity smoothly
        kb_decay = math.exp(-7.5 * dt)
        self.z_kb_x = self.z_kb_x * kb_decay
        self.z_kb_z = self.z_kb_z * kb_decay

        move_z = self.z_alive & alive_env[:, None] & ((dist_c > 1.0) | (self.z_kb_x.abs() > 0.2) | (self.z_kb_z.abs() > 0.2))
        step_x = torch.where(move_z, (dir_x * self.z_speed + push_x + self.z_kb_x) * dt, torch.zeros_like(self.z_x))
        step_z = torch.where(move_z, (dir_z * self.z_speed + push_z + self.z_kb_z) * dt, torch.zeros_like(self.z_z))

        old_zx, old_zz = self.z_x, self.z_z
        new_zx, new_zz = self._slide_resolve_zombies(self.z_x, self.z_z, step_x, step_z)
        self.z_vx = torch.where(self.z_alive, (new_zx - old_zx) / dt, torch.zeros_like(self.z_vx))
        self.z_vz = torch.where(self.z_alive, (new_zz - old_zz) / dt, torch.zeros_like(self.z_vz))
        self.z_x = torch.where(move_z, new_zx, self.z_x)
        self.z_z = torch.where(move_z, new_zz, self.z_z)

        # Zombie melee attacks against player (with REAL 0.28s Hit-Grace i-frames + 60% Armor + ZERO hit-fear penalty!)
        self.z_atk_cd = (self.z_atk_cd - dt).clamp(min=0.0)
        p_zone = self._get_zone_idx(self.px, self.pz)
        same_zone_p = z_zone == p_zone[:, None]
        dx_a = self.px[:, None] - self.z_x
        dz_a = self.pz[:, None] - self.z_z
        dist_a = torch.sqrt((dx_a * dx_a + dz_a * dz_a).clamp(min=1e-8))
        not_grace = (self.hit_grace_t <= 0.0)[:, None]
        can_hit = (
            self.z_alive
            & alive_env[:, None]
            & (~lured[:, None])
            & same_zone_p
            & not_grace
            & (dist_a <= self.z_atk_rng)
            & (self.z_atk_cd <= 0.0)
            & (self.py[:, None] < 2.2)
        )
        if can_hit.any():
            atk_cd_val = torch.where(self.z_is_hound, 0.90, torch.where(self.z_is_brute, 1.35, 1.10))
            self.z_atk_cd = torch.where(can_hit, atk_cd_val, self.z_atk_cd)
            # Anti-windmill parity: at most ONE strike applies per hit-grace window!
            hit_dmg = torch.where(can_hit, self.z_atk_dmg, torch.zeros_like(self.z_atk_dmg)).max(dim=1).values
            got_hit = hit_dmg > 0.0
            self.hit_grace_t = torch.where(got_hit, torch.full_like(self.hit_grace_t, HIT_GRACE_DURATION), self.hit_grace_t)

            # 60% Armor Vest absorption
            absorb = torch.minimum(self.armor, hit_dmg * 0.60)
            self.armor = torch.where(got_hit, (self.armor - absorb).clamp(min=0.0), self.armor)
            hp_dmg = hit_dmg - absorb
            self.hp = torch.where(got_hit, self.hp - hp_dmg, self.hp)
            self.dmg_cd = torch.where(got_hit, torch.zeros_like(self.dmg_cd), self.dmg_cd)

            # NOTE: NO per-hit fear penalty! Only catastrophic DEATH is penalized (-85.0) so
            # the policy freely takes 1 calculated armor/i-frame hit to burst out of a corner!

            # Solo Quick Revive self-revive check
            lethal = alive_env & (self.hp <= 0.0)
            has_qr = (self.perks_mask & PERK_BIT["quick_revive"]) != 0
            revived = lethal & has_qr & (self.qr_uses < 3)
            if revived.any():
                self.perks_mask = torch.where(revived, self.perks_mask & (~PERK_BIT["quick_revive"]), self.perks_mask)
                self.qr_uses = torch.where(revived, self.qr_uses + 1, self.qr_uses)
                self.hp = torch.where(revived, self.max_hp, self.hp)
                knock = revived[:, None] & self.z_alive & (dist_a < 6.5)
                kx = torch.where(knock, -(dx_a / dist_a) * 4.5, torch.zeros_like(dx_a))
                kz = torch.where(knock, -(dz_a / dist_a) * 4.5, torch.zeros_like(dz_a))
                self.z_x, self.z_z = self._slide_resolve_zombies(self.z_x, self.z_z, kx, kz)

            died = lethal & (~revived)
            self.done = self.done | died
            reward -= died.float() * 85.0

        return reward

    # ========================================================================
    # Pure Outcome Fitness & Eval Telemetry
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
            + self.weapons_bought_cnt * 120.0
            - self.downgrades_cnt * 220.0
            + self.pap_cnt * 620.0
            + self.boss_kills * 800.0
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
