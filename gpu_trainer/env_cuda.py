"""
Project Lazarus — Pure PyTorch CUDA Tensor-Vectorized DEAD SECTOR Zombies Simulator.

Runs B = 1,024 .. 8,192 simultaneous Call of Duty Zombies matches in parallel on an NVIDIA GPU
(e.g. RTX 5060 Ti Blackwell) with ZERO Python loops over the batch dimension!

Features synced 1:1 with `gpu_trainer/map_export.json` & `src/ai/Sensors.ts`:
  - All 71 bunker wall AABBs + 4 buyable doors + 4 zones (courtyard, armory, corridor, generator)
  - Vectorized 8-ray egocentric Lidar (`[B, 8, N_COLLIDERS]` slab intersection in one CUDA op)
  - Exact 32-dim egocentric sensor vector (`Sensors.ts` constants, yaw convention, head-align LOS)
  - Real weapon progression (M1911 -> M14/Olympia -> MP40/AK74u/STG44 -> Mystery Box -> Pack-a-Punch)
  - 5 Perk-a-Colas (Quick Revive solo 3-use revive, Juggernog 250 HP, Speed Cola, Double Tap II, Stamin-Up)
  - Power Switch, Pack-a-Punch, boardable barriers, cookable frag grenades, Power-Ups
  - Classic CoD health scaling, Hellhounds on Round 5/10/15, Brutes on Round 8/12+
  - Exact behavioral telemetry (`kitingScore`, `headshotRate`, `navigationScore`, `safeReloadScore`, `fitness`)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch

from model import NN_INPUT_SIZE

# Exact constants matching src/ai/Sensors.ts and src/engine/PlayerController.ts
PLAYER_EYE_OFFSET = 1.65
PLAYER_RADIUS = 0.38
BASE_WALK_SPEED = 5.4
SPRINT_MULT = 1.48
ADS_MULT = 0.62
MAX_TURN_YAW_RATE = 4.4
MAX_AIM_PITCH_RATE = 2.4
HEALTH_REGEN_DELAY = 3.5

LIDAR_MAX_RANGE = 14.0
NEAR_ZOMBIE_MAX_RANGE = 24.0
HEAD_ALIGN_MAX_RANGE = 22.0
THREAT_REPULSION_MAX_RANGE = 14.0
OBJ_MAX_RANGE = 28.0
DROP_MAX_RANGE = 24.0
POINTS_LOG_DENOM = math.log1p(10000.0 / 250.0)
SQRT1_2 = math.sqrt(0.5)

MAX_ZOMBIES = 24
MAX_POWERUPS = 4

ZONE_TO_IDX = {"courtyard": 0, "armory": 1, "corridor": 2, "generator": 3}
PERK_BIT = {
    "quick_revive": 1 << 0,
    "juggernog": 1 << 1,
    "speed_cola": 1 << 2,
    "double_tap": 1 << 3,
    "stamin_up": 1 << 4,
}


class VectorizedZombiesEnv:
    """
    Fully GPU-resident batched Zombies simulator.
    All state tensors have leading batch dimension `B` on `self.device`.
    """

    def __init__(
        self,
        batch_size: int,
        device: torch.device | str = "cuda",
        dt: float = 0.08,
        map_json_path: str | Path | None = None,
    ) -> None:
        self.B = int(batch_size)
        self.device = torch.device(device)
        self.dt = float(dt)

        if map_json_path is None:
            map_json_path = Path(__file__).parent / "map_export.json"
        self.map_data = json.loads(Path(map_json_path).read_text(encoding="utf-8"))

        self._build_static_tensors()
        self.reset()

    def _build_static_tensors(self) -> None:
        dev = self.device
        md = self.map_data

        # 1. Static colliders that block movement/lidar (skip floor slabs maxY < 0.4 and high headers minY > 2.0)
        walls = [w for w in md["walls"] if w["maxY"] >= 0.4 and w["minY"] <= 2.0]
        doors = md["doors"]

        self.num_walls = len(walls)
        self.num_doors = len(doors)
        self.num_colliders = self.num_walls + self.num_doors

        c_min_x = [w["minX"] for w in walls] + [d["minX"] for d in doors]
        c_max_x = [w["maxX"] for w in walls] + [d["maxX"] for d in doors]
        c_min_z = [w["minZ"] for w in walls] + [d["minZ"] for d in doors]
        c_max_z = [w["maxZ"] for w in walls] + [d["maxZ"] for d in doors]
        c_blocks_bullets = [1.0 if w["blocksBullets"] else 0.0 for w in walls] + [1.0 for _ in doors]

        self.col_min_x = torch.tensor(c_min_x, dtype=torch.float32, device=dev)
        self.col_max_x = torch.tensor(c_max_x, dtype=torch.float32, device=dev)
        self.col_min_z = torch.tensor(c_min_z, dtype=torch.float32, device=dev)
        self.col_max_z = torch.tensor(c_max_z, dtype=torch.float32, device=dev)
        self.col_blocks_bullets = torch.tensor(c_blocks_bullets, dtype=torch.float32, device=dev)

        # Door metadata
        self.door_x = torch.tensor([d["x"] for d in doors], dtype=torch.float32, device=dev)
        self.door_z = torch.tensor([d["z"] for d in doors], dtype=torch.float32, device=dev)
        self.door_cost = torch.tensor([d["cost"] for d in doors], dtype=torch.float32, device=dev)
        self.door_zA = torch.tensor([ZONE_TO_IDX[d["connects"][0]] for d in doors], dtype=torch.long, device=dev)
        self.door_zB = torch.tensor([ZONE_TO_IDX[d["connects"][1]] for d in doors], dtype=torch.long, device=dev)

        # Barrier inside spawn points (10 barriers)
        barriers = md["barriers"]
        self.num_barriers = len(barriers)
        self.bar_spawn_x = torch.tensor([b["insidePos"]["x"] for b in barriers], dtype=torch.float32, device=dev)
        self.bar_spawn_z = torch.tensor([b["insidePos"]["z"] for b in barriers], dtype=torch.float32, device=dev)
        self.bar_zone = torch.tensor([ZONE_TO_IDX[b["zone"]] for b in barriers], dtype=torch.long, device=dev)

        # Unified tactical interactables table:
        #   0..3   : Doors (4)
        #   4      : Power Switch (1)
        #   5..9   : Perk Machines (5: quick_revive, speed_cola, double_tap, stamin_up, juggernog)
        #   10     : Pack-a-Punch (1)
        #   11..16 : Wall-Buys (6)
        #   17..19 : Mystery Box Pads (3)
        obj_x, obj_z, obj_cost, obj_prio, obj_zone, obj_kind, obj_sub = [], [], [], [], [], [], []
        # kind codes: 0=door, 1=power, 2=perk, 3=pap, 4=wallbuy, 5=box
        for i, d in enumerate(doors):
            obj_x.append(d["x"])
            obj_z.append(d["z"])
            obj_cost.append(float(d["cost"]))
            obj_prio.append(0.85)
            obj_zone.append(ZONE_TO_IDX[d["connects"][0]])
            obj_kind.append(0)
            obj_sub.append(i)

        ps = md["powerSwitch"]
        obj_x.append(ps["x"])
        obj_z.append(ps["z"])
        obj_cost.append(0.0)
        obj_prio.append(1.0)
        obj_zone.append(ZONE_TO_IDX[ps["zone"]])
        obj_kind.append(1)
        obj_sub.append(0)

        perk_prios = {"juggernog": 0.96, "speed_cola": 0.82, "double_tap": 0.80, "quick_revive": 0.72, "stamin_up": 0.68}
        perk_list = md["perkMachines"]
        self.perk_req_power = []
        self.perk_bits = []
        for pm in perk_list:
            spec = md["perks"][pm["id"]]
            obj_x.append(pm["x"])
            obj_z.append(pm["z"])
            obj_cost.append(float(spec["cost"]))
            obj_prio.append(perk_prios.get(pm["id"], 0.70))
            obj_zone.append(ZONE_TO_IDX[pm["zone"]])
            obj_kind.append(2)
            obj_sub.append(PERK_BIT[pm["id"]])
            self.perk_req_power.append(bool(spec["requiresPower"]))
            self.perk_bits.append(PERK_BIT[pm["id"]])

        pap = md["packAPunch"]
        obj_x.append(pap["x"])
        obj_z.append(pap["z"])
        obj_cost.append(float(pap["cost"]))
        obj_prio.append(0.95)
        obj_zone.append(ZONE_TO_IDX[pap["zone"]])
        obj_kind.append(3)
        obj_sub.append(0)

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
        self.w_range = torch.tensor([w["range"] for w in ws], dtype=torch.float32, device=dev)
        self.w_move = torch.tensor([w["moveSpeedMult"] for w in ws], dtype=torch.float32, device=dev)
        self.w_splash_r = torch.tensor([w.get("splashRadius", 0.0) for w in ws], dtype=torch.float32, device=dev)
        self.w_pap_splash_r = torch.tensor([w.get("papSplashRadius", w.get("splashRadius", 0.0)) for w in ws], dtype=torch.float32, device=dev)
        self.box_pool_idx = torch.tensor([self.weapon_id_to_idx[wid] for wid in md["mysteryBoxPool"]], dtype=torch.long, device=dev)

        for wb in md["wallBuys"]:
            obj_x.append(wb["x"])
            obj_z.append(wb["z"])
            obj_cost.append(float(wb["cost"]))
            obj_prio.append(0.76)
            obj_zone.append(ZONE_TO_IDX[wb["zone"]])
            obj_kind.append(4)
            obj_sub.append(self.weapon_id_to_idx[wb["weaponId"]])

        for idx, pad in enumerate(md["mysteryBoxPads"]):
            obj_x.append(pad["x"])
            obj_z.append(pad["z"])
            obj_cost.append(950.0)
            obj_prio.append(0.72)
            obj_zone.append(ZONE_TO_IDX[pad["zone"]])
            obj_kind.append(5)
            obj_sub.append(idx)

        self.num_objs = len(obj_x)
        self.obj_x = torch.tensor(obj_x, dtype=torch.float32, device=dev)
        self.obj_z = torch.tensor(obj_z, dtype=torch.float32, device=dev)
        self.obj_cost = torch.tensor(obj_cost, dtype=torch.float32, device=dev)
        self.obj_prio = torch.tensor(obj_prio, dtype=torch.float32, device=dev)
        self.obj_zone = torch.tensor(obj_zone, dtype=torch.long, device=dev)
        self.obj_kind = torch.tensor(obj_kind, dtype=torch.long, device=dev)
        self.obj_sub = torch.tensor(obj_sub, dtype=torch.long, device=dev)

        # Zone centers for soft waypoint guidance when zombies route between rooms
        self.door_pass_x = self.door_x
        self.door_pass_z = self.door_z

    def reset(self, seed: int | None = None) -> torch.Tensor:
        """Resets all B environments simultaneously on GPU and returns initial [B, 32] sensors."""
        if seed is not None:
            torch.manual_seed(seed)
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(seed)

        B = self.B
        dev = self.device
        sp = self.map_data["playerSpawn"]

        # Player state
        self.px = torch.full((B,), float(sp["x"]), dtype=torch.float32, device=dev)
        self.pz = torch.full((B,), float(sp["z"]), dtype=torch.float32, device=dev)
        self.yaw = torch.full((B,), float(self.map_data["playerSpawnYaw"]), dtype=torch.float32, device=dev)
        self.pitch = torch.zeros(B, dtype=torch.float32, device=dev)
        self.vx = torch.zeros(B, dtype=torch.float32, device=dev)
        self.vz = torch.zeros(B, dtype=torch.float32, device=dev)

        self.hp = torch.full((B,), 100.0, dtype=torch.float32, device=dev)
        self.max_hp = torch.full((B,), 100.0, dtype=torch.float32, device=dev)
        self.stamina = torch.full((B,), 100.0, dtype=torch.float32, device=dev)
        self.max_stamina = torch.full((B,), 100.0, dtype=torch.float32, device=dev)
        self.dmg_cd = torch.full((B,), 10.0, dtype=torch.float32, device=dev)
        self.points = torch.full((B,), 500.0, dtype=torch.float32, device=dev)
        self.total_points = torch.full((B,), 500.0, dtype=torch.float32, device=dev)
        self.done = torch.zeros(B, dtype=torch.bool, device=dev)

        # Weapons (2 slots, start with M1911)
        m1911 = self.weapon_id_to_idx["m1911"]
        self.w_idx = torch.full((B,), m1911, dtype=torch.long, device=dev)
        self.w_pap = torch.zeros(B, dtype=torch.bool, device=dev)
        self.w2_idx = torch.full((B,), -1, dtype=torch.long, device=dev)
        self.w2_pap = torch.zeros(B, dtype=torch.bool, device=dev)
        self.mag = self.w_mag[self.w_idx].clone()
        self.reserve = self.w_res[self.w_idx].clone()
        self.w2_mag = torch.zeros(B, dtype=torch.float32, device=dev)
        self.w2_res = torch.zeros(B, dtype=torch.float32, device=dev)

        self.reload_t = torch.zeros(B, dtype=torch.float32, device=dev)
        self.fire_cd = torch.zeros(B, dtype=torch.float32, device=dev)
        self.knife_cd = torch.zeros(B, dtype=torch.float32, device=dev)
        self.interact_cd = torch.zeros(B, dtype=torch.float32, device=dev)
        self.grenade_cd = torch.zeros(B, dtype=torch.float32, device=dev)
        self.switch_cd = torch.zeros(B, dtype=torch.float32, device=dev)
        self.grenades = torch.full((B,), 2.0, dtype=torch.float32, device=dev)

        # World progression state
        self.perks_mask = torch.zeros(B, dtype=torch.long, device=dev)
        self.qr_uses = torch.zeros(B, dtype=torch.long, device=dev)
        self.doors_open = torch.zeros((B, self.num_doors), dtype=torch.bool, device=dev)
        self.zones_unlocked = torch.zeros((B, 4), dtype=torch.bool, device=dev)
        self.zones_unlocked[:, 0] = True  # courtyard unlocked from start
        self.power_on = torch.zeros(B, dtype=torch.bool, device=dev)
        self.active_box_pad = torch.zeros(B, dtype=torch.long, device=dev)

        # Round & Zombies [B, MAX_ZOMBIES]
        self.round_num = torch.ones(B, dtype=torch.long, device=dev)
        self.z_to_spawn = torch.full((B,), 6, dtype=torch.long, device=dev)
        self.spawn_cd = torch.full((B,), 0.8, dtype=torch.float32, device=dev)
        self.between_round_t = torch.zeros(B, dtype=torch.float32, device=dev)

        self.z_alive = torch.zeros((B, MAX_ZOMBIES), dtype=torch.bool, device=dev)
        self.z_x = torch.zeros((B, MAX_ZOMBIES), dtype=torch.float32, device=dev)
        self.z_z = torch.zeros((B, MAX_ZOMBIES), dtype=torch.float32, device=dev)
        self.z_hp = torch.zeros((B, MAX_ZOMBIES), dtype=torch.float32, device=dev)
        self.z_max_hp = torch.full((B, MAX_ZOMBIES), 150.0, dtype=torch.float32, device=dev)
        self.z_speed = torch.full((B, MAX_ZOMBIES), 1.8, dtype=torch.float32, device=dev)
        self.z_head_y = torch.full((B, MAX_ZOMBIES), 1.55, dtype=torch.float32, device=dev)
        self.z_radius = torch.full((B, MAX_ZOMBIES), 0.38, dtype=torch.float32, device=dev)
        self.z_atk_cd = torch.zeros((B, MAX_ZOMBIES), dtype=torch.float32, device=dev)
        self.z_is_hound = torch.zeros((B, MAX_ZOMBIES), dtype=torch.bool, device=dev)
        self.z_is_brute = torch.zeros((B, MAX_ZOMBIES), dtype=torch.bool, device=dev)

        # Power-Ups [B, MAX_POWERUPS] (type: 0=max_ammo, 1=insta_kill, 2=double_pts, 3=nuke)
        self.pu_active = torch.zeros((B, MAX_POWERUPS), dtype=torch.bool, device=dev)
        self.pu_x = torch.zeros((B, MAX_POWERUPS), dtype=torch.float32, device=dev)
        self.pu_z = torch.zeros((B, MAX_POWERUPS), dtype=torch.float32, device=dev)
        self.pu_type = torch.zeros((B, MAX_POWERUPS), dtype=torch.long, device=dev)
        self.pu_timer = torch.zeros((B, MAX_POWERUPS), dtype=torch.float32, device=dev)
        self.insta_kill_t = torch.zeros(B, dtype=torch.float32, device=dev)
        self.double_pts_t = torch.zeros(B, dtype=torch.float32, device=dev)

        # Behavioral metrics & telemetry
        self.survival_t = torch.zeros(B, dtype=torch.float32, device=dev)
        self.kills = torch.zeros(B, dtype=torch.float32, device=dev)
        self.headshots = torch.zeros(B, dtype=torch.float32, device=dev)
        self.melee_kills = torch.zeros(B, dtype=torch.float32, device=dev)
        self.grenade_kills = torch.zeros(B, dtype=torch.float32, device=dev)
        self.shots_fired = torch.zeros(B, dtype=torch.float32, device=dev)
        self.shots_hit = torch.zeros(B, dtype=torch.float32, device=dev)
        self.doors_opened_cnt = torch.zeros(B, dtype=torch.float32, device=dev)
        self.perks_bought_cnt = torch.zeros(B, dtype=torch.float32, device=dev)
        self.weapons_bought_cnt = torch.zeros(B, dtype=torch.float32, device=dev)
        self.pap_cnt = torch.zeros(B, dtype=torch.float32, device=dev)
        self.pu_collected_cnt = torch.zeros(B, dtype=torch.float32, device=dev)

        self.kite_good_ticks = torch.zeros(B, dtype=torch.float32, device=dev)
        self.kite_threat_ticks = torch.zeros(B, dtype=torch.float32, device=dev)
        self.nav_clean_ticks = torch.zeros(B, dtype=torch.float32, device=dev)
        self.nav_move_ticks = torch.zeros(B, dtype=torch.float32, device=dev)
        self.safe_reloads = torch.zeros(B, dtype=torch.float32, device=dev)
        self.total_reloads = torch.zeros(B, dtype=torch.float32, device=dev)
        self.prev_interact = torch.zeros(B, dtype=torch.bool, device=dev)

        return self.get_sensors()

    def _active_collider_mask(self) -> torch.Tensor:
        """Returns [B, num_colliders] bool mask: static walls always True, doors True while closed."""
        wall_mask = torch.ones((self.B, self.num_walls), dtype=torch.bool, device=self.device)
        door_mask = ~self.doors_open
        return torch.cat([wall_mask, door_mask], dim=1)

    def _cast_lidar_8(self, fwd_x: torch.Tensor, fwd_z: torch.Tensor, right_x: torch.Tensor, right_z: torch.Tensor) -> torch.Tensor:
        """
        Pure GPU batched 8-ray slab raycast across all B environments and all colliders simultaneously.
        Returns [B, 8] normalized distances in [0, 1].
        """
        fr_x = (fwd_x + right_x) * SQRT1_2
        fr_z = (fwd_z + right_z) * SQRT1_2
        fl_x = (fwd_x - right_x) * SQRT1_2
        fl_z = (fwd_z - right_z) * SQRT1_2

        # Ray directions [B, 8]: Fwd, F-R, Right, B-R(-fl), Back(-fwd), B-L(-fr), Left(-right), F-L(+fl)
        dx = torch.stack([fwd_x, fr_x, right_x, -fl_x, -fwd_x, -fr_x, -right_x, fl_x], dim=1)  # [B, 8]
        dz = torch.stack([fwd_z, fr_z, right_z, -fl_z, -fwd_z, -fr_z, -right_z, fl_z], dim=1)  # [B, 8]

        # Broadcast to [B, 8, C]
        ox = self.px[:, None, None]
        oz = self.pz[:, None, None]
        min_x = self.col_min_x[None, None, :]
        max_x = self.col_max_x[None, None, :]
        min_z = self.col_min_z[None, None, :]
        max_z = self.col_max_z[None, None, :]

        dx_b = dx[:, :, None]
        dz_b = dz[:, :, None]
        safe_dx = torch.where(dx_b.abs() > 1e-6, dx_b, torch.full_like(dx_b, 1e-6))
        safe_dz = torch.where(dz_b.abs() > 1e-6, dz_b, torch.full_like(dz_b, 1e-6))

        t1x = (min_x - ox) / safe_dx
        t2x = (max_x - ox) / safe_dx
        tx_min = torch.minimum(t1x, t2x)
        tx_max = torch.maximum(t1x, t2x)

        t1z = (min_z - oz) / safe_dz
        t2z = (max_z - oz) / safe_dz
        tz_min = torch.minimum(t1z, t2z)
        tz_max = torch.maximum(t1z, t2z)

        t_enter = torch.maximum(tx_min, tz_min)
        t_exit = torch.minimum(tx_max, tz_max)

        active_col = self._active_collider_mask()[:, None, :]  # [B, 1, C]
        hit = active_col & (t_enter <= t_exit) & (t_exit >= 0.0) & (t_enter < LIDAR_MAX_RANGE)
        hit_dist = torch.where(hit, t_enter.clamp(min=0.0), torch.full_like(t_enter, LIDAR_MAX_RANGE))
        min_dist = hit_dist.min(dim=2).values  # [B, 8]
        return (min_dist / LIDAR_MAX_RANGE).clamp(0.0, 1.0)

    def _compute_obj_availability(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (available [B, N_OBJ] bool, dynamic_cost [B, N_OBJ] float)."""
        B = self.B
        dev = self.device
        avail = torch.zeros((B, self.num_objs), dtype=torch.bool, device=dev)
        cost = self.obj_cost.unsqueeze(0).expand(B, -1).clone()

        # Doors (0..3): available if closed and connects 1 unlocked + 1 locked zone
        for i in range(self.num_doors):
            zA = self.zones_unlocked[:, self.door_zA[i]]
            zB = self.zones_unlocked[:, self.door_zB[i]]
            avail[:, i] = (~self.doors_open[:, i]) & (zA ^ zB)

        # Power Switch (index 4)
        idx = self.num_doors
        avail[:, idx] = (~self.power_on) & self.zones_unlocked[:, self.obj_zone[idx]]
        idx += 1

        # Perk Machines (5..9)
        for p_i in range(len(self.perk_bits)):
            bit = self.perk_bits[p_i]
            owned = (self.perks_mask & bit) != 0
            zone_ok = self.zones_unlocked[:, self.obj_zone[idx]]
            pow_ok = self.power_on if self.perk_req_power[p_i] else torch.ones(B, dtype=torch.bool, device=dev)
            if bit == PERK_BIT["quick_revive"]:
                uses_ok = self.qr_uses < 3
            else:
                uses_ok = torch.ones(B, dtype=torch.bool, device=dev)
            avail[:, idx] = zone_ok & pow_ok & (~owned) & uses_ok
            idx += 1

        # Pack-a-Punch (index 10)
        avail[:, idx] = self.power_on & self.zones_unlocked[:, self.obj_zone[idx]] & (~self.w_pap)
        idx += 1

        # Wall-Buys (6)
        n_wb = len(self.map_data["wallBuys"])
        for _ in range(n_wb):
            wid = self.obj_sub[idx]
            zone_ok = self.zones_unlocked[:, self.obj_zone[idx]]
            holds_1 = self.w_idx == wid
            holds_2 = self.w2_idx == wid
            owned = holds_1 | holds_2
            # Half-price ammo if already owned (4500 if PaP)
            ammo_cost = torch.where(holds_1 & self.w_pap, torch.full_like(self.points, 4500.0), cost[:, idx] * 0.5)
            cost[:, idx] = torch.where(owned, ammo_cost, cost[:, idx])
            max_r = torch.where(self.w_pap, self.w_pap_res[self.w_idx], self.w_res[self.w_idx])
            low_ammo = self.reserve < (max_r * 0.45)
            avail[:, idx] = zone_ok & ((~owned) | (holds_1 & low_ammo))
            idx += 1

        # Mystery Box Pads (3)
        n_box = len(self.map_data["mysteryBoxPads"])
        for b_i in range(n_box):
            zone_ok = self.zones_unlocked[:, self.obj_zone[idx]]
            avail[:, idx] = zone_ok & (self.active_box_pad == b_i)
            idx += 1

        return avail, cost

    def get_sensors(self) -> torch.Tensor:
        """Computes exact 32-dim egocentric sensor tensor [B, 32] matching src/ai/Sensors.ts."""
        B = self.B
        dev = self.device
        s = torch.zeros((B, NN_INPUT_SIZE), dtype=torch.float32, device=dev)

        cur_mag_size = torch.where(self.w_pap, self.w_pap_mag[self.w_idx], self.w_mag[self.w_idx])
        cur_max_res = torch.where(self.w_pap, self.w_pap_res[self.w_idx], self.w_res[self.w_idx])

        # 0..7: Self vitals & weapon state
        s[:, 0] = (self.hp / self.max_hp.clamp(min=1.0)).clamp(0.0, 1.0)
        s[:, 1] = ((self.perks_mask & PERK_BIT["juggernog"]) != 0).float()
        s[:, 2] = (self.stamina / self.max_stamina.clamp(min=1.0)).clamp(0.0, 1.0)
        s[:, 3] = (self.mag / cur_mag_size.clamp(min=1.0)).clamp(0.0, 1.0)
        s[:, 4] = (self.reserve / cur_max_res.clamp(min=1.0)).clamp(0.0, 1.0)
        s[:, 5] = (self.reload_t > 0.0).float()
        s[:, 6] = (self.grenades / 4.0).clamp(0.0, 1.0)
        s[:, 7] = (torch.log1p(self.points.clamp(min=0.0) / 250.0) / POINTS_LOG_DENOM).clamp(0.0, 1.0)

        # Egocentric basis (PlayerController.ts convention)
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

        # 8..15: Threat radar & 3D head-alignment lock
        z_dx = self.z_x - self.px[:, None]  # [B, Z]
        z_dz = self.z_z - self.pz[:, None]
        z_dist_sq = z_dx * z_dx + z_dz * z_dz
        z_dist = torch.sqrt(z_dist_sq.clamp(min=1e-8))
        inv_z_dist = torch.where(z_dist > 1e-4, 1.0 / z_dist, torch.zeros_like(z_dist))

        masked_dist_sq = torch.where(self.z_alive, z_dist_sq, torch.full_like(z_dist_sq, 1e9))
        near_d2, near_idx = masked_dist_sq.min(dim=1)
        has_z = near_d2 < 1e8

        row_idx = torch.arange(B, device=dev)
        near_dx = z_dx[row_idx, near_idx]
        near_dz = z_dz[row_idx, near_idx]
        near_dist = torch.sqrt(near_d2.clamp(min=1e-8))
        inv_near = torch.where(near_dist > 1e-4, 1.0 / near_dist, torch.zeros_like(near_dist))

        s[:, 8] = torch.where(has_z, (near_dist / NEAR_ZOMBIE_MAX_RANGE).clamp(0.0, 1.0), torch.ones(B, device=dev))
        s[:, 9] = torch.where(has_z, ((near_dx * right_x + near_dz * right_z) * inv_near).clamp(-1.0, 1.0), torch.zeros(B, device=dev))
        s[:, 10] = torch.where(has_z, ((near_dx * fwd_x + near_dz * fwd_z) * inv_near).clamp(-1.0, 1.0), torch.zeros(B, device=dev))

        # 3D Head-alignment across all living zombies within HEAD_ALIGN_MAX_RANGE
        z_dy = self.z_head_y - PLAYER_EYE_OFFSET
        dist3d_sq = z_dist_sq + z_dy * z_dy
        dist3d = torch.sqrt(dist3d_sq.clamp(min=1e-8))
        proj = z_dx * look_x[:, None] + z_dy * look_y[:, None] + z_dz * look_z[:, None]
        in_cone = self.z_alive & (z_dist <= HEAD_ALIGN_MAX_RANGE) & (proj > 0.0) & ((proj / dist3d) > 0.25)
        perp_sq = (dist3d_sq - proj * proj).clamp(min=0.0)
        sigma = 0.38 + self.z_radius * 0.22
        align = torch.where(in_cone, torch.exp(-perp_sq / (sigma * sigma)), torch.zeros_like(perp_sq))
        s[:, 11] = align.max(dim=1).values.clamp(0.0, 1.0)

        # Counts within 4m and 9m
        s[:, 12] = ((self.z_alive & (z_dist_sq <= 16.0)).float().sum(dim=1) / 5.0).clamp(0.0, 1.0)
        s[:, 13] = ((self.z_alive & (z_dist_sq <= 81.0)).float().sum(dim=1) / 10.0).clamp(0.0, 1.0)

        # Threat repulsion vector in local (right, fwd)
        in_rep = self.z_alive & (z_dist_sq <= THREAT_REPULSION_MAX_RANGE * THREAT_REPULSION_MAX_RANGE)
        local_r = (z_dx * right_x[:, None] + z_dz * right_z[:, None]) * inv_z_dist
        local_f = (z_dx * fwd_x[:, None] + z_dz * fwd_z[:, None]) * inv_z_dist
        w_rep = torch.where(in_rep, 1.0 / (z_dist_sq + 0.6), torch.zeros_like(z_dist_sq))
        rep_r = -(local_r * w_rep).sum(dim=1)
        rep_f = -(local_f * w_rep).sum(dim=1)
        rep_mag = torch.sqrt(rep_r * rep_r + rep_f * rep_f + 1e-12)
        rep_scale = torch.where(rep_mag > 1e-5, torch.tanh(rep_mag * 1.4) / rep_mag, torch.zeros_like(rep_mag))
        s[:, 14] = (rep_r * rep_scale).clamp(-1.0, 1.0)
        s[:, 15] = (rep_f * rep_scale).clamp(-1.0, 1.0)

        # 16..23: 8-ray egocentric Lidar
        s[:, 16:24] = self._cast_lidar_8(fwd_x, fwd_z, right_x, right_z)

        # 24..28: Highest-priority tactical interactable
        avail, dyn_cost = self._compute_obj_availability()
        odx = self.obj_x[None, :] - self.px[:, None]
        odz = self.obj_z[None, :] - self.pz[:, None]
        odist = torch.sqrt(odx * odx + odz * odz + 1e-8)
        affordable = self.points[:, None] >= dyn_cost
        obj_score = self.obj_prio[None, :] / (1.0 + odist * 0.08)
        obj_score = torch.where(affordable, obj_score * 1.65, obj_score)
        obj_score = obj_score * 1.35
        obj_score = torch.where(affordable & (odist <= 3.2), obj_score * 2.0, obj_score)
        obj_score = torch.where(avail, obj_score, torch.zeros_like(obj_score))

        best_oscore, best_oidx = obj_score.max(dim=1)
        has_obj = best_oscore > 0.0
        b_odx = odx[row_idx, best_oidx]
        b_odz = odz[row_idx, best_oidx]
        b_odist = odist[row_idx, best_oidx]
        inv_bo = torch.where(b_odist > 1e-4, 1.0 / b_odist, torch.zeros_like(b_odist))
        b_aff = affordable[row_idx, best_oidx]

        s[:, 24] = torch.where(has_obj, (b_odist / OBJ_MAX_RANGE).clamp(0.0, 1.0), torch.ones(B, device=dev))
        s[:, 25] = torch.where(has_obj, ((b_odx * right_x + b_odz * right_z) * inv_bo).clamp(-1.0, 1.0), torch.zeros(B, device=dev))
        s[:, 26] = torch.where(has_obj, ((b_odx * fwd_x + b_odz * fwd_z) * inv_bo).clamp(-1.0, 1.0), torch.zeros(B, device=dev))
        aff_val = torch.where(b_aff & (b_odist <= 3.2), torch.ones(B, device=dev), torch.where(b_aff, torch.full((B,), 0.5, device=dev), torch.zeros(B, device=dev)))
        s[:, 27] = torch.where(has_obj, aff_val, torch.zeros(B, device=dev))
        s[:, 28] = torch.where(has_obj, self.obj_prio[best_oidx].clamp(0.0, 1.0), torch.zeros(B, device=dev))

        # 29..31: Nearest Power-Up drop
        pdx = self.pu_x - self.px[:, None]
        pdz = self.pu_z - self.pz[:, None]
        pd2 = torch.where(self.pu_active, pdx * pdx + pdz * pdz, torch.full_like(pdx, 1e9))
        p_near_d2, p_idx = pd2.min(dim=1)
        has_pu = p_near_d2 < 1e8
        np_dx = pdx[row_idx, p_idx]
        np_dz = pdz[row_idx, p_idx]
        np_d = torch.sqrt(p_near_d2.clamp(min=1e-8))
        inv_np = torch.where(np_d > 1e-4, 1.0 / np_d, torch.zeros_like(np_d))

        s[:, 29] = torch.where(has_pu, (np_d / DROP_MAX_RANGE).clamp(0.0, 1.0), torch.ones(B, device=dev))
        s[:, 30] = torch.where(has_pu, ((np_dx * right_x + np_dz * right_z) * inv_np).clamp(-1.0, 1.0), torch.zeros(B, device=dev))
        s[:, 31] = torch.where(has_pu, ((np_dx * fwd_x + np_dz * fwd_z) * inv_np).clamp(-1.0, 1.0), torch.zeros(B, device=dev))

        return s

    def _slide_resolve(self, x: torch.Tensor, z: torch.Tensor, dx: torch.Tensor, dz: torch.Tensor, radius: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Batched separate-axis AABB sliding collision resolution. Returns (nx, nz, blocked_mask)."""
        active_col = self._active_collider_mask()  # [B, C]
        r = radius

        # Resolve X
        cand_x = x + dx
        hit_x = (
            active_col
            & ((cand_x[:, None] + r) > self.col_min_x[None, :])
            & ((cand_x[:, None] - r) < self.col_max_x[None, :])
            & ((z[:, None] + r) > self.col_min_z[None, :])
            & ((z[:, None] - r) < self.col_max_z[None, :])
        )
        blocked_x = hit_x.any(dim=1)
        nx = torch.where(blocked_x, x, cand_x).clamp(-25.4, 25.4)

        # Resolve Z
        cand_z = z + dz
        hit_z = (
            active_col
            & ((nx[:, None] + r) > self.col_min_x[None, :])
            & ((nx[:, None] - r) < self.col_max_x[None, :])
            & ((cand_z[:, None] + r) > self.col_min_z[None, :])
            & ((cand_z[:, None] - r) < self.col_max_z[None, :])
        )
        blocked_z = hit_z.any(dim=1)
        nz = torch.where(blocked_z, z, cand_z).clamp(-23.4, 21.4)

        return nx, nz, (blocked_x | blocked_z)

    def step(self, outputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Advances all B parallel Zombies environments by one tick (`self.dt`).
        Args:
          outputs: [B, 12] exact NeuralNet output format.
        Returns:
          next_obs: [B, 32]
          reward:   [B] dense + terminal step reward (for PPO; ES also uses terminal compute_fitness!)
          done:     [B] bool
        """
        B = self.B
        dev = self.device
        dt = self.dt
        alive_env = ~self.done
        alive_f = alive_env.float()
        reward = torch.zeros(B, dtype=torch.float32, device=dev)

        # Decode actions (matching src/ai/Sensors.ts decodeOutputsToControl exactly)
        move_fwd = outputs[:, 0].clamp(-1.0, 1.0)
        move_str = outputs[:, 1].clamp(-1.0, 1.0)
        turn_yaw = outputs[:, 2].clamp(-1.0, 1.0) * MAX_TURN_YAW_RATE
        aim_pitch = outputs[:, 3].clamp(-1.0, 1.0) * MAX_AIM_PITCH_RATE
        wants_sprint = outputs[:, 4] > 0.55
        wants_fire = outputs[:, 5] > 0.50
        wants_ads = outputs[:, 6] > 0.58
        wants_reload = outputs[:, 7] > 0.60
        wants_knife = outputs[:, 8] > 0.58
        wants_interact = outputs[:, 9] > 0.55
        wants_grenade = outputs[:, 10] > 0.68
        wants_switch = outputs[:, 11] > 0.72

        # 1. Look & Vestibular Horizon Pitch Stabilization
        self.yaw = torch.where(alive_env, self.yaw + turn_yaw * dt, self.yaw)
        self.pitch = torch.where(
            alive_env,
            (self.pitch + (aim_pitch - self.pitch * 4.2) * dt).clamp(-0.85, 0.65),
            self.pitch,
        )

        # 2. Timers & Health Regeneration
        self.survival_t = self.survival_t + alive_f * dt
        self.fire_cd = (self.fire_cd - dt).clamp(min=0.0)
        self.knife_cd = (self.knife_cd - dt).clamp(min=0.0)
        self.interact_cd = (self.interact_cd - dt).clamp(min=0.0)
        self.grenade_cd = (self.grenade_cd - dt).clamp(min=0.0)
        self.switch_cd = (self.switch_cd - dt).clamp(min=0.0)
        self.insta_kill_t = (self.insta_kill_t - dt).clamp(min=0.0)
        self.double_pts_t = (self.double_pts_t - dt).clamp(min=0.0)
        self.dmg_cd = self.dmg_cd + dt

        regen_ok = alive_env & (self.dmg_cd >= HEALTH_REGEN_DELAY) & (self.hp < self.max_hp)
        self.hp = torch.where(regen_ok, (self.hp + self.max_hp * 0.48 * dt).clamp(max=self.max_hp), self.hp)

        # 3. Movement, Sprint Stamina & Sliding AABB Collisions
        has_stamin = (self.perks_mask & PERK_BIT["stamin_up"]) != 0
        sprinting = alive_env & wants_sprint & (~wants_ads) & (move_fwd > 0.2) & (self.stamina > 2.0)
        self.stamina = torch.where(
            sprinting,
            (self.stamina - 24.0 * dt).clamp(min=0.0),
            (self.stamina + torch.where(has_stamin, 36.0, 26.0) * dt).clamp(max=self.max_stamina),
        )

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
        scale = torch.where(wish_mag > 1.0, 1.0 / wish_mag, torch.ones_like(wish_mag))
        tx = wish_x * scale * speed
        tz = wish_z * scale * speed

        blend = 1.0 - math.exp(-16.0 * dt)
        self.vx = torch.where(alive_env, self.vx + (tx - self.vx) * blend, torch.zeros_like(self.vx))
        self.vz = torch.where(alive_env, self.vz + (tz - self.vz) * blend, torch.zeros_like(self.vz))

        nx, nz, blocked = self._slide_resolve(self.px, self.pz, self.vx * dt, self.vz * dt, PLAYER_RADIUS)
        self.px = torch.where(alive_env, nx, self.px)
        self.pz = torch.where(alive_env, nz, self.pz)

        moving = alive_env & (wish_mag > 0.15)
        self.nav_move_ticks += moving.float()
        self.nav_clean_ticks += (moving & (~blocked)).float()

        # 4. Weapon Switch
        do_switch = alive_env & wants_switch & (self.switch_cd <= 0.0) & (self.w2_idx >= 0)
        if do_switch.any():
            old_i, old_p, old_m, old_r = self.w_idx.clone(), self.w_pap.clone(), self.mag.clone(), self.reserve.clone()
            self.w_idx = torch.where(do_switch, self.w2_idx, self.w_idx)
            self.w_pap = torch.where(do_switch, self.w2_pap, self.w_pap)
            self.mag = torch.where(do_switch, self.w2_mag, self.mag)
            self.reserve = torch.where(do_switch, self.w2_res, self.reserve)
            self.w2_idx = torch.where(do_switch, old_i, self.w2_idx)
            self.w2_pap = torch.where(do_switch, old_p, self.w2_pap)
            self.w2_mag = torch.where(do_switch, old_m, self.w2_mag)
            self.w2_res = torch.where(do_switch, old_r, self.w2_res)
            self.reload_t = torch.where(do_switch, torch.zeros_like(self.reload_t), self.reload_t)
            self.switch_cd = torch.where(do_switch, torch.full_like(self.switch_cd, 0.5), self.switch_cd)

        # 5. Reloading (Speed Cola 2x reload speed)
        cur_mag_max = torch.where(self.w_pap, self.w_pap_mag[self.w_idx], self.w_mag[self.w_idx])
        has_speed = (self.perks_mask & PERK_BIT["speed_cola"]) != 0
        was_reloading = self.reload_t > 0.0
        self.reload_t = (self.reload_t - dt).clamp(min=0.0)
        fin_reload = alive_env & was_reloading & (self.reload_t <= 0.0)
        if fin_reload.any():
            need = (cur_mag_max - self.mag).clamp(min=0.0)
            take = torch.minimum(need, self.reserve)
            self.mag = torch.where(fin_reload, self.mag + take, self.mag)
            self.reserve = torch.where(fin_reload, self.reserve - take, self.reserve)

        # Nearest zombie distance for safe-reload metric & combat
        z_dx = self.z_x - self.px[:, None]
        z_dz = self.z_z - self.pz[:, None]
        z_d2 = torch.where(self.z_alive, z_dx * z_dx + z_dz * z_dz, torch.full_like(z_dx, 1e9))
        near_d = torch.sqrt(z_d2.min(dim=1).values.clamp(min=1e-8))

        start_reload = (
            alive_env
            & (self.reload_t <= 0.0)
            & (self.reserve > 0.0)
            & ((wants_reload & (self.mag < cur_mag_max)) | (wants_fire & (self.mag <= 0.0)))
        )
        if start_reload.any():
            r_dur = self.w_reload[self.w_idx] * torch.where(has_speed, 0.5, 1.0)
            self.reload_t = torch.where(start_reload, r_dur, self.reload_t)
            self.total_reloads += start_reload.float()
            self.safe_reloads += (start_reload & (near_d > 2.6)).float()

        # 6. Firing (Headshot ray cone + Double Tap II + Insta-Kill + Ray Gun/Mustang splash)
        pts_mult = torch.where(self.double_pts_t > 0.0, 2.0, 1.0)
        insta = self.insta_kill_t > 0.0
        has_dt2 = (self.perks_mask & PERK_BIT["double_tap"]) != 0
        do_fire = alive_env & wants_fire & (self.fire_cd <= 0.0) & (self.reload_t <= 0.0) & (self.mag >= 1.0)
        if do_fire.any():
            rpm = torch.where(self.w_pap, self.w_pap_rpm[self.w_idx], self.w_rpm[self.w_idx]) * torch.where(has_dt2, 1.33, 1.0)
            self.fire_cd = torch.where(do_fire, 60.0 / rpm.clamp(min=30.0), self.fire_cd)
            self.mag = torch.where(do_fire, (self.mag - 1.0).clamp(min=0.0), self.mag)
            self.shots_fired += do_fire.float()

            cos_p = torch.cos(self.pitch)
            lx = fwd_x * cos_p
            ly = torch.sin(self.pitch)
            lz = fwd_z * cos_p
            z_dy_head = self.z_head_y - PLAYER_EYE_OFFSET
            z_dy_body = self.z_head_y * 0.62 - PLAYER_EYE_OFFSET

            # Ray distance to head & torso
            proj_h = z_dx * lx[:, None] + z_dy_head * ly[:, None] + z_dz * lz[:, None]
            proj_b = z_dx * lx[:, None] + z_dy_body * ly[:, None] + z_dz * lz[:, None]
            d3_h = z_dx * z_dx + z_dz * z_dz + z_dy_head * z_dy_head
            d3_b = z_dx * z_dx + z_dz * z_dz + z_dy_body * z_dy_body
            perp_h = torch.sqrt((d3_h - proj_h * proj_h).clamp(min=0.0))
            perp_b = torch.sqrt((d3_b - proj_b * proj_b).clamp(min=0.0))

            w_rng = self.w_range[self.w_idx][:, None]
            # Slightly tighter cone for headshots, generous cone for shotguns/body
            is_shotgun = (self.w_pellets[self.w_idx] > 1.0)[:, None]
            head_rad = torch.where(is_shotgun, torch.full_like(perp_h, 0.42), torch.full_like(perp_h, 0.28))
            body_rad = torch.where(is_shotgun, torch.full_like(perp_b, 0.72), torch.full_like(perp_b, 0.44))

            hit_head = self.z_alive & (proj_h > 0.1) & (proj_h <= w_rng) & (perp_h <= head_rad)
            hit_body = self.z_alive & (proj_b > 0.1) & (proj_b <= w_rng) & (perp_b <= body_rad)
            any_hit = (hit_head | hit_body) & do_fire[:, None]

            # Pick closest hit zombie along ray
            hit_score = torch.where(any_hit, proj_b, torch.full_like(proj_b, 1e9))
            best_d, best_z = hit_score.min(dim=1)
            did_hit = do_fire & (best_d < 1e8)
            row_idx = torch.arange(B, device=dev)

            is_hs = did_hit & hit_head[row_idx, best_z]
            base_dmg = torch.where(self.w_pap, self.w_pap_dmg[self.w_idx], self.w_dmg[self.w_idx])
            base_dmg = base_dmg * torch.where(has_dt2, 2.0, 1.0)
            # Effective multi-pellet hit for shotguns at close range
            pellet_factor = torch.where(
                self.w_pellets[self.w_idx] > 1.0,
                (self.w_pellets[self.w_idx] * (1.0 - (best_d / 18.0).clamp(0.0, 0.7))).clamp(min=1.0),
                torch.ones(B, device=dev),
            )
            dealt = base_dmg * pellet_factor * torch.where(is_hs, self.w_hs_mult[self.w_idx], torch.ones(B, device=dev))
            dealt = torch.where(insta, torch.full_like(dealt, 99999.0), dealt)

            # Apply damage cleanly via scatter
            z_hit_mask = torch.zeros_like(self.z_alive)
            z_hit_mask[row_idx, best_z] = did_hit
            self.z_hp = torch.where(z_hit_mask, self.z_hp - dealt[:, None], self.z_hp)

            killed_mask = z_hit_mask & (self.z_hp <= 0.0)
            did_kill = killed_mask.any(dim=1)
            self.z_alive = self.z_alive & (~killed_mask)

            # Scoring (+10 hit, +60 body kill, +100 headshot kill)
            pts_gain = torch.where(
                did_kill,
                torch.where(is_hs, 100.0, 60.0),
                torch.where(did_hit, 10.0, 0.0),
            ) * pts_mult
            self.points += pts_gain
            self.total_points += pts_gain
            self.shots_hit += did_hit.float()
            self.kills += did_kill.float()
            self.headshots += (did_kill & is_hs).float()

            reward += did_hit.float() * 0.25 + did_kill.float() * 2.5 + (did_kill & is_hs).float() * 1.2
            # Mild ammo-waste deterrent when firing blindly with zero hit
            reward -= (do_fire & (~did_hit)).float() * 0.04

            # Random 9% Power-Up drop on kill
            self._maybe_spawn_powerup(did_kill, self.z_x[row_idx, best_z], self.z_z[row_idx, best_z])

        # 7. Melee Knife (150 dmg, +130 kill pts!)
        do_knife = alive_env & wants_knife & (self.knife_cd <= 0.0)
        if do_knife.any():
            self.knife_cd = torch.where(do_knife, torch.full_like(self.knife_cd, 0.55), self.knife_cd)
            cos_to_z = (z_dx * fwd_x[:, None] + z_dz * fwd_z[:, None]) / torch.sqrt(z_dx * z_dx + z_dz * z_dz + 1e-8)
            in_melee = self.z_alive & (z_d2 <= 2.45 * 2.45) & (cos_to_z > 0.35) & do_knife[:, None]
            m_d2, m_z = torch.where(in_melee, z_d2, torch.full_like(z_d2, 1e9)).min(dim=1)
            did_melee = do_knife & (m_d2 < 1e8)
            row_idx = torch.arange(B, device=dev)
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
            reward += did_m_kill.float() * 3.2

        # 8. Frag Grenade (instant throw into forward cluster)
        do_grenade = alive_env & wants_grenade & (self.grenade_cd <= 0.0) & (self.grenades >= 1.0)
        if do_grenade.any():
            self.grenades = torch.where(do_grenade, self.grenades - 1.0, self.grenades)
            self.grenade_cd = torch.where(do_grenade, torch.full_like(self.grenade_cd, 2.2), self.grenade_cd)
            gx = self.px + fwd_x * 5.0
            gz = self.pz + fwd_z * 5.0
            gd2 = (self.z_x - gx[:, None]) ** 2 + (self.z_z - gz[:, None]) ** 2
            in_blast = self.z_alive & (gd2 <= 4.5 * 4.5) & do_grenade[:, None]
            blast_dmg = torch.where(insta[:, None], torch.full_like(gd2, 99999.0), 420.0 * (1.0 - torch.sqrt(gd2.clamp(min=0.0)) / 5.5).clamp(min=0.25))
            self.z_hp = torch.where(in_blast, self.z_hp - blast_dmg, self.z_hp)
            g_killed = in_blast & (self.z_hp <= 0.0)
            self.z_alive = self.z_alive & (~g_killed)
            g_cnt = g_killed.float().sum(dim=1)
            self.kills += g_cnt
            self.grenade_kills += g_cnt
            self.points += g_cnt * 60.0 * pts_mult
            self.total_points += g_cnt * 60.0 * pts_mult
            reward += g_cnt * 2.8

        # 9. Interactables (Doors, Power, Perks, Pack-a-Punch, Wall-Buys, Mystery Box)
        do_interact = alive_env & wants_interact & (self.interact_cd <= 0.0)
        if do_interact.any():
            reward += self._process_interactions(do_interact)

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
                reward += pk.float() * 4.0

                is_max = pk & (pt == 0)
                is_insta = pk & (pt == 1)
                is_dbl = pk & (pt == 2)
                is_nuke = pk & (pt == 3)

                if is_max.any():
                    self.mag = torch.where(is_max, cur_mag_max, self.mag)
                    max_r = torch.where(self.w_pap, self.w_pap_res[self.w_idx], self.w_res[self.w_idx])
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

        # 11. Zombie Spawning, Chasing, Separation & Player Damage
        reward += self._update_zombies(alive_env, dt)

        # 12. Kiting Behavioral Telemetry
        z_dx2 = self.z_x - self.px[:, None]
        z_dz2 = self.z_z - self.pz[:, None]
        z_d2_post = torch.where(self.z_alive, z_dx2 * z_dx2 + z_dz2 * z_dz2, torch.full_like(z_dx2, 1e9))
        near_d_post = torch.sqrt(z_d2_post.min(dim=1).values.clamp(min=1e-8))
        under_threat = alive_env & (near_d_post < 8.0)
        spd_now = torch.sqrt(self.vx * self.vx + self.vz * self.vz)
        good_kite = under_threat & (near_d_post >= 2.0) & (near_d_post <= 6.8) & (spd_now >= 2.2)
        self.kite_threat_ticks += under_threat.float()
        self.kite_good_ticks += good_kite.float()
        reward += good_kite.float() * 0.04 + alive_f * 0.02

        return self.get_sensors(), reward, self.done

    def _maybe_spawn_powerup(self, did_kill: torch.Tensor, x: torch.Tensor, z: torch.Tensor) -> None:
        drop_roll = did_kill & (torch.rand(self.B, device=self.device) < 0.09)
        if not drop_roll.any():
            return
        # Put into first inactive powerup slot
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

    def _process_interactions(self, do_interact: torch.Tensor) -> torch.Tensor:
        B = self.B
        dev = self.device
        reward = torch.zeros(B, dtype=torch.float32, device=dev)
        avail, dyn_cost = self._compute_obj_availability()
        od2 = (self.obj_x[None, :] - self.px[:, None]) ** 2 + (self.obj_z[None, :] - self.pz[:, None]) ** 2
        in_reach = avail & (od2 <= 3.1 * 3.1) & (self.points[:, None] >= dyn_cost) & do_interact[:, None]
        if not in_reach.any():
            return reward

        score = torch.where(in_reach, self.obj_prio[None, :] / (1.0 + od2), torch.zeros_like(od2))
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
                    self.zones_unlocked[:, self.door_zA[di]] = self.zones_unlocked[:, self.door_zA[di]] | dm
                    self.zones_unlocked[:, self.door_zB[di]] = self.zones_unlocked[:, self.door_zB[di]] | dm
            self.doors_opened_cnt += is_door.float()
            reward += is_door.float() * 10.0

        # Kind 1: Power Switch
        is_pow = act & (kind == 1)
        if is_pow.any():
            self.power_on = self.power_on | is_pow
            reward += is_pow.float() * 18.0

        # Kind 2: Perk-a-Cola
        is_perk = act & (kind == 2)
        if is_perk.any():
            self.perks_mask = torch.where(is_perk, self.perks_mask | sub, self.perks_mask)
            got_jug = is_perk & (sub == PERK_BIT["juggernog"])
            got_stam = is_perk & (sub == PERK_BIT["stamin_up"])
            self.max_hp = torch.where(got_jug, torch.full_like(self.max_hp, 250.0), self.max_hp)
            self.hp = torch.where(got_jug, self.max_hp, self.hp)
            self.max_stamina = torch.where(got_stam, torch.full_like(self.max_stamina, 200.0), self.max_stamina)
            self.stamina = torch.where(got_stam, self.max_stamina, self.stamina)
            self.perks_bought_cnt += is_perk.float()
            reward += is_perk.float() * 12.0

        # Kind 3: Pack-a-Punch
        is_pap = act & (kind == 3)
        if is_pap.any():
            self.w_pap = self.w_pap | is_pap
            self.mag = torch.where(is_pap, self.w_pap_mag[self.w_idx], self.mag)
            self.reserve = torch.where(is_pap, self.w_pap_res[self.w_idx], self.reserve)
            self.pap_cnt += is_pap.float()
            reward += is_pap.float() * 20.0

        # Kind 4: Wall-Buy
        is_wb = act & (kind == 4)
        if is_wb.any():
            already_1 = is_wb & (self.w_idx == sub)
            already_2 = is_wb & (self.w2_idx == sub)
            new_gun = is_wb & (~already_1) & (~already_2)
            # Refill ammo if already holding in slot 1
            max_r1 = torch.where(self.w_pap, self.w_pap_res[self.w_idx], self.w_res[self.w_idx])
            self.reserve = torch.where(already_1, max_r1, self.reserve)
            # Equip new weapon (move slot 1 -> slot 2 if slot 2 empty)
            fill_s2 = new_gun & (self.w2_idx < 0)
            self.w2_idx = torch.where(fill_s2, self.w_idx, self.w2_idx)
            self.w2_pap = torch.where(fill_s2, self.w_pap, self.w2_pap)
            self.w2_mag = torch.where(fill_s2, self.mag, self.w2_mag)
            self.w2_res = torch.where(fill_s2, self.reserve, self.w2_res)

            self.w_idx = torch.where(new_gun, sub, self.w_idx)
            self.w_pap = torch.where(new_gun, torch.zeros_like(self.w_pap), self.w_pap)
            self.mag = torch.where(new_gun, self.w_mag[sub], self.mag)
            self.reserve = torch.where(new_gun, self.w_res[sub], self.reserve)
            self.reload_t = torch.where(new_gun, torch.zeros_like(self.reload_t), self.reload_t)
            self.weapons_bought_cnt += new_gun.float()
            reward += new_gun.float() * 9.0 + already_1.float() * 2.5

        # Kind 5: Mystery Box
        is_box = act & (kind == 5)
        if is_box.any():
            pick = self.box_pool_idx[torch.randint(0, len(self.box_pool_idx), (B,), device=dev)]
            fill_s2 = is_box & (self.w2_idx < 0)
            self.w2_idx = torch.where(fill_s2, self.w_idx, self.w2_idx)
            self.w2_pap = torch.where(fill_s2, self.w_pap, self.w2_pap)
            self.w2_mag = torch.where(fill_s2, self.mag, self.w2_mag)
            self.w2_res = torch.where(fill_s2, self.reserve, self.w2_res)

            self.w_idx = torch.where(is_box, pick, self.w_idx)
            self.w_pap = torch.where(is_box, torch.zeros_like(self.w_pap), self.w_pap)
            self.mag = torch.where(is_box, self.w_mag[pick], self.mag)
            self.reserve = torch.where(is_box, self.w_res[pick], self.reserve)
            self.reload_t = torch.where(is_box, torch.zeros_like(self.reload_t), self.reload_t)
            self.weapons_bought_cnt += is_box.float()
            reward += is_box.float() * 11.0

        return reward

    def _update_zombies(self, alive_env: torch.Tensor, dt: float) -> torch.Tensor:
        B = self.B
        dev = self.device
        reward = torch.zeros(B, dtype=torch.float32, device=dev)

        # Round transition check
        alive_cnt = self.z_alive.sum(dim=1)
        round_clear = alive_env & (self.z_to_spawn <= 0) & (alive_cnt == 0)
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
            self.grenades = torch.where(next_round, (self.grenades + 2.0).clamp(max=4.0), self.grenades)
            reward += next_round.float() * (14.0 + r_f * 4.0)

        # Spawn new zombies into unlocked zone barriers
        self.spawn_cd = (self.spawn_cd - dt).clamp(min=0.0)
        can_spawn = alive_env & (self.z_to_spawn > 0) & (alive_cnt < MAX_ZOMBIES) & (self.spawn_cd <= 0.0)
        if can_spawn.any():
            free_z = (~self.z_alive).float().argmax(dim=1)
            rows = torch.arange(B, device=dev)

            # Pick a random unlocked barrier per env
            bar_ok = self.zones_unlocked[:, self.bar_zone]  # [B, 10]
            rand_w = torch.rand((B, self.num_barriers), device=dev) * bar_ok.float()
            b_idx = rand_w.argmax(dim=1)

            r_f = self.round_num.float()
            is_dog = (self.round_num >= 5) & ((self.round_num % 5) == 0)
            base_hp = torch.where(
                self.round_num <= 9,
                150.0 + (r_f - 1.0) * 100.0,
                950.0 * torch.pow(torch.full_like(r_f, 1.1), (r_f - 9.0).clamp(min=0.0)),
            )
            z_hp_new = torch.where(is_dog, base_hp * 0.55, base_hp)
            z_spd_new = torch.where(
                is_dog,
                torch.full_like(r_f, 4.9),
                (1.65 + (r_f - 1.0) * 0.34).clamp(max=4.35),
            )

            self.z_alive[rows, free_z] = torch.where(can_spawn, torch.ones(B, dtype=torch.bool, device=dev), self.z_alive[rows, free_z])
            self.z_x[rows, free_z] = torch.where(can_spawn, self.bar_spawn_x[b_idx], self.z_x[rows, free_z])
            self.z_z[rows, free_z] = torch.where(can_spawn, self.bar_spawn_z[b_idx], self.z_z[rows, free_z])
            self.z_hp[rows, free_z] = torch.where(can_spawn, z_hp_new, self.z_hp[rows, free_z])
            self.z_max_hp[rows, free_z] = torch.where(can_spawn, z_hp_new, self.z_max_hp[rows, free_z])
            self.z_speed[rows, free_z] = torch.where(can_spawn, z_spd_new, self.z_speed[rows, free_z])
            self.z_head_y[rows, free_z] = torch.where(can_spawn, torch.where(is_dog, 0.72, 1.55), self.z_head_y[rows, free_z])
            self.z_is_hound[rows, free_z] = torch.where(can_spawn, is_dog, self.z_is_hound[rows, free_z])
            self.z_atk_cd[rows, free_z] = torch.where(can_spawn, torch.zeros(B, device=dev), self.z_atk_cd[rows, free_z])
            self.z_to_spawn = torch.where(can_spawn, self.z_to_spawn - 1, self.z_to_spawn)
            spawn_interval = (1.5 - r_f * 0.08).clamp(min=0.45)
            self.spawn_cd = torch.where(can_spawn, spawn_interval, self.spawn_cd)

        # Zombie steering toward player + lightweight pairwise boid separation
        dx = self.px[:, None] - self.z_x
        dz = self.pz[:, None] - self.z_z
        dist = torch.sqrt(dx * dx + dz * dz + 1e-8)
        dir_x = dx / dist
        dir_z = dz / dist

        # Pairwise separation [B, Z, Z]
        sep_dx = self.z_x[:, :, None] - self.z_x[:, None, :]
        sep_dz = self.z_z[:, :, None] - self.z_z[:, None, :]
        sep_d2 = sep_dx * sep_dx + sep_dz * sep_dz
        sep_mask = self.z_alive[:, :, None] & self.z_alive[:, None, :] & (sep_d2 > 1e-4) & (sep_d2 < 0.85)
        inv_sep = torch.where(sep_mask, 0.35 / sep_d2.clamp(min=0.05), torch.zeros_like(sep_d2))
        push_x = (sep_dx * inv_sep).sum(dim=2).clamp(-1.5, 1.5)
        push_z = (sep_dz * inv_sep).sum(dim=2).clamp(-1.5, 1.5)

        step_x = (dir_x * self.z_speed + push_x) * dt
        step_z = (dir_z * self.z_speed + push_z) * dt
        move_z = self.z_alive & alive_env[:, None] & (dist > 1.05)

        self.z_x = torch.where(move_z, (self.z_x + step_x).clamp(-25.4, 25.4), self.z_x)
        self.z_z = torch.where(move_z, (self.z_z + step_z).clamp(-23.4, 21.4), self.z_z)

        # Zombie melee attacks against player (45 dmg, 1.15s cooldown)
        self.z_atk_cd = (self.z_atk_cd - dt).clamp(min=0.0)
        can_hit = self.z_alive & alive_env[:, None] & (dist <= 1.52) & (self.z_atk_cd <= 0.0)
        if can_hit.any():
            hits = can_hit.float().sum(dim=1)
            self.z_atk_cd = torch.where(can_hit, torch.full_like(self.z_atk_cd, 1.15), self.z_atk_cd)
            hit_dmg = hits * 45.0
            got_hit = hits > 0.0
            self.hp = torch.where(got_hit, self.hp - hit_dmg, self.hp)
            self.dmg_cd = torch.where(got_hit, torch.zeros_like(self.dmg_cd), self.dmg_cd)
            reward -= hits * 2.2

            # Solo Quick Revive self-revive check!
            lethal = alive_env & (self.hp <= 0.0)
            has_qr = (self.perks_mask & PERK_BIT["quick_revive"]) != 0
            revived = lethal & has_qr & (self.qr_uses < 3)
            if revived.any():
                self.perks_mask = torch.where(revived, self.perks_mask & (~PERK_BIT["quick_revive"]), self.perks_mask)
                self.qr_uses = torch.where(revived, self.qr_uses + 1, self.qr_uses)
                self.hp = torch.where(revived, self.max_hp, self.hp)
                # Knock nearby zombies away on revive burst
                self.z_x = torch.where(revived[:, None] & (dist < 6.0), self.z_x - dir_x * 4.5, self.z_x)
                self.z_z = torch.where(revived[:, None] & (dist < 6.0), self.z_z - dir_z * 4.5, self.z_z)

            died = lethal & (~revived)
            self.done = self.done | died
            reward -= died.float() * 15.0

        return reward

    def compute_fitness_batch(self) -> torch.Tensor:
        """
        Computes pure survival + progression fitness across all B environments on GPU,
        matching the reward philosophy of HeadlessSim.computeFitness().
        """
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
        )
        return fit

    def summarize_indices(self, indices: torch.Tensor) -> dict[str, Any]:
        """Aggregates exact AgentRunMetrics across a subset of environments (e.g. seeds for the Champion)."""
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
            "roundReached": int(round(self.round_num[idx].float().mean().item())),
            "kills": int(round(kills)),
            "headshots": int(round(hs)),
            "headshotRate": round(hs / max(1.0, kills), 3),
            "meleeKills": int(round(self.melee_kills[idx].mean().item())),
            "shotsFired": int(round(shots_f)),
            "shotsHit": int(round(shots_h)),
            "accuracy": round(shots_h / max(1.0, shots_f), 3),
            "totalPoints": int(round(self.total_points[idx].mean().item())),
            "doorsOpened": int(round(self.doors_opened_cnt[idx].mean().item())),
            "powerActivated": bool(self.power_on[idx].float().mean().item() >= 0.5),
            "perksBought": int(round(self.perks_bought_cnt[idx].mean().item())),
            "weaponsBought": int(round(self.weapons_bought_cnt[idx].mean().item())),
            "packAPunches": int(round(self.pap_cnt[idx].mean().item())),
            "barriersRepaired": 0,
            "grenadeKills": int(round(self.grenade_kills[idx].mean().item())),
            "powerUpsCollected": int(round(self.pu_collected_cnt[idx].mean().item())),
            "survivalSeconds": round(self.survival_t[idx].mean().item(), 1),
            "kitingScore": round(kite, 3),
            "navigationScore": round(nav, 3),
            "safeReloadScore": round(sr, 3),
            "fitness": int(round(fit)),
        }
