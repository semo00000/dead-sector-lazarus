#!/usr/bin/env python3
"""
Automated 1:1 parity, physics & CUDA stress verification for Project Lazarus v4 TarMAC (539,728 params):
  1. Verifies exact 168-dim Shared Squad Tactical Sensor parity (< 1e-4) between `env_cuda_squad.py`
     and `src/ai/Sensors.ts` (including teammate points, Field Upgrade charge/active, reload,
     5m threat pressure, bleedout timer, all 3 Relay states/progress/distances & Boss HP ratio!).
  2. Verifies PyTorch `LazarusSquadGRU.forward_squad` (4x4 Multi-Head TarMAC Attention over 4 bots'
     GRU-256 hidden states with NON-ZERO `comm_out`!) matches TypeScript `NeuralNet.forwardSquad`
     to < 1e-4 across 30 recurrent steps x 4 operators x 16 outputs!
  3. Verifies Zero-Drift `--warmstart-v3` lift from `lazarus_v3_solo_banked.pt` matches v3 `LazarusGRU`
     to < 1e-5 on outputs [0..14] across 12 steps of 4-agent TarMAC Squad Attention!
  4. Verifies v4 Squad Mechanics (Jumpable Shockwave Ring + 3.0s Teammate Revive) & CUDA S=512 throughput.
  5. Runs end-to-end Squad-Grouped CTDE MAPPO + TarMAC + SIL + NGU/RND smoke test & Float16-b64 export!
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

from env_cuda_squad import VectorizedSquadZombiesEnv
from model import LazarusGRU, RunningObsNormalizer, load_trained_brains_ts
from model_v4 import (
    NN_V4_GRU_HIDDEN_SIZE,
    NN_V4_INPUT_SIZE,
    NN_V4_OUTPUT_SIZE,
    NN_V4_TARMAC_DIM,
    NN_V4_TARMAC_HEADS,
    SQUAD_SIZE,
    V4_TOTAL_TRAINABLE_PARAMS,
    LazarusSquadGRU,
    LazarusSquadMAPPO,
)
from train_squad_gpu import warmstart_v4_from_v3

ROOT = Path(__file__).resolve().parent.parent
BRAINS_TS = ROOT / "src" / "ai" / "trainedBrains.ts"
BANKED_V3 = Path(__file__).resolve().parent / "checkpoints" / "lazarus_v3_solo_banked.pt"
TMP_DIR = Path(tempfile.gettempdir())


def _to_posix(p: Path) -> str:
    return str(p).replace("\\", "/")


def test_168_sensor_parity() -> None:
    """Verifies exact 168-dim Shared Squad Tactical Sensor parity between env_cuda_squad.py and Sensors.ts."""
    env = VectorizedSquadZombiesEnv(num_squads=1, device="cpu", stage=0)
    env.reset(seed=7, stage=0)

    env.doors_open[0, 0] = True
    env.doors_open[0, 2] = True
    env.zones_unlocked = env._compute_unlocked_zones(env.doors_open)
    env.power_on[0] = True
    env.mission_stage[0] = 1
    env.relay_state[0, 0] = 3  # done
    env.relay_prog[0, 0] = 1.0
    env.relay_state[0, 1] = 2  # charging
    env.relay_prog[0, 1] = 0.64
    env.relay_state[0, 2] = 1  # ready
    env.relay_prog[0, 2] = 0.0
    env.round_num[0] = 9

    # Alpha (idx 0)
    env.px[0, 0], env.py[0, 0], env.pz[0, 0] = -3.0, 0.25, 11.0
    env.vx[0, 0], env.vz[0, 0] = 1.5, -2.0
    env.yaw[0, 0], env.pitch[0, 0] = 0.45, -0.12
    env.stuck_level[0, 0] = 0.20
    env.armor[0, 0] = 90.0
    env.hit_grace_t[0, 0] = 0.18
    env.monkey_bombs[0, 0] = 1.0
    env.is_crouching[0, 0] = True
    env.perks_mask[0, 0] = (1 << 1) | (1 << 5)
    env.max_hp[0, 0], env.hp[0, 0] = 250.0, 200.0
    env.points[0, 0] = 5400.0
    env.field_charge[0, 0] = 0.72
    env.field_active_t[0, 0] = 2.0
    env.w_idx[0, 0] = env.weapon_id_to_idx["raygun"]
    env.w_pap_tier[0, 0] = 1
    env.w2_idx[0, 0] = env.weapon_id_to_idx["m1911"]
    env.w2_mag[0, 0], env.w2_res[0, 0] = 8.0, 40.0
    env.mag[0, 0] = env._w_mag_max(env.w_idx, env.w_pap_tier)[0, 0] * 0.5
    env.reserve[0, 0] = env._w_res_max(env.w_idx, env.w_pap_tier)[0, 0] * 0.6

    # Bravo (idx 1): reloading, 3200 pts, Field Upgrade ready (1.0), 1 zombie within 5m!
    env.px[0, 1], env.pz[0, 1], env.hp[0, 1], env.max_hp[0, 1] = 2.0, 9.0, 60.0, 100.0
    env.points[0, 1] = 3200.0
    env.field_charge[0, 1] = 1.0
    env.field_active_t[0, 1] = 0.0
    env.reload_t[0, 1] = 1.2

    # Charlie (idx 2): DOWNED with 13.5s bleedout left, 8900 pts, 2 zombies within 5m!
    env.px[0, 2], env.pz[0, 2], env.hp[0, 2], env.is_downed[0, 2] = -7.0, 13.5, 0.0, True
    env.bleedout_t[0, 2] = 13.5
    env.points[0, 2] = 8900.0
    env.field_charge[0, 2] = 0.45

    # Delta (idx 3): Field Upgrade ACTIVE, 1100 pts, full HP
    env.px[0, 3], env.pz[0, 3], env.hp[0, 3], env.max_hp[0, 3] = 4.5, 16.0, 100.0, 100.0
    env.points[0, 3] = 1100.0
    env.field_charge[0, 3] = 0.0
    env.field_active_t[0, 3] = 1.9

    # Zombies + Lazarus Warden (Phase 2, 55% HP)
    env.z_alive[0, 0] = True
    env.z_x[0, 0], env.z_z[0, 0] = -5.5, 11.5  # within 5m of Charlie (-7, 13.5) & Alpha!
    env.z_vx[0, 0], env.z_vz[0, 0], env.z_speed[0, 0] = 1.0, 1.8, 2.1
    env.z_head_y[0, 0], env.z_radius[0, 0] = 1.64, 0.36

    env.z_alive[0, 1] = True
    env.z_x[0, 1], env.z_z[0, 1] = 3.0, 8.0  # within 5m of Bravo (2, 9)!
    env.z_vx[0, 1], env.z_vz[0, 1], env.z_speed[0, 1] = 0.0, 0.0, 3.2
    env.z_head_y[0, 1], env.z_radius[0, 1] = 1.64, 0.36

    env.z_alive[0, 2] = True
    env.z_x[0, 2], env.z_z[0, 2] = -8.0, 14.0  # within 5m of Charlie (-7, 13.5)!
    env.z_vx[0, 2], env.z_vz[0, 2], env.z_speed[0, 2] = 0.2, -0.3, 2.5
    env.z_head_y[0, 2], env.z_radius[0, 2] = 1.64, 0.36

    env.z_alive[0, 3] = True
    env.z_x[0, 3], env.z_z[0, 3] = 0.0, -35.0
    env.z_vx[0, 3], env.z_vz[0, 3], env.z_speed[0, 3] = 0.0, 2.8, 2.85
    env.z_head_y[0, 3], env.z_radius[0, 3] = 2.75, 0.88
    env.z_hp[0, 3], env.z_max_hp[0, 3] = 11000.0, 20000.0
    env.z_is_boss[0, 3] = 3
    env.z_boss_phase[0, 3] = 2

    # Active Plasma Pillar + Shockwave Ring
    env.pillar_t[0] = 0.575
    env.pillar_x[0], env.pillar_z[0] = -2.0, 11.5
    env.shock_t[0] = 0.45
    env.shock_x[0], env.shock_z[0] = -3.0, 1.5

    py_obs = env.get_sensors()[0].tolist()

    probe_ts = TMP_DIR / "lazarus_v4_tarmac_sensor_probe.ts"
    probe_mjs = TMP_DIR / "lazarus_v4_tarmac_sensor_probe.mjs"
    map_json_posix = _to_posix(Path(__file__).parent / "map_export.json")
    ts_code = f"""
import fs from 'node:fs';
import {{ extractSensors }} from '{_to_posix(ROOT / "src/ai/Sensors.ts")}';
import type {{ AABB }} from '{_to_posix(ROOT / "src/types.ts")}';
import type {{ SensorWorldSnapshot }} from '{_to_posix(ROOT / "src/ai/types.ts")}';

const md = JSON.parse(fs.readFileSync('{map_json_posix}', 'utf8'));
const colliders: AABB[] = [];
for (const w of md.walls) {{
  colliders.push({{ minX: w.minX, maxX: w.maxX, minY: w.minY, maxY: w.maxY, minZ: w.minZ, maxZ: w.maxZ, blocksBullets: w.blocksBullets }});
}}
for (let i = 0; i < md.doors.length; i++) {{
  if (i === 0 || i === 2) continue;
  const d = md.doors[i];
  colliders.push({{ minX: d.minX, maxX: d.maxX, minY: d.minY, maxY: d.maxY, minZ: d.minZ, maxZ: d.maxZ, blocksBullets: true }});
}}
for (const v of md.ventGrates ?? []) {{
  if (v.linkedDoorIdx === 0 || v.linkedDoorIdx === 2) continue;
  colliders.push({{ minX: v.minX, maxX: v.maxX, minY: v.minY, maxY: v.maxY, minZ: v.minZ, maxZ: v.maxZ, blocksBullets: true }});
}}

const unlocked = new Set(['courtyard', 'armory', 'generator']);
const borderDoors = md.doors
  .map((d: any, i: number) => ({{ d, i }}))
  .filter(({{ d, i }}: any) => i !== 0 && i !== 2 && (unlocked.has(d.connects[0]) || unlocked.has(d.connects[1])))
  .map(({{ d, i }}: any) => ({{ x: d.x, z: d.z, cost: d.cost, doorIndex: i }}));

const availableStations: any[] = [];
for (const pm of md.perkMachines) {{
  if (pm.id === 'juggernog' || pm.id === 'phd_slider' || !unlocked.has(pm.zone)) continue;
  availableStations.push({{ x: pm.x, z: pm.z, cost: md.perks[pm.id].cost, kind: 'perk' }});
}}
for (const ab of md.armorBenches) {{
  if (unlocked.has(ab.zone)) availableStations.push({{ x: ab.x, z: ab.z, cost: 1000, kind: 'armor_bench' }});
}}
for (const ac of md.ammoCaches) {{
  if (unlocked.has(ac.zone)) availableStations.push({{ x: ac.x, z: ac.z, cost: 500, kind: 'ammo_refill' }});
}}

const relays = [
  {{ state: 3, progress: 1.0, x: md.overrideRelays[0].x, z: md.overrideRelays[0].z }},
  {{ state: 2, progress: 0.64, x: md.overrideRelays[1].x, z: md.overrideRelays[1].z }},
  {{ state: 1, progress: 0.0, x: md.overrideRelays[2].x, z: md.overrideRelays[2].z }},
];

const zombies = [
  {{ x: -5.5, y: 0, z: 11.5, vx: 1.0, vz: 1.8, speed: 2.1, headY: 1.64, bodyRadius: 0.36, alive: true, isCrawler: false, isHellhound: false }},
  {{ x: 3.0, y: 0, z: 8.0, vx: 0.0, vz: 0.0, speed: 3.2, headY: 1.64, bodyRadius: 0.36, alive: true, isCrawler: false, isHellhound: false }},
  {{ x: -8.0, y: 0, z: 14.0, vx: 0.2, vz: -0.3, speed: 2.5, headY: 1.64, bodyRadius: 0.36, alive: true, isCrawler: false, isHellhound: false }},
  {{ x: 0.0, y: 0, z: -35.0, vx: 0.0, vz: 2.8, speed: 2.85, headY: 2.75, bodyRadius: 0.88, alive: true, isCrawler: false, isHellhound: false, isBoss: true }},
];
const threatAt = (ox: number, oz: number) => Math.min(1, zombies.filter(z => (z.x - ox) ** 2 + (z.z - oz) ** 2 <= 25).length / 6);

const snap: SensorWorldSnapshot = {{
  playerX: -3.0, playerY: 0.25, playerZ: 11.0,
  playerVx: 1.5, playerVz: -2.0, playerYaw: 0.45, playerPitch: -0.12,
  stuckLevel: 0.20, doorMask: (1 << 0) | (1 << 2),
  hp: 200, maxHp: 250, armor: 90, maxArmor: 150, hitGraceActive: true,
  stamina: 100, maxStamina: 100, points: 5400,
  magAmmo: 20, magSize: 40, reserveAmmo: 120, maxReserve: 200, isReloading: false,
  grenades: 2, maxGrenades: 4, monkeyBombs: 1, maxMonkeyBombs: 2,
  isSliding: false, isCrouching: true, isGrounded: true, slideReady: true,
  hasJuggernog: true, hasPhdSlider: true, powerOn: true, round: 9,
  bossActive: true, monkeyActive: false, claimReady: false,
  activeWeaponId: 'raygun', activeWeaponUpgraded: true, activeWeaponPapTier: 1,
  altWeaponHasAmmo: true, altWeaponId: 'm1911', altWeaponPapTier: 0,
  unlockedZones: unlocked as any,
  ownedPerks: new Set(['juggernog', 'phd_slider']) as any,
  weapons: [{{ id: 'raygun', upgraded: true, papTier: 1 }}, {{ id: 'm1911', upgraded: false, papTier: 0 }}],
  zombies,
  borderDoors,
  availableStations,
  activePrompt: {{ kind: 'none', canAfford: false, cost: 0, weaponDelta: 0 }},
  powerUps: [],
  squadRole: 'alpha',
  fieldUpgradeCharge: 0.72,
  fieldUpgradeActive: true,
  isDowned: false,
  ownZoneIndex: 0,
  teammates: [
    {{ x: 2.0, z: 9.0, hpRatio: 0.6, isDowned: false, points: 3200, fieldCharge: 1.0, fieldActive: false, isReloading: true, threatPressure: threatAt(2.0, 9.0), bleedoutRatio: 0 }},
    {{ x: -7.0, z: 13.5, hpRatio: 0.0, isDowned: true, points: 8900, fieldCharge: 0.45, fieldActive: false, isReloading: false, threatPressure: threatAt(-7.0, 13.5), bleedoutRatio: 13.5 / 30 }},
    {{ x: 4.5, z: 16.0, hpRatio: 1.0, isDowned: false, points: 1100, fieldCharge: 0.0, fieldActive: true, isReloading: false, threatPressure: threatAt(4.5, 16.0), bleedoutRatio: 0 }},
  ],
  missionStage: 1 / 3,
  missionTarget: {{ x: md.overrideRelays[1].x, z: md.overrideRelays[1].z }},
  relays,
  bossPhaseNorm: 2 / 3,
  bossHpRatio: 11000 / 20000,
  inHazardZone: 0.70,
  shockwaveIncoming: 1.0 - 2.0 / 4.5,
  corridorTrapReady: md.corridorTraps.some((tr: any) => Math.hypot(-3.0 - tr.switchX, 11.0 - tr.switchZ) < 8.0 && 5400 >= tr.cost) ? 1.0 : 0.0,
}};
console.log(JSON.stringify(Array.from(extractSensors(snap, colliders))));
"""
    probe_ts.write_text(ts_code, encoding="utf-8")
    subprocess.run(
        ["npx", "esbuild", str(probe_ts), "--bundle", "--platform=node", "--format=esm", f"--outfile={probe_mjs}"],
        cwd=ROOT,
        shell=(sys.platform == "win32"),
        check=True,
        stdout=subprocess.DEVNULL,
    )
    res = subprocess.run(["node", str(probe_mjs)], cwd=ROOT, check=True, capture_output=True, text=True)
    ts_obs = json.loads(res.stdout.strip())
    assert len(ts_obs) == NN_V4_INPUT_SIZE

    diffs = [abs(py_obs[i] - ts_obs[i]) for i in range(NN_V4_INPUT_SIZE)]
    max_diff = max(diffs)
    worst_i = diffs.index(max_diff)
    print(f"[PASS] 168-dim Shared Squad Sensor parity (env_cuda_squad.py vs Sensors.ts): max_err = {max_diff:.2e} (idx {worst_i})")
    assert max_diff < 1e-4, f"Sensor mismatch at idx {worst_i}: py={py_obs[worst_i]} vs ts={ts_obs[worst_i]}"
    assert abs(py_obs[133] - (-1.0)) < 1e-6  # Charlie downed
    assert abs(py_obs[138] - (2.0 / 6.0)) < 1e-5  # Charlie threat pressure (2 zombies within 5m)
    assert abs(py_obs[139] - (13.5 / 30.0)) < 1e-5  # Charlie bleedout ratio
    assert abs(py_obs[158] - 0.64) < 1e-5  # Relay #2 charge progress
    assert abs(py_obs[164] - 0.55) < 1e-5  # Warden HP ratio 55%


def test_pytorch_vs_typescript_tarmac_4x4_parity(b64_weights: str | None = None) -> None:
    """
    Asserts < 1e-4 max error across 30 recurrent steps of FULL 4-AGENT 4x4 MULTI-HEAD TARMAC ATTENTION
    between PyTorch `LazarusSquadGRU.forward_squad` and TypeScript `NeuralNet.forwardSquad`!
    """
    net = LazarusSquadGRU()
    if b64_weights is not None:
        net.load_f16_b64(b64_weights)
    else:
        torch.manual_seed(2028)
        with torch.no_grad():
            net.obs_mean.uniform_(-0.2, 0.2)
            net.obs_inv_std.uniform_(0.8, 1.5)
            # Explicitly set NON-ZERO comm_out so 4x4 TarMAC attention actively mixes all 4 bots!
            torch.nn.init.orthogonal_(net.comm_out.weight, gain=0.45)
            net.comm_out.bias.uniform_(-0.1, 0.1)
        b64_weights = net.export_f16_b64()
        net.load_f16_b64(b64_weights)
    net.eval()

    steps = 30
    gen = torch.Generator().manual_seed(99)
    # Distinct 168-dim trajectories for ALL 4 squad operators: [steps, 4, 168]
    seq = torch.rand((steps, SQUAD_SIZE, NN_V4_INPUT_SIZE), generator=gen) * 2.0 - 1.0

    h = torch.zeros((SQUAD_SIZE, NN_V4_GRU_HIDDEN_SIZE), dtype=torch.float32)
    pt_outs = []
    with torch.no_grad():
        for t in range(steps):
            o, h = net.forward_squad(seq[t], h, squad_size=SQUAD_SIZE)
            pt_outs.append(o.tolist())

    # Also check solo 1-agent path
    h_solo = torch.zeros((1, NN_V4_GRU_HIDDEN_SIZE), dtype=torch.float32)
    pt_solo = []
    with torch.no_grad():
        for t in range(10):
            o, h_solo = net.forward_solo(seq[t, 0:1], h_solo)
            pt_solo.append(o[0].tolist())

    probe_ts = TMP_DIR / "lazarus_v4_tarmac_gru_probe.ts"
    probe_mjs = TMP_DIR / "lazarus_v4_tarmac_gru_probe.mjs"
    brain_json = {
        "id": "parity_v4_tarmac",
        "name": "Parity v4 TarMAC",
        "generation": 1,
        "architecture": "gru_v4",
        "inputSize": NN_V4_INPUT_SIZE,
        "encoderSize": 256,
        "gruHiddenSize": NN_V4_GRU_HIDDEN_SIZE,
        "tarmacHeads": NN_V4_TARMAC_HEADS,
        "tarmacDim": NN_V4_TARMAC_DIM,
        "headHiddenSize": 128,
        "outputSize": NN_V4_OUTPUT_SIZE,
        "weightsF16B64": b64_weights,
        "fitness": 0,
        "summary": "parity",
        "metrics": {},
    }
    ts_code = f"""
import {{ NeuralNet }} from '{_to_posix(ROOT / "src/ai/NeuralNet.ts")}';
const brainJson: any = {json.dumps(brain_json)};
const nets = [0, 1, 2, 3].map(() => NeuralNet.fromJSON(brainJson));
const seq: number[][][] = {json.dumps(seq.tolist())};
const outs = seq.map(stepRows => {{
  const inps = stepRows.map(r => new Float32Array(r));
  return NeuralNet.forwardSquad(nets, inps).map(o => Array.from(o));
}});
const soloNet = NeuralNet.fromJSON(brainJson);
const soloOuts = seq.slice(0, 10).map(stepRows => Array.from(soloNet.forward(new Float32Array(stepRows[0]))));

const benchInps = seq[0].map(r => new Float32Array(r));
for (let i = 0; i < 30; i++) NeuralNet.forwardSquad(nets, benchInps);
const t0 = performance.now();
for (let i = 0; i < 200; i++) NeuralNet.forwardSquad(nets, benchInps);
const msPerSquadTick = (performance.now() - t0) / 200;
const attnSample = Array.from(nets[0].lastActivations.squadAttn);
console.log(JSON.stringify({{ outs, soloOuts, msPerSquadTick, attnSample }}));
"""
    probe_ts.write_text(ts_code, encoding="utf-8")
    subprocess.run(
        ["npx", "esbuild", str(probe_ts), "--bundle", "--platform=node", "--format=esm", f"--outfile={probe_mjs}"],
        cwd=ROOT,
        shell=(sys.platform == "win32"),
        check=True,
        stdout=subprocess.DEVNULL,
    )
    res = subprocess.run(["node", str(probe_mjs)], cwd=ROOT, check=True, capture_output=True, text=True)
    parsed = json.loads(res.stdout.strip())
    ts_outs = parsed["outs"]
    ts_solo = parsed["soloOuts"]
    ms_squad = parsed["msPerSquadTick"]
    attn_sum = sum(parsed["attnSample"])

    max_err_sq = max(
        abs(pt_outs[t][a][i] - ts_outs[t][a][i])
        for t in range(steps)
        for a in range(SQUAD_SIZE)
        for i in range(NN_V4_OUTPUT_SIZE)
    )
    max_err_solo = max(
        abs(pt_solo[t][i] - ts_solo[t][i])
        for t in range(10)
        for i in range(NN_V4_OUTPUT_SIZE)
    )
    print(
        f"[PASS] PyTorch vs TS 4x4 TarMAC Squad 30-step parity: squad max_err = {max_err_sq:.2e}, "
        f"solo max_err = {max_err_solo:.2e} (< 1e-4) | 4-bot latency = {ms_squad:.3f} ms/tick | attn_sum = {attn_sum:.4f}"
    )
    assert max_err_sq < 1e-4, f"TarMAC 4x4 30-step parity mismatch: {max_err_sq}"
    assert max_err_solo < 1e-4, f"Solo parity mismatch: {max_err_solo}"
    assert abs(attn_sum - 1.0) < 1e-4


def test_warmstart_v3_zero_drift() -> None:
    """Verifies lifting banked v3 solo actor -> v4 TarMAC actor causes ZERO drift on outputs [0..14]."""
    if not BANKED_V3.exists():
        print(f"[SKIP] {BANKED_V3} not present")
        return
    ckpt = torch.load(BANKED_V3, map_location="cpu", weights_only=False)
    v3_net = LazarusGRU()
    v3_sd = {k.replace("actor.", "", 1): v for k, v in ckpt["model"].items() if k.startswith("actor.")}
    v3_net.load_state_dict(v3_sd)
    v3_net.eval()

    ac_v4 = LazarusSquadMAPPO()
    obs_norm = RunningObsNormalizer(NN_V4_INPUT_SIZE, device=torch.device("cpu"))
    warmstart_v4_from_v3(ac_v4, obs_norm, BANKED_V3, torch.device("cpu"))
    ac_v4.actor.eval()

    gen = torch.Generator().manual_seed(2028)
    obs112 = torch.rand((12, SQUAD_SIZE, 112), generator=gen) * 2.0 - 1.0
    obs168 = torch.cat([obs112, torch.rand((12, SQUAD_SIZE, NN_V4_INPUT_SIZE - 112), generator=gen) * 2.0 - 1.0], dim=-1)
    h3 = torch.zeros((SQUAD_SIZE, 256))
    h4 = torch.zeros((SQUAD_SIZE, 256))
    max_drift = 0.0
    with torch.no_grad():
        for t in range(12):
            o3, h3 = v3_net(obs112[t], h3)
            o4, h4 = ac_v4.actor.forward_squad(obs168[t], h4, squad_size=SQUAD_SIZE)
            drift = (o3 - o4[:, :15]).abs().max().item()
            max_drift = max(max_drift, drift)
    print(f"[PASS] Zero-drift v3->v4 TarMAC warm-start parity (12 steps x 4 bots, random Bank 7-8): max_drift = {max_drift:.2e}")
    assert max_drift < 1e-5, f"Warm-start drift too high: {max_drift}"


def test_squad_mechanics_and_cuda_benchmark() -> None:
    """Verifies Jumpable Shockwave, 3.0s Teammate Revive & CUDA S=512 (2,048 agents) stress speed!"""
    env = VectorizedSquadZombiesEnv(num_squads=1, device="cpu", stage=0)
    env.reset(seed=5, stage=0)
    env.px[0, 0], env.pz[0, 0], env.py[0, 0] = 0.0, 5.0, 0.0
    env.px[0, 1], env.pz[0, 1], env.py[0, 1] = 0.0, 5.0, 0.70
    env.is_grounded[0, 1] = False
    env.shock_t[0] = 0.62
    env.shock_x[0], env.shock_z[0] = 0.0, 0.0
    env.step(torch.zeros((4, NN_V4_OUTPUT_SIZE)), auto_reset=False)
    assert env.hp[0, 0].item() < 100.0
    assert env.hp[0, 1].item() == 100.0

    env.reset(seed=6, stage=0)
    env.is_downed[0, 0] = True
    env.hp[0, 0] = 0.0
    env.px[0, 1], env.pz[0, 1] = env.px[0, 0].item() + 1.0, env.pz[0, 0].item()
    act = torch.zeros((4, NN_V4_OUTPUT_SIZE))
    act[1, 9] = 0.99
    for _ in range(62):
        env.step(act, auto_reset=False)
    assert not env.is_downed[0, 0].item() and env.sq_revives[0].item() >= 1.0
    print("[PASS] v4 Squad mechanics verified (Jumpable Shockwave Ring + 3.0s Teammate Revive)")

    if torch.cuda.is_available():
        cuda_env = VectorizedSquadZombiesEnv(num_squads=512, device="cuda", stage=1)
        obs = cuda_env.reset(seed=42, stage=1)
        assert obs.shape == (2048, NN_V4_INPUT_SIZE) and torch.isfinite(obs).all()
        rand_act = torch.zeros((2048, NN_V4_OUTPUT_SIZE), device="cuda")
        rand_act[:, 0] = 0.7
        rand_act[:, 5] = 0.9
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(40):
            o, r, ngu, d, ev = cuda_env.step(rand_act, auto_reset=True)
            assert torch.isfinite(o).all() and torch.isfinite(r).all() and torch.isfinite(ngu).all()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        sps = (40 * 2048) / max(1e-6, dt)
        print(f"[PASS] CUDA S=512 squads (2,048 agents, 168 sensors) 40-step stress test: zero NaNs | {sps:,.0f} agent-steps/sec")


def test_smoke_tarmac_mappo() -> Path:
    """Runs 3-update Squad-Grouped CTDE MAPPO + TarMAC + SIL + NGU/RND smoke test & Float16-b64 export."""
    py = sys.executable
    trainer = Path(__file__).parent / "train_squad_gpu.py"
    smoke_out = TMP_DIR / "lazarus_v4_tarmac_smoke.ts"
    smoke_ckpt = TMP_DIR / "lazarus_v4_tarmac_smoke.pt"
    dev_flag = "cuda" if torch.cuda.is_available() else "cpu"
    cmd = [
        py, str(trainer),
        "--device", dev_flag,
        "--squads", "16",
        "--rollout-steps", "32",
        "--chunk-len", "16",
        "--mb-squads", "8",
        "--ppo-epochs", "2",
        "--sil-cap", "32",
        "--sil-steps", "1",
        "--critic-warmup", "1",
        "--stage1-updates", "2",
        "--stage2-updates", "1",
        "--stage3-updates", "1",
        "--eval-squads", "2",
        "--eval-steps", "60",
        "--eval-every", "2",
        "--save-every", "0",
        "--ckpt", str(smoke_ckpt),
        "--out", str(smoke_out),
    ]
    if BANKED_V3.exists():
        cmd.extend(["--warmstart-v3", str(BANKED_V3)])
    subprocess.run(cmd, check=True)
    b = load_trained_brains_ts(smoke_out)
    assert b["paramCount"] == V4_TOTAL_TRAINABLE_PARAMS
    assert len(b["milestones"]) >= 4
    assert b["milestones"][-1]["architecture"] == "gru_v4"
    # Verify TarMAC residual projection actually received gradients & became non-zero after warmup!
    ck = torch.load(smoke_ckpt, map_location="cpu", weights_only=False)
    tm_norm = float(ck["model"]["actor.comm_out.weight"].norm().item())
    assert tm_norm > 1e-6, f"TarMAC comm_out weight did not train! norm={tm_norm}"
    print(f"[PASS] Squad-Grouped CTDE MAPPO + TarMAC + SIL + NGU smoke test passed ({dev_flag}) | TarMAC comm_out norm = {tm_norm:.4f}")
    return smoke_out


if __name__ == "__main__":
    test_168_sensor_parity()
    test_warmstart_v3_zero_drift()
    test_pytorch_vs_typescript_tarmac_4x4_parity(None)  # Always test active non-zero TarMAC weights first!
    test_squad_mechanics_and_cuda_benchmark()
    if len(sys.argv) > 1:
        b = load_trained_brains_ts(Path(sys.argv[1]))
        champ = next(m for m in b["milestones"] if m["id"] == "champion")
        test_pytorch_vs_typescript_tarmac_4x4_parity(champ["weightsF16B64"])
    elif BRAINS_TS.exists() and '"tarmacHeads"' in BRAINS_TS.read_text(encoding="utf-8"):
        b = load_trained_brains_ts(BRAINS_TS)
        champ = next(m for m in b["milestones"] if m["id"] == "champion")
        test_pytorch_vs_typescript_tarmac_4x4_parity(champ["weightsF16B64"])
    else:
        smoke = test_smoke_tarmac_mappo()
        b = load_trained_brains_ts(smoke)
        champ = next(m for m in b["milestones"] if m["id"] == "champion")
        test_pytorch_vs_typescript_tarmac_4x4_parity(champ["weightsF16B64"])
    print("\nALL PROJECT LAZARUS v4 TARMAC 4x4 PARITY, 168-SENSOR & CTDE MAPPO TESTS PASSED!")
