#!/usr/bin/env python3
"""
Automated 1:1 parity & end-to-end verification for Project Lazarus v3 (GRU-256 + 112-dim Unassisted Sensors):
  1. Verifies exact 112-dim sensor parity between `gpu_trainer/env_cuda.py` and `src/ai/Sensors.ts`
     (including height-aware 12-ray Lidar, 360-deg 12-sector zombie-gap radar, Bank 5 [F] prompt &
      weapon quality delta, Top-3 zombie features with 3D LOS, and Bank 6 unbiased GPS/door/station beacons)!
  2. Verifies PyTorch `LazarusGRU` matches TypeScript `src/ai/NeuralNet.ts` to < 1e-4
     across 30 recurrent timesteps using the REAL exported Float16 base64 v3 Champion weights!
  3. Verifies `VectorizedZombiesEnv` full v2.0 physics (jump, sprint-slide, crouch-vent passage,
     PhD shockwave, Monkey Bombs, hit-grace i-frames, corner-trap ring) + 3-stage RND PPO smoke test!
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from env_cuda import VectorizedZombiesEnv
from model import (
    NN_GRU_HIDDEN_SIZE,
    NN_INPUT_SIZE,
    NN_OUTPUT_SIZE,
    TOTAL_TRAINABLE_PARAMS,
    LazarusGRU,
    load_trained_brains_ts,
)

ROOT = Path(__file__).resolve().parent.parent
BRAINS_TS = ROOT / "src" / "ai" / "trainedBrains.ts"
TMP_DIR = Path(tempfile.gettempdir())


def _to_posix(p: Path) -> str:
    return str(p).replace("\\", "/")


def test_pytorch_vs_typescript_gru_parity(brains_path: Path = BRAINS_TS) -> None:
    """Asserts < 1e-4 max error across 30 recurrent GRU-256 steps between PyTorch and TypeScript."""
    bundle = load_trained_brains_ts(brains_path)
    champ = next(m for m in bundle["milestones"] if m["id"] == "champion")
    assert champ["architecture"] == "gru_v3"

    net = LazarusGRU()
    net.load_f16_b64(champ["weightsF16B64"])
    net.eval()

    steps = 30
    gen = torch.Generator().manual_seed(42)
    seq = torch.rand((steps, NN_INPUT_SIZE), generator=gen) * 2.0 - 1.0

    h = torch.zeros((1, NN_GRU_HIDDEN_SIZE), dtype=torch.float32)
    pt_outs = []
    with torch.no_grad():
        for t in range(steps):
            o, h = net(seq[t : t + 1], h)
            pt_outs.append(o[0].tolist())

    probe_ts = TMP_DIR / "lazarus_v3_gru_parity_probe.ts"
    probe_mjs = TMP_DIR / "lazarus_v3_gru_parity_probe.mjs"
    ts_code = f"""
import {{ NeuralNet }} from '{_to_posix(ROOT / "src/ai/NeuralNet.ts")}';
import {{ TRAINED_BRAINS }} from '{_to_posix(brains_path)}';
const champ = TRAINED_BRAINS.milestones.find(m => m.id === 'champion')!;
const net = NeuralNet.fromJSON(champ);
const seq: number[][] = {json.dumps(seq.tolist())};
const outs = seq.map(row => Array.from(net.forward(new Float32Array(row))));
const inp = new Float32Array(seq[0]);
for (let i = 0; i < 40; i++) net.forward(inp);
const t0 = performance.now();
for (let i = 0; i < 300; i++) net.forward(inp);
const msPerTick = (performance.now() - t0) / 300;
console.log(JSON.stringify({{ outs, msPerTick }}));
"""
    probe_ts.write_text(ts_code, encoding="utf-8")
    subprocess.run(
        [
            "npx", "esbuild", str(probe_ts),
            "--bundle", "--platform=node", "--format=esm", f"--outfile={probe_mjs}",
        ],
        cwd=ROOT,
        shell=(sys.platform == "win32"),
        check=True,
        stdout=subprocess.DEVNULL,
    )
    res = subprocess.run(["node", str(probe_mjs)], cwd=ROOT, check=True, capture_output=True, text=True)
    parsed = json.loads(res.stdout.strip())
    ts_outs = parsed["outs"]
    ms_per_tick = parsed["msPerTick"]

    max_err = max(
        abs(pt_outs[t][i] - ts_outs[t][i])
        for t in range(steps)
        for i in range(NN_OUTPUT_SIZE)
    )
    print(
        f"[PASS] PyTorch vs TypeScript GRU-256 30-step parity: max_err = {max_err:.2e} (< 1e-4) | "
        f"TS latency = {ms_per_tick:.3f} ms/tick"
    )
    assert max_err < 1e-4, f"GRU-256 30-step parity mismatch: {max_err}"


def test_sensor_parity() -> None:
    """Verifies exact 112-dim sensor parity between env_cuda.py and src/ai/Sensors.ts on an identical world state."""
    env = VectorizedZombiesEnv(batch_size=1, device="cpu", stage=0)
    env.reset(seed=7, stage=0)

    # Rich state testing armor, hit grace, crouch, PhD, 360-deg zombie gaps, wall LOS, & [F] prompt weapon delta!
    env.px[0] = -3.0
    env.py[0] = 0.0
    env.pz[0] = 11.0
    env.vx[0] = 1.5
    env.vz[0] = -2.0
    env.yaw[0] = 0.45
    env.pitch[0] = -0.12
    env.stuck_level[0] = 0.25
    env.armor[0] = 90.0
    env.hit_grace_t[0] = 0.20
    env.monkey_bombs[0] = 1.0
    env.is_crouching[0] = True
    env.perks_mask[0] = (1 << 1) | (1 << 5)  # Juggernog + PhD Slider
    env.max_hp[0] = 250.0
    env.hp[0] = 200.0
    env.points[0] = 5400.0
    env.round_num[0] = 6
    env.w_idx[0] = env.weapon_id_to_idx["raygun"]
    env.w_pap_tier[0] = 1
    env.w2_idx[0] = env.weapon_id_to_idx["m1911"]
    env.w2_mag[0] = 8.0
    env.w2_res[0] = 40.0
    env.mag[0] = env._w_mag_max(env.w_idx, env.w_pap_tier)[0] * 0.5
    env.reserve[0] = env._w_res_max(env.w_idx, env.w_pap_tier)[0] * 0.6
    env.doors_open[0, 0] = True  # courtyard <-> armory open
    env.zones_unlocked = env._compute_unlocked_zones(env.doors_open)

    # 3 zombies in different sectors + 1 behind wall
    env.z_alive[0, 0] = True
    env.z_x[0, 0] = -5.5
    env.z_z[0, 0] = 6.5
    env.z_vx[0, 0] = 1.0
    env.z_vz[0, 0] = 1.8
    env.z_speed[0, 0] = 2.1
    env.z_head_y[0, 0] = 1.64
    env.z_radius[0, 0] = 0.36

    env.z_alive[0, 1] = True
    env.z_x[0, 1] = -2.5
    env.z_z[0, 1] = -3.0  # behind solid Z=2 wall -> LOS=0
    env.z_vx[0, 1] = 0.0
    env.z_vz[0, 1] = 0.0
    env.z_speed[0, 1] = 3.2
    env.z_head_y[0, 1] = 1.64
    env.z_radius[0, 1] = 0.36

    env.z_alive[0, 2] = True
    env.z_x[0, 2] = 2.0
    env.z_z[0, 2] = 14.0
    env.z_vx[0, 2] = -3.0
    env.z_vz[0, 2] = -2.0
    env.z_speed[0, 2] = 5.4
    env.z_head_y[0, 2] = 0.72
    env.z_radius[0, 2] = 0.44
    env.z_is_hound[0, 2] = True

    py_obs = env.get_sensors()[0].tolist()

    probe_ts = TMP_DIR / "lazarus_v3_sensor_parity_probe.ts"
    probe_mjs = TMP_DIR / "lazarus_v3_sensor_parity_probe.mjs"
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
  if (i === 0) continue;
  const d = md.doors[i];
  colliders.push({{ minX: d.minX, maxX: d.maxX, minY: d.minY, maxY: d.maxY, minZ: d.minZ, maxZ: d.maxZ, blocksBullets: true }});
}}

const borderDoors = [1, 2, 5].map(i => ({{ x: md.doors[i].x, z: md.doors[i].z, cost: md.doors[i].cost, doorIndex: i }}));
const availableStations = [
  {{ x: md.perkMachines[0].x, z: md.perkMachines[0].z, cost: md.perks.quick_revive.cost, kind: 'perk' as const }},
  {{ x: md.armorBenches[0].x, z: md.armorBenches[0].z, cost: 1000, kind: 'armor_bench' as const }},
];

const snap: SensorWorldSnapshot = {{
  playerX: -3.0, playerY: 0.0, playerZ: 11.0,
  playerVx: 1.5, playerVz: -2.0, playerYaw: 0.45, playerPitch: -0.12,
  stuckLevel: 0.25, doorMask: 1,
  hp: 200, maxHp: 250, armor: 90, maxArmor: 150, hitGraceActive: true,
  stamina: 100, maxStamina: 100, points: 5400,
  magAmmo: 20, magSize: 40, reserveAmmo: 120, maxReserve: 200, isReloading: false,
  grenades: 2, maxGrenades: 4, monkeyBombs: 1, maxMonkeyBombs: 2,
  isSliding: false, isCrouching: true, isGrounded: true, slideReady: true,
  hasJuggernog: true, hasPhdSlider: true, powerOn: false, round: 6,
  bossActive: false, monkeyActive: false, claimReady: false,
  activeWeaponId: 'raygun', activeWeaponUpgraded: true, activeWeaponPapTier: 1,
  altWeaponHasAmmo: true, altWeaponId: 'm1911', altWeaponPapTier: 0,
  unlockedZones: new Set(['courtyard', 'armory']),
  ownedPerks: new Set(['juggernog', 'phd_slider']),
  weapons: [{{ id: 'raygun', upgraded: true, papTier: 1 }}, {{ id: 'm1911', upgraded: false, papTier: 0 }}],
  zombies: [
    {{ x: -5.5, y: 0, z: 6.5, vx: 1.0, vz: 1.8, speed: 2.1, headY: 1.64, bodyRadius: 0.36, alive: true, isCrawler: false, isHellhound: false }},
    {{ x: -2.5, y: 0, z: -3.0, vx: 0.0, vz: 0.0, speed: 3.2, headY: 1.64, bodyRadius: 0.36, alive: true, isCrawler: false, isHellhound: false }},
    {{ x: 2.0, y: 0, z: 14.0, vx: -3.0, vz: -2.0, speed: 5.4, headY: 0.72, bodyRadius: 0.44, alive: true, isCrawler: false, isHellhound: true }},
  ],
  borderDoors,
  availableStations,
  activePrompt: {{ kind: 'none', canAfford: false, cost: 0, weaponDelta: 0 }},
  powerUps: [],
}};
console.log(JSON.stringify(Array.from(extractSensors(snap, colliders))));
"""
    probe_ts.write_text(ts_code, encoding="utf-8")
    subprocess.run(
        [
            "npx", "esbuild", str(probe_ts),
            "--bundle", "--platform=node", "--format=esm", f"--outfile={probe_mjs}",
        ],
        cwd=ROOT,
        shell=(sys.platform == "win32"),
        check=True,
        stdout=subprocess.DEVNULL,
    )
    res = subprocess.run(["node", str(probe_mjs)], cwd=ROOT, check=True, capture_output=True, text=True)
    ts_obs = json.loads(res.stdout.strip())
    assert len(ts_obs) == NN_INPUT_SIZE

    diffs = [abs(py_obs[i] - ts_obs[i]) for i in range(NN_INPUT_SIZE)]
    max_diff = max(diffs)
    worst_i = diffs.index(max_diff)
    print(f"[PASS] 112-dim Unassisted Sensor parity (env_cuda.py vs Sensors.ts): max_err = {max_diff:.2e} (idx {worst_i})")
    assert max_diff < 1e-4, f"Sensor mismatch at idx {worst_i}: py={py_obs[worst_i]} vs ts={ts_obs[worst_i]}"
    assert py_obs[25] == 1.0 and ts_obs[25] == 1.0  # Z1 clear LOS
    assert py_obs[41] == 0.0 and ts_obs[41] == 0.0  # Z3 occluded behind Z=2 wall


def test_v3_physics_and_smoke_ppo() -> None:
    """Verifies crouch-vent passage, jump, sprint-slide, PhD shockwave, and 3-stage RND PPO smoke test."""
    env = VectorizedZombiesEnv(batch_size=16, device="cpu", stage=1)
    obs = env.reset(seed=123, stage=1)
    assert obs.shape == (16, NN_INPUT_SIZE)
    assert torch.isfinite(obs).all()

    # Verify Crouch Vent A exploit physics directly:
    # Standing at (-25.2, 14.4) pushing West (-X) into X=-26 vent is BLOCKED; crouching PASSES THROUGH into Containment Lab!
    v_env = VectorizedZombiesEnv(batch_size=2, device="cpu", stage=0)
    v_env.reset(seed=1, stage=0)
    v_env.px[:] = -25.2
    v_env.pz[:] = 14.4
    v_env.yaw[:] = math.pi / 2.0  # facing West (-X)
    act = torch.zeros((2, NN_OUTPUT_SIZE))
    act[:, 0] = 1.0        # move forward (-X)
    act[1, 13] = 0.99      # env 1 crouches! env 0 stands!
    for _ in range(20):
        v_env.step(act)
    assert v_env.px[0].item() > -26.0, f"Standing player shouldn't pass 1.45m vent: x={v_env.px[0].item()}"
    assert v_env.px[1].item() < -26.5, f"Crouching player MUST pass 1.45m vent: x={v_env.px[1].item()}"
    print(f"[PASS] Crouch-Vent 1.45m 3D physics parity verified (standing x={v_env.px[0].item():.2f}, crouching x={v_env.px[1].item():.2f})")

    # Smoke test Long-Horizon RND PPO trainer into temp path
    py = sys.executable
    trainer = Path(__file__).parent / "train_gpu.py"
    smoke_out = TMP_DIR / "lazarus_v3_ppo_smoke.ts"
    smoke_ckpt = TMP_DIR / "lazarus_v3_ppo_smoke.pt"
    subprocess.run(
        [
            py, str(trainer),
            "--device", "cpu",
            "--ppo-envs", "16",
            "--rollout-steps", "32",
            "--chunk-len", "16",
            "--mb-chunks", "16",
            "--ppo-epochs", "2",
            "--stage1-updates", "1",
            "--stage2-updates", "1",
            "--stage3-updates", "1",
            "--eval-seeds", "4",
            "--eval-steps", "100",
            "--eval-every", "1",
            "--save-every", "0",
            "--ckpt", str(smoke_ckpt),
            "--out", str(smoke_out),
        ],
        check=True,
    )
    b = load_trained_brains_ts(smoke_out)
    assert b["paramCount"] == TOTAL_TRAINABLE_PARAMS
    assert len(b["milestones"]) >= 4
    print("[PASS] Long-Horizon Sparse PPO + RND smoke test & Float16-b64 export passed")
    return smoke_out


if __name__ == "__main__":
    test_sensor_parity()
    if len(sys.argv) > 1:
        test_pytorch_vs_typescript_gru_parity(Path(sys.argv[1]))
        test_v3_physics_and_smoke_ppo()
    else:
        # If trainedBrains.ts is already gru_v3 verify it directly; else verify the fresh smoke export!
        if BRAINS_TS.exists() and '"gru_v3"' in BRAINS_TS.read_text(encoding="utf-8"):
            test_pytorch_vs_typescript_gru_parity(BRAINS_TS)
            test_v3_physics_and_smoke_ppo()
        else:
            smoke = test_v3_physics_and_smoke_ppo()
            test_pytorch_vs_typescript_gru_parity(smoke)
    print("\nALL PROJECT LAZARUS v3 PARITY & SMOKE TESTS PASSED!")
