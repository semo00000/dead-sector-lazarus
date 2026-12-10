# Project Lazarus v2 — PyTorch CUDA GPU Recurrent PPO Trainer (RTX 5060 Ti Ready)

Pure PyTorch GPU-vectorized Recurrent PPO + Truncated BPTT training suite for **DEAD SECTOR**'s 116,684-parameter GRU policy (`64 -> 128(LN+SiLU) -> GRU(128) -> 64(SiLU) -> 12`).

Runs **2,048–4,096 simultaneous Call of Duty Zombies matches directly on CUDA tensors** at locked **20 Hz (`dt = 0.05s`)** with exact 1:1 sensor, 3D wall-occluded LOS, and 38-node Bunker Nav Graph parity with the live 3D Three.js browser game.

## Quick Setup (Windows + NVIDIA RTX 5060 Ti / Blackwell `sm_120`)

**Option A — 1-Click Windows Script:**
Double-click `setup_windows_5060ti.bat`.

**Option B — Manual CLI (Windows / Linux):**
```bash
cd gpu_trainer
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux:   source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Training Commands

### 1. Full 3-Stage Curriculum Training (2,048 Parallel CUDA Envs, RTX 5060 Ti)
Trains Stage 1 (Marksmanship, Headshots, Zero Wall-Shooting) → Stage 2 (High-Density Orbital Horde Kiting) → Stage 3 (Full Bunker Macro-Progression: Doors → Power → Juggernog/Speed Cola/Double Tap → Pack-a-Punch → High Rounds):
```bash
.venv\Scripts\python.exe train_gpu.py --ppo-envs 2048 --rollout-steps 64 --chunk-len 32 --stage1-updates 80 --stage2-updates 120 --stage3-updates 220
```

### 2. Resume From Latest PyTorch Checkpoint
```bash
.venv\Scripts\python.exe train_gpu.py --resume --ppo-envs 2048 --stage3-updates 350
```

### 3. Verify 1:1 PyTorch ↔ TypeScript Parity (`< 1e-4` over 30 recurrent GRU steps)
```bash
.venv\Scripts\python.exe verify_parity.py
```

## Architecture & Files
- `model.py` — Exact 1:1 PyTorch `LazarusGRU` (116,684 Float32 params, compact Float16 base64 serializer), Asymmetric Recurrent Critic with PopArt value normalization, and Running Observation Normalizer.
- `env_cuda.py` — Pure CUDA 20 Hz DEAD SECTOR simulator (64-dim sensors, Top-3 nearest zombies × 8 features, 12-ray Lidar, 3D wall-occluded LOS for aiming & bullets, 38-node Bunker Nav Graph objective & zombie routing, zombie AABB wall collisions, 3.2s Mystery Box & Pack-a-Punch machines, Hellhounds, Brutes).
- `train_gpu.py` — True Recurrent PPO with Truncated BPTT sequence chunks, exact episode-boundary hidden-state reset masks, 3-stage curriculum + domain randomization, and Float16 unseen-seed Champion validation.
- `export_map_json.mjs` — Exports `MAP_DATA`, static prop colliders, weapons, perks, and precomputed 38-node `navGraph` tables into `map_export.json`.
- `verify_parity.py` — Proves 64-dim sensor parity AND 30-step GRU parity (`< 1e-4`) between PyTorch and TypeScript.
