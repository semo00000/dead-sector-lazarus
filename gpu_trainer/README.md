# Project Lazarus — PyTorch CUDA GPU Trainer (RTX 5060 Ti Ready)

Pure PyTorch GPU-vectorized training suite for **DEAD SECTOR**'s 2,404-parameter Elman Recurrent Neural Network (`(32+8) -> 32 -> 24 -> 12`).

Runs **1,024–8,192 simultaneous Zombies matches directly on CUDA tensors** with **zero Python loops over the batch dimension**, and exports weights **1:1** into `../src/ai/trainedBrains.ts` so the live 3D Three.js browser game loads your newly evolved Champion immediately.

## Quick Setup (Windows + NVIDIA RTX 5060 Ti)

> **Important for RTX 50-series (Blackwell `sm_120`)**: Use PyTorch **CUDA 12.8 (`cu128`)** wheels so native Blackwell kernels run at full speed.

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

### 1. Resume from Gen 96 Champion with Batched CUDA Evolution Strategies (Recommended)
Evaluates **512 different neural networks × 4 seeds = 2,048 simultaneous games** in a single fused CUDA `einsum` pass:
```bash
python train_gpu.py --algo es --resume --generations 300 --pop 512 --seeds 4 --episode-steps 2200
```
*For RTX 5060 Ti 16GB VRAM, push `--pop 1024 --seeds 4` (4,096 simultaneous GPU games!).*

### 2. Resume with Vectorized Recurrent PPO + GAE
Trains a clipped Actor-Critic on **2,048 parallel CUDA environments** and strips the critic head on export so the pure policy network drops into the browser:
```bash
python train_gpu.py --algo ppo --resume --generations 300 --ppo-envs 2048 --rollout-steps 128
```

### 3. Train a Brand-New Champion From Scratch
```bash
python train_gpu.py --algo es --generations 500 --pop 1024 --seeds 4 --sigma 0.14
```

### 4. Push Upgraded Weights Back to GitHub (Auto-Deploys Live Game!)
`train_gpu.py` automatically validates your new Champion on unseen seeds and writes `../src/ai/trainedBrains.ts`:
```bash
cd ..
npm test
git add src/ai/trainedBrains.ts
git commit -m "Train Gen $(node -p 'require(\"fs\").readFileSync(\"src/ai/trainedBrains.ts\",\"utf8\").match(/totalGenerations\": (\\d+)/)[1]') Champion on RTX 5060 Ti"
git push
```
GitHub Actions automatically rebuilds and deploys the updated 3D game + new Neural Champion to GitHub Pages!

## Files
- `model.py` — Exact 1:1 PyTorch Elman RNN (`LazarusRNN`), fused `population_forward`, `LazarusPPOActorCritic`, and `trainedBrains.ts` serializer.
- `env_cuda.py` — Pure CUDA tensor-vectorized DEAD SECTOR Zombies simulator (8-ray Lidar, exact 32-dim sensors, weapons, Perks, Doors, Power, Pack-a-Punch, Mystery Box, Power-Ups, Hellhounds).
- `train_gpu.py` — Dual-algorithm CUDA CLI trainer (`--algo es` / `--algo ppo`, `--resume`, TF32 Tensor Core acceleration).
- `export_map_json.mjs` — Re-exports `map_export.json` if you ever edit `src/config/mapData.ts` or `weapons.ts`.
- `verify_parity.py` — Proves PyTorch `LazarusRNN` matches TypeScript `NeuralNet.ts` to `< 1e-5` across multi-step recurrent sequences.
