# DEAD SECTOR // PROJECT LAZARUS

> **3D Call of Duty Zombies survival shooter + Pure-Neural Elman RNN AI Pilot + PyTorch CUDA RTX 50-Series GPU Trainer**

Built with **Three.js + TypeScript + Vite**, custom **Blender 4.0.2 `.glb` 3D models**, **Nano Banana PBR textures & vintage Perk-a-Cola posters**, **procedural Web Audio API sound design**, an **in-browser live Neural AI Pilot (Project Lazarus)** trained from scratch without hand-coded tactics, and a **pure-CUDA PyTorch GPU trainer (`gpu_trainer/`)** tuned for **NVIDIA RTX 5060 Ti (Blackwell `sm_120`, CUDA 12.8)**.

---

## Features

### 1. Classic Zombies Gameplay (Three.js First-Person 3D)
- **4-Sector Underground Bunker**: Starting Hall, West Armory, East Mess Hall, and Generator Hall — connected by purchasable debris/blast doors and a Generator Power Switch.
- **12 Weapons + Pack-a-Punch**: M1911, M14, Olympia, MP40, Stakeout, AK-74u, STG-44, RPK, Galil, L96A1, plus Wonder Weapons (**Ray Gun** & **Thundergun**), every one Pack-a-Punchable (`5,000 pts`) with custom upgraded names, cosmic camo, and boosted stats.
- **5 Perk-a-Cola Machines**: Quick Revive (Solo Self-Revive), Juggernog, Speed Cola, Double Tap II, and Stamin-Up with vintage Nano Banana poster marquees and procedural jingles.
- **Core Loops**: Boardable window barriers (`Hold F/E`), Mystery Box with Teddy Bear relocation, 5 Power-Up drops (Max Ammo, Insta-Kill, Double Points, Nuke, Carpenter), frag grenades, melee lunges, Hellhound special rounds, Armored Brutes, and full Web Audio procedural SFX.

### 2. Custom Asset Pipeline (Blender 4.0.2 + Nano Banana)
- **21 Blender `.glb` Models** (`public/assets/models/`):
  - Characters & Props: `zombie.glb`, `hellhound.glb`, `brute.glb`, `pack_a_punch.glb`, `mystery_box.glb`, `perk_machine.glb`, `teddy_bear.glb`, `tesla_core.glb`
  - First-Person Weapons (13): all 12 guns + combat knife in `public/assets/models/weapons/`
  - Reproducible generator scripts in `blender_scripts/`
- **17 Nano Banana Textures & Posters** (`public/assets/textures/`): concrete, bunker brick, rusted metal, wood planks, Mystery Box wood, Pack-a-Punch cosmic camo & faceplate, zombie skin/coat, and all 5 Perk-a-Cola posters.

### 3. Project Lazarus — Emergent Neural AI Pilot (`src/ai/`)
A compact **2,404-parameter Elman Recurrent Neural Network** (`(32 + 8) -> 32 -> 24 -> 12`, leaky recurrent memory `0.85 * h2[:8] + 0.15 * prevRec`) that perceives the world purely through **32 egocentric sensors** (8-ray Lidar, closest threat bearings, tactical cluster vectors, resource & interactable beacons, ammo/HP/points) and outputs raw FPS controls (move, strafe, yaw/pitch deltas, fire, sprint, reload, interact, knife, grenade, swap, repair).

- **Zero hand-coded AI scripts** — every tactic (orbital horde kiting, headshot aim lock, knife economy, safe reloading, bunker door expansion, Power & Perk rushing, weapon upgrades, Power-Up intercepts) is discovered purely by optimizing neural weights.
- **Live Neural Visualizer & Evolution Lab**: Press `WATCH NEURAL AI PILOT` on the title screen (or toggle **AI Pilot / Human Takeover** mid-match) to watch live 8-ray Lidar, firing neurons, action activations, and hot-swap between **Gen 1 Rookie** and **Gen 96+ Champion** in real time.

### 4. PyTorch CUDA GPU Trainer (`gpu_trainer/`) — RTX 5060 Ti Ready
Want to train the neural network to **Gen 500+** on your local GPU and push upgraded Champions straight back to GitHub?

`gpu_trainer/` re-implements the entire DEAD SECTOR combat simulation in **pure PyTorch CUDA tensors** (zero Python loops over batch dimension) with **< `1e-7` numerical parity** against the browser TypeScript `NeuralNet.ts`.

---

## Quick Start

### Play & Develop Locally (Node.js 20+)
```bash
git clone https://github.com/semo00000/dead-sector-lazarus.git
cd dead-sector-lazarus
npm install
npm run dev
```
Open `http://127.0.0.1:5173` in your browser.

### Run Automated Tests & Build
```bash
npm test          # 34 Vitest unit & neural AI verification tests
npm run build     # Type-check + production Vite bundle
npm run package   # Build self-contained offline HTML + portable folder
```

---

## GPU Training Workflow (Windows + NVIDIA RTX 5060 Ti)

> **RTX 50-Series (Blackwell `sm_120`) Note**: Requires PyTorch built with **CUDA 12.8 (`cu128`)**.

### 1. One-Click Setup (Windows)
Run [`gpu_trainer/setup_windows_5060ti.bat`](gpu_trainer/setup_windows_5060ti.bat), or set up manually:
```bash
cd gpu_trainer
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux:   source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

### 2. Resume From Gen 96 Champion on Your GPU

**Option A — Batched CUDA OpenAI-ES + Adam (Recommended)**
Evaluates **512–1,024 neural networks × 4 seeds = 2,048–4,096 simultaneous games** in one fused CUDA `einsum` pass:
```bash
python train_gpu.py --algo es --resume --generations 300 --pop 512 --seeds 4 --episode-steps 2200
```
*(With RTX 5060 Ti 16 GB VRAM, try `--pop 1024 --seeds 4` for 4,096 parallel matches!)*

**Option B — Vectorized Recurrent PPO + GAE**
Trains a clipped Actor-Critic across **2,048 parallel CUDA matches** and strips the critic head on export:
```bash
python train_gpu.py --algo ppo --resume --generations 300 --ppo-envs 2048 --rollout-steps 128
```

### 3. Verify Parity & Push Your New Champion Back to GitHub
`train_gpu.py` writes directly into `src/ai/trainedBrains.ts`:
```bash
python verify_parity.py    # Confirms < 1e-5 PyTorch <-> TypeScript RNN parity
cd ..
npm test
git add src/ai/trainedBrains.ts
git commit -m "Train new Project Lazarus Champion on RTX 5060 Ti"
git push
```
Pushing to `main` automatically runs tests, builds the 3D web bundle, and deploys the upgraded AI to GitHub Pages via `.github/workflows/deploy.yml`.

---

## Controls

| Input | Action |
| :--- | :--- |
| `W A S D` | Move |
| `Mouse` | Aim |
| `Left Click` | Fire |
| `Right Click` | Aim Down Sights (ADS) |
| `Shift` | Sprint |
| `R` | Reload |
| `F` / `E` | Buy / Interact / Hold to Repair Barrier |
| `V` | Melee Knife Lunge |
| `G` | Throw Frag Grenade |
| `1` / `2` / `Q` / `Scroll` | Switch Weapon |
| `Esc` / `P` | Pause |

---

## Repository Layout

```text
dead-sector-lazarus/
├── src/
│   ├── ai/                  # Elman RNN, 32-dim Sensors, HeadlessSim, NeuralOverlay, trainedBrains.ts
│   ├── audio/               # Web Audio API procedural SFX & Perk jingles
│   ├── config/              # Map geometry, 12 weapons + PaP stats, 5 perks
│   ├── engine/              # Three.js engine, GLB AssetLoader, Zombies, Weapons, VFX, Pathfinding
│   └── ui/                  # HUD, Title Screen, Field Manual, styling
├── gpu_trainer/             # PyTorch CUDA RTX 5060 Ti vectorized ES & PPO trainer + parity suite
├── scripts/                 # Node.js multi-core CPU trainer & portable offline packager
├── blender_scripts/         # Blender 4.0.2 Python scripts that generated all 21 .glb models
├── public/assets/           # 21 .glb 3D models + 17 Nano Banana .jpg PBR textures & posters
├── tests/                   # 34 Vitest gameplay + neural AI tests
└── .github/workflows/       # GitHub Actions CI & GitHub Pages deployment
```
