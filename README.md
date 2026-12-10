# DEAD SECTOR — Operation Overdrive (v2.0)

> **3D Call of Duty Zombies survival shooter + 116K-Parameter GRU-128 Neural AI Pilot (Project Lazarus v2) + PyTorch CUDA RTX 50-Series GPU Trainer**

Built with **Three.js + TypeScript + Vite**, **31 Blender 4.0.2 `.glb` 3D models**, **23 PBR textures & vintage Perk-a-Cola posters**, a **procedural Web Audio API sound engine**, an **in-browser live Recurrent Neural AI Pilot**, and a **pure-CUDA PyTorch GPU trainer (`gpu_trainer/`)** tuned for **NVIDIA RTX 5060 Ti (Blackwell `sm_120`, CUDA 12.8)**.

**Live Playable Build:** [semo00000.github.io/dead-sector-lazarus](https://semo00000.github.io/dead-sector-lazarus/)

---

## Features

### 1. Authentic Call of Duty Zombies Gameplay (v2.0 — Operation Overdrive)
- **6-Sector Underground & Open-Sky Map ("BUNKER 04")**:
  - **Spawn Courtyard**, **West Armory**, **East Bunker Corridor**, **Generator Hall & Pack-a-Punch**, **North Reactor Yard** (open-sky moonlit concrete helipad + burning crashed helicopter), and **Sub-Level Containment Lab** (Element-115 glowing vats), plus **2 crouch-only maintenance vents** (`1.45m` clearance) that unseal once their sector blast doors open.
- **Tactical Movement & Survivability**:
  - **Crouch (`C` / `Ctrl`)**: Tightens hipfire spread & recoil, dodges boss arc beams behind low cover, and traverses maintenance vents.
  - **Sprint-Slide & Slide-Cancel (`Shift + W + C`, `Space` / `Shift` to cancel)**: High-momentum `10.6–11.8 m/s` tactical slide with camera roll, FOV surge, and `-22°` canted hipfire.
  - **Armor Plate System (`150` Armor HP)**: 3-segment plate vest absorbing `60%` of incoming damage, refillable at Armor Benches (`1,000 pts`) or dropped by bosses.
  - **Anti-Windmill Hit-Grace & Rebalanced Round-35 Cap**: `0.28s` melee hit-grace (`0.18s` Hardcore), fair Sprinter/Hellhound speeds, and a Round-35 zombie HP cap (`5,500 HP` Classic / `6,875` Hardcore) so deep high-round runs reward mastery.
- **16 Weapons, 3-Tier Pack-a-Punch & 4 Elemental Ammo Mods**:
  - M1911, M14, Olympia, MP40, Stakeout, AK-74u, STG-44, **PPSh-41**, **MG42**, RPK, Galil, L96A1, plus 4 Wonder Weapons: **Ray Gun**, **Ray Gun Mark II**, **Thundergun**, and **Wunderwaffe DG-2**.
  - **3-Tier Pack-a-Punch** (`5,000 → 12,000 → 25,000 pts`) with Tier I/II/III scaling and glow.
  - **4 Elemental Ammo Mods** (`2,000 pts`): **Dead Wire**, **Cryofreeze**, **Napalm Burst**, and **Shatter Blast**.
  - **Monkey Bombs (`T`)**: Purchasable at Armor Benches (`1,500 pts`), luring non-boss hordes for `4.5s` before detonating.
- **8 Perk-a-Cola Machines**: Quick Revive (3 solo auto-revives + faster `2.1s` regen), Juggernog (`250 HP`), Speed Cola (`2×` reload & repair), Double Tap II (`2×` projectiles & `+33%` RPM), Stamin-Up (`+18%` speed & `2×` stamina), **PhD Slider** (explosive immunity + radial slide shockwave), **Deadshot Daiquiri** (`+45%` headshot/weakpoint crit, recoil & spread reduction), and **Mule Kick** (3rd weapon slot via `3` + `20%` ammo drops).
- **Multi-Phase Boss Fights**:
  - **Panzer Soldat "KRIEG-09"** (Rounds 8, 16, 24...): Flamethrower sweep, Jetpack Leap Slam with ground impact telegraph, shatterable faceplate weakpoint (`2.5×` crit), Phase 2 enrage.
  - **Tesla Abomination "SUBJECT ZERO"** (Rounds 12, 28, 36...): Arc Lightning Beam (dodgeable by crouching behind low cover or sliding), Bull Charge wall-stun exposing its glowing chest core (`2.6×` crit), Phase 2 enrage.
  - Defeating a boss guarantees `+1,500 pts`, Full Armor, Max Ammo, Bonus Points, and a Free Random Perk.

### 2. Custom Asset Pipeline (54 Verified 3D & Texture Assets)
- **31 Blender 4.0.2 `.glb` Models** (`public/assets/models/`):
  - Characters, Bosses & Props (14): `zombie.glb`, `hellhound.glb`, `brute.glb`, `panzer_soldat.glb`, `tesla_abomination.glb`, `pack_a_punch.glb`, `mystery_box.glb`, `perk_machine.glb`, `teddy_bear.glb`, `tesla_core.glb`, `armor_bench.glb`, `ammo_crate.glb`, `monkey_bomb.glb`, `crashed_heli.glb`
  - First-Person Weapons (17): all 16 firearms + combat knife in `public/assets/models/weapons/`
  - Reproducible generator scripts in `blender_scripts/`
- **23 PBR Textures & Vintage Enamel Perk Posters** (`public/assets/textures/`).

### 3. Project Lazarus v2 — 116K-Parameter GRU-128 Neural AI Pilot (`src/ai/`)
A **116,684-parameter Recurrent GRU policy** (`64 → 128 → GRU 128 → 64 → 12`, Float16 base64 serialized) navigating all 6 sectors via a **58-node collision-verified bunker nav graph** (`src/ai/bunkerNavGraph.ts`) with 64-dim egocentric sensors (3D wall-occluded LOS, Top-3 threat bearings, cluster vectors, routed objectives, vitals/economy).

- **High-Legibility AI Pilot & Training Lab**: Watch live GRU hidden activations and decisions in-match (`Tab` for instant takeover, `N` to hide/show), or open the **AI Training Lab** modal (`Barlow Condensed` + `Inter` + `IBM Plex Mono`) to inspect training curves, compare checkpoints (`Gen 1` through `Gen 360` Champion), and browse discovered tactics.

### 4. PyTorch CUDA GPU Trainer (`gpu_trainer/`) — RTX 5060 Ti Ready
`gpu_trainer/` mirrors the 6-sector map (`gpu_trainer/map_export.json`), 58-node nav graph, Round-35 HP cap, 8 perks, and 16 weapons in pure PyTorch CUDA tensors tuned for **NVIDIA RTX 5060 Ti (Blackwell `sm_120`, CUDA 12.8)**.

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
npm test          # 39 Vitest mechanics & neural AI verification tests
npm run build     # Type-check + production Vite bundle
npm run package   # Build self-contained offline HTML + portable folder
```

---

## GPU Training Workflow (Windows + NVIDIA RTX 5060 Ti)

> **RTX 50-Series (Blackwell `sm_120`) Note**: Requires PyTorch built with **CUDA 12.8 (`cu128`)**.

```bash
cd gpu_trainer
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux:   source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# Export updated map graph after any map changes:
node export_map_json.mjs

# Resume Recurrent PPO training on the v2.0 6-sector map:
python train_gpu.py --algo ppo --resume --generations 500 --ppo-envs 2048 --rollout-steps 128
```

Pushing updated weights (`src/ai/trainedBrains.ts`) to `main` automatically runs tests, builds the 3D bundle, and deploys to GitHub Pages via `.github/workflows/deploy.yml`.

---

## Controls

| Input | Action |
| :--- | :--- |
| `W A S D` | Move |
| `Mouse` | Aim |
| `Left Click` / `Right Click` | Fire / Aim Down Sights (ADS) |
| `Shift` / `Space` | Sprint / Jump (Slide-Cancel) |
| `C` or `Ctrl` | Crouch / Tactical Sprint-Slide (`Shift + W + C`) |
| `R` / `V` or `Q` | Reload / Melee Knife Lunge |
| `G` / `T` | Frag Grenade (hold to cook) / Monkey Bomb |
| `F` / `E` | Buy / Interact / Hold to Repair Barrier |
| `1` / `2` / `3` / `Scroll` | Switch Weapons (`3` unlocked with Mule Kick) |
| `Tab` / `N` / `M` / `Esc` | AI Takeover / AI Panel / Minimap / Pause |

---

## Repository Layout

- `src/config/` — 6-sector map geometry, 16 weapons + 3-Tier PaP + 4 Ammo Mods, 8 perks
- `src/engine/` — Three.js renderer, PlayerController (crouch/slide/armor), WeaponSystem, ZombieManager (Panzer Soldat & Tesla Abomination bosses), MapBuilder, Interactables, VFXManager, AssetLoader
- `src/ui/` — Authentic Call of Duty left-rail lobby & frameless combat HUD
- `src/ai/` — Project Lazarus v2 GRU-128 network, 64-dim sensors, 58-node nav graph, headless sim, high-legibility AI Training Lab
- `gpu_trainer/` — Vectorized PyTorch CUDA PPO/ES trainer + `export_map_json.mjs`
- `blender_scripts/` — Reproducible Blender 4.0.2 `.glb` & texture generators
- `tests/` — 39 automated Vitest mechanics & neural AI tests
