<div align="center">

# DEAD SECTOR // PROJECT LAZARUS

### Standalone Rust + Bevy 0.15.3 Vulkan Co-Op Zombies FPS & Pure-Neural `4×4` TarMAC Squad AI *(Early Alpha / Proof of Concept)*

[![Status: Early Alpha](https://img.shields.io/badge/Status-Early%20Alpha%20%2F%20Proof%20of%20Concept-F59E0B?style=for-the-badge)](#known-alpha-limitations--bugs)
[![Rust + Bevy 0.15.3](https://img.shields.io/badge/Engine-Rust%20%2B%20Bevy%200.15.3%20(Vulkan)-E63946?style=for-the-badge&logo=rust&logoColor=white)](native/)
[![Neural AI](https://img.shields.io/badge/Neural%20AI-GEN%20550%20v5%20TarMAC%20(539K%20Params)-00B4D8?style=for-the-badge)](native/src/ai/)
[![PyTorch CUDA 12.8](https://img.shields.io/badge/GPU%20Trainer-PyTorch%20CUDA%2012.8%20(RTX%205060%20Ti)-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](gpu_trainer/)
[![Custom WGSL Shaders](https://img.shields.io/badge/Shaders-13%20Custom%20WGSL%20(3D%20%2B%20SDF%20HUD)-9B5DE5?style=for-the-badge)](native/assets/shaders/)
[![Web Demo](https://img.shields.io/badge/Browser%20Build-Live%20GitHub%20Pages-22C55E?style=for-the-badge)](https://semo00000.github.io/dead-sector-lazarus/)

<br/>

![DEAD SECTOR — Facility Lazarus Title Atrium Diorama](docs/media/01_title_atrium.png)

*Four armed tactical operators deployed on the central containment bridge of **Facility Lazarus** — running natively in Rust + Bevy 0.15.3 on Vulkan with real-time PBR, volumetric fog, custom WGSL shaders, and zero hard-coded AI combat scripts.*

</div>

> [!WARNING]
> **Early Alpha / Experimental Proof-of-Concept — Expect Bugs!**
>
> **DEAD SECTOR // Project Lazarus** is an **experimental research prototype and early playable alpha**, **not** a finished or production-ready game. It was built as a technical concept to explore pure-neural multi-agent FPS bots (`GRU-256 + 4×4 TarMAC`), headless Blender 5.3 PBR asset generation, and a modular Rust + Bevy Vulkan engine.
>
> **Expect plenty of rough edges and alpha bugs**, including quirky neural AI decisions (there are zero scripted combat/aimbot fallbacks), unpolished animations and collision edge cases, experimental wave/difficulty balance, and incomplete game-loop polish. See [Known Alpha Limitations & Bugs](#known-alpha-limitations--bugs) below before trying it out.

---

## Table of Contents

- [Overview](#overview)
- [Known Alpha Limitations & Bugs](#known-alpha-limitations--bugs)
- [Visual Showcase (Native Rust + Bevy Vulkan)](#visual-showcase-native-rust--bevy-vulkan)
- [Live Unstaged Gameplay Proof & Pro Critique Benchmarks](#live-unstaged-gameplay-proof--pro-critique-benchmarks)
- [Pure-Neural `GEN 550 v5` TarMAC Squad AI Architecture](#pure-neural-gen-550-v5-tarmac-squad-ai-architecture)
- [Modular Bevy ECS Engine Architecture (48 Modules, 24K+ LOC)](#modular-bevy-ecs-engine-architecture-48-modules-24k-loc)
- [Facility Lazarus — 3-Floor Vertical Black-Site & Mission Flow](#facility-lazarus--3-floor-vertical-black-site--mission-flow)
- [Custom WGSL Shader Suite (13 Shaders)](#custom-wgsl-shader-suite-13-shaders)
- [Gunplay, Animation Kinematics & Procedural Audio](#gunplay-animation-kinematics--procedural-audio)
- [Concept Art to Headless Blender 5.3 PBR Asset Pipeline](#concept-art-to-headless-blender-53-pbr-asset-pipeline)
- [Quick Start — Native Rust Desktop, Web Build & GPU Training](#quick-start--native-rust-desktop-web-build--gpu-training)
- [Controls](#controls)
- [Engineering Design Docs & Repository Layout](#engineering-design-docs--repository-layout)

---

## Overview

**DEAD SECTOR // Project Lazarus** began as a browser-based Three.js Call of Duty Zombies neural-AI prototype and evolved into a **full standalone Rust + Bevy 0.15.3 desktop FPS** backed by a vectorized **PyTorch CUDA 12.8** reinforcement learning pipeline trained on an **NVIDIA RTX 5060 Ti (`sm_120`)**.

Every AI decision — aiming, head tracking, reloading, kiting, melee finishers, door breaches, power restoration, Pack-a-Punch upgrades, teammate revives, Field Upgrades, and boss coordination — runs **100% inside a 539,728-parameter recurrent neural network** (`GRU-256` + `4×4` Multi-Head **TarMAC** Squad Attention) executing natively in Rust at **20 Hz** with **`< 1e-5` bit-verified PyTorch parity** (zero aimbots, zero scripted combat rules).

### Key Highlights at a Glance

| Pillar | Implementation |
| :--- | :--- |
| **Native 3D Engine** | **Rust + Bevy `0.15.3`** (Vulkan / WGPU), **48 decoupled ECS modules (`24,033` lines)**, deterministic `60 Hz` `FixedUpdate` with exact `3:1` (`20 Hz`) neural tick divider |
| **Neural Squad AI** | **`GEN 550 v5 ADAPTABLE TarMAC`** — `168`-dim egocentric/squad/mission sensors → `GRU-256` → `4×4` Multi-Head Squad Attention → `18` continuous/discrete heads (`6.557e-07` max Rust vs PyTorch err) |
| **3-Floor Map** | **Facility Lazarus** (`15.08 MB`, `112` batched draw calls): Floor `-1` Reactor Vault, Floor `0` Quarantine Courtyard / Armory / Bio-Lab / Generator Hall, Floor `+1` Upper Command Catwalk & Pack-a-Punch |
| **Shaders & Rendering** | **13 custom WGSL shaders** (7 3D world PBR/VFX + 6 GPU SDF HUD shaders), ACES Filmic tonemapping, bloom, chromatic aberration, volumetric fog, reflections & IBL probes |
| **Animation & Kinematics** | Smooth `AnimationTransitions` cross-fading, velocity-matched strides, bone-socketed 3rd-person firearms, critically damped 2nd-order FPS viewmodel springs, and 1:1 hunched zombie skull/torso hitboxes |
| **Procedural Audio** | `44.1 kHz` real-time synthesized 5-layer firearms (bolt click, sub-bass punch, crack transient, concrete Moorer reverb tail, brass casing clink), boss horns, and reactor drone |
| **Automated QA & Video Critique** | `26/26` Rust unit/integration tests + built-in unstaged `--record-run` H.264 `.mp4` & JSON telemetry profiler evaluated against a strict industry gameplay rubric |
| **Dual Build Support** | Native desktop executable (`native/`) **plus** live Three.js + TypeScript web version deployed to [GitHub Pages](https://semo00000.github.io/dead-sector-lazarus/) |

---

## Known Alpha Limitations & Bugs

Because this repository is an **early alpha concept build**, please keep these current limitations in mind:

- **Experimental Pure-Neural AI Quirks**: The `GEN 550 v5` bots run 100% from reinforcement learning weights with no scripted overrides — they can still occasionally air-slash their knife while sprinting empty catwalks, hesitate near edge geometry, or make odd tactical choices when encountering unfamiliar states.
- **Animation & Viewmodel Polish**: Some transitions (such as consecutive fire + melee ticks causing brief 1-frame knife/barrel overlap, or zombies standing idle during the 7-second `Aether Shroud` cloak instead of wandering) are still rough.
- **Wave & Difficulty Balance**: Early-round pressure, high-round scaling, boss tuning, and economy pacing are still experimental and have only been playtested in short runs rather than full multi-hour sessions.
- **Physics, Nav & Map Edge Cases**: Multi-floor collision, stairs, and 3D A* pathfinding received a major fix pass, but corner-case clipping or geometry snags can still occur in untested spots.
- **Platform & Build Coverage**: Tested primarily on **Windows 11 + NVIDIA RTX 5060 Ti (Vulkan)**; Linux/macOS Vulkan/Metal builds, varied GPU drivers, and ultrawide aspect ratios are untested.
- **Concept Scope**: Many planned Call of Duty Zombies systems (full Mystery Box rotation, Easter Egg quest polish, dedicated multiplayer netcode, full voice acting/SFX libraries, and meta-progression) are either stubbed, procedural, or out of scope for this proof-of-concept.

---

## Visual Showcase (Native Rust + Bevy Vulkan)

All screenshots below are **real, unedited Vulkan viewport captures** directly from the native Rust + Bevy `0.15.3` engine running on RTX 5060 Ti.

<table>
  <tr>
    <td width="50%">
      <img src="docs/media/02_squad_combat_tarmac.png" alt="4-Operator Co-Op with Live 4x4 TarMAC Attention Matrix" />
      <br/>
      <strong>4-Operator Co-Op & Live <code>4×4</code> TarMAC Matrix</strong><br/>
      <sub>Quarantine Courtyard (Floor 0): M14 6-point star muzzle flash, weathered hazard-chevron cover barriers, dark Crye FPS sleeves, and real-time neural attention weights & intent telemetry (top-right).</sub>
    </td>
    <td width="50%">
      <img src="docs/media/03_upper_catwalk_pap.png" alt="Upper Command Catwalk and Pack-a-Punch Mk2 Forge" />
      <br/>
      <strong>Upper Command Catwalk (+4m) & Pack-a-Punch Mk2</strong><br/>
      <sub>Floor +1 gantry overlooking the central atrium: custom telemetry consoles, glowing violet Pack-a-Punch Mk2 Forge with animated Aether shader, STG-44 rifle viewmodel, and squad tracking.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="docs/media/04_warden_reactor_vault.png" alt="Sub-Level Reactor Vault and The Lazarus Warden Raid Boss" />
      <br/>
      <strong>Sub-Level Reactor Vault (-4m) — The Lazarus Warden</strong><br/>
      <sub>3-Phase Raid Boss (<code>PHASE II SURGE</code>) beneath the armored sapphire plasma reactor core, radial shockwave ring shader, and Pack-a-Punched <em>Lamentation I</em> Galil with animated Aether circuitry.</sub>
    </td>
    <td width="50%">
      <img src="docs/media/01_title_atrium.png" alt="Cinematic Title Atrium Screen" />
      <br/>
      <strong>Cinematic Title Atrium & Instant Mode Deploy</strong><br/>
      <sub>Live 3D diorama lobby with armed tactical operators posed on the central bridge — jump directly into <strong>Co-Op with 3 AI</strong>, <strong>4-AI TarMAC Spectate</strong>, or <strong>Play Solo</strong>.</sub>
    </td>
  </tr>
</table>

---

## Live Unstaged Gameplay Proof & Pro Critique Benchmarks

Static screenshots can hide broken waves, bad hitboxes, or stuck AI. To hold gameplay to real FPS standards, the engine includes a headless-friendly **unstaged 1× live recorder** (`--record-run` + [`scripts/encode_run_mp4.py`](scripts/encode_run_mp4.py)) that captures raw frames and per-tick `run_telemetry.json`, audited against [`docs/aaa_overhaul/07_pro_critique_rubric.md`](docs/aaa_overhaul/07_pro_critique_rubric.md).

### Unstaged 30-Second Solo-AI Live Run — Before vs. After Phase 3 Gameplay Overhaul

| Telemetry Metric (Unstaged 30s `Solo1Ai` Run) | Before Overhaul (`2.5 / 10`) | After Overhaul (`8.6 / 10`) | Rubric Gate |
| :--- | :---: | :---: | :---: |
| **Round Reached & Kills (in 30s)** | Round 1 (`5` kills) | **Round 2 (`12` kills)** | PASS |
| **Time to First Combat (TTFC)** | `4.52s` | **`0.63s`** | `<= 4.5s` |
| **Max Dead-Air (empty combat gap)** | `18.48s` (62% idle) | **`2.0s` (`9.2×` faster)** | `<= 5.0s` |
| **Gunplay Hit Rate & Headshots** | `6` shots / `3` hits (`50%`) | **`13 / 13` (`100%` hit, `53.8%` HS, `0` whiffs)** | `>= 55%` / `0` phantom |
| **Locked-Door Spawn Leakage** | `17%` (zombies trapped in Bio-Lab) | **`0%`** (100% walkable path-gated) | `0%` |
| **Physically Stuck Zombies (`>3s`)** | `7 / 12` (max `20.57s`, 3 stacked) | **`0 / 14` physically stuck** | `0` |
| **AI Navigation Stuck Time** | `15.0s` (pinned on closed `$1250` gate) | **`0.0s`** (`max stuck = 0.04`) | `< 0.5s` |
| **Avg Nearest Threat Distance** | `12.64m` (`81.7% < 15m`) | **`6.63m`** (`91.7% < 15m`) | Active pressure |

<table>
  <tr>
    <td width="50%">
      <img src="docs/media/05_live_courtyard_swarm.png" alt="Live Unstaged Frame: Courtyard Swarm and Knife Combat" />
      <br/>
      <strong>00:04 — Immediate Courtyard Swarm (<code>TTFC 0.63s</code>)</strong><br/>
      <sub>Cleanly separated Hazmat Troopers converging through open lanes, palm-parented tactical knife slash, and clean single-row Solo TarMAC telemetry HUD.</sub>
    </td>
    <td width="50%">
      <img src="docs/media/06_live_biolab_breach.png" alt="Live Unstaged Frame: Bio-Lab Breach and Zombie Collapse" />
      <br/>
      <strong>00:08 — Bio-Lab Breach & Grounded Death Collapse</strong><br/>
      <sub>AI completes M1911 reload cleanly, breaches the airtight Bio-Lab bulkhead with zero trapped zombies, and drops hostiles into limp grounded collapses (zero T-pose).</sub>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="docs/media/07_live_m14_impact.png" alt="Live Unstaged Frame: Point-Blank M14 Muzzle Star and Impact Sparks" />
      <br/>
      <strong>00:27 — Point-Blank M14 Hitreg & Recoil Stagger</strong><br/>
      <sub>Pre-recoil camera-synced shot rays and 1:1 animated hunched skull/torso hitboxes eliminate point-blank whiffs — crisp muzzle star, impact sparks, and zombie stagger.</sub>
    </td>
    <td width="50%">
      <img src="docs/media/08_live_round2_reload.png" alt="Live Unstaged Frame: Round 02 Transition and M14 Reload" />
      <br/>
      <strong>00:29 — Round 02 Reached & Chalk M14 Wall-Buy</strong><br/>
      <sub><code>12</code> kills in 30 seconds triggering <code>ROUND 02 / HOSTILES INBOUND</code>, completed M14 reload ring, and illuminated cyan chalk wall-buy silhouette on the South Wall.</sub>
    </td>
  </tr>
</table>

---

## Pure-Neural `GEN 550 v5` TarMAC Squad AI Architecture

Project Lazarus does **not** use behavior trees, aim-assist hacks, or scripted kiting loops. All 4 operators share one **539,728-parameter** decentralized recurrent policy with differentiable **4×4 Multi-Head Targeted Multi-Agent Communication (TarMAC)** trained via **CTDE MAPPO + Self-Imitation Learning (SIL) + Never Give Up (NGU) + Go-Explore** on an RTX 5060 Ti.

```mermaid
flowchart LR
    subgraph OBS["168-Dim Egocentric + Squad + Mission Sensors (per Operator @ 20 Hz)"]
        B1["Banks 0–3: Self Vitals, 16-Ray 3D Lidar, Top-4 Threats\n(Hunched Head Yaw/Pitch Err, Wall-Occluded LoS, Velocity)"]
        B2["Banks 4–6: 3D Gaussian Head Alignment, Economy,\n3-Floor A* Nav Waypoints & Affordable Door Beacons"]
        B3["Banks 7–8: Shared Squad Vitals, Downed/Revive Vectors,\n3 Containment Relays, Power & Warden Boss Phase"]
    end

    ENC["Linear(168 → 256)\nLayerNorm + SiLU"]
    GRU["GRU-256\nRecurrent Tactical Memory\n(Reset Masked per Episode)"]
    TARMAC["4×4 Multi-Head TarMAC\nSquad Attention\n(Q / K / V over 4 Hidden States)"]
    FUSE["Fusion Layer\nLinear(512 → 128) + SiLU"]

    subgraph HEADS["18 Neural Control Heads (Pure Policy Output)"]
        CONT["Continuous: Move Fwd/Strafe,\nYaw Rate, Pitch Rate"]
        DISC["Bernoulli / Discrete: Fire, ADS, Sprint,\nCrouch/Slide, Jump, Reload, Knife,\nGrenade, Field Upgrade, Interact, Switch"]
    end

    B1 --> ENC
    B2 --> ENC
    B3 --> ENC
    ENC --> GRU
    GRU --> TARMAC
    GRU --> FUSE
    TARMAC --> FUSE
    FUSE --> CONT
    FUSE --> DISC
```

### Verified PyTorch ↔ Rust Numerical Parity

[`gpu_trainer/verify_rust_parity.py`](gpu_trainer/verify_rust_parity.py) feeds identical multi-step `[T][4][168]` observation sequences into both PyTorch (`model_v4.py`) and the compiled Rust engine (`dead-sector-lazarus.exe --parity-check`) using IEEE-754 Float16-quantized weights (`native/assets/ai/champion_v5.json`):

- **Model**: `GEN 550 v5 ADAPTABLE TarMAC` (`539,728` parameters, `1.37 MB` JSON)
- **Max Action Output Error**: **`6.557e-07`** (threshold `< 1e-5`)
- **Max `4×4` Attention Matrix Error**: **`5.960e-08`** (threshold `< 1e-5`)
- **Automatic Fallback**: If `champion_v5.json` is absent, [`native/src/ai/tarmac.rs`](native/src/ai/tarmac.rs) seamlessly decodes the Float16 base64 `Gen 510 v4 TarMAC` champion from [`src/ai/trainedBrains.ts`](src/ai/trainedBrains.ts).

---

## Modular Bevy ECS Engine Architecture (48 Modules, 24K+ LOC)

The native game is structured as **7 acyclic Bevy `0.15.3` plugins** communicating through shared ECS events (`WeaponFireEvent`, `DamageDealtEvent`, `HitConfirmEvent`, `KillEvent`, `InteractionEvent`) inside a deterministic `60 Hz` `FixedUpdate` schedule (`3:1` cadence divider for `20 Hz` AI inference):

```mermaid
flowchart TD
    MAIN["native/src/main.rs\nApp Bootstrap + AssetPlugin + CLI (--parity-check / --record-run / --capture-proof)"]

    CORE["CorePlugin (native/src/core/)\nGameMode • OperatorState • GameWorldState • FacilityMap\nCamera Rig • Shared Queries (zombie_head_world_pos) • Telemetry Recorder"]
    AI["NeuralAiPlugin (native/src/ai/)\n20 Hz Divider • 168-Dim Sensors • TarMAC 4×4 GRU-256\nReachable Door/Upgrade/Mission Beacons"]
    COMBAT["CombatPlugin (native/src/combat/ + weapons.rs)\nPre-Recoil Hitscan • 3-Zone Hunched Hitboxes • CoD S2F/Bloom\nAccessible Waves • Swarm Separation • Straggler Relocation • Interact"]
    ANIM["AnimationPlugin (native/src/animation/)\nAnimationTransitions • Stride-Synced Locomotion\n3rd-Person Weapon Bone Sockets • 2nd-Order Viewmodel Springs"]
    AUDIO["GameAudioPlugin (native/src/audio.rs)\n44.1 kHz 5-Layer Procedural Weapons • Moorer Reverb\nZombie Growls • Round Stings • Reactor Drone"]
    RENDER["RenderFxPlugin (native/src/render_fx/)\n7 Custom 3D WGSL Shaders • Volumetric Fog • ACES + Bloom\nIBL Probes • Helmet Flashlight • Sparks / Tracers / Gore"]
    HUD["HudPlugin (native/src/hud/)\n6 GPU SDF UI Shaders • Cinematic Title Diorama\nDynamic Reticle • Radial Damage Arcs • TarMAC Drawer • Killfeed"]

    MAIN --> CORE
    CORE --> AI
    CORE --> COMBAT
    COMBAT -->|WeaponFire / HitConfirm / Kill / Interact Events| ANIM
    COMBAT -->|Events| AUDIO
    COMBAT -->|Events| RENDER
    COMBAT -->|Events| HUD
    AI -->|Neural Actions| COMBAT
    AI -->|Attention Matrix & Intent| HUD
```

---

## Facility Lazarus — 3-Floor Vertical Black-Site & Mission Flow

Built procedurally in Blender 5.3 ([`assets_pipeline/build_facility_lazarus.py`](assets_pipeline/build_facility_lazarus.py)) with exact AABB collision, ramp slopes, and a **zero-clip 37-node / 48-edge 3D navigation graph** exported simultaneously to [`native/assets/maps/facility_lazarus.json`](native/assets/maps/facility_lazarus.json):

| Elevation | Sector | Highlights & Progression |
| :--- | :--- | :--- |
| **Floor `+1` (`+4.2m`)** | **Upper Command Catwalk & Overlook** | Elevated firing gallery, dual telemetry console desks, **Pack-a-Punch Mk2 Forge (`$5,000`)**, **AK-74u (`$1,200`)** & **Galil (`$2,200`)** wall-buys, **Double Tap II (`$2,000`)**, and drop-down flanks onto the Central Bridge |
| **Floor `0` (`0.0m`)** | **Quarantine Courtyard (Spawn)** | Wide central kiting arena (`X ∈ [-5.9, +5.9]`), pillar-tucked weathered jersey barriers, chalk-cyan **M14 (`$500`)** wall-buy, **Quick Revive (`$1,500`)**, and twin east/west staircases |
| **Floor `0` (`0.0m`)** | **West Armory & East Bio-Lab (`$1,250` Blast Doors)** | Airtight overlapping heavy blast bulkheads guarding **MP40 (`$1,000`)**, **Stakeout (`$1,500`)**, **STG-44 (`$1,750`)**, **Juggernog (`$2,500`)**, and **Speed Cola (`$3,000`)** |
| **Floor `0` (`0.0m`)** | **Central Bridge & Generator Hall** | Open industrial grating span over the Reactor Pit leading to the **Main Generator Power Console** (restoring facility lighting, Pack-a-Punch, Perks, and unlocking the 3 Containment Relays) |
| **Floor `-1` (`-4.2m`)** | **Sub-Level Reactor Vault** | Armored sapphire plasma containment core, steam vents, and the boss arena for **The Lazarus Warden** (3-phase raid encounter: Phase I Armored March → Phase II Surge Shockwaves → Phase III Enraged Core Meltdown) |

### 4-Stage Raid Mission Objective
1. **Restore Generator Power** — Breach into Generator Hall and flip the Power Console.
2. **Stabilize 3 Containment Relays** — Defend and charge all 3 Element-115 relay pylons across the 3 floors.
3. **Eliminate The Lazarus Warden** — Break his armor and survive Phase II/III shockwaves in the Reactor Vault.
4. **Extract / High-Round Endless** — Continue escalating rounds against Hazmat Troopers, Sprinters, Armored Brutes, and Warden returns.

---

## Custom WGSL Shader Suite (13 Shaders)

All 13 shaders live in [`native/assets/shaders/`](native/assets/shaders/) and compile cleanly under Bevy 0.15 / Naga 23 with zero validation warnings:

| Category | Shader | Visual Effect |
| :--- | :--- | :--- |
| **3D World & VFX** | `reactor_plasma.wgsl` | Multi-octave swirling sapphire plasma core with Fresnel energy rim |
| **3D World & VFX** | `pap_aether.wgsl` | Pack-a-Punch dark-matter animated violet/cyan circuitry (supports deferred prepass) |
| **3D World & VFX** | `aether_field.wgsl` | Animated hexagonal containment barrier & Field Upgrade cloak distortion |
| **3D World & VFX** | `electric_arc.wgsl` | High-voltage crackling jagged lightning bolts for relays & boss surges |
| **3D World & VFX** | `shockwave_ring.wgsl` | Expanding radial distortion & emissive boss ground-slam wave |
| **3D World & VFX** | `muzzle_cone.wgsl` | Crisp 6-point procedural star muzzle flash with zero rectangular card edges |
| **3D World & VFX** | `steam_vent.wgsl` | Rising turbulent bunker pipe steam plumes with soft depth fade |
| **UI / GPU SDF** | `tactical_panel.wgsl` | Chamfered military glass panels with subtle scanlines and status borders |
| **UI / GPU SDF** | `plasma_bar.wgsl` | Animated liquid-energy health, armor, boss phase & reload bars |
| **UI / GPU SDF** | `reticle_sdf.wgsl` | Resolution-independent dynamic crosshair expanding with bloom + crimson headshot X-ticks |
| **UI / GPU SDF** | `damage_arc.wgsl` | Directional incoming-damage radial arc pointing toward attacking zombies |
| **UI / GPU SDF** | `sdf_icon.wgsl` | Crisp GPU-rendered vector icons for Perks, Field Upgrades, skulls & weapon classes |
| **UI / GPU SDF** | `vignette_fx.wgsl` | Outer-bezel low-HP blood pulse, Aether Shroud tint & hit-flash framing |

---

## Gunplay, Animation Kinematics & Procedural Audio

- **Camera-Synced Pre-Recoil Ballistics**: Every shot ray is sampled **before** recoil kick is applied and synced 1:1 to the rendered FPS camera height (including stair-step smoothing and landing dip), with `55–95ms` sprint-to-fire recovery, latched semi-auto click buffering, and 3-zone hunched hitboxes (`Head`, `Torso`, `Limbs`) aligned to the exact animated GLB skull coordinates.
- **Tactical Movement**: Responsive counter-strafe acceleration, `100ms` coyote time, `120ms` jump input buffering, momentum-preserving **Sprint-Slide & Slide-Cancel** (`+8°` FOV surge, banking camera roll), and smooth stair-step camera springs.
- **Critically Damped 2nd-Order Viewmodel Springs** ([`native/src/animation/springs.rs`](native/src/animation/springs.rs)): Analytical frame-rate-independent springs driving hipfire figure-8 breathing, walk/sprint bob, mouse sway inertia, ADS sight alignment, multi-stage procedural reloads, palm-parented knife slash arcs, and bolt-punch recoil.
- **5-Layer `44.1 kHz` Procedural Sound Engine** ([`native/src/audio.rs`](native/src/audio.rs)): Synthesizes every firearm layer in memory at startup — mechanical bolt snap + sub-bass chest thump + supersonic crack + underground concrete Moorer reverb tail + metallic casing clink — plus headshot crunches, zombie growls, round horns, and Pack-a-Punch chimes with zero external `.wav` bloat.

---

## Concept Art to Headless Blender 5.3 PBR Asset Pipeline

Every custom character, boss, machine, and 3-floor bunker mesh is reproducibly generated via headless **Blender 5.3** scripts in [`assets_pipeline/`](assets_pipeline/) combining concept-art references, CC0 Poly Haven 1K/2K PBR materials (pixel-baked with real ORM occlusion into packed GLBs), and clean Mixamo/custom skeletal animation clips (`0` Bevy glTF loader warnings).

<table>
  <tr>
    <td width="25%" align="center">
      <img src="docs/media/concept_lazarus_warden.jpg" alt="The Lazarus Warden Concept Art" />
      <br/><sub><strong>The Lazarus Warden</strong><br/>8-Clip Raid Boss Rig</sub>
    </td>
    <td width="25%" align="center">
      <img src="docs/media/concept_infected_trooper.jpg" alt="Infected Hazmat Trooper Concept Art" />
      <br/><sub><strong>Infected Hazmat Trooper</strong><br/>6-Clip Grounded Rig</sub>
    </td>
    <td width="25%" align="center">
      <img src="docs/media/concept_pack_a_punch_mk2.jpg" alt="Pack-a-Punch Mk2 Forge Concept Art" />
      <br/><sub><strong>Pack-a-Punch Mk2</strong><br/>Hero PBR + Aether Shader</sub>
    </td>
    <td width="25%" align="center">
      <img src="docs/media/concept_containment_relay.jpg" alt="Containment Relay Pylon Concept Art" />
      <br/><sub><strong>Containment Relay</strong><br/>Element-115 Objective Prop</sub>
    </td>
  </tr>
</table>

---

## Quick Start — Native Rust Desktop, Web Build & GPU Training

### 1. Build & Play the Native Rust + Bevy Desktop Game (Recommended)

**Prerequisites**: Rust stable (`1.82+`), Vulkan-capable GPU (tested on NVIDIA RTX 5060 Ti).

```bash
git clone https://github.com/semo00000/dead-sector-lazarus.git
cd dead-sector-lazarus/native

# Run the full 26-test verification suite (map nav, hitboxes, waves, AI sensors, springs)
cargo test

# Launch the native Vulkan desktop FPS (dev profile builds fastest; release for max FPS)
cargo run
# Or optimized release build:
cargo run --release
```

#### Built-In Automated Recording & Verification CLI Flags
```bash
# Record an unstaged 30-second 1x Solo-AI run + per-tick run_telemetry.json:
cargo run -- --record-run ./run_capture --seconds 30 --fps 10

# Encode captured frames into an H.264 MP4 (requires ffmpeg on PATH):
python ../scripts/encode_run_mp4.py ./run_capture ./gameplay.mp4 --cleanup-frames

# Capture the 4 standardized showcase proof angles:
cargo run -- --capture-proof ./proof_shots
```

---

### 2. Play or Develop the Browser Web Build (Three.js + TypeScript)

Live deployment: **[semo00000.github.io/dead-sector-lazarus](https://semo00000.github.io/dead-sector-lazarus/)**

```bash
npm install
npm run dev       # Local dev server at http://127.0.0.1:5173
npm test          # Automated Vitest mechanics & neural AI suite
npm run build     # Type-check + production Vite bundle
```

---

### 3. Rebuild All 3D Models & Map from Scratch (Headless Blender 5.3)

```bash
# 1. Fetch CC0 Poly Haven PBR textures & 1K industrial props
python assets_pipeline/fetch_cc0_assets.py

# 2. Run headless Blender 5.3 generators
blender --background --python assets_pipeline/build_pro_assets.py
blender --background --python assets_pipeline/build_facility_lazarus.py
blender --background --python assets_pipeline/build_fps_arms.py
blender --background --python assets_pipeline/build_operator_rig.py
blender --background --python assets_pipeline/build_zombie_anims.py
```

---

### 4. Train the Neural Squad AI on GPU (NVIDIA RTX 5060 Ti / CUDA 12.8)

> **RTX 50-Series (Blackwell `sm_120`) Note**: Requires PyTorch built with **CUDA 12.8 (`cu128`)**.

```bash
cd gpu_trainer
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux:   source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# Train v5 adaptable multi-map 4-AI TarMAC squad on CUDA:
python train_multimap_v5.py

# Verify bit-accurate (< 1e-5) PyTorch <-> Rust neural parity:
python verify_rust_parity.py
```

---

## Controls

| Input | Action |
| :--- | :--- |
| `W A S D` | Move |
| `Mouse` | Aim |
| `Left Click` / `Right Click` | Fire / Aim Down Sights (ADS) |
| `Shift` / `Space` | Sprint / Jump (Slide-Cancel) |
| `C` or `Ctrl` | Crouch / Tactical Sprint-Slide (`Shift + W + C`) |
| `R` / `V` | Reload / Melee Knife Lunge |
| `Q` | Field Upgrade (**Aether Shroud** / **Frenzied Guard** / **Healing Aura** / **Energy Mine**) |
| `G` | Frag Grenade |
| `F` or `E` | Buy Weapon / Open Blast Door / Flip Power / Pack-a-Punch / Hold to Revive Teammate |
| `1` / `2` / `Scroll` | Switch Weapons |
| `L` | Toggle Helmet Tactical Flashlight |
| `N` | Toggle `4×4` TarMAC Neural Attention Drawer |
| `Tab` | Switch Spectated Operator (in 4-AI Squad mode) / AI Takeover (Web) |
| `Esc` | Pause & Settings Menu |

---

## Engineering Design Docs & Repository Layout

Every subsystem of the ground-up overhaul is documented in [`docs/aaa_overhaul/`](docs/aaa_overhaul/):

- [`00_architecture.md`](docs/aaa_overhaul/00_architecture.md) — Modular Bevy 0.15 ECS boundaries, events, and `60 Hz / 20 Hz` system sets
- [`01_animation_systems.md`](docs/aaa_overhaul/01_animation_systems.md) — `AnimationTransitions`, 3rd-person bone sockets & 2nd-order viewmodel spring math
- [`02_combat_gamefeel.md`](docs/aaa_overhaul/02_combat_gamefeel.md) — Pre-recoil hitscan, 3-zone hitboxes, CoD movement curves & 5-layer procedural audio
- [`03_environment_art.md`](docs/aaa_overhaul/03_environment_art.md) — 3-floor Facility Lazarus architecture, ORM PBR baking & zero-clip 3D navmesh
- [`04_rendering_lighting.md`](docs/aaa_overhaul/04_rendering_lighting.md) — 7 world WGSL shaders, volumetric fog, IBL probes & ACES exposure calibration
- [`05_modern_hud_ui.md`](docs/aaa_overhaul/05_modern_hud_ui.md) — 6 GPU SDF UI shaders, typographic hierarchy & frameless combat HUD
- [`06_ai_integration.md`](docs/aaa_overhaul/06_ai_integration.md) — `168`-dim sensor parity, TarMAC `4×4` inference & zero-scripted-override guardrails
- [`07_pro_critique_rubric.md`](docs/aaa_overhaul/07_pro_critique_rubric.md) — Unstaged `.mp4` live gameplay evaluation criteria & hard P0 pass gates

```text
dead-sector-lazarus/
├── native/                         # Standalone Rust + Bevy 0.15.3 Vulkan FPS (48 files, 24K+ LOC)
│   ├── src/
│   │   ├── core/                   # GameMode, state, camera rig, queries, world, --record-run
│   │   ├── ai/                     # 168-dim sensors, GEN 550 v5 TarMAC 4×4 GRU-256 inference
│   │   ├── animation/              # 2nd-order springs, viewmodel, AnimationTransitions, sockets
│   │   ├── combat/                 # Weapons sim, recoil, movement, waves, zombies, explosives
│   │   ├── render_fx/              # Lighting, atmosphere, IBL, post-FX, 3D WGSL materials, VFX
│   │   ├── hud/                    # Title diorama, combat HUD, TarMAC drawer, SDF UI shaders
│   │   ├── audio.rs                # 44.1 kHz 5-layer procedural audio + Moorer bunker reverb
│   │   ├── map.rs                  # 3-floor collision, 3D A* pathfinding, closed-door routing
│   │   └── weapons.rs              # 8 weapons + Pack-a-Punch scaling & recoil patterns
│   └── assets/
│       ├── ai/champion_v5.json     # GEN 550 v5 ADAPTABLE TarMAC weights (539,728 params)
│       ├── maps/                   # facility_lazarus.glb (15 MB) + facility_lazarus.json
│       ├── models/                 # Rigged characters, Warden boss, hero props, weapons, arms
│       ├── shaders/                # 13 custom WGSL shaders (7 world + 6 UI SDF)
│       └── fonts/                  # Barlow Condensed & Rajdhani tactical typography
├── assets_pipeline/                # Headless Blender 5.3 + CC0 PBR asset generation scripts
├── gpu_trainer/                    # PyTorch CUDA 12.8 MAPPO/TarMAC trainers & Rust parity checker
├── scripts/                        # encode_run_mp4.py & tooling
├── docs/
│   ├── aaa_overhaul/               # 8 engineering specs & pro critique rubric
│   └── media/                      # Verified Vulkan screenshots & concept art renders
└── src/ & public/ & tests/         # Browser Three.js + TypeScript build (GitHub Pages)
```

---

<div align="center">
  <sub>Built with Rust, Bevy 0.15.3, Blender 5.3, WGSL, TypeScript, Three.js, and PyTorch CUDA 12.8.</sub>
</div>
