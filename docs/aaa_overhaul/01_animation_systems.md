# DEAD SECTOR: Project Lazarus — AAA Animation & Character Rigging Specification

**Document:** `docs/aaa_overhaul/01_animation_systems.md`  
**Owner:** `@anim-eng` (Principal Animation & Character Rigging Engineer)  
**Target Stack:** Rust (Edition 2021) + **Bevy 0.15.3** (`bevy_animation 0.15.3`, `bevy_gltf 0.15.3`) + **Blender 5.3.1**  
**Aligned Contract:** `docs/aaa_overhaul/00_architecture.md` (ECS `CorePlugin`, `StartupSet::AttachSubsystems`, `Update::FrameSet::Animation`, `PostUpdate` bone pass)

---

## 1. Executive Audit: Ground-Truth GLB Rig Telemetry & Baseline Failure Modes

Direct binary inspection of every character, boss, weapon, and viewmodel `.glb` in `native/assets/models/`, paired with visual inspection of `bevy_01_title_atrium.png`..`bevy_04_warden_reactor_vault.png` and `@visual-critic` audit `#11`, uncovered **8 root-cause defects** that made the pre-overhaul build look amateur:

### 1.1 Measured Character & Boss Skeleton Telemetry

| Asset (`.glb`) | Size | Root Scale | Skin Joints | Existing Clips (`index: name`, dur) | Measured Foot Span / Natural Speed | Critical Defects Identified |
|---|---:|---|---:|---|---|---|
| `characters/soldier_rigged.glb` | 2.11 MB | `0.01` (`-90° X`) | 49 (Mixamo `mixamorig:*`) | `0: Idle` (1.967s), `1: Run` (0.700s), `2: TPose` (0.033s), `3: Walk` (1.033s) | Walk: `0.85m` / **`1.66 m/s`**<br>Run: `1.23m` / **`3.50 m/s`** | **Unarmed empty-handed jogging** (`RightHand` swings `0.61m` in Z during `Run`!); all 4 Title operators synced to identical `t=0` phase; harsh `player.stop_all()` snapping; `0.01` armature root scale shrinks naive child weapons 100x; no Crouch, Downed, Rifle-Carry, or varied Title stances. |
| `characters/zombie_hazmat.glb` | 2.20 MB | `1.129` (`_rootJoint` keyed `0.01`) | 53 (`mixamorig:*_0xx`) | `0: Zombie_Walk_Root` (2.625s) | Walk: `0.46m` / **`0.35 m/s`** | Played at `1.15x` while moving `3.35–4.55 m/s` (**~10x ice-skating foot slide**); stiff upright figurine gait; only 1 clip (zero Attack, Stagger, or Death); instant `despawn_recursive()` vanish on death! |
| `characters/zombie_shambler.glb` | 1.45 MB | `0.0123` | 66 (`mixamorig:*_0xx`) | `0: ANIMATION ZOMBIE` (4.000s) | Walk: `1.03m` / **`0.52 m/s`** | Played at `1.45x` while sprinting `4.65 m/s` (**~6x foot slide**); only 1 clip; instant vanish on death. |
| `hero/lazarus_warden.glb` | 2.00 MB | `0.0168` (`Y=0.0158`) | 49 (`mixamorig:*` + 13 chest/tank/pauldron meshes skinned to `Spine2`) | `0: Idle` (1.958s), `1: Run` (0.667s), `2: TPose` (0.0s), `3: Walk` (1.000s) | Walk: `1.55m` / **`3.10 m/s`**<br>Run: `1.83m` / **`5.49 m/s`** | Harsh `stop_all()` Phase III cut; zero shockwave stomp telegraph pose; static chest reactor emissive; unscaled `*_End` tip bone offsets (`351..1993`) from Blender re-export; clips into `DELTA` in `bevy_04`. |

### 1.2 Measured Weapon & Viewmodel Telemetry (`native/assets/models/weapons/*.glb`)

Every weapon GLB shares a clean convention: origin `(0, 0, 0)` near the receiver/grip junction, barrel aimed along **`-Z`** (Bevy forward), top sight along **`+Y`**, and named child nodes **`MuzzlePoint`** plus independent mechanical parts!

| Weapon (`WeaponId`) | File Size | Exact Sight Node | Measured Sight Center `Y` (local) | Sight `Z` Range | `MuzzlePoint` (local) | Independent Animatable Sub-Nodes |
|---|---:|---|---:|---|---|---|
| `M1911` | 215 KB | `Sight_Dots` | **`+0.0435`** | `-0.157..+0.069` | `(0.0, 0.023, -0.180)` | `Camo_Slide` (live blowback + empty lockback!) |
| `M14` | 260 KB | `Iron_Sights` | **`+0.0490`** | `-0.490..+0.083` | `(0.0, 0.022, -0.540)` | `Magazine` (detachable during reload!) |
| `MP40` | 237 KB | `Iron_Sights` | **`+0.0485`** | `-0.419..+0.085` | `(0.0, 0.022, -0.440)` | `Magazine` |
| `AK-74u` | 191 KB | `Iron_Sights` | **`+0.0485`** | `-0.290..-0.066` | `(0.0, 0.018, -0.380)` | `Magazine` |
| `STG-44` | 229 KB | `Iron_Sights` | **`+0.0510`** | `-0.464..-0.077` | `(0.0, 0.015, -0.510)` | `Magazine` |
| `Galil` | 355 KB | `Glow_Reticle` | **`+0.0610`** | `-0.024` (Reflex) | `(0.0, 0.019, -0.520)` | `Magazine`, `Optic_Reflex` |
| `Stakeout` | 449 KB | `Sight_Dots` | **`+0.0462`** | `-0.481` | `(0.0, 0.026, -0.500)` | `Wood_Pump` (live shotgun pump-action cycle!) |
| `Raygun` | 286 KB | `Glow_Sight` | **`+0.0600`** | `-0.175` | `(0.0, 0.022, -0.280)` | `Glow_Dial` (charge spin/pulse) |
| `Knife` | 160 KB | N/A | N/A | N/A | `(0.0, 0.0055, -0.190)` | Full melee slash rig (`Camo_Blade`..`Rubber_Handle`) |

### 1.3 Root-Cause Diagnosis of Legacy FPS Arms & Viewmodel Failures
1. **30 MB Texture-Pack Bloat (`fps_arms_rifle.glb` = 18.92 MB, `fps_arms_pistol.glb` = 11.00 MB):** `build_fps_arms.py` called `img.scale(512, 512)` then `img.pack()` without saving/reloading, causing Blender 5.3's glTF exporter to pack 6 raw high-res on-disk JPEGs (`4.94 MB` each!). Proper temp-PNG/JPEG save-reload-pack shrinks the rig **~65x to `< 450 KB`**.
2. **Broken Silhouettes & Glowing Wrist Brick:** Forearms were raw tapered cones (`create_cone`), palms were beveled cubes, diffuse albedo `(0.035, 0.040, 0.044)` crushed straight into `#000000`, and giant emissive cyan/amber plates (`l_watch_screen_c/a`) looked like a floating LEGO sticker.
3. **Broken ADS Sight Alignment:** Legacy `game.rs:2676` hardcoded `ads = Vec3::new(0.0, -0.145, -0.33)` for every gun. Because sights sit at `y = +0.0435..+0.0610` (scaled by `0.84` -> `+0.037..+0.051`), `-0.145` placed the sights **`9.4 cm` below screen center**, making true iron-sight/reflex aiming impossible! Exact optical alignment requires `ads_y = -(sight_y * weapon_scale)`.
4. **Zero Spring Physics or Reload/Melee Kinematics:** Legacy viewmodel used raw unsmoothed `lerp` + a binary `reload_t = 1.0` downward dip with zero mouse-look rotational inertia, zero tactical sprint cant smoothing, zero equip/stow animation, zero magazine motion, and zero melee slash rig.

---

## 2. Bevy 0.15.3 Animation Pipeline & Critical Engine Workaround

### 2.1 Verified Bevy 0.15.3 `bevy_animation` Architecture & Upstream Bug Discovery

Direct inspection of `bevy_animation-0.15.3/src/transition.rs` (lines 120–141) revealed a **critical upstream bug in Bevy 0.15.3**:
```rust
// bevy_animation-0.15.3/src/transition.rs:120-141
let mut remaining_weight = 1.0; // <-- BUG: Declared OUTSIDE the per-entity loop!
for (mut animation_transitions, mut player) in query.iter_mut() {
    for transition in &mut animation_transitions.transitions.iter_mut().rev() {
        ...
        animation.weight = transition.current_weight * remaining_weight;
        remaining_weight -= animation.weight;
    }
    if let Some(main_animation_index) = animation_transitions.main_animation {
        if let Some(ref mut animation) = player.animation_mut(main_animation_index) {
            animation.weight = remaining_weight; // <-- Corrupts every subsequent entity!
        }
    }
}
```
**Impact:** Whenever 2+ characters (4 operators + up to 22 zombies) have `AnimationTransitions` attached and any single entity is mid-transition, `remaining_weight` leaks across loop iterations and drives subsequent characters' animation weights toward `0.0` (freezing them into bind/T-pose!). Furthermore, Bevy's stock `AnimationTransitions` only supports a single `main_animation` slot (cannot independently cross-fade Lower-Body locomotion and Upper-Body weapon stances on the same `AnimationPlayer`) and always calls `player.start()` (rewinding phase to `0.0`, breaking Walk↔Run stride continuity).

### 2.2 Solution: `LayeredAnimTransitions` + Native Bevy 0.15.3 `AnimationGraph` & `AnimationMask`

We build **`LayeredAnimTransitions`** directly atop Bevy 0.15.3's verified, bug-free core primitives (`AnimationPlayer`, `AnimationGraph`, `AnimationMask`, `AnimationTarget`, `AnimationTargetId`):
- **Independent Blend Channels per Entity:**
  - `LayerChannel::Lower` (or `FullBody` for zombies): smooth cross-fade stack with `remaining_weight = 1.0` strictly scoped **inside** each entity & channel!
  - `LayerChannel::Upper`: independent weapon stance / reload / aim / attack channel masked via `AnimationGraph::add_target_to_mask_group` + `add_blend_with_mask`.
  - `LayerChannel::Additive`: optional additive impulse clips routed through `AnimationGraph::add_additive_blend`.
- **Smoothstep / Hermite Blend Curve:** Rather than harsh linear weight drop, fade weights map via `smoothstep(t) = t * t * (3.0 - 2.0 * t)` so transitions accelerate and settle organically.
- **Phase-Synchronized Locomotion Transfers:** When transitioning `Walk <-> Run` (`sync_phase: true`), the new clip inherits normalized gait phase:
  $$\phi = \frac{\text{old.seek\_time()}}{\text{old\_duration}}, \quad \text{new.set\_seek\_time}(\phi \cdot \text{new\_duration})$$
  Left foot stays matched to left foot throughout the cross-fade — **zero scissor-leg glitching**.
- **Clean Expiration:** Clips whose faded weight drops `<= 0.001` are stopped via `player.stop(node)` so `AnimationPlayer` never accumulates dead entries.

### 2.3 Exact Two-Phase Bevy 0.15.3 Schedule Integration

Verified in `bevy_animation-0.15.3/src/lib.rs:1254-1275` and `bevy_app-0.15.3/src/main_schedule.rs:186`:
`bevy::animation::AnimationPlugin` runs `animate_targets` inside **`PostUpdate`**, grouped in `bevy::app::Animation`, strictly **`.before(TransformSystem::TransformPropagate)`**.

Therefore `native/src/animation/mod.rs` (`AnimationPlugin`) registers:

```text
Startup::AttachSubsystems
  └── init_animation_libraries        (builds Soldier/Zombie/Warden AnimationGraphs + loads FPS arm rig)

Update::FrameSet::Animation           (runs in parallel with RenderFx / Audio / Ui)
  ├── bind_operator_rigs              (binds AnimationPlayer, registers Upper/Lower bone masks, spawns RightHand weapon socket)
  ├── sync_operator_poses_and_weapons (drives Title poses, combat locomotion, stride sync, weapon mesh swaps)
  ├── bind_zombie_rigs                (binds Hazmat/Shambler/Warden AnimationPlayers + caches Spine/Head/Core bone entities)
  ├── drive_zombie_and_warden_anims   (locomotion stride sync, attack lunges, death collapse lifecycle, Warden phase/stomp)
  ├── advance_layered_transitions     (per-entity, per-layer smoothstep cross-fade weight updates on AnimationPlayer)
  └── drive_fps_viewmodel             (144Hz+ critically damped spring stack, ADS, reload stages, melee knife, socket sync)

PostUpdate  [ .after(bevy::app::Animation).before(TransformSystem::TransformPropagate) ]
  ├── apply_operator_procedural_bones (aim-pitch Spine/Head distribution, 3rd-person firing recoil, left-hand grip settle)
  └── apply_zombie_procedural_bones   (directional bullet hit-flinch, headshot whip stagger, death grounding, Warden core pulse)
```

> **Why `PostUpdate` between `Animation` and `TransformPropagate` is essential:** `animate_targets` overwrites bone `Transform`s from clip keyframes every frame. Applying procedural additive rotations *after* `bevy::app::Animation` and *before* `TransformSystem::TransformPropagate` guarantees our aim-pitch, hit-flinch, and recoil offsets are baked cleanly into GPU `GlobalTransform` joint matrices with **zero 1-frame lag** and **zero fighting against the clip evaluator**!

### 2.4 Module File Layout (`native/src/animation/`) & System-Param Discipline

All systems enforce Bevy 0.15.3's `<= 16` parameter cap (bundling queries into `#[derive(SystemParam)]` where needed):
- `native/src/animation/mod.rs` — `AnimationPlugin`, `LayeredAnimTransitions`, `AnimLayer`, `SoldierAnimLibrary`, `ZombieAnimLibrary`, `PostAnimBonePass` set.
- `native/src/animation/springs.rs` — Critically damped 2nd-order `SpringF32`, `SpringVec3`, `SpringQuat` + unit tests (`cargo test`).
- `native/src/animation/character.rs` — Operator rig binding, mask-group registration, Title V-formation stances, locomotion state machine, stride-speed matching, 3rd-person `mixamorig:RightHand` weapon sockets, post-anim spine pitch & recoil.
- `native/src/animation/zombie.rs` — Hazmat/Shambler/Warden rig binding, stride-speed matching, lunge telegraph/attack, directional bullet hit-flinch, headshot stagger, `ZombieDying` collapse & grounded settle, Warden stomp telegraph + reactor core pulse.
- `native/src/animation/viewmodel.rs` — First-person rigged arms + weapon attachment, 9-layer spring-damper kinematics, exact per-weapon ADS sight alignment, multi-stage reload (with live `Magazine` detachment + left-hand animation), mechanical slide/pump cycles, knife slash arc, weapon inspect, `MuzzleSocket` & `EjectionPortSocket` transforms.

---

## 3. True AAA 3rd-Person Operator Animation & Weapon Rigging

### 3.1 Bone Masking & Two-Layer `AnimationGraph` (`soldier_rigged.glb`)

In `bevy_gltf 0.15.3` (`loader.rs:1417-1422`), every bone entity automatically spawns with both `Name` and `AnimationTarget { id: AnimationTargetId, player: Entity }`. When the first `soldier_rigged.glb` binds, we populate two mask groups on the shared `SoldierAnimLibrary.graph` directly from the live `AnimationTarget.id`s (100% immune to path-hashing mismatches!):

- **Mask Group `0` (`MASK_LOWER_BODY`):** `mixamorig:Hips`, `LeftUpLeg`, `LeftLeg`, `LeftFoot`, `LeftToeBase`, `RightUpLeg`, `RightLeg`, `RightFoot`, `RightToeBase`.
- **Mask Group `1` (`MASK_UPPER_BODY`):** `mixamorig:Spine`, `Spine1`, `Spine2`, `Neck`, `Head`, `LeftShoulder`, `LeftArm`, `LeftForeArm`, `LeftHand` (+ all 15 left finger joints), `RightShoulder`, `RightArm`, `RightForeArm`, `RightHand` (+ all 15 right finger joints).

```text
                      ┌─────────────────────────┐
                      │       Graph Root        │ (Blend, mask = 0)
                      └────────────┬────────────┘
             ┌─────────────────────┴─────────────────────┐
             ▼                                           ▼
┌─────────────────────────────┐             ┌─────────────────────────────┐
│    LowerBodyBlendNode       │             │    UpperBodyBlendNode       │
│  mask = 1 << MASK_UPPER (2) │             │  mask = 1 << MASK_LOWER (1) │
│  (animates Hips + Legs ONLY)│             │  (animates Spine+Arms ONLY) │
└──────────────┬──────────────┘             └──────────────┬──────────────┘
               │                                           │
  ┌─────┬──────┼──────┬─────────┐             ┌───────┬────┼──────┬──────────┐
  ▼     ▼      ▼      ▼         ▼             ▼       ▼    ▼      ▼          ▼
Idle  Walk   Run  CrouchIdle CrouchWalk   RifleLow RifleAim TacSprint PistolReady Reload3P
  (plus FullBody unmasked branch under Root for Downed_Bleedout & 4 Title Hero Poses!)
```

*(Note: Setting `mask = 1 << MASK_UPPER` on `LowerBodyBlendNode` **disables** upper-body targets in Bevy 0.15.3's bitmask convention verified at `graph.rs:81-84` — "setting a mask bit to 1 disables the animation targets in that group". Full-body clips like `Downed_Bleedout` and `Title_Pose_*` attach to an unmasked sibling blend node and override both layers cleanly.)*

### 3.2 Blender 5.3 Authoring Pipeline (`assets_pipeline/build_operator_rig.py`)

We keep `soldier_rigged.glb`'s exact Mixamo mesh, visor, PBR textures, and clean lower-body locomotion (`Idle`, `Run`, `Walk`), and author **10 tactical clips** directly onto its armature in Blender 5.3 (preserving original clip indices `0..3` for zero backwards-breakage):

| Clip Index | Clip Name | Duration | Scope | Purpose |
|---:|---|---:|---|---|
| `0` | `Idle` | 1.967s | Lower/Base | Breathing weight-shift idle (Mixamo original) |
| `1` | `Run` | 0.700s | Lower | Full sprint stride (`3.50 m/s` natural speed, Mixamo original) |
| `2` | `TPose` | 0.033s | Ref | Bind reference |
| `3` | `Walk` | 1.033s | Lower | Brisk walk stride (`1.66 m/s` natural speed, Mixamo original) |
| `4` | `Rifle_LowReady` | 2.000s | Upper | Tactical two-handed low-ready rifle cradle across sternum, subtle chest breath |
| `5` | `Rifle_Aim` | 1.600s | Upper | Shouldered combat rifle aim (right hand on grip, stock tucked to right clavicle, left elbow under handguard, fingers curled!) |
| `6` | `Rifle_TacSprint` | 0.700s | Upper | High-cant diagonal tactical sprint carry across chest, synced to 0.700s sprint cycle! |
| `7` | `Pistol_Ready` | 1.800s | Upper | Two-handed tactical Isosceles handgun stance (for `M1911` & `Raygun`) |
| `8` | `Crouch_Idle` | 1.800s | Lower | Knees bent, hips dropped `-0.42m`, athletic combat crouch base |
| `9` | `Crouch_Walk` | 0.900s | Lower | Low tactical crouch-walk stride (`1.35 m/s` natural speed) |
| `10` | `Downed_Bleedout` | 2.200s | FullBody | Collapsed seated on floor propped on left arm, chest heaving, right hand holding sidearm / waving for revive |
| `11` | `Title_Pointman` | 2.400s | FullBody | Alpha (front-center): planted hero stance, rifle at crisp low-ready, slight head scan |
| `12` | `Title_Overwatch` | 2.600s | FullBody | Bravo (left flank): shouldered rifle scanning left sector, subtle weight shift |
| `13` | `Title_Kneel` | 2.500s | FullBody | Charlie (right flank): **one-knee tactical crouch** rifle leveled forward-right (dramatic silhouette height variety!) |
| `14` | `Title_RearGuard` | 2.800s | FullBody | Delta (rear center): elevated ready patrol stance framing Pack-a-Punch behind |

### 3.3 Stride-Speed Synchronization (Zero Foot-Sliding)

Given operator horizontal ground speed $v_h = \sqrt{v_x^2 + v_z^2}$ (and `stamin_up` / `AetherShroud` boosts):
- **State Hysteresis** (prevents rapid chatter at boundary speeds):
  - `Idle -> Walk` at $v_h > 0.35\text{ m/s}$; `Walk -> Idle` at $v_h < 0.20\text{ m/s}$ (cross-fade `0.16s`).
  - `Walk -> Run` at $v_h > 4.25\text{ m/s}$; `Run -> Walk` at $v_h < 3.65\text{ m/s}$ (phase-matched cross-fade `0.18s`).
  - `Standing <-> Crouch` on `op.is_crouching || op.is_sliding` (cross-fade `0.14s`).
  - `Any -> Downed` on `op.is_downed` (cross-fade `0.25s`).
- **Exact Velocity-Matched Playback Rate:**
  $$\text{rate}_{\text{walk}} = \text{clamp}\!\left(\frac{v_h}{1.66},\; 0.65,\; 2.40\right), \quad \text{rate}_{\text{run}} = \text{clamp}\!\left(\frac{v_h}{3.50},\; 0.85,\; 2.25\right), \quad \text{rate}_{\text{crouch}} = \text{clamp}\!\left(\frac{v_h}{1.35},\; 0.60,\; 1.85\right)$$
  - At base walk (`5.25 m/s`): operator runs `Run` clip at `5.25 / 3.50 = 1.50x` (crisp athletic combat jog, zero glide!).
  - At full sprint (`7.88 m/s`): operator runs `Run` clip at `7.88 / 3.50 = 2.25x` (aggressive sprint stride!).
  - At ADS strafe (`3.41 m/s`): operator runs `Walk` clip at `3.41 / 1.66 = 2.05x` (steady tactical stalk!).
- **Phase Desync on Spawn:** Each operator `idx` initializes `Idle` / `Title_*` seek time offset by `idx as f32 * 0.57` seconds so the 4 squadmates NEVER breathe or sway in robotic lockstep!
- **Eliminate Legacy Fake Vertical Bob:** Remove legacy `game.rs:2465` (`let bob = (op.bob_phase.sin().abs()) * 0.045;`) on `OperatorBody` — the skeletal `Hips` track already supplies true vertical stride arc; adding fake sine hop lifted boots off the floor!

### 3.4 Real 3rd-Person Weapon Bone-Socket Attachment

**Coordinate & Scale Proof (from GLB inspection):**
- `soldier_rigged.glb` root `[0] "Character"` has scale `[0.01, 0.01, 0.01]`. Every bone underneath has local scale `[1, 1, 1]`.
- Therefore, an entity spawned as a child of the **`mixamorig:RightHand`** bone entity inherits cumulative scale `0.01`!
- We attach an intermediate **`OperatorWeaponSocket { op_idx, mounted_weapon: Option<WeaponId> }`** entity directly as a child of `mixamorig:RightHand` with:
  - **`scale = Vec3::splat(100.0 * weapon_3p_scale)`** (restoring exact true-meter world dimensions, with `weapon_3p_scale = 1.12` for rifles and `1.08` for pistols so silhouettes read crisply at 5–25m combat distances!).
  - **Local Grip Alignment Transform:** In `mixamorig:RightHand` bone space (verified in `measure_rigs.py`), `+Y` runs down the palm toward the fingertips, `+X` points across the thumb/back-of-hand, and `-Z` exits the radial index side. Every weapon GLB has its grip behind `(0, -0.055, +0.065)` and barrel along `-Z`. We author an exact `WeaponSocket3P` bone/empty (`WeaponSocket_R`) inside `build_operator_rig.py` visually verified in Blender 5.3 studio renders (with rifle trigger-grip locked inside the right palm and handguard resting inside `mixamorig:LeftHand`!) plus per-weapon fine-tune offsets in Rust:

| Weapon Class | `3P Scale` (before `×100`) | Grip Anchor Offset (weapon local -> palm center) | Upper-Body Stance Clip | Title Lobby Assignment |
|---|---:|---|---|---|
| `M14` | `1.12` | `(0.0, +0.045, -0.068)` | `Rifle_Aim` / `Rifle_LowReady` | **ALPHA** (Pointman) |
| `STG-44` | `1.12` | `(0.0, +0.042, -0.055)` | `Rifle_Aim` / `Rifle_LowReady` | **BRAVO** (Overwatch) |
| `Galil` | `1.12` | `(0.0, +0.040, -0.058)` | `Rifle_Aim` / `Rifle_LowReady` | **CHARLIE** (Kneel) |
| `Stakeout` | `1.14` | `(0.0, +0.042, -0.075)` | `Rifle_Aim` / `Rifle_LowReady` | **DELTA** (Rear Guard) |
| `AK-74u` / `MP40` | `1.10` | `(0.0, +0.040, -0.052)` | `Rifle_Aim` / `Rifle_LowReady` | Combat Wall-Buy |
| `M1911` / `Raygun` | `1.10` | `(0.0, +0.048, -0.048)` | `Pistol_Ready` | Starting / Wonder |

- **Live Combat Switching:** Whenever `op.cur_weapon().id != socket.mounted_weapon` (or during `GameMode::Title` using the 4 signature lobby rifles above), `sync_operator_poses_and_weapons` despawns the old child weapon `SceneRoot` and mounts the new `spec.glb_path` inside `OperatorWeaponSocket` — zero floating guns, instant visual loadout readability across all 4 operators!
- **Hero-Close Title Framing Coordination:** We stage the 4 armed operators in an asymmetric CoD Black Ops V-wedge on the Central Atrium Bridge (`Alpha: (0.0, 0.0, 4.75)` standing pointman, `Bravo: (-1.35, 0.0, 3.65)` overwatch left, `Charlie: (1.28, 0.0, 3.80)` **one-knee tactical crouch** right, `Delta: (-0.15, 0.0, 2.25)` rear guard) and request `@architect` bring the Title hero camera to `z ≈ 7.2..7.6, y ≈ 1.48` looking at `(0.0, 1.18, 3.1)` so the armed squad fills ~60% of the vertical frame with crisp rifles, visors, and rim highlights!

### 3.5 Post-`Animation` Procedural Upper-Body Aiming & Recoil (`PostAnimBonePass`)

Running in `PostUpdate` (`.after(bevy::app::Animation).before(TransformSystem::TransformPropagate)`):
1. **3D Multi-Floor Aim Pitch Tracking:** Because Facility Lazarus has 3 vertical floors (`-4.2m`, `0.0m`, `+4.2m`), operators frequently shoot upstairs or downstairs. We distribute clamped `op.pitch.clamp(-0.65, 0.65)` smoothly across the upper spine chain via local X-axis post-multiplication:
   - `mixamorig:Spine`: `20%` · `mixamorig:Spine1`: `25%` · `mixamorig:Spine2`: `30%` · `mixamorig:Head`: `25%`
2. **3rd-Person Firing Kick:** On `WeaponFireEvent { operator_idx, .. }`, inject an angular impulse into `OperatorProceduralState.recoil_kick` (critically damped `SpringF32`, half-life `0.06s`) applied to `mixamorig:Spine2` (`-0.08 rad` back) and `mixamorig:RightArm` (`+0.12 rad` muzzle lift) so spectators and co-op players visibly SEE teammates' rifles buck when firing!

---

## 4. Zombie & Lazarus Warden Boss Animation Pipeline

### 4.1 Multi-Clip Authoring Pipeline (`assets_pipeline/build_zombie_anims.py`)

Operating directly on the existing repo rigs (`native/assets/models/characters/zombie_hazmat.glb`, `zombie_shambler.glb`, and `native/assets/models/hero/lazarus_warden.glb` — zero external scratch paths!), we expand each rig's embedded animation set in Blender 5.3 while keeping existing textures/skins intact and fixing `lazarus_warden.glb`'s unscaled `*_End` tip bones:

#### A. Bio-Hazmat (`zombie_hazmat.glb` — `Trooper` & `Brute`) and Undead Shambler (`zombie_shambler.glb` — `Sprinter`)
| Clip Index | Clip Name | Duration | Natural Speed | Animation Character |
|---:|---|---:|---:|---|
| `0` | `Walk_Hunched` | 1.35s | `1.95 m/s` | Asymmetric dragging hunched stalk (forward torso pitch `18°`, uneven shoulder drop, dangling clawing forearms — fixes stiff plastic figurine pose!) |
| `1` | `Run_Feral` | 0.72s | `4.10 m/s` | Aggressive hunched lunge-sprint (torso pitch `26°`, arms driving forward reaching for prey — eliminates 6x–10x foot sliding on `Trooper`/`Sprinter`!) |
| `2` | `Attack_Lunge` | 0.80s | In-place | `0.00–0.28s`: right arm rears high + torso twists back (readable telegraph!); `0.28–0.46s`: violent downward claw swipe + forward lunge; `0.46–0.80s`: heavy follow-through recovery |
| `3` | `Hit_Stagger` | 0.45s | In-place | Heavy chest/head knockback recoil + stumbling recovery (triggered on headshot or shotgun/heavy blast!) |
| `4` | `Death_Collapse_Back` | 1.05s | In-place | Knees buckle -> torso pitches backward -> slams flat on back onto `Y = 0` ground plane (zero floating, zero floor clipping!) |
| `5` | `Death_Collapse_Forward` | 0.95s | In-place | Legs fold forward -> crumpled face-down collapse onto `Y = 0` (used on rear hits / headshots for death variety!) |

#### B. The Lazarus Warden Raid Boss (`lazarus_warden.glb`)
| Clip Index | Clip Name | Duration | Natural Speed | Animation Character |
|---:|---|---:|---:|---|
| `0` | `Idle` | 1.958s | `0.00 m/s` | Heavy armored breathing stance |
| `1` | `Run` | 0.667s | `5.49 m/s` | Phase III Overdrive juggernaut charge (stride-matched to `0.785x` at `4.31 m/s`) |
| `2` | `TPose` | 0.033s | Ref | Bind reference |
| `3` | `Walk` | 1.000s | `3.10 m/s` | Phase I/II armored march (stride-matched to `1.18x` at `3.65 m/s`) |
| `4` | `Shockwave_Stomp` | 1.25s | In-place | **`0.00–0.75s` Telegraph:** raises right armored leg high, hunches shoulders & draws twin fists back while reactor chest flares; **`0.75s` Impact:** violent ground stomp (synced to `BossEvent::ShockwaveEmitted`!); **`0.75–1.25s`:** shock-absorption recovery! |
| `5` | `Boss_Melee_Slam` | 0.95s | In-place | Brutal overhead two-arm juggernaut smash (`0.35s` windup, `0.15s` impact, `0.45s` recovery) |
| `6` | `Boss_Phase_Roar` | 1.35s | In-place | Throws arms wide and head back in rage roar upon entering Phase II (`<= 65% HP`) and Phase III (`<= 30% HP`) |
| `7` | `Boss_Death` | 1.85s | In-place | Staggers onto both knees -> reactor core sputters -> massive forward collapse onto floor |

### 4.2 Stride-Speed Matching & Zero Foot-Sliding (Zombies & Warden)
- `Trooper` (`3.35–4.55 m/s`): blends `Walk_Hunched` (`< 2.7 m/s`) <-> `Run_Feral` (`>= 2.7 m/s`, phase-matched `0.22s` cross-fade) with playback speed `clamp(v_h / natural_speed, 0.75, 1.35)`.
- `Brute` (`2.85 m/s`, `1.18x` scale -> effective `Walk_Hunched` natural speed `1.95 * 1.18 = 2.30 m/s`): plays heavy `Walk_Hunched` at `2.85 / 2.30 = 1.24x` (lumbering, weighty, never scurrying!).
- `Sprinter` (`4.65 m/s`): plays `Run_Feral` at `4.65 / 4.10 = 1.13x` (frantic feral sprint, feet planted cleanly!).
- `WardenBoss`: Phase I/II (`3.65 m/s`) -> `Walk` at `3.65 / 3.10 = 1.18x`; Phase III (`4.31 m/s`) -> smooth `0.30s` phase-matched cross-fade into `Run` at `4.31 / 5.49 = 0.785x`!
- **Random Spawn Phase Offset:** Every zombie starts at `(entity.index() * 0.37) % dur` so packs of zombies NEVER march in synchronized choreography.

### 4.3 Layered Procedural Hit-Flinch, Headshot Stagger & Death Collapse

1. **Directional Bullet Hit-Flinch (`PostAnimBonePass`):**
   - Consumes `DamageDealtEvent { target_entity, hit_dir, is_headshot, damage, .. }`.
   - Transforms `hit_dir` into the zombie's local yaw frame: `local_hit = Quat::from_rotation_y(-(z.yaw + PI)) * hit_dir`.
   - Injects a **critically damped 2nd-order angular spring impulse** (`SpringVec3`, half-life `0.075s` for body, `0.095s` for headshot):
     - **Body Hit:** `Spine1` + `Spine2` pitch backward proportional to `local_hit.z` (`max 0.38 rad`), twist in yaw proportional to `local_hit.x` (`max 0.32 rad`), scaled by `0.45x` on `Brute` and `0.18x` on `WardenBoss` (so bosses feel armored and heavy!).
     - **Headshot Impact:** sharp whip-back impulse on `Neck` + `Head` (`+0.55 rad` pitch + random `±0.28 rad` roll/yaw twitch) AND triggers brief `Hit_Stagger` blend (`0.12s` in, `0.25s` out) on non-boss zombies when `damage >= 0.35 * max_hp` or shotgun/melee hit!
2. **Proper Death Fall & Grounded Collapse (`ZombieDying`):**
   - On `KillEvent` / `ZombieDying` insertion (never instant despawn!):
     - Choose `Death_Collapse_Back` if bullet hit front (`local_hit.z < 0.2`) else `Death_Collapse_Forward` (or `Boss_Death` for Warden).
     - Play non-repeating (`RepeatAnimation::Never`) via `LayeredAnimTransitions` with fast `0.10s` blend-in (preventing snap).
     - Corpse rests grounded for `2.2s` (`4.0s` for Warden), then smoothly sinks `-0.9m` over final `0.6s` before `despawn_recursive()` so floor never clutters up and corpses never pop out of thin air!
     - Because `ZombieEntity.alive == false`, `@ai-guardian` excludes dying bodies from TarMAC sensors immediately.
3. **Lazarus Warden Glowing Chest Pulse Sync:**
   - Cache material handle(s) on `WardenReactorCore` and `WardenTankGlow_*` child meshes upon rig bind.
   - Modulate `StandardMaterial.emissive` intensity every frame:
     - Phase I: `6.0 + 2.5 * sin(t * 2π * 1.4)` (deep molten orange-crimson heartbeat)
     - Phase II: `8.5 + 4.0 * sin(t * 2π * 2.8)` (accelerating thermal surge)
     - Phase III: `12.0 + 6.5 * sin(t * 2π * 5.2)` (blinding white-hot crimson overdrive)
     - **Shockwave Stomp Telegraph (`shockwave_telegraph > 0.0`):** ramps smoothly to **`28.0`** peak intensity right at `t = 0.75s` stomp impact, syncing visually with the `Shockwave_Stomp` foot slam and `@render-eng`'s shockwave ring!

---

## 5. True AAA First-Person Viewmodel Kinematics (`springs.rs` + `viewmodel.rs`)

### 5.1 Critically Damped 2nd-Order Analytical Spring-Damper (`springs.rs`)

Why critically damped ($\zeta = 1.0$)? Underdamped springs bounce and ruin aim readability; overdamped springs feel muddy and laggy; **critically damped** springs converge to target in minimum theoretical time with **zero overshoot** and **unconditional frame-rate stability** (identical feel at 60 Hz, 144 Hz, or 360 Hz).

Given half-life $h$ (seconds to decay 50% toward target), damping rate $\omega = \frac{\ln 2}{h}$ (or natural stiffness frequency $\omega_n = \frac{4 \ln 2}{h}$ for critically damped 2nd-order response $x'' + 2\omega_n x' + \omega_n^2 (x - x_{\text{target}}) = 0$):

$$\begin{aligned}
e &= \exp(-\omega_n \Delta t) \\
\Delta x &= x - x_{\text{target}} \\
\text{temp} &= (v + \omega_n \Delta x)\,\Delta t \\
x_{\text{new}} &= x_{\text{target}} + (\Delta x + \text{temp})\,e \\
v_{\text{new}} &= (v - \omega_n\,\text{temp})\,e
\end{aligned}$$

We implement three exact primitives in `native/src/animation/springs.rs`:
1. **`SpringF32`**: scalar critically damped spring (FOV zoom, ADS blend refinement, slide blowback, bolt punch, knife slash).
2. **`SpringVec3`**: 3D translational spring (weapon position, recoil kickback, landing dip, look sway lag, magazine seat thud).
3. **`SpringQuat`**: tangent-space **exponential-map quaternion spring** (computes shortest-arc rotation error vector $\theta\hat{u} = 2\log(q_{\text{target}}^{-1} q)$ in $\mathfrak{so}(3)$, advances critically damped `Vec3` angular velocity, and integrates $q_{\text{new}} = q_{\text{target}} \cdot \exp(\frac{1}{2}\vec{\phi}_{\text{new}})$) — **zero gimbal lock** even during 45° tactical sprint cants + 60° reload rolls + melee knife arcs!

### 5.2 The 9-Layer Viewmodel Kinematic Composition Stack (CoD MWIII / BO6 / Titanfall 2)

Every render frame in `Update::FrameSet::Animation`, `ViewmodelRigState` evaluates 9 additive/blended layers and writes the final local `Transform` on `ViewmodelRoot` (child of `MainCamera`), plus bone transforms on the rigged FPS arms and moving weapon sub-nodes:

```text
Final Viewmodel Transform (Camera Local Space):
  T_vm = T_base_stance(Hip <-> ADS <-> TacSprint <-> SlideCant)
       + T_idle_breath(Lissajous figure-8, attenuated 85% in ADS)
       + T_loco_bob(Walk/Sprint figure-8 + strafe bank + landing dip spring)
       + T_look_inertia(SpringVec3/SpringQuat driven by HumanInputState.mouse_look_delta)
       + T_recoil_kick(SpringVec3 Z-punch + SpringQuat pitch/yaw/roll impulse)
       + T_reload_pose(5-stage cant/drop/insert/rack timeline + Mag mesh detach)
       + T_equip_stow(draw rise / stow drop curve on WeaponSwitched)
       + T_melee_arc(knife slash diagonal sweep + lunge impulse)
       + T_inspect(tactical receiver inspection tilt)
```

#### Layer Specifications & Tuned Constants

1. **Base Stance & Exact Optical ADS Alignment (`SpringF32` half-life `0.045s`):**
   - `ads_t = smoothstep(op.ads_blend)` drives both position (`hip_pos.lerp(ads_pos, ads_t)`) and rotation (`hip_rot.slerp(Quat::IDENTITY, ads_t)`).
   - **Exact Sight Alignment Formula:** For every weapon with measured sight height $y_{\text{sight}}$ and viewmodel scale $s$:
     $$\text{ads\_pos} = \bigl(\,0.0,\; -(y_{\text{sight}} \cdot s),\; z_{\text{ads}}\,\bigr)$$
     This places the iron-sight post / reflex glowing reticle **dead-center at screen `(0.0, 0.0)`** with **zero parallax offset**!
   - **ADS FOV Coupling:** Feeds target FOV delta (`-12°` pistols/SMGs, `-16°` rifles, `-18°` M14 DMR) to `PlayerMovementState.fov_offset_deg` / `CameraRigState` and suppresses sway, bob, and idle breath by `78–88%`.

2. **Idle Breathing Figure-8 (Lissajous Curve):**
   - $\Delta x_{\text{idle}} = 0.0022 \sin(1.45 t) \cdot (1 - 0.85\,\text{ads})$
   - $\Delta y_{\text{idle}} = 0.0028 \sin(2.90 t + 0.4) \cdot (1 - 0.85\,\text{ads})$
   - $\Delta\text{roll}_{\text{idle}} = 0.005 \cos(1.45 t) \cdot (1 - 0.85\,\text{ads})$

3. **Locomotion Figure-8 Bob, Strafe Banking & Landing Dip:**
   - Horizontal stride phase $\phi = \text{op.bob\_phase}$ (driven by real ground velocity):
     - $\Delta x_{\text{bob}} = \cos(\phi \cdot 0.5) \cdot A_x$ ($A_x = 0.014\text{m}$ walk, $0.024\text{m}$ sprint, attenuated `82%` in ADS)
     - $\Delta y_{\text{bob}} = -\lvert\sin(\phi \cdot 0.5)\rvert \cdot A_y$ (crisp heel-strike downward dip at every footfall, $A_y = 0.012\text{m}$ walk, $0.022\text{m}$ sprint!)
     - $\Delta\text{roll}_{\text{bob}} = \cos(\phi \cdot 0.5) \cdot 0.022$ + strafe counter-roll (`-strafe * 0.048 rad` hip, `-strafe * 0.012 rad` ADS).
   - **Landing Dip Impulse:** On `MovementEvent::Land { impact_speed, .. }`, injects downward velocity impulse `-clamp(impact_speed * 0.085, 0.05, 0.45)` into `landing_spring` (half-life `0.065s`) + subtle downward pitch dip (`-0.06 rad`) so jumping off the Upper Catwalk feels genuinely heavy!
   - **Tactical Slide Cant:** While `op.is_sliding`, weapon cants diagonally inward (`+22° roll`, `-8° yaw`, `(-0.04, -0.04, +0.02)` pos) for authentic MWIII / Apex slide-shooting!

4. **Mouse-Look Rotational & Translational Inertia Lag:**
   - Consumes raw `HumanInputState.mouse_look_delta` (`Vec2` pixels/frame) into target lag offsets:
     - Translational lag (`SpringVec3`, half-life `0.055s` hip / `0.025s` ADS): `target_x = clamp(-dx * 0.00055, -0.032, 0.032)`, `target_y = clamp(dy * 0.00042, -0.024, 0.024)`.
     - Rotational lag (`SpringQuat`, half-life `0.050s` hip / `0.022s` ADS): `yaw = clamp(-dx * 0.0018, -0.10, 0.10)`, `pitch = clamp(dy * 0.0014, -0.08, 0.08)`, `roll = clamp(-dx * 0.0024, -0.14, 0.14)`.
   - All lag scales by `1.0 - 0.72 * ads_t` so snapping targets in ADS stays razor-locked while hipfire carries tangible steel weight!

5. **Angled Tactical Sprint Pose (`SpringF32` half-life `0.060s`):**
   - Active when `op.is_sprinting && !op.is_sliding && op.reload_timer <= 0.0 && op.ads_blend < 0.15`.
   - Rifles/SMGs cant diagonally across the chest (`pos_off = (-0.065, -0.045, +0.035)`, `rot_euler_yxz = (+0.52 rad yaw, -0.22 rad pitch, -0.34 rad roll)` — classic CoD MWIII angled high-ready sprint!).
   - Pistols tuck cleanly to compact close-retention (`pos_off = (-0.04, -0.06, +0.04)`, `rot = (+0.28, -0.36, -0.18)`).

6. **Recoil Kickback, Z-Axis Bolt Punch & Mechanical Part Animation:**
   - On `WeaponFireEvent { is_observed_pov: true, .. }`:
     - Injects immediate **velocity impulse** into `recoil_pos_spring` (`+Z` backward bolt punch `0.42–1.15 m/s` scaled by weapon caliber + slight `+Y` vertical pop) and `recoil_rot_spring` (`+pitch` muzzle climb `2.2–5.5 rad/s`, randomized `±roll` receiver torque `1.4–3.2 rad/s`, micro `±yaw` horizontal chatter).
     - Half-life `0.038s` (snappy rifles/SMGs) to `0.055s` (heavy Stakeout/M14) -> violent instant kick followed by dead-crisp settle back onto target with zero rubbery wobble!
   - **Live Sub-Node Moving Parts** (queried by GLB child `Name` when weapon mounts):
     - **`M1911` (`Camo_Slide`):** snaps back `+0.042m` along `+Z` over `0.025s`, recovers over `0.055s` (locks open at `+0.038m` when `mag_ammo == 0` until reload bolt-rack!).
     - **`Stakeout` (`Wood_Pump` + Left Hand):** `0.14s` after blast, pumps backward `+0.095m` along `+Z` (`0.13s`) and slams forward (`0.11s`) with a micro Z-jolt — left arm rig tracks `Wood_Pump` in lockstep!
     - **`Raygun` (`Glow_Dial`):** spins and surges emissive briefly on each plasma discharge.

7. **5-Stage Procedural Reload Sequence (with Real `Magazine` Mesh & Left-Hand Animation!):**
   Driven smoothly by normalized progress $u = 1.0 - \frac{\text{op.reload\_timer}}{\text{op.reload\_duration}}$ (automatically scales cleanly with Speed Cola `0.55x`!) and synchronized with `WeaponStateEvent::ReloadStageReached`:

| Stage | Progress $u$ | Weapon Root Pose (Cant / Pitch / Roll) | `Magazine` Child Node Offset | Rigged Left Arm (`L_Hand`) Motion |
|---|---|---|---|---|
| **1. Tactical Cant** | `0.00..0.16` | Tilts left-up (`roll = +0.48 rad`, `pitch = +0.24`, `yaw = +0.22`) exposing magwell | Seated `(0, 0, 0)` | Detaches from forend, moves cleanly to magazine base |
| **2. Mag Release & Drop** | `0.16..0.42` | Sharp roll twitch (`+0.56 rad`) + micro dip | Slides smoothly down-out `(0, -0.22, +0.02)` then hides at `u = 0.42` | Pulls empty mag down off-screen bottom-left |
| **3. Fresh Mag Reach** | `0.42..0.58` | Slight anticipation settle (`roll = +0.44 rad`) | Hidden -> reappears at `(0, -0.24, +0.02)` at `u = 0.56` | Sweeps back up from chest pouch holding fresh mag |
| **4. Mag Slam Seat** | `0.58..0.78` | Crisp upward seating thud (`+0.018m Y` impulse + `-0.08 rad` pitch bump at `u = 0.74`!) | Drives straight up into magwell `(0, 0, 0)` with firm spring stop | Slaps magazine firmly home (`L_Hand` impact settle) |
| **5. Bolt / Slide Rack** | `0.78..1.00` | Cants slightly right (`roll = -0.18 rad`), snaps backward `+0.022m Z` at `u = 0.86`, returns cleanly to ready (`0.0`) | Locked `(0, 0, 0)` (releases `M1911` `Camo_Slide`!) | Reaches to charging handle / slide, racks back, returns cleanly to forend C-clamp! |

   *(For `Stakeout` tube shotgun: stage 2–4 cycles shell-insert pulses into the loading port, and stage 5 cycles `Wood_Pump`! If the player sprints/switches/melees mid-reload, `reload_timer` resets to `0` and all springs smoothly blend back to ready in `0.06s` — Titanfall 2 grade responsiveness!)*

8. **Weapon Equip / Draw & Stow Transitions (`WeaponStateEvent::WeaponSwitched`):**
   - `equip_timer` (`0.38s` pistols, `0.46s` rifles): Weapon rises from `(-0.04, -0.28, +0.08)` with pitch `-0.68 rad`, roll `-0.35 rad` via smooth ease-out-back settle into ready pose (with a crisp `+0.015m` settle click at `80%`).

9. **Tactical Melee Knife Slash Arc (`[V]` -> `WeaponStateEvent::MeleeSlash`, duration `0.44s`):**
   - `0.00–0.09s`: Primary weapon drops cleanly out of frame (`-0.28m Y`); `knife.glb` activates on `KnifeSocket` at upper-right ready (`(+0.26, +0.08, -0.26)`, blade canted inward).
   - `0.09–0.23s`: Explosive diagonal slash sweep upper-right `(+0.26, +0.08, -0.26)` -> center-lunge `(0.0, -0.02, -0.44)` -> lower-left `(-0.28, -0.18, -0.28)` with `135°` wrist roll + subtle camera yaw/roll punch (`+0.06 rad`) synced to hit impact frame (`t = 0.15s`).
   - `0.23–0.44s`: Knife sweeps cleanly off bottom-left while primary weapon rises back to hipfire via spring return.

10. **Tactical Weapon Inspect (`[I]` / `WeaponStateEvent::WeaponInspect`, duration `2.4s`):**
    - Smoothly cants weapon `42°` sideways across center-left displaying receiver, optic, and Pack-a-Punch Aether camo shimmer, briefly tilts to opposite profile, then returns smoothly (instantly cancelled by firing, ADS, sprinting, or reloading!).

### 5.3 Per-Weapon Measured Viewmodel Tuning Table

All ADS `Y` values are computed directly from Section 1.2's measured GLB sight coordinates (`ads_y = -(sight_y * vm_scale)`):

| Weapon | `vm_scale` | `hip_pos` (`x, y, z`) | Exact `ads_pos` (`x, y, z`) | `ads_fov_delta` | `recoil_z` / `pitch` / `roll` | `MuzzleSocket` (local) | `EjectionPortSocket` (local) | Grip Rig Mode |
|---|---:|---|---|---:|---|---|---|---|
| `M1911` | `0.86` | `(0.17, -0.155, -0.34)` | `(0.0, -0.0374, -0.25)` | `-10°` | `0.035 / 0.14 / 0.06` | `(0, 0.023, -0.180)` | `(0.014, 0.028, -0.035)` | Two-Hand Isosceles |
| `M14` | `0.86` | `(0.19, -0.165, -0.39)` | `(0.0, -0.0421, -0.28)` | `-18°` | `0.055 / 0.18 / 0.08` | `(0, 0.022, -0.540)` | `(0.020, 0.030, -0.020)` | Rifle C-Clamp |
| `MP40` | `0.86` | `(0.18, -0.160, -0.37)` | `(0.0, -0.0417, -0.27)` | `-12°` | `0.028 / 0.09 / 0.05` | `(0, 0.022, -0.440)` | `(0.018, 0.026, -0.060)` | Magwell Grip |
| `AK-74u` | `0.86` | `(0.18, -0.160, -0.37)` | `(0.0, -0.0417, -0.27)` | `-13°` | `0.034 / 0.11 / 0.06` | `(0, 0.018, -0.380)` | `(0.020, 0.028, -0.030)` | Compact C-Clamp |
| `STG-44` | `0.86` | `(0.19, -0.165, -0.39)` | `(0.0, -0.0439, -0.28)` | `-15°` | `0.036 / 0.11 / 0.06` | `(0, 0.015, -0.510)` | `(0.020, 0.026, -0.040)` | Rifle C-Clamp |
| `Galil` | `0.86` | `(0.19, -0.165, -0.38)` | `(0.0, -0.0525, -0.24)` | `-15°` | `0.032 / 0.10 / 0.05` | `(0, 0.019, -0.520)` | `(0.022, 0.028, -0.025)` | Reflex C-Clamp |
| `Stakeout` | `0.86` | `(0.19, -0.168, -0.40)` | `(0.0, -0.0397, -0.29)` | `-11°` | `0.085 / 0.28 / 0.12` | `(0, 0.026, -0.500)` | `(0.020, 0.026, -0.020)` | Pump Forend |
| `Raygun` | `0.86` | `(0.17, -0.155, -0.35)` | `(0.0, -0.0516, -0.26)` | `-11°` | `0.038 / 0.13 / 0.05` | `(0, 0.022, -0.280)` | `(0.0, 0.0, 0.0)` (Energy) | Two-Hand Isosceles |

*(All `MuzzleSocket` and `EjectionPortSocket` transforms are children of the scaled weapon node so they automatically track recoil, sprint cant, sway, and ADS — `@render-eng` reads their `GlobalTransform` for dead-accurate muzzle flash cones, tracers, gunsmoke, and ejecting brass casings!)*

---

## 6. Upgraded Anatomically Convincing FPS Arms Rig (`assets_pipeline/build_fps_arms.py`)

Directly resolving every critique in `@visual-critic` `#11`:

1. **KILL the Glowing Cyan/Amber Wrist Box:** Completely remove `l_watch_screen_c` and `l_watch_screen_a` glowing rectangles. Replace with a sleek, subtle, **non-emissive matte-black anodized wrist cuff & ballistic nylon watch strap** (zero bright stickers stealing focus from the rifle or sight picture!).
2. **Anatomically Sculpted Multi-Segment Geometry (Zero Raw Cones/Cubes):**
   - **Forearms (`L_ForeArm`, `R_ForeArm`):** Built via multi-ring lofted anatomical cross-sections (`10` longitudinal rings × `20` radial segments) capturing true **ulna/radius taper**, wider muscular brachioradialis toward the elbow, narrow oval wrist joint, and sculpted **combat-shirt rolled sleeve cuff & cloth crease folds** (subdivided smooth shading + normal map).
   - **Hands & Articulated 3-Phalanx Fingers:** Sculpted anatomical palms with curved thenar thumb pad, beveled **molded carbon-kevlar knuckle armor** conforming smoothly over the dorsal hand, and **3-segment articulated fingers (`MCP -> PIP -> DIP`)** naturally curling around the pistol grip, trigger guard, and rifle handguard!
   - **Right Hand Visible & Grounded:** Positioned crisply wrapping the pistol grip/stock tang with right index finger resting cleanly along the trigger guard/trigger and right thumb seated naturally on the left tang — visible during hipfire, canted sprint, recoil, reload, and inspect!
   - **Sightline Clearance Rule (Hard Constraint):** Every vertex of the left thumb, left knuckle guard, and sleeve cuff is strictly constrained to **`y <= +0.022` in weapon local space** (at least `2.0 cm` below the lowest iron-sight aperture at `y = +0.0435`) so hands **NEVER** obscure ADS iron sights or the Galil reflex optic!
3. **Readable Dark-Tactical PBR Palette (Fixes `#000000` Void Crush):**
   - Ballistic Ripstop Combat Sleeve: tinted charcoal-olive `(0.13, 0.145, 0.15)`, `metallic = 0.02`, `roughness = 0.88`, `normal_strength = 0.75` (catches cool rim lights & fabric folds crisply without plastic sheen!).
   - Mechanix-Style Tactical Gloves: matte slate-charcoal `(0.095, 0.105, 0.115)`, `metallic = 0.05`, `roughness = 0.74`.
   - Molded Carbon Knuckle & Cuff Hardware: satin gunmetal `(0.18, 0.20, 0.23)`, `metallic = 0.45`, `roughness = 0.44`.
   - Tan/Coyote Nylon Cuff Velcro Strap: desaturated military tan `(0.24, 0.21, 0.16)`, `metallic = 0.02`, `roughness = 0.85` (provides subtle micro-contrast accent without glowing!).
4. **Articulated Bone Rig (`fps_arms_rifle.glb` & `fps_arms_pistol.glb`):**
   - Exported with a lightweight 4-bone articulated hierarchy (`VM_Root`, `L_Arm_Pivot`, `R_Arm_Pivot`, `Knife_Pivot`) so `viewmodel.rs` can independently move the **Left Arm** during reload mag-drop/insert/bolt-rack and shotgun `Wood_Pump` cycling, and drive the **Right Arm** independently during the knife slash arc — zero robotic glued-together arm statues!
5. **85x File-Size Optimization (Disk Discipline):**
   - Properly downscale textures to `512×512`, flush through temp JPEG (`quality = 82`) -> `img.reload()` -> `img.pack()` (deleting temp files immediately), sharing 1 single texture set across materials. Target size: **`<= 300 KB` per `.glb`** (down from `29.9 MB` combined!).

---

## 7. Interface Alignment & Reconciliation Notes for Peers

### For `@architect` (Minor Additions Before Locking M0)
Our design plugs 100% cleanly into `docs/aaa_overhaul/00_architecture.md`. Only 4 tiny contract confirmations needed:
1. **`PostUpdate` Bone Pass:** `AnimationPlugin` schedules `PostAnimBonePass` in `PostUpdate.after(bevy::app::Animation).before(TransformSystem::TransformPropagate)` — zero conflict with `CorePlugin`.
2. **`HumanInputState.mouse_look_delta`:** Please overwrite (set to current frame delta, or zero when idle) in `BeforeFixedMainLoop` every render frame so `Update::FrameSet::Animation` receives exact 1-frame mouse velocity for viewmodel inertia springs without double-reading across frames.
3. **Hero-Close Title Camera (`core::camera.rs`):** Bring the Title Atrium hero camera closer to our staggered V-formation (`cx = sin(t)*1.4`, `cz = 7.35 + cos(t)*0.35`, `cy = 1.46`, `look_at(0.0, 1.18, 3.2)`) so the 4 newly armed operators (including Charlie in one-knee crouch!) read as crisp AAA lobby heroes instead of tiny distant figurines.
4. **Warden Stomp Telegraph Cadence (`combat::zombies.rs` / `@combat-eng`):** Please emit `BossEvent::ShockwaveTelegraph { entity, origin }` and count `z.shockwave_telegraph` down for **`0.75s`** BEFORE spawning the shockwave ring (`BossEvent::ShockwaveEmitted`) so the Warden's raised-leg stomp pose peaks on the exact frame the shockwave erupts!

### For `@render-eng`
- `animation::viewmodel` spawns and maintains `MuzzleSocket` and `EjectionPortSocket` at each weapon's exact measured GLB coordinates (replacing legacy hardcoded `(0, 0.015, -0.48)`). Read `GlobalTransform` on those markers for muzzle flash cones, tracers, gunsmoke, and brass casings!
- Please ensure `core::world` / `render_fx` does **not** overwrite emissive on `WardenReactorCore` or `WardenTankGlow_*` if `animation::zombie` pulses them — or let `render_fx` drive the shader while `animation::zombie` exposes `WardenPulseIntensity` (we can sync trivially in M2).

### For `@build-verifier`
- Zero use of Bevy 0.15.3's buggy `AnimationTransitions` component (avoiding `bevy_animation-0.15.3/src/transition.rs:120` multi-entity weight corruption).
- Zero new crates added to `Cargo.toml`; zero `<= 16` system-param violations; zero `<= 15` bundle violations.
- Disk footprint actually **decreases by ~29 MB** once `build_fps_arms.py` replaces the bloated 30 MB legacy arm GLBs!

---

## 8. Phase 2 Implementation Plan & M2 Verification Gate

1. **Step 2.1 — Blender Asset Pipeline Upgrades:**
   - Rebuild `assets_pipeline/build_fps_arms.py` -> export anatomical articulated `fps_arms_rifle.glb` & `fps_arms_pistol.glb` (`< 450 KB` total) + render studio previews (hip + ADS sight-picture verification).
   - Author `assets_pipeline/build_operator_rig.py` -> add tactical rifle/pistol/crouch/downed/Title clips + `WeaponSocket_R` onto `soldier_rigged.glb` + studio preview verify all 4 armed operators.
   - Author `assets_pipeline/build_zombie_anims.py` -> add hunched walk/run, attack lunge, hit stagger, front/back death collapse onto `zombie_hazmat.glb` & `zombie_shambler.glb`, plus `Shockwave_Stomp`, `Boss_Melee_Slam`, `Boss_Phase_Roar`, `Boss_Death` onto `lazarus_warden.glb` (cleaning bloated tip bones).
2. **Step 2.2 — Core Spring Math (`native/src/animation/springs.rs`):**
   - Implement `SpringF32`, `SpringVec3`, `SpringQuat` + deterministic unit tests verifying critical damping (zero overshoot, frame-rate invariance between `dt=1/60` and `dt=1/240`, exponential-map shortest-arc convergence).
3. **Step 2.3 — Multi-Layer Blender & 3rd-Person Character System (`mod.rs`, `character.rs`):**
   - Implement `LayeredAnimTransitions`, dynamic `AnimationTarget` Upper/Lower mask registration, velocity stride-speed matching, phase-matched Walk↔Run transfers, `mixamorig:RightHand` weapon socket mounting (`×100` scale compensation), Title V-formation staging, and `PostAnimBonePass` spine pitch + firing recoil.
4. **Step 2.4 — Zombie & Warden Boss Animation (`zombie.rs`):**
   - Implement stride-matched hunched gait/sprint, attack lunge, `PostAnimBonePass` directional bullet hit-flinch & headshot stagger, grounded `ZombieDying` collapse lifecycle, and Warden stomp/Phase III/reactor pulse sync.
5. **Step 2.5 — AAA First-Person Viewmodel Rig (`viewmodel.rs`):**
   - Implement full 9-layer spring-damper stack, exact per-weapon measured ADS alignment, 5-stage procedural reload (with live `Magazine` node detach + left-arm motion), `M1911` slide blowback, `Stakeout` pump action, melee knife slash arc, weapon inspect, and exact `MuzzleSocket`/`EjectionPortSocket` transforms.
6. **Step 2.6 — M2 Verification Gate:**
   - `@build-verifier`: `cargo check --all-targets && cargo test && cargo build` (0 errors, 0 new warnings) + `verify_rust_parity.py < 1e-5`.
   - `@visual-critic`: Live Vulkan `--capture-proof` check confirming armed operators on Title & combat (`bevy_01..04`), convincing gloved FPS hands with zero wrist glow-box, razor-clean ADS sight picture, Warden stomp/silhouette separation, and zero foot-sliding/T-posing!
