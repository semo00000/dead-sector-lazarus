# DEAD SECTOR: Project Lazarus — Ground-Up AAA ECS Architecture Specification

**Document:** `docs/aaa_overhaul/00_architecture.md`  
**Owner:** `@architect` (Lead Systems Architect)  
**Target Stack:** Standalone Rust (Edition 2021) + **Bevy 0.15.3** (Vulkan Deferred PBR on RTX 5060 Ti)  
**Hard Constraints:**
- Preserve **100% pure-neural `GEN 550 v5 ADAPTABLE TarMAC`** (`native/assets/ai/champion_v5.json`, 539,728 params, 168-dim multi-floor sensors, exact 20 Hz `AI_DECISION_DT = 0.05`s) with `< 1e-5` PyTorch parity (`gpu_trainer/verify_rust_parity.py` & `--parity-check`).
- Preserve zero-friction Windows Explorer double-click launch from `native/target/debug/dead-sector-lazarus.exe` via `core::assets::resolve_assets_dir()`.
- Zero file-ownership overlap across all builders; zero circular module dependencies; `cargo check --all-targets && cargo test` green at every milestone.
- Disk discipline (~25 GB free): zero multi-GB downloads; procedural/lightweight assets only.
- Strict Bevy 0.15.3 technical limits: `<= 16` parameters per system (group via `#[derive(SystemParam)]`), `<= 15` components per tuple Bundle, `PickingBehavior::IGNORE` on all non-interactive full-screen UI overlays, `Msaa::Off` for deferred PBR + SSR + TAA + SSAO.

---

## 1. Monolith Audit (`native/src/` Pre-Overhaul)

| File | Lines | Structural Failure Modes Eliminated by Overhaul |
|---|---:|---|
| `native/src/game.rs` | 2,903 | God module mixing scene boot, lighting, deferred camera stack, 20 Hz TarMAC AI, 1,023-line `step_simulation`, movement, hitscan/recoil, interactions, waves, zombie AI, Boss phases, `AnimationPlayer` hard-snapping (`stop_all()`), first-person viewmodel rigging, VFX, and proof capture. |
| `native/src/hud.rs` | 1,921 | Directly imports `crate::game::*`, mutates `GameWorldState` + `FacilityMap` + despawns `ZombieEntity` inside title button handlers; 10+ chained `Without<...>` filters per system hitting the 16-param Bevy cap; missing `ESC` Pause/Settings menu, SDF damage arcs, perk badges, and reload arcs. |
| `native/src/render_fx.rs` | 532 | Split-brain ownership with `game.rs` (`setup_scene` owns lights/camera/IBL attachment/muzzle/tracers/sparks/shockwaves while `render_fx.rs` owns `FogVolume`/fans/casings/blood mist/DoF); hard-edged `FogVolume` clipping box; single-mip specular cubemap causing glossy chrome weapons. |
| `native/src/audio.rs` | 164 | Single-layer synthetic WAVs spawned directly via `commands.spawn(AudioPlayer::new(...))` scattered across `game.rs` with zero event decoupling or spatial attenuation. |
| `native/src/weapons.rs` | 263 | Flat `WeaponSpec` lacking recoil recovery curves, horizontal recoil, bloom, ADS alignment/FOV/speed, sprint-to-fire timing, and multi-stage reload cues. |
| `native/src/map.rs` | 524 | Solid 3D multi-floor surface/AABB/raycast/A* engine — **retain intact** to guarantee 100% AI navmesh & collision parity. |
| `native/src/ai/` | 976 | Clean pure-Rust `tarmac.rs` (466L) + `sensors.rs` (508L) — **retain math 100% untouched**; wrap runtime 20 Hz execution into `ai::plugin::NeuralAiPlugin` so no other module reaches into AI internals. |

---

## 2. Zero-Overlap Module & File Ownership Matrix

```text
native/src/
├── main.rs                    # [@architect]  App bootstrap, CLI (--parity-check), Plugin registration
├── map.rs                     # [@architect]  3D multi-floor map collision/LoS/A* (AI parity locked)
├── weapons.rs                 # [@combat-eng] WeaponId, WeaponSpec (AAA recoil/ADS/reload), WeaponSlot
├── audio.rs                   # [@combat-eng] AudioPlugin + multi-layered procedural SoundBank (Event-driven)
├── core/                      # [@architect]  Shared ECS contract ONLY (zero domain implementation)
│   ├── mod.rs                 #               CorePlugin, StartupSet, SimSet, FrameSet, lifecycle & hotkeys
│   ├── assets.rs              #               resolve_assets_dir() (Explorer double-click safe)
│   ├── state.rs               #               GameMode, MatchSettings, GameWorldState, OperatorState,
│   │                          #               PlayerMovementState, CameraRigState, HumanInputState,
│   │                          #               TitleUiState, AiTelemetry
│   ├── events.rs              #               All typed inter-module ECS Events (17 events)
│   ├── components.rs          #               Shared entity markers & socket components
│   ├── world.rs               #               Map/prop/hero/door/operator/base-camera spawning
│   ├── camera.rs              #               144Hz+ FPS eye-spring, FOV, recoil/trauma, Title & Tac-Cam
│   └── proof_capture.rs       #               --capture-proof automated Vulkan screenshot state machine
├── ai/                        # [@ai-guardian] PURE NEURAL GEN 550 v5 TarMAC (< 1e-5 parity!)
│   ├── mod.rs                 #               exports tarmac, sensors, plugin::NeuralAiPlugin
│   ├── tarmac.rs              #               UNTOUCHED neural forward pass (539,728 params)
│   ├── sensors.rs             #               UNTOUCHED 168-dim multi-floor egocentric sensors
│   └── plugin.rs              #               NeuralAiPlugin (20 Hz FixedUpdate inference + AiTelemetry)
├── combat/                    # [@combat-eng] CombatPlugin (60 Hz FixedUpdate simulation)
│   ├── mod.rs                 #               Plugin registration into SimSet
│   ├── movement.rs            #               Human AAA movement (coyote/buffer/stairs/slide-cancel) vs
│   │                          #               exact AI kinematics parity branch
│   ├── weapons_sim.rs         #               Gunplay, recoil/recovery, bloom, ballistics, melee, reload stages
│   ├── explosives.rs          #               Grenades, Energy Mine, Ring of Fire, Healing Aura, Aether Shroud
│   ├── interact.rs            #               [F] prompts & transactions (Revive/Power/Relays/Doors/PaP/Perks/Wallbuys)
│   ├── waves.rs               #               Round progression, wave spawner, SpawnZombieRequest handler
│   └── zombies.rs             #               3D multi-floor zombie navigation, attacks, 3-phase Lazarus Warden
├── animation/                 # [@anim-eng]   AnimationPlugin (Update::FrameSet::Animation)
│   ├── mod.rs                 #               Plugin registration & Asset libraries
│   ├── springs.rs             #               Critically-damped 2nd-order scalar/Vec3/Quat springs
│   ├── character.rs           #               3rd-person AnimationTransitions, stride speed sync, bone-socket weapons
│   ├── viewmodel.rs           #               1st-person CoD/Titanfall viewmodel kinematics, ADS, multi-stage reload, melee
│   └── zombie.rs              #               Zombie gait/lunge/hit-flinch/death-collapse + Warden boss animations
├── render_fx.rs               # [@render-eng] RenderFxPlugin (and optional native/src/rendering/* submodules)
│   └── (rendering/*.rs opt.)  #               Deferred PBR camera FX, multi-mip HDR IBL, 3-tier lighting,
│                              #               FogVolume/god-rays, WGSL 3D world shaders, ballistic/gore/steam VFX
└── ui/                        # [@ui-designer] HudPlugin (replaces legacy native/src/hud.rs)
    ├── mod.rs                 #               Plugin registration + UiMaterialPlugins
    ├── materials.rs           #               WGSL UiMaterial bindings (panel, plasma, damage_arc, reticle, perk_badge)
    ├── title.rs               #               AAA Title screen + hover framing + quick-deploy
    ├── pause.rs               #               ESC Pause & Settings overlay (sens, FOV, volume, flashlight, TarMAC)
    ├── hud.rs                 #               Vitals, armor, perk badge tray, weapon/ammo/PaP/reload arc, round splash
    ├── markers.rs             #               Non-overlapping 3D-to-2D diegetic objective & squad markers + edge arrows
    ├── tarmac_drawer.rs       #               Collapsible [N] 4x4 TarMAC attention heatmap with ALP/BRV/CHR/DLT headers
    └── killfeed.rs            #               Animated killfeed with weapon/headshot/streak badges
```

### Non-Rust Asset Ownership (Zero Overlap)
| Path | Owner | Rules |
|---|---|---|
| `assets_pipeline/build_facility_lazarus.py`, `build_pro_assets.py`, `native/assets/maps/facility_lazarus.{glb,json}` | `@env-artist` | Must preserve `walkable_surfaces`, `doors`, 37 `nav_nodes`, `nav_edges`, and core structural `colliders`. |
| `assets_pipeline/build_fps_arms.py`, character/viewmodel `.glb` rigging scripts | `@anim-eng` | Must not modify `build_facility_lazarus.py` or map `.json`. |
| `native/assets/shaders/{reactor_plasma,pap_aether,steam_vent,electric_arc,shockwave_ring,muzzle_cone}.wgsl` | `@render-eng` | 3D world `Material` / post WGSL shaders only. |
| `native/assets/shaders/{tactical_panel,plasma_bar,damage_arc,reticle_sdf,perk_badge,vignette_fx}.wgsl` | `@ui-designer` | 2D `UiMaterial` SDF WGSL shaders only. |
| `native/assets/ai/champion_v5.json`, `gpu_trainer/verify_rust_parity.py` | `@ai-guardian` | Read-only parity gate (`< 1e-5` max diff). |

### Dependency DAG (Strictly Acyclic)
```mermaid
flowchart TD
    MAP["map.rs"] --> CORE["core/ (Shared Contract)"]
    WEP["weapons.rs"] --> CORE
    TARMAC["ai::tarmac::SquadAction"] --> CORE
    CORE --> AI["ai/ (NeuralAiPlugin)"]
    CORE --> COMBAT["combat/ + audio.rs (CombatPlugin, AudioPlugin)"]
    CORE --> ANIM["animation/ (AnimationPlugin)"]
    CORE --> RENDER["render_fx.rs (RenderFxPlugin)"]
    CORE --> UI["ui/ (HudPlugin)"]
    AI --> MAIN["main.rs"]
    COMBAT --> MAIN
    ANIM --> MAIN
    RENDER --> MAIN
    UI --> MAIN
```
**Strict Rule:** Specialist plugins (`ai`, `combat`, `audio`, `animation`, `render_fx`, `ui`) **ONLY** import from `crate::core::*`, `crate::map::*`, and `crate::weapons::*`. **Zero cross-specialist imports** (e.g., `combat` NEVER imports `render_fx`, `audio`, `animation`, or `ui`; `ui` NEVER imports `combat` or `render_fx`). All cross-domain communication goes exclusively through `core::events` and `core::state`.

---

## 3. Bevy 0.15.3 Schedule, Clocking & `SystemSet` Architecture

### 3.1 Dual-Clock Strategy (`Time<Fixed>` + `Time<Virtual>` + `Time<Real>`)
- **Fixed Simulation Rate:** `app.insert_resource(Time::<Fixed>::from_hz(60.0))` (`FIXED_DT = 1.0 / 60.0`s).
  - **Why 60 Hz:** `3 * (1/60) = 0.050000s = AI_DECISION_DT` (exact integer 3:1 divider for 20 Hz pure-neural TarMAC decisions — zero jitter, 100% deterministic across 60Hz/144Hz/240Hz monitors!).
- **Spectator Sim Speed (`1x / 2x / 4x` in `Squad4Ai`):** Driven natively by `Time<Virtual>::set_relative_speed(state.sim_speed as f32)` (with `max_delta` set to `Duration::from_millis(260)` so `4x` executes up to 4 clean fixed ticks per 60fps frame). Both `FixedUpdate` physics/AI and `AnimationPlayer` scale in exact lockstep!
- **Pause (`ESC`):** Calls `Time<Virtual>::pause()` (freezes `FixedUpdate`, `AnimationPlayer`, and world particles cleanly). UI hover animations, pause menu, and `ProofCaptureConfig` read `Time<Real>` so menus stay buttery smooth while paused.
- **Title Mode:** `Time<Virtual>` runs unpaused at `1.0x` so the 4 Atrium operators breathe/idle, exhaust fans spin, dust motes drift, and shaders animate. `FixedUpdate` gameplay sets gate on `run_if(in_active_match)` (`state.mode != GameMode::Title && !state.paused`).
- **Event Lifetime Guarantee (Bevy 0.15.3):** `Events<T>` double-buffers rotate once per render frame in `First`, NEVER between `FixedUpdate` iterations. Therefore every event emitted in `FixedUpdate` is guaranteed readable by `Update` (`Animation`, `RenderFx`, `Audio`, `Ui`) on the same frame!
  - *4x Speed Audio/VFX Hygiene:* Audio and particle systems reading `WeaponFireEvent` / `BulletImpactEvent` cap spawns per frame (e.g., max 2 gunshots / 8 tracers per frame when `state.sim_speed > 1`) so 4x AI spectate never clips audio or floods entities.

### 3.2 Ordered `SystemSet` Pipeline

```rust
// --- STARTUP SCHEDULE ---
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub enum StartupSet {
    /// [@architect] Loads FacilityMap, LazarusSquadBrain, GLB map/props/hero props,
    /// spawns 4 OperatorBody roots & base MainCamera + FlashlightMount + ViewmodelRoot.
    LoadWorld,
    /// [Parallel across specialists]
    /// - @render-eng: attaches deferred HDR/IBL/SSR/SSAO/TAA/CAS/DoF/CA/VolumetricFog to MainCamera,
    ///                spawns map lights, Title 3-point hero lights, FogVolume, fans, steam, custom 3D shaders.
    /// - @anim-eng:   loads SoldierAnimLibrary & ZombieAnimLibrary, spawns initial viewmodel/arms rig.
    /// - @combat-eng: synthesizes multi-layered SoundBank, initializes WeaponRegistry & combat state.
    /// - @ui-designer: spawns Title screen, Pause/Settings menu, In-Game HUD, SDF UiMaterials, 3D markers.
    /// - @ai-guardian: initializes NeuralAiState & AiTelemetry from loaded brain.
    AttachSubsystems,
    /// [@architect] Finalizes Title staging & ProofCaptureConfig.
    PostInit,
}

// --- RUN_FIXED_MAIN_LOOP (Variable Framerate, BEFORE FixedUpdate) ---
// Registered in `RunFixedMainLoop` -> `.in_set(RunFixedMainLoopSystem::BeforeFixedMainLoop)`
// [@architect] `gather_human_input`: reads MouseMotion (zero-latency yaw/pitch update),
// latches one-shot key presses (jump buffer 120ms, reload, knife, grenade, switch, field, inspect)
// into `HumanInputState` so FixedUpdate NEVER drops a `just_pressed` input!

// --- FIXED_UPDATE SCHEDULE (60 Hz, gated on `in_active_match`) ---
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub enum SimSet {
    /// [@ai-guardian] 20 Hz exact TarMAC sensor extraction & `forward_squad()`, updates `AiTelemetry`
    /// and writes AI `OperatorState.last_action`. Also writes `HumanInputState` to human Alpha.
    AiDecision,
    /// [@combat-eng] 3D multi-floor movement, stairs, coyote/jump-buffer, slide/slide-cancel
    /// (Human AAA feel branch vs AI exact kinematics parity branch). Records `prev_pos` for render lerp.
    Movement,
    /// [@combat-eng] Firing, recoil/recovery, bloom, 3D raycast ballistics, headshot/body hitboxes,
    /// melee, grenades, Field Upgrades, reload stages. Emits combat Events.
    Combat,
    /// [@combat-eng] [F] prompt evaluation & Revive/Power/Relay/Door/PaP/Perk/Wallbuy transactions.
    Interaction,
    /// [@combat-eng] Relay hold timers, wave spawner, SpawnZombieRequest, zombie 3D nav & attacks,
    /// 3-Phase Lazarus Warden boss AI & shockwave ring damage, round progression.
    WorldLogic,
}

// --- UPDATE SCHEDULE (Full Monitor Refresh Rate: 60–240+ Hz) ---
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub enum FrameSet {
    /// [@architect] Global hotkeys (ESC pause, N TarMAC, L flashlight, 1-5 cam, F1-F3 sim speed),
    /// UiCommandEvent execution (StartMode, Resume, ReturnToTitle), cursor lock, Time<Virtual> speed/pause.
    Lifecycle,
    /// [@architect] Interpolated 144Hz MainCamera transform (Title orbit + hover offset,
    /// 1st-person eye-height spring + FOV punch + recoil/trauma/strafe roll, Overhead Tac-Cam),
    /// blast door smooth lift & relay beacon pulse.
    CameraAndWorldSync,
    /// [@anim-eng] 3rd-person AnimationTransitions + stride sync + hand bone weapon sockets;
    /// zombie gait/lunge/hit-flinch/death-collapse + Warden phase anims;
    /// 1st-person critically-damped viewmodel spring kinematics, ADS, reload stages, melee arc.
    Animation,
    /// [@render-eng] Dynamic lights, muzzle flash/cone, tracers, brass casings, sparks, blood mist,
    /// shockwave rings, steam vents, dust motes, ceiling fans, custom WGSL 3D world shaders,
    /// Bokeh DoF / ChromaticAberration / Exposure post-FX controller.
    RenderFx,
    /// [@combat-eng] Event-driven multi-layered procedural & spatial AudioPlugin playback.
    Audio,
    /// [@ui-designer] Title screen, Pause/Settings menu, reactive Combat HUD, SDF shaders
    /// (360° damage arc, reticle/hitmarker, perk tray, reload arc), 3D-to-2D markers, TarMAC drawer, killfeed.
    Ui,
    /// [@architect] Automated `--capture-proof` screenshot state machine (always runs last!).
    ProofCapture,
}
```

Configuration in `CorePlugin::build`:
```rust
app.insert_resource(Time::<Fixed>::from_hz(60.0))
   .configure_sets(Startup, (StartupSet::LoadWorld, StartupSet::AttachSubsystems, StartupSet::PostInit).chain())
   .configure_sets(
       FixedUpdate,
       (SimSet::AiDecision, SimSet::Movement, SimSet::Combat, SimSet::Interaction, SimSet::WorldLogic)
           .chain()
           .run_if(in_active_match),
   )
   .configure_sets(
       Update,
       (
           FrameSet::Lifecycle,
           FrameSet::CameraAndWorldSync,
           (FrameSet::Animation, FrameSet::RenderFx, FrameSet::Audio, FrameSet::Ui),
           FrameSet::ProofCapture,
       )
           .chain(),
   );
```
*(Notice: `Animation`, `RenderFx`, `Audio`, and `Ui` can run in parallel within `Update` because their mutable targets are completely disjoint — `Animation` mutates skeletons/`ViewmodelRoot`/`OperatorBody`, `RenderFx` mutates lights/VFX/post-FX, `Audio` spawns `AudioPlayer`s, `Ui` mutates UI `Node`s/`UiMaterial`s! If `Ui` needs freshly updated `GlobalTransform` for 3D-to-2D markers, `markers.rs` reads `MainCamera`'s `GlobalTransform` or runs in `PostUpdate` after `TransformSystem::TransformPropagate` — **PRO TIP for `@ui-designer`:** running `update_world_space_markers` in `PostUpdate.after(TransformSystem::TransformPropagate)` eliminates the classic 1-frame marker lag during fast mouse turns!)*

---

## 4. Canonical Shared Contract (`native/src/core/`)

### 4.1 Shared Resources & State (`native/src/core/state.rs`)

```rust
pub const AI_DECISION_DT: f32 = 0.05; // Exact 20 Hz TarMAC cadence (3 fixed ticks at 60 Hz)

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum GameMode {
    #[default]
    Title,
    PlaySolo,
    Coop3Ai,
    Squad4Ai,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FieldUpgradeKind {
    AetherShroud,
    HealingAura,
    RingOfFire,
    EnergyMine,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ReloadStage {
    #[default]
    None,
    MagOut,
    MagInsert,
    BoltRack,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PerkKind {
    Juggernog,
    SpeedCola,
    DoubleTap,
    StaminUp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ImpactSurfaceKind {
    Concrete,
    Metal,
    Flesh,
    BossArmor,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FloorMaterialKind {
    Concrete,
    MetalGrate,
    WetSteel,
}

/// Persistent user-configurable settings (edited by Pause/Settings UI, read by Input/Camera/Audio/Render).
#[derive(Resource, Debug, Clone)]
pub struct MatchSettings {
    pub mouse_sensitivity: f32, // default 0.0022 (range 0.0008..0.0060)
    pub base_fov_deg: f32,      // default 80.0   (range 65.0..105.0)
    pub master_volume: f32,     // default 0.85   (range 0.0..1.0)
    pub flashlight_on: bool,    // default true
    pub show_tarmac_hud: bool,  // default true
}

/// Title screen bridge between UI hover/focus and Title Hero Camera framing.
#[derive(Resource, Debug, Clone, Default)]
pub struct TitleUiState {
    pub hovered_mode: Option<GameMode>,
    pub title_orbit_t: f32,
}

/// Variable-framerate human input capture (written in BeforeFixedMainLoop, consumed in FixedUpdate).
#[derive(Resource, Debug, Clone, Default)]
pub struct HumanInputState {
    pub move_forward: f32,
    pub move_strafe: f32,
    pub sprint_held: bool,
    pub fire_held: bool,
    pub fire_just_pressed: bool, // semi-auto trigger crispness
    pub ads_held: bool,
    pub crouch_held: bool,
    pub crouch_just_pressed: bool,
    pub interact_held: bool,
    // Latched one-shot actions (cleared by Combat/Movement upon consumption)
    pub jump_buffer_timer: f32,  // 0.12s pre-land jump queue
    pub reload_queued: bool,
    pub knife_queued: bool,
    pub grenade_queued: bool,
    pub switch_queued: bool,
    pub field_queued: bool,
    pub inspect_queued: bool,
    // Raw mouse delta for viewmodel inertia lag (consumed per visual frame by Animation)
    pub mouse_look_delta: Vec2,
}

/// AAA human-only movement & camera feel state (strictly isolated from AI kinematics!).
#[derive(Resource, Debug, Clone)]
pub struct PlayerMovementState {
    pub coyote_timer: f32,        // 0.10s ledge grace
    pub eye_height_smooth: f32,   // critically damped vertical eye smoothing (kills stair jitter!)
    pub eye_height_vel: f32,
    pub landing_dip: f32,         // vertical camera dip on hard landing
    pub landing_dip_vel: f32,
    pub strafe_roll_smooth: f32,  // banking roll on strafe/slide
    pub fov_offset_deg: f32,      // +8° sprint/slide surge, -14° ADS zoom
    pub sprint_to_fire_timer: f32,
    pub footstep_accum: f32,
    pub prev_vertical_vel: f32,
    pub recoil_recovery: Vec2,    // pitch/yaw spring back toward pre-shot aim
    pub bloom_rad: f32,           // dynamic firing/movement spread expansion
    pub aim_punch: Vec3,          // directional pitch/yaw/roll flinch on zombie hit
    pub aim_punch_vel: Vec3,
    pub slide_cancel_boost: f32,
}

/// Shared camera trauma/impulse channel (written by Combat/Core, read by Camera & RenderFx).
#[derive(Resource, Debug, Clone, Default)]
pub struct CameraRigState {
    pub shake_trauma: f32,       // 0..1 trauma (squared for amplitude)
    pub trauma_aberration: f32,  // 0..1 chromatic aberration kick
    pub muzzle_flash_timer: f32, // seconds remaining
    pub current_fov_deg: f32,
    pub current_eye_world: Vec3,
}

/// Per-operator live combat & locomotion state (index 0..3).
/// Retains 100% compatibility with existing AI sensors while adding AAA animation/combat telemetry.
#[derive(Debug, Clone)]
pub struct OperatorState {
    pub idx: usize,
    pub callsign: &'static str,
    pub color: Color,
    pub is_human: bool,
    pub field_kind: FieldUpgradeKind,
    // Kinematics & render interpolation
    pub pos: Vec3,
    pub prev_pos: Vec3,
    pub vel: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    // Vitals & economy
    pub hp: f32,
    pub max_hp: f32,
    pub armor: f32,
    pub max_armor: f32,
    pub stamina: f32,
    pub points: i32,
    pub kills: u32,
    pub headshots: u32,
    pub kill_streak: u32,
    pub kill_streak_timer: f32,
    pub grenades: u8,
    // Weapons & timers
    pub weapons: [WeaponSlot; 2],
    pub active_slot: usize,
    pub fire_cd: f32,
    pub reload_timer: f32,
    pub reload_duration: f32,
    pub reload_stage: ReloadStage,
    pub equip_timer: f32,
    pub knife_cd: f32,
    pub melee_anim_timer: f32,
    pub inspect_timer: f32,
    pub switch_cd: f32,
    // Stance & locomotion flags
    pub is_grounded: bool,
    pub is_sprinting: bool,
    pub is_crouching: bool,
    pub is_sliding: bool,
    pub slide_timer: f32,
    pub slide_cd: f32,
    pub slide_dir: Vec3,
    // Downed / revive
    pub is_downed: bool,
    pub bleedout_timer: f32,
    pub revive_progress: f32,
    // Feedback & combat feel
    pub hurt_cd: f32,
    pub hurt_flash: f32,
    pub hit_flash: f32,
    pub last_damage_world_pos: Vec3,
    pub last_damage_timer: f32,
    pub recoil_pitch: f32,
    pub recoil_yaw: f32,
    pub spread_bloom: f32,
    pub ads_blend: f32,
    pub bob_phase: f32,
    // Field upgrade & perks
    pub field_charge: f32,
    pub field_timer: f32,
    pub speed_cola: bool,
    pub double_tap: bool,
    pub stamin_up: bool,
    pub juggernog: bool,
    // AI parity fields
    pub stuck_score: f32,
    pub last_action: SquadAction,
}

#[derive(Debug, Clone)]
pub struct RelayState {
    pub name: String,
    pub pos: Vec3,
    pub state: u8, // 0=locked, 1=ready, 2=active, 3=done
    pub progress: f32,
}

/// Core match progression & squad state (decoupled from LazarusSquadBrain which lives in NeuralAiPlugin!).
#[derive(Resource)]
pub struct GameWorldState {
    pub mode: GameMode,
    pub paused: bool,
    pub cam_idx: usize,      // 0..3 operator POV, 4 Overhead Tac-Cam
    pub sim_speed: u32,      // 1, 2, 4 (Squad4Ai only)
    pub round: u32,
    pub round_to_spawn: u32,
    pub between_round_timer: f32,
    pub spawn_timer: f32,
    pub power_on: bool,
    pub mission_stage: u8,   // 0=Power, 1=Relays, 2=Warden Boss, 3=Cleared
    pub relays: Vec<RelayState>,
    pub operators: Vec<OperatorState>,
    pub announcement: String,
    pub announcement_timer: f32,
    pub active_prompt_text: String,
    pub warden_spawned: bool,
    pub warden_hp_ratio: f32,
    pub warden_phase: u8,
    pub shockwave_incoming: f32,
    pub elapsed_match: f32,
    pub cursor_locked: bool,
}

/// Read-only live neural telemetry populated by `@ai-guardian` (NeuralAiPlugin) every 20 Hz tick.
/// Allows `@ui-designer` and `@anim-eng` to read TarMAC attention & bot intent without importing `crate::ai`!
#[derive(Resource, Debug, Clone)]
pub struct AiTelemetry {
    pub brain_label: String,
    pub generation: u32,
    pub attn_matrix: [[f32; 4]; 4],
    pub bot_intent: [AiBotIntent; 4],
    pub last_inference_us: u32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct AiBotIntent {
    pub active_floor: i32,
    pub nearest_threat_dist: f32,
    pub is_firing: bool,
    pub is_ads: bool,
    pub is_sprinting: bool,
    pub is_reloading: bool,
    pub is_interacting: bool,
}
```

### 4.2 Shared Entity Components (`native/src/core/components.rs`)

| Component | Attached To | Produced By | Consumed By |
|---|---|---|---|
| `MainCamera` | Primary 3D HDR camera | `core::world` | `core::camera`, `render_fx`, `ui::markers` |
| `FlashlightMount` | Child `SpotLight` of `MainCamera` | `core::world` | `core::lifecycle`, `render_fx` |
| `MuzzleFlashLight { timer }` | Child `PointLight` of `MainCamera` | `core::world` | `render_fx` |
| `ViewmodelRoot` | Child spatial anchor of `MainCamera` | `core::world` | `animation::viewmodel`, `render_fx` |
| `MuzzleSocket` | Child marker at weapon barrel tip | `animation::viewmodel` | `render_fx` (muzzle cone/flash/smoke) |
| `EjectionPortSocket` | Child marker at rifle ejection port | `animation::viewmodel` | `render_fx` (spinning brass casings) |
| `OperatorBody { idx }` | 4 rigged `soldier_rigged.glb` roots | `core::world` | `animation::character`, `core::camera` |
| `OperatorIffMarker` | Helmet IR strobe child | `core::world` | `animation::character` |
| `TitleHeroLight` | Lobby 3-point key/fill/rim lights | `render_fx` | `render_fx` (toggled by `GameMode::Title`) |
| `ZombieEntity { kind, pos, prev_pos, vel, yaw, hp, max_hp, speed, head_y, radius, attack_cd, attack_telegraph, flinch_timer, flinch_headshot, flinch_dir, alive, boss_phase, shockwave_cd, shockwave_telegraph }` | Every spawned zombie & Lazarus Warden | `combat::waves` | `combat::zombies`, `ai::plugin`, `animation::zombie`, `ui::markers` |
| `ZombieDying { timer, max_time, hit_dir, is_headshot }` | Inserted on death (instead of instant despawn!) | `combat::weapons_sim` / `explosives` | `animation::zombie` (plays fall/collapse, despawns at `timer <= 0`) |
| `BlastDoorVisual { door_idx, closed_y }` | 4 sliding steel blast doors | `core::world` | `core::camera` (smooth lift) |
| `RelayBeaconLight { relay_idx }` | 3 relay beacons | `core::world` | `render_fx` (state-colored pulse/sparks) |
| `PowerSwitchVisual`, `PackAPunchVisual`, `ReactorCoreVisual`, `PerkMachineVisual { perk_id }` | Hero facility props | `core::world` | `render_fx` (custom WGSL shaders & lights) |

### 4.3 Shared Event Bus (`native/src/core/events.rs`)

Every inter-module trigger is a Bevy 0.15.3 `#[derive(Event, Debug, Clone)]` registered in `CorePlugin`:

| Event | Producer(s) | Consumer(s) | Key Fields |
|---|---|---|---|
| `UiCommandEvent` | `ui` (Title/Pause), `core` (Hotkeys/ProofCapture) | `core::lifecycle` | `StartMode(GameMode)`, `ResumeMatch`, `TogglePause`, `ReturnToTitle`, `SetSimSpeed(u32)`, `SetCameraIndex(usize)`, `ToggleFlashlight`, `ToggleTarmacHud` |
| `MatchResetEvent` | `core::lifecycle` | `ai`, `combat`, `animation`, `render_fx`, `ui` | `mode: GameMode` |
| `WeaponFireEvent` | `combat::weapons_sim` | `animation`, `render_fx`, `audio`, `core::camera` | `operator_idx`, `weapon_id`, `pap_tier`, `muzzle_origin`, `aim_dir`, `right_dir`, `is_energy`, `is_ads`, `recoil_impulse: Vec2`, `is_observed_pov` |
| `BulletImpactEvent` | `combat::weapons_sim` | `render_fx`, `audio` | `operator_idx`, `start_pos`, `hit_pos`, `hit_normal`, `hit_zombie: Option<Entity>`, `is_headshot`, `is_energy`, `pap_tier`, `surface: ImpactSurfaceKind` |
| `DamageDealtEvent` | `combat::weapons_sim`, `explosives` | `animation::zombie` (hit-flinch/stagger) | `attacker_idx`, `target_entity`, `target_kind`, `damage`, `hit_pos`, `hit_dir`, `is_headshot`, `is_melee`, `is_explosive`, `remaining_hp` |
| `HitConfirmEvent` | `combat::weapons_sim`, `explosives` | `ui` (crosshair hitmarker), `audio` (hit/headshot crunch) | `operator_idx`, `is_headshot`, `is_kill`, `damage` |
| `KillEvent` | `combat::weapons_sim`, `explosives` | `ui` (killfeed), `animation::zombie` (death collapse), `audio` | `killer_idx`, `killer_callsign`, `killer_color`, `victim_entity`, `victim_kind`, `weapon_id`, `is_headshot`, `is_melee`, `is_explosive`, `hit_dir`, `streak_count` |
| `PlayerDamagedEvent` | `combat::zombies`, `combat::waves` (shockwave) | `ui` (360° SDF damage arc & vignette), `core::camera` (aim-punch/trauma), `render_fx` (CA), `audio` | `operator_idx`, `damage`, `source_world_pos`, `is_shockwave`, `downed` |
| `WeaponStateEvent` | `combat::weapons_sim`, `movement` | `animation::viewmodel`, `audio`, `ui` | `ReloadStarted { operator_idx, weapon_id, duration }`, `ReloadStageReached { operator_idx, stage }`, `ReloadCompleted { operator_idx, weapon_id }`, `WeaponSwitched { operator_idx, from, to }`, `MeleeSlash { operator_idx, hit }`, `WeaponInspect { operator_idx }`, `DryFire { operator_idx }` |
| `MovementEvent` | `combat::movement` | `audio` (footsteps/land/slide), `animation`, `core::camera` (land dip) | `Footstep { operator_idx, pos, sprinting, floor_kind }`, `Jump { operator_idx, pos }`, `Land { operator_idx, pos, impact_speed }`, `SlideStart { operator_idx, pos }` |
| `InteractionEvent` | `combat::interact` | `audio`, `render_fx`, `ui` (perk badge pulse / PaP flash) | `operator_idx`, `kind: InteractionKind`, `world_pos`, `cost` |
| `FieldUpgradeEvent` | `combat::explosives` | `render_fx`, `audio`, `ui` | `operator_idx`, `kind: FieldUpgradeKind`, `world_pos` |
| `GrenadeDetonateEvent` | `combat::explosives` | `render_fx`, `audio`, `core::camera` (concussion shake) | `owner_idx`, `world_pos`, `radius` |
| `ZombieAttackEvent` | `combat::zombies` | `animation::zombie` (attack lunge), `audio` (zombie growl/swipe) | `zombie_entity`, `kind`, `target_op_idx`, `world_pos` |
| `BossEvent` | `combat::zombies`, `waves` | `render_fx` (shockwave ring), `animation::zombie` (stomp telegraph/Phase III), `audio` (roar), `ui` | `Spawned`, `PhaseChanged { entity, phase }`, `ShockwaveTelegraph { entity, origin }`, `ShockwaveEmitted { entity, origin, max_radius, speed }`, `Defeated { world_pos }` |
| `RoundChangedEvent` | `combat::waves` | `ui` (cinematic Round Splash), `audio` (horror brass horn) | `round: u32`, `total_hostiles: u32` |
| `SpawnZombieRequest` | `combat::waves`, `core::proof_capture` | `combat::waves` (single authoritative zombie spawner) | `kind: ZombieKind`, `pos: Vec3`, `round: u32`, `squad_size: u32` |

---

## 5. AI Parity & Dual-Kinematics Boundary (`@ai-guardian` & `@combat-eng`)

To achieve **Call of Duty / Titanfall human FPS game-feel** while maintaining **zero distribution drift** for the 539,728-param `GEN 550 v5 ADAPTABLE TarMAC` neural squad:

1. **Pure Neural Isolation:** `native/src/ai/tarmac.rs` and `native/src/ai/sensors.rs` are **immutable** except under `@ai-guardian` review. `main.rs` retains `--parity-check <in.json> <out.json>` unchanged.
2. **Exact 20 Hz Cadence:** `NeuralAiPlugin` runs in `FixedUpdate` (`SimSet::AiDecision`) with a fixed accumulator stepping at exact `AI_DECISION_DT = 0.05`s (every 3 fixed ticks at 60 Hz).
3. **Human vs. AI Kinematics Split in `combat::movement.rs`:**
   - If `!op.is_human` (AI squadmates): execute **exact** `train_multimap_v5.py` constants (`BASE_WALK_SPEED = 5.25`, `SPRINT_MULT = 1.50`, `CROUCH_MULT = 0.62`, `SLIDE_SPEED = 10.6`, `SLIDE_DUR = 0.62`, `GRAVITY = -17.0`, `JUMP_VEL = 5.85`, `accel = 14.0 / 4.5`, `AI_PITCH_DAMPING = 2.8`, zero human recoil drift or coyote divergence).
   - If `op.is_human` (Human Alpha): apply AAA movement curves (snappy counter-strafe acceleration/friction, 100ms coyote time, 120ms jump input buffer, momentum-preserving slide + slide-cancel, eye-height vertical stair smoothing, FOV surge/ADS zoom, landing dip, recoil recovery spring, dynamic spread bloom, directional aim-punch).
4. **Corpse Filtering:** `ai::plugin` builds `SensorZombie` snapshots **only** for zombies with `z.alive && z.hp > 0.0` (so dying/collapsing zombie corpses played by `@anim-eng` are invisible to neural sensors and never waste bot ammo!).
5. **Map Contract (`@env-artist`):** `facility_lazarus.json` MUST preserve all `walkable_surfaces`, 4 `doors`, 37 `nav_nodes`, `nav_edges`, and structural `colliders`. Decorative architectural trims, trusses, pipes, decals, consoles, and reactor details belong in `facility_lazarus.glb` (or non-obstructing visual props) without blocking AI nav paths.

---

## 6. Proof-Capture Harness (`core::proof_capture.rs`)

Retains CLI `--capture-proof <dir>` and captures the 4 authoritative comparison views (plus optional combat-action staging so `@visual-critic` sees live VFX/weapons/HUD):
1. `bevy_01_title_atrium.png` — Live Title Screen (4 armed operators in hero-close staggered tactical poses, 3-point rim lighting, bokeh DoF, clean WGSL Title UI).
2. `bevy_02_squad_pov_tarmac.png` — Courtyard Squad Combat POV (Alpha aiming upgraded FPS arms + M14, live muzzle/tracer/spark VFX, armed squadmates, incoming zombies, crisp reactive HUD + TarMAC 4x4).
3. `bevy_03_upper_catwalk_pap.png` — Upper Command Overlook (+4.2m) framing Pack-a-Punch Mk.II Aether shader, server consoles/cables, 3-floor Atrium depth, zero FogVolume box artifact.
4. `bevy_04_warden_reactor_vault.png` — Sub-Level Reactor Vault (-4.2m) showdown: **clean spatial separation** between The Lazarus Warden, armored Plasma Turbine Reactor shader, and all 4 armed squadmates (fixes legacy `DELTA`/Warden overlap!), active Boss Bar, live shockwave/combat VFX.

---

## 7. Bit-by-Bit Phase 2 Build Milestones (Zero-Breakage Integration Plan)

Every milestone MUST pass `@build-verifier` (`cargo check --all-targets && cargo test && cargo build` + `verify_rust_parity.py < 1e-5`) and visual milestones MUST pass `@visual-critic` live Vulkan `--capture-proof` review.

| Milestone | Lead(s) | Scope & Exit Criteria |
|---|---|---|
| **M0: Clean Core Scaffold** | `@architect` | Decompose `game.rs` monolith into `native/src/core/` + `native/src/ai/plugin.rs` + initial extracted `combat/`, `animation/` modules; update `main.rs` & minimal compatibility shims in `render_fx.rs`/`hud.rs` so **zero features regress** and `cargo test` + `verify_rust_parity.py < 1e-5` stay 100% green. Unlocks all specialists in parallel! |
| **M1: Environment Art + Rendering/Lighting** | `@env-artist`, `@render-eng` | Rebuild `facility_lazarus.glb` (trusses, coves, consoles, layered Plasma Reactor, caged fixtures, fixed UVs, zero bare glowing rectangles) + rebuild `render_fx.rs` (fixed `FogVolume` bounds, multi-mip prefiltered HDR IBL, 3-tier industrial horror lighting, localized wet SSR, Reactor Plasma + Pack-a-Punch Aether WGSL shaders, ballistic/muzzle/steam VFX). **Visual Critic Gate #1.** |
| **M2: AAA Animation & Rigging** | `@anim-eng` | Rebuild `fps_arms_{rifle,pistol}.glb` (convincing dark-tactical gloved hands, kill wrist glow-box, clean ADS sight picture), 3rd-person `AnimationTransitions` + velocity stride sync + hand bone-socket weapon attachment for all 4 operators, zombie attack/hit-flinch/death collapse + Warden boss anims, 2nd-order spring-damped viewmodel kinematics + multi-stage reload + melee arc. **Visual Critic Gate #2.** |
| **M3: AAA Gunplay, Movement & Audio** | `@combat-eng`, `@ai-guardian` | Implement human AAA movement (coyote, jump buffer, smooth stair eye spring, tactical slide-cancel, FOV punch, landing dip), weapon-distinct recoil/recovery/bloom/aim-punch, grenades, multi-layered procedural `SoundBank` + `AudioPlugin`, and verify `< 1e-5` neural parity + zero AI kinematics drift. **Build & Parity Gate #3.** |
| **M4: Modern AAA HUD, SDF Shaders & Pause/Settings** | `@ui-designer` | Replace `hud.rs` with modular `native/src/ui/`: upgraded Title Screen + hover framing, `ESC` Pause/Settings overlay, WGSL SDF 360° directional damage arc, dynamic reticle + headshot double-X hitmarker, reload arc, Perk Badge Tray, weapon silhouette/PaP pips, cinematic Round Splash, clamped 3D-to-2D diegetic markers + off-screen edge arrows, upgraded TarMAC 4x4 heatmap with headers, animated killfeed. **Visual Critic Gate #4.** |
| **M5: Full Vertical-Slice Polish & Release Gate** | All + `@build-verifier` + `@visual-critic` | End-to-end Vulkan proof capture (`bevy_01..04`), Explorer double-click launch test from `native/target/debug/dead-sector-lazarus.exe`, zero warnings/panics/WGSL errors, `< 1e-5` TarMAC parity verified, final Visual Critic AAA sign-off. |

---

## 8. Locked M0 Reconciliations (Implemented in `native/src/core/`)

All specialist alignment requests from `#15`, `#16`, `#17`, `#18`, `#19`, `#20`, `#23`, and `#26` are now locked and compiled into `native/src/core/`:
- **Cross-Schedule Drop Prevention (`#23` #1):**
  - `MatchResetEvent` is consumed unconditionally in `Update` (`.after(FrameSet::Lifecycle)`) across all plugins (`ai`, `combat`, `animation`, `render_fx`, `ui`) — never exclusively in `FixedUpdate`.
  - `SpawnZombieRequest` is drained unconditionally in `PostUpdate` (`.before(TransformSystem::TransformPropagate)`), so both `FixedUpdate` waves and `Update` proof capture spawn with zero double-buffer drops on >120Hz displays.
- **Virtual Clock Safety (`#23` #2):** `Time<Virtual>::set_max_delta(Duration::from_millis(55))` (applied before `relative_speed`) guarantees clean 4-tick `4x` spectate at 60fps while capping hitch spikes to `<= 14` fixed ticks.
- **Audio Plugin Naming (`#23` #3):** Renamed `audio::AudioPlugin` -> `audio::GameAudioPlugin` to avoid shadowing `bevy::audio::AudioPlugin`; attached `SpatialListener::new(0.65)` on `MainCamera`.
- **AI Parity & Shared Queries (`#15`):** Added `native/src/core/queries.rs` (`evaluate_interact_prompt`, `compute_mission_target`, `compute_door_target`, `compute_upgrade_target`); unified `OperatorState::eye_pos()` to `0.55 / 0.82 / 1.05 / 1.65`; scaled 60Hz `stuck_score` threshold by `0.04 * (dt / 0.05)`; enriched `AiTelemetry` (`AiIntentTag`, `active_ai_count`, `attn_top_partner`, `head_align_score`, `threat_pressure`, `is_reviving`, `field_active`); exact 3:1 integer tick divider (`AI_TICK_DIVISOR = 3`) in `NeuralAiPlugin`.
- **UI & Pause Contract (`#16`):** Added `hud_opacity` (`0.95`) & `invert_y` (`false`) to `MatchSettings`; added `UiCommandEvent::{RestartMatch, QuitGame}`; right-of-center hero-close Title camera (`cz ≈ 7.35, cy ≈ 1.46`) reacting smoothly to `TitleUiState.hovered_mode`.
- **Combat & Movement Contract (`#17`):** Added `ReloadStage::ShellInsert`, `ExplosionKind`, `HumanInputState::{fire_buffer_timer, grenade_held, grenade_released}`, `PlayerMovementState` stair/FOV/roll/recoil-budget/burst/grenade fields, `OperatorState::{headshot_streak, reload_mag_committed, semi_trigger_latched, current_spread_rad}`, `ZombieEntity::{knockback_vel, stagger_timer, leg_slow_timer, shockwave_telegraph}`, `PlayerDamagedEvent::{armor_absorbed, armor_broke, relative_bearing_rad}`, `WeaponStateEvent::{ReloadCancelled, InspectCancelled, GrenadeCookStart, GrenadeThrown}`, `MovementEvent::SlideCancel`, `KillEvent::headshot_streak`, and `0.75s` Warden `BossEvent::ShockwaveTelegraph` windup (`#20`).
- **Rendering & Environment Hooks (`#18`, `#19`, `#22`, `#26`):** `core::world` is 100% lighting- and post-FX-free (`RenderFxPlugin` owns all world/title/Warden lights, IBL, FogVolume, and camera post-FX); added `PaPWeaponTarget { pap_tier }`, `ReactorCoreVisual`, `PackAPunchVisual`, `PowerSwitchVisual`, `PerkMachineVisual`; fallback-safe drop-in loading for M1 `blast_door_heavy.glb`, `power_switch_console.glb`, and `perk_machine_pbr.glb`; `core::proof_capture` fires live `WeaponFireEvent` / `BulletImpactEvent` / `BossEvent::ShockwaveEmitted` and cleanly separates all 4 operators from the Warden in `bevy_04`.
