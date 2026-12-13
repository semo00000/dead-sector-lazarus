pub mod assets;
pub mod camera;
pub mod components;
pub mod events;
pub mod proof_capture;
pub mod queries;
pub mod state;
pub mod world;

#[allow(unused_imports)]
pub use queries::{zombie_head_forward_lean, zombie_head_world_pos};

use bevy::app::RunFixedMainLoopSystem;
use bevy::input::mouse::MouseMotion;
use bevy::prelude::*;
use bevy::window::{CursorGrabMode, PrimaryWindow};
use std::time::Duration;

use crate::core::components::{FlashlightMount, ZombieEntity};
use crate::core::events::{
    BossEvent, BulletImpactEvent, DamageDealtEvent, FieldUpgradeEvent, GrenadeDetonateEvent,
    HitConfirmEvent, InteractionEvent, KillEvent, MatchResetEvent, MovementEvent,
    PlayerDamagedEvent, RoundChangedEvent, SpawnZombieRequest, UiCommandEvent, WeaponFireEvent,
    WeaponStateEvent, ZombieAttackEvent,
};
use crate::core::state::{
    AiTelemetry, CameraRigState, GameMode, GameWorldState, HumanInputState, MatchSettings,
    PlayerMovementState, TitleUiState, FIXED_SIM_HZ,
};
use crate::map::FacilityMap;

// =============================================================================
// Authoritative Bevy 0.15.3 SystemSets (Zero-Overlap Specialist Scheduling)
// =============================================================================

#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub enum StartupSet {
    LoadWorld,
    AttachSubsystems,
    PostInit,
}

#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub enum SimSet {
    AiDecision,
    Movement,
    Combat,
    Interaction,
    WorldLogic,
}

#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub enum FrameSet {
    Lifecycle,
    CameraAndWorldSync,
    Animation,
    RenderFx,
    Audio,
    Ui,
    ProofCapture,
}

/// Run condition gating `FixedUpdate` simulation ticks to live unpaused gameplay only.
pub fn in_active_match(state: Option<Res<GameWorldState>>) -> bool {
    state.map_or(false, |s| s.mode != GameMode::Title && !s.paused)
}

pub struct CorePlugin;

impl Plugin for CorePlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(Time::<Fixed>::from_hz(FIXED_SIM_HZ))
            .init_resource::<MatchSettings>()
            .init_resource::<TitleUiState>()
            .init_resource::<HumanInputState>()
            .init_resource::<PlayerMovementState>()
            .init_resource::<CameraRigState>()
            .init_resource::<AiTelemetry>()
            // Register canonical 17-event inter-module bus
            .add_event::<UiCommandEvent>()
            .add_event::<MatchResetEvent>()
            .add_event::<WeaponFireEvent>()
            .add_event::<BulletImpactEvent>()
            .add_event::<DamageDealtEvent>()
            .add_event::<HitConfirmEvent>()
            .add_event::<KillEvent>()
            .add_event::<PlayerDamagedEvent>()
            .add_event::<WeaponStateEvent>()
            .add_event::<MovementEvent>()
            .add_event::<InteractionEvent>()
            .add_event::<FieldUpgradeEvent>()
            .add_event::<GrenadeDetonateEvent>()
            .add_event::<ZombieAttackEvent>()
            .add_event::<BossEvent>()
            .add_event::<RoundChangedEvent>()
            .add_event::<SpawnZombieRequest>()
            // Configure strict acyclic SystemSet ordering
            .configure_sets(
                Startup,
                (
                    StartupSet::LoadWorld,
                    StartupSet::AttachSubsystems,
                    StartupSet::PostInit,
                )
                    .chain(),
            )
            .configure_sets(
                FixedUpdate,
                (
                    SimSet::AiDecision,
                    SimSet::Movement,
                    SimSet::Combat,
                    SimSet::Interaction,
                    SimSet::WorldLogic,
                )
                    .chain()
                    .run_if(in_active_match),
            )
            .configure_sets(
                Update,
                (
                    FrameSet::Lifecycle,
                    FrameSet::CameraAndWorldSync,
                    (
                        FrameSet::Animation,
                        FrameSet::RenderFx,
                        FrameSet::Audio,
                        FrameSet::Ui,
                    ),
                    FrameSet::ProofCapture,
                )
                    .chain(),
            )
            // Startup
            .add_systems(Startup, world::load_world_scene.in_set(StartupSet::LoadWorld))
            .add_systems(Startup, configure_virtual_clock.in_set(StartupSet::PostInit))
            // Variable-framerate input capture BEFORE FixedUpdate (zero dropped clicks & 1-frame mouse velocity!)
            .add_systems(
                RunFixedMainLoop,
                gather_human_input.in_set(RunFixedMainLoopSystem::BeforeFixedMainLoop),
            )
            // Frame Lifecycle, Camera Rig, Blast Doors & Proof Capture
            .add_systems(
                Update,
                (handle_global_hotkeys, process_ui_commands, sync_virtual_clock_and_hud_timers)
                    .chain()
                    .in_set(FrameSet::Lifecycle),
            )
            .add_systems(
                Update,
                (camera::sync_camera_rig, camera::sync_blast_door_visuals)
                    .in_set(FrameSet::CameraAndWorldSync),
            )
            .add_systems(
                Update,
                (
                    proof_capture::drive_proof_capture,
                    proof_capture::drive_record_run,
                )
                    .in_set(FrameSet::ProofCapture),
            );
    }
}

/// Caps `Time<Virtual>::max_delta` to 55ms BEFORE `relative_speed` so `4x` spectate
/// runs 4 clean fixed ticks at 60fps while preventing stall spikes (>14 fixed ticks).
fn configure_virtual_clock(mut vtime: ResMut<Time<Virtual>>) {
    vtime.set_max_delta(Duration::from_millis(55));
}

/// Captures raw mouse look & edge-triggered human actions every render frame BEFORE `FixedUpdate`.
/// Resets `HumanInputState.mouse_look_delta` every frame so `Animation` gets exact 1-frame velocity.
fn gather_human_input(
    real_time: Res<Time<Real>>,
    keys: Res<ButtonInput<KeyCode>>,
    mouse_btn: Res<ButtonInput<MouseButton>>,
    mut mouse_motion: EventReader<MouseMotion>,
    mut state: ResMut<GameWorldState>,
    settings: Res<MatchSettings>,
    mut input: ResMut<HumanInputState>,
    mut rig: ResMut<CameraRigState>,
) {
    let dt = real_time.delta_secs().min(0.05);
    let mut delta = Vec2::ZERO;
    for ev in mouse_motion.read() {
        delta += ev.delta;
    }

    // Always reset 1-frame mouse look delta cleanly at frame start
    input.mouse_look_delta = Vec2::ZERO;
    input.fire_just_pressed = false;
    input.crouch_just_pressed = false;
    input.grenade_released = false;
    input.jump_buffer_timer = (input.jump_buffer_timer - dt).max(0.0);
    input.fire_buffer_timer = (input.fire_buffer_timer - dt).max(0.0);

    if state.mode == GameMode::Title || state.paused {
        input.move_forward = 0.0;
        input.move_strafe = 0.0;
        input.sprint_held = false;
        input.fire_held = false;
        input.ads_held = false;
        input.crouch_held = false;
        input.interact_held = false;
        input.grenade_held = false;
        return;
    }

    let is_human_alpha = state.operators.first().map_or(false, |op| op.is_human);
    if !is_human_alpha {
        return;
    }

    // Zero-latency mouse look applied immediately before FixedUpdate & Camera sync
    if state.cursor_locked {
        let sens = settings.mouse_sensitivity;
        let y_sign = if settings.invert_y { -1.0 } else { 1.0 };
        let op = &mut state.operators[0];
        op.yaw -= delta.x * sens;
        op.pitch = (op.pitch - delta.y * sens * y_sign).clamp(-1.40, 1.40);
        input.mouse_look_delta = delta;
        rig.look_sway.x = (rig.look_sway.x - delta.x * 0.00055).clamp(-0.045, 0.045);
        rig.look_sway.y = (rig.look_sway.y + delta.y * 0.00045 * y_sign).clamp(-0.035, 0.035);
    }

    input.move_forward = (if keys.pressed(KeyCode::KeyW) { 1.0 } else { 0.0 })
        - (if keys.pressed(KeyCode::KeyS) { 1.0 } else { 0.0 });
    input.move_strafe = (if keys.pressed(KeyCode::KeyD) { 1.0 } else { 0.0 })
        - (if keys.pressed(KeyCode::KeyA) { 1.0 } else { 0.0 });
    input.sprint_held = keys.pressed(KeyCode::ShiftLeft);
    input.fire_held = mouse_btn.pressed(MouseButton::Left) && state.cursor_locked;
    if mouse_btn.just_pressed(MouseButton::Left) && state.cursor_locked {
        input.fire_just_pressed = true;
        input.fire_buffer_timer = 0.08;
    }
    input.ads_held = mouse_btn.pressed(MouseButton::Right) && state.cursor_locked;
    input.crouch_held = keys.pressed(KeyCode::KeyC) || keys.pressed(KeyCode::ControlLeft);
    input.crouch_just_pressed =
        keys.just_pressed(KeyCode::KeyC) || keys.just_pressed(KeyCode::ControlLeft);
    input.interact_held = keys.pressed(KeyCode::KeyF);

    input.grenade_held = keys.pressed(KeyCode::KeyG);
    if keys.just_pressed(KeyCode::KeyG) {
        input.grenade_queued = true;
    }
    if keys.just_released(KeyCode::KeyG) {
        input.grenade_released = true;
    }

    if keys.just_pressed(KeyCode::Space) {
        input.jump_buffer_timer = 0.12;
    }
    if keys.just_pressed(KeyCode::KeyR) {
        input.reload_queued = true;
    }
    if keys.just_pressed(KeyCode::KeyV) {
        input.knife_queued = true;
    }
    if keys.just_pressed(KeyCode::Digit1)
        || keys.just_pressed(KeyCode::Digit2)
        || keys.just_pressed(KeyCode::KeyE)
    {
        input.switch_queued = true;
    }
    if keys.just_pressed(KeyCode::KeyQ) {
        input.field_queued = true;
    }
    if keys.just_pressed(KeyCode::KeyI) {
        input.inspect_queued = true;
    }
}

/// Global keyboard hotkeys & click-to-lock cursor management (`FrameSet::Lifecycle`).
fn handle_global_hotkeys(
    keys: Res<ButtonInput<KeyCode>>,
    mouse: Res<ButtonInput<MouseButton>>,
    mut state: ResMut<GameWorldState>,
    mut windows: Query<&mut Window, With<PrimaryWindow>>,
    mut ui_cmds: EventWriter<UiCommandEvent>,
) {
    if keys.just_pressed(KeyCode::Escape) && state.mode != GameMode::Title {
        ui_cmds.send(UiCommandEvent::TogglePause);
    }

    // Click viewport during active unpaused human gameplay to lock mouse
    if (state.mode == GameMode::Coop3Ai || state.mode == GameMode::PlaySolo)
        && !state.paused
        && !state.cursor_locked
        && mouse.just_pressed(MouseButton::Left)
    {
        if let Ok(mut win) = windows.get_single_mut() {
            win.cursor_options.grab_mode = CursorGrabMode::Locked;
            win.cursor_options.visible = false;
            state.cursor_locked = true;
        }
    }

    if state.mode == GameMode::Title || state.paused {
        return;
    }

    if keys.just_pressed(KeyCode::KeyN) {
        ui_cmds.send(UiCommandEvent::ToggleTarmacHud);
    }
    if keys.just_pressed(KeyCode::KeyL) {
        ui_cmds.send(UiCommandEvent::ToggleFlashlight);
    }

    if state.mode == GameMode::Squad4Ai {
        if keys.just_pressed(KeyCode::Digit1) {
            ui_cmds.send(UiCommandEvent::SetCameraIndex(0));
        }
        if keys.just_pressed(KeyCode::Digit2) {
            ui_cmds.send(UiCommandEvent::SetCameraIndex(1));
        }
        if keys.just_pressed(KeyCode::Digit3) {
            ui_cmds.send(UiCommandEvent::SetCameraIndex(2));
        }
        if keys.just_pressed(KeyCode::Digit4) {
            ui_cmds.send(UiCommandEvent::SetCameraIndex(3));
        }
        if keys.just_pressed(KeyCode::Digit5) {
            ui_cmds.send(UiCommandEvent::SetCameraIndex(4));
        }
        if keys.just_pressed(KeyCode::F1) {
            ui_cmds.send(UiCommandEvent::SetSimSpeed(1));
        }
        if keys.just_pressed(KeyCode::F2) {
            ui_cmds.send(UiCommandEvent::SetSimSpeed(2));
        }
        if keys.just_pressed(KeyCode::F3) {
            ui_cmds.send(UiCommandEvent::SetSimSpeed(4));
        }
    }
}

/// Authoritative handler for all `UiCommandEvent` actions (`FrameSet::Lifecycle`).
/// Emits `MatchResetEvent` (read unconditionally in `Update` by every subsystem!).
fn process_ui_commands(
    mut commands: Commands,
    mut ui_cmds: EventReader<UiCommandEvent>,
    mut reset_ev: EventWriter<MatchResetEvent>,
    mut exit_ev: EventWriter<AppExit>,
    mut state: ResMut<GameWorldState>,
    mut settings: ResMut<MatchSettings>,
    mut move_state: ResMut<PlayerMovementState>,
    mut input: ResMut<HumanInputState>,
    mut map: ResMut<FacilityMap>,
    mut windows: Query<&mut Window, With<PrimaryWindow>>,
    mut flashlight_q: Query<&mut SpotLight, With<FlashlightMount>>,
    zombie_q: Query<Entity, With<ZombieEntity>>,
) {
    let mut set_cursor = |locked: bool, state: &mut GameWorldState| {
        if let Ok(mut win) = windows.get_single_mut() {
            win.cursor_options.grab_mode = if locked {
                CursorGrabMode::Locked
            } else {
                CursorGrabMode::None
            };
            win.cursor_options.visible = !locked;
            state.cursor_locked = locked;
        }
    };

    for cmd in ui_cmds.read() {
        match *cmd {
            UiCommandEvent::StartMode(mode) => {
                for e in zombie_q.iter() {
                    commands.entity(e).despawn_recursive();
                }
                state.reset_match(mode, &mut map);
                *move_state = PlayerMovementState::default();
                *input = HumanInputState::default();
                let lock = matches!(mode, GameMode::Coop3Ai | GameMode::PlaySolo);
                set_cursor(lock, &mut state);
                reset_ev.send(MatchResetEvent { mode });
            }
            UiCommandEvent::RestartMatch => {
                let mode = if state.mode == GameMode::Title {
                    GameMode::Coop3Ai
                } else {
                    state.mode
                };
                for e in zombie_q.iter() {
                    commands.entity(e).despawn_recursive();
                }
                state.reset_match(mode, &mut map);
                *move_state = PlayerMovementState::default();
                *input = HumanInputState::default();
                let lock = matches!(mode, GameMode::Coop3Ai | GameMode::PlaySolo);
                set_cursor(lock, &mut state);
                reset_ev.send(MatchResetEvent { mode });
            }
            UiCommandEvent::TogglePause => {
                if state.mode != GameMode::Title {
                    state.paused = !state.paused;
                    let lock =
                        !state.paused && matches!(state.mode, GameMode::Coop3Ai | GameMode::PlaySolo);
                    set_cursor(lock, &mut state);
                }
            }
            UiCommandEvent::ResumeMatch => {
                if state.mode != GameMode::Title {
                    state.paused = false;
                    let lock = matches!(state.mode, GameMode::Coop3Ai | GameMode::PlaySolo);
                    set_cursor(lock, &mut state);
                }
            }
            UiCommandEvent::ReturnToTitle => {
                for e in zombie_q.iter() {
                    commands.entity(e).despawn_recursive();
                }
                state.reset_match(GameMode::Title, &mut map);
                *move_state = PlayerMovementState::default();
                *input = HumanInputState::default();
                set_cursor(false, &mut state);
                reset_ev.send(MatchResetEvent {
                    mode: GameMode::Title,
                });
            }
            UiCommandEvent::QuitGame => {
                exit_ev.send(AppExit::Success);
            }
            UiCommandEvent::SetSimSpeed(spd) => {
                state.sim_speed = spd.clamp(1, 4);
            }
            UiCommandEvent::SetCameraIndex(idx) => {
                state.cam_idx = idx.min(4);
            }
            UiCommandEvent::ToggleFlashlight => {
                settings.flashlight_on = !settings.flashlight_on;
                for mut fl in flashlight_q.iter_mut() {
                    fl.intensity = if settings.flashlight_on { 245_000.0 } else { 0.0 };
                }
            }
            UiCommandEvent::ToggleTarmacHud => {
                settings.show_tarmac_hud = !settings.show_tarmac_hud;
            }
        }
    }
}

/// Synchronizes `Time<Virtual>` pause/relative_speed (`1x/2x/4x`) & decays legacy HUD timers.
fn sync_virtual_clock_and_hud_timers(
    real_time: Res<Time<Real>>,
    mut vtime: ResMut<Time<Virtual>>,
    mut state: ResMut<GameWorldState>,
    mut hit_ev: EventReader<HitConfirmEvent>,
    mut kill_ev: EventReader<KillEvent>,
) {
    if state.paused && state.mode != GameMode::Title {
        if !vtime.is_paused() {
            vtime.pause();
        }
    } else {
        if vtime.is_paused() {
            vtime.unpause();
        }
        let target_speed = if state.mode == GameMode::Squad4Ai {
            state.sim_speed.clamp(1, 4) as f32
        } else {
            1.0
        };
        if (vtime.relative_speed() - target_speed).abs() > 1e-3 {
            vtime.set_relative_speed(target_speed);
        }
    }

    // Legacy HUD bridge timers (keeps hud.rs 100% live until M4 ui/ replaces it)
    let dt = real_time.delta_secs().min(0.05);
    if !state.paused {
        state.announcement_timer = (state.announcement_timer - dt).max(0.0);
        state.hitmarker_timer = (state.hitmarker_timer - dt).max(0.0);
        for kf in &mut state.killfeed {
            kf.2 -= dt;
        }
        state.killfeed.retain(|kf| kf.2 > 0.0);
    }

    let obs_idx = if state.cam_idx < state.operators.len() {
        state.cam_idx
    } else {
        0
    };
    for ev in hit_ev.read() {
        if ev.operator_idx == obs_idx {
            state.hitmarker_timer = 0.16;
            state.hitmarker_crit = ev.is_headshot;
        }
    }
    for ev in kill_ev.read() {
        let z_lbl = match ev.victim_kind {
            crate::core::components::ZombieKind::WardenBoss => "THE LAZARUS WARDEN",
            crate::core::components::ZombieKind::Brute => "BIO-BRUTE",
            crate::core::components::ZombieKind::Sprinter => "SHAMBLER",
            crate::core::components::ZombieKind::Trooper => "HAZMAT TROOPER",
        };
        let tag = if ev.is_headshot { " [HS]" } else { "" };
        let col = if ev.is_headshot {
            Color::srgb(1.0, 0.36, 0.24)
        } else {
            ev.killer_color
        };
        state.push_killfeed(format!("{}  //  {}{}", ev.killer_callsign, z_lbl, tag), col);
    }
}
