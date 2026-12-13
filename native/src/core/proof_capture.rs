use bevy::prelude::*;
use bevy::render::view::screenshot::{save_to_disk, Screenshot};
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use crate::core::components::{ZombieDying, ZombieEntity, ZombieKind};
use crate::core::events::{
    BossEvent, BulletImpactEvent, PlayerDamagedEvent, SpawnZombieRequest, UiCommandEvent,
    WeaponFireEvent,
};
use crate::core::queries::zombie_head_world_pos;
use crate::core::state::{AiTelemetry, GameMode, GameWorldState, ImpactSurfaceKind};
use crate::map::FacilityMap;
use crate::weapons::{WeaponId, WeaponSlot};

#[derive(Resource)]
pub struct ProofCaptureConfig {
    pub out_dir: Option<PathBuf>,
    pub stage: u32,
    pub timer: f32,
}

/// Automated live Vulkan screenshot proof harness (`--capture-proof <dir>`).
/// Uses `Time<Real>` for deterministic framing across 4 authoritative AAA milestones:
/// - `bevy_01_title_atrium.png`: Title Screen over live Atrium diorama (4 armed operators)
/// - `bevy_02_squad_pov_tarmac.png`: Courtyard Squad Combat POV + live gunfire/tracer/spark VFX
/// - `bevy_03_upper_catwalk_pap.png`: Upper Command Overlook (+4.2m) & Pack-a-Punch Mk.II
/// - `bevy_04_warden_reactor_vault.png`: Sub-Level Reactor Vault (-4.2m) Lazarus Warden showdown
///   with clean operator separation + live PaP gunfire + Boss plasma shockwave!
pub fn drive_proof_capture(
    real_time: Res<Time<Real>>,
    mut cfg: ResMut<ProofCaptureConfig>,
    mut state: ResMut<GameWorldState>,
    mut zombies: Query<(Entity, &mut ZombieEntity, &mut Transform)>,
    mut commands: Commands,
    mut ui_cmds: EventWriter<UiCommandEvent>,
    mut spawn_z: EventWriter<SpawnZombieRequest>,
    mut fire_ev: EventWriter<WeaponFireEvent>,
    mut impact_ev: EventWriter<BulletImpactEvent>,
    mut boss_ev: EventWriter<BossEvent>,
    mut exit: EventWriter<AppExit>,
) {
    let Some(dir) = cfg.out_dir.clone() else {
        return;
    };
    cfg.timer -= real_time.delta_secs();
    if cfg.timer > 0.0 {
        return;
    }

    match cfg.stage {
        0 => {
            commands
                .spawn(Screenshot::primary_window())
                .observe(save_to_disk(dir.join("bevy_01_title_atrium.png")));
            cfg.stage = 1;
            cfg.timer = 1.0;
        }
        1 => {
            ui_cmds.send(UiCommandEvent::StartMode(GameMode::Squad4Ai));
            ui_cmds.send(UiCommandEvent::SetSimSpeed(4));
            cfg.stage = 2;
            cfg.timer = 4.2;
        }
        2 => {
            // Switch cleanly into Coop3Ai human POV (eliminating Squad4Ai spectate strip mismatch!)
            // and stage Courtyard Squad Combat POV facing armed squadmates & oncoming Troopers.
            state.mode = GameMode::Coop3Ai;
            ui_cmds.send(UiCommandEvent::SetSimSpeed(1));
            state.cam_idx = 0;
            state.announcement_timer = 0.0;
            if !state.operators.is_empty() {
                state.operators[0].is_human = true;
                state.operators[0].pos = Vec3::new(-4.5, 0.0, 19.8);
                state.operators[0].prev_pos = state.operators[0].pos;
                state.operators[0].yaw = -0.32;
                state.operators[0].pitch = -0.04;
                state.operators[0].weapons[0] = WeaponSlot::new(WeaponId::M14);
                state.operators[0].active_slot = 0;
            }
            if state.operators.len() >= 4 {
                state.operators[1].pos = Vec3::new(1.8, 0.0, 14.5);
                state.operators[1].prev_pos = state.operators[1].pos;
                state.operators[2].pos = Vec3::new(-1.8, 0.0, 12.2);
                state.operators[2].prev_pos = state.operators[2].pos;
                state.operators[3].pos = Vec3::new(5.2, 0.0, 13.0);
                state.operators[3].prev_pos = state.operators[3].pos;
            }
            spawn_z.send(SpawnZombieRequest {
                kind: ZombieKind::Trooper,
                pos: Vec3::new(0.4, 0.0, 10.5),
                round: 3,
                squad_size: 4,
            });
            spawn_z.send(SpawnZombieRequest {
                kind: ZombieKind::Trooper,
                pos: Vec3::new(3.4, 0.0, 10.0),
                round: 3,
                squad_size: 4,
            });
            cfg.stage = 3;
            cfg.timer = 0.55;
        }
        3 => {
            // Fire a live visual burst right before capture so muzzle flash, tracer, brass & sparks show!
            if let Some(op) = state.operators.first() {
                let eye = op.eye_pos();
                let dir_v = op.look_dir();
                let right = Vec3::new(op.yaw.cos(), 0.0, -op.yaw.sin());
                let hit_pt = Vec3::new(0.4, 1.35, 10.5);
                fire_ev.send(WeaponFireEvent {
                    operator_idx: 0,
                    weapon_id: op.cur_weapon().id,
                    pap_tier: op.cur_weapon().pap_tier,
                    muzzle_origin: eye + dir_v * 0.65 + right * 0.16 - Vec3::Y * 0.10,
                    aim_dir: dir_v,
                    right_dir: right,
                    is_energy: false,
                    is_ads: false,
                    recoil_impulse: Vec2::new(0.03, 0.0),
                    is_observed_pov: true,
                });
                impact_ev.send(BulletImpactEvent {
                    operator_idx: 0,
                    start_pos: eye + dir_v * 1.1 + right * 0.14 - Vec3::Y * 0.08,
                    hit_pos: hit_pt,
                    hit_normal: -dir_v,
                    hit_zombie: None,
                    is_headshot: false,
                    is_energy: false,
                    pap_tier: 0,
                    surface: ImpactSurfaceKind::Flesh,
                });
            }
            cfg.stage = 4;
            cfg.timer = 0.03;
        }
        4 => {
            commands
                .spawn(Screenshot::primary_window())
                .observe(save_to_disk(dir.join("bevy_02_squad_pov_tarmac.png")));
            cfg.stage = 5;
            cfg.timer = 0.5;
        }
        5 => {
            // Stage Upper Command Overlook (+4.2m) framing Pack-a-Punch Mk.II, 3-floor Atrium & Reactor
            state.cam_idx = 0;
            if !state.operators.is_empty() {
                state.operators[0].pos = Vec3::new(-8.6, 4.2, -13.2);
                state.operators[0].prev_pos = state.operators[0].pos;
                state.operators[0].yaw = -1.18;
                state.operators[0].pitch = -0.14;
                state.operators[0].weapons[0] = WeaponSlot::new(WeaponId::Stg44);
                state.operators[0].active_slot = 0;
            }
            if state.operators.len() >= 4 {
                state.operators[1].pos = Vec3::new(-3.2, 4.2, -14.2);
                state.operators[1].prev_pos = state.operators[1].pos;
                state.operators[2].pos = Vec3::new(3.8, 4.2, -14.2);
                state.operators[2].prev_pos = state.operators[2].pos;
                state.operators[3].pos = Vec3::new(11.2, 4.2, -7.5);
                state.operators[3].prev_pos = state.operators[3].pos;
            }
            cfg.stage = 6;
            cfg.timer = 0.8;
        }
        6 => {
            commands
                .spawn(Screenshot::primary_window())
                .observe(save_to_disk(dir.join("bevy_03_upper_catwalk_pap.png")));
            cfg.stage = 7;
            cfg.timer = 0.5;
        }
        7 => {
            // Stage Sub-Level Reactor Vault (-4.2m) showdown: spawn Warden and wait 3.35s
            // so the 3.0s ROUND / LAZARUS WARDEN splash settles completely before capturing bevy_04!
            state.mode = GameMode::Coop3Ai;
            state.power_on = true;
            state.mission_stage = 2;
            state.warden_spawned = true;
            state.announcement_timer = 0.0;
            spawn_z.send(SpawnZombieRequest {
                kind: ZombieKind::WardenBoss,
                pos: Vec3::new(0.0, -4.2, -8.4),
                round: 8,
                squad_size: 4,
            });
            if !state.operators.is_empty() {
                state.operators[0].pos = Vec3::new(6.2, -4.2, -1.2);
                state.operators[0].prev_pos = state.operators[0].pos;
                state.operators[0].yaw = 0.68;
                state.operators[0].pitch = 0.03;
                state.operators[0].juggernog = true;
                state.operators[0].speed_cola = true;
                state.operators[0].max_hp = 250.0;
                state.operators[0].hp = 215.0;
                state.operators[0].weapons[0] = WeaponSlot::new(WeaponId::Galil);
                state.operators[0].weapons[0].pap_tier = 1;
                state.operators[0].active_slot = 0;
            }
            if state.operators.len() >= 4 {
                // Clean wide flanking perimeter — CHARLIE offset well to the right flank!
                state.operators[1].pos = Vec3::new(-4.8, -4.2, -5.2);
                state.operators[1].prev_pos = state.operators[1].pos;
                state.operators[2].pos = Vec3::new(4.8, -4.2, -10.8);
                state.operators[2].prev_pos = state.operators[2].pos;
                state.operators[3].pos = Vec3::new(-4.4, -4.2, -11.4);
                state.operators[3].prev_pos = state.operators[3].pos;
            }
            cfg.stage = 8;
            cfg.timer = 3.35;
        }
        8 => {
            // Re-seat Warden & flanking squadmates cleanly right before capture so CHARLIE never
            // wanders into the sightline between Alpha and The Lazarus Warden during the 3.35s wait!
            state.announcement_timer = 0.0;
            let mut warden_ent: Option<Entity> = None;
            for (e, mut z, mut tf) in zombies.iter_mut() {
                if z.kind == ZombieKind::WardenBoss && z.alive {
                    z.pos = Vec3::new(0.0, -4.2, -8.4);
                    z.prev_pos = z.pos;
                    z.vel = Vec3::ZERO;
                    z.hp = z.hp.max(z.max_hp * 0.72);
                    // Face directly toward Alpha at (6.2, -4.2, -1.2): fwd = (+0.65, +0.76)
                    z.yaw = (-6.2_f32).atan2(-7.2);
                    tf.translation = z.pos;
                    tf.rotation = Quat::from_rotation_y(z.yaw + std::f32::consts::PI);
                    warden_ent = Some(e);
                    break;
                }
            }
            if state.operators.len() >= 4 {
                state.operators[1].pos = Vec3::new(-4.8, -4.2, -5.2);
                state.operators[1].prev_pos = state.operators[1].pos;
                state.operators[2].pos = Vec3::new(4.8, -4.2, -10.8);
                state.operators[2].prev_pos = state.operators[2].pos;
                state.operators[3].pos = Vec3::new(-4.4, -4.2, -11.4);
                state.operators[3].prev_pos = state.operators[3].pos;
            }
            if let Some(we) = warden_ent {
                boss_ev.send(BossEvent::ShockwaveEmitted {
                    entity: we,
                    origin: Vec3::new(0.0, -4.0, -8.4),
                    max_radius: 15.0,
                    speed: 8.8,
                });
            }
            if let Some(op) = state.operators.first() {
                let eye = op.eye_pos();
                let dir_v = op.look_dir();
                let right = Vec3::new(op.yaw.cos(), 0.0, -op.yaw.sin());
                fire_ev.send(WeaponFireEvent {
                    operator_idx: 0,
                    weapon_id: op.cur_weapon().id,
                    pap_tier: op.cur_weapon().pap_tier,
                    muzzle_origin: eye + dir_v * 0.65 + right * 0.16 - Vec3::Y * 0.10,
                    aim_dir: dir_v,
                    right_dir: right,
                    is_energy: false,
                    is_ads: false,
                    recoil_impulse: Vec2::new(0.025, 0.0),
                    is_observed_pov: true,
                });
                impact_ev.send(BulletImpactEvent {
                    operator_idx: 0,
                    start_pos: eye + dir_v * 1.1 + right * 0.14 - Vec3::Y * 0.08,
                    hit_pos: Vec3::new(0.0, -2.2, -8.2),
                    hit_normal: -dir_v,
                    hit_zombie: warden_ent,
                    is_headshot: false,
                    is_energy: false,
                    pap_tier: 1,
                    surface: ImpactSurfaceKind::BossArmor,
                });
            }
            cfg.stage = 9;
            cfg.timer = 0.08;
        }
        9 => {
            commands
                .spawn(Screenshot::primary_window())
                .observe(save_to_disk(dir.join("bevy_04_warden_reactor_vault.png")));
            cfg.stage = 10;
            cfg.timer = 0.8;
        }
        _ => {
            exit.send(AppExit::Success);
        }
    }
}

// =============================================================================
// Unstaged Live Gameplay Video Recorder (`--record-run <dir> --seconds 30 --fps 10`)
// Zero fake teleports, zero staged poses! Starts cleanly in 1-AI Solo Slow-Run
// (real 1.0x speed, genuine Round 1 Courtyard spawn) and writes continuous
// `frame_0000.png..` + diagnostic `run_telemetry.json` every 0.5s!
// =============================================================================

#[derive(Serialize, Clone)]
struct ZombieTelemetryEntry {
    id: u64,
    kind: String,
    pos: [f32; 3],
    floor: i32,
    dist_to_player: f32,
    hp: f32,
    max_hp: f32,
    stuck_sec: f32,
    has_los: bool,
}

#[derive(Serialize, Clone)]
struct PlayerTelemetryEntry {
    pos: [f32; 3],
    floor: i32,
    yaw: f32,
    pitch: f32,
    hp: f32,
    max_hp: f32,
    armor: f32,
    points: i32,
    weapon: String,
    mag_ammo: i32,
    reserve_ammo: i32,
    kills: u32,
    headshots: u32,
    is_downed: bool,
    is_reloading: bool,
    is_sprinting: bool,
    is_sliding: bool,
    stuck_score: f32,
}

#[derive(Serialize, Clone)]
struct AiTelemetryEntry {
    intent: String,
    head_align_score: f32,
    threat_pressure: f32,
    nearest_threat_dist: f32,
    act_fwd: f32,
    act_strafe: f32,
    act_turn_yaw: f32,
    act_aim_pitch: f32,
    act_fire: bool,
    act_ads: bool,
    act_sprint: bool,
    act_interact: bool,
    act_reload: bool,
}

#[derive(Serialize, Clone)]
struct RunSampleEntry {
    t: f32,
    round: u32,
    round_to_spawn: u32,
    zombies_alive: usize,
    zombies_spawned_total: u32,
    shots_fired: u32,
    hits: u32,
    headshots: u32,
    misses: u32,
    player: PlayerTelemetryEntry,
    ai: AiTelemetryEntry,
    zombies: Vec<ZombieTelemetryEntry>,
}

#[derive(Serialize, Clone)]
struct MissDiagnosticEntry {
    t: f32,
    weapon: String,
    dist_to_nearest_z: f32,
    angular_err_deg: f32,
    yaw_err_deg: f32,
    pitch_err_deg: f32,
    had_los: bool,
    hit_wall_dist: f32,
    nearest_z_pos: [f32; 3],
    nearest_z_floor: i32,
}

#[derive(Serialize)]
struct RunSummary {
    mode: String,
    duration_sec: f32,
    target_fps: f32,
    frames_captured: u32,
    final_round: u32,
    total_zombies_spawned: u32,
    peak_zombies_alive: usize,
    total_shots_fired: u32,
    total_hits: u32,
    total_headshots: u32,
    total_misses: u32,
    hit_rate_pct: f32,
    headshot_rate_pct: f32,
    total_kills: u32,
    player_damage_taken: f32,
    player_downed_count: u32,
    time_to_first_combat_sec: Option<f32>,
    max_dead_air_sec: f32,
    avg_nearest_zombie_dist: f32,
    pct_samples_with_zombie_within_15m: f32,
    max_zombie_stuck_sec: f32,
    distinct_zombies_stuck_gt_3s: usize,
    phantom_misses_le_2_5_deg_with_los: usize,
    mean_miss_angular_err_deg: f32,
    median_miss_angular_err_deg: f32,
}

#[derive(Serialize)]
struct RunTelemetryReport {
    summary: RunSummary,
    frame_timestamps_sec: Vec<f32>,
    miss_events: Vec<MissDiagnosticEntry>,
    samples: Vec<RunSampleEntry>,
}

#[derive(Resource)]
pub struct RecordRunConfig {
    pub out_dir: Option<PathBuf>,
    pub duration_secs: f32,
    pub fps: f32,
    pub mode: GameMode,
    stage: u32, // 0=warmup, 1=settle, 2=recording, 3=flush, 4=exit
    stage_timer: f32,
    frame_idx: u32,
    next_frame_t: f32,
    next_sample_t: f32,
    last_match_t: f32,
    seen_zombies: HashSet<Entity>,
    zombie_track: HashMap<Entity, (Vec3, f32)>,
    zombies_ever_stuck_3s: HashSet<Entity>,
    max_zombie_stuck_sec: f32,
    peak_zombies_alive: usize,
    shots_fired: u32,
    hits: u32,
    headshots: u32,
    misses: u32,
    player_damage_taken: f32,
    player_downed_count: u32,
    time_to_first_combat_sec: Option<f32>,
    current_dead_air_sec: f32,
    max_dead_air_sec: f32,
    frame_timestamps_sec: Vec<f32>,
    miss_events: Vec<MissDiagnosticEntry>,
    samples: Vec<RunSampleEntry>,
}

impl RecordRunConfig {
    pub fn new(out_dir: Option<PathBuf>, duration_secs: f32, fps: f32, mode: GameMode) -> Self {
        Self {
            out_dir,
            duration_secs,
            fps,
            mode,
            stage: 0,
            stage_timer: 2.0,
            frame_idx: 0,
            next_frame_t: 0.0,
            next_sample_t: 0.0,
            last_match_t: 0.0,
            seen_zombies: HashSet::new(),
            zombie_track: HashMap::new(),
            zombies_ever_stuck_3s: HashSet::new(),
            max_zombie_stuck_sec: 0.0,
            peak_zombies_alive: 0,
            shots_fired: 0,
            hits: 0,
            headshots: 0,
            misses: 0,
            player_damage_taken: 0.0,
            player_downed_count: 0,
            time_to_first_combat_sec: None,
            current_dead_air_sec: 0.0,
            max_dead_air_sec: 0.0,
            frame_timestamps_sec: Vec::new(),
            miss_events: Vec::new(),
            samples: Vec::new(),
        }
    }
}

#[inline]
fn floor_from_y(y: f32) -> i32 {
    if y > 2.2 {
        1
    } else if y < -2.2 {
        -1
    } else {
        0
    }
}

#[inline]
fn zombie_kind_label(kind: ZombieKind) -> &'static str {
    match kind {
        ZombieKind::Trooper => "Trooper",
        ZombieKind::Sprinter => "Sprinter",
        ZombieKind::Brute => "Brute",
        ZombieKind::WardenBoss => "WardenBoss",
    }
}

/// Drives continuous unstaged 1-AI Solo Slow-Run recording (`--record-run <out_dir>`)
/// and writes `run_telemetry.json` with 0.5s samples + miss angular-error forensics.
pub fn drive_record_run(
    real_time: Res<Time<Real>>,
    mut cfg: ResMut<RecordRunConfig>,
    state: Res<GameWorldState>,
    telemetry: Res<AiTelemetry>,
    map: Res<FacilityMap>,
    zombies: Query<(Entity, &ZombieEntity), Without<ZombieDying>>,
    mut commands: Commands,
    mut ui_cmds: EventWriter<UiCommandEvent>,
    mut fire_ev: EventReader<WeaponFireEvent>,
    mut impact_ev: EventReader<BulletImpactEvent>,
    mut dmg_ev: EventReader<PlayerDamagedEvent>,
    mut exit: EventWriter<AppExit>,
) {
    let Some(dir) = cfg.out_dir.clone() else {
        // Drain readers even when inactive
        fire_ev.clear();
        impact_ev.clear();
        dmg_ev.clear();
        return;
    };

    let dt_real = real_time.delta_secs().min(0.1);

    match cfg.stage {
        0 => {
            fire_ev.clear();
            impact_ev.clear();
            dmg_ev.clear();
            cfg.stage_timer -= dt_real;
            if cfg.stage_timer <= 0.0 {
                let mode = cfg.mode;
                ui_cmds.send(UiCommandEvent::StartMode(mode));
                ui_cmds.send(UiCommandEvent::SetSimSpeed(1));
                cfg.stage = 1;
                cfg.stage_timer = 0.25;
            }
        }
        1 => {
            fire_ev.clear();
            impact_ev.clear();
            dmg_ev.clear();
            cfg.stage_timer -= dt_real;
            if cfg.stage_timer <= 0.0 && state.mode == cfg.mode && !state.operators.is_empty() {
                cfg.stage = 2;
                cfg.next_frame_t = state.elapsed_match;
                cfg.next_sample_t = state.elapsed_match;
                cfg.last_match_t = state.elapsed_match;
                info!(
                    "[record-run] Starting unstaged {:?} capture: {:.1}s @ {:.1} fps -> {}",
                    cfg.mode,
                    cfg.duration_secs,
                    cfg.fps,
                    dir.display()
                );
            }
        }
        2 => {
            let t = state.elapsed_match;
            let dt_sim = (t - cfg.last_match_t).max(0.0);
            cfg.last_match_t = t;

            let Some(op) = state.operators.first() else {
                return;
            };
            let eye = op.eye_pos();

            // 1. Track every alive zombie's spawn count & stuck timer
            let mut alive_z_list: Vec<(Entity, &ZombieEntity, f32, bool)> = Vec::new();
            let mut active_set: HashSet<Entity> = HashSet::new();
            let mut nearest_d_los = f32::MAX;
            for (ent, z) in zombies.iter() {
                if !z.alive || z.hp <= 0.0 {
                    continue;
                }
                active_set.insert(ent);
                cfg.seen_zombies.insert(ent);
                let dist = z.pos.distance(op.pos);
                let has_los = map.has_los(eye, z.pos + Vec3::Y * (z.head_y * 0.85));
                if has_los && dist < nearest_d_los {
                    nearest_d_los = dist;
                }
                let stuck_val = {
                    let entry = cfg.zombie_track.entry(ent).or_insert((z.pos, 0.0));
                    if dt_sim > 1e-4 {
                        let moved = Vec2::new(z.pos.x - entry.0.x, z.pos.z - entry.0.z).length();
                        let spd = moved / dt_sim;
                        if spd < 0.25 && dist > 2.0 {
                            entry.1 += dt_sim;
                        } else {
                            entry.1 = (entry.1 - dt_sim * 2.0).max(0.0);
                        }
                        entry.0 = z.pos;
                    }
                    entry.1
                };
                if stuck_val > cfg.max_zombie_stuck_sec {
                    cfg.max_zombie_stuck_sec = stuck_val;
                }
                if stuck_val >= 3.0 {
                    cfg.zombies_ever_stuck_3s.insert(ent);
                }
                alive_z_list.push((ent, z, dist, has_los));
            }
            cfg.zombie_track.retain(|e, _| active_set.contains(e));
            cfg.peak_zombies_alive = cfg.peak_zombies_alive.max(alive_z_list.len());

            // Track TTFC & dead air (time with no visible zombie within 18m & not firing)
            let mut fired_this_frame = false;
            for ev in fire_ev.read() {
                if ev.operator_idx == 0 {
                    cfg.shots_fired += 1;
                    fired_this_frame = true;
                    if cfg.time_to_first_combat_sec.is_none() {
                        cfg.time_to_first_combat_sec = Some(t);
                    }
                }
            }
            if nearest_d_los <= 15.0 && cfg.time_to_first_combat_sec.is_none() {
                cfg.time_to_first_combat_sec = Some(t);
            }
            if nearest_d_los <= 18.0 || fired_this_frame {
                cfg.current_dead_air_sec = 0.0;
            } else {
                cfg.current_dead_air_sec += dt_sim;
                if cfg.current_dead_air_sec > cfg.max_dead_air_sec {
                    cfg.max_dead_air_sec = cfg.current_dead_air_sec;
                }
            }

            // 2. Track damage taken & downed count on Alpha
            for ev in dmg_ev.read() {
                if ev.operator_idx == 0 {
                    cfg.player_damage_taken += ev.damage;
                    if ev.downed {
                        cfg.player_downed_count += 1;
                    }
                }
            }

            // 3. Track hits, headshots, and per-miss angular error forensics
            for ev in impact_ev.read() {
                if ev.operator_idx != 0 {
                    continue;
                }
                if ev.hit_zombie.is_some() {
                    cfg.hits += 1;
                    if ev.is_headshot {
                        cfg.headshots += 1;
                    }
                } else {
                    cfg.misses += 1;
                    let shot_dir = (ev.hit_pos - ev.start_pos).normalize_or_zero();
                    let wall_dist = ev.start_pos.distance(ev.hit_pos);
                    // Find zombie with smallest angular distance to the bullet ray (comparing both head & chest)
                    let mut best_miss: Option<(f32, f32, f32, f32, bool, Vec3, i32)> = None;
                    for &(_, z, dist, has_los) in &alive_z_list {
                        let head_pt = zombie_head_world_pos(z.kind, z.pos, z.yaw, z.head_y);
                        let chest_pt = Vec3::new(z.pos.x, z.pos.y + z.head_y * 0.68, z.pos.z);
                        for target_pt in [head_pt, chest_pt] {
                            let to_t = (target_pt - eye).normalize_or_zero();
                            if to_t.length_squared() < 1e-4 {
                                continue;
                            }
                            let ang_deg = shot_dir.dot(to_t).clamp(-1.0, 1.0).acos().to_degrees();
                            let shot_yaw = (-shot_dir.x).atan2(-shot_dir.z);
                            let tgt_yaw = (-to_t.x).atan2(-to_t.z);
                            let dyaw = ((tgt_yaw - shot_yaw + std::f32::consts::PI)
                                .rem_euclid(std::f32::consts::TAU)
                                - std::f32::consts::PI)
                                .to_degrees();
                            let dpitch = (to_t.y.clamp(-1.0, 1.0).asin()
                                - shot_dir.y.clamp(-1.0, 1.0).asin())
                                .to_degrees();
                            if best_miss.map_or(true, |b| ang_deg < b.0) {
                                best_miss = Some((
                                    ang_deg,
                                    dyaw,
                                    dpitch,
                                    dist,
                                    has_los,
                                    z.pos,
                                    floor_from_y(z.pos.y),
                                ));
                            }
                        }
                    }
                    if let Some((ang_deg, dyaw, dpitch, dist, had_los, zpos, zfl)) = best_miss {
                        if cfg.miss_events.len() < 200 {
                            cfg.miss_events.push(MissDiagnosticEntry {
                                t: (t * 100.0).round() / 100.0,
                                weapon: op.cur_weapon().display_name(),
                                dist_to_nearest_z: (dist * 100.0).round() / 100.0,
                                angular_err_deg: (ang_deg * 100.0).round() / 100.0,
                                yaw_err_deg: (dyaw * 100.0).round() / 100.0,
                                pitch_err_deg: (dpitch * 100.0).round() / 100.0,
                                had_los,
                                hit_wall_dist: (wall_dist * 100.0).round() / 100.0,
                                nearest_z_pos: [
                                    (zpos.x * 100.0).round() / 100.0,
                                    (zpos.y * 100.0).round() / 100.0,
                                    (zpos.z * 100.0).round() / 100.0,
                                ],
                                nearest_z_floor: zfl,
                            });
                        }
                    }
                }
            }

            // 4. Sample telemetry every 0.5s
            if t >= cfg.next_sample_t {
                cfg.next_sample_t = (cfg.next_sample_t + 0.5).max(t + 0.05);
                let mut z_entries: Vec<ZombieTelemetryEntry> = alive_z_list
                    .iter()
                    .map(|&(ent, z, dist, has_los)| {
                        let stuck_s = cfg.zombie_track.get(&ent).map_or(0.0, |v| v.1);
                        ZombieTelemetryEntry {
                            id: ent.to_bits(),
                            kind: zombie_kind_label(z.kind).into(),
                            pos: [
                                (z.pos.x * 100.0).round() / 100.0,
                                (z.pos.y * 100.0).round() / 100.0,
                                (z.pos.z * 100.0).round() / 100.0,
                            ],
                            floor: floor_from_y(z.pos.y),
                            dist_to_player: (dist * 100.0).round() / 100.0,
                            hp: z.hp.round(),
                            max_hp: z.max_hp.round(),
                            stuck_sec: (stuck_s * 100.0).round() / 100.0,
                            has_los,
                        }
                    })
                    .collect();
                z_entries.sort_by(|a, b| a.dist_to_player.total_cmp(&b.dist_to_player));

                let act = op.last_action;
                let intent = telemetry.bot_intent[0];
                let sample = RunSampleEntry {
                    t: (t * 100.0).round() / 100.0,
                    round: state.round,
                    round_to_spawn: state.round_to_spawn,
                    zombies_alive: z_entries.len(),
                    zombies_spawned_total: cfg.seen_zombies.len() as u32,
                    shots_fired: cfg.shots_fired,
                    hits: cfg.hits,
                    headshots: cfg.headshots,
                    misses: cfg.misses,
                    player: PlayerTelemetryEntry {
                        pos: [
                            (op.pos.x * 100.0).round() / 100.0,
                            (op.pos.y * 100.0).round() / 100.0,
                            (op.pos.z * 100.0).round() / 100.0,
                        ],
                        floor: floor_from_y(op.pos.y),
                        yaw: (op.yaw * 1000.0).round() / 1000.0,
                        pitch: (op.pitch * 1000.0).round() / 1000.0,
                        hp: op.hp.round(),
                        max_hp: op.max_hp.round(),
                        armor: op.armor.round(),
                        points: op.points,
                        weapon: op.cur_weapon().display_name(),
                        mag_ammo: op.cur_weapon().mag_ammo,
                        reserve_ammo: op.cur_weapon().reserve_ammo,
                        kills: op.kills,
                        headshots: op.headshots,
                        is_downed: op.is_downed,
                        is_reloading: op.reload_timer > 0.0,
                        is_sprinting: op.is_sprinting,
                        is_sliding: op.is_sliding,
                        stuck_score: (op.stuck_score * 100.0).round() / 100.0,
                    },
                    ai: AiTelemetryEntry {
                        intent: intent.tag.label().into(),
                        head_align_score: (intent.head_align_score * 1000.0).round() / 1000.0,
                        threat_pressure: (intent.threat_pressure * 1000.0).round() / 1000.0,
                        nearest_threat_dist: (intent.nearest_threat_dist * 100.0).round() / 100.0,
                        act_fwd: (act.move_forward * 100.0).round() / 100.0,
                        act_strafe: (act.move_strafe * 100.0).round() / 100.0,
                        act_turn_yaw: (act.turn_yaw_rate * 100.0).round() / 100.0,
                        act_aim_pitch: (act.aim_pitch_rate * 100.0).round() / 100.0,
                        act_fire: act.fire,
                        act_ads: act.ads,
                        act_sprint: act.sprint,
                        act_interact: act.interact,
                        act_reload: act.reload,
                    },
                    zombies: z_entries,
                };
                cfg.samples.push(sample);
            }

            // 5. Capture continuous video frames at target FPS (exact simulation-time cadence)
            let target_frames = (cfg.duration_secs * cfg.fps).round() as u32;
            let frame_interval = 1.0 / cfg.fps.max(1.0);
            if t >= cfg.next_frame_t && cfg.frame_idx < target_frames {
                let idx = cfg.frame_idx;
                let frame_path = dir.join(format!("frame_{:04}.png", idx));
                commands
                    .spawn(Screenshot::primary_window())
                    .observe(save_to_disk(frame_path));
                cfg.frame_timestamps_sec.push((t * 1000.0).round() / 1000.0);
                cfg.frame_idx += 1;
                cfg.next_frame_t = (cfg.next_frame_t + frame_interval).max(t + 0.005);
            }

            if t >= cfg.duration_secs || cfg.frame_idx >= target_frames {
                write_record_run_telemetry(&dir, &cfg, &state);
                cfg.stage = 3;
                cfg.stage_timer = 1.0;
            }
        }
        3 => {
            fire_ev.clear();
            impact_ev.clear();
            dmg_ev.clear();
            cfg.stage_timer -= dt_real;
            if cfg.stage_timer <= 0.0 {
                cfg.stage = 4;
                info!(
                    "[record-run] Complete: {} frames + run_telemetry.json saved in {}",
                    cfg.frame_idx,
                    dir.display()
                );
                exit.send(AppExit::Success);
            }
        }
        _ => {
            fire_ev.clear();
            impact_ev.clear();
            dmg_ev.clear();
        }
    }
}

fn write_record_run_telemetry(dir: &PathBuf, cfg: &RecordRunConfig, state: &GameWorldState) {
    let total_impacts = (cfg.hits + cfg.misses).max(1) as f32;
    let hit_rate_pct = if cfg.hits + cfg.misses > 0 {
        (cfg.hits as f32 / total_impacts) * 100.0
    } else {
        0.0
    };
    let headshot_rate_pct = if cfg.hits > 0 {
        (cfg.headshots as f32 / cfg.hits as f32) * 100.0
    } else {
        0.0
    };

    let mut nearest_sum = 0.0_f32;
    let mut nearest_n = 0usize;
    let mut within_15m = 0usize;
    for s in &cfg.samples {
        if let Some(first_z) = s.zombies.first() {
            nearest_sum += first_z.dist_to_player;
            nearest_n += 1;
            if first_z.dist_to_player <= 15.0 {
                within_15m += 1;
            }
        }
    }
    let avg_nearest = if nearest_n > 0 {
        nearest_sum / nearest_n as f32
    } else {
        99.0
    };
    let pct_within_15m = if !cfg.samples.is_empty() {
        (within_15m as f32 / cfg.samples.len() as f32) * 100.0
    } else {
        0.0
    };

    let phantom_misses = cfg
        .miss_events
        .iter()
        .filter(|m| m.had_los && m.angular_err_deg <= 2.5)
        .count();
    let mut miss_angles: Vec<f32> = cfg.miss_events.iter().map(|m| m.angular_err_deg).collect();
    miss_angles.sort_by(|a, b| a.total_cmp(b));
    let mean_miss = if !miss_angles.is_empty() {
        miss_angles.iter().sum::<f32>() / miss_angles.len() as f32
    } else {
        0.0
    };
    let median_miss = if !miss_angles.is_empty() {
        miss_angles[miss_angles.len() / 2]
    } else {
        0.0
    };

    let total_kills = state.operators.first().map_or(0, |o| o.kills);

    let report = RunTelemetryReport {
        summary: RunSummary {
            mode: format!("{:?}", cfg.mode),
            duration_sec: (state.elapsed_match * 100.0).round() / 100.0,
            target_fps: cfg.fps,
            frames_captured: cfg.frame_idx,
            final_round: state.round,
            total_zombies_spawned: cfg.seen_zombies.len() as u32,
            peak_zombies_alive: cfg.peak_zombies_alive,
            total_shots_fired: cfg.shots_fired,
            total_hits: cfg.hits,
            total_headshots: cfg.headshots,
            total_misses: cfg.misses,
            hit_rate_pct: (hit_rate_pct * 10.0).round() / 10.0,
            headshot_rate_pct: (headshot_rate_pct * 10.0).round() / 10.0,
            total_kills,
            player_damage_taken: cfg.player_damage_taken.round(),
            player_downed_count: cfg.player_downed_count,
            time_to_first_combat_sec: cfg
                .time_to_first_combat_sec
                .map(|v| (v * 100.0).round() / 100.0),
            max_dead_air_sec: (cfg.max_dead_air_sec * 100.0).round() / 100.0,
            avg_nearest_zombie_dist: (avg_nearest * 100.0).round() / 100.0,
            pct_samples_with_zombie_within_15m: (pct_within_15m * 10.0).round() / 10.0,
            max_zombie_stuck_sec: (cfg.max_zombie_stuck_sec * 100.0).round() / 100.0,
            distinct_zombies_stuck_gt_3s: cfg.zombies_ever_stuck_3s.len(),
            phantom_misses_le_2_5_deg_with_los: phantom_misses,
            mean_miss_angular_err_deg: (mean_miss * 100.0).round() / 100.0,
            median_miss_angular_err_deg: (median_miss * 100.0).round() / 100.0,
        },
        frame_timestamps_sec: cfg.frame_timestamps_sec.clone(),
        miss_events: cfg.miss_events.clone(),
        samples: cfg.samples.clone(),
    };

    let out_path = dir.join("run_telemetry.json");
    match serde_json::to_string_pretty(&report) {
        Ok(json) => {
            if let Err(e) = std::fs::write(&out_path, json) {
                error!("Failed writing {}: {}", out_path.display(), e);
            } else {
                info!("[record-run] Telemetry saved to {}", out_path.display());
            }
        }
        Err(e) => error!("Failed serializing run telemetry: {}", e),
    }
}
