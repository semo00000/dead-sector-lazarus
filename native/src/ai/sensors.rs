use bevy::prelude::*;

use crate::ai::tarmac::NN_INPUT_SIZE;
use crate::map::FacilityMap;

// Exact Gen 510 normalization constants matching `src/ai/Sensors.ts` & `gpu_trainer/train_multimap_v5.py` 1:1
const LIDAR_MAX_RANGE: f32 = 14.0;
const ZGAP_MAX_RANGE: f32 = 10.0;
const NEAR_ZOMBIE_MAX_RANGE: f32 = 24.0;
const HEAD_ALIGN_MAX_RANGE: f32 = 22.0;
const CLOSE_ZOMBIE_RADIUS_SQ: f32 = 4.0 * 4.0;
const MID_ZOMBIE_RADIUS_SQ: f32 = 9.0 * 9.0;
const BEACON_MAX_RANGE: f32 = 28.0;
const MAX_PLAYER_VEL_NORM: f32 = 12.0;
const MAX_PITCH_NORM: f32 = 0.85;
const MAX_ZOMBIE_SPEED_NORM: f32 = 6.0;
const MAX_CLOSING_VEL_NORM: f32 = 8.0;
// ln(1 + 25000 / 250) = ln(101)
const POINTS_LOG_DENOM: f32 = 4.615_120_5;

/// Live snapshot of a single zombie/boss for 100% map-agnostic 3D egocentric sensors.
#[derive(Debug, Clone, Copy)]
pub struct SensorZombie {
    pub pos: Vec3,
    pub vel: Vec3,
    /// Authoritative 3D world-space skull center matching animated mesh & 3-zone head hitbox 1:1
    /// (via `core::queries::zombie_head_world_pos`).
    pub head_pos: Vec3,
    #[allow(dead_code)]
    pub head_y: f32,
    pub body_radius: f32,
    pub speed: f32,
    #[allow(dead_code)]
    pub hp_ratio: f32,
    pub is_boss: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct SensorTeammate {
    pub pos: Vec3,
    pub hp_ratio: f32,
    pub points: i32,
    pub field_charge: f32,
    pub field_active: bool,
    pub is_downed: bool,
    pub is_reloading: bool,
    pub bleedout_ratio: f32,
    pub threat_pressure: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct SensorRelay {
    pub pos: Vec3,
    pub state: u8, // 0=locked, 1=ready, 2=active, 3=done
    pub progress: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SensorPromptKind {
    None,
    Door,
    Power,
    Relay,
    Perk,
    Pap,
    ArmorBench,
    AmmoRefill,
    WallbuyGun,
    Revive,
}

#[derive(Debug, Clone, Copy)]
pub struct SensorPrompt {
    pub kind: SensorPromptKind,
    pub can_afford: bool,
    pub cost: i32,
    pub weapon_delta: f32,
}

impl Default for SensorPrompt {
    fn default() -> Self {
        Self {
            kind: SensorPromptKind::None,
            can_afford: false,
            cost: 0,
            weapon_delta: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SensorOperator {
    pub role_idx: usize, // 0..3
    pub pos: Vec3,
    pub vel: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub hp: f32,
    pub max_hp: f32,
    pub armor: f32,
    pub max_armor: f32,
    pub hit_grace_active: bool,
    pub stamina: f32,
    pub max_stamina: f32,
    pub points: i32,
    pub mag_ammo: i32,
    pub mag_size: i32,
    pub reserve_ammo: i32,
    pub max_reserve: i32,
    pub is_reloading: bool,
    pub is_grounded: bool,
    pub is_crouching: bool,
    pub is_sliding: bool,
    pub slide_ready: bool,
    pub has_juggernog: bool,
    pub owned_perks: u8,
    pub is_downed: bool,
    pub field_charge: f32,
    pub field_active: bool,
    pub weapon_power: f32,
    pub pap_tier: u8,
    pub alt_weapon_power: f32,
    pub stuck_score: f32,
    pub hurt_recent: f32,
    pub hit_confirmed_recent: f32,
    pub prev_move_fwd: f32,
    pub prev_move_str: f32,
}

/// Extracts the 168-dim **100% Map-Agnostic 3D Multi-Floor Adaptable Sensory Vector**
/// in exact 1:1 parity with `gpu_trainer/train_multimap_v5.py` AND zero-drift compatible with
/// Gen 510 v4 TarMAC (`src/ai/Sensors.ts`) on all 157 combat, prompt, squad & mission features!
///
/// Layout:
///   - Bank 0 (0..19)   : Self vitals, armor, hitGrace, stamina, ammo, points, local vel, pitch, stance, perks
///   - Bank 1 (20..43)  : Top-3 nearest zombies x 8 (dist, right, fwd, -atan2 yawErr, pitchErr, 3D LoS, speed, closing)
///   - Bank 2 (44..55)  : 12-ray height-aware egocentric Wall Lidar (0..330 deg, 14m)
///   - Bank 3 (56..67)  : 12-sector 360-deg Zombie-Gap / Threat-Density Radar
///   - Bank 4 (68..79)  : Gaussian 3D Head Alignment, close/mid counts, power, loadout power, boss, round
///   - Bank 5 (80..91)  : Exact `[F]` Prompt-In-Front-Of-Me (one-hot kinds, cost, affordability, weaponDelta)
///   - Bank 6a (92..101): **NEW 100% MAP-AGNOSTIC 3D MULTI-FLOOR + RL^2 ADAPTATION SENSORS**
///                        (replaces hardcoded Bunker-04 GPS & 6-door bits! 4 floor-drop probes, ramp slope,
///                         vertical advantage over nearest zombie, hurt/hit RL^2 feedback & prev move cmd)
///   - Bank 6b (102..111): 3D navmesh-routed drop/door/station beacons + multi-floor elevation Y
///   - Bank 7 (112..149): Squad role, Field Upgrade, 3D mission vertical delta (`[119]`), 3 teammates x 10 sensors
///   - Bank 8 (150..167): 3-Step Mission + 3D navmesh waypoint bearing, all 3 Relays, Boss HP/Phase & Hazards
pub fn extract_adaptable_3d_sensors(
    op: &SensorOperator,
    map: &FacilityMap,
    zombies: &[SensorZombie],
    mates: &[SensorTeammate; 3],
    relays: &[SensorRelay; 3],
    mission_stage: f32,
    mission_target: Option<Vec3>,
    door_target: Option<Vec3>,
    upgrade_target: Option<Vec3>,
    prompt: &SensorPrompt,
    round: u32,
    power_on: bool,
    boss_phase_norm: f32,
    boss_hp_ratio: f32,
    in_hazard: f32,
    shockwave_incoming: f32,
    out: &mut [f32; NN_INPUT_SIZE],
) {
    out.fill(0.0);

    let eye_off = if op.is_downed {
        0.55
    } else if op.is_sliding {
        0.82
    } else if op.is_crouching {
        1.05
    } else {
        1.65
    };
    let eye = op.pos + Vec3::Y * eye_off;

    let sin_y = op.yaw.sin();
    let cos_y = op.yaw.cos();
    let fwd_x = -sin_y;
    let fwd_z = -cos_y;
    let right_x = cos_y;
    let right_z = -sin_y;

    let cos_p = op.pitch.cos();
    let look_x = fwd_x * cos_p;
    let look_y = op.pitch.sin();
    let look_z = fwd_z * cos_p;

    // -------------------------------------------------------------------------
    // Bank 0 (0..19): Self vitals, armor, stance, resources & kinesthetics (1:1 Gen 510!)
    // -------------------------------------------------------------------------
    out[0] = (op.hp / op.max_hp.max(1.0)).clamp(0.0, 1.0);
    out[1] = (op.armor / op.max_armor.max(1.0)).clamp(0.0, 1.0);
    out[2] = if op.hit_grace_active { 1.0 } else { 0.0 };
    out[3] = (op.stamina / op.max_stamina.max(1.0)).clamp(0.0, 1.0);
    out[4] = (op.mag_ammo as f32 / op.mag_size.max(1) as f32).clamp(0.0, 1.0);
    out[5] = (op.reserve_ammo as f32 / op.max_reserve.max(1) as f32).clamp(0.0, 1.0);
    out[6] = if op.is_reloading { 1.0 } else { 0.0 };
    out[7] = 0.0; // grenades
    out[8] = 0.0; // monkey bombs
    out[9] = (((op.points.max(0) as f32) / 250.0).ln_1p() / POINTS_LOG_DENOM).clamp(0.0, 1.0);
    out[10] = ((op.vel.x * right_x + op.vel.z * right_z) / MAX_PLAYER_VEL_NORM).clamp(-1.0, 1.0);
    out[11] = ((op.vel.x * fwd_x + op.vel.z * fwd_z) / MAX_PLAYER_VEL_NORM).clamp(-1.0, 1.0);
    out[12] = (op.pitch / MAX_PITCH_NORM).clamp(-1.0, 1.0);
    out[13] = op.stuck_score.clamp(0.0, 1.0);
    out[14] = if op.is_sliding { 1.0 } else { 0.0 };
    out[15] = if op.is_crouching { 1.0 } else { 0.0 };
    out[16] = if op.is_grounded { 1.0 } else { 0.0 };
    out[17] = if op.slide_ready { 1.0 } else { 0.0 };
    out[18] = if op.has_juggernog { 1.0 } else { 0.0 };
    out[19] = 0.0; // hasPhdSlider

    // -------------------------------------------------------------------------
    // Bank 1 (20..43): Top-3 nearest 3D zombies + Bank 3 (56..67) 12-Sector Radar + Gaussian Head Align
    // -------------------------------------------------------------------------
    let mut ranked: Vec<(f32, usize)> = Vec::with_capacity(zombies.len());
    let mut close_count = 0.0_f32;
    let mut mid_count = 0.0_f32;
    let mut best_head_align = 0.0_f32;
    let mut zgap = [0.0_f32; 12];
    let zgap_max_sq = ZGAP_MAX_RANGE * ZGAP_MAX_RANGE;
    let two_pi = std::f32::consts::TAU;
    let sector_half = std::f32::consts::PI / 12.0;
    let inv_sector_step = 6.0 / std::f32::consts::PI;

    for (idx, z) in zombies.iter().enumerate() {
        let dx = z.pos.x - op.pos.x;
        let dz = z.pos.z - op.pos.z;
        let dy_floor = z.pos.y - op.pos.y;
        let horiz_sq = dx * dx + dz * dz;
        // 3D floor-aware sorting distance so zombies on the same floor naturally rank ahead of other floors
        let dist3_sq = horiz_sq + (dy_floor * 1.45) * (dy_floor * 1.45);
        ranked.push((dist3_sq, idx));

        if dy_floor.abs() < 2.6 {
            if horiz_sq <= CLOSE_ZOMBIE_RADIUS_SQ {
                close_count += 1.0;
            }
            if horiz_sq <= MID_ZOMBIE_RADIUS_SQ {
                mid_count += 1.0;
            }
            if horiz_sq <= zgap_max_sq {
                let horiz_d = horiz_sq.sqrt();
                let local_r = dx * right_x + dz * right_z;
                let local_f = dx * fwd_x + dz * fwd_z;
                let mut ang = local_r.atan2(local_f);
                if ang < 0.0 {
                    ang += two_pi;
                }
                let sector = (((ang + sector_half) * inv_sector_step).floor() as usize) % 12;
                let prox = (1.0 - horiz_d / ZGAP_MAX_RANGE).max(0.0);
                zgap[sector] += prox * prox.sqrt();
            }
        }

        // Exact Gen 510 Gaussian 3D camera ray head alignment against authoritative hunched `head_pos`
        // (1:1 with `combat/weapons_sim.rs` 3-zone head hitbox; strict 3D wall-occluded LoS!)
        if horiz_sq <= HEAD_ALIGN_MAX_RANGE * HEAD_ALIGN_MAX_RANGE {
            let hdx = z.head_pos.x - eye.x;
            let hdy = z.head_pos.y - eye.y;
            let hdz = z.head_pos.z - eye.z;
            let d3_sq = hdx * hdx + hdy * hdy + hdz * hdz;
            if d3_sq > 1e-8 {
                let proj = hdx * look_x + hdy * look_y + hdz * look_z;
                if proj > 0.0 && proj * proj > 0.0625 * d3_sq {
                    let perp_sq = (d3_sq - proj * proj).max(0.0);
                    let sigma = 0.34 + z.body_radius * 0.22;
                    let align = (-perp_sq / (sigma * sigma)).exp();
                    if align > best_head_align && map.has_los(eye, z.head_pos) {
                        best_head_align = align;
                    }
                }
            }
        }
    }

    ranked.sort_by(|a, b| a.0.total_cmp(&b.0));

    for slot in 0..3 {
        let base = 20 + slot * 8;
        if slot < ranked.len() {
            let z = &zombies[ranked[slot].1];
            let dx = z.pos.x - op.pos.x;
            let dz = z.pos.z - op.pos.z;
            let horiz_d = (dx * dx + dz * dz).sqrt();
            let inv_d = if horiz_d > 1e-4 { 1.0 / horiz_d } else { 0.0 };
            let local_right = ((dx * right_x + dz * right_z) * inv_d).clamp(-1.0, 1.0);
            let local_fwd = ((dx * fwd_x + dz * fwd_z) * inv_d).clamp(-1.0, 1.0);

            // Aim yaw/pitch/LoS directly toward the authoritative hunched skull center `z.head_pos`
            // so Bank 1 (`out[23..25]`), Bank 4 (`out[68]`), animated mesh, and head hitbox agree 1:1.
            let hdx = z.head_pos.x - eye.x;
            let hdz = z.head_pos.z - eye.z;
            let h_horiz_d = (hdx * hdx + hdz * hdz).sqrt();
            let h_inv_d = if h_horiz_d > 1e-4 { 1.0 / h_horiz_d } else { 0.0 };
            let head_local_right = ((hdx * right_x + hdz * right_z) * h_inv_d).clamp(-1.0, 1.0);
            let head_local_fwd = ((hdx * fwd_x + hdz * fwd_z) * h_inv_d).clamp(-1.0, 1.0);

            // CRITICAL GEN 510 SIGN: yawErr = atan2(-localRight, localFwd) / PI!
            let yaw_err = (-head_local_right).atan2(head_local_fwd) / std::f32::consts::PI;
            let target_pitch = (z.head_pos.y - eye.y).atan2(h_horiz_d.max(0.25));
            let pitch_err = (target_pitch - op.pitch).clamp(-1.0, 1.0);
            let los = if map.has_los(eye, z.head_pos) {
                1.0
            } else {
                0.0
            };
            let spd_norm = (z.speed / MAX_ZOMBIE_SPEED_NORM).clamp(0.0, 1.0);
            let rel_vx = z.vel.x - op.vel.x;
            let rel_vz = z.vel.z - op.vel.z;
            let closing = if horiz_d > 0.1 {
                (-((rel_vx * dx + rel_vz * dz) / horiz_d) / MAX_CLOSING_VEL_NORM).clamp(-1.0, 1.0)
            } else {
                0.0
            };

            out[base] = (horiz_d / NEAR_ZOMBIE_MAX_RANGE).clamp(0.0, 1.0);
            out[base + 1] = local_right;
            out[base + 2] = local_fwd;
            out[base + 3] = yaw_err.clamp(-1.0, 1.0);
            out[base + 4] = pitch_err;
            out[base + 5] = los;
            out[base + 6] = spd_norm;
            out[base + 7] = closing;
        } else {
            out[base] = 1.0;
        }
    }

    // -------------------------------------------------------------------------
    // Bank 2 (44..55): Height-aware 12-Ray Egocentric Wall Lidar (0..330 deg, 14m)
    // -------------------------------------------------------------------------
    let lidar_y = op.pos.y + if op.is_sliding { 0.72 } else if op.is_crouching { 0.88 } else { 1.12 };
    let lidar_origin = Vec3::new(op.pos.x, lidar_y, op.pos.z);
    for r in 0..12 {
        let ang = (r as f32) * (std::f32::consts::PI / 6.0);
        let c = ang.cos();
        let s = ang.sin();
        let dx = fwd_x * c + right_x * s;
        let dz = fwd_z * c + right_z * s;
        let hit = map.raycast_world(lidar_origin, Vec3::new(dx, 0.0, dz), LIDAR_MAX_RANGE, false);
        out[44 + r] = (hit / LIDAR_MAX_RANGE).clamp(0.0, 1.0);
    }

    // -------------------------------------------------------------------------
    // Bank 3 (56..67): 12-Sector Zombie-Gap Radar (1:1 Gen 510!)
    // -------------------------------------------------------------------------
    for k in 0..12 {
        out[56 + k] = zgap[k].clamp(0.0, 1.0);
    }

    // -------------------------------------------------------------------------
    // Bank 4 (68..79): Combat, Loadout & World State (1:1 Gen 510!)
    // -------------------------------------------------------------------------
    out[68] = best_head_align.clamp(0.0, 1.0);
    out[69] = (close_count / 6.0).clamp(0.0, 1.0);
    out[70] = (mid_count / 12.0).clamp(0.0, 1.0);
    out[71] = if power_on { 1.0 } else { 0.0 };
    out[72] = op.weapon_power.clamp(0.0, 1.0);
    out[73] = (op.pap_tier as f32 / 3.0).clamp(0.0, 1.0);
    out[74] = op.alt_weapon_power.clamp(0.0, 1.0);
    out[75] = (op.owned_perks as f32 / 8.0).clamp(0.0, 1.0);
    out[76] = if boss_hp_ratio > 0.0 { 1.0 } else { 0.0 };
    out[77] = 0.0; // monkeyActive
    out[78] = (round as f32 / 25.0).clamp(0.0, 1.0);
    out[79] = 0.0; // claimReady

    // -------------------------------------------------------------------------
    // Bank 5 (80..91): Exact [F] Prompt-In-Front-Of-Me (1:1 Gen 510!)
    // -------------------------------------------------------------------------
    let has_pr = prompt.kind != SensorPromptKind::None;
    out[80] = if has_pr { 1.0 } else { 0.0 };
    out[81] = if has_pr && prompt.can_afford { 1.0 } else { 0.0 };
    out[82] = if has_pr {
        (((prompt.cost.max(0) as f32) / 250.0).ln_1p() / POINTS_LOG_DENOM).clamp(0.0, 1.0)
    } else {
        0.0
    };
    out[83] = if prompt.kind == SensorPromptKind::Door { 1.0 } else { 0.0 };
    out[84] = if prompt.kind == SensorPromptKind::Power || prompt.kind == SensorPromptKind::Relay {
        1.0
    } else {
        0.0
    };
    out[85] = if prompt.kind == SensorPromptKind::Perk { 1.0 } else { 0.0 };
    out[86] = if prompt.kind == SensorPromptKind::Pap { 1.0 } else { 0.0 };
    out[87] = if prompt.kind == SensorPromptKind::ArmorBench { 1.0 } else { 0.0 };
    out[88] = if prompt.kind == SensorPromptKind::AmmoRefill { 1.0 } else { 0.0 };
    out[89] = if prompt.kind == SensorPromptKind::WallbuyGun { 1.0 } else { 0.0 };
    out[90] = if prompt.kind == SensorPromptKind::Revive { 1.0 } else { 0.0 };
    out[91] = if has_pr { prompt.weapon_delta.clamp(-1.0, 1.0) } else { 0.0 };

    // -------------------------------------------------------------------------
    // Bank 6a (92..101): 100% MAP-AGNOSTIC 3D MULTI-FLOOR + RL^2 ADAPTATION SENSORS!
    // Replaces ONLY the 10 hardcoded Bunker-04 GPS + door-mask indices [92..101]!
    // -------------------------------------------------------------------------
    out[92] = map.probe_floor_delta(op.pos.x + fwd_x * 2.2, op.pos.y, op.pos.z + fwd_z * 2.2);
    out[93] = map.probe_floor_delta(op.pos.x + right_x * 2.2, op.pos.y, op.pos.z + right_z * 2.2);
    out[94] = map.probe_floor_delta(op.pos.x - fwd_x * 2.2, op.pos.y, op.pos.z - fwd_z * 2.2);
    out[95] = map.probe_floor_delta(op.pos.x - right_x * 2.2, op.pos.y, op.pos.z - right_z * 2.2);
    let y_ahead = map.resolve_support_y(op.pos.x + fwd_x * 0.9, op.pos.y, op.pos.z + fwd_z * 0.9, 0.75);
    out[96] = ((y_ahead - op.pos.y) / 0.8).clamp(-1.0, 1.0);
    out[97] = if !ranked.is_empty() {
        ((op.pos.y - zombies[ranked[0].1].pos.y) / 4.2).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    out[98] = op.hurt_recent.clamp(0.0, 1.0);
    out[99] = op.hit_confirmed_recent.clamp(0.0, 1.0);
    out[100] = op.prev_move_fwd.clamp(-1.0, 1.0);
    out[101] = op.prev_move_str.clamp(-1.0, 1.0);

    // -------------------------------------------------------------------------
    // Bank 6b (102..111): 3D Navmesh-Routed Egocentric Proximity Beacons & Elevation Y
    // -------------------------------------------------------------------------
    // 102..104: Nearest Power-Up Drop (unused in slice -> dist=1.0)
    out[102] = 1.0;

    // 105..107: Nearest Closed Border Door (3D navmesh-routed!)
    if let Some(dtgt) = door_target {
        let (wp, path_d) = map.next_waypoint_3d(op.pos, dtgt);
        let ddx = wp.x - op.pos.x;
        let ddz = wp.z - op.pos.z;
        let hd = (ddx * ddx + ddz * ddz).sqrt();
        let inv = if hd > 1e-4 { 1.0 / hd } else { 0.0 };
        out[105] = (path_d / BEACON_MAX_RANGE).clamp(0.0, 1.0);
        out[106] = ((ddx * right_x + ddz * right_z) * inv).clamp(-1.0, 1.0);
        out[107] = ((ddx * fwd_x + ddz * fwd_z) * inv).clamp(-1.0, 1.0);
    } else {
        out[105] = 1.0;
    }

    // 108..110: Nearest Available Upgrade Station (3D navmesh-routed!)
    if let Some(utgt) = upgrade_target {
        let (wp, path_d) = map.next_waypoint_3d(op.pos, utgt);
        let sdx = wp.x - op.pos.x;
        let sdz = wp.z - op.pos.z;
        let hd = (sdx * sdx + sdz * sdz).sqrt();
        let inv = if hd > 1e-4 { 1.0 / hd } else { 0.0 };
        out[108] = (path_d / BEACON_MAX_RANGE).clamp(0.0, 1.0);
        out[109] = ((sdx * right_x + sdz * right_z) * inv).clamp(-1.0, 1.0);
        out[110] = ((sdx * fwd_x + sdz * fwd_z) * inv).clamp(-1.0, 1.0);
    } else {
        out[108] = 1.0;
    }

    // 111: Normalized multi-floor elevation Y (-1 sub-level, 0 ground, +1 upper catwalk)
    out[111] = (op.pos.y / 4.2).clamp(-1.0, 1.0);

    // -------------------------------------------------------------------------
    // Bank 7 (112..149): Squad Role, Field Upgrade, 3D Mission Vertical Delta & 3 Teammates (1:1 Gen 510!)
    // -------------------------------------------------------------------------
    if op.role_idx < 4 {
        out[112 + op.role_idx] = 1.0;
    }
    out[116] = op.field_charge.clamp(0.0, 1.0);
    out[117] = if op.field_active { 1.0 } else { 0.0 };
    out[118] = if op.is_downed { 1.0 } else { 0.0 };

    // 150..153 + 119: Compute 3D navmesh-routed mission target once
    out[150] = mission_stage.clamp(0.0, 1.0);
    if let Some(mt) = mission_target {
        let (wp, path_dist) = map.next_waypoint_3d(op.pos, mt);
        let odx = wp.x - op.pos.x;
        let odz = wp.z - op.pos.z;
        let hd = (odx * odx + odz * odz).sqrt();
        let inv = if hd > 1e-4 { 1.0 / hd } else { 0.0 };
        out[119] = ((wp.y - op.pos.y) / 4.2).clamp(-1.0, 1.0);
        out[151] = (path_dist / 45.0).clamp(0.0, 1.0);
        out[152] = ((odx * right_x + odz * right_z) * inv).clamp(-1.0, 1.0);
        out[153] = ((odx * fwd_x + odz * fwd_z) * inv).clamp(-1.0, 1.0);
    } else {
        out[119] = 0.0;
        out[151] = 1.0;
    }

    for (m_idx, m) in mates.iter().enumerate() {
        let base = 120 + m_idx * 10;
        let mdx = m.pos.x - op.pos.x;
        let mdz = m.pos.z - op.pos.z;
        let hd = (mdx * mdx + mdz * mdz).sqrt();
        let inv = if hd > 1e-4 { 1.0 / hd } else { 0.0 };
        let dist3 = m.pos.distance(op.pos);
        out[base] = (dist3 / 45.0).clamp(0.0, 1.0);
        out[base + 1] = ((mdx * right_x + mdz * right_z) * inv).clamp(-1.0, 1.0);
        out[base + 2] = ((mdx * fwd_x + mdz * fwd_z) * inv).clamp(-1.0, 1.0);
        out[base + 3] = if m.is_downed {
            -1.0
        } else {
            m.hp_ratio.clamp(0.0, 1.0)
        };
        out[base + 4] = (((m.points.max(0) as f32) / 250.0).ln_1p() / POINTS_LOG_DENOM).clamp(0.0, 1.0);
        out[base + 5] = m.field_charge.clamp(0.0, 1.0);
        out[base + 6] = if m.field_active { 1.0 } else { 0.0 };
        out[base + 7] = if m.is_reloading { 1.0 } else { 0.0 };
        out[base + 8] = m.threat_pressure.clamp(0.0, 1.0);
        out[base + 9] = if m.is_downed {
            m.bleedout_ratio.clamp(0.0, 1.0)
        } else {
            0.0
        };
    }

    // -------------------------------------------------------------------------
    // Bank 8 (154..167): All 3 Containment Relays, Boss HP/Phase & Hazards (1:1 Gen 510!)
    // -------------------------------------------------------------------------
    for (r_idx, rel) in relays.iter().enumerate() {
        let base = 154 + r_idx * 3;
        out[base] = (rel.state as f32 / 3.0).clamp(0.0, 1.0);
        out[base + 1] = rel.progress.clamp(0.0, 1.0);
        out[base + 2] = (op.pos.distance(rel.pos) / 45.0).clamp(0.0, 1.0);
    }

    out[163] = boss_phase_norm.clamp(0.0, 1.0);
    out[164] = boss_hp_ratio.clamp(0.0, 1.0);
    out[165] = in_hazard.clamp(0.0, 1.0);
    out[166] = shockwave_incoming.clamp(0.0, 1.0);
    out[167] = 0.0;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::components::ZombieKind;
    use crate::core::queries::zombie_head_world_pos;

    fn sample_operator(pos: Vec3, yaw: f32) -> SensorOperator {
        SensorOperator {
            role_idx: 0,
            pos,
            vel: Vec3::ZERO,
            yaw,
            pitch: 0.0,
            hp: 150.0,
            max_hp: 150.0,
            armor: 100.0,
            max_armor: 150.0,
            hit_grace_active: false,
            stamina: 100.0,
            max_stamina: 100.0,
            points: 1250,
            mag_ammo: 10,
            mag_size: 10,
            reserve_ammo: 110,
            max_reserve: 110,
            is_reloading: false,
            is_grounded: true,
            is_crouching: false,
            is_sliding: false,
            slide_ready: true,
            has_juggernog: false,
            owned_perks: 0,
            is_downed: false,
            field_charge: 0.5,
            field_active: false,
            weapon_power: 0.315,
            pap_tier: 0,
            alt_weapon_power: 0.154,
            stuck_score: 0.0,
            hurt_recent: 0.75,
            hit_confirmed_recent: 0.50,
            prev_move_fwd: 0.80,
            prev_move_str: -0.40,
        }
    }

    fn default_mates(pos: Vec3) -> [SensorTeammate; 3] {
        [SensorTeammate {
            pos,
            hp_ratio: 1.0,
            points: 500,
            field_charge: 0.35,
            field_active: false,
            is_downed: false,
            is_reloading: false,
            bleedout_ratio: 1.0,
            threat_pressure: 0.0,
        }; 3]
    }

    fn default_relays() -> [SensorRelay; 3] {
        [
            SensorRelay {
                pos: Vec3::new(17.5, 0.0, 2.0),
                state: 1,
                progress: 0.0,
            },
            SensorRelay {
                pos: Vec3::new(-9.5, 0.0, -23.5),
                state: 1,
                progress: 0.0,
            },
            SensorRelay {
                pos: Vec3::new(0.0, -4.2, 4.8),
                state: 1,
                progress: 0.0,
            },
        ]
    }

    #[test]
    fn verifies_168_dim_sensor_contract_and_yaw_sign() {
        let map = FacilityMap::load_from_file("assets/maps/facility_lazarus.json")
            .expect("facility_lazarus.json must exist");

        // Operator in open Courtyard facing North (yaw = 0 -> fwd = -Z, right = +X)
        let op = sample_operator(Vec3::new(0.0, 0.0, 18.0), 0.0);
        let zombies = [
            // Slot 0 (4.0m dead ahead, facing operator -> yaw = PI, hunched head_pos forward toward operator)
            SensorZombie {
                pos: Vec3::new(0.0, 0.0, 14.0),
                vel: Vec3::new(0.0, 0.0, 3.0),
                head_pos: zombie_head_world_pos(
                    ZombieKind::Trooper,
                    Vec3::new(0.0, 0.0, 14.0),
                    std::f32::consts::PI,
                    1.82,
                ),
                head_y: 1.82,
                body_radius: 0.42,
                speed: 3.0,
                hp_ratio: 1.0,
                is_boss: false,
            },
            // Slot 1 (~8.06m to the LEFT / -X, clear 3D LoS -> must give POSITIVE yaw_err!)
            SensorZombie {
                pos: Vec3::new(-4.0, 0.0, 11.0),
                vel: Vec3::ZERO,
                head_pos: zombie_head_world_pos(
                    ZombieKind::Trooper,
                    Vec3::new(-4.0, 0.0, 11.0),
                    std::f32::consts::PI,
                    1.82,
                ),
                head_y: 1.82,
                body_radius: 0.42,
                speed: 3.0,
                hp_ratio: 1.0,
                is_boss: false,
            },
            // Slot 2 (~19.7m behind solid West Armory partition wall -> must give LoS = 0.0!)
            SensorZombie {
                pos: Vec3::new(-18.0, 0.0, 10.0),
                vel: Vec3::ZERO,
                head_pos: zombie_head_world_pos(
                    ZombieKind::Trooper,
                    Vec3::new(-18.0, 0.0, 10.0),
                    std::f32::consts::PI,
                    1.82,
                ),
                head_y: 1.82,
                body_radius: 0.42,
                speed: 3.0,
                hp_ratio: 1.0,
                is_boss: false,
            },
        ];

        let prompt = SensorPrompt {
            kind: SensorPromptKind::Door,
            can_afford: true,
            cost: 750,
            weapon_delta: 0.0,
        };
        let mut out = [0.0_f32; NN_INPUT_SIZE];
        extract_adaptable_3d_sensors(
            &op,
            &map,
            &zombies,
            &default_mates(Vec3::new(2.0, 0.0, 19.0)),
            &default_relays(),
            0.0,
            Some(Vec3::new(0.0, 0.0, -26.8)),
            Some(Vec3::new(-14.0, 0.0, 14.5)),
            Some(Vec3::new(-11.5, 0.0, 23.0)),
            &prompt,
            1,
            false,
            0.0,
            0.0,
            0.0,
            0.0,
            &mut out,
        );

        // All 168 channels must be finite and within normalized bounds
        for (i, &v) in out.iter().enumerate() {
            assert!(v.is_finite(), "sensor[{}] was non-finite: {}", i, v);
            assert!(
                (-1.001..=1.001).contains(&v),
                "sensor[{}] out of normalized [-1, 1] range: {}",
                i,
                v
            );
        }

        // Slot 0: 4.0m dead ahead
        assert!((out[20] - (4.0 / NEAR_ZOMBIE_MAX_RANGE)).abs() < 1e-4);
        assert!(out[21].abs() < 1e-4, "ahead zombie local_right must be 0");
        assert!((out[22] - 1.0).abs() < 1e-4, "ahead zombie local_fwd must be 1");
        assert!(out[23].abs() < 1e-4, "ahead zombie yaw_err must be 0");
        assert_eq!(out[25], 1.0, "ahead zombie must have clear 3D LoS");
        assert!(out[27] > 0.3, "approaching zombie must have positive closing vel");
        assert!(
            out[68] > 0.82,
            "Gaussian head alignment at level eye height (1.65m vs 1.82m skull) should exceed 0.82, got {}",
            out[68]
        );
        assert!(
            out[24] > 0.03,
            "level eye (1.65m) looking at 1.82m Trooper skull must report positive upward pitch_err, got {}",
            out[24]
        );

        // Slot 1: CRITICAL Gen 510 yaw sign check (target to LEFT => local_right < 0, yaw_err > 0)
        assert!(out[29] < -0.4, "left zombie local_right must be negative, got {}", out[29]);
        assert!(
            out[31] > 0.1,
            "CRITICAL GEN 510 SIGN: left zombie yaw_err must be POSITIVE, got {}",
            out[31]
        );
        assert_eq!(out[33], 1.0, "left courtyard zombie must have clear 3D LoS");

        // Slot 2: Wall-occluded behind West Armory partition
        assert_eq!(out[41], 0.0, "zombie behind solid wall_part_w_2 must have LoS = 0.0");

        // Close/mid threat density + Bank 5 Door prompt + Bank 6a RL^2 adaptation channels
        assert!((out[69] - (1.0 / 6.0)).abs() < 1e-4);
        assert!((out[70] - (2.0 / 12.0)).abs() < 1e-4);
        assert_eq!(out[80], 1.0);
        assert_eq!(out[81], 1.0);
        assert_eq!(out[83], 1.0);
        assert!((out[98] - 0.75).abs() < 1e-5);
        assert!((out[99] - 0.50).abs() < 1e-5);
        assert!((out[100] - 0.80).abs() < 1e-5);
        assert!((out[101] - (-0.40)).abs() < 1e-5);
        assert_eq!(out[112], 1.0, "role 0 one-hot must be active");

        // Multi-floor ramp slope probe (climbing stair_up_west facing North)
        let ramp_op = sample_operator(Vec3::new(-12.0, 2.1, 7.0), 0.0);
        let mut ramp_out = [0.0_f32; NN_INPUT_SIZE];
        extract_adaptable_3d_sensors(
            &ramp_op,
            &map,
            &[],
            &default_mates(ramp_op.pos),
            &default_relays(),
            0.0,
            None,
            None,
            None,
            &SensorPrompt::default(),
            1,
            false,
            0.0,
            0.0,
            0.0,
            0.0,
            &mut ramp_out,
        );
        assert!(
            ramp_out[96] > 0.30,
            "climbing stair_up_west must yield positive uphill slope out[96], got {}",
            ramp_out[96]
        );
        assert!((ramp_out[111] - 0.5).abs() < 0.05);

        // Multi-floor drop-off probe (Upper Catwalk jump-drop gap facing East / +X -> yaw = -PI/2)
        let ledge_op = sample_operator(Vec3::new(-11.0, 4.2, -4.5), -std::f32::consts::FRAC_PI_2);
        let mut ledge_out = [0.0_f32; NN_INPUT_SIZE];
        extract_adaptable_3d_sensors(
            &ledge_op,
            &map,
            &[],
            &default_mates(ledge_op.pos),
            &default_relays(),
            0.0,
            None,
            None,
            None,
            &SensorPrompt::default(),
            1,
            false,
            0.0,
            0.0,
            0.0,
            0.0,
            &mut ledge_out,
        );
        assert!(
            ledge_out[92] < -0.5,
            "forward probe over Atrium drop-ledge must detect drop < -0.5, got {}",
            ledge_out[92]
        );
        assert!((ledge_out[111] - 1.0).abs() < 1e-4);

        // Hunched skull alignment check: side-facing Brute (+0.16m lean toward +X, head_y = 2.15)
        let hunched_pos = Vec3::new(0.0, 0.0, 14.0);
        let hunched_head = zombie_head_world_pos(
            ZombieKind::Brute,
            hunched_pos,
            -std::f32::consts::FRAC_PI_2,
            2.15,
        );
        assert!(
            (hunched_head.x - 0.16).abs() < 1e-4 && (hunched_head.y - 2.15).abs() < 1e-4,
            "Brute forward lean must shift skull +0.16m along +X: {:?}",
            hunched_head
        );
        let hunched_z = [SensorZombie {
            pos: hunched_pos,
            vel: Vec3::ZERO,
            head_pos: hunched_head,
            head_y: 2.15,
            body_radius: 0.56,
            speed: 2.0,
            hp_ratio: 1.0,
            is_boss: false,
        }];
        let eye = op.pos + Vec3::Y * 1.65;
        let to_head = hunched_head - eye;
        let aim_yaw = (-to_head.x).atan2(-to_head.z);
        let aim_pitch = to_head.y.atan2((to_head.x * to_head.x + to_head.z * to_head.z).sqrt());
        let mut aimed_op = sample_operator(op.pos, aim_yaw);
        aimed_op.pitch = aim_pitch;
        let mut aimed_out = [0.0_f32; NN_INPUT_SIZE];
        extract_adaptable_3d_sensors(
            &aimed_op,
            &map,
            &hunched_z,
            &default_mates(op.pos),
            &default_relays(),
            0.0,
            None,
            None,
            None,
            &SensorPrompt::default(),
            1,
            false,
            0.0,
            0.0,
            0.0,
            0.0,
            &mut aimed_out,
        );
        assert!(
            aimed_out[68] > 0.999 && aimed_out[23].abs() < 1e-4 && aimed_out[24].abs() < 1e-4,
            "aiming directly at hunched skull must yield peak head_align ~1.0 & zero err, got align={} yaw_err={} pitch_err={}",
            aimed_out[68],
            aimed_out[23],
            aimed_out[24]
        );

        // Aiming straight at upright body center (yaw=0) lags behind the +X forward skull lean
        let mut upright_op = sample_operator(op.pos, 0.0);
        upright_op.pitch = (2.15 - 1.65_f32).atan2(4.0);
        let mut upright_out = [0.0_f32; NN_INPUT_SIZE];
        extract_adaptable_3d_sensors(
            &upright_op,
            &map,
            &hunched_z,
            &default_mates(op.pos),
            &default_relays(),
            0.0,
            None,
            None,
            None,
            &SensorPrompt::default(),
            1,
            false,
            0.0,
            0.0,
            0.0,
            0.0,
            &mut upright_out,
        );
        assert!(
            upright_out[68] < aimed_out[68] && upright_out[23] < -0.005,
            "upright aim must trail hunched +X skull (yaw_err < 0 to turn right), got align={} yaw_err={}",
            upright_out[68],
            upright_out[23]
        );
    }

    #[test]
    fn verifies_facility_map_ai_integrity() {
        let mut map = FacilityMap::load_from_file("assets/maps/facility_lazarus.json")
            .expect("facility_lazarus.json must exist");

        // Immutable GEN 550 v5 trained map topology invariants
        assert_eq!(map.data.walkable_surfaces.len(), 18, "expected 18 walkable surfaces");
        assert_eq!(map.data.doors.len(), 4, "expected 4 blast doors");
        assert_eq!(map.data.nav_nodes.len(), 37, "expected 37 3D nav nodes");
        assert_eq!(map.data.nav_edges.len(), 48, "expected 48 3D nav edges");
        assert_eq!(map.data.relays.len(), 3, "expected 3 containment relays");
        assert_eq!(map.data.squad_spawns.len(), 4, "expected 4 squad spawns");

        // Exact door array order required by map.rs::is_edge_passable
        let door_ids: Vec<&str> = map.data.doors.iter().map(|d| d.id.as_str()).collect();
        assert_eq!(
            door_ids,
            vec![
                "door_armory",
                "door_biolab",
                "door_armory_north",
                "door_biolab_north"
            ],
            "door index order must stay locked for A* zone gating"
        );

        // Railings & stair guardrails must remain shoot-through for cross-floor combat LoS
        let mut rail_count = 0usize;
        for c in &map.data.colliders {
            if c.tag == "railing" || c.tag == "stair_rail" {
                rail_count += 1;
                assert!(
                    !c.blocks_bullets,
                    "railing collider '{}' must keep blocks_bullets = false",
                    c.id
                );
            }
        }
        assert!(rail_count >= 23, "expected >= 23 shoot-through railings, got {}", rail_count);

        // Every single 3D nav node must rest on a walkable surface and clear all static colliders
        for n in &map.data.nav_nodes {
            let sy = map.resolve_support_y(n.x, n.y, n.z, 0.72);
            assert!(
                (sy - n.y).abs() < 0.25,
                "nav_node {} ({}) at ({}, {}, {}) lacks walkable support (got y={})",
                n.id,
                n.zone,
                n.x,
                n.y,
                n.z,
                sy
            );
            let p = Vec3::new(n.x, n.y, n.z);
            let resolved = map.resolve_horizontal(p, 0.38, 1.85);
            let shift = Vec2::new(resolved.x - p.x, resolved.z - p.z).length();
            assert!(
                shift < 0.05,
                "nav_node {} ({}) blocked by collider (pushed {:.3}m)",
                n.id,
                n.zone,
                shift
            );
        }

        // Cross-floor 3D A* reachability (Ground -> Power, Upper Overlook PaP, Sub-Level Vault)
        let start = Vec3::new(0.0, 0.0, 20.0);
        let power = Vec3::new(
            map.data.power_switch.x,
            map.data.power_switch.y,
            map.data.power_switch.z,
        );
        let pap = Vec3::new(
            map.data.pack_a_punch.x,
            map.data.pack_a_punch.y,
            map.data.pack_a_punch.z,
        );
        let vault_relay = Vec3::new(0.0, -4.2, 4.8);
        for (label, goal) in [("Power", power), ("Pack-a-Punch", pap), ("VaultRelay", vault_relay)] {
            let (wp, dist) = map.next_waypoint_3d(start, goal);
            assert!(
                wp.is_finite() && dist > 15.0 && dist < 120.0,
                "3D A* route to {} invalid: wp={:?}, dist={}",
                label,
                wp,
                dist
            );
        }

        // Closed blast doors block Armory nav edges; breaching door 0 opens clean routing
        let armory = Vec3::new(-18.0, 0.0, 5.0);
        assert!(
            !map.is_reachable_3d(start, armory),
            "locked armory must report is_reachable_3d == false"
        );
        let (closed_wp, _) = map.next_waypoint_3d(start, armory);
        assert!(
            closed_wp.distance(armory) < 1e-3,
            "closed door_armory must block A* into armory"
        );
        map.door_open[0] = true;
        assert!(
            map.is_reachable_3d(start, armory),
            "breaching door_armory must report is_reachable_3d == true"
        );
        let (open_wp, open_dist) = map.next_waypoint_3d(start, armory);
        assert!(
            open_wp.distance(armory) > 1.0 && open_dist >= start.distance(armory) * 0.9,
            "breaching door_armory must route cleanly via navmesh (wp={:?}, dist={})",
            open_wp,
            open_dist
        );
    }
}
