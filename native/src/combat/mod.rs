pub mod explosives;
pub mod interact;
pub mod movement;
pub mod recoil;
pub mod waves;
pub mod weapons_sim;
pub mod zombies;

use bevy::prelude::*;
use bevy::transform::TransformSystem;

use crate::core::components::ShockwaveRingFx;
use crate::core::events::{MatchResetEvent, PlayerDamagedEvent};
use crate::core::state::{
    CameraRigState, FloorMaterialKind, OperatorState, PlayerMovementState,
};
use crate::core::{FrameSet, SimSet};
use crate::map::FacilityMap;

pub const GRAVITY: f32 = -17.0;
pub const JUMP_VEL: f32 = 5.85;
pub const BASE_WALK_SPEED: f32 = 5.25;
pub const SPRINT_MULT: f32 = 1.50;
pub const CROUCH_MULT: f32 = 0.62;
pub const SLIDE_SPEED: f32 = 10.6;
pub const SLIDE_DUR: f32 = 0.62;
pub const PLAYER_RADIUS: f32 = 0.38;

/// Internal runtime state owned exclusively by `CombatPlugin` (never exposed outside `combat/`).
#[derive(Resource, Debug, Clone)]
pub struct CombatRuntimeState {
    pub prev_human_pitch: f32,
    pub human_pitch_initialized: bool,
    pub reload_is_empty: [bool; 4],
    pub footstep_accum: [f32; 4],
    pub human_lunge_timer: f32,
    pub human_lunge_dir: Vec3,
    pub grenade_cooking: bool,
    /// Latched human semi-auto trigger click that survives `sprint_to_fire_timer` cleanly!
    pub human_semi_fire_timer: f32,
    /// Per-operator purchase debounce so holding `[F]` never double-triggers transactions.
    pub interact_purchase_cd: [f32; 4],
}

impl Default for CombatRuntimeState {
    fn default() -> Self {
        Self {
            prev_human_pitch: 0.0,
            human_pitch_initialized: false,
            reload_is_empty: [false; 4],
            footstep_accum: [0.0; 4],
            human_lunge_timer: 0.0,
            human_lunge_dir: Vec3::ZERO,
            grenade_cooking: false,
            human_semi_fire_timer: 0.0,
            interact_purchase_cd: [0.0; 4],
        }
    }
}

/// Per-zombie navigation, stuck-recovery, straggler relocation & melee windup state.
#[derive(Component, Debug, Clone)]
pub struct ZombieNavState {
    pub last_progress_pos: Vec3,
    pub stuck_secs: f32,
    pub unseen_far_secs: f32,
    pub tangent_sign: f32,
    pub melee_windup: f32,
    pub melee_target: Option<usize>,
}

impl ZombieNavState {
    pub fn new(spawn_pos: Vec3) -> Self {
        Self {
            last_progress_pos: spawn_pos,
            stuck_secs: 0.0,
            unseen_far_secs: 0.0,
            tangent_sign: 1.0,
            melee_windup: 0.0,
            melee_target: None,
        }
    }
}

/// Active physical Frag Grenade projectile with 3D multi-floor bounce physics.
#[derive(Component, Debug, Clone)]
pub struct GrenadeEntity {
    pub owner_idx: usize,
    pub pos: Vec3,
    pub vel: Vec3,
    pub fuse: f32,
    pub bounce_cd: f32,
}

/// Active Ring of Fire Field Upgrade zone buffing all squadmates inside its perimeter.
#[derive(Component, Debug, Clone)]
pub struct RingOfFireZone {
    pub origin: Vec3,
    pub radius: f32,
    pub timer: f32,
}

/// Full AAA Combat, Movement, Gunplay, Explosives, Interactions, Waves & Zombie Simulation Plugin.
pub struct CombatPlugin;

impl Plugin for CombatPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<CombatRuntimeState>()
            .add_systems(
                FixedUpdate,
                movement::step_operator_movement.in_set(SimSet::Movement),
            )
            .add_systems(
                FixedUpdate,
                (
                    recoil::step_recoil_and_handling,
                    weapons_sim::step_weapon_fire_and_melee,
                    explosives::step_grenades_and_field_upgrades,
                )
                    .chain()
                    .in_set(SimSet::Combat),
            )
            .add_systems(
                FixedUpdate,
                interact::step_interactions_and_prompts.in_set(SimSet::Interaction),
            )
            .add_systems(
                FixedUpdate,
                (
                    waves::step_relays_and_waves,
                    zombies::step_zombies_and_boss,
                    zombies::step_shockwave_damage,
                )
                    .chain()
                    .in_set(SimSet::WorldLogic),
            )
            // Drain SpawnZombieRequest unconditionally in PostUpdate before TransformPropagate
            // so both FixedUpdate waves and Update ProofCapture spawn with zero >120Hz drops.
            .add_systems(
                PostUpdate,
                waves::drain_spawn_zombie_requests.before(TransformSystem::TransformPropagate),
            )
            .add_systems(
                Update,
                (waves::tick_dying_zombies, handle_combat_match_reset).after(FrameSet::Lifecycle),
            );
    }
}

fn handle_combat_match_reset(
    mut reset_ev: EventReader<MatchResetEvent>,
    mut commands: Commands,
    mut runtime: ResMut<CombatRuntimeState>,
    ring_q: Query<Entity, With<ShockwaveRingFx>>,
    grenade_q: Query<Entity, With<GrenadeEntity>>,
    rof_q: Query<Entity, With<RingOfFireZone>>,
) {
    for _ in reset_ev.read() {
        *runtime = CombatRuntimeState::default();
        for e in ring_q.iter() {
            commands.entity(e).despawn_recursive();
        }
        for e in grenade_q.iter() {
            commands.entity(e).despawn_recursive();
        }
        for e in rof_q.iter() {
            commands.entity(e).despawn_recursive();
        }
    }
}

/// Exact analytical critically-damped 2nd-order spring step (zeta = 1.0).
/// Unconditionally stable for any `dt > 0` with zero overshoot.
#[inline]
pub fn step_spring_critical(val: &mut f32, vel: &mut f32, target: f32, omega: f32, dt: f32) {
    let x = *val - target;
    let e = (-omega * dt).exp();
    let c1 = x;
    let c2 = *vel + omega * x;
    *val = target + (c1 + c2 * dt) * e;
    *vel = (c2 - omega * (c1 + c2 * dt)) * e;
}

/// Classifies the physical surface beneath an operator from `FacilityMap::data.walkable_surfaces`.
pub fn classify_floor_material(map: &FacilityMap, pos: Vec3) -> FloorMaterialKind {
    let mut best_y = -999.0_f32;
    let mut best_id: Option<&str> = None;
    for s in &map.data.walkable_surfaces {
        if !s.contains_xz(pos.x, pos.z, 0.25) {
            continue;
        }
        let sy = s.height_at(pos.z);
        if sy <= pos.y + 0.72 && sy > best_y {
            best_y = sy;
            best_id = Some(s.id.as_str());
        }
    }
    if let Some(id) = best_id {
        if id.contains("catwalk")
            || id.contains("overlook")
            || id.contains("bridge")
            || id.contains("stair_up")
        {
            return FloorMaterialKind::MetalGrate;
        }
        if id.contains("reactor") || id.contains("ramp_down") {
            return FloorMaterialKind::WetSteel;
        }
        return FloorMaterialKind::Concrete;
    }
    if pos.y > 2.0 {
        FloorMaterialKind::MetalGrate
    } else if pos.y < -2.0 {
        FloorMaterialKind::WetSteel
    } else {
        FloorMaterialKind::Concrete
    }
}

/// Applies damage to an operator, computes exact 360° camera-relative bearing (`[-PI, PI]`),
/// and injects directional armor-scaled aim-punch + trauma for human operators only.
pub fn apply_damage_to_operator(
    op: &mut OperatorState,
    dmg: f32,
    source_world_pos: Vec3,
    is_shockwave: bool,
    mut move_state: Option<&mut PlayerMovementState>,
    mut rig: Option<&mut CameraRigState>,
) -> Option<PlayerDamagedEvent> {
    if op.is_downed {
        return None;
    }
    op.hurt_cd = 0.0;
    op.hurt_flash = 1.0;
    op.last_damage_world_pos = source_world_pos;
    op.last_damage_timer = 1.25;

    let mut rem = dmg;
    let mut armor_absorbed = 0.0_f32;
    let prev_armor = op.armor;
    if op.armor > 0.0 {
        armor_absorbed = (rem * 0.55).min(op.armor);
        op.armor -= armor_absorbed;
        rem -= armor_absorbed;
    }
    let armor_broke = prev_armor > 0.0 && op.armor <= 0.0;
    op.hp -= rem;
    let mut downed = false;
    if op.hp <= 0.0 {
        op.hp = 0.0;
        op.is_downed = true;
        op.bleedout_timer = 30.0;
        op.revive_progress = 0.0;
        downed = true;
    }

    // Exact camera-relative bearing in [-PI, PI] (0=front, +PI/2=right, -PI/2=left, ±PI=rear)
    let delta = source_world_pos - op.pos;
    let fwd = Vec2::new(-op.yaw.sin(), -op.yaw.cos());
    let right = Vec2::new(op.yaw.cos(), -op.yaw.sin());
    let d2 = Vec2::new(delta.x, delta.z);
    let relative_bearing_rad = if d2.length_squared() > 1e-4 {
        d2.dot(right).atan2(d2.dot(fwd))
    } else {
        0.0
    };

    // Human-only directional aim-punch & camera trauma (AI bots keep 100% clean learned aim!)
    if op.is_human {
        let armor_scale = if prev_armor > 0.0 { 0.50 } else { 1.0 };
        let strength = (dmg / 36.0).clamp(0.40, 1.65) * armor_scale * if is_shockwave { 1.25 } else { 1.0 };
        if let Some(ref mut ms) = move_state {
            // Upward jolt + roll/yaw snapping away from blow direction
            ms.aim_punch_vel.x += 1.65 * strength;
            ms.aim_punch_vel.y += -relative_bearing_rad.sin() * 0.95 * strength;
            ms.aim_punch_vel.z += -relative_bearing_rad.sin() * 2.15 * strength;
            if is_shockwave {
                ms.fov_offset_vel -= 18.0;
            }
        }
        if let Some(ref mut r) = rig {
            r.shake_trauma = (r.shake_trauma + 0.34 * strength).min(0.95);
            r.trauma_aberration = (r.trauma_aberration + 0.45 * strength).min(1.0);
        }
    }

    Some(PlayerDamagedEvent {
        operator_idx: op.idx,
        damage: dmg,
        armor_absorbed,
        armor_broke,
        source_world_pos,
        relative_bearing_rad,
        is_shockwave,
        downed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verifies_critical_spring_stability_and_zero_overshoot() {
        for dt in [1.0_f32 / 30.0, 1.0_f32 / 60.0, 1.0_f32 / 144.0] {
            let mut val = -0.42_f32;
            let mut vel = 0.0_f32;
            let steps = (0.35_f32 / dt).ceil() as usize;
            for _ in 0..steps {
                step_spring_critical(&mut val, &mut vel, 0.0, 24.0, dt);
                assert!(val.is_finite() && vel.is_finite());
                assert!(val <= 0.001, "Critical spring overshot at dt={}: {}", dt, val);
            }
            assert!(val.abs() < 0.01, "Spring failed to settle: {}", val);
        }
    }

    #[test]
    fn verifies_directional_damage_bearing_quadrants() {
        let mut op = OperatorState::new(0, Vec3::ZERO, false);
        op.yaw = 0.0; // Facing -Z (Bevy forward), right = +X

        // Front (-Z) -> 0 rad
        let e_front = apply_damage_to_operator(&mut op, 5.0, Vec3::new(0.0, 0.0, -5.0), false, None, None).unwrap();
        assert!(e_front.relative_bearing_rad.abs() < 1e-4);

        // Right (+X) -> +PI/2
        let e_right = apply_damage_to_operator(&mut op, 5.0, Vec3::new(5.0, 0.0, 0.0), false, None, None).unwrap();
        assert!((e_right.relative_bearing_rad - std::f32::consts::FRAC_PI_2).abs() < 1e-4);

        // Left (-X) -> -PI/2
        let e_left = apply_damage_to_operator(&mut op, 5.0, Vec3::new(-5.0, 0.0, 0.0), false, None, None).unwrap();
        assert!((e_left.relative_bearing_rad + std::f32::consts::FRAC_PI_2).abs() < 1e-4);

        // Rear (+Z) -> ±PI
        let e_rear = apply_damage_to_operator(&mut op, 5.0, Vec3::new(0.0, 0.0, 5.0), false, None, None).unwrap();
        assert!((e_rear.relative_bearing_rad.abs() - std::f32::consts::PI).abs() < 1e-4);
    }
}
