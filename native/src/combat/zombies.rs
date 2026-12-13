use bevy::prelude::*;

use crate::combat::waves::select_accessible_zombie_spawn;
use crate::combat::{apply_damage_to_operator, ZombieNavState};
use crate::core::components::{ShockwaveRingFx, ZombieDying, ZombieEntity, ZombieKind};
use crate::core::events::{BossEvent, PlayerDamagedEvent, ZombieAttackEvent};
use crate::core::state::{
    CameraRigState, FieldUpgradeKind, GameWorldState, PlayerMovementState,
};
use crate::map::FacilityMap;

/// Steps 3D multi-floor zombie navigation with soft swarm separation, stuck-detection tangent slide,
/// CoD-style straggler relocation (strictly unlocked spawns!), fair `0.22s` telegraphed melee windup
/// with directional aim-punch, kinetic knockback/stagger/leg-slow damping, and 3-Phase Lazarus Warden
/// boss AI with exact `0.75s` `ShockwaveTelegraph` windup (`SimSet::WorldLogic`, stage 2).
/// Strictly 9 system parameters (well under Bevy's 16-param cap).
pub fn step_zombies_and_boss(
    time: Res<Time>,
    mut state: ResMut<GameWorldState>,
    mut move_state: ResMut<PlayerMovementState>,
    mut rig: ResMut<CameraRigState>,
    map: Res<FacilityMap>,
    mut zombies: Query<
        (
            Entity,
            &mut ZombieEntity,
            Option<&mut ZombieNavState>,
            &mut Transform,
        ),
        Without<ZombieDying>,
    >,
    mut z_atk_ev: EventWriter<ZombieAttackEvent>,
    mut dmg_op_ev: EventWriter<PlayerDamagedEvent>,
    mut boss_ev: EventWriter<BossEvent>,
) {
    let dt = time.delta_secs();

    // Snapshot living zombies once for soft swarm separation (zero pixel-stacking!)
    let swarm_snap: Vec<(Entity, Vec3, f32)> = zombies
        .iter()
        .filter(|(_, z, _, _)| z.alive && z.hp > 0.0)
        .map(|(e, z, _, _)| (e, z.pos, z.radius))
        .collect();

    // Snapshot living non-cloaked operators for target selection & straggler relocation
    let live_op_frames: Vec<(Vec3, Vec3)> = state
        .operators
        .iter()
        .filter(|o| !o.is_downed)
        .map(|o| (o.pos, o.look_dir()))
        .collect();

    let mut rng = rand::thread_rng();

    for (ent, mut z, mut nav_opt, mut tf) in zombies.iter_mut() {
        if !z.alive || z.hp <= 0.0 {
            continue;
        }
        z.prev_pos = z.pos;
        z.flinch_timer = (z.flinch_timer - dt).max(0.0);
        z.stagger_timer = (z.stagger_timer - dt).max(0.0);
        z.leg_slow_timer = (z.leg_slow_timer - dt).max(0.0);
        z.knockback_vel *= (-11.0 * dt).exp();
        z.attack_telegraph = (z.attack_telegraph - dt * 2.4).max(0.0);
        z.attack_cd = (z.attack_cd - dt).max(0.0);

        // 1. Resolve in-progress fair telegraphed melee windup (0.22s / 0.28s Warden)
        let mut active_windup = false;
        if let Some(ref mut nav) = nav_opt {
            if nav.melee_windup > 0.0 {
                // Headshot/shotgun stagger interrupts non-boss melee swipe cleanly!
                if z.kind != ZombieKind::WardenBoss && z.stagger_timer > 0.15 {
                    nav.melee_windup = 0.0;
                    nav.melee_target = None;
                } else {
                    active_windup = true;
                    nav.melee_windup -= dt;
                    if nav.melee_windup <= 0.0 {
                        if let Some(m_oi) = nav.melee_target.take() {
                            if m_oi < state.operators.len() {
                                let tgt = &state.operators[m_oi];
                                let cloaked = tgt.field_kind == FieldUpgradeKind::AetherShroud
                                    && tgt.field_timer > 0.0;
                                let in_reach = !tgt.is_downed
                                    && !cloaked
                                    && z.pos.distance(tgt.pos) <= z.radius + 1.48
                                    && (z.pos.y - tgt.pos.y).abs() < 1.65;
                                if in_reach {
                                    let dmg = match z.kind {
                                        ZombieKind::WardenBoss => 48.0,
                                        ZombieKind::Brute => 36.0,
                                        _ => 24.0,
                                    };
                                    let z_pos = z.pos;
                                    let is_human = state.operators[m_oi].is_human;
                                    let ms_opt = if is_human {
                                        Some(&mut *move_state)
                                    } else {
                                        None
                                    };
                                    let rig_opt = if is_human { Some(&mut *rig) } else { None };
                                    if let Some(ev) = apply_damage_to_operator(
                                        &mut state.operators[m_oi],
                                        dmg,
                                        z_pos,
                                        false,
                                        ms_opt,
                                        rig_opt,
                                    ) {
                                        dmg_op_ev.send(ev);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2. Select nearest living non-cloaked operator
        let mut tgt_idx: Option<usize> = None;
        let mut best_d = f32::MAX;
        for (oi, op) in state.operators.iter().enumerate() {
            if op.is_downed {
                continue;
            }
            if op.field_kind == FieldUpgradeKind::AetherShroud && op.field_timer > 0.0 {
                continue;
            }
            let d = z.pos.distance(op.pos);
            if d < best_d {
                best_d = d;
                tgt_idx = Some(oi);
            }
        }

        if let Some(oi) = tgt_idx {
            let target_pos = state.operators[oi].pos;

            // 3. Stuck detection, tangent slide assist, and CoD straggler relocation
            let mut apply_tangent_slide = 0.0_f32;
            let mut relocated = false;
            if let Some(ref mut nav) = nav_opt {
                let moved_h = Vec2::new(
                    z.pos.x - nav.last_progress_pos.x,
                    z.pos.z - nav.last_progress_pos.z,
                )
                .length();
                if moved_h >= 0.45 {
                    nav.last_progress_pos = z.pos;
                    nav.stuck_secs = 0.0;
                } else if best_d > z.radius + 1.45
                    && z.stagger_timer <= 0.0
                    && z.shockwave_telegraph <= 0.0
                    && !active_windup
                {
                    let prev_bucket = (nav.stuck_secs / 1.15).floor() as i32;
                    nav.stuck_secs += dt;
                    let cur_bucket = (nav.stuck_secs / 1.15).floor() as i32;
                    if cur_bucket > prev_bucket {
                        nav.tangent_sign = -nav.tangent_sign;
                    }
                }

                if best_d > 26.0 && !map.has_los(z.pos + Vec3::Y * 1.4, target_pos + Vec3::Y * 1.5)
                {
                    nav.unseen_far_secs += dt;
                } else {
                    nav.unseen_far_secs = (nav.unseen_far_secs - dt * 2.0).max(0.0);
                }

                if nav.stuck_secs > 0.85 {
                    apply_tangent_slide = nav.tangent_sign;
                }

                if z.kind != ZombieKind::WardenBoss
                    && (nav.stuck_secs > 3.2 || nav.unseen_far_secs > 5.0)
                {
                    if let Some(new_pos) =
                        select_accessible_zombie_spawn(&map, &live_op_frames, &mut rng)
                    {
                        z.pos = new_pos;
                        z.prev_pos = new_pos;
                        z.vel = Vec3::ZERO;
                        z.knockback_vel = Vec3::ZERO;
                        nav.last_progress_pos = new_pos;
                        nav.stuck_secs = 0.0;
                        nav.unseen_far_secs = 0.0;
                        nav.melee_windup = 0.0;
                        nav.melee_target = None;
                        tf.translation = new_pos;
                        relocated = true;
                    }
                }
            }

            if !relocated {
                let (wp, _) = map.next_waypoint_3d(z.pos, target_pos);
                let to_wp = wp - z.pos;
                let horiz = Vec3::new(to_wp.x, 0.0, to_wp.z);
                let h_len = horiz.length();
                let eff_speed = z.speed
                    * if z.stagger_timer > 0.0 { 0.25 } else { 1.0 }
                    * if z.leg_slow_timer > 0.0 { 0.65 } else { 1.0 }
                    * if z.shockwave_telegraph > 0.0 { 0.15 } else { 1.0 }
                    * if active_windup { 0.45 } else { 1.0 };

                // Soft zombie-to-zombie swarm separation (keeps horde fanned shoulder-to-shoulder!)
                let sep_vel = if z.shockwave_telegraph <= 0.0 {
                    compute_swarm_separation(ent, z.pos, z.radius, &swarm_snap) * (eff_speed * 0.55)
                } else {
                    Vec3::ZERO
                };

                if h_len > 0.15 {
                    let mut dir = horiz / h_len;
                    if apply_tangent_slide != 0.0 {
                        // Rotate ±55° around Y to glide smoothly around corners/railings
                        let ang = 0.96 * apply_tangent_slide;
                        let (s, c) = ang.sin_cos();
                        dir = Vec3::new(dir.x * c - dir.z * s, 0.0, dir.x * s + dir.z * c)
                            .normalize_or_zero();
                    }
                    z.vel.x = dir.x * eff_speed + sep_vel.x + z.knockback_vel.x;
                    z.vel.z = dir.z * eff_speed + sep_vel.z + z.knockback_vel.z;
                    if active_windup {
                        let to_tgt = Vec3::new(target_pos.x - z.pos.x, 0.0, target_pos.z - z.pos.z)
                            .normalize_or_zero();
                        if to_tgt.length_squared() > 0.01 {
                            z.yaw = (-to_tgt.x).atan2(-to_tgt.z);
                        }
                    } else {
                        z.yaw = (-dir.x).atan2(-dir.z);
                    }
                } else {
                    z.vel.x = sep_vel.x + z.knockback_vel.x;
                    z.vel.z = sep_vel.z + z.knockback_vel.z;
                    let to_tgt = Vec3::new(target_pos.x - z.pos.x, 0.0, target_pos.z - z.pos.z)
                        .normalize_or_zero();
                    if to_tgt.length_squared() > 0.01 {
                        z.yaw = (-to_tgt.x).atan2(-to_tgt.z);
                    }
                }

                // 3D Multi-Floor step physics
                let next = z.pos + Vec3::new(z.vel.x, 0.0, z.vel.z) * dt;
                let mut res = map.resolve_horizontal(next, z.radius, 1.85);
                let sy = map.resolve_support_y(res.x, z.pos.y, res.z, 0.95);
                if (res.y - sy).abs() < 0.85 {
                    res.y = sy;
                } else if res.y > sy {
                    res.y = (res.y - 12.0 * dt).max(sy);
                } else {
                    res.y = sy;
                }
                z.pos = res;
                z.walk_phase += eff_speed * dt * 2.2;

                // 4. Initiate fair telegraphed melee windup (0.22s / 0.28s Warden)
                let cur_d = z.pos.distance(target_pos);
                let melee_dy = (z.pos.y - target_pos.y).abs();
                if cur_d <= z.radius + 1.18
                    && melee_dy < 1.55
                    && z.attack_cd <= 0.0
                    && !active_windup
                    && z.shockwave_telegraph <= 0.0
                    && z.stagger_timer <= 0.0
                {
                    z.attack_cd = if z.kind == ZombieKind::WardenBoss {
                        1.15
                    } else {
                        0.95
                    };
                    z.attack_telegraph = 1.0;
                    let z_pos = z.pos;
                    z_atk_ev.send(ZombieAttackEvent {
                        zombie_entity: ent,
                        kind: z.kind,
                        target_op_idx: oi,
                        world_pos: z_pos,
                    });

                    if let Some(ref mut nav) = nav_opt {
                        nav.melee_windup = if z.kind == ZombieKind::WardenBoss {
                            0.28
                        } else {
                            0.22
                        };
                        nav.melee_target = Some(oi);
                    } else {
                        // Defensive fallback if an entity lacks ZombieNavState
                        let dmg = match z.kind {
                            ZombieKind::WardenBoss => 48.0,
                            ZombieKind::Brute => 36.0,
                            _ => 24.0,
                        };
                        let is_human = state.operators[oi].is_human;
                        let ms_opt = if is_human { Some(&mut *move_state) } else { None };
                        let rig_opt = if is_human { Some(&mut *rig) } else { None };
                        if let Some(ev) = apply_damage_to_operator(
                            &mut state.operators[oi],
                            dmg,
                            z_pos,
                            false,
                            ms_opt,
                            rig_opt,
                        ) {
                            dmg_op_ev.send(ev);
                        }
                    }
                }
            }

            // 5. 3-Phase Lazarus Warden Raid Boss Mechanics (Phase II <=65%, Phase III <=30%, NEVER reverts)
            if z.kind == ZombieKind::WardenBoss {
                let r = z.hp / z.max_hp.max(1.0);
                if r <= 0.30 && z.boss_phase < 3 {
                    z.boss_phase = 3;
                    z.speed *= 1.18;
                    state.announce("LAZARUS WARDEN // PHASE III OVERDRIVE!", 3.5);
                    boss_ev.send(BossEvent::PhaseChanged {
                        entity: ent,
                        phase: 3,
                    });
                } else if r <= 0.65 && z.boss_phase < 2 {
                    z.boss_phase = 2;
                    state.announce("LAZARUS WARDEN // PHASE II SHOCKWAVE SURGE!", 3.0);
                    boss_ev.send(BossEvent::PhaseChanged {
                        entity: ent,
                        phase: 2,
                    });
                }

                if z.shockwave_telegraph > 0.0 {
                    z.shockwave_telegraph -= dt;
                    state.shockwave_incoming = 1.0;
                    if z.shockwave_telegraph <= 0.0 {
                        boss_ev.send(BossEvent::ShockwaveEmitted {
                            entity: ent,
                            origin: z.pos + Vec3::Y * 0.22,
                            max_radius: 15.0,
                            speed: 8.8,
                        });
                    }
                } else {
                    z.shockwave_cd -= dt;
                    if z.shockwave_cd <= 0.0 && best_d < 16.0 {
                        z.shockwave_cd = if z.boss_phase >= 3 { 4.2 } else { 6.0 };
                        z.shockwave_telegraph = 0.75; // Exact 0.75s stomp windup synced with @anim-eng
                        state.shockwave_incoming = 1.0;
                        boss_ev.send(BossEvent::ShockwaveTelegraph {
                            entity: ent,
                            origin: z.pos,
                        });
                    }
                }
            }
        }

        tf.translation = z.pos;
        tf.rotation = Quat::from_rotation_y(z.yaw + std::f32::consts::PI);
    }
}

/// Computes a bounded horizontal repulsion vector so zombies fan shoulder-to-shoulder
/// instead of stacking onto the exact same pixel.
pub fn compute_swarm_separation(
    self_ent: Entity,
    self_pos: Vec3,
    self_r: f32,
    peers: &[(Entity, Vec3, f32)],
) -> Vec3 {
    let mut push = Vec3::ZERO;
    for &(other_ent, other_pos, other_r) in peers {
        if other_ent == self_ent || (other_pos.y - self_pos.y).abs() > 1.5 {
            continue;
        }
        let diff = Vec3::new(self_pos.x - other_pos.x, 0.0, self_pos.z - other_pos.z);
        let dist = diff.length();
        let min_sep = (self_r + other_r) * 1.15;
        if dist < min_sep {
            if dist > 1e-4 {
                push += (diff / dist) * ((min_sep - dist) / min_sep);
            } else {
                let ang = (self_ent.index() as f32) * 2.39996;
                push += Vec3::new(ang.cos(), 0.0, ang.sin());
            }
        }
    }
    push.clamp_length_max(1.0)
}

/// Evaluates jumpable Warden plasma shockwave ring hits across operators on the same floor.
/// Jumping > 0.72m above the ring clears it cleanly!
pub fn step_shockwave_damage(
    mut state: ResMut<GameWorldState>,
    mut move_state: ResMut<PlayerMovementState>,
    mut rig: ResMut<CameraRigState>,
    mut ring_q: Query<&mut ShockwaveRingFx>,
    mut dmg_op_ev: EventWriter<PlayerDamagedEvent>,
) {
    for mut ring in ring_q.iter_mut() {
        for (oi, op) in state.operators.iter_mut().enumerate() {
            if oi >= 8 || (ring.hit_mask & (1 << oi)) != 0 || op.is_downed {
                continue;
            }
            let dy = (op.pos.y - ring.origin.y).abs();
            let horiz_d = Vec2::new(op.pos.x - ring.origin.x, op.pos.z - ring.origin.z).length();
            if (horiz_d - ring.radius).abs() < 0.75 && dy < 0.72 {
                ring.hit_mask |= 1 << oi;
                let ms_opt = if op.is_human { Some(&mut *move_state) } else { None };
                let rig_opt = if op.is_human { Some(&mut *rig) } else { None };
                if let Some(ev) =
                    apply_damage_to_operator(op, 38.0, ring.origin, true, ms_opt, rig_opt)
                {
                    dmg_op_ev.send(ev);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    #[test]
    fn verifies_swarm_separation_prevents_identical_stacking() {
        let mut world = World::new();
        let e1 = world.spawn_empty().id();
        let e2 = world.spawn_empty().id();
        let peers = [(e1, Vec3::ZERO, 0.42), (e2, Vec3::new(0.2, 0.0, 0.0), 0.42)];
        let push1 = compute_swarm_separation(e1, Vec3::ZERO, 0.42, &peers);
        let push2 = compute_swarm_separation(e2, Vec3::new(0.2, 0.0, 0.0), 0.42, &peers);
        assert!(push1.x < -0.2, "Zombie 1 should separate left, got {:?}", push1);
        assert!(push2.x > 0.2, "Zombie 2 should separate right, got {:?}", push2);
    }

    #[test]
    fn verifies_reachable_spawns_navigate_cleanly_to_courtyard_without_getting_stuck() {
        let map = FacilityMap::load_from_file("assets/maps/facility_lazarus.json")
            .expect("facility_lazarus.json must exist");
        let target = Vec3::new(0.0, 0.0, 19.5);
        let op_frames = [(target, Vec3::NEG_Z)];
        let mut rng = StdRng::seed_from_u64(77);
        let dt = 1.0_f32 / 60.0;

        // Simulate 16 sampled unlocked spawns walking toward Courtyard with our tangent-slide + relocate loop
        for trial in 0..16 {
            let mut pos = select_accessible_zombie_spawn(&map, &op_frames, &mut rng)
                .expect("reachable spawn");
            let mut nav = ZombieNavState::new(pos);
            let mut reached = false;
            for _ in 0..1200 {
                // Up to 20s at 3.35 m/s (with production stuck + unseen-far relocation)
                let dist_to_tgt = pos.distance(target);
                if dist_to_tgt < 2.2 {
                    reached = true;
                    break;
                }
                let moved_h = Vec2::new(
                    pos.x - nav.last_progress_pos.x,
                    pos.z - nav.last_progress_pos.z,
                )
                .length();
                if moved_h >= 0.45 {
                    nav.last_progress_pos = pos;
                    nav.stuck_secs = 0.0;
                } else {
                    let prev_b = (nav.stuck_secs / 1.15).floor() as i32;
                    nav.stuck_secs += dt;
                    if (nav.stuck_secs / 1.15).floor() as i32 > prev_b {
                        nav.tangent_sign = -nav.tangent_sign;
                    }
                }
                if dist_to_tgt > 26.0 && !map.has_los(pos + Vec3::Y * 1.4, target + Vec3::Y * 1.5) {
                    nav.unseen_far_secs += dt;
                } else {
                    nav.unseen_far_secs = (nav.unseen_far_secs - dt * 2.0).max(0.0);
                }
                if nav.stuck_secs > 3.2 || nav.unseen_far_secs > 5.0 {
                    pos = select_accessible_zombie_spawn(&map, &op_frames, &mut rng).unwrap();
                    nav = ZombieNavState::new(pos);
                    continue;
                }
                let (wp, _) = map.next_waypoint_3d(pos, target);
                let h = Vec3::new(wp.x - pos.x, 0.0, wp.z - pos.z);
                let mut dir = h.normalize_or_zero();
                if nav.stuck_secs > 0.85 {
                    let (s, c) = (0.96 * nav.tangent_sign).sin_cos();
                    dir = Vec3::new(dir.x * c - dir.z * s, 0.0, dir.x * s + dir.z * c)
                        .normalize_or_zero();
                }
                let next = pos + dir * 3.35 * dt;
                let mut res = map.resolve_horizontal(next, 0.42, 1.85);
                let sy = map.resolve_support_y(res.x, pos.y, res.z, 0.95);
                if (res.y - sy).abs() < 0.85 {
                    res.y = sy;
                } else if res.y > sy {
                    res.y = (res.y - 12.0 * dt).max(sy);
                } else {
                    res.y = sy;
                }
                pos = res;
            }
            assert!(
                reached,
                "Trial {} zombie failed to reach Courtyard target within 15s (ended at {:?}, dist={:.2}m)",
                trial,
                pos,
                pos.distance(target)
            );
        }
    }
}
