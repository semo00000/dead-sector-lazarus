use bevy::ecs::system::SystemParam;
use bevy::prelude::*;

use crate::combat::weapons_sim::register_zombie_kill;
use crate::combat::{
    apply_damage_to_operator, CombatRuntimeState, GrenadeEntity, RingOfFireZone, GRAVITY,
};
use crate::core::components::{ZombieDying, ZombieEntity, ZombieKind};
use crate::core::events::{
    DamageDealtEvent, FieldUpgradeEvent, GrenadeDetonateEvent, HitConfirmEvent, KillEvent,
    MovementEvent, PlayerDamagedEvent, WeaponStateEvent,
};
use crate::core::state::{
    CameraRigState, ExplosionKind, FieldUpgradeKind, FloorMaterialKind, GameWorldState,
    HumanInputState, PlayerMovementState,
};
use crate::map::FacilityMap;

const GRENADE_FUSE_SECS: f32 = 3.2;
const GRENADE_BLAST_RADIUS: f32 = 6.8;
const GRENADE_MAX_DAMAGE: f32 = 680.0;
const GRENADE_RADIUS: f32 = 0.10;
const GRENADE_RESTITUTION: f32 = 0.42;
const GRENADE_FRICTION: f32 = 0.72;

#[derive(SystemParam)]
pub struct ExplosiveEvents<'w> {
    pub field: EventWriter<'w, FieldUpgradeEvent>,
    pub detonate: EventWriter<'w, GrenadeDetonateEvent>,
    pub dmg: EventWriter<'w, DamageDealtEvent>,
    pub hit: EventWriter<'w, HitConfirmEvent>,
    pub kill: EventWriter<'w, KillEvent>,
    pub weapon_state: EventWriter<'w, WeaponStateEvent>,
    pub player_dmg: EventWriter<'w, PlayerDamagedEvent>,
    pub movement: EventWriter<'w, MovementEvent>,
}

/// Steps cookable bouncing Frag Grenades (`[G]`), active `RingOfFireZone`s, Healing Aura,
/// Energy Mine blasts, and Aether Shroud (`SimSet::Combat`, stage 3).
/// Strictly 12 system parameters (well under Bevy's 16-param cap).
pub fn step_grenades_and_field_upgrades(
    time: Res<Time>,
    mut commands: Commands,
    mut state: ResMut<GameWorldState>,
    mut input: ResMut<HumanInputState>,
    mut move_state: ResMut<PlayerMovementState>,
    mut runtime: ResMut<CombatRuntimeState>,
    mut rig: ResMut<CameraRigState>,
    map: Res<FacilityMap>,
    mut zombies: Query<(Entity, &mut ZombieEntity), Without<ZombieDying>>,
    mut grenades: Query<(Entity, &mut GrenadeEntity, &mut Transform)>,
    mut rof_zones: Query<(Entity, &mut RingOfFireZone)>,
    mut events: ExplosiveEvents,
) {
    let dt = time.delta_secs();
    let op_count = state.operators.len();

    // 1. Tick active RingOfFireZone entities
    for (ent, mut zone) in rof_zones.iter_mut() {
        zone.timer -= dt;
        if zone.timer <= 0.0 {
            commands.entity(ent).despawn_recursive();
        }
    }

    // 2. Field Upgrade Activations [Q] (all operators: Human + AI)
    let mut pending_heals: Vec<(Vec3, f32)> = Vec::new();
    let mut pending_mines: Vec<(usize, Vec3)> = Vec::new();

    for i in 0..op_count {
        let is_human = state.operators[i].is_human;
        let want_field = if is_human {
            let f = input.field_queued;
            input.field_queued = false;
            f
        } else {
            state.operators[i].last_action.field_upgrade
        };

        let op = &mut state.operators[i];
        if op.is_downed || !want_field || op.field_charge < 0.999 {
            continue;
        }
        op.field_charge = 0.0;
        op.field_timer = 7.5;
        let origin = op.pos;
        let kind = op.field_kind;
        match kind {
            FieldUpgradeKind::HealingAura => pending_heals.push((origin, 10.5)),
            FieldUpgradeKind::EnergyMine => pending_mines.push((i, origin)),
            FieldUpgradeKind::RingOfFire => {
                commands.spawn((
                    Name::new(format!("RingOfFire_{}", i)),
                    RingOfFireZone {
                        origin,
                        radius: 3.8,
                        timer: 7.5,
                    },
                    Transform::from_translation(origin),
                ));
            }
            FieldUpgradeKind::AetherShroud => {}
        }
        events.field.send(FieldUpgradeEvent {
            operator_idx: i,
            kind,
            world_pos: origin,
        });
    }

    // Apply Healing Aura across squad
    for (origin, rad) in pending_heals {
        for op in &mut state.operators {
            if op.pos.distance(origin) <= rad {
                op.is_downed = false;
                op.bleedout_timer = 30.0;
                op.revive_progress = 0.0;
                op.hp = op.max_hp;
                op.armor = (op.armor + 75.0).min(op.max_armor);
            }
        }
    }

    // Apply Energy Mine detonation (with full VFX/audio/knockback!)
    for (owner_i, origin) in pending_mines {
        events.detonate.send(GrenadeDetonateEvent {
            owner_idx: owner_i,
            world_pos: origin + Vec3::Y * 0.4,
            radius: 6.5,
            kind: ExplosionKind::EnergyMine,
        });
        for (ze, mut z) in zombies.iter_mut() {
            if !z.alive || z.hp <= 0.0 {
                continue;
            }
            let dist = z.pos.distance(origin);
            if dist <= 6.5 {
                let dmg = if z.kind == ZombieKind::WardenBoss {
                    z.max_hp * 0.12
                } else {
                    950.0
                };
                z.hp -= dmg;
                let out_dir = (z.pos - origin).normalize_or_zero();
                let mass_inv = if z.kind == ZombieKind::WardenBoss { 0.15 } else { 1.1 };
                z.knockback_vel += Vec3::new(out_dir.x, 0.0, out_dir.z) * 8.5 * mass_inv;
                z.stagger_timer = z.stagger_timer.max(0.55);
                events.dmg.send(DamageDealtEvent {
                    attacker_idx: owner_i,
                    target_entity: ze,
                    target_kind: z.kind,
                    damage: dmg,
                    hit_pos: z.pos + Vec3::Y * 1.0,
                    hit_dir: out_dir,
                    is_headshot: false,
                    is_melee: false,
                    is_explosive: true,
                    remaining_hp: z.hp.max(0.0),
                });
                if z.hp <= 0.0 {
                    if let Some(owner) = state.operators.get_mut(owner_i) {
                        let wid = owner.cur_weapon().id;
                        register_zombie_kill(
                            &mut commands,
                            owner,
                            ze,
                            &mut z,
                            wid,
                            false,
                            false,
                            true,
                            out_dir,
                            &mut events.kill,
                        );
                    }
                }
            }
        }
    }

    // 3. Human Cookable Frag Grenade [G] (Hold to cook 3.2s fuse, release to throw!)
    if let Some(alpha) = state.operators.first_mut() {
        if alpha.is_human && !alpha.is_downed {
            let pressed = input.grenade_queued;
            let released = input.grenade_released;
            input.grenade_queued = false;
            input.grenade_released = false;

            if pressed && !runtime.grenade_cooking && alpha.grenades > 0 {
                runtime.grenade_cooking = true;
                move_state.grenade_cook_timer = GRENADE_FUSE_SECS;
                alpha.inspect_timer = 0.0;
                events
                    .weapon_state
                    .send(WeaponStateEvent::GrenadeCookStart { operator_idx: 0 });
            }

            if runtime.grenade_cooking {
                move_state.grenade_cook_timer = (move_state.grenade_cook_timer - dt).max(0.0);
                let auto_throw = move_state.grenade_cook_timer <= 0.15;
                if released || !input.grenade_held || auto_throw {
                    runtime.grenade_cooking = false;
                    if alpha.grenades > 0 {
                        alpha.grenades -= 1;
                        let eye = alpha.eye_pos();
                        let dir = alpha.look_dir();
                        let right = Vec3::new(alpha.yaw.cos(), 0.0, -alpha.yaw.sin());
                        let spawn_pos = eye + dir * 0.48 + right * 0.14 - Vec3::Y * 0.06;
                        let launch_vel = dir * 16.5 + Vec3::Y * 3.4 + alpha.vel * 0.35;
                        let fuse = move_state.grenade_cook_timer.max(0.18);
                        commands.spawn((
                            Name::new("FragGrenade"),
                            GrenadeEntity {
                                owner_idx: 0,
                                pos: spawn_pos,
                                vel: launch_vel,
                                fuse,
                                bounce_cd: 0.0,
                            },
                            Transform::from_translation(spawn_pos),
                            Visibility::Visible,
                        ));
                        events
                            .weapon_state
                            .send(WeaponStateEvent::GrenadeThrown { operator_idx: 0 });
                    }
                    move_state.grenade_cook_timer = 0.0;
                }
            }
        } else if runtime.grenade_cooking {
            runtime.grenade_cooking = false;
            move_state.grenade_cook_timer = 0.0;
        }
    }

    // 4. Step 3D Multi-Floor Frag Grenade Bounce Physics & Concussion Detonations
    let mut detonations: Vec<(Entity, usize, Vec3)> = Vec::new();
    for (ent, mut g, mut tf) in grenades.iter_mut() {
        g.fuse -= dt;
        g.bounce_cd = (g.bounce_cd - dt).max(0.0);
        g.vel.y += GRAVITY * dt;

        let next = g.pos + g.vel * dt;
        let mut resolved = map.resolve_horizontal(next, GRENADE_RADIUS, 0.24);
        let mut bounced = false;

        // Wall reflection via push-out delta normal
        let push_x = resolved.x - next.x;
        let push_z = resolved.z - next.z;
        if push_x.abs() > 1e-4 || push_z.abs() > 1e-4 {
            let n = Vec3::new(push_x, 0.0, push_z).normalize_or_zero();
            let vn = g.vel.dot(n);
            if vn < 0.0 {
                g.vel -= (1.0 + GRENADE_RESTITUTION) * vn * n;
                g.vel.x *= GRENADE_FRICTION;
                g.vel.z *= GRENADE_FRICTION;
                bounced = true;
            }
        }

        // Floor bounce against 3-floor walkable surfaces
        let support_y = map.resolve_support_y(resolved.x, g.pos.y, resolved.z, 0.45);
        if resolved.y <= support_y + GRENADE_RADIUS && g.vel.y < 0.0 {
            resolved.y = support_y + GRENADE_RADIUS;
            if g.vel.y.abs() > 1.3 {
                g.vel.y = -g.vel.y * GRENADE_RESTITUTION;
                bounced = true;
            } else {
                g.vel.y = 0.0;
            }
            g.vel.x *= GRENADE_FRICTION;
            g.vel.z *= GRENADE_FRICTION;
        }

        if bounced && g.bounce_cd <= 0.0 && g.vel.length() > 1.3 {
            g.bounce_cd = 0.14;
            events.movement.send(MovementEvent::Footstep {
                operator_idx: g.owner_idx,
                pos: resolved,
                sprinting: false,
                floor_kind: FloorMaterialKind::MetalGrate,
            });
        }

        g.pos = resolved;
        tf.translation = resolved;
        tf.rotate_local_x(g.vel.length() * dt * 2.5);

        if g.fuse <= 0.0 {
            detonations.push((ent, g.owner_idx, resolved));
        }
    }

    for (ent, owner_idx, origin) in detonations {
        commands.entity(ent).despawn_recursive();
        events.detonate.send(GrenadeDetonateEvent {
            owner_idx,
            world_pos: origin,
            radius: GRENADE_BLAST_RADIUS,
            kind: ExplosionKind::FragGrenade,
        });

        let mut any_hit = false;
        let mut any_kill = false;
        let mut total_dmg = 0.0_f32;

        for (ze, mut z) in zombies.iter_mut() {
            if !z.alive || z.hp <= 0.0 {
                continue;
            }
            let z_center = z.pos + Vec3::Y * 0.95;
            let dist = z_center.distance(origin);
            if dist <= GRENADE_BLAST_RADIUS {
                let los_mult = if map.has_los(origin + Vec3::Y * 0.25, z_center) {
                    1.0
                } else {
                    0.35
                };
                let falloff = compute_blast_falloff(dist, GRENADE_BLAST_RADIUS);
                let mut dealt = GRENADE_MAX_DAMAGE * falloff * los_mult;
                if z.kind == ZombieKind::WardenBoss {
                    dealt = dealt.min(z.max_hp * 0.10);
                }
                z.hp -= dealt;
                let out_dir = (z.pos - origin).normalize_or_zero();
                let mass_inv = match z.kind {
                    ZombieKind::Sprinter => 1.35,
                    ZombieKind::Trooper => 1.0,
                    ZombieKind::Brute => 0.55,
                    ZombieKind::WardenBoss => 0.18,
                };
                z.knockback_vel += Vec3::new(out_dir.x, 0.0, out_dir.z) * 9.5 * falloff * mass_inv;
                z.stagger_timer = z.stagger_timer.max(if z.kind == ZombieKind::WardenBoss { 0.35 } else { 0.65 });
                z.flinch_timer = 0.40;
                z.flinch_dir = out_dir;

                any_hit = true;
                total_dmg += dealt;
                events.dmg.send(DamageDealtEvent {
                    attacker_idx: owner_idx,
                    target_entity: ze,
                    target_kind: z.kind,
                    damage: dealt,
                    hit_pos: z_center,
                    hit_dir: out_dir,
                    is_headshot: false,
                    is_melee: false,
                    is_explosive: true,
                    remaining_hp: z.hp.max(0.0),
                });

                if z.hp <= 0.0 {
                    any_kill = true;
                    if let Some(owner) = state.operators.get_mut(owner_idx) {
                        let wid = owner.cur_weapon().id;
                        register_zombie_kill(
                            &mut commands,
                            owner,
                            ze,
                            &mut z,
                            wid,
                            false,
                            false,
                            true,
                            out_dir,
                            &mut events.kill,
                        );
                    }
                }
            }
        }

        if any_hit {
            events.hit.send(HitConfirmEvent {
                operator_idx: owner_idx,
                is_headshot: false,
                is_kill: any_kill,
                damage: total_dmg,
            });
        }

        // Concussion wave trauma & non-fatal point-blank splash on nearby operators
        for op in &mut state.operators {
            let d = op.pos.distance(origin);
            if d < 11.5 && op.is_human {
                let conc = (1.0 - d / 11.5).clamp(0.0, 1.0);
                rig.shake_trauma = (rig.shake_trauma + 0.55 * conc).min(1.0);
                rig.trauma_aberration = (rig.trauma_aberration + 0.65 * conc).min(1.0);
                move_state.fov_offset_vel -= 22.0 * conc;
            }
            if d < 4.2 && !op.is_downed {
                let raw = 38.0 * compute_blast_falloff(d, 4.2);
                let safe_dmg = if op.hp > 50.0 {
                    raw.min(op.hp - 15.0).max(0.0)
                } else {
                    raw * 0.5
                };
                if safe_dmg > 2.0 {
                    let ms_opt = if op.is_human {
                        Some(&mut *move_state)
                    } else {
                        None
                    };
                    let rig_opt = if op.is_human {
                        Some(&mut *rig)
                    } else {
                        None
                    };
                    if let Some(ev) =
                        apply_damage_to_operator(op, safe_dmg, origin, true, ms_opt, rig_opt)
                    {
                        events.player_dmg.send(ev);
                    }
                }
            }
        }
    }
}

#[inline]
pub fn compute_blast_falloff(dist: f32, radius: f32) -> f32 {
    if dist >= radius || radius <= 1e-4 {
        return 0.0;
    }
    (1.0 - (dist / radius).powf(1.4)).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verifies_grenade_blast_falloff_bounds() {
        assert!((compute_blast_falloff(0.0, 6.8) - 1.0).abs() < 1e-5);
        let mid = compute_blast_falloff(3.4, 6.8);
        assert!(mid > 0.5 && mid < 0.75);
        assert_eq!(compute_blast_falloff(6.8, 6.8), 0.0);
        assert_eq!(compute_blast_falloff(10.0, 6.8), 0.0);
    }
}
