use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use rand::Rng;
use std::f32::consts::TAU;

use crate::combat::recoil::apply_shot_recoil;
use crate::combat::{CombatRuntimeState, RingOfFireZone};
use crate::core::components::{ZombieDying, ZombieEntity, ZombieKind};
use crate::core::events::{
    BulletImpactEvent, DamageDealtEvent, GrenadeDetonateEvent, HitConfirmEvent, KillEvent,
    WeaponFireEvent, WeaponStateEvent,
};
use crate::core::queries::zombie_head_world_pos;
use crate::core::state::{
    CameraRigState, ExplosionKind, FieldUpgradeKind, GameWorldState, HumanInputState,
    ImpactSurfaceKind, OperatorState, PlayerMovementState, ReloadStage,
};
use crate::map::FacilityMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HitZone {
    Head,
    Torso,
    Limb,
}

#[derive(SystemParam)]
pub struct WeaponCombatEvents<'w> {
    pub fire: EventWriter<'w, WeaponFireEvent>,
    pub impact: EventWriter<'w, BulletImpactEvent>,
    pub dmg: EventWriter<'w, DamageDealtEvent>,
    pub hit: EventWriter<'w, HitConfirmEvent>,
    pub kill: EventWriter<'w, KillEvent>,
    pub weapon_state: EventWriter<'w, WeaponStateEvent>,
    pub detonate: EventWriter<'w, GrenadeDetonateEvent>,
}

/// Computes the exact bullet ray origin, forward aim vector, and right vector BEFORE
/// applying the shot's recoil impulse:
/// - **Human (`op.is_human`)**: 1:1 synced with `core/camera.rs` (`eye_height_smooth + stair_offset + landing_dip`
///   and `(yaw + recoil_yaw + aim_punch.y, pitch + recoil_pitch + aim_punch.x)`) so Shot #1 hits
///   dead-center on the rendered crosshair even on stairs, mid-slide, or during flinch!
/// - **AI (`!op.is_human`)**: Fires along exact raw `(op.yaw, op.pitch)` from `op.eye_pos()`
///   (1:1 parity with `train_multimap_v5.py` and `ai/sensors.rs` Gaussian head alignment).
#[inline]
pub fn compute_shot_ray_frame(
    op: &OperatorState,
    move_state: &PlayerMovementState,
) -> (Vec3, Vec3, Vec3) {
    if op.is_human {
        let eye = op.pos
            + Vec3::Y
                * (move_state.eye_height_smooth
                    + move_state.stair_offset
                    + move_state.landing_dip);
        let aim_pitch = (op.pitch + op.recoil_pitch + move_state.aim_punch.x).clamp(-1.42, 1.42);
        let aim_yaw = op.yaw + op.recoil_yaw + move_state.aim_punch.y;
        let cp = aim_pitch.cos();
        let dir = Vec3::new(-aim_yaw.sin() * cp, aim_pitch.sin(), -aim_yaw.cos() * cp)
            .normalize_or_zero();
        let right = Vec3::new(aim_yaw.cos(), 0.0, -aim_yaw.sin());
        (eye, dir, right)
    } else {
        let eye = op.eye_pos();
        let cp = op.pitch.cos();
        let dir = Vec3::new(-op.yaw.sin() * cp, op.pitch.sin(), -op.yaw.cos() * cp)
            .normalize_or_zero();
        let right = Vec3::new(op.yaw.cos(), 0.0, -op.yaw.sin());
        (eye, dir, right)
    }
}

/// Steps staged/interruptible reloads (with zero infinite reload-cancel deadlock!),
/// weapon switching, semi-auto S2F-safe trigger buffering, camera-synced pre-recoil 3-zone
/// analytical hunched hitboxes with CoD bullet-sphere thickness & point-blank hitreg,
/// bullet penetration, knockback/stagger, Raygun/PaP splash, streaks, and melee lunge (`SimSet::Combat`, stage 2).
/// Strictly 11 system parameters (well under Bevy's 16-param cap).
pub fn step_weapon_fire_and_melee(
    time: Res<Time>,
    mut commands: Commands,
    mut state: ResMut<GameWorldState>,
    mut input: ResMut<HumanInputState>,
    mut move_state: ResMut<PlayerMovementState>,
    mut runtime: ResMut<CombatRuntimeState>,
    mut rig: ResMut<CameraRigState>,
    map: Res<FacilityMap>,
    mut zombies: Query<(Entity, &mut ZombieEntity), Without<ZombieDying>>,
    rof_zones: Query<&RingOfFireZone>,
    mut events: WeaponCombatEvents,
) {
    let dt = time.delta_secs();
    runtime.human_semi_fire_timer = (runtime.human_semi_fire_timer - dt).max(0.0);
    let op_count = state.operators.len();
    let cur_cam_idx = state.cam_idx;
    let active_rofs: Vec<(Vec3, f32)> = rof_zones.iter().map(|z| (z.origin, z.radius)).collect();

    for i in 0..op_count {
        if state.operators[i].is_downed {
            continue;
        }
        let is_human = state.operators[i].is_human;

        // Gather human vs AI discrete action requests cleanly
        let (want_reload, want_switch, want_knife, fire_trigger_now, fire_just_clicked) = if is_human {
            let reload = input.reload_queued;
            let switch = input.switch_queued;
            let knife = input.knife_queued;
            let just_clicked = input.fire_just_pressed;
            let spec_auto = state.operators[i].cur_weapon().spec().automatic;

            if !input.fire_held {
                state.operators[i].semi_trigger_latched = false;
            }
            if !spec_auto && just_clicked && !state.operators[i].semi_trigger_latched {
                // Keep semi-auto click latched long enough (220ms) to outlive sprint-to-fire (<=95ms)!
                runtime.human_semi_fire_timer = 0.22;
            }
            let fire_now = if spec_auto {
                input.fire_held
            } else {
                (just_clicked || input.fire_buffer_timer > 0.0 || runtime.human_semi_fire_timer > 0.0)
                    && !state.operators[i].semi_trigger_latched
            };

            input.reload_queued = false;
            input.switch_queued = false;
            input.knife_queued = false;
            input.fire_just_pressed = false;
            (reload, switch, knife, fire_now, just_clicked)
        } else {
            let act = state.operators[i].last_action;
            (act.reload, act.switch_weapon, act.knife, act.fire, false)
        };

        let op = &mut state.operators[i];

        // 1. Weapon Switching
        // CRITICAL FIX (#82): AI never aborts an active reload by weapon-swapping!
        let allow_switch = want_switch
            && op.switch_cd <= 0.0
            && !(is_human && runtime.grenade_cooking)
            && (is_human || op.reload_timer <= 0.0);

        if allow_switch {
            if op.reload_timer > 0.0 {
                let committed = op.reload_mag_committed;
                let prev_wid = op.cur_weapon().id;
                op.reload_timer = 0.0;
                op.reload_stage = ReloadStage::None;
                op.reload_mag_committed = false;
                if committed {
                    events.weapon_state.send(WeaponStateEvent::ReloadCompleted {
                        operator_idx: i,
                        weapon_id: prev_wid,
                    });
                } else {
                    events
                        .weapon_state
                        .send(WeaponStateEvent::ReloadCancelled { operator_idx: i });
                }
            }
            let from = op.cur_weapon().id;
            op.active_slot = 1 - op.active_slot;
            let to = op.cur_weapon().id;
            let new_spec = op.cur_weapon().spec();
            let draw_t = if is_human {
                new_spec.draw_time / op.cur_weapon().handling_speed_mult()
            } else {
                0.30
            };
            op.switch_cd = 0.52;
            op.equip_timer = draw_t;
            op.inspect_timer = 0.0;
            op.semi_trigger_latched = false;
            if is_human {
                move_state.burst_shot_idx = 0;
                move_state.recoil_recovery_budget = Vec2::ZERO;
                runtime.human_semi_fire_timer = 0.0;
            }
            events.weapon_state.send(WeaponStateEvent::WeaponSwitched {
                operator_idx: i,
                from,
                to,
            });
        }

        // 2. Staged Magazine Reload + Stakeout Interruptible Shell-by-Shell Reload (ZERO deadlock!)
        step_operator_reload(
            i,
            op,
            is_human,
            want_reload,
            fire_trigger_now,
            &mut runtime,
            &mut events.weapon_state,
            dt,
        );

        // 3. Dry-fire feedback click for human pressing trigger on 0/0 ammo
        if is_human
            && fire_just_clicked
            && op.fire_cd <= 0.0
            && op.reload_timer <= 0.0
            && op.cur_weapon().mag_ammo == 0
            && op.cur_weapon().reserve_ammo == 0
        {
            op.fire_cd = 0.25;
            runtime.human_semi_fire_timer = 0.0;
            events
                .weapon_state
                .send(WeaponStateEvent::DryFire { operator_idx: i });
        }

        // 4. Weapon Firing, Pre-Recoil Camera-Synced Aim Ray, 3-Zone Hunched Hitboxes & Splash
        let s2f_ready = !is_human || move_state.sprint_to_fire_timer <= 0.015;
        let handling_ready = !is_human || (op.equip_timer <= 0.0 && !runtime.grenade_cooking);
        let can_fire = fire_trigger_now
            && op.fire_cd <= 0.0
            && op.reload_timer <= 0.0
            && op.cur_weapon().mag_ammo > 0
            && s2f_ready
            && handling_ready;

        if can_fire {
            let slot = op.cur_weapon().clone();
            let spec = slot.spec();
            let in_rof_zone = active_rofs.iter().any(|(origin, radius)| {
                op.pos.distance(*origin) <= *radius && (op.pos.y - origin.y).abs() < 2.2
            });
            let in_rof =
                in_rof_zone || (op.field_kind == FieldUpgradeKind::RingOfFire && op.field_timer > 0.0);

            let mut rpm = slot.rpm();
            if op.double_tap {
                rpm *= 1.33;
            }
            if in_rof {
                rpm *= 1.25;
            }
            let dmg_per_pellet = slot.damage() * if in_rof { 1.6 } else { 1.0 };

            op.fire_cd = 60.0 / rpm.max(30.0);
            if is_human && !spec.automatic {
                op.semi_trigger_latched = true;
                input.fire_buffer_timer = 0.0;
                runtime.human_semi_fire_timer = 0.0;
            }
            // Ring of Fire pulls directly from reserve ammo when available!
            if in_rof && op.cur_weapon().reserve_ammo > 0 {
                op.cur_weapon_mut().reserve_ammo -= 1;
            } else {
                op.cur_weapon_mut().mag_ammo -= 1;
            }

            // CRITICAL FIX (#70/#71): Sample bullet origin & aim direction BEFORE applying this shot's recoil!
            let (eye, base_dir, right) = compute_shot_ray_frame(op, &move_state);
            let up = right.cross(base_dir).normalize_or_zero();
            let spread = op.current_spread_rad;
            let pap_tier = slot.pap_tier;
            let wid = slot.id;
            let is_obs = i == cur_cam_idx;

            let mut rng = rand::thread_rng();
            let recoil_impulse = apply_shot_recoil(op, &mut move_state, &mut rng);

            if is_obs {
                rig.muzzle_flash_timer = 0.045;
                rig.shake_trauma = (rig.shake_trauma + spec.recoil_pitch * 2.8).min(0.38);
            }

            events.fire.send(WeaponFireEvent {
                operator_idx: i,
                weapon_id: wid,
                pap_tier,
                muzzle_origin: eye + base_dir * 0.65 + right * 0.16 - Vec3::Y * 0.10,
                aim_dir: base_dir,
                right_dir: right,
                is_energy: spec.is_energy,
                is_ads: op.ads_blend > 0.5,
                recoil_impulse,
                is_observed_pov: is_obs,
            });

            let mut any_hit = false;
            let mut any_crit = false;
            let mut any_kill = false;
            let mut total_dmg = 0.0_f32;
            let mut splash_points: Vec<Vec3> = Vec::new();
            let max_pierce = slot.effective_penetration().max(1) as usize;
            let hs_mult = slot.effective_headshot_mult();
            let knockback = slot.effective_knockback();

            for pellet_idx in 0..spec.pellets {
                let dir = sample_pellet_dir(base_dir, right, up, spread, pellet_idx, spec.pellets, &mut rng);
                let wall_d = map.raycast_world(eye, dir, 68.0, true);

                // Collect all 3-zone hunched zombie hits closer than wall_d for true bullet penetration!
                let mut hits: Vec<(f32, Entity, HitZone)> = Vec::new();
                for (ze, z) in zombies.iter() {
                    if !z.alive || z.hp <= 0.0 {
                        continue;
                    }
                    if let Some((t, zone)) = intersect_zombie_3zone(eye, dir, z) {
                        if t < wall_d {
                            hits.push((t, ze, zone));
                        }
                    }
                }
                hits.sort_by(|a, b| a.0.total_cmp(&b.0));

                let pierced_count = hits.len().min(max_pierce);
                let start_pt = eye + right * 0.16 - Vec3::Y * 0.10 + dir * 1.25;

                if pierced_count == 0 {
                    let end_pt = eye + dir * wall_d;
                    let surface = if end_pt.y > 3.6 || end_pt.y < -3.0 {
                        ImpactSurfaceKind::Metal
                    } else {
                        ImpactSurfaceKind::Concrete
                    };
                    events.impact.send(BulletImpactEvent {
                        operator_idx: i,
                        start_pos: start_pt,
                        hit_pos: end_pt,
                        hit_normal: -dir,
                        hit_zombie: None,
                        is_headshot: false,
                        is_energy: spec.is_energy,
                        pap_tier,
                        surface,
                    });
                    if slot.effective_splash_radius() > 0.0 {
                        splash_points.push(end_pt);
                    }
                } else {
                    for (pass_idx, &(hit_t, ze, zone)) in hits.iter().take(pierced_count).enumerate() {
                        let end_pt = eye + dir * hit_t;
                        let is_headshot = zone == HitZone::Head;
                        let pierce_atten = 0.75_f32.powi(pass_idx as i32);
                        let dropoff = compute_range_dropoff(
                            hit_t,
                            spec.range_dropoff_start,
                            spec.range_dropoff_end,
                            spec.min_damage_ratio,
                        );
                        let zone_mult = match zone {
                            HitZone::Head => hs_mult,
                            HitZone::Torso => 1.0,
                            HitZone::Limb => spec.limb_mult,
                        };
                        let dealt = dmg_per_pellet * zone_mult * dropoff * pierce_atten;

                        if let Ok((_, mut z)) = zombies.get_mut(ze) {
                            if !z.alive || z.hp <= 0.0 {
                                continue;
                            }
                            let surface = if z.kind == ZombieKind::WardenBoss {
                                ImpactSurfaceKind::BossArmor
                            } else {
                                ImpactSurfaceKind::Flesh
                            };
                            events.impact.send(BulletImpactEvent {
                                operator_idx: i,
                                start_pos: if pass_idx == 0 {
                                    start_pt
                                } else {
                                    eye + dir * hits[pass_idx - 1].0
                                },
                                hit_pos: end_pt,
                                hit_normal: -dir,
                                hit_zombie: Some(ze),
                                is_headshot,
                                is_energy: spec.is_energy,
                                pap_tier,
                                surface,
                            });

                            z.hp -= dealt;
                            z.flinch_timer = if is_headshot { 0.30 } else { 0.20 };
                            z.flinch_headshot = is_headshot;
                            z.flinch_dir = dir;

                            // Directional kinetic knockback & stagger / leg-stumble impulse
                            let mass_inv = match z.kind {
                                ZombieKind::Sprinter => 1.25,
                                ZombieKind::Trooper => 1.0,
                                ZombieKind::Brute => 0.45,
                                ZombieKind::WardenBoss => 0.12,
                            };
                            let horiz_dir = Vec3::new(dir.x, 0.0, dir.z).normalize_or_zero();
                            let kb_boost = if is_headshot { 1.30 } else { 1.0 };
                            z.knockback_vel += horiz_dir * knockback * mass_inv * kb_boost;
                            z.knockback_vel = z.knockback_vel.clamp_length_max(7.5);

                            if z.kind != ZombieKind::WardenBoss {
                                if is_headshot || spec.stagger_secs >= 0.25 {
                                    z.stagger_timer = z.stagger_timer.max(spec.stagger_secs);
                                    z.attack_cd = z.attack_cd.max(0.28);
                                } else if zone == HitZone::Limb {
                                    z.leg_slow_timer = z.leg_slow_timer.max(0.40);
                                }
                            }

                            any_hit = true;
                            total_dmg += dealt;
                            if is_headshot {
                                any_crit = true;
                            }
                            op.points += 10;
                            op.hit_flash = 1.0;
                            op.field_charge = (op.field_charge + 0.012).min(1.0);

                            events.dmg.send(DamageDealtEvent {
                                attacker_idx: i,
                                target_entity: ze,
                                target_kind: z.kind,
                                damage: dealt,
                                hit_pos: end_pt,
                                hit_dir: dir,
                                is_headshot,
                                is_melee: false,
                                is_explosive: false,
                                remaining_hp: z.hp.max(0.0),
                            });

                            if z.hp <= 0.0 {
                                any_kill = true;
                                register_zombie_kill(
                                    &mut commands,
                                    op,
                                    ze,
                                    &mut z,
                                    wid,
                                    is_headshot,
                                    false,
                                    false,
                                    dir,
                                    &mut events.kill,
                                );
                            }
                        }
                        if slot.effective_splash_radius() > 0.0 {
                            splash_points.push(end_pt);
                        }
                    }
                }
            }

            // Raygun & Pack-a-Punch MUSTANG MK.II Splash Damage Wave
            let splash_rad = slot.effective_splash_radius();
            let splash_dmg = slot.effective_splash_damage() * if in_rof { 1.5 } else { 1.0 };
            if splash_rad > 0.0 && !splash_points.is_empty() {
                let kind = if spec.is_energy {
                    ExplosionKind::RaygunSplash
                } else {
                    ExplosionKind::PapExplosive
                };
                for origin in splash_points {
                    events.detonate.send(GrenadeDetonateEvent {
                        owner_idx: i,
                        world_pos: origin,
                        radius: splash_rad,
                        kind,
                    });
                    for (ze, mut z) in zombies.iter_mut() {
                        if !z.alive || z.hp <= 0.0 {
                            continue;
                        }
                        let dist = (z.pos + Vec3::Y * 0.9).distance(origin);
                        if dist <= splash_rad {
                            let falloff = (1.0 - (dist / splash_rad).powf(1.3)).clamp(0.2, 1.0);
                            let dealt = splash_dmg * falloff;
                            z.hp -= dealt;
                            let out_dir = (z.pos - origin).normalize_or_zero();
                            let mass_inv = if z.kind == ZombieKind::WardenBoss { 0.15 } else { 1.0 };
                            z.knockback_vel += Vec3::new(out_dir.x, 0.0, out_dir.z) * 4.8 * mass_inv;
                            if z.kind != ZombieKind::WardenBoss {
                                z.stagger_timer = z.stagger_timer.max(0.35);
                            }
                            any_hit = true;
                            total_dmg += dealt;
                            events.dmg.send(DamageDealtEvent {
                                attacker_idx: i,
                                target_entity: ze,
                                target_kind: z.kind,
                                damage: dealt,
                                hit_pos: z.pos + Vec3::Y * 0.9,
                                hit_dir: out_dir,
                                is_headshot: false,
                                is_melee: false,
                                is_explosive: true,
                                remaining_hp: z.hp.max(0.0),
                            });
                            if z.hp <= 0.0 {
                                any_kill = true;
                                register_zombie_kill(
                                    &mut commands,
                                    op,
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
                    if !slot.splash_safe_for_owner() {
                        let self_d = op.eye_pos().distance(origin);
                        if self_d < splash_rad * 0.72 {
                            let self_dmg = (18.0 * (1.0 - self_d / (splash_rad * 0.72)))
                                .min(op.hp - 15.0)
                                .max(0.0);
                            if self_dmg > 1.0 {
                                op.hp -= self_dmg;
                                op.hurt_flash = 0.65;
                            }
                        }
                    }
                }
            }

            if any_hit {
                events.hit.send(HitConfirmEvent {
                    operator_idx: i,
                    is_headshot: any_crit,
                    is_kill: any_kill,
                    damage: total_dmg,
                });
            }
        }

        // 5. Tactical Melee Knife [V] with Forward Micro-Lunge & Stagger
        // CRITICAL FIX (#82): AI knife NEVER cancels an in-progress reload (eliminates 0.50s < 0.81s infinite reload loop!)
        let allow_knife = want_knife && op.knife_cd <= 0.0 && (is_human || op.reload_timer <= 0.0);
        if allow_knife {
            op.knife_cd = 0.50;
            op.melee_anim_timer = 0.34;
            op.inspect_timer = 0.0;

            let (eye, dir, _) = compute_shot_ray_frame(op, &move_state);
            let wid = op.cur_weapon().id;
            let melee_dmg = if op.cur_weapon().pap_tier > 0 { 285.0 } else { 165.0 };

            let mut best_target: Option<(f32, Entity)> = None;
            for (ze, z) in zombies.iter() {
                if !z.alive || z.hp <= 0.0 {
                    continue;
                }
                let to_z = (z.pos + Vec3::Y * 1.15) - eye;
                let dist = to_z.length();
                if dist < 2.85 && to_z.normalize_or_zero().dot(dir) > 0.45 {
                    if best_target.map_or(true, |(bd, _)| dist < bd) {
                        best_target = Some((dist, ze));
                    }
                }
            }

            // Human panic knife only cancels non-committed reload cleanly
            if is_human && op.reload_timer > 0.0 && !op.reload_mag_committed {
                op.reload_timer = 0.0;
                op.reload_stage = ReloadStage::None;
                events
                    .weapon_state
                    .send(WeaponStateEvent::ReloadCancelled { operator_idx: i });
            }

            let mut hit_any = false;
            if let Some((dist, ze)) = best_target {
                if let Ok((_, mut z)) = zombies.get_mut(ze) {
                    hit_any = true;
                    if is_human && dist > 1.25 {
                        let flat_dir = Vec3::new(z.pos.x - op.pos.x, 0.0, z.pos.z - op.pos.z)
                            .normalize_or_zero();
                        runtime.human_lunge_timer = 0.11;
                        runtime.human_lunge_dir = flat_dir;
                    }
                    z.hp -= melee_dmg;
                    z.flinch_timer = 0.34;
                    z.flinch_headshot = false;
                    z.flinch_dir = dir;
                    let mass_inv = if z.kind == ZombieKind::WardenBoss { 0.15 } else { 1.0 };
                    z.knockback_vel +=
                        Vec3::new(dir.x, 0.0, dir.z).normalize_or_zero() * 4.4 * mass_inv;
                    if z.kind != ZombieKind::WardenBoss {
                        z.stagger_timer = z.stagger_timer.max(0.45);
                    }
                    op.points += 15;
                    op.hit_flash = 1.0;

                    events.dmg.send(DamageDealtEvent {
                        attacker_idx: i,
                        target_entity: ze,
                        target_kind: z.kind,
                        damage: melee_dmg,
                        hit_pos: z.pos + Vec3::Y * 1.15,
                        hit_dir: dir,
                        is_headshot: false,
                        is_melee: true,
                        is_explosive: false,
                        remaining_hp: z.hp.max(0.0),
                    });

                    let killed = z.hp <= 0.0;
                    if killed {
                        register_zombie_kill(
                            &mut commands,
                            op,
                            ze,
                            &mut z,
                            wid,
                            false,
                            true,
                            false,
                            dir,
                            &mut events.kill,
                        );
                    }
                    events.hit.send(HitConfirmEvent {
                        operator_idx: i,
                        is_headshot: false,
                        is_kill: killed,
                        damage: melee_dmg,
                    });
                }
            }
            events.weapon_state.send(WeaponStateEvent::MeleeSlash {
                operator_idx: i,
                hit: hit_any,
            });
        }
    }
}

/// Handles standard magazine staged reloads (with post-MagInsert CoD reload-cancel for humans)
/// and interruptible shell-by-shell loading for Stakeout — with ZERO infinite cancel loops!
#[allow(clippy::too_many_arguments)]
fn step_operator_reload(
    op_idx: usize,
    op: &mut OperatorState,
    is_human: bool,
    want_reload: bool,
    fire_trigger_now: bool,
    runtime: &mut CombatRuntimeState,
    wp_ev: &mut EventWriter<WeaponStateEvent>,
    dt: f32,
) {
    let spec = op.cur_weapon().spec();
    let wid = op.cur_weapon().id;

    if op.reload_timer > 0.0 {
        // Human-only intentional interrupts (never auto-cancels before MagInsert on held sprint!)
        if is_human {
            if spec.shell_by_shell && fire_trigger_now && op.cur_weapon().mag_ammo > 0 {
                op.reload_timer = 0.0;
                op.reload_stage = ReloadStage::None;
                op.reload_mag_committed = false;
                wp_ev.send(WeaponStateEvent::ReloadCompleted {
                    operator_idx: op_idx,
                    weapon_id: wid,
                });
                return;
            }
            // Authentic CoD reload-cancel: once the fresh mag is seated (`reload_mag_committed`),
            // sprinting immediately snaps back to combat ready with full ammo!
            if op.reload_mag_committed && op.is_sprinting {
                op.reload_timer = 0.0;
                op.reload_stage = ReloadStage::None;
                op.reload_mag_committed = false;
                wp_ev.send(WeaponStateEvent::ReloadCompleted {
                    operator_idx: op_idx,
                    weapon_id: wid,
                });
                return;
            }
        }

        if spec.shell_by_shell {
            op.reload_timer -= dt;
            if op.reload_timer <= 0.0 {
                let per_cycle = op.cur_weapon().shells_per_insert();
                let w = op.cur_weapon_mut();
                let need = (w.mag_size() - w.mag_ammo).max(0);
                let take = need.min(per_cycle).min(w.reserve_ammo);
                w.mag_ammo += take;
                w.reserve_ammo -= take;
                wp_ev.send(WeaponStateEvent::ReloadStageReached {
                    operator_idx: op_idx,
                    stage: ReloadStage::ShellInsert,
                });

                let more_needed = op.cur_weapon().mag_ammo < op.cur_weapon().mag_size()
                    && op.cur_weapon().reserve_ammo > 0;
                if more_needed {
                    let dur = op.cur_weapon().effective_reload_duration(false, op.speed_cola);
                    op.reload_timer = dur;
                    op.reload_duration = dur;
                    op.reload_stage = ReloadStage::ShellInsert;
                } else {
                    op.reload_timer = 0.0;
                    op.reload_stage = ReloadStage::None;
                    wp_ev.send(WeaponStateEvent::ReloadCompleted {
                        operator_idx: op_idx,
                        weapon_id: wid,
                    });
                }
            }
        } else {
            let dur = op.reload_duration.max(0.05);
            let prev_prog = 1.0 - (op.reload_timer / dur);
            op.reload_timer -= dt;
            let new_prog = 1.0 - (op.reload_timer.max(0.0) / dur);

            if prev_prog < 0.12 && new_prog >= 0.12 {
                op.reload_stage = ReloadStage::MagOut;
                wp_ev.send(WeaponStateEvent::ReloadStageReached {
                    operator_idx: op_idx,
                    stage: ReloadStage::MagOut,
                });
            }
            if prev_prog < spec.reload_mag_in_frac && new_prog >= spec.reload_mag_in_frac {
                op.reload_stage = ReloadStage::MagInsert;
                if !op.reload_mag_committed {
                    let w = op.cur_weapon_mut();
                    let need = (w.mag_size() - w.mag_ammo).max(0);
                    let take = need.min(w.reserve_ammo);
                    w.mag_ammo += take;
                    w.reserve_ammo -= take;
                    op.reload_mag_committed = true;
                }
                wp_ev.send(WeaponStateEvent::ReloadStageReached {
                    operator_idx: op_idx,
                    stage: ReloadStage::MagInsert,
                });
            }
            let need_bolt_rack = op_idx >= 4 || runtime.reload_is_empty[op_idx];
            if need_bolt_rack && prev_prog < 0.84 && new_prog >= 0.84 {
                op.reload_stage = ReloadStage::BoltRack;
                wp_ev.send(WeaponStateEvent::ReloadStageReached {
                    operator_idx: op_idx,
                    stage: ReloadStage::BoltRack,
                });
            }
            if op.reload_timer <= 0.0 {
                if !op.reload_mag_committed {
                    let w = op.cur_weapon_mut();
                    let need = (w.mag_size() - w.mag_ammo).max(0);
                    let take = need.min(w.reserve_ammo);
                    w.mag_ammo += take;
                    w.reserve_ammo -= take;
                }
                op.reload_stage = ReloadStage::None;
                op.reload_mag_committed = false;
                wp_ev.send(WeaponStateEvent::ReloadCompleted {
                    operator_idx: op_idx,
                    weapon_id: wid,
                });
            }
        }
    } else if (want_reload || op.cur_weapon().mag_ammo == 0)
        && op.cur_weapon().mag_ammo < op.cur_weapon().mag_size()
        && op.cur_weapon().reserve_ammo > 0
    {
        let is_empty = op.cur_weapon().mag_ammo == 0;
        let dur = op.cur_weapon().effective_reload_duration(is_empty, op.speed_cola);
        op.reload_timer = dur;
        op.reload_duration = dur;
        op.reload_stage = if spec.shell_by_shell {
            ReloadStage::ShellInsert
        } else {
            ReloadStage::MagOut
        };
        op.reload_mag_committed = false;
        op.inspect_timer = 0.0;
        if op_idx < 4 {
            runtime.reload_is_empty[op_idx] = is_empty;
        }
        wp_ev.send(WeaponStateEvent::ReloadStarted {
            operator_idx: op_idx,
            weapon_id: wid,
            duration: dur,
        });
    }
}

/// Updates kills, multi-kill/headshot streaks, bonus points, `ZombieDying` collapse handoff,
/// and emits `KillEvent`.
#[allow(clippy::too_many_arguments)]
pub fn register_zombie_kill(
    commands: &mut Commands,
    op: &mut OperatorState,
    ze: Entity,
    z: &mut ZombieEntity,
    weapon_id: crate::weapons::WeaponId,
    is_headshot: bool,
    is_melee: bool,
    is_explosive: bool,
    hit_dir: Vec3,
    kill_ev: &mut EventWriter<KillEvent>,
) {
    z.alive = false;
    op.kills += 1;
    op.kill_streak += 1;
    op.kill_streak_timer = 2.6;

    if is_headshot {
        op.headshots += 1;
        op.headshot_streak += 1;
        let streak_bonus = match op.headshot_streak {
            3 => 50,
            5 => 150,
            10 => 300,
            _ => 0,
        };
        op.points += 100 + streak_bonus;
    } else {
        op.headshot_streak = 0;
        op.points += if is_melee {
            130
        } else if is_explosive {
            75
        } else {
            60
        };
    }
    op.field_charge = (op.field_charge + if is_melee { 0.08 } else { 0.065 }).min(1.0);

    let death_dur = if z.kind == ZombieKind::WardenBoss {
        3.0
    } else {
        1.85
    };
    commands.entity(ze).insert(ZombieDying {
        timer: death_dur,
        max_time: death_dur,
        hit_dir,
        is_headshot,
    });
    kill_ev.send(KillEvent {
        killer_idx: op.idx,
        killer_callsign: op.callsign,
        killer_color: op.color,
        victim_entity: ze,
        victim_kind: z.kind,
        weapon_id,
        is_headshot,
        is_melee,
        is_explosive,
        hit_dir,
        streak_count: op.kill_streak,
        headshot_streak: op.headshot_streak,
    });
}

fn sample_pellet_dir(
    base_dir: Vec3,
    right: Vec3,
    up: Vec3,
    spread: f32,
    pellet_idx: u8,
    total_pellets: u8,
    rng: &mut impl Rng,
) -> Vec3 {
    if total_pellets <= 1 {
        let ang = rng.gen_range(0.0..TAU);
        let rad = rng.gen_range(0.0_f32..1.0_f32).sqrt() * spread;
        return (base_dir + right * (ang.cos() * rad) + up * (ang.sin() * rad)).normalize_or_zero();
    }
    if pellet_idx == 0 {
        let ang = rng.gen_range(0.0..TAU);
        let rad = rng.gen_range(0.0..spread * 0.25);
        return (base_dir + right * (ang.cos() * rad) + up * (ang.sin() * rad)).normalize_or_zero();
    }
    let ring_n = (total_pellets - 1) as f32;
    let base_ang = ((pellet_idx - 1) as f32 / ring_n) * TAU;
    let ang = base_ang + rng.gen_range(-0.22..0.22);
    let rad = spread * rng.gen_range(0.42..1.0);
    (base_dir + right * (ang.cos() * rad) + up * (ang.sin() * rad)).normalize_or_zero()
}

#[inline]
pub fn compute_range_dropoff(dist: f32, start: f32, end: f32, min_ratio: f32) -> f32 {
    if dist <= start || end <= start {
        return 1.0;
    }
    let t = ((dist - start) / (end - start)).clamp(0.0, 1.0);
    1.0 + (min_ratio - 1.0) * t
}

/// 1:1 Animated-Mesh-Synced 3-Zone Analytical Ray-Zombie Intersection (`#77` Blender ground truth
/// + generous AAA CoD bullet-sphere thickness padding & point-blank inside-capsule support!).
pub fn intersect_zombie_3zone(ro: Vec3, rd: Vec3, z: &ZombieEntity) -> Option<(f32, HitZone)> {
    let fwd = Vec3::new(-z.yaw.sin(), 0.0, -z.yaw.cos());
    let head_c = zombie_head_world_pos(z.kind, z.pos, z.yaw, z.head_y);

    // Exact #77 animated mesh bounds + CoD bullet-sphere thickness padding (+0.04..0.06m)
    let (head_r, torso_fwd, torso_y0, torso_y1, torso_r, leg_y0, leg_y1, leg_r) = match z.kind {
        ZombieKind::Trooper => (0.40, 0.05, 0.95, 1.66, 0.58, 0.08, 1.00, 0.48),
        ZombieKind::Brute => (0.46, 0.06, 1.12, 1.96, 0.68, 0.10, 1.18, 0.56),
        ZombieKind::Sprinter => (0.40, 0.05, 0.88, 1.56, 0.56, 0.08, 0.94, 0.46),
        ZombieKind::WardenBoss => (0.56, 0.04, 1.45, 2.45, 0.92, 0.10, 1.52, 0.74),
    };

    let head_t = ray_sphere(ro, rd, head_c, head_r);

    let torso_xz = z.pos + fwd * torso_fwd;
    let torso_t = ray_vertical_capsule(
        ro,
        rd,
        torso_xz.x,
        torso_xz.z,
        z.pos.y + torso_y0,
        z.pos.y + torso_y1,
        torso_r,
    );
    let legs_t = ray_vertical_capsule(
        ro,
        rd,
        z.pos.x,
        z.pos.z,
        z.pos.y + leg_y0,
        z.pos.y + leg_y1,
        leg_r,
    );

    // Generous FPS headshot priority when head & upper torso both intersect within 0.24m
    if let Some(th) = head_t {
        let body_front = torso_t.unwrap_or(f32::MAX);
        if th <= body_front + 0.24 {
            return Some((th, HitZone::Head));
        }
    }
    match (torso_t, legs_t) {
        (Some(tt), Some(tl)) => {
            if tt <= tl {
                Some((tt, HitZone::Torso))
            } else {
                Some((tl, HitZone::Limb))
            }
        }
        (Some(tt), None) => Some((tt, HitZone::Torso)),
        (None, Some(tl)) => Some((tl, HitZone::Limb)),
        (None, None) => head_t.map(|th| (th, HitZone::Head)),
    }
}

/// Ray-sphere intersection with point-blank inside-sphere support (`t_near <= 0.05 && t_far > 0.05`).
pub fn ray_sphere(ro: Vec3, rd: Vec3, center: Vec3, radius: f32) -> Option<f32> {
    let oc = ro - center;
    let b = oc.dot(rd);
    let c = oc.length_squared() - radius * radius;
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let s = disc.sqrt();
    let t_near = -b - s;
    let t_far = -b + s;
    if t_near > 0.05 {
        Some(t_near)
    } else if t_far > 0.05 {
        Some(0.05)
    } else {
        None
    }
}

/// Exact analytical ray vs vertical capsule `[(cx, y0, cz) .. (cx, y1, cz)]` with radius `r`,
/// including point-blank inside-capsule hits (`t_near <= 0.05 && t_far > 0.05`).
pub fn ray_vertical_capsule(
    ro: Vec3,
    rd: Vec3,
    cx: f32,
    cz: f32,
    y0: f32,
    y1: f32,
    r: f32,
) -> Option<f32> {
    let mut best: Option<f32> = None;

    let ox = ro.x - cx;
    let oz = ro.z - cz;
    let a = rd.x * rd.x + rd.z * rd.z;
    if a > 1e-6 {
        let b = ox * rd.x + oz * rd.z;
        let c = ox * ox + oz * oz - r * r;
        let disc = b * b - a * c;
        if disc >= 0.0 {
            let s = disc.sqrt();
            let t_near = (-b - s) / a;
            let t_far = (-b + s) / a;
            let t_cand = if t_near > 0.05 {
                Some(t_near)
            } else if t_far > 0.05 {
                Some(0.05)
            } else {
                None
            };
            if let Some(t) = t_cand {
                let hy = ro.y + rd.y * t;
                if hy >= y0 && hy <= y1 {
                    best = Some(t);
                }
            }
        }
    }

    if let Some(t_top) = ray_sphere(ro, rd, Vec3::new(cx, y1, cz), r) {
        if best.map_or(true, |b| t_top < b) {
            best = Some(t_top);
        }
    }
    if let Some(t_bot) = ray_sphere(ro, rd, Vec3::new(cx, y0, cz), r) {
        if best.map_or(true, |b| t_bot < b) {
            best = Some(t_bot);
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_zombie(kind: ZombieKind, pos: Vec3, yaw: f32) -> ZombieEntity {
        let (head_y, radius) = match kind {
            ZombieKind::Trooper => (1.82, 0.42),
            ZombieKind::Brute => (2.15, 0.54),
            ZombieKind::Sprinter => (1.72, 0.40),
            ZombieKind::WardenBoss => (2.68, 0.78),
        };
        ZombieEntity {
            kind,
            pos,
            prev_pos: pos,
            vel: Vec3::ZERO,
            yaw,
            hp: 150.0,
            max_hp: 150.0,
            speed: 3.35,
            head_y,
            radius,
            alive: true,
            attack_cd: 0.0,
            attack_telegraph: 0.0,
            flinch_timer: 0.0,
            flinch_headshot: false,
            flinch_dir: Vec3::ZERO,
            knockback_vel: Vec3::ZERO,
            stagger_timer: 0.0,
            leg_slow_timer: 0.0,
            walk_phase: 0.0,
            boss_phase: 0,
            shockwave_cd: 3.5,
            shockwave_telegraph: 0.0,
        }
    }

    #[test]
    fn verifies_3zone_hunched_hitboxes_and_point_blank_hitreg() {
        let z = make_test_zombie(ZombieKind::Trooper, Vec3::new(0.0, 0.0, -10.0), std::f32::consts::PI);
        // Aim dead at animated hunched head center (1.82m high, +0.14m forward toward player)
        let head_world = zombie_head_world_pos(z.kind, z.pos, z.yaw, z.head_y);
        let eye = Vec3::new(0.0, 1.65, 0.0);
        let dir_head = (head_world - eye).normalize();
        let (_, z_head) = intersect_zombie_3zone(eye, dir_head, &z).unwrap();
        assert_eq!(z_head, HitZone::Head);

        // Aim at center chest (y=1.35)
        let dir_chest = (Vec3::new(0.0, 1.35, -10.0) - eye).normalize();
        let (_, z_torso) = intersect_zombie_3zone(eye, dir_chest, &z).unwrap();
        assert_eq!(z_torso, HitZone::Torso);

        // Aim at legs (y=0.45)
        let dir_leg = (Vec3::new(0.0, 0.45, -10.0) - eye).normalize();
        let (_, z_limb) = intersect_zombie_3zone(eye, dir_leg, &z).unwrap();
        assert_eq!(z_limb, HitZone::Limb);

        // Point-blank face-to-face shot (0.25m away — inside 0.40m/0.58m padded radius!) MUST HIT!
        let z_close = make_test_zombie(ZombieKind::Trooper, Vec3::new(0.0, 0.0, -0.35), std::f32::consts::PI);
        let hit_pb = intersect_zombie_3zone(Vec3::new(0.0, 1.65, 0.0), Vec3::NEG_Z, &z_close);
        assert!(hit_pb.is_some(), "Point-blank shot must never whiff!");
    }

    #[test]
    fn verifies_shot_1_hits_exact_crosshair_before_recoil() {
        let mut op = OperatorState::new(0, Vec3::ZERO, true);
        let ms = PlayerMovementState::default();
        let z = make_test_zombie(ZombieKind::Trooper, Vec3::new(0.0, 0.0, -12.0), std::f32::consts::PI);
        let head = zombie_head_world_pos(z.kind, z.pos, z.yaw, z.head_y);
        let eye0 = Vec3::new(0.0, 1.65, 0.0);
        let to_head = head - eye0;
        let horiz = Vec2::new(to_head.x, to_head.z).length();
        op.yaw = (-to_head.x).atan2(-to_head.z);
        op.pitch = to_head.y.atan2(horiz);

        // Sample ray BEFORE applying recoil — must nail exact headshot at 12m!
        let (eye, dir, _) = compute_shot_ray_frame(&op, &ms);
        let res = intersect_zombie_3zone(eye, dir, &z);
        assert_eq!(res.map(|(_, zone)| zone), Some(HitZone::Head));
    }

    #[test]
    fn verifies_range_dropoff_monotonic() {
        assert!((compute_range_dropoff(5.0, 14.0, 32.0, 0.65) - 1.0).abs() < 1e-5);
        let mid = compute_range_dropoff(23.0, 14.0, 32.0, 0.65);
        assert!((mid - 0.825).abs() < 1e-4);
        assert!((compute_range_dropoff(50.0, 14.0, 32.0, 0.65) - 0.65).abs() < 1e-5);
    }
}
