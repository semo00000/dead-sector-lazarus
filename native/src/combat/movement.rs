use bevy::prelude::*;

use crate::ai::tarmac::SquadAction;
use crate::combat::{
    classify_floor_material, step_spring_critical, CombatRuntimeState, BASE_WALK_SPEED,
    CROUCH_MULT, GRAVITY, JUMP_VEL, PLAYER_RADIUS, SLIDE_DUR, SLIDE_SPEED, SPRINT_MULT,
};
use crate::core::events::MovementEvent;
use crate::core::state::{
    CameraRigState, FieldUpgradeKind, GameWorldState, HumanInputState, OperatorState,
    PlayerMovementState,
};
use crate::map::FacilityMap;

// Human AAA Movement Constants (CoD MWIII grounded snap + Titanfall/Apex slide momentum)
const HUMAN_GROUND_ACCEL: f32 = 48.0;
const HUMAN_GROUND_FRICTION: f32 = 42.0;
const HUMAN_COUNTER_STRAFE_MULT: f32 = 1.85;
const HUMAN_AIR_ACCEL: f32 = 14.0;
const HUMAN_AIR_WISH_CAP: f32 = 2.60;
const HUMAN_AIR_DRAG: f32 = 0.45;
const COYOTE_TIME_SECS: f32 = 0.100;
const HUMAN_SLIDE_DUR: f32 = 0.68;
const HUMAN_SLIDE_CD: f32 = 0.72;
const HUMAN_SLIDE_MIN_SPEED: f32 = 10.4;
const HUMAN_SLIDE_MAX_SPEED: f32 = 12.2;
const HUMAN_SLIDE_DOWNHILL_MAX: f32 = 13.2;
const HUMAN_SLIDE_HOP_CAP: f32 = 9.2;

/// Pure planar velocity integrator for Human AAA movement (extracted for clean unit testing).
pub fn integrate_human_planar_velocity(
    vel_xz: Vec2,
    wish_dir: Vec2,
    wish_mag: f32,
    target_speed: f32,
    is_grounded: bool,
    dt: f32,
) -> Vec2 {
    if is_grounded {
        let cur_speed = vel_xz.length();
        if wish_mag < 0.01 {
            let new_speed = (cur_speed - HUMAN_GROUND_FRICTION * dt).max(0.0);
            if cur_speed > 1e-5 {
                vel_xz * (new_speed / cur_speed)
            } else {
                Vec2::ZERO
            }
        } else {
            let target_vel = wish_dir * (target_speed * wish_mag);
            let alignment = if cur_speed > 0.35 {
                (vel_xz / cur_speed).dot(wish_dir)
            } else {
                1.0
            };

            if cur_speed > 0.5 && alignment < -0.15 {
                // Crisp counter-strafe braking boost (zero ice-skating!)
                let delta = target_vel - vel_xz;
                let max_step = HUMAN_GROUND_ACCEL * HUMAN_COUNTER_STRAFE_MULT * dt;
                if delta.length() <= max_step {
                    target_vel
                } else {
                    vel_xz + delta.normalize() * max_step
                }
            } else if cur_speed > target_speed + 0.25 && alignment > 0.5 {
                // Preserve post-slide/landing carry organically while bleeding excess speed smoothly
                let new_speed = (cur_speed - HUMAN_GROUND_FRICTION * 0.55 * dt).max(target_speed);
                let blended_dir = (vel_xz.normalize() * 0.80 + wish_dir * 0.20).normalize_or_zero();
                blended_dir * new_speed
            } else {
                let delta = target_vel - vel_xz;
                let max_step = HUMAN_GROUND_ACCEL * dt;
                if delta.length() <= max_step {
                    target_vel
                } else {
                    vel_xz + delta.normalize() * max_step
                }
            }
        }
    } else {
        // Source / Titanfall momentum-preserving air-strafe acceleration
        let mut v = vel_xz;
        if wish_mag >= 0.01 {
            let current_proj = v.dot(wish_dir);
            let add_speed = (HUMAN_AIR_WISH_CAP * wish_mag - current_proj).max(0.0);
            let accel_speed = (HUMAN_AIR_ACCEL * target_speed.max(BASE_WALK_SPEED) * dt).min(add_speed);
            v += wish_dir * accel_speed;
        }
        v * (-HUMAN_AIR_DRAG * dt).exp()
    }
}

/// Steps 3D multi-floor operator movement (`SimSet::Movement`, 60 Hz `FixedUpdate`).
/// Maintains a strict firewall between Human Alpha AAA kinesthetics and AI exact-parity kinematics.
pub fn step_operator_movement(
    time: Res<Time>,
    mut state: ResMut<GameWorldState>,
    mut input: ResMut<HumanInputState>,
    mut move_state: ResMut<PlayerMovementState>,
    mut runtime: ResMut<CombatRuntimeState>,
    mut rig: ResMut<CameraRigState>,
    map: Res<FacilityMap>,
    mut move_ev: EventWriter<MovementEvent>,
) {
    let dt = time.delta_secs();
    state.elapsed_match += dt;
    state.shockwave_incoming = (state.shockwave_incoming - dt * 1.4).max(0.0);

    // Sync HumanInputState -> Alpha SquadAction without prematurely clearing Combat one-shot queues!
    if let Some(alpha) = state.operators.first_mut() {
        if alpha.is_human {
            alpha.last_action = SquadAction {
                move_forward: input.move_forward,
                move_strafe: input.move_strafe,
                turn_yaw_rate: 0.0,
                aim_pitch_rate: 0.0,
                sprint: input.sprint_held,
                fire: input.fire_held || input.fire_buffer_timer > 0.0,
                ads: input.ads_held,
                reload: input.reload_queued,
                knife: input.knife_queued,
                interact: input.interact_held,
                grenade: input.grenade_queued || input.grenade_held,
                switch_weapon: input.switch_queued,
                jump: input.jump_buffer_timer > 0.0,
                crouch_slide: input.crouch_held,
                monkey_bomb: false,
                field_upgrade: input.field_queued,
            };
        }
    }

    let op_count = state.operators.len();
    for i in 0..op_count {
        let act = state.operators[i].last_action;
        let op = &mut state.operators[i];
        op.prev_pos = op.pos;

        // Shared cooldown & regen ticks
        op.fire_cd = (op.fire_cd - dt).max(0.0);
        op.knife_cd = (op.knife_cd - dt).max(0.0);
        op.melee_anim_timer = (op.melee_anim_timer - dt).max(0.0);
        op.equip_timer = (op.equip_timer - dt).max(0.0);
        op.inspect_timer = (op.inspect_timer - dt).max(0.0);
        op.switch_cd = (op.switch_cd - dt).max(0.0);
        op.slide_cd = (op.slide_cd - dt).max(0.0);
        op.hurt_cd += dt;
        op.hurt_flash = (op.hurt_flash - dt * 2.5).max(0.0);
        op.hit_flash = (op.hit_flash - dt * 3.0).max(0.0);
        op.last_damage_timer = (op.last_damage_timer - dt).max(0.0);
        op.kill_streak_timer = (op.kill_streak_timer - dt).max(0.0);
        if op.kill_streak_timer <= 0.0 {
            op.kill_streak = 0;
        }
        op.field_charge = (op.field_charge + dt * 0.014).min(1.0);
        if op.field_timer > 0.0 {
            op.field_timer = (op.field_timer - dt).max(0.0);
        }

        if op.is_downed {
            op.is_sprinting = false;
            op.is_sliding = false;
            op.bleedout_timer -= dt;
            op.revive_progress = (op.revive_progress - dt * 0.35).max(0.0);
            if op.bleedout_timer <= 0.0 {
                let sp = &map.data.squad_spawns[i % map.data.squad_spawns.len()];
                op.pos = Vec3::new(sp.x, sp.y, sp.z);
                op.prev_pos = op.pos;
                op.vel = Vec3::ZERO;
                op.is_downed = false;
                op.hp = op.max_hp;
                op.bleedout_timer = 30.0;
                op.juggernog = false;
                op.max_hp = 150.0;
            }
            if op.is_human {
                update_human_camera_springs(op, &mut move_state, act, dt);
            }
            continue;
        }

        if op.hurt_cd >= 2.8 && op.hp < op.max_hp {
            op.hp = (op.hp + op.max_hp * 0.45 * dt).min(op.max_hp);
        }

        if op.is_human {
            step_human_kinesthetics(
                i,
                op,
                &mut input,
                &mut move_state,
                &mut runtime,
                &mut rig,
                &map,
                &mut move_ev,
                dt,
            );
        } else {
            step_ai_exact_kinematics(
                i,
                op,
                act,
                &mut runtime,
                &map,
                &mut move_ev,
                dt,
            );
        }
    }
}

/// Full AAA Human Movement Controller (CoD MWIII + Titanfall 2 / Apex Legends).
#[allow(clippy::too_many_arguments)]
fn step_human_kinesthetics(
    op_idx: usize,
    op: &mut OperatorState,
    input: &mut HumanInputState,
    move_state: &mut PlayerMovementState,
    runtime: &mut CombatRuntimeState,
    rig: &mut CameraRigState,
    map: &FacilityMap,
    move_ev: &mut EventWriter<MovementEvent>,
    dt: f32,
) {
    let act = op.last_action;
    let fwd = Vec3::new(-op.yaw.sin(), 0.0, -op.yaw.cos());
    let right = Vec3::new(op.yaw.cos(), 0.0, -op.yaw.sin());
    let mut wish3 = fwd * act.move_forward + right * act.move_strafe;
    let raw_wish_len = wish3.length();
    let wish_mag = raw_wish_len.min(1.0);
    if raw_wish_len > 1e-4 {
        wish3 /= raw_wish_len;
    }
    let wish_dir = Vec2::new(wish3.x, wish3.z);

    let mut base_speed = BASE_WALK_SPEED;
    if op.stamin_up {
        base_speed *= 1.15;
    }
    if op.field_kind == FieldUpgradeKind::AetherShroud && op.field_timer > 0.0 {
        base_speed *= 1.30;
    }

    let horiz_spd = Vec2::new(op.vel.x, op.vel.z).length();
    let crouch_pressed = input.crouch_just_pressed;
    input.crouch_just_pressed = false;
    move_state.slide_cancel_boost = (move_state.slide_cancel_boost - dt).max(0.0);

    // 1. Tactical Slide Entry (momentum-preserving from sprint)
    let want_slide = (crouch_pressed || input.crouch_held)
        && input.sprint_held
        && op.is_grounded
        && !op.is_sliding
        && op.slide_cd <= 0.0
        && op.stamina >= 18.0
        && horiz_spd >= 5.6
        && act.move_forward > 0.15;

    if want_slide {
        op.is_sliding = true;
        op.is_crouching = false;
        op.is_sprinting = false;
        op.slide_timer = HUMAN_SLIDE_DUR;
        op.slide_cd = HUMAN_SLIDE_CD;
        op.stamina -= 18.0;
        move_state.slide_elapsed = 0.0;

        let dir_xz = if horiz_spd > 0.5 {
            Vec2::new(op.vel.x, op.vel.z) / horiz_spd
        } else {
            wish_dir
        };
        op.slide_dir = Vec3::new(dir_xz.x, 0.0, dir_xz.y).normalize_or_zero();
        let entry_spd = (horiz_spd.max(base_speed * SPRINT_MULT) * 1.34)
            .clamp(HUMAN_SLIDE_MIN_SPEED, HUMAN_SLIDE_MAX_SPEED);
        op.vel.x = op.slide_dir.x * entry_spd;
        op.vel.z = op.slide_dir.z * entry_spd;
        move_ev.send(MovementEvent::SlideStart {
            operator_idx: op_idx,
            pos: op.pos,
        });
    } else if op.is_sliding {
        move_state.slide_elapsed += dt;
        op.is_sprinting = false;

        // Slide-Cancel B: Crouch re-tap or ADS press after 140ms snaps into combat ready!
        if move_state.slide_elapsed >= 0.14 && (crouch_pressed || input.ads_held) {
            op.is_sliding = false;
            op.is_crouching = false;
            op.vel.x *= 0.78;
            op.vel.z *= 0.78;
            move_state.sprint_to_fire_timer = 0.0;
            move_state.slide_cancel_boost = 0.22;
            move_ev.send(MovementEvent::SlideCancel {
                operator_idx: op_idx,
                pos: op.pos,
            });
        } else {
            // Lateral carve steering (±24 deg/s)
            if act.move_strafe.abs() > 0.05 {
                let rot = Quat::from_rotation_y(-act.move_strafe * 0.42 * dt);
                op.slide_dir = (rot * op.slide_dir).normalize_or_zero();
            }

            // Titanfall/Apex slope momentum probe on ramps & staircases
            let ahead_y = map.resolve_support_y(
                op.pos.x + op.slide_dir.x * 0.85,
                op.pos.y,
                op.pos.z + op.slide_dir.z * 0.85,
                0.72,
            );
            let slope = (ahead_y - op.pos.y) / 0.85;
            let mut cur_s = Vec2::new(op.vel.x, op.vel.z).length();
            if slope < -0.10 && op.is_grounded {
                // Downhill ramp boosts speed & stretches slide duration!
                cur_s = (cur_s + (-slope) * 4.2 * dt).min(HUMAN_SLIDE_DOWNHILL_MAX);
                op.slide_timer -= dt * 0.38;
            } else if slope > 0.12 && op.is_grounded {
                cur_s = (cur_s - 15.5 * dt).max(3.6);
                op.slide_timer -= dt * 1.45;
            } else {
                cur_s = (cur_s - 8.2 * dt).max(4.4);
                op.slide_timer -= dt;
            }
            op.vel.x = op.slide_dir.x * cur_s;
            op.vel.z = op.slide_dir.z * cur_s;

            if op.slide_timer <= 0.0 || (!op.is_grounded && move_state.slide_elapsed > 0.25) {
                op.is_sliding = false;
                op.is_crouching = input.crouch_held && op.is_grounded;
            }
        }
    }

    // 2. Planar Ground / Air Movement (when not actively sliding)
    if !op.is_sliding {
        op.is_crouching = input.crouch_held && op.is_grounded;
        let sprinting = input.sprint_held
            && !op.is_crouching
            && !input.ads_held
            && !input.fire_held
            && input.fire_buffer_timer <= 0.0
            && runtime.human_semi_fire_timer <= 0.0
            && op.stamina > 2.0
            && act.move_forward > 0.25
            && op.ads_blend < 0.25;
        op.is_sprinting = sprinting;

        let mut target_speed = base_speed;
        if sprinting {
            target_speed *= SPRINT_MULT;
            op.stamina = (op.stamina - 22.0 * dt).max(0.0);
        } else {
            op.stamina = (op.stamina + 26.0 * dt).min(100.0);
        }

        if op.is_crouching {
            target_speed *= CROUCH_MULT;
        } else if op.ads_blend > 0.15 {
            let ads_m = op.cur_weapon().spec().ads_move_mult;
            target_speed *= 1.0 + (ads_m - 1.0) * op.ads_blend;
        } else if !sprinting && wish_mag > 0.01 {
            // Subtle directional weight (backpedal 0.86x, pure strafe 0.94x)
            let dir_mult = if act.move_forward < -0.15 {
                0.86
            } else if act.move_forward.abs() < 0.15 && act.move_strafe.abs() > 0.15 {
                0.94
            } else {
                1.0
            };
            target_speed *= dir_mult;
        }

        let next_xz = integrate_human_planar_velocity(
            Vec2::new(op.vel.x, op.vel.z),
            wish_dir,
            wish_mag,
            target_speed,
            op.is_grounded,
            dt,
        );
        op.vel.x = next_xz.x;
        op.vel.z = next_xz.y;
    }

    // Apply brief tactical melee forward lunge velocity
    if runtime.human_lunge_timer > 0.0 {
        runtime.human_lunge_timer = (runtime.human_lunge_timer - dt).max(0.0);
        op.vel.x = runtime.human_lunge_dir.x * 8.4;
        op.vel.z = runtime.human_lunge_dir.z * 8.4;
    }

    // 3. Jump + 100ms Coyote Time + 120ms Jump Input Buffer + Slide-Cancel Hop!
    if input.jump_buffer_timer > 0.0 {
        let can_slide_hop = op.is_sliding && move_state.slide_elapsed >= 0.07;
        let can_regular_jump = !op.is_sliding && (op.is_grounded || move_state.coyote_timer > 0.0);

        if can_slide_hop {
            // Slide-Cancel A: Momentum-preserving Jump Hop + instant weapon readiness!
            op.is_sliding = false;
            op.is_crouching = false;
            let cur_xz = Vec2::new(op.vel.x, op.vel.z);
            let hop_spd = cur_xz.length().min(HUMAN_SLIDE_HOP_CAP);
            let hop_dir = cur_xz.normalize_or_zero();
            op.vel.x = hop_dir.x * hop_spd;
            op.vel.z = hop_dir.y * hop_spd;
            op.vel.y = JUMP_VEL * 1.03;
            op.is_grounded = false;
            input.jump_buffer_timer = 0.0;
            move_state.coyote_timer = 0.0;
            move_state.sprint_to_fire_timer = 0.0;
            move_state.slide_cancel_boost = 0.20;
            move_ev.send(MovementEvent::SlideCancel {
                operator_idx: op_idx,
                pos: op.pos,
            });
            move_ev.send(MovementEvent::Jump {
                operator_idx: op_idx,
                pos: op.pos,
            });
        } else if can_regular_jump {
            op.vel.y = JUMP_VEL;
            op.is_grounded = false;
            op.is_crouching = false;
            input.jump_buffer_timer = 0.0;
            move_state.coyote_timer = 0.0;
            move_ev.send(MovementEvent::Jump {
                operator_idx: op_idx,
                pos: op.pos,
            });
        }
    }

    // Vertical gravity with tactile apex hang & crisp descent
    let grav_mult = if !op.is_grounded && op.vel.y.abs() < 1.15 {
        0.86
    } else if !op.is_grounded && op.vel.y < -1.15 {
        1.12
    } else {
        1.0
    };
    op.vel.y += GRAVITY * grav_mult * dt;

    // 4. 3D Multi-Floor Collision & Stair Step-Up Smoothing Injection
    let was_grounded = op.is_grounded;
    let prev_y = op.pos.y;
    let pre_impact_vy = op.vel.y;
    let next_pos = op.pos + op.vel * dt;
    let height = if op.is_crouching || op.is_sliding {
        1.20
    } else {
        1.85
    };
    let mut resolved = map.resolve_horizontal(next_pos, PLAYER_RADIUS, height);
    let support_y = map.resolve_support_y(resolved.x, op.pos.y, resolved.z, 0.72);

    if resolved.y <= support_y && op.vel.y <= 0.0 {
        resolved.y = support_y;
        op.vel.y = 0.0;
        op.is_grounded = true;
    } else if op.is_grounded && (op.pos.y - support_y).abs() < 0.55 && op.vel.y <= 0.0 {
        resolved.y = support_y;
        op.vel.y = 0.0;
    } else {
        op.is_grounded = false;
    }

    // Stair step-up/down smoothing: absorbs discrete floor pops into critically damped offset!
    if was_grounded && op.is_grounded {
        let dy = resolved.y - prev_y;
        if dy.abs() > 0.015 && dy.abs() <= 0.75 {
            move_state.stair_offset = (move_state.stair_offset - dy).clamp(-0.65, 0.65);
        }
    }

    // Velocity-scaled landing dip & thud event
    if !was_grounded && op.is_grounded {
        let fall_speed = (-pre_impact_vy).max(0.0);
        if fall_speed > 2.2 {
            let norm = ((fall_speed - 2.2) / 10.0).clamp(0.0, 1.0);
            move_state.landing_dip_vel -= 1.85 + norm * 4.4;
            move_state.aim_punch_vel.x -= 0.18 + norm * 0.52;
            rig.shake_trauma = (rig.shake_trauma + 0.06 + norm * 0.22).min(0.85);
            move_ev.send(MovementEvent::Land {
                operator_idx: op_idx,
                pos: resolved,
                impact_speed: fall_speed,
            });
        }
    }

    // Update coyote timer cleanly
    if op.is_grounded {
        move_state.coyote_timer = COYOTE_TIME_SECS;
    } else {
        move_state.coyote_timer = (move_state.coyote_timer - dt).max(0.0);
    }
    move_state.was_grounded = op.is_grounded;
    move_state.prev_vertical_vel = op.vel.y;

    // 60 Hz dt-scaled stuck_score
    let moved = Vec2::new(resolved.x - op.prev_pos.x, resolved.z - op.prev_pos.z).length();
    if wish_mag > 0.35 && moved < 0.04 * (dt / 0.05) {
        op.stuck_score = (op.stuck_score + dt * 1.4).min(1.0);
    } else {
        op.stuck_score = (op.stuck_score - dt * 2.0).max(0.0);
    }
    op.pos = resolved;

    let final_horiz = Vec2::new(op.vel.x, op.vel.z).length();
    if op.is_grounded && !op.is_sliding {
        op.bob_phase += final_horiz * dt * 2.4;
    }

    // 5. Critically Damped Camera Kinesthetics Springs (Stair, Eye, Landing, Roll, FOV, Aim-Punch)
    update_human_camera_springs(op, move_state, act, dt);

    // 6. Stride-Synced Surface-Aware Footsteps
    if op.is_grounded && final_horiz > 1.1 && !op.is_sliding {
        move_state.footstep_accum += final_horiz * dt;
        let stride = if op.is_sprinting {
            2.70
        } else if op.is_crouching {
            1.60
        } else {
            2.15
        };
        if move_state.footstep_accum >= stride {
            move_state.footstep_accum -= stride;
            let floor_kind = classify_floor_material(map, op.pos);
            move_ev.send(MovementEvent::Footstep {
                operator_idx: op_idx,
                pos: op.pos,
                sprinting: op.is_sprinting,
                floor_kind,
            });
        }
    }
}

/// Steps all critically damped camera springs for Human Alpha at 60 Hz.
fn update_human_camera_springs(
    op: &OperatorState,
    ms: &mut PlayerMovementState,
    act: SquadAction,
    dt: f32,
) {
    // 1. Stair vertical step-up smoother -> 0
    step_spring_critical(&mut ms.stair_offset, &mut ms.stair_offset_vel, 0.0, 24.0, dt);

    // 2. Stance eye-height spring (1.65 stand / 1.05 crouch / 0.82 slide / 0.55 downed)
    let target_eye = op.stance_eye_height();
    step_spring_critical(&mut ms.eye_height_smooth, &mut ms.eye_height_vel, target_eye, 19.0, dt);

    // 3. Landing vertical dip spring -> 0
    step_spring_critical(&mut ms.landing_dip, &mut ms.landing_dip_vel, 0.0, 18.0, dt);
    ms.landing_dip = ms.landing_dip.clamp(-0.26, 0.04);

    // 4. Camera roll banking (strafe ±1.5°, slide ±3.8°, attenuated 75% in ADS)
    let strafe_bank = -act.move_strafe * 1.5_f32.to_radians() * (1.0 - op.ads_blend * 0.75);
    let slide_bank = if op.is_sliding {
        let dir_sign = if act.move_strafe.abs() > 0.15 {
            -act.move_strafe.signum()
        } else {
            -1.0
        };
        dir_sign * 3.6_f32.to_radians() * (1.0 - op.ads_blend * 0.6)
    } else {
        0.0
    };
    step_spring_critical(
        &mut ms.strafe_roll_smooth,
        &mut ms.strafe_roll_vel,
        strafe_bank + slide_bank,
        18.0,
        dt,
    );

    // 5. Dynamic FOV punch (+5.5° sprint, +8.5° slide scaled by speed, weapon-specific ADS zoom)
    let horiz_spd = Vec2::new(op.vel.x, op.vel.z).length();
    let ads_fov = op.cur_weapon().spec().ads_fov_delta_deg * op.ads_blend;
    let speed_fov = if op.is_sliding {
        8.5 * (horiz_spd / SLIDE_SPEED).clamp(0.45, 1.15)
    } else if op.is_sprinting && horiz_spd > 4.2 {
        5.5 * ((horiz_spd - 4.2) / 3.6).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let target_fov = ads_fov + speed_fov * (1.0 - op.ads_blend);
    let fov_omega = if op.ads_blend > 0.1 { 21.0 } else { 14.5 };
    step_spring_critical(&mut ms.fov_offset_deg, &mut ms.fov_offset_vel, target_fov, fov_omega, dt);

    // 6. Directional aim-punch 3-axis spring -> 0
    step_spring_critical(&mut ms.aim_punch.x, &mut ms.aim_punch_vel.x, 0.0, 20.0, dt);
    step_spring_critical(&mut ms.aim_punch.y, &mut ms.aim_punch_vel.y, 0.0, 20.0, dt);
    step_spring_critical(&mut ms.aim_punch.z, &mut ms.aim_punch_vel.z, 0.0, 20.0, dt);
    ms.aim_punch = ms.aim_punch.clamp(Vec3::splat(-0.22), Vec3::splat(0.22));
}

/// Exact AI Kinematics Parity Branch (`!op.is_human`) — 100% faithful to `train_multimap_v5.py`.
/// Zero human coyote/buffer/counter-strafe/aim-punch drift, while still emitting spatial movement events!
fn step_ai_exact_kinematics(
    op_idx: usize,
    op: &mut OperatorState,
    act: SquadAction,
    runtime: &mut CombatRuntimeState,
    map: &FacilityMap,
    move_ev: &mut EventWriter<MovementEvent>,
    dt: f32,
) {
    // Exact Gen 510/v5 smooth camera turn & horizon-damped pitch (AI_PITCH_DAMPING = 2.8)
    op.yaw += act.turn_yaw_rate * dt;
    op.pitch = (op.pitch + (act.aim_pitch_rate - op.pitch * 2.8) * dt).clamp(-0.85, 0.65);

    let fwd = Vec3::new(-op.yaw.sin(), 0.0, -op.yaw.cos());
    let right = Vec3::new(op.yaw.cos(), 0.0, -op.yaw.sin());
    let mut wish = fwd * act.move_forward + right * act.move_strafe;
    if wish.length_squared() > 1.0 {
        wish = wish.normalize();
    }

    if act.crouch_slide
        && act.sprint
        && op.is_grounded
        && !op.is_sliding
        && op.slide_cd <= 0.0
        && op.stamina >= 18.0
        && wish.length_squared() > 0.2
    {
        op.is_sliding = true;
        op.slide_timer = SLIDE_DUR;
        op.slide_cd = 0.85;
        op.stamina -= 18.0;
        op.slide_dir = wish.normalize();
        move_ev.send(MovementEvent::SlideStart {
            operator_idx: op_idx,
            pos: op.pos,
        });
    }

    let mut speed = BASE_WALK_SPEED;
    if op.stamin_up {
        speed *= 1.15;
    }
    if op.field_kind == FieldUpgradeKind::AetherShroud && op.field_timer > 0.0 {
        speed *= 1.30;
    }

    if op.is_sliding {
        op.is_sprinting = false;
        op.slide_timer -= dt;
        if op.slide_timer <= 0.0 {
            op.is_sliding = false;
        }
        let s_spd = SLIDE_SPEED * (0.45 + 0.55 * (op.slide_timer / SLIDE_DUR).max(0.0));
        op.vel.x = op.slide_dir.x * s_spd;
        op.vel.z = op.slide_dir.z * s_spd;
    } else {
        op.is_crouching = act.crouch_slide && op.is_grounded;
        let sprinting = act.sprint
            && !op.is_crouching
            && op.stamina > 2.0
            && act.move_forward > 0.25;
        op.is_sprinting = sprinting;
        if sprinting {
            speed *= SPRINT_MULT;
            op.stamina = (op.stamina - 22.0 * dt).max(0.0);
        } else {
            op.stamina = (op.stamina + 26.0 * dt).min(100.0);
        }
        if op.is_crouching {
            speed *= CROUCH_MULT;
        } else if op.ads_blend > 0.4 {
            speed *= 0.65;
        }
        let accel = if op.is_grounded { 14.0 } else { 4.5 };
        let target_vx = wish.x * speed;
        let target_vz = wish.z * speed;
        op.vel.x += (target_vx - op.vel.x) * (accel * dt).min(1.0);
        op.vel.z += (target_vz - op.vel.z) * (accel * dt).min(1.0);
    }

    if act.jump && op.is_grounded {
        op.vel.y = JUMP_VEL;
        op.is_grounded = false;
        op.is_sliding = false;
        move_ev.send(MovementEvent::Jump {
            operator_idx: op_idx,
            pos: op.pos,
        });
    }
    op.vel.y += GRAVITY * dt;

    let was_grounded = op.is_grounded;
    let pre_impact_vy = op.vel.y;
    let next_pos = op.pos + op.vel * dt;
    let height = if op.is_crouching || op.is_sliding {
        1.2
    } else {
        1.85
    };
    let mut resolved = map.resolve_horizontal(next_pos, PLAYER_RADIUS, height);
    let support_y = map.resolve_support_y(resolved.x, op.pos.y, resolved.z, 0.72);
    if resolved.y <= support_y && op.vel.y <= 0.0 {
        resolved.y = support_y;
        op.vel.y = 0.0;
        op.is_grounded = true;
        if !was_grounded && pre_impact_vy < -2.4 {
            move_ev.send(MovementEvent::Land {
                operator_idx: op_idx,
                pos: resolved,
                impact_speed: -pre_impact_vy,
            });
        }
    } else if op.is_grounded && (op.pos.y - support_y).abs() < 0.55 && op.vel.y <= 0.0 {
        resolved.y = support_y;
        op.vel.y = 0.0;
    } else {
        op.is_grounded = false;
    }

    // Exact 60 Hz dt-scaled stuck_score threshold (< 0.80 m/s) per #15
    let moved = Vec2::new(resolved.x - op.prev_pos.x, resolved.z - op.prev_pos.z).length();
    let want = wish.length();
    if want > 0.35 && moved < 0.04 * (dt / 0.05) {
        op.stuck_score = (op.stuck_score + dt * 1.4).min(1.0);
    } else {
        op.stuck_score = (op.stuck_score - dt * 2.0).max(0.0);
    }
    op.pos = resolved;

    let horiz_spd = Vec2::new(op.vel.x, op.vel.z).length();
    if op.is_grounded {
        op.bob_phase += horiz_spd * dt * 2.4;
        if horiz_spd > 1.3 && !op.is_sliding && op_idx < 4 {
            runtime.footstep_accum[op_idx] += horiz_spd * dt;
            let stride = if op.is_sprinting { 2.65 } else { 2.15 };
            if runtime.footstep_accum[op_idx] >= stride {
                runtime.footstep_accum[op_idx] -= stride;
                let floor_kind = classify_floor_material(map, op.pos);
                move_ev.send(MovementEvent::Footstep {
                    operator_idx: op_idx,
                    pos: op.pos,
                    sprinting: op.is_sprinting,
                    floor_kind,
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verifies_counter_strafe_braking_and_air_momentum() {
        let dt = 1.0 / 60.0;
        // Start moving right at 5.25 m/s, counter-strafe left (-X)
        let mut v = Vec2::new(5.25, 0.0);
        for _ in 0..8 {
            // 8 frames = 133ms
            v = integrate_human_planar_velocity(v, Vec2::new(-1.0, 0.0), 1.0, 5.25, true, dt);
        }
        assert!(v.x < -1.0, "Counter-strafe should reverse cleanly within 133ms, got {:?}", v);

        // Jumping out of a 9.2 m/s slide-hop preserves > 8.2 m/s forward momentum over 0.25s in air
        let mut air_v = Vec2::new(0.0, -9.2);
        for _ in 0..15 {
            air_v = integrate_human_planar_velocity(air_v, Vec2::new(0.3, -0.95).normalize(), 1.0, 5.25, false, dt);
        }
        assert!(air_v.length() > 8.0, "Air-strafe must preserve slide-hop momentum, got {}", air_v.length());
    }
}
