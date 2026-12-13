use bevy::prelude::*;
use rand::Rng;

use crate::combat::{CombatRuntimeState, BASE_WALK_SPEED};
use crate::core::events::WeaponStateEvent;
use crate::core::state::{
    GameWorldState, HumanInputState, OperatorState, PlayerMovementState,
};

/// Steps recoil recovery, dynamic spread bloom, ADS blending, sprint-to-fire timing,
/// and weapon inspect `[I]` (`SimSet::Combat`, stage 1).
pub fn step_recoil_and_handling(
    time: Res<Time>,
    mut state: ResMut<GameWorldState>,
    mut input: ResMut<HumanInputState>,
    mut move_state: ResMut<PlayerMovementState>,
    mut runtime: ResMut<CombatRuntimeState>,
    mut wp_ev: EventWriter<WeaponStateEvent>,
) {
    let dt = time.delta_secs();
    let op_count = state.operators.len();

    for i in 0..op_count {
        let op = &mut state.operators[i];
        if op.is_downed {
            op.ads_blend = (op.ads_blend - dt * 6.0).max(0.0);
            continue;
        }

        let act = op.last_action;
        let slot = op.cur_weapon().clone();
        let spec = slot.spec();

        if op.is_human {
            // 1. Mouse-Compensation-Aware Recoil Recovery (zero undershoot when pulling down!)
            if !runtime.human_pitch_initialized {
                runtime.prev_human_pitch = op.pitch;
                runtime.human_pitch_initialized = true;
            }
            let pulled_down = (runtime.prev_human_pitch - op.pitch).max(0.0);
            apply_manual_pitch_compensation(
                &mut op.pitch,
                &mut op.recoil_pitch,
                &mut move_state.recoil_recovery_budget.y,
                pulled_down,
            );
            runtime.prev_human_pitch = op.pitch;

            move_state.time_since_shot += dt;
            let shot_interval = 60.0 / slot.rpm().max(30.0);
            if move_state.time_since_shot > shot_interval * 1.25 {
                // Spring recoil smoothly back toward original pre-burst aim
                let decay = (-spec.recoil_recovery_omega * dt).exp();
                let new_pitch = op.recoil_pitch * decay;
                let new_yaw = op.recoil_yaw * decay;
                op.recoil_pitch = if new_pitch.abs() < 1e-4 { 0.0 } else { new_pitch };
                op.recoil_yaw = if new_yaw.abs() < 1e-4 { 0.0 } else { new_yaw };
                move_state.recoil_recovery_budget *= decay;
            }
            if move_state.time_since_shot > 0.28 {
                move_state.burst_shot_idx = 0;
            }

            // 2. Dynamic Bloom Decay & Live Spread Calculation (1:1 synced with HUD reticle!)
            let decay_mult = if op.ads_blend > 0.5 || op.is_crouching {
                1.35
            } else {
                1.0
            };
            op.spread_bloom = (op.spread_bloom - spec.bloom_decay_rate * decay_mult * dt).max(0.0);
            let horiz_spd = Vec2::new(op.vel.x, op.vel.z).length();
            op.current_spread_rad = compute_human_spread_rad(op, horiz_spd);
            move_state.bloom_rad = op.current_spread_rad;

            // 3. Sprint-to-Fire Timer (charged by sprinting, cleared immediately on slide-cancel!)
            let s2f_cap = spec.sprint_to_fire_time / slot.handling_speed_mult();
            if op.is_sprinting && horiz_spd > 4.0 {
                move_state.sprint_to_fire_timer =
                    (move_state.sprint_to_fire_timer + dt * 3.5).min(s2f_cap);
            } else {
                move_state.sprint_to_fire_timer =
                    (move_state.sprint_to_fire_timer - dt).max(0.0);
            }

            // 4. Weapon-Specific ADS Blend (accelerated by PaP handling & slide-cancel boost!)
            let ads_target = if input.ads_held
                && !op.is_sprinting
                && op.reload_timer <= 0.0
                && op.equip_timer <= 0.0
                && !runtime.grenade_cooking
            {
                1.0
            } else {
                0.0
            };
            let boost = if move_state.slide_cancel_boost > 0.0 {
                1.65
            } else {
                1.0
            };
            let ads_dur = if ads_target > op.ads_blend {
                spec.ads_in_time / (slot.handling_speed_mult() * boost)
            } else {
                spec.ads_out_time / slot.handling_speed_mult()
            };
            let rate = 1.0 / ads_dur.max(0.04);
            if ads_target > op.ads_blend {
                op.ads_blend = (op.ads_blend + rate * dt).min(1.0);
            } else {
                op.ads_blend = (op.ads_blend - rate * dt).max(0.0);
            }

            // 5. Tactile Weapon Inspect [I] with zero-latency combat interrupt
            if input.inspect_queued {
                input.inspect_queued = false;
                if op.reload_timer <= 0.0
                    && op.equip_timer <= 0.0
                    && !op.is_sprinting
                    && !op.is_sliding
                    && !input.ads_held
                    && !input.fire_held
                    && !runtime.grenade_cooking
                {
                    op.inspect_timer = 2.8;
                    wp_ev.send(WeaponStateEvent::WeaponInspect { operator_idx: i });
                }
            }
            if op.inspect_timer > 0.0
                && (input.fire_held
                    || input.fire_just_pressed
                    || input.ads_held
                    || op.is_sprinting
                    || op.is_sliding
                    || input.reload_queued
                    || input.knife_queued
                    || input.grenade_queued
                    || input.switch_queued
                    || runtime.grenade_cooking)
            {
                op.inspect_timer = 0.0;
                wp_ev.send(WeaponStateEvent::InspectCancelled { operator_idx: i });
            }
        } else {
            // AI Squadmates: preserve fast cosmetic recoil decay, exact training ADS blend,
            // and tight <= 0.004 ballistic spread (matching train_multimap_v5.py laser headshots!)
            op.recoil_pitch *= (-13.0 * dt).exp();
            op.recoil_yaw *= (-13.0 * dt).exp();
            op.spread_bloom = (op.spread_bloom - spec.bloom_decay_rate * dt).max(0.0);
            let ads_target = if act.ads && !act.sprint && op.reload_timer <= 0.0 {
                1.0
            } else {
                0.0
            };
            op.ads_blend += (ads_target - op.ads_blend) * (14.0 * dt).min(1.0);
            op.current_spread_rad = if spec.pellets > 1 {
                spec.spread_rad * slot.spread_mult() * (1.0 - op.ads_blend * 0.45)
            } else {
                (spec.ads_spread * 1.4).min(0.004)
            };
        }
    }
}

/// Deducts downward player mouse compensation from recoil climb without jumping the camera angle!
/// Invariant: `(pitch + recoil_pitch)` stays bit-identical on the frame, while preventing undershoot
/// when automatic recoil recovery springs back to 0.
#[inline]
pub fn apply_manual_pitch_compensation(
    pitch: &mut f32,
    recoil_pitch: &mut f32,
    recovery_budget_y: &mut f32,
    pulled_down: f32,
) {
    if pulled_down > 0.0 && *recoil_pitch > 0.0 && *recovery_budget_y > 0.0 {
        let absorbed = pulled_down.min(*recoil_pitch).min(*recovery_budget_y);
        *pitch = (*pitch + absorbed).clamp(-1.40, 1.40);
        *recoil_pitch -= absorbed;
        *recovery_budget_y -= absorbed;
    }
}

/// Computes live dynamic ballistic cone-of-fire in radians for human Alpha.
pub fn compute_human_spread_rad(op: &OperatorState, horiz_speed: f32) -> f32 {
    let slot = op.cur_weapon();
    let spec = slot.spec();
    let bloom = op.spread_bloom.clamp(0.0, 1.0);
    let base_hip = spec.hip_spread_min + (spec.hip_spread_max - spec.hip_spread_min) * bloom;
    let base_ads = spec.ads_spread * (1.0 + bloom * 0.25);
    let base = base_hip + (base_ads - base_hip) * op.ads_blend;
    let move_factor =
        1.0 + (horiz_speed / BASE_WALK_SPEED).clamp(0.0, 1.5) * 0.20 * (1.0 - op.ads_blend * 0.80);
    let air_factor = if !op.is_grounded { 1.45 } else { 1.0 };
    let stance_factor = if op.is_crouching || op.is_sliding {
        0.78
    } else {
        1.0
    };
    (base * slot.spread_mult() * move_factor * air_factor * stance_factor).clamp(0.0006, 0.11)
}

/// Applies deterministic weapon recoil pattern + bounded variance AFTER the shot's ray is fired!
/// Never double-multiplies `first_shot_kick_mult` with `recoil_pattern[0]`.
/// Returns `(pitch_kick, yaw_kick)` for `WeaponFireEvent.recoil_impulse`.
pub fn apply_shot_recoil(
    op: &mut OperatorState,
    move_state: &mut PlayerMovementState,
    rng: &mut impl Rng,
) -> Vec2 {
    let slot = op.cur_weapon();
    let spec = slot.spec();

    if op.is_human {
        let shot_idx = move_state.burst_shot_idx as usize;
        let pattern_idx = if shot_idx < 8 {
            shot_idx
        } else {
            4 + ((shot_idx - 4) % 4)
        };
        let (pat_p, y_bias) = spec.recoil_pattern[pattern_idx];
        // Single authoritative first-shot multiplier (zero double-squaring!)
        let p_scale = if shot_idx == 0 {
            spec.first_shot_kick_mult
        } else {
            pat_p
        };
        let ads_mult = if op.ads_blend > 0.5 { 0.72 } else { 1.0 };
        let stance_mult = if op.is_crouching || op.is_sliding {
            0.78
        } else {
            1.0
        };

        let jitter_p = rng.gen_range(0.90..1.10);
        let jitter_y = rng.gen_range(-0.20..0.20);

        let dpitch = spec.recoil_pitch
            * p_scale
            * jitter_p
            * ads_mult
            * stance_mult
            * slot.recoil_mult();
        let dyaw = spec.recoil_yaw
            * (y_bias + jitter_y)
            * ads_mult
            * stance_mult
            * slot.yaw_recoil_mult();

        op.recoil_pitch = (op.recoil_pitch + dpitch).clamp(0.0, 0.34);
        op.recoil_yaw = (op.recoil_yaw + dyaw).clamp(-0.18, 0.18);
        move_state.recoil_recovery_budget.y = (move_state.recoil_recovery_budget.y + dpitch).min(0.34);
        move_state.recoil_recovery_budget.x = (move_state.recoil_recovery_budget.x + dyaw).clamp(-0.18, 0.18);
        move_state.burst_shot_idx = move_state.burst_shot_idx.saturating_add(1);
        move_state.time_since_shot = 0.0;

        // Crisp micro-viewkick roll & FOV kick on heavy calibers
        let roll_torque = rng.gen_range(-1.0_f32..1.0_f32) * dpitch * 5.2;
        move_state.aim_punch_vel.z += roll_torque;
        move_state.fov_offset_vel -= (dpitch * 140.0).min(12.0);

        op.spread_bloom = (op.spread_bloom + spec.bloom_per_shot).min(1.0);
        Vec2::new(dpitch, dyaw)
    } else {
        // AI bots keep compact fast-recovering visual recoil without perturbing neural policy!
        let dpitch = spec.recoil_pitch * slot.recoil_mult() * 0.85;
        op.recoil_pitch = (op.recoil_pitch + dpitch).min(0.22);
        op.spread_bloom = (op.spread_bloom + spec.bloom_per_shot * 0.5).min(1.0);
        Vec2::new(dpitch, 0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verifies_mouse_compensation_prevents_recoil_undershoot() {
        let mut pitch = 0.0_f32;
        let mut recoil = 0.045_f32;
        let mut budget = 0.045_f32;

        // Player pulls mouse down by 0.030 rad to counter climb (core/mod.rs decrements pitch -> -0.030)
        pitch -= 0.030;
        let cam_before = pitch + recoil; // +0.015

        apply_manual_pitch_compensation(&mut pitch, &mut recoil, &mut budget, 0.030);
        let cam_after = pitch + recoil;

        // Exact same camera angle on frame, zero jump, and recovery ends at 0.000 (no undershoot!)
        assert!((cam_before - cam_after).abs() < 1e-6);
        assert!((pitch - 0.0).abs() < 1e-6);
        assert!((recoil - 0.015).abs() < 1e-6);
        assert!((budget - 0.015).abs() < 1e-6);
    }
}
