use bevy::prelude::*;

use crate::core::components::{BlastDoorVisual, MainCamera};
use crate::core::state::{
    CameraRigState, GameMode, GameWorldState, MatchSettings, PlayerMovementState, TitleUiState,
};
use crate::map::FacilityMap;

/// Full-refresh-rate (60–240+ Hz) camera rig controller (`FrameSet::CameraAndWorldSync`).
/// Handles:
/// 1. Hero-close Title Screen Atrium lobby camera with smooth hover framing offset (`TitleUiState`).
/// 2. Interpolated 1st-Person POV camera with stair/eye smoothing, landing dip, strafe roll,
///    dynamic FOV spring, recoil + aim-punch + trauma shake (`PlayerMovementState` + `CameraRigState`).
/// 3. Overhead Cinematic Tac-Cam (`cam_idx == 4`).
pub fn sync_camera_rig(
    real_time: Res<Time<Real>>,
    fixed_time: Res<Time<Fixed>>,
    state: Res<GameWorldState>,
    settings: Res<MatchSettings>,
    mut title_ui: ResMut<TitleUiState>,
    move_state: Res<PlayerMovementState>,
    mut rig: ResMut<CameraRigState>,
    mut cam_q: Query<(&mut Transform, &mut Projection), With<MainCamera>>,
) {
    let Ok((mut tf, mut proj)) = cam_q.get_single_mut() else {
        return;
    };
    let dt_real = real_time.delta_secs().min(0.05);
    let t_sec = real_time.elapsed_secs();

    // Decay camera trauma smoothly at full refresh rate
    rig.shake_trauma = (rig.shake_trauma - dt_real * 3.4).max(0.0);
    rig.trauma_aberration = (rig.trauma_aberration - dt_real * 2.2).max(0.0);
    rig.look_sway *= (-11.0 * dt_real).exp();
    rig.muzzle_flash_timer = (rig.muzzle_flash_timer - dt_real).max(0.0);

    // 1. Title Screen Hero Camera (hero-close Atrium staging + right-of-center composition for left UI rail)
    if state.mode == GameMode::Title {
        title_ui.title_orbit_t += dt_real * 0.16;
        let t = title_ui.title_orbit_t;
        let (hover_dx, hover_dz, look_dx) = match title_ui.hovered_mode {
            Some(GameMode::Coop3Ai) => (-0.55, -0.35, -0.35),
            Some(GameMode::Squad4Ai) => (-0.25, 0.30, -0.15),
            Some(GameMode::PlaySolo) => (-0.85, -0.65, -0.55),
            _ => (-0.45, 0.0, -0.30),
        };
        let desired_pos = Vec3::new(
            t.sin() * 1.15 + hover_dx,
            1.46 + (t * 0.65).sin() * 0.10,
            7.35 + t.cos() * 0.42 + hover_dz,
        );
        let desired_look = Vec3::new(look_dx, 1.28, 2.25);
        tf.translation = tf.translation.lerp(desired_pos, (5.5 * dt_real).min(1.0));
        tf.look_at(desired_look, Vec3::Y);
        rig.current_eye_world = tf.translation;
        rig.current_fov_deg = 52.0;
        if let Projection::Perspective(ref mut p) = *proj {
            p.fov = rig.current_fov_deg.to_radians();
        }
        return;
    }

    if state.operators.is_empty() {
        return;
    }

    // 2. Overhead Cinematic Tac-Cam (Squad4Ai [5])
    if state.cam_idx == 4 {
        let mut cen = Vec3::ZERO;
        let mut n = 0.0;
        for op in &state.operators {
            if !op.is_downed {
                cen += op.pos;
                n += 1.0;
            }
        }
        if n > 0.0 {
            cen /= n;
        }
        let desired = cen + Vec3::new(0.0, 12.5, 11.5);
        tf.translation = tf.translation.lerp(desired, (6.0 * dt_real).min(1.0));
        tf.look_at(cen + Vec3::Y * 0.8, Vec3::Y);
        rig.current_eye_world = tf.translation;
        rig.current_fov_deg = settings.base_fov_deg;
        if let Projection::Perspective(ref mut p) = *proj {
            p.fov = rig.current_fov_deg.to_radians();
        }
        return;
    }

    // 3. First-Person Tactical POV Camera (interpolated across FixedUpdate substeps!)
    let op = state.active_op();
    let alpha = if state.paused {
        1.0
    } else {
        fixed_time.overstep_fraction().clamp(0.0, 1.0)
    };
    let interp_pos = op.prev_pos.lerp(op.pos, alpha);

    let bob_y = op.bob_phase.sin() * 0.026 * (1.0 - op.ads_blend * 0.78);
    let shake_amp = rig.shake_trauma * rig.shake_trauma * 0.042;
    let shake_yaw = (t_sec * 47.0).sin() * shake_amp;
    let shake_pitch = (t_sec * 61.0).cos() * shake_amp;
    let shake_roll = (t_sec * 39.0).sin() * shake_amp * 0.65;

    let (eye_h, stair_off, land_dip, roll_bank, aim_punch, fov_off) = if op.is_human {
        (
            move_state.eye_height_smooth,
            move_state.stair_offset,
            move_state.landing_dip,
            move_state.strafe_roll_smooth,
            move_state.aim_punch,
            move_state.fov_offset_deg,
        )
    } else {
        let strafe_roll = -op.last_action.move_strafe * 0.016 * (1.0 - op.ads_blend * 0.7);
        let ads_fov = -10.0 * op.ads_blend;
        (op.stance_eye_height(), 0.0, 0.0, strafe_roll, Vec3::ZERO, ads_fov)
    };

    let eye_world = interp_pos + Vec3::Y * (eye_h + stair_off + land_dip + bob_y);
    let pitch = (op.pitch + op.recoil_pitch + aim_punch.x + shake_pitch).clamp(-1.42, 1.42);
    let yaw = op.yaw + op.recoil_yaw + aim_punch.y + shake_yaw;
    let roll = roll_bank + aim_punch.z + shake_roll;

    tf.translation = eye_world;
    tf.rotation = Quat::from_euler(EulerRot::YXZ, yaw, pitch, roll);

    rig.current_eye_world = eye_world;
    rig.current_fov_deg = (settings.base_fov_deg + fov_off).clamp(48.0, 114.0);
    if let Projection::Perspective(ref mut p) = *proj {
        p.fov = rig.current_fov_deg.to_radians();
    }
}

/// Smoothly lifts breached heavy steel blast doors (`FrameSet::CameraAndWorldSync`).
pub fn sync_blast_door_visuals(
    time: Res<Time>,
    map: Res<FacilityMap>,
    mut door_q: Query<(&BlastDoorVisual, &mut Transform)>,
) {
    let dt = time.delta_secs();
    for (dv, mut tf) in door_q.iter_mut() {
        let open = *map.door_open.get(dv.door_idx).unwrap_or(&false);
        let target_y = if open { dv.closed_y + 3.6 } else { dv.closed_y };
        tf.translation.y += (target_y - tf.translation.y) * (5.5 * dt).min(1.0);
    }
}
