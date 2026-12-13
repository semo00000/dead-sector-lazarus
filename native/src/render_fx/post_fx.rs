use bevy::core_pipeline::bloom::{Bloom, BloomCompositeMode, BloomPrefilter};
use bevy::core_pipeline::contrast_adaptive_sharpening::ContrastAdaptiveSharpening;
use bevy::core_pipeline::dof::{DepthOfField, DepthOfFieldMode};
use bevy::core_pipeline::experimental::taa::TemporalAntiAliasing;
use bevy::core_pipeline::post_process::ChromaticAberration;
use bevy::core_pipeline::tonemapping::{DebandDither, Tonemapping};
use bevy::ecs::system::SystemParam;
use bevy::pbr::{
    ClusterConfig, DistanceFog, FogFalloff, ScreenSpaceAmbientOcclusion,
    ScreenSpaceAmbientOcclusionQualityLevel, ScreenSpaceReflections, ShadowFilteringMethod,
    VolumetricFog,
};
use bevy::prelude::*;
use bevy::render::camera::Exposure;
use bevy::render::view::{ColorGrading, ColorGradingGlobal, ColorGradingSection};

use crate::core::components::MainCamera;
use crate::core::events::{BossEvent, GrenadeDetonateEvent, MatchResetEvent, PlayerDamagedEvent};
use crate::core::state::{CameraRigState, GameMode, GameWorldState};
use crate::render_fx::ibl::IblLibrary;

// =============================================================================
// Deferred Camera Stack, Readability-First Exposure/ColorGrading, Zero-Cutout
// VolumetricFog, Wet-Only SSR, High VBAO SSAO, TAA + CAS, Dynamic DoF & CA
// =============================================================================

fn title_bokeh_dof() -> DepthOfField {
    DepthOfField {
        mode: DepthOfFieldMode::Bokeh,
        focal_distance: 3.85,
        sensor_height: 0.01866,
        aperture_f_stops: 2.2,
        max_circle_of_confusion_diameter: 20.0,
        max_depth: 48.0,
    }
}

/// Attaches the complete RTX 5060 Ti Deferred PBR + Post-FX stack onto the bare `MainCamera`
/// spawned by `core::world` (`StartupSet::AttachSubsystems`).
pub fn attach_camera_deferred_stack(
    mut commands: Commands,
    ibl: Res<IblLibrary>,
    cam_q: Query<Entity, With<MainCamera>>,
) {
    let mut grading = ColorGrading::default();
    grading.global = ColorGradingGlobal {
        exposure: 0.04,
        temperature: -0.025,
        tint: 0.004,
        post_saturation: 1.04,
        ..default()
    };
    // Balanced positive shadow lift (`+0.0020`) keeps dark doorway jambs & sprint turns legible without losing horror contrast!
    grading.shadows = ColorGradingSection {
        saturation: 0.96,
        contrast: 1.04,
        gamma: 1.0,
        gain: 1.01,
        lift: 0.0020,
    };
    grading.midtones = ColorGradingSection {
        saturation: 1.04,
        contrast: 1.07,
        gamma: 1.0,
        gain: 1.01,
        lift: 0.0,
    };
    grading.highlights = ColorGradingSection {
        saturation: 1.04,
        contrast: 1.02,
        gamma: 0.99,
        gain: 1.03,
        lift: 0.0,
    };

    if let Ok(cam_ent) = cam_q.get_single() {
        commands
            .entity(cam_ent)
            .insert((
                // Single cluster eliminates Bevy 0.15 volumetric fog near-plane rectangular cutout!
                ClusterConfig::Single,
                // CoD:AW Jimenez 8-tap temporal shadow filter paired with TAA
                ShadowFilteringMethod::Temporal,
                // Calibrated horror-tactical EV100 (brooding GTFO/BO6 mood with crisp dark-doorway readability in motion!)
                Exposure { ev100: 6.92 },
                Tonemapping::AcesFitted,
                DebandDither::Enabled,
                grading,
                // Additive selective Bloom (`threshold: 1.15`) -> ZERO global scene darkening!
                Bloom {
                    intensity: 0.065,
                    low_frequency_boost: 0.42,
                    low_frequency_boost_curvature: 0.85,
                    high_pass_frequency: 1.0,
                    prefilter: BloomPrefilter {
                        threshold: 1.15,
                        threshold_softness: 0.45,
                    },
                    composite_mode: BloomCompositeMode::Additive,
                    ..default()
                },
                TemporalAntiAliasing::default(),
                // AMD FidelityFX CAS (`denoise: false` per Bevy 0.15 docs when TAA is active!)
                ContrastAdaptiveSharpening {
                    enabled: true,
                    sharpening_strength: 0.38,
                    denoise: false,
                },
                ScreenSpaceAmbientOcclusion {
                    quality_level: ScreenSpaceAmbientOcclusionQualityLevel::High,
                    constant_object_thickness: 0.30,
                },
            ))
            .insert((
                // Wet-only SSR (`<= 0.22`) -> wet puddles & coolant channels reflect crisply while
                // dry concrete/gunmetal (`0.34..0.90`) cleanly sample our 8-mip GGX specular IBL!
                ScreenSpaceReflections {
                    perceptual_roughness_threshold: 0.22,
                    thickness: 0.20,
                    linear_steps: 32,
                    linear_march_exponent: 1.5,
                    bisection_steps: 4,
                    use_secant: true,
                },
                VolumetricFog {
                    ambient_color: Color::srgb(0.11, 0.17, 0.25),
                    ambient_intensity: 0.009,
                    jitter: 0.55,
                    step_count: 64,
                },
                EnvironmentMapLight {
                    diffuse_map: ibl.global.0.clone(),
                    specular_map: ibl.global.1.clone(),
                    intensity: 245.0,
                    rotation: Quat::IDENTITY,
                },
                DistanceFog {
                    color: Color::srgb(0.018, 0.026, 0.038),
                    falloff: FogFalloff::ExponentialSquared { density: 0.0095 },
                    ..default()
                },
                ChromaticAberration {
                    intensity: 0.0018,
                    max_samples: 8,
                    ..default()
                },
                title_bokeh_dof(),
            ));
    }
}

#[derive(SystemParam)]
pub struct PostFxEvents<'w, 's> {
    pub damaged: EventReader<'w, 's, PlayerDamagedEvent>,
    pub boss: EventReader<'w, 's, BossEvent>,
    pub grenade: EventReader<'w, 's, GrenadeDetonateEvent>,
    pub reset: EventReader<'w, 's, MatchResetEvent>,
}

/// Drives dynamic Title-screen Bokeh rack-focus (zero-CoC 1-tap passthrough during Gameplay so
/// `DepthOfField` is never removed from a camera with `ContrastAdaptiveSharpening`, avoiding the
/// Bevy 0.15.3 `SyncComponentPlugin::on_remove` / `prepare_cas_pipelines` panic!) and event-driven
/// combat trauma Chromatic Aberration (`0.0` at rest -> skipped completely by Bevy's post_process pass!).
pub fn drive_cinema_post_fx(
    real_time: Res<Time<Real>>,
    state: Res<GameWorldState>,
    mut rig: ResMut<CameraRigState>,
    mut events: PostFxEvents,
    mut cam_q: Query<
        (
            &GlobalTransform,
            &mut ChromaticAberration,
            Option<&mut DepthOfField>,
        ),
        With<MainCamera>,
    >,
) {
    let dt = real_time.delta_secs().min(0.05);

    for _ in events.reset.read() {
        rig.trauma_aberration = 0.0;
    }

    let Ok((cam_gtf, mut ca, dof_opt)) = cam_q.get_single_mut() else {
        return;
    };
    let cam_pos = cam_gtf.translation();
    let obs_idx = if state.cam_idx < state.operators.len() {
        state.cam_idx
    } else {
        0
    };

    for ev in events.damaged.read() {
        if ev.operator_idx == obs_idx {
            let kick = if ev.is_shockwave {
                0.85
            } else if ev.armor_broke {
                0.70
            } else {
                (ev.damage / 55.0).clamp(0.25, 0.65)
            };
            rig.trauma_aberration = (rig.trauma_aberration + kick).clamp(0.0, 1.0);
        }
    }

    for ev in events.boss.read() {
        if let BossEvent::ShockwaveEmitted { origin, .. } = *ev {
            let d = cam_pos.distance(origin);
            let atten = (1.0 - d / 26.0).clamp(0.0, 1.0);
            if atten > 0.05 {
                rig.trauma_aberration = (rig.trauma_aberration + 0.55 * atten).clamp(0.0, 1.0);
            }
        }
    }

    for ev in events.grenade.read() {
        let d = cam_pos.distance(ev.world_pos);
        let atten = (1.0 - d / (ev.radius * 3.0).max(12.0)).clamp(0.0, 1.0);
        if atten > 0.05 {
            rig.trauma_aberration = (rig.trauma_aberration + 0.60 * atten).clamp(0.0, 1.0);
        }
    }

    rig.trauma_aberration = (rig.trauma_aberration - dt * 2.2).max(0.0);

    if state.mode == GameMode::Title {
        // Title Screen: Dynamic Bokeh rack-focus locked onto the 4-operator hero squad!
        let squad_focus_target = Vec3::new(0.0, 1.25, 3.65);
        let target_dist = cam_pos.distance(squad_focus_target).clamp(2.8, 6.2);
        if let Some(mut dof) = dof_opt {
            dof.focal_distance += (target_dist - dof.focal_distance) * (6.0 * dt).min(1.0);
            dof.aperture_f_stops = 2.2;
            dof.max_circle_of_confusion_diameter = 20.0;
        }
        ca.intensity = 0.0018;
    } else {
        // Live Gameplay: Keep `DepthOfField` attached & dial CoC to exact 0.0 (1-tap sharp passthrough,
        // zero blur, zero pipeline swap, zero `SyncComponentPlugin::on_remove` CAS panic!)
        if let Some(mut dof) = dof_opt {
            dof.max_circle_of_confusion_diameter = 0.0;
            dof.aperture_f_stops = 64.0;
            dof.focal_distance = 12.0;
        }

        // Trauma-reactive Chromatic Aberration (`0.0` at rest -> Bevy skips CA pass completely!)
        let op_hurt = state
            .operators
            .get(obs_idx)
            .map(|o| (o.hurt_flash * 1.4).clamp(0.0, 1.0))
            .unwrap_or(0.0);
        let shock_kick = if state.shockwave_incoming > 0.0 { 0.25 } else { 0.0 };
        let trauma = (rig.trauma_aberration + op_hurt * 0.55 + shock_kick).clamp(0.0, 1.0);
        ca.intensity = if trauma < 0.015 {
            0.0
        } else {
            (trauma * trauma) * 0.0165
        };
    }
}
