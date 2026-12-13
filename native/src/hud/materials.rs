#![allow(dead_code)] // Silences rustc 1.97 encase/AsBindGroup internal `check()` dead-code warnings

use bevy::prelude::*;
use bevy::render::render_resource::{AsBindGroup, ShaderRef, ShaderType};

use crate::hud::theme::*;

// =============================================================================
// 1. TacticalPanelMaterial (`tactical_panel.wgsl` — 64 bytes, 4 x vec4)
// =============================================================================

#[derive(ShaderType, Debug, Clone, Copy)]
pub struct TacticalPanelUniform {
    pub bg_color: LinearRgba,
    pub accent_color: LinearRgba,
    // x = time_sec, y = chamfer_px, z = hover_boost (0..1),
    // w = style (0=primary_cta, 1=secondary_cta, 2=hud_plate, 3=prompt_or_modal)
    pub params: Vec4,
    // x = progress_fill_01, y = alert_pulse_01, z = opacity_mult, w = unused
    pub extra: Vec4,
}

#[derive(AsBindGroup, Asset, TypePath, Debug, Clone)]
pub struct TacticalPanelMaterial {
    #[uniform(0)]
    pub uniform: TacticalPanelUniform,
}

impl UiMaterial for TacticalPanelMaterial {
    fn fragment_shader() -> ShaderRef {
        "shaders/tactical_panel.wgsl".into()
    }
}

impl TacticalPanelMaterial {
    pub fn new(bg_color: LinearRgba, accent_color: LinearRgba, chamfer_px: f32, style: f32) -> Self {
        Self {
            uniform: TacticalPanelUniform {
                bg_color,
                accent_color,
                params: Vec4::new(0.0, chamfer_px, 0.0, style),
                extra: Vec4::new(0.0, 0.0, 1.0, 0.0),
            },
        }
    }
}

// =============================================================================
// 2. PlasmaBarMaterial (`plasma_bar.wgsl` — 80 bytes, 5 x vec4)
// =============================================================================

#[derive(ShaderType, Debug, Clone, Copy)]
pub struct PlasmaBarUniform {
    pub fill_color: LinearRgba,
    pub bg_color: LinearRgba,
    pub ghost_color: LinearRgba,
    // x = time_sec, y = fill_ratio, z = ghost_ratio, w = chamfer_px
    pub params: Vec4,
    // x = segment_count, y = phase_ticks_flag, z = pulse_intensity, w = opacity_mult
    pub style: Vec4,
}

#[derive(AsBindGroup, Asset, TypePath, Debug, Clone)]
pub struct PlasmaBarMaterial {
    #[uniform(0)]
    pub uniform: PlasmaBarUniform,
}

impl UiMaterial for PlasmaBarMaterial {
    fn fragment_shader() -> ShaderRef {
        "shaders/plasma_bar.wgsl".into()
    }
}

impl PlasmaBarMaterial {
    pub fn new(
        fill_color: LinearRgba,
        bg_color: LinearRgba,
        chamfer_px: f32,
        segments: f32,
        phase_ticks: bool,
    ) -> Self {
        Self {
            uniform: PlasmaBarUniform {
                fill_color,
                bg_color,
                ghost_color: LIN_GHOST_WHITE,
                params: Vec4::new(0.0, 1.0, 1.0, chamfer_px),
                style: Vec4::new(segments, if phase_ticks { 1.0 } else { 0.0 }, 0.0, 1.0),
            },
        }
    }
}

// =============================================================================
// 3. DamageArcMaterial (`damage_arc.wgsl` — 112 bytes, 7 x vec4)
// =============================================================================

#[derive(ShaderType, Debug, Clone, Copy)]
pub struct DamageArcUniform {
    pub color_normal: LinearRgba,
    pub color_heavy: LinearRgba,
    pub slots: [Vec4; 4],
    // x = time_sec, y = inner_r_norm, z = thickness_norm, w = opacity_mult
    pub params: Vec4,
}

#[derive(AsBindGroup, Asset, TypePath, Debug, Clone)]
pub struct DamageArcMaterial {
    #[uniform(0)]
    pub uniform: DamageArcUniform,
}

impl UiMaterial for DamageArcMaterial {
    fn fragment_shader() -> ShaderRef {
        "shaders/damage_arc.wgsl".into()
    }
}

impl Default for DamageArcMaterial {
    fn default() -> Self {
        Self {
            uniform: DamageArcUniform {
                color_normal: LIN_CRIMSON,
                color_heavy: LIN_LAVA_HEAVY,
                slots: [Vec4::ZERO; 4],
                params: Vec4::new(0.0, 0.56, 0.13, 1.0),
            },
        }
    }
}

// =============================================================================
// 4. ReticleSdfMaterial (`reticle_sdf.wgsl` — 96 bytes, 6 x vec4)
// =============================================================================

#[derive(ShaderType, Debug, Clone, Copy)]
pub struct ReticleSdfUniform {
    pub reticle_color: LinearRgba,
    pub hitmarker_color: LinearRgba,
    pub reload_color: LinearRgba,
    // x = gap_px, y = tick_len_px, z = reticle_alpha, w = weapon_style
    pub reticle_params: Vec4,
    // x = hm_alpha, y = hm_scale, z = hm_double_tick, w = unused
    pub hitmarker_params: Vec4,
    // x = reload_progress, y = tactical_notch, z = time_sec, w = opacity_mult
    pub reload_params: Vec4,
}

#[derive(AsBindGroup, Asset, TypePath, Debug, Clone)]
pub struct ReticleSdfMaterial {
    #[uniform(0)]
    pub uniform: ReticleSdfUniform,
}

impl UiMaterial for ReticleSdfMaterial {
    fn fragment_shader() -> ShaderRef {
        "shaders/reticle_sdf.wgsl".into()
    }
}

impl Default for ReticleSdfMaterial {
    fn default() -> Self {
        Self {
            uniform: ReticleSdfUniform {
                reticle_color: LIN_OFF_WHITE,
                hitmarker_color: LIN_OFF_WHITE,
                reload_color: LIN_ICE_CYAN,
                reticle_params: Vec4::new(8.0, 9.5, 0.92, 0.0),
                hitmarker_params: Vec4::new(0.0, 1.0, 0.0, 0.0),
                reload_params: Vec4::new(0.0, 0.75, 0.0, 1.0),
            },
        }
    }
}

// =============================================================================
// 5. SdfIconMaterial (`sdf_icon.wgsl` — 64 bytes, 4 x vec4)
// =============================================================================

#[derive(ShaderType, Debug, Clone, Copy)]
pub struct SdfIconUniform {
    pub primary_color: LinearRgba,
    pub secondary_color: LinearRgba,
    // x = icon_id, y = angle_rad, z = pulse_01, w = active_state (0=dim, 1=active, 2=alert)
    pub params: Vec4,
    // x = time_sec, y = pap_tier, z = fill_ratio_01, w = opacity_mult
    pub extra: Vec4,
}

#[derive(AsBindGroup, Asset, TypePath, Debug, Clone)]
pub struct SdfIconMaterial {
    #[uniform(0)]
    pub uniform: SdfIconUniform,
}

impl UiMaterial for SdfIconMaterial {
    fn fragment_shader() -> ShaderRef {
        "shaders/sdf_icon.wgsl".into()
    }
}

impl SdfIconMaterial {
    pub fn new(icon_id: f32, primary_color: LinearRgba, secondary_color: LinearRgba) -> Self {
        Self {
            uniform: SdfIconUniform {
                primary_color,
                secondary_color,
                params: Vec4::new(icon_id, 0.0, 0.0, 1.0),
                extra: Vec4::new(0.0, 0.0, 1.0, 1.0),
            },
        }
    }
}

// =============================================================================
// 6. VignetteFxMaterial (`vignette_fx.wgsl` — 48 bytes, 3 x vec4)
// =============================================================================

#[derive(ShaderType, Debug, Clone, Copy)]
pub struct VignetteFxUniform {
    pub tint_color: LinearRgba,
    // x = time_sec, y = mode (0=title, 1=gameplay), z = damage_flash_01, w = low_hp_01
    pub params: Vec4,
    // x = shroud_active_01, y = shockwave_pulse_01, z = corner_scrim_strength, w = hud_opacity_mult
    pub fx: Vec4,
}

#[derive(AsBindGroup, Asset, TypePath, Debug, Clone)]
pub struct VignetteFxMaterial {
    #[uniform(0)]
    pub uniform: VignetteFxUniform,
}

impl UiMaterial for VignetteFxMaterial {
    fn fragment_shader() -> ShaderRef {
        "shaders/vignette_fx.wgsl".into()
    }
}

impl Default for VignetteFxMaterial {
    fn default() -> Self {
        Self {
            uniform: VignetteFxUniform {
                tint_color: LIN_CRIMSON,
                params: Vec4::new(0.0, 0.0, 0.0, 0.0),
                fx: Vec4::new(0.0, 0.0, 0.78, 0.95),
            },
        }
    }
}

// =============================================================================
// Central Handles Resource & Real-Time Shader Clock System (<= 7 params)
// =============================================================================

#[derive(Resource)]
pub struct HudShaderHandles {
    pub vignette: Handle<VignetteFxMaterial>,
    pub damage_arc: Handle<DamageArcMaterial>,
    pub reticle: Handle<ReticleSdfMaterial>,
    pub hp_bar: Handle<PlasmaBarMaterial>,
    pub field_bar: Handle<PlasmaBarMaterial>,
    pub boss_bar: Handle<PlasmaBarMaterial>,
    pub squad_plate: Handle<TacticalPanelMaterial>,
    pub boss_plate: Handle<TacticalPanelMaterial>,
    pub prompt_plate: Handle<TacticalPanelMaterial>,
    pub tarmac_plate: Handle<TacticalPanelMaterial>,
    pub perk_icons: [Handle<SdfIconMaterial>; 4],
    pub weapon_silhouette: Handle<SdfIconMaterial>,
    pub pap_pips: Handle<SdfIconMaterial>,
    pub field_icon: Handle<SdfIconMaterial>,
    pub boss_skull: Handle<SdfIconMaterial>,
}

/// Ticks all GPU UI shader clocks from `Time<Real>` so Title & Pause animations remain 144Hz smooth
/// even when `Time<Virtual>` is paused during `ESC`!
pub fn tick_ui_shader_clocks(
    real_time: Res<Time<Real>>,
    mut panels: ResMut<Assets<TacticalPanelMaterial>>,
    mut bars: ResMut<Assets<PlasmaBarMaterial>>,
    mut arcs: ResMut<Assets<DamageArcMaterial>>,
    mut reticles: ResMut<Assets<ReticleSdfMaterial>>,
    mut icons: ResMut<Assets<SdfIconMaterial>>,
    mut vignettes: ResMut<Assets<VignetteFxMaterial>>,
) {
    let t = real_time.elapsed_secs();
    for (_, m) in panels.iter_mut() {
        m.uniform.params.x = t;
    }
    for (_, m) in bars.iter_mut() {
        m.uniform.params.x = t;
    }
    for (_, m) in arcs.iter_mut() {
        m.uniform.params.x = t;
    }
    for (_, m) in reticles.iter_mut() {
        m.uniform.reload_params.z = t;
    }
    for (_, m) in icons.iter_mut() {
        m.uniform.extra.x = t;
    }
    for (_, m) in vignettes.iter_mut() {
        m.uniform.params.x = t;
    }
}
