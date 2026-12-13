#import bevy_ui::ui_vertex_output::UiVertexOutput

// Full-Screen GPU Procedural Atmosphere Vignette, Adaptive Corner Scrims & Damage/Shroud/Shockwave FX
// Replaces 6 CPU-generated bitmap Image textures with 1 zero-VRAM GPU UiMaterial.
// Strictly 16-byte aligned (3 x vec4<f32> = 48 bytes).
// MANDATORY: Attach PickingBehavior::IGNORE + GlobalZIndex(-5) on the full-screen MaterialNode!
struct VignetteFxUniform {
    tint_color: vec4<f32>,
    // x = time_sec, y = mode (0 = title left-anchored scrim, 1 = gameplay HUD), z = damage_flash_01, w = low_hp_01
    params: vec4<f32>,
    // x = shroud_active_01, y = shockwave_pulse_01, z = corner_scrim_strength (0.72), w = hud_opacity_mult
    fx: vec4<f32>,
};

@group(1) @binding(0)
var<uniform> u: VignetteFxUniform;

@fragment
fn fragment(in: UiVertexOutput) -> @location(0) vec4<f32> {
    let uv = in.uv;
    let time = u.params.x;
    let mode = u.params.y;
    let dmg_flash = clamp(u.params.z, 0.0, 1.0);
    let low_hp = clamp(u.params.w, 0.0, 1.0);

    let shroud = clamp(u.fx.x, 0.0, 1.0);
    let shockwave = clamp(u.fx.y, 0.0, 1.0);
    let scrim_str = clamp(u.fx.z, 0.0, 1.0);
    let hud_op = clamp(u.fx.w, 0.0, 1.0);

    let centered = uv * 2.0 - vec2<f32>(1.0, 1.0);
    let radial_d = length(centered * vec2<f32>(0.90, 1.08));

    let obsidian = vec3<f32>(0.006, 0.010, 0.018);

    // =========================================================================
    // MODE 0: CINEMATIC TITLE SCREEN (Asymmetric Left Command Scrim)
    // Leaves right 62% live 3D Atrium & 4 armed operators crystal clear!
    // =========================================================================
    if mode < 0.5 {
        // Smooth left-edge obsidian backing for DEAD SECTOR wordmark + left command stack
        let left_scrim = (1.0 - smoothstep(0.06, 0.52, uv.x)) * 0.84;
        // Subtle top & bottom framing bands for classified header & keycap pills
        let top_band = (1.0 - smoothstep(0.0, 0.14, uv.y)) * 0.52;
        let bot_band = smoothstep(0.84, 1.0, uv.y) * 0.62;
        // Gentle cinema lens perimeter vignette
        let lens_vig = smoothstep(0.55, 1.42, radial_d) * 0.48;

        let alpha = clamp(max(left_scrim, max(max(top_band, bot_band), lens_vig)), 0.0, 0.90);
        if alpha <= 0.002 {
            discard;
        }
        return vec4<f32>(obsidian, alpha);
    }

    // =========================================================================
    // MODE 1: REACTIVE IN-GAME COMBAT HUD
    // =========================================================================
    // 1. Subtle cinema lens vignette
    let lens_vig = smoothstep(0.62, 1.45, radial_d) * 0.30;

    // 2. Adaptive Bottom-Left & Bottom-Right Radial Corner Scrims
    // Guarantees crisp contrast for Round/Vitals/Zone Label & Ammo/Field Upgrade over bright Reactor floors!
    let d_bl = length((uv - vec2<f32>(0.0, 1.0)) * vec2<f32>(2.35, 3.30));
    let d_br = length((uv - vec2<f32>(1.0, 1.0)) * vec2<f32>(2.60, 3.30));
    let bl_scrim = (1.0 - smoothstep(0.18, 1.05, d_bl)) * 0.72 * scrim_str * hud_op;
    let br_scrim = (1.0 - smoothstep(0.18, 1.05, d_br)) * 0.70 * scrim_str * hud_op;
    let base_dark_a = clamp(max(lens_vig, max(bl_scrim, br_scrim)), 0.0, 0.78);

    // 3. Reactive Crimson Damage Flash + Organic 72-BPM Low-HP Double-Beat Heartbeat
    let hb_phase = fract(time * 1.2);
    let b1 = (hb_phase - 0.12) * 14.0;
    let b2 = (hb_phase - 0.30) * 16.0;
    let beat1 = exp(-b1 * b1);
    let beat2 = exp(-b2 * b2) * 0.65;
    let heartbeat = 0.62 + 0.38 * (beat1 + beat2);

    let dmg_ring = smoothstep(0.66, 1.34, radial_d);
    let dmg_intensity = clamp(max(dmg_flash * 0.72, low_hp * 0.62 * heartbeat), 0.0, 0.84);
    let dmg_a = dmg_ring * dmg_intensity;

    // 4. Aether Shroud Active Ethereal Cyan-Violet Edge Shimmer
    let shroud_wave = 0.80 + 0.20 * sin(uv.y * 14.0 - time * 5.0 + uv.x * 6.0);
    let shroud_a = smoothstep(0.76, 1.40, radial_d) * shroud * 0.36 * shroud_wave;

    // 5. Lazarus Warden Shockwave Subtle Far-Perimeter Rim Pulse (100% clear central arena!)
    let sw_band = smoothstep(0.96, 1.42, radial_d) * shockwave * 0.22;

    let out_a = clamp(max(base_dark_a, max(dmg_a, max(shroud_a, sw_band))), 0.0, 0.90);
    if out_a <= 0.002 {
        discard;
    }

    let crimson_rgb = vec3<f32>(0.76, 0.025, 0.030);
    let shroud_rgb = vec3<f32>(0.08, 0.56, 0.88);
    let shock_rgb = vec3<f32>(0.88, 0.14, 0.04);

    var col = obsidian;
    col = mix(col, crimson_rgb, clamp(dmg_a / max(out_a, 0.001), 0.0, 1.0));
    col = mix(col, shroud_rgb, clamp(shroud_a / max(out_a, 0.001), 0.0, 1.0));
    col = mix(col, shock_rgb, clamp(sw_band / max(out_a, 0.001), 0.0, 1.0));

    return vec4<f32>(col, out_a);
}
