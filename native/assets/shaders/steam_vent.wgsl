// =============================================================================
// DEAD SECTOR: Project Lazarus — Depth-Faded Volumetric Steam / Coolant Vent
// Material: `SteamVentMaterial` (AlphaMode::Blend, prepass_enabled: false)
// Also drives soft non-blobby gunsmoke wisps & dark-crimson bio-mist puffs!
// =============================================================================

#import bevy_pbr::forward_io::VertexOutput
#import bevy_pbr::mesh_view_bindings::{globals, view}
#ifdef DEPTH_PREPASS
#import bevy_pbr::prepass_utils::prepass_depth
#import bevy_pbr::view_transformations::depth_ndc_to_view_z
#endif

struct SteamVentUniform {
    base_color: vec4<f32>,
    lit_tint: vec4<f32>,
    // x = opacity (0..1), y = rise_speed, z = seed_phase, w = soft_depth_fade_m
    params: vec4<f32>,
    // x = plume_mode (0 = floor vent jet, 1 = radial puff/mist), y = noise_scale, z = age (0..1), w = unused
    extra: vec4<f32>,
};

@group(2) @binding(0)
var<uniform> mat: SteamVentUniform;

fn hash21(p: vec2<f32>) -> f32 {
    var q = fract(p * vec2<f32>(234.34, 435.345));
    q += vec2<f32>(dot(q, q + vec2<f32>(34.23)));
    return fract(q.x * q.y);
}

fn noise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn fbm2(p: vec2<f32>) -> f32 {
    var sum = 0.0;
    var amp = 0.52;
    var q = p;
    for (var i = 0; i < 4; i = i + 1) {
        sum += amp * noise2(q);
        q = q * 2.04 + vec2<f32>(11.3, 7.9);
        amp *= 0.48;
    }
    return sum;
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let base_opacity = mat.params.x;
    if base_opacity <= 0.002 {
        discard;
    }

#ifdef VERTEX_UVS_A
    let uv = in.uv;
#else
    let uv = vec2<f32>(0.5, 0.5);
#endif

    let t = globals.time * mat.params.y + mat.params.z;
    let fade_m = max(mat.params.w, 0.05);
    let mode = mat.extra.x;
    let n_scale = max(mat.extra.y, 1.5);
    let age = clamp(mat.extra.z, 0.0, 1.0);

    var mask = 0.0;
    var billow = 0.0;

    if mode < 0.5 {
        // Mode 0: Rising floor-grate / relief-valve coolant steam jet
        // uv.y = 1.0 at floor nozzle, uv.y = 0.0 at rising top dissipation
        let rise = clamp(1.0 - uv.y, 0.0, 1.0);
        let width_expand = mix(0.20, 0.49, pow(rise, 0.72));
        let dx = abs(uv.x - 0.5) / max(width_expand, 0.05);
        let radial = 1.0 - smoothstep(0.18, 1.0, dx);
        let vert = smoothstep(0.0, 0.14, rise) * (1.0 - smoothstep(0.25, 1.0, rise));

        let sway = sin(rise * 5.2 - t * 1.8) * 0.16 * rise;
        let p1 = vec2<f32>((uv.x - 0.5 + sway) * n_scale, uv.y * n_scale * 1.15 + t * 0.95);
        let p2 = vec2<f32>((uv.x - 0.5 - sway * 0.6) * n_scale * 1.9, uv.y * n_scale * 2.1 + t * 1.55);
        let w = fbm2(p1);
        billow = fbm2(p2 + vec2<f32>(w * 1.15, -w * 0.65));

        // Intermittent pressurized steam surges (organic industrial cadence)
        let surge = 0.68 + 0.32 * sin(t * 0.85 + mat.params.z * 3.1);
        mask = radial * vert * smoothstep(0.24, 0.82, billow) * surge;
    } else {
        // Mode 1: Soft radial ballistic gunsmoke / non-blobby blood-mist puff
        let c = uv - vec2<f32>(0.5, 0.5);
        let r = length(c) * 2.0;
        let radial = 1.0 - smoothstep(0.10, 1.0, r);
        let p = c * n_scale + vec2<f32>(mat.params.z, -age * 1.8);
        billow = fbm2(p + vec2<f32>(fbm2(p * 1.4), 0.0) * 0.75);
        let life_fade = (1.0 - age) * (1.0 - age);
        mask = radial * smoothstep(0.22, 0.84, billow) * life_fade;
    }

    // Soft-particle depth fade against scene geometry (eliminates hard clipping edges!)
    var soft_depth = 1.0;
#ifdef DEPTH_PREPASS
    let scene_ndc = prepass_depth(in.position, 0u);
    let scene_z = -depth_ndc_to_view_z(scene_ndc);
    let frag_z = -depth_ndc_to_view_z(in.position.z);
    soft_depth = clamp((scene_z - frag_z) / fade_m, 0.0, 1.0);
#endif

    // Strict near-camera fade so NO floor steam quad or VFX puff can ever smear across the FPS lens!
    let cam_dist = length(view.world_position - in.world_position.xyz);
    let near_cam_fade = select(
        smoothstep(0.75, 1.65, cam_dist),
        smoothstep(1.85, 3.25, cam_dist),
        mode < 0.5
    );

    let alpha = clamp(mask * base_opacity * soft_depth * near_cam_fade, 0.0, 0.45);
    if alpha <= 0.003 {
        discard;
    }

    // Top-lit atmospheric scatter tint
    let shade = clamp(0.35 + 0.65 * billow, 0.0, 1.0);
    let col = mix(mat.base_color.rgb, mat.lit_tint.rgb, shade * (1.0 - uv.y * 0.45));

    return vec4<f32>(col, alpha);
}
