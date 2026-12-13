// =============================================================================
// DEAD SECTOR: Project Lazarus — Lazarus Warden Expanding Plasma Shockwave Ring
// Material: `ShockwaveRingMaterial` (AlphaMode::Add, prepass_enabled: false)
// Replaces legacy flat orange Torus with turbulent magma-plasma ground wave!
// =============================================================================

#import bevy_pbr::forward_io::VertexOutput
#import bevy_pbr::mesh_view_bindings::globals
#ifdef DEPTH_PREPASS
#import bevy_pbr::prepass_utils::prepass_depth
#import bevy_pbr::view_transformations::depth_ndc_to_view_z
#endif

struct ShockwaveRingUniform {
    core_color: vec4<f32>,
    outer_color: vec4<f32>,
    // x = progress (0..1), y = hdr_intensity, z = ring_thickness (0.08..0.28), w = soft_depth_fade_m
    params: vec4<f32>,
};

@group(2) @binding(0)
var<uniform> mat: ShockwaveRingUniform;

fn hash21(p: vec2<f32>) -> f32 {
    var q = fract(p * vec2<f32>(127.1, 311.7));
    q += vec2<f32>(dot(q, q + vec2<f32>(19.19)));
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

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
#ifdef VERTEX_UVS_A
    let uv = in.uv;
#else
    let uv = vec2<f32>(0.5, 0.5);
#endif

    let progress = clamp(mat.params.x, 0.0, 1.0);
    let hdr = max(mat.params.y, 1.0);
    let thick = clamp(mat.params.z, 0.06, 0.36);
    let fade_m = max(mat.params.w, 0.05);
    let t = globals.time;

    // Centered polar coordinates on unit quad (radius 0..1)
    let p = (uv - vec2<f32>(0.5, 0.5)) * 2.0;
    let r = length(p);
    if r > 1.0 || r < 0.35 {
        discard;
    }

    let angle = atan2(p.y, p.x);
    let ang_norm = (angle + 3.14159265) / 6.2831853;

    // Churning magma-plasma angular turbulence & radial lightning tendrils
    let n1 = noise2(vec2<f32>(ang_norm * 18.0 + t * 1.4, r * 12.0 - t * 6.0));
    let n2 = noise2(vec2<f32>(ang_norm * 36.0 - t * 2.2, r * 20.0 - t * 9.5));
    let turb = n1 * 0.62 + n2 * 0.38;

    let front_r = 0.92 + (turb - 0.5) * 0.045;
    let dist_front = front_r - r;

    // Razor-sharp incandescent leading plasma edge (clearly telegraphs jump timing!)
    let df = (r - front_r) / 0.028;
    let lead_edge = exp(-(df * df));

    // Swirling fiery wake trailing behind the shock front
    let wake = (1.0 - smoothstep(0.0, thick, dist_front)) * smoothstep(-0.04, 0.015, dist_front);
    let wake_filaments = wake * (0.35 + 0.95 * pow(max(turb, 0.0), 1.6));

    // Crackling angular plasma streaks
    let crackle = pow(clamp(sin(angle * 12.0 + turb * 7.0 - t * 11.0) * 0.5 + 0.5, 0.0, 1.0), 5.0) * wake;

    // Clean fade-in at spawn and fade-out near max_radius
    let life_env = smoothstep(0.0, 0.08, progress) * (1.0 - smoothstep(0.76, 1.0, progress));

    var soft_depth = 1.0;
#ifdef DEPTH_PREPASS
    let scene_ndc = prepass_depth(in.position, 0u);
    let scene_z = -depth_ndc_to_view_z(scene_ndc);
    let frag_z = -depth_ndc_to_view_z(in.position.z);
    soft_depth = clamp((scene_z - frag_z) / fade_m, 0.0, 1.0);
#endif

    let col = (
        mat.outer_color.rgb * (wake_filaments * 1.15 + crackle * 0.95)
        + mat.core_color.rgb * (lead_edge * 2.15 + crackle * 0.65)
    ) * hdr * life_env * soft_depth;

    let alpha = clamp((lead_edge + wake_filaments * 0.72) * life_env * soft_depth, 0.0, 1.0);
    if alpha <= 0.004 {
        discard;
    }

    return vec4<f32>(col, alpha);
}
