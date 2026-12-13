// =============================================================================
// DEAD SECTOR: Project Lazarus — Pack-a-Punch Forge Vortex & Containment Relay Field
// Material: `AetherFieldMaterial` (AlphaMode::Add, prepass_enabled: false)
// Targets: `PaP_AetherCoreMesh`, `Relay_PlasmaCoreMesh`, Field Upgrade energy sheaths
// =============================================================================

#import bevy_pbr::forward_io::VertexOutput
#import bevy_pbr::mesh_view_bindings::{globals, view}
#ifdef DEPTH_PREPASS
#import bevy_pbr::prepass_utils::prepass_depth
#import bevy_pbr::view_transformations::depth_ndc_to_view_z
#endif

struct AetherFieldUniform {
    primary_color: vec4<f32>,
    accent_color: vec4<f32>,
    // x = intensity (0..4), y = scroll_speed, z = helix_freq, w = soft_depth_fade_m
    params: vec4<f32>,
};

@group(2) @binding(0)
var<uniform> mat: AetherFieldUniform;

fn hash21(p: vec2<f32>) -> f32 {
    var q = fract(p * vec2<f32>(123.34, 456.21));
    q += vec2<f32>(dot(q, q + vec2<f32>(45.32)));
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
    let intensity = mat.params.x;
    if intensity <= 0.005 {
        discard;
    }

    let t = globals.time * max(mat.params.y, 0.25);
    let freq = max(mat.params.z, 2.0);
    let fade_m = max(mat.params.w, 0.05);

#ifdef VERTEX_UVS_A
    let uv = in.uv;
#else
    let uv = fract(in.world_position.xz * 0.5);
#endif

    let N = normalize(in.world_normal);
    let V = normalize(view.world_position - in.world_position.xyz);
    let ndotv = clamp(abs(dot(N, V)), 0.0, 1.0);

    // Double-helix rising plasma ribbons
    let phase_a = uv.x * 6.2831853 * freq + uv.y * 8.5 - t * 3.1;
    let phase_b = uv.x * 6.2831853 * (freq + 1.0) - uv.y * 6.2 + t * 2.2;
    let ribbon_a = pow(clamp(0.5 + 0.5 * sin(phase_a), 0.0, 1.0), 4.5);
    let ribbon_b = pow(clamp(0.5 + 0.5 * sin(phase_b), 0.0, 1.0), 5.0);

    // Swirling organic plasma mist + subtle holographic containment scanlines
    let n1 = noise2(vec2<f32>(uv.x * 8.0 + t * 0.55, uv.y * 5.0 - t * 1.45));
    let n2 = noise2(vec2<f32>(uv.x * 16.0 - t * 0.85, uv.y * 10.0 - t * 2.1));
    let plasma = n1 * 0.65 + n2 * 0.35;
    let scan = 0.84 + 0.16 * sin(uv.y * 90.0 - t * 14.0);

    // Soft vertical envelope so top & bottom edges feather smoothly into housing collars
    let vert_fade = smoothstep(0.0, 0.18, uv.y) * (1.0 - smoothstep(0.80, 1.0, uv.y));
    let fresnel = pow(1.0 - ndotv, 1.9);

    var soft_depth = 1.0;
#ifdef DEPTH_PREPASS
    let scene_ndc = prepass_depth(in.position, 0u);
    let scene_z = -depth_ndc_to_view_z(scene_ndc);
    let frag_z = -depth_ndc_to_view_z(in.position.z);
    soft_depth = clamp((scene_z - frag_z) / fade_m, 0.0, 1.0);
#endif

    let energy = (ribbon_a * 0.85 + ribbon_b * 0.55 + plasma * 0.38 + fresnel * 0.72) * scan;
    let col = mix(mat.primary_color.rgb, mat.accent_color.rgb, clamp(ribbon_a * 0.7 + fresnel * 0.5, 0.0, 1.0));
    let out_alpha = clamp(vert_fade * soft_depth * (0.22 + energy * 0.65), 0.0, 1.0);

    return vec4<f32>(col * energy * intensity * vert_fade * soft_depth, out_alpha);
}
