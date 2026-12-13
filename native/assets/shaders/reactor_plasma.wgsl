// =============================================================================
// DEAD SECTOR: Project Lazarus — Armored Reactor Plasma Core Shader
// Material: `ReactorPlasmaMaterial` (OpaqueRendererMethod::Forward)
// Target: `reactor_core_glow` inside the Sub-Level Reactor Vault armored cage
// High-contrast deep Cerenkov sapphire/electric-cyan turbulence (zero white clip!)
// =============================================================================

#import bevy_pbr::forward_io::VertexOutput
#import bevy_pbr::mesh_view_bindings::{globals, view}

struct ReactorPlasmaUniform {
    core_color: vec4<f32>,
    hot_color: vec4<f32>,
    overdrive_color: vec4<f32>,
    // x = overdrive (0..1, Warden phases), y = power_on (0..1), z = pulse_speed, w = hdr_gain
    params: vec4<f32>,
};

@group(2) @binding(0)
var<uniform> mat: ReactorPlasmaUniform;

fn hash31(p: vec3<f32>) -> f32 {
    var q = fract(p * 0.1031);
    q += vec3<f32>(dot(q, q.yzx + vec3<f32>(33.33)));
    return fract((q.x + q.y) * q.z);
}

fn value_noise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);

    let n000 = hash31(i + vec3<f32>(0.0, 0.0, 0.0));
    let n100 = hash31(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = hash31(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = hash31(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = hash31(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = hash31(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = hash31(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = hash31(i + vec3<f32>(1.0, 1.0, 1.0));

    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);

    let nxy0 = mix(nx00, nx10, u.y);
    let nxy1 = mix(nx01, nx11, u.y);
    return mix(nxy0, nxy1, u.z);
}

fn fbm3(p: vec3<f32>) -> f32 {
    var sum = 0.0;
    var amp = 0.52;
    var pos = p;
    for (var i = 0; i < 4; i = i + 1) {
        sum += amp * value_noise3(pos);
        pos = pos * 2.07 + vec3<f32>(13.7, 7.3, 19.1);
        amp *= 0.48;
    }
    return sum;
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let t = globals.time * max(mat.params.z, 0.25);
    let overdrive = clamp(mat.params.x, 0.0, 1.0);
    let power_on = clamp(mat.params.y, 0.0, 1.0);
    let hdr_gain = max(mat.params.w, 0.5);

    let world_p = in.world_position.xyz;
    let N = normalize(in.world_normal);
    let to_cam = view.world_position - world_p;
    let cam_dist = length(to_cam);
    let V = to_cam / max(cam_dist, 0.0001);
    let ndotv = clamp(abs(dot(N, V)), 0.0, 1.0);

    // Seamless 3D cylindrical coordinates centered on Reactor column (0, y, -2.5)
    let rel = vec3<f32>(world_p.x, world_p.y + 2.0, world_p.z + 2.5);
    let angle = atan2(rel.z, rel.x);
    let swirl_speed = mix(0.95, 2.25, overdrive);

    // Dual counter-rotating helical magnetic containment flux bands
    let helix_a = sin(angle * 3.0 + rel.y * 4.8 - t * 2.8 * swirl_speed);
    let helix_b = sin(angle * 5.0 - rel.y * 3.6 + t * 2.2 * swirl_speed);
    let flux_band = pow(clamp(0.5 + 0.5 * (helix_a * 0.62 + helix_b * 0.38), 0.0, 1.0), 3.0);

    // Domain-warped 3D plasma turbulence rising along the containment column
    let warp_p = vec3<f32>(
        rel.x * 2.8 + cos(t * 0.75 + rel.y * 1.6) * 0.50,
        rel.y * 2.10 - t * 1.55 * swirl_speed,
        rel.z * 2.8 + sin(t * 0.70 + rel.y * 1.6) * 0.50
    );
    let warp_val = fbm3(warp_p);
    let turb = fbm3(warp_p * 1.75 + vec3<f32>(warp_val * 2.3, -t * 0.95, warp_val * 1.8));
    let turb_contrast = pow(clamp(turb, 0.0, 1.0), 2.15);

    // Razor-sharp electric Cerenkov plasma filaments via ridged turbulence
    let ridge = 1.0 - abs(turb * 2.0 - 1.0);
    let filament = pow(clamp(ridge, 0.0, 1.0), 4.6);

    // Horizontal magnetic containment coil resonance rings
    let coil_rings = pow(clamp(0.5 + 0.5 * sin(rel.y * 11.0 - t * 3.4), 0.0, 1.0), 7.5);

    // Deep sapphire core cavity -> rich electric cyan filaments -> crisp cylindrical edge rim
    let fresnel = pow(1.0 - ndotv, 2.6);
    let pulse = 0.88 + 0.12 * sin(t * (2.6 + overdrive * 4.5) + rel.y * 2.0);
    let power_scale = mix(0.56, 1.0, power_on);

    // Rich saturated Cerenkov deep-blue / electric-cyan palette (subtle amber overdrive accent only in filaments
    // so ACES tonemapping NEVER desaturates the reactor core to flat pale white!)
    let deep_cavity = vec3<f32>(0.004, 0.075, 0.22);
    let mid_cerenkov = vec3<f32>(0.010, 0.44, 0.88);
    let bright_cyan = mix(vec3<f32>(0.16, 0.88, 1.0), vec3<f32>(1.0, 0.44, 0.14), overdrive * 0.24);

    var col = mix(deep_cavity, mid_cerenkov, clamp(turb_contrast * 0.95 + flux_band * 0.75, 0.0, 1.0));
    col += bright_cyan * (filament * 1.35 + coil_rings * 0.42 + fresnel * 0.48);

    // Calibrated anti-clip HDR gain (~48% lower peak -> swirling deep-blue troughs & blazing cyan ribbons!)
    col *= power_scale * pulse * (hdr_gain * 0.48);

    // Subtle bunker atmospheric distance haze so distant vault views sit naturally in fog
    let fog_f = 1.0 - exp(-cam_dist * cam_dist * 0.00018);
    col = mix(col, vec3<f32>(0.015, 0.04, 0.07), clamp(fog_f * 0.55, 0.0, 0.55));

    return vec4<f32>(col, 1.0);
}
