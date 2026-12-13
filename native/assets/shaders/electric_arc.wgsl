// =============================================================================
// DEAD SECTOR: Project Lazarus — Procedural High-Voltage Electrical Arc Hazard
// Material: `ElectricArcMaterial` (AlphaMode::Add, prepass_enabled: false)
// Targets: Broken ceiling conduits, Blast-Door transoms, PaP transformer coils
// =============================================================================

#import bevy_pbr::forward_io::VertexOutput
#import bevy_pbr::mesh_view_bindings::globals

struct ElectricArcUniform {
    core_color: vec4<f32>,
    corona_color: vec4<f32>,
    // x = intensity (0..6), y = seed_phase, z = burst_period_sec, w = always_on (0 = intermittent, 1 = continuous)
    params: vec4<f32>,
};

@group(2) @binding(0)
var<uniform> mat: ElectricArcUniform;

fn hash11(p: f32) -> f32 {
    var x = fract(p * 0.1031);
    x *= x + 33.33;
    x *= x + x;
    return fract(x);
}

fn noise1(x: f32) -> f32 {
    let i = floor(x);
    let f = fract(x);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(hash11(i), hash11(i + 1.0), u);
}

fn bolt_displacement(x: f32, step_seed: f32) -> f32 {
    var disp = 0.0;
    disp += (noise1(x * 7.5 + step_seed * 19.3) - 0.5) * 0.24;
    disp += (noise1(x * 19.0 + step_seed * 41.7) - 0.5) * 0.11;
    disp += (noise1(x * 43.0 + step_seed * 73.1) - 0.5) * 0.045;
    return disp;
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
#ifdef VERTEX_UVS_A
    let uv = in.uv;
#else
    let uv = vec2<f32>(0.5, 0.5);
#endif

    let t = globals.time;
    let seed = mat.params.y;
    let period = max(mat.params.z, 1.5);
    let always_on = clamp(mat.params.w, 0.0, 1.0);

    // Intermittent burst gate matching CPU flicker light timing
    let cycle = fract((t + seed * 3.7) / period);
    let burst_gate = smoothstep(0.0, 0.015, cycle) * (1.0 - smoothstep(0.055, 0.095, cycle));
    let strobe = 0.45 + 0.55 * step(0.32, hash11(floor(t * 28.0) + seed * 13.0));
    let envelope = mix(burst_gate * strobe, 0.72 + 0.28 * strobe, always_on);

    if envelope <= 0.01 {
        discard;
    }

    // Quantize bolt geometry at ~24 Hz for authentic crackling electrical jump frames
    let step_seed = floor(t * 24.0) + seed * 17.0;

    // Pin both endpoints cleanly to the physical conduit anchors (uv.x = 0 and uv.x = 1)
    let end_pin = sin(clamp(uv.x, 0.0, 1.0) * 3.14159265);
    let end_fade = smoothstep(0.0, 0.06, uv.x) * (1.0 - smoothstep(0.94, 1.0, uv.x));

    // Primary jagged high-voltage arc
    let y_main = 0.5 + bolt_displacement(uv.x, step_seed) * end_pin;
    let d_main = abs(uv.y - y_main);
    let core_main = exp(-d_main * 58.0);
    let glow_main = exp(-d_main * 11.5);

    // Secondary thinner plasma fork branching mid-span
    let y_fork = 0.5 + bolt_displacement(uv.x * 1.18 + 0.3, step_seed + 5.7) * end_pin * 1.35;
    let d_fork = abs(uv.y - y_fork);
    let fork_mask = smoothstep(0.18, 0.42, uv.x) * (1.0 - smoothstep(0.65, 0.92, uv.x));
    let core_fork = exp(-d_fork * 82.0) * 0.65 * fork_mask;
    let glow_fork = exp(-d_fork * 15.0) * 0.42 * fork_mask;

    // Hot terminal spark nodes where arc jumps off metal conduit tips
    let tip_l = exp(-length((uv - vec2<f32>(0.04, 0.5)) * vec2<f32>(7.0, 4.0)) * 3.6);
    let tip_r = exp(-length((uv - vec2<f32>(0.96, 0.5)) * vec2<f32>(7.0, 4.0)) * 3.6);
    let tips = (tip_l + tip_r) * 0.65;

    let core = core_main + core_fork + tips * 0.85;
    let corona = glow_main + glow_fork + tips * 0.5;

    let intensity = mat.params.x * envelope * end_fade;
    let col = (mat.corona_color.rgb * corona * 0.85 + mat.core_color.rgb * core * 1.65) * intensity;
    let alpha = clamp((core + corona * 0.65) * envelope * end_fade, 0.0, 1.0);

    if alpha <= 0.004 {
        discard;
    }

    return vec4<f32>(col, alpha);
}
