// =============================================================================
// DEAD SECTOR: Project Lazarus — Volumetric Muzzle Flash Cone & Ballistic Streaks
// Materials: `BallisticVfxMaterial` (AlphaMode::Add)
// Mode 0: Spiky 6-point supersonic muzzle-brake star + forward needle gas spear
//         (strict zero-alpha border fade on EVERY UV edge -> zero square cards!)
// Mode 1: Tapered glowing ballistic tracer ribbon
// Mode 2: Velocity-stretched cooling impact spark
// =============================================================================

#import bevy_pbr::forward_io::VertexOutput
#import bevy_pbr::mesh_view_bindings::globals

struct BallisticVfxUniform {
    core_color: vec4<f32>,
    outer_color: vec4<f32>,
    // x = mode (0 = muzzle flash star/cone, 1 = ballistic tracer ribbon, 2 = velocity-stretched spark)
    // y = intensity (0..12), z = life_age (0..1), w = seed
    params: vec4<f32>,
};

@group(2) @binding(0)
var<uniform> mat: BallisticVfxUniform;

fn hash21(p: vec2<f32>) -> f32 {
    var q = fract(p * vec2<f32>(127.1, 311.7));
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
#ifdef VERTEX_UVS_A
    let uv = in.uv;
#else
    let uv = vec2<f32>(0.5, 0.5);
#endif

    let mode = mat.params.x;
    let intensity = mat.params.y;
    let age = clamp(mat.params.z, 0.0, 1.0);
    let seed = mat.params.w;

    if intensity <= 0.005 {
        discard;
    }

    if mode < 0.5 {
        // ---------------------------------------------------------------------
        // Mode 0: Spiky Supersonic Muzzle-Brake Star + Forward Gas-Jet Spear
        // Strict zero-alpha border fade on BOTH the lateral card (uv.x 0.15..0.55)
        // AND the 3 longitudinal fins (uv.x 0..1) -> ZERO rectangular silhouette!
        // ---------------------------------------------------------------------
        let x = clamp(uv.x, 0.0, 1.0);
        let y = clamp(uv.y, 0.0, 1.0);
        let dy = abs(y - 0.5) * 2.0;

        // Global strict Y-border mask (guaranteed 0.0 well before y = 0.0 / 1.0)
        let y_border = smoothstep(0.08, 0.28, y) * (1.0 - smoothstep(0.72, 0.92, y));

        let n = noise2(vec2<f32>(x * 11.0 - globals.time * 38.0 + seed * 11.0, y * 9.0 + seed * 7.3));

        // Lobe A: Spiky 6-point muzzle-brake star strictly inscribed inside uv.x [0.18..0.52], uv.y [0.10..0.90]
        // (100% zero at lateral star card edges 0.15 & 0.55!)
        let sx = (x - 0.35) / 0.165;
        let sy = (y - 0.50) / 0.38;
        let sr = length(vec2<f32>(sx, sy));
        let sang = atan2(sy, sx);
        let spikes = pow(abs(cos(sang * 3.0 + seed * 1.9)), 3.2);
        let star_rad = 0.26 + 0.64 * spikes * (0.72 + 0.28 * n);
        let star_body = (1.0 - smoothstep(0.06, max(star_rad, 0.10), sr))
            * (1.0 - smoothstep(0.68, 0.96, sr));
        let star_core = exp(-(sr * sr) * 14.0);

        // Lobe B: Razor-tapered forward supersonic gas spear exclusively on uv.x [0.56..0.94]
        // (Strictly 0.0 on lateral card whose uv.x <= 0.55; projects sleek flame spear along 3 longitudinal fins!)
        let spear_x = smoothstep(0.56, 0.64, x) * (1.0 - smoothstep(0.72, 0.94, x));
        let spear_taper = max(1.0 - smoothstep(0.56, 0.94, x), 0.0);
        let spear_w = max(0.28 * spear_taper * (0.65 + 0.35 * n), 0.01);
        let spear_dy = dy / spear_w;
        let spear = exp(-(spear_dy * spear_dy) * 4.2) * spear_x * y_border;

        // Sharp inner flicker filaments
        let flame = (star_body * (0.75 + 0.55 * n) + spear * (0.95 + 0.60 * n)) * y_border;
        let fade = (1.0 - age) * (1.0 - age * 0.55);

        // Saturated fiery orange-gold (or PaP violet-cyan) outer spikes + tight pinpoint hot center
        let col = (
            mat.outer_color.rgb * flame * 0.92
            + mat.core_color.rgb * (star_core * 1.15 + spear * 0.35)
        ) * (intensity * 0.52) * fade;
        let alpha = clamp((flame * 0.85 + star_core * 0.95) * fade, 0.0, 0.92);
        if alpha <= 0.008 {
            discard;
        }
        return vec4<f32>(col, alpha);
    } else if mode < 1.5 {
        // ---------------------------------------------------------------------
        // Mode 1: Tapered Glowing Ballistic Tracer Ribbon (uv.x: 0 tail -> 1 head)
        // ---------------------------------------------------------------------
        let x = clamp(uv.x, 0.0, 1.0);
        let dy = abs(uv.y - 0.5) * 2.0;

        // Ultra-sharp central ballistic core with soft glowing halo
        let radial_core = exp(-dy * dy * 28.0);
        let radial_halo = exp(-dy * dy * 4.8);
        let length_env = pow(x, 1.45) * (1.0 - smoothstep(0.88, 1.0, x));
        let hot_head = smoothstep(0.68, 0.96, x) * (1.0 - smoothstep(0.92, 1.0, x));

        let fade = 1.0 - age;
        let col = (
            mat.outer_color.rgb * radial_halo * length_env * 0.95
            + mat.core_color.rgb * radial_core * (length_env + hot_head * 1.65)
        ) * intensity * fade;
        let alpha = clamp((radial_core + radial_halo * 0.55) * length_env * fade, 0.0, 1.0);
        if alpha <= 0.004 {
            discard;
        }
        return vec4<f32>(col, alpha);
    } else {
        // ---------------------------------------------------------------------
        // Mode 2: Velocity-Stretched Incandescent Metal/Concrete Impact Spark
        // ---------------------------------------------------------------------
        let c = (uv - vec2<f32>(0.5, 0.5)) * 2.0;
        let core = exp(-(c.x * c.x * 2.4 + c.y * c.y * 16.0));
        let glow = exp(-(c.x * c.x * 1.4 + c.y * c.y * 4.5));

        // Physically cool from blazing white-yellow -> deep ember orange over lifetime
        let temp_col = mix(mat.core_color.rgb, mat.outer_color.rgb, smoothstep(0.10, 0.85, age));
        let fade = pow(1.0 - age, 1.35);

        let col = (temp_col * (core * 2.0 + glow * 0.55)) * intensity * fade;
        let alpha = clamp((core + glow * 0.5) * fade, 0.0, 1.0);
        if alpha <= 0.004 {
            discard;
        }
        return vec4<f32>(col, alpha);
    }
}
