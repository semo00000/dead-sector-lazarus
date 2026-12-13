#import bevy_ui::ui_vertex_output::UiVertexOutput

// 360-Degree Directional Red Damage Indicator Arc (4 simultaneous threat slots)
// Strictly 16-byte aligned (7 x vec4<f32> = 112 bytes).
// Attach PickingBehavior::IGNORE on the centered MaterialNode!
struct DamageArcUniform {
    color_normal: vec4<f32>,
    color_heavy: vec4<f32>,
    // Each slot:
    //   x = rel_angle_rad (0 = top/front, +PI/2 = right, +-PI = behind, -PI/2 = left)
    //   y = intensity_01 (0 = inactive, decays 1 -> 0 over ~1.25s)
    //   z = heavy_flag (0.0 = standard zombie, 1.0 = Brute / Lazarus Warden / shockwave)
    //   w = punch_01 (fast 0.12s radial impact punch on fresh hit)
    slots: array<vec4<f32>, 4>,
    // x = time_sec, y = inner_r_norm (0.56), z = thickness_norm (0.13), w = opacity_mult
    params: vec4<f32>,
};

@group(1) @binding(0)
var<uniform> u: DamageArcUniform;

// Evaluates a single tapered, barbed crimson directional crescent pointing toward the attacker.
fn eval_damage_slot(
    r: f32,
    theta: f32,
    slot: vec4<f32>,
    inner_base: f32,
    thick_base: f32,
    aa: f32,
) -> vec4<f32> {
    let intensity = clamp(slot.y, 0.0, 1.0);
    if intensity <= 0.004 {
        return vec4<f32>(0.0);
    }

    let ang = slot.x;
    let heavy = clamp(slot.z, 0.0, 1.0);
    let punch = clamp(slot.w, 0.0, 1.0);

    // Shortest wrapped angular difference in [0, PI]
    let da = abs(atan2(sin(theta - ang), cos(theta - ang)));
    let half_span = mix(0.38, 0.54, heavy);
    if da > half_span + 0.14 {
        return vec4<f32>(0.0);
    }

    // Normalized angular position [0 at center apex -> 1 at sharp crescent tips]
    let ang_t = clamp(da / half_span, 0.0, 1.0);
    let taper = pow(max(1.0 - ang_t * ang_t, 0.0001), 0.72);

    // Subtle inward punch on fresh hit + outward directional apex chevron spike
    let r_in = inner_base - punch * 0.055;
    let ka = ang_t * 3.8;
    let apex_spike = exp(-ka * ka) * (0.075 + heavy * 0.045);
    let band_thick = (thick_base + heavy * 0.035) * taper + apex_spike;
    let r_out = r_in + band_thick;

    // Crisp SDF crescent core (anti-aliased radial & angular edges)
    let ang_mask = 1.0 - smoothstep(half_span - aa * 2.4, half_span, da);
    let rad_in = smoothstep(r_in - aa * 1.6, r_in + aa * 1.2, r);
    let rad_out = 1.0 - smoothstep(r_out - aa * 1.4, r_out + aa * 1.8, r);
    let core = ang_mask * rad_in * rad_out;

    // Soft outer radial threat bloom aura for instant peripheral readability
    let r_mid = r_in + band_thick * 0.48;
    let dr = (r - r_mid) / max(band_thick * 0.85, 0.03);
    let radial_glow = exp(-dr * dr);
    let dg = da / (half_span * 0.88);
    let ang_glow = exp(-dg * dg);
    let glow = radial_glow * ang_glow * 0.42;

    // Hot white-tinted inner directional spine along apex
    let sp = ang_t * 2.4;
    let spine = core * exp(-sp * sp) * (0.35 + punch * 0.55);

    let base_col = mix(u.color_normal.rgb, u.color_heavy.rgb, heavy);
    let col = base_col * (1.0 + punch * 0.45) + vec3<f32>(0.95, 0.72, 0.62) * spine;
    let alpha = clamp((core * 0.92 + glow) * intensity, 0.0, 1.0);
    return vec4<f32>(col, alpha);
}

@fragment
fn fragment(in: UiVertexOutput) -> @location(0) vec4<f32> {
    let sz = max(in.size, vec2<f32>(4.0, 4.0));
    let min_s = min(sz.x, sz.y);
    let p = (in.uv - vec2<f32>(0.5, 0.5)) * 2.0 * (sz / min_s);
    let r = length(p);

    // Early reject central reticle zone and far exterior
    if r < 0.25 || r > 1.02 {
        discard;
    }

    // 0 rad = straight up (front), +PI/2 = right, +-PI = behind, -PI/2 = left (+Y is down in Bevy UI)
    let theta = atan2(p.x, -p.y);
    let aa = 2.0 / min_s;
    let inner_r = u.params.y;
    let thick = u.params.z;

    // Unrolled 4-slot accumulation (zero dynamic uniform array indexing for universal Vulkan/Naga safety)
    let s0 = eval_damage_slot(r, theta, u.slots[0], inner_r, thick, aa);
    let s1 = eval_damage_slot(r, theta, u.slots[1], inner_r, thick, aa);
    let s2 = eval_damage_slot(r, theta, u.slots[2], inner_r, thick, aa);
    let s3 = eval_damage_slot(r, theta, u.slots[3], inner_r, thick, aa);

    let total_a = 1.0 - (1.0 - s0.a) * (1.0 - s1.a) * (1.0 - s2.a) * (1.0 - s3.a);
    if total_a <= 0.003 {
        discard;
    }

    let w_sum = max(s0.a + s1.a + s2.a + s3.a, 0.0001);
    let blended_rgb = (s0.rgb * s0.a + s1.rgb * s1.a + s2.rgb * s2.a + s3.rgb * s3.a) / w_sum;
    let out_a = clamp(total_a * clamp(u.params.w, 0.0, 1.0), 0.0, 0.96);
    return vec4<f32>(blended_rgb, out_a);
}
