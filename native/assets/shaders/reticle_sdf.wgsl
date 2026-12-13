#import bevy_ui::ui_vertex_output::UiVertexOutput

// Unified Center-Screen GPU SDF Reticle + Animated Double-Tick Hitmarker + Radial Reload Arc
// Strictly 16-byte aligned (6 x vec4<f32> = 96 bytes).
// Attach PickingBehavior::IGNORE on the centered MaterialNode!
struct ReticleSdfUniform {
    reticle_color: vec4<f32>,
    hitmarker_color: vec4<f32>,
    reload_color: vec4<f32>,
    // x = gap_px (6..26), y = tick_len_px (8..13), z = reticle_alpha (fades on ADS),
    // w = weapon_style (0 = 4-tick rifle/SMG/pistol, 1 = shotgun spread arcs, 2 = raygun chevron, 3 = ADS dot)
    reticle_params: vec4<f32>,
    // x = hm_alpha (0..1), y = hm_scale (1.0..1.38), z = hm_double_tick (0 or 1 for headshot kill), w = unused
    hitmarker_params: vec4<f32>,
    // x = reload_progress (0..1, <=0 hidden), y = tactical_notch (0.75), z = time_sec, w = opacity_mult
    reload_params: vec4<f32>,
};

@group(1) @binding(0)
var<uniform> u: ReticleSdfUniform;

const PI: f32 = 3.14159265;
const TWO_PI: f32 = 6.28318530;

fn sd_segment(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
    return length(pa - ba * h);
}

@fragment
fn fragment(in: UiVertexOutput) -> @location(0) vec4<f32> {
    let sz = max(in.size, vec2<f32>(4.0, 4.0));
    let p = in.uv * sz - sz * 0.5;
    let r = length(p);

    let gap = max(u.reticle_params.x, 3.0);
    let tick_len = max(u.reticle_params.y, 4.0);
    let ret_alpha = clamp(u.reticle_params.z, 0.0, 1.0);
    let style = u.reticle_params.w;

    let hm_alpha = clamp(u.hitmarker_params.x, 0.0, 1.0);
    let hm_scale = max(u.hitmarker_params.y, 0.8);
    let hm_double = u.hitmarker_params.z;

    let rel_prog = clamp(u.reload_params.x, 0.0, 1.0);
    let rel_notch = clamp(u.reload_params.y, 0.05, 0.95);
    let opacity_mult = clamp(u.reload_params.w, 0.0, 1.0);

    // -------------------------------------------------------------------------
    // 1. Dynamic Weapon-Class Reticle SDF (in physical pixels)
    // -------------------------------------------------------------------------
    var d_ret = 999.0;
    if ret_alpha > 0.004 {
        // Crisp 1.45px center precision dot (shared across all classes)
        let d_dot = r - 1.45;
        d_ret = d_dot;

        if style < 0.5 {
            // Style 0: CoD Tactical 4-Tick Crosshair (Rifles / SMGs / M1911)
            let q = abs(p);
            let d_h = sd_segment(q, vec2<f32>(gap, 0.0), vec2<f32>(gap + tick_len, 0.0)) - 0.95;
            let d_v = sd_segment(q, vec2<f32>(0.0, gap), vec2<f32>(0.0, gap + tick_len)) - 0.95;
            d_ret = min(d_dot, min(d_h, d_v));
        } else if style < 1.5 {
            // Style 1: Stakeout Shotgun Curved 4-Quadrant Pellet Spread Brackets
            let rad = clamp(gap * 1.45, 11.0, min(sz.x, sz.y) * 0.40);
            let q = abs(p);
            let ang_q = atan2(q.y, q.x); // 0..PI/2 in first quadrant
            let ang_mid = 0.78539816;    // 45 deg center of each quadrant arc
            let half_arc = 0.36;         // ~41 deg per bracket
            let clamped_ang = clamp(ang_q, ang_mid - half_arc, ang_mid + half_arc);
            let arc_pt = vec2<f32>(cos(clamped_ang), sin(clamped_ang)) * rad;
            let d_arc = length(q - arc_pt) - 1.15;
            d_ret = min(d_dot, d_arc);
        } else if style < 2.5 {
            // Style 2: Raygun Energy Inverted Chevron + Twin Side Range Ticks
            let qx = abs(p.x);
            let d_chev = sd_segment(vec2<f32>(qx, p.y), vec2<f32>(0.0, gap * 0.55), vec2<f32>(tick_len * 0.95, gap * 0.55 + tick_len * 0.65)) - 1.0;
            let d_side = sd_segment(vec2<f32>(qx, abs(p.y)), vec2<f32>(gap * 1.2, 0.0), vec2<f32>(gap * 1.2 + 5.5, 0.0)) - 0.9;
            d_ret = min(d_dot, min(d_chev, d_side));
        }
        // Style 3: Minimal ADS micro-dot (keeps d_dot only)
    }

    // -------------------------------------------------------------------------
    // 2. Animated 45-deg Diagonal SDF Hitmarker + Double-Tick Headshot Kill X
    // -------------------------------------------------------------------------
    var d_hm = 999.0;
    if hm_alpha > 0.004 {
        // Rotate by 45 deg so diagonal X aligns cleanly with axes, then mirror into +X/+Y
        let p45 = abs(vec2<f32>(p.x + p.y, p.y - p.x) * 0.70710678);
        let in_r = 5.5 * hm_scale;
        let out_r = 14.5 * hm_scale;
        let d_x1 = sd_segment(p45, vec2<f32>(in_r, 0.0), vec2<f32>(out_r, 0.0)) - 1.05;
        let d_x2 = sd_segment(p45, vec2<f32>(0.0, in_r), vec2<f32>(0.0, out_r)) - 1.05;
        d_hm = min(d_x1, d_x2);

        if hm_double > 0.5 {
            // Outer double-tick crimson headshot kill confirmation brackets
            let in2 = 18.0 * hm_scale;
            let out2 = 23.0 * hm_scale;
            let d_o1 = sd_segment(p45, vec2<f32>(in2, 0.0), vec2<f32>(out2, 0.0)) - 1.0;
            let d_o2 = sd_segment(p45, vec2<f32>(0.0, in2), vec2<f32>(0.0, out2)) - 1.0;
            d_hm = min(d_hm, min(d_o1, d_o2));
        }
    }

    // -------------------------------------------------------------------------
    // 3. Radial Reload Progress Ring (around crosshair, w/ 75% tactical notch)
    // -------------------------------------------------------------------------
    var rel_col_acc = vec3<f32>(0.0);
    var rel_a_acc = 0.0;
    if rel_prog > 0.002 {
        let ring_r = min(sz.x, sz.y) * 0.31;
        let ring_d = abs(r - ring_r) - 1.25;
        let track_mask = 1.0 - smoothstep(-0.7, 0.7, ring_d);
        let halo_mask = 1.0 - smoothstep(0.0, 2.0, ring_d);

        // Clockwise angle [0..1] starting at 12 o'clock (top = -Y)
        let cw_frac = fract(atan2(p.x, -p.y) / TWO_PI);
        let arc_fill = select(
            1.0 - smoothstep(rel_prog - 0.008, rel_prog + 0.004, cw_frac),
            1.0,
            rel_prog >= 0.995,
        );

        // Tactical reload completion notch (marks when magazine is seated)
        let notch_ang = rel_notch * TWO_PI;
        let notch_dir = vec2<f32>(sin(notch_ang), -cos(notch_ang));
        let d_notch = sd_segment(p, notch_dir * (ring_r - 3.6), notch_dir * (ring_r + 3.6)) - 0.85;
        let notch_mask = 1.0 - smoothstep(-0.6, 0.6, d_notch);

        // Soft obsidian halo + dark track + glowing progress arc + amber tactical notch
        let base_dark = vec3<f32>(0.015, 0.022, 0.032);
        let past_tactical = step(rel_notch, rel_prog);
        let active_rgb = mix(u.reload_color.rgb, vec3<f32>(0.98, 0.74, 0.16), past_tactical * 0.65);

        rel_a_acc = clamp(halo_mask * 0.42 + track_mask * (0.32 + arc_fill * 0.65) + notch_mask * 0.90, 0.0, 0.96);
        rel_col_acc = mix(base_dark, active_rgb, clamp(track_mask * arc_fill + notch_mask * 0.25, 0.0, 1.0));
        rel_col_acc = mix(rel_col_acc, vec3<f32>(0.98, 0.78, 0.22), notch_mask);
    }

    // -------------------------------------------------------------------------
    // 4. Composite Layers with Crisp Obsidian Contrast Halo (Readable on Reactor!)
    // -------------------------------------------------------------------------
    var out_col = vec3<f32>(0.0);
    var out_a = 0.0;

    // Layer A: Reload Ring
    if rel_a_acc > 0.002 {
        out_col = rel_col_acc;
        out_a = rel_a_acc;
    }

    // Layer B: Reticle (Obsidian halo first, then bright foreground stroke)
    if ret_alpha > 0.004 {
        let ret_halo = (1.0 - smoothstep(0.0, 1.85, d_ret)) * 0.74 * ret_alpha;
        let ret_fg = (1.0 - smoothstep(-0.65, 0.65, d_ret)) * ret_alpha;

        let dark_halo_rgb = vec3<f32>(0.010, 0.014, 0.022);
        out_col = mix(out_col, dark_halo_rgb, ret_halo);
        out_a = max(out_a, ret_halo);

        out_col = mix(out_col, u.reticle_color.rgb, ret_fg);
        out_a = max(out_a, ret_fg);
    }

    // Layer C: Hitmarker on top (Dark outline + crisp white/crimson X + headshot bloom)
    if hm_alpha > 0.004 {
        let hm_halo = (1.0 - smoothstep(0.0, 1.9, d_hm)) * 0.78 * hm_alpha;
        let hm_fg = (1.0 - smoothstep(-0.65, 0.65, d_hm)) * hm_alpha;
        let hm_glow = exp(-max(d_hm, 0.0) * 0.35) * 0.35 * hm_alpha * hm_double;

        out_col = mix(out_col, vec3<f32>(0.012, 0.010, 0.014), hm_halo);
        out_a = max(out_a, hm_halo);

        out_col = mix(out_col, u.hitmarker_color.rgb * (1.1 + hm_double * 0.25), clamp(hm_fg + hm_glow, 0.0, 1.0));
        out_a = max(out_a, clamp(hm_fg + hm_glow * 0.65, 0.0, 1.0));
    }

    out_a *= opacity_mult;
    if out_a <= 0.003 {
        discard;
    }
    return vec4<f32>(out_col, clamp(out_a, 0.0, 0.98));
}
