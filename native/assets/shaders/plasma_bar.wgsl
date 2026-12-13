#import bevy_ui::ui_vertex_output::UiVertexOutput

// 80-byte uniform layout (5 x vec4<f32>) — M4 Ghost-Trail Health, Boss & Field Upgrade Plasma Bar
struct PlasmaBarUniform {
    fill_color: vec4<f32>,
    bg_color: vec4<f32>,
    ghost_color: vec4<f32>,
    // x = time_sec, y = fill_ratio (0..1), z = ghost_ratio (0..1, >= fill_ratio), w = chamfer_px
    params: vec4<f32>,
    // x = segment_count (0 or 10), y = phase_ticks_flag (1.0 = bold 33%/66% Boss dividers),
    // z = pulse_intensity (0..1 for low-HP / ready / Phase III overdrive), w = opacity_mult
    style: vec4<f32>,
};

@group(1) @binding(0)
var<uniform> bar: PlasmaBarUniform;

fn sd_chamfer_bar(p: vec2<f32>, half_sz: vec2<f32>, chamfer: f32) -> f32 {
    let d_box = max(abs(p.x) - half_sz.x, abs(p.y) - half_sz.y);
    let inv_sqrt2 = 0.70710678;
    let d_tr = ((p.x - p.y) - (half_sz.x + half_sz.y - chamfer)) * inv_sqrt2;
    let d_bl = ((-p.x + p.y) - (half_sz.x + half_sz.y - chamfer)) * inv_sqrt2;
    return max(d_box, max(d_tr, d_bl));
}

@fragment
fn fragment(in: UiVertexOutput) -> @location(0) vec4<f32> {
    let sz = max(in.size, vec2<f32>(2.0, 2.0));
    let px = in.uv * sz;
    let p = px - sz * 0.5;
    let half_sz = sz * 0.5;

    let time = bar.params.x;
    let fill = clamp(bar.params.y, 0.0, 1.0);
    let ghost = clamp(max(bar.params.z, fill), 0.0, 1.0);
    let chamfer = min(bar.params.w, min(sz.x, sz.y) * 0.45);

    let segs = bar.style.x;
    let phase_ticks = bar.style.y;
    let pulse_int = clamp(bar.style.z, 0.0, 1.0);
    let opacity_mult = clamp(bar.style.w, 0.0, 1.0);

    let dist = sd_chamfer_bar(p, half_sz - vec2<f32>(0.5, 0.5), chamfer);
    let mask = 1.0 - smoothstep(-0.65, 0.65, dist);
    if mask <= 0.002 || opacity_mult <= 0.002 {
        discard;
    }

    // Sleek 18-degree slanted leading edge
    let slant_uv = in.uv.x + (in.uv.y - 0.5) * (sz.y / max(sz.x, 1.0)) * 0.78;
    let aa_uv = 1.25 / max(sz.x, 8.0);
    let is_filled = 1.0 - smoothstep(fill - aa_uv, fill + aa_uv, slant_uv);
    let is_ghost_zone = (1.0 - smoothstep(ghost - aa_uv, ghost + aa_uv, slant_uv)) * (1.0 - is_filled);

    // Optional clean tactical segment notches (e.g. 10 notches on Boss HP bar)
    var notch = 1.0;
    if segs >= 2.0 {
        let cell = fract(in.uv.x * segs);
        let gap_w = 1.6 / max(sz.x / segs, 4.0);
        notch = smoothstep(0.0, gap_w, cell) * (1.0 - smoothstep(1.0 - gap_w, 1.0, cell));
    }

    // Recessed obsidian track base
    let track_depth = 0.72 + 0.28 * abs(in.uv.y - 0.5) * 2.0;
    let track_col = bar.bg_color.rgb * track_depth;

    // Flowing internal plasma energy + brushed specular highlight + hot leading edge + overdrive pulse
    let wave = 0.90 + 0.14 * sin((in.uv.x * 18.0 - time * 4.4) + in.uv.y * 2.2);
    let sy = (in.uv.y - 0.26) * 4.5;
    let top_spec = 1.0 + 0.28 * exp(-sy * sy);
    let tip_dist = abs(slant_uv - fill);
    let hot_tip = exp(-tip_dist * tip_dist * 2200.0) * step(0.015, fill) * step(fill, 0.996);
    let pulse_glow = pulse_int * (0.10 + 0.14 * sin(time * 7.5));

    let filled_col = bar.fill_color.rgb * wave * top_spec + vec3<f32>(0.68, 0.72, 0.78) * (hot_tip + pulse_glow);
    let ghost_col = bar.ghost_color.rgb * (0.85 + 0.15 * sin(time * 12.0));

    var col = mix(track_col, ghost_col, is_ghost_zone * notch * 0.88);
    col = mix(col, filled_col, is_filled * notch);

    // Bold Phase II (66.7%) & Phase III (33.3%) threshold dividers on Warden Boss Bar
    var phase_tick = 0.0;
    if phase_ticks > 0.5 {
        let px_w = 1.4 / max(sz.x, 16.0);
        let t1 = 1.0 - smoothstep(px_w * 0.5, px_w * 1.5, abs(in.uv.x - 0.333333));
        let t2 = 1.0 - smoothstep(px_w * 0.5, px_w * 1.5, abs(in.uv.x - 0.666667));
        phase_tick = max(t1, t2);
        col = mix(col, vec3<f32>(0.98, 0.90, 0.80), phase_tick * 0.90);
    }

    // Crisp 1px outer metallic rim
    let rim = 1.0 - smoothstep(0.0, 1.15, abs(dist + 0.45));
    col = mix(col, mix(vec3<f32>(0.50, 0.58, 0.68), bar.fill_color.rgb, 0.42), rim * 0.58);

    let fill_or_ghost = clamp(max(is_filled, is_ghost_zone * 0.90) * notch, 0.0, 1.0);
    let base_a = mix(max(bar.bg_color.a, 0.84), bar.fill_color.a, fill_or_ghost);
    let out_a = clamp(base_a + rim * 0.16 + phase_tick * 0.25, 0.0, 0.98) * mask * opacity_mult;
    return vec4<f32>(col, out_a);
}
