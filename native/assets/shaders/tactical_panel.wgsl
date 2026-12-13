#import bevy_ui::ui_vertex_output::UiVertexOutput

// 64-byte uniform layout (4 x vec4<f32>) — M4 modular native/src/hud/materials.rs
struct TacticalPanelUniform {
    bg_color: vec4<f32>,
    accent_color: vec4<f32>,
    // x = time_sec, y = chamfer_px, z = hover_boost (0..1),
    // w = style (0=primary_cta, 1=secondary_cta, 2=hud_plate, 3=prompt_or_modal)
    params: vec4<f32>,
    // x = progress_fill_01 (integrated hold-to-revive/interact rail), y = alert_pulse_01, z = opacity_mult, w = unused
    extra: vec4<f32>,
};

@group(1) @binding(0)
var<uniform> mat: TacticalPanelUniform;

// Exact 45-degree chamfered military box (top-right & bottom-left bevels)
fn sd_chamfer_box(p: vec2<f32>, half_sz: vec2<f32>, chamfer: f32) -> f32 {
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

    let time = mat.params.x;
    let chamfer = min(mat.params.y, min(sz.x, sz.y) * 0.34);
    let hover = clamp(mat.params.z, 0.0, 1.0);
    let style = mat.params.w;

    let prog_fill = clamp(mat.extra.x, 0.0, 1.0);
    let alert_pulse = clamp(mat.extra.y, 0.0, 1.0);
    let opacity_mult = clamp(mat.extra.z, 0.0, 1.0);

    let dist = sd_chamfer_box(p, half_sz - vec2<f32>(0.75, 0.75), chamfer);
    let alpha_mask = 1.0 - smoothstep(-0.75, 0.75, dist);
    if alpha_mask <= 0.002 || opacity_mult <= 0.002 {
        discard;
    }

    // Deep smoked-obsidian glass depth gradient (zero grey washout over bright Reactor bloom)
    let center_d = length((in.uv - vec2<f32>(0.5, 0.5)) * vec2<f32>(1.0, 1.2));
    let interior_shade = 0.76 + 0.24 * clamp(1.0 - center_d * 0.68, 0.0, 1.0);
    let top_sheen = 1.0 + 0.14 * (1.0 - smoothstep(0.0, 0.45, in.uv.y));
    let diag_hatch = 0.975 + 0.025 * step(0.88, fract((px.x + px.y) * 0.095));

    // Refined diagonal specular sweep on primary CTA & hovered cards
    let is_primary = step(style, 0.5);
    let sweep_cycle = fract(time * 0.16);
    let sweep_coord = (in.uv.x * 0.72 + in.uv.y * 0.28) - (sweep_cycle * 1.8 - 0.4);
    let sweep_energy = exp(-sweep_coord * sweep_coord * 36.0) * (is_primary * 0.065 + hover * 0.16);

    // Alert heartbeat wash (e.g. Warden Phase III / downed bleedout / prompt active)
    let pulse_wave = (0.5 + 0.5 * sin(time * 6.5)) * alert_pulse;

    var col = mat.bg_color.rgb * interior_shade * top_sheen * diag_hatch;
    let left_wash = exp(-in.uv.x * 4.2) * (0.05 + is_primary * 0.06 + hover * 0.17 + pulse_wave * 0.08);
    col += mat.accent_color.rgb * (left_wash + sweep_energy);

    // Optional integrated bottom hold-progress rail (e.g. [F] Revive / Relay hold)
    if prog_fill > 0.002 {
        let bar_h = 3.5;
        let in_bar_y = 1.0 - smoothstep(bar_h - 0.6, bar_h + 0.6, sz.y - px.y);
        let in_bar_x = 1.0 - smoothstep(prog_fill - 0.006, prog_fill + 0.006, in.uv.x);
        col = mix(col, mat.accent_color.rgb * 1.28, in_bar_y * in_bar_x * 0.95);
    }

    // Crisp 1.15px brushed-gunmetal outer chamfer rim
    let outer_rim = (1.0 - smoothstep(0.0, 1.25, abs(dist + 0.55))) * (0.36 + hover * 0.48 + pulse_wave * 0.20);
    let rim_tint = mix(vec3<f32>(0.50, 0.58, 0.68), mat.accent_color.rgb, 0.44 + hover * 0.44);
    col = mix(col, rim_tint, outer_rim);

    // Subtle inset micro-bevel hairline 4px inside border
    let inner_hair = (1.0 - smoothstep(0.0, 1.0, abs(dist + 4.0))) * (0.055 + hover * 0.085);
    col += vec3<f32>(0.70, 0.78, 0.88) * inner_hair;

    // Signature left tactical rail + top-left precision bracket
    let rail_w = select(3.0, 4.2, style < 0.5);
    let left_rail = (1.0 - smoothstep(rail_w - 0.6, rail_w + 0.6, px.x)) * (0.90 + hover * 0.20);
    let top_len = select(min(sz.x * 0.28, 64.0), sz.x - chamfer - 6.0, style < 0.5);
    let top_rail = (1.0 - smoothstep(1.4, 2.4, px.y)) * (1.0 - smoothstep(top_len - 2.0, top_len, px.x));
    let accent_rail = clamp(max(left_rail, top_rail * (0.72 + hover * 0.35)), 0.0, 1.0);
    col = mix(col, mat.accent_color.rgb * (1.12 + hover * 0.38), accent_rail);

    // Precision bottom-right micro-registration corner bracket
    let br_x = sz.x - px.x;
    let br_y = sz.y - px.y;
    let br_tick_h = (1.0 - smoothstep(1.2, 2.2, br_y)) * (1.0 - smoothstep(10.0, 12.0, br_x));
    let br_tick_v = (1.0 - smoothstep(1.2, 2.2, br_x)) * (1.0 - smoothstep(10.0, 12.0, br_y));
    let br_bracket = max(br_tick_h, br_tick_v) * (0.34 + hover * 0.46);
    col = mix(col, mat.accent_color.rgb * 1.15, br_bracket);

    // Top-right chamfer diagonal edge accent gleam
    let tr_dist = abs(((p.x - p.y) - (half_sz.x + half_sz.y - chamfer)) * 0.70710678);
    let tr_gleam = (1.0 - smoothstep(0.0, 2.0, tr_dist)) * step(0.0, p.x) * step(p.y, 0.0);
    col += mat.accent_color.rgb * tr_gleam * (0.48 + hover * 0.45);

    let out_a = clamp(mat.bg_color.a + hover * 0.08 + accent_rail * 0.14 + outer_rim * 0.12, 0.0, 0.97)
        * alpha_mask
        * opacity_mult;
    return vec4<f32>(col, out_a);
}
