#import bevy_ui::ui_vertex_output::UiVertexOutput

// Infinite-DPI GPU SDF Vector Icon Atlas (ZERO missing Unicode glyphs!)
// Strictly 16-byte aligned (4 x vec4<f32> = 64 bytes).
//
// icon_id catalogue (params.x):
//   0  = PerkJuggernog    (Hex badge + Armored Shield + Cross)
//   1  = PerkSpeedCola    (Hex badge + Twin Speed Chevrons + Mag)
//   2  = PerkDoubleTap    (Hex badge + Twin Ballistic Cartridges)
//   3  = PerkStaminUp     (Hex badge + Kinetic Sprint Bolt)
//   10 = ObjDiamond       (45-deg Chamfered Objective Diamond)
//   11 = PowerBolt        (High-Voltage Lightning Bolt)
//   12 = RelayBeacon      (Signal Emitter + Concentric Arcs)
//   13 = WardenSkull      (Armored Reactor Threat Skull / Headshot Crit)
//   14 = PackAPunchStar   (4-Point Aether Star + Corner Brackets)
//   15 = ReviveCross      (Medical Cross + Bleedout Progress Ring in extra.z)
//   16 = OffscreenArrow   (Rotated Barbed Directional Edge Arrow by params.y)
//   17 = ElevChevron      (Rotated Floor Elevation Chevron: 0=Up, PI=Down)
//   20 = WpnPistol        (M1911 Silhouette)
//   21 = WpnRifle         (M14 / STG-44 / Galil Silhouette)
//   22 = WpnSmg           (MP40 / AK-74u Silhouette)
//   23 = WpnShotgun       (Stakeout Silhouette)
//   24 = WpnRaygun        (Raygun Silhouette)
//   30 = FieldAetherShroud
//   31 = FieldHealingAura
//   32 = FieldRingOfFire
//   33 = FieldEnergyMine
//   34 = PapTierPips      (3 Diamond Crystals lit up to extra.y = 0..3)
struct SdfIconUniform {
    primary_color: vec4<f32>,
    secondary_color: vec4<f32>,
    // x = icon_id, y = angle_rad, z = pulse_01, w = active_state (0=dim, 1=active, 2=alert)
    params: vec4<f32>,
    // x = time_sec, y = pap_tier (0..3), z = fill_ratio_01 (bleedout ring), w = opacity_mult
    extra: vec4<f32>,
};

@group(1) @binding(0)
var<uniform> u: SdfIconUniform;

const PI: f32 = 3.14159265;
const TWO_PI: f32 = 6.28318530;

fn rot2(p: vec2<f32>, a: f32) -> vec2<f32> {
    let c = cos(a);
    let s = sin(a);
    return vec2<f32>(p.x * c - p.y * s, p.x * s + p.y * c);
}

fn sd_box(p: vec2<f32>, b: vec2<f32>) -> f32 {
    let d = abs(p) - b;
    return length(max(d, vec2<f32>(0.0))) + min(max(d.x, d.y), 0.0);
}

fn sd_segment(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
    return length(pa - ba * h);
}

fn sd_octagon_badge(p: vec2<f32>, r: f32, cut: f32) -> f32 {
    let q = abs(p);
    let d_sq = max(q.x - r, q.y - r);
    let d_diag = (q.x + q.y - (r * 2.0 - cut)) * 0.70710678;
    return max(d_sq, d_diag);
}

fn sd_diamond(p: vec2<f32>, r: f32) -> f32 {
    return (abs(p.x) + abs(p.y) - r) * 0.70710678;
}

fn sd_cross(p: vec2<f32>, arm_len: f32, arm_w: f32) -> f32 {
    return min(
        sd_box(p, vec2<f32>(arm_len, arm_w)),
        sd_box(p, vec2<f32>(arm_w, arm_len)),
    );
}

// Lightning bolt (centered around origin, height ~1.2)
fn sd_bolt(p: vec2<f32>, scale: f32) -> f32 {
    let q = p / max(scale, 0.01);
    let s1 = sd_segment(q, vec2<f32>(0.16, -0.58), vec2<f32>(-0.24, 0.02)) - 0.11;
    let s2 = sd_segment(q, vec2<f32>(-0.24, 0.02), vec2<f32>(0.22, 0.02)) - 0.10;
    let s3 = sd_segment(q, vec2<f32>(0.22, 0.02), vec2<f32>(-0.18, 0.60)) - 0.11;
    return min(s1, min(s2, s3)) * scale;
}

// Armored Tactical Skull / Lazarus Threat Visor Emblem
fn sd_warden_skull(p: vec2<f32>) -> f32 {
    // Cranium dome + beveled jawplate
    let dome = length(vec2<f32>(p.x * 1.05, (p.y + 0.14) * 1.10)) - 0.56;
    let jaw = sd_box(p - vec2<f32>(0.0, 0.34), vec2<f32>(0.30, 0.24));
    let cheek = (abs(p.x) + (p.y - 0.06) * 0.72 - 0.58) * 0.75;
    let body = min(max(dome, cheek), jaw);
    // Cut out menacing angled visor eye sockets + nasal slit
    let ex = abs(p.x) - 0.21;
    let ey = p.y + 0.06 - ex * 0.22;
    let eye = sd_box(vec2<f32>(ex, ey), vec2<f32>(0.125, 0.075));
    let nose = sd_segment(p, vec2<f32>(0.0, 0.06), vec2<f32>(0.0, 0.20)) - 0.045;
    // Cut vertical respirator teeth slots along jaw
    let teeth_x = abs(abs(p.x) - 0.10);
    let teeth = max(teeth_x - 0.025, abs(p.y - 0.44) - 0.11);
    let cutouts = min(eye, min(nose, teeth));
    return max(body, -cutouts);
}

// Weapon class vector silhouettes (drawn in wide aspect space: y in [-1, 1], x in [-aspect, aspect])
fn sd_weapon_silhouette(p: vec2<f32>, id: i32) -> f32 {
    if id == 20 {
        // M1911 Pistol: slide + muzzle + angled grip + trigger guard
        let slide = sd_box(p - vec2<f32>(0.05, -0.22), vec2<f32>(0.68, 0.17));
        let grip = sd_segment(p, vec2<f32>(-0.36, -0.05), vec2<f32>(-0.52, 0.55)) - 0.14;
        let guard = sd_box(p - vec2<f32>(-0.04, 0.10), vec2<f32>(0.18, 0.13));
        let guard_in = sd_box(p - vec2<f32>(-0.04, 0.10), vec2<f32>(0.11, 0.07));
        return min(min(slide, grip), max(guard, -guard_in));
    } else if id == 21 {
        // Rifle (M14 / STG-44 / Galil): stock + receiver + optic + curved mag + long barrel
        let stock = sd_segment(p, vec2<f32>(-1.55, 0.14), vec2<f32>(-0.68, -0.02)) - 0.16;
        let recv = sd_box(p - vec2<f32>(-0.10, -0.08), vec2<f32>(0.62, 0.16));
        let handguard = sd_box(p - vec2<f32>(0.78, -0.10), vec2<f32>(0.42, 0.12));
        let barrel = sd_box(p - vec2<f32>(1.45, -0.14), vec2<f32>(0.42, 0.055));
        let sight = sd_box(p - vec2<f32>(-0.14, -0.32), vec2<f32>(0.22, 0.085));
        let grip = sd_segment(p, vec2<f32>(-0.46, 0.08), vec2<f32>(-0.58, 0.48)) - 0.095;
        let mag = sd_segment(p, vec2<f32>(0.18, 0.10), vec2<f32>(0.32, 0.56)) - 0.105;
        return min(min(min(stock, recv), min(handguard, barrel)), min(sight, min(grip, mag)));
    } else if id == 22 {
        // SMG (MP40 / AK-74u): compact stock + receiver + forward vertical mag + short barrel
        let stock = sd_segment(p, vec2<f32>(-1.28, 0.06), vec2<f32>(-0.56, -0.04)) - 0.10;
        let recv = sd_box(p - vec2<f32>(0.02, -0.10), vec2<f32>(0.58, 0.16));
        let barrel = sd_box(p - vec2<f32>(0.88, -0.12), vec2<f32>(0.42, 0.065));
        let grip = sd_segment(p, vec2<f32>(-0.36, 0.08), vec2<f32>(-0.46, 0.48)) - 0.095;
        let mag = sd_segment(p, vec2<f32>(0.36, 0.06), vec2<f32>(0.44, 0.62)) - 0.085;
        return min(min(stock, recv), min(barrel, min(grip, mag)));
    } else if id == 23 {
        // Stakeout Shotgun: sloped stock + receiver + long top barrel + lower mag tube + pump forend
        let stock = sd_segment(p, vec2<f32>(-1.55, 0.24), vec2<f32>(-0.62, -0.02)) - 0.15;
        let recv = sd_box(p - vec2<f32>(-0.16, -0.06), vec2<f32>(0.50, 0.145));
        let barrel = sd_box(p - vec2<f32>(0.95, -0.15), vec2<f32>(0.76, 0.065));
        let tube = sd_box(p - vec2<f32>(0.76, 0.01), vec2<f32>(0.54, 0.055));
        let pump = sd_box(p - vec2<f32>(0.78, 0.04), vec2<f32>(0.28, 0.10));
        return min(min(stock, recv), min(barrel, min(tube, pump)));
    } else {
        // Raygun: iconic tapered emitter + 3 cooling fins + rear dome + angled grip
        let body = sd_segment(p, vec2<f32>(-0.55, -0.14), vec2<f32>(0.75, -0.14)) - 0.16;
        let dome = length(p - vec2<f32>(-0.58, -0.14)) - 0.24;
        let fin1 = sd_box(p - vec2<f32>(0.12, -0.14), vec2<f32>(0.055, 0.30));
        let fin2 = sd_box(p - vec2<f32>(0.36, -0.14), vec2<f32>(0.055, 0.26));
        let fin3 = sd_box(p - vec2<f32>(0.60, -0.14), vec2<f32>(0.055, 0.22));
        let tip = length(p - vec2<f32>(0.88, -0.14)) - 0.10;
        let grip = sd_segment(p, vec2<f32>(-0.42, 0.08), vec2<f32>(-0.62, 0.56)) - 0.13;
        return min(min(min(body, dome), min(fin1, fin2)), min(fin3, min(tip, grip)));
    }
}

@fragment
fn fragment(in: UiVertexOutput) -> @location(0) vec4<f32> {
    let sz = max(in.size, vec2<f32>(4.0, 4.0));
    let min_s = min(sz.x, sz.y);
    let p = (in.uv - vec2<f32>(0.5, 0.5)) * 2.0 * (sz / min_s);
    let aa = 2.2 / min_s;

    let id = i32(round(u.params.x));
    let angle = u.params.y;
    let pulse = clamp(u.params.z, 0.0, 1.0);
    let active_state = u.params.w;
    let time = u.extra.x;
    let pap_tier = u.extra.y;
    let fill_ratio = clamp(u.extra.z, 0.0, 1.0);
    let opacity_mult = clamp(u.extra.w, 0.0, 1.0);

    // -------------------------------------------------------------------------
    // GROUP A: Perk Badges (id 0..3) — Enamel Chamfered Badge + Inner Glyph
    // -------------------------------------------------------------------------
    if id >= 0 && id <= 3 {
        let d_badge = sd_octagon_badge(p, 0.84, 0.38);
        let badge_mask = 1.0 - smoothstep(-aa, aa, d_badge);
        let rim = 1.0 - smoothstep(0.0, aa * 2.2, abs(d_badge + 0.04));

        // Expanding purchase-pulse halo outside badge
        let pulse_r = 0.84 + (1.0 - pulse) * 0.18;
        let pulse_ring = (1.0 - smoothstep(0.0, aa * 2.5, abs(sd_octagon_badge(p, pulse_r, 0.38)))) * pulse;

        if badge_mask <= 0.002 && pulse_ring <= 0.002 {
            discard;
        }

        var d_glyph = 999.0;
        if id == 0 {
            // JUGGERNOG: Armored Tactical Shield + Medical Cross Cutout
            let sh_bot = (abs(p.x) * 1.15 + (p.y - 0.06) * 0.92 - 0.52) * 0.72;
            let shield = max(abs(p.x) - 0.42, max(-p.y - 0.44, max(p.y - 0.54, sh_bot)));
            let cross = sd_cross(p - vec2<f32>(0.0, -0.02), 0.24, 0.08);
            d_glyph = max(shield, -cross);
        } else if id == 1 {
            // SPEED COLA: Twin Sharp Forward Chevrons (>>) + Magazine Bar
            let c1 = min(
                sd_segment(p, vec2<f32>(-0.34, -0.34), vec2<f32>(-0.02, 0.0)),
                sd_segment(p, vec2<f32>(-0.02, 0.0), vec2<f32>(-0.34, 0.34)),
            ) - 0.085;
            let c2 = min(
                sd_segment(p, vec2<f32>(0.04, -0.34), vec2<f32>(0.36, 0.0)),
                sd_segment(p, vec2<f32>(0.36, 0.0), vec2<f32>(0.04, 0.34)),
            ) - 0.085;
            d_glyph = min(c1, c2);
        } else if id == 2 {
            // DOUBLE TAP II: Twin Parallel Pointed Ballistic Rounds
            let qx = abs(p.x) - 0.20;
            let casing = sd_box(vec2<f32>(qx, p.y - 0.14), vec2<f32>(0.11, 0.28));
            let tip = (abs(qx) * 1.80 + (-p.y - 0.44) * 0.66) * 0.52;
            let head = max(tip, p.y + 0.14);
            let bullet = min(casing, head);
            let groove = sd_box(vec2<f32>(qx, p.y - 0.34), vec2<f32>(0.15, 0.03));
            d_glyph = max(bullet, -groove);
        } else {
            // STAMIN-UP: Kinetic Sprint Lightning Bolt
            d_glyph = sd_bolt(p, 0.85);
        }

        let glyph_mask = 1.0 - smoothstep(-aa, aa, d_glyph);
        let is_owned = step(0.5, active_state);

        // Obsidian smoked enamel background + vivid tinted glow when owned
        let bg_grad = 0.72 + 0.28 * (1.0 - in.uv.y);
        var col = u.secondary_color.rgb * bg_grad;
        col += u.primary_color.rgb * (0.14 + pulse * 0.45) * is_owned * (1.0 - length(p) * 0.55);

        let glyph_col = mix(vec3<f32>(0.34, 0.39, 0.46), mix(vec3<f32>(0.96, 0.98, 1.0), u.primary_color.rgb, 0.25), is_owned);
        col = mix(col, glyph_col * (1.0 + pulse * 0.45), glyph_mask);

        let rim_col = mix(vec3<f32>(0.26, 0.32, 0.40), u.primary_color.rgb * (1.15 + pulse * 0.4), is_owned);
        col = mix(col, rim_col, rim * 0.92);
        col += u.primary_color.rgb * pulse_ring * 1.25;

        let alpha_core = mix(0.28, 0.95, is_owned) * badge_mask;
        let out_a = clamp(max(alpha_core, pulse_ring * 0.85) * opacity_mult, 0.0, 0.98);
        return vec4<f32>(col, out_a);
    }

    // -------------------------------------------------------------------------
    // GROUP B: Pack-a-Punch Tier Pips (id == 34) — 3 Chamfered Aether Crystals
    // -------------------------------------------------------------------------
    if id == 34 {
        let pip_spacing = 0.78;
        let d0 = sd_diamond(p - vec2<f32>(-pip_spacing, 0.0), 0.46);
        let d1 = sd_diamond(p, 0.46);
        let d2 = sd_diamond(p - vec2<f32>(pip_spacing, 0.0), 0.46);

        let m0 = 1.0 - smoothstep(-aa, aa, d0);
        let m1 = 1.0 - smoothstep(-aa, aa, d1);
        let m2 = 1.0 - smoothstep(-aa, aa, d2);
        let r0 = 1.0 - smoothstep(0.0, aa * 2.0, abs(d0));
        let r1 = 1.0 - smoothstep(0.0, aa * 2.0, abs(d1));
        let r2 = 1.0 - smoothstep(0.0, aa * 2.0, abs(d2));

        let lit0 = step(0.5, pap_tier);
        let lit1 = step(1.5, pap_tier);
        let lit2 = step(2.5, pap_tier);
        let shimmer = 0.92 + 0.14 * sin(time * 5.2 + p.x * 2.5);

        let lit_fill = m0 * lit0 + m1 * lit1 + m2 * lit2;
        let unlit_rim = r0 * (1.0 - lit0) + r1 * (1.0 - lit1) + r2 * (1.0 - lit2);
        let total_a = clamp(lit_fill * 0.95 + unlit_rim * 0.48, 0.0, 1.0) * opacity_mult;
        if total_a <= 0.003 {
            discard;
        }
        let col = mix(u.secondary_color.rgb, u.primary_color.rgb * shimmer, clamp(lit_fill, 0.0, 1.0));
        return vec4<f32>(col, total_a);
    }

    // -------------------------------------------------------------------------
    // GROUP C: Weapon Silhouettes (id 20..24)
    // -------------------------------------------------------------------------
    if id >= 20 && id <= 24 {
        let d = sd_weapon_silhouette(p, id);
        let fg = 1.0 - smoothstep(-aa, aa, d);
        let halo = (1.0 - smoothstep(0.0, aa * 2.8, d)) * 0.65;
        if fg <= 0.002 && halo <= 0.002 {
            discard;
        }
        let bevel = 0.88 + 0.20 * (1.0 - in.uv.y);
        var col = mix(vec3<f32>(0.01, 0.015, 0.025), u.primary_color.rgb * bevel, fg);
        let out_a = clamp(max(halo, fg * 0.94) * opacity_mult, 0.0, 0.96);
        return vec4<f32>(col, out_a);
    }

    // -------------------------------------------------------------------------
    // GROUP D: Revive Cross + Bleedout Progress Ring (id == 15)
    // -------------------------------------------------------------------------
    if id == 15 {
        let d_cross = sd_cross(p, 0.42, 0.15);
        let ring_d = abs(length(p) - 0.78) - 0.085;
        let cw = fract(atan2(p.x, -p.y) / TWO_PI);
        let ring_fill = (1.0 - smoothstep(-aa, aa, ring_d)) * (1.0 - smoothstep(fill_ratio - 0.01, fill_ratio + 0.01, cw));
        let ring_track = (1.0 - smoothstep(-aa, aa, ring_d)) * 0.30;
        let cross_fg = 1.0 - smoothstep(-aa, aa, d_cross);
        let halo = (1.0 - smoothstep(0.0, aa * 2.6, min(d_cross, ring_d))) * 0.72;
        let beat = 0.88 + 0.18 * sin(time * 7.0);
        let fg = clamp(max(cross_fg, ring_fill), 0.0, 1.0);
        let out_a = clamp(max(halo, max(ring_track, fg * 0.96)) * opacity_mult, 0.0, 0.98);
        if out_a <= 0.003 {
            discard;
        }
        let col = mix(vec3<f32>(0.02, 0.01, 0.015), u.primary_color.rgb * beat, fg);
        return vec4<f32>(col, out_a);
    }

    // -------------------------------------------------------------------------
    // GROUP E: Single-Distance SDF Tactical Symbols (10..14, 16..17, 30..33)
    // -------------------------------------------------------------------------
    var d = 999.0;
    if id == 10 {
        // 45-deg Chamfered Objective Diamond (outer hollow frame + inner bright diamond)
        let d_out = abs(sd_diamond(p, 0.76)) - 0.11;
        let d_in = sd_diamond(p, 0.34);
        d = min(d_out, d_in);
    } else if id == 11 {
        // Power Lightning Bolt
        d = sd_bolt(p, 1.25);
    } else if id == 12 {
        // Relay Beacon (emitter dot + 2 signal arcs + base stem)
        let dot_d = length(p - vec2<f32>(0.0, 0.10)) - 0.15;
        let stem = sd_segment(p, vec2<f32>(0.0, 0.22), vec2<f32>(0.0, 0.74)) - 0.075;
        let q = p - vec2<f32>(0.0, 0.10);
        let qr = length(q);
        let a1 = max(abs(qr - 0.44) - 0.065, q.y - 0.12);
        let a2 = max(abs(qr - 0.72) - 0.065, q.y - 0.12);
        d = min(min(dot_d, stem), min(a1, a2));
    } else if id == 13 {
        // Warden Threat Skull / Headshot Crit Skull
        d = sd_warden_skull(p);
    } else if id == 14 {
        // Pack-a-Punch 4-Point Aether Star + Corner Brackets
        let q = abs(p);
        let star = min(
            (q.x * 1.6 + q.y * 0.42 - 0.74) * 0.60,
            (q.y * 1.6 + q.x * 0.42 - 0.74) * 0.60,
        );
        let star_clean = max(star, max(q.x - 0.78, q.y - 0.78));
        let brk = max(abs(max(q.x, q.y) - 0.80) - 0.06, min(q.x, q.y) - 0.42);
        d = min(star_clean, brk);
    } else if id == 16 {
        // Off-screen Directional Barbed Arrow (angle = 0 points UP = -Y)
        let pr = rot2(p, -angle);
        let l_wing = sd_segment(pr, vec2<f32>(0.0, -0.70), vec2<f32>(-0.56, 0.48)) - 0.12;
        let r_wing = sd_segment(pr, vec2<f32>(0.0, -0.70), vec2<f32>(0.56, 0.48)) - 0.12;
        let notch = sd_segment(pr, vec2<f32>(-0.36, 0.24), vec2<f32>(0.0, 0.05)) - 0.09;
        let notch2 = sd_segment(pr, vec2<f32>(0.36, 0.24), vec2<f32>(0.0, 0.05)) - 0.09;
        d = min(min(l_wing, r_wing), min(notch, notch2));
    } else if id == 17 {
        // Elevation Chevron (0 = UP, PI = DOWN)
        let pr = rot2(p, -angle);
        let l1 = sd_segment(pr, vec2<f32>(-0.56, 0.26), vec2<f32>(0.0, -0.34)) - 0.12;
        let r1 = sd_segment(pr, vec2<f32>(0.56, 0.26), vec2<f32>(0.0, -0.34)) - 0.12;
        d = min(l1, r1);
    } else if id == 30 {
        // Field Upgrade: Aether Shroud (Tactical Diamond Eye)
        let outer = abs(sd_diamond(vec2<f32>(p.x * 0.85, p.y * 1.15), 0.72)) - 0.095;
        let pupil = sd_diamond(p, 0.26);
        d = min(outer, pupil);
    } else if id == 31 {
        // Field Upgrade: Healing Aura (Medical Cross + Halo Ring)
        let cross = sd_cross(p, 0.42, 0.14);
        let ring = abs(length(p) - 0.78) - 0.075;
        d = min(cross, ring);
    } else if id == 32 {
        // Field Upgrade: Ring of Fire (Flame Chevron inside Segmented Ring)
        let f1 = sd_segment(p, vec2<f32>(-0.36, 0.34), vec2<f32>(0.0, -0.44)) - 0.11;
        let f2 = sd_segment(p, vec2<f32>(0.36, 0.34), vec2<f32>(0.0, -0.44)) - 0.11;
        let ring = abs(length(p) - 0.78) - 0.08;
        d = min(min(f1, f2), ring);
    } else {
        // Field Upgrade: Energy Mine (Hexagonal Mine + Central Node + 3 Prongs)
        let hex = abs(sd_octagon_badge(p, 0.62, 0.32)) - 0.085;
        let core = length(p) - 0.24;
        let prong = min(
            sd_segment(p, vec2<f32>(0.0, -0.62), vec2<f32>(0.0, -0.88)),
            min(
                sd_segment(p, vec2<f32>(-0.54, 0.34), vec2<f32>(-0.78, 0.50)),
                sd_segment(p, vec2<f32>(0.54, 0.34), vec2<f32>(0.78, 0.50)),
            ),
        ) - 0.07;
        d = min(min(hex, core), prong);
    }

    let fg = 1.0 - smoothstep(-aa, aa, d);
    let halo = (1.0 - smoothstep(0.0, aa * 3.0, d)) * 0.75;
    if fg <= 0.002 && halo <= 0.002 {
        discard;
    }

    let alert_pulse = select(1.0, 0.88 + 0.20 * sin(time * 7.5), active_state > 1.5);
    let glow_boost = 1.0 + pulse * 0.45;
    let col = mix(vec3<f32>(0.012, 0.016, 0.024), u.primary_color.rgb * alert_pulse * glow_boost, fg);
    let out_a = clamp(max(halo, fg * 0.96) * opacity_mult, 0.0, 0.98);
    return vec4<f32>(col, out_a);
}
