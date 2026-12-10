#!/usr/bin/env python3
"""
DEAD SECTOR v2 — Textures + Blender 4.0.2 Asset Pipeline
========================================================
Generates all 16 v2 visual assets:

  Textures (generated via Python Pillow, `--textures`):
    1. public/assets/textures/perk_phd_slider.jpg      (512x768 vintage enamel poster)
    2. public/assets/textures/perk_deadshot.jpg        (512x768 vintage enamel poster)
    3. public/assets/textures/perk_mule_kick.jpg       (512x768 vintage enamel poster)
    4. public/assets/textures/boss_panzer_armor.jpg    (512x512 seamless riveted hazard armor)
    5. public/assets/textures/lab_tile_tex.jpg         (512x512 seamless grimy lab ceramic tile)
    6. public/assets/textures/helipad_asphalt.jpg      (512x512 seamless cracked tarmac)

  Characters & Props (Three.js Y-up, +X left, +Y up base at Y=0, +Z front):
    7. public/assets/models/panzer_soldat.glb          (~2.55m tall articulated boss)
    8. public/assets/models/tesla_abomination.glb      (~2.70m tall articulated boss)
    9. public/assets/models/armor_bench.glb            (~1.30m W x 1.55m H x 0.80m D)
   10. public/assets/models/ammo_crate.glb             (~1.20m W x 0.78m H x 0.70m D)
   11. public/assets/models/monkey_bomb.glb            (~0.36m H wind-up cymbal monkey)
   12. public/assets/models/crashed_heli.glb           (~6.0m W x 2.4m H x 2.7m D wreck)

  Weapons (Blender +X right, +Y forward muzzle, +Z up sights; `Camo_*` & `MuzzlePoint`):
   13. public/assets/models/weapons/ppsh41.glb
   14. public/assets/models/weapons/mg42.glb
   15. public/assets/models/weapons/wunderwaffe.glb
   16. public/assets/models/weapons/raygun_mk2.glb

Usage:
  python3 blender_scripts/build_v2_assets.py --textures
  blender --background --python blender_scripts/build_v2_assets.py
"""

import json
import math
import os
import random
import struct
import subprocess
import sys
import tempfile
import zlib

ROOT_DIR = "/home/antigravity/cod-zombies"
TEX_DIR = os.path.join(ROOT_DIR, "public/assets/textures")
MODEL_DIR = os.path.join(ROOT_DIR, "public/assets/models")
WEAPON_DIR = os.path.join(MODEL_DIR, "weapons")

V2_TEXTURES = [
    "perk_phd_slider.jpg",
    "perk_deadshot.jpg",
    "perk_mule_kick.jpg",
    "boss_panzer_armor.jpg",
    "lab_tile_tex.jpg",
    "helipad_asphalt.jpg",
]


# =============================================================================
# PART 1: HIGH-RESOLUTION TEXTURE GENERATOR (System Python 3 + Pillow)
# =============================================================================

def generate_all_textures():
    from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageFont

    os.makedirs(TEX_DIR, exist_ok=True)

    FONT_SERIF_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"
    FONT_SERIF_COND = "/usr/share/fonts/truetype/dejavu/DejaVuSerifCondensed-Bold.ttf"
    FONT_SANS_COND = "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf"

    def load_font(path, size):
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
        return ImageFont.load_default()

    # -------------------------------------------------------------------------
    # Fast Seamless Periodic Multi-Octave Noise via Tile-Padded PIL Resampling
    # -------------------------------------------------------------------------
    def seamless_noise_layer(size, grid_n, seed):
        rng = random.Random(seed)
        raw = bytes(rng.randint(0, 255) for _ in range(grid_n * grid_n))
        base = Image.frombytes("L", (grid_n, grid_n), raw)
        tiled = Image.new("L", (grid_n * 3, grid_n * 3))
        for ty in range(3):
            for tx in range(3):
                tiled.paste(base, (tx * grid_n, ty * grid_n))
        big = tiled.resize((size * 3, size * 3), Image.Resampling.BICUBIC)
        return big.crop((size, size, size * 2, size * 2))

    def seamless_fbm(size, octaves=((8, 0.35), (16, 0.25), (32, 0.20), (64, 0.12), (128, 0.08)), seed=101):
        acc = [0.0] * (size * size)
        total_w = sum(w for _, w in octaves)
        for idx, (gn, w) in enumerate(octaves):
            layer = seamless_noise_layer(size, gn, seed + idx * 97)
            data = layer.tobytes()
            wn = w / total_w
            for i, val in enumerate(data):
                acc[i] += val * wn
        out = bytes(max(0, min(255, int(v))) for v in acc)
        return Image.frombytes("L", (size, size), out)

    def make_radial_gradient(w, h, center_rgb, edge_rgb, cy_ratio=0.42):
        sw, sh = max(64, w // 4), max(64, h // 4)
        scx, scy = sw * 0.5, sh * cy_ratio
        smax = math.hypot(sw * 0.62, sh * 0.62)
        buf = bytearray(sw * sh * 3)
        r0, g0, b0 = center_rgb
        r1, g1, b1 = edge_rgb
        idx = 0
        for y in range(sh):
            dy = (y - scy) * 1.02
            for x in range(sw):
                dx = (x - scx) * 1.18
                t = min(1.0, math.hypot(dx, dy) / smax)
                t = t * t * (3.0 - 2.0 * t)
                buf[idx] = int(r0 + (r1 - r0) * t)
                buf[idx + 1] = int(g0 + (g1 - g0) * t)
                buf[idx + 2] = int(b0 + (b1 - b0) * t)
                idx += 3
        small = Image.frombytes("RGB", (sw, sh), bytes(buf))
        return small.resize((w, h), Image.Resampling.BICUBIC)

    def alpha_draw_overlay(img_rgba, fn, blur=0.0):
        """Safely draws translucent elements onto a fresh RGBA layer and alpha-composites."""
        ov = Image.new("RGBA", img_rgba.size, (0, 0, 0, 0))
        fn(ImageDraw.Draw(ov))
        if blur > 0.0:
            ov = ov.filter(ImageFilter.GaussianBlur(radius=blur))
        img_rgba.alpha_composite(ov)

    def draw_3d_rivet_layer(ov_draw, cx, cy, r, metal_hi=(212, 206, 194), metal_mid=(128, 124, 118), metal_lo=(52, 48, 46)):
        ov_draw.ellipse((cx - r * 1.16, cy - r * 0.90, cx + r * 1.24, cy + r * 1.38), fill=(16, 12, 10, 175))
        ov_draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=metal_lo + (255,))
        ov_draw.ellipse((cx - r * 0.84, cy - r * 0.84, cx + r * 0.74, cy + r * 0.74), fill=metal_mid + (255,))
        ov_draw.ellipse((cx - r * 0.56, cy - r * 0.56, cx + r * 0.14, cy + r * 0.14), fill=metal_hi + (255,))

    def draw_text_extruded(
        img_rgba,
        text,
        cx,
        cy,
        font,
        fill_top,
        fill_bot=None,
        outline_col=(34, 18, 14, 255),
        shadow_col=(18, 10, 8, 210),
        outline_w=5,
        extrude_dx=6,
        extrude_dy=8,
    ):
        tmp = Image.new("RGBA", img_rgba.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(tmp)
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        x = int(cx - tw * 0.5 - bbox[0])
        y = int(cy - th * 0.5 - bbox[1])
        steps = max(abs(extrude_dx), abs(extrude_dy), 1)
        if shadow_col[3] > 0 and (extrude_dx != 0 or extrude_dy != 0):
            for s in range(steps, 0, -1):
                t = s / steps
                draw.text(
                    (x + int(extrude_dx * t), y + int(extrude_dy * t)),
                    text,
                    font=font,
                    fill=shadow_col,
                    stroke_width=outline_w,
                    stroke_fill=shadow_col,
                )
        draw.text(
            (x, y),
            text,
            font=font,
            fill=fill_top,
            stroke_width=outline_w,
            stroke_fill=outline_col,
        )
        if fill_bot is not None:
            mask = Image.new("L", img_rgba.size, 0)
            ImageDraw.Draw(mask).text((x, y), text, font=font, fill=255)
            grad = Image.new("RGBA", img_rgba.size, (0, 0, 0, 0))
            mid_y = int(cy + th * 0.04)
            ImageDraw.Draw(grad).rectangle((x - 10, mid_y, x + tw + 10, y + th + 20), fill=fill_bot)
            sub = Image.composite(grad, Image.new("RGBA", img_rgba.size, (0, 0, 0, 0)), mask)
            tmp.alpha_composite(sub)
        img_rgba.alpha_composite(tmp)

    def draw_star(draw, cx, cy, r_outer, r_inner, points=5, rot_deg=-90, fill=(244, 232, 206, 255), outline=None, width=2):
        pts = []
        for i in range(points * 2):
            ang = math.radians(rot_deg + i * 180.0 / points)
            r = r_outer if i % 2 == 0 else r_inner
            pts.append((cx + math.cos(ang) * r, cy + math.sin(ang) * r))
        draw.polygon(pts, fill=fill, outline=outline)
        if outline and width > 1:
            draw.line(pts + [pts[0]], fill=outline, width=width, joint="curve")

    def draw_vintage_price_coin(img_rgba, cx, cy, radius, bg_col, cream_col, ink_col, font_num):
        ov = Image.new("RGBA", img_rgba.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(ov)
        pts = []
        n_sc = 32
        for i in range(n_sc):
            ang = i * math.tau / n_sc
            r = radius * (1.03 if i % 2 == 0 else 0.95)
            pts.append((cx + math.cos(ang) * r, cy + math.sin(ang) * r))
        draw.polygon([(px + 6, py + 8) for px, py in pts], fill=(14, 10, 8, 170))
        draw.polygon(pts, fill=cream_col, outline=ink_col)
        draw.ellipse((cx - radius * 0.84, cy - radius * 0.84, cx + radius * 0.84, cy + radius * 0.84), outline=bg_col, width=5)
        draw.ellipse((cx - radius * 0.72, cy - radius * 0.72, cx + radius * 0.72, cy + radius * 0.72), outline=ink_col, width=2)
        img_rgba.alpha_composite(ov)
        draw_text_extruded(
            img_rgba, "10¢", cx, cy - 2, font_num,
            fill_top=bg_col, outline_col=ink_col, shadow_col=(0, 0, 0, 0),
            outline_w=1, extrude_dx=0, extrude_dy=0,
        )

    def apply_enamel_weathering(poster_rgb, bar_y_top=218, bar_y_bot=1315, seed=42):
        """Organic noise-masked vintage enamel edge chipping, rust seepage, crazing & patina."""
        W, H = poster_rgb.size
        rng = random.Random(seed)
        out = poster_rgb.convert("RGBA")

        # High-res organic fBM masks for authentic ragged chipping (NOT oval blobs!)
        fbm_macro = seamless_fbm(512, octaves=((6, 0.35), (14, 0.30), (32, 0.20), (64, 0.15)), seed=seed)
        fbm_detail = seamless_fbm(512, octaves=((24, 0.35), (64, 0.35), (128, 0.30)), seed=seed + 37)
        fine_grain = seamless_noise_layer(512, 224, seed + 71)

        # Compute organic edge & seam rust/chip mask at 512x768 then upscale smoothly
        mw, mh = 512, 768
        bm = fbm_macro.resize((mw, mh), Image.Resampling.BICUBIC).tobytes()
        bd = fbm_detail.resize((mw, mh), Image.Resampling.BICUBIC).tobytes()
        rust_buf = bytearray(mw * mh * 4)
        bt = bar_y_top // 2
        bb = bar_y_bot // 2
        idx = 0
        for y in range(mh):
            dy_edge = min(y, mh - 1 - y)
            dy_seam = min(abs(y - bt), abs(y - bb))
            for x in range(mw):
                p = y * mw + x
                dx_edge = min(x, mw - 1 - x)
                d_edge = min(dx_edge, dy_edge)
                nm = bm[p] / 255.0
                nd = bd[p] / 255.0
                comb = nm * 0.58 + nd * 0.42

                # Ragged chipped primer + dark rust near perimeter & metal trim bars
                edge_bias = max(0.0, (24.0 - d_edge) / 24.0) * 0.52
                seam_bias = max(0.0, (12.0 - dy_seam) / 12.0) * 0.34
                val = comb + edge_bias + seam_bias

                if val > 0.90:
                    # Exposed dark corroded iron/rust under chipped enamel
                    rt = min(1.0, (val - 0.90) / 0.16)
                    rust_buf[idx] = int(68 + nd * 42)
                    rust_buf[idx + 1] = int(38 + nd * 20)
                    rust_buf[idx + 2] = int(20 + nd * 12)
                    rust_buf[idx + 3] = int(195 * rt + 35)
                elif val > 0.855:
                    # Chipped ivory porcelain enamel rim halo around rust spot
                    rust_buf[idx] = 228
                    rust_buf[idx + 1] = 216
                    rust_buf[idx + 2] = 190
                    rust_buf[idx + 3] = 145
                elif comb > 0.785:
                    # Scattered organic rust/grime flecks inside poster
                    ft = min(1.0, (comb - 0.785) / 0.10)
                    rust_buf[idx] = int(78 + nd * 34)
                    rust_buf[idx + 1] = int(44 + nd * 18)
                    rust_buf[idx + 2] = int(22 + nd * 10)
                    rust_buf[idx + 3] = int(135 * ft)
                idx += 4

        rust_overlay = Image.frombytes("RGBA", (mw, mh), bytes(rust_buf)).resize((W, H), Image.Resampling.BICUBIC)
        out.alpha_composite(rust_overlay)

        # Soft vignette grime along outer edges
        def _vignette(gd):
            for step in range(22):
                inset = step * 8
                alpha = max(0, int((22 - step) * 3.8))
                gd.rectangle((inset, inset, W - inset, H - inset), outline=(22, 14, 8, alpha), width=10)
        alpha_draw_overlay(out, _vignette, blur=6.0)

        # Soft vertical rust water-drip streaks below metal bars & rivets
        def _drips(cd):
            for _ in range(30):
                rx = rng.randint(44, W - 44)
                ry = rng.choice([rng.randint(40, 68), bar_y_top + 6, bar_y_bot + 6])
                drip_h = rng.randint(42, 148)
                w0 = rng.uniform(3.0, 7.0)
                for dy in range(0, drip_h, 4):
                    fade = (1.0 - dy / drip_h) ** 1.3
                    w = max(1.0, w0 * (0.4 + 0.6 * fade))
                    cd.ellipse((rx - w, ry + dy - 2, rx + w, ry + dy + 5), fill=(72, 34, 14, int(92 * fade)))
        alpha_draw_overlay(out, _drips, blur=3.0)

        # Fine enamel scratches & hairline crazing lines
        def _scratches(sd):
            for _ in range(85):
                x0 = rng.randint(24, W - 24)
                y0 = rng.randint(24, H - 24)
                ang = rng.uniform(0, math.tau)
                ln = rng.uniform(22, 145)
                segs = rng.randint(3, 6)
                pts = [(x0, y0)]
                cx, cy = float(x0), float(y0)
                for _s in range(segs):
                    ang += rng.uniform(-0.38, 0.38)
                    cx += math.cos(ang) * (ln / segs)
                    cy += math.sin(ang) * (ln / segs)
                    pts.append((cx, cy))
                if rng.random() < 0.55:
                    sd.line(pts, fill=(238, 226, 200, rng.randint(42, 92)), width=rng.randint(1, 2))
                else:
                    sd.line(pts, fill=(32, 18, 12, rng.randint(52, 105)), width=rng.randint(1, 2))
        alpha_draw_overlay(out, _scratches, blur=0.5)

        # Multiply subtle warm vintage patina + fine metal micro-grain
        out_rgb = out.convert("RGB")
        fbm_big = fbm_macro.resize((W, H), Image.Resampling.BICUBIC)
        fine_big = fine_grain.resize((W, H), Image.Resampling.BILINEAR)
        tarnish = Image.merge("RGB", (
            fbm_big.point(lambda p: int(214 + p * 0.16)),
            fbm_big.point(lambda p: int(206 + p * 0.18)),
            fbm_big.point(lambda p: int(192 + p * 0.21)),
        ))
        out_rgb = ImageChops.multiply(out_rgb, tarnish)
        grain_rgb = Image.merge("RGB", (
            fine_big.point(lambda p: int(236 + p * 0.075)),
            fine_big.point(lambda p: int(236 + p * 0.075)),
            fine_big.point(lambda p: int(236 + p * 0.075)),
        ))
        out_rgb = ImageChops.multiply(out_rgb, grain_rgb)
        return ImageEnhance.Contrast(out_rgb).enhance(1.05)

    def draw_enamel_panel_chassis(img_rgba, accent_dark, cream_col, bar_y_top=218, bar_y_bot=1315):
        W, H = img_rgba.size
        # Translucent metallic shadows/highlights cleanly via overlay
        def _chassis(draw):
            draw.rectangle((0, 0, W - 1, H - 1), outline=(228, 214, 184, 255), width=24)
            draw.rectangle((22, 22, W - 23, H - 23), outline=(42, 24, 18, 230), width=5)
            for by in (bar_y_top, bar_y_bot):
                draw.rectangle((14, by, W - 14, by + 22), fill=(22, 14, 12, 145))
                draw.rectangle((14, by - 10, W - 14, by + 11), fill=(154, 150, 142, 255))
                draw.rectangle((14, by - 10, W - 14, by - 4), fill=(218, 212, 200, 255))
                draw.rectangle((14, by + 5, W - 14, by + 11), fill=(72, 68, 64, 255))

            draw.rounded_rectangle((220, 26, W - 220, bar_y_top - 26), radius=24, outline=accent_dark + (225,), width=5)
            draw.rounded_rectangle((225, 31, W - 225, bar_y_top - 31), radius=20, outline=(242, 228, 198, 115), width=2)
            draw.rounded_rectangle((220, bar_y_bot + 26, W - 220, H - 28), radius=24, outline=accent_dark + (225,), width=5)

            pad_x, y0, y1 = 44, bar_y_top + 28, bar_y_bot - 28
            draw.rounded_rectangle((pad_x, y0, W - pad_x, y1), radius=34, outline=cream_col, width=7)
            draw.rounded_rectangle((pad_x + 14, y0 + 14, W - pad_x - 14, y1 - 14), radius=24, outline=cream_col[:3] + (160,), width=3)

            for i in range(6):
                ly = bar_y_top + 68 + i * 20
                draw.rounded_rectangle((74, ly, 144, ly + 9), radius=4, fill=(18, 12, 14, 190))
                draw.rounded_rectangle((74, ly + 6, 144, ly + 11), radius=3, fill=(232, 220, 196, 85))
            for i in range(4):
                ly = bar_y_bot - 150 + i * 24
                draw.rounded_rectangle((74, ly, 174, ly + 11), radius=4, fill=(18, 12, 14, 185))
                draw.rounded_rectangle((74, ly + 7, 174, ly + 13), radius=3, fill=(232, 220, 196, 95))

            rivet_pts = [
                (58, 56), (W - 58, 56),
                (256, 56), (W - 256, 56),
                (256, bar_y_top - 52), (W - 256, bar_y_top - 52),
                (58, bar_y_top + 42), (W - 58, bar_y_top + 42),
                (58, bar_y_bot - 42), (W - 58, bar_y_bot - 42),
                (256, bar_y_bot + 52), (W - 256, bar_y_bot + 52),
                (58, H - 56), (W - 58, H - 56),
            ]
            for rx, ry in rivet_pts:
                draw_3d_rivet_layer(draw, rx, ry, 13)

        alpha_draw_overlay(img_rgba, _chassis)

    # -------------------------------------------------------------------------
    # 1. PERK POSTER: PhD SLIDER (Atomic Purple, 512x768)
    # -------------------------------------------------------------------------
    def build_perk_phd_slider():
        W, H = 1024, 1536
        img = make_radial_gradient(W, H, center_rgb=(146, 58, 212), edge_rgb=(50, 12, 88), cy_ratio=0.40).convert("RGBA")
        cream = (244, 232, 204, 255)
        gold = (246, 186, 52, 255)
        deep_plum = (32, 8, 58, 255)
        violet_mid = (96, 28, 154, 255)
        ec_x, ec_y = W // 2, 585

        # Soft translucent starburst rays behind emblem
        def _rays(draw):
            for i in range(24):
                a0 = i * math.tau / 24.0
                a1 = a0 + math.tau / 48.0
                draw.polygon([
                    (ec_x, ec_y),
                    (ec_x + math.cos(a0) * 720, ec_y + math.sin(a0) * 720),
                    (ec_x + math.cos(a1) * 720, ec_y + math.sin(a1) * 720),
                ], fill=(208, 138, 255, 34))
        alpha_draw_overlay(img, _rays)
        draw_enamel_panel_chassis(img, accent_dark=(38, 12, 66), cream_col=cream)

        f_sub = load_font(FONT_SANS_COND, 42)
        draw_text_extruded(img, "ATOMIC BLAST FORMULA", W // 2, 118, f_sub, fill_top=cream, outline_col=deep_plum, shadow_col=(18, 6, 34, 190), outline_w=3, extrude_dx=3, extrude_dy=4)

        # Central Emblem: Octagon Art-Deco Badge + Atomic Shockwave Explosion Ring + Slide Chevron
        def _emblem(draw):
            shield_r = 286
            outer_oct = [(ec_x + math.cos(math.radians(22.5 + i * 45.0)) * shield_r,
                          ec_y + math.sin(math.radians(22.5 + i * 45.0)) * shield_r) for i in range(8)]
            draw.polygon([(x + 12, y + 16) for x, y in outer_oct], fill=(18, 4, 36, 185))
            draw.polygon(outer_oct, fill=cream, outline=deep_plum)
            draw.line(outer_oct + [outer_oct[0]], fill=deep_plum, width=8)

            inner_oct = [(ec_x + (x - ec_x) * 0.89, ec_y + (y - ec_y) * 0.89) for x, y in outer_oct]
            draw.polygon(inner_oct, fill=deep_plum, outline=gold)
            draw.line(inner_oct + [inner_oct[0]], fill=gold, width=7)

            for rr, col, w in [
                (224, (168, 85, 247, 255), 11),
                (184, (236, 178, 62, 255), 8),
                (142, (244, 232, 204, 255), 6),
            ]:
                draw.ellipse((ec_x - rr, ec_y - rr, ec_x + rr, ec_y + rr), outline=col, width=w)

            draw_star(draw, ec_x, ec_y, 212, 112, points=16, rot_deg=-90, fill=(214, 128, 38, 255), outline=deep_plum, width=4)
            draw_star(draw, ec_x, ec_y, 166, 86, points=12, rot_deg=-75, fill=gold, outline=deep_plum, width=4)
            draw_star(draw, ec_x, ec_y, 114, 58, points=10, rot_deg=-90, fill=cream, outline=violet_mid, width=3)
        alpha_draw_overlay(img, _emblem)

        # Atomic orbital rings
        for tilt in (-35, 35):
            orb = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            ImageDraw.Draw(orb).ellipse((ec_x - 196, ec_y - 68, ec_x + 196, ec_y + 68), outline=(244, 232, 204, 215), width=7)
            img.alpha_composite(orb.rotate(tilt, center=(ec_x, ec_y), resample=Image.Resampling.BICUBIC))

        def _core(draw):
            draw.ellipse((ec_x - 68, ec_y - 68, ec_x + 68, ec_y + 68), fill=deep_plum, outline=cream, width=6)
            chev = [
                (ec_x - 36, ec_y - 26), (ec_x + 12, ec_y - 26),
                (ec_x + 42, ec_y + 4), (ec_x + 12, ec_y + 34),
                (ec_x - 36, ec_y + 34), (ec_x - 8, ec_y + 4),
            ]
            draw.polygon(chev, fill=gold, outline=cream)
            for sx, sy, sr in ((168, 455, 28), (856, 455, 28), (154, 725, 22), (870, 725, 22)):
                draw_star(draw, sx, sy, sr, sr * 0.28, points=4, rot_deg=0, fill=cream)
            # Slanted banner behind title
            banner_pts = [(74, 862), (950, 818), (950, 1080), (74, 1124)]
            draw.polygon([(x + 8, y + 12) for x, y in banner_pts], fill=(16, 4, 30, 185))
            draw.polygon(banner_pts, fill=(44, 10, 78, 245), outline=gold)
            draw.line(banner_pts + [banner_pts[0]], fill=cream, width=7)
        alpha_draw_overlay(img, _core)

        f_phd = load_font(FONT_SERIF_BOLD, 124)
        f_slider = load_font(FONT_SERIF_COND, 144)
        f_tag = load_font(FONT_SANS_COND, 42)
        f_footer = load_font(FONT_SERIF_BOLD, 50)
        f_coin = load_font(FONT_SANS_COND, 54)

        draw_text_extruded(img, "PhD", W // 2, 896, f_phd, fill_top=gold, fill_bot=(218, 134, 24, 255), outline_col=deep_plum, shadow_col=(18, 4, 32, 230), outline_w=6, extrude_dx=6, extrude_dy=8)
        draw_text_extruded(img, "SLIDER", W // 2, 1022, f_slider, fill_top=cream, fill_bot=(212, 196, 166, 255), outline_col=deep_plum, shadow_col=(18, 4, 32, 235), outline_w=7, extrude_dx=7, extrude_dy=9)
        draw_text_extruded(img, "EXPLOSIVE IMPACT", W // 2 - 58, 1174, f_tag, fill_top=gold, outline_col=deep_plum, shadow_col=(18, 4, 32, 180), outline_w=3, extrude_dx=3, extrude_dy=4)
        draw_text_extruded(img, "PERK-A-COLA", W // 2 - 58, 1246, f_footer, fill_top=cream, outline_col=deep_plum, shadow_col=(18, 4, 32, 195), outline_w=4, extrude_dx=3, extrude_dy=4)
        draw_vintage_price_coin(img, 834, 1212, 72, bg_col=(88, 22, 146, 255), cream_col=cream, ink_col=deep_plum, font_num=f_coin)
        draw_text_extruded(img, "BLAST PROOF", W // 2, 1422, f_sub, fill_top=cream, outline_col=deep_plum, shadow_col=(18, 4, 32, 180), outline_w=3, extrude_dx=2, extrude_dy=3)

        weathered = apply_enamel_weathering(img.convert("RGB"), seed=101)
        weathered.resize((512, 768), Image.Resampling.LANCZOS).save(os.path.join(TEX_DIR, "perk_phd_slider.jpg"), "JPEG", quality=92, subsampling=0)

    # -------------------------------------------------------------------------
    # 2. PERK POSTER: DEADSHOT DAIQUIRI (Crimson & Amber, 512x768)
    # -------------------------------------------------------------------------
    def build_perk_deadshot():
        W, H = 1024, 1536
        img = make_radial_gradient(W, H, center_rgb=(218, 84, 24), edge_rgb=(94, 16, 12), cy_ratio=0.39).convert("RGBA")
        cream = (245, 232, 202, 255)
        amber = (248, 178, 44, 255)
        crimson = (154, 24, 18, 255)
        ink = (30, 10, 8, 255)
        ec_x, ec_y = W // 2, 574

        def _bg_rings(draw):
            for rr in (340, 415, 490):
                draw.ellipse((ec_x - rr, ec_y - rr, ec_x + rr, ec_y + rr), outline=(255, 212, 146, 48), width=3)
        alpha_draw_overlay(img, _bg_rings)
        draw_enamel_panel_chassis(img, accent_dark=(64, 14, 10), cream_col=cream)

        f_sub = load_font(FONT_SANS_COND, 42)
        draw_text_extruded(img, "ICE COLD PRECISION", W // 2, 118, f_sub, fill_top=cream, outline_col=ink, shadow_col=(24, 8, 6, 190), outline_w=3, extrude_dx=3, extrude_dy=4)

        def _scope_skull(draw):
            R_med = 276
            draw.ellipse((ec_x - R_med + 10, ec_y - R_med + 14, ec_x + R_med + 10, ec_y + R_med + 14), fill=(24, 6, 6, 185))
            draw.ellipse((ec_x - R_med, ec_y - R_med, ec_x + R_med, ec_y + R_med), fill=cream, outline=ink, width=8)
            draw.ellipse((ec_x - R_med + 22, ec_y - R_med + 22, ec_x + R_med - 22, ec_y + R_med - 22), fill=(42, 12, 10, 255), outline=amber, width=7)
            draw.ellipse((ec_x - R_med + 44, ec_y - R_med + 44, ec_x + R_med - 44, ec_y + R_med - 44), outline=(185, 52, 22, 255), width=4)

            for deg in range(0, 360, 15):
                ang = math.radians(deg)
                r_in = R_med - 54 if deg % 45 == 0 else R_med - 42
                r_out = R_med - 26
                draw.line(
                    [(ec_x + math.cos(ang) * r_in, ec_y + math.sin(ang) * r_in),
                     (ec_x + math.cos(ang) * r_out, ec_y + math.sin(ang) * r_out)],
                    fill=amber if deg % 45 == 0 else cream,
                    width=6 if deg % 45 == 0 else 3,
                )

            # Stylized Vintage Ivory Skull
            draw.ellipse((ec_x - 134, ec_y - 168, ec_x + 134, ec_y + 54), fill=cream, outline=ink, width=7)
            draw.polygon([
                (ec_x - 128, ec_y - 26), (ec_x - 136, ec_y + 24),
                (ec_x - 86, ec_y + 72), (ec_x + 86, ec_y + 72),
                (ec_x + 136, ec_y + 24), (ec_x + 128, ec_y - 26),
            ], fill=cream, outline=ink)
            draw.rounded_rectangle((ec_x - 78, ec_y + 42, ec_x + 78, ec_y + 148), radius=24, fill=cream, outline=ink, width=7)
            draw.ellipse((ec_x - 122, ec_y - 156, ec_x + 122, ec_y + 48), fill=cream)
            draw.rectangle((ec_x - 72, ec_y + 20, ec_x + 72, ec_y + 138), fill=cream)
            for side in (-1, 1):
                ex, ey = ec_x + side * 54, ec_y - 22
                draw.ellipse((ex - 40, ey - 34, ex + 40, ey + 32), fill=ink)
                draw.ellipse((ex - 11, ey - 11, ex + 11, ey + 11), fill=amber)
            draw.polygon([
                (ec_x, ec_y + 8), (ec_x - 22, ec_y + 54), (ec_x - 4, ec_y + 48),
                (ec_x, ec_y + 56), (ec_x + 4, ec_y + 48), (ec_x + 22, ec_y + 54),
            ], fill=ink)
            draw.line([(ec_x - 62, ec_y + 92), (ec_x + 62, ec_y + 92)], fill=ink, width=5)
            for tx in (-44, -22, 0, 22, 44):
                draw.line([(ec_x + tx, ec_y + 82), (ec_x + tx, ec_y + 142)], fill=ink, width=5)

            # Sniper Crosshair Reticle
            post_w = 14
            for p0, p1 in [
                ((ec_x, ec_y - R_med - 18), (ec_x, ec_y - 68)),
                ((ec_x, ec_y + 68), (ec_x, ec_y + R_med + 18)),
                ((ec_x - R_med - 18, ec_y - 22), (ec_x - 68, ec_y - 22)),
                ((ec_x + 68, ec_y - 22), (ec_x + R_med + 18, ec_y - 22)),
            ]:
                draw.line([p0, p1], fill=ink, width=post_w + 8)
                draw.line([p0, p1], fill=crimson, width=post_w)
            draw.line([(ec_x, ec_y - 160), (ec_x, ec_y + 116)], fill=amber, width=4)
            draw.line([(ec_x - 160, ec_y - 22), (ec_x + 160, ec_y - 22)], fill=amber, width=4)
            draw.ellipse((ec_x - 36, ec_y - 118, ec_x + 36, ec_y - 46), outline=crimson, width=8)
            draw.ellipse((ec_x - 16, ec_y - 98, ec_x + 16, ec_y - 66), fill=amber, outline=crimson, width=4)

            for sx, sy, sr in ((144, 574, 34), (880, 574, 34), (168, 810, 22), (856, 810, 22)):
                draw_star(draw, sx, sy, sr, sr * 0.30, points=8, rot_deg=0, fill=cream)
            draw.rounded_rectangle((164, 1016, W - 164, 1126), radius=18, fill=(56, 12, 10, 240), outline=amber, width=6)
        alpha_draw_overlay(img, _scope_skull)

        f_title = load_font(FONT_SERIF_COND, 134)
        f_sub_title = load_font(FONT_SERIF_BOLD, 86)
        f_tag = load_font(FONT_SANS_COND, 42)
        f_footer = load_font(FONT_SERIF_BOLD, 50)
        f_coin = load_font(FONT_SANS_COND, 54)

        draw_text_extruded(img, "DEADSHOT", W // 2, 926, f_title, fill_top=cream, fill_bot=(222, 198, 154, 255), outline_col=ink, shadow_col=(28, 6, 4, 235), outline_w=7, extrude_dx=7, extrude_dy=10)
        draw_text_extruded(img, "DAIQUIRI", W // 2, 1070, f_sub_title, fill_top=amber, fill_bot=(218, 124, 22, 255), outline_col=ink, shadow_col=(20, 6, 4, 215), outline_w=5, extrude_dx=5, extrude_dy=6)
        draw_text_extruded(img, "DEAD ON TARGET", W // 2 - 58, 1178, f_tag, fill_top=cream, outline_col=ink, shadow_col=(24, 6, 4, 180), outline_w=3, extrude_dx=3, extrude_dy=4)
        draw_text_extruded(img, "PERK-A-COLA", W // 2 - 58, 1246, f_footer, fill_top=cream, outline_col=ink, shadow_col=(24, 6, 4, 195), outline_w=4, extrude_dx=3, extrude_dy=4)
        draw_vintage_price_coin(img, 834, 1212, 72, bg_col=crimson, cream_col=cream, ink_col=ink, font_num=f_coin)
        draw_text_extruded(img, "CRITICAL HEADSHOTS", W // 2, 1422, f_sub, fill_top=cream, outline_col=ink, shadow_col=(24, 6, 4, 180), outline_w=3, extrude_dx=2, extrude_dy=3)

        weathered = apply_enamel_weathering(img.convert("RGB"), seed=202)
        weathered.resize((512, 768), Image.Resampling.LANCZOS).save(os.path.join(TEX_DIR, "perk_deadshot.jpg"), "JPEG", quality=92, subsampling=0)

    # -------------------------------------------------------------------------
    # 3. PERK POSTER: MULE KICK (Emerald Green & Gold, 512x768)
    # -------------------------------------------------------------------------
    def build_perk_mule_kick():
        W, H = 1024, 1536
        img = make_radial_gradient(W, H, center_rgb=(26, 138, 92), edge_rgb=(7, 48, 32), cy_ratio=0.40).convert("RGBA")
        cream = (245, 234, 206, 255)
        gold = (242, 190, 56, 255)
        emerald_dark = (6, 36, 24, 255)
        red_accent = (176, 34, 28, 255)
        ec_x, ec_y = W // 2, 594

        def _rays(draw):
            for i in range(20):
                a0 = i * math.tau / 20.0
                a1 = a0 + math.tau / 40.0
                draw.polygon([
                    (ec_x, ec_y),
                    (ec_x + math.cos(a0) * 680, ec_y + math.sin(a0) * 680),
                    (ec_x + math.cos(a1) * 680, ec_y + math.sin(a1) * 680),
                ], fill=(154, 240, 192, 30))
        alpha_draw_overlay(img, _rays)
        draw_enamel_panel_chassis(img, accent_dark=(6, 38, 24), cream_col=cream)

        f_sub = load_font(FONT_SANS_COND, 42)
        draw_text_extruded(img, "EL BURRO SPECIAL", W // 2, 118, f_sub, fill_top=gold, outline_col=emerald_dark, shadow_col=(4, 22, 14, 195), outline_w=3, extrude_dx=3, extrude_dy=4)

        # 3 Fanned Silhouette Rifles Behind the Heraldic Crest (3rd weapon slot!)
        for angle_deg in (-38, 0, 38):
            rl = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            rd = ImageDraw.Draw(rl)
            # Barrel & front sight hood
            rd.rectangle((ec_x - 8, ec_y - 348, ec_x + 8, ec_y - 120), fill=gold, outline=emerald_dark, width=3)
            rd.rectangle((ec_x - 16, ec_y - 330, ec_x + 16, ec_y - 314), fill=gold, outline=emerald_dark, width=2)
            # Handguard & receiver + mag
            rd.rectangle((ec_x - 16, ec_y - 165, ec_x + 16, ec_y + 42), fill=cream, outline=emerald_dark, width=3)
            # Angled wooden rifle buttstock visible peeking below crest corners!
            rd.polygon([
                (ec_x - 15, ec_y + 40), (ec_x + 15, ec_y + 40),
                (ec_x + 34, ec_y + 286), (ec_x - 24, ec_y + 292),
            ], fill=gold, outline=emerald_dark)
            img.alpha_composite(rl.rotate(angle_deg, center=(ec_x, ec_y + 15), resample=Image.Resampling.BICUBIC))

        def _crest_mule(draw):
            crest_pts = [
                (ec_x, ec_y - 248), (ec_x + 218, ec_y - 190),
                (ec_x + 234, ec_y + 18), (ec_x + 166, ec_y + 174),
                (ec_x, ec_y + 250), (ec_x - 166, ec_y + 174),
                (ec_x - 234, ec_y + 18), (ec_x - 218, ec_y - 190),
            ]
            draw.polygon([(x + 10, y + 14) for x, y in crest_pts], fill=(4, 22, 14, 185))
            draw.polygon(crest_pts, fill=cream, outline=emerald_dark)
            draw.line(crest_pts + [crest_pts[0]], fill=emerald_dark, width=8)
            in_crest = [(ec_x + (x - ec_x) * 0.87, ec_y + (y - ec_y) * 0.87) for x, y in crest_pts]
            draw.polygon(in_crest, fill=(10, 56, 38, 255), outline=gold)
            draw.line(in_crest + [in_crest[0]], fill=gold, width=7)

            # 3 Bold Gold Stars arching across upper crest
            for sx, sy, sr in ((ec_x - 98, ec_y - 138, 34), (ec_x, ec_y - 162, 42), (ec_x + 98, ec_y - 138, 34)):
                draw_star(draw, sx + 3, sy + 4, sr, sr * 0.42, points=5, rot_deg=-90, fill=emerald_dark)
                draw_star(draw, sx, sy, sr, sr * 0.42, points=5, rot_deg=-90, fill=gold, outline=cream, width=3)

            # Refined expressive bucking/kicking mule silhouette
            mule = [
                (ec_x - 156, ec_y + 10), (ec_x - 178, ec_y + 42), (ec_x - 160, ec_y + 58), (ec_x - 120, ec_y + 42),
                (ec_x - 96, ec_y + 56), (ec_x - 104, ec_y + 132), (ec_x - 118, ec_y + 168), (ec_x - 88, ec_y + 172),
                (ec_x - 74, ec_y + 114), (ec_x - 60, ec_y + 90), (ec_x - 50, ec_y + 160), (ec_x - 22, ec_y + 156),
                (ec_x - 36, ec_y + 70), (ec_x + 30, ec_y + 44),
                # Kicking hind leg 1
                (ec_x + 98, ec_y + 74), (ec_x + 154, ec_y + 52), (ec_x + 146, ec_y + 26), (ec_x + 94, ec_y + 38), (ec_x + 68, ec_y + 12),
                # High-kicking hind leg 2
                (ec_x + 128, ec_y - 12), (ec_x + 174, ec_y - 68), (ec_x + 148, ec_y - 88), (ec_x + 100, ec_y - 38),
                # Swishing tail tuft
                (ec_x + 92, ec_y - 74), (ec_x + 112, ec_y - 98), (ec_x + 98, ec_y - 106), (ec_x + 74, ec_y - 68),
                # Back & neck mane ridges
                (ec_x + 56, ec_y - 54), (ec_x + 8, ec_y - 50), (ec_x - 54, ec_y - 36), (ec_x - 98, ec_y - 44),
                # Tall mule ears!
                (ec_x - 118, ec_y - 108), (ec_x - 134, ec_y - 98), (ec_x - 124, ec_y - 48),
                (ec_x - 150, ec_y - 94), (ec_x - 162, ec_y - 80), (ec_x - 140, ec_y - 26),
            ]
            draw.polygon([(x + 5, y + 7) for x, y in mule], fill=emerald_dark)
            draw.polygon(mule, fill=cream, outline=emerald_dark)
            draw.line(mule + [mule[0]], fill=gold, width=4)
            # Hoof & eye accents
            draw.ellipse((ec_x - 144, ec_y - 8, ec_x - 132, ec_y + 4), fill=emerald_dark)
            draw_star(draw, ec_x + 178, ec_y - 24, 34, 14, points=6, rot_deg=15, fill=red_accent, outline=gold, width=3)
            draw.line([(ec_x + 162, ec_y - 76), (ec_x + 198, ec_y - 104)], fill=gold, width=5)
            draw.line([(ec_x + 162, ec_y + 46), (ec_x + 202, ec_y + 56)], fill=gold, width=5)

            # Western red ribbon banner
            draw.rounded_rectangle((74, 882, W - 74, 1082), radius=24, fill=red_accent, outline=gold, width=7)
            draw.rounded_rectangle((88, 896, W - 88, 1068), radius=16, outline=cream, width=3)
        alpha_draw_overlay(img, _crest_mule)

        f_title = load_font(FONT_SERIF_COND, 132)
        f_tag = load_font(FONT_SANS_COND, 38)
        f_footer = load_font(FONT_SERIF_BOLD, 50)
        f_coin = load_font(FONT_SANS_COND, 54)

        draw_text_extruded(img, "MULE KICK", W // 2, 982, f_title, fill_top=cream, fill_bot=(232, 206, 146, 255), outline_col=emerald_dark, shadow_col=(18, 10, 6, 235), outline_w=7, extrude_dx=7, extrude_dy=9)
        draw_text_extruded(img, "PACK AN EXTRA PUNCH", W // 2 - 74, 1170, f_tag, fill_top=gold, outline_col=emerald_dark, shadow_col=(4, 22, 14, 190), outline_w=3, extrude_dx=3, extrude_dy=4)
        draw_text_extruded(img, "PERK-A-COLA", W // 2 - 74, 1246, f_footer, fill_top=cream, outline_col=emerald_dark, shadow_col=(4, 22, 14, 195), outline_w=4, extrude_dx=3, extrude_dy=4)
        draw_vintage_price_coin(img, 834, 1212, 72, bg_col=(14, 92, 60, 255), cream_col=cream, ink_col=emerald_dark, font_num=f_coin)
        draw_text_extruded(img, "3-WEAPON FIREPOWER", W // 2, 1422, f_sub, fill_top=cream, outline_col=emerald_dark, shadow_col=(4, 22, 14, 180), outline_w=3, extrude_dx=2, extrude_dy=3)

        weathered = apply_enamel_weathering(img.convert("RGB"), seed=303)
        weathered.resize((512, 768), Image.Resampling.LANCZOS).save(os.path.join(TEX_DIR, "perk_mule_kick.jpg"), "JPEG", quality=92, subsampling=0)

    # -------------------------------------------------------------------------
    # 4. PBR TEXTURE: boss_panzer_armor.jpg (512x512 seamless riveted hazard steel)
    # -------------------------------------------------------------------------
    def build_boss_panzer_armor():
        S = 512
        rng = random.Random(404)

        fbm_lo = seamless_fbm(S, octaves=((8, 0.40), (16, 0.30), (32, 0.20), (64, 0.10)), seed=401)
        fbm_hi = seamless_fbm(S, octaves=((32, 0.35), (64, 0.35), (128, 0.30)), seed=409)
        rust_n = seamless_fbm(S, octaves=((6, 0.35), (14, 0.35), (32, 0.20), (64, 0.10)), seed=419)
        fine = seamless_noise_layer(S, 256, seed=433)

        lo_b = fbm_lo.tobytes()
        hi_b = fbm_hi.tobytes()
        ru_b = rust_n.tobytes()
        fi_b = fine.tobytes()

        buf = bytearray(S * S * 3)
        idx = 0
        for y in range(S):
            in_hazard = 362 <= y < 442
            hazard_border = (358 <= y < 362) or (442 <= y < 446)
            for x in range(S):
                p = y * S + x
                n_lo = lo_b[p] / 255.0
                n_hi = hi_b[p] / 255.0
                n_ru = ru_b[p] / 255.0
                n_fi = fi_b[p] / 255.0

                metal = 52.0 + n_lo * 26.0 + (n_hi - 0.5) * 20.0 + (n_fi - 0.5) * 14.0
                r = metal * 0.96
                g = metal * 0.99
                b = metal * 1.04

                # Organic muted iron-oxide rust patches
                if n_ru > 0.65:
                    rt = min(0.75, (n_ru - 0.65) / 0.25)
                    r = r * (1.0 - rt) + (108.0 + n_hi * 28.0) * rt
                    g = g * (1.0 - rt) + (56.0 + n_hi * 16.0) * rt
                    b = b * (1.0 - rt) + (30.0 + n_hi * 10.0) * rt

                # Worn diagonal yellow/black hazard stripes (period 64px -> 8 seamless cycles!)
                if in_hazard:
                    chip = n_hi * 0.60 + n_ru * 0.45
                    if chip < 0.72:
                        is_yellow = ((x + y) % 64) < 32
                        wear = 0.74 + n_lo * 0.24
                        if is_yellow:
                            hy_r, hy_g, hy_b = 198.0 * wear, 146.0 * wear, 26.0 * wear
                        else:
                            hy_r, hy_g, hy_b = 24.0 * wear, 25.0 * wear, 27.0 * wear
                        blend = 0.86 if chip < 0.60 else 0.42
                        r = r * (1.0 - blend) + hy_r * blend
                        g = g * (1.0 - blend) + hy_g * blend
                        b = b * (1.0 - blend) + hy_b * blend
                elif hazard_border:
                    r *= 0.52
                    g *= 0.52
                    b *= 0.52

                buf[idx] = max(0, min(255, int(r)))
                buf[idx + 1] = max(0, min(255, int(g)))
                buf[idx + 2] = max(0, min(255, int(b)))
                idx += 3

        img = Image.frombytes("RGB", (S, S), bytes(buf)).convert("RGBA")

        h_seams = [0, 184, 354]
        v_segments = [
            (0, 0, 184), (256, 0, 184),
            (128, 184, 354), (384, 184, 354),
            (0, 354, 512), (256, 354, 512),
        ]

        # Soft dark grime/rust wash along welded plate seams
        def _seam_ao(d):
            for ys in h_seams:
                for dy in (-S, 0, S):
                    d.line([(0, ys + dy), (S, ys + dy)], fill=(28, 18, 12, 130), width=12)
            for xs, y0, y1 in v_segments:
                for dx in (-S, 0, S):
                    d.line([(xs + dx, y0), (xs + dx, y1)], fill=(28, 18, 12, 130), width=12)
        alpha_draw_overlay(img, _seam_ao, blur=3.5)

        # Lumpy forged weld beads along seams
        def _welds(d):
            for ys in h_seams:
                for ox in range(0, S, 6):
                    wy = ys + rng.randint(-1, 1)
                    for dy in (-S, 0, S):
                        d.ellipse((ox - 3, wy + dy - 3, ox + 4, wy + dy + 4), fill=(26, 28, 30, 210))
                        d.ellipse((ox - 2, wy + dy - 2, ox + 3, wy + dy + 2), fill=(102, 106, 112, 155))
                d.line([(0, ys), (S, ys)], fill=(18, 19, 21, 225), width=2)
            for xs, y0, y1 in v_segments:
                for oy in range(y0, y1, 6):
                    wx = xs + rng.randint(-1, 1)
                    for dx in (-S, 0, S):
                        d.ellipse((wx + dx - 3, oy - 3, wx + dx + 4, oy + 4), fill=(26, 28, 30, 210))
                        d.ellipse((wx + dx - 2, oy - 2, wx + dx + 2, oy + 3), fill=(102, 106, 112, 155))
                d.line([(xs, y0), (xs, y1)], fill=(18, 19, 21, 225), width=2)
        alpha_draw_overlay(img, _welds, blur=0.5)

        # Collect rivet coordinates
        rivet_coords = []
        for ys in h_seams:
            for rx in range(20, S, 32):
                rivet_coords.append((rx, (ys + 15) % S))
                rivet_coords.append((rx, (ys - 15) % S))
        for xs, y0, y1 in v_segments:
            for ry in range(y0 + 36, y1 - 22, 34):
                rivet_coords.append(((xs + 15) % S, ry))
                rivet_coords.append(((xs - 15) % S, ry))

        # Soft rust halos & downward oil/rust streaks around rivets (blurred!)
        def _rivet_halos(d):
            for rx, ry in rivet_coords:
                do_drip = rng.random() < 0.38
                lh = rng.randint(14, 38) if do_drip else 0
                for dx in (-S, 0, S):
                    for dy in (-S, 0, S):
                        px, py = rx + dx, ry + dy
                        if -20 <= px <= S + 20 and -20 <= py <= S + 20:
                            d.ellipse((px - 7, py - 6, px + 7, py + 8), fill=(68, 34, 16, 110))
                            if do_drip:
                                d.line([(px, py + 3), (px + rng.randint(-1, 1), py + 3 + lh)], fill=(72, 36, 16, 95), width=3)
        alpha_draw_overlay(img, _rivet_halos, blur=2.2)

        # Crisp steel hemispherical rivets matching rusted_metal.jpg scale
        def _rivets(d):
            for rx, ry in rivet_coords:
                for dx in (-S, 0, S):
                    for dy in (-S, 0, S):
                        px, py = rx + dx, ry + dy
                        if -12 <= px <= S + 12 and -12 <= py <= S + 12:
                            draw_3d_rivet_layer(d, px, py, 3.8, metal_hi=(168, 172, 178), metal_mid=(96, 100, 106), metal_lo=(34, 36, 40))
        alpha_draw_overlay(img, _rivets)

        # Subtle metallic battle scratches (low opacity + fine width!)
        def _scratches(d):
            for _ in range(70):
                x0, y0 = rng.randint(0, S - 1), rng.randint(0, S - 1)
                ang = rng.uniform(0, math.tau)
                ln = rng.uniform(10, 42)
                x1, y1 = x0 + math.cos(ang) * ln, y0 + math.sin(ang) * ln
                col = (160, 166, 174, rng.randint(36, 72)) if rng.random() < 0.6 else (18, 18, 20, rng.randint(55, 95))
                for dx in (-S, 0, S):
                    for dy in (-S, 0, S):
                        d.line([(x0 + dx, y0 + dy), (x1 + dx, y1 + dy)], fill=col, width=1)
        alpha_draw_overlay(img, _scratches, blur=0.4)

        img.convert("RGB").save(os.path.join(TEX_DIR, "boss_panzer_armor.jpg"), "JPEG", quality=92, subsampling=0)

    # -------------------------------------------------------------------------
    # 5. PBR TEXTURE: lab_tile_tex.jpg (512x512 seamless grimy containment lab tile)
    # -------------------------------------------------------------------------
    def build_lab_tile_tex():
        S = 512
        rng = random.Random(505)
        tiles_n = 4
        tile_sz = S // tiles_n  # 128x128

        fbm_grime = seamless_fbm(S, octaves=((8, 0.35), (16, 0.30), (32, 0.20), (64, 0.15)), seed=501)
        fbm_fine = seamless_fbm(S, octaves=((32, 0.4), (64, 0.35), (128, 0.25)), seed=511)
        g_b = fbm_grime.tobytes()
        f_b = fbm_fine.tobytes()

        tile_tones = {(tx, ty): (rng.uniform(-9.0, 9.0), rng.uniform(-7.0, 8.0), rng.uniform(-7.0, 7.0))
                      for ty in range(tiles_n) for tx in range(tiles_n)}

        buf = bytearray(S * S * 3)
        idx = 0
        for y in range(S):
            ty, ly = y // tile_sz, y % tile_sz
            for x in range(S):
                tx, lx = x // tile_sz, x % tile_sz
                p = y * S + x
                ng = g_b[p] / 255.0
                nf = f_b[p] / 255.0

                dist_edge = min(lx, ly, tile_sz - 1 - lx, tile_sz - 1 - ly)
                jitter = (nf - 0.5) * 2.2
                if dist_edge + jitter < 4.2:
                    gv = 28.0 + nf * 22.0 + ng * 14.0
                    r, g, b = gv * 0.94, gv * 1.00, gv * 0.88
                else:
                    bevel = 1.10 if (lx < 9 or ly < 9) else (0.86 if (lx > tile_sz - 10 or ly > tile_sz - 10) else 1.0)
                    edge_dirt = 1.0 - max(0.0, (20.0 - dist_edge) / 20.0) * 0.18
                    dr, dg, db = tile_tones[(tx, ty)]
                    r = (98.0 + dr) * bevel * edge_dirt + (ng - 0.5) * 28.0 + (nf - 0.5) * 14.0
                    g = (118.0 + dg) * bevel * edge_dirt + (ng - 0.5) * 28.0 + (nf - 0.5) * 14.0
                    b = (106.0 + db) * bevel * edge_dirt + (ng - 0.5) * 24.0 + (nf - 0.5) * 12.0
                    if ng < 0.35:
                        mt = (0.35 - ng) / 0.35
                        r = r * (1.0 - mt * 0.38) + 46.0 * (mt * 0.38)
                        g = g * (1.0 - mt * 0.25) + 64.0 * (mt * 0.25)
                        b = b * (1.0 - mt * 0.40) + 42.0 * (mt * 0.40)

                buf[idx] = max(0, min(255, int(r)))
                buf[idx + 1] = max(0, min(255, int(g)))
                buf[idx + 2] = max(0, min(255, int(b)))
                idx += 3

        img = Image.frombytes("RGB", (S, S), bytes(buf)).convert("RGBA")

        # Soft organic rust & mineral water-drip streaks blurred onto separate overlay!
        def _rust_drips(d):
            for ty in range(tiles_n):
                for tx in range(tiles_n):
                    gx, gy = tx * tile_sz, ty * tile_sz
                    for off_x in (rng.randint(-4, 6), rng.randint(24, tile_sz - 24)):
                        if rng.random() > 0.58:
                            continue
                        sx = (gx + off_x) % S
                        drip_len = rng.randint(36, 114)
                        rust_col = (rng.randint(88, 116), rng.randint(46, 62), rng.randint(24, 34))
                        for dy in range(0, drip_len, 3):
                            fade = (1.0 - dy / drip_len) ** 1.4
                            a = int(120 * fade)
                            w_d = max(1.0, 4.5 * fade + 1.0)
                            py = (gy + 4 + dy) % S
                            for dx_w in (-S, 0, S):
                                for dy_w in (-S, 0, S):
                                    if -12 <= sx + dx_w <= S + 12 and -12 <= py + dy_w <= S + 12:
                                        d.ellipse((sx + dx_w - w_d, py + dy_w - 2, sx + dx_w + w_d, py + dy_w + 3), fill=rust_col + (a,))
        alpha_draw_overlay(img, _rust_drips, blur=2.4)

        # Hairline ceramic cracks + chipped glaze corners on dedicated overlay
        def _cracks_chips(d):
            for _ in range(7):
                tx, ty = rng.randint(0, tiles_n - 1), rng.randint(0, tiles_n - 1)
                x0 = tx * tile_sz + rng.randint(10, tile_sz - 12)
                y0 = ty * tile_sz + rng.choice([5, tile_sz - 6])
                pts = [(x0, y0)]
                cx, cy = float(x0), float(y0)
                ang = rng.uniform(0.35, 2.75) if y0 % tile_sz < 20 else rng.uniform(-2.75, -0.35)
                for _s in range(rng.randint(4, 8)):
                    ang += rng.uniform(-0.45, 0.45)
                    cx += math.cos(ang) * rng.uniform(8, 20)
                    cy += math.sin(ang) * rng.uniform(8, 20)
                    pts.append((cx, cy))
                d.line([(px + 1, py + 1) for px, py in pts], fill=(165, 178, 168, 95), width=1)
                d.line(pts, fill=(22, 26, 22, 195), width=2)
            for _ in range(8):
                tx, ty = rng.randint(0, tiles_n - 1), rng.randint(0, tiles_n - 1)
                cx = tx * tile_sz + rng.choice([7, tile_sz - 8])
                cy = ty * tile_sz + rng.choice([7, tile_sz - 8])
                r_c = rng.randint(5, 10)
                poly = [(cx + math.cos(a) * r_c * rng.uniform(0.65, 1.15), cy + math.sin(a) * r_c * rng.uniform(0.65, 1.15))
                        for a in [k * math.tau / 7 for k in range(7)]]
                d.polygon(poly, fill=(64, 62, 54, 185), outline=(24, 26, 22, 195))
        alpha_draw_overlay(img, _cracks_chips, blur=0.4)

        img.convert("RGB").save(os.path.join(TEX_DIR, "lab_tile_tex.jpg"), "JPEG", quality=92, subsampling=0)

    # -------------------------------------------------------------------------
    # 6. PBR TEXTURE: helipad_asphalt.jpg (512x512 seamless cracked tarmac + oil + markings)
    # -------------------------------------------------------------------------
    def build_helipad_asphalt():
        S = 512
        rng = random.Random(606)

        fbm_macro = seamless_fbm(S, octaves=((6, 0.42), (12, 0.30), (24, 0.18), (48, 0.10)), seed=601)
        fbm_med = seamless_fbm(S, octaves=((24, 0.40), (48, 0.35), (96, 0.25)), seed=613)
        grit = seamless_noise_layer(S, 256, seed=629)
        oil_map = seamless_fbm(S, octaves=((6, 0.45), (12, 0.35), (28, 0.20)), seed=641)

        m_b = fbm_macro.tobytes()
        d_b = fbm_med.tobytes()
        g_b = grit.tobytes()
        o_b = oil_map.tobytes()

        buf = bytearray(S * S * 3)
        idx = 0
        for y in range(S):
            in_line = 48 <= y < 74
            for x in range(S):
                p = y * S + x
                nm = m_b[p] / 255.0
                nd = d_b[p] / 255.0
                ng = g_b[p] / 255.0
                no = o_b[p] / 255.0

                base_v = 39.0 + nm * 24.0 + (nd - 0.5) * 18.0 + (ng - 0.5) * 28.0
                if ng > 0.90:
                    base_v += 24.0
                elif ng < 0.08:
                    base_v -= 14.0

                r, g, b = base_v * 0.98, base_v * 1.00, base_v * 1.06

                # Heavily worn yellow-ochre helipad tarmac dashes (2 dashes per 512 -> seamless!)
                if in_line and ((x % 256) < 176):
                    paint_mask = nd * 0.55 + nm * 0.45
                    if paint_mask > 0.34:
                        strength = min(0.68, (paint_mask - 0.34) * 1.35)
                        edge_y = min(y - 48, 73 - y)
                        if edge_y < 4:
                            strength *= edge_y / 4.0
                        r = r * (1.0 - strength) + 172.0 * strength
                        g = g * (1.0 - strength) + 144.0 * strength
                        b = b * (1.0 - strength) + 62.0 * strength

                # Dark oil / aviation fuel puddles with subtle iridescent rim
                if no > 0.66:
                    ot = min(1.0, (no - 0.66) / 0.16)
                    r = r * (1.0 - ot * 0.58) + 14.0 * (ot * 0.58)
                    g = g * (1.0 - ot * 0.56) + 16.0 * (ot * 0.56)
                    b = b * (1.0 - ot * 0.48) + 22.0 * (ot * 0.48)
                    if 0.15 < ot < 0.62:
                        sh = math.sin((ot - 0.15) / 0.47 * math.pi) * 0.22
                        r += 24.0 * sh
                        g += 18.0 * sh
                        b += 42.0 * sh

                buf[idx] = max(0, min(255, int(r)))
                buf[idx + 1] = max(0, min(255, int(g)))
                buf[idx + 2] = max(0, min(255, int(b)))
                idx += 3

        img = Image.frombytes("RGB", (S, S), bytes(buf)).convert("RGBA")

        # Soft blurred tire/skid scuff streaks (properly alpha-composited!)
        def _skids(d):
            for _ in range(4):
                sy = rng.randint(96, S - 32)
                sx = rng.randint(0, S - 1)
                sl = rng.randint(100, 210)
                dy_s = rng.randint(-14, 14)
                w_s = rng.randint(10, 18)
                for dx in (-S, 0, S):
                    d.line([(sx + dx, sy), (sx + dx + sl, sy + dy_s)], fill=(12, 13, 16, 48), width=w_s)
        alpha_draw_overlay(img, _skids, blur=5.0)

        # Seamless branching dark asphalt cracks (properly alpha-composited!)
        def _cracks(d):
            def draw_wrapped_crack(x0, y0, angle, steps, width=2):
                cx, cy = float(x0), float(y0)
                ang = angle
                for _ in range(steps):
                    ang += rng.uniform(-0.48, 0.48)
                    step_l = rng.uniform(10.0, 22.0)
                    nx = cx + math.cos(ang) * step_l
                    ny = cy + math.sin(ang) * step_l
                    for dx in (-S, 0, S):
                        for dy in (-S, 0, S):
                            d.line([(cx + dx + 1, cy + dy + 1), (nx + dx + 1, ny + dy + 1)], fill=(86, 88, 92, 75), width=width + 2)
                            d.line([(cx + dx, cy + dy), (nx + dx, ny + dy)], fill=(10, 11, 13, 215), width=width)
                    if width > 1 and rng.random() < 0.22:
                        draw_wrapped_crack(nx % S, ny % S, ang + rng.choice([-0.8, 0.8]), max(3, steps // 2), width=1)
                    cx, cy = nx % S, ny % S

            for _ in range(5):
                draw_wrapped_crack(rng.randint(0, S - 1), rng.randint(0, S - 1), rng.uniform(0, math.tau), rng.randint(10, 18), width=2)
        alpha_draw_overlay(img, _cracks, blur=0.4)

        img.convert("RGB").save(os.path.join(TEX_DIR, "helipad_asphalt.jpg"), "JPEG", quality=92, subsampling=0)

    print(f"[textures] Generating 6 v2 high-res textures -> {TEX_DIR}")
    build_perk_phd_slider()
    build_perk_deadshot()
    build_perk_mule_kick()
    build_boss_panzer_armor()
    build_lab_tile_tex()
    build_helipad_asphalt()
    for fn in V2_TEXTURES:
        p = os.path.join(TEX_DIR, fn)
        sz = os.path.getsize(p)
        im = Image.open(p)
        print(f"  [TEX] {fn:24s} {im.size[0]}x{im.size[1]}  {sz / 1024.0:6.1f} KB")


# =============================================================================
# PART 2: BLENDER 4.0.2 CHARACTERS & PROPS BUILDERS (Three.js Y-up, +Z front)
# =============================================================================

def run_blender_pipeline():
    import bpy
    import bmesh
    from mathutils import Euler, Matrix, Vector

    # Auto-generate textures first via system python3 if any are missing
    missing_tex = [f for f in V2_TEXTURES if not os.path.exists(os.path.join(TEX_DIR, f))]
    if missing_tex:
        print(f"[v2] Missing textures {missing_tex}; invoking system python3 --textures...")
        subprocess.run(["python3", os.path.abspath(__file__), "--textures"], check=True)

    MAT_THREE_TO_BLENDER = Matrix.Rotation(math.pi * 0.5, 4, "X")

    def v3(x: float, y_up: float, z_front: float) -> Vector:
        """Convert Three.js (X, Y_up, Z_front) to Blender Z-up (X, -Z_front, Y_up)."""
        return Vector((x, -z_front, y_up))

    def clear_scene():
        bpy.ops.wm.read_factory_settings(use_empty=True)
        if not bpy.context.scene:
            bpy.data.scenes.new("Scene")
        bpy.context.scene.unit_settings.system = "METRIC"
        bpy.context.scene.unit_settings.scale_length = 1.0

    def make_pbr_mat(
        name: str,
        color=(0.5, 0.5, 0.5),
        metallic=0.0,
        roughness=0.5,
        emission=None,
        emission_strength=0.0,
        coat=0.0,
        coat_roughness=0.15,
        sheen=0.0,
        alpha=1.0,
    ):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = (color[0], color[1], color[2], 1.0)
        bsdf.inputs["Metallic"].default_value = metallic
        bsdf.inputs["Roughness"].default_value = roughness
        if emission is not None and emission_strength > 0.0:
            bsdf.inputs["Emission Color"].default_value = (emission[0], emission[1], emission[2], 1.0)
            bsdf.inputs["Emission Strength"].default_value = emission_strength
        if coat > 0.0 and "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = coat
            bsdf.inputs["Coat Roughness"].default_value = coat_roughness
        if sheen > 0.0 and "Sheen Weight" in bsdf.inputs:
            bsdf.inputs["Sheen Weight"].default_value = sheen
        if alpha < 1.0:
            bsdf.inputs["Alpha"].default_value = alpha
            mat.blend_method = "BLEND"
        return mat

    def make_tex_mat(
        name: str,
        tex_filename: str,
        roughness=0.65,
        metallic=0.0,
        emit_strength=0.0,
        coat=0.0,
        tint=None,
    ):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        nt = mat.node_tree
        bsdf = nt.nodes.get("Principled BSDF")
        bsdf.inputs["Metallic"].default_value = metallic
        bsdf.inputs["Roughness"].default_value = roughness
        if coat > 0.0 and "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = coat

        tex_path = os.path.join(TEX_DIR, tex_filename)
        if os.path.exists(tex_path):
            img = bpy.data.images.load(tex_path, check_existing=True)
            img.colorspace_settings.name = "sRGB"
            img.pack()
            tex_node = nt.nodes.new("ShaderNodeTexImage")
            tex_node.image = img
            tex_node.location = (-420, 220)
            if tint is not None:
                mix = nt.nodes.new("ShaderNodeMix")
                mix.data_type = "RGBA"
                mix.blend_type = "MULTIPLY"
                mix.inputs["Factor"].default_value = 1.0
                mix.inputs["B"].default_value = (tint[0], tint[1], tint[2], 1.0)
                nt.links.new(tex_node.outputs["Color"], mix.inputs["A"])
                nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
            else:
                nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
            if emit_strength > 0.0:
                nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Emission Color"])
                bsdf.inputs["Emission Strength"].default_value = emit_strength
        else:
            print(f"[WARN] Missing texture: {tex_path}")
        return mat

    def export_prop_glb(filename: str):
        os.makedirs(MODEL_DIR, exist_ok=True)
        out_path = os.path.join(MODEL_DIR, filename)
        bpy.ops.export_scene.gltf(
            filepath=out_path,
            export_format="GLB",
            export_yup=True,
            export_apply=True,
            export_materials="EXPORT",
            export_texcoords=True,
            export_normals=True,
            export_image_format="AUTO",
        )
        return out_path

    # -------------------------------------------------------------------------
    # Sculpted BMesh Builder (authored in Three.js Y-up, +Z front space!)
    # -------------------------------------------------------------------------
    class MeshBuilder:
        def __init__(self, name: str, materials: list):
            self.name = name
            self.materials = list(materials)
            self.bm = bmesh.new()
            self.uv_layer = self.bm.loops.layers.uv.verify()

        def _apply_xform(self, verts, center=(0, 0, 0), rot_euler=(0, 0, 0)):
            cx, cy, cz = center
            if rot_euler != (0, 0, 0):
                rmat = Euler(rot_euler, "XYZ").to_matrix().to_4x4()
                tmat = Matrix.Translation(Vector((cx, cy, cz))) @ rmat
            else:
                tmat = Matrix.Translation(Vector((cx, cy, cz)))
            bmesh.ops.transform(self.bm, matrix=tmat, verts=verts)

        def add_box(self, center, size, bevel=0.0, bevel_segs=1, rot_euler=(0, 0, 0), mat_idx=0):
            sx, sy, sz = size
            ret = bmesh.ops.create_cube(self.bm, size=1.0)
            verts = ret["verts"]
            for v in verts:
                v.co.x *= sx
                v.co.y *= sy
                v.co.z *= sz
            if bevel > 0.0:
                max_b = min(sx, sy, sz) * 0.42
                b = min(bevel, max_b)
                edges = list({e for v in verts for e in v.link_edges})
                bev = bmesh.ops.bevel(
                    self.bm, geom=edges, offset=b, segments=bevel_segs,
                    profile=0.5, affect="EDGES", clamp_overlap=True,
                )
                verts = [v for v in (set(verts) | set(bev.get("verts", []))) if v.is_valid]
            faces = list({f for v in verts for f in v.link_faces if f.is_valid})
            for f in faces:
                f.material_index = mat_idx
                f.smooth = True
            self._apply_xform(verts, center=center, rot_euler=rot_euler)
            return faces

        def add_sphere(self, center, radii, u_segs=14, v_segs=10, deform_fn=None, rot_euler=(0, 0, 0), mat_idx=0):
            rx, ry, rz = radii if isinstance(radii, (tuple, list)) else (radii, radii, radii)
            ret = bmesh.ops.create_uvsphere(self.bm, u_segments=u_segs, v_segments=v_segs, radius=1.0)
            verts = ret["verts"]
            rot_poles = Matrix.Rotation(math.pi * 0.5, 4, "X")
            for v in verts:
                p = rot_poles @ v.co
                p = Vector((p.x * rx, p.y * ry, p.z * rz))
                if deform_fn is not None:
                    p = deform_fn(p)
                v.co = p
            faces = list({f for v in verts for f in v.link_faces})
            for f in faces:
                f.material_index = mat_idx
                f.smooth = True
            self._apply_xform(verts, center=center, rot_euler=rot_euler)
            return faces

        def add_cylinder_between(self, p0, p1, r0, r1=None, segs=12, cap_ends=True, bevel_caps=0.0, mat_idx=0, smooth=True):
            if r1 is None:
                r1 = r0
            v0, v1 = Vector(p0), Vector(p1)
            axis = v1 - v0
            length = axis.length
            if length < 1e-6:
                return []
            ret = bmesh.ops.create_cone(
                self.bm, cap_ends=cap_ends, cap_tris=False, segments=segs,
                radius1=r0, radius2=r1, depth=length,
            )
            verts = ret["verts"]
            if bevel_caps > 0.0 and cap_ends:
                cap_edges = [
                    e for e in {e for v in verts for e in v.link_edges}
                    if abs(e.verts[0].co.z - e.verts[1].co.z) < 1e-4
                    and abs(abs(e.verts[0].co.z) - length * 0.5) < 1e-3
                ]
                if cap_edges:
                    bev = bmesh.ops.bevel(
                        self.bm, geom=cap_edges,
                        offset=min(bevel_caps, min(r0, r1) * 0.4, length * 0.25),
                        segments=1, profile=0.5, affect="EDGES", clamp_overlap=True,
                    )
                    verts = [v for v in (set(verts) | set(bev.get("verts", []))) if v.is_valid]
            faces = list({f for v in verts for f in v.link_faces if f.is_valid})
            for f in faces:
                f.material_index = mat_idx
                f.smooth = smooth
            quat = Vector((0, 0, 1)).rotation_difference(axis.normalized())
            xform = Matrix.Translation((v0 + v1) * 0.5) @ quat.to_matrix().to_4x4()
            bmesh.ops.transform(self.bm, matrix=xform, verts=verts)
            return faces

        def add_crystal_spire(self, p0, p1, r_base, sides=6, mat_idx=0):
            """Faceted Element-115 glowing crystal prism tapering cleanly to a sharp apex."""
            v0, v1 = Vector(p0), Vector(p1)
            axis = v1 - v0
            length = axis.length
            if length < 1e-6:
                return
            d = axis.normalized()
            ref = Vector((1, 0, 0)) if abs(d.x) < 0.85 else Vector((0, 0, 1))
            u = (ref - d * ref.dot(d)).normalized()
            w = d.cross(u).normalized()

            p_mid = v0 + axis * 0.72
            r_mid = r_base * 0.78
            r_bot = [self.bm.verts.new(v0 + (u * math.cos(a) + w * math.sin(a)) * r_base)
                     for a in [k * math.tau / sides for k in range(sides)]]
            r_up = [self.bm.verts.new(p_mid + (u * math.cos(a + 0.08) + w * math.sin(a + 0.08)) * r_mid)
                    for a in [k * math.tau / sides for k in range(sides)]]
            v_tip = self.bm.verts.new(v1)

            faces = []
            for k in range(sides):
                kn = (k + 1) % sides
                f1 = self.bm.faces.new((r_bot[k], r_bot[kn], r_up[kn], r_up[k]))
                f2 = self.bm.faces.new((r_up[k], r_up[kn], v_tip))
                for f in (f1, f2):
                    f.material_index = mat_idx
                    f.smooth = False
                    faces.append(f)
            f_cap = self.bm.faces.new(list(reversed(r_bot)))
            f_cap.material_index = mat_idx
            f_cap.smooth = False
            faces.append(f_cap)
            bmesh.ops.recalc_face_normals(self.bm, faces=faces)

        def add_loft(self, rings, cap_start=True, cap_end=True, mat_idx=0, smooth=True):
            if len(rings) < 2:
                return []
            n = len(rings[0])
            bm_rings = [[self.bm.verts.new(Vector(p)) for p in ring] for ring in rings]
            created = []
            for i in range(len(bm_rings) - 1):
                rA, rB = bm_rings[i], bm_rings[i + 1]
                for j in range(n):
                    jn = (j + 1) % n
                    try:
                        f = self.bm.faces.new((rA[j], rA[jn], rB[jn], rB[j]))
                        f.material_index = mat_idx
                        f.smooth = smooth
                        created.append(f)
                    except ValueError:
                        pass
            if cap_start:
                vc = self.bm.verts.new(sum((Vector(p) for p in rings[0]), Vector()) / n)
                for j in range(n):
                    jn = (j + 1) % n
                    try:
                        f = self.bm.faces.new((bm_rings[0][jn], bm_rings[0][j], vc))
                        f.material_index = mat_idx
                        f.smooth = smooth
                        created.append(f)
                    except ValueError:
                        pass
            if cap_end:
                vc = self.bm.verts.new(sum((Vector(p) for p in rings[-1]), Vector()) / n)
                for j in range(n):
                    jn = (j + 1) % n
                    try:
                        f = self.bm.faces.new((bm_rings[-1][j], bm_rings[-1][jn], vc))
                        f.material_index = mat_idx
                        f.smooth = smooth
                        created.append(f)
                    except ValueError:
                        pass
            if created:
                bmesh.ops.recalc_face_normals(self.bm, faces=created)
            return created

        def add_torus(self, center, major_r, minor_r, major_segs=22, minor_segs=8, axis="Y", mat_idx=0):
            rings = []
            for i in range(major_segs):
                phi = math.tau * i / major_segs
                cp, sp = math.cos(phi), math.sin(phi)
                ring = []
                for j in range(minor_segs):
                    theta = math.tau * j / minor_segs
                    ct, st = math.cos(theta), math.sin(theta)
                    r = major_r + minor_r * ct
                    if axis == "Y":
                        p = Vector((r * cp, minor_r * st, r * sp))
                    elif axis == "X":
                        p = Vector((minor_r * st, r * cp, r * sp))
                    else:
                        p = Vector((r * cp, r * sp, minor_r * st))
                    ring.append(p + Vector(center))
                rings.append(ring)
            bm_rings = [[self.bm.verts.new(p) for p in ring] for ring in rings]
            faces = []
            for i in range(major_segs):
                rA, rB = bm_rings[i], bm_rings[(i + 1) % major_segs]
                for j in range(minor_segs):
                    jn = (j + 1) % minor_segs
                    try:
                        f = self.bm.faces.new((rA[j], rA[jn], rB[jn], rB[j]))
                        f.material_index = mat_idx
                        f.smooth = True
                        faces.append(f)
                    except ValueError:
                        pass
            if faces:
                bmesh.ops.recalc_face_normals(self.bm, faces=faces)
            return faces

        def transform_all(self, matrix: Matrix):
            bmesh.ops.transform(self.bm, matrix=matrix, verts=self.bm.verts)

        def get_y_bounds(self):
            ys = [v.co.y for v in self.bm.verts]
            return (min(ys), max(ys)) if ys else (0.0, 0.0)

        def apply_box_uvs(self, scale=1.0):
            self.bm.faces.ensure_lookup_table()
            for f in self.bm.faces:
                n = f.normal
                ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
                for loop in f.loops:
                    co = loop.vert.co
                    if ay >= ax and ay >= az:
                        u, v = co.x * scale, co.z * scale
                    elif ax >= ay and ax >= az:
                        u, v = co.z * scale, co.y * scale
                    else:
                        u, v = co.x * scale, co.y * scale
                    loop[self.uv_layer].uv = (u, v)

        def build_object(self, pivot=(0.0, 0.0, 0.0), parent=None, uv_scale=1.4, auto_smooth_deg=45.0):
            self.bm.normal_update()
            self.apply_box_uvs(scale=uv_scale)
            bmesh.ops.transform(self.bm, matrix=MAT_THREE_TO_BLENDER, verts=self.bm.verts)
            self.bm.normal_update()

            mesh = bpy.data.meshes.new(self.name + "_Mesh")
            self.bm.to_mesh(mesh)
            self.bm.free()

            for mat in self.materials:
                mesh.materials.append(mat)
            mesh.use_auto_smooth = True
            mesh.auto_smooth_angle = math.radians(auto_smooth_deg)

            obj = bpy.data.objects.new(self.name, mesh)
            bpy.context.scene.collection.objects.link(obj)
            obj.location = v3(pivot[0], pivot[1], pivot[2])
            obj.rotation_euler = (0.0, 0.0, 0.0)
            obj.scale = (1.0, 1.0, 1.0)
            if parent is not None:
                obj.parent = parent
            return obj

    def ellipse_ring(center, rx, rz, segs=14, deform_fn=None):
        cx, cy, cz = center
        pts = []
        for i in range(segs):
            a = math.tau * i / segs
            lx, ly, lz = math.cos(a) * rx, 0.0, math.sin(a) * rz
            if deform_fn is not None:
                lx, ly, lz = deform_fn(a, lx, ly, lz)
            pts.append(Vector((cx + lx, cy + ly, cz + lz)))
        return pts

    # =========================================================================
    # 1. PANZER SOLDAT (~2.55m tall, boss_panzer_armor.jpg, facing +Z, Y=0)
    #    Nodes: Torso -> Head [Visor, EyeL, EyeR], ChestCore, Jetpack, ArmL, ArmR; LegL, LegR
    # =========================================================================
    def build_panzer_soldat():
        clear_scene()
        m_armor = make_tex_mat("Mat_PanzerArmor", "boss_panzer_armor.jpg", roughness=0.40, metallic=0.82)
        m_iron = make_pbr_mat("Mat_PanzerDarkIron", (0.09, 0.098, 0.112), roughness=0.35, metallic=0.90)
        m_suit = make_tex_mat("Mat_PanzerUnderSuit", "zombie_coat.jpg", roughness=0.84, metallic=0.05)
        m_brass = make_pbr_mat("Mat_PanzerBrass", (0.60, 0.42, 0.14), roughness=0.28, metallic=0.88)
        m_red = make_pbr_mat("Mat_PanzerFuelRed", (0.58, 0.08, 0.05), roughness=0.38, metallic=0.32)
        m_core = make_pbr_mat(
            "Mat_PanzerCore", (1.0, 0.58, 0.06), roughness=0.15,
            emission=(1.0, 0.48, 0.03), emission_strength=4.6,
        )
        m_visor = make_pbr_mat(
            "Mat_PanzerVisor", (1.0, 0.36, 0.05), roughness=0.12,
            emission=(1.0, 0.30, 0.03), emission_strength=3.8,
        )
        m_eye = make_pbr_mat(
            "Mat_PanzerEye", (1.0, 0.78, 0.14), roughness=0.10,
            emission=(1.0, 0.72, 0.08), emission_strength=5.2,
        )
        m_arc = make_pbr_mat(
            "Mat_PanzerArcCyan", (0.10, 0.90, 1.0), roughness=0.12,
            emission=(0.06, 0.86, 1.0), emission_strength=4.4,
        )
        m_flame = make_pbr_mat(
            "Mat_PanzerFlameCore", (1.0, 0.45, 0.04), roughness=0.16,
            emission=(1.0, 0.40, 0.02), emission_strength=4.2,
        )
        mats = [m_armor, m_iron, m_suit, m_brass, m_red, m_core, m_visor, m_eye, m_arc, m_flame]

        # --- TORSO (pivot at waist Y = 1.24) ---
        tb = MeshBuilder("Torso", mats)
        under_rings = [
            ellipse_ring((0, -0.18, 0.0), 0.32, 0.23, segs=16),
            ellipse_ring((0,  0.04, 0.0), 0.31, 0.22, segs=16),
            ellipse_ring((0,  0.34, 0.01), 0.39, 0.27, segs=16),
            ellipse_ring((0,  0.64, 0.01), 0.43, 0.28, segs=16),
            ellipse_ring((0,  0.76, 0.01), 0.26, 0.19, segs=16),
        ]
        tb.add_loft(under_rings, cap_start=True, cap_end=True, mat_idx=2)

        # Massive beveled riveted Panzer chest cuirass (textured with boss_panzer_armor.jpg!)
        tb.add_box((0.0, 0.42, 0.15), (0.74, 0.56, 0.28), bevel=0.048, bevel_segs=2, mat_idx=0)
        tb.add_box((0.0, 0.48, 0.25), (0.58, 0.36, 0.14), bevel=0.036, bevel_segs=2, mat_idx=0)
        # Upper collar armor shield + hydraulic collar pistons
        tb.add_torus((0.0, 0.74, 0.02), 0.215, 0.056, major_segs=18, minor_segs=8, axis="Y", mat_idx=1)
        for side in (-1, 1):
            tb.add_cylinder_between((side * 0.22, 0.56, 0.14), (side * 0.18, 0.76, 0.08), 0.026, 0.022, segs=8, mat_idx=3)

        # Layered abdominal plates, waist belt canisters & armored hip tassets
        tb.add_box((0.0, 0.06, 0.16), (0.58, 0.18, 0.22), bevel=0.026, bevel_segs=2, mat_idx=1)
        tb.add_box((0.0, -0.14, 0.19), (0.22, 0.26, 0.09), bevel=0.022, rot_euler=(-0.10, 0, 0), mat_idx=0)
        for side in (-1, 1):
            tb.add_box((side * 0.27, -0.11, 0.13), (0.24, 0.28, 0.075), bevel=0.018, rot_euler=(-0.12, side * 0.28, 0), mat_idx=0)
            tb.add_cylinder_between((side * 0.33, 0.06, 0.04), (side * 0.33, 0.06, -0.14), 0.048, 0.048, segs=10, bevel_caps=0.006, mat_idx=3)

        # Colossal Layered Panzer Shoulder Pauldrons with Rivets & Hazard Armor
        for side in (-1, 1):
            tb.add_box((side * 0.52, 0.64, 0.00), (0.34, 0.28, 0.42), bevel=0.052, bevel_segs=2, rot_euler=(0.0, 0.0, -side * 0.26), mat_idx=0)
            tb.add_box((side * 0.56, 0.72, 0.00), (0.26, 0.14, 0.34), bevel=0.030, bevel_segs=2, rot_euler=(0.0, 0.0, -side * 0.32), mat_idx=1)
            for rz in (-0.12, 0.0, 0.12):
                tb.add_sphere((side * 0.63, 0.76, rz), 0.018, u_segs=8, v_segs=6, mat_idx=3)
        torso_obj = tb.build_object(pivot=(0.0, 1.24, 0.0), uv_scale=1.35, auto_smooth_deg=42.0)

        # --- CHESTCORE (child of Torso, glowing amber fusion reactor core!) ---
        cb = MeshBuilder("ChestCore", mats)
        cb.add_torus((0.0, 0.0, 0.012), 0.135, 0.028, major_segs=20, minor_segs=8, axis="Z", mat_idx=3)
        cb.add_torus((0.0, 0.0, 0.024), 0.105, 0.014, major_segs=18, minor_segs=8, axis="Z", mat_idx=1)
        cb.add_sphere((0.0, 0.0, 0.002), (0.112, 0.112, 0.054), u_segs=16, v_segs=10, mat_idx=5)
        for ang in (0.0, math.pi * 0.5, math.pi * 0.25, -math.pi * 0.25):
            c, s = math.cos(ang), math.sin(ang)
            cb.add_cylinder_between((-0.122 * c, -0.122 * s, 0.044), (0.122 * c, 0.122 * s, 0.044), 0.011, 0.011, segs=6, mat_idx=1)
        cb.build_object(pivot=(0.0, 0.44, 0.31), parent=torso_obj, uv_scale=2.0, auto_smooth_deg=42.0)

        # --- JETPACK (child of Torso, twin heavy thrusters on back!) ---
        jb = MeshBuilder("Jetpack", mats)
        # Central armored fusion fuel pack
        jb.add_box((0.0, 0.02, -0.04), (0.46, 0.56, 0.26), bevel=0.040, bevel_segs=2, mat_idx=0)
        jb.add_box((0.0, 0.18, -0.16), (0.30, 0.26, 0.08), bevel=0.018, mat_idx=1)
        jb.add_box((0.0, 0.04, -0.18), (0.14, 0.24, 0.03), bevel=0.006, mat_idx=5)  # Rear reactor vent glow
        # Twin massive thruster pods + flared exhaust nozzles + tall exhaust stacks
        for side in (-1, 1):
            # Armored turbine housing cylinder
            jb.add_cylinder_between((side * 0.24, 0.26, -0.06), (side * 0.27, -0.22, -0.12), 0.115, 0.105, segs=14, bevel_caps=0.012, mat_idx=0)
            # Brass reinforcement collar rings
            jb.add_torus((side * 0.255, 0.12, -0.08), 0.118, 0.014, major_segs=16, minor_segs=6, axis="Y", mat_idx=3)
            jb.add_torus((side * 0.265, -0.14, -0.11), 0.112, 0.014, major_segs=16, minor_segs=6, axis="Y", mat_idx=3)
            # Flared iron afterburner nozzle cone pointing down-back
            jb.add_cylinder_between((side * 0.27, -0.20, -0.12), (side * 0.29, -0.36, -0.16), 0.095, 0.132, segs=14, cap_ends=True, mat_idx=1)
            # Glowing orange-amber thruster exhaust core inside nozzle!
            jb.add_sphere((side * 0.285, -0.34, -0.155), (0.092, 0.055, 0.092), u_segs=12, v_segs=8, mat_idx=9)
            # Twin tall dorsal exhaust stacks reaching up behind shoulders
            jb.add_cylinder_between((side * 0.17, 0.24, -0.08), (side * 0.20, 0.72, -0.14), 0.044, 0.038, segs=10, bevel_caps=0.006, mat_idx=1)
            jb.add_torus((side * 0.20, 0.70, -0.14), 0.048, 0.011, major_segs=12, minor_segs=6, axis="Y", mat_idx=3)
            # Red fuel tank tube beside thruster
            jb.add_cylinder_between((side * 0.14, -0.16, -0.18), (side * 0.14, 0.20, -0.18), 0.044, 0.044, segs=10, bevel_caps=0.008, mat_idx=4)
        jb.build_object(pivot=(0.0, 0.42, -0.28), parent=torso_obj, uv_scale=1.5, auto_smooth_deg=42.0)

        # --- HEAD (child of Torso, pivot at neck (0, 0.76, 0.02) -> world Y = 2.00; top reaches 2.55m!) ---
        hb = MeshBuilder("Head", mats)
        helm_rings = [
            ellipse_ring((0, 0.00, 0.015), 0.195, 0.212, segs=16),
            ellipse_ring((0, 0.15, 0.022), 0.208, 0.226, segs=16),
            ellipse_ring((0, 0.30, 0.018), 0.204, 0.220, segs=16),
            ellipse_ring((0, 0.42, 0.010), 0.168, 0.180, segs=16),
            ellipse_ring((0, 0.50, 0.005), 0.095, 0.105, segs=16),
        ]
        hb.add_loft(helm_rings, cap_start=True, cap_end=True, mat_idx=0)
        # Welded steel mohawk crest up to local Y = 0.55 (-> world Y = 2.55m!)
        hb.add_box((0.0, 0.46, 0.01), (0.066, 0.18, 0.36), bevel=0.018, bevel_segs=1, mat_idx=1)
        # Armored brow overhang hood above visor
        hb.add_box((0.0, 0.315, 0.195), (0.32, 0.068, 0.12), bevel=0.016, bevel_segs=1, rot_euler=(0.14, 0, 0), mat_idx=1)
        # Protective cage bars in front of visor
        for sx in (-0.088, 0.0, 0.088):
            hb.add_box((sx, 0.245, 0.245), (0.018, 0.088, 0.016), bevel=0.004, mat_idx=1)
        # Heavy chin respirator mask & twin cheek filter canisters + copper hoses
        hb.add_box((0.0, 0.095, 0.22), (0.20, 0.115, 0.085), bevel=0.018, mat_idx=1)
        for gx in (-0.055, 0.0, 0.055):
            hb.add_box((gx, 0.095, 0.264), (0.022, 0.082, 0.014), bevel=0.003, mat_idx=3)
        for side in (-1, 1):
            hb.add_cylinder_between((side * 0.185, 0.22, 0.01), (side * 0.24, 0.22, 0.01), 0.072, 0.060, segs=12, bevel_caps=0.008, mat_idx=1)
            hb.add_cylinder_between((side * 0.135, 0.10, 0.19), (side * 0.185, 0.05, 0.10), 0.024, 0.024, segs=8, mat_idx=3)
            hb.add_sphere((side * 0.155, 0.14, 0.205), 0.018, u_segs=6, v_segs=5, mat_idx=3)
        head_obj = hb.build_object(pivot=(0.0, 0.76, 0.02), parent=torso_obj, uv_scale=1.9, auto_smooth_deg=40.0)

        # --- VISOR, EYEL, EYER (children of Head!) ---
        vb = MeshBuilder("Visor", [m_visor])
        vb.add_box((0.0, 0.0, 0.0), (0.265, 0.078, 0.048), bevel=0.014, bevel_segs=1, mat_idx=0)
        vb.build_object(pivot=(0.0, 0.245, 0.212), parent=head_obj, uv_scale=1.0, auto_smooth_deg=35.0)

        for ename, sx in (("EyeL", 0.068), ("EyeR", -0.068)):
            eb = MeshBuilder(ename, [m_eye])
            eb.add_sphere((0.0, 0.0, 0.0), (0.028, 0.024, 0.024), u_segs=10, v_segs=8, mat_idx=0)
            eb.build_object(pivot=(sx, 0.245, 0.232), parent=head_obj, uv_scale=1.0, auto_smooth_deg=60.0)

        # --- ARML: Heavy Hydraulic Shock Claw (child of Torso, pivot (+0.52, 0.56, 0.0)) ---
        al = MeshBuilder("ArmL", mats)
        al.add_loft([
            ellipse_ring((0.0,  0.04, 0.00), 0.125, 0.132, segs=12),
            ellipse_ring((0.0, -0.22, 0.00), 0.118, 0.122, segs=12),
            ellipse_ring((0.0, -0.44, 0.02), 0.108, 0.112, segs=12),
        ], cap_start=True, cap_end=True, mat_idx=2)
        al.add_box((0.03, -0.20, 0.0), (0.24, 0.34, 0.26), bevel=0.036, bevel_segs=1, mat_idx=0)
        al.add_sphere((0.0, -0.44, -0.02), (0.128, 0.120, 0.128), u_segs=10, v_segs=8, mat_idx=1)
        # Massive shock-claw gauntlet forearm + twin brass hydraulic pistons
        al.add_box((0.0, -0.66, 0.05), (0.26, 0.40, 0.27), bevel=0.040, bevel_segs=1, rot_euler=(-0.14, 0, 0), mat_idx=0)
        for ox in (-0.135, 0.135):
            al.add_cylinder_between((ox, -0.44, 0.00), (ox, -0.82, 0.07), 0.026, 0.022, segs=8, mat_idx=3)
        # Rotating industrial claw wrist collar & glowing cyan Tesla shock coil core!
        al.add_cylinder_between((0.0, -0.82, 0.08), (0.0, -0.94, 0.11), 0.135, 0.125, segs=12, bevel_caps=0.010, mat_idx=1)
        al.add_sphere((0.0, -0.96, 0.12), (0.072, 0.072, 0.072), u_segs=12, v_segs=8, mat_idx=8)
        # 3 Massive Articulated Curved Hydraulic Pincer Claws!
        claw_angles = (0.0, 2.1, -2.1)
        for ca in claw_angles:
            cx, cz = math.cos(ca) * 0.105, math.sin(ca) * 0.105
            p_base = (cx, -0.93, 0.11 + cz)
            p_knuckle = (cx * 1.45, -1.08, 0.15 + cz * 1.45)
            p_tip = (cx * 0.45, -1.24, 0.19 + cz * 0.45)
            al.add_cylinder_between(p_base, p_knuckle, 0.036, 0.028, segs=8, mat_idx=1)
            al.add_sphere(p_knuckle, 0.034, u_segs=8, v_segs=6, mat_idx=3)
            al.add_cylinder_between(p_knuckle, p_tip, 0.028, 0.008, segs=8, mat_idx=0)
        al.build_object(pivot=(0.52, 0.56, 0.0), parent=torso_obj, uv_scale=1.6, auto_smooth_deg=42.0)

        # --- ARMR: Armored Flamethrower Barrel & Fuel Canister (child of Torso, pivot (-0.52, 0.56, 0.0)) ---
        ar = MeshBuilder("ArmR", mats)
        ar.add_loft([
            ellipse_ring((0.0,  0.04, 0.00), 0.125, 0.132, segs=12),
            ellipse_ring((0.0, -0.22, 0.00), 0.118, 0.122, segs=12),
            ellipse_ring((0.0, -0.44, 0.02), 0.108, 0.112, segs=12),
        ], cap_start=True, cap_end=True, mat_idx=2)
        ar.add_box((-0.03, -0.20, 0.0), (0.24, 0.34, 0.26), bevel=0.036, bevel_segs=1, mat_idx=0)
        ar.add_sphere((0.0, -0.44, -0.02), (0.128, 0.120, 0.128), u_segs=10, v_segs=8, mat_idx=1)
        # Armored Flamethrower Forearm Chassis pointing down-forward!
        ar.add_box((0.0, -0.66, 0.08), (0.25, 0.40, 0.28), bevel=0.036, bevel_segs=1, rot_euler=(-0.22, 0, 0), mat_idx=0)
        # Twin Pressurized Red & Brass Napalm Fuel Canisters strapped to outer & top forearm!
        for cx, cz in ((-0.155, 0.05), (-0.11, 0.19)):
            ar.add_cylinder_between((cx, -0.46, cz), (cx, -0.86, cz + 0.09), 0.062, 0.062, segs=12, bevel_caps=0.010, mat_idx=4)
            ar.add_torus((cx, -0.56, cz + 0.02), 0.066, 0.010, major_segs=14, minor_segs=6, axis="Y", mat_idx=3)
            ar.add_torus((cx, -0.76, cz + 0.07), 0.066, 0.010, major_segs=14, minor_segs=6, axis="Y", mat_idx=3)
        # Heavy Perforated Flamethrower Barrel Shroud + Inner Fuel Pipe + Pilot Flame Igniter!
        ar.add_cylinder_between((0.0, -0.82, 0.13), (0.0, -1.24, 0.25), 0.082, 0.074, segs=14, bevel_caps=0.008, mat_idx=1)
        ar.add_cylinder_between((0.0, -0.84, 0.13), (0.0, -1.32, 0.28), 0.044, 0.040, segs=12, mat_idx=3)
        for bi in range(4):
            t = 0.22 + bi * 0.20
            ar.add_torus((0.0, -0.82 - 0.42 * t, 0.13 + 0.12 * t), 0.086, 0.010, major_segs=14, minor_segs=6, axis="Y", mat_idx=0)
        # Underslung ignition bracket & glowing pilot flame tip!
        ar.add_cylinder_between((0.0, -1.16, 0.14), (0.0, -1.34, 0.21), 0.016, 0.012, segs=8, mat_idx=3)
        ar.add_sphere((0.0, -1.34, 0.27), (0.042, 0.048, 0.042), u_segs=10, v_segs=8, mat_idx=9)
        ar.build_object(pivot=(-0.52, 0.56, 0.0), parent=torso_obj, uv_scale=1.6, auto_smooth_deg=42.0)

        # --- LEGL & LEGR (root-level, pivots (±0.21, 1.16, 0.0), boots strictly at Y = 0.0!) ---
        for lname, side in (("LegL", 1.0), ("LegR", -1.0)):
            lb = MeshBuilder(lname, mats)
            lb.add_loft([
                ellipse_ring((0.0,  0.04, 0.00), 0.158, 0.168, segs=12),
                ellipse_ring((0.0, -0.26, 0.01), 0.144, 0.152, segs=12),
                ellipse_ring((0.0, -0.52, 0.01), 0.130, 0.138, segs=12),
                ellipse_ring((0.0, -0.92, 0.00), 0.126, 0.135, segs=12),
            ], cap_start=True, cap_end=True, mat_idx=2)
            # Riveted Panzer armor thigh plate (boss_panzer_armor.jpg!)
            lb.add_box((side * 0.02, -0.24, 0.03), (0.29, 0.40, 0.30), bevel=0.040, bevel_segs=1, mat_idx=0)
            # Hydraulic outer leg strut
            lb.add_cylinder_between((side * 0.16, -0.10, -0.02), (side * 0.16, -0.82, -0.02), 0.028, 0.024, segs=8, mat_idx=3)
            # Massive armored knee guard
            lb.add_box((0.0, -0.52, 0.13), (0.24, 0.21, 0.14), bevel=0.040, bevel_segs=1, mat_idx=1)
            # Welded Panzer steel shin greave
            lb.add_box((0.0, -0.80, 0.03), (0.275, 0.42, 0.285), bevel=0.038, bevel_segs=1, mat_idx=0)
            # Oversized stomping Panzer boot bottoming strictly at Y_local = -1.16 -> world Y = 0.00!
            lb.add_box((0.0, -1.055, 0.075), (0.275, 0.150, 0.380), bevel=0.034, bevel_segs=1, mat_idx=1)
            lb.add_box((0.0, -1.130, 0.068), (0.295, 0.060, 0.415), bevel=0.010, bevel_segs=1, mat_idx=0)
            lb.add_sphere((side * 0.148, -1.02, 0.02), 0.024, u_segs=6, v_segs=5, mat_idx=3)
            lb.build_object(pivot=(side * 0.21, 1.16, 0.0), uv_scale=1.5, auto_smooth_deg=42.0)

        return export_prop_glb("panzer_soldat.glb")

    # =========================================================================
    # 2. TESLA ABOMINATION (~2.70m tall, 3 fused heads, Element-115 dorsal crystals)
    #    Nodes: Torso -> Head [Jaw, EyeL, EyeR], DorsalCrystals, ArmL, ArmR; LegL, LegR
    # =========================================================================
    def build_tesla_abomination():
        clear_scene()
        m_flesh = make_tex_mat("Mat_AbomFlesh", "zombie_skin.jpg", roughness=0.68, metallic=0.02, tint=(0.62, 0.70, 0.78))
        m_char = make_pbr_mat("Mat_AbomCharredHide", (0.11, 0.13, 0.16), roughness=0.76, metallic=0.06)
        m_bone = make_pbr_mat("Mat_AbomBone", (0.68, 0.62, 0.50), roughness=0.52)
        m_metal = make_tex_mat("Mat_AbomContainment", "rusted_metal.jpg", roughness=0.45, metallic=0.82)
        m_copper = make_pbr_mat("Mat_AbomCopper", (0.72, 0.34, 0.14), roughness=0.30, metallic=0.90)
        m_crystal = make_pbr_mat(
            "Mat_AbomCrystalCore", (0.14, 0.94, 1.0), roughness=0.10, coat=0.85,
            emission=(0.06, 0.90, 1.0), emission_strength=4.8,
        )
        m_eye = make_pbr_mat(
            "Mat_AbomEye", (0.24, 0.98, 1.0), roughness=0.08,
            emission=(0.12, 0.96, 1.0), emission_strength=5.4,
        )
        m_maw = make_pbr_mat(
            "Mat_AbomMawCore", (0.08, 0.76, 1.0), roughness=0.18,
            emission=(0.04, 0.70, 1.0), emission_strength=3.6,
        )
        mats = [m_flesh, m_char, m_bone, m_metal, m_copper, m_crystal, m_eye, m_maw]

        # --- TORSO (pivot at waist Y = 1.30) ---
        tb = MeshBuilder("Torso", mats)
        torso_spec = [
            (-0.20, 0.30, 0.23, -0.02),
            ( 0.02, 0.28, 0.21, -0.01),
            ( 0.28, 0.42, 0.30,  0.03),
            ( 0.54, 0.54, 0.36,  0.06),  # massive hulking mutated chest
            ( 0.74, 0.46, 0.31,  0.04),  # hunched trapezius hump
            ( 0.84, 0.28, 0.22,  0.06),
        ]
        rings = []
        for idx, (y, rx, rz, zoff) in enumerate(torso_spec):
            def _def(a, lx, ly, lz, _i=idx):
                hump = 0.055 * max(0.0, -math.sin(a)) ** 2 * (1.0 if _i in (3, 4) else 0.3)
                asym = 0.035 * math.sin(a * 3.0 + _i * 0.9)
                return lx + asym, ly, lz - hump
            rings.append(ellipse_ring((0, y, zoff), rx, rz, segs=16, deform_fn=_def))
        tb.add_loft(rings, cap_start=True, cap_end=True, mat_idx=0)

        # Bulging charred muscular back/shoulder mounds
        for side, sc in ((1.0, 1.12), (-1.0, 0.96)):
            tb.add_sphere((side * 0.44, 0.62, 0.04), (0.20 * sc, 0.22 * sc, 0.24 * sc), u_segs=14, v_segs=10, mat_idx=1)
        # Exposed Glowing Element-115 Reactor Cavity in Ribcage + 5 pairs of Bone Ribs!
        tb.add_sphere((0.0, 0.44, 0.22), (0.24, 0.25, 0.18), u_segs=14, v_segs=10, mat_idx=5)
        for ri in range(5):
            ry = 0.24 + ri * 0.095
            rw = 0.24 + math.sin(ri / 4.0 * math.pi) * 0.14
            for side in (-1, 1):
                tb.add_cylinder_between((side * 0.05, ry, 0.38), (side * rw, ry + 0.03, 0.29), 0.024, 0.028, segs=7, mat_idx=2)
                tb.add_cylinder_between((side * rw, ry + 0.03, 0.29), (side * (rw + 0.05), ry - 0.01, 0.08), 0.026, 0.018, segs=7, mat_idx=2)
        # Torn lab containment harness bands & electrode bolts riveted into flesh
        tb.add_box((0.0, 0.04, 0.0), (0.62, 0.10, 0.48), bevel=0.018, mat_idx=3)
        for side in (-1, 1):
            tb.add_cylinder_between((side * 0.28, 0.72, 0.18), (side * 0.34, 0.88, 0.22), 0.028, 0.022, segs=8, mat_idx=4)
            tb.add_torus((side * 0.31, 0.80, 0.20), 0.040, 0.010, major_segs=12, minor_segs=6, axis="Y", mat_idx=3)
        torso_obj = tb.build_object(pivot=(0.0, 1.30, 0.0), uv_scale=1.6, auto_smooth_deg=60.0)

        # --- DORSALCRYSTALS (child of Torso, erupting Element-115 cyan crystal spikes up to Y_world = 2.70m!) ---
        dc = MeshBuilder("DorsalCrystals", mats)
        # Central broken containment steel base ring & copper coils around crystal eruption
        dc.add_torus((0.0, 0.12, -0.06), 0.26, 0.034, major_segs=16, minor_segs=8, axis="Y", mat_idx=3)
        dc.add_torus((0.0, 0.24, -0.08), 0.20, 0.018, major_segs=16, minor_segs=6, axis="Y", mat_idx=4)
        # 13 jagged faceted glowing Element-115 cyan crystal spikes!
        # Torso pivot Y=1.30 + DorsalCrystals pivot Y=0.56 = 1.86; tip Y_local = 0.84 -> world Y = 2.70m!
        spires = [
            (( 0.00, 0.06, -0.06), ( 0.00, 0.84, -0.22), 0.095),   # Tallest central spire -> world Y = 2.70m!
            (( 0.16, 0.08, -0.04), ( 0.34, 0.74, -0.24), 0.082),
            ((-0.16, 0.08, -0.04), (-0.34, 0.72, -0.24), 0.082),
            (( 0.34, 0.04,  0.04), ( 0.62, 0.54, -0.10), 0.074),   # Left shoulder eruption
            ((-0.34, 0.04,  0.04), (-0.60, 0.50, -0.10), 0.072),   # Right shoulder eruption
            (( 0.08, -0.06, -0.14), ( 0.18, 0.42, -0.44), 0.068),
            ((-0.08, -0.06, -0.14), (-0.18, 0.40, -0.44), 0.068),
            (( 0.26, -0.14, -0.10), ( 0.48, 0.18, -0.34), 0.058),
            ((-0.26, -0.14, -0.10), (-0.48, 0.16, -0.34), 0.058),
            (( 0.00, -0.22, -0.14), ( 0.00, 0.06, -0.46), 0.064),
            (( 0.42,  0.12,  0.14), ( 0.66, 0.42,  0.14), 0.054),
            ((-0.42,  0.12,  0.14), (-0.64, 0.38,  0.14), 0.054),
            (( 0.00,  0.16,  0.04), ( 0.04, 0.68, -0.04), 0.062),
        ]
        for p0, p1, rb in spires:
            dc.add_crystal_spire(p0, p1, rb, sides=6, mat_idx=5)
        dc.build_object(pivot=(0.0, 0.56, -0.14), parent=torso_obj, uv_scale=1.8, auto_smooth_deg=25.0)

        # --- HEAD (child of Torso, pivot (0, 0.76, 0.14) -> world Y = 2.06: 3 FUSED ROARING HEADS!) ---
        hb = MeshBuilder("Head", mats)
        # Thick gnarled muscular triple-neck mass
        hb.add_cylinder_between((0.0, -0.08, -0.04), (0.0, 0.18, 0.04), 0.175, 0.145, segs=12, mat_idx=1)

        # 1. Central Massive Alpha Roaring Skull (local Y: 0.12..0.52 -> world 2.18..2.58)
        hb.add_sphere((0.0, 0.30, 0.04), (0.165, 0.195, 0.185), u_segs=16, v_segs=12, mat_idx=0)
        hb.add_box((0.0, 0.35, 0.17), (0.24, 0.07, 0.12), bevel=0.020, rot_euler=(0.18, 0, 0), mat_idx=1)  # heavy brow
        hb.add_sphere((0.0, 0.16, 0.13), (0.115, 0.085, 0.105), u_segs=12, v_segs=8, mat_idx=7)           # glowing plasma maw
        # Crown bone crest & glowing cyan crystal forehead horns
        hb.add_crystal_spire((0.0, 0.44, 0.02), (0.0, 0.58, -0.08), 0.045, sides=6, mat_idx=5)
        # Upper razor fangs on central alpha head
        for fx in (-0.085, -0.045, 0.0, 0.045, 0.085):
            hb.add_cylinder_between((fx, 0.19, 0.22), (fx * 0.92, 0.11, 0.235), 0.013, 0.002, segs=6, mat_idx=2)

        # 2. Left & Right Fused Screaming Mutant Flank Heads!
        for side in (1.0, -1.0):
            hx, hy, hz = side * 0.21, 0.19, 0.04
            hb.add_sphere((hx, hy, hz), (0.118, 0.138, 0.128), u_segs=14, v_segs=10, rot_euler=(0.0, side * 0.38, -side * 0.18), mat_idx=0)
            # Screaming agape flank maw + lower jaw + fangs
            mx, mz = hx + side * 0.055, hz + 0.095
            hb.add_sphere((mx, hy - 0.045, mz), (0.068, 0.058, 0.062), u_segs=10, v_segs=8, mat_idx=7)
            hb.add_box((mx, hy - 0.115, mz + 0.01), (0.095, 0.052, 0.092), bevel=0.015, rot_euler=(0.24, side * 0.38, 0), mat_idx=1)
            for df in (-0.032, 0.0, 0.032):
                hb.add_cylinder_between((mx + df, hy - 0.01, mz + 0.055), (mx + df, hy - 0.065, mz + 0.065), 0.009, 0.002, segs=5, mat_idx=2)
                hb.add_cylinder_between((mx + df, hy - 0.095, mz + 0.050), (mx + df, hy - 0.045, mz + 0.062), 0.008, 0.002, segs=5, mat_idx=2)
            # Small crystal shard erupting from flank temple
            hb.add_crystal_spire((hx + side * 0.08, hy + 0.06, hz), (hx + side * 0.20, hy + 0.22, hz - 0.06), 0.032, sides=6, mat_idx=5)

        head_obj = hb.build_object(pivot=(0.0, 0.76, 0.14), parent=torso_obj, uv_scale=2.2, auto_smooth_deg=60.0)

        # --- JAW (child of Head, articulated roaring lower mandible of central alpha head!) ---
        jb = MeshBuilder("Jaw", mats)
        jb.add_box((0.0, -0.04, 0.06), (0.19, 0.085, 0.18), bevel=0.026, bevel_segs=2, rot_euler=(0.22, 0, 0), mat_idx=0)
        jb.add_sphere((0.0, -0.01, 0.04), (0.082, 0.035, 0.082), u_segs=10, v_segs=8, mat_idx=7)
        for fx in (-0.072, -0.036, 0.0, 0.036, 0.072):
            jb.add_cylinder_between((fx, -0.015, 0.13), (fx * 1.04, 0.065, 0.142), 0.013, 0.002, segs=6, mat_idx=2)
        jb.build_object(pivot=(0.0, 0.08, 0.10), parent=head_obj, uv_scale=2.4, auto_smooth_deg=60.0)

        # --- EYEL & EYER (children of Head, glowing cyan eyes across central + fused flank heads!) ---
        for ename, side in (("EyeL", 1.0), ("EyeR", -1.0)):
            eb = MeshBuilder(ename, [m_eye])
            # Central alpha eye
            eb.add_sphere((0.0, 0.0, 0.0), (0.028, 0.022, 0.024), u_segs=10, v_segs=8, mat_idx=0)
            # Flank head pair of glowing cyan eyes
            eb.add_sphere((side * 0.17, -0.07, -0.04), (0.022, 0.018, 0.020), u_segs=8, v_segs=6, mat_idx=0)
            eb.add_sphere((side * 0.24, -0.08, -0.09), (0.020, 0.016, 0.018), u_segs=8, v_segs=6, mat_idx=0)
            eb.build_object(pivot=(side * 0.068, 0.295, 0.202), parent=head_obj, uv_scale=1.0, auto_smooth_deg=60.0)

        # --- ARML & ARMR (children of Torso, massive mutated clawed arms with Element-115 crystal shards!) ---
        for aname, side in (("ArmL", 1.0), ("ArmR", -1.0)):
            ab = MeshBuilder(aname, mats)
            bulk = 1.12 if side > 0 else 0.96
            ab.add_sphere((0.0, 0.02, 0.0), (0.16 * bulk, 0.15 * bulk, 0.16 * bulk), u_segs=12, v_segs=8, mat_idx=1)
            ab.add_loft([
                ellipse_ring((0.0,  0.04, 0.00), 0.145 * bulk, 0.150 * bulk, segs=12),
                ellipse_ring((0.0, -0.24, 0.02), 0.130 * bulk, 0.136 * bulk, segs=12),
                ellipse_ring((0.0, -0.46, 0.04), 0.122 * bulk, 0.128 * bulk, segs=12),
                ellipse_ring((0.0, -0.74, 0.10), 0.148 * bulk, 0.155 * bulk, segs=12),
                ellipse_ring((0.0, -0.96, 0.14), 0.105 * bulk, 0.112 * bulk, segs=12),
            ], cap_start=True, cap_end=True, mat_idx=0)
            # Jagged bone elbow spur & glowing Element-115 forearm crystal shards!
            ab.add_cylinder_between((side * 0.06, -0.45, -0.06), (side * 0.14, -0.36, -0.24), 0.036, 0.006, segs=7, mat_idx=2)
            ab.add_crystal_spire((side * 0.10, -0.62, 0.08), (side * 0.28, -0.52, 0.04), 0.046, sides=6, mat_idx=5)
            ab.add_crystal_spire((side * 0.08, -0.76, 0.12), (side * 0.24, -0.72, 0.22), 0.038, sides=6, mat_idx=5)
            # Broken steel containment shackle around wrist
            ab.add_torus((0.0, -0.92, 0.13), 0.118 * bulk, 0.022, major_segs=14, minor_segs=6, axis="Y", mat_idx=3)
            # Massive splayed 4-clawed monstrous talon hand
            ab.add_box((0.0, -1.04, 0.16), (0.20 * bulk, 0.16, 0.17 * bulk), bevel=0.036, bevel_segs=2, mat_idx=1)
            for ci in (-1.5, -0.5, 0.5, 1.5):
                ab.add_cylinder_between(
                    (ci * 0.052, -1.09, 0.18),
                    (ci * 0.068, -1.27, 0.25),
                    0.022, 0.004, segs=6, mat_idx=2,
                )
            ab.build_object(pivot=(side * 0.54, 0.62, 0.06), parent=torso_obj, uv_scale=1.8, auto_smooth_deg=60.0)

        # --- LEGL & LEGR (root-level, pivots (±0.24, 1.24, -0.02), clawed feet at Y = 0.0!) ---
        for lname, side in (("LegL", 1.0), ("LegR", -1.0)):
            lb = MeshBuilder(lname, mats)
            lb.add_loft([
                ellipse_ring((0.0,  0.04, 0.00), 0.175, 0.185, segs=12),
                ellipse_ring((0.0, -0.28, 0.03), 0.162, 0.172, segs=12),
                ellipse_ring((0.0, -0.56, 0.05), 0.138, 0.146, segs=12),
                ellipse_ring((0.0, -0.88, -0.02), 0.128, 0.136, segs=12),
                ellipse_ring((0.0, -1.14, 0.02), 0.135, 0.155, segs=12),
            ], cap_start=True, cap_end=True, mat_idx=0)
            # Bony knee ridge & glowing cyan shin vein crystal
            lb.add_sphere((0.0, -0.54, 0.16), (0.095, 0.105, 0.085), u_segs=10, v_segs=8, mat_idx=2)
            lb.add_crystal_spire((side * 0.10, -0.78, 0.04), (side * 0.22, -0.70, 0.12), 0.036, sides=6, mat_idx=5)
            lb.add_torus((0.0, -1.04, 0.01), 0.136, 0.020, major_segs=14, minor_segs=6, axis="Y", mat_idx=3)
            # Massive clawed foot flat on floor strictly at Y_local = -1.24 -> world Y = 0.00!
            lb.add_box((0.0, -1.185, 0.07), (0.26, 0.110, 0.34), bevel=0.028, bevel_segs=1, mat_idx=1)
            for ti in (-1, 0, 1):
                lb.add_cylinder_between((ti * 0.078, -1.19, 0.21), (ti * 0.092, -1.235, 0.36), 0.026, 0.005, segs=6, mat_idx=2)
            lb.build_object(pivot=(side * 0.24, 1.24, -0.02), uv_scale=1.8, auto_smooth_deg=60.0)

        return export_prop_glb("tesla_abomination.glb")

    # =========================================================================
    # 3. ARMOR BENCH (~1.30m W x 1.55m H x 0.80m D, base Y=0, facing +Z)
    #    Kevlar vest, 3 cyan-trimmed ceramic armor plates, tool rack, 4 elemental vials!
    # =========================================================================
    def build_armor_bench():
        clear_scene()
        m_steel = make_tex_mat("Mat_BenchSteel", "rusted_metal.jpg", roughness=0.48, metallic=0.80)
        m_olive = make_pbr_mat("Mat_BenchOlive", (0.14, 0.19, 0.12), roughness=0.62, metallic=0.22)
        m_wood = make_tex_mat("Mat_BenchWood", "wood_planks.jpg", roughness=0.72, metallic=0.02)
        m_kevlar = make_pbr_mat("Mat_KevlarVest", (0.12, 0.14, 0.13), roughness=0.86, metallic=0.05)
        m_ceramic = make_pbr_mat("Mat_ArmorCeramic", (0.08, 0.095, 0.115), roughness=0.26, metallic=0.28, coat=0.45)
        m_brass = make_pbr_mat("Mat_BenchBrass", (0.64, 0.46, 0.16), roughness=0.28, metallic=0.90)
        m_tool_red = make_pbr_mat("Mat_ToolRed", (0.66, 0.09, 0.06), roughness=0.38, metallic=0.10)
        m_cyan = make_pbr_mat("Mat_CyanGlow", (0.08, 0.90, 1.0), roughness=0.12, emission=(0.06, 0.88, 1.0), emission_strength=4.2)
        m_frost = make_pbr_mat("Mat_FrostGlow", (0.35, 0.78, 1.0), roughness=0.12, emission=(0.30, 0.74, 1.0), emission_strength=3.8)
        m_napalm = make_pbr_mat("Mat_NapalmGlow", (1.0, 0.34, 0.04), roughness=0.12, emission=(1.0, 0.30, 0.02), emission_strength=4.2)
        m_shatter = make_pbr_mat("Mat_ShatterGlow", (0.76, 0.24, 1.0), roughness=0.12, emission=(0.72, 0.20, 1.0), emission_strength=4.2)
        m_lamp = make_pbr_mat("Mat_LampGlow", (1.0, 0.94, 0.80), roughness=0.14, emission=(1.0, 0.92, 0.76), emission_strength=3.6)
        mats = [m_steel, m_olive, m_wood, m_kevlar, m_ceramic, m_brass, m_tool_red, m_cyan, m_frost, m_napalm, m_shatter, m_lamp]

        bb = MeshBuilder("ArmorBench", mats)

        # --- Heavy Steel Workbench Frame (1.30m W x 0.80m D, legs at Y=0.00..0.84) ---
        for sx in (-1, 1):
            for sz in (-1, 1):
                bb.add_box((sx * 0.60, 0.42, sz * 0.34), (0.068, 0.84, 0.068), bevel=0.008, mat_idx=0)
                bb.add_box((sx * 0.60, 0.018, sz * 0.34), (0.095, 0.036, 0.095), bevel=0.006, mat_idx=1)
        # Crossbars & lower heavy storage shelf (Y = 0.20)
        bb.add_box((0.0, 0.20, 0.0), (1.18, 0.036, 0.66), bevel=0.006, mat_idx=1)
        # Spare olive ammo box & steel welding canister on lower shelf
        bb.add_box((-0.34, 0.35, 0.02), (0.38, 0.26, 0.28), bevel=0.014, mat_idx=1)
        bb.add_box((-0.34, 0.48, 0.02), (0.40, 0.04, 0.30), bevel=0.008, mat_idx=0)
        bb.add_cylinder_between((0.36, 0.22, -0.08), (0.36, 0.68, -0.08), 0.085, 0.085, segs=14, bevel_caps=0.015, mat_idx=6)
        bb.add_cylinder_between((0.36, 0.68, -0.08), (0.36, 0.74, -0.08), 0.026, 0.022, segs=10, mat_idx=5)

        # Sturdy wood tabletop framed in riveted steel edges (Y = 0.82..0.88, W=1.30, D=0.80)
        bb.add_box((0.0, 0.85, 0.0), (1.26, 0.062, 0.76), bevel=0.008, mat_idx=2)
        bb.add_box((0.0, 0.85, 0.385), (1.30, 0.068, 0.030), bevel=0.006, mat_idx=0)
        bb.add_box((0.0, 0.85, -0.385), (1.30, 0.068, 0.030), bevel=0.006, mat_idx=0)
        for sx in (-1, 1):
            bb.add_box((sx * 0.635, 0.85, 0.0), (0.030, 0.068, 0.78), bevel=0.006, mat_idx=0)

        # --- Back Steel Pegboard Wall & Overhead Tactical Work-Lamp Hood (Y = 0.86..1.55) ---
        for sx in (-1, 1):
            bb.add_box((sx * 0.60, 1.20, -0.35), (0.056, 0.68, 0.056), bevel=0.006, mat_idx=0)
        bb.add_box((0.0, 1.19, -0.35), (1.18, 0.62, 0.032), bevel=0.006, mat_idx=1)
        # Angled overhead lamp hood reaching Y = 1.55m!
        bb.add_box((0.0, 1.515, -0.18), (1.26, 0.070, 0.42), bevel=0.016, mat_idx=0)
        bb.add_box((0.0, 1.482, -0.12), (1.06, 0.022, 0.095), bevel=0.004, mat_idx=11)

        # --- 1. KEVLAR TACTICAL ARMOR VEST ON STAND (left side, X = -0.38, Y = 0.88..1.38) ---
        bb.add_cylinder_between((-0.38, 0.88, 0.02), (-0.38, 1.32, 0.02), 0.022, 0.022, segs=10, mat_idx=0)
        bb.add_box((-0.38, 0.895, 0.02), (0.26, 0.028, 0.24), bevel=0.006, mat_idx=0)
        # Front & back ballistic plate carrier torso shells
        bb.add_box((-0.38, 1.13, 0.02), (0.34, 0.38, 0.16), bevel=0.034, bevel_segs=2, mat_idx=3)
        bb.add_box((-0.38, 1.16, 0.105), (0.28, 0.30, 0.045), bevel=0.016, mat_idx=1)
        # Shoulder straps & armored neck collar
        for side in (-1, 1):
            bb.add_box((-0.38 + side * 0.115, 1.335, 0.02), (0.072, 0.068, 0.165), bevel=0.014, mat_idx=3)
        bb.add_torus((-0.38, 1.34, 0.01), 0.088, 0.022, major_segs=14, minor_segs=6, axis="Y", mat_idx=3)
        # 3 Front MOLLE mag pouches + cyan ballistic patch
        for px in (-0.085, 0.0, 0.085):
            bb.add_box((-0.38 + px, 1.04, 0.14), (0.068, 0.11, 0.042), bevel=0.008, mat_idx=3)
        bb.add_box((-0.38, 1.24, 0.132), (0.11, 0.036, 0.014), bevel=0.003, mat_idx=7)

        # --- 2. THREE CYAN-TRIMMED CERAMIC ARMOR PLATES IN RACK (center, X = +0.02) ---
        bb.add_box((0.03, 0.90, 0.04), (0.36, 0.040, 0.30), bevel=0.008, mat_idx=0)
        for pi in range(3):
            px = -0.07 + pi * 0.10
            # Slotted dark ballistic ceramic plate angled cleanly for display
            bb.add_box((px, 1.07, 0.04), (0.034, 0.30, 0.23), bevel=0.009, bevel_segs=1, rot_euler=(0.0, 0.0, -0.08), mat_idx=4)
            # Glowing cyan ballistic edge trim strips along top & front!
            bb.add_box((px + 0.012, 1.21, 0.04), (0.018, 0.022, 0.21), bevel=0.004, mat_idx=7)
            bb.add_box((px + 0.016, 1.07, 0.155), (0.016, 0.24, 0.018), bevel=0.004, mat_idx=7)

        # --- 3. FOUR GLOWING COLORED ELEMENTAL AMMO-MOD VIALS IN MANIFOLD (right, X = +0.28..+0.56) ---
        bb.add_box((0.41, 0.915, 0.06), (0.34, 0.070, 0.22), bevel=0.012, mat_idx=0)
        bb.add_box((0.41, 0.955, 0.06), (0.30, 0.020, 0.18), bevel=0.005, mat_idx=5)
        vial_mats = [7, 8, 9, 10]  # Dead Wire (cyan), Cryofreeze (frost), Napalm (orange), Shatter (violet)
        for vi, vm in enumerate(vial_mats):
            vx = 0.30 + vi * 0.074
            vz = 0.06 + (0.03 if vi % 2 == 0 else -0.03)
            # Brass base socket & top cap
            bb.add_cylinder_between((vx, 0.95, vz), (vx, 0.985, vz), 0.028, 0.028, segs=12, bevel_caps=0.004, mat_idx=5)
            bb.add_cylinder_between((vx, 1.145, vz), (vx, 1.180, vz), 0.028, 0.026, segs=12, bevel_caps=0.004, mat_idx=5)
            # Glowing elemental vial cylinder core!
            bb.add_cylinder_between((vx, 0.985, vz), (vx, 1.145, vz), 0.022, 0.022, segs=12, mat_idx=vm)
            # Twin protective brass guard rods
            for rs in (-1, 1):
                bb.add_cylinder_between((vx + rs * 0.025, 0.98, vz), (vx + rs * 0.025, 1.15, vz), 0.004, 0.004, segs=6, mat_idx=5)

        # --- 4. PEGBOARD TOOL RACK (wrench, hammer, screwdriver, caliper, wire coil) ---
        # Horizontal tool hanger rail
        bb.add_box((0.0, 1.38, -0.315), (1.06, 0.030, 0.032), bevel=0.005, mat_idx=0)
        # Heavy steel wrench hanging at X = -0.08
        bb.add_box((-0.08, 1.25, -0.31), (0.024, 0.24, 0.012), bevel=0.003, mat_idx=0)
        bb.add_torus((-0.08, 1.36, -0.31), 0.028, 0.008, major_segs=12, minor_segs=6, axis="Z", mat_idx=0)
        # Hammer hanging at X = +0.10
        bb.add_cylinder_between((0.10, 1.14, -0.31), (0.10, 1.37, -0.31), 0.013, 0.012, segs=8, mat_idx=2)
        bb.add_box((0.10, 1.36, -0.31), (0.115, 0.036, 0.034), bevel=0.006, mat_idx=0)
        # Red-handled screwdriver at X = +0.26
        bb.add_cylinder_between((0.26, 1.29, -0.31), (0.26, 1.38, -0.31), 0.016, 0.014, segs=8, mat_idx=6)
        bb.add_cylinder_between((0.26, 1.15, -0.31), (0.26, 1.29, -0.31), 0.005, 0.004, segs=6, mat_idx=0)
        # Coiled brass wire spool at X = +0.44
        bb.add_torus((0.44, 1.28, -0.305), 0.068, 0.014, major_segs=18, minor_segs=6, axis="Z", mat_idx=5)

        bb.build_object(pivot=(0.0, 0.0, 0.0), uv_scale=1.2, auto_smooth_deg=42.0)
        return export_prop_glb("armor_bench.glb")

    # =========================================================================
    # 4. AMMO CRATE (~1.20m W x 0.78m H x 0.70m D, base Y=0, facing +Z)
    #    Olive-drab military ammo trunk, steel corner brackets, brass latches, bullet-belt tray!
    # =========================================================================
    def build_ammo_crate():
        clear_scene()
        m_olive = make_pbr_mat("Mat_AmmoOlive", (0.17, 0.22, 0.12), roughness=0.58, metallic=0.25)
        m_steel = make_tex_mat("Mat_AmmoSteel", "rusted_metal.jpg", roughness=0.44, metallic=0.84)
        m_dark = make_pbr_mat("Mat_AmmoDarkIron", (0.08, 0.085, 0.095), roughness=0.38, metallic=0.88)
        m_brass = make_pbr_mat("Mat_AmmoBrass", (0.76, 0.56, 0.16), roughness=0.24, metallic=0.92)
        m_copper = make_pbr_mat("Mat_AmmoCopper", (0.78, 0.36, 0.14), roughness=0.26, metallic=0.92)
        m_stencil = make_pbr_mat("Mat_AmmoYellow", (0.82, 0.62, 0.10), roughness=0.60, metallic=0.05)
        mats = [m_olive, m_steel, m_dark, m_brass, m_copper, m_stencil]

        cb = MeshBuilder("AmmoCrate", mats)

        # Heavy bottom skid rails (grounded strictly at Y = 0.00..0.06)
        for sx in (-0.48, 0.0, 0.48):
            cb.add_box((sx, 0.030, 0.0), (0.10, 0.060, 0.68), bevel=0.008, mat_idx=2)

        # Main heavy olive-drab military steel ammo trunk body (Y = 0.06..0.58, 1.14W x 0.64D)
        cb.add_box((0.0, 0.32, 0.0), (1.14, 0.52, 0.64), bevel=0.022, bevel_segs=2, mat_idx=0)

        # Horizontal structural stiffening ribs + yellow military stencil accent bars
        for ry in (0.18, 0.32, 0.46):
            cb.add_box((0.0, ry, 0.326), (0.98, 0.030, 0.020), bevel=0.006, mat_idx=0)
            cb.add_box((0.0, ry, -0.326), (0.98, 0.030, 0.020), bevel=0.006, mat_idx=0)
        cb.add_box((0.0, 0.32, 0.328), (0.44, 0.075, 0.012), bevel=0.003, mat_idx=5)

        # Heavy Bolted Dark Steel Corner Bumper Brackets on all 8 corners!
        for sx in (-1, 1):
            for sz in (-1, 1):
                # Vertical corner angle armor
                cb.add_box((sx * 0.565, 0.32, sz * 0.315), (0.065, 0.53, 0.065), bevel=0.012, mat_idx=1)
                # Reinforced top & bottom corner gusset plates with rivets
                for cy in (0.09, 0.55):
                    cb.add_box((sx * 0.54, cy, sz * 0.315), (0.13, 0.075, 0.075), bevel=0.010, mat_idx=2)
                    cb.add_sphere((sx * 0.50, cy, sz * 0.354), 0.010, u_segs=6, v_segs=5, mat_idx=3)

        # Heavy Hinged Overhanging Lid (Y = 0.57..0.67, 1.20W x 0.70D)
        cb.add_box((0.0, 0.62, 0.0), (1.20, 0.10, 0.70), bevel=0.020, bevel_segs=2, mat_idx=0)
        # Lid perimeter steel guard bumper rim
        cb.add_box((0.0, 0.58, 0.348), (1.18, 0.032, 0.022), bevel=0.005, mat_idx=2)
        cb.add_box((0.0, 0.58, -0.348), (1.18, 0.032, 0.022), bevel=0.005, mat_idx=2)

        # Burnished Brass Front Toggle Draw-Latches (2) + Center Padlock Hasp + Rear Hinges
        for lx in (-0.34, 0.34):
            cb.add_box((lx, 0.55, 0.355), (0.072, 0.155, 0.032), bevel=0.008, mat_idx=3)
            cb.add_box((lx, 0.51, 0.376), (0.044, 0.078, 0.024), bevel=0.006, mat_idx=3)
            cb.add_cylinder_between((lx - 0.032, 0.59, 0.372), (lx + 0.032, 0.59, 0.372), 0.010, 0.010, segs=8, mat_idx=2)
        # Center padlock hasp & brass lock body
        cb.add_box((0.0, 0.55, 0.355), (0.062, 0.120, 0.024), bevel=0.006, mat_idx=2)
        cb.add_box((0.0, 0.47, 0.376), (0.064, 0.074, 0.032), bevel=0.008, mat_idx=3)
        # Rear steel hinges
        for hx in (-0.38, 0.0, 0.38):
            cb.add_box((hx, 0.57, -0.352), (0.088, 0.11, 0.028), bevel=0.006, mat_idx=2)

        # Side Tubular Steel Carry Handles (X = ±0.59)
        for sx in (-1, 1):
            cb.add_box((sx * 0.576, 0.36, 0.0), (0.026, 0.075, 0.28), bevel=0.006, mat_idx=2)
            cb.add_cylinder_between((sx * 0.595, 0.28, -0.10), (sx * 0.595, 0.28, 0.10), 0.015, 0.015, segs=8, mat_idx=2)
            for sz in (-0.10, 0.10):
                cb.add_cylinder_between((sx * 0.575, 0.36, sz), (sx * 0.595, 0.28, sz), 0.012, 0.012, segs=8, mat_idx=2)

        # --- BULLET-BELT FEED TRAY ON TOP OF LID (Y = 0.67..0.78!) ---
        # Recessed gunmetal tray pan (centered slightly left)
        cb.add_box((-0.08, 0.685, 0.02), (0.64, 0.032, 0.38), bevel=0.008, mat_idx=2)
        # Tray rim walls
        cb.add_box((-0.08, 0.722, -0.16), (0.64, 0.068, 0.028), bevel=0.006, mat_idx=1)
        cb.add_box((-0.40, 0.722, 0.02), (0.028, 0.068, 0.38), bevel=0.006, mat_idx=1)
        cb.add_box((0.24, 0.722, 0.02), (0.028, 0.068, 0.38), bevel=0.006, mat_idx=1)
        # Linked Belt of 13 Gleaming Brass Cartridges + Copper-Jacketed Bullets + Dark Steel Belt Links!
        for bi in range(13):
            bx = -0.34 + bi * 0.044
            bz_curve = 0.04 + math.sin(bi * 0.35) * 0.04
            by_cart = 0.728 + (0.012 if bi % 2 == 0 else 0.006)
            # Brass cartridge casing pointing forward (+Z)
            cb.add_cylinder_between((bx, by_cart, bz_curve - 0.11), (bx, by_cart, bz_curve + 0.03), 0.014, 0.0125, segs=10, mat_idx=3)
            # Pointed copper bullet tip
            cb.add_cylinder_between((bx, by_cart, bz_curve + 0.03), (bx, by_cart, bz_curve + 0.105), 0.0115, 0.0025, segs=10, mat_idx=4)
            # Dark disintegrating steel belt link strap
            cb.add_box((bx + 0.022, by_cart + 0.005, bz_curve - 0.03), (0.046, 0.012, 0.032), bevel=0.002, mat_idx=2)

        # Spare tactical ammo tin sitting beside bullet tray on right of lid (top reaches Y = 0.78m!)
        cb.add_box((0.40, 0.725, -0.02), (0.24, 0.110, 0.32), bevel=0.012, mat_idx=0)
        cb.add_box((0.40, 0.772, -0.02), (0.25, 0.016, 0.33), bevel=0.004, mat_idx=2)
        cb.add_cylinder_between((0.32, 0.778, -0.02), (0.48, 0.778, -0.02), 0.008, 0.008, segs=8, mat_idx=3)

        cb.build_object(pivot=(0.0, 0.0, 0.0), uv_scale=1.2, auto_smooth_deg=42.0)
        return export_prop_glb("ammo_crate.glb")

    # =========================================================================
    # 5. MONKEY BOMB (~0.36m tall, base Y=0, facing +Z)
    #    Creepy wind-up cymbal monkey, crimson fez cap, ArmL/ArmR brass cymbals,
    #    blinking red top Beacon, strapped dynamite sticks!
    # =========================================================================
    def build_monkey_bomb():
        clear_scene()
        m_fur = make_pbr_mat("Mat_MonkeyFur", (0.14, 0.075, 0.042), roughness=0.90, sheen=0.45)
        m_skin = make_pbr_mat("Mat_MonkeyMuzzle", (0.58, 0.42, 0.28), roughness=0.80)
        m_red = make_pbr_mat("Mat_MonkeyFezRed", (0.64, 0.055, 0.045), roughness=0.72, sheen=0.35)
        m_brass = make_pbr_mat("Mat_MonkeyCymbalBrass", (0.82, 0.62, 0.18), roughness=0.22, metallic=0.92)
        m_white = make_pbr_mat("Mat_MonkeyEyeWhite", (0.94, 0.92, 0.86), roughness=0.28)
        m_black = make_pbr_mat("Mat_MonkeyTapeBlack", (0.04, 0.04, 0.045), roughness=0.48, metallic=0.10)
        m_fuse = make_pbr_mat("Mat_MonkeyFuse", (0.86, 0.80, 0.68), roughness=0.88)
        m_beacon = make_pbr_mat(
            "Mat_MonkeyBeacon", (1.0, 0.08, 0.04), roughness=0.10,
            emission=(1.0, 0.05, 0.02), emission_strength=5.2,
        )
        m_eye_pupil = make_pbr_mat(
            "Mat_MonkeyEye", (1.0, 0.18, 0.04), roughness=0.12,
            emission=(1.0, 0.15, 0.02), emission_strength=3.0,
        )
        mats = [m_fur, m_skin, m_red, m_brass, m_white, m_black, m_fuse, m_beacon, m_eye_pupil]

        # --- BODY (pivot at (0, 0, 0), seated height up to Y=0.335 + Beacon to 0.36m!) ---
        mb = MeshBuilder("Body", mats)
        # Seated plush torso (bottom flat at Y = 0.00)
        mb.add_loft([
            ellipse_ring((0, 0.000, 0.0), 0.068, 0.062, segs=14),
            ellipse_ring((0, 0.040, 0.0), 0.082, 0.075, segs=14),
            ellipse_ring((0, 0.110, 0.0), 0.078, 0.072, segs=14),
            ellipse_ring((0, 0.178, 0.0), 0.056, 0.052, segs=14),
        ], cap_start=True, cap_end=True, mat_idx=0)
        # Vintage crimson-trimmed carnival vest & brass buttons!
        mb.add_loft([
            ellipse_ring((0, 0.052, 0.002), 0.084, 0.078, segs=14),
            ellipse_ring((0, 0.155, 0.002), 0.070, 0.066, segs=14),
        ], cap_start=True, cap_end=True, mat_idx=2)
        for by in (0.085, 0.125):
            mb.add_sphere((0.0, by, 0.076), 0.009, u_segs=8, v_segs=6, mat_idx=3)

        # Seated stubby monkey legs resting cleanly on floor at Y = 0.00!
        for side in (-1, 1):
            mb.add_cylinder_between((side * 0.052, 0.036, 0.02), (side * 0.074, 0.028, 0.105), 0.034, 0.028, segs=10, mat_idx=0)
            mb.add_sphere((side * 0.076, 0.028, 0.112), (0.030, 0.028, 0.026), u_segs=10, v_segs=8, mat_idx=1)

        # Creepy Oversized Monkey Head (centered Y = 0.232)
        mb.add_sphere((0.0, 0.232, 0.004), (0.074, 0.068, 0.070), u_segs=16, v_segs=12, mat_idx=0)
        # Protruding tan muzzle + unhinged creepy wide grinning mouth with white teeth strip!
        mb.add_sphere((0.0, 0.214, 0.058), (0.054, 0.036, 0.042), u_segs=14, v_segs=10, mat_idx=1)
        mb.add_box((0.0, 0.204, 0.094), (0.066, 0.022, 0.016), bevel=0.005, mat_idx=4)  # manic white teeth!
        mb.add_box((0.0, 0.204, 0.101), (0.062, 0.003, 0.005), bevel=0.0, mat_idx=5)    # teeth bite line
        for tx in (-0.020, -0.007, 0.007, 0.020):
            mb.add_box((tx, 0.204, 0.101), (0.0025, 0.020, 0.005), bevel=0.0, mat_idx=5)
        # Button nostrils
        for side in (-1, 1):
            mb.add_sphere((side * 0.012, 0.228, 0.095), 0.0055, u_segs=6, v_segs=5, mat_idx=5)
        # Oversized round cup monkey ears
        for side in (-1, 1):
            mb.add_sphere((side * 0.076, 0.238, 0.002), (0.028, 0.030, 0.014), u_segs=10, v_segs=8, mat_idx=0)
            mb.add_sphere((side * 0.076, 0.238, 0.010), (0.018, 0.020, 0.008), u_segs=8, v_segs=6, mat_idx=1)

        # Iconic Crimson Felt Fez Cap + Golden Tassel perched atop head (Y = 0.285..0.332)!
        mb.add_cylinder_between((0.0, 0.282, 0.004), (0.0, 0.332, 0.004), 0.044, 0.034, segs=14, bevel_caps=0.004, mat_idx=2)
        mb.add_torus((0.0, 0.286, 0.004), 0.045, 0.005, major_segs=16, minor_segs=6, axis="Y", mat_idx=3)
        # Gold tassel draping down right side of fez
        mb.add_cylinder_between((0.0, 0.332, 0.004), (-0.038, 0.326, 0.010), 0.004, 0.004, segs=6, mat_idx=3)
        mb.add_cylinder_between((-0.038, 0.326, 0.010), (-0.046, 0.292, 0.014), 0.005, 0.009, segs=6, mat_idx=3)

        # Strapped Bundle of 4 Crimson TNT Dynamite Sticks on Back (-Z) + Black Tape + White Fuses!
        for di, dx in enumerate((-0.033, -0.011, 0.011, 0.033)):
            dz = -0.086 - (0.008 if di in (1, 2) else 0.0)
            mb.add_cylinder_between((dx, 0.036, dz), (dx, 0.168, dz), 0.0115, 0.0115, segs=10, bevel_caps=0.002, mat_idx=2)
            # Curled fuse cord heading up to top igniter
            mb.add_cylinder_between((dx, 0.168, dz), (dx * 0.4, 0.205, -0.068), 0.0028, 0.0028, segs=5, mat_idx=6)
        # Twin black electrical tape bands cinching dynamite bundle to monkey torso!
        for ty in (0.068, 0.132):
            mb.add_box((0.0, ty, -0.044), (0.168, 0.018, 0.132), bevel=0.005, mat_idx=5)

        # Classic Brass Wind-Up Butterfly Key protruding out the lower back!
        mb.add_cylinder_between((0.0, 0.100, -0.095), (0.0, 0.100, -0.138), 0.006, 0.006, segs=8, mat_idx=3)
        for side in (-1, 1):
            mb.add_torus((side * 0.022, 0.100, -0.145), 0.018, 0.005, major_segs=14, minor_segs=6, axis="Z", mat_idx=3)

        body_obj = mb.build_object(pivot=(0.0, 0.0, 0.0), uv_scale=3.0, auto_smooth_deg=65.0)

        # --- EYEL & EYER (unhinged staring creepy button eyes, children of Body) ---
        for ename, side in (("EyeL", 1.0), ("EyeR", -1.0)):
            eb = MeshBuilder(ename, [m_white, m_eye_pupil])
            eb.add_sphere((0.0, 0.0, 0.0), (0.018, 0.018, 0.012), u_segs=10, v_segs=8, mat_idx=0)
            eb.add_sphere((0.0, 0.0, 0.010), (0.0085, 0.0085, 0.006), u_segs=8, v_segs=6, mat_idx=1)
            eb.build_object(pivot=(side * 0.028, 0.252, 0.064), parent=body_obj, uv_scale=1.0, auto_smooth_deg=65.0)

        # --- BEACON (glowing blinking red top beacon on Fez, reaching Y = 0.36m!) ---
        bcb = MeshBuilder("Beacon", [m_brass, m_beacon])
        bcb.add_cylinder_between((0.0, 0.0, 0.0), (0.0, 0.012, 0.0), 0.014, 0.012, segs=10, mat_idx=0)
        bcb.add_sphere((0.0, 0.020, 0.0), (0.013, 0.014, 0.013), u_segs=12, v_segs=8, mat_idx=1)
        bcb.build_object(pivot=(0.0, 0.330, 0.004), parent=body_obj, uv_scale=1.0, auto_smooth_deg=60.0)

        # --- ARML & ARMR (articulated clapping arms holding gleaming brass cymbals!) ---
        for aname, side in (("ArmL", 1.0), ("ArmR", -1.0)):
            ab = MeshBuilder(aname, mats)
            # Outstretched fuzzy monkey arm reaching forward
            ab.add_cylinder_between((0.0, 0.0, 0.0), (side * 0.022, -0.032, 0.085), 0.025, 0.020, segs=10, mat_idx=0)
            ab.add_sphere((side * 0.022, -0.034, 0.092), (0.022, 0.020, 0.022), u_segs=10, v_segs=8, mat_idx=1)
            # Gleaming spun brass cymbal disc mounted on inward side of hand!
            cx = side * 0.006
            cy = -0.032
            cz = 0.110
            # Wide thin brass cymbal saucer facing inward (-side X)
            ab.add_cylinder_between((cx, cy, cz), (cx - side * 0.008, cy, cz), 0.052, 0.050, segs=18, bevel_caps=0.002, mat_idx=3)
            # Raised central cymbal bell dome + leather handle strap
            ab.add_sphere((cx + side * 0.004, cy, cz), (0.012, 0.018, 0.018), u_segs=10, v_segs=8, mat_idx=3)
            ab.build_object(pivot=(side * 0.072, 0.155, 0.012), parent=body_obj, uv_scale=3.0, auto_smooth_deg=65.0)

        return export_prop_glb("monkey_bomb.glb")

    # =========================================================================
    # 6. CRASHED HELI (~6.0m W along X, ~2.4m H along Y, ~2.7m D along Z, ~8 deg crash tilt!)
    #    Downed military extraction helicopter wreckage, broken cockpit canopy, charred turbine
    #    cowling, bent/snapped rotor blades, tail boom stump, glowing engine ember core!
    # =========================================================================
    def build_crashed_heli():
        clear_scene()
        m_hull = make_tex_mat("Mat_HeliHull", "boss_panzer_armor.jpg", roughness=0.58, metallic=0.62, tint=(0.68, 0.74, 0.62))
        m_char = make_tex_mat("Mat_HeliCharred", "rusted_metal.jpg", roughness=0.72, metallic=0.70, tint=(0.35, 0.34, 0.33))
        m_dark = make_pbr_mat("Mat_HeliDarkSteel", (0.07, 0.075, 0.082), roughness=0.45, metallic=0.85)
        m_olive = make_pbr_mat("Mat_HeliOlive", (0.14, 0.18, 0.11), roughness=0.65, metallic=0.22)
        m_glass = make_pbr_mat("Mat_HeliShatteredGlass", (0.08, 0.16, 0.22), roughness=0.10, metallic=0.25, alpha=0.55)
        m_copper = make_pbr_mat("Mat_HeliPipes", (0.58, 0.32, 0.14), roughness=0.38, metallic=0.86)
        m_ember = make_pbr_mat(
            "Mat_HeliEmberCore", (1.0, 0.34, 0.03), roughness=0.18,
            emission=(1.0, 0.28, 0.02), emission_strength=4.6,
        )
        mats = [m_hull, m_char, m_dark, m_olive, m_glass, m_copper, m_ember]

        hb = MeshBuilder("CrashedHeli", mats)

        # Author helicopter along X: nose at +X (~+2.9m), snapped tail boom stump at -X (~-3.0m)
        # Main armored fuselage cabin belly & floor (X: -1.15..+1.85, Z width ~1.72m)
        hb.add_box((0.25, 0.42, 0.0), (3.00, 0.30, 1.72), bevel=0.08, bevel_segs=2, mat_idx=0)
        # Fuselage upper roof deck (X: -1.15..+1.30, Y ~1.52)
        hb.add_box((0.05, 1.50, 0.0), (2.45, 0.22, 1.62), bevel=0.07, bevel_segs=2, mat_idx=0)
        # Rear cabin bulkhead wall + armored side pillars framing open sliding troop doors!
        hb.add_box((-1.08, 0.96, 0.0), (0.34, 1.06, 1.70), bevel=0.05, mat_idx=0)
        for sz in (-1, 1):
            hb.add_box((1.16, 0.96, sz * 0.78), (0.32, 1.04, 0.16), bevel=0.03, mat_idx=0)
            hb.add_box((-0.78, 0.96, sz * 0.78), (0.48, 1.04, 0.16), bevel=0.03, mat_idx=0)
            # Half-torn sliding troop bay door hanging crooked on rear flank!
            hb.add_box((-0.62, 0.94, sz * 0.89), (0.86, 0.96, 0.07), bevel=0.015, rot_euler=(sz * 0.12, 0.0, -0.08), mat_idx=3)
            # Interior troop bench seat + fallen olive supply crate inside bay
            hb.add_box((0.15, 0.74, sz * 0.56), (1.35, 0.08, 0.36), bevel=0.015, mat_idx=2)
        hb.add_box((0.25, 0.72, -0.05), (0.58, 0.32, 0.42), bevel=0.02, rot_euler=(0.0, 0.42, 0.0), mat_idx=3)

        # --- BROKEN ARMORED COCKPIT NOSE & SHATTERED CANOPY (X: +1.25..+2.95) ---
        # Sloped armored nosecone lower hull
        hb.add_box((2.15, 0.56, 0.0), (1.42, 0.48, 1.44), bevel=0.10, bevel_segs=2, rot_euler=(0.0, 0.0, -0.14), mat_idx=0)
        hb.add_box((2.68, 0.52, 0.0), (0.52, 0.38, 1.02), bevel=0.10, bevel_segs=2, rot_euler=(0.0, 0.0, -0.22), mat_idx=1)
        # Dual armored pilot seats & cracked cockpit instrument glare-shield console visible inside!
        hb.add_box((2.12, 0.88, 0.0), (0.46, 0.34, 1.12), bevel=0.03, mat_idx=2)
        for sz in (-0.36, 0.36):
            hb.add_box((1.55, 0.84, sz), (0.14, 0.62, 0.44), bevel=0.025, rot_euler=(0.0, 0.0, 0.18), mat_idx=2)
            hb.add_box((1.72, 0.62, sz), (0.42, 0.12, 0.44), bevel=0.02, mat_idx=2)
        # Heavy slanted canopy windshield frame mullions (broken open!)
        for sz in (-0.64, -0.04, 0.64):
            hb.add_cylinder_between((1.24, 1.54, sz * 0.92), (2.42, 0.86, sz * 0.78), 0.042, 0.036, segs=8, mat_idx=2)
        for sz in (-1, 1):
            hb.add_cylinder_between((1.24, 1.54, sz * 0.62), (1.85, 0.78, sz * 0.74), 0.036, 0.032, segs=8, mat_idx=2)
            # Jagged broken glass shards clinging to canopy corners
            hb.add_box((1.58, 1.32, sz * 0.36), (0.52, 0.03, 0.38), bevel=0.004, rot_euler=(sz * 0.06, 0.0, -0.52), mat_idx=4)

        # --- SNAPPED TAIL BOOM STUMP (X: -1.15..-3.02) ---
        # Tapered octagonal boom abruptly ruptured with jagged torn plates & ripped hydraulic pipes!
        hb.add_cylinder_between((-1.05, 1.24, 0.0), (-2.88, 1.38, 0.0), 0.44, 0.24, segs=8, cap_ends=True, mat_idx=0, smooth=False)
        # Jagged snapped metallic stump flanges & ripped hanging cables at X = -2.95
        for ang in (0.4, 1.9, 3.5, 5.1):
            cy = 1.38 + math.sin(ang) * 0.20
            cz = math.cos(ang) * 0.20
            hb.add_box((-2.95, cy, cz), (0.34, 0.14, 0.06), bevel=0.008, rot_euler=(ang, 0.22, -0.18), mat_idx=1)
        for dy, dz in ((-0.08, 0.08), (0.04, -0.10), (-0.12, -0.04)):
            hb.add_cylinder_between((-2.80, 1.38 + dy, dz), (-3.04, 1.12 + dy, dz * 1.4), 0.022, 0.016, segs=6, mat_idx=5)
        # Torn horizontal stabilizer wing stub on tail boom
        hb.add_box((-2.15, 1.32, 0.42), (0.48, 0.07, 0.72), bevel=0.015, rot_euler=(0.24, -0.15, 0.0), mat_idx=1)

        # --- CHARRED TURBINE ENGINE COWLING & RUPTURED EXHAUST (atop cabin, X: -0.65..+1.05) ---
        hb.add_box((0.20, 1.78, 0.0), (1.72, 0.44, 1.14), bevel=0.06, bevel_segs=2, mat_idx=1)
        # Twin charred turbine intake housings + torn-open fiery engine breach on top/side!
        for sz in (-0.36, 0.36):
            hb.add_cylinder_between((0.88, 1.80, sz), (1.28, 1.78, sz), 0.19, 0.16, segs=12, mat_idx=2)
            hb.add_cylinder_between((-0.55, 1.82, sz), (-0.98, 1.84, sz * 1.15), 0.17, 0.21, segs=12, mat_idx=1)
        # Scorched twisted cowling armor flaps peeled back from blast
        hb.add_box((0.35, 2.02, 0.42), (0.78, 0.06, 0.42), bevel=0.01, rot_euler=(0.55, 0.12, 0.18), mat_idx=1)
        hb.add_box((0.05, 2.00, -0.44), (0.68, 0.06, 0.38), bevel=0.01, rot_euler=(-0.48, -0.10, -0.14), mat_idx=1)

        # --- BENT & SNAPPED MAIN ROTOR MAST & 4 WRECKED BLADES (top ~2.40m!) ---
        hb.add_cylinder_between((0.32, 1.94, 0.0), (0.32, 2.34, 0.0), 0.14, 0.12, segs=12, bevel_caps=0.012, mat_idx=2)
        hb.add_cylinder_between((0.32, 2.24, 0.0), (0.32, 2.38, 0.0), 0.24, 0.20, segs=12, mat_idx=1)
        # 4 Wrecked Rotor Blades (kept inside ~6.0m X x 2.7m Z wreck envelope so bounds match!)
        # Blade 1: bent steeply forward-downward over shattered cockpit
        hb.add_box((1.35, 2.12, 0.22), (2.15, 0.045, 0.24), bevel=0.008, rot_euler=(0.18, -0.12, -0.22), mat_idx=2)
        # Blade 2: bent sharply backward along roof toward tail stump
        hb.add_box((-0.92, 2.16, -0.20), (2.45, 0.045, 0.24), bevel=0.008, rot_euler=(-0.14, 0.14, 0.16), mat_idx=2)
        # Blade 3: snapped jaggedly mid-span on +Z side, bent downward!
        hb.add_box((0.28, 2.04, 0.72), (0.24, 0.045, 1.28), bevel=0.008, rot_euler=(0.42, 0.12, 0.18), mat_idx=2)
        # Blade 4: bent & twisted on -Z side
        hb.add_box((0.44, 2.12, -0.70), (0.24, 0.045, 1.22), bevel=0.008, rot_euler=(-0.34, -0.18, -0.12), mat_idx=2)

        # --- CRUSHED LANDING SKIDS & STUB ORDNANCE PYLONS (Z span ~2.65m!) ---
        for sz in (-1, 1):
            # Stub side rocket-pod winglet
            hb.add_box((0.28, 1.06, sz * 1.12), (0.62, 0.16, 0.68), bevel=0.03, rot_euler=(sz * 0.16, 0.0, 0.0), mat_idx=0)
            # Rocket pod cylinder hanging under stub pylon
            hb.add_cylinder_between((-0.08, 0.88, sz * 1.24), (0.68, 0.86, sz * 1.24), 0.14, 0.14, segs=12, bevel_caps=0.012, mat_idx=1)
            # Bent tubular steel landing skids underneath fuselage
            hb.add_cylinder_between((-0.78, 0.14, sz * 0.96), (1.72, 0.18, sz * 1.02), 0.058, 0.058, segs=10, mat_idx=2)
            hb.add_cylinder_between((1.72, 0.18, sz * 1.02), (2.06, 0.36, sz * 0.98), 0.056, 0.048, segs=10, mat_idx=2)
            for sx in (-0.32, 0.98):
                hb.add_cylinder_between((sx, 0.16, sz * 0.98), (sx + 0.08, 0.44, sz * 0.72), 0.046, 0.046, segs=8, mat_idx=2)

        # Apply dramatic ~8 deg crash tilt (8 deg roll around X + 4 deg nose-down pitch around Z!)
        tilt_mat = Euler((math.radians(8.0), 0.0, math.radians(-4.0)), "XYZ").to_matrix().to_4x4()
        hb.transform_all(tilt_mat)
        y_min, y_max = hb.get_y_bounds()
        # Ground lowest crushed skid/belly strictly at Y = 0.00!
        hb.transform_all(Matrix.Translation(Vector((0.0, -y_min, 0.0))))
        heli_obj = hb.build_object(pivot=(0.0, 0.0, 0.0), uv_scale=0.65, auto_smooth_deg=42.0)

        # --- ENGINEEMBER (separate glowing molten turbine ember core child of CrashedHeli!) ---
        eb = MeshBuilder("EngineEmber", [m_ember, m_copper])
        eb.add_sphere((0.18, 1.88, 0.02), (0.54, 0.22, 0.38), u_segs=14, v_segs=10, mat_idx=0)
        eb.add_sphere((-0.68, 1.84, 0.38), (0.16, 0.14, 0.14), u_segs=10, v_segs=8, mat_idx=0)
        eb.add_sphere((-0.68, 1.84, -0.38), (0.16, 0.14, 0.14), u_segs=10, v_segs=8, mat_idx=0)
        eb.add_cylinder_between((-0.12, 1.98, -0.28), (0.48, 2.04, 0.24), 0.028, 0.024, segs=8, mat_idx=1)
        eb.transform_all(tilt_mat)
        eb.transform_all(Matrix.Translation(Vector((0.0, -y_min, 0.0))))
        eb.build_object(pivot=(0.0, 0.0, 0.0), parent=heli_obj, uv_scale=1.0, auto_smooth_deg=55.0)

        return export_prop_glb("crashed_heli.glb")


    # =========================================================================
    # PART 3: 4 FIRST-PERSON WEAPONS (Exact build_weapons.py Coordinate Contract!)
    #   Blender +X right, +Y forward muzzle, +Z up sights; `Camo_*` + `MuzzlePoint`
    # =========================================================================
    PROC_TEX_DIR = os.path.join(tempfile.gettempdir(), "dead_sector_v2_weapon_textures")
    RUSTED_METAL_PATH = os.path.join(TEX_DIR, "rusted_metal.jpg")

    def _hash2(ix: int, iy: int, seed: int) -> float:
        n = (ix * 374761393 + iy * 668265263 + seed * 1442695041) & 0xFFFFFFFF
        n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
        n = n ^ (n >> 16)
        return (n & 0xFFFF) / 65535.0

    def _tile_noise(u: float, v: float, fu: int, fv: int, seed: int) -> float:
        x, y = (u % 1.0) * fu, (v % 1.0) * fv
        ix, iy = int(math.floor(x)), int(math.floor(y))
        fx, fy = x - ix, y - iy
        sx, sy = fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy)
        ix0, ix1 = ix % fu, (ix + 1) % fu
        iy0, iy1 = iy % fv, (iy + 1) % fv
        nx0 = _hash2(ix0, iy0, seed) + (_hash2(ix1, iy0, seed) - _hash2(ix0, iy0, seed)) * sx
        nx1 = _hash2(ix0, iy1, seed) + (_hash2(ix1, iy1, seed) - _hash2(ix0, iy1, seed)) * sx
        return nx0 + (nx1 - nx0) * sy

    def _u8(v: float) -> int:
        return 0 if v <= 0.0 else (255 if v >= 1.0 else int(v * 255.0 + 0.5))

    def _write_rgb_png(filepath: str, size: int, rgb_bytes: bytearray):
        def chunk(tag: bytes, data: bytes) -> bytes:
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        stride = size * 3
        raw = bytearray((stride + 1) * size)
        for row in range(size):
            dst = row * (stride + 1)
            src = row * stride
            raw[dst] = 0
            raw[dst + 1 : dst + 1 + stride] = rgb_bytes[src : src + stride]
        ihdr = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
        with open(filepath, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), level=6)) + chunk(b"IEND", b""))

    def _gen_brushed_rgb(size: int, base_srgb, contrast=0.22, seed=11) -> bytearray:
        out = bytearray(size * size * 3)
        r0, g0, b0 = base_srgb
        idx = 0
        for y in range(size):
            v = y / size
            row_s = (_hash2(0, y, seed) - 0.5) * 0.70
            for x in range(size):
                u = x / size
                m = 1.0 + contrast * (row_s * 0.55 + (_tile_noise(u, v, 4, 32, seed + 1) - 0.5) * 0.90 + (_tile_noise(u, v, 8, 8, seed + 2) - 0.5) * 0.70)
                out[idx], out[idx + 1], out[idx + 2] = _u8(r0 * m), _u8(g0 * m), _u8(b0 * m)
                idx += 3
        return out

    def _gen_parkerized_rgb(size: int, base_srgb, contrast=0.22, seed=23) -> bytearray:
        out = bytearray(size * size * 3)
        r0, g0, b0 = base_srgb
        idx = 0
        for y in range(size):
            v = y / size
            for x in range(size):
                u = x / size
                m = 1.0 + contrast * ((_tile_noise(u, v, 6, 6, seed) - 0.5) * 0.85 + (_tile_noise(u, v, 16, 16, seed + 5) - 0.5) * 0.65 + (_hash2(x, y, seed + 9) - 0.5) * 0.45)
                out[idx], out[idx + 1], out[idx + 2] = _u8(r0 * m), _u8(g0 * m), _u8(b0 * m)
                idx += 3
        return out

    def _gen_wood_rgb(size: int, dark_srgb, light_srgb, rings=7.0, seed=37) -> bytearray:
        out = bytearray(size * size * 3)
        dr, dg, db = dark_srgb
        lr, lg, lb = light_srgb
        idx = 0
        for y in range(size):
            v = y / size
            for x in range(size):
                u = x / size
                warp = (_tile_noise(u, v, 3, 6, seed) - 0.5) * 0.58 + (_tile_noise(u, v, 6, 12, seed + 3) - 0.5) * 0.24
                grain = (0.5 + 0.5 * math.sin((v * rings + warp) * math.tau)) ** 0.72
                t = max(0.0, min(1.0, grain + (_tile_noise(u, v, 8, 48, seed + 7) - 0.5) * 0.16))
                out[idx], out[idx + 1], out[idx + 2] = _u8(dr + (lr - dr) * t), _u8(dg + (lg - dg) * t), _u8(db + (lb - db) * t)
                idx += 3
        return out

    W_TEX_SIZE = 160
    W_TEX_PATHS = {}

    def init_weapon_textures():
        if W_TEX_PATHS:
            return
        os.makedirs(PROC_TEX_DIR, exist_ok=True)
        gens = {
            "blued_steel": lambda: _gen_brushed_rgb(W_TEX_SIZE, (0.26, 0.30, 0.37), 0.26, 11),
            "parkerized": lambda: _gen_parkerized_rgb(W_TEX_SIZE, (0.21, 0.22, 0.24), 0.22, 23),
            "gunmetal": lambda: _gen_brushed_rgb(W_TEX_SIZE, (0.16, 0.17, 0.20), 0.24, 31),
            "walnut": lambda: _gen_wood_rgb(W_TEX_SIZE, (0.26, 0.115, 0.046), (0.60, 0.34, 0.145), 7.5, 53),
            "bakelite": lambda: _gen_wood_rgb(W_TEX_SIZE, (0.28, 0.085, 0.048), (0.52, 0.19, 0.095), 4.5, 97),
            "olive_drum": lambda: _gen_parkerized_rgb(W_TEX_SIZE, (0.24, 0.31, 0.18), 0.20, 89),
            "raygun_crimson": lambda: _gen_brushed_rgb(W_TEX_SIZE, (0.76, 0.07, 0.06), 0.22, 41),
        }
        for key, fn in gens.items():
            p = os.path.join(PROC_TEX_DIR, f"v2_{key}.png")
            _write_rgb_png(p, W_TEX_SIZE, fn())
            W_TEX_PATHS[key] = p

    class WeaponMaterialLib:
        SPECS = {
            "blued_steel": dict(tex="blued_steel", metallic=0.68, roughness=0.32),
            "parkerized": dict(tex="parkerized", metallic=0.58, roughness=0.44),
            "gunmetal": dict(tex="gunmetal", metallic=0.72, roughness=0.28),
            "chrome": dict(color=(0.78, 0.82, 0.86, 1.0), metallic=0.84, roughness=0.14),
            "walnut": dict(tex="walnut", metallic=0.04, roughness=0.40),
            "bakelite": dict(tex="bakelite", metallic=0.08, roughness=0.32),
            "olive_drum": dict(tex="olive_drum", metallic=0.32, roughness=0.46),
            "rubber_grip": dict(color=(0.03, 0.032, 0.036, 1.0), metallic=0.04, roughness=0.82),
            "brass": dict(color=(0.76, 0.52, 0.13, 1.0), metallic=0.82, roughness=0.24),
            "copper": dict(color=(0.74, 0.30, 0.11, 1.0), metallic=0.84, roughness=0.24),
            "ceramic": dict(color=(0.76, 0.74, 0.68, 1.0), metallic=0.02, roughness=0.22),
            "raygun_crimson": dict(tex="raygun_crimson", metallic=0.56, roughness=0.18),
            "industrial_steel": dict(file_tex=RUSTED_METAL_PATH, metallic=0.62, roughness=0.40),
            "bore_dark": dict(color=(0.008, 0.008, 0.010, 1.0), metallic=0.05, roughness=0.96),
            "sight_white": dict(color=(0.95, 1.0, 0.96, 1.0), metallic=0.0, roughness=0.25, emission=(0.85, 1.0, 0.90, 1.0), emission_strength=1.8),
            "lens_reflex": dict(color=(0.08, 0.36, 0.24, 1.0), metallic=0.10, roughness=0.05, alpha=0.24),
            "glow_cyan": dict(color=(0.12, 0.90, 1.0, 1.0), metallic=0.0, roughness=0.10, emission=(0.08, 0.88, 1.0, 1.0), emission_strength=5.2),
            "glow_emerald": dict(color=(0.08, 1.0, 0.32, 1.0), metallic=0.0, roughness=0.12, emission=(0.06, 1.0, 0.36, 1.0), emission_strength=5.0),
            "glow_amber": dict(color=(1.0, 0.66, 0.10, 1.0), metallic=0.0, roughness=0.18, emission=(1.0, 0.60, 0.06, 1.0), emission_strength=3.0),
        }

        def __init__(self):
            self._mats = {}
            self._imgs = {}

        def _get_img(self, filepath, name_hint=None):
            if filepath not in self._imgs:
                img = bpy.data.images.load(filepath, check_existing=False)
                if name_hint:
                    img.name = name_hint
                img.colorspace_settings.name = "sRGB"
                img.pack()
                self._imgs[filepath] = img
            return self._imgs[filepath]

        def get(self, name: str):
            if name in self._mats:
                return self._mats[name]
            spec = self.SPECS[name]
            mat = bpy.data.materials.new(name=f"Mat_{name}")
            mat.use_nodes = True
            nt = mat.node_tree
            bsdf = nt.nodes["Principled BSDF"]
            if "tex" in spec:
                img = self._get_img(W_TEX_PATHS[spec["tex"]], f"Tex_{spec['tex']}")
                tn = nt.nodes.new("ShaderNodeTexImage")
                tn.image = img
                nt.links.new(tn.outputs["Color"], bsdf.inputs["Base Color"])
            elif "file_tex" in spec and os.path.exists(spec["file_tex"]):
                img = self._get_img(spec["file_tex"])
                tn = nt.nodes.new("ShaderNodeTexImage")
                tn.image = img
                nt.links.new(tn.outputs["Color"], bsdf.inputs["Base Color"])
            else:
                bsdf.inputs["Base Color"].default_value = spec.get("color", (0.5, 0.5, 0.5, 1.0))
            bsdf.inputs["Metallic"].default_value = spec.get("metallic", 0.0)
            bsdf.inputs["Roughness"].default_value = spec.get("roughness", 0.5)
            if "emission" in spec:
                bsdf.inputs["Emission Color"].default_value = spec["emission"]
                bsdf.inputs["Emission Strength"].default_value = spec.get("emission_strength", 1.0)
            if "alpha" in spec and spec["alpha"] < 1.0:
                bsdf.inputs["Alpha"].default_value = spec["alpha"]
                mat.blend_method = "BLEND"
            self._mats[name] = mat
            return mat

    def _apply_weapon_box_uvs(bm: bmesh.types.BMesh, uv_scale=4.5):
        uv_layer = bm.loops.layers.uv.verify()
        for face in bm.faces:
            n = face.normal
            ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
            for loop in face.loops:
                co = loop.vert.co
                if ax >= ay and ax >= az:
                    loop[uv_layer].uv = (co.y * uv_scale, co.z * uv_scale)
                elif az >= ax and az >= ay:
                    loop[uv_layer].uv = (co.y * uv_scale, co.x * uv_scale)
                else:
                    loop[uv_layer].uv = (co.x * uv_scale, co.z * uv_scale)

    class WeaponBuilder:
        def __init__(self, weapon_name: str, uv_scale: float = 4.6):
            clear_scene()
            self.weapon_name = weapon_name
            self.uv_scale = uv_scale
            self.mats = WeaponMaterialLib()
            self._group_bms = {}
            self._group_mats = {}
            self._group_smooth = {}
            self._empties = []

        def register_group(self, name: str, mat_key: str, smooth_deg: float = 38.0):
            if name not in self._group_bms:
                self._group_bms[name] = bmesh.new()
                self._group_mats[name] = mat_key
                self._group_smooth[name] = smooth_deg

        def add_empty(self, name: str, loc):
            self._empties.append((name, Vector(loc)))

        def _merge(self, group: str, sub_bm: bmesh.types.BMesh, bevel=0.0, segs=2):
            target = self._group_bms[group]
            bmesh.ops.recalc_face_normals(sub_bm, faces=list(sub_bm.faces))
            tmp_mesh = bpy.data.meshes.new("_tmp_w")
            sub_bm.to_mesh(tmp_mesh)
            sub_bm.free()
            if bevel > 1e-6:
                tmp_obj = bpy.data.objects.new("_tmp_wo", tmp_mesh)
                bpy.context.collection.objects.link(tmp_obj)
                mod = tmp_obj.modifiers.new("Bevel", "BEVEL")
                mod.width = bevel
                mod.segments = segs
                mod.limit_method = "ANGLE"
                mod.angle_limit = math.radians(30.0)
                mod.use_clamp_overlap = True
                deps = bpy.context.evaluated_depsgraph_get()
                ev_mesh = bpy.data.meshes.new_from_object(tmp_obj.evaluated_get(deps))
                target.from_mesh(ev_mesh)
                bpy.data.objects.remove(tmp_obj, do_unlink=True)
                bpy.data.meshes.remove(ev_mesh, do_unlink=True)
            else:
                target.from_mesh(tmp_mesh)
            bpy.data.meshes.remove(tmp_mesh, do_unlink=True)

        def add_box(self, group, center, size, bevel=0.0018, segs=2, rot=(0.0, 0.0, 0.0), taper_top=1.0, taper_bot=1.0, taper_front_x=1.0, taper_front_z=1.0):
            sx, sy, sz = size
            bm = bmesh.new()
            bmesh.ops.create_cube(bm, size=1.0)
            for v in bm.verts:
                x, y, z = v.co.x * sx, v.co.y * sy, v.co.z * sz
                x *= taper_top if v.co.z > 0 else taper_bot
                if v.co.y > 0:
                    x *= taper_front_x
                    z *= taper_front_z
                v.co = Vector((x, y, z))
            mat = Matrix.Translation(Vector(center)) @ Euler(rot, "XYZ").to_matrix().to_4x4()
            bmesh.ops.transform(bm, matrix=mat, verts=bm.verts)
            self._merge(group, bm, bevel=bevel, segs=segs)

        def add_profile_x(self, group, pts_yz, width_x, x_center=0.0, bevel=0.0022, segs=2, taper_top=1.0, taper_bot=1.0, rot=(0.0, 0.0, 0.0)):
            bm = bmesh.new()
            z_vals = [p[1] for p in pts_yz]
            z_min, z_span = min(z_vals), max(max(z_vals) - min(z_vals), 1e-6)
            hw = width_x * 0.5
            lv, rv = [], []
            for y, z in pts_yz:
                w = taper_bot + (taper_top - taper_bot) * ((z - z_min) / z_span)
                lv.append(bm.verts.new((x_center - hw * w, y, z)))
                rv.append(bm.verts.new((x_center + hw * w, y, z)))
            bm.faces.new(lv)
            bm.faces.new(list(reversed(rv)))
            n = len(pts_yz)
            for i in range(n):
                j = (i + 1) % n
                bm.faces.new((lv[i], rv[i], rv[j], lv[j]))
            if rot != (0.0, 0.0, 0.0):
                piv = Vector((x_center, sum(p[0] for p in pts_yz) / n, sum(p[1] for p in pts_yz) / n))
                mat = Matrix.Translation(piv) @ Euler(rot, "XYZ").to_matrix().to_4x4() @ Matrix.Translation(-piv)
                bmesh.ops.transform(bm, matrix=mat, verts=bm.verts)
            self._merge(group, bm, bevel=bevel, segs=segs)

        def add_lathe_y(self, group, profile_yr, x=0.0, z=0.0, segs=24, cap_start=True, cap_end=True, scale_x=1.0, scale_z=1.0):
            bm = bmesh.new()
            rings = [[bm.verts.new((x + math.cos(k * math.tau / segs) * r * scale_x, y, z + math.sin(k * math.tau / segs) * r * scale_z))
                      for k in range(segs)] for y, r in profile_yr]
            for ri in range(len(rings) - 1):
                r0, r1 = rings[ri], rings[ri + 1]
                for k in range(segs):
                    kn = (k + 1) % segs
                    bm.faces.new((r0[k], r0[kn], r1[kn], r1[k]))
            if cap_start and profile_yr[0][1] > 1e-6:
                bm.faces.new(list(reversed(rings[0])))
            if cap_end and profile_yr[-1][1] > 1e-6:
                bm.faces.new(rings[-1])
            self._merge(group, bm, bevel=0.0)

        def add_cyl_y(self, group, y0, y1, r0, r1=None, x=0.0, z=0.0, segs=22, hollow_r=None, bore_group=None, bore_depth=0.032, scale_x=1.0, scale_z=1.0):
            if r1 is None:
                r1 = r0
            if hollow_r is not None and hollow_r < min(r0, r1):
                depth = min(bore_depth, abs(y1 - y0) * 0.8)
                self.add_lathe_y(group, [(y0, r0), (y1, r1), (y1, hollow_r), (y1 - depth, hollow_r)], x=x, z=z, segs=segs, cap_start=True, cap_end=False, scale_x=scale_x, scale_z=scale_z)
                if bore_group:
                    self.add_lathe_y(bore_group, [(y1 - depth, hollow_r * 0.98), (y1 - 0.0015, hollow_r * 0.98)], x=x, z=z, segs=max(14, segs // 2), cap_start=True, cap_end=False, scale_x=scale_x, scale_z=scale_z)
            else:
                self.add_lathe_y(group, [(y0, r0), (y1, r1)], x=x, z=z, segs=segs, cap_start=True, cap_end=True, scale_x=scale_x, scale_z=scale_z)

        def add_cyl_axis(self, group, p0, p1, r0, r1=None, segs=16):
            if r1 is None:
                r1 = r0
            v0, v1 = Vector(p0), Vector(p1)
            delta = v1 - v0
            if delta.length < 1e-6:
                return
            bm = bmesh.new()
            bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segs, radius1=r0, radius2=r1, depth=delta.length)
            quat = Vector((0, 0, 1)).rotation_difference(delta.normalized())
            bmesh.ops.transform(bm, matrix=Matrix.Translation((v0 + v1) * 0.5) @ quat.to_matrix().to_4x4(), verts=bm.verts)
            self._merge(group, bm, bevel=0.0)

        def add_sphere(self, group, center, radius, segs=16, rings=10, scale=(1.0, 1.0, 1.0)):
            bm = bmesh.new()
            bmesh.ops.create_uvsphere(bm, u_segments=segs, v_segments=rings, radius=radius)
            mat = Matrix.Translation(Vector(center)) @ Matrix.Diagonal((scale[0], scale[1], scale[2], 1.0))
            bmesh.ops.transform(bm, matrix=mat, verts=bm.verts)
            self._merge(group, bm, bevel=0.0)

        def add_torus_y(self, group, y, z, major_r, minor_r, x=0.0, segs_maj=24, segs_min=10, arc_start=0.0, arc_end=math.tau):
            bm = bmesh.new()
            closed = abs((arc_end - arc_start) - math.tau) < 1e-4
            steps = segs_maj if closed else segs_maj + 1
            rings = []
            for i in range(steps):
                a = arc_start + (arc_end - arc_start) * (i / segs_maj)
                ca, sa = math.cos(a), math.sin(a)
                rings.append([bm.verts.new((x + ca * (major_r + minor_r * math.cos(j * math.tau / segs_min)),
                                            y + minor_r * math.sin(j * math.tau / segs_min),
                                            z + sa * (major_r + minor_r * math.cos(j * math.tau / segs_min))))
                              for j in range(segs_min)])
            rc = len(rings)
            for i in range(rc if closed else rc - 1):
                r0, r1 = rings[i], rings[(i + 1) % rc]
                for j in range(segs_min):
                    jn = (j + 1) % segs_min
                    bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))
            if not closed:
                bm.faces.new(list(reversed(rings[0])))
                bm.faces.new(rings[-1])
            self._merge(group, bm, bevel=0.0)

        def add_tube_path(self, group, pts_3d, radius, segs=10):
            pts = [Vector(p) for p in pts_3d]
            n = len(pts)
            if n < 2:
                return
            bm = bmesh.new()
            rings = []
            prev_up = None
            for i in range(n):
                if i == 0:
                    tang = (pts[1] - pts[0]).normalized()
                elif i == n - 1:
                    tang = (pts[-1] - pts[-2]).normalized()
                else:
                    t = (pts[i] - pts[i - 1]).normalized() + (pts[i + 1] - pts[i]).normalized()
                    tang = t.normalized() if t.length > 1e-6 else (pts[i + 1] - pts[i]).normalized()
                if prev_up is None:
                    ref = Vector((1, 0, 0)) if abs(tang.x) < 0.85 else Vector((0, 0, 1))
                    up = (ref - tang * ref.dot(tang)).normalized()
                else:
                    up = prev_up - tang * prev_up.dot(tang)
                    up = up.normalized() if up.length > 1e-5 else Vector((0, 0, 1))
                right = tang.cross(up).normalized()
                prev_up = up
                rings.append([bm.verts.new(pts[i] + (right * math.cos(j * math.tau / segs) + up * math.sin(j * math.tau / segs)) * radius)
                              for j in range(segs)])
            for i in range(n - 1):
                r0, r1 = rings[i], rings[i + 1]
                for j in range(segs):
                    jn = (j + 1) % segs
                    bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))
            bm.faces.new(list(reversed(rings[0])))
            bm.faces.new(rings[-1])
            self._merge(group, bm, bevel=0.0)

        def add_trigger_guard(self, group, y_rear, y_front, z_top, z_bot, width=0.0044):
            pts = [
                (0.0, y_rear, z_top),
                (0.0, y_rear + (y_front - y_rear) * 0.14, z_bot + 0.003),
                (0.0, (y_rear + y_front) * 0.5, z_bot),
                (0.0, y_front - (y_front - y_rear) * 0.12, z_bot + 0.004),
                (0.0, y_front, z_top),
            ]
            self.add_tube_path(group, pts, radius=width * 0.5, segs=10)
            ty = y_rear + (y_front - y_rear) * 0.42
            self.add_tube_path(group, [(0.0, ty + 0.003, z_top - 0.001), (0.0, ty - 0.001, (z_top + z_bot) * 0.52), (0.0, ty + 0.004, z_bot + 0.007)], radius=width * 0.42, segs=8)

        def finalize_and_export(self, filepath: str):
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            for gname, bm in self._group_bms.items():
                if len(bm.verts) == 0:
                    bm.free()
                    continue
                bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
                _apply_weapon_box_uvs(bm, uv_scale=self.uv_scale)
                mesh = bpy.data.meshes.new(gname)
                bm.to_mesh(mesh)
                bm.free()
                if len(mesh.polygons) > 0:
                    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
                mesh.use_auto_smooth = True
                mesh.auto_smooth_angle = math.radians(self._group_smooth.get(gname, 38.0))
                mesh.update()
                obj = bpy.data.objects.new(gname, mesh)
                bpy.context.collection.objects.link(obj)
                obj.data.materials.append(self.mats.get(self._group_mats[gname]))
            for ename, loc in self._empties:
                empty = bpy.data.objects.new(ename, None)
                empty.empty_display_type = "PLAIN_AXES"
                empty.empty_display_size = 0.015
                empty.location = loc
                bpy.context.collection.objects.link(empty)
            bpy.ops.export_scene.gltf(
                filepath=filepath,
                export_format="GLB",
                export_yup=True,
                export_apply=True,
                export_materials="EXPORT",
                export_texcoords=True,
                export_normals=True,
            )
            return filepath

    # =========================================================================
    # WEAPON 1: PPSh-41 (~0.76m length, Y: -0.25 to +0.51, sight line Z = 0.048)
    #   71-rd circular drum mag, perforated barrel cooling shroud, warm wood stock, iron sights
    # =========================================================================
    def build_ppsh41():
        wb = WeaponBuilder("ppsh41", uv_scale=4.6)
        wb.register_group("Camo_Receiver", "blued_steel")
        wb.register_group("Camo_Shroud", "parkerized")
        wb.register_group("Drum_Magazine", "blued_steel")
        wb.register_group("Wood_Stock", "walnut")
        wb.register_group("Iron_Sights", "parkerized")
        wb.register_group("Sight_Dots", "sight_white")
        wb.register_group("Controls_Hardware", "gunmetal")
        wb.register_group("Barrel_Bore", "bore_dark")

        # Iconic Smooth Contoured Warm Walnut Rifle Stock + Semi-Pistol Grip Wrist (Y: -0.255 to +0.165)
        stock_pts = [
            (-0.255,  0.016),  # Heel of buttstock
            (-0.105,  0.018),  # Comb into wrist
            (-0.048,  0.014),  # Upper receiver cradle
            ( 0.055,  0.012),
            ( 0.168,  0.008),  # Forward stock nose under drum well
            ( 0.162, -0.022),
            ( 0.045, -0.024),
            (-0.028, -0.024),  # Trigger guard junction
            (-0.064, -0.056),  # Curved grip wrist belly
            (-0.105, -0.062),
            (-0.255, -0.098),  # Toe of buttstock
        ]
        wb.add_profile_x("Wood_Stock", stock_pts, width_x=0.038, bevel=0.0055, segs=3, taper_top=0.86)
        # Steel buttplate + rear sling swivel
        wb.add_box("Controls_Hardware", (0.0, -0.259, -0.041), (0.036, 0.009, 0.114), bevel=0.002)
        wb.add_torus_y("Controls_Hardware", y=-0.228, z=-0.096, major_r=0.009, minor_r=0.0022, segs_maj=16, segs_min=6)

        # Tubular Stamped Upper Receiver + Rear Hinged Receiver Latch (Y: -0.088 to +0.160)
        wb.add_cyl_y("Camo_Receiver", -0.088, 0.162, 0.0182, 0.0182, z=0.022, segs=24)
        wb.add_box("Camo_Receiver", (0.0, 0.035, 0.014), (0.034, 0.235, 0.022), bevel=0.0026, segs=2)
        # Top ejection port recess + right-side bolt charging handle with safety slider
        wb.add_box("Barrel_Bore", (0.0, 0.068, 0.037), (0.016, 0.048, 0.008), bevel=0.001, segs=1)
        wb.add_tube_path("Controls_Hardware", [(0.017, 0.018, 0.022), (0.036, 0.018, 0.022), (0.040, 0.014, 0.024)], radius=0.0046, segs=10)
        wb.add_box("Controls_Hardware", (0.041, 0.014, 0.024), (0.008, 0.014, 0.012), bevel=0.0018, segs=1)
        wb.add_trigger_guard("Controls_Hardware", -0.056, 0.004, -0.020, -0.050, width=0.0042)

        # Iconic Perforated Steel Barrel Cooling Shroud + Integrated Slanted Compensator (Y: +0.160 to +0.510)!
        # Inner steel barrel visible inside vents!
        wb.add_cyl_y("Controls_Hardware", 0.155, 0.468, 0.0088, 0.0082, z=0.022, segs=20, hollow_r=0.0052, bore_group="Barrel_Bore")
        # Perforated outer shroud constructed with circumferential bands + longitudinal struts = genuine open cooling vents!
        y_sh0, y_sh1 = 0.160, 0.478
        sh_r = 0.0175
        n_rings = 9
        for i in range(n_rings):
            ry = y_sh0 + (y_sh1 - y_sh0) * (i / (n_rings - 1))
            wb.add_cyl_y("Camo_Shroud", ry - 0.007, ry + 0.007, sh_r, sh_r, z=0.022, segs=22, hollow_r=sh_r - 0.0032)
        # 6 longitudinal shroud bridges between bands so clean rectangular/oval vent cutouts open around all flanks!
        for k in range(6):
            ang = (k / 6.0) * math.tau + math.pi / 6.0
            sx = math.cos(ang) * (sh_r - 0.0015)
            sz = 0.022 + math.sin(ang) * (sh_r - 0.0015)
            wb.add_box("Camo_Shroud", (sx, (y_sh0 + y_sh1) * 0.5, sz), (0.0068, y_sh1 - y_sh0, 0.0068), bevel=0.0008, segs=1, rot=(0.0, ang, 0.0))
        # Iconic PPSh-41 Slanted Front Muzzle Compensator Tip (Y: 0.475 to 0.510)!
        wb.add_profile_x(
            "Camo_Shroud",
            [(0.472, 0.004), (0.510, 0.004), (0.502, 0.012), (0.494, 0.039), (0.472, 0.039)],
            width_x=0.034, bevel=0.0022, segs=2,
        )
        wb.add_cyl_y("Barrel_Bore", 0.470, 0.506, 0.0085, 0.0085, z=0.022, segs=16)

        # ICONIC 71-ROUND CIRCULAR STEEL DRUM MAGAZINE (centered Y = 0.098, Z = -0.088, R = 0.068m!)
        wb.add_box("Drum_Magazine", (0.0, 0.098, -0.020), (0.028, 0.044, 0.038), bevel=0.002)
        wb.add_lathe_y("Drum_Magazine", [(0.072, 0.064), (0.076, 0.069), (0.120, 0.069), (0.124, 0.064)], x=0.0, z=-0.088, segs=32)
        # Concentric stamped reinforcement rings + latch tabs on front & back drum faces
        for fy in (0.071, 0.125):
            wb.add_torus_y("Drum_Magazine", y=fy, z=-0.088, major_r=0.048, minor_r=0.0030, segs_maj=28, segs_min=8)
            wb.add_torus_y("Drum_Magazine", y=fy, z=-0.088, major_r=0.022, minor_r=0.0028, segs_maj=22, segs_min=8)
        wb.add_box("Controls_Hardware", (0.0, 0.128, -0.088), (0.036, 0.007, 0.012), bevel=0.0014, rot=(0.0, 0.35, 0.0))
        wb.add_box("Controls_Hardware", (0.0, 0.098, -0.158), (0.022, 0.036, 0.010), bevel=0.0015)

        # Classic PPSh-41 Flip L-Rear Iron Sight & Hooded Front Post Sight (sight line Z = 0.048)
        wb.add_box("Iron_Sights", (0.0, -0.020, 0.042), (0.018, 0.026, 0.008), bevel=0.0012)
        for side in (-1.0, 1.0):
            wb.add_box("Iron_Sights", (side * 0.0056, -0.028, 0.0485), (0.0045, 0.006, 0.009), bevel=0.0005, segs=1)
        wb.add_box("Iron_Sights", (0.0, 0.468, 0.040), (0.014, 0.018, 0.010), bevel=0.0012)
        wb.add_torus_y("Iron_Sights", y=0.468, z=0.050, major_r=0.0105, minor_r=0.0019, segs_maj=22, segs_min=8, arc_start=-0.25, arc_end=math.pi + 0.25)
        wb.add_box("Iron_Sights", (0.0, 0.468, 0.0465), (0.0022, 0.004, 0.009), bevel=0.0004, segs=1)
        wb.add_sphere("Sight_Dots", (0.0, 0.466, 0.0505), 0.0016, segs=10, rings=8)

        wb.add_empty("MuzzlePoint", (0.0, 0.510, 0.022))
        return wb.finalize_and_export(os.path.join(WEAPON_DIR, "ppsh41.glb"))

    # =========================================================================
    # WEAPON 2: MG42 (~0.94m length, Y: -0.26 to +0.68, sight line Z = 0.055)
    #   Heavy ventilated rectangular barrel shroud, side drum/belt box, folded bipod,
    #   top feed cover, trapezoidal buttstock, flared recoil booster!
    # =========================================================================
    def build_mg42():
        wb = WeaponBuilder("mg42", uv_scale=3.8)
        wb.register_group("Camo_Receiver", "parkerized")
        wb.register_group("Camo_Shroud", "blued_steel")
        wb.register_group("Camo_Barrel", "gunmetal")
        wb.register_group("Ammo_Drum", "olive_drum")
        wb.register_group("Brass_Belt", "brass")
        wb.register_group("Bipod_Hardware", "gunmetal")
        wb.register_group("Wood_Stock", "walnut")
        wb.register_group("Bakelite_Grip", "bakelite")
        wb.register_group("Iron_Sights", "parkerized")
        wb.register_group("Controls_Hardware", "gunmetal")
        wb.register_group("Barrel_Bore", "bore_dark")

        # Heavy Rectangular Stamped MG42 Receiver (Y: -0.088 to +0.155)
        wb.add_box("Camo_Receiver", (0.0, 0.032, 0.014), (0.052, 0.245, 0.048), bevel=0.0032, segs=2)
        # Iconic Ribbed Hinged Top Feed Tray Cover (Y: -0.068 to +0.148, Z = 0.044)
        wb.add_box("Camo_Receiver", (0.0, 0.040, 0.042), (0.048, 0.214, 0.015), bevel=0.0024, segs=2, taper_top=0.88)
        for ry in (-0.045, -0.005, 0.035, 0.075, 0.115):
            wb.add_box("Camo_Receiver", (0.0, ry, 0.050), (0.042, 0.010, 0.005), bevel=0.001, segs=1)
        # Right-side charging handle slot & heavy T-cocking handle
        wb.add_box("Controls_Hardware", (0.030, -0.015, 0.016), (0.010, 0.115, 0.010), bevel=0.0014)
        wb.add_cyl_axis("Controls_Hardware", (0.028, 0.018, 0.016), (0.056, 0.018, 0.016), 0.0055, segs=12)
        wb.add_cyl_axis("Controls_Hardware", (0.054, 0.002, 0.016), (0.054, 0.034, 0.016), 0.0072, segs=14)

        # ICONIC HEAVY VENTILATED RECTANGULAR MG42 BARREL SHROUD (Y: +0.155 to +0.585)!
        wb.add_box("Camo_Shroud", (0.0, 0.370, 0.020), (0.044, 0.430, 0.042), bevel=0.0042, segs=2, taper_front_x=0.84, taper_front_z=0.88)
        # Dark recessed oval/rectangular cooling vent slots running along left, right & top faces!
        for i in range(9):
            vy = 0.195 + i * 0.042
            for side in (-1.0, 1.0):
                wb.add_box("Barrel_Bore", (side * 0.0205, vy, 0.020), (0.005, 0.026, 0.016), bevel=0.002, segs=1)
            wb.add_box("Barrel_Bore", (0.0, vy, 0.040), (0.016, 0.024, 0.005), bevel=0.002, segs=1)
        # Quick-change barrel latch door on right side
        wb.add_box("Controls_Hardware", (0.025, 0.195, 0.018), (0.008, 0.068, 0.026), bevel=0.0015)

        # Inner heavy barrel + Iconic Flared Conical Recoil Booster Muzzle Cone (Y: 0.585 to 0.680)!
        wb.add_cyl_y("Camo_Barrel", 0.560, 0.605, 0.0145, 0.0138, z=0.022, segs=22)
        wb.add_lathe_y(
            "Camo_Barrel",
            [(0.602, 0.015), (0.614, 0.019), (0.642, 0.014), (0.680, 0.021), (0.680, 0.014), (0.630, 0.0085)],
            z=0.022, segs=24, cap_start=True, cap_end=False,
        )
        wb.add_cyl_y("Barrel_Bore", 0.615, 0.642, 0.0084, z=0.022, segs=16)

        # SIDE ASSAULT DRUM / BELT BOX (left flank X = -0.072) + EXPOSED LINKED BRASS AMMO BELT!
        wb.add_box("Ammo_Drum", (-0.044, 0.055, 0.016), (0.036, 0.056, 0.036), bevel=0.003)
        wb.add_lathe_y(
            "Ammo_Drum",
            [(0.024, 0.058), (0.028, 0.064), (0.088, 0.064), (0.092, 0.058)],
            x=-0.078, z=-0.018, segs=28,
        )
        for fy in (0.023, 0.093):
            wb.add_torus_y("Ammo_Drum", y=fy, z=-0.018, x=-0.078, major_r=0.042, minor_r=0.0028, segs_maj=22, segs_min=8)
        # Linked gleaming brass 7.92mm cartridges feeding up from drum into left feedway!
        for ci in range(5):
            cx = -0.056 + ci * 0.008
            cz = 0.010 + ci * 0.0065
            wb.add_cyl_y("Brass_Belt", 0.032, 0.082, 0.0046, 0.0032, x=cx, z=cz, segs=10)

        # FOLDED HEAVY STAMPED BIPOD LEGS UNDERNEATH SHROUD (hinged at Y = 0.545, folded back to Y = 0.255!)
        wb.add_cyl_y("Bipod_Hardware", 0.532, 0.560, 0.022, z=0.014, segs=18)
        for side in (-1.0, 1.0):
            wb.add_cyl_axis("Bipod_Hardware", (side * 0.018, 0.546, 0.000), (side * 0.028, 0.255, -0.018), 0.0062, segs=10)
            wb.add_box("Bipod_Hardware", (side * 0.030, 0.248, -0.022), (0.016, 0.034, 0.022), bevel=0.002)

        # Classic Trapezoidal MG42 Wooden Buttstock + Bakelite Pistol Grip!
        stock_pts = [
            (-0.262,  0.022),
            (-0.088,  0.030),
            (-0.088, -0.008),
            (-0.145, -0.024),
            (-0.168, -0.068),
            (-0.262, -0.096),
        ]
        wb.add_profile_x("Wood_Stock", stock_pts, width_x=0.044, bevel=0.0055, segs=3, taper_top=0.84)
        wb.add_box("Controls_Hardware", (0.0, -0.266, -0.037), (0.040, 0.010, 0.118), bevel=0.002)
        # Pistol grip frame + bakelite side grip scales + trigger guard
        wb.add_profile_x("Bakelite_Grip", [(-0.072, -0.010), (-0.032, -0.010), (-0.052, -0.104), (-0.090, -0.096)], width_x=0.030, bevel=0.004, segs=2)
        wb.add_trigger_guard("Controls_Hardware", -0.034, 0.020, -0.010, -0.042, width=0.0046)

        # MG42 Rear Tangent Iron Sight & Folding Front Post Sight (sight line Z = 0.056)
        wb.add_box("Iron_Sights", (0.0, 0.148, 0.050), (0.024, 0.032, 0.009), bevel=0.0012)
        for side in (-1.0, 1.0):
            wb.add_box("Iron_Sights", (side * 0.0068, 0.142, 0.0565), (0.0052, 0.008, 0.008), bevel=0.0005, segs=1)
        wb.add_box("Iron_Sights", (0.0, 0.565, 0.044), (0.016, 0.016, 0.014), bevel=0.0014)
        wb.add_box("Iron_Sights", (0.0, 0.565, 0.055), (0.0028, 0.006, 0.014), bevel=0.0005, segs=1)
        wb.add_torus_y("Iron_Sights", y=0.565, z=0.056, major_r=0.011, minor_r=0.0018, segs_maj=22, segs_min=8, arc_start=-0.2, arc_end=math.pi + 0.2)

        wb.add_empty("MuzzlePoint", (0.0, 0.680, 0.022))
        return wb.finalize_and_export(os.path.join(WEAPON_DIR, "mg42.glb"))

    # =========================================================================
    # WEAPON 3: WUNDERWAFFE DG-2 (~0.84m length, Y: -0.24 to +0.60, sight line Z = 0.068)
    #   Brass/gunmetal Tesla rail body, 3 glowing cyan Element-115 vacuum lightbulbs along
    #   top rail, copper induction coils, side battery pack, forked arc prongs at muzzle!
    # =========================================================================
    def build_wunderwaffe():
        wb = WeaponBuilder("wunderwaffe", uv_scale=4.0)
        wb.register_group("Camo_Receiver", "industrial_steel")
        wb.register_group("Camo_Rail", "gunmetal")
        wb.register_group("Brass_Accents", "brass")
        wb.register_group("Copper_Coils", "copper")
        wb.register_group("Ceramic_Rings", "ceramic")
        wb.register_group("Battery_Pack", "parkerized")
        wb.register_group("Glow_Bulbs", "glow_cyan")
        wb.register_group("Glow_Core", "glow_cyan")
        wb.register_group("Glow_Dial", "glow_amber")
        wb.register_group("Wood_Stock", "walnut")
        wb.register_group("Controls_Hardware", "gunmetal")
        wb.register_group("Iron_Sights", "brass")

        # Heavy Oiled Walnut Industrial Rifle Buttstock & Pistol Grip (Y: -0.245 to -0.068)
        wb.add_profile_x(
            "Wood_Stock",
            [(-0.245, 0.018), (-0.082, 0.028), (-0.082, -0.012), (-0.150, -0.036), (-0.245, -0.092)],
            width_x=0.042, bevel=0.0055, segs=3, taper_top=0.84,
        )
        wb.add_box("Brass_Accents", (0.0, -0.249, -0.037), (0.038, 0.010, 0.112), bevel=0.002)
        wb.add_profile_x("Wood_Stock", [(-0.078, -0.012), (-0.036, -0.012), (-0.056, -0.106), (-0.094, -0.098)], width_x=0.030, bevel=0.004, segs=2)
        wb.add_trigger_guard("Brass_Accents", -0.038, 0.018, -0.012, -0.044, width=0.0048)

        # Heavy Gunmetal & Brass Tesla Receiver Chassis (Y: -0.085 to +0.235)
        wb.add_box("Camo_Receiver", (0.0, 0.075, 0.014), (0.064, 0.320, 0.058), bevel=0.0050, segs=2, taper_top=0.92)
        # Top Brass Vacuum-Bulb Cradle Rail & Side Brass Reinforcement Flanges
        wb.add_box("Brass_Accents", (0.0, 0.085, 0.045), (0.048, 0.265, 0.012), bevel=0.0022)
        for side in (-1.0, 1.0):
            wb.add_box("Brass_Accents", (side * 0.034, 0.075, 0.016), (0.008, 0.295, 0.022), bevel=0.0018)

        # 3 ICONIC GLOWING ELECTRIC-CYAN ELEMENT-115 VACUUM LIGHTBULBS ALONG TOP RAIL!
        # Mounted slightly canted or inline along Y = -0.01, +0.075, +0.160 with brass sockets & protective wire cages!
        for by in (-0.010, 0.075, 0.160):
            # Brass Edison screw socket base
            wb.add_cyl_axis("Brass_Accents", (0.0, by, 0.048), (0.0, by, 0.062), 0.0155, 0.0140, segs=18)
            # Glowing electric-cyan rounded vacuum bulb glass dome!
            wb.add_cyl_axis("Glow_Bulbs", (0.0, by, 0.060), (0.0, by, 0.076), 0.0125, 0.0155, segs=18)
            wb.add_sphere("Glow_Bulbs", (0.0, by, 0.080), 0.0162, segs=18, rings=12, scale=(1.0, 1.0, 1.15))
            # Protective brass filament guard arch ring around each bulb
            wb.add_torus_y("Brass_Accents", y=by, z=0.076, major_r=0.0185, minor_r=0.0018, segs_maj=20, segs_min=6, arc_start=-0.1, arc_end=math.pi + 0.1)

        # Forward Twin Gunmetal Tesla Accelerator Rail Barrel + Glowing Cyan Plasma Core Rod (Y: 0.230 to 0.525)!
        wb.add_cyl_y("Glow_Core", 0.220, 0.535, 0.0125, 0.0105, z=0.022, segs=20)
        for side in (-1.0, 1.0):
            wb.add_box("Camo_Rail", (side * 0.024, 0.375, 0.022), (0.012, 0.295, 0.026), bevel=0.0022)
        wb.add_box("Camo_Rail", (0.0, 0.375, -0.004), (0.036, 0.295, 0.014), bevel=0.0022)

        # 6 HEAVY WOUND COPPER INDUCTION COILS + CERAMIC INSULATOR RINGS (Y: 0.255 to 0.480)!
        for i in range(6):
            cy = 0.258 + i * 0.042
            wb.add_torus_y("Copper_Coils", y=cy, z=0.022, major_r=0.034, minor_r=0.0075, segs_maj=26, segs_min=10)
            if i < 5:
                wb.add_torus_y("Ceramic_Rings", y=cy + 0.021, z=0.022, major_r=0.028, minor_r=0.0045, segs_maj=22, segs_min=8)

        # SIDE HIGH-VOLTAGE BATTERY PACK (left flank X = -0.056) + ANALOG GAUGE + COPPER JUMPER CABLES!
        wb.add_box("Battery_Pack", (-0.054, 0.055, 0.006), (0.040, 0.175, 0.074), bevel=0.0045, segs=2)
        wb.add_box("Brass_Accents", (-0.054, 0.055, 0.044), (0.036, 0.160, 0.008), bevel=0.0015)
        # Glowing cyan battery charge strip along side of pack
        wb.add_box("Glow_Core", (-0.075, 0.055, 0.010), (0.004, 0.120, 0.016), bevel=0.001, segs=1)
        # Vintage Brass Voltage Dial Gauge angled near rear left
        dial_p = Vector((-0.050, -0.052, 0.042))
        wb.add_cyl_axis("Brass_Accents", dial_p + Vector((0, 0.010, 0)), dial_p - Vector((0, 0.008, 0)), 0.018, segs=20)
        wb.add_cyl_axis("Glow_Dial", dial_p - Vector((0, 0.006, 0)), dial_p - Vector((0, 0.010, 0)), 0.014, segs=18)
        # Heavy curved copper power bus cables linking side battery to forward coils!
        wb.add_tube_path(
            "Copper_Coils",
            [(-0.054, 0.140, 0.026), (-0.068, 0.190, 0.032), (-0.050, 0.258, 0.028), (-0.036, 0.258, 0.022)],
            radius=0.0062, segs=10,
        )
        wb.add_tube_path(
            "Copper_Coils",
            [(0.034, 0.120, 0.006), (0.054, 0.180, -0.004), (0.046, 0.258, 0.008), (0.034, 0.258, 0.016)],
            radius=0.0055, segs=10,
        )

        # FORKED TESLA ARC DISCHARGE PRONGS AT MUZZLE (Y: 0.495 to 0.600) + GLOWING CYAN SPARK TIPS!
        wb.add_cyl_y("Brass_Accents", 0.492, 0.522, 0.032, 0.026, z=0.022, segs=22)
        for ang in (math.radians(30), math.radians(150), math.radians(270)):
            ca, sa = math.cos(ang), math.sin(ang)
            wb.add_tube_path(
                "Brass_Accents",
                [
                    (ca * 0.024, 0.515, 0.022 + sa * 0.024),
                    (ca * 0.046, 0.558, 0.022 + sa * 0.046),
                    (ca * 0.026, 0.598, 0.022 + sa * 0.026),
                ],
                radius=0.0055, segs=10,
            )
            # Glowing cyan arc discharge bead at every prong tip!
            wb.add_sphere("Glow_Core", (ca * 0.024, 0.600, 0.022 + sa * 0.024), 0.0075, segs=12, rings=8)

        # Elevated Vintage Brass Open Ring Sights (clear above bulbs or framing top rail cleanly!)
        wb.add_torus_y("Iron_Sights", y=-0.068, z=0.068, major_r=0.013, minor_r=0.0022, segs_maj=22, segs_min=8)
        wb.add_box("Iron_Sights", (0.0, 0.506, 0.056), (0.005, 0.010, 0.024), bevel=0.001)
        wb.add_sphere("Glow_Core", (0.0, 0.506, 0.068), 0.0032, segs=10, rings=8)

        wb.add_empty("MuzzlePoint", (0.0, 0.600, 0.022))
        return wb.finalize_and_export(os.path.join(WEAPON_DIR, "wunderwaffe.glb"))

    # =========================================================================
    # WEAPON 4: RAY GUN MARK II (~0.54m length, Y: -0.15 to +0.39, sight line Z = 0.066)
    #   Sleek angular crimson/gunmetal sci-fi plasma pistol-carbine, glowing neon-green
    #   3-cell battery core, twin cooling fins, open reflex sight ring!
    # =========================================================================
    def build_raygun_mk2():
        wb = WeaponBuilder("raygun_mk2", uv_scale=4.8)
        wb.register_group("Camo_Body", "raygun_crimson")
        wb.register_group("Camo_Shroud", "gunmetal")
        wb.register_group("Chrome_Fins", "chrome")
        wb.register_group("Glow_Core", "glow_emerald")
        wb.register_group("Glow_Sight", "glow_emerald")
        wb.register_group("Optic_Reflex", "gunmetal")
        wb.register_group("Optic_Lens", "lens_reflex")
        wb.register_group("Rubber_Grips", "rubber_grip")
        wb.register_group("Controls_Hardware", "chrome")
        wb.register_group("Barrel_Bore", "bore_dark")

        # Sleek Angular Faceted Crimson & Gunmetal Sci-Fi Carbine Receiver (Y: -0.150 to +0.165)
        body_profile = [
            (-0.148,  0.006),  # Compact rear carbine buffer tail
            (-0.138,  0.036),
            (-0.082,  0.048),  # Angular upper rear deck
            ( 0.095,  0.048),
            ( 0.168,  0.038),  # Sloped forward breech nose
            ( 0.168,  0.000),
            ( 0.065, -0.008),
            (-0.088, -0.008),
            (-0.148, -0.004),
        ]
        wb.add_profile_x("Camo_Body", body_profile, width_x=0.044, bevel=0.0038, segs=2, taper_top=0.84)
        # Dark gunmetal angular side armor plates & lower tactical rail spine
        wb.add_box("Camo_Shroud", (0.0, 0.020, 0.018), (0.048, 0.215, 0.026), bevel=0.0032, segs=2)
        wb.add_box("Camo_Shroud", (0.0, 0.165, -0.006), (0.030, 0.210, 0.016), bevel=0.0025, segs=2)

        # Aggressive Ergonomic Swept Sci-Fi Pistol Grip + Under-Barrel Foregrip Heel!
        wb.add_profile_x(
            "Rubber_Grips",
            [(-0.082, -0.006), (-0.036, -0.006), (-0.062, -0.106), (-0.106, -0.098)],
            width_x=0.030, bevel=0.0045, segs=2,
        )
        # Crimson armored backstrap & heel guard on grip
        wb.add_box("Camo_Body", (0.0, -0.086, -0.105), (0.034, 0.044, 0.012), bevel=0.0025, rot=(0.24, 0.0, 0.0))
        wb.add_trigger_guard("Controls_Hardware", -0.042, 0.022, -0.006, -0.042, width=0.0046)
        # Sleek angled forward stabilizer chin grip
        wb.add_profile_x("Rubber_Grips", [(0.155, -0.010), (0.235, -0.010), (0.220, -0.036), (0.165, -0.030)], width_x=0.026, bevel=0.0035)

        # GLOWING NEON-GREEN 3-CELL BATTERY CORE!
        # 1. Iconic Side-Canted 3-Cell Segmented Plasma Magazine on Forward-Left Breech!
        for ci in range(3):
            cy = 0.055 + ci * 0.032
            # Glowing emerald cell core cylinder angled outward-up-left
            p0 = (-0.022, cy, 0.022)
            p1 = (-0.072, cy + 0.010, 0.048)
            wb.add_cyl_axis("Glow_Core", p0, p1, 0.0092, 0.0086, segs=16)
            # Dark gunmetal cell end-cap + chrome retention collar
            wb.add_cyl_axis("Camo_Shroud", p1, (-0.080, cy + 0.012, 0.052), 0.0108, 0.0095, segs=14)
            wb.add_cyl_axis("Chrome_Fins", (-0.032, cy + 0.002, 0.027), (-0.038, cy + 0.003, 0.030), 0.0106, 0.0106, segs=14)
        # Bridge bar linking the 3 cells into one sleek sci-fi battery pack!
        wb.add_box("Camo_Shroud", (-0.068, 0.095, 0.046), (0.014, 0.096, 0.014), bevel=0.0022, rot=(0.15, 0.45, 0.15))

        # 2. Triple Glowing Neon-Green Core Cells visible inside upper/side plasma chamber vents!
        for ci in range(3):
            cy = 0.175 + ci * 0.052
            wb.add_cyl_y("Glow_Core", cy - 0.018, cy + 0.018, 0.0125, 0.0125, z=0.024, segs=20)
            wb.add_torus_y("Chrome_Fins", y=cy, z=0.024, major_r=0.0148, minor_r=0.0024, segs_maj=22, segs_min=8)

        # Sleek Split Upper/Lower Plasma Accelerator Barrel Rails (Y: 0.155 to 0.390)!
        wb.add_box("Camo_Body", (0.0, 0.268, 0.040), (0.032, 0.228, 0.014), bevel=0.0026, segs=2, taper_front_x=0.72)
        wb.add_box("Camo_Shroud", (0.0, 0.268, 0.008), (0.034, 0.232, 0.014), bevel=0.0026, segs=2, taper_front_x=0.76)
        # Glowing emerald plasma rail beam running between rails to muzzle!
        wb.add_cyl_y("Glow_Core", 0.155, 0.376, 0.0072, 0.0062, z=0.024, segs=16)

        # TWIN ANGULAR SWEPT COOLING FINS FLANKING FORWARD BARREL!
        for side in (-1.0, 1.0):
            # Upper-side crimson/chrome angular swept cooling vane
            wb.add_box(
                "Camo_Body", (side * 0.034, 0.242, 0.034), (0.028, 0.155, 0.0075),
                bevel=0.0014, segs=1, rot=(0.0, side * 0.36, -side * 0.12), taper_front_x=0.55,
            )
            wb.add_box(
                "Chrome_Fins", (side * 0.038, 0.242, 0.036), (0.006, 0.145, 0.0095),
                bevel=0.0010, segs=1, rot=(0.0, side * 0.36, -side * 0.12),
            )
            # Lower-side dark gunmetal angular stabilizing fin
            wb.add_box(
                "Camo_Shroud", (side * 0.032, 0.248, 0.012), (0.026, 0.142, 0.0070),
                bevel=0.0014, segs=1, rot=(0.0, -side * 0.32, -side * 0.10), taper_front_x=0.55,
            )

        # Precision Angular Muzzle Emitter Shroud (Y: 0.360 to 0.390)
        wb.add_box("Chrome_Fins", (0.0, 0.376, 0.024), (0.028, 0.032, 0.032), bevel=0.0032, segs=2)
        wb.add_cyl_y("Barrel_Bore", 0.365, 0.391, 0.0095, 0.0095, z=0.024, segs=18)
        wb.add_sphere("Glow_Core", (0.0, 0.376, 0.024), 0.0068, segs=14, rings=10)

        # OPEN HOLOGRAPHIC REFLEX SIGHT RING (Y = 0.005, Z = 0.066)!
        wb.add_box("Optic_Reflex", (0.0, 0.005, 0.050), (0.026, 0.044, 0.008), bevel=0.0016)
        # Sleek angled open reflex ring frame + glowing neon-green holographic reticle + center dot!
        wb.add_torus_y("Optic_Reflex", y=0.005, z=0.066, major_r=0.0175, minor_r=0.0026, segs_maj=28, segs_min=10, arc_start=-0.35, arc_end=math.pi + 0.35)
        wb.add_cyl_y("Optic_Lens", 0.0035, 0.0065, 0.0155, 0.0155, z=0.066, segs=24)
        wb.add_torus_y("Glow_Sight", y=0.005, z=0.066, major_r=0.0112, minor_r=0.0011, segs_maj=26, segs_min=8)
        wb.add_sphere("Glow_Sight", (0.0, 0.005, 0.066), 0.0020, segs=12, rings=8)
        # Subtle glowing chevron ticks on reflex ring
        for side in (-1.0, 1.0):
            wb.add_cyl_axis("Glow_Sight", (side * 0.006, 0.005, 0.066), (side * 0.011, 0.005, 0.066), 0.0008, segs=6)

        wb.add_empty("MuzzlePoint", (0.0, 0.390, 0.024))
        return wb.finalize_and_export(os.path.join(WEAPON_DIR, "raygun_mk2.glb"))

    # =========================================================================
    # PART 4: BUILT-IN GLB INSPECTOR & BATCH VALIDATION
    # =========================================================================
    def inspect_glb(filepath: str):
        size_bytes = os.path.getsize(filepath)
        with open(filepath, "rb") as f:
            magic, version, _ = struct.unpack("<4sII", f.read(12))
            assert magic == b"glTF" and version == 2, f"Bad glTF header in {filepath}"
            chunk_len, chunk_type = struct.unpack("<I4s", f.read(8))
            assert chunk_type == b"JSON"
            gltf = json.loads(f.read(chunk_len).decode("utf-8"))

        nodes = gltf.get("nodes", [])
        meshes = gltf.get("meshes", [])
        accessors = gltf.get("accessors", [])
        images = gltf.get("images", [])
        bvs = gltf.get("bufferViews", [])

        node_names = [n.get("name", "") for n in nodes]
        camo_nodes = [n for n in node_names if n.startswith("Camo_")]
        muzzle = next((n for n in nodes if n.get("name") == "MuzzlePoint"), None)

        # Compute approximate world-space bounds by accumulating parent translations
        parent_map = {}
        for idx, n in enumerate(nodes):
            for ch in n.get("children", []):
                parent_map[ch] = idx

        def world_offset(idx):
            t = [0.0, 0.0, 0.0]
            cur = idx
            while cur is not None:
                nt = nodes[cur].get("translation", [0.0, 0.0, 0.0])
                t[0] += nt[0]
                t[1] += nt[1]
                t[2] += nt[2]
                cur = parent_map.get(cur)
            return t

        min_v = [1e9, 1e9, 1e9]
        max_v = [-1e9, -1e9, -1e9]
        total_tris = 0
        missing_uv = []
        missing_norm = []

        for idx, n in enumerate(nodes):
            mi = n.get("mesh")
            if mi is None:
                continue
            off = world_offset(idx)
            m = meshes[mi]
            mname = m.get("name", "")
            for prim in m.get("primitives", []):
                attrs = prim.get("attributes", {})
                if "TEXCOORD_0" not in attrs:
                    missing_uv.append(mname)
                if "NORMAL" not in attrs:
                    missing_norm.append(mname)
                pos_acc = accessors[attrs["POSITION"]]
                if "min" in pos_acc and "max" in pos_acc:
                    for i in range(3):
                        min_v[i] = min(min_v[i], pos_acc["min"][i] + off[i])
                        max_v[i] = max(max_v[i], pos_acc["max"][i] + off[i])
                if "indices" in prim:
                    total_tris += accessors[prim["indices"]]["count"] // 3

        bad_imgs = [im.get("name", "<img?>") for im in images
                    if im.get("bufferView") is None or bvs[im["bufferView"]].get("byteLength", 0) < 400]

        return {
            "size_kb": size_bytes / 1024.0,
            "nodes": node_names,
            "camo_nodes": camo_nodes,
            "muzzle": muzzle.get("translation", [0, 0, 0]) if muzzle else None,
            "tris": total_tris,
            "min": [round(x, 3) for x in min_v],
            "max": [round(x, 3) for x in max_v],
            "span": [round(max_v[i] - min_v[i], 3) for i in range(3)],
            "missing_uv": missing_uv,
            "missing_norm": missing_norm,
            "images": len(images),
            "bad_imgs": bad_imgs,
        }

    # --- Build & Validate all 6 Props / Bosses ---
    PROP_JOBS = [
        ("panzer_soldat.glb", build_panzer_soldat, ["Torso", "Head", "Visor", "EyeL", "EyeR", "ChestCore", "Jetpack", "ArmL", "ArmR", "LegL", "LegR"]),
        ("tesla_abomination.glb", build_tesla_abomination, ["Torso", "Head", "Jaw", "EyeL", "EyeR", "DorsalCrystals", "ArmL", "ArmR", "LegL", "LegR"]),
        ("armor_bench.glb", build_armor_bench, ["ArmorBench"]),
        ("ammo_crate.glb", build_ammo_crate, ["AmmoCrate"]),
        ("monkey_bomb.glb", build_monkey_bomb, ["Body", "ArmL", "ArmR", "Beacon"]),
        ("crashed_heli.glb", build_crashed_heli, ["CrashedHeli", "EngineEmber"]),
    ]

    print("=== Building 6 DEAD SECTOR v2 Characters & Props ===")
    all_ok = True
    for fname, fn, req_nodes in PROP_JOBS:
        out_path = fn()
        info = inspect_glb(out_path)
        missing_req = [rn for rn in req_nodes if rn not in info["nodes"]]
        ok = not missing_req and not info["missing_uv"] and not info["missing_norm"] and not info["bad_imgs"]
        all_ok = all_ok and ok
        print(
            f"[{'OK' if ok else 'FAIL'}] {fname:22s} | {info['size_kb']:6.1f} KB | tris={info['tris']:5d} | "
            f"imgs={info['images']} | WxHxD={info['span'][0]:.2f}x{info['span'][1]:.2f}x{info['span'][2]:.2f}m "
            f"(Y:[{info['min'][1]:+.3f},{info['max'][1]:+.3f}]) | missing={missing_req}"
        )

    # --- Build & Validate all 4 Weapons ---
    init_weapon_textures()
    WEAPON_JOBS = [
        ("ppsh41.glb", build_ppsh41),
        ("mg42.glb", build_mg42),
        ("wunderwaffe.glb", build_wunderwaffe),
        ("raygun_mk2.glb", build_raygun_mk2),
    ]

    print("=== Building 4 DEAD SECTOR v2 Weapons ===")
    for fname, fn in WEAPON_JOBS:
        out_path = fn()
        info = inspect_glb(out_path)
        ok = (
            len(info["camo_nodes"]) > 0
            and info["muzzle"] is not None
            and not info["missing_uv"]
            and not info["missing_norm"]
            and not info["bad_imgs"]
        )
        all_ok = all_ok and ok
        print(
            f"[{'OK' if ok else 'FAIL'}] {fname:22s} | {info['size_kb']:6.1f} KB | tris={info['tris']:5d} | "
            f"imgs={info['images']} | lenZ={info['span'][2]:.3f}m | "
            f"muzzle={[round(v, 3) for v in info['muzzle']]} | camo={info['camo_nodes']}"
        )

    if not all_ok:
        raise RuntimeError("One or more v2 GLB assets failed validation!")
    print("=== ALL 10 v2 GLB ASSETS EXPORTED & VALIDATED CLEANLY ===")


if __name__ == "__main__":
    if "--textures" in sys.argv:
        generate_all_textures()
        sys.exit(0)
    run_blender_pipeline()

