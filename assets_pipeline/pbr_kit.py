"""
Project Lazarus — Shared Blender 5.3 PBR ORM Material & Procedural Atlas Kit
============================================================================
Provides:
  1. Safe Blender 5.3 image scaling + fresh buffer packing (`_ = src.pixels[0]`
     before `src.scale()`, copied into a fresh `bpy.data.images.new()` so glTF
     export compresses the true resized 1024px buffer instead of raw 2K disk streams!).
  2. Real glTF 2.0 ORM packing from Poly Haven `arm.jpg` (R=Occlusion via
     `glTF Material Output`, G=calibrated Roughness, B=Metallic) — free micro-AO
     in Bevy 0.15 Deferred PBR with zero texture duplication!
  3. Deterministic `numpy`-synthesized industrial horror textures (zero downloads):
     - Weathered chipped hazard chevron trim (Diffuse + ORM + Normal)
     - 2x2 Tactical CRT/LCD Telemetry Console screen atlas
     - Perforated industrial Server Rack front (Diffuse + ORM + Normal + Emissive)
     - 2x2 Floor markings & grime decal atlas (RGBA)
     - 4x2 Military bulkhead stencil & rust-drip wall decal atlas (RGBA)
     - Soft organic multi-lobed wet SSR puddle alpha mask
"""
from __future__ import annotations

import math
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PBR_ROOT = ROOT / "native" / "assets" / "textures" / "pbr"


def _fbm_noise(h: int, w: int, seed: int = 42, octaves: int = 4) -> np.ndarray:
    """Fast deterministic tileable value-noise fBM in [0, 1] using pure numpy."""
    rng = np.random.default_rng(seed)
    out = np.zeros((h, w), dtype=np.float32)
    amp = 0.5
    tot = 0.0
    for oc in range(octaves):
        gh = max(2, h >> (octaves + 2 - oc))
        gw = max(2, w >> (octaves + 2 - oc))
        grid = rng.random((gh, gw), dtype=np.float32)
        ys = np.linspace(0.0, gh, h, endpoint=False, dtype=np.float32)
        xs = np.linspace(0.0, gw, w, endpoint=False, dtype=np.float32)
        y0 = np.floor(ys).astype(np.int32) % gh
        x0 = np.floor(xs).astype(np.int32) % gw
        y1 = (y0 + 1) % gh
        x1 = (x0 + 1) % gw
        fy = ys - np.floor(ys)
        fx = xs - np.floor(xs)
        fy = fy * fy * (3.0 - 2.0 * fy)
        fx = fx * fx * (3.0 - 2.0 * fx)
        v00 = grid[y0[:, None], x0[None, :]]
        v10 = grid[y0[:, None], x1[None, :]]
        v01 = grid[y1[:, None], x0[None, :]]
        v11 = grid[y1[:, None], x1[None, :]]
        interp = (
            v00 * (1.0 - fx[None, :]) * (1.0 - fy[:, None])
            + v10 * fx[None, :] * (1.0 - fy[:, None])
            + v01 * (1.0 - fx[None, :]) * fy[:, None]
            + v11 * fx[None, :] * fy[:, None]
        )
        out += interp * amp
        tot += amp
        amp *= 0.5
    return np.clip(out / max(tot, 1e-6), 0.0, 1.0)


def _pack_rgba_array(name: str, rgba: np.ndarray, colorspace: str = "sRGB", alpha: bool = False) -> bpy.types.Image:
    """Packs an (H, W, 4) float32 [0..1] array (top-down row 0 = top) into a fresh packed Blender Image."""
    h, w, _ = rgba.shape
    # Blender image pixels are bottom-up!
    flipped = np.ascontiguousarray(rgba[::-1, :, :], dtype=np.float32)
    img = bpy.data.images.new(name=name, width=w, height=h, alpha=alpha)
    img.colorspace_settings.name = colorspace
    img.pixels.foreach_set(flipped.ravel())
    img.pack()
    return img


def _height_to_normal(height: np.ndarray, strength: float = 2.2) -> np.ndarray:
    """Converts an (H, W) heightmap [0..1] to OpenGL tangent-space RGBA normal map."""
    gx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5 * strength
    gy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 0.5 * strength
    nx = -gx
    ny = gy  # OpenGL +Y up
    nz = np.ones_like(height)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    out = np.empty((*height.shape, 4), dtype=np.float32)
    out[..., 0] = nx * inv * 0.5 + 0.5
    out[..., 1] = ny * inv * 0.5 + 0.5
    out[..., 2] = nz * inv * 0.5 + 0.5
    out[..., 3] = 1.0
    return out


def get_gltf_output_node_group() -> bpy.types.NodeTree:
    grp = bpy.data.node_groups.get("glTF Material Output")
    if grp is None:
        grp = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
        grp.interface.new_socket("Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    return grp


class MaterialLibrary:
    """Per-scene cache for resized PBR textures, calibrated ORM textures, and procedural atlases."""

    def __init__(self, max_dim: int = 1024):
        self.max_dim = max_dim
        self.img_cache: dict[tuple, bpy.types.Image] = {}
        self.mat_cache: dict[str, bpy.types.Material] = {}

    def load_resized_image(
        self,
        path: Path,
        colorspace: str = "sRGB",
        max_dim: int | None = None,
    ) -> bpy.types.Image | None:
        if not path.exists():
            return None
        dim = max_dim or self.max_dim
        key = ("raw", str(path.resolve()), dim, colorspace)
        if key in self.img_cache:
            return self.img_cache[key]

        src = bpy.data.images.load(str(path), check_existing=False)
        # MANDATORY: force full pixel decode BEFORE img.scale() so pixels are never zero/unloaded!
        _ = src.pixels[0]
        w, h = src.size[0], src.size[1]
        if w > dim or h > dim:
            scale_f = dim / max(w, h)
            nw = max(32, int(round(w * scale_f)))
            nh = max(32, int(round(h * scale_f)))
            src.scale(nw, nh)
            w, h = nw, nh
        buf = np.empty(w * h * 4, dtype=np.float32)
        src.pixels.foreach_get(buf)
        dst = bpy.data.images.new(
            name=f"{path.parent.name}_{path.stem}_{w}",
            width=w,
            height=h,
            alpha=False,
        )
        dst.colorspace_settings.name = colorspace
        dst.pixels.foreach_set(buf)
        dst.pack()
        bpy.data.images.remove(src)
        self.img_cache[key] = dst
        return dst

    def load_calibrated_orm(
        self,
        folder: Path,
        tag: str,
        rough_mult: float = 1.0,
        rough_min: float = 0.08,
        rough_max: float = 0.96,
        metallic_override: float | None = None,
        ao_strength: float = 1.0,
        max_dim: int | None = None,
    ) -> bpy.types.Image | None:
        """
        Builds a single glTF-packed ORM image (R=AO, G=Roughness, B=Metallic) directly
        from Poly Haven `arm.jpg` (or `roughness.jpg` fallback) with exact clamped
        roughness calibration in numpy so Blender glTF exporter shares ONE texture for
        both `occlusionTexture` and `metallicRoughnessTexture`!
        """
        dim = max_dim or self.max_dim
        key = ("orm", str(folder.resolve()), tag, dim, rough_mult, rough_min, rough_max, metallic_override, ao_strength)
        if key in self.img_cache:
            return self.img_cache[key]

        arm_path = folder / "arm.jpg"
        rgh_path = folder / "roughness.jpg"
        src_path = arm_path if arm_path.exists() else rgh_path
        if not src_path.exists():
            return None

        src = bpy.data.images.load(str(src_path), check_existing=False)
        _ = src.pixels[0]
        w, h = src.size[0], src.size[1]
        if w > dim or h > dim:
            scale_f = dim / max(w, h)
            nw = max(32, int(round(w * scale_f)))
            nh = max(32, int(round(h * scale_f)))
            src.scale(nw, nh)
            w, h = nw, nh
        buf = np.empty((h * w, 4), dtype=np.float32)
        src.pixels.foreach_get(buf.ravel())
        bpy.data.images.remove(src)

        if src_path == arm_path:
            ao = np.clip(1.0 - (1.0 - buf[:, 0]) * ao_strength, 0.18, 1.0)
            rgh = np.clip(buf[:, 1] * rough_mult, rough_min, rough_max)
            met = buf[:, 2] if metallic_override is None else np.full_like(buf[:, 2], metallic_override)
        else:
            ao = np.ones_like(buf[:, 0])
            rgh = np.clip(buf[:, 0] * rough_mult, rough_min, rough_max)
            met = np.full_like(buf[:, 0], 0.05 if metallic_override is None else metallic_override)

        out = np.empty((h * w, 4), dtype=np.float32)
        out[:, 0] = ao
        out[:, 1] = rgh
        out[:, 2] = np.clip(met, 0.0, 1.0)
        out[:, 3] = 1.0

        dst = bpy.data.images.new(name=f"ORM_{folder.name}_{tag}", width=w, height=h, alpha=False)
        dst.colorspace_settings.name = "Non-Color"
        dst.pixels.foreach_set(out.ravel())
        dst.pack()
        self.img_cache[key] = dst
        return dst

    def make_pbr_material(
        self,
        name: str,
        pbr_folder: str,
        tint: tuple[float, float, float] = (0.65, 0.68, 0.72),
        rough_mult: float = 1.0,
        rough_min: float = 0.08,
        rough_max: float = 0.96,
        metallic_override: float | None = None,
        normal_strength: float = 1.05,
        ao_strength: float = 1.0,
        uv_scale: float = 0.28,
        max_dim: int | None = None,
    ) -> bpy.types.Material:
        if name in self.mat_cache:
            return self.mat_cache[name]

        mat = bpy.data.materials.new(name=name)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()

        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

        tex_coord = nt.nodes.new("ShaderNodeTexCoord")
        mapping = nt.nodes.new("ShaderNodeMapping")
        mapping.inputs["Scale"].default_value = (uv_scale, uv_scale, uv_scale)
        nt.links.new(tex_coord.outputs["UV"], mapping.inputs["Vector"])

        folder = PBR_ROOT / pbr_folder

        # 1. Albedo / Diffuse * calibrated tint
        diff_img = self.load_resized_image(folder / "diffuse.jpg", "sRGB", max_dim=max_dim)
        if diff_img:
            tex_d = nt.nodes.new("ShaderNodeTexImage")
            tex_d.image = diff_img
            nt.links.new(mapping.outputs["Vector"], tex_d.inputs["Vector"])
            if tint != (1.0, 1.0, 1.0):
                mix = nt.nodes.new("ShaderNodeMix")
                mix.data_type = "RGBA"
                mix.blend_type = "MULTIPLY"
                mix.inputs["Factor"].default_value = 1.0
                mix.inputs[7].default_value = (tint[0], tint[1], tint[2], 1.0)
                nt.links.new(tex_d.outputs["Color"], mix.inputs[6])
                nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
            else:
                nt.links.new(tex_d.outputs["Color"], bsdf.inputs["Base Color"])
        else:
            bsdf.inputs["Base Color"].default_value = (tint[0] * 0.45, tint[1] * 0.45, tint[2] * 0.48, 1.0)

        # 2. Normal Map (OpenGL)
        nor_img = self.load_resized_image(folder / "normal.jpg", "Non-Color", max_dim=max_dim)
        if nor_img:
            tex_n = nt.nodes.new("ShaderNodeTexImage")
            tex_n.image = nor_img
            nt.links.new(mapping.outputs["Vector"], tex_n.inputs["Vector"])
            nmap = nt.nodes.new("ShaderNodeNormalMap")
            nmap.inputs["Strength"].default_value = normal_strength
            nt.links.new(tex_n.outputs["Color"], nmap.inputs["Color"])
            nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

        # 3. Calibrated ORM (R=AO -> glTF Occlusion, G=Roughness, B=Metallic)
        orm_img = self.load_calibrated_orm(
            folder,
            tag=name,
            rough_mult=rough_mult,
            rough_min=rough_min,
            rough_max=rough_max,
            metallic_override=metallic_override,
            ao_strength=ao_strength,
            max_dim=max_dim,
        )
        if orm_img:
            tex_o = nt.nodes.new("ShaderNodeTexImage")
            tex_o.image = orm_img
            nt.links.new(mapping.outputs["Vector"], tex_o.inputs["Vector"])
            sep = nt.nodes.new("ShaderNodeSeparateColor")
            nt.links.new(tex_o.outputs["Color"], sep.inputs["Color"])
            nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
            nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

            gnode = nt.nodes.new("ShaderNodeGroup")
            gnode.node_tree = get_gltf_output_node_group()
            nt.links.new(sep.outputs["Red"], gnode.inputs["Occlusion"])
        else:
            bsdf.inputs["Roughness"].default_value = float(np.clip(0.72 * rough_mult, rough_min, rough_max))
            bsdf.inputs["Metallic"].default_value = 0.05 if metallic_override is None else metallic_override

        self.mat_cache[name] = mat
        return mat

    def make_emissive_material(
        self,
        name: str,
        color: tuple[float, float, float],
        strength: float = 2.5,
        roughness: float = 0.18,
        metallic: float = 0.12,
    ) -> bpy.types.Material:
        if name in self.mat_cache:
            return self.mat_cache[name]
        mat = bpy.data.materials.new(name=name)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = (color[0], color[1], color[2], 1.0)
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = metallic
        bsdf.inputs["Emission Color"].default_value = (color[0], color[1], color[2], 1.0)
        bsdf.inputs["Emission Strength"].default_value = strength
        self.mat_cache[name] = mat
        return mat

    def make_glass_material(
        self,
        name: str,
        color: tuple[float, float, float] = (0.28, 0.62, 0.72),
        alpha: float = 0.20,
        roughness: float = 0.08,
        metallic: float = 0.05,
    ) -> bpy.types.Material:
        if name in self.mat_cache:
            return self.mat_cache[name]
        mat = bpy.data.materials.new(name=name)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = (*color, 1.0)
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = metallic
        bsdf.inputs["Alpha"].default_value = alpha
        mat.blend_method = "BLEND"
        self.mat_cache[name] = mat
        return mat

    # -------------------------------------------------------------------------
    # Procedural Atlas 1: Weathered Industrial Hazard Chevron Trim
    # -------------------------------------------------------------------------
    def make_hazard_chevron_material(self, name: str = "MatHazardChevron", uv_scale: float = 1.0) -> bpy.types.Material:
        if name in self.mat_cache:
            return self.mat_cache[name]

        key = ("proc_hazard", 512)
        if key not in self.img_cache:
            sz = 512
            yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32) / sz
            noise1 = _fbm_noise(sz, sz, seed=101, octaves=4)
            noise2 = _fbm_noise(sz, sz, seed=207, octaves=5)
            # 45-degree seamless tileable diagonal stripes (5 cycles across tile, zero horizontal seam!)
            phase = ((xx + yy) * 5.0) % 1.0
            is_yellow = (phase < 0.48).astype(np.float32)
            border = np.zeros_like(yy)
            # Edge chipping & grime mask exposing worn gunmetal beneath
            chip_edge = np.abs(phase - 0.48) < 0.032
            chip = ((noise2 > 0.72) | (chip_edge & (noise1 > 0.50))).astype(np.float32)
            grime = 0.66 + 0.34 * (1.0 - noise1 * 0.68)

            # Colors: weathered ochre-amber vs dark coal vs bare chipped gunmetal
            yel = np.array([0.62, 0.38, 0.05], dtype=np.float32)
            blk = np.array([0.050, 0.055, 0.064], dtype=np.float32)
            met = np.array([0.16, 0.17, 0.19], dtype=np.float32)

            paint = is_yellow[..., None] * yel + (1.0 - is_yellow[..., None]) * blk
            col = (paint * (1.0 - chip[..., None]) + met * chip[..., None]) * grime[..., None]
            rgba = np.concatenate([np.clip(col, 0.0, 1.0), np.ones((sz, sz, 1), dtype=np.float32)], axis=-1)

            # ORM: R=AO, G=Roughness (0.56-0.80 paint, 0.44 chipped metal), B=Metallic (0.12 paint, 0.78 chipped steel)
            ao = np.clip(0.84 + 0.16 * (1.0 - noise1) - 0.22 * border, 0.45, 1.0)
            rgh = np.clip((0.64 + 0.18 * noise1) * (1.0 - chip) + (0.44 + 0.10 * noise2) * chip, 0.38, 0.86)
            mtl = np.clip(0.14 * (1.0 - chip) + 0.78 * chip, 0.0, 1.0)
            orm = np.stack([ao, rgh, mtl, np.ones_like(ao)], axis=-1)

            hmap = 0.55 - 0.16 * chip + 0.06 * is_yellow + 0.10 * noise2 + 0.12 * border
            nrm = _height_to_normal(hmap, strength=2.6)

            self.img_cache[key] = (
                _pack_rgba_array("TexTrimHazardChevron_Diff", rgba, "sRGB"),
                _pack_rgba_array("TexTrimHazardChevron_ORM", orm, "Non-Color"),
                _pack_rgba_array("TexTrimHazardChevron_Nrm", nrm, "Non-Color"),
            )

        diff_img, orm_img, nrm_img = self.img_cache[key]
        mat = bpy.data.materials.new(name=name)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (uv_scale, uv_scale, uv_scale)
        nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

        td = nt.nodes.new("ShaderNodeTexImage")
        td.image = diff_img
        nt.links.new(mp.outputs["Vector"], td.inputs["Vector"])
        nt.links.new(td.outputs["Color"], bsdf.inputs["Base Color"])

        to = nt.nodes.new("ShaderNodeTexImage")
        to.image = orm_img
        nt.links.new(mp.outputs["Vector"], to.inputs["Vector"])
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(to.outputs["Color"], sep.inputs["Color"])
        nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
        nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
        gnode = nt.nodes.new("ShaderNodeGroup")
        gnode.node_tree = get_gltf_output_node_group()
        nt.links.new(sep.outputs["Red"], gnode.inputs["Occlusion"])

        tn = nt.nodes.new("ShaderNodeTexImage")
        tn.image = nrm_img
        nt.links.new(mp.outputs["Vector"], tn.inputs["Vector"])
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = 0.85
        nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])

        self.mat_cache[name] = mat
        return mat

    # -------------------------------------------------------------------------
    # Procedural Atlas 2: 2x2 Tactical CRT/LCD Telemetry Console Screens
    # -------------------------------------------------------------------------
    def make_console_telemetry_material(self, name: str = "MatConsoleTelemetry", strength: float = 2.4) -> bpy.types.Material:
        if name in self.mat_cache:
            return self.mat_cache[name]

        key = ("proc_telemetry", 1024, 512)
        if key not in self.img_cache:
            w, h = 1024, 512
            img = np.zeros((h, w, 4), dtype=np.float32)
            img[..., 3] = 1.0
            # Dark glass CRT backing
            img[..., 0] = 0.015
            img[..., 1] = 0.024
            img[..., 2] = 0.035

            def rect(x0, y0, x1, y1, col):
                img[max(0, y0):min(h, y1), max(0, x0):min(w, x1), :3] = col

            def frame(x0, y0, x1, y1, col, t=3):
                rect(x0, y0, x1, y0 + t, col)
                rect(x0, y1 - t, x1, y1, col)
                rect(x0, y0, x0 + t, y1, col)
                rect(x1 - t, y0, x1, y1, col)

            cyan = np.array([0.12, 0.76, 0.96], dtype=np.float32)
            cyan_dim = np.array([0.04, 0.24, 0.34], dtype=np.float32)
            amber = np.array([0.96, 0.56, 0.10], dtype=np.float32)
            red = np.array([0.96, 0.16, 0.14], dtype=np.float32)
            green = np.array([0.16, 0.86, 0.44], dtype=np.float32)
            violet = np.array([0.66, 0.24, 0.98], dtype=np.float32)

            # Quadrant 0 (Top-Left: 0..512, 0..256): Reactor Core Thermal Schematic
            frame(14, 14, 498, 242, cyan_dim, 3)
            rect(22, 22, 490, 40, cyan_dim)
            rect(28, 27, 195, 35, cyan)
            rect(410, 27, 482, 35, amber)
            # Concentric reactor rings at (145, 142)
            yy, xx = np.mgrid[0:256, 0:512].astype(np.float32)
            rr = np.sqrt((xx - 145.0) ** 2 + (yy - 142.0) ** 2)
            ang = np.arctan2(yy - 142.0, xx - 145.0)
            ring_m = ((np.abs(rr - 74.0) < 2.2) | (np.abs(rr - 50.0) < 2.5) | (np.abs(rr - 24.0) < 2.0))
            baffle_m = (rr > 30.0) & (rr < 70.0) & (np.abs(np.sin(ang * 4.0)) < 0.12)
            img[:256, :512, :3][ring_m] = cyan
            img[:256, :512, :3][baffle_m] = amber
            img[:256, :512, :3][rr < 18.0] = cyan * 0.85
            # Thermal bar readout right half
            bar_vals = [0.78, 0.92, 0.65, 0.84, 0.48, 0.95, 0.72, 0.60]
            for i, bv in enumerate(bar_vals):
                bx = 262 + i * 27
                bh = int(bv * 125)
                rect(bx, 62, bx + 18, 190, cyan_dim * 0.65)
                col_b = red if bv > 0.88 else (amber if bv > 0.75 else cyan)
                rect(bx + 2, 190 - bh, bx + 16, 188, col_b)
            # Bottom waveform strip
            for x in range(262, 484):
                wy = int(214 + 14.0 * math.sin(x * 0.09) * math.cos(x * 0.025))
                rect(x, wy - 1, x + 2, wy + 2, cyan)

            # Quadrant 1 (Top-Right: 512..1024, 0..256): 3-Floor Sector Breach Map
            frame(526, 14, 1010, 242, cyan_dim, 3)
            rect(534, 22, 1002, 40, np.array([0.28, 0.05, 0.05], dtype=np.float32))
            rect(542, 27, 735, 35, red)
            rect(900, 27, 992, 35, amber)
            # Wireframe Facility blueprint boxes
            frame(630, 56, 890, 226, cyan_dim, 2)
            frame(556, 92, 630, 190, cyan_dim, 2)
            frame(890, 92, 964, 190, cyan_dim, 2)
            # Bridge & Reactor breach highlight
            rect(742, 80, 778, 180, cyan * 0.55)
            frame(676, 88, 844, 174, red, 3)
            rect(744, 118, 776, 148, red)
            # Corner tactical dots
            for dx, dy in [(600, 140), (924, 140), (760, 66), (760, 208)]:
                rect(dx - 5, dy - 5, dx + 5, dy + 5, amber)

            # Quadrant 2 (Bottom-Left: 0..512, 256..512): Power Grid & 3-Relay Oscilloscopes
            frame(14, 270, 498, 498, cyan_dim, 3)
            rect(22, 278, 490, 296, cyan_dim)
            rect(28, 283, 210, 291, green)
            # Grid lines
            for gy in range(315, 480, 28):
                rect(24, gy, 340, gy + 1, cyan_dim * 0.6)
            for gx in range(24, 342, 36):
                rect(gx, 306, gx + 1, 484, cyan_dim * 0.6)
            # Dual sine waves
            for x in range(26, 338):
                y1 = int(370 + 38.0 * math.sin(x * 0.055) + 10.0 * math.sin(x * 0.19))
                y2 = int(435 + 24.0 * math.cos(x * 0.075))
                rect(x, y1 - 2, x + 2, y1 + 2, green)
                rect(x, y2 - 1, x + 2, y2 + 2, cyan)
            # 3 Relay Charge Columns
            for ri, frac in enumerate([0.85, 0.54, 0.96]):
                rx = 358 + ri * 44
                frame(rx, 312, rx + 34, 482, cyan_dim, 2)
                fh = int(frac * 158)
                rect(rx + 4, 478 - fh, rx + 30, 478, green if frac > 0.75 else amber)

            # Quadrant 3 (Bottom-Right: 512..1024, 256..512): Pack-a-Punch Mk.II Aether Harmonic Display
            frame(526, 270, 1010, 498, violet * 0.45, 3)
            rect(534, 278, 1002, 298, violet * 0.25)
            rect(544, 284, 790, 292, violet)
            rect(880, 284, 990, 292, cyan)
            # Harmonic Aether ring + wave sweep
            yy2, xx2 = np.mgrid[0:256, 0:512].astype(np.float32)
            r2 = np.sqrt((xx2 - 256.0) ** 2 + (yy2 - 134.0) ** 2)
            a2 = np.arctan2(yy2 - 134.0, xx2 - 256.0)
            wave_r = 56.0 + 10.0 * np.sin(a2 * 6.0)
            em_ring = (np.abs(r2 - wave_r) < 3.0) | (np.abs(r2 - 32.0) < 2.2)
            img[256:512, 512:1024, :3][em_ring] = violet
            img[256:512, 512:1024, :3][np.abs(r2 - 16.0) < 2.5] = cyan
            # Flanking Aether capacitor bars
            for side in (0, 1):
                sx = 548 if side == 0 else 920
                for bi in range(8):
                    by = 318 + bi * 20
                    rect(sx, by, sx + 68, by + 11, violet if bi % 2 == 0 else cyan * 0.85)
            # Horizontal pulse line
            for x in range(626, 908):
                py = int(464 + 14.0 * math.sin(x * 0.11) * math.sin(x * 0.02))
                rect(x, py - 1, x + 2, py + 2, cyan)

            # Subtle CRT scanline & bezel vignette polish
            scan = (0.86 + 0.14 * (np.arange(h) % 2 == 0)).astype(np.float32)[:, None, None]
            img[..., :3] *= scan
            self.img_cache[key] = _pack_rgba_array("TexConsoleTelemetry", np.clip(img, 0.0, 1.0), "sRGB")

        tex_img = self.img_cache[key]
        mat = bpy.data.materials.new(name=name)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        bsdf.inputs["Roughness"].default_value = 0.24
        bsdf.inputs["Metallic"].default_value = 0.08
        bsdf.inputs["Emission Strength"].default_value = strength

        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = tex_img
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
        self.mat_cache[name] = mat
        return mat

    # -------------------------------------------------------------------------
    # Procedural Atlas 3: Perforated Industrial Server Rack Front
    # -------------------------------------------------------------------------
    def make_server_rack_material(self, name: str = "MatServerRackFront") -> bpy.types.Material:
        if name in self.mat_cache:
            return self.mat_cache[name]

        key = ("proc_server_rack", 512)
        if key not in self.img_cache:
            sz = 512
            yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32) / sz
            noise = _fbm_noise(sz, sz, seed=313, octaves=4)
            # Dark charcoal steel rack chassis
            base = np.full((sz, sz, 3), 0.08, dtype=np.float32) * (0.85 + 0.3 * noise[..., None])
            # Outer vertical mounting rails
            rail = (xx < 0.08) | (xx > 0.92)
            base[rail] = np.array([0.14, 0.15, 0.17], dtype=np.float32)
            # 12 horizontal 2U server blade dividers
            blade_y = (yy * 12.0) % 1.0
            seam = (blade_y < 0.08) | (blade_y > 0.94)
            base[seam] = np.array([0.03, 0.035, 0.04], dtype=np.float32)
            # Perforated ventilation mesh pattern inside each blade
            perf = (~rail) & (~seam) & (((np.floor(xx * 64.0) % 2) == 0) & ((np.floor(yy * 96.0) % 2) == 0))
            base[perf] *= 0.32
            # Emissive pinpoint status LEDs along right edge of each server blade
            emit = np.zeros((sz, sz, 3), dtype=np.float32)
            rng = np.random.default_rng(77)
            for bi in range(12):
                cy = int((bi + 0.45) * sz / 12.0)
                for li in range(3):
                    cx = int(sz * (0.76 + li * 0.042))
                    roll = rng.random()
                    if roll < 0.48:
                        c = np.array([0.12, 0.90, 0.42], dtype=np.float32)
                    elif roll < 0.78:
                        c = np.array([0.96, 0.56, 0.08], dtype=np.float32)
                    elif roll < 0.90:
                        c = np.array([0.12, 0.78, 0.98], dtype=np.float32)
                    else:
                        c = np.array([0.95, 0.14, 0.12], dtype=np.float32)
                    emit[cy - 2:cy + 2, cx - 2:cx + 2] = c
                    base[cy - 2:cy + 2, cx - 2:cx + 2] = c

            rgba = np.concatenate([np.clip(base, 0.0, 1.0), np.ones((sz, sz, 1), dtype=np.float32)], axis=-1)
            emit_rgba = np.concatenate([emit, np.ones((sz, sz, 1), dtype=np.float32)], axis=-1)
            ao = np.where(perf | seam, 0.35, 0.92).astype(np.float32)
            rgh = np.clip(0.46 + 0.16 * noise + 0.20 * perf, 0.38, 0.78).astype(np.float32)
            mtl = np.where(rail, 0.86, 0.74).astype(np.float32)
            orm = np.stack([ao, rgh, mtl, np.ones_like(ao)], axis=-1)
            hmap = 0.65 - 0.30 * perf - 0.25 * seam + 0.12 * rail
            nrm = _height_to_normal(hmap, strength=2.4)

            self.img_cache[key] = (
                _pack_rgba_array("TexServerRack_Diff", rgba, "sRGB"),
                _pack_rgba_array("TexServerRack_ORM", orm, "Non-Color"),
                _pack_rgba_array("TexServerRack_Nrm", nrm, "Non-Color"),
                _pack_rgba_array("TexServerRack_Emit", emit_rgba, "sRGB"),
            )

        diff_img, orm_img, nrm_img, emit_img = self.img_cache[key]
        mat = bpy.data.materials.new(name=name)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        bsdf.inputs["Emission Strength"].default_value = 3.2

        td = nt.nodes.new("ShaderNodeTexImage"); td.image = diff_img
        nt.links.new(td.outputs["Color"], bsdf.inputs["Base Color"])
        te = nt.nodes.new("ShaderNodeTexImage"); te.image = emit_img
        nt.links.new(te.outputs["Color"], bsdf.inputs["Emission Color"])
        to = nt.nodes.new("ShaderNodeTexImage"); to.image = orm_img
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(to.outputs["Color"], sep.inputs["Color"])
        nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
        nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
        gnode = nt.nodes.new("ShaderNodeGroup"); gnode.node_tree = get_gltf_output_node_group()
        nt.links.new(sep.outputs["Red"], gnode.inputs["Occlusion"])
        tn = nt.nodes.new("ShaderNodeTexImage"); tn.image = nrm_img
        nm = nt.nodes.new("ShaderNodeNormalMap"); nm.inputs["Strength"].default_value = 0.90
        nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])

        self.mat_cache[name] = mat
        return mat

    # -------------------------------------------------------------------------
    # Procedural Atlas 4: Localized Organic Wet SSR Puddle Material
    # -------------------------------------------------------------------------
    def make_wet_puddle_material(self, name: str = "MatWetPuddleSSR") -> bpy.types.Material:
        """
        Soft-feathered irregular wet condensation / coolant film (roughness 0.09-0.15,
        strictly < 0.22 SSR threshold) that blends organically into dry matte concrete!
        """
        if name in self.mat_cache:
            return self.mat_cache[name]

        key = ("proc_puddle", 256)
        if key not in self.img_cache:
            sz = 256
            yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32) / sz * 2.0 - 1.0
            rr = np.sqrt(xx * xx + yy * yy)
            ang = np.arctan2(yy, xx)
            n1 = _fbm_noise(sz, sz, seed=509, octaves=4)
            # Organic soft-feathered damp concrete condensation film (ZERO hard clover/cartoon edges!)
            lobe = 0.62 + 0.08 * np.sin(ang * 2.0 + 0.5) + 0.06 * np.cos(ang * 3.0 - 0.9) + 0.34 * (n1 - 0.5)
            alpha = np.clip((lobe - rr) / 0.52, 0.0, 1.0)
            alpha = (alpha * alpha * (3.0 - 2.0 * alpha)) * 0.48
            # Subtle darkened wet concrete film (water darkens porous concrete slightly without looking like ink!)
            rgba = np.empty((sz, sz, 4), dtype=np.float32)
            rgba[..., 0] = 0.075 + 0.025 * n1
            rgba[..., 1] = 0.088 + 0.028 * n1
            rgba[..., 2] = 0.102 + 0.032 * n1
            rgba[..., 3] = alpha

            orm = np.empty((sz, sz, 4), dtype=np.float32)
            orm[..., 0] = 1.0
            orm[..., 1] = np.clip(0.09 + 0.06 * n1, 0.08, 0.16)  # Strictly < 0.22 SSR!
            orm[..., 2] = 0.06
            orm[..., 3] = 1.0

            nrm = _height_to_normal(n1 * 0.35, strength=0.45)
            self.img_cache[key] = (
                _pack_rgba_array("TexWetPuddle_Diff", rgba, "sRGB", alpha=True),
                _pack_rgba_array("TexWetPuddle_ORM", orm, "Non-Color", alpha=False),
                _pack_rgba_array("TexWetPuddle_Nrm", nrm, "Non-Color", alpha=False),
            )

        diff_img, orm_img, nrm_img = self.img_cache[key]
        mat = bpy.data.materials.new(name=name)
        mat.use_nodes = True
        mat.blend_method = "BLEND"
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

        td = nt.nodes.new("ShaderNodeTexImage"); td.image = diff_img
        nt.links.new(td.outputs["Color"], bsdf.inputs["Base Color"])
        nt.links.new(td.outputs["Alpha"], bsdf.inputs["Alpha"])

        to = nt.nodes.new("ShaderNodeTexImage"); to.image = orm_img
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(to.outputs["Color"], sep.inputs["Color"])
        nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
        nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

        tn = nt.nodes.new("ShaderNodeTexImage"); tn.image = nrm_img
        nm = nt.nodes.new("ShaderNodeNormalMap"); nm.inputs["Strength"].default_value = 0.35
        nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])

        self.mat_cache[name] = mat
        return mat

    # -------------------------------------------------------------------------
    # Procedural Atlas 5: Military Stencil & Grime Decal Atlas (Floor & Wall)
    # -------------------------------------------------------------------------
    def make_decal_atlas_material(self, name: str = "MatDecalAtlas") -> bpy.types.Material:
        """
        Single 1024x1024 RGBA alpha-blended industrial stencil & grime atlas:
          Row 0 (V 0.50..1.00, left->right 4 tiles):
            [0] "SEC-04 // QUARANTINE" yellow/black floor/wall stencil
            [1] "BSL-4 // BIO-LAB" emerald/white biohazard stencil
            [2] "REACTOR VAULT // LVL -1" cyan/amber warning stencil
            [3] "CMD FORGE // LVL +1" brushed amber/white stencil
          Row 1 (V 0.00..0.50, left->right 4 tiles):
            [4] Dashed quarantine checkpoint road/lane paint stripes
            [5] Concentric reactor/decon hazard ring + ticks
            [6] Vertical weathered rust & water-leak drip streak (under ducts/pipes!)
            [7] Dark oil/soot/scorch floor grime splatter
        """
        if name in self.mat_cache:
            return self.mat_cache[name]

        key = ("proc_decal_atlas", 1024)
        if key not in self.img_cache:
            sz = 1024
            atlas = np.zeros((sz, sz, 4), dtype=np.float32)
            noise = _fbm_noise(sz, sz, seed=909, octaves=5)

            # Minimal crisp 5x7 military bitmap font
            FONT = {
                "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
                "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
                "C": ["01111", "10000", "10000", "10000", "10000", "10000", "01111"],
                "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
                "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
                "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
                "G": ["01111", "10000", "10000", "10111", "10001", "10001", "01110"],
                "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
                "I": ["01110", "00100", "00100", "00100", "00100", "00100", "01110"],
                "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
                "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
                "M": ["10001", "11011", "10101", "10001", "10001", "10001", "10001"],
                "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
                "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
                "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
                "Q": ["01110", "10001", "10001", "10001", "10101", "10010", "01101"],
                "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
                "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
                "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
                "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
                "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
                "W": ["10001", "10001", "10001", "10001", "10101", "11011", "10001"],
                "0": ["01110", "10011", "10101", "10101", "11001", "10001", "01110"],
                "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
                "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
                "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
                "+": ["00000", "00100", "00100", "11111", "00100", "00100", "00000"],
                "/": ["00001", "00010", "00010", "00100", "01000", "01000", "10000"],
                " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
            }

            def draw_text(tx: int, ty: int, text: str, col: tuple[float, float, float], scale: int = 4, alpha: float = 0.85):
                cx = tx
                for ch in text.upper():
                    glyph = FONT.get(ch, FONT[" "])
                    for gy, row in enumerate(glyph):
                        for gx, c in enumerate(row):
                            if c == "1":
                                y0 = ty + gy * scale
                                x0 = cx + gx * scale
                                atlas[y0:y0 + scale, x0:x0 + scale, :3] = col
                                atlas[y0:y0 + scale, x0:x0 + scale, 3] = alpha
                    cx += 6 * scale

            def fill_rect(x0, y0, x1, y1, col, alpha=0.82):
                atlas[y0:y1, x0:x1, :3] = col
                atlas[y0:y1, x0:x1, 3] = alpha

            amber = (0.72, 0.50, 0.10)
            offw = (0.72, 0.74, 0.72)
            bio_g = (0.18, 0.68, 0.32)
            cyan = (0.18, 0.64, 0.78)
            dark = (0.04, 0.045, 0.05)

            # Row 0 (top half y=0..512 in top-down image -> V=0.5..1.0): 4 bulkhead signs (256x512 each? Let's use 4x2 grid of 256x256 in top 512? No, 4 columns x 2 rows = each tile 256w x 512h, or 2x4 -> keep simple 4 cols x 2 rows: tile (col 0..3, row 0..1) = 256x512? Better: 256x256 tiles inside 1024x512? Wait atlas is 1024x1024 -> 4x4 or 2x2!)
            # Clean 4 columns x 2 rows (each cell 256w x 512h -> actually 4x4 cells of 256x256 is way cleaner; let's use 2 cols x 4 rows? No, wide signs need 2:1 aspect! So 2 cols x 4 rows of 512x256!):
            # Cell (col 0..1, row 0..3) where each cell is 512w x 256h!
            # Row 0 (y=0..256): [0,0] SEC-04 QUARANTINE | [1,0] BSL-4 BIO-LAB (crisp high-contrast military stenciling!)
            fill_rect(18, 28, 494, 228, dark, 0.88)
            fill_rect(18, 28, 494, 52, amber, 0.94)
            fill_rect(18, 204, 494, 228, amber, 0.94)
            draw_text(44, 78, "SECTOR 04", offw, scale=6, alpha=0.96)
            draw_text(44, 146, "QUARANTINE", amber, scale=5, alpha=0.95)

            fill_rect(530, 28, 1006, 228, dark, 0.72)
            fill_rect(530, 28, 1006, 50, bio_g, 0.85)
            draw_text(558, 78, "BIO-LAB", bio_g, scale=6, alpha=0.90)
            draw_text(558, 146, "BSL-4 CONTAIN", offw, scale=4, alpha=0.86)

            # Row 1 (y=256..512): [0,1] REACTOR VAULT -1 | [1,1] CMD DECK +1 FORGE
            fill_rect(18, 284, 494, 484, dark, 0.72)
            fill_rect(18, 284, 494, 306, cyan, 0.85)
            draw_text(40, 332, "REACTOR VAULT", cyan, scale=4, alpha=0.90)
            draw_text(40, 396, "SUB-LEVEL -1", amber, scale=5, alpha=0.88)

            fill_rect(530, 284, 1006, 484, dark, 0.72)
            fill_rect(530, 284, 1006, 306, amber, 0.85)
            draw_text(554, 332, "COMMAND +1", offw, scale=5, alpha=0.90)
            draw_text(554, 396, "FORGE / ARMORY", amber, scale=4, alpha=0.88)

            # Row 2 (y=512..768): [0,2] Dashed Quarantine Lane Stripes | [1,2] Concentric Containment Ring
            for di in range(6):
                dx0 = 24 + di * 80
                fill_rect(dx0, 560, dx0 + 52, 608, amber, 0.76)
                fill_rect(dx0, 672, dx0 + 52, 720, offw, 0.68)
            fill_rect(20, 632, 492, 648, amber, 0.65)

            yy, xx = np.mgrid[0:256, 0:512].astype(np.float32)
            # Centered circle inside right half (cx=256, cy=128, r_max=116)
            rr = np.sqrt(((xx - 256.0) * 0.5) ** 2 + (yy - 128.0) ** 2)
            ang = np.arctan2(yy - 128.0, (xx - 256.0) * 0.5)
            outer_r = (np.abs(rr - 108.0) < 7.0) & (np.sin(ang * 12.0) > -0.25)
            inner_r = np.abs(rr - 88.0) < 3.5
            atlas[512:768, 512:1024, :3][outer_r] = amber
            atlas[512:768, 512:1024, 3][outer_r] = 0.78
            atlas[512:768, 512:1024, :3][inner_r] = offw
            atlas[512:768, 512:1024, 3][inner_r] = 0.62

            # Row 3 (y=768..1024): [0,3] Vertical Rust/Water Leak Drip | [1,3] Dark Oil/Soot Grime Splatter
            yy3, xx3 = np.mgrid[0:256, 0:512].astype(np.float32)
            nx3 = xx3 / 512.0
            ny3 = yy3 / 256.0
            streak = np.sin(nx3 * 42.0) * 0.5 + 0.5
            drip_n = noise[768:1024, 0:512]
            drip_a = np.clip((1.0 - ny3) ** 1.4 * (0.45 + 0.55 * streak) * (drip_n * 1.4 - 0.25), 0.0, 0.78)
            drip_a *= np.clip(np.sin(nx3 * math.pi) * 2.2, 0.0, 1.0)
            atlas[768:1024, 0:512, 0] = 0.20 + 0.08 * drip_n
            atlas[768:1024, 0:512, 1] = 0.10 + 0.05 * drip_n
            atlas[768:1024, 0:512, 2] = 0.05 + 0.03 * drip_n
            atlas[768:1024, 0:512, 3] = drip_a

            rr3 = np.sqrt(((xx3 - 256.0) / 210.0) ** 2 + ((yy3 - 128.0) / 108.0) ** 2)
            splat_n = noise[768:1024, 512:1024]
            splat_a = np.clip((0.92 - rr3 + (splat_n - 0.5) * 0.55) * 1.2, 0.0, 0.72)
            atlas[768:1024, 512:1024, 0] = 0.035 + 0.02 * splat_n
            atlas[768:1024, 512:1024, 1] = 0.038 + 0.02 * splat_n
            atlas[768:1024, 512:1024, 2] = 0.042 + 0.02 * splat_n
            atlas[768:1024, 512:1024, 3] = splat_a

            # Weathering wear mask across top 3 stencil rows so paint looks chipped & aged
            wear = np.clip((noise[:768, :] - 0.20) * 1.55, 0.25, 1.0)
            atlas[:768, :, 3] *= wear
            self.img_cache[key] = _pack_rgba_array("TexDecalAtlas", np.clip(atlas, 0.0, 1.0), "sRGB", alpha=True)

        tex_img = self.img_cache[key]
        mat = bpy.data.materials.new(name=name)
        mat.use_nodes = True
        mat.blend_method = "BLEND"
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        bsdf.inputs["Roughness"].default_value = 0.80
        bsdf.inputs["Metallic"].default_value = 0.05

        td = nt.nodes.new("ShaderNodeTexImage"); td.image = tex_img
        nt.links.new(td.outputs["Color"], bsdf.inputs["Base Color"])
        nt.links.new(td.outputs["Alpha"], bsdf.inputs["Alpha"])
        self.mat_cache[name] = mat
        return mat
