#!/usr/bin/env python3
"""
DEAD SECTOR — First-Person 3D Weapon Asset Pipeline (Blender 4.0.2)
====================================================================
Generates 13 beveled, smooth-shaded, box-UV-unwrapped PBR `.glb` (glTF 2.0)
first-person viewmodels into `/home/antigravity/cod-zombies/public/assets/models/weapons/`.

Coordinate & Orientation Contract (Blender -> Three.js via `export_yup=True`):
- Blender `+X` -> Three.js `+X` (Right)
- Blender `+Y` -> Three.js `-Z` (Forward / Muzzle into screen)
- Blender `+Z` -> Three.js `+Y` (Up / Top sights)
- Receiver centered at `X = 0`, iron sight line near `Z ≈ +0.045m`,
  rear receiver near `Y = -0.08m`, muzzle extending toward `+Y`.
- Main Pack-a-Punch eligible weapon body meshes use the `"Camo_"` prefix.
- Wood stocks, grips, sights, magazines, brass/chrome hardware, and glowing
  plasma cores use clean non-Camo names so PaP camo wraps only the gun body.
- Every weapon includes an Empty node named `MuzzlePoint` at the exact barrel tip.

Run:
    blender --background --python /home/antigravity/cod-zombies/blender_scripts/build_weapons.py
"""

import math
import os
import struct
import json
import tempfile
import zlib
import bpy
import bmesh
from mathutils import Vector, Matrix, Euler

OUTPUT_DIR = "/home/antigravity/cod-zombies/public/assets/models/weapons"
TEX_DIR = "/home/antigravity/cod-zombies/public/assets/textures"
RUSTED_METAL_PATH = os.path.join(TEX_DIR, "rusted_metal.jpg")
WOOD_PLANKS_PATH = os.path.join(TEX_DIR, "wood_planks.jpg")
PROC_TEX_DIR = os.path.join(tempfile.gettempdir(), "dead_sector_weapon_textures")


# =============================================================================
# 1. PROCEDURAL SEAMLESS PBR TEXTURE GENERATOR (Pure Python sRGB PNGs)
# =============================================================================

def _hash2(ix: int, iy: int, seed: int) -> float:
    n = (ix * 374761393 + iy * 668265263 + seed * 1442695041) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    n = n ^ (n >> 16)
    return (n & 0xFFFF) / 65535.0


def _tile_noise(u: float, v: float, freq_u: int, freq_v: int, seed: int) -> float:
    """Periodic 2D value noise seamless on [0, 1) x [0, 1)."""
    x = (u % 1.0) * freq_u
    y = (v % 1.0) * freq_v
    ix = int(math.floor(x))
    iy = int(math.floor(y))
    fx = x - ix
    fy = y - iy
    sx = fx * fx * (3.0 - 2.0 * fx)
    sy = fy * fy * (3.0 - 2.0 * fy)
    ix0 = ix % freq_u
    ix1 = (ix + 1) % freq_u
    iy0 = iy % freq_v
    iy1 = (iy + 1) % freq_v
    n00 = _hash2(ix0, iy0, seed)
    n10 = _hash2(ix1, iy0, seed)
    n01 = _hash2(ix0, iy1, seed)
    n11 = _hash2(ix1, iy1, seed)
    nx0 = n00 + (n10 - n00) * sx
    nx1 = n01 + (n11 - n01) * sx
    return nx0 + (nx1 - nx0) * sy


def _u8(v: float) -> int:
    if v <= 0.0:
        return 0
    if v >= 1.0:
        return 255
    return int(v * 255.0 + 0.5)


def _write_rgb_png(filepath: str, size: int, rgb_bytes: bytearray):
    """Minimal zero-dependency RGB PNG encoder for exact sRGB textures."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    stride = size * 3
    raw = bytearray((stride + 1) * size)
    for row in range(size):
        dst = row * (stride + 1)
        src = row * stride
        raw[dst] = 0  # Filter type 0 (None)
        raw[dst + 1 : dst + 1 + stride] = rgb_bytes[src : src + stride]

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw), level=6))
        + chunk(b"IEND", b"")
    )
    with open(filepath, "wb") as f:
        f.write(png)


def _gen_brushed_metal_rgb(size: int, base_srgb, contrast: float = 0.22, seed: int = 11) -> bytearray:
    """Seamless horizontal brushed steel/enamel sRGB texture (runs along +Y with box UVs)."""
    out = bytearray(size * size * 3)
    r0, g0, b0 = base_srgb
    idx = 0
    for y in range(size):
        v = y / size
        row_streak = (_hash2(0, y, seed) - 0.5) * 0.70
        for x in range(size):
            u = x / size
            n1 = _tile_noise(u, v, 4, 32, seed + 1) - 0.5
            n2 = _tile_noise(u, v, 8, 8, seed + 2) - 0.5
            n3 = _tile_noise(u, v, 16, 48, seed + 3) - 0.5
            m = 1.0 + contrast * (row_streak * 0.55 + n1 * 0.90 + n2 * 0.70 + n3 * 0.45)
            out[idx] = _u8(r0 * m)
            out[idx + 1] = _u8(g0 * m)
            out[idx + 2] = _u8(b0 * m)
            idx += 3
    return out


def _gen_parkerized_rgb(size: int, base_srgb, contrast: float = 0.22, seed: int = 23) -> bytearray:
    """Matte bead-blasted / parkerized military steel sRGB texture."""
    out = bytearray(size * size * 3)
    r0, g0, b0 = base_srgb
    idx = 0
    for y in range(size):
        v = y / size
        for x in range(size):
            u = x / size
            n1 = _tile_noise(u, v, 6, 6, seed) - 0.5
            n2 = _tile_noise(u, v, 16, 16, seed + 5) - 0.5
            n3 = (_hash2(x, y, seed + 9) - 0.5) * 0.55
            m = 1.0 + contrast * (n1 * 0.85 + n2 * 0.65 + n3 * 0.45)
            out[idx] = _u8(r0 * m)
            out[idx + 1] = _u8(g0 * m)
            out[idx + 2] = _u8(b0 * m)
            idx += 3
    return out


def _gen_wood_rgb(size: int, dark_srgb, light_srgb, rings: float = 7.0, seed: int = 37) -> bytearray:
    """Seamless oiled walnut / laminated wood grain running along U (gun +Y axis)."""
    out = bytearray(size * size * 3)
    dr, dg, db = dark_srgb
    lr, lg, lb = light_srgb
    idx = 0
    for y in range(size):
        v = y / size
        for x in range(size):
            u = x / size
            warp = (
                (_tile_noise(u, v, 3, 6, seed) - 0.5) * 0.58
                + (_tile_noise(u, v, 6, 12, seed + 3) - 0.5) * 0.24
            )
            wave = math.sin((v * rings + warp) * math.tau)
            grain = (0.5 + 0.5 * wave) ** 0.72
            pore = (_tile_noise(u, v, 8, 48, seed + 7) - 0.5) * 0.16
            t = max(0.0, min(1.0, grain + pore))
            out[idx] = _u8(dr + (lr - dr) * t)
            out[idx + 1] = _u8(dg + (lg - dg) * t)
            out[idx + 2] = _u8(db + (lb - db) * t)
            idx += 3
    return out


def _gen_checkered_rgb(size: int, dark_srgb, light_srgb, cells: int = 18) -> bytearray:
    """Crisp 45-degree diamond-cut grip checkering sRGB texture."""
    out = bytearray(size * size * 3)
    dr, dg, db = dark_srgb
    lr, lg, lb = light_srgb
    idx = 0
    for y in range(size):
        v = y / size
        for x in range(size):
            u = x / size
            a = ((u + v) * cells) % 1.0
            b = ((u - v) * cells) % 1.0
            da = 1.0 - abs(a - 0.5) * 2.0
            db_ = 1.0 - abs(b - 0.5) * 2.0
            t = max(0.0, min(1.0, min(da, db_) * 1.25))
            out[idx] = _u8(dr + (lr - dr) * t)
            out[idx + 1] = _u8(dg + (lg - dg) * t)
            out[idx + 2] = _u8(db + (lb - db) * t)
            idx += 3
    return out


TEX_SIZE = 192
TEXTURE_PATHS = {}


def init_texture_cache():
    if TEXTURE_PATHS:
        return
    os.makedirs(PROC_TEX_DIR, exist_ok=True)
    print(f"[textures] Generating {TEX_SIZE}x{TEX_SIZE} seamless procedural PBR weapon textures -> {PROC_TEX_DIR}")
    generators = {
        "blued_steel": lambda: _gen_brushed_metal_rgb(TEX_SIZE, (0.28, 0.33, 0.40), contrast=0.26, seed=11),
        "parkerized": lambda: _gen_parkerized_rgb(TEX_SIZE, (0.23, 0.24, 0.26), contrast=0.22, seed=23),
        "machined_steel": lambda: _gen_brushed_metal_rgb(TEX_SIZE, (0.70, 0.74, 0.79), contrast=0.22, seed=31),
        "raygun_red": lambda: _gen_brushed_metal_rgb(TEX_SIZE, (0.82, 0.08, 0.06), contrast=0.20, seed=41),
        "walnut": lambda: _gen_wood_rgb(TEX_SIZE, (0.22, 0.105, 0.048), (0.54, 0.31, 0.145), rings=7.0, seed=53),
        "ak_wood": lambda: _gen_wood_rgb(TEX_SIZE, (0.34, 0.125, 0.042), (0.70, 0.33, 0.105), rings=9.0, seed=67),
        "checkered_walnut": lambda: _gen_checkered_rgb(TEX_SIZE, (0.16, 0.075, 0.032), (0.48, 0.26, 0.12), cells=18),
        "polymer_black": lambda: _gen_parkerized_rgb(TEX_SIZE, (0.15, 0.16, 0.18), contrast=0.20, seed=79),
        "olive_drab": lambda: _gen_parkerized_rgb(TEX_SIZE, (0.29, 0.38, 0.20), contrast=0.18, seed=89),
        "bakelite": lambda: _gen_wood_rgb(TEX_SIZE, (0.28, 0.09, 0.055), (0.52, 0.20, 0.105), rings=4.5, seed=97),
    }
    for key, fn in generators.items():
        path = os.path.join(PROC_TEX_DIR, f"tex_{key}.png")
        _write_rgb_png(path, TEX_SIZE, fn())
        TEXTURE_PATHS[key] = path


# =============================================================================
# 2. SCENE & MATERIAL MANAGEMENT
# =============================================================================

def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0


class MaterialLib:
    """Lazily creates PBR Principled BSDF materials only when used by a weapon."""

    SPECS = {
        "blued_steel": dict(tex="blued_steel", metallic=0.66, roughness=0.33),
        "parkerized": dict(tex="parkerized", metallic=0.55, roughness=0.45),
        "machined_steel": dict(tex="machined_steel", metallic=0.74, roughness=0.22),
        "chrome": dict(color=(0.76, 0.80, 0.85, 1.0), metallic=0.80, roughness=0.14),
        "walnut": dict(tex="walnut", metallic=0.04, roughness=0.42),
        "ak_wood": dict(tex="ak_wood", metallic=0.04, roughness=0.38),
        "checkered_walnut": dict(tex="checkered_walnut", metallic=0.04, roughness=0.55),
        "bakelite": dict(tex="bakelite", metallic=0.08, roughness=0.32),
        "polymer_black": dict(tex="polymer_black", metallic=0.08, roughness=0.60),
        "rubber_grip": dict(color=(0.025, 0.027, 0.030, 1.0), metallic=0.02, roughness=0.84),
        "olive_drab": dict(tex="olive_drab", metallic=0.08, roughness=0.48),
        "brass": dict(color=(0.74, 0.50, 0.12, 1.0), metallic=0.76, roughness=0.25),
        "copper": dict(color=(0.64, 0.24, 0.09, 1.0), metallic=0.74, roughness=0.27),
        "raygun_red": dict(tex="raygun_red", metallic=0.52, roughness=0.19),
        "industrial_steel": dict(file_tex=RUSTED_METAL_PATH, metallic=0.56, roughness=0.42),
        "bore_dark": dict(color=(0.008, 0.008, 0.010, 1.0), metallic=0.05, roughness=0.96),
        "sight_white": dict(
            color=(0.95, 1.0, 0.96, 1.0),
            metallic=0.0,
            roughness=0.30,
            emission=(0.85, 1.0, 0.90, 1.0),
            emission_strength=1.8,
        ),
        "lens_scope": dict(
            color=(0.04, 0.20, 0.34, 1.0),
            metallic=0.32,
            roughness=0.06,
            emission=(0.05, 0.28, 0.44, 1.0),
            emission_strength=0.75,
        ),
        "lens_reflex": dict(
            color=(0.12, 0.32, 0.44, 1.0),
            metallic=0.10,
            roughness=0.05,
            alpha=0.24,
        ),
        "glow_crimson": dict(
            color=(1.0, 0.05, 0.04, 1.0),
            metallic=0.0,
            roughness=0.15,
            emission=(1.0, 0.08, 0.04, 1.0),
            emission_strength=5.2,
        ),
        "glow_emerald": dict(
            color=(0.08, 1.0, 0.35, 1.0),
            metallic=0.0,
            roughness=0.14,
            emission=(0.08, 1.0, 0.40, 1.0),
            emission_strength=4.5,
        ),
        "glow_cyan": dict(
            color=(0.10, 0.85, 1.0, 1.0),
            metallic=0.0,
            roughness=0.14,
            emission=(0.10, 0.86, 1.0, 1.0),
            emission_strength=4.5,
        ),
        "glow_amber": dict(
            color=(1.0, 0.65, 0.08, 1.0),
            metallic=0.0,
            roughness=0.20,
            emission=(1.0, 0.60, 0.06, 1.0),
            emission_strength=2.8,
        ),
    }

    def __init__(self):
        self._mats = {}
        self._imgs = {}

    def _get_file_image(self, filepath: str, name_hint: str = None):
        if filepath not in self._imgs:
            if os.path.exists(filepath):
                img = bpy.data.images.load(filepath, check_existing=False)
                if name_hint:
                    img.name = name_hint
                img.colorspace_settings.name = "sRGB"
                img.pack()
                self._imgs[filepath] = img
            else:
                return self._get_file_image(TEXTURE_PATHS["parkerized"], "Tex_parkerized")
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
            img = self._get_file_image(TEXTURE_PATHS[spec["tex"]], f"Tex_{spec['tex']}")
            tex_node = nt.nodes.new("ShaderNodeTexImage")
            tex_node.image = img
            nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
        elif "file_tex" in spec:
            img = self._get_file_image(spec["file_tex"])
            tex_node = nt.nodes.new("ShaderNodeTexImage")
            tex_node.image = img
            nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
        else:
            bsdf.inputs["Base Color"].default_value = spec["color"]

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


# =============================================================================
# 3. HARD-SURFACE WEAPON GEOMETRY BUILDER (bmesh + Bevel + Box UV + AutoSmooth)
# =============================================================================

def _apply_box_uvs(bm: bmesh.types.BMesh, uv_scale: float = 4.5):
    """
    Deterministic world-space triplanar/box UV projection in pure bmesh.
    Aligns U along +Y (gun barrel/stock axis) on sides & top so wood grain,
    brushed steel streaks, and Pack-a-Punch camo wrap crisply with zero stretching.
    """
    uv_layer = bm.loops.layers.uv.verify()
    for face in bm.faces:
        n = face.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        if ax >= ay and ax >= az:
            # Side face (normal +-X): U = Y (length), V = Z (height)
            for loop in face.loops:
                co = loop.vert.co
                loop[uv_layer].uv = (co.y * uv_scale, co.z * uv_scale)
        elif az >= ax and az >= ay:
            # Top/bottom face (normal +-Z): U = Y (length), V = X (width)
            for loop in face.loops:
                co = loop.vert.co
                loop[uv_layer].uv = (co.y * uv_scale, co.x * uv_scale)
        else:
            # Front/back face (normal +-Y): U = X, V = Z
            for loop in face.loops:
                co = loop.vert.co
                loop[uv_layer].uv = (co.x * uv_scale, co.z * uv_scale)


class WeaponBuilder:
    """
    Accumulates beveled hard-surface sub-parts into cleanly named single-material
    semantic mesh groups (e.g. Camo_Receiver, Wood_Stock, Glow_Core, Iron_Sights)
    plus MuzzlePoint Empty, then exports a clean glTF 2.0 `.glb`.
    """

    def __init__(self, weapon_name: str, uv_scale: float = 4.8):
        reset_scene()
        self.weapon_name = weapon_name
        self.uv_scale = uv_scale
        self.mats = MaterialLib()
        self._group_bms = {}   # group_name -> bmesh
        self._group_mats = {}  # group_name -> mat_key
        self._group_smooth_angle = {}
        self._empties = []     # (name, (x, y, z))

    def register_group(self, group_name: str, mat_key: str, smooth_deg: float = 38.0):
        if group_name not in self._group_bms:
            self._group_bms[group_name] = bmesh.new()
            self._group_mats[group_name] = mat_key
            self._group_smooth_angle[group_name] = smooth_deg

    def add_empty(self, name: str, loc):
        self._empties.append((name, Vector(loc)))

    def _merge_sub_bm(self, group_name: str, sub_bm: bmesh.types.BMesh, bevel: float = 0.0, segs: int = 2):
        """
        Optionally runs Blender's Bevel modifier (clamped, angle-limited) on `sub_bm`,
        then merges its resulting evaluated geometry into the target semantic group.
        """
        target_bm = self._group_bms[group_name]
        bmesh.ops.recalc_face_normals(sub_bm, faces=list(sub_bm.faces))

        if bevel > 1e-6:
            tmp_mesh = bpy.data.meshes.new("_tmp_sub")
            sub_bm.to_mesh(tmp_mesh)
            sub_bm.free()

            tmp_obj = bpy.data.objects.new("_tmp_obj", tmp_mesh)
            bpy.context.collection.objects.link(tmp_obj)

            mod = tmp_obj.modifiers.new("Bevel", "BEVEL")
            mod.width = bevel
            mod.segments = segs
            mod.limit_method = "ANGLE"
            mod.angle_limit = math.radians(30.0)
            mod.use_clamp_overlap = True

            depsgraph = bpy.context.evaluated_depsgraph_get()
            eval_obj = tmp_obj.evaluated_get(depsgraph)
            eval_mesh = bpy.data.meshes.new_from_object(eval_obj)

            target_bm.from_mesh(eval_mesh)

            bpy.data.objects.remove(tmp_obj, do_unlink=True)
            bpy.data.meshes.remove(tmp_mesh, do_unlink=True)
            bpy.data.meshes.remove(eval_mesh, do_unlink=True)
        else:
            tmp_mesh = bpy.data.meshes.new("_tmp_sub")
            sub_bm.to_mesh(tmp_mesh)
            sub_bm.free()
            target_bm.from_mesh(tmp_mesh)
            bpy.data.meshes.remove(tmp_mesh, do_unlink=True)

    # ---- Primitives ----

    def add_box(
        self,
        group: str,
        center,
        size,
        bevel: float = 0.0018,
        segs: int = 2,
        rot=(0.0, 0.0, 0.0),
        taper_top: float = 1.0,
        taper_bot: float = 1.0,
        taper_front_x: float = 1.0,
        taper_front_z: float = 1.0,
    ):
        sx, sy, sz = size
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        for v in bm.verts:
            x, y, z = v.co.x * sx, v.co.y * sy, v.co.z * sz
            if v.co.z > 0:
                x *= taper_top
            else:
                x *= taper_bot
            if v.co.y > 0:
                x *= taper_front_x
                z *= taper_front_z
            v.co = Vector((x, y, z))

        mat = Matrix.Translation(Vector(center)) @ Euler(rot, "XYZ").to_matrix().to_4x4()
        bmesh.ops.transform(bm, matrix=mat, verts=bm.verts)
        self._merge_sub_bm(group, bm, bevel=bevel, segs=segs)

    def add_profile_x(
        self,
        group: str,
        pts_yz,
        width_x: float,
        x_center: float = 0.0,
        bevel: float = 0.0022,
        segs: int = 2,
        taper_top: float = 1.0,
        taper_bot: float = 1.0,
        rot=(0.0, 0.0, 0.0),
    ):
        """
        Extrudes a 2D side-view polygon `[(y, z), ...]` symmetrically across X.
        Ideal for contoured walnut stocks, grips, stepped receivers, and Bowie blades.
        """
        bm = bmesh.new()
        z_vals = [p[1] for p in pts_yz]
        z_min, z_max = min(z_vals), max(z_vals)
        z_span = max(z_max - z_min, 1e-6)
        hw = width_x * 0.5

        left_verts = []
        right_verts = []
        for y, z in pts_yz:
            tz = (z - z_min) / z_span
            w_mult = taper_bot + (taper_top - taper_bot) * tz
            left_verts.append(bm.verts.new((x_center - hw * w_mult, y, z)))
            right_verts.append(bm.verts.new((x_center + hw * w_mult, y, z)))

        bm.verts.ensure_lookup_table()
        # Left & right faces
        bm.faces.new(left_verts)
        bm.faces.new(list(reversed(right_verts)))
        n = len(pts_yz)
        for i in range(n):
            j = (i + 1) % n
            bm.faces.new((left_verts[i], right_verts[i], right_verts[j], left_verts[j]))

        if rot != (0.0, 0.0, 0.0):
            cy = sum(p[0] for p in pts_yz) / n
            cz = sum(p[1] for p in pts_yz) / n
            pivot = Vector((x_center, cy, cz))
            mat = (
                Matrix.Translation(pivot)
                @ Euler(rot, "XYZ").to_matrix().to_4x4()
                @ Matrix.Translation(-pivot)
            )
            bmesh.ops.transform(bm, matrix=mat, verts=bm.verts)

        self._merge_sub_bm(group, bm, bevel=bevel, segs=segs)

    def add_lathe_y(
        self,
        group: str,
        profile_yr,
        x: float = 0.0,
        z: float = 0.0,
        segs: int = 28,
        cap_start: bool = True,
        cap_end: bool = True,
        bevel: float = 0.0,
        scale_x: float = 1.0,
        scale_z: float = 1.0,
    ):
        """Revolves `[(y, r), ...]` around an axis parallel to +Y at (x, *, z)."""
        bm = bmesh.new()
        rings = []
        for y, r in profile_yr:
            ring = []
            for k in range(segs):
                ang = (k / segs) * math.tau
                vx = x + math.cos(ang) * r * scale_x
                vz = z + math.sin(ang) * r * scale_z
                ring.append(bm.verts.new((vx, y, vz)))
            rings.append(ring)

        for ri in range(len(rings) - 1):
            r0 = rings[ri]
            r1 = rings[ri + 1]
            for k in range(segs):
                kn = (k + 1) % segs
                bm.faces.new((r0[k], r0[kn], r1[kn], r1[k]))

        if cap_start and profile_yr[0][1] > 1e-6:
            bm.faces.new(list(reversed(rings[0])))
        if cap_end and profile_yr[-1][1] > 1e-6:
            bm.faces.new(rings[-1])

        self._merge_sub_bm(group, bm, bevel=bevel, segs=2)

    def add_cyl_y(
        self,
        group: str,
        y0: float,
        y1: float,
        r0: float,
        r1: float = None,
        x: float = 0.0,
        z: float = 0.0,
        segs: int = 24,
        bevel: float = 0.0,
        hollow_r: float = None,
        bore_group: str = None,
        bore_depth: float = 0.035,
        scale_x: float = 1.0,
        scale_z: float = 1.0,
    ):
        if r1 is None:
            r1 = r0
        if hollow_r is not None and hollow_r < min(r0, r1):
            depth = min(bore_depth, abs(y1 - y0) * 0.8)
            profile = [
                (y0, r0),
                (y1, r1),
                (y1, hollow_r),
                (y1 - depth, hollow_r),
            ]
            self.add_lathe_y(
                group, profile, x=x, z=z, segs=segs, cap_start=True, cap_end=False,
                bevel=bevel, scale_x=scale_x, scale_z=scale_z
            )
            if bore_group:
                # Dark bore liner + back plug
                self.add_lathe_y(
                    bore_group,
                    [(y1 - depth, hollow_r * 0.98), (y1 - 0.0015, hollow_r * 0.98)],
                    x=x, z=z, segs=max(16, segs // 2), cap_start=True, cap_end=False,
                    scale_x=scale_x, scale_z=scale_z
                )
        else:
            self.add_lathe_y(
                group, [(y0, r0), (y1, r1)], x=x, z=z, segs=segs,
                cap_start=True, cap_end=True, bevel=bevel,
                scale_x=scale_x, scale_z=scale_z
            )

    def add_cyl_axis(
        self,
        group: str,
        p0,
        p1,
        r0: float,
        r1: float = None,
        segs: int = 18,
        bevel: float = 0.0,
    ):
        """Arbitrary cylinder from 3D point p0 to p1."""
        if r1 is None:
            r1 = r0
        v0 = Vector(p0)
        v1 = Vector(p1)
        delta = v1 - v0
        length = delta.length
        if length < 1e-6:
            return
        bm = bmesh.new()
        bmesh.ops.create_cone(
            bm,
            cap_ends=True,
            cap_tris=False,
            segments=segs,
            radius1=r0,
            radius2=r1,
            depth=length,
        )
        mid = (v0 + v1) * 0.5
        quat = Vector((0.0, 0.0, 1.0)).rotation_difference(delta.normalized())
        mat = Matrix.Translation(mid) @ quat.to_matrix().to_4x4()
        bmesh.ops.transform(bm, matrix=mat, verts=bm.verts)
        self._merge_sub_bm(group, bm, bevel=bevel, segs=2)

    def add_sphere(self, group: str, center, radius: float, segs: int = 18, rings: int = 12, scale=(1.0, 1.0, 1.0)):
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=segs, v_segments=rings, radius=radius)
        mat = Matrix.Translation(Vector(center)) @ Matrix.Diagonal((scale[0], scale[1], scale[2], 1.0))
        bmesh.ops.transform(bm, matrix=mat, verts=bm.verts)
        self._merge_sub_bm(group, bm, bevel=0.0)

    def add_torus_y(
        self,
        group: str,
        y: float,
        z: float,
        major_r: float,
        minor_r: float,
        x: float = 0.0,
        segs_maj: int = 28,
        segs_min: int = 12,
        arc_start: float = 0.0,
        arc_end: float = math.tau,
    ):
        """Torus (or partial arc) whose hole faces along +Y (for rings/hoods/sights)."""
        bm = bmesh.new()
        closed = abs((arc_end - arc_start) - math.tau) < 1e-4
        steps = segs_maj if closed else segs_maj + 1
        rings = []
        for i in range(steps):
            t = i / segs_maj
            a = arc_start + (arc_end - arc_start) * t
            ca, sa = math.cos(a), math.sin(a)
            ring = []
            for j in range(segs_min):
                b = (j / segs_min) * math.tau
                cb, sb = math.cos(b), math.sin(b)
                rr = major_r + minor_r * cb
                vx = x + ca * rr
                vy = y + minor_r * sb
                vz = z + sa * rr
                ring.append(bm.verts.new((vx, vy, vz)))
            rings.append(ring)

        ring_count = len(rings)
        pair_count = ring_count if closed else ring_count - 1
        for i in range(pair_count):
            r0 = rings[i]
            r1 = rings[(i + 1) % ring_count]
            for j in range(segs_min):
                jn = (j + 1) % segs_min
                bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))

        if not closed:
            bm.faces.new(list(reversed(rings[0])))
            bm.faces.new(rings[-1])

        self._merge_sub_bm(group, bm, bevel=0.0)

    def add_tube_path(self, group: str, pts_3d, radius: float, segs: int = 12, closed: bool = False):
        """Sweeps a smooth cylindrical tube along a list of 3D points."""
        pts = [Vector(p) for p in pts_3d]
        n = len(pts)
        if n < 2:
            return
        bm = bmesh.new()
        rings = []
        prev_up = None

        for i in range(n):
            if closed:
                t_prev = (pts[i] - pts[(i - 1) % n]).normalized()
                t_next = (pts[(i + 1) % n] - pts[i]).normalized()
                tang = (t_prev + t_next)
                tang = tang.normalized() if tang.length > 1e-6 else t_next
            elif i == 0:
                tang = (pts[1] - pts[0]).normalized()
            elif i == n - 1:
                tang = (pts[-1] - pts[-2]).normalized()
            else:
                t1 = (pts[i] - pts[i - 1]).normalized()
                t2 = (pts[i + 1] - pts[i]).normalized()
                tang = t1 + t2
                tang = tang.normalized() if tang.length > 1e-6 else t2

            if prev_up is None:
                ref = Vector((1.0, 0.0, 0.0)) if abs(tang.x) < 0.85 else Vector((0.0, 0.0, 1.0))
                up = (ref - tang * ref.dot(tang)).normalized()
            else:
                up = (prev_up - tang * prev_up.dot(tang))
                if up.length < 1e-5:
                    ref = Vector((0.0, 1.0, 0.0)) if abs(tang.y) < 0.85 else Vector((1.0, 0.0, 0.0))
                    up = (ref - tang * ref.dot(tang)).normalized()
                else:
                    up.normalize()
            right = tang.cross(up).normalized()
            prev_up = up

            ring = []
            for j in range(segs):
                ang = (j / segs) * math.tau
                offset = (right * math.cos(ang) + up * math.sin(ang)) * radius
                ring.append(bm.verts.new(pts[i] + offset))
            rings.append(ring)

        pair_count = n if closed else n - 1
        for i in range(pair_count):
            r0 = rings[i]
            r1 = rings[(i + 1) % n]
            for j in range(segs):
                jn = (j + 1) % segs
                bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))

        if not closed:
            bm.faces.new(list(reversed(rings[0])))
            bm.faces.new(rings[-1])

        self._merge_sub_bm(group, bm, bevel=0.0)

    def add_curved_mag(
        self,
        group: str,
        top_y: float,
        top_z: float,
        depth_y: float,
        width_x: float,
        length: float,
        curve_rad: float = 0.42,
        tilt_start: float = 0.14,
        segs: int = 9,
        add_ribs: bool = True,
        floorplate: bool = True,
    ):
        """Sweeps a realistic beveled curved banana magazine downward & forward."""
        bm = bmesh.new()
        hw = width_x * 0.5
        hd = depth_y * 0.5
        # Chamfered 8-vertex cross section (beveled corners!)
        ch = min(hw, hd) * 0.24
        sec = [
            (-hw + ch, -hd),
            (hw - ch, -hd),
            (hw, -hd + ch),
            (hw, hd - ch),
            (hw - ch, hd),
            (-hw + ch, hd),
            (-hw, hd - ch),
            (-hw, -hd + ch),
        ]

        rings = []
        pos = Vector((0.0, top_y, top_z))
        step = length / segs
        ring_centers = []
        ring_angles = []

        for i in range(segs + 1):
            t = i / segs
            ang = tilt_start + curve_rad * t
            # Local axes along magazine: down-forward dir = (0, sin(ang), -cos(ang))
            # forward normal = (0, cos(ang), sin(ang))
            fwd_y = math.cos(ang)
            fwd_z = math.sin(ang)
            ring = []
            for sx, sy in sec:
                vx = sx
                vy = pos.y + sy * fwd_y
                vz = pos.z + sy * fwd_z
                ring.append(bm.verts.new((vx, vy, vz)))
            rings.append(ring)
            ring_centers.append(pos.copy())
            ring_angles.append(ang)
            if i < segs:
                ang_mid = tilt_start + curve_rad * ((i + 0.5) / segs)
                pos = pos + Vector((0.0, math.sin(ang_mid) * step, -math.cos(ang_mid) * step))

        m = len(sec)
        for i in range(segs):
            r0 = rings[i]
            r1 = rings[i + 1]
            for j in range(m):
                jn = (j + 1) % m
                bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))
        bm.faces.new(list(reversed(rings[0])))
        bm.faces.new(rings[-1])
        self._merge_sub_bm(group, bm, bevel=0.0)

        # Horizontal reinforcement ribs
        if add_ribs:
            for ri in range(2, segs, 2):
                c = ring_centers[ri]
                ang = ring_angles[ri]
                self.add_box(
                    group,
                    (0.0, c.y, c.z),
                    (width_x * 1.08, depth_y * 0.92, 0.0045),
                    bevel=0.0008,
                    segs=1,
                    rot=(ang, 0.0, 0.0),
                )

        # Flared magazine floorplate
        if floorplate:
            c = ring_centers[-1]
            ang = ring_angles[-1]
            self.add_box(
                group,
                (0.0, c.y, c.z),
                (width_x * 1.18, depth_y * 1.12, 0.008),
                bevel=0.0014,
                segs=2,
                rot=(ang, 0.0, 0.0),
            )

    def add_fluted_barrel_y(
        self,
        group: str,
        y0: float,
        y1: float,
        r_outer: float,
        flute_count: int = 6,
        flute_depth: float = 0.0022,
        x: float = 0.0,
        z: float = 0.0,
        flute_y0: float = None,
        flute_y1: float = None,
        bore_group: str = None,
        hollow_r: float = None,
    ):
        """Heavy sniper barrel with genuine longitudinal machined flutes."""
        if flute_y0 is None:
            flute_y0 = y0 + (y1 - y0) * 0.14
        if flute_y1 is None:
            flute_y1 = y1 - (y1 - y0) * 0.10

        segs = flute_count * 8
        stations = [
            (y0, 0.0),
            (flute_y0 - 0.012, 0.0),
            (flute_y0, 1.0),
            (flute_y1, 1.0),
            (flute_y1 + 0.012, 0.0),
            (y1, 0.0),
        ]
        bm = bmesh.new()
        rings = []
        for ys, depth_factor in stations:
            ring = []
            for k in range(segs):
                ang = (k / segs) * math.tau
                # Cosine flute groove profile
                wave = math.cos(ang * flute_count)
                groove = max(0.0, wave - 0.15) / 0.85
                r = r_outer - flute_depth * depth_factor * (groove ** 1.4)
                ring.append(bm.verts.new((x + math.cos(ang) * r, ys, z + math.sin(ang) * r)))
            rings.append(ring)

        for i in range(len(rings) - 1):
            r0 = rings[i]
            r1 = rings[i + 1]
            for k in range(segs):
                kn = (k + 1) % segs
                bm.faces.new((r0[k], r0[kn], r1[kn], r1[k]))
        bm.faces.new(list(reversed(rings[0])))

        if hollow_r is not None and hollow_r < r_outer:
            # Recess bore cleanly
            inner_front = [
                bm.verts.new((x + math.cos((k / segs) * math.tau) * hollow_r, y1, z + math.sin((k / segs) * math.tau) * hollow_r))
                for k in range(segs)
            ]
            inner_back = [
                bm.verts.new((x + math.cos((k / segs) * math.tau) * hollow_r, y1 - 0.03, z + math.sin((k / segs) * math.tau) * hollow_r))
                for k in range(segs)
            ]
            for k in range(segs):
                kn = (k + 1) % segs
                bm.faces.new((rings[-1][k], rings[-1][kn], inner_front[kn], inner_front[k]))
                bm.faces.new((inner_front[k], inner_front[kn], inner_back[kn], inner_back[k]))
            if bore_group:
                self.add_cyl_y(bore_group, y1 - 0.03, y1 - 0.002, hollow_r * 0.96, x=x, z=z, segs=16)
        else:
            bm.faces.new(rings[-1])

        self._merge_sub_bm(group, bm, bevel=0.0)

    def add_picatinny_rail(
        self,
        group: str,
        y0: float,
        y1: float,
        z_base: float,
        width: float = 0.020,
        height: float = 0.0055,
        pitch: float = 0.011,
        x: float = 0.0,
    ):
        length = y1 - y0
        ymid = (y0 + y1) * 0.5
        # Rail spine
        self.add_box(group, (x, ymid, z_base + height * 0.32), (width * 0.72, length, height * 0.64), bevel=0.0008, segs=1)
        # Periodic lug teeth
        y = y0 + pitch * 0.45
        while y < y1 - pitch * 0.25:
            self.add_box(group, (x, y, z_base + height * 0.75), (width, pitch * 0.54, height * 0.52), bevel=0.0007, segs=1)
            y += pitch

    def add_heat_shield_y(
        self,
        group: str,
        y0: float,
        y1: float,
        radius: float,
        thickness: float = 0.0022,
        x: float = 0.0,
        z: float = 0.0,
        arc_start_deg: float = -25.0,
        arc_end_deg: float = 205.0,
        ring_count: int = 10,
        slat_count: int = 7,
    ):
        """Authentic perforated steel barrel heat shield (bands + axial ribs forming vent cutouts)."""
        a0 = math.radians(arc_start_deg)
        a1 = math.radians(arc_end_deg)
        # Circumferential bands
        for i in range(ring_count):
            t = i / max(1, ring_count - 1)
            yy = y0 + (y1 - y0) * t
            band_r = thickness * (1.35 if i in (0, ring_count - 1) else 0.95)
            self.add_torus_y(
                group, y=yy, z=z, major_r=radius, minor_r=band_r, x=x,
                segs_maj=18, segs_min=8, arc_start=a0, arc_end=a1
            )
        # Axial ribs connecting rings -> creates genuine open ventilation holes!
        for j in range(slat_count):
            t = j / max(1, slat_count - 1)
            ang = a0 + (a1 - a0) * t
            sx = x + math.cos(ang) * radius
            sz = z + math.sin(ang) * radius
            self.add_cyl_y(group, y0, y1, thickness * 0.85, x=sx, z=sz, segs=8)

    def add_trigger_guard(self, group: str, y_rear: float, y_front: float, z_top: float, z_bot: float, width: float = 0.0045):
        """Swept curved trigger guard loop + curved trigger blade inside."""
        pts = [
            (0.0, y_rear, z_top),
            (0.0, y_rear + (y_front - y_rear) * 0.14, z_bot + 0.003),
            (0.0, (y_rear + y_front) * 0.5, z_bot),
            (0.0, y_front - (y_front - y_rear) * 0.12, z_bot + 0.004),
            (0.0, y_front, z_top),
        ]
        self.add_tube_path(group, pts, radius=width * 0.5, segs=10)
        # Curved trigger shoe
        ty = y_rear + (y_front - y_rear) * 0.42
        t_pts = [
            (0.0, ty + 0.003, z_top - 0.001),
            (0.0, ty - 0.001, (z_top + z_bot) * 0.52),
            (0.0, ty + 0.004, z_bot + 0.007),
        ]
        self.add_tube_path(group, t_pts, radius=width * 0.42, segs=8)

    def finalize_and_export(self, filepath: str):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        created_objs = []

        for group_name, bm in self._group_bms.items():
            if len(bm.verts) == 0:
                bm.free()
                continue
            bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
            _apply_box_uvs(bm, uv_scale=self.uv_scale)

            mesh = bpy.data.meshes.new(group_name)
            bm.to_mesh(mesh)
            bm.free()

            # Smooth shading + Auto Smooth sharp angle splitting
            poly_count = len(mesh.polygons)
            if poly_count > 0:
                mesh.polygons.foreach_set("use_smooth", [True] * poly_count)
            mesh.use_auto_smooth = True
            mesh.auto_smooth_angle = math.radians(self._group_smooth_angle.get(group_name, 38.0))
            mesh.update()

            obj = bpy.data.objects.new(group_name, mesh)
            bpy.context.collection.objects.link(obj)
            mat = self.mats.get(self._group_mats[group_name])
            obj.data.materials.append(mat)
            created_objs.append(obj)

        for empty_name, loc in self._empties:
            empty = bpy.data.objects.new(empty_name, None)
            empty.empty_display_type = "PLAIN_AXES"
            empty.empty_display_size = 0.015
            empty.location = loc
            bpy.context.collection.objects.link(empty)
            created_objs.append(empty)

        bpy.ops.export_scene.gltf(
            filepath=filepath,
            export_format="GLB",
            export_yup=True,
            export_apply=True,
            export_materials="EXPORT",
            export_texcoords=True,
            export_normals=True,
        )
        return len(created_objs)


# =============================================================================
# 4. ALL 13 INDIVIDUAL WEAPON MODELS
# =============================================================================

def build_m1911():
    """1. Iconic Colt M1911A1 (~0.26m length, Y: -0.085 to +0.178, sight line Z = 0.045)."""
    wb = WeaponBuilder("m1911", uv_scale=6.0)
    wb.register_group("Camo_Slide", "blued_steel")
    wb.register_group("Camo_Frame", "parkerized")
    wb.register_group("Wood_Grip", "checkered_walnut")
    wb.register_group("Controls_Hardware", "machined_steel")
    wb.register_group("Brass_Accents", "brass")
    wb.register_group("Iron_Sights", "parkerized")
    wb.register_group("Sight_Dots", "sight_white")
    wb.register_group("Barrel_Bore", "bore_dark")

    # Main beveled slide with flat flanks & arched top crown
    wb.add_box("Camo_Slide", (0.0, 0.048, 0.023), (0.024, 0.244, 0.024), bevel=0.0022, segs=3)
    # Arched slide roof
    wb.add_cyl_y("Camo_Slide", -0.072, 0.168, 0.0118, x=0.0, z=0.027, segs=22, scale_z=0.95)
    # Front barrel bushing collar
    wb.add_cyl_y("Camo_Slide", 0.166, 0.174, 0.0096, x=0.0, z=0.023, segs=20, hollow_r=0.0068)
    # Rear angled slide serrations (7 ridges per side)
    for side in (-1.0, 1.0):
        for i in range(7):
            sy = -0.062 + i * 0.0062
            wb.add_box(
                "Camo_Slide",
                (side * 0.0124, sy, 0.021),
                (0.0018, 0.0026, 0.018),
                bevel=0.0005,
                segs=1,
                rot=(0.14, 0.0, 0.0),
            )
    # Lower dust cover & slide rail frame
    wb.add_box("Camo_Frame", (0.0, 0.025, 0.003), (0.022, 0.205, 0.017), bevel=0.0020, segs=2)
    # Swept beavertail grip safety tang at rear
    wb.add_profile_x(
        "Camo_Frame",
        [(-0.088, 0.013), (-0.070, 0.015), (-0.064, -0.006), (-0.080, 0.001)],
        width_x=0.019,
        bevel=0.0020,
    )
    # Slanted pistol grip frame (classic ~18-deg Colt angle)
    wb.add_profile_x(
        "Camo_Frame",
        [(-0.072, -0.004), (-0.016, -0.004), (-0.044, -0.105), (-0.095, -0.098)],
        width_x=0.023,
        bevel=0.0025,
    )
    # Checkered oiled walnut grip panels (left & right)
    for side in (-1.0, 1.0):
        wb.add_profile_x(
            "Wood_Grip",
            [(-0.070, -0.011), (-0.022, -0.011), (-0.047, -0.097), (-0.090, -0.091)],
            width_x=0.0052,
            x_center=side * 0.0122,
            bevel=0.0018,
            segs=2,
        )
        # Twin brass grip screws per side
        wb.add_cyl_axis("Brass_Accents", (side * 0.0138, -0.052, -0.026), (side * 0.0156, -0.052, -0.026), 0.0026, segs=12)
        wb.add_cyl_axis("Brass_Accents", (side * 0.0138, -0.068, -0.080), (side * 0.0156, -0.068, -0.080), 0.0026, segs=12)

    # Ejection port hood + machined breech & protruding stainless barrel muzzle
    wb.add_box("Controls_Hardware", (0.007, 0.032, 0.028), (0.013, 0.044, 0.012), bevel=0.0012, segs=2)
    wb.add_cyl_y(
        "Controls_Hardware", 0.150, 0.179, 0.0068, x=0.0, z=0.023, segs=22,
        hollow_r=0.0048, bore_group="Barrel_Bore", bore_depth=0.030
    )
    # Recoil spring plug below barrel
    wb.add_cyl_y("Controls_Hardware", 0.115, 0.171, 0.0054, x=0.0, z=0.009, segs=16)
    # Exposed combat spur hammer
    wb.add_profile_x(
        "Controls_Hardware",
        [(-0.072, 0.015), (-0.086, 0.033), (-0.095, 0.029), (-0.082, 0.008)],
        width_x=0.0085,
        bevel=0.0016,
    )
    # Trigger guard & skeletonized match trigger
    wb.add_trigger_guard("Controls_Hardware", -0.020, 0.040, -0.004, -0.036, width=0.0042)
    # Thumb safety, slide stop, mag baseplate
    wb.add_box("Controls_Hardware", (-0.0135, -0.054, 0.007), (0.004, 0.020, 0.006), bevel=0.001)
    wb.add_box("Controls_Hardware", (-0.0135, 0.008, 0.006), (0.0035, 0.024, 0.005), bevel=0.001)
    wb.add_box("Controls_Hardware", (0.0, -0.070, -0.104), (0.021, 0.052, 0.008), bevel=0.0015, rot=(0.14, 0.0, 0.0))

    # 3-Dot Combat Iron Sights (sight line centered at Z = 0.045)
    for side in (-1.0, 1.0):
        wb.add_box("Iron_Sights", (side * 0.0060, -0.062, 0.0425), (0.0062, 0.010, 0.009), bevel=0.0008, segs=1)
        wb.add_sphere("Sight_Dots", (side * 0.0058, -0.0672, 0.0435), 0.0015, segs=10, rings=8)
    wb.add_box("Iron_Sights", (0.0, -0.062, 0.0385), (0.018, 0.010, 0.003), bevel=0.0006, segs=1)
    # Front ramped blade post + dot
    wb.add_profile_x(
        "Iron_Sights",
        [(0.148, 0.036), (0.164, 0.036), (0.164, 0.046), (0.156, 0.046)],
        width_x=0.0034,
        bevel=0.0006,
        segs=1,
    )
    wb.add_sphere("Sight_Dots", (0.0, 0.1558, 0.0435), 0.0015, segs=10, rings=8)

    wb.add_empty("MuzzlePoint", (0.0, 0.180, 0.023))
    return wb.finalize_and_export(os.path.join(OUTPUT_DIR, "m1911.glb"))


def build_m14():
    """2. Classic Wood-Stock M14 Battle Rifle (~0.80m length, Y: -0.26 to +0.54, sight line Z = 0.046)."""
    wb = WeaponBuilder("m14", uv_scale=4.5)
    wb.register_group("Wood_Stock", "walnut")
    wb.register_group("Camo_Receiver", "parkerized")
    wb.register_group("Camo_Barrel", "blued_steel")
    wb.register_group("Heat_Guard", "bakelite")
    wb.register_group("Magazine", "parkerized")
    wb.register_group("Controls_Hardware", "machined_steel")
    wb.register_group("Iron_Sights", "parkerized")
    wb.register_group("Barrel_Bore", "bore_dark")

    # Full-length contoured oiled walnut stock (buttstock -> slim wrist -> forend)
    stock_pts = [
        (-0.258, 0.008),   # Butt heel
        (-0.150, 0.016),   # Cheek comb
        (-0.115, 0.006),   # Wrist top
        (-0.080, 0.012),   # Receiver tang
        (0.275, 0.012),    # Forend tip top
        (0.282, -0.010),   # Forend tip bottom
        (0.085, -0.022),   # Mid stock belly
        (-0.055, -0.022),  # Trigger housing belly
        (-0.098, -0.042),  # Pistol grip knob
        (-0.130, -0.036),  # Grip rear
        (-0.258, -0.098),  # Butt toe
    ]
    wb.add_profile_x("Wood_Stock", stock_pts, width_x=0.040, bevel=0.0055, segs=3, taper_top=0.84)
    # Dark steel buttplate
    wb.add_box("Controls_Hardware", (0.0, -0.261, -0.045), (0.036, 0.009, 0.106), bevel=0.002)

    # Classic M14 flat-top steel receiver
    wb.add_box("Camo_Receiver", (0.0, -0.002, 0.019), (0.036, 0.184, 0.029), bevel=0.0022, segs=2)
    # Charger clip bridge & side receiver rails
    wb.add_box("Camo_Receiver", (0.0, -0.045, 0.034), (0.034, 0.032, 0.009), bevel=0.0015)
    wb.add_box("Camo_Receiver", (-0.0195, 0.005, 0.023), (0.005, 0.075, 0.010), bevel=0.001)
    # Exposed machined steel bolt carrier inside open receiver top
    wb.add_cyl_y("Controls_Hardware", -0.028, 0.072, 0.0115, x=0.0, z=0.028, segs=18)

    # Vented fiberglass upper heat guard over barrel
    wb.add_cyl_y("Heat_Guard", 0.090, 0.278, 0.0185, x=0.0, z=0.020, segs=18, scale_z=0.92)
    # Crisp cooling vent slots carved visually via raised ribs along upper guard
    for i in range(6):
        vy = 0.112 + i * 0.027
        for side in (-1.0, 1.0):
            wb.add_box("Barrel_Bore", (side * 0.012, vy, 0.032), (0.006, 0.015, 0.005), bevel=0.0005, segs=1)
    # Steel front stock ferrule / barrel band
    wb.add_box("Camo_Receiver", (0.0, 0.280, 0.006), (0.036, 0.018, 0.036), bevel=0.002)

    # Tapered barrel + under-barrel M14 gas cylinder + slotted flash hider
    wb.add_lathe_y(
        "Camo_Barrel",
        [
            (0.088, 0.0125),
            (0.285, 0.0105),
            (0.290, 0.0092),
            (0.468, 0.0088),
        ],
        z=0.022,
        segs=24,
    )
    # Iconic under-barrel M14 gas cylinder & gas lock
    wb.add_cyl_y("Camo_Barrel", 0.265, 0.435, 0.0078, x=0.0, z=0.004, segs=18)
    wb.add_cyl_y("Camo_Barrel", 0.435, 0.455, 0.0095, x=0.0, z=0.004, segs=16)
    wb.add_box("Camo_Barrel", (0.0, 0.415, 0.013), (0.016, 0.028, 0.016), bevel=0.0015)

    # Slotted M14 Flash Hider (Y: 0.468 to 0.540)
    wb.add_cyl_y("Camo_Barrel", 0.468, 0.490, 0.0115, z=0.022, segs=22)
    # 4 slotted prongs around hollow muzzle
    for k in range(4):
        ang = math.radians(45 + k * 90)
        wb.add_box(
            "Camo_Barrel",
            (math.cos(ang) * 0.0098, 0.512, 0.022 + math.sin(ang) * 0.0098),
            (0.0042, 0.048, 0.0042),
            bevel=0.0006,
            segs=1,
            rot=(0.0, ang, 0.0),
        )
    wb.add_cyl_y(
        "Camo_Barrel", 0.530, 0.540, 0.0118, z=0.022, segs=22,
        hollow_r=0.0075, bore_group="Barrel_Bore", bore_depth=0.065
    )

    # Detachable straight 20-round box magazine
    wb.add_box("Magazine", (0.0, 0.025, -0.056), (0.026, 0.070, 0.088), bevel=0.002, segs=2, rot=(0.06, 0.0, 0.0))
    wb.add_box("Magazine", (0.0, 0.028, -0.099), (0.029, 0.075, 0.007), bevel=0.0012, rot=(0.06, 0.0, 0.0))

    # Right-side operating rod & curved charging handle
    wb.add_cyl_y("Controls_Hardware", 0.035, 0.275, 0.0042, x=0.021, z=0.012, segs=12)
    wb.add_tube_path(
        "Controls_Hardware",
        [(0.018, 0.038, 0.018), (0.030, 0.034, 0.020), (0.036, 0.030, 0.027)],
        radius=0.0042,
        segs=10,
    )
    wb.add_trigger_guard("Controls_Hardware", -0.078, -0.024, -0.018, -0.046, width=0.0045)

    # Aperture Rear Sight & Winged Front Blade Post (Sight line Z = 0.046)
    wb.add_box("Iron_Sights", (0.0, -0.072, 0.038), (0.022, 0.022, 0.014), bevel=0.0015)
    wb.add_torus_y("Iron_Sights", y=-0.072, z=0.046, major_r=0.0068, minor_r=0.0020, segs_maj=20, segs_min=8)
    for side in (-1.0, 1.0):
        # Windage / elevation drums
        wb.add_cyl_axis("Iron_Sights", (side * 0.011, -0.072, 0.037), (side * 0.019, -0.072, 0.037), 0.0062, segs=14)
        # Front sight protective ears
        wb.add_box("Iron_Sights", (side * 0.0075, 0.482, 0.041), (0.0024, 0.014, 0.016), bevel=0.0005, segs=1)
    wb.add_box("Iron_Sights", (0.0, 0.482, 0.033), (0.017, 0.016, 0.007), bevel=0.001)
    wb.add_box("Iron_Sights", (0.0, 0.482, 0.0415), (0.0024, 0.008, 0.011), bevel=0.0004, segs=1)

    wb.add_empty("MuzzlePoint", (0.0, 0.540, 0.022))
    return wb.finalize_and_export(os.path.join(OUTPUT_DIR, "m14.glb"))


def build_olympia():
    """3. Over-Under Double-Barrel Break-Action Shotgun (~0.78m length, Y: -0.26 to +0.52)."""
    wb = WeaponBuilder("olympia", uv_scale=4.5)
    wb.register_group("Camo_Barrels", "blued_steel")
    wb.register_group("Camo_Receiver", "blued_steel")
    wb.register_group("Engraved_Plates", "machined_steel")
    wb.register_group("Wood_Stock", "walnut")
    wb.register_group("Controls_Hardware", "machined_steel")
    wb.register_group("Brass_Accents", "brass")
    wb.register_group("Barrel_Bore", "bore_dark")

    # Stacked Over-Under Twin Barrels (Upper Z = 0.026, Lower Z = 0.003)
    wb.add_cyl_y(
        "Camo_Barrels", 0.010, 0.520, 0.0116, 0.0108, x=0.0, z=0.026, segs=26,
        hollow_r=0.0088, bore_group="Barrel_Bore", bore_depth=0.045
    )
    wb.add_cyl_y(
        "Camo_Barrels", 0.010, 0.520, 0.0116, 0.0108, x=0.0, z=0.003, segs=26,
        hollow_r=0.0088, bore_group="Barrel_Bore", bore_depth=0.045
    )
    # Center side filler strips between barrels
    wb.add_box("Camo_Barrels", (0.0, 0.270, 0.0145), (0.014, 0.495, 0.006), bevel=0.0008, segs=1)

    # Full-Length Ventilated Top Rib (iconic Olympia sight picture, top at Z = 0.045)
    wb.add_box("Camo_Barrels", (0.0, 0.270, 0.0435), (0.0085, 0.498, 0.0032), bevel=0.0007, segs=1)
    for i in range(15):
        py = 0.032 + i * 0.034
        wb.add_box("Camo_Barrels", (0.0, py, 0.0392), (0.0055, 0.007, 0.0065), bevel=0.0005, segs=1)

    # Sculpted Break-Action Receiver with bolsters & silver-steel engraved sideplates
    wb.add_box("Camo_Receiver", (0.0, -0.028, 0.014), (0.036, 0.112, 0.042), bevel=0.0045, segs=3, taper_top=0.90)
    # Rear rounded tang flowing into stock wrist
    wb.add_box("Camo_Receiver", (0.0, -0.095, 0.022), (0.022, 0.042, 0.014), bevel=0.003, rot=(0.24, 0.0, 0.0))
    for side in (-1.0, 1.0):
        wb.add_box("Engraved_Plates", (side * 0.0185, -0.026, 0.013), (0.0024, 0.074, 0.028), bevel=0.0012, segs=2)
        # Brass break-action hinge trunnion pin
        wb.add_cyl_axis("Brass_Accents", (side * 0.018, 0.012, 0.004), (side * 0.021, 0.012, 0.004), 0.0052, segs=16)

    # Contoured European Walnut Buttstock
    stock_pts = [
        (-0.258, 0.006),
        (-0.155, 0.016),
        (-0.112, 0.018),
        (-0.078, 0.024),
        (-0.078, -0.008),
        (-0.104, -0.038),
        (-0.132, -0.034),
        (-0.258, -0.098),
    ]
    wb.add_profile_x("Wood_Stock", stock_pts, width_x=0.038, bevel=0.006, segs=3, taper_top=0.82)
    # Rubber recoil pad at butt
    wb.add_box("Controls_Hardware", (0.0, -0.262, -0.046), (0.034, 0.012, 0.104), bevel=0.003)

    # Contoured Walnut Schnabel Forend hugging the lower barrel
    forend_pts = [
        (0.022, 0.014),
        (0.245, 0.011),
        (0.258, -0.005),
        (0.235, -0.016),
        (0.022, -0.016),
    ]
    wb.add_profile_x("Wood_Stock", forend_pts, width_x=0.036, bevel=0.0055, segs=3, taper_bot=0.78)

    # Top break-action opening lever + tang safety + trigger guard + brass trigger
    wb.add_cyl_axis("Controls_Hardware", (0.0, -0.066, 0.034), (0.0, -0.066, 0.043), 0.0048, segs=14)
    wb.add_box("Controls_Hardware", (0.004, -0.084, 0.041), (0.008, 0.036, 0.005), bevel=0.0014, rot=(0.06, 0.0, -0.18))
    wb.add_trigger_guard("Controls_Hardware", -0.088, -0.034, -0.006, -0.038, width=0.0042)
    wb.add_box("Brass_Accents", (0.0, -0.062, -0.020), (0.0038, 0.006, 0.018), bevel=0.0008, rot=(-0.2, 0.0, 0.0))

    # Gleaming Brass Bead Front Sight on the ventilated rib!
    wb.add_cyl_axis("Brass_Accents", (0.0, 0.508, 0.0445), (0.0, 0.508, 0.0475), 0.0014, segs=10)
    wb.add_sphere("Brass_Accents", (0.0, 0.508, 0.0486), 0.0024, segs=14, rings=10)

    wb.add_empty("MuzzlePoint", (0.0, 0.520, 0.020))
    return wb.finalize_and_export(os.path.join(OUTPUT_DIR, "olympia.glb"))


def build_mp40():
    """4. Iconic WW2 MP40 Submachine Gun (~0.60m length, Y: -0.16 to +0.44, sight line Z = 0.046)."""
    wb = WeaponBuilder("mp40", uv_scale=4.8)
    wb.register_group("Camo_Receiver", "parkerized")
    wb.register_group("Camo_Barrel", "blued_steel")
    wb.register_group("Bakelite_Handguard", "bakelite")
    wb.register_group("Magazine", "parkerized")
    wb.register_group("Controls_Hardware", "blued_steel")
    wb.register_group("Iron_Sights", "parkerized")
    wb.register_group("Barrel_Bore", "bore_dark")

    # Iconic tubular stamped steel upper receiver (Y: -0.105 to +0.180, r=0.018)
    wb.add_cyl_y("Camo_Receiver", -0.105, 0.180, 0.0182, z=0.022, segs=26)
    # Rear rounded receiver end-cap
    wb.add_sphere("Camo_Receiver", (0.0, -0.105, 0.022), 0.0180, segs=20, rings=12, scale=(1.0, 0.55, 1.0))
    # Longitudinal receiver stamp ribs
    for ang_deg in (-35, 35, 145, 215):
        ang = math.radians(ang_deg)
        wb.add_cyl_y(
            "Camo_Receiver", -0.090, 0.145, 0.0022,
            x=math.cos(ang) * 0.0180, z=0.022 + math.sin(ang) * 0.0180, segs=8
        )
    # Vertical front magazine housing well
    wb.add_box("Camo_Receiver", (0.0, 0.156, -0.012), (0.032, 0.048, 0.056), bevel=0.0025, segs=2)
    wb.add_cyl_axis("Controls_Hardware", (-0.016, 0.156, -0.022), (-0.022, 0.156, -0.022), 0.0055, segs=12)

    # Ribbed MP40 barrel nut (Y: 0.180 to 0.220) + exposed slim barrel (to +0.440)
    nut_profile = [(0.178, 0.0155)]
    for i in range(5):
        ny = 0.182 + i * 0.0075
        nut_profile.extend([(ny, 0.0165), (ny + 0.0038, 0.0165), (ny + 0.0042, 0.0138), (ny + 0.0070, 0.0138)])
    nut_profile.append((0.220, 0.0145))
    wb.add_lathe_y("Camo_Barrel", nut_profile, z=0.022, segs=24)

    wb.add_cyl_y(
        "Camo_Barrel", 0.218, 0.440, 0.0096, 0.0088, z=0.022, segs=24,
        hollow_r=0.0062, bore_group="Barrel_Bore", bore_depth=0.035
    )
    # Threaded muzzle nut
    wb.add_cyl_y("Camo_Barrel", 0.422, 0.438, 0.0105, z=0.022, segs=18)
    # Iconic MP40 under-barrel resting bar & front hook
    wb.add_box("Camo_Barrel", (0.0, 0.305, 0.008), (0.007, 0.185, 0.008), bevel=0.0012)
    wb.add_profile_x(
        "Camo_Barrel",
        [(0.382, 0.014), (0.402, 0.014), (0.404, -0.010), (0.394, -0.012), (0.390, 0.004), (0.382, 0.004)],
        width_x=0.008,
        bevel=0.0012,
    )

    # Reddish-brown Bakelite lower receiver handguard shroud & ribbed pistol grip
    wb.add_box("Bakelite_Handguard", (0.0, 0.042, 0.003), (0.037, 0.186, 0.028), bevel=0.0045, segs=3, taper_bot=0.84)
    # Pistol grip
    wb.add_profile_x(
        "Bakelite_Handguard",
        [(-0.095, -0.004), (-0.052, -0.004), (-0.072, -0.104), (-0.112, -0.098)],
        width_x=0.028,
        bevel=0.0035,
        segs=2,
    )
    # Rear lower trigger frame
    wb.add_box("Camo_Receiver", (0.0, -0.055, -0.004), (0.030, 0.096, 0.022), bevel=0.0025)

    # Long straight vertical 32-round stick magazine (dropping to Z = -0.225!)
    wb.add_box("Magazine", (0.0, 0.156, -0.132), (0.022, 0.033, 0.192), bevel=0.0018, segs=2)
    wb.add_box("Magazine", (0.0, 0.156, -0.228), (0.025, 0.037, 0.007), bevel=0.0012)
    # Magazine side stiffening ribs
    for side in (-1.0, 1.0):
        wb.add_box("Magazine", (side * 0.0112, 0.156, -0.135), (0.0018, 0.008, 0.165), bevel=0.0005, segs=1)

    # Folded Understock Struts (twin struts sweeping along lower flanks + rear hinge & folded buttplate)
    wb.add_cyl_axis("Controls_Hardware", (-0.022, -0.105, 0.004), (0.022, -0.105, 0.004), 0.009, segs=16)
    for side in (-1.0, 1.0):
        wb.add_tube_path(
            "Controls_Hardware",
            [
                (side * 0.022, -0.105, 0.004),
                (side * 0.026, -0.152, -0.006),
                (side * 0.023, -0.152, -0.024),
                (side * 0.023, -0.095, -0.018),
                (side * 0.023, 0.075, -0.022),
            ],
            radius=0.0046,
            segs=10,
        )
    # Folded U-shaped buttplate tucked beneath handguard
    wb.add_tube_path(
        "Controls_Hardware",
        [(-0.023, 0.075, -0.022), (-0.018, 0.105, -0.024), (0.0, 0.112, -0.024), (0.018, 0.105, -0.024), (0.023, 0.075, -0.022)],
        radius=0.0052,
        segs=10,
    )

    # Left-side hooked bolt charging handle + trigger guard
    wb.add_tube_path(
        "Controls_Hardware",
        [(-0.016, 0.030, 0.024), (-0.034, 0.028, 0.024), (-0.036, 0.024, 0.015)],
        radius=0.0044,
        segs=10,
    )
    wb.add_trigger_guard("Controls_Hardware", -0.056, -0.008, -0.012, -0.044, width=0.004)

    # Rear Flip-Leaf Notch Sight & Iconic Circular Hooded Front Sight (Sight line Z = 0.046)
    wb.add_box("Iron_Sights", (0.0, -0.078, 0.040), (0.016, 0.014, 0.008), bevel=0.001)
    for side in (-1.0, 1.0):
        wb.add_box("Iron_Sights", (side * 0.0048, -0.078, 0.0455), (0.0050, 0.004, 0.007), bevel=0.0005, segs=1)
    # Front hooded sight ring
    wb.add_box("Iron_Sights", (0.0, 0.410, 0.034), (0.013, 0.018, 0.012), bevel=0.0012)
    wb.add_torus_y("Iron_Sights", y=0.410, z=0.046, major_r=0.0092, minor_r=0.0019, segs_maj=24, segs_min=8)
    wb.add_box("Iron_Sights", (0.0, 0.410, 0.0425), (0.0020, 0.005, 0.009), bevel=0.0004, segs=1)

    wb.add_empty("MuzzlePoint", (0.0, 0.440, 0.022))
    return wb.finalize_and_export(os.path.join(OUTPUT_DIR, "mp40.glb"))


def build_stakeout():
    """5. Pump-Action Trench Shotgun (~0.74m length, Y: -0.24 to +0.50, sight line Z = 0.046)."""
    wb = WeaponBuilder("stakeout", uv_scale=4.5)
    wb.register_group("Camo_Receiver", "parkerized")
    wb.register_group("Camo_Barrel", "parkerized")
    wb.register_group("Barrel_HeatShield", "blued_steel")
    wb.register_group("Magazine_Tube", "parkerized")
    wb.register_group("Wood_Pump", "walnut")
    wb.register_group("Wood_Stock", "walnut")
    wb.register_group("Controls_Hardware", "machined_steel")
    wb.register_group("Iron_Sights", "parkerized")
    wb.register_group("Sight_Dots", "sight_white")
    wb.register_group("Barrel_Bore", "bore_dark")

    # Matte steel shotgun receiver
    wb.add_box("Camo_Receiver", (0.0, -0.005, 0.014), (0.037, 0.178, 0.046), bevel=0.0040, segs=3, taper_top=0.92)
    # Bright steel bolt face recessed in right-side ejection port
    wb.add_box("Controls_Hardware", (0.0165, 0.022, 0.022), (0.006, 0.062, 0.016), bevel=0.0012)

    # Heavy matte shotgun barrel (Z = 0.026, Y: 0.080 to 0.500)
    wb.add_cyl_y(
        "Camo_Barrel", 0.080, 0.500, 0.0118, 0.0112, z=0.026, segs=26,
        hollow_r=0.0092, bore_group="Barrel_Bore", bore_depth=0.045
    )

    # Iconic Perforated Barrel Heat Shield wrapping upper barrel (Y: 0.095 to 0.435)
    wb.add_heat_shield_y(
        "Barrel_HeatShield", y0=0.095, y1=0.435, radius=0.0148, thickness=0.0019,
        z=0.026, arc_start_deg=-30.0, arc_end_deg=210.0, ring_count=12, slat_count=8
    )
    # Front heat shield clamp / bayonet lug collar
    wb.add_box("Barrel_HeatShield", (0.0, 0.440, 0.014), (0.028, 0.022, 0.038), bevel=0.002)

    # Full-length under-barrel tubular magazine (Z = 0.001) + knurled cap
    wb.add_cyl_y("Magazine_Tube", 0.080, 0.462, 0.0106, z=0.001, segs=22)
    wb.add_lathe_y(
        "Magazine_Tube",
        [(0.456, 0.0116), (0.464, 0.0124), (0.474, 0.0124), (0.478, 0.0100)],
        z=0.001, segs=20
    )

    # Ribbed Wooden Corncob Pump Forend (Y: 0.165 to 0.345, Z = 0.001)
    pump_prof = [(0.165, 0.0145), (0.172, 0.0205)]
    n_ribs = 11
    for i in range(n_ribs):
        ry0 = 0.175 + i * 0.0148
        pump_prof.extend([
            (ry0, 0.0212),
            (ry0 + 0.0075, 0.0212),
            (ry0 + 0.0095, 0.0182),
            (ry0 + 0.0135, 0.0182),
        ])
    pump_prof.extend([(0.340, 0.0205), (0.348, 0.0145)])
    wb.add_lathe_y("Wood_Pump", pump_prof, z=0.001, segs=26)

    # Twin steel action slide bars connecting pump to receiver
    for side in (-1.0, 1.0):
        wb.add_box("Controls_Hardware", (side * 0.013, 0.130, 0.005), (0.0032, 0.100, 0.006), bevel=0.0006, segs=1)

    # Walnut combat shotgun buttstock + rubber recoil pad
    stock_pts = [
        (-0.238, 0.008),
        (-0.145, 0.016),
        (-0.092, 0.024),
        (-0.092, -0.008),
        (-0.115, -0.042),
        (-0.142, -0.036),
        (-0.238, -0.096),
    ]
    wb.add_profile_x("Wood_Stock", stock_pts, width_x=0.038, bevel=0.0055, segs=3, taper_top=0.84)
    wb.add_box("Controls_Hardware", (0.0, -0.242, -0.044), (0.034, 0.012, 0.104), bevel=0.003)

    wb.add_trigger_guard("Controls_Hardware", -0.088, -0.032, -0.008, -0.040, width=0.0045)

    # Ghost-Ring Rear Aperture Sight & Protected High-Vis Front Post (Sight line Z = 0.046)
    wb.add_box("Iron_Sights", (0.0, -0.068, 0.039), (0.020, 0.018, 0.006), bevel=0.001)
    wb.add_torus_y("Iron_Sights", y=-0.068, z=0.046, major_r=0.0072, minor_r=0.0019, segs_maj=24, segs_min=8)
    for side in (-1.0, 1.0):
        wb.add_box("Iron_Sights", (side * 0.0095, -0.068, 0.045), (0.0024, 0.012, 0.014), bevel=0.0005, segs=1)
        wb.add_box("Iron_Sights", (side * 0.0065, 0.484, 0.043), (0.0022, 0.014, 0.014), bevel=0.0005, segs=1)
    wb.add_box("Iron_Sights", (0.0, 0.484, 0.038), (0.015, 0.016, 0.006), bevel=0.001)
    wb.add_box("Iron_Sights", (0.0, 0.484, 0.043), (0.0024, 0.006, 0.009), bevel=0.0004, segs=1)
    wb.add_sphere("Sight_Dots", (0.0, 0.481, 0.0462), 0.0016, segs=10, rings=8)

    wb.add_empty("MuzzlePoint", (0.0, 0.500, 0.026))
    return wb.finalize_and_export(os.path.join(OUTPUT_DIR, "stakeout.glb"))


def build_ak74u():
    """6. Compact Kalashnikov AKS-74U Carbine (~0.58m length, Y: -0.20 to +0.38, sight line Z = 0.046)."""
    wb = WeaponBuilder("ak74u", uv_scale=4.8)
    wb.register_group("Camo_Receiver", "parkerized")
    wb.register_group("Camo_Barrel", "blued_steel")
    wb.register_group("Wood_Handguard", "ak_wood")
    wb.register_group("Magazine", "bakelite")
    wb.register_group("Polymer_Grip", "bakelite")
    wb.register_group("Controls_Hardware", "parkerized")
    wb.register_group("Iron_Sights", "parkerized")
    wb.register_group("Barrel_Bore", "bore_dark")

    # Compact stamped AK receiver + hinged arched dust cover
    wb.add_box("Camo_Receiver", (0.0, 0.000, 0.004), (0.034, 0.190, 0.032), bevel=0.0022, segs=2)
    # Arched hinged AKS-74U dust cover
    wb.add_cyl_y("Camo_Receiver", -0.092, 0.075, 0.0168, x=0.0, z=0.020, segs=22, scale_z=1.08)
    # Hinged front trunnion pivot block
    wb.add_box("Camo_Receiver", (0.0, 0.082, 0.026), (0.032, 0.032, 0.022), bevel=0.002)

    # Iconic chunky Soviet laminated lower & upper wood handguards (Y: 0.096 to 0.238)
    wb.add_box("Wood_Handguard", (0.0, 0.166, 0.006), (0.040, 0.138, 0.026), bevel=0.0055, segs=3, taper_bot=0.78)
    # Palm swell side ridges on lower handguard
    for side in (-1.0, 1.0):
        wb.add_box("Wood_Handguard", (side * 0.0195, 0.166, 0.005), (0.005, 0.092, 0.012), bevel=0.0022, segs=2)
    # Upper curved wood gas-tube handguard
    wb.add_cyl_y("Wood_Handguard", 0.100, 0.232, 0.0155, x=0.0, z=0.028, segs=20, scale_x=0.92, scale_z=0.72)
    # Front handguard retainer band
    wb.add_box("Camo_Barrel", (0.0, 0.240, 0.018), (0.032, 0.012, 0.034), bevel=0.0018)

    # Short barrel + combined front gas-block / sight tower + iconic Conical Krinkov Muzzle Booster!
    wb.add_cyl_y("Camo_Barrel", 0.095, 0.295, 0.0092, z=0.018, segs=22)
    wb.add_cyl_y("Camo_Barrel", 0.095, 0.270, 0.0072, z=0.032, segs=16)  # Gas tube
    # Combined angled Krinkov front gas block / sight base
    wb.add_profile_x(
        "Camo_Barrel",
        [(0.248, 0.010), (0.295, 0.010), (0.295, 0.039), (0.268, 0.039)],
        width_x=0.018,
        bevel=0.0018,
    )
    # Conical Krinkov Muzzle Booster (Y: 0.295 to 0.380 — signature AKS-74U silhouette!)
    wb.add_lathe_y(
        "Camo_Barrel",
        [
            (0.295, 0.0115),
            (0.300, 0.0148),
            (0.342, 0.0148),
            (0.346, 0.0126),
            (0.354, 0.0132),
            (0.380, 0.0178),  # Conical flare!
            (0.380, 0.0145),
            (0.352, 0.0090),
        ],
        z=0.018,
        segs=26,
        cap_start=True,
        cap_end=False,
    )
    wb.add_cyl_y("Barrel_Bore", 0.340, 0.355, 0.0086, z=0.018, segs=16)

    # Distinctive Curved Orange-Brown Bakelite Banana Magazine!
    wb.add_curved_mag(
        "Magazine", top_y=0.055, top_z=-0.008, depth_y=0.056, width_x=0.025,
        length=0.175, curve_rad=0.44, tilt_start=0.16, segs=9, add_ribs=False, floorplate=True
    )

    # Ribbed bakelite AK pistol grip
    wb.add_profile_x(
        "Polymer_Grip",
        [(-0.088, -0.010), (-0.048, -0.010), (-0.072, -0.104), (-0.108, -0.096)],
        width_x=0.026,
        bevel=0.0035,
        segs=2,
    )

    # Iconic AKS-74U Skeletal Triangular Folding Steel Stock (Y: -0.200 to -0.095)
    wb.add_tube_path("Controls_Hardware", [(0.0, -0.095, 0.014), (0.0, -0.198, 0.012)], radius=0.0058, segs=10)
    wb.add_tube_path("Controls_Hardware", [(0.0, -0.095, -0.010), (0.0, -0.198, -0.072)], radius=0.0054, segs=10)
    wb.add_box("Controls_Hardware", (0.0, -0.200, -0.030), (0.024, 0.010, 0.094), bevel=0.0022)
    # Right-side AK upturned charging handle & stamped safety selector lever
    wb.add_tube_path("Controls_Hardware", [(0.016, 0.022, 0.014), (0.030, 0.022, 0.015), (0.033, 0.022, 0.024)], radius=0.0040, segs=10)
    wb.add_box("Controls_Hardware", (0.0185, -0.018, 0.008), (0.003, 0.085, 0.009), bevel=0.0006, rot=(-0.12, 0.0, 0.0))
    wb.add_trigger_guard("Controls_Hardware", -0.046, 0.008, -0.010, -0.040, width=0.004)

    # Raised Rear Sight Block (hinged over dust cover) & Hooded Front Ears (Sight line Z = 0.046)
    wb.add_box("Iron_Sights", (0.0, 0.076, 0.041), (0.018, 0.020, 0.010), bevel=0.001)
    for side in (-1.0, 1.0):
        wb.add_box("Iron_Sights", (side * 0.0058, 0.076, 0.0465), (0.0045, 0.016, 0.008), bevel=0.0006, segs=1)
        wb.add_box("Iron_Sights", (side * 0.0072, 0.282, 0.045), (0.0024, 0.016, 0.014), bevel=0.0005, segs=1)
    wb.add_box("Iron_Sights", (0.0, 0.282, 0.043), (0.0022, 0.005, 0.009), bevel=0.0004, segs=1)

    wb.add_empty("MuzzlePoint", (0.0, 0.380, 0.018))
    return wb.finalize_and_export(os.path.join(OUTPUT_DIR, "ak74u.glb"))


def build_stg44():
    """7. Iconic Sturmgewehr 44 (~0.76m length, Y: -0.25 to +0.51, sight line Z = 0.048)."""
    wb = WeaponBuilder("stg44", uv_scale=4.5)
    wb.register_group("Camo_Receiver", "parkerized")
    wb.register_group("Camo_Shroud", "blued_steel")
    wb.register_group("Camo_Barrel", "blued_steel")
    wb.register_group("Wood_Stock", "walnut")
    wb.register_group("Magazine", "parkerized")
    wb.register_group("Controls_Hardware", "parkerized")
    wb.register_group("Iron_Sights", "parkerized")
    wb.register_group("Barrel_Bore", "bore_dark")

    # Iconic Stepped Stamped Steel STG-44 Receiver
    # Upper bolt carrier housing
    wb.add_box("Camo_Receiver", (0.0, 0.025, 0.025), (0.034, 0.240, 0.026), bevel=0.0028, segs=2, taper_top=0.88)
    # Lower trigger group housing (steps cleanly under upper)
    wb.add_box("Camo_Receiver", (0.0, -0.025, 0.001), (0.030, 0.140, 0.026), bevel=0.0024)
    # Forward magazine well housing
    wb.add_box("Camo_Receiver", (0.0, 0.098, -0.008), (0.031, 0.068, 0.044), bevel=0.0022, rot=(0.14, 0.0, 0.0))

    # Perforated Stamped-Steel Front Handguard Shroud (Y: 0.145 to 0.345)
    wb.add_box("Camo_Shroud", (0.0, 0.245, 0.017), (0.032, 0.200, 0.030), bevel=0.0040, segs=3, taper_top=0.82, taper_front_x=0.84, taper_front_z=0.88)
    # Side ventilation hole rows along the shroud
    for side in (-1.0, 1.0):
        for i in range(6):
            vy = 0.168 + i * 0.029
            wb.add_cyl_axis("Barrel_Bore", (side * 0.0135, vy, 0.020), (side * 0.0162, vy, 0.020), 0.0044, segs=12)
            wb.add_cyl_axis("Barrel_Bore", (side * 0.0128, vy + 0.014, 0.009), (side * 0.0155, vy + 0.014, 0.009), 0.0034, segs=10)

    # Exposed Military Barrel + Elevated Angled Gas Tube (unmistakable STG-44 profile!)
    wb.add_cyl_y(
        "Camo_Barrel", 0.335, 0.510, 0.0098, 0.0086, z=0.015, segs=24,
        hollow_r=0.0062, bore_group="Barrel_Bore", bore_depth=0.035
    )
    # Threaded muzzle nut
    wb.add_cyl_y("Camo_Barrel", 0.494, 0.508, 0.0106, z=0.015, segs=18)
    # Elevated gas tube above barrel + angled front gas block
    wb.add_cyl_y("Camo_Barrel", 0.145, 0.395, 0.0078, z=0.033, segs=18)
    wb.add_profile_x(
        "Camo_Barrel",
        [(0.375, 0.010), (0.402, 0.010), (0.402, 0.037), (0.388, 0.037)],
        width_x=0.016,
        bevel=0.0018,
    )

    # Long, Steeply Curved Iconic STG-44 30-Round Banana Magazine!
    wb.add_curved_mag(
        "Magazine", top_y=0.098, top_z=-0.022, depth_y=0.056, width_x=0.024,
        length=0.205, curve_rad=0.52, tilt_start=0.14, segs=10, add_ribs=True, floorplate=True
    )

    # Solid Straight-Comb Wooden STG-44 Buttstock + Wood Pistol Grip Scales
    stock_pts = [
        (-0.248, 0.024),
        (-0.092, 0.032),
        (-0.092, 0.002),
        (-0.248, -0.072),
    ]
    wb.add_profile_x("Wood_Stock", stock_pts, width_x=0.034, bevel=0.0045, segs=3, taper_top=0.86)
    wb.add_box("Controls_Hardware", (0.0, -0.251, -0.024), (0.032, 0.008, 0.098), bevel=0.002)
    # Pistol grip
    wb.add_profile_x(
        "Wood_Stock",
        [(-0.082, -0.008), (-0.044, -0.008), (-0.068, -0.105), (-0.104, -0.097)],
        width_x=0.027,
        bevel=0.0032,
        segs=2,
    )

    # Left-side charging handle, trigger guard, side dust flap
    wb.add_cyl_axis("Controls_Hardware", (-0.016, 0.092, 0.031), (-0.034, 0.092, 0.031), 0.0042, segs=12)
    wb.add_box("Controls_Hardware", (0.0175, 0.032, 0.025), (0.003, 0.056, 0.014), bevel=0.0008)
    wb.add_trigger_guard("Controls_Hardware", -0.045, 0.012, -0.010, -0.042, width=0.0042)

    # Tangent Rear Sight & Iconic Tall Angled Hooded Front Sight Post (Sight line Z = 0.048)
    wb.add_box("Iron_Sights", (0.0, 0.095, 0.042), (0.017, 0.036, 0.009), bevel=0.001)
    for side in (-1.0, 1.0):
        wb.add_box("Iron_Sights", (side * 0.0052, 0.082, 0.048), (0.0048, 0.006, 0.008), bevel=0.0005, segs=1)
    # Forward-angled hooded front sight tower
    wb.add_profile_x(
        "Iron_Sights",
        [(0.432, 0.018), (0.456, 0.018), (0.464, 0.040), (0.448, 0.040)],
        width_x=0.012,
        bevel=0.0012,
    )
    wb.add_torus_y("Iron_Sights", y=0.456, z=0.048, major_r=0.0090, minor_r=0.0018, segs_maj=24, segs_min=8)
    wb.add_box("Iron_Sights", (0.0, 0.456, 0.0445), (0.0020, 0.005, 0.009), bevel=0.0004, segs=1)

    wb.add_empty("MuzzlePoint", (0.0, 0.510, 0.015))
    return wb.finalize_and_export(os.path.join(OUTPUT_DIR, "stg44.glb"))


def build_rpk():
    """8. Heavy Squad LMG RPK with 75-Round Drum Mag & Bipod (~0.90m length, Y: -0.26 to +0.64)."""
    wb = WeaponBuilder("rpk", uv_scale=4.2)
    wb.register_group("Camo_Receiver", "parkerized")
    wb.register_group("Camo_Barrel", "blued_steel")
    wb.register_group("Drum_Magazine", "parkerized")
    wb.register_group("Wood_Stock", "ak_wood")
    wb.register_group("Bipod_Hardware", "blued_steel")
    wb.register_group("Controls_Hardware", "parkerized")
    wb.register_group("Iron_Sights", "parkerized")
    wb.register_group("Barrel_Bore", "bore_dark")

    # Heavy bulged-trunnion LMG receiver + ribbed dust cover
    wb.add_box("Camo_Receiver", (0.0, 0.012, 0.005), (0.039, 0.214, 0.034), bevel=0.0024, segs=2)
    wb.add_box("Camo_Receiver", (0.0, 0.095, 0.008), (0.044, 0.044, 0.032), bevel=0.0024)  # Bulged RPK trunnion!
    wb.add_cyl_y("Camo_Receiver", -0.092, 0.088, 0.0185, z=0.022, segs=22, scale_z=1.02)
    for ry in (-0.060, -0.020, 0.020, 0.055):
        wb.add_torus_y("Camo_Receiver", y=ry, z=0.022, major_r=0.0182, minor_r=0.0018, segs_maj=18, segs_min=6, arc_start=0.1, arc_end=math.pi - 0.1)

    # Heavy LMG Barrel with Machined Cooling Ribs + Gas System + Heavy Flash Hider
    wb.add_cyl_y("Camo_Barrel", 0.115, 0.265, 0.0135, z=0.020, segs=24)
    # Cooling ribs section (Y: 0.265 to 0.355)
    rib_prof = [(0.265, 0.0125)]
    for i in range(9):
        ry = 0.268 + i * 0.0095
        rib_prof.extend([(ry, 0.0165), (ry + 0.0042, 0.0165), (ry + 0.0050, 0.0122), (ry + 0.0088, 0.0122)])
    rib_prof.extend([(0.356, 0.0118), (0.590, 0.0108)])
    wb.add_lathe_y("Camo_Barrel", rib_prof, z=0.020, segs=24)
    # Heavy slotted LMG flash hider (Y: 0.590 to 0.640)
    wb.add_cyl_y(
        "Camo_Barrel", 0.588, 0.640, 0.0132, 0.0132, z=0.020, segs=24,
        hollow_r=0.0085, bore_group="Barrel_Bore", bore_depth=0.045
    )
    # Long gas tube & angled gas block
    wb.add_cyl_y("Camo_Barrel", 0.115, 0.415, 0.0082, z=0.036, segs=18)
    wb.add_profile_x(
        "Camo_Barrel",
        [(0.395, 0.014), (0.422, 0.014), (0.422, 0.042), (0.405, 0.042)],
        width_x=0.018,
        bevel=0.0016,
    )

    # MASSIVE Iconic 75-Round Cylindrical RPK Drum Magazine Underneath!
    # Feed tower neck connecting receiver to drum
    wb.add_box("Drum_Magazine", (0.0, 0.062, -0.028), (0.028, 0.056, 0.042), bevel=0.002)
    # Huge cylindrical drum body (axial along Y, centered Z = -0.105, radius = 0.075m!)
    wb.add_lathe_y(
        "Drum_Magazine",
        [
            (0.020, 0.070),
            (0.024, 0.076),
            (0.092, 0.076),
            (0.096, 0.070),
        ],
        x=0.0, z=-0.106, segs=32
    )
    # Drum raised front/back concentric reinforcement rings & central winding key
    for fy in (0.019, 0.097):
        wb.add_torus_y("Drum_Magazine", y=fy, z=-0.106, major_r=0.052, minor_r=0.0032, segs_maj=28, segs_min=8)
        wb.add_torus_y("Drum_Magazine", y=fy, z=-0.106, major_r=0.024, minor_r=0.0030, segs_maj=22, segs_min=8)
    # Front central winding lever bar
    wb.add_box("Controls_Hardware", (0.0, 0.100, -0.106), (0.046, 0.008, 0.012), bevel=0.0015, rot=(0.0, 0.45, 0.0))

    # Iconic Heavy RPK Clubfoot Wooden Buttstock + Chunky Wooden Handguards
    clubfoot_pts = [
        (-0.258, 0.012),
        (-0.095, 0.024),
        (-0.095, -0.006),
        (-0.155, -0.028),
        (-0.175, -0.056),  # Clubfoot lower support grip notch!
        (-0.215, -0.064),
        (-0.258, -0.094),
    ]
    wb.add_profile_x("Wood_Stock", clubfoot_pts, width_x=0.040, bevel=0.0055, segs=3, taper_top=0.84)
    wb.add_box("Controls_Hardware", (0.0, -0.261, -0.041), (0.036, 0.009, 0.108), bevel=0.002)
    # Chunky wooden upper & lower LMG handguards
    wb.add_box("Wood_Stock", (0.0, 0.192, 0.008), (0.042, 0.152, 0.028), bevel=0.0055, segs=3, taper_bot=0.80)
    wb.add_cyl_y("Wood_Stock", 0.122, 0.262, 0.0162, z=0.032, segs=20, scale_x=0.92, scale_z=0.72)
    # Wooden/bakelite pistol grip
    wb.add_profile_x(
        "Wood_Stock",
        [(-0.088, -0.010), (-0.046, -0.010), (-0.070, -0.106), (-0.106, -0.098)],
        width_x=0.028,
        bevel=0.0035,
        segs=2,
    )

    # Folded Heavy Bipod Legs underneath barrel (hinged at Y = 0.555, folded back to Y = 0.290!)
    wb.add_cyl_y("Bipod_Hardware", 0.542, 0.568, 0.0165, z=0.020, segs=18)
    for side in (-1.0, 1.0):
        wb.add_cyl_axis("Bipod_Hardware", (side * 0.012, 0.555, 0.008), (side * 0.020, 0.295, -0.006), 0.0052, segs=12)
        # Stamped bipod ski-foot pad
        wb.add_box("Bipod_Hardware", (side * 0.022, 0.290, -0.008), (0.012, 0.028, 0.018), bevel=0.0018)

    # Side-canted Heavy Carry Handle (mounted right of sights so ADS stays crystal clear!)
    wb.add_tube_path(
        "Bipod_Hardware",
        [
            (0.016, 0.085, 0.026),
            (0.044, 0.092, 0.048),
            (0.044, 0.190, 0.048),
            (0.016, 0.198, 0.026),
        ],
        radius=0.0038,
        segs=10,
    )
    wb.add_cyl_y("Wood_Stock", 0.105, 0.178, 0.0085, x=0.044, z=0.048, segs=16)

    # Charging handle, selector lever, trigger guard
    wb.add_tube_path("Controls_Hardware", [(0.018, 0.032, 0.016), (0.034, 0.032, 0.017), (0.036, 0.032, 0.026)], radius=0.0044, segs=10)
    wb.add_box("Controls_Hardware", (0.0205, -0.016, 0.008), (0.003, 0.092, 0.010), bevel=0.0006, rot=(-0.10, 0.0, 0.0))
    wb.add_trigger_guard("Controls_Hardware", -0.045, 0.012, -0.010, -0.042, width=0.0044)

    # RPK Rear Windage Tangent Sight & Tall Front Sight Tower (Sight line Z = 0.047)
    wb.add_box("Iron_Sights", (0.0, 0.095, 0.041), (0.022, 0.034, 0.010), bevel=0.0012)
    for side in (-1.0, 1.0):
        wb.add_box("Iron_Sights", (side * 0.0062, 0.082, 0.0475), (0.0052, 0.008, 0.008), bevel=0.0005, segs=1)
        wb.add_box("Iron_Sights", (side * 0.0072, 0.575, 0.044), (0.0024, 0.016, 0.018), bevel=0.0005, segs=1)
    wb.add_profile_x("Iron_Sights", [(0.562, 0.020), (0.586, 0.020), (0.584, 0.038), (0.568, 0.038)], width_x=0.014, bevel=0.0012)
    wb.add_box("Iron_Sights", (0.0, 0.575, 0.044), (0.0022, 0.005, 0.010), bevel=0.0004, segs=1)

    wb.add_empty("MuzzlePoint", (0.0, 0.640, 0.020))
    return wb.finalize_and_export(os.path.join(OUTPUT_DIR, "rpk.glb"))


def build_galil():
    """9. Tactical Galil Assault Rifle with Reflex Red-Dot Optic (~0.76m length, Y: -0.24 to +0.52)."""
    wb = WeaponBuilder("galil", uv_scale=4.5)
    wb.register_group("Camo_Receiver", "blued_steel")
    wb.register_group("Camo_Handguard", "parkerized")
    wb.register_group("Camo_Barrel", "blued_steel")
    wb.register_group("Magazine", "parkerized")
    wb.register_group("Polymer_Stock", "polymer_black")
    wb.register_group("Optic_Reflex", "parkerized")
    wb.register_group("Optic_Lens", "lens_reflex")
    wb.register_group("Glow_Reticle", "glow_crimson")
    wb.register_group("Controls_Hardware", "machined_steel")
    wb.register_group("Barrel_Bore", "bore_dark")

    # Milled Tactical Steel Receiver with crisp machined flanks + full top Picatinny rail
    wb.add_box("Camo_Receiver", (0.0, 0.010, 0.012), (0.036, 0.212, 0.044), bevel=0.0026, segs=2, taper_top=0.92)
    # Machined lightning relief pockets along flanks
    for side in (-1.0, 1.0):
        wb.add_box("Camo_Receiver", (side * 0.0185, 0.010, 0.020), (0.0022, 0.145, 0.010), bevel=0.0008, segs=1)
    wb.add_picatinny_rail("Camo_Receiver", -0.088, 0.318, z_base=0.034, width=0.021, height=0.006, pitch=0.011)

    # Ventilated Tactical Quad-Rail Handguard (Y: 0.116 to 0.324)
    wb.add_box("Camo_Handguard", (0.0, 0.220, 0.014), (0.042, 0.208, 0.040), bevel=0.0050, segs=2)
    # Ventilation cooling slots on both sides
    for side in (-1.0, 1.0):
        for i in range(5):
            vy = 0.142 + i * 0.036
            wb.add_box("Barrel_Bore", (side * 0.020, vy, 0.016), (0.004, 0.022, 0.010), bevel=0.001, segs=1)
        # Side tactical rails
        wb.add_box("Camo_Handguard", (side * 0.0235, 0.220, 0.014), (0.005, 0.186, 0.014), bevel=0.001, segs=1)
    # Bottom tactical rail + sleek angled tactical foregrip (AFG)
    wb.add_box("Camo_Handguard", (0.0, 0.220, -0.008), (0.020, 0.186, 0.006), bevel=0.001)
    wb.add_profile_x(
        "Polymer_Stock",
        [(0.165, -0.010), (0.270, -0.010), (0.262, -0.024), (0.215, -0.036), (0.188, -0.032), (0.165, -0.020)],
        width_x=0.024,
        bevel=0.0040,
        segs=3,
    )

    # Heavy Tactical Barrel + Gas Block + Birdcage Flash Hider (Y: 0.324 to 0.520)
    wb.add_cyl_y("Camo_Barrel", 0.320, 0.472, 0.0100, 0.0094, z=0.019, segs=24)
    wb.add_box("Camo_Barrel", (0.0, 0.348, 0.024), (0.020, 0.030, 0.028), bevel=0.002)
    # Tactical birdcage flash hider
    wb.add_cyl_y(
        "Camo_Barrel", 0.470, 0.520, 0.0120, 0.0116, z=0.019, segs=22,
        hollow_r=0.0076, bore_group="Barrel_Bore", bore_depth=0.042
    )
    for k in range(5):
        ang = (k / 5.0) * math.tau
        wb.add_box(
            "Barrel_Bore",
            (math.cos(ang) * 0.0112, 0.496, 0.019 + math.sin(ang) * 0.0112),
            (0.003, 0.024, 0.003),
            bevel=0.0004,
            segs=1,
        )

    # Curved 35-round tactical rifle magazine
    wb.add_curved_mag(
        "Magazine", top_y=0.056, top_z=-0.010, depth_y=0.058, width_x=0.025,
        length=0.175, curve_rad=0.38, tilt_start=0.14, segs=9, add_ribs=True, floorplate=True
    )

    # Folding Tubular Tactical Skeleton Stock + Cheek Riser + Ergonomic Pistol Grip
    wb.add_tube_path("Polymer_Stock", [(0.0, -0.095, 0.024), (0.0, -0.235, 0.022)], radius=0.0068, segs=12)
    wb.add_tube_path("Polymer_Stock", [(0.0, -0.095, -0.006), (0.0, -0.235, -0.064)], radius=0.0064, segs=12)
    wb.add_box("Polymer_Stock", (0.0, -0.238, -0.020), (0.030, 0.016, 0.098), bevel=0.0035)
    # Cheek riser pad on upper tube
    wb.add_box("Polymer_Stock", (0.0, -0.165, 0.028), (0.026, 0.095, 0.016), bevel=0.004, segs=2)
    # Ergonomic pistol grip
    wb.add_profile_x(
        "Polymer_Stock",
        [(-0.088, -0.010), (-0.044, -0.010), (-0.066, -0.108), (-0.106, -0.100)],
        width_x=0.029,
        bevel=0.004,
        segs=2,
    )

    # Sleek Reflex Red-Dot Optic Frame + Tinted Lens + Glowing Crimson Reticle! (Optic center Z = 0.061)
    wb.add_box("Optic_Reflex", (0.0, 0.005, 0.0445), (0.032, 0.082, 0.009), bevel=0.0016, segs=2)
    # Open arched hood frame (left pillar, right pillar, arched top roof)
    wb.add_box("Optic_Reflex", (-0.0165, 0.024, 0.061), (0.0045, 0.026, 0.028), bevel=0.0012)
    wb.add_box("Optic_Reflex", (0.0165, 0.024, 0.061), (0.0045, 0.026, 0.028), bevel=0.0012)
    wb.add_box("Optic_Reflex", (0.0, 0.024, 0.0755), (0.037, 0.026, 0.0048), bevel=0.0014)
    # Rear projector emitter housing (low so it doesn't obscure window!)
    wb.add_box("Optic_Reflex", (0.0, -0.026, 0.051), (0.022, 0.018, 0.008), bevel=0.0012)
    # Side brightness dial on optic
    wb.add_cyl_axis("Optic_Reflex", (0.016, -0.002, 0.047), (0.022, -0.002, 0.047), 0.0058, segs=14)
    # Tinted anti-reflective reflex glass pane
    wb.add_box("Optic_Lens", (0.0, 0.026, 0.061), (0.0285, 0.0018, 0.0245), bevel=0.0)
    # Glowing Crimson Red-Dot Reticle centered inside the optic window!
    wb.add_sphere("Glow_Reticle", (0.0, 0.024, 0.061), 0.0020, segs=14, rings=10)
    # Ultra-crisp subtle outer ring/ticks around the crimson dot
    wb.add_torus_y("Glow_Reticle", y=0.024, z=0.061, major_r=0.0068, minor_r=0.00055, segs_maj=24, segs_min=6)

    # Signature Upturned Galil Vertical Charging Handle + Controls
    wb.add_tube_path(
        "Controls_Hardware",
        [(0.017, 0.042, 0.020), (0.028, 0.042, 0.022), (0.028, 0.042, 0.044)],
        radius=0.0042,
        segs=10,
    )
    wb.add_trigger_guard("Controls_Hardware", -0.044, 0.014, -0.010, -0.042, width=0.0044)
    # Low-profile backup front iron sight tower
    wb.add_box("Camo_Barrel", (0.0, 0.348, 0.040), (0.012, 0.012, 0.014), bevel=0.001)

    wb.add_empty("MuzzlePoint", (0.0, 0.520, 0.019))
    return wb.finalize_and_export(os.path.join(OUTPUT_DIR, "galil.glb"))


def build_l96a1():
    """10. Precision Bolt-Action Sniper Rifle L96A1 (~0.94m length, Y: -0.28 to +0.66, scope Z = 0.074)."""
    wb = WeaponBuilder("l96a1", uv_scale=4.2)
    wb.register_group("Camo_Chassis", "olive_drab")
    wb.register_group("Camo_Barrel", "parkerized")
    wb.register_group("Optic_Scope", "parkerized")
    wb.register_group("Optic_Lens", "lens_scope")
    wb.register_group("Controls_Hardware", "machined_steel")
    wb.register_group("Polymer_Pads", "rubber_grip")
    wb.register_group("Barrel_Bore", "bore_dark")

    # Iconic British Accuracy International Olive-Drab Thumbhole Chassis Stock!
    # Built from 4 clean interlocking segments creating a REAL open thumbhole cutout!
    # 1. Forend & receiver chassis body (Y: -0.090 to +0.315)
    wb.add_profile_x(
        "Camo_Chassis",
        [
            (-0.092, 0.020),
            (0.305, 0.018),
            (0.318, -0.008),
            (0.285, -0.022),
            (-0.048, -0.022),
            (-0.092, -0.016),
        ],
        width_x=0.044,
        bevel=0.0040,
        segs=3,
        taper_bot=0.88,
    )
    # 2. Angled ergonomic grip bridge (front wall of thumbhole)
    wb.add_profile_x(
        "Camo_Chassis",
        [(-0.090, -0.008), (-0.052, -0.014), (-0.078, -0.088), (-0.114, -0.082)],
        width_x=0.036,
        bevel=0.0045,
        segs=3,
    )
    # 3. Upper comb spine above thumbhole (Y: -0.275 to -0.085)
    wb.add_profile_x(
        "Camo_Chassis",
        [(-0.274, 0.016), (-0.084, 0.018), (-0.084, -0.004), (-0.274, -0.008)],
        width_x=0.038,
        bevel=0.0040,
        segs=2,
    )
    # 4. Rear buttstock spine & lower strut closing bottom of thumbhole!
    wb.add_profile_x(
        "Camo_Chassis",
        [(-0.274, -0.006), (-0.175, -0.006), (-0.168, -0.082), (-0.274, -0.094)],
        width_x=0.038,
        bevel=0.0040,
        segs=2,
    )
    wb.add_profile_x(
        "Camo_Chassis",
        [(-0.180, -0.064), (-0.076, -0.070), (-0.078, -0.090), (-0.185, -0.088)],
        width_x=0.034,
        bevel=0.0038,
        segs=2,
    )
    # Adjustable cheekpiece riser & thick rubber buttpad
    wb.add_box("Polymer_Pads", (0.0, -0.185, 0.025), (0.034, 0.112, 0.016), bevel=0.0045, segs=3)
    wb.add_box("Polymer_Pads", (0.0, -0.279, -0.038), (0.036, 0.016, 0.112), bevel=0.0035)
    # Forend side vent cutouts
    for side in (-1.0, 1.0):
        for i in range(4):
            wb.add_box("Barrel_Bore", (side * 0.021, 0.140 + i * 0.040, 0.002), (0.004, 0.024, 0.010), bevel=0.001, segs=1)

    # Flat-sided Steel Bolt-Action Receiver + Picatinny Rail
    wb.add_box("Camo_Barrel", (0.0, 0.005, 0.025), (0.036, 0.185, 0.028), bevel=0.0022, segs=2)
    wb.add_picatinny_rail("Camo_Barrel", -0.078, 0.092, z_base=0.039, width=0.021, height=0.006, pitch=0.011)

    # Free-Floating Heavy Fluted Sniper Barrel (Y: 0.092 to 0.596, 6 crisp flutes!)
    wb.add_fluted_barrel_y(
        "Camo_Barrel", y0=0.092, y1=0.596, r_outer=0.0132, flute_count=6, flute_depth=0.0024,
        z=0.025, flute_y0=0.145, flute_y1=0.555, bore_group="Barrel_Bore", hollow_r=0.0072
    )

    # Aggressive Multi-Chamber Sniper Muzzle Brake (Y: 0.594 to 0.660)
    wb.add_box("Camo_Barrel", (0.0, 0.627, 0.025), (0.032, 0.066, 0.025), bevel=0.0024, segs=2)
    # Twin side baffle chambers carved visually + hollow crown
    for side in (-1.0, 1.0):
        for by in (0.614, 0.640):
            wb.add_box("Barrel_Bore", (side * 0.0145, by, 0.025), (0.006, 0.016, 0.016), bevel=0.001, segs=1)
    wb.add_cyl_y("Barrel_Bore", 0.625, 0.6605, 0.0074, z=0.025, segs=16)

    # Large Rail-Mounted Telescopic Sniper Scope (centered Z = 0.075, Y: -0.090 to +0.285!)
    scope_prof = [
        (-0.090, 0.0225),   # Ocular eyepiece bell
        (-0.084, 0.0235),
        (-0.025, 0.0235),
        (-0.012, 0.0195),   # Magnification zoom ring
        (0.005, 0.0195),
        (0.010, 0.0158),    # 30mm main tube
        (0.155, 0.0158),
        (0.195, 0.0275),    # Flared 56mm objective bell!
        (0.285, 0.0285),    # Sunshade tip
        (0.285, 0.0250),    # Recessed front lip
        (0.258, 0.0245),
    ]
    wb.add_lathe_y("Optic_Scope", scope_prof, z=0.075, segs=30, cap_start=False, cap_end=False)
    # Recessed ocular rear rim
    wb.add_lathe_y("Optic_Scope", [(-0.090, 0.0225), (-0.090, 0.0190), (-0.072, 0.0185)], z=0.075, segs=26, cap_start=False, cap_end=False)
    # Twin tactical scope mounting rings
    for ry in (0.016, 0.088):
        wb.add_box("Optic_Scope", (0.0, ry, 0.056), (0.024, 0.022, 0.024), bevel=0.002)
        wb.add_cyl_y("Optic_Scope", ry - 0.011, ry + 0.011, 0.0198, z=0.075, segs=22)
    # Tactical Elevation (top), Windage (right), and Parallax (left) turrets!
    wb.add_cyl_axis("Optic_Scope", (0.0, 0.052, 0.088), (0.0, 0.052, 0.106), 0.0095, segs=18)
    wb.add_cyl_axis("Optic_Scope", (0.013, 0.052, 0.075), (0.029, 0.052, 0.075), 0.0085, segs=18)
    wb.add_cyl_axis("Optic_Scope", (-0.013, 0.052, 0.075), (-0.027, 0.052, 0.075), 0.0085, segs=18)
    # Glossy anti-reflective tinted sniper scope lenses (front & rear)!
    wb.add_cyl_y("Optic_Lens", 0.255, 0.260, 0.0245, z=0.075, segs=26)
    wb.add_cyl_y("Optic_Lens", -0.076, -0.071, 0.0188, z=0.075, segs=24)

    # Polished Steel Bolt Body + Swept Bolt Handle & Oversized Round Tactical Knob!
    wb.add_cyl_y("Controls_Hardware", -0.068, 0.055, 0.0105, x=0.006, z=0.026, segs=18)
    wb.add_tube_path(
        "Controls_Hardware",
        [(0.015, -0.052, 0.024), (0.036, -0.056, 0.021), (0.045, -0.062, 0.008)],
        radius=0.0044,
        segs=12,
    )
    wb.add_sphere("Controls_Hardware", (0.047, -0.064, 0.005), 0.0105, segs=18, rings=12)

    # Flush detachable 5-round box mag, trigger guard, folded front bipod nub
    wb.add_box("Camo_Barrel", (0.0, 0.024, -0.042), (0.026, 0.068, 0.046), bevel=0.002)
    wb.add_trigger_guard("Controls_Hardware", -0.064, -0.014, -0.018, -0.046, width=0.0044)
    wb.add_box("Controls_Hardware", (0.0, 0.285, -0.028), (0.028, 0.034, 0.014), bevel=0.002)

    wb.add_empty("MuzzlePoint", (0.0, 0.660, 0.025))
    return wb.finalize_and_export(os.path.join(OUTPUT_DIR, "l96a1.glb"))


def build_raygun():
    """11. Iconic Retro 1950s Sci-Fi Ray Gun (~0.38m length, Y: -0.10 to +0.28, sight Z = 0.060)."""
    wb = WeaponBuilder("raygun", uv_scale=5.2)
    wb.register_group("Camo_Body", "raygun_red")
    wb.register_group("Chrome_Fins", "chrome")
    wb.register_group("Glow_Core", "glow_emerald")
    wb.register_group("Glow_Sight", "glow_emerald")
    wb.register_group("Glow_Dial", "glow_amber")
    wb.register_group("Controls_Hardware", "chrome")
    wb.register_group("Barrel_Bore", "bore_dark")

    # Retro 1950s Atomic-Age Crimson Metallic Fuselage (Lathed bullet-dome -> stepped barrel!)
    body_prof = [
        (-0.098, 0.004),
        (-0.092, 0.018),
        (-0.080, 0.027),
        (-0.055, 0.031),
        (-0.010, 0.031),
        (0.035, 0.028),
        (0.072, 0.022),
        (0.085, 0.0165),
        (0.242, 0.0085),
    ]
    wb.add_lathe_y("Camo_Body", body_prof, z=0.022, segs=30)

    # Dorsal Art-Deco Top Fin along receiver spine
    wb.add_profile_x(
        "Camo_Body",
        [(-0.082, 0.044), (-0.052, 0.054), (0.065, 0.050), (0.088, 0.036), (-0.078, 0.036)],
        width_x=0.011,
        bevel=0.0022,
        segs=2,
    )
    # Sweeping Retro Curved Pistol Grip (classic raygun swept curve!)
    grip_pts = [
        (-0.068, 0.006),
        (-0.018, 0.006),
        (-0.036, -0.042),
        (-0.062, -0.098),
        (-0.086, -0.112),
        (-0.104, -0.096),
        (-0.082, -0.045),
    ]
    wb.add_profile_x("Camo_Body", grip_pts, width_x=0.028, bevel=0.0055, segs=3, taper_bot=0.82)
    # Chrome Art-Deco grip base cap & side speed-stripes
    wb.add_box("Chrome_Fins", (0.0, -0.084, -0.106), (0.027, 0.036, 0.009), bevel=0.0025, rot=(0.35, 0.0, 0.0))
    for side in (-1.0, 1.0):
        wb.add_tube_path(
            "Chrome_Fins",
            [(side * 0.031, -0.055, 0.022), (side * 0.030, 0.015, 0.022), (side * 0.021, 0.078, 0.022)],
            radius=0.0032,
            segs=10,
        )

    # 5 Iconic Concentric Chrome & Crimson Cooling Fins Stepping Down the Barrel!
    fin_specs = [
        (0.100, 0.0325, True),
        (0.128, 0.0285, False),
        (0.156, 0.0245, True),
        (0.184, 0.0205, False),
        (0.212, 0.0168, True),
    ]
    for fy, fr, is_chrome in fin_specs:
        grp = "Chrome_Fins" if is_chrome else "Camo_Body"
        wb.add_lathe_y(
            grp,
            [(fy - 0.0045, fr * 0.72), (fy - 0.0022, fr), (fy + 0.0022, fr), (fy + 0.0045, fr * 0.72)],
            z=0.022,
            segs=32,
        )
        # Bright chrome rim ring on every crimson fin so all 5 catch crisp specular highlights!
        if not is_chrome:
            wb.add_torus_y("Chrome_Fins", y=fy, z=0.022, major_r=fr, minor_r=0.0018, segs_maj=30, segs_min=8)

    # Conical Chrome Ray Emitter Nozzle Tip (Y: 0.236 to 0.280) + glowing emerald bore!
    wb.add_lathe_y(
        "Chrome_Fins",
        [
            (0.236, 0.0105),
            (0.252, 0.0145),
            (0.264, 0.0090),
            (0.280, 0.0135),
            (0.280, 0.0095),
            (0.262, 0.0065),
        ],
        z=0.022,
        segs=26,
        cap_start=True,
        cap_end=False,
    )
    wb.add_sphere("Glow_Core", (0.0, 0.268, 0.022), 0.0062, segs=16, rings=10)

    # Glowing Emerald-Green Plasma Vacuum Chamber (top glass battery chamber + side plasma vents!)
    wb.add_cyl_y("Glow_Core", -0.028, 0.056, 0.0155, z=0.044, segs=24)
    # Chrome cage rings clasping the glowing plasma tube
    for cy in (-0.028, 0.014, 0.056):
        wb.add_torus_y("Chrome_Fins", y=cy, z=0.044, major_r=0.0168, minor_r=0.0028, segs_maj=24, segs_min=10)
    # Glowing emerald side vacuum slits along mid body
    for side in (-1.0, 1.0):
        wb.add_cyl_y("Glow_Core", -0.015, 0.048, 0.0062, x=side * 0.027, z=0.032, segs=14)
        # Iconic Round Side Battery Dial on both flanks!
        wb.add_cyl_axis("Chrome_Fins", (side * 0.027, -0.046, 0.022), (side * 0.034, -0.046, 0.022), 0.0135, segs=20)
        wb.add_cyl_axis("Glow_Core", (side * 0.0325, -0.046, 0.022), (side * 0.0352, -0.046, 0.022), 0.0102, segs=18)
        # Dial gauge needle
        wb.add_box("Controls_Hardware", (side * 0.036, -0.046, 0.025), (0.0016, 0.0022, 0.0085), bevel=0.0, rot=(0.45, 0.0, 0.0))

    # Rear dome glowing amber/green power indicator button
    wb.add_sphere("Glow_Dial", (0.0, -0.097, 0.022), 0.0082, segs=16, rings=10)

    # Iconic Circular Crosshair Vacuum-Tube Front Sight (Y = 0.175, Z = 0.060)!
    wb.add_box("Chrome_Fins", (0.0, 0.175, 0.042), (0.006, 0.008, 0.014), bevel=0.001)
    wb.add_torus_y("Chrome_Fins", y=0.175, z=0.060, major_r=0.0155, minor_r=0.0022, segs_maj=30, segs_min=10)
    wb.add_torus_y("Glow_Sight", y=0.175, z=0.060, major_r=0.0128, minor_r=0.0012, segs_maj=28, segs_min=8)
    # Glowing emerald crosshair wires + center pip inside ring!
    wb.add_cyl_axis("Glow_Sight", (-0.012, 0.175, 0.060), (0.012, 0.175, 0.060), 0.00075, segs=8)
    wb.add_cyl_axis("Glow_Sight", (0.0, 0.175, 0.048), (0.0, 0.175, 0.072), 0.00075, segs=8)
    wb.add_sphere("Glow_Sight", (0.0, 0.175, 0.060), 0.0018, segs=12, rings=8)
    # Twin stubby chrome rear iron sight ears framing the glowing sight
    for side in (-1.0, 1.0):
        wb.add_box("Chrome_Fins", (side * 0.0095, -0.052, 0.057), (0.0036, 0.014, 0.010), bevel=0.0008, segs=1)

    # Swept Chrome Trigger Guard & Retro Trigger + Underside Conduit Pipe
    wb.add_trigger_guard("Controls_Hardware", -0.032, 0.026, 0.002, -0.034, width=0.0046)
    wb.add_tube_path(
        "Controls_Hardware",
        [(0.0, 0.026, -0.006), (0.0, 0.065, -0.012), (0.0, 0.105, 0.004)],
        radius=0.0042,
        segs=10,
    )

    wb.add_empty("MuzzlePoint", (0.0, 0.280, 0.022))
    return wb.finalize_and_export(os.path.join(OUTPUT_DIR, "raygun.glb"))


def build_thundergun():
    """12. Colossal Industrial Pneumatic Thundergun Wonder Weapon (~0.78m length, Y: -0.20 to +0.58)."""
    wb = WeaponBuilder("thundergun", uv_scale=3.2)
    wb.register_group("Camo_Barrel", "industrial_steel")
    wb.register_group("Camo_Housing", "parkerized")
    wb.register_group("Glow_Core", "glow_cyan")
    wb.register_group("Brass_Accents", "brass")
    wb.register_group("Copper_Pipes", "copper")
    wb.register_group("Glow_Dial", "glow_amber")
    wb.register_group("Controls_Hardware", "blued_steel")
    wb.register_group("Rubber_Grips", "rubber_grip")
    wb.register_group("Barrel_Bore", "bore_dark")

    # Colossal Stepped Cylindrical Pneumatic Air-Cannon Barrel + Flared Exhaust Muzzle!
    cannon_prof = [
        (-0.075, 0.066),   # Rear drum breech
        (0.060, 0.068),    # Heavy turbine collar
        (0.068, 0.074),    # Raised reinforcement ring
        (0.088, 0.074),
        (0.094, 0.060),    # Main pressurized cylinder
        (0.425, 0.058),
        (0.435, 0.065),    # Muzzle collar ring
        (0.455, 0.065),
        (0.465, 0.061),
        (0.578, 0.082),    # MASSIVE Flared Exhaust Trumpet Muzzle!
        (0.580, 0.078),
        (0.580, 0.071),    # Inner trumpet rim
        (0.470, 0.048),    # Deep recessed nozzle throat!
    ]
    wb.add_lathe_y("Camo_Barrel", cannon_prof, z=0.018, segs=32, cap_start=True, cap_end=False)
    # Dark deep compressor throat + internal turbine vanes visible inside muzzle!
    wb.add_cyl_y("Barrel_Bore", 0.440, 0.485, 0.046, z=0.018, segs=24)
    wb.add_sphere("Glow_Core", (0.0, 0.468, 0.018), 0.018, segs=18, rings=12)
    for k in range(6):
        ang = (k / 6.0) * math.tau
        wb.add_box(
            "Controls_Hardware",
            (math.cos(ang) * 0.032, 0.495, 0.018 + math.sin(ang) * 0.032),
            (0.032, 0.028, 0.0045),
            bevel=0.0006,
            segs=1,
            rot=(0.35, ang, 0.0),
        )

    # Heavy Armored Rear Breech Housing (Y: -0.200 to -0.055)
    wb.add_box("Camo_Housing", (0.0, -0.128, 0.012), (0.128, 0.145, 0.124), bevel=0.007, segs=3, taper_top=0.88)
    # Top armored breech cover ribs + glowing cyan plasma core peek window!
    wb.add_box("Camo_Housing", (0.0, -0.015, 0.080), (0.068, 0.155, 0.022), bevel=0.004)
    wb.add_cyl_y("Glow_Core", -0.070, 0.050, 0.016, z=0.088, segs=18)
    for cy in (-0.055, -0.015, 0.025):
        wb.add_torus_y("Controls_Hardware", y=cy, z=0.088, major_r=0.019, minor_r=0.0032, segs_maj=20, segs_min=8)

    # 4 Glowing Electric-Cyan Pressurized Side Canisters (2 left, 2 right!)
    for side in (-1.0, 1.0):
        for y_start, y_end in ((0.085, 0.235), (0.260, 0.410)):
            cx = side * 0.078
            cz = 0.018
            # Glowing cyan glass plasma cylinder
            wb.add_cyl_y("Glow_Core", y_start + 0.015, y_end - 0.015, 0.0195, x=cx, z=cz, segs=22)
            # Heavy steel end-caps clamping each canister
            wb.add_cyl_y("Controls_Hardware", y_start, y_start + 0.018, 0.023, x=cx, z=cz, segs=20)
            wb.add_cyl_y("Controls_Hardware", y_end - 0.018, y_end, 0.023, x=cx, z=cz, segs=20)
            # Protective center clamp ring
            wb.add_torus_y("Controls_Hardware", y=(y_start + y_end) * 0.5, z=cz, x=cx, major_r=0.0215, minor_r=0.0030, segs_maj=20, segs_min=8)
            # Mounting brackets into main cannon barrel
            wb.add_box("Controls_Hardware", (side * 0.064, (y_start + y_end) * 0.5, cz), (0.026, 0.022, 0.024), bevel=0.002)

    # Vintage Brass Pressure Dial Gauge (angled toward first-person view on top-left!)
    dial_pos = Vector((-0.052, -0.072, 0.082))
    wb.add_cyl_axis("Brass_Accents", dial_pos + Vector((0, 0.012, 0)), dial_pos - Vector((0, 0.008, 0)), 0.022, segs=24)
    wb.add_cyl_axis("Glow_Dial", dial_pos - Vector((0, 0.006, 0)), dial_pos - Vector((0, 0.010, 0)), 0.0175, segs=22)
    wb.add_box("Controls_Hardware", (dial_pos.x, dial_pos.y - 0.011, dial_pos.z + 0.003), (0.0028, 0.002, 0.014), bevel=0.0, rot=(0.0, 0.55, 0.0))
    # Heavy Copper/Brass Pneumatic Conduit Pipes routing from canisters to breech
    for side in (-1.0, 1.0):
        wb.add_tube_path(
            "Copper_Pipes",
            [
                (side * 0.062, -0.085, 0.055),
                (side * 0.088, -0.040, 0.055),
                (side * 0.088, 0.085, 0.042),
                (side * 0.078, 0.095, 0.032),
            ],
            radius=0.0072,
            segs=12,
        )
        wb.add_tube_path(
            "Copper_Pipes",
            [
                (side * 0.078, 0.235, 0.018),
                (side * 0.092, 0.248, 0.018),
                (side * 0.078, 0.260, 0.018),
            ],
            radius=0.0065,
            segs=10,
        )
    # Brass reinforcement bands around barrel
    wb.add_torus_y("Brass_Accents", y=0.078, z=0.018, major_r=0.0745, minor_r=0.0045, segs_maj=32, segs_min=10)
    wb.add_torus_y("Brass_Accents", y=0.445, z=0.018, major_r=0.0665, minor_r=0.0045, segs_maj=32, segs_min=10)

    # Heavy Industrial Exoskeleton Side Struts & Twin Handles!
    for side in (-1.0, 1.0):
        wb.add_tube_path(
            "Controls_Hardware",
            [
                (side * 0.066, -0.155, -0.035),
                (side * 0.082, -0.040, -0.042),
                (side * 0.082, 0.445, -0.042),
                (side * 0.064, 0.465, -0.015),
            ],
            radius=0.0085,
            segs=12,
        )
    # Rear heavy pistol grip + oversized industrial trigger guard
    wb.add_profile_x(
        "Rubber_Grips",
        [(-0.158, -0.048), (-0.112, -0.048), (-0.130, -0.145), (-0.172, -0.138)],
        width_x=0.034,
        bevel=0.005,
        segs=2,
    )
    wb.add_trigger_guard("Controls_Hardware", -0.116, -0.054, -0.046, -0.088, width=0.0068)

    # Front Heavy Stabilizer Twin Handle (under-left industrial chainsaw/pump bar!)
    wb.add_tube_path(
        "Controls_Hardware",
        [
            (-0.078, 0.140, -0.042),
            (-0.106, 0.165, -0.078),
            (-0.015, 0.165, -0.082),
            (0.035, 0.165, -0.078),
            (0.078, 0.140, -0.042),
        ],
        radius=0.0085,
        segs=12,
    )
    wb.add_cyl_axis("Rubber_Grips", (-0.092, 0.165, -0.080), (0.022, 0.165, -0.080), 0.0145, segs=18)

    # Chunky Industrial Top Iron Sights
    wb.add_torus_y("Controls_Hardware", y=-0.045, z=0.106, major_r=0.012, minor_r=0.0028, segs_maj=22, segs_min=8)
    wb.add_box("Controls_Hardware", (0.0, 0.445, 0.095), (0.005, 0.014, 0.026), bevel=0.001)

    wb.add_empty("MuzzlePoint", (0.0, 0.580, 0.018))
    return wb.finalize_and_export(os.path.join(OUTPUT_DIR, "thundergun.glb"))


def build_knife():
    """13. Tactical Bowie Combat Knife (~0.30m length, Y: -0.11 to +0.19, blade pointing +Y)."""
    wb = WeaponBuilder("knife", uv_scale=6.5)
    wb.register_group("Camo_Blade", "machined_steel", smooth_deg=25.0)
    wb.register_group("Fuller_Groove", "parkerized", smooth_deg=35.0)
    wb.register_group("Brass_Crossguard", "brass")
    wb.register_group("Rubber_Handle", "rubber_grip")

    # Sculpted Beveled Clip-Point Bowie Steel Blade (Y: +0.005 to +0.190, razor-sharp lower edge!)
    # Built directly with tapered triangular/diamond cross-section so the cutting edge & clipped tip are genuinely sharp!
    bm = bmesh.new()
    # Cross-section stations along Y: (y, z_edge, z_mid, z_spine, half_thick_mid, half_thick_spine)
    stations = [
        (0.004, -0.015, 0.000, 0.016, 0.0028, 0.0026),  # Ricasso base
        (0.024, -0.016, 0.000, 0.016, 0.0028, 0.0026),
        (0.085, -0.017, 0.001, 0.016, 0.0027, 0.0024),  # Wide Bowie belly
        (0.122, -0.015, 0.002, 0.016, 0.0024, 0.0020),  # Start of Bowie clip!
        (0.155, -0.008, 0.003, 0.009, 0.0018, 0.0012),  # Sweeping concave clip-point
        (0.178, -0.001, 0.004, 0.006, 0.0010, 0.0006),
    ]
    rings = []
    for y, ze, zm, zs, htm, hts in stations:
        # 6-point sharp knife cross section: sharp edge, left bevel, left spine, top spine, right spine, right bevel
        ring = [
            bm.verts.new((0.0, y, ze)),        # 0: razor cutting edge
            bm.verts.new((-htm, y, zm)),       # 1: left bevel shoulder
            bm.verts.new((-hts, y, zs)),       # 2: left spine
            bm.verts.new((hts, y, zs)),        # 3: right spine
            bm.verts.new((htm, y, zm)),        # 4: right bevel shoulder
        ]
        rings.append(ring)

    for i in range(len(rings) - 1):
        r0 = rings[i]
        r1 = rings[i + 1]
        for j in range(5):
            jn = (j + 1) % 5
            bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))
    bm.faces.new(list(reversed(rings[0])))

    # Converge cleanly to a razor Bowie tip point at Y = 0.190, Z = 0.0055!
    tip_v = bm.verts.new((0.0, 0.190, 0.0055))
    last = rings[-1]
    for j in range(5):
        jn = (j + 1) % 5
        bm.faces.new((last[j], last[jn], tip_v))

    wb._merge_sub_bm("Camo_Blade", bm, bevel=0.0)

    # Dark Machined Fuller Groove (Blood Groove) along both flat sides of upper blade
    for side in (-1.0, 1.0):
        wb.add_cyl_y(
            "Fuller_Groove", 0.026, 0.118, 0.0026, 0.0022,
            x=side * 0.0024, z=0.0085, segs=12, scale_x=0.38, scale_z=1.35
        )
    # Spine jimping notches near crossguard
    for i in range(6):
        wb.add_box("Camo_Blade", (0.0, 0.012 + i * 0.005, 0.0165), (0.0048, 0.0024, 0.0022), bevel=0.0004, segs=1)

    # Iconic S-Curved Burnished Brass Crossguard (Y: -0.004 to +0.006)
    wb.add_profile_x(
        "Brass_Crossguard",
        [
            (-0.003, 0.028),
            (0.007, 0.030),
            (0.006, 0.004),
            (0.009, -0.028),
            (-0.001, -0.032),
            (-0.005, -0.004),
        ],
        width_x=0.015,
        bevel=0.0022,
        segs=2,
    )
    # Brass ferrule spacer washers & heavy beveled brass pommel cap
    wb.add_cyl_y("Brass_Crossguard", -0.009, -0.003, 0.0138, z=0.000, segs=22, scale_x=0.76, scale_z=1.12)
    wb.add_cyl_y("Brass_Crossguard", -0.098, -0.092, 0.0135, z=0.000, segs=22, scale_x=0.76, scale_z=1.12)
    wb.add_lathe_y(
        "Brass_Crossguard",
        [(-0.110, 0.0105), (-0.106, 0.0145), (-0.097, 0.0142)],
        z=0.000, segs=24, scale_x=0.78, scale_z=1.15
    )

    # Oval Contoured Ribbed Rubberized Tactical Handle (Y: -0.093 to -0.008)
    grip_prof = [(-0.093, 0.0125)]
    n_grooves = 7
    for i in range(n_grooves):
        gy = -0.090 + i * 0.0115
        # Subtle ergonomic palm swell in center of grip
        swell = 1.0 + 0.14 * math.sin((i + 0.5) / n_grooves * math.pi)
        grip_prof.extend([
            (gy, 0.0142 * swell),
            (gy + 0.0055, 0.0142 * swell),
            (gy + 0.0072, 0.0118 * swell),
            (gy + 0.0105, 0.0118 * swell),
        ])
    grip_prof.append((-0.008, 0.0128))
    wb.add_lathe_y("Rubber_Handle", grip_prof, z=0.000, segs=26, scale_x=0.76, scale_z=1.14)

    wb.add_empty("MuzzlePoint", (0.0, 0.190, 0.0055))
    return wb.finalize_and_export(os.path.join(OUTPUT_DIR, "knife.glb"))


# =============================================================================
# 5. BATCH BUILD + BUILT-IN GLB VALIDATION REPORT
# =============================================================================

WEAPONS_MANIFEST = [
    ("m1911", build_m1911),
    ("m14", build_m14),
    ("olympia", build_olympia),
    ("mp40", build_mp40),
    ("stakeout", build_stakeout),
    ("ak74u", build_ak74u),
    ("stg44", build_stg44),
    ("rpk", build_rpk),
    ("galil", build_galil),
    ("l96a1", build_l96a1),
    ("raygun", build_raygun),
    ("thundergun", build_thundergun),
    ("knife", build_knife),
]


def inspect_glb(filepath: str):
    """Parses a glTF 2.0 binary `.glb` header & JSON chunk to verify geometry, UVs, nodes, and bounds."""
    size_bytes = os.path.getsize(filepath)
    with open(filepath, "rb") as f:
        magic, version, total_len = struct.unpack("<4sII", f.read(12))
        assert magic == b"glTF", f"Invalid magic {magic} in {filepath}"
        assert version == 2, f"Expected glTF v2, got {version}"
        chunk_len, chunk_type = struct.unpack("<I4s", f.read(8))
        assert chunk_type == b"JSON"
        gltf = json.loads(f.read(chunk_len).decode("utf-8"))

    nodes = gltf.get("nodes", [])
    meshes = gltf.get("meshes", [])
    accessors = gltf.get("accessors", [])

    node_names = [n.get("name", "") for n in nodes]
    camo_nodes = [n for n in node_names if n.startswith("Camo_")]
    muzzle_node = next((n for n in nodes if n.get("name") == "MuzzlePoint"), None)

    min_v = [1e9, 1e9, 1e9]
    max_v = [-1e9, -1e9, -1e9]
    total_verts = 0
    total_tris = 0
    missing_uv = []
    missing_norm = []

    for m in meshes:
        mname = m.get("name", "")
        for prim in m.get("primitives", []):
            attrs = prim.get("attributes", {})
            if "TEXCOORD_0" not in attrs:
                missing_uv.append(mname)
            if "NORMAL" not in attrs:
                missing_norm.append(mname)
            pos_acc = accessors[attrs["POSITION"]]
            total_verts += pos_acc["count"]
            if "min" in pos_acc and "max" in pos_acc:
                for i in range(3):
                    min_v[i] = min(min_v[i], pos_acc["min"][i])
                    max_v[i] = max(max_v[i], pos_acc["max"][i])
            if "indices" in prim:
                total_tris += accessors[prim["indices"]]["count"] // 3

    images = gltf.get("images", [])
    buffer_views = gltf.get("bufferViews", [])
    bad_images = []
    for img in images:
        bv_idx = img.get("bufferView")
        if bv_idx is None or buffer_views[bv_idx].get("byteLength", 0) < 500:
            bad_images.append(img.get("name", "<unnamed>"))

    return {
        "size_kb": size_bytes / 1024.0,
        "nodes": node_names,
        "camo_nodes": camo_nodes,
        "muzzle_pos": muzzle_node.get("translation", [0, 0, 0]) if muzzle_node else None,
        "verts": total_verts,
        "tris": total_tris,
        "bounds_min": [round(x, 3) for x in min_v],
        "bounds_max": [round(x, 3) for x in max_v],
        "length_z": round(max_v[2] - min_v[2], 3),
        "missing_uv": missing_uv,
        "missing_norm": missing_norm,
        "image_count": len(images),
        "bad_images": bad_images,
    }


def main():
    init_texture_cache()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"=== Building {len(WEAPONS_MANIFEST)} DEAD SECTOR 3D weapons -> {OUTPUT_DIR} ===")

    all_ok = True
    for weapon_id, builder_fn in WEAPONS_MANIFEST:
        out_path = os.path.join(OUTPUT_DIR, f"{weapon_id}.glb")
        obj_count = builder_fn()
        info = inspect_glb(out_path)
        has_camo = len(info["camo_nodes"]) > 0
        has_muzzle = info["muzzle_pos"] is not None
        ok = (
            has_camo
            and has_muzzle
            and not info["missing_uv"]
            and not info["missing_norm"]
            and not info["bad_images"]
        )
        all_ok = all_ok and ok
        status = "OK" if ok else "WARN"
        print(
            f"[{status}] {weapon_id:10s} | {info['size_kb']:6.1f} KB | "
            f"tris={info['tris']:5d} | imgs={info['image_count']} | lenZ={info['length_z']:.3f}m "
            f"(Z:[{info['bounds_min'][2]:+.3f},{info['bounds_max'][2]:+.3f}]) | "
            f"muzzle={[round(v, 3) for v in info['muzzle_pos']]} | camo={info['camo_nodes']} | nodes={len(info['nodes'])}"
        )

    if not all_ok:
        raise RuntimeError("One or more GLB weapons failed validation!")
    print("=== ALL 13 WEAPONS EXPORTED & VALIDATED CLEANLY ===")


if __name__ == "__main__":
    main()
