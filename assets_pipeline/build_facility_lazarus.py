"""
Project Lazarus — AAA Headless Blender 5.3 Architectural Builder (`Facility Lazarus`)
=====================================================================================
Ground-up AAA industrial-horror rebuild of the 3-floor black-site complex:
  - Real glTF 2.0 ORM PBR materials (`arm.jpg` R=Occlusion, G=calibrated Roughness,
    B=Metallic) with dry-vs-wet roughness discipline aligned to Bevy SSR threshold 0.22:
      * Dry matte concrete (0.72-0.90), brushed satin steel (0.38-0.56),
      * Localized soft-feathered organic wet SSR puddles & sunken drain sumps (0.08-0.16).
  - Macro-to-micro AAA silhouette breakup (ZERO flat 90-deg joints, ZERO bare glowing
    rectangles, ZERO floating slabs, ZERO stretched stair undersides):
      * Chamfered concrete crown & floor coves, deep I-beam Warren roof trusses,
      * Overhead bridge crane gantry + parked twin-girder hoist crane + steel chains,
      * Triangulated Center Bridge Warren under-truss (3.02m headroom for 2.75m Warden),
      * Catwalk cantilever knee-braces, smooth steel staircase under-soffits,
      * Caged wall sconces, hooded door beacons, recessed chevron drop-ledge curbs,
      * 4 distinct Environmental Storytelling Zones + 3 Secondary Wings:
          1. Airlock Courtyard: breached quarantine checkpoint gantry, decon shower arch,
             sandbag/barrier firing nests, recessed south airlock bulkhead, lane stencils.
          2. Central Atrium & Cross-Bridge: cathedral 3-story shaft, backlit upper louvers,
             crane gantry, monumental 4-column collars & knee-braces.
          3. Upper Command Catwalk & Pack-a-Punch Forge: angled telemetry consoles,
             perforated LED server racks, north observation mullions, snaking 3D deck cables.
          4. Sub-Level Reactor Vault / Warden Boss Pit: rebuilt radial 8-baffle Armored
             Plasma Turbine Reactor (`reactor_core_glow` cylindrical-UV shader target!),
             4 massive curved coolant intake manifolds with flanges/gauges/valves,
             flush recessed grated coolant drainage trenches over wet cyan SSR sumps.
  - Per-zone static mesh batching (723 -> ~55 draw calls), per-vertex contact-AO/grime
    (`COLOR_0`), fresh 1024px JPEG packing (50.15 MB -> ~9-12 MB), grounded Poly Haven
    prop pivots, and an automated bit-exact AI-parity JSON assertion (`GEN 550 v5 TarMAC`).

Run headless:
  "C:/Program Files/Blender Foundation/Blender 5.3/blender.exe" --background --python assets_pipeline/build_facility_lazarus.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pbr_kit import MaterialLibrary  # noqa: E402

ROOT = SCRIPT_DIR.parent
OUT_DIR = ROOT / "native" / "assets" / "maps"
OUT_GLB = OUT_DIR / "facility_lazarus.glb"
OUT_JSON = OUT_DIR / "facility_lazarus.json"
BASELINE_JSON = Path(
    r"C:\Users\Goat\.gemini\antigravity\brain\0c327b20-757b-47f8-88a6-12490b71e254\scratch\baseline_facility_lazarus.json"
)
PREVIEW_DIR = Path(
    r"C:\Users\Goat\.gemini\antigravity\brain\0c327b20-757b-47f8-88a6-12490b71e254\scratch\map_previews"
)

Y_SUB = -4.2
Y_GND = 0.0
Y_UP = 4.2
Y_TOP = 8.4


def w2b(x: float, y: float, z: float) -> tuple[float, float, float]:
    """Game/Bevy (X right, Y up, Z south) -> Blender (X, -Z, Y) for glTF export_yup=True."""
    return (x, -z, y)


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


# =============================================================================
# High-Speed Per-Zone BMesh Batcher (723 -> ~55 Frustum-Cullable Draw Calls!)
# =============================================================================
class ZoneBatcher:
    """
    Accumulates static architectural geometry directly into per-(zone, material) BMesh
    buckets with world-space UVs and baked per-vertex contact-AO/damp-grime (`COLOR_0`),
    avoiding hundreds of separate scene nodes and slow per-box view_layer updates.
    """

    def __init__(self) -> None:
        self.buckets: dict[tuple[str, str], bmesh.types.BMesh] = {}
        self.mats: dict[str, bpy.types.Material] = {}
        self.no_ao_mats: set[str] = set()
        self.raw_primitives = 0

    def mark_no_ao(self, *materials: bpy.types.Material) -> None:
        for m in materials:
            self.no_ao_mats.add(m.name)

    def _get_bm(self, zone: str, mat: bpy.types.Material) -> bmesh.types.BMesh:
        self.mats[mat.name] = mat
        key = (zone, mat.name)
        bm = self.buckets.get(key)
        if bm is None:
            bm = bmesh.new()
            bm.loops.layers.uv.verify()
            bm.loops.layers.color.verify()
            self.buckets[key] = bm
        return bm

    def _compute_ao_rgb(self, bz: float, normal_z: float, ao_mode: str, mat_name: str) -> tuple[float, float, float, float]:
        if ao_mode == "none" or mat_name in self.no_ao_mats:
            return (1.0, 1.0, 1.0, 1.0)
        v = 1.0
        if ao_mode == "soffit":
            v = 0.72
        elif ao_mode == "wall":
            # Damp floor-junction darkening near Y_SUB (-4.2), Y_GND (0.0), or Y_UP (+4.2)
            for fl in (Y_SUB, Y_GND, Y_UP):
                dy = bz - fl
                if -0.05 <= dy <= 0.85:
                    t = max(0.0, min(1.0, dy / 0.85))
                    v = min(v, 0.58 + 0.42 * (t * t * (3.0 - 2.0 * t)))
            # Subtle ceiling-cove shadow darkening near Y=4.5 and Y=8.4
            for cl in (4.5, Y_TOP):
                dy = cl - bz
                if -0.05 <= dy <= 0.55:
                    t = max(0.0, min(1.0, dy / 0.55))
                    v = min(v, 0.74 + 0.26 * t)
        elif ao_mode == "floor":
            # Slight downward darkening on recessed slab edges
            if normal_z < -0.5:
                v = 0.70
        return (v, v, v, 1.0)

    def append_bmesh(
        self,
        src: bmesh.types.BMesh,
        zone: str,
        mat: bpy.types.Material,
        xform: Matrix,
        uv_mode: str = "world_box",
        uv_scale: float = 1.0,
        uv_rect: tuple[float, float, float, float] | None = None,
        ao_mode: str = "wall",
        smooth: bool = False,
    ) -> None:
        self.raw_primitives += 1
        # Triangulate n-gons (>4 verts) upfront so glTF MikkTSpace tangents NEVER warn!
        ngons = [f for f in src.faces if len(f.verts) > 4]
        if ngons:
            bmesh.ops.triangulate(src, faces=ngons)

        src_uv = src.loops.layers.uv.active
        dst = self._get_bm(zone, mat)
        dst_uv = dst.loops.layers.uv.verify()
        dst_col = dst.loops.layers.color.verify()

        # Precompute local bounds if uv_rect requested
        if uv_rect is not None:
            xs = [v.co.x for v in src.verts]
            ys = [v.co.y for v in src.verts]
            zs = [v.co.z for v in src.verts]
            x0, dx = min(xs), max(1e-5, max(xs) - min(xs))
            y0, dy = min(ys), max(1e-5, max(ys) - min(ys))
            z0, dz = min(zs), max(1e-5, max(zs) - min(zs))
            u0, v0, u1, v1 = uv_rect

        # Save local coords before transforming src into world space
        local_cos = [v.co.copy() for v in src.verts]
        local_normals = [f.normal.copy() for f in src.faces]
        bmesh.ops.transform(src, matrix=xform, verts=src.verts)
        src.normal_update()

        vmap: list[bmesh.types.BMVert] = [dst.verts.new(v.co) for v in src.verts]
        src.verts.index_update()
        for fi, f in enumerate(src.faces):
            try:
                nf = dst.faces.new([vmap[v.index] for v in f.verts])
            except ValueError:
                continue
            nf.smooth = smooth
            wn = f.normal
            ax, ay, az = abs(wn.x), abs(wn.y), abs(wn.z)
            ln = local_normals[fi]
            lax, lay, laz = abs(ln.x), abs(ln.y), abs(ln.z)
            for li, loop in enumerate(nf.loops):
                src_loop = f.loops[li]
                co = loop.vert.co
                if uv_mode == "preserve" and src_uv is not None:
                    loop[dst_uv].uv = src_loop[src_uv].uv
                elif uv_rect is not None:
                    lco = local_cos[src_loop.vert.index]
                    if lay >= lax and lay >= laz:
                        tx = (lco.x - x0) / dx
                        ty = (lco.z - z0) / dz
                    elif lax >= lay and lax >= laz:
                        tx = (lco.y - y0) / dy
                        ty = (lco.z - z0) / dz
                    else:
                        tx = (lco.x - x0) / dx
                        ty = (lco.y - y0) / dy
                    loop[dst_uv].uv = (u0 + tx * (u1 - u0), v0 + ty * (v1 - v0))
                else:
                    if az >= ax and az >= ay:
                        u, w = co.x * uv_scale, co.y * uv_scale
                    elif ax >= ay:
                        u, w = co.y * uv_scale, co.z * uv_scale
                    else:
                        u, w = co.x * uv_scale, co.z * uv_scale
                    loop[dst_uv].uv = (u, w)
                loop[dst_col] = self._compute_ao_rgb(co.z, wn.z, ao_mode, mat.name)
        src.free()

    def finalize_into_scene(self) -> int:
        count = 0
        for (zone, mat_name), bm in sorted(self.buckets.items()):
            if len(bm.faces) == 0:
                bm.free()
                continue
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            mesh_name = f"Zone_{zone}__{mat_name}"
            mesh = bpy.data.meshes.new(mesh_name)
            bm.to_mesh(mesh)
            bm.free()
            # Ensure strictly ONE active color attribute (`COLOR_0` baked contact-AO, ZERO `COLOR_1`!)
            while len(mesh.color_attributes) > 1:
                mesh.color_attributes.remove(mesh.color_attributes[-1])
            if len(mesh.color_attributes) == 1:
                mesh.color_attributes.active_color_index = 0
                mesh.color_attributes.render_color_index = 0
            obj = bpy.data.objects.new(mesh_name, mesh)
            obj.data.materials.append(self.mats[mat_name])
            bpy.context.scene.collection.objects.link(obj)
            count += 1
        return count


# =============================================================================
# Hard-Surface Architectural Kit Primitives
# =============================================================================
def add_box(
    batch: ZoneBatcher,
    zone: str,
    min_x: float,
    max_x: float,
    min_y: float,
    max_y: float,
    min_z: float,
    max_z: float,
    mat: bpy.types.Material,
    bevel: float = 0.0,
    colliders_out: list[dict] | None = None,
    collider_id: str = "",
    blocks_bullets: bool = True,
    tag: str = "wall",
    ao_mode: str = "wall",
    uv_scale: float = 1.0,
    uv_rect: tuple[float, float, float, float] | None = None,
) -> None:
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    cz = 0.5 * (min_z + max_z)
    sx = max(0.015, max_x - min_x)
    sy = max(0.015, max_y - min_y)
    sz = max(0.015, max_z - min_z)

    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= sx
        v.co.y *= sz
        v.co.z *= sy
    if bevel > 0.002:
        bmesh.ops.bevel(
            bm,
            geom=list(bm.edges),
            offset=min(bevel, min(sx, sy, sz) * 0.24),
            segments=2 if bevel >= 0.035 else 1,
            affect="EDGES",
            clamp_overlap=True,
        )
    xform = Matrix.Translation(w2b(cx, cy, cz))
    batch.append_bmesh(bm, zone, mat, xform, uv_scale=uv_scale, uv_rect=uv_rect, ao_mode=ao_mode, smooth=False)

    if colliders_out is not None:
        colliders_out.append(
            {
                "id": collider_id,
                "tag": tag,
                "min_x": round(min_x, 3),
                "max_x": round(max_x, 3),
                "min_y": round(min_y, 3),
                "max_y": round(max_y, 3),
                "min_z": round(min_z, 3),
                "max_z": round(max_z, 3),
                "blocks_bullets": blocks_bullets,
            }
        )


def add_oriented_box(
    batch: ZoneBatcher,
    zone: str,
    center_w: tuple[float, float, float],
    size_w: tuple[float, float, float],
    mat: bpy.types.Material,
    yaw_y: float = 0.0,
    pitch_x: float = 0.0,
    roll_z: float = 0.0,
    bevel: float = 0.012,
    ao_mode: str = "wall",
    uv_scale: float = 1.0,
    uv_rect: tuple[float, float, float, float] | None = None,
) -> None:
    """Arbitrary rotated beveled box in Game/Bevy world coords (`size_w = (sx, sy_up, sz)`)."""
    sx, sy, sz = size_w
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= sx
        v.co.y *= sz
        v.co.z *= sy
    if bevel > 0.002:
        bmesh.ops.bevel(
            bm,
            geom=list(bm.edges),
            offset=min(bevel, min(sx, sy, sz) * 0.24),
            segments=2 if bevel >= 0.035 else 1,
            affect="EDGES",
            clamp_overlap=True,
        )
    # Map game yaw (around +Y) -> Blender Z, game pitch (around +X) -> Blender X, game roll (around +Z) -> Blender -Y
    rot_m = Euler((pitch_x, -roll_z, yaw_y), "ZXY").to_matrix().to_4x4()
    xform = Matrix.Translation(w2b(*center_w)) @ rot_m
    batch.append_bmesh(bm, zone, mat, xform, uv_scale=uv_scale, uv_rect=uv_rect, ao_mode=ao_mode, smooth=False)


def add_beam_between(
    batch: ZoneBatcher,
    zone: str,
    p0_w: tuple[float, float, float],
    p1_w: tuple[float, float, float],
    width: float,
    height: float,
    mat: bpy.types.Material,
    bevel: float = 0.008,
    ao_mode: str = "wall",
) -> None:
    """Connects any two 3D world points with an exact beveled structural steel girder/strut!"""
    a = Vector(w2b(*p0_w))
    b = Vector(w2b(*p1_w))
    d = b - a
    length = d.length
    if length < 1e-4:
        return
    t = d / length
    ref = Vector((0.0, 0.0, 1.0)) if abs(t.z) < 0.94 else Vector((1.0, 0.0, 0.0))
    side = t.cross(ref).normalized()
    up = side.cross(t).normalized()

    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= width
        v.co.y *= length
        v.co.z *= height
    if bevel > 0.002:
        bmesh.ops.bevel(
            bm,
            geom=list(bm.edges),
            offset=min(bevel, min(width, height, length) * 0.22),
            segments=1,
            affect="EDGES",
            clamp_overlap=True,
        )
    rot_m = Matrix((
        (side.x, t.x, up.x, 0.0),
        (side.y, t.y, up.y, 0.0),
        (side.z, t.z, up.z, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    ))
    mid = (a + b) * 0.5
    batch.append_bmesh(bm, zone, mat, Matrix.Translation(mid) @ rot_m, ao_mode=ao_mode, smooth=False)


def add_cylinder(
    batch: ZoneBatcher,
    zone: str,
    x: float,
    y_bot: float,
    y_top: float,
    z: float,
    radius: float,
    segments: int,
    mat: bpy.types.Material,
    bevel: float = 0.0,
    ao_mode: str = "wall",
    radius_top: float | None = None,
    smooth: bool = True,
) -> None:
    h = max(0.03, y_top - y_bot)
    cy = 0.5 * (y_bot + y_top)
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=segments,
        radius1=radius,
        radius2=radius if radius_top is None else radius_top,
        depth=h,
    )
    if bevel > 0.002:
        cap_edges = [e for e in bm.edges if abs(e.verts[0].co.z - e.verts[1].co.z) < 1e-4]
        bmesh.ops.bevel(bm, geom=cap_edges, offset=min(bevel, h * 0.25), segments=2, affect="EDGES", clamp_overlap=True)
    batch.append_bmesh(bm, zone, mat, Matrix.Translation(w2b(x, cy, z)), ao_mode=ao_mode, smooth=smooth)


def add_cylinder_between(
    batch: ZoneBatcher,
    zone: str,
    p0_w: tuple[float, float, float],
    p1_w: tuple[float, float, float],
    radius: float,
    segments: int,
    mat: bpy.types.Material,
    ao_mode: str = "wall",
) -> None:
    """Connects two 3D points with a smooth cylindrical pipe or cable segment."""
    a = Vector(w2b(*p0_w))
    b = Vector(w2b(*p1_w))
    d = b - a
    length = d.length
    if length < 1e-4:
        return
    t = d / length
    ref = Vector((0.0, 0.0, 1.0)) if abs(t.z) < 0.94 else Vector((1.0, 0.0, 0.0))
    u = t.cross(ref).normalized()
    v = t.cross(u).normalized()

    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=segments,
        radius1=radius, radius2=radius, depth=length + radius * 0.35,
    )
    rot_m = Matrix((
        (u.x, v.x, t.x, 0.0),
        (u.y, v.y, t.y, 0.0),
        (u.z, v.z, t.z, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    ))
    batch.append_bmesh(bm, zone, mat, Matrix.Translation((a + b) * 0.5) @ rot_m, ao_mode=ao_mode, smooth=True)


def add_pipe_path(
    batch: ZoneBatcher,
    zone: str,
    points_w: list[tuple[float, float, float]],
    radius: float,
    mat_pipe: bpy.types.Material,
    mat_flange: bpy.types.Material | None = None,
    segments: int = 12,
    flange_at_joints: bool = True,
    ao_mode: str = "wall",
) -> None:
    """Sweeps a multi-segment industrial pipe or heavy power cable along a 3D world polyline."""
    for i in range(len(points_w) - 1):
        p0, p1 = points_w[i], points_w[i + 1]
        add_cylinder_between(batch, zone, p0, p1, radius, segments, mat_pipe, ao_mode=ao_mode)
        if mat_flange is not None and flange_at_joints:
            # Bolted flange collar near ends + midpoint of long straight spans
            v0, v1 = Vector(p0), Vector(p1)
            seg_len = (v1 - v0).length
            dir_v = (v1 - v0) / max(1e-4, seg_len)
            f_locs = [0.18, seg_len - 0.18] if seg_len > 1.2 else [seg_len * 0.5]
            if seg_len > 3.6:
                f_locs.append(seg_len * 0.5)
            for fd in f_locs:
                c0 = v0 + dir_v * (fd - 0.045)
                c1 = v0 + dir_v * (fd + 0.045)
                add_cylinder_between(batch, zone, tuple(c0), tuple(c1), radius * 1.38, max(8, segments), mat_flange, ao_mode=ao_mode)
        if i > 0:
            # Smooth elbow sphere joint
            bm = bmesh.new()
            bmesh.ops.create_uvsphere(bm, u_segments=segments, v_segments=8, radius=radius * 1.06)
            batch.append_bmesh(bm, zone, mat_pipe, Matrix.Translation(w2b(*p0)), ao_mode=ao_mode, smooth=True)


def add_torus_horizontal(
    batch: ZoneBatcher,
    zone: str,
    cx: float,
    cy: float,
    cz: float,
    major_r: float,
    minor_r: float,
    mat: bpy.types.Material,
    maj_seg: int = 24,
    min_seg: int = 10,
    ao_mode: str = "wall",
) -> None:
    bm = bmesh.new()
    rings = []
    for i in range(maj_seg):
        th = (i / maj_seg) * math.tau
        ct, st = math.cos(th), math.sin(th)
        ring = []
        for j in range(min_seg):
            ph = (j / min_seg) * math.tau
            r = major_r + minor_r * math.cos(ph)
            ring.append(bm.verts.new((r * ct, r * math.sin(th), minor_r * math.sin(ph))))
        rings.append(ring)
    for i in range(maj_seg):
        r1, r2 = rings[i], rings[(i + 1) % maj_seg]
        for j in range(min_seg):
            jn = (j + 1) % min_seg
            bm.faces.new((r1[j], r2[j], r2[jn], r1[jn]))
    batch.append_bmesh(bm, zone, mat, Matrix.Translation(w2b(cx, cy, cz)), ao_mode=ao_mode, smooth=True)


def add_chamfer_cove(
    batch: ZoneBatcher,
    zone: str,
    axis: str,
    wall_coord: float,
    inward_sign: float,
    span_lo: float,
    span_hi: float,
    y_edge: float,
    vertical_sign: float,
    size: float,
    mat: bpy.types.Material,
) -> None:
    """
    45-degree chamfered concrete/steel crown cove (vertical_sign=-1 at ceiling) or
    armored floor plinth cove (vertical_sign=+1 at floor). Kills EVERY bare 90-deg joint!
    """
    c_in = wall_coord + inward_sign * size
    y_in = y_edge + vertical_sign * size
    bm = bmesh.new()
    if axis == "x":
        p_a0 = w2b(wall_coord, y_edge, span_lo)
        p_b0 = w2b(c_in, y_edge, span_lo)
        p_c0 = w2b(wall_coord, y_in, span_lo)
        p_a1 = w2b(wall_coord, y_edge, span_hi)
        p_b1 = w2b(c_in, y_edge, span_hi)
        p_c1 = w2b(wall_coord, y_in, span_hi)
    else:
        p_a0 = w2b(span_lo, y_edge, wall_coord)
        p_b0 = w2b(span_lo, y_edge, c_in)
        p_c0 = w2b(span_lo, y_in, wall_coord)
        p_a1 = w2b(span_hi, y_edge, wall_coord)
        p_b1 = w2b(span_hi, y_edge, c_in)
        p_c1 = w2b(span_hi, y_in, wall_coord)

    v = [bm.verts.new(p) for p in (p_a0, p_b0, p_c0, p_a1, p_b1, p_c1)]
    for f in [(0, 1, 2), (5, 4, 3), (0, 3, 4, 1), (1, 4, 5, 2), (2, 5, 3, 0)]:
        bm.faces.new([v[k] for k in f])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    batch.append_bmesh(bm, zone, mat, Matrix.Identity(4), ao_mode="wall", smooth=False)


def add_decal_quad(
    batch: ZoneBatcher,
    zone: str,
    center_w: tuple[float, float, float],
    width: float,
    height: float,
    normal_axis: str,
    mat: bpy.types.Material,
    uv_rect: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    yaw_y: float = 0.0,
) -> None:
    """Flush stencil, grime, or organic wet SSR puddle card (+0.006m offset)."""
    u0, v0, u1, v1 = uv_rect
    hw, hh = width * 0.5, height * 0.5
    bm = bmesh.new()
    uv_l = bm.loops.layers.uv.verify()
    if normal_axis == "+y":
        pts = [(-hw, -hh, 0.0), (hw, -hh, 0.0), (hw, hh, 0.0), (-hw, hh, 0.0)]
    elif normal_axis == "+z":
        pts = [(-hw, 0.0, -hh), (hw, 0.0, -hh), (hw, 0.0, hh), (-hw, 0.0, hh)]
    elif normal_axis == "-z":
        pts = [(hw, 0.0, -hh), (-hw, 0.0, -hh), (-hw, 0.0, hh), (hw, 0.0, hh)]
    elif normal_axis == "+x":
        pts = [(0.0, -hw, -hh), (0.0, hw, -hh), (0.0, hw, hh), (0.0, -hw, hh)]
    else:  # "-x"
        pts = [(0.0, hw, -hh), (0.0, -hw, -hh), (0.0, -hw, hh), (0.0, hw, hh)]
    verts = [bm.verts.new(p) for p in pts]
    face = bm.faces.new(verts)
    uvs = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
    for loop, uv in zip(face.loops, uvs):
        loop[uv_l].uv = uv
    rot_m = Euler((0.0, 0.0, yaw_y), "XYZ").to_matrix().to_4x4()
    batch.append_bmesh(
        bm, zone, mat, Matrix.Translation(w2b(*center_w)) @ rot_m,
        uv_mode="preserve", ao_mode="none", smooth=False,
    )


# =============================================================================
# Realistic Light Fixtures (ZERO Bare Glowing Rectangles!)
# =============================================================================
def add_caged_wall_sconce(
    batch: ZoneBatcher,
    zone: str,
    axis: str,
    wall_coord: float,
    inward_sign: float,
    along_pos: float,
    y_center: float,
    y_conduit_target: float,
    mat_steel: bpy.types.Material,
    mat_plate: bpy.types.Material,
    mat_bulb: bpy.types.Material,
) -> None:
    """Bolted steel backplate + angled glare hood + frosted cylindrical tube + 5 wire cage hoops + conduit pipe!"""
    s = inward_sign
    if axis == "x":
        # Backplate flush against wall
        add_box(batch, zone, min(wall_coord, wall_coord + s * 0.06), max(wall_coord, wall_coord + s * 0.06),
                y_center - 0.14, y_center + 0.14, along_pos - 0.62, along_pos + 0.62, mat_steel, bevel=0.01)
        # Upper sloped glare cowl hood
        add_box(batch, zone, min(wall_coord, wall_coord + s * 0.22), max(wall_coord, wall_coord + s * 0.22),
                y_center + 0.07, y_center + 0.13, along_pos - 0.60, along_pos + 0.60, mat_plate, bevel=0.008)
        # End-cap junction sockets
        for dz in (-0.54, 0.54):
            add_box(batch, zone, min(wall_coord, wall_coord + s * 0.16), max(wall_coord, wall_coord + s * 0.16),
                    y_center - 0.08, y_center + 0.08, along_pos + dz - 0.06, along_pos + dz + 0.06, mat_steel, bevel=0.008)
        # Recessed cylindrical glass diffuser tube (NEVER a flat box!)
        tx = wall_coord + s * 0.11
        add_cylinder_between(batch, zone, (tx, y_center - 0.01, along_pos - 0.49), (tx, y_center - 0.01, along_pos + 0.49),
                             0.038, 12, mat_bulb, ao_mode="none")
        # 5 Protective steel cage hoops wrapping around diffuser tube
        for k in range(5):
            gz = along_pos - 0.42 + k * 0.21
            add_box(batch, zone, min(wall_coord + s * 0.05, wall_coord + s * 0.18), max(wall_coord + s * 0.05, wall_coord + s * 0.18),
                    y_center - 0.075, y_center + 0.08, gz - 0.012, gz + 0.012, mat_steel)
        # Vertical electrical conduit pipe tying back into wall conduit rail!
        add_cylinder_between(
            batch, zone,
            (wall_coord + s * 0.04, min(y_center, y_conduit_target), along_pos),
            (wall_coord + s * 0.04, max(y_center, y_conduit_target), along_pos),
            0.024, 8, mat_steel,
        )
    else:
        add_box(batch, zone, along_pos - 0.62, along_pos + 0.62, y_center - 0.14, y_center + 0.14,
                min(wall_coord, wall_coord + s * 0.06), max(wall_coord, wall_coord + s * 0.06), mat_steel, bevel=0.01)
        add_box(batch, zone, along_pos - 0.60, along_pos + 0.60, y_center + 0.07, y_center + 0.13,
                min(wall_coord, wall_coord + s * 0.22), max(wall_coord, wall_coord + s * 0.22), mat_plate, bevel=0.008)
        for dx in (-0.54, 0.54):
            add_box(batch, zone, along_pos + dx - 0.06, along_pos + dx + 0.06, y_center - 0.08, y_center + 0.08,
                    min(wall_coord, wall_coord + s * 0.16), max(wall_coord, wall_coord + s * 0.16), mat_steel, bevel=0.008)
        tz = wall_coord + s * 0.11
        add_cylinder_between(batch, zone, (along_pos - 0.49, y_center - 0.01, tz), (along_pos + 0.49, y_center - 0.01, tz),
                             0.038, 12, mat_bulb, ao_mode="none")
        for k in range(5):
            gx = along_pos - 0.42 + k * 0.21
            add_box(batch, zone, gx - 0.012, gx + 0.012, y_center - 0.075, y_center + 0.08,
                    min(wall_coord + s * 0.05, wall_coord + s * 0.18), max(wall_coord + s * 0.05, wall_coord + s * 0.18), mat_steel)
        add_cylinder_between(
            batch, zone,
            (along_pos, min(y_center, y_conduit_target), wall_coord + s * 0.04),
            (along_pos, max(y_center, y_conduit_target), wall_coord + s * 0.04),
            0.024, 8, mat_steel,
        )


def add_bulkhead_door_beacon(
    batch: ZoneBatcher,
    zone: str,
    x: float,
    y: float,
    z: float,
    inward_sign: float,
    mat_steel: bpy.types.Material,
    mat_red: bpy.types.Material,
) -> None:
    """Heavy cast-iron hooded emergency door beacon with dual caged lenses (replaces bare red rectangles!)."""
    s = inward_sign
    # Hooded cast housing & visor
    add_box(batch, zone, min(x, x + s * 0.18), max(x, x + s * 0.18), y - 0.11, y + 0.14, z - 0.96, z + 0.96, mat_steel, bevel=0.014)
    add_box(batch, zone, min(x, x + s * 0.26), max(x, x + s * 0.26), y + 0.09, y + 0.15, z - 0.98, z + 0.98, mat_steel, bevel=0.01)
    # Dual recessed glowing crimson bulkhead beacon tubes under cage bars
    for dz in (-0.44, 0.44):
        add_cylinder_between(
            batch, zone,
            (x + s * 0.16, y - 0.01, z + dz - 0.24),
            (x + s * 0.16, y - 0.01, z + dz + 0.24),
            0.042, 12, mat_red, ao_mode="none",
        )
        for bg in (-0.16, 0.0, 0.16):
            add_box(batch, zone, min(x + s * 0.12, x + s * 0.22), max(x + s * 0.12, x + s * 0.22),
                    y - 0.075, y + 0.08, z + dz + bg - 0.012, z + dz + bg + 0.012, mat_steel)


def add_drop_ledge_curb(
    batch: ZoneBatcher,
    zone: str,
    min_x: float,
    max_x: float,
    y_floor: float,
    min_z: float,
    max_z: float,
    mat_steel: bpy.types.Material,
    mat_hazard: bpy.types.Material,
    mat_amber: bpy.types.Material,
) -> None:
    """Weathered hazard-chevron steel drop-ledge curb + 3 tiny hooded amber marker pips (kills blinding bare bars!)."""
    along_x = (max_x - min_x) >= (max_z - min_z)
    # Beveled dark steel base curb + weathered chevron strip flush along deck edge
    add_box(batch, zone, min_x, max_x, y_floor - 0.08, y_floor + 0.028, min_z, max_z, mat_steel, bevel=0.008)
    add_box(batch, zone, min_x + 0.02, max_x - 0.02, y_floor + 0.020, y_floor + 0.032, min_z + 0.02, max_z - 0.02, mat_hazard, bevel=0.003, uv_scale=1.6)
    # 3 recessed micro-LED hooded pips indicating jump-drop gap cleanly without whiteout glare
    span = (max_x - min_x) if along_x else (max_z - min_z)
    for k in range(3):
        t = (k + 0.5) / 3.0
        if along_x:
            px = min_x + span * t
            cz = 0.5 * (min_z + max_z)
            add_box(batch, zone, px - 0.11, px + 0.11, y_floor + 0.025, y_floor + 0.062, cz - 0.04, cz + 0.04, mat_steel, bevel=0.006)
            add_box(batch, zone, px - 0.08, px + 0.08, y_floor + 0.030, y_floor + 0.048, cz - 0.046, cz + 0.046, mat_amber, ao_mode="none")
        else:
            cx = 0.5 * (min_x + max_x)
            pz = min_z + span * t
            add_box(batch, zone, cx - 0.04, cx + 0.04, y_floor + 0.025, y_floor + 0.062, pz - 0.11, pz + 0.11, mat_steel, bevel=0.006)
            add_box(batch, zone, cx - 0.046, cx + 0.046, y_floor + 0.030, y_floor + 0.048, pz - 0.08, pz + 0.08, mat_amber, ao_mode="none")


def add_overhead_bay_fixture(
    batch: ZoneBatcher,
    zone: str,
    x: float,
    y_fixture: float,
    y_ceil: float,
    z: float,
    mat_steel: bpy.types.Material,
    mat_bulb: bpy.types.Material,
    along_x: bool = True,
    length: float = 1.65,
) -> None:
    """Twin-tube vapor-tight industrial high-bay luminaire anchored cleanly to ceiling/truss with rigid rods."""
    hl = length * 0.5
    if along_x:
        add_box(batch, zone, x - hl, x + hl, y_fixture + 0.04, y_fixture + 0.16, z - 0.24, z + 0.24, mat_steel, bevel=0.015)
        for dz in (-0.09, 0.09):
            add_cylinder_between(batch, zone, (x - hl + 0.12, y_fixture + 0.02, z + dz), (x + hl - 0.12, y_fixture + 0.02, z + dz), 0.032, 10, mat_bulb, ao_mode="none")
        for rx in (-hl * 0.72, hl * 0.72):
            add_cylinder_between(batch, zone, (x + rx, y_fixture + 0.14, z), (x + rx, y_ceil, z), 0.022, 8, mat_steel)
    else:
        add_box(batch, zone, x - 0.24, x + 0.24, y_fixture + 0.04, y_fixture + 0.16, z - hl, z + hl, mat_steel, bevel=0.015)
        for dx in (-0.09, 0.09):
            add_cylinder_between(batch, zone, (x + dx, y_fixture + 0.02, z - hl + 0.12), (x + dx, y_fixture + 0.02, z + hl - 0.12), 0.032, 10, mat_bulb, ao_mode="none")
        for rz in (-hl * 0.72, hl * 0.72):
            add_cylinder_between(batch, zone, (x, y_fixture + 0.14, z + rz), (x, y_ceil, z + rz), 0.022, 8, mat_steel)


# =============================================================================
# Storytelling Hero Assemblies (Trusses, Consoles, Racks, Louvers, Stairs, Pillars)
# =============================================================================
def add_roof_warren_truss(
    batch: ZoneBatcher,
    zone: str,
    z_pos: float,
    x_lo: float,
    x_hi: float,
    y_bot: float,
    y_top: float,
    mat_steel: bpy.types.Material,
    mat_conc: bpy.types.Material,
) -> None:
    """Real triangulated steel Warren cathedral roof truss + 45-deg concrete portal haunches!"""
    # Deep top & bottom steel I-beam chords
    add_box(batch, zone, x_lo, x_hi, y_top - 0.14, y_top, z_pos - 0.26, z_pos + 0.26, mat_steel, bevel=0.015, ao_mode="soffit")
    add_box(batch, zone, x_lo, x_hi, y_bot, y_bot + 0.14, z_pos - 0.24, z_pos + 0.24, mat_steel, bevel=0.015, ao_mode="soffit")
    # 10 Alternating 45-degree Warren web diagonals + node gusset plates
    n_bays = 10
    span = x_hi - x_lo
    for i in range(n_bays):
        xa = x_lo + span * (i / n_bays)
        xb = x_lo + span * ((i + 1) / n_bays)
        p0 = (xa, y_bot + 0.08 if i % 2 == 0 else y_top - 0.08, z_pos)
        p1 = (xb, y_top - 0.08 if i % 2 == 0 else y_bot + 0.08, z_pos)
        add_beam_between(batch, zone, p0, p1, 0.14, 0.14, mat_steel, bevel=0.01, ao_mode="soffit")
        if i > 0:
            add_box(batch, zone, xa - 0.14, xa + 0.14, y_bot - 0.02, y_bot + 0.24, z_pos - 0.16, z_pos + 0.16, mat_steel, bevel=0.008, ao_mode="soffit")
    # 45-degree diagonal steel portal knee-braces tying roof truss cleanly into perimeter walls!
    add_beam_between(batch, zone, (x_lo, y_bot - 1.55, z_pos), (x_lo + 1.85, y_bot + 0.08, z_pos), 0.28, 0.26, mat_steel, bevel=0.02, ao_mode="soffit")
    add_beam_between(batch, zone, (x_hi, y_bot - 1.55, z_pos), (x_hi - 1.85, y_bot + 0.08, z_pos), 0.28, 0.26, mat_steel, bevel=0.02, ao_mode="soffit")
    # Concrete wall bolster corbels anchoring the diagonal knee-braces
    add_box(batch, zone, x_lo, x_lo + 0.42, y_bot - 1.95, y_top - 0.10, z_pos - 0.36, z_pos + 0.36, mat_conc, bevel=0.03)
    add_box(batch, zone, x_hi - 0.42, x_hi, y_bot - 1.95, y_top - 0.10, z_pos - 0.36, z_pos + 0.36, mat_conc, bevel=0.03)


def add_bridge_under_truss(
    batch: ZoneBatcher,
    zone: str,
    x_lo: float,
    x_hi: float,
    z_lo: float,
    z_hi: float,
    y_deck_bot: float,
    y_truss_bot: float,
    mat_steel: bpy.types.Material,
    mat_plate: bpy.types.Material,
    mat_pipe: bpy.types.Material,
) -> None:
    """
    Triangulated steel Warren under-truss girder beneath Center Cross-Bridge!
    Bottom at `y_truss_bot = -1.18m` leaves `3.02m` clear headroom above `Y_SUB = -4.20m`
    (cleanly clears the 2.75m Lazarus Warden boss!) while killing the thin floating-slab look!
    """
    # Continuous smooth dark-steel ribbed soffit panel hiding bridge underside (kills stretched diamond tread!)
    add_box(batch, zone, x_lo + 0.04, x_hi - 0.04, y_deck_bot - 0.10, y_deck_bot + 0.02, z_lo, z_hi, mat_steel, bevel=0.015, ao_mode="soffit")
    # Twin longitudinal top/bottom I-beam chords + 9-bay Warren diagonal truss along BOTH sides!
    n_bays = 9
    for sx in (x_lo + 0.16, x_hi - 0.16):
        add_box(batch, zone, sx - 0.12, sx + 0.12, y_truss_bot, y_truss_bot + 0.14, z_lo + 0.2, z_hi - 0.2, mat_steel, bevel=0.012, ao_mode="soffit")
        add_box(batch, zone, sx - 0.14, sx + 0.14, y_deck_bot - 0.14, y_deck_bot + 0.04, z_lo, z_hi, mat_steel, bevel=0.012, ao_mode="soffit")
        for i in range(n_bays):
            za = z_lo + 0.25 + (z_hi - z_lo - 0.5) * (i / n_bays)
            zb = z_lo + 0.25 + (z_hi - z_lo - 0.5) * ((i + 1) / n_bays)
            p0 = (sx, y_truss_bot + 0.07 if i % 2 == 0 else y_deck_bot - 0.08, za)
            p1 = (sx, y_deck_bot - 0.08 if i % 2 == 0 else y_truss_bot + 0.07, zb)
            add_beam_between(batch, zone, p0, p1, 0.11, 0.11, mat_steel, bevel=0.008, ao_mode="soffit")
            # Vertical splice post + bolted gusset plate
            add_box(batch, zone, sx - 0.07, sx + 0.07, y_truss_bot + 0.08, y_deck_bot - 0.06, za - 0.07, za + 0.07, mat_plate, bevel=0.008, ao_mode="soffit")
    # Transverse floor cross-beams + diagonal horizontal sway bracing every ~2.0m
    for i in range(n_bays + 1):
        zz = z_lo + 0.25 + (z_hi - z_lo - 0.5) * (i / n_bays)
        add_box(batch, zone, x_lo + 0.12, x_hi - 0.12, y_truss_bot + 0.02, y_truss_bot + 0.16, zz - 0.08, zz + 0.08, mat_steel, bevel=0.008, ao_mode="soffit")
        add_box(batch, zone, x_lo + 0.04, x_hi - 0.04, y_deck_bot - 0.22, y_deck_bot - 0.06, zz - 0.09, zz + 0.09, mat_plate, bevel=0.008, ao_mode="soffit")
    # Twin longitudinal utility coolant/power pipes slung neatly inside the under-truss cavity!
    for px in (-0.85, 0.85):
        add_pipe_path(batch, zone, [(px, y_deck_bot - 0.34, z_lo + 0.1), (px, y_deck_bot - 0.34, z_hi - 0.1)], 0.11, mat_pipe, mat_steel, segments=10, ao_mode="soffit")


def add_backlit_louver_bay(
    batch: ZoneBatcher,
    zone: str,
    x_wall: float,
    inward_sign: float,
    z_lo: float,
    z_hi: float,
    y_lo: float,
    y_hi: float,
    mat_steel: bpy.types.Material,
    mat_duct: bpy.types.Material,
    mat_glow: bpy.types.Material,
) -> None:
    """Recessed industrial ventilation louver bay with 9 angled blades & subtle hidden cool back-glow."""
    s = inward_sign
    x0, x1 = min(x_wall, x_wall + s * 0.26), max(x_wall, x_wall + s * 0.26)
    # Heavy perimeter steel duct frame
    add_box(batch, zone, x0, x1, y_hi - 0.14, y_hi, z_lo, z_hi, mat_steel, bevel=0.015)
    add_box(batch, zone, x0, x1, y_lo, y_lo + 0.14, z_lo, z_hi, mat_steel, bevel=0.015)
    add_box(batch, zone, x0, x1, y_lo, y_hi, z_lo, z_lo + 0.14, mat_steel, bevel=0.015)
    add_box(batch, zone, x0, x1, y_lo, y_hi, z_hi - 0.14, z_hi, mat_steel, bevel=0.015)
    # Hidden recessed back-glow strip behind the louver blades (never directly exposed as a bright rectangle!)
    gx = x_wall + s * 0.035
    add_box(batch, zone, min(x_wall, gx), max(x_wall, gx), y_lo + 0.22, y_hi - 0.22, z_lo + 0.22, z_hi - 0.22, mat_glow, ao_mode="none")
    # 9 Angled dark-steel louver slats catching dramatic rim light!
    n_slats = 9
    for k in range(n_slats):
        sy = y_lo + 0.18 + (y_hi - y_lo - 0.36) * ((k + 0.5) / n_slats)
        add_oriented_box(
            batch, zone,
            (x_wall + s * 0.14, sy, 0.5 * (z_lo + z_hi)),
            (0.20, 0.036, (z_hi - z_lo) - 0.26),
            mat_duct, roll_z=s * 0.48, bevel=0.006,
        )


def add_tactical_console(
    batch: ZoneBatcher,
    zone: str,
    cx: float,
    y_floor: float,
    cz: float,
    facing_yaw: float,
    mat_steel: bpy.types.Material,
    mat_plate: bpy.types.Material,
    mat_screen: bpy.types.Material,
    mat_hazard: bpy.types.Material,
    screen_quads: tuple[int, int, int] = (0, 1, 2),
) -> None:
    """Angled triple-monitor dark-steel tactical command console with glowing CRT/LCD telemetry."""
    QUAD_UVS = [
        (0.0, 0.5, 0.5, 1.0),  # 0: Reactor Core Thermal
        (0.5, 0.5, 1.0, 1.0),  # 1: 3-Floor Breach Map
        (0.0, 0.0, 0.5, 0.5),  # 2: Power Grid / Relays
        (0.5, 0.0, 1.0, 0.5),  # 3: Pack-a-Punch Aether
    ]
    # Heavy bolted cabinet base & sloped keyboard desk
    add_oriented_box(batch, zone, (cx, y_floor + 0.44, cz), (2.10, 0.88, 0.68), mat_steel, yaw_y=facing_yaw, bevel=0.022)
    add_oriented_box(batch, zone, (cx, y_floor + 0.12, cz + 0.35), (1.96, 0.11, 0.03), mat_hazard, yaw_y=facing_yaw, bevel=0.004, uv_scale=1.6)
    add_oriented_box(batch, zone, (cx, y_floor + 0.90, cz + 0.08), (2.18, 0.08, 0.82), mat_plate, yaw_y=facing_yaw, pitch_x=0.14, bevel=0.015)
    # Recessed back telemetry monitor cowl + 3 distinct angled monitors
    add_oriented_box(batch, zone, (cx, y_floor + 1.24, cz - 0.16), (2.14, 0.64, 0.24), mat_steel, yaw_y=facing_yaw, bevel=0.02)
    for i, dx in enumerate((-0.66, 0.0, 0.66)):
        ang_off = -0.14 if dx < 0 else (0.14 if dx > 0 else 0.0)
        sx = cx + math.cos(facing_yaw) * dx
        sz = cz - math.sin(facing_yaw) * dx
        add_oriented_box(batch, zone, (sx, y_floor + 1.26, sz - 0.02), (0.60, 0.44, 0.08), mat_steel, yaw_y=facing_yaw + ang_off, pitch_x=-0.16, bevel=0.01)
        add_oriented_box(
            batch, zone, (sx, y_floor + 1.26, sz + 0.025), (0.52, 0.36, 0.015), mat_screen,
            yaw_y=facing_yaw + ang_off, pitch_x=-0.16, bevel=0.002, ao_mode="none",
            uv_rect=QUAD_UVS[screen_quads[i] % 4],
        )


def add_server_rack(
    batch: ZoneBatcher,
    zone: str,
    cx: float,
    y_floor: float,
    cz: float,
    facing_x_sign: float,
    mat_steel: bpy.types.Material,
    mat_rack_front: bpy.types.Material,
) -> None:
    """Full-height industrial server rack cabinet with perforated LED door & top fan shroud."""
    add_box(batch, zone, cx - 0.42, cx + 0.42, y_floor, y_floor + 2.28, cz - 0.46, cz + 0.46, mat_steel, bevel=0.022)
    add_box(batch, zone, cx - 0.36, cx + 0.36, y_floor + 2.28, y_floor + 2.44, cz - 0.38, cz + 0.38, mat_steel, bevel=0.015)
    # Perforated blinking-LED front rack door facing inward
    fx = cx + facing_x_sign * 0.425
    add_decal_quad(
        batch, zone, (fx, y_floor + 1.14, cz), 0.78, 2.08,
        "+x" if facing_x_sign > 0 else "-x", mat_rack_front,
    )


def add_cable_tray(
    batch: ZoneBatcher,
    zone: str,
    axis: str,
    fixed_coord: float,
    span_lo: float,
    span_hi: float,
    y_tray: float,
    y_ceil: float,
    mat_steel: bpy.types.Material,
    mat_cable: bpy.types.Material,
    width: float = 0.56,
) -> None:
    """Overhead steel ladder cable tray with bundled insulated cables & threaded ceiling hangers."""
    hw = width * 0.5
    n_rungs = max(4, int((span_hi - span_lo) / 0.85))
    if axis == "z":
        # Runs along Z at X = fixed_coord
        for dx in (-hw, hw):
            add_box(batch, zone, fixed_coord + dx - 0.03, fixed_coord + dx + 0.03, y_tray, y_tray + 0.11, span_lo, span_hi, mat_steel, bevel=0.006, ao_mode="soffit")
        for i in range(n_rungs + 1):
            pz = span_lo + (span_hi - span_lo) * (i / n_rungs)
            add_box(batch, zone, fixed_coord - hw, fixed_coord + hw, y_tray, y_tray + 0.03, pz - 0.02, pz + 0.02, mat_steel, ao_mode="soffit")
            if i % 3 == 0:
                for dx in (-hw, hw):
                    add_cylinder_between(batch, zone, (fixed_coord + dx, y_tray + 0.10, pz), (fixed_coord + dx, y_ceil, pz), 0.016, 6, mat_steel, ao_mode="soffit")
        for dx, r in ((-0.15, 0.042), (0.0, 0.052), (0.15, 0.038)):
            add_cylinder_between(batch, zone, (fixed_coord + dx, y_tray + 0.055, span_lo), (fixed_coord + dx, y_tray + 0.055, span_hi), r, 8, mat_cable, ao_mode="soffit")
    else:
        for dz in (-hw, hw):
            add_box(batch, zone, span_lo, span_hi, y_tray, y_tray + 0.11, fixed_coord + dz - 0.03, fixed_coord + dz + 0.03, mat_steel, bevel=0.006, ao_mode="soffit")
        for i in range(n_rungs + 1):
            px = span_lo + (span_hi - span_lo) * (i / n_rungs)
            add_box(batch, zone, px - 0.02, px + 0.02, y_tray, y_tray + 0.03, fixed_coord - hw, fixed_coord + hw, mat_steel, ao_mode="soffit")
            if i % 3 == 0:
                for dz in (-hw, hw):
                    add_cylinder_between(batch, zone, (px, y_tray + 0.10, fixed_coord + dz), (px, y_ceil, fixed_coord + dz), 0.016, 6, mat_steel, ao_mode="soffit")
        for dz, r in ((-0.15, 0.042), (0.0, 0.052), (0.15, 0.038)):
            add_cylinder_between(batch, zone, (span_lo, y_tray + 0.055, fixed_coord + dz), (span_hi, y_tray + 0.055, fixed_coord + dz), r, 8, mat_cable, ao_mode="soffit")


def add_ramp_staircase(
    batch: ZoneBatcher,
    zone: str,
    name: str,
    min_x: float,
    max_x: float,
    z_start: float,
    z_end: float,
    y_start: float,
    y_end: float,
    mat_steps: bpy.types.Material,
    mat_steel: bpy.types.Material,
    mat_trim: bpy.types.Material,
    surfaces_out: list[dict],
    colliders_out: list[dict],
    num_steps: int = 18,
) -> None:
    """
    Upgraded AAA industrial steel staircase:
      - Exact bit-identical JSON walkable ramp surface + stair_rail colliders for AI parity!
      - Crisp fine anti-slip treads + beveled nosing lips + heavy inclined C-channel stringers
      - Continuous smooth dark-steel UNDERSIDE SOFFIT + cross-ribs (kills stretched serrated
        ceiling seen in baseline `bevy_04`!).
    """
    z_lo = min(z_start, z_end)
    z_hi = max(z_start, z_end)
    y_at_zlo = y_start if z_start <= z_end else y_end
    y_at_zhi = y_end if z_start <= z_end else y_start

    surfaces_out.append(
        {
            "id": name,
            "kind": "ramp",
            "min_x": round(min_x, 3),
            "max_x": round(max_x, 3),
            "min_z": round(z_lo, 3),
            "max_z": round(z_hi, 3),
            "y_min_z": round(y_at_zlo, 3),
            "y_max_z": round(y_at_zhi, 3),
            "floor": 1 if max(y_start, y_end) > 2.0 else -1,
        }
    )

    dz = (z_end - z_start) / num_steps
    dy = (y_end - y_start) / num_steps
    step_thick = max(0.14, abs(dy) * 0.65 + 0.06)
    for i in range(num_steps):
        za = z_start + dz * i
        zb = z_start + dz * (i + 1)
        yt = y_start + dy * (i + 1)
        add_box(
            batch, zone, min_x + 0.12, max_x - 0.12, yt - step_thick, yt,
            min(za, zb) - 0.02, max(za, zb) + 0.02, mat_steps, bevel=0.012, ao_mode="floor",
        )
        # Thin brushed steel anti-slip tread nosing lip
        z_nose = za if (y_end > y_start) else zb
        add_box(
            batch, zone, min_x + 0.14, max_x - 0.14, yt - 0.025, yt + 0.005,
            z_nose - 0.025, z_nose + 0.025, mat_trim, bevel=0.004, ao_mode="floor",
        )

    # Continuous smooth structural dark-steel underside soffit plate (kills stretched serrated underside!)
    cx_stair = 0.5 * (min_x + max_x)
    w_stair = (max_x - min_x) - 0.04
    add_beam_between(
        batch, zone,
        (cx_stair, y_start - 0.32, z_start),
        (cx_stair, y_end - 0.32, z_end),
        w_stair, 0.16, mat_steel, bevel=0.012, ao_mode="soffit",
    )
    # Transverse underside structural I-ribs every 4 steps
    for p in range(2, num_steps, 4):
        t = p / num_steps
        pz = z_start + (z_end - z_start) * t
        py = y_start + (y_end - y_start) * t
        add_box(batch, zone, min_x + 0.04, max_x - 0.04, py - 0.46, py - 0.30, pz - 0.07, pz + 0.07, mat_steel, bevel=0.008, ao_mode="soffit")

    # Inclined heavy side C-channel stringers + dual handrails + stanchions
    for side_idx, sx in enumerate((min_x + 0.06, max_x - 0.06)):
        add_beam_between(batch, zone, (sx, y_start - 0.16, z_start), (sx, y_end - 0.16, z_end), 0.14, 0.38, mat_steel, bevel=0.012)
        add_beam_between(batch, zone, (sx, y_start + 1.02, z_start), (sx, y_end + 1.02, z_end), 0.085, 0.075, mat_trim, bevel=0.01)
        add_beam_between(batch, zone, (sx, y_start + 0.56, z_start), (sx, y_end + 0.56, z_end), 0.055, 0.055, mat_steel, bevel=0.006)
        for p in range(0, num_steps + 1, 3):
            t = p / num_steps
            pz = z_start + (z_end - z_start) * t
            py = y_start + (y_end - y_start) * t
            add_box(batch, zone, sx - 0.04, sx + 0.04, py - 0.12, py + 1.04, pz - 0.04, pz + 0.04, mat_steel, bevel=0.008)

        # 4 overlapping slope-hugging stair_rail segments so Floor 0 under-stair corridors
        # remain cleanly walkable (headroom >= 1.95m) while keeping elevated stair/ramp edges 100% guarded!
        for seg_idx in range(4):
            t0, t1 = seg_idx / 4.0, (seg_idx + 1) / 4.0
            za = z_start + (z_end - z_start) * t0
            zb = z_start + (z_end - z_start) * t1
            ya = y_start + (y_end - y_start) * t0
            yb = y_start + (y_end - y_start) * t1
            colliders_out.append(
                {
                    "id": f"{name}_guard_col_{side_idx}_{seg_idx}",
                    "tag": "stair_rail",
                    "min_x": round(sx - 0.08, 3),
                    "max_x": round(sx + 0.08, 3),
                    "min_y": round(min(ya, yb) - 0.15, 3),
                    "max_y": round(max(ya, yb) + 1.15, 3),
                    "min_z": round(min(za, zb), 3),
                    "max_z": round(max(za, zb), 3),
                    "blocks_bullets": False,
                }
            )


def add_railing(
    batch: ZoneBatcher,
    zone: str,
    name: str,
    min_x: float,
    max_x: float,
    y_floor: float,
    min_z: float,
    max_z: float,
    mat_steel: bpy.types.Material,
    mat_trim: bpy.types.Material,
    colliders_out: list[dict],
) -> None:
    """Heavy industrial steel guardrail with bolted base flanges & gussets (bullets pass freely!)."""
    along_x = (max_x - min_x) >= (max_z - min_z)
    add_box(batch, zone, min_x, max_x, y_floor + 0.99, y_floor + 1.055, min_z, max_z, mat_trim, bevel=0.012)
    add_box(batch, zone, min_x, max_x, y_floor + 0.64, y_floor + 0.685, min_z, max_z, mat_steel, bevel=0.006)
    add_box(batch, zone, min_x, max_x, y_floor + 0.36, y_floor + 0.405, min_z, max_z, mat_steel, bevel=0.006)
    add_box(batch, zone, min_x, max_x, y_floor, y_floor + 0.16, min_z, max_z, mat_steel, bevel=0.008)

    span = (max_x - min_x) if along_x else (max_z - min_z)
    n_posts = max(2, int(round(span / 1.8)) + 1)
    for i in range(n_posts):
        t = i / max(1, n_posts - 1)
        if along_x:
            px = min_x + (max_x - min_x) * t
            cz = 0.5 * (min_z + max_z)
            add_box(batch, zone, px - 0.044, px + 0.044, y_floor, y_floor + 1.05, cz - 0.044, cz + 0.044, mat_steel, bevel=0.008)
            add_box(batch, zone, px - 0.09, px + 0.09, y_floor, y_floor + 0.048, cz - 0.09, cz + 0.09, mat_steel, bevel=0.006)
        else:
            cx = 0.5 * (min_x + max_x)
            pz = min_z + (max_z - min_z) * t
            add_box(batch, zone, cx - 0.044, cx + 0.044, y_floor, y_floor + 1.05, pz - 0.044, pz + 0.044, mat_steel, bevel=0.008)
            add_box(batch, zone, cx - 0.09, cx + 0.09, y_floor, y_floor + 0.048, pz - 0.09, pz + 0.09, mat_steel, bevel=0.006)

    colliders_out.append(
        {
            "id": f"{name}_col",
            "tag": "railing",
            "min_x": round(min_x - 0.05, 3),
            "max_x": round(max_x + 0.05, 3),
            "min_y": round(y_floor, 3),
            "max_y": round(y_floor + 1.15, 3),
            "min_z": round(min_z - 0.05, 3),
            "max_z": round(max_z + 0.05, 3),
            "blocks_bullets": False,
        }
    )


def add_concrete_pillar(
    batch: ZoneBatcher,
    zone: str,
    name: str,
    cx: float,
    cz: float,
    y_bot: float,
    y_top: float,
    half_w: float,
    mat_conc: bpy.types.Material,
    mat_steel: bpy.types.Material,
    mat_trim: bpy.types.Material,
    mat_hazard: bpy.types.Material,
    colliders_out: list[dict],
    multi_tier: bool = False,
) -> None:
    """Monumental beveled concrete pillar with steel corner armor, plinth, capital, floor collars & chevron bumpers!"""
    add_box(
        batch, zone, cx - half_w, cx + half_w, y_bot, y_top, cz - half_w, cz + half_w,
        mat_conc, bevel=0.06, colliders_out=colliders_out, collider_id=f"{name}_shaft",
        blocks_bullets=True, tag="pillar",
    )
    # Heavy bolted steel plinth base & capital collar
    add_box(batch, zone, cx - half_w - 0.12, cx + half_w + 0.12, y_bot, y_bot + 0.52, cz - half_w - 0.12, cz + half_w + 0.12, mat_steel, bevel=0.04)
    add_box(batch, zone, cx - half_w - 0.07, cx + half_w + 0.07, y_bot + 0.52, y_bot + 0.66, cz - half_w - 0.07, cz + half_w + 0.07, mat_trim, bevel=0.02)
    add_box(batch, zone, cx - half_w - 0.14, cx + half_w + 0.14, y_top - 0.44, y_top, cz - half_w - 0.14, cz + half_w + 0.14, mat_steel, bevel=0.04)
    # Armored vertical corner angle-irons catching metallic rim highlights along entire height
    for dx in (-1.0, 1.0):
        for dz in (-1.0, 1.0):
            ax = cx + dx * (half_w - 0.01)
            az = cz + dz * (half_w - 0.01)
            add_box(batch, zone, ax - 0.05, ax + 0.05, y_bot + 0.50, y_top - 0.40, az - 0.05, az + 0.05, mat_steel, bevel=0.012)
    # Weathered hazard chevron bumper wrap at shoulder height on every floor level this column spans!
    collar_ys = [y_bot]
    if multi_tier:
        collar_ys = [Y_SUB, Y_GND, Y_UP]
    for cy in collar_ys:
        if cy + 1.75 < y_top:
            add_box(batch, zone, cx - half_w - 0.05, cx + half_w + 0.05, cy + 1.25, cy + 1.48, cz - half_w - 0.05, cz + half_w + 0.05, mat_steel, bevel=0.012)
            add_box(batch, zone, cx - half_w - 0.06, cx + half_w + 0.06, cy + 1.30, cy + 1.43, cz - half_w - 0.06, cz + half_w + 0.06, mat_hazard, bevel=0.004, uv_scale=1.55)
        if multi_tier and cy > y_bot:
            # Heavy bolted steel transition collar cuff where column pierces floor/catwalk deck
            add_box(batch, zone, cx - half_w - 0.13, cx + half_w + 0.13, cy - 0.36, cy + 0.14, cz - half_w - 0.13, cz + half_w + 0.13, mat_steel, bevel=0.025)


def add_wall_pilasters_and_trim(
    batch: ZoneBatcher,
    zone: str,
    axis: str,
    fixed_coord: float,
    inward_sign: float,
    span_lo: float,
    span_hi: float,
    y_bot: float,
    y_top: float,
    step: float,
    mat_steel: bpy.types.Material,
    mat_plate: bpy.types.Material,
    mat_trim: bpy.types.Material,
    mat_light: bpy.types.Material | None = None,
) -> None:
    """Heavy steel wainscoting, chamfered floor plinth, dual conduit rails, buttress ribs & REAL caged sconces!"""
    depth = 0.15
    w_lo = fixed_coord if inward_sign > 0 else fixed_coord - depth
    w_hi = fixed_coord + depth if inward_sign > 0 else fixed_coord

    # Armored steel dado wainscoting + beveled top cap + dual horizontal cable conduits
    if axis == "x":
        add_box(batch, zone, w_lo, w_hi, y_bot, y_bot + 0.88, span_lo, span_hi, mat_steel, bevel=0.02)
        add_box(batch, zone, w_lo, w_hi, y_bot + 0.88, y_bot + 0.96, span_lo, span_hi, mat_trim, bevel=0.012)
        add_box(batch, zone, w_lo, w_hi, y_bot + 2.86, y_bot + 3.00, span_lo, span_hi, mat_steel, bevel=0.01)
        if y_top - y_bot > 5.0:
            add_box(batch, zone, w_lo, w_hi, y_bot + 4.10, y_bot + 4.55, span_lo, span_hi, mat_steel, bevel=0.02)
    else:
        add_box(batch, zone, span_lo, span_hi, y_bot, y_bot + 0.88, w_lo, w_hi, mat_steel, bevel=0.02)
        add_box(batch, zone, span_lo, span_hi, y_bot + 0.88, y_bot + 0.96, w_lo, w_hi, mat_trim, bevel=0.012)
        add_box(batch, zone, span_lo, span_hi, y_bot + 2.86, y_bot + 3.00, w_lo, w_hi, mat_steel, bevel=0.01)
        if y_top - y_bot > 5.0:
            add_box(batch, zone, span_lo, span_hi, y_bot + 4.10, y_bot + 4.55, w_lo, w_hi, mat_steel, bevel=0.02)

    # Vertical structural I-beam buttress ribs + REAL caged industrial sconces (ZERO bare glowing boxes!)
    p_depth = 0.28
    p_lo = fixed_coord if inward_sign > 0 else fixed_coord - p_depth
    p_hi = fixed_coord + p_depth if inward_sign > 0 else fixed_coord
    count = max(2, int((span_hi - span_lo) / step))
    for i in range(count + 1):
        pos = span_lo + (span_hi - span_lo) * (i / count)
        if axis == "x":
            add_box(batch, zone, p_lo, p_hi, y_bot, y_top, pos - 0.20, pos + 0.20, mat_steel, bevel=0.025)
            add_box(batch, zone, min(fixed_coord, fixed_coord + inward_sign * 0.34), max(fixed_coord, fixed_coord + inward_sign * 0.34),
                    y_bot, y_bot + 0.42, pos - 0.24, pos + 0.24, mat_plate, bevel=0.018)
        else:
            add_box(batch, zone, pos - 0.20, pos + 0.20, y_bot, y_top, p_lo, p_hi, mat_steel, bevel=0.025)
            add_box(batch, zone, pos - 0.24, pos + 0.24, y_bot, y_bot + 0.42,
                    min(fixed_coord, fixed_coord + inward_sign * 0.34), max(fixed_coord, fixed_coord + inward_sign * 0.34), mat_plate, bevel=0.018)

        if mat_light is not None and i < count and (i % 2 == 0):
            mid = pos + (span_hi - span_lo) / (2.0 * count)
            add_caged_wall_sconce(
                batch, zone, axis, fixed_coord, inward_sign, mid,
                y_center=y_bot + 3.30, y_conduit_target=y_bot + 2.94,
                mat_steel=mat_steel, mat_plate=mat_plate, mat_bulb=mat_light,
            )


def add_slab(
    batch: ZoneBatcher,
    zone: str,
    name: str,
    min_x: float,
    max_x: float,
    y_top: float,
    thickness: float,
    min_z: float,
    max_z: float,
    mat: bpy.types.Material,
    surfaces_out: list[dict],
    floor_idx: int,
    bevel: float = 0.02,
) -> None:
    add_box(batch, zone, min_x, max_x, y_top - thickness, y_top, min_z, max_z, mat, bevel=bevel, ao_mode="floor")
    surfaces_out.append(
        {
            "id": name,
            "kind": "flat",
            "min_x": round(min_x, 3),
            "max_x": round(max_x, 3),
            "min_z": round(min_z, 3),
            "max_z": round(max_z, 3),
            "y_min_z": round(y_top, 3),
            "y_max_z": round(y_top, 3),
            "floor": floor_idx,
        }
    )


def build_standalone_cylinder(
    name: str,
    x: float,
    y_bot: float,
    y_top: float,
    z: float,
    radius: float,
    segments: int,
    mat: bpy.types.Material,
) -> bpy.types.Object:
    """Standalone unbatched named glTF node with clean cylindrical UVs (for `@render-eng` WGSL shader hooks!)."""
    h = max(0.05, y_top - y_bot)
    cy = 0.5 * (y_bot + y_top)
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=segments,
        radius1=radius, radius2=radius, depth=h,
    )
    ngons = [f for f in bm.faces if len(f.verts) > 4]
    if ngons:
        bmesh.ops.triangulate(bm, faces=ngons)
    uv_layer = bm.loops.layers.uv.verify()
    half_h = h * 0.5
    for face in bm.faces:
        for loop in face.loops:
            co = loop.vert.co
            u = (math.atan2(co.y, co.x) / math.tau) % 1.0
            v = (co.z + half_h) / h
            loop[uv_layer].uv = (u, v)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    for p in mesh.polygons:
        p.use_smooth = True
    obj = bpy.data.objects.new(name, mesh)
    obj.location = w2b(x, cy, z)
    obj.data.materials.append(mat)
    bpy.context.scene.collection.objects.link(obj)
    return obj


# =============================================================================
# Main AAA Facility Lazarus Architectural Builder
# =============================================================================
def build_facility_lazarus() -> None:
    clear_scene()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lib = MaterialLibrary(max_dim=1024)
    batch = ZoneBatcher()

    # 1. Calibrated Real Poly Haven ORM PBR Materials (aligned 1:1 with @render-eng #18 SSR=0.22 & 8-mip IBL!)
    mat_wall = lib.make_pbr_material(
        "MatBunkerConcreteWall", "concrete_wall_006", tint=(0.52, 0.55, 0.58),
        rough_mult=1.00, rough_min=0.78, rough_max=0.90, metallic_override=0.00, normal_strength=1.10, uv_scale=0.26,
    )
    # DRY matte bunker concrete floor (kills ice-rink mirror reflections!)
    mat_floor = lib.make_pbr_material(
        "MatBunkerConcreteFloor", "concrete_floor_damaged_01", tint=(0.48, 0.51, 0.54),
        rough_mult=0.94, rough_min=0.74, rough_max=0.90, metallic_override=0.00, normal_strength=1.05, uv_scale=0.25,
    )
    mat_vault_floor = lib.make_pbr_material(
        "MatVaultAsphalt", "asphalt_02", tint=(0.38, 0.42, 0.46),
        rough_mult=0.92, rough_min=0.72, rough_max=0.88, metallic_override=0.00, normal_strength=1.15, uv_scale=0.28,
    )
    # Crisp fine industrial steel grating (uv_scale 0.85 kills giant blurry lugs & moiré!)
    mat_catwalk = lib.make_pbr_material(
        "MatCatwalkGrate", "metal_grate_rusty", tint=(0.48, 0.52, 0.56),
        rough_mult=0.66, rough_min=0.46, rough_max=0.64, metallic_override=0.78, normal_strength=1.00, uv_scale=0.85,
    )
    mat_plate = lib.make_pbr_material(
        "MatHeavySteelPlate", "metal_plate_02", tint=(0.40, 0.44, 0.50),
        rough_mult=0.62, rough_min=0.42, rough_max=0.56, metallic_override=0.78, normal_strength=0.95, uv_scale=0.44,
    )
    mat_dark_steel = lib.make_pbr_material(
        "MatStructuralSteel", "metal_plate_02", tint=(0.21, 0.24, 0.28),
        rough_mult=0.56, rough_min=0.38, rough_max=0.52, metallic_override=0.84, normal_strength=0.90, uv_scale=0.55,
    )
    mat_rust = lib.make_pbr_material(
        "MatCorrodedBulkhead", "rust_coarse_01", tint=(0.48, 0.40, 0.34),
        rough_mult=0.90, rough_min=0.72, rough_max=0.88, metallic_override=0.54, normal_strength=1.10, uv_scale=0.36,
    )
    mat_corrug = lib.make_pbr_material(
        "MatCorrugatedDuct", "corrugated_iron_02", tint=(0.40, 0.44, 0.48),
        rough_mult=0.62, rough_min=0.44, rough_max=0.58, metallic_override=0.80, normal_strength=0.95, uv_scale=0.34,
    )
    mat_trim = lib.make_pbr_material(
        "MatBrushedRailTrim", "metal_plate_02", tint=(0.48, 0.44, 0.36),
        rough_mult=0.48, rough_min=0.38, rough_max=0.48, metallic_override=0.82, normal_strength=0.75, uv_scale=0.65,
    )
    mat_copper = lib.make_pbr_material(
        "MatCopperInductor", "metal_plate_02", tint=(0.76, 0.42, 0.20),
        rough_mult=0.40, rough_min=0.28, rough_max=0.40, metallic_override=0.92, normal_strength=0.60, uv_scale=0.90,
    )
    mat_cable = lib.make_pbr_material(
        "MatRubberCable", "asphalt_02", tint=(0.045, 0.050, 0.058),
        rough_mult=0.88, rough_min=0.74, rough_max=0.86, metallic_override=0.04, normal_strength=0.65, uv_scale=1.40,
    )
    mat_sandbag = lib.make_pbr_material(
        "MatSandbagFabric", "concrete_wall_006", tint=(0.44, 0.40, 0.32),
        rough_mult=0.96, rough_min=0.84, rough_max=0.95, metallic_override=0.00, normal_strength=0.95, uv_scale=1.35,
    )
    mat_valve_red = lib.make_pbr_material(
        "MatValveRed", "rust_coarse_01", tint=(0.74, 0.14, 0.10),
        rough_mult=0.58, rough_min=0.42, rough_max=0.58, metallic_override=0.45, normal_strength=0.70, uv_scale=1.20,
    )
    mat_coolant_sump = lib.make_pbr_material(
        "MatCoolantSumpSSR", "concrete_floor_damaged_01", tint=(0.05, 0.20, 0.24),
        rough_mult=0.14, rough_min=0.08, rough_max=0.14, metallic_override=0.08, normal_strength=0.25, uv_scale=0.60,
    )

    # Procedural Industrial Horror Atlases (zero external downloads!)
    mat_hazard = lib.make_hazard_chevron_material("MatHazardChevron", uv_scale=1.0)
    mat_console = lib.make_console_telemetry_material("MatConsoleTelemetry", strength=2.2)
    mat_rack = lib.make_server_rack_material("MatServerRackFront")
    mat_puddle = lib.make_wet_puddle_material("MatWetPuddleSSR")
    mat_decal = lib.make_decal_atlas_material("MatDecalAtlas")
    mat_glass = lib.make_glass_material("MatReactorGlass", (0.26, 0.58, 0.68), alpha=0.16, roughness=0.08)
    mat_bio_glass = lib.make_glass_material("MatBioVatGlass", (0.20, 0.72, 0.38), alpha=0.24, roughness=0.08)

    # Controlled Non-Clipping HDR Emissives (2.1-2.8 -> rich color under ACES without whiteout!)
    mat_reactor_core = lib.make_emissive_material("MatReactorPlasmaShaderTarget", (0.04, 0.62, 0.92), strength=2.4, roughness=0.12)
    mat_glow_bio = lib.make_emissive_material("MatGlowBioFluid", (0.06, 0.68, 0.30), strength=2.1)
    mat_glow_sodium = lib.make_emissive_material("MatGlowSodiumTube", (0.98, 0.62, 0.22), strength=2.6)
    mat_glow_mercury = lib.make_emissive_material("MatGlowMercuryTube", (0.62, 0.80, 0.98), strength=2.5)
    mat_glow_red = lib.make_emissive_material("MatGlowBeaconRed", (0.96, 0.10, 0.08), strength=2.7)
    mat_glow_amber = lib.make_emissive_material("MatGlowAmberPip", (0.96, 0.48, 0.06), strength=2.4)
    mat_louver_back = lib.make_emissive_material("MatLouverBackGlow", (0.36, 0.58, 0.78), strength=1.8)

    batch.mark_no_ao(
        mat_console, mat_rack, mat_puddle, mat_decal, mat_glass, mat_bio_glass,
        mat_reactor_core, mat_glow_bio, mat_glow_sodium, mat_glow_mercury,
        mat_glow_red, mat_glow_amber, mat_louver_back, mat_coolant_sump,
    )

    surfaces: list[dict] = []
    colliders: list[dict] = []
    doors: list[dict] = []
    lights: list[dict] = []
    props: list[dict] = []

    # =========================================================================
    # 1. FLOOR SLABS (3 VERTICAL TIERS — 100% BIT-EXACT WALKABLE SURFACES!)
    # =========================================================================
    add_slab(batch, "courtyard", "slab_courtyard", -14.0, 14.0, Y_GND, 0.45, 6.5, 24.0, mat_floor, surfaces, 0)
    add_slab(batch, "armory", "slab_armory", -22.0, -14.0, Y_GND, 0.45, -8.0, 18.0, mat_plate, surfaces, 0)
    add_slab(batch, "biolab", "slab_biolab", 14.0, 22.0, Y_GND, 0.45, -8.0, 18.0, mat_floor, surfaces, 0)
    add_slab(batch, "atrium", "slab_atrium_w", -14.0, -9.5, Y_GND, 0.42, -12.0, 6.5, mat_floor, surfaces, 0)
    add_slab(batch, "atrium", "slab_atrium_e", 9.5, 14.0, Y_GND, 0.42, -12.0, 6.5, mat_floor, surfaces, 0)
    add_slab(batch, "bridge", "slab_center_bridge", -2.4, 2.4, Y_GND, 0.36, -12.0, 6.5, mat_catwalk, surfaces, 0)
    add_slab(batch, "generator", "slab_generator_w", -14.0, -9.6, Y_GND, 0.45, -28.0, -12.0, mat_floor, surfaces, 0)
    add_slab(batch, "generator", "slab_generator_c", -6.4, 6.4, Y_GND, 0.45, -28.0, -12.0, mat_floor, surfaces, 0)
    add_slab(batch, "generator", "slab_generator_e", 9.6, 14.0, Y_GND, 0.45, -28.0, -12.0, mat_floor, surfaces, 0)
    add_slab(batch, "generator", "slab_generator_n", -14.0, 14.0, Y_GND, 0.45, -28.0, -16.5, mat_floor, surfaces, 0)
    add_slab(batch, "vault", "slab_reactor_vault", -14.0, 14.0, Y_SUB, 0.60, -12.5, 7.5, mat_vault_floor, surfaces, -1)
    add_slab(batch, "catwalk_w", "slab_catwalk_w", -14.0, -9.8, Y_UP, 0.28, -12.5, 2.0, mat_catwalk, surfaces, 1)
    add_slab(batch, "catwalk_e", "slab_catwalk_e", 9.8, 14.0, Y_UP, 0.28, -12.5, 2.0, mat_catwalk, surfaces, 1)
    add_slab(batch, "overlook", "slab_command_overlook", -14.0, 14.0, Y_UP, 0.34, -18.5, -12.0, mat_plate, surfaces, 1)

    # =========================================================================
    # 2. INDUSTRIAL STAIRCASES & DESCENT RAMPS (SMOOTH STEEL SOFFITS!)
    # =========================================================================
    add_ramp_staircase(batch, "stairs", "stair_up_west", -13.6, -10.4, 12.0, 2.0, Y_GND, Y_UP, mat_catwalk, mat_dark_steel, mat_trim, surfaces, colliders, num_steps=18)
    add_ramp_staircase(batch, "stairs", "stair_up_east", 10.4, 13.6, 12.0, 2.0, Y_GND, Y_UP, mat_catwalk, mat_dark_steel, mat_trim, surfaces, colliders, num_steps=18)
    add_ramp_staircase(batch, "stairs", "ramp_down_west", -9.6, -6.4, -16.5, -6.5, Y_GND, Y_SUB, mat_plate, mat_dark_steel, mat_trim, surfaces, colliders, num_steps=16)
    add_ramp_staircase(batch, "stairs", "ramp_down_east", 6.4, 9.6, -16.5, -6.5, Y_GND, Y_SUB, mat_plate, mat_dark_steel, mat_trim, surfaces, colliders, num_steps=16)

    # =========================================================================
    # 3. GUARDRAILS & RECESSED CHEVRON DROP-LEDGE CURBS (ZERO BLINDING BARS!)
    # =========================================================================
    add_railing(batch, "catwalk_w", "rail_up_w_s", -9.92, -9.80, Y_UP, -3.0, 1.8, mat_dark_steel, mat_trim, colliders)
    add_railing(batch, "catwalk_w", "rail_up_w_n", -9.92, -9.80, Y_UP, -12.0, -5.8, mat_dark_steel, mat_trim, colliders)
    add_railing(batch, "catwalk_e", "rail_up_e_s", 9.80, 9.92, Y_UP, -3.0, 1.8, mat_dark_steel, mat_trim, colliders)
    add_railing(batch, "catwalk_e", "rail_up_e_n", 9.80, 9.92, Y_UP, -12.0, -5.8, mat_dark_steel, mat_trim, colliders)
    add_railing(batch, "overlook", "rail_overlook_sw", -9.8, -1.8, Y_UP, -12.12, -12.0, mat_dark_steel, mat_trim, colliders)
    add_railing(batch, "overlook", "rail_overlook_se", 1.8, 9.8, Y_UP, -12.12, -12.0, mat_dark_steel, mat_trim, colliders)
    add_railing(batch, "overlook", "rail_overlook_n", -13.8, 13.8, Y_UP, -18.5, -18.38, mat_dark_steel, mat_trim, colliders)

    # Upgraded weathered hazard-chevron drop-ledge curbs + tiny hooded amber marker pips!
    add_drop_ledge_curb(batch, "catwalk_w", -10.06, -9.78, Y_UP, -5.7, -3.1, mat_dark_steel, mat_hazard, mat_glow_amber)
    add_drop_ledge_curb(batch, "catwalk_e", 9.78, 10.06, Y_UP, -5.7, -3.1, mat_dark_steel, mat_hazard, mat_glow_amber)
    add_drop_ledge_curb(batch, "overlook", -1.7, 1.7, Y_UP, -12.24, -11.96, mat_dark_steel, mat_hazard, mat_glow_amber)

    add_railing(batch, "atrium", "rail_pit_w_n", -9.62, -9.50, Y_GND, -11.8, -3.8, mat_dark_steel, mat_trim, colliders)
    add_railing(batch, "atrium", "rail_pit_w_s", -9.62, -9.50, Y_GND, -1.0, 6.4, mat_dark_steel, mat_trim, colliders)
    add_railing(batch, "atrium", "rail_pit_e_n", 9.50, 9.62, Y_GND, -11.8, -3.8, mat_dark_steel, mat_trim, colliders)
    add_railing(batch, "atrium", "rail_pit_e_s", 9.50, 9.62, Y_GND, -1.0, 6.4, mat_dark_steel, mat_trim, colliders)
    add_railing(batch, "atrium", "rail_pit_s_w", -9.5, -2.4, Y_GND, 6.45, 6.57, mat_dark_steel, mat_trim, colliders)
    add_railing(batch, "atrium", "rail_pit_s_e", 2.4, 9.5, Y_GND, 6.45, 6.57, mat_dark_steel, mat_trim, colliders)
    add_railing(batch, "bridge", "rail_bridge_w", -2.42, -2.30, Y_GND, -11.5, 6.0, mat_dark_steel, mat_trim, colliders)
    add_railing(batch, "bridge", "rail_bridge_e", 2.30, 2.42, Y_GND, -11.5, 6.0, mat_dark_steel, mat_trim, colliders)

    # Ground Atrium pit drop-ledge hazard curbs
    add_drop_ledge_curb(batch, "atrium", -9.76, -9.48, Y_GND, -3.7, -1.1, mat_dark_steel, mat_hazard, mat_glow_amber)
    add_drop_ledge_curb(batch, "atrium", 9.48, 9.76, Y_GND, -3.7, -1.1, mat_dark_steel, mat_hazard, mat_glow_amber)

    # =========================================================================
    # 4. PERIMETER WALLS, BULKHEADS & BLAST DOORS (100% BIT-EXACT COLLIDERS!)
    # =========================================================================
    T = 0.65
    add_box(batch, "courtyard", -14.5, 14.5, Y_GND, Y_UP + 0.6, 24.0, 24.0 + T, mat_wall, bevel=0.04, colliders_out=colliders, collider_id="wall_south_outer")
    add_box(batch, "generator", -14.5, 14.5, Y_GND, Y_TOP, -28.0 - T, -28.0, mat_wall, bevel=0.04, colliders_out=colliders, collider_id="wall_north_outer")
    add_box(batch, "vault", -14.5, 14.5, Y_SUB, Y_GND, 7.2, 7.8, mat_wall, colliders_out=colliders, collider_id="wall_vault_south")
    add_box(batch, "vault", -14.5, -9.6, Y_SUB, Y_GND, -12.6, -12.0, mat_wall, colliders_out=colliders, collider_id="wall_vault_north_w")
    add_box(batch, "vault", -6.4, 6.4, Y_SUB, Y_GND, -12.6, -12.0, mat_wall, colliders_out=colliders, collider_id="wall_vault_north_c")
    add_box(batch, "vault", 9.6, 14.5, Y_SUB, Y_GND, -12.6, -12.0, mat_wall, colliders_out=colliders, collider_id="wall_vault_north_e")
    add_box(batch, "vault", -14.5, -13.9, Y_SUB, Y_GND, -12.6, 7.8, mat_wall, colliders_out=colliders, collider_id="wall_vault_west")
    add_box(batch, "vault", 13.9, 14.5, Y_SUB, Y_GND, -12.6, 7.8, mat_wall, colliders_out=colliders, collider_id="wall_vault_east")

    add_box(batch, "armory", -22.0 - T, -22.0, Y_GND, Y_UP + 0.6, -8.5, 18.5, mat_wall, bevel=0.04, colliders_out=colliders, collider_id="wall_armory_west")
    add_box(batch, "armory", -22.5, -14.0, Y_GND, Y_UP + 0.6, 18.0, 18.0 + T, mat_wall, bevel=0.04, colliders_out=colliders, collider_id="wall_armory_south")
    add_box(batch, "armory", -22.5, -14.0, Y_GND, Y_UP + 0.6, -8.0 - T, -8.0, mat_wall, bevel=0.04, colliders_out=colliders, collider_id="wall_armory_north")

    add_box(batch, "biolab", 22.0, 22.0 + T, Y_GND, Y_UP + 0.6, -8.5, 18.5, mat_wall, bevel=0.04, colliders_out=colliders, collider_id="wall_biolab_east")
    add_box(batch, "biolab", 14.0, 22.5, Y_GND, Y_UP + 0.6, 18.0, 18.0 + T, mat_wall, bevel=0.04, colliders_out=colliders, collider_id="wall_biolab_south")
    add_box(batch, "biolab", 14.0, 22.5, Y_GND, Y_UP + 0.6, -8.0 - T, -8.0, mat_wall, bevel=0.04, colliders_out=colliders, collider_id="wall_biolab_north")

    add_box(batch, "atrium", -14.0 - T, -14.0, Y_GND, Y_TOP, 16.5, 24.5, mat_wall, colliders_out=colliders, collider_id="wall_part_w_1")
    add_box(batch, "atrium", -14.0 - T, -14.0, Y_GND, Y_TOP, -1.5, 12.5, mat_wall, colliders_out=colliders, collider_id="wall_part_w_2")
    add_box(batch, "atrium", -14.0 - T, -14.0, Y_GND, Y_TOP, -28.5, -5.5, mat_wall, colliders_out=colliders, collider_id="wall_part_w_3")
    add_box(batch, "atrium", -14.0 - T, -14.0, 3.5, Y_TOP, 12.5, 16.5, mat_rust, bevel=0.04, colliders_out=colliders, collider_id="wall_part_w_hdr1")
    add_box(batch, "atrium", -14.0 - T, -14.0, 3.5, Y_TOP, -5.5, -1.5, mat_rust, bevel=0.04, colliders_out=colliders, collider_id="wall_part_w_hdr2")

    add_box(batch, "atrium", 14.0, 14.0 + T, Y_GND, Y_TOP, 16.5, 24.5, mat_wall, colliders_out=colliders, collider_id="wall_part_e_1")
    add_box(batch, "atrium", 14.0, 14.0 + T, Y_GND, Y_TOP, -1.5, 12.5, mat_wall, colliders_out=colliders, collider_id="wall_part_e_2")
    add_box(batch, "atrium", 14.0, 14.0 + T, Y_GND, Y_TOP, -28.5, -5.5, mat_wall, colliders_out=colliders, collider_id="wall_part_e_3")
    add_box(batch, "atrium", 14.0, 14.0 + T, 3.5, Y_TOP, 12.5, 16.5, mat_rust, bevel=0.04, colliders_out=colliders, collider_id="wall_part_e_hdr1")
    add_box(batch, "atrium", 14.0, 14.0 + T, 3.5, Y_TOP, -5.5, -1.5, mat_rust, bevel=0.04, colliders_out=colliders, collider_id="wall_part_e_hdr2")

    # Heavy beveled steel doorway rabbet jambs around all 4 Blast Doors (overlaps 4.14m blast door by 16cm — zero light cracks!)
    for dx_door, sgn in ((-14.0, 1.0), (14.0, -1.0)):
        for dz_door in (14.5, -3.5):
            # Doorway steel rabbet jambs & low-drop header armor frame (visual only — preserves 4.0m walkable opening!)
            for z_jamb in (dz_door - 2.06, dz_door + 2.06):
                add_box(batch, "atrium", dx_door - 0.74, dx_door + 0.74, Y_GND, 3.74, z_jamb - 0.15, z_jamb + 0.15, mat_dark_steel, bevel=0.018)
            add_box(batch, "atrium", dx_door - 0.76, dx_door + 0.76, 3.45, 3.84, dz_door - 2.24, dz_door + 2.24, mat_dark_steel, bevel=0.022)
            # Hooded cast-iron emergency bulkhead door beacon (replaces bare floating red strip!)
            add_bulkhead_door_beacon(batch, "atrium", dx_door, 3.70, dz_door, sgn, mat_dark_steel, mat_glow_red)

    doors.extend([
        {"id": "door_armory", "name": "WEST ARMORY BLAST DOOR", "cost": 750, "x": -14.0, "y": 0.0, "z": 14.5, "w": 0.55, "h": 3.5, "d": 4.0, "floor": 0},
        {"id": "door_biolab", "name": "BIO-CONTAINMENT LAB BULKHEAD", "cost": 1000, "x": 14.0, "y": 0.0, "z": 14.5, "w": 0.55, "h": 3.5, "d": 4.0, "floor": 0},
        {"id": "door_armory_north", "name": "ARMORY ATRIUM GATE", "cost": 1000, "x": -14.0, "y": 0.0, "z": -3.5, "w": 0.55, "h": 3.5, "d": 4.0, "floor": 0},
        {"id": "door_biolab_north", "name": "BIO-LAB ATRIUM GATE", "cost": 1250, "x": 14.0, "y": 0.0, "z": -3.5, "w": 0.55, "h": 3.5, "d": 4.0, "floor": 0},
    ])

    # =========================================================================
    # 5. CEILINGS, CHAMFERED CROWN COVES, WARREN ROOF TRUSSES, CRANE GANTRY & PILLARS
    # =========================================================================
    add_box(batch, "courtyard", -14.5, 14.5, 4.5, 5.1, 12.0, 24.5, mat_wall, ao_mode="soffit")
    add_box(batch, "armory", -22.5, -14.0, 4.4, 5.0, -8.5, 18.5, mat_wall, ao_mode="soffit")
    add_box(batch, "biolab", 14.0, 22.5, 4.4, 5.0, -8.5, 18.5, mat_wall, ao_mode="soffit")
    add_box(batch, "atrium", -14.8, 14.8, Y_TOP, Y_TOP + 0.7, -28.6, 12.5, mat_wall, ao_mode="soffit")

    # Chamfered 45-degree Concrete Crown Coves breaking EVERY wall-ceiling 90-degree joint!
    add_chamfer_cove(batch, "atrium", "x", -14.0, 1.0, -28.0, 12.0, Y_TOP, -1.0, 0.52, mat_wall)
    add_chamfer_cove(batch, "atrium", "x", 14.0, -1.0, -28.0, 12.0, Y_TOP, -1.0, 0.52, mat_wall)
    add_chamfer_cove(batch, "generator", "z", -28.0, 1.0, -14.0, 14.0, Y_TOP, -1.0, 0.52, mat_wall)
    add_chamfer_cove(batch, "courtyard", "z", 24.0, -1.0, -14.0, 14.0, 4.5, -1.0, 0.40, mat_wall)
    add_chamfer_cove(batch, "courtyard", "x", -14.0, 1.0, 12.0, 24.0, 4.5, -1.0, 0.38, mat_wall)
    add_chamfer_cove(batch, "courtyard", "x", 14.0, -1.0, 12.0, 24.0, 4.5, -1.0, 0.38, mat_wall)
    add_chamfer_cove(batch, "armory", "x", -22.0, 1.0, -8.0, 18.0, 4.4, -1.0, 0.36, mat_wall)
    add_chamfer_cove(batch, "biolab", "x", 22.0, -1.0, -8.0, 18.0, 4.4, -1.0, 0.36, mat_wall)
    add_chamfer_cove(batch, "vault", "z", 7.2, -1.0, -13.9, 13.9, Y_GND - 0.42, -1.0, 0.38, mat_wall)
    add_chamfer_cove(batch, "vault", "x", -13.9, 1.0, -12.0, 7.2, Y_GND - 0.42, -1.0, 0.38, mat_wall)
    add_chamfer_cove(batch, "vault", "x", 13.9, -1.0, -12.0, 7.2, Y_GND - 0.42, -1.0, 0.38, mat_wall)

    # Chamfered Floor Plinth Skirting Coves along major wall bases!
    add_chamfer_cove(batch, "courtyard", "z", 24.0, -1.0, -14.0, 14.0, Y_GND, 1.0, 0.22, mat_dark_steel)
    add_chamfer_cove(batch, "generator", "z", -28.0, 1.0, -14.0, 14.0, Y_GND, 1.0, 0.22, mat_dark_steel)
    add_chamfer_cove(batch, "vault", "z", 7.2, -1.0, -13.9, 13.9, Y_SUB, 1.0, 0.26, mat_dark_steel)
    add_chamfer_cove(batch, "vault", "z", -12.0, 1.0, -6.4, 6.4, Y_SUB, 1.0, 0.26, mat_dark_steel)
    add_chamfer_cove(batch, "vault", "x", -13.9, 1.0, -12.0, 7.2, Y_SUB, 1.0, 0.26, mat_dark_steel)
    add_chamfer_cove(batch, "vault", "x", 13.9, -1.0, -12.0, 7.2, Y_SUB, 1.0, 0.26, mat_dark_steel)

    # 6 Cathedral-Scale Triangulated Steel Warren Roof Trusses spanning Atrium & Generator Hall!
    for az in (-24.0, -18.0, -12.0, -6.0, 0.0, 6.0):
        add_roof_warren_truss(batch, "atrium" if az >= -12.0 else "generator", az, -14.0, 14.0, Y_TOP - 1.02, Y_TOP, mat_dark_steel, mat_wall)

    # Courtyard ceiling transition bulkhead + heavy steel fascia girder at Z = 12.0 (where ceiling leaps from 4.5m -> 8.4m!)
    add_box(batch, "courtyard", -14.0, 14.0, 4.45, Y_TOP, 11.85, 12.45, mat_wall, bevel=0.04)
    add_box(batch, "courtyard", -14.0, 14.0, 4.25, 4.65, 11.72, 12.52, mat_dark_steel, bevel=0.03, ao_mode="soffit")
    # Overhead Courtyard ceiling beams
    for cz_b in (16.0, 20.0):
        add_box(batch, "courtyard", -14.0, 14.0, 4.18, 4.52, cz_b - 0.22, cz_b + 0.22, mat_dark_steel, bevel=0.02, ao_mode="soffit")

    # Overhead Corrugated HVAC Ducts + Bolted Steel Strap Collars every 4m!
    add_box(batch, "atrium", -11.4, -10.2, Y_TOP - 1.32, Y_TOP - 0.56, -26.0, 10.5, mat_corrug, bevel=0.03, ao_mode="soffit")
    add_box(batch, "atrium", 10.2, 11.4, Y_TOP - 1.32, Y_TOP - 0.56, -26.0, 10.5, mat_corrug, bevel=0.03, ao_mode="soffit")
    add_box(batch, "courtyard", -1.1, 1.1, 3.92, 4.46, 12.5, 23.5, mat_corrug, bevel=0.03, ao_mode="soffit")
    for dz_c in range(-24, 11, 4):
        for dx_c in (-10.8, 10.8):
            add_box(batch, "atrium", dx_c - 0.66, dx_c + 0.66, Y_TOP - 1.38, Y_TOP - 0.50, dz_c - 0.08, dz_c + 0.08, mat_dark_steel, bevel=0.008, ao_mode="soffit")

    # Overhead Suspended Steel Ladder Cable Trays running length of Atrium & Courtyard!
    add_cable_tray(batch, "atrium", "z", -12.85, -26.0, 11.0, Y_TOP - 1.48, Y_TOP, mat_dark_steel, mat_cable, width=0.52)
    add_cable_tray(batch, "atrium", "z", 12.85, -26.0, 11.0, Y_TOP - 1.48, Y_TOP, mat_dark_steel, mat_cable, width=0.52)
    add_cable_tray(batch, "courtyard", "z", -4.4, 12.5, 23.4, 4.02, 4.50, mat_dark_steel, mat_cable, width=0.46)
    add_cable_tray(batch, "courtyard", "z", 4.4, 12.5, 23.4, 4.02, 4.50, mat_dark_steel, mat_cable, width=0.46)

    # Structural Beveled Concrete Pillars (EXACT 10 collider footprints preserved!)
    for idx, (px, pz) in enumerate([(-6.5, 18.0), (6.5, 18.0), (-6.5, 11.5), (6.5, 11.5)]):
        add_concrete_pillar(batch, "courtyard", f"pil_court_{idx}", px, pz, Y_GND, 4.55, 0.52, mat_wall, mat_dark_steel, mat_trim, mat_hazard, colliders)
    for idx, (px, pz) in enumerate([(-6.5, -21.5), (6.5, -21.5)]):
        add_concrete_pillar(batch, "generator", f"pil_gen_{idx}", px, pz, Y_GND, Y_TOP, 0.62, mat_wall, mat_dark_steel, mat_trim, mat_hazard, colliders)
    for idx, (px, pz) in enumerate([(-9.4, -10.0), (9.4, -10.0), (-9.4, 5.2), (9.4, 5.2)]):
        add_concrete_pillar(batch, "atrium", f"pil_vault_{idx}", px, pz, Y_SUB, Y_TOP, 0.68, mat_wall, mat_dark_steel, mat_trim, mat_hazard, colliders, multi_tier=True)

    # =========================================================================
    # 6. ZONE-SPECIFIC HERO ARCHITECTURE & ENVIRONMENTAL STORYTELLING
    # =========================================================================

    # --- 6A. STRUCTURAL WALL PILASTERS, WAINSCOTING & REAL CAGED SCONCES ---
    add_wall_pilasters_and_trim(batch, "courtyard", "x", -14.0, 1.0, 17.0, 23.8, Y_GND, 4.5, 3.4, mat_dark_steel, mat_plate, mat_trim, mat_glow_sodium)
    add_wall_pilasters_and_trim(batch, "courtyard", "x", 14.0, -1.0, 17.0, 23.8, Y_GND, 4.5, 3.4, mat_dark_steel, mat_plate, mat_trim, mat_glow_sodium)
    add_wall_pilasters_and_trim(batch, "atrium", "x", -14.0, 1.0, -1.0, 12.0, Y_GND, Y_TOP, 4.2, mat_dark_steel, mat_plate, mat_trim, mat_glow_mercury)
    add_wall_pilasters_and_trim(batch, "atrium", "x", 14.0, -1.0, -1.0, 12.0, Y_GND, Y_TOP, 4.2, mat_dark_steel, mat_plate, mat_trim, mat_glow_mercury)
    add_wall_pilasters_and_trim(batch, "overlook", "x", -14.0, 1.0, -24.0, -6.0, Y_UP, Y_TOP, 4.4, mat_dark_steel, mat_plate, mat_trim, mat_glow_mercury)
    add_wall_pilasters_and_trim(batch, "overlook", "x", 14.0, -1.0, -24.0, -6.0, Y_UP, Y_TOP, 4.4, mat_dark_steel, mat_plate, mat_trim, mat_glow_mercury)
    add_wall_pilasters_and_trim(batch, "vault", "z", -12.0, 1.0, -6.0, 6.0, Y_SUB, Y_GND, 3.0, mat_dark_steel, mat_plate, mat_trim, mat_glow_red)
    add_wall_pilasters_and_trim(batch, "vault", "z", 7.2, -1.0, -13.0, 13.0, Y_SUB, Y_GND, 4.2, mat_dark_steel, mat_plate, mat_trim, mat_glow_mercury)
    add_wall_pilasters_and_trim(batch, "vault", "x", -13.9, 1.0, -11.5, 6.8, Y_SUB, Y_GND, 4.5, mat_dark_steel, mat_plate, mat_trim, mat_glow_sodium)
    add_wall_pilasters_and_trim(batch, "vault", "x", 13.9, -1.0, -11.5, 6.8, Y_SUB, Y_GND, 4.5, mat_dark_steel, mat_plate, mat_trim, mat_glow_sodium)

    # --- 6B. ZONE 2: CENTRAL ATRIUM & CROSS-BRIDGE (UNDER-TRUSS, CRANE GANTRY, LOUVERS!) ---
    # 1. Center Bridge Triangulated Warren Under-Truss (3.02m Vault headroom!) + bolted side curbs & expansion joints
    add_bridge_under_truss(batch, "bridge", -2.4, 2.4, -12.0, 6.5, Y_GND - 0.36, -1.18, mat_dark_steel, mat_plate, mat_rust)
    for sx in (-2.28, 2.28):
        add_box(batch, "bridge", sx - 0.14, sx + 0.14, Y_GND - 0.02, Y_GND + 0.024, -12.0, 6.5, mat_dark_steel, bevel=0.008, ao_mode="floor")
    for bz_j in (-9.0, -6.0, -3.0, 0.0, 3.0):
        add_box(batch, "bridge", -2.35, 2.35, Y_GND - 0.01, Y_GND + 0.012, bz_j - 0.07, bz_j + 0.07, mat_plate, bevel=0.004, ao_mode="floor")

    # 2. Upper Catwalk & Command Overlook Cantilever Steel Edge Girders & 45-deg Wall Knee-Braces!
    for side_x, wall_x, sgn in ((-9.85, -14.0, 1.0), (9.85, 14.0, -1.0)):
        zone_cw = "catwalk_w" if sgn > 0 else "catwalk_e"
        # Deep outer steel fascia C-channel hiding thin 0.28m catwalk edge
        add_box(batch, zone_cw, side_x - 0.12, side_x + 0.12, Y_UP - 0.44, Y_UP + 0.02, -12.5, 2.0, mat_dark_steel, bevel=0.015, ao_mode="soffit")
        # Clean ribbed dark-steel underside soffit
        add_box(batch, zone_cw, min(wall_x, side_x), max(wall_x, side_x), Y_UP - 0.34, Y_UP - 0.26, -12.5, 2.0, mat_dark_steel, ao_mode="soffit")
        # Diagonal cantilever steel knee-braces anchored at Y=2.45m on wall -> Y=3.88m under outer girder!
        for kz in (-11.0, -7.8, -4.6, -1.4, 1.4):
            add_beam_between(batch, zone_cw, (wall_x + sgn * 0.12, 2.45, kz), (side_x, Y_UP - 0.36, kz), 0.18, 0.18, mat_dark_steel, bevel=0.012, ao_mode="soffit")
            add_box(batch, zone_cw, min(wall_x, side_x), max(wall_x, side_x), Y_UP - 0.42, Y_UP - 0.28, kz - 0.09, kz + 0.09, mat_plate, bevel=0.008, ao_mode="soffit")

    # Command Overlook south fascia girder + under-truss ribs + diagonal braces into Vault North columns
    add_box(batch, "overlook", -14.0, 14.0, Y_UP - 0.48, Y_UP + 0.02, -12.18, -11.96, mat_dark_steel, bevel=0.016, ao_mode="soffit")
    add_box(batch, "overlook", -14.0, 14.0, Y_UP - 0.48, Y_UP + 0.02, -18.56, -18.34, mat_dark_steel, bevel=0.016, ao_mode="soffit")
    for ox in (-9.4, -4.6, 0.0, 4.6, 9.4):
        add_box(batch, "overlook", ox - 0.12, ox + 0.12, Y_UP - 0.48, Y_UP - 0.32, -18.5, -12.0, mat_dark_steel, bevel=0.01, ao_mode="soffit")

    # 3. Overhead Industrial Bridge Crane Gantry Rails + Parked Twin-Girder Crane & Hanging Hoist Chains!
    for rx in (-11.65, 11.65):
        add_box(batch, "atrium", rx - 0.18, rx + 0.18, 6.72, 7.06, -24.0, 10.0, mat_dark_steel, bevel=0.015, ao_mode="soffit")
        add_box(batch, "atrium", rx - 0.10, rx + 0.10, 7.06, 7.14, -24.0, 10.0, mat_trim, bevel=0.008, ao_mode="soffit")
        # Crane rail corbel brackets tying into perimeter walls
        for cz_r in (-21.0, -15.0, -9.0, -3.0, 3.0, 9.0):
            wx = -14.0 if rx < 0 else 14.0
            add_beam_between(batch, "atrium", (wx, 5.75, cz_r), (rx, 6.82, cz_r), 0.18, 0.22, mat_dark_steel, bevel=0.01, ao_mode="soffit")

    # Parked Twin-Girder Overhead Bridge Crane at Z = -2.5m (directly over the Sub-Level Reactor Core!)
    for cz_g in (-3.15, -1.85):
        add_box(batch, "atrium", -11.75, 11.75, 6.96, 7.46, cz_g - 0.18, cz_g + 0.18, mat_dark_steel, bevel=0.02, ao_mode="soffit")
        add_box(batch, "atrium", -11.2, 11.2, 7.06, 7.26, cz_g - 0.195, cz_g + 0.195, mat_hazard, bevel=0.004, ao_mode="soffit", uv_scale=1.2)
    # Asymmetric off-center Hoist Trolley at X = +4.2m + twin hanging industrial hoist chains + hook block!
    tx_c = 4.2
    add_box(batch, "atrium", tx_c - 0.92, tx_c + 0.92, 6.88, 7.58, -3.35, -1.65, mat_plate, bevel=0.025, ao_mode="soffit")
    add_cylinder_between(batch, "atrium", (tx_c - 0.45, 7.18, -2.5), (tx_c + 0.45, 7.18, -2.5), 0.22, 14, mat_rust, ao_mode="soffit")
    for ch_z in (-2.72, -2.28):
        add_cylinder_between(batch, "atrium", (tx_c, 6.90, ch_z), (tx_c, 3.92, ch_z), 0.032, 8, mat_dark_steel, ao_mode="soffit")
    # Heavy steel crane hook block hanging high at Y=3.65..4.05m (dramatic silhouette, zero walkway interference!)
    add_box(batch, "atrium", tx_c - 0.24, tx_c + 0.24, 3.72, 4.08, -2.85, -2.15, mat_hazard, bevel=0.02, uv_scale=1.5)
    add_box(batch, "atrium", tx_c - 0.12, tx_c + 0.12, 3.45, 3.74, -2.62, -2.38, mat_dark_steel, bevel=0.015)

    # 4. Backlit Industrial Ventilation Louver Bays recessed into Upper Atrium East/West walls!
    for xw, sgn in ((-14.0, 1.0), (14.0, -1.0)):
        for z_lo, z_hi in ((-9.6, -5.8), (-2.4, 1.6)):
            add_backlit_louver_bay(batch, "atrium", xw, sgn, z_lo, z_hi, 5.25, 6.70, mat_dark_steel, mat_corrug, mat_louver_back)

    # 5. Overhead High-Bay Vapor-Tight Luminaires anchored cleanly to roof trusses (motivates spotlights!)
    for lz_bay in (2.2, -6.5, -15.2, -23.0):
        add_overhead_bay_fixture(batch, "atrium" if lz_bay > -12.0 else "generator", 0.0, Y_TOP - 0.46, Y_TOP, lz_bay, mat_dark_steel, mat_glow_mercury, along_x=True, length=2.1)
    add_overhead_bay_fixture(batch, "courtyard", 0.0, 4.30, 4.50, 16.0, mat_dark_steel, mat_glow_sodium, along_x=True, length=1.7)
    add_overhead_bay_fixture(batch, "armory", -18.0, 4.18, 4.40, 5.0, mat_dark_steel, mat_glow_sodium, along_x=False, length=1.6)
    add_overhead_bay_fixture(batch, "biolab", 18.0, 4.18, 4.40, 2.0, mat_dark_steel, mat_glow_bio, along_x=False, length=1.6)

    # --- 6C. ZONE 1: AIRLOCK COURTYARD — BREACHED QUARANTINE CHECKPOINT ---
    # 1. Overhead Quarantine Security Gantry at Z = 13.6m (Y = 3.28..4.50m — 3.28m clear headroom!)
    add_box(batch, "courtyard", -6.5, 6.5, 3.28, 3.72, 13.34, 13.86, mat_dark_steel, bevel=0.025, ao_mode="soffit")
    add_box(batch, "courtyard", -6.1, 6.1, 3.30, 3.44, 13.32, 13.88, mat_hazard, bevel=0.005, ao_mode="soffit", uv_scale=1.5)
    # Truss struts tying gantry solidly up to ceiling & into courtyard pillars (-6.5, 11.5) & (6.5, 11.5)
    for gx in (-5.6, -2.8, 0.0, 2.8, 5.6):
        add_cylinder_between(batch, "courtyard", (gx, 3.70, 13.6), (gx, 4.50, 13.6), 0.055, 8, mat_dark_steel, ao_mode="soffit")
    add_beam_between(batch, "courtyard", (-6.5, 3.45, 11.95), (-6.3, 3.50, 13.6), 0.22, 0.24, mat_dark_steel, bevel=0.015)
    add_beam_between(batch, "courtyard", (6.5, 3.45, 11.95), (6.3, 3.50, 13.6), 0.22, 0.24, mat_dark_steel, bevel=0.015)
    # Gantry stencil signboard ("SECTOR 04 // QUARANTINE") facing BOTH South (spawn) and North (atrium)
    add_box(batch, "courtyard", -1.65, 1.65, 3.34, 4.18, 13.26, 13.94, mat_plate, bevel=0.018, ao_mode="soffit")
    add_decal_quad(batch, "courtyard", (0.0, 3.76, 13.96), 3.10, 0.78, "+z", mat_decal, uv_rect=(0.0, 0.75, 0.5, 1.0))
    add_decal_quad(batch, "courtyard", (0.0, 3.76, 13.24), 3.10, 0.78, "-z", mat_decal, uv_rect=(0.0, 0.75, 0.5, 1.0))
    # Dual hooded sodium worklight cages mounted under the quarantine gantry
    for lx in (-3.6, 3.6):
        add_overhead_bay_fixture(batch, "courtyard", lx, 3.14, 3.30, 13.6, mat_dark_steel, mat_glow_sodium, along_x=True, length=0.95)

    # 2. Recessed Monumental Breached South Airlock Bulkhead embedded at Z = 24.0m (behind squad spawns!)
    add_box(batch, "courtyard", -4.4, 4.4, Y_GND, 3.95, 23.72, 24.02, mat_dark_steel, bevel=0.03)
    add_box(batch, "courtyard", -3.9, -0.08, 0.12, 3.65, 23.78, 23.98, mat_plate, bevel=0.025)
    add_box(batch, "courtyard", 0.08, 3.9, 0.12, 3.65, 23.78, 23.98, mat_plate, bevel=0.025)
    add_box(batch, "courtyard", -4.1, 4.1, 3.65, 4.02, 23.64, 24.02, mat_rust, bevel=0.025)
    add_box(batch, "courtyard", -3.8, 3.8, 1.55, 1.82, 23.72, 23.76, mat_hazard, bevel=0.005, uv_scale=1.5)
    # Jammed angled breached blast panel on left leaf for instant environmental storytelling
    add_oriented_box(batch, "courtyard", (-1.85, 1.85, 23.62), (1.45, 2.25, 0.12), mat_rust, yaw_y=0.14, roll_z=-0.06, bevel=0.015)

    # 3. Emergency Decontamination Shower Frame tucked in West Courtyard alcove (X=-10.6..-8.4, Z=19.4..21.2)
    dc_x0, dc_x1, dc_z0, dc_z1 = -10.5, -8.5, 19.5, 21.1
    for dx in (dc_x0, dc_x1):
        for dz in (dc_z0, dc_z1):
            add_cylinder(batch, "courtyard", dx, Y_GND, 2.85, dz, 0.055, 10, mat_trim)
            add_box(batch, "courtyard", dx - 0.11, dx + 0.11, Y_GND, 0.06, dz - 0.11, dz + 0.11, mat_dark_steel, bevel=0.008)
    add_box(batch, "courtyard", dc_x0 - 0.08, dc_x1 + 0.08, 2.78, 2.98, dc_z0 - 0.08, dc_z1 + 0.08, mat_dark_steel, bevel=0.015)
    add_box(batch, "courtyard", dc_x0, dc_x1, 2.82, 2.94, dc_z0 - 0.09, dc_z0 - 0.06, mat_hazard, bevel=0.003, uv_scale=1.6)
    # Overhead nozzle manifold bar + flush floor drain pan
    add_cylinder_between(batch, "courtyard", (dc_x0 + 0.1, 2.72, 20.3), (dc_x1 - 0.1, 2.72, 20.3), 0.04, 10, mat_copper)
    add_box(batch, "courtyard", dc_x0 + 0.12, dc_x1 - 0.12, Y_GND - 0.01, Y_GND + 0.016, dc_z0 + 0.12, dc_z1 - 0.12, mat_catwalk, bevel=0.004, ao_mode="floor")

    # 4. Sculpted Tactical Sandbag Firing Bolsters + Waist-High Colliders tucked flush on outer shoulders of Courtyard pillars (±7.8, 11.4)!
    # Keeps central X in [-5.9, +5.9] kiting ring 100% open & aligns barrier max_y=1.18m with AI Lidar (1.12m, shoot-overable)!
    for side_s, bx_c, bid in ((-1.0, -7.8, "cover_barrier_w"), (1.0, 7.8, "cover_barrier_e")):
        colliders.append({
            "id": bid,
            "tag": "cover",
            "min_x": round(bx_c - 0.78, 3),
            "max_x": round(bx_c + 0.78, 3),
            "min_y": 0.0,
            "max_y": 1.18,
            "min_z": round(11.4 - 0.34, 3),
            "max_z": round(11.4 + 0.34, 3),
            "blocks_bullets": False,
        })
        for row in range(3):
            for col in range(3 - (row // 2)):
                ox = bx_c + side_s * (0.44 - col * 0.40 + row * 0.06)
                oz = 11.72 + row * 0.04
                oy = Y_GND + 0.11 + row * 0.19
                add_oriented_box(
                    batch, "courtyard", (ox, oy, oz), (0.46, 0.20, 0.24),
                    mat_sandbag, yaw_y=(col - 1) * 0.06, bevel=0.042, ao_mode="floor",
                )

    # 4b. Diegetic M14 Wall-Buy Weapon Rack Frame on Courtyard South Wall at (-11.5, 1.38, 23.86) (right behind $500 M14 wall-buy!)
    wb_x, wb_y, wb_z = -11.5, 1.38, 23.86
    add_box(batch, "courtyard", wb_x - 0.88, wb_x + 0.88, wb_y - 0.50, wb_y + 0.52, wb_z + 0.02, 24.02, mat_dark_steel, bevel=0.018)
    add_box(batch, "courtyard", wb_x - 0.80, wb_x + 0.80, wb_y - 0.42, wb_y + 0.42, wb_z - 0.01, wb_z + 0.04, mat_plate, bevel=0.010)
    add_box(batch, "courtyard", wb_x - 0.78, wb_x + 0.78, wb_y - 0.46, wb_y - 0.35, wb_z - 0.02, wb_z + 0.02, mat_hazard, bevel=0.004, uv_scale=1.6)
    # Hooded micro-luminaire cowl illuminating the chalk-cyan M14 rifle silhouette
    add_box(batch, "courtyard", wb_x - 0.74, wb_x + 0.74, wb_y + 0.44, wb_y + 0.54, wb_z - 0.18, wb_z + 0.04, mat_dark_steel, bevel=0.010)
    add_cylinder_between(batch, "courtyard", (wb_x - 0.62, wb_y + 0.43, wb_z - 0.09), (wb_x + 0.62, wb_y + 0.43, wb_z - 0.09), 0.022, 10, mat_glow_mercury, ao_mode="none")
    # Twin forged steel rifle cradle hooks
    for hx in (wb_x - 0.36, wb_x + 0.30):
        add_box(batch, "courtyard", hx - 0.035, hx + 0.035, wb_y - 0.14, wb_y - 0.06, wb_z - 0.15, wb_z + 0.02, mat_trim, bevel=0.006)
    # Crisp glowing chalk-cyan M14 battle-rifle silhouette (buttstock, receiver, long barrel, box magazine)
    add_box(batch, "courtyard", wb_x - 0.64, wb_x - 0.24, wb_y - 0.08, wb_y + 0.07, wb_z - 0.04, wb_z - 0.01, mat_louver_back, ao_mode="none")
    add_box(batch, "courtyard", wb_x - 0.26, wb_x + 0.26, wb_y - 0.02, wb_y + 0.11, wb_z - 0.04, wb_z - 0.01, mat_louver_back, ao_mode="none")
    add_box(batch, "courtyard", wb_x + 0.24, wb_x + 0.70, wb_y + 0.03, wb_y + 0.09, wb_z - 0.04, wb_z - 0.01, mat_louver_back, ao_mode="none")
    add_box(batch, "courtyard", wb_x - 0.02, wb_x + 0.09, wb_y - 0.19, wb_y - 0.01, wb_z - 0.04, wb_z - 0.01, mat_louver_back, ao_mode="none")

    # 5. Recessed Fire Extinguisher Wall Safety Cabinets (grounding fire extinguishers off open walkways!)
    for fx, fy, fz, f_sgn, f_zone in (
        (-13.85, 0.0, 22.8, 1.0, "courtyard"),
        (-13.85, Y_UP, -11.2, 1.0, "catwalk_w"),
        (13.85, 0.0, -26.8, -1.0, "generator"),
    ):
        add_box(batch, f_zone, min(fx, fx + f_sgn * 0.26), max(fx, fx + f_sgn * 0.26), fy + 0.02, fy + 1.05, fz - 0.28, fz + 0.28, mat_dark_steel, bevel=0.015)
        add_box(batch, f_zone, min(fx, fx + f_sgn * 0.28), max(fx, fx + f_sgn * 0.28), fy + 0.96, fy + 1.06, fz - 0.26, fz + 0.26, mat_valve_red, bevel=0.008)

    # --- 6D. ZONE 3: UPPER COMMAND CATWALK & PACK-A-PUNCH FORGE (FLOOR +1) ---
    # 1. Pack-a-Punch Mk.II Altar Framing at (0.0, 4.2, -16.8): beveled riser, twin transformer pylons, overhead arch!
    add_cylinder(batch, "overlook", 0.0, Y_UP - 0.01, Y_UP + 0.024, -16.8, 2.05, 8, mat_dark_steel, bevel=0.008, ao_mode="floor", smooth=False)
    add_cylinder(batch, "overlook", 0.0, Y_UP - 0.01, Y_UP + 0.028, -16.8, 1.75, 8, mat_plate, bevel=0.006, ao_mode="floor", smooth=False)
    for sx in (-2.05, 2.05):
        # Twin armored transformer pylons framing Pack-a-Punch cleanly against north overlook edge!
        add_box(batch, "overlook", sx - 0.28, sx + 0.28, Y_UP, Y_TOP - 0.15, -18.22, -17.66, mat_dark_steel, bevel=0.025)
        add_box(batch, "overlook", sx - 0.34, sx + 0.34, Y_UP, Y_UP + 0.55, -18.28, -17.60, mat_rust, bevel=0.02)
        add_box(batch, "overlook", sx - 0.32, sx + 0.32, Y_UP + 1.55, Y_UP + 1.78, -18.25, -17.63, mat_hazard, bevel=0.006, uv_scale=1.5)
        # Vertical copper high-voltage busbar running up each pylon
        add_cylinder(batch, "overlook", sx * 0.88, Y_UP + 0.50, Y_TOP - 0.65, -17.75, 0.055, 10, mat_copper)
    # Overhead steel altar bridge gantry framing Pack-a-Punch & anchoring the forge spotlight!
    add_box(batch, "overlook", -2.35, 2.35, Y_TOP - 0.95, Y_TOP - 0.55, -18.20, -17.60, mat_dark_steel, bevel=0.02, ao_mode="soffit")
    add_box(batch, "overlook", -1.95, 1.95, Y_TOP - 0.92, Y_TOP - 0.82, -18.22, -17.58, mat_hazard, bevel=0.004, ao_mode="soffit", uv_scale=1.5)

    # 2. North Observation Gallery Structural Mullions & Overhead Transom Header (kills empty void on left of `bevy_03`!)
    for mx in (-9.4, -4.6, 4.6, 9.4):
        add_box(batch, "overlook", mx - 0.16, mx + 0.16, Y_UP, Y_TOP, -18.56, -18.28, mat_dark_steel, bevel=0.018)
    add_box(batch, "overlook", -14.0, 14.0, Y_TOP - 1.15, Y_TOP - 0.72, -18.56, -18.26, mat_dark_steel, bevel=0.02, ao_mode="soffit")
    add_box(batch, "overlook", -14.0, 14.0, Y_TOP - 0.72, Y_TOP, -18.50, -18.32, mat_corrug, ao_mode="soffit")

    # 3. Four Angled Tactical Command Consoles tucked neatly along North Overlook (facing south across Atrium!)
    add_tactical_console(batch, "overlook", -7.8, Y_UP, -17.80, 0.0, mat_dark_steel, mat_plate, mat_console, mat_hazard, (0, 1, 2))
    add_tactical_console(batch, "overlook", -4.6, Y_UP, -17.80, 0.0, mat_dark_steel, mat_plate, mat_console, mat_hazard, (1, 3, 0))
    add_tactical_console(batch, "overlook", 4.6, Y_UP, -17.80, 0.0, mat_dark_steel, mat_plate, mat_console, mat_hazard, (2, 3, 1))
    add_tactical_console(batch, "overlook", 7.8, Y_UP, -17.80, 0.0, mat_dark_steel, mat_plate, mat_console, mat_hazard, (0, 2, 1))

    # 4. Four Industrial Server Racks tucked flush against West & East Overlook walls + overhead cable ladder trays!
    for rz in (-15.0, -13.3):
        add_server_rack(batch, "overlook", -13.45, Y_UP, rz, 1.0, mat_dark_steel, mat_rack)
        add_server_rack(batch, "overlook", 13.45, Y_UP, rz, -1.0, mat_dark_steel, mat_rack)
    add_cable_tray(batch, "overlook", "x", -14.2, -13.5, -2.0, Y_UP + 2.55, Y_TOP, mat_dark_steel, mat_cable, width=0.48)
    add_cable_tray(batch, "overlook", "x", -14.2, 2.0, 13.5, Y_UP + 2.55, Y_TOP, mat_dark_steel, mat_cable, width=0.48)

    # 5. Six Heavy Braided 3D Floor Power Cables snaking across the steel deck directly into Pack-a-Punch Mk.II!
    cable_y = Y_UP + 0.036
    add_pipe_path(batch, "overlook", [(-4.2, cable_y, -17.75), (-3.1, cable_y, -17.55), (-2.1, cable_y, -17.30), (-1.2, cable_y, -17.12), (-0.78, Y_UP + 0.22, -17.12)], 0.042, mat_cable, segments=8, flange_at_joints=False, ao_mode="floor")
    add_pipe_path(batch, "overlook", [(-4.5, cable_y, -17.45), (-3.3, cable_y, -17.20), (-2.3, cable_y, -17.00), (-1.1, cable_y, -16.95), (-0.78, Y_UP + 0.18, -17.05)], 0.034, mat_cable, segments=8, flange_at_joints=False, ao_mode="floor")
    add_pipe_path(batch, "overlook", [(4.2, cable_y, -17.75), (3.1, cable_y, -17.55), (2.1, cable_y, -17.30), (1.2, cable_y, -17.12), (0.78, Y_UP + 0.22, -17.12)], 0.042, mat_cable, segments=8, flange_at_joints=False, ao_mode="floor")
    add_pipe_path(batch, "overlook", [(4.5, cable_y, -17.45), (3.3, cable_y, -17.20), (2.3, cable_y, -17.00), (1.1, cable_y, -16.95), (0.78, Y_UP + 0.18, -17.05)], 0.034, mat_cable, segments=8, flange_at_joints=False, ao_mode="floor")
    add_pipe_path(batch, "overlook", [(-2.05, Y_UP + 0.40, -17.75), (-1.45, cable_y, -17.45), (-0.78, Y_UP + 0.24, -17.15)], 0.048, mat_cable, segments=8, flange_at_joints=False, ao_mode="floor")
    add_pipe_path(batch, "overlook", [(2.05, Y_UP + 0.40, -17.75), (1.45, cable_y, -17.45), (0.78, Y_UP + 0.24, -17.15)], 0.048, mat_cable, segments=8, flange_at_joints=False, ao_mode="floor")
    # Heavy rubber cable-protector ramps over the left & right snaking deck cables
    for cpx in (-2.65, 2.65):
        add_box(batch, "overlook", cpx - 0.18, cpx + 0.18, Y_UP, Y_UP + 0.068, -17.68, -16.85, mat_dark_steel, bevel=0.015, ao_mode="floor")

    # --- 6E. ZONE 4: SUB-LEVEL REACTOR VAULT / WARDEN BOSS PIT (FLOOR -1) ---
    # 1. Monumental Multi-Layered RADIAL Armored Plasma Turbine Reactor at (0.0, -4.2, -2.5)!
    rx_c, rz_c = 0.0, -2.5
    # Heavy 16-sided stepped riveted containment plinth + weathered chevron blast skirt
    add_cylinder(batch, "vault", rx_c, Y_SUB, Y_SUB + 0.44, rz_c, 2.26, 16, mat_dark_steel, bevel=0.03, ao_mode="floor")
    add_cylinder(batch, "vault", rx_c, Y_SUB + 0.44, Y_SUB + 0.62, rz_c, 2.08, 16, mat_hazard, bevel=0.01, ao_mode="floor", smooth=False)
    add_cylinder(batch, "vault", rx_c, Y_SUB + 0.62, Y_SUB + 0.86, rz_c, 1.92, 16, mat_plate, bevel=0.025, ao_mode="floor")
    # Heavy upper containment manifold collar anchoring into Center Bridge soffit!
    add_cylinder(batch, "vault", rx_c, Y_GND - 0.72, Y_GND - 0.36, rz_c, 2.06, 16, mat_dark_steel, bevel=0.03, ao_mode="soffit")
    add_cylinder(batch, "vault", rx_c, Y_GND - 0.92, Y_GND - 0.72, rz_c, 1.82, 16, mat_rust, bevel=0.02, ao_mode="soffit")

    # NAMED STANDALONE SHADER-TARGET CORE (`reactor_core_glow`, locked with @render-eng #18/#22/#26!)
    # Clean cylindrical UVs `U in [0,1], V in [0,1]`, r=0.72m inside clear >=0.84m inner baffle cavity!
    build_standalone_cylinder("reactor_core_glow", rx_c, Y_SUB + 0.82, Y_GND - 0.45, rz_c, 0.72, 32, mat_reactor_core)
    build_standalone_cylinder("LazarusReactorGlassShroud", rx_c, Y_SUB + 0.84, Y_GND - 0.56, rz_c, 0.94, 32, mat_glass)

    # 3 Tiered Magnetic Turbine Containment Rings + Copper Induction Windings + 8 Ceramic Insulator Clamps!
    for ry in (Y_SUB + 1.32, Y_SUB + 2.12, Y_SUB + 2.92):
        add_torus_horizontal(batch, "vault", rx_c, ry, rz_c, 1.48, 0.14, mat_dark_steel, maj_seg=24, min_seg=10)
        add_torus_horizontal(batch, "vault", rx_c, ry + 0.08, rz_c, 1.56, 0.048, mat_copper, maj_seg=24, min_seg=8)
        add_torus_horizontal(batch, "vault", rx_c, ry - 0.08, rz_c, 1.56, 0.048, mat_copper, maj_seg=24, min_seg=8)
        for k in range(8):
            ang = k * (math.pi * 0.25) + math.pi * 0.125
            ix = rx_c + math.cos(ang) * 1.56
            iz = rz_c + math.sin(ang) * 1.56
            add_oriented_box(batch, "vault", (ix, ry, iz), (0.18, 0.34, 0.22), mat_plate, yaw_y=-ang, bevel=0.015)

    # 8 PROPERLY RADIALLY-ROTATED Tapered Beveled Armored Containment Baffles + Cooling Fins + Anchor Gussets!
    # (100% KILLS the axis-aligned Minecraft-cube bug from baseline `bevy_04`!)
    for k in range(8):
        ang = k * (math.pi * 0.25)
        ca, sa = math.cos(ang), math.sin(ang)
        # Main vertical armored blast baffle oriented radially tangent to core circle!
        bx, bz = rx_c + ca * 1.28, rz_c + sa * 1.28
        add_oriented_box(batch, "vault", (bx, Y_SUB + 2.12, bz), (0.38, 2.74, 0.44), mat_dark_steel, yaw_y=-ang, bevel=0.025)
        # Outer riveted radial heat-sink fin rib
        fx, fz = rx_c + ca * 1.62, rz_c + sa * 1.62
        add_oriented_box(batch, "vault", (fx, Y_SUB + 2.10, fz), (0.34, 2.52, 0.14), mat_plate, yaw_y=-ang, bevel=0.014)
        # Diagonal base anchor gusset bolting baffle solidly into stepped pedestal
        add_beam_between(batch, "vault", (rx_c + ca * 2.14, Y_SUB + 0.25, rz_c + sa * 2.14), (rx_c + ca * 1.48, Y_SUB + 1.05, rz_c + sa * 1.48), 0.18, 0.22, mat_rust, bevel=0.012)
        # Cardinal pressure-gauge valve manifolds at 0, 90, 180, 270 deg on pedestal skirt!
        if k % 2 == 0:
            vx, vz = rx_c + ca * 2.02, rz_c + sa * 2.02
            add_oriented_box(batch, "vault", (vx, Y_SUB + 0.72, vz), (0.28, 0.34, 0.34), mat_dark_steel, yaw_y=-ang, bevel=0.012)
            # Red manual coolant shutoff handwheel valve!
            wx_v, wz_v = rx_c + ca * 2.22, rz_c + sa * 2.22
            add_oriented_box(batch, "vault", (wx_v, Y_SUB + 0.72, wz_v), (0.06, 0.26, 0.26), mat_valve_red, yaw_y=-ang, bevel=0.01)

    # EXACT bit-identical reactor core collider for AI parity!
    colliders.append({
        "id": "reactor_core_col", "tag": "reactor_core",
        "min_x": -1.75, "max_x": 1.75, "min_y": Y_SUB, "max_y": Y_GND - 0.35, "min_z": -4.25, "max_z": -0.75,
        "blocks_bullets": True,
    })

    # 2. Four Massive Curved 0.36m Coolant Intake Manifolds snaking from Vault walls -> Reactor Upper Collar!
    # West & East overhead coolant feeds at Y = -0.82m (3.20m clear headroom over Y_SUB=-4.2m — clears 2.75m Warden!)
    add_pipe_path(
        batch, "vault",
        [(-13.85, Y_SUB + 1.60, -2.5), (-13.20, Y_SUB + 1.60, -2.5), (-13.20, -0.82, -2.5), (-2.10, -0.82, -2.5), (-1.65, -0.58, -2.5)],
        0.18, mat_rust, mat_dark_steel, segments=12, ao_mode="soffit",
    )
    add_pipe_path(
        batch, "vault",
        [(13.85, Y_SUB + 1.60, -2.5), (13.20, Y_SUB + 1.60, -2.5), (13.20, -0.82, -2.5), (2.10, -0.82, -2.5), (1.65, -0.58, -2.5)],
        0.18, mat_rust, mat_dark_steel, segments=12, ao_mode="soffit",
    )
    # North-West & North-East bulkhead coolant risers sweeping overhead past Warden spawn into Reactor collar!
    for sx_n in (-4.4, 4.4):
        add_pipe_path(
            batch, "vault",
            [(sx_n, Y_SUB + 0.45, -11.90), (sx_n, -0.72, -11.55), (sx_n * 0.72, -0.72, -5.80), (sx_n * 0.34, -0.58, -3.55)],
            0.16, mat_plate, mat_dark_steel, segments=12, ao_mode="soffit",
        )
        # Wall manifold pressure gauge + red shutoff valve wheel on North Vault wall
        add_box(batch, "vault", sx_n - 0.30, sx_n + 0.30, Y_SUB + 1.15, Y_SUB + 1.72, -11.98, -11.68, mat_dark_steel, bevel=0.015)
        add_box(batch, "vault", sx_n - 0.22, sx_n + 0.22, Y_SUB + 1.24, Y_SUB + 1.62, -11.69, -11.66, mat_console, ao_mode="none", uv_rect=(0.0, 0.5, 0.5, 1.0))
        add_cylinder_between(batch, "vault", (sx_n + 0.44, Y_SUB + 1.35, -11.88), (sx_n + 0.44, Y_SUB + 1.35, -11.56), 0.14, 12, mat_valve_red)

    # 3. Flush Recessed Grated Coolant Drainage Trenches encircling the Reactor + radial feeder channels!
    # 100% flush with Y_SUB=-4.20m (zero collision/walkable deviation, localized wet cyan SSR sheen!)
    for k in range(8):
        a0 = k * (math.pi * 0.25)
        a1 = (k + 1) * (math.pi * 0.25)
        p0 = (rx_c + math.cos(a0) * 2.92, Y_SUB + 0.006, rz_c + math.sin(a0) * 2.92)
        p1 = (rx_c + math.cos(a1) * 2.92, Y_SUB + 0.006, rz_c + math.sin(a1) * 2.92)
        add_beam_between(batch, "vault", p0, p1, 0.72, 0.012, mat_coolant_sump, bevel=0.0, ao_mode="none")
        add_beam_between(batch, "vault", (p0[0], Y_SUB + 0.014, p0[2]), (p1[0], Y_SUB + 0.014, p1[2]), 0.62, 0.008, mat_catwalk, bevel=0.0, ao_mode="floor")
        # Beveled trench side steel curb rails
        for r_curb in (2.52, 3.32):
            c0 = (rx_c + math.cos(a0) * r_curb, Y_SUB + 0.012, rz_c + math.sin(a0) * r_curb)
            c1 = (rx_c + math.cos(a1) * r_curb, Y_SUB + 0.012, rz_c + math.sin(a1) * r_curb)
            add_beam_between(batch, "vault", c0, c1, 0.09, 0.022, mat_dark_steel, bevel=0.004, ao_mode="floor")
    # Radial drainage feeder trenches running West/East/North/South from reactor ring to vault walls!
    for tx0, tx1, tz0, tz1 in (
        (-13.6, -3.25, -2.85, -2.15), (3.25, 13.6, -2.85, -2.15),
        (-0.35, 0.35, -11.7, -5.75), (-0.35, 0.35, 0.75, 6.9),
    ):
        add_box(batch, "vault", tx0, tx1, Y_SUB, Y_SUB + 0.010, tz0, tz1, mat_coolant_sump, ao_mode="none")
        add_box(batch, "vault", tx0 + 0.05, tx1 - 0.05, Y_SUB + 0.010, Y_SUB + 0.016, tz0 + 0.05, tz1 - 0.05, mat_catwalk, ao_mode="floor")

    # 4. Riveted Armored Blast Plates on North/South Vault containment walls
    for bpx in (-4.5, -1.5, 1.5, 4.5):
        add_box(batch, "vault", bpx - 1.32, bpx + 1.32, Y_SUB + 0.92, Y_GND - 0.48, -12.02, -11.88, mat_plate, bevel=0.025)

    # --- 6F. SECONDARY WINGS: WEST ARMORY, EAST BIO-LAB & NORTH GENERATOR HALL ---
    # 1. West Armory: Flush Wall Weapon Locker Banks & Ballistic Storage Racks along X = -22.0m!
    for az_loc in (-5.0, -1.5, 5.5, 11.5, 15.0):
        add_box(batch, "armory", -21.98, -21.35, Y_GND, 2.35, az_loc - 1.05, az_loc + 1.05, mat_dark_steel, bevel=0.02)
        add_box(batch, "armory", -21.37, -21.31, 0.14, 2.22, az_loc - 0.96, az_loc + 0.96, mat_plate, bevel=0.012)
        add_box(batch, "armory", -21.34, -21.28, 1.12, 1.24, az_loc - 0.92, az_loc + 0.92, mat_hazard, bevel=0.004, uv_scale=1.6)
    add_caged_wall_sconce(batch, "armory", "x", -22.0, 1.0, 2.0, 3.25, 2.94, mat_dark_steel, mat_plate, mat_glow_sodium)
    add_caged_wall_sconce(batch, "armory", "x", -22.0, 1.0, 11.5, 3.25, 2.94, mat_dark_steel, mat_plate, mat_glow_sodium)

    # 2. East Bio-Containment Lab: Upgraded Multi-Layered Specimen Vats (EXACT 3 collider footprints preserved!)
    for v_idx, vz in enumerate([7.5, 2.0, -3.5]):
        vx = 20.4
        add_cylinder(batch, "biolab", vx, Y_GND, 0.56, vz, 0.85, 16, mat_dark_steel, bevel=0.025, ao_mode="floor")
        add_cylinder(batch, "biolab", vx, 0.44, 0.56, vz, 0.87, 16, mat_hazard, bevel=0.006, ao_mode="floor", smooth=False)
        # Translucent glass outer cylinder over controlled bio-fluid inner core + dark organic specimen silhouette!
        add_cylinder(batch, "biolab", vx, 0.56, 3.16, vz, 0.60, 20, mat_bio_glass, ao_mode="none")
        add_cylinder(batch, "biolab", vx, 0.62, 3.10, vz, 0.44, 18, mat_glow_bio, ao_mode="none")
        add_cylinder(batch, "biolab", vx, 1.15, 2.65, vz, 0.22, 12, mat_dark_steel, bevel=0.04, ao_mode="none")
        add_cylinder(batch, "biolab", vx, 3.16, 3.66, vz, 0.88, 16, mat_dark_steel, bevel=0.025)
        # Overhead bio-filtration exhaust riser connecting vat cap straight into ceiling!
        add_cylinder(batch, "biolab", vx, 3.64, 4.42, vz, 0.24, 12, mat_corrug)
        for k in range(4):
            a = k * math.pi * 0.5 + math.pi * 0.25
            add_oriented_box(batch, "biolab", (vx + math.cos(a) * 0.68, 1.86, vz + math.sin(a) * 0.68), (0.12, 2.62, 0.12), mat_dark_steel, yaw_y=-a, bevel=0.012)
        colliders.append({
            "id": f"biovat_col_{v_idx}", "tag": "prop",
            "min_x": vx - 0.85, "max_x": vx + 0.85, "min_y": Y_GND, "max_y": 3.65, "min_z": vz - 0.85, "max_z": vz + 0.85,
            "blocks_bullets": True,
        })
    add_caged_wall_sconce(batch, "biolab", "x", 22.0, -1.0, 12.0, 3.25, 2.94, mat_dark_steel, mat_plate, mat_glow_bio)

    # 3. North Generator Hall: High-Voltage Transformer Wall + Overhead Power Busbar Conduits leading to Pack-a-Punch!
    for gx_t in (-4.8, -2.8, 2.8, 4.8):
        add_box(batch, "generator", gx_t - 0.82, gx_t + 0.82, Y_GND, 3.45, -27.98, -27.15, mat_dark_steel, bevel=0.025)
        add_box(batch, "generator", gx_t - 0.68, gx_t + 0.68, 0.45, 2.95, -27.17, -27.10, mat_corrug, bevel=0.012)
        add_box(batch, "generator", gx_t - 0.74, gx_t + 0.74, 0.18, 0.34, -27.16, -27.12, mat_hazard, bevel=0.004, uv_scale=1.5)
        # Vertical copper transformer coils rising to overhead power collector busbar
        add_cylinder(batch, "generator", gx_t, 3.45, 5.25, -27.55, 0.14, 12, mat_copper)
    # Leading-line overhead High-Voltage Busbar Conduits sweeping from Power Switch (Z=-27) -> Floor +1 Pack-a-Punch (Z=-17.9)!
    for bx_p in (-1.35, 0.0, 1.35):
        add_pipe_path(
            batch, "generator",
            [(bx_p, 2.15, -27.25), (bx_p, 7.25, -27.25), (bx_p, 7.25, -17.90)],
            0.095, mat_copper if bx_p == 0.0 else mat_dark_steel, mat_plate, segments=10, ao_mode="soffit",
        )
    add_caged_wall_sconce(batch, "generator", "z", -28.0, 1.0, -9.5, 3.30, 2.94, mat_dark_steel, mat_plate, mat_glow_mercury)
    add_caged_wall_sconce(batch, "generator", "z", -28.0, 1.0, 9.5, 3.30, 2.94, mat_dark_steel, mat_plate, mat_glow_mercury)

    # --- 6G. ENVIRONMENTAL STORYTELLING DECALS & LOCALIZED ORGANIC WET SSR PUDDLES ---
    # Wall & Floor Stencils from MatDecalAtlas (2 cols x 4 rows: V=0.75..1.0 Row0, 0.50..0.75 Row1, 0.25..0.50 Row2, 0.0..0.25 Row3)
    # Courtyard quarantine lane stripes & oil grime
    add_decal_quad(batch, "courtyard", (0.0, Y_GND + 0.008, 16.5), 4.6, 2.2, "+y", mat_decal, uv_rect=(0.0, 0.25, 0.5, 0.50))
    add_decal_quad(batch, "courtyard", (0.0, Y_GND + 0.008, 9.8), 4.2, 2.0, "+y", mat_decal, uv_rect=(0.0, 0.25, 0.5, 0.50))
    add_decal_quad(batch, "courtyard", (-9.5, Y_GND + 0.008, 20.3), 2.4, 2.4, "+y", mat_decal, uv_rect=(0.5, 0.25, 1.0, 0.50))
    # Bulkhead zone stencil signs centered cleanly in open bays between vertical pilasters (zero rib clipping!)
    add_decal_quad(batch, "atrium", (-13.92, 2.42, 10.4), 2.1, 1.05, "+x", mat_decal, uv_rect=(0.5, 0.50, 1.0, 0.75))   # COMMAND +1 / ARMORY
    add_decal_quad(batch, "atrium", (13.92, 2.42, 10.4), 2.1, 1.05, "-x", mat_decal, uv_rect=(0.5, 0.75, 1.0, 1.0))     # BIO-LAB BSL-4
    add_decal_quad(batch, "vault", (2.15, Y_SUB + 2.45, 7.14), 2.6, 1.25, "-z", mat_decal, uv_rect=(0.0, 0.50, 0.5, 0.75))  # REACTOR VAULT -1
    add_decal_quad(batch, "vault", (1.50, Y_SUB + 2.45, -11.84), 2.35, 1.15, "+z", mat_decal, uv_rect=(0.0, 0.50, 0.5, 0.75))
    # Weathered vertical rust/water-leak drip streaks underneath ducts & pipe manifolds
    for rx_d, ry_d, rz_d, ax_d in (
        (-13.94, 2.2, 8.0, "+x"), (13.94, 2.2, 8.0, "-x"),
        (-13.84, Y_SUB + 2.0, -2.5, "+x"), (13.84, Y_SUB + 2.0, -2.5, "-x"),
        (-2.2, Y_SUB + 1.8, -11.86, "+z"), (3.2, Y_SUB + 1.8, -11.86, "+z"),
    ):
        add_decal_quad(batch, "vault" if ry_d < 0 else "atrium", (rx_d, ry_d, rz_d), 1.6, 2.2, ax_d, mat_decal, uv_rect=(0.0, 0.0, 0.5, 0.25))
    # Floor oil/soot grime splatters near barrels & crates
    for gx_s, gy_s, gz_s, gs, gz_zone in (
        (-9.0, Y_GND, 21.8, 2.4, "courtyard"), (4.6, Y_GND, 7.6, 2.2, "atrium"),
        (-10.8, Y_SUB, 4.2, 2.8, "vault"), (4.4, Y_SUB, -10.5, 2.5, "vault"),
    ):
        add_decal_quad(batch, gz_zone, (gx_s, gy_s + 0.007, gz_s), gs, gs * 0.85, "+y", mat_decal, uv_rect=(0.5, 0.0, 1.0, 0.25), yaw_y=gx_s * 0.3)

    # LOCALIZED ORGANIC WET SSR PUDDLES (ONLY places with roughness 0.09-0.15 < 0.22 SSR threshold!)
    # Dry bunker concrete stays matte 0.74-0.90; these soft-feathered puddles reflect lights dramatically!
    for px, py, pz, pw, pd, p_yaw, p_zone in (
        (-9.4, Y_GND, 20.3, 2.4, 2.1, 0.4, "courtyard"),      # Under decon shower drain
        (1.4, Y_GND, 21.8, 2.6, 2.0, 1.2, "courtyard"),       # Leaking breached airlock seal
        (-2.2, Y_GND, 12.6, 2.3, 1.9, 0.7, "courtyard"),      # Courtyard checkpoint condensation
        (1.3, Y_GND, 2.4, 1.7, 2.4, 0.2, "bridge"),           # Center Bridge edge condensation streak (catches Title light!)
        (-1.2, Y_GND, -3.2, 1.6, 2.2, 1.8, "bridge"),         # Center Bridge mid-span drip
        (-11.6, Y_UP, -4.5, 1.9, 2.2, 0.6, "catwalk_w"),      # Upper catwalk HVAC drip
        (2.4, Y_UP, -14.8, 2.3, 1.9, 2.1, "overlook"),        # Overlook puddle catching Pack-a-Punch violet glow!
        (-11.4, Y_SUB, -2.4, 3.0, 2.4, 0.5, "vault"),         # Beneath West coolant pipe riser
        (11.2, Y_SUB, -2.6, 2.8, 2.3, 1.9, "vault"),          # Beneath East coolant pipe riser
        (-4.8, Y_SUB, -6.5, 2.8, 2.2, 1.1, "vault"),          # Vault boss arena coolant runoff
        (5.4, Y_SUB, 2.2, 2.6, 2.1, 2.6, "vault"),            # Vault south condensation pool
        (18.6, Y_GND, 2.2, 2.4, 2.8, 0.3, "biolab"),          # Bio-Lab vat condensation
    ):
        add_decal_quad(batch, p_zone, (px, py + 0.005, pz), pw, pd, "+y", mat_puddle, yaw_y=p_yaw)

    # =========================================================================
    # 7. FIXTURE-MOTIVATED DYNAMIC LIGHTS & GROUNDED POLY HAVEN PROPS
    # =========================================================================
    # Tightened Armory & Bio-Lab ranges (12.0-12.5m) prevent green Bio-Lab light bleeding through walls onto Courtyard!
    lights.extend([
        {"x": 0.0, "y": 4.22, "z": 16.0, "color": [1.0, 0.74, 0.46], "intensity": 165000.0, "range": 24.0, "shadows": True, "kind": "spot"},
        {"x": -9.5, "y": 3.55, "z": 19.0, "color": [1.0, 0.38, 0.18], "intensity": 48000.0, "range": 13.0, "shadows": False, "kind": "point"},
        {"x": 9.5, "y": 3.55, "z": 19.0, "color": [0.42, 0.76, 0.96], "intensity": 48000.0, "range": 13.0, "shadows": False, "kind": "point"},
        # Central Double-Height Atrium volumetric god-ray shafts directly inside high-bay luminaires!
        {"x": 0.0, "y": 7.85, "z": 2.2, "color": [0.72, 0.86, 1.0], "intensity": 340000.0, "range": 36.0, "shadows": True, "kind": "spot"},
        {"x": 0.0, "y": 7.85, "z": -6.5, "color": [0.46, 0.78, 1.0], "intensity": 290000.0, "range": 34.0, "shadows": True, "kind": "spot"},
        # Sub-Level Reactor Plasma Core Cerenkov cyan bounce + Warden Pit amber-crimson spot
        {"x": 0.0, "y": -1.8, "z": -2.5, "color": [0.08, 0.82, 1.0], "intensity": 145000.0, "range": 20.0, "shadows": False, "kind": "point"},
        {"x": 0.0, "y": -0.35, "z": -7.8, "color": [0.96, 0.34, 0.14], "intensity": 195000.0, "range": 20.0, "shadows": True, "kind": "spot"},
        # Upper Command Overlook Pack-a-Punch Mk.II focused violet spotlight (tighter pool, zero neon wash!)
        {"x": 0.0, "y": 7.55, "z": -16.2, "color": [0.68, 0.34, 1.0], "intensity": 225000.0, "range": 18.0, "shadows": True, "kind": "spot"},
        {"x": -11.5, "y": 7.2, "z": -4.0, "color": [0.66, 0.82, 1.0], "intensity": 68000.0, "range": 15.0, "shadows": False, "kind": "point"},
        {"x": 11.5, "y": 7.2, "z": -4.0, "color": [0.66, 0.82, 1.0], "intensity": 68000.0, "range": 15.0, "shadows": False, "kind": "point"},
        # West Armory warm sodium (range 12.5m -> stays inside Armory!)
        {"x": -18.0, "y": 3.9, "z": 5.0, "color": [1.0, 0.66, 0.30], "intensity": 88000.0, "range": 12.5, "shadows": False, "kind": "point"},
        # East Bio-Lab emerald containment (range 12.0m -> zero bleed into Courtyard!)
        {"x": 18.0, "y": 3.8, "z": 2.0, "color": [0.16, 0.92, 0.44], "intensity": 86000.0, "range": 12.0, "shadows": False, "kind": "point"},
        # North Generator Hall cold mercury industrial spotlight
        {"x": 0.0, "y": 7.85, "z": -23.0, "color": [0.80, 0.90, 1.0], "intensity": 210000.0, "range": 25.0, "shadows": True, "kind": "spot"},
    ])

    # Verified Poly Haven glTF pivot offsets (KILLS half-buried pipes, sunk crates, floating ammo & floating lamps!):
    #   Barrel_01:                  minY = -0.007  -> y = floor + 0.007 * s
    #   concrete_road_barrier_02:   minY = -0.003  -> y = floor + 0.003 * s
    #   old_military_crate:         minY = -0.102, height = 0.360 -> y = floor + 0.102 * s, top = floor + 0.360 * s
    #   ammo_box:                   minY = -0.021  -> y = base_y + 0.021 * s
    #   modular_industrial_pipes_01:minY = -0.977  -> y = floor + 0.977 * s  (was sunk 1m underground!)
    #   caged_hanging_light:        maxY =  0.000  -> mount FLUSH to ceiling/truss bottom!
    #   korean_fire_extinguisher_01:minY =  0.000  -> seated inside wall safety cabinets!
    def p_barrel(x: float, fy: float, z: float, ry: float, s: float = 1.05) -> dict:
        return {"model": "models/props/Barrel_01/Barrel_01_1k.gltf", "x": x, "y": round(fy + 0.007 * s, 3), "z": z, "ry": ry, "scale": s}

    def p_barrier(x: float, fy: float, z: float, ry: float, s: float = 1.0) -> dict:
        return {"model": "models/hero/jersey_barrier_weathered.glb", "x": x, "y": round(fy + 0.003 * s, 3), "z": z, "ry": ry, "scale": s}

    def p_crate(x: float, fy: float, z: float, ry: float, s: float = 1.15) -> dict:
        return {"model": "models/props/old_military_crate/old_military_crate_1k.gltf", "x": x, "y": round(fy + 0.102 * s, 3), "z": z, "ry": ry, "scale": s}

    def p_ammo(x: float, base_y: float, z: float, ry: float, s: float = 1.35) -> dict:
        return {"model": "models/props/ammo_box/ammo_box_1k.gltf", "x": x, "y": round(base_y + 0.021 * s, 3), "z": z, "ry": ry, "scale": s}

    def p_pipes(x: float, fy: float, z: float, ry: float, s: float = 1.15) -> dict:
        return {"model": "models/props/modular_industrial_pipes_01/modular_industrial_pipes_01_1k.gltf", "x": x, "y": round(fy + 0.977 * s, 3), "z": z, "ry": ry, "scale": s}

    def p_hang_lamp(x: float, ceil_y: float, z: float, s: float = 1.25) -> dict:
        return {"model": "models/props/caged_hanging_light/caged_hanging_light_1k.gltf", "x": x, "y": round(ceil_y, 3), "z": z, "ry": 0.0, "scale": s}

    def p_wall_lamp(x: float, y: float, z: float, ry: float, s: float = 1.45) -> dict:
        return {"model": "models/props/industrial_wall_lamp/industrial_wall_lamp_1k.gltf", "x": x, "y": y, "z": z, "ry": ry, "scale": s}

    def p_extinguisher(x: float, fy: float, z: float, ry: float, s: float = 0.95) -> dict:
        return {"model": "models/props/korean_fire_extinguisher_01/korean_fire_extinguisher_01_1k.gltf", "x": x, "y": round(fy + 0.02, 3), "z": z, "ry": ry, "scale": s}

    props.extend([
        # --- Courtyard Quarantine Checkpoint Clusters (Pillar-Tucked Barricades + Wide-Open Central Kiting Ring!) ---
        p_barrier(-7.8, Y_GND, 11.4, 0.0, 1.00),
        p_barrier(7.8, Y_GND, 11.4, 0.0, 1.00),
        p_crate(-7.6, Y_GND, 18.1, 0.22, 1.15),
        p_ammo(-7.55, Y_GND + 0.360 * 1.15, 18.05, 1.05, 1.32),   # Seated FLUSH on top of crate beside West pillar!
        p_crate(7.6, Y_GND, 18.1, -0.25, 1.15),
        p_ammo(7.55, Y_GND + 0.360 * 1.15, 18.05, 0.55, 1.32),    # Seated FLUSH on top of crate beside East pillar!
        p_ammo(7.8, Y_GND, 11.88, 0.75, 1.30),                    # Tucked behind East sandbag/barrier cover!
        # Outer Courtyard supply clusters
        p_barrel(-9.6, Y_GND, 22.0, 0.4, 1.06),
        p_barrel(-8.8, Y_GND, 22.4, 1.9, 1.02),
        p_barrel(8.8, Y_GND, 21.8, 0.9, 1.06),
        p_barrel(9.5, Y_GND, 22.2, 2.4, 1.00),
        p_crate(-12.2, Y_GND, 21.2, 0.08, 1.22),
        p_crate(-12.2, Y_GND + 0.360 * 1.22, 21.2, 0.14, 1.08),
        p_crate(12.0, Y_GND, 19.5, -0.15, 1.18),
        p_extinguisher(-13.65, Y_GND, 22.8, 1.57, 0.95),        # Recessed inside wall cabinet!

        # --- Central Atrium & Bridge Perimeter Dressing ---
        p_crate(-4.1, Y_GND, 7.6, 0.25, 1.12),
        p_ammo(-4.0, Y_GND + 0.360 * 1.12, 7.55, 0.95, 1.30),
        p_barrel(4.3, Y_GND, 7.6, 0.5, 1.04),
        p_barrel(5.0, Y_GND, 7.9, 2.1, 0.98),
        p_crate(-12.8, Y_GND, 4.8, 0.1, 1.15),
        p_barrel(12.8, Y_GND, 4.6, 1.4, 1.04),
        p_barrel(12.6, Y_GND, -6.8, 0.3, 1.04),
        p_crate(-12.6, Y_GND, -8.2, 0.22, 1.12),

        # --- Overhead Caged Hanging Lamps Mounted FLUSH to Ceilings/Trusses (clear of spinning fans at Z=2.2,-6.5!) ---
        p_hang_lamp(-6.5, 4.50, 15.2, 1.20),
        p_hang_lamp(6.5, 4.50, 15.2, 1.20),
        p_hang_lamp(0.0, 4.50, 20.5, 1.25),
        p_hang_lamp(-6.2, 7.45, -1.8, 1.45),
        p_hang_lamp(6.2, 7.45, -1.8, 1.45),
        p_hang_lamp(0.0, 7.45, -15.6, 1.45),                    # Framed directly over Pack-a-Punch!
        p_hang_lamp(-6.5, 7.45, -22.5, 1.40),
        p_hang_lamp(6.5, 7.45, -22.5, 1.40),
        p_hang_lamp(-18.0, 4.40, 10.0, 1.25),
        p_hang_lamp(18.0, 4.40, 8.0, 1.25),

        # --- Industrial Wall Sconce Lamps grounded onto Wall Pilasters ---
        p_wall_lamp(-13.78, 3.0, 9.0, 1.57, 1.45),
        p_wall_lamp(13.78, 3.0, 9.0, -1.57, 1.45),
        p_wall_lamp(-13.78, 6.5, -14.5, 1.57, 1.50),
        p_wall_lamp(13.78, 6.5, -14.5, -1.57, 1.50),
        p_wall_lamp(-3.2, -1.4, -11.78, 0.0, 1.50),
        p_wall_lamp(3.2, -1.4, -11.78, 0.0, 1.50),

        # --- Full-Height Grounded Modular Industrial Pipe Manifolds (FIXED +0.977*s — ZERO half-buried U-hooks!) ---
        p_pipes(-13.68, Y_GND, 8.0, 1.57, 1.18),
        p_pipes(13.68, Y_GND, 8.0, -1.57, 1.18),
        p_pipes(-13.62, Y_UP, -16.8, 1.57, 1.15),
        p_pipes(13.62, Y_UP, -16.8, -1.57, 1.15),
        p_pipes(-2.4, Y_SUB, -11.68, 0.0, 1.22),
        p_pipes(2.8, Y_SUB, -11.68, 0.0, 1.22),
        p_pipes(-13.56, Y_SUB, 2.2, 1.57, 1.22),
        p_pipes(13.56, Y_SUB, 2.2, -1.57, 1.22),

        # --- Upper Command Overlook (+4.2m) Supply Clusters & Cabinet Extinguisher ---
        p_crate(-10.8, Y_UP, -17.3, 0.25, 1.12),
        p_ammo(-10.7, Y_UP + 0.360 * 1.12, -17.25, 0.85, 1.30),
        p_crate(10.8, Y_UP, -17.2, -0.30, 1.12),
        p_ammo(10.7, Y_UP + 0.360 * 1.12, -17.15, 0.2, 1.30),
        p_extinguisher(-13.65, Y_UP, -11.2, 1.57, 0.95),        # Mounted cleanly inside wall cabinet!

        # --- Sub-Level Reactor Vault (-4.2m) & Wings Asymmetric Maintenance Clusters ---
        p_barrel(-11.4, Y_SUB, 4.4, 0.2, 1.06),
        p_barrel(-10.6, Y_SUB, 4.9, 1.4, 1.00),
        p_crate(10.8, Y_SUB, 4.4, -0.32, 1.18),
        p_ammo(10.7, Y_SUB + 0.360 * 1.18, 4.35, 0.5, 1.30),
        p_barrel(-11.6, Y_SUB, -9.8, 0.9, 1.04),
        p_barrel(11.4, Y_SUB, -9.6, 2.3, 1.06),
        p_barrel(10.2, Y_GND, -24.5, 0.8, 1.05),
        p_crate(-19.5, Y_GND, 14.5, 0.3, 1.18),
        p_crate(-19.8, Y_GND, -4.0, 1.4, 1.12),
        p_ammo(-17.4, Y_GND, 12.2, 0.7, 1.32),
        p_extinguisher(13.65, Y_GND, -26.8, -1.57, 0.95),       # Mounted cleanly inside wall cabinet!
    ])

    # =========================================================================
    # 8. ZERO-CLIP 37-NODE / 48-EDGE 3D MULTI-FLOOR NAVMESH (100% REACHABILITY + AI PARITY!)
    # =========================================================================
    nav_nodes = [
        {"id": 0, "x": 0.0, "y": 0.0, "z": 20.0, "floor": 0, "zone": "courtyard"},
        {"id": 1, "x": -8.2, "y": 0.0, "z": 15.0, "floor": 0, "zone": "courtyard"},
        {"id": 2, "x": 8.2, "y": 0.0, "z": 15.0, "floor": 0, "zone": "courtyard"},
        {"id": 3, "x": 0.0, "y": 0.0, "z": 9.2, "floor": 0, "zone": "courtyard"},
        {"id": 4, "x": -12.0, "y": 0.0, "z": 13.5, "floor": 0, "zone": "courtyard"},
        {"id": 5, "x": 12.0, "y": 0.0, "z": 13.5, "floor": 0, "zone": "courtyard"},
        {"id": 6, "x": 0.0, "y": 0.0, "z": 3.0, "floor": 0, "zone": "atrium"},
        {"id": 7, "x": 0.0, "y": 0.0, "z": -5.0, "floor": 0, "zone": "atrium"},
        {"id": 8, "x": -11.8, "y": 0.0, "z": 3.5, "floor": 0, "zone": "atrium"},
        {"id": 9, "x": -11.8, "y": 0.0, "z": -3.5, "floor": 0, "zone": "atrium"},
        {"id": 10, "x": 11.8, "y": 0.0, "z": -18.5, "floor": 0, "zone": "generator"},
        {"id": 11, "x": 11.8, "y": 0.0, "z": -3.5, "floor": 0, "zone": "atrium"},
        {"id": 12, "x": -18.0, "y": 0.0, "z": 14.5, "floor": 0, "zone": "armory"},
        {"id": 13, "x": -18.0, "y": 0.0, "z": 5.0, "floor": 0, "zone": "armory"},
        {"id": 14, "x": -18.0, "y": 0.0, "z": -3.5, "floor": 0, "zone": "armory"},
        {"id": 15, "x": 18.0, "y": 0.0, "z": 14.5, "floor": 0, "zone": "biolab"},
        {"id": 16, "x": 18.0, "y": 0.0, "z": 2.0, "floor": 0, "zone": "biolab"},
        {"id": 17, "x": 18.0, "y": 0.0, "z": -3.5, "floor": 0, "zone": "biolab"},
        {"id": 18, "x": 0.0, "y": 0.0, "z": -18.5, "floor": 0, "zone": "generator"},
        {"id": 19, "x": -8.0, "y": 0.0, "z": -18.5, "floor": 0, "zone": "generator"},
        {"id": 20, "x": 8.0, "y": 0.0, "z": -18.5, "floor": 0, "zone": "generator"},
        {"id": 21, "x": 0.0, "y": 0.0, "z": -24.5, "floor": 0, "zone": "generator"},
        {"id": 22, "x": -11.8, "y": 0.0, "z": -18.5, "floor": 0, "zone": "generator"},
        {"id": 23, "x": -12.0, "y": 2.1, "z": 7.0, "floor": 1, "zone": "catwalk"},
        {"id": 24, "x": -12.0, "y": 4.2, "z": 1.0, "floor": 1, "zone": "catwalk"},
        {"id": 25, "x": -12.0, "y": 4.2, "z": -14.5, "floor": 1, "zone": "catwalk"},
        {"id": 26, "x": 12.0, "y": 2.1, "z": 7.0, "floor": 1, "zone": "catwalk"},
        {"id": 27, "x": 12.0, "y": 4.2, "z": 1.0, "floor": 1, "zone": "catwalk"},
        {"id": 28, "x": 12.0, "y": 4.2, "z": -14.5, "floor": 1, "zone": "catwalk"},
        {"id": 29, "x": 0.0, "y": 4.2, "z": -14.5, "floor": 1, "zone": "overlook"},
        {"id": 30, "x": -8.0, "y": -2.1, "z": -11.5, "floor": -1, "zone": "vault"},
        {"id": 31, "x": 8.0, "y": -2.1, "z": -11.5, "floor": -1, "zone": "vault"},
        {"id": 32, "x": -8.0, "y": -4.2, "z": -5.5, "floor": -1, "zone": "vault"},
        {"id": 33, "x": 8.0, "y": -4.2, "z": -5.5, "floor": -1, "zone": "vault"},
        {"id": 34, "x": -6.0, "y": -4.2, "z": 3.5, "floor": -1, "zone": "vault"},
        {"id": 35, "x": 6.0, "y": -4.2, "z": 3.5, "floor": -1, "zone": "vault"},
        {"id": 36, "x": 0.0, "y": -4.2, "z": 4.8, "floor": -1, "zone": "vault"},
    ]

    nav_edges = [
        [0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3], [1, 4], [2, 5], [3, 6], [4, 23], [5, 26],
        [6, 7], [7, 18], [8, 9], [9, 22], [11, 10], [10, 20],
        [4, 12], [12, 13], [13, 14], [14, 9],
        [5, 15], [15, 16], [16, 17], [17, 11],
        [18, 19], [18, 20], [18, 21], [19, 20], [19, 21], [20, 21], [19, 22],
        [23, 24], [24, 25], [25, 29], [26, 27], [27, 28], [28, 29],
        [19, 30], [30, 32], [20, 31], [31, 33],
        [32, 33], [32, 34], [33, 35], [34, 36], [35, 36], [34, 35],
    ]

    map_json = {
        "id": "facility_lazarus",
        "name": "FACILITY LAZARUS // 3-FLOOR BLACK-SITE",
        "glb": "maps/facility_lazarus.glb",
        "bounds": {"min_x": -22.5, "max_x": 22.5, "min_y": -4.8, "max_y": 8.6, "min_z": -28.5, "max_z": 24.5},
        "squad_spawns": [
            {"x": -2.2, "y": 0.0, "z": 19.5, "yaw": 0.0},
            {"x": 2.2, "y": 0.0, "z": 19.5, "yaw": 0.0},
            {"x": -3.2, "y": 0.0, "z": 21.5, "yaw": 0.0},
            {"x": 3.2, "y": 0.0, "z": 21.5, "yaw": 0.0},
        ],
        "power_switch": {"x": 0.0, "y": 0.0, "z": -26.8, "floor": 0},
        "pack_a_punch": {"x": 0.0, "y": 4.2, "z": -16.8, "floor": 1},
        "relays": [
            {"id": "relay_biolab", "name": "BIO-LAB CONTAINMENT RELAY", "x": 17.5, "y": 0.0, "z": 2.0, "floor": 0},
            {"id": "relay_generator", "name": "GENERATOR CORE RELAY", "x": -9.5, "y": 0.0, "z": -23.5, "floor": 0},
            {"id": "relay_vault", "name": "REACTOR VAULT RELAY", "x": 0.0, "y": -4.2, "z": 4.8, "floor": -1},
        ],
        "warden_spawn": {"x": 0.0, "y": -4.2, "z": -8.5, "floor": -1},
        "wall_buys": [
            {"weapon_id": "m14", "cost": 500, "x": -11.5, "y": 0.0, "z": 23.0, "floor": 0},
            {"weapon_id": "mp40", "cost": 1000, "x": -18.5, "y": 0.0, "z": 8.0, "floor": 0},
            {"weapon_id": "stg44", "cost": 1500, "x": -12.0, "y": 4.2, "z": -4.5, "floor": 1},
            {"weapon_id": "ak74u", "cost": 1200, "x": 12.0, "y": 4.2, "z": -4.5, "floor": 1},
            {"weapon_id": "galil", "cost": 2000, "x": 10.5, "y": 0.0, "z": -25.0, "floor": 0},
        ],
        "perks": [
            {"perk_id": "juggernog", "name": "JUGGERNOG", "cost": 2500, "x": -20.6, "y": 0.0, "z": 2.0, "floor": 0},
            {"perk_id": "speed_cola", "name": "SPEED COLA", "cost": 3000, "x": 12.2, "y": 4.2, "z": -16.8, "floor": 1},
            {"perk_id": "double_tap", "name": "DOUBLE TAP II", "cost": 2000, "x": -12.2, "y": 4.2, "z": -16.8, "floor": 1},
            {"perk_id": "stamin_up", "name": "STAMIN-UP", "cost": 2000, "x": 11.5, "y": 0.0, "z": 22.8, "floor": 0},
        ],
        "zombie_spawns": [
            {"x": -8.2, "y": 0.0, "z": 9.2, "floor": 0},
            {"x": 8.2, "y": 0.0, "z": 9.2, "floor": 0},
            {"x": 0.0, "y": 0.0, "z": 5.5, "floor": 0},
            {"x": -18.5, "y": 0.0, "z": 0.0, "floor": 0},
            {"x": 18.5, "y": 0.0, "z": 9.5, "floor": 0},
            {"x": -11.5, "y": 4.2, "z": -10.0, "floor": 1},
            {"x": 11.5, "y": 4.2, "z": -10.0, "floor": 1},
            {"x": -8.5, "y": 0.0, "z": -25.0, "floor": 0},
            {"x": 8.5, "y": 0.0, "z": -25.0, "floor": 0},
            {"x": -11.4, "y": -4.2, "z": -6.5, "floor": -1},
            {"x": 11.4, "y": -4.2, "z": -6.5, "floor": -1},
            {"x": 0.0, "y": -4.2, "z": 5.5, "floor": -1},
            {"x": -11.8, "y": 0.0, "z": 17.5, "floor": 0},
            {"x": 11.8, "y": 0.0, "z": 17.5, "floor": 0},
            {"x": -11.8, "y": 0.0, "z": -2.0, "floor": 0},
            {"x": 11.8, "y": 0.0, "z": -2.0, "floor": 0},
        ],
        "walkable_surfaces": surfaces,
        "colliders": colliders,
        "doors": doors,
        "lights": lights,
        "props": props,
        "nav_nodes": nav_nodes,
        "nav_edges": nav_edges,
    }

    # Automated AI-Parity & Zero-Clip Navmesh Verification Gate!
    if BASELINE_JSON.exists():
        base = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
        immutable_keys = [
            "id", "name", "glb", "bounds", "squad_spawns", "power_switch", "pack_a_punch",
            "relays", "warden_spawn", "wall_buys", "perks", "walkable_surfaces", "doors",
        ]
        mismatches = [k for k in immutable_keys if map_json[k] != base[k]]
        if mismatches:
            raise RuntimeError(f"AI-PARITY IMMUTABLE JSON CHECK FAILED on keys: {', '.join(mismatches)}")
        print(f"[PARITY] 100% BIT-EXACT MATCH across all {len(immutable_keys)} immutable AI/gameplay keys!", flush=True)

    # Strict Navmesh, Railing & Spawn Zero-Overlap Assertions (guards GEN 550 v5 TarMAC + unit tests!)
    assert len(nav_nodes) == 37, f"Expected 37 nav_nodes, got {len(nav_nodes)}"
    assert len(nav_edges) == 48, f"Expected 48 nav_edges, got {len(nav_edges)}"
    shoot_through = sum(1 for c in colliders if not c["blocks_bullets"])
    assert shoot_through >= 23, f"Expected >=23 shoot-through colliders, got {shoot_through}"

    def _resolve_y(x: float, cy: float, z: float, step: float = 0.72) -> float:
        best = map_json["bounds"]["min_y"] - 2.0
        for s in surfaces:
            if s["min_x"] - 0.22 <= x <= s["max_x"] + 0.22 and s["min_z"] - 0.22 <= z <= s["max_z"] + 0.22:
                sy = s["y_min_z"] if s["kind"] == "flat" else s["y_min_z"] + (s["y_max_z"] - s["y_min_z"]) * max(0.0, min(1.0, (z - s["min_z"]) / (s["max_z"] - s["min_z"])))
                if sy <= cy + step and sy > best:
                    best = sy
        return -4.2 if best < map_json["bounds"]["min_y"] else best

    def _hits_col(x: float, y: float, z: float, r: float) -> list[str]:
        hits = []
        for c in colliders:
            if c["max_y"] <= y + 0.18 or c["min_y"] >= y + 1.85:
                continue
            cx = max(c["min_x"], min(x, c["max_x"]))
            cz = max(c["min_z"], min(z, c["max_z"]))
            if (x - cx) ** 2 + (z - cz) ** 2 < r * r:
                hits.append(c["id"])
        return hits

    for nd in nav_nodes:
        assert abs(_resolve_y(nd["x"], nd["y"], nd["z"]) - nd["y"]) < 0.25, f"Nav node {nd['id']} off floor!"
        assert not _hits_col(nd["x"], nd["y"], nd["z"], 0.38), f"Nav node {nd['id']} inside collider!"
    for a, b in nav_edges:
        na, nb = nav_nodes[a], nav_nodes[b]
        for k in range(1, 16):
            t = k / 16.0
            px, py, pz = na["x"] + (nb["x"] - na["x"]) * t, na["y"] + (nb["y"] - na["y"]) * t, na["z"] + (nb["z"] - na["z"]) * t
            assert _resolve_y(px, py + 0.25, pz) >= py - 1.1, f"Nav edge [{a}->{b}] drops into pit at t={t:.2f}!"
            assert not _hits_col(px, py, pz, 0.38), f"Nav edge [{a}->{b}] clips collider at t={t:.2f}: {_hits_col(px, py, pz, 0.38)}"
    for idx_sp, sp in enumerate(map_json["zombie_spawns"]):
        assert abs(_resolve_y(sp["x"], sp["y"], sp["z"]) - sp["y"]) < 0.25, f"Zombie spawn {idx_sp} off floor!"
        assert not _hits_col(sp["x"], sp["y"], sp["z"], 0.45), f"Zombie spawn {idx_sp} inside collider: {_hits_col(sp['x'], sp['y'], sp['z'], 0.45)}"
    print(f"[NAVMESH] VERIFIED 0/37 node errors, 0/48 edge clips, 0/{len(map_json['zombie_spawns'])} spawn overlaps, {shoot_through} shoot-through rails/cover!", flush=True)

    OUT_JSON.write_text(json.dumps(map_json, indent=2), encoding="utf-8")
    print(f"[JSON] Exported {OUT_JSON} ({len(surfaces)} surfaces, {len(colliders)} colliders, {len(nav_nodes)} nav nodes, {len(props)} grounded props)", flush=True)

    # Finalize zone-batched static meshes into scene!
    batched_meshes = batch.finalize_into_scene()
    total_nodes = len([o for o in bpy.context.scene.objects if o.type == "MESH"])
    print(f"[BATCH] Merged {batch.raw_primitives} architectural primitives -> {batched_meshes} zone-batched meshes (+2 shader targets = {total_nodes} draw calls!)", flush=True)

    # Export glTF Binary (.glb) with real resized 1024px JPEG PBR, ORM packing & STRICTLY COLOR_0 (zero COLOR_1 warning spam!)
    bpy.ops.export_scene.gltf(
        filepath=str(OUT_GLB),
        export_format="GLB",
        export_yup=True,
        export_image_format="JPEG",
        export_image_quality=84,
        export_materials="EXPORT",
        export_texcoords=True,
        export_normals=True,
        export_tangents=True,
        export_vertex_color="ACTIVE",
        export_all_vertex_colors=False,
        export_apply=True,
    )
    sz_mb = OUT_GLB.stat().st_size / (1024 * 1024)
    print(f"[GLB]  Exported {OUT_GLB} ({sz_mb:.2f} MB)", flush=True)

    # Render 4 Blender EEVEE Architectural Verification Shots across all 4 Hero Zones!
    render_zone_previews()


def render_zone_previews() -> None:
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 960
    scene.render.resolution_y = 540
    scene.world = bpy.data.worlds.new("FacilityPreviewWorld")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs[0].default_value = (0.04, 0.055, 0.075, 1.0)
    scene.world.node_tree.nodes["Background"].inputs[1].default_value = 0.65

    # Preview fill lights matching our 4 zone lighting temperatures
    preview_lights = [
        ("L_Court", (0.0, 3.8, 16.0), (1.0, 0.78, 0.52), 2600.0),
        ("L_Atrium1", (0.0, 7.2, 2.2), (0.72, 0.86, 1.0), 5500.0),
        ("L_Atrium2", (0.0, 7.2, -6.5), (0.55, 0.82, 1.0), 4800.0),
        ("L_Overlook", (0.0, 7.0, -15.5), (0.76, 0.54, 1.0), 3800.0),
        ("L_VaultCore", (0.0, -1.8, -2.5), (0.18, 0.85, 1.0), 3600.0),
        ("L_VaultBoss", (0.0, -1.0, -8.5), (1.0, 0.48, 0.24), 3200.0),
    ]
    for nm, pos_w, col, en in preview_lights:
        ld = bpy.data.lights.new(nm, type="POINT")
        ld.energy = en
        ld.color = col
        ld.shadow_soft_size = 0.6
        lo = bpy.data.objects.new(nm, ld)
        lo.location = w2b(*pos_w)
        scene.collection.objects.link(lo)

    cam_d = bpy.data.cameras.new("ZoneCam")
    cam_d.lens = 24.0
    cam = bpy.data.objects.new("ZoneCam", cam_d)
    scene.collection.objects.link(cam)
    scene.camera = cam

    shots = [
        ("01_atrium_bridge_title.png", (0.0, 1.75, 8.8), (0.0, 1.9, -12.0)),
        ("02_courtyard_quarantine.png", (-5.5, 1.75, 21.8), (0.5, 1.6, 11.5)),
        ("03_overlook_consoles_pap.png", (-7.2, 5.85, -12.6), (1.5, 5.2, -17.4)),
        ("04_reactor_vault_pit.png", (5.8, -2.25, 3.8), (-0.8, -2.3, -4.8)),
        ("05_m14_wallbuy_courtyard.png", (-9.4, 1.60, 20.6), (-11.5, 1.38, 23.9)),
    ]
    for fname, eye_w, target_w in shots:
        cam.location = w2b(*eye_w)
        cam.rotation_euler = (Vector(w2b(*target_w)) - cam.location).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = str(PREVIEW_DIR / fname)
        bpy.ops.render.render(write_still=True)
    print(f"[PREVIEW] Rendered 4 zone verification shots -> {PREVIEW_DIR}", flush=True)


if __name__ == "__main__":
    build_facility_lazarus()
