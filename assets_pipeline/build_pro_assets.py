"""
Project Lazarus — AAA Hard-Surface Hero Asset Pipeline (Blender 5.3.1 CLI)
==========================================================================
Builds crisp, weathered, glTF-ORM PBR hero `.glb` assets using real Poly Haven
PBR maps (packed cleanly via fresh 512px/1024px buffers with mandatory pixel
decode) + deterministic procedural hazard chevron & CRT telemetry atlases:
  1. `pack_a_punch_mk2.glb`      — Hard-surface Weapon Forge + `PaP_AetherCoreMesh` shader hook
  2. `containment_relay.glb`     — Hard-surface Containment Pylon + `Relay_PlasmaCoreMesh`
  3. `blast_door_heavy.glb`      — Centered 0.55x3.5x4.0m armored sliding blast door (replaces flat cuboids!)
  4. `power_switch_console.glb`  — High-voltage switchgear cabinet + dual copper knife-switch lever
  5. `perk_machine_pbr.glb`      — Retro-industrial containment perk dispenser (replaces 0-tex legacy GLB!)
  6. `lazarus_warden.glb`        — Armor/material polish on rigged 2.75m Boss (preserves armature + clips 0..3!)

NOTE: Intentionally skips `zombie_hazmat.glb` and `zombie_shambler.glb` (owned by
`@anim-eng` `build_zombie_anims.py`) so zero skeletal animation work is overwritten.
"""
from __future__ import annotations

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
HERO_DIR = ROOT / "native" / "assets" / "models" / "hero"
CHAR_DIR = ROOT / "native" / "assets" / "models" / "characters"
PREVIEW_DIR = Path(
    r"C:\Users\Goat\.gemini\antigravity\brain\0c327b20-757b-47f8-88a6-12490b71e254\scratch\pro_previews"
)


def reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def box_uv_project(obj: bpy.types.Object, scale: float = 1.0) -> None:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    uv_layer = bm.loops.layers.uv.verify()
    for face in bm.faces:
        n = face.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for loop in face.loops:
            co = loop.vert.co
            if az >= ax and az >= ay:
                u, v = co.x * scale, co.y * scale
            elif ax >= ay:
                u, v = co.y * scale, co.z * scale
            else:
                u, v = co.x * scale, co.z * scale
            loop[uv_layer].uv = (u, v)
    bm.to_mesh(obj.data)
    bm.free()


def set_face_uv_rect(obj: bpy.types.Object, uv_rect: tuple[float, float, float, float]) -> None:
    """Maps every face cleanly onto `uv_rect = (u0, v0, u1, v1)` for crisp screen/sign quads."""
    u0, v0, u1, v1 = uv_rect
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    uv_layer = bm.loops.layers.uv.verify()
    xs = [v.co.x for v in bm.verts]
    ys = [v.co.y for v in bm.verts]
    zs = [v.co.z for v in bm.verts]
    dx = max(1e-5, max(xs) - min(xs))
    dy = max(1e-5, max(ys) - min(ys))
    dz = max(1e-5, max(zs) - min(zs))
    x_min, y_min, z_min = min(xs), min(ys), min(zs)
    for face in bm.faces:
        n = face.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for loop in face.loops:
            co = loop.vert.co
            if ay >= ax and ay >= az:
                tx = (co.x - x_min) / dx
                ty = (co.z - z_min) / dz
            elif ax >= ay and ax >= az:
                tx = (co.y - y_min) / dy
                ty = (co.z - z_min) / dz
            else:
                tx = (co.x - x_min) / dx
                ty = (co.y - y_min) / dy
            loop[uv_layer].uv = (u0 + tx * (u1 - u0), v0 + ty * (v1 - v0))
    bm.to_mesh(obj.data)
    bm.free()


def add_beveled_box(
    name: str,
    loc: tuple[float, float, float],
    size: tuple[float, float, float],
    mat: bpy.types.Material,
    bevel: float = 0.02,
    rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    uv_scale: float = 0.85,
    uv_rect: tuple[float, float, float, float] | None = None,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=size, verts=bm.verts)
    if bevel > 0.0:
        bmesh.ops.bevel(
            bm,
            geom=list(bm.edges),
            offset=min(bevel, min(size) * 0.26),
            segments=2,
            affect="EDGES",
            clamp_overlap=True,
        )
    bm.to_mesh(mesh)
    bm.free()
    obj.location = loc
    obj.rotation_euler = rot
    for p in mesh.polygons:
        p.use_smooth = False
    if uv_rect is not None:
        set_face_uv_rect(obj, uv_rect)
    else:
        box_uv_project(obj, scale=uv_scale)
    obj.data.materials.append(mat)
    return obj


def add_cyl(
    name: str,
    loc: tuple[float, float, float],
    radius: float,
    depth: float,
    mat: bpy.types.Material,
    segs: int = 24,
    rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    bevel: float = 0.0,
    uv_scale: float = 1.0,
    cyl_uv: bool = False,
    radius2: float | None = None,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=segs,
        radius1=radius,
        radius2=radius if radius2 is None else radius2,
        depth=depth,
    )
    if bevel > 0.0:
        cap_edges = [e for e in bm.edges if abs(e.verts[0].co.z - e.verts[1].co.z) < 1e-4]
        bmesh.ops.bevel(bm, geom=cap_edges, offset=bevel, segments=2, affect="EDGES", clamp_overlap=True)
    # Triangulate n-gon end caps so glTF exports clean MikkTSpace tangents with zero warnings!
    ngons = [f for f in bm.faces if len(f.verts) > 4]
    if ngons:
        bmesh.ops.triangulate(bm, faces=ngons)
    if cyl_uv:
        uv_layer = bm.loops.layers.uv.verify()
        half_d = max(1e-4, depth * 0.5)
        for face in bm.faces:
            for loop in face.loops:
                co = loop.vert.co
                u = (math.atan2(co.y, co.x) / math.tau) % 1.0
                v = (co.z + half_d) / max(1e-4, depth)
                loop[uv_layer].uv = (u, v)
    bm.to_mesh(mesh)
    bm.free()
    obj.location = loc
    obj.rotation_euler = rot
    for p in mesh.polygons:
        p.use_smooth = True
    if not cyl_uv:
        box_uv_project(obj, scale=uv_scale)
    obj.data.materials.append(mat)
    return obj


def add_torus_ring(
    name: str,
    loc: tuple[float, float, float],
    major_r: float,
    minor_r: float,
    mat: bpy.types.Material,
    maj_seg: int = 28,
    min_seg: int = 12,
    rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    bm = bmesh.new()
    rings = []
    for i in range(maj_seg):
        theta = (i / maj_seg) * math.tau
        ct, st = math.cos(theta), math.sin(theta)
        ring = []
        for j in range(min_seg):
            phi = (j / min_seg) * math.tau
            cp, sp = math.cos(phi), math.sin(phi)
            r = major_r + minor_r * cp
            ring.append(bm.verts.new((r * ct, r * st, minor_r * sp)))
        rings.append(ring)
    for i in range(maj_seg):
        r1 = rings[i]
        r2 = rings[(i + 1) % maj_seg]
        for j in range(min_seg):
            jn = (j + 1) % min_seg
            bm.faces.new((r1[j], r2[j], r2[jn], r1[jn]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    obj.location = loc
    obj.rotation_euler = rot
    for p in mesh.polygons:
        p.use_smooth = True
    box_uv_project(obj, scale=1.2)
    obj.data.materials.append(mat)
    return obj


def render_studio_preview(out_png: Path, angle_deg: float = 28.0) -> None:
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 640
    scene.render.resolution_y = 640
    scene.world = bpy.data.worlds.new("Studio")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs[0].default_value = (0.04, 0.048, 0.064, 1.0)

    meshes = [o for o in scene.objects if o.type == "MESH" and not o.name.startswith("Icosphere")]
    pts = [m.matrix_world @ Vector(b) for m in meshes for b in m.bound_box]
    xs = [p.x for p in pts]
    ys = [p.y for p in pts]
    zs = [p.z for p in pts]
    cx, cy, cz = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys)), 0.5 * (min(zs) + max(zs))
    span = max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs), 1.0)
    dist = span * 1.55

    cam_d = bpy.data.cameras.new("PrevCam")
    cam_d.lens = 45.0
    cam = bpy.data.objects.new("PrevCam", cam_d)
    scene.collection.objects.link(cam)
    scene.camera = cam
    rad = math.radians(angle_deg)
    cam.location = (cx + math.sin(rad) * dist, cy - math.cos(rad) * dist, cz + span * 0.16)
    cam.rotation_euler = (Vector((cx, cy, cz)) - cam.location).to_track_quat("-Z", "Y").to_euler()

    for nm, off, en, col in [
        ("Key", (dist * 0.9, -dist * 1.1, span * 0.9), dist * dist * 55.0, (1.0, 0.96, 0.92)),
        ("Fill", (-dist * 1.0, -dist * 0.5, span * 0.4), dist * dist * 24.0, (0.72, 0.84, 1.0)),
        ("Rim", (0.0, dist * 1.1, span * 0.8), dist * dist * 38.0, (0.95, 0.95, 1.0)),
    ]:
        ld = bpy.data.lights.new(nm, type="AREA")
        ld.energy = en
        ld.color = col
        ld.size = span * 0.8
        lo = bpy.data.objects.new(nm, ld)
        lo.location = (cx + off[0], cy + off[1], cz + off[2])
        lo.rotation_euler = (Vector((cx, cy, cz)) - lo.location).to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(lo)

    scene.render.filepath = str(out_png)
    bpy.ops.render.render(write_still=True)


def export_glb(out_glb: Path, animations: bool = False) -> None:
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out_glb),
        export_format="GLB",
        export_yup=True,
        export_image_format="JPEG",
        export_image_quality=84,
        export_materials="EXPORT",
        export_normals=True,
        export_tangents=True,
        export_vertex_color="ACTIVE",
        export_all_vertex_colors=False,
        export_animations=animations,
    )
    print(f"  -> Exported {out_glb.name} ({out_glb.stat().st_size / 1024:.0f} KB)", flush=True)


# =============================================================================
# 1. Pack-a-Punch Mk.II Weapon Forge (with `PaP_AetherCoreMesh` shader target!)
# =============================================================================
def build_pack_a_punch_mk2() -> None:
    print("[1/6] Building AAA Hard-Surface PBR Pack-a-Punch Mk.II Forge...", flush=True)
    reset_scene()
    lib = MaterialLibrary(max_dim=512)

    mat_steel = lib.make_pbr_material(
        "PaP_DarkSteel", "metal_plate_02", tint=(0.30, 0.33, 0.38),
        rough_mult=0.62, rough_min=0.38, rough_max=0.58, metallic_override=0.84, uv_scale=0.9,
    )
    mat_gunmetal = lib.make_pbr_material(
        "PaP_Gunmetal", "metal_plate_02", tint=(0.18, 0.20, 0.24),
        rough_mult=0.56, rough_min=0.36, rough_max=0.52, metallic_override=0.88, uv_scale=1.1,
    )
    mat_rust = lib.make_pbr_material(
        "PaP_RustFrame", "rust_coarse_01", tint=(0.48, 0.40, 0.35),
        rough_mult=0.88, rough_min=0.66, rough_max=0.88, metallic_override=0.58, uv_scale=1.1,
    )
    mat_copper = lib.make_pbr_material(
        "PaP_Copper", "metal_plate_02", tint=(0.78, 0.44, 0.20),
        rough_mult=0.40, rough_min=0.26, rough_max=0.42, metallic_override=0.92, uv_scale=1.4,
    )
    mat_ceramic = lib.make_pbr_material(
        "PaP_Ceramic", "concrete_wall_006", tint=(0.56, 0.58, 0.62),
        rough_mult=0.65, rough_min=0.42, rough_max=0.68, metallic_override=0.05, uv_scale=1.2,
    )
    mat_hazard = lib.make_hazard_chevron_material("PaP_HazardChevron", uv_scale=1.0)
    mat_screen = lib.make_console_telemetry_material("PaP_TelemetryScreen", strength=2.2)
    mat_aether = lib.make_emissive_material("MatPaPFieldShaderTarget", (0.58, 0.22, 0.96), strength=2.5, roughness=0.14)
    mat_cyan_accent = lib.make_emissive_material("PaP_CyanAccent", (0.10, 0.78, 0.94), strength=2.3, roughness=0.16)

    # Heavy bolted base plinth with corner armor gussets & weathered hazard chevron bumper
    add_beveled_box("BasePlinth", (0.0, 0.0, 0.11), (1.64, 1.06, 0.22), mat_rust, bevel=0.03)
    add_beveled_box("BaseHazardBezel", (0.0, -0.52, 0.11), (1.50, 0.05, 0.12), mat_gunmetal, bevel=0.01)
    add_beveled_box("BaseHazardChevron", (0.0, -0.54, 0.11), (1.42, 0.025, 0.085), mat_hazard, bevel=0.004, uv_scale=1.65)
    for sx in (-0.78, 0.78):
        for sy in (-0.48, 0.48):
            add_beveled_box(f"BaseFoot_{sx}_{sy}", (sx, sy, 0.08), (0.14, 0.14, 0.16), mat_gunmetal, bevel=0.015)

    # Main armored lower housing + recessed physical dark-steel louvered intake vent (kills giant chunky grate!)
    add_beveled_box("LowerBody", (0.0, 0.02, 0.58), (1.42, 0.90, 0.74), mat_steel, bevel=0.035)
    add_beveled_box("VentRecessFrame", (0.0, -0.43, 0.52), (1.08, 0.07, 0.40), mat_gunmetal, bevel=0.015)
    for li in range(7):
        lz = 0.37 + li * 0.05
        add_beveled_box(f"VentLouver_{li}", (0.0, -0.455, lz), (0.98, 0.05, 0.022), mat_steel, bevel=0.004, rot=(0.42, 0.0, 0.0))
    # Front armored rivet vertical ribs flanking the louver bay
    for sx in (-0.61, 0.61):
        add_beveled_box(f"FrontRib_{sx}", (sx, -0.45, 0.56), (0.10, 0.07, 0.66), mat_gunmetal, bevel=0.012)

    # Recessed Weapon Forge Intake Bay (Z = 0.95..1.54)
    add_beveled_box("ForgeBackWall", (0.0, 0.25, 1.24), (1.38, 0.42, 0.60), mat_steel, bevel=0.03)
    add_beveled_box("ForgeLeftWall", (-0.61, -0.02, 1.24), (0.20, 0.88, 0.60), mat_steel, bevel=0.025)
    add_beveled_box("ForgeRightWall", (0.61, -0.02, 1.24), (0.20, 0.88, 0.60), mat_steel, bevel=0.025)
    add_beveled_box("ForgeFloor", (0.0, -0.05, 0.96), (1.08, 0.74, 0.06), mat_gunmetal, bevel=0.01)
    # Recessed magnetic accelerator guide rails (gunmetal housing + slim recessed glowing core!)
    for y_rail in (-0.28, -0.10):
        add_beveled_box(f"RailChannel_{y_rail:.2f}", (0.0, y_rail, 1.005), (0.98, 0.065, 0.036), mat_gunmetal, bevel=0.008)
        add_beveled_box(f"AccelRail_{y_rail:.2f}", (0.0, y_rail, 1.026), (0.94, 0.024, 0.016), mat_cyan_accent, bevel=0.004)
    # 3 Copper + Gunmetal Accelerator Arch Clamps
    for x_ring in (-0.34, 0.0, 0.34):
        add_torus_ring(f"ForgeClamp_{x_ring:.2f}", (x_ring, -0.14, 1.24), 0.23, 0.022, mat_copper, rot=(0.0, math.pi * 0.5, 0.0))
        add_torus_ring(f"ForgeArc_{x_ring:.2f}", (x_ring, -0.14, 1.24), 0.195, 0.016, mat_aether, rot=(0.0, math.pi * 0.5, 0.0))

    # NAMED STANDALONE SHADER HOOK MESH for `@render-eng` `aether_field.wgsl`!
    add_cyl(
        "PaP_AetherCoreMesh", (0.0, -0.14, 1.24), 0.055, 0.96, mat_aether,
        segs=28, rot=(0.0, math.pi * 0.5, 0.0), cyl_uv=True,
    )

    # Upper overhanging canopy + hooded marquee displaying crisp procedural Aether telemetry!
    add_beveled_box("UpperCanopy", (0.0, -0.02, 1.67), (1.50, 0.98, 0.28), mat_steel, bevel=0.035)
    add_beveled_box("MarqueeHoodTop", (0.0, -0.54, 1.77), (1.36, 0.14, 0.04), mat_gunmetal, bevel=0.008)
    add_beveled_box("MarqueeBezel", (0.0, -0.51, 1.66), (1.32, 0.06, 0.20), mat_gunmetal, bevel=0.012)
    add_beveled_box("CanopyMarquee", (0.0, -0.545, 1.66), (1.20, 0.018, 0.145), mat_screen, bevel=0.003, uv_rect=(0.5, 0.0, 1.0, 0.5))
    add_beveled_box("TopDeck", (0.0, 0.04, 1.85), (1.32, 0.80, 0.10), mat_rust, bevel=0.02)

    # Twin Top Ceramic + Copper Tesla Induction Coils
    for sx in (-0.42, 0.42):
        add_cyl(f"CoilPedestal_{sx}", (sx, 0.04, 1.96), 0.15, 0.14, mat_gunmetal, segs=8, bevel=0.015)
        add_cyl(f"CoilInsulator_{sx}", (sx, 0.04, 2.20), 0.068, 0.42, mat_ceramic, segs=18)
        for z_disc in (2.06, 2.15, 2.24, 2.33):
            add_torus_ring(f"CoilRing_{sx}_{z_disc}", (sx, 0.04, z_disc), 0.112, 0.021, mat_copper)
        add_cyl(f"CoilCap_{sx}", (sx, 0.04, 2.41), 0.09, 0.045, mat_gunmetal, segs=16, bevel=0.008)
        add_torus_ring(f"CoilPlasma_{sx}", (sx, 0.04, 2.44), 0.095, 0.016, mat_aether)

    # Side heavy hydraulic struts with gland collars, cable inlet manifolds & angled telemetry screen
    for sx in (-0.76, 0.76):
        add_cyl(f"HydroPost_{sx}", (sx, -0.10, 0.96), 0.062, 1.48, mat_rust, segs=16, bevel=0.01)
        for cz in (0.45, 0.96, 1.48):
            add_cyl(f"HydroCollar_{sx}_{cz}", (sx, -0.10, cz), 0.088, 0.075, mat_gunmetal, segs=12, bevel=0.008)
        add_cyl(f"HydroRod_{sx}", (sx, 0.24, 0.96), 0.048, 1.44, mat_copper, segs=16)
        # Rear floor power-cable inlet manifold box (aligns with snaking cables on Floor +1!)
        add_beveled_box(f"CablePort_{sx}", (sx * 0.96, 0.36, 0.24), (0.16, 0.22, 0.20), mat_gunmetal, bevel=0.015)

    add_beveled_box("DiagHousing", (0.58, -0.49, 0.88), (0.34, 0.12, 0.24), mat_gunmetal, bevel=0.015, rot=(-0.34, 0.0, 0.0))
    add_beveled_box("DiagScreen", (0.58, -0.555, 0.89), (0.26, 0.016, 0.16), mat_screen, bevel=0.003, rot=(-0.34, 0.0, 0.0), uv_rect=(0.0, 0.5, 0.5, 1.0))

    export_glb(HERO_DIR / "pack_a_punch_mk2.glb")
    render_studio_preview(PREVIEW_DIR / "01_pack_a_punch_mk2.png", angle_deg=26.0)


# =============================================================================
# 2. Containment Relay Pylon (with `Relay_PlasmaCoreMesh` shader target!)
# =============================================================================
def build_containment_relay() -> None:
    print("[2/6] Building AAA Hard-Surface PBR Containment Relay Pylon...", flush=True)
    reset_scene()
    lib = MaterialLibrary(max_dim=512)

    mat_steel = lib.make_pbr_material(
        "Rel_Steel", "metal_plate_02", tint=(0.34, 0.38, 0.44),
        rough_mult=0.58, rough_min=0.38, rough_max=0.56, metallic_override=0.84, uv_scale=0.9,
    )
    mat_gunmetal = lib.make_pbr_material(
        "Rel_Gunmetal", "metal_plate_02", tint=(0.18, 0.20, 0.24),
        rough_mult=0.54, rough_min=0.36, rough_max=0.52, metallic_override=0.88, uv_scale=1.1,
    )
    mat_rust = lib.make_pbr_material(
        "Rel_Rust", "rust_coarse_01", tint=(0.50, 0.42, 0.36),
        rough_mult=0.88, rough_min=0.66, rough_max=0.88, metallic_override=0.60, uv_scale=1.1,
    )
    mat_brass = lib.make_pbr_material(
        "Rel_Brass", "metal_plate_02", tint=(0.76, 0.52, 0.22),
        rough_mult=0.38, rough_min=0.26, rough_max=0.40, metallic_override=0.90, uv_scale=1.3,
    )
    mat_hazard = lib.make_hazard_chevron_material("Rel_HazardChevron", uv_scale=1.5)
    mat_glass = lib.make_glass_material("Rel_Glass", (0.28, 0.68, 0.80), alpha=0.22, roughness=0.08)
    mat_cyan = lib.make_emissive_material("MatRelayCoreShaderTarget", (0.08, 0.78, 0.94), strength=2.4, roughness=0.14)

    # Stepped bolted octagonal base plinth (feet cleanly at Z=0, zero corner clipping!)
    add_cyl("OctBase", (0.0, 0.0, 0.13), 0.76, 0.26, mat_rust, segs=8, bevel=0.025)
    add_cyl("OctHazardBand", (0.0, 0.0, 0.26), 0.68, 0.07, mat_hazard, segs=8, bevel=0.008)
    add_cyl("OctCollar", (0.0, 0.0, 0.37), 0.56, 0.16, mat_gunmetal, segs=8, bevel=0.02)

    # NAMED STANDALONE SHADER HOOK MESH for `@render-eng`!
    add_cyl("Relay_PlasmaCoreMesh", (0.0, 0.0, 1.32), 0.125, 1.72, mat_cyan, segs=24, cyl_uv=True)
    # Internal mechanical copper emitter fin cage around the plasma core (gives interior depth!)
    for k in range(6):
        ang = k * (math.tau / 6.0)
        add_beveled_box(
            f"InnerEmitterFin_{k}",
            (math.cos(ang) * 0.20, math.sin(ang) * 0.20, 1.32),
            (0.055, 0.018, 1.62), mat_brass, bevel=0.004, rot=(0.0, 0.0, ang),
        )
    add_cyl("GlassTube", (0.0, 0.0, 1.32), 0.32, 1.66, mat_glass, segs=28)
    for z_coil in (0.76, 1.32, 1.88):
        add_torus_ring(f"BrassRing_{z_coil}", (0.0, 0.0, z_coil), 0.365, 0.032, mat_brass)
        add_torus_ring(f"CoilClamp_{z_coil}", (0.0, 0.0, z_coil), 0.39, 0.016, mat_gunmetal, maj_seg=8)

    # 4 Armored Steel Reinforcement Buttresses + cleanly seated anchor feet & cable ports
    for k in range(4):
        ang = k * (math.pi * 0.5) + math.pi * 0.25
        ca, sa = math.cos(ang), math.sin(ang)
        add_beveled_box(f"Strut_{k}", (ca * 0.46, sa * 0.46, 1.32), (0.14, 0.15, 1.82), mat_steel, bevel=0.02, rot=(0.0, 0.0, ang))
        add_beveled_box(f"StrutCapBot_{k}", (ca * 0.58, sa * 0.58, 0.28), (0.24, 0.18, 0.26), mat_gunmetal, bevel=0.018, rot=(0.0, 0.0, ang))
        add_beveled_box(f"AnchorPlate_{k}", (ca * 0.66, sa * 0.66, 0.04), (0.24, 0.22, 0.08), mat_gunmetal, bevel=0.01, rot=(0.0, 0.0, ang))
        add_beveled_box(f"TopFin_{k}", (ca * 0.48, sa * 0.48, 2.26), (0.26, 0.08, 0.24), mat_gunmetal, bevel=0.015, rot=(0.0, -0.32, ang))

    # Upper Heavy Emitter Crown + Caged Telemetry Spire
    add_cyl("UpperCap", (0.0, 0.0, 2.24), 0.54, 0.22, mat_steel, segs=8, bevel=0.025)
    add_torus_ring("CrownGlow", (0.0, 0.0, 2.34), 0.40, 0.018, mat_cyan)
    add_cyl("AntennaHub", (0.0, 0.0, 2.48), 0.24, 0.22, mat_rust, segs=8, bevel=0.02)
    add_cyl("Spire", (0.0, 0.0, 2.74), 0.032, 0.38, mat_brass, segs=12)
    add_torus_ring("SpireCage", (0.0, 0.0, 2.86), 0.105, 0.014, mat_gunmetal, maj_seg=12)
    add_torus_ring("SpireTip", (0.0, 0.0, 2.86), 0.068, 0.016, mat_cyan)

    export_glb(HERO_DIR / "containment_relay.glb")
    render_studio_preview(PREVIEW_DIR / "02_containment_relay.png", angle_deg=24.0)


# =============================================================================
# 3. NEW: Heavy Armored Sliding Blast Door (centered 0.55x3.5x4.0m for BlastDoorVisual!)
# =============================================================================
def build_blast_door_heavy() -> None:
    print("[3/6] Building NEW AAA Heavy Armored Sliding Blast Door (`blast_door_heavy.glb`)...", flush=True)
    reset_scene()
    lib = MaterialLibrary(max_dim=512)

    mat_steel = lib.make_pbr_material(
        "Door_ArmorPlate", "metal_plate_02", tint=(0.28, 0.31, 0.35),
        rough_mult=0.60, rough_min=0.38, rough_max=0.58, metallic_override=0.84, uv_scale=0.55,
    )
    mat_gunmetal = lib.make_pbr_material(
        "Door_FrameSteel", "metal_plate_02", tint=(0.16, 0.18, 0.21),
        rough_mult=0.56, rough_min=0.36, rough_max=0.52, metallic_override=0.88, uv_scale=0.75,
    )
    mat_rust = lib.make_pbr_material(
        "Door_RustTrim", "rust_coarse_01", tint=(0.44, 0.36, 0.31),
        rough_mult=0.88, rough_min=0.66, rough_max=0.88, metallic_override=0.58, uv_scale=0.65,
    )
    mat_hazard = lib.make_hazard_chevron_material("Door_HazardChevron", uv_scale=1.0)
    mat_beacon = lib.make_emissive_material("Door_LockStatusAmber", (0.95, 0.42, 0.06), strength=2.4, roughness=0.16)

    # Blender axes -> glTF (x->X=0.55, y->-Z=4.14, z->Y=3.56), centered cleanly at (0,0,0)!
    # Oversized solid overlapping bulkhead core + perimeter rabbet flanges (zero vertical/top light cracks!)
    add_beveled_box("DoorCoreSlab", (0.0, 0.0, 0.0), (0.46, 4.10, 3.56), mat_steel, bevel=0.0)
    # Overlapping solid vertical center astragal blast-seal plate (guarantees 100% opaque center seam!)
    add_beveled_box("CenterAstragalSeal", (0.0, 0.0, 0.0), (0.52, 0.30, 3.54), mat_gunmetal, bevel=0.014)
    # Thick perimeter armored blast frame (top, bottom, left, right — overlaps doorway jambs by >=12cm, zero corner Z-fight!)
    add_beveled_box("FrameTop", (0.0, 0.0, 1.62), (0.55, 4.14, 0.34), mat_gunmetal, bevel=0.020)
    add_beveled_box("FrameBot", (0.0, 0.0, -1.62), (0.55, 4.14, 0.34), mat_rust, bevel=0.020)
    add_beveled_box("FrameLeft", (0.0, -1.90, 0.0), (0.54, 0.34, 2.94), mat_gunmetal, bevel=0.020)
    add_beveled_box("FrameRight", (0.0, 1.90, 0.0), (0.54, 0.34, 2.94), mat_gunmetal, bevel=0.020)
    # Center horizontal heavy structural lock beam & weathered hazard chevron band (both faces!)
    add_beveled_box("CenterLockBeam", (0.0, 0.0, -0.05), (0.50, 3.68, 0.42), mat_gunmetal, bevel=0.02)
    for sx in (-0.255, 0.255):
        add_beveled_box(
            f"HazardBand_{sx:.3f}", (sx, 0.0, -0.05), (0.022, 3.44, 0.22),
            mat_hazard, bevel=0.004, uv_scale=1.55,
        )
        # Raised diagonal X-brace reinforcement ribs (upper and lower bays!)
        for bay_z in (0.78, -0.88):
            for y_off in (-0.95, 0.95):
                for sgn in (-1.0, 1.0):
                    add_beveled_box(
                        f"XBrace_{sx:.2f}_{bay_z:.2f}_{y_off:.1f}_{sgn:.0f}",
                        (sx * 0.84, y_off, bay_z), (0.08, 1.48, 0.11),
                        mat_gunmetal, bevel=0.012, rot=(sgn * 0.56, 0.0, 0.0),
                    )
        # Center vertical mullion rib + hooded lock status beacon housing
        add_beveled_box(f"MidRib_{sx:.2f}", (sx * 0.86, 0.0, 0.0), (0.09, 0.24, 3.12), mat_gunmetal, bevel=0.014)
        add_beveled_box(f"StatusHoodTop_{sx:.2f}", (sx * 1.12, 0.0, 0.42), (0.12, 0.40, 0.04), mat_gunmetal, bevel=0.008)
        add_beveled_box(f"StatusBack_{sx:.2f}", (sx * 1.04, 0.0, 0.35), (0.08, 0.38, 0.12), mat_gunmetal, bevel=0.010)
        add_beveled_box(f"StatusLens_{sx:.2f}", (sx * 1.16, 0.0, 0.35), (0.025, 0.28, 0.055), mat_beacon, bevel=0.004)
        # Side hydraulic locking rams (4 heavy cylindrical pistons per face)
        for rz in (-1.05, 0.95):
            for ry in (-1.62, 1.62):
                add_cyl(
                    f"LockRam_{sx:.2f}_{rz:.1f}_{ry:.1f}",
                    (sx * 0.92, ry, rz), 0.068, 0.36, mat_rust, segs=12, rot=(math.pi * 0.5, 0.0, 0.0), bevel=0.01,
                )

    export_glb(HERO_DIR / "blast_door_heavy.glb")
    render_studio_preview(PREVIEW_DIR / "03_blast_door_heavy.png", angle_deg=62.0)


# =============================================================================
# 4. NEW: High-Voltage Power Switch Console (`power_switch_console.glb`)
# =============================================================================
def build_power_switch_console() -> None:
    print("[4/6] Building NEW AAA Power Switchgear Console (`power_switch_console.glb`)...", flush=True)
    reset_scene()
    lib = MaterialLibrary(max_dim=512)

    mat_steel = lib.make_pbr_material(
        "Pwr_Steel", "metal_plate_02", tint=(0.28, 0.31, 0.36),
        rough_mult=0.58, rough_min=0.38, rough_max=0.56, metallic_override=0.84, uv_scale=0.9,
    )
    mat_gunmetal = lib.make_pbr_material(
        "Pwr_Gunmetal", "metal_plate_02", tint=(0.16, 0.18, 0.21),
        rough_mult=0.54, rough_min=0.36, rough_max=0.52, metallic_override=0.88, uv_scale=1.0,
    )
    mat_rust = lib.make_pbr_material(
        "Pwr_Rust", "rust_coarse_01", tint=(0.46, 0.38, 0.34),
        rough_mult=0.86, rough_min=0.64, rough_max=0.86, metallic_override=0.58, uv_scale=1.0,
    )
    mat_copper = lib.make_pbr_material(
        "Pwr_Copper", "metal_plate_02", tint=(0.80, 0.44, 0.18),
        rough_mult=0.38, rough_min=0.26, rough_max=0.40, metallic_override=0.92, uv_scale=1.4,
    )
    mat_red_grip = lib.make_pbr_material(
        "Pwr_RedInsulator", "rust_coarse_01", tint=(0.76, 0.14, 0.10),
        rough_mult=0.62, rough_min=0.42, rough_max=0.68, metallic_override=0.12, uv_scale=1.4,
    )
    mat_hazard = lib.make_hazard_chevron_material("Pwr_Hazard", uv_scale=1.0)
    mat_screen = lib.make_console_telemetry_material("Pwr_GaugeScreen", strength=2.2)
    mat_red_glow = lib.make_emissive_material("Pwr_BeaconRed", (0.96, 0.12, 0.08), strength=2.6)

    # Bolted base plinth (rests cleanly at Z=0, front faces -Y -> glTF +Z!)
    add_beveled_box("PwrBase", (0.0, 0.0, 0.08), (1.12, 0.62, 0.16), mat_rust, bevel=0.02)
    add_beveled_box("PwrCabinet", (0.0, 0.02, 1.06), (0.98, 0.50, 1.82), mat_steel, bevel=0.028)
    # Recessed lower breaker bay + hazard apron
    add_beveled_box("PwrHazard", (0.0, -0.24, 0.34), (0.86, 0.03, 0.14), mat_hazard, bevel=0.005, uv_scale=1.6)
    add_beveled_box("BreakerBay", (0.0, -0.22, 1.02), (0.76, 0.10, 0.72), mat_gunmetal, bevel=0.015)

    # Dual heavy copper knife-switch blades + red insulated T-handle throw lever
    for sx in (-0.18, 0.18):
        add_beveled_box(f"CopperContactTop_{sx}", (sx, -0.27, 1.24), (0.07, 0.10, 0.12), mat_copper, bevel=0.008)
        add_beveled_box(f"CopperContactBot_{sx}", (sx, -0.27, 0.84), (0.07, 0.10, 0.12), mat_copper, bevel=0.008)
        add_beveled_box(f"SwitchArm_{sx}", (sx, -0.35, 1.12), (0.035, 0.28, 0.05), mat_copper, bevel=0.006, rot=(-0.48, 0.0, 0.0))
    add_cyl("SwitchGrip", (0.0, -0.46, 1.18), 0.042, 0.48, mat_red_grip, segs=14, rot=(0.0, math.pi * 0.5, 0.0), bevel=0.008)

    # Angled upper instrument hood displaying Power Grid Telemetry (Quadrant 2)
    add_beveled_box("MeterHood", (0.0, -0.25, 1.66), (0.84, 0.14, 0.34), mat_gunmetal, bevel=0.015, rot=(0.18, 0.0, 0.0))
    add_beveled_box("MeterScreen", (0.0, -0.32, 1.66), (0.72, 0.016, 0.24), mat_screen, bevel=0.003, rot=(0.18, 0.0, 0.0), uv_rect=(0.0, 0.0, 0.5, 0.5))

    # Top caged emergency warning beacon + twin heavy vertical armored busbar conduits
    add_cyl("BeaconBase", (0.0, -0.06, 2.02), 0.11, 0.08, mat_gunmetal, segs=12, bevel=0.01)
    add_cyl("BeaconLens", (0.0, -0.06, 2.13), 0.072, 0.15, mat_red_glow, segs=16)
    add_torus_ring("BeaconCageTop", (0.0, -0.06, 2.20), 0.095, 0.012, mat_gunmetal, maj_seg=12)
    add_torus_ring("BeaconCageMid", (0.0, -0.06, 2.11), 0.095, 0.012, mat_gunmetal, maj_seg=12)
    for sx in (-0.34, 0.34):
        add_cyl(f"BusbarRiser_{sx}", (sx, 0.12, 2.14), 0.055, 0.38, mat_rust, segs=12, bevel=0.008)
        add_cyl(f"BusbarFlange_{sx}", (sx, 0.12, 1.98), 0.085, 0.05, mat_gunmetal, segs=10)

    export_glb(HERO_DIR / "power_switch_console.glb")
    render_studio_preview(PREVIEW_DIR / "04_power_switch_console.png", angle_deg=26.0)


# =============================================================================
# 5. NEW: Retro-Industrial PBR Perk Containment Dispenser (`perk_machine_pbr.glb`)
# =============================================================================
def build_perk_machine_pbr() -> None:
    print("[5/6] Building NEW AAA PBR Perk Dispenser (`perk_machine_pbr.glb`)...", flush=True)
    reset_scene()
    lib = MaterialLibrary(max_dim=512)

    mat_body = lib.make_pbr_material(
        "Perk_ArmorBody", "metal_plate_02", tint=(0.32, 0.36, 0.42),
        rough_mult=0.58, rough_min=0.38, rough_max=0.56, metallic_override=0.80, uv_scale=0.95,
    )
    mat_gunmetal = lib.make_pbr_material(
        "Perk_Gunmetal", "metal_plate_02", tint=(0.16, 0.18, 0.22),
        rough_mult=0.54, rough_min=0.36, rough_max=0.52, metallic_override=0.88, uv_scale=1.1,
    )
    mat_rust = lib.make_pbr_material(
        "Perk_RustBase", "rust_coarse_01", tint=(0.48, 0.40, 0.34),
        rough_mult=0.88, rough_min=0.66, rough_max=0.88, metallic_override=0.58, uv_scale=1.1,
    )
    mat_copper = lib.make_pbr_material(
        "Perk_Copper", "metal_plate_02", tint=(0.76, 0.46, 0.20),
        rough_mult=0.38, rough_min=0.26, rough_max=0.40, metallic_override=0.90, uv_scale=1.4,
    )
    mat_glass = lib.make_glass_material("Perk_Glass", (0.14, 0.22, 0.28), alpha=0.14, roughness=0.08)
    mat_hazard = lib.make_hazard_chevron_material("Perk_Hazard", uv_scale=1.0)
    mat_screen = lib.make_console_telemetry_material("Perk_Display", strength=2.0)
    mat_glow = lib.make_emissive_material("Perk_CanisterGlow", (0.95, 0.52, 0.08), strength=2.0)

    # Exact 1.02m x 2.25m x 0.88m silhouette matching legacy perk_machine.glb!
    add_beveled_box("PerkPlinth", (0.0, 0.0, 0.09), (1.02, 0.88, 0.18), mat_rust, bevel=0.022)
    add_beveled_box("PerkChassis", (0.0, 0.04, 1.06), (0.94, 0.76, 1.78), mat_body, bevel=0.032)
    # Recessed lower dispensing chute + weathered hazard apron
    add_beveled_box("DispenseRecess", (0.0, -0.35, 0.56), (0.68, 0.10, 0.32), mat_gunmetal, bevel=0.015)
    add_beveled_box("DispenseHazard", (0.0, -0.36, 0.26), (0.78, 0.03, 0.09), mat_hazard, bevel=0.004, uv_scale=1.65)

    # Open Recessed Illuminated Serum Canister Showcase Bay (Z = 0.88..1.64) — 4 bezel rails so canisters shine clearly!
    add_beveled_box("ShowcaseBack", (0.0, -0.24, 1.26), (0.70, 0.04, 0.72), mat_gunmetal, bevel=0.008)
    add_beveled_box("ShowcaseTop", (0.0, -0.38, 1.63), (0.78, 0.16, 0.06), mat_gunmetal, bevel=0.010)
    add_beveled_box("ShowcaseBot", (0.0, -0.38, 0.89), (0.78, 0.16, 0.06), mat_gunmetal, bevel=0.010)
    add_beveled_box("ShowcaseLeft", (-0.36, -0.38, 1.26), (0.06, 0.16, 0.78), mat_gunmetal, bevel=0.010)
    add_beveled_box("ShowcaseRight", (0.36, -0.38, 1.26), (0.06, 0.16, 0.78), mat_gunmetal, bevel=0.010)
    for row_i, rz in enumerate((1.06, 1.40)):
        add_beveled_box(f"Shelf_{row_i}", (0.0, -0.34, rz - 0.11), (0.64, 0.16, 0.025), mat_gunmetal, bevel=0.004)
        for ci, cx in enumerate((-0.20, 0.0, 0.20)):
            add_cyl(f"SerumCan_{row_i}_{ci}", (cx, -0.34, rz), 0.048, 0.20, mat_glow, segs=12)
            add_cyl(f"SerumCap_{row_i}_{ci}", (cx, -0.34, rz + 0.11), 0.034, 0.04, mat_copper, segs=10)
    add_beveled_box("ShowcaseGlass", (0.0, -0.44, 1.26), (0.66, 0.016, 0.68), mat_glass, bevel=0.003)

    # Crown Marquee Hood + Telemetry/Label Screen + Side Cooling Coils
    add_beveled_box("CrownCanopy", (0.0, -0.02, 2.06), (1.02, 0.86, 0.28), mat_gunmetal, bevel=0.032)
    add_beveled_box("CrownScreen", (0.0, -0.455, 2.05), (0.80, 0.016, 0.16), mat_screen, bevel=0.003, uv_rect=(0.0, 0.5, 0.5, 1.0))
    for side in (-0.49, 0.49):
        for cy in (-0.18, 0.04, 0.26):
            add_cyl(f"CoolCoil_{side}_{cy}", (side, cy, 1.05), 0.032, 1.32, mat_copper, segs=10)
        add_beveled_box(f"BumperRail_{side}", (side * 1.03, -0.10, 0.78), (0.045, 0.72, 0.07), mat_gunmetal, bevel=0.008)

    export_glb(HERO_DIR / "perk_machine_pbr.glb")
    render_studio_preview(PREVIEW_DIR / "05_perk_machine_pbr.png", angle_deg=26.0)


# =============================================================================
# 6. Lazarus Warden Raid Boss — Armor & Material Polish (Preserves Rig + Clips 0..3!)
# =============================================================================
def skin_to_bone_world(obj: bpy.types.Object, arm: bpy.types.Object, bone_name: str) -> None:
    if bone_name not in arm.data.bones:
        return
    to_arm_local = arm.matrix_world.inverted() @ obj.matrix_world
    obj.data.transform(to_arm_local)
    obj.data.update()
    obj.parent = arm
    obj.matrix_parent_inverse = Matrix.Identity(4)
    obj.location = (0.0, 0.0, 0.0)
    obj.rotation_euler = (0.0, 0.0, 0.0)
    obj.scale = (1.0, 1.0, 1.0)
    vg = obj.vertex_groups.new(name=bone_name)
    vg.add(list(range(len(obj.data.vertices))), 1.0, "REPLACE")
    mod = obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm


def build_rigged_lazarus_warden() -> None:
    print("[6/6] Polishing Skeletal-Rigged 2.75m Lazarus Warden Boss Armor (preserving clips 0..3)...", flush=True)
    reset_scene()
    bpy.ops.import_scene.gltf(filepath=str(CHAR_DIR / "soldier_rigged.glb"))
    lib = MaterialLibrary(max_dim=512)

    arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    arm.data.pose_position = "REST"
    arm.scale = (0.0168, 0.0168, 0.0158)
    bpy.context.view_layer.update()

    sp2 = arm.data.bones["mixamorig:Spine2"]
    sp2_mid = arm.matrix_world @ sp2.head_local
    cx, cy, cz = sp2_mid.x, sp2_mid.y, sp2_mid.z
    print(f"  [WARDEN] Spine2 world chest center = ({cx:.2f}, {cy:.2f}, {cz:.2f})", flush=True)

    # Battle-scarred blackened gunmetal iron base armor (replaces glossy chocolate-brown!)
    for mat in bpy.data.materials:
        if not mat.use_nodes:
            continue
        nt = mat.node_tree
        bsdf = nt.nodes.get("Principled BSDF")
        if bsdf is None:
            continue
        if "visor" in mat.name.lower():
            bsdf.inputs["Base Color"].default_value = (1.0, 0.14, 0.04, 1.0)
            bsdf.inputs["Emission Color"].default_value = (1.0, 0.16, 0.04, 1.0)
            bsdf.inputs["Emission Strength"].default_value = 3.8
            bsdf.inputs["Roughness"].default_value = 0.16
        else:
            bsdf.inputs["Metallic"].default_value = 0.82
            bsdf.inputs["Roughness"].default_value = 0.44
            base_in = bsdf.inputs["Base Color"]
            if base_in.is_linked:
                src_sock = base_in.links[0].from_socket
                nt.links.remove(base_in.links[0])
                # Desaturate warm soldier beige into cold charred gunmetal iron!
                hsv = nt.nodes.new("ShaderNodeHueSaturation")
                hsv.inputs["Saturation"].default_value = 0.18
                hsv.inputs["Value"].default_value = 0.28
                nt.links.new(src_sock, hsv.inputs["Color"])
                mix = nt.nodes.new("ShaderNodeMix")
                mix.data_type = "RGBA"
                mix.blend_type = "MULTIPLY"
                mix.inputs["Factor"].default_value = 1.0
                mix.inputs[7].default_value = (0.72, 0.78, 0.88, 1.0)
                nt.links.new(hsv.outputs["Color"], mix.inputs[6])
                nt.links.new(mix.outputs[2], base_in)
            else:
                bsdf.inputs["Base Color"].default_value = (0.12, 0.13, 0.16, 1.0)

    mat_iron = lib.make_pbr_material(
        "Warden_Iron", "metal_plate_02", tint=(0.20, 0.21, 0.25),
        rough_mult=0.58, rough_min=0.38, rough_max=0.54, metallic_override=0.86, uv_scale=1.2,
    )
    mat_rust = lib.make_pbr_material(
        "Warden_Rust", "rust_coarse_01", tint=(0.44, 0.32, 0.26),
        rough_mult=0.86, rough_min=0.62, rough_max=0.86, metallic_override=0.65, uv_scale=1.2,
    )
    mat_hazard = lib.make_hazard_chevron_material("Warden_HazardChevron", uv_scale=1.0)
    mat_crimson = lib.make_emissive_material("Warden_CoreGlow", (1.0, 0.18, 0.04), strength=4.2, roughness=0.14)

    # 1. Fixed Chest Reactor Armor Housing seated PROUD of sternum (+0.255m, tilted cleanly — ZERO sternum clipping!)
    chest_plate = add_beveled_box(
        "WardenChestPlate", (cx, cy + 0.255, cz - 0.15), (0.48, 0.14, 0.40),
        mat_iron, bevel=0.032, rot=(0.12, 0.0, 0.0),
    )
    reactor_collar = add_cyl(
        "WardenReactorCollar", (cx, cy + 0.325, cz - 0.15), 0.165, 0.10, mat_rust,
        segs=8, rot=(math.pi * 0.5 + 0.12, 0.0, 0.0), bevel=0.016,
    )
    # Preserves exact node name `WardenReactorCore` for @anim-eng / @render-eng emissive pulse!
    reactor_core = add_cyl(
        "WardenReactorCore", (cx, cy + 0.350, cz - 0.15), 0.115, 0.08, mat_crimson,
        segs=20, rot=(math.pi * 0.5 + 0.12, 0.0, 0.0),
    )
    # Protective cross-bar iron cage over the glowing chest furnace!
    cage_parts = [
        add_beveled_box("WardenCageH", (cx, cy + 0.388, cz - 0.15), (0.24, 0.026, 0.032), mat_iron, bevel=0.005, rot=(0.12, 0.0, 0.0)),
        add_beveled_box("WardenCageV", (cx, cy + 0.388, cz - 0.15), (0.032, 0.026, 0.24), mat_iron, bevel=0.005, rot=(0.12, 0.0, 0.0)),
    ]

    # 2. Dual Back Pressurized Bio-Fuel Tanks + Angled Exhaust Stacks
    back_parts = []
    for sx in (-0.19, 0.19):
        back_parts.append(add_cyl(f"WardenTank_{sx}", (cx + sx, cy - 0.26, cz - 0.14), 0.125, 0.56, mat_rust, segs=16, bevel=0.02))
        back_parts.append(add_torus_ring(f"WardenTankClamp_{sx}", (cx + sx, cy - 0.26, cz - 0.14), 0.132, 0.020, mat_iron))
        back_parts.append(add_torus_ring(f"WardenTankGlow_{sx}", (cx + sx, cy - 0.26, cz + 0.13), 0.105, 0.018, mat_crimson))
        back_parts.append(add_cyl(f"WardenExhaust_{sx}", (cx + sx * 1.15, cy - 0.24, cz + 0.28), 0.042, 0.30, mat_iron, segs=12, rot=(-0.18, 0.0, 0.0)))

    # 3. Heavy Beveled Shoulder Pauldrons with weathered Hazard Chevron armor plates (ZERO flat yellow!)
    pauldron_parts = []
    for side, sx in (("L", 0.36), ("R", -0.36)):
        tilt = 0.28 if sx > 0 else -0.28
        pauldron_parts.append(
            add_beveled_box(f"WardenPauldron_{side}", (cx + sx, cy + 0.01, cz + 0.08), (0.29, 0.38, 0.20), mat_iron, bevel=0.035, rot=(0.0, tilt, 0.0))
        )
        pauldron_parts.append(
            add_beveled_box(
                f"WardenChevron_{side}", (cx + sx * 1.04, cy + 0.01, cz + 0.18), (0.26, 0.34, 0.042),
                mat_hazard, bevel=0.008, rot=(0.0, tilt, 0.0), uv_scale=1.65,
            )
        )

    bpy.context.view_layer.update()
    for p in [chest_plate, reactor_collar, reactor_core] + cage_parts + back_parts + pauldron_parts:
        skin_to_bone_world(p, arm, "mixamorig:Spine2")

    arm.data.pose_position = "POSE"
    bpy.context.view_layer.update()

    export_glb(HERO_DIR / "lazarus_warden.glb", animations=True)
    bpy.context.scene.frame_set(8)
    render_studio_preview(PREVIEW_DIR / "06_lazarus_warden.png", angle_deg=152.0)


def build_weathered_jersey_barrier() -> None:
    """
    Imports sculpted Poly Haven `concrete_road_barrier_02_1k.gltf`, darkens & weathers
    its overly bright outdoor concrete albedo into damp grimy underground bunker concrete
    (with vertical bottom-up dirt/oil contact darkening & calibrated matte roughness 0.78-0.92),
    adds subtle bolted weathered hazard chevron end-bumper plates + dark steel lifting eyes,
    and strips all extra UV/color layers for zero Bevy glTF loader warnings!
    """
    print("[6/6] Building Weathered Dark-Grime Tactical Jersey Barrier (`jersey_barrier_weathered.glb`)...", flush=True)
    reset_scene()
    src_gltf = ROOT / "native" / "assets" / "models" / "props" / "concrete_road_barrier_02" / "concrete_road_barrier_02_1k.gltf"
    bpy.ops.import_scene.gltf(filepath=str(src_gltf))
    lib = MaterialLibrary(max_dim=512)

    # Strip any extra UV/color layers on imported mesh & bake vertical damp-concrete contact grime into COLOR_0!
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    for obj in meshes:
        mesh = obj.data
        while len(mesh.uv_layers) > 1:
            mesh.uv_layers.remove(mesh.uv_layers[-1])
        while len(mesh.color_attributes) > 0:
            mesh.color_attributes.remove(mesh.color_attributes[-1])
        # Compute world-space Z (height) bounds to bake bottom-up damp floor grime into COLOR_0!
        pts_z = [(obj.matrix_world @ v.co).z for v in mesh.vertices]
        z_lo, z_hi = min(pts_z), max(pts_z)
        z_span = max(0.1, z_hi - z_lo)
        col_attr = mesh.color_attributes.new(name="Color", type="BYTE_COLOR", domain="CORNER")
        for poly in mesh.polygons:
            for li in poly.loop_indices:
                v = mesh.vertices[mesh.loops[li].vertex_index]
                wz = (obj.matrix_world @ v.co).z
                t = max(0.0, min(1.0, (wz - z_lo) / z_span))
                # Damp oily base (0.48) ramping smoothly to weathered bunker concrete top (0.94)
                grime = 0.48 + 0.46 * (t ** 0.75)
                col_attr.data[li].color = (grime, grime * 1.01, grime * 1.03, 1.0)

    # Darken & resize imported Poly Haven concrete barrier textures cleanly in RAM (mandatory pixels[0] decode!)
    import numpy as np
    for mat in bpy.data.materials:
        if not mat.use_nodes:
            continue
        nt = mat.node_tree
        bsdf = nt.nodes.get("Principled BSDF")
        if bsdf is None:
            continue
        # Resample & darken diffuse/ORM textures into fresh packed 512px buffers
        for node in list(nt.nodes):
            if node.type == "TEX_IMAGE" and node.image is not None:
                src_img = node.image
                _ = src_img.pixels[0]
                w, h = src_img.size[0], src_img.size[1]
                if w > 512 or h > 512:
                    src_img.scale(512, 512)
                    w, h = 512, 512
                buf = np.empty((h * w, 4), dtype=np.float32)
                src_img.pixels.foreach_get(buf.ravel())
                cs = src_img.colorspace_settings.name
                lname = src_img.name.lower()
                if "diff" in lname or cs == "sRGB":
                    # Transform bright pale outdoor concrete -> moody weathered damp bunker concrete!
                    buf[:, 0] = np.clip(buf[:, 0] * 0.34, 0.0, 1.0)
                    buf[:, 1] = np.clip(buf[:, 1] * 0.36, 0.0, 1.0)
                    buf[:, 2] = np.clip(buf[:, 2] * 0.39, 0.0, 1.0)
                elif "arm" in lname or "rough" in lname:
                    # Clamp matte bunker concrete roughness cleanly to 0.80..0.95 (zero glossy concrete!)
                    buf[:, 1] = np.clip(buf[:, 1] * 1.05, 0.80, 0.95)
                    buf[:, 2] = 0.0
                dst = bpy.data.images.new(name=f"BkrBarrier_{src_img.name[:24]}", width=w, height=h, alpha=False)
                dst.colorspace_settings.name = cs
                dst.pixels.foreach_set(buf.ravel())
                dst.pack()
                node.image = dst
                bpy.data.images.remove(src_img)

    # Add weathered hazard-chevron military warning bumper plates flush on both upper sloped faces!
    # (Preserves the original sculpted Poly Haven top rusted rebar lifting loops cleanly with zero overlap!)
    mat_steel = lib.make_pbr_material(
        "Bar_Steel", "metal_plate_02", tint=(0.18, 0.20, 0.23),
        rough_mult=0.58, rough_min=0.40, rough_max=0.56, metallic_override=0.84, uv_scale=1.2,
    )
    mat_hazard = lib.make_hazard_chevron_material("Bar_Hazard", uv_scale=1.0)
    for sy_side in (-0.115, 0.115):
        tilt = 0.10 if sy_side < 0 else -0.10
        add_beveled_box(f"BarTrimBack_{sy_side:.3f}", (0.0, sy_side, 0.84), (1.16, 0.036, 0.13), mat_steel, bevel=0.006, rot=(tilt, 0.0, 0.0))
        add_beveled_box(f"BarChevron_{sy_side:.3f}", (0.0, sy_side * 1.15, 0.84), (1.08, 0.018, 0.095), mat_hazard, bevel=0.003, rot=(tilt, 0.0, 0.0), uv_scale=1.7)

    export_glb(HERO_DIR / "jersey_barrier_weathered.glb")
    render_studio_preview(PREVIEW_DIR / "07_jersey_barrier_weathered.png", angle_deg=30.0)


def main() -> None:
    if "--only-blast-door" in sys.argv:
        build_blast_door_heavy()
        print("REBUILT & PREVIEWED `blast_door_heavy.glb` (airtight overlapping rabbet + center astragal seal)!", flush=True)
        return
    build_pack_a_punch_mk2()
    build_containment_relay()
    build_blast_door_heavy()
    build_power_switch_console()
    build_perk_machine_pbr()
    build_weathered_jersey_barrier()
    # Guard lazarus_warden.glb behind explicit CLI flag so we NEVER overwrite @anim-eng's clips 4..7!
    if "--include-warden" in sys.argv:
        build_rigged_lazarus_warden()
    print("ALL 6 STATIC HERO PBR ASSETS BUILT & PREVIEWED (`lazarus_warden.glb` & zombie rigs preserved for @anim-eng)!", flush=True)


if __name__ == "__main__":
    main()
