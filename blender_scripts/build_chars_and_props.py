#!/usr/bin/env python3
"""
DEAD SECTOR — Blender 4.0.2 Character & Prop Asset Builder
==========================================================
Sculpts, UV-unwraps, texture-maps (packing Nano Banana PBR textures), and
exports 8 game-ready glTF 2.0 binary (.glb) models for Three.js:

  1. zombie.glb         (~1.82m tall, Torso / Head [EyeL, EyeR] / ArmL / ArmR / LegL / LegR)
  2. hellhound.glb      (~0.95m tall, ~1.45m long, Body / Head [EyeL, EyeR] / LegFL..BR / Tail)
  3. brute.glb          (~2.25m tall, Torso / Head [Helmet [Visor]] / ArmL / ArmR / LegL / LegR)
  4. pack_a_punch.glb   (~2.30m tall, ~1.50m wide, ~1.10m deep, with Faceplate)
  5. mystery_box.glb    (~1.80m wide, ~0.78m tall, ~0.75m deep, with hinged Lid)
  6. perk_machine.glb   (~2.25m tall, ~0.95m wide, ~0.78m deep, with MarqueePanel)
  7. teddy_bear.glb     (~0.42m tall, stitched creepy Mystery Box Teddy Bear)
  8. tesla_core.glb     (~4.40m tall, ~1.80m diameter, Generator Hall Tesla column)

Coordinate contract:
  All geometry and pivots are authored in Three.js Y-up coordinates:
    +X = anatomical left (East when facing North)
    +Y = up (floor/feet/base at Y = 0)
    +Z = front (character/prop faces +Z)
  Transformed by +90 deg around X into Blender Z-up before creating meshes,
  so `bpy.ops.export_scene.gltf(..., export_yup=True)` outputs exact Three.js
  +Y up, +Z front coordinates with zero baked rotations on animated joint nodes.
"""

import math
import os
import bpy
import bmesh
from mathutils import Vector, Matrix, Euler

TEX_DIR = "/home/antigravity/cod-zombies/public/assets/textures"
OUT_DIR = "/home/antigravity/cod-zombies/public/assets/models"

# Pure proper rotation (+90 deg around X): Three.js (x, y_up, z_front) -> Blender (x, -z_front, y_up)
MAT_THREE_TO_BLENDER = Matrix.Rotation(math.pi * 0.5, 4, "X")


def v3(x: float, y_up: float, z_front: float) -> Vector:
    """Convert Three.js (X, Y_up, Z_front) to Blender Z-up (X, -Z_front, Y_up)."""
    return Vector((x, -z_front, y_up))


# =============================================================================
# Scene & Material Helpers
# =============================================================================

def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    # Ensure default scene & collection exist
    if not bpy.context.scene:
        bpy.data.scenes.new("Scene")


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
    return mat


def make_tex_mat(
    name: str,
    tex_filename: str,
    roughness=0.72,
    metallic=0.0,
    emit_strength=0.0,
    coat=0.0,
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
        tex_node = nt.nodes.new("ShaderNodeTexImage")
        tex_node.image = img
        tex_node.location = (-360, 220)
        nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
        if emit_strength > 0.0:
            nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Emission Color"])
            bsdf.inputs["Emission Strength"].default_value = emit_strength
    else:
        print(f"[WARN] Missing texture: {tex_path}")
    return mat


def export_glb(filename: str):
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, filename)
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
    size_kb = os.path.getsize(out_path) / 1024.0
    print(f"[EXPORTED] {filename:20s} -> {size_kb:7.1f} KB")


# =============================================================================
# Sculpted BMesh Builder (authored in Three.js Y-up, +Z front space!)
# =============================================================================

class MeshBuilder:
    """
    Constructs smooth, sculpted, beveled 3D geometry in Three.js local coordinates
    (X, Y_up, Z_front), then converts cleanly to a Blender Object at a given
    pivot (also specified in Three.js coordinates).
    """

    def __init__(self, name: str, materials: list):
        self.name = name
        self.materials = list(materials)
        self.bm = bmesh.new()
        self.uv_layer = self.bm.loops.layers.uv.verify()
        self.custom_uv_faces = set()
        self.uv_scale = 1.0

    def _apply_xform(self, verts, center=(0, 0, 0), rot_euler=(0, 0, 0)):
        cx, cy, cz = center
        if rot_euler != (0, 0, 0):
            rmat = Euler(rot_euler, "XYZ").to_matrix().to_4x4()
            tmat = Matrix.Translation(Vector((cx, cy, cz))) @ rmat
        else:
            tmat = Matrix.Translation(Vector((cx, cy, cz)))
        bmesh.ops.transform(self.bm, matrix=tmat, verts=verts)

    def add_box(
        self,
        center,
        size,
        bevel=0.0,
        bevel_segs=1,
        rot_euler=(0, 0, 0),
        mat_idx=0,
    ):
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
            bev_ret = bmesh.ops.bevel(
                self.bm,
                geom=edges,
                offset=b,
                segments=bevel_segs,
                profile=0.5,
                affect="EDGES",
                clamp_overlap=True,
            )
            verts = [v for v in (set(verts) | set(bev_ret.get("verts", []))) if v.is_valid]
            faces = list({f for v in verts for f in v.link_faces if f.is_valid})
        else:
            faces = list({f for v in verts for f in v.link_faces if f.is_valid})
        for f in faces:
            f.material_index = mat_idx
            f.smooth = True
        self._apply_xform(verts, center=center, rot_euler=rot_euler)
        return faces

    def add_sphere(
        self,
        center,
        radii,
        u_segs=16,
        v_segs=12,
        deform_fn=None,
        rot_euler=(0, 0, 0),
        mat_idx=0,
    ):
        rx, ry, rz = radii if isinstance(radii, (tuple, list)) else (radii, radii, radii)
        ret = bmesh.ops.create_uvsphere(
            self.bm,
            u_segments=u_segs,
            v_segments=v_segs,
            radius=1.0,
        )
        verts = ret["verts"]
        # create_uvsphere has poles along Z; map so poles sit cleanly along Y_up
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

    def add_cylinder_between(
        self,
        p0,
        p1,
        r0,
        r1=None,
        segs=14,
        cap_ends=True,
        bevel_caps=0.0,
        mat_idx=0,
    ):
        if r1 is None:
            r1 = r0
        v0 = Vector(p0)
        v1 = Vector(p1)
        axis = v1 - v0
        length = axis.length
        if length < 1e-6:
            return []
        ret = bmesh.ops.create_cone(
            self.bm,
            cap_ends=cap_ends,
            cap_tris=False,
            segments=segs,
            radius1=r0,
            radius2=r1,
            depth=length,
        )
        verts = ret["verts"]
        if bevel_caps > 0.0 and cap_ends:
            cap_edges = [
                e
                for e in {e for v in verts for e in v.link_edges}
                if abs(e.verts[0].co.z - e.verts[1].co.z) < 1e-4
                and abs(abs(e.verts[0].co.z) - length * 0.5) < 1e-3
            ]
            if cap_edges:
                bev = bmesh.ops.bevel(
                    self.bm,
                    geom=cap_edges,
                    offset=min(bevel_caps, min(r0, r1) * 0.4, length * 0.25),
                    segments=1,
                    profile=0.5,
                    affect="EDGES",
                    clamp_overlap=True,
                )
                verts = [v for v in (set(verts) | set(bev.get("verts", []))) if v.is_valid]
        faces = list({f for v in verts for f in v.link_faces if f.is_valid})
        for f in faces:
            f.material_index = mat_idx
            f.smooth = True
        # Align +Z cone axis to (v1 - v0)
        quat = Vector((0, 0, 1)).rotation_difference(axis.normalized())
        mid = (v0 + v1) * 0.5
        xform = Matrix.Translation(mid) @ quat.to_matrix().to_4x4()
        bmesh.ops.transform(self.bm, matrix=xform, verts=verts)
        return faces

    def add_loft(
        self,
        rings,
        cap_start=True,
        cap_end=True,
        mat_idx=0,
        smooth=True,
    ):
        """
        Loft a smooth tubular organic surface through a sequence of vertex rings.
        `rings`: list of list of Vector((x, y_up, z_front)), all having the same count N.
        """
        if len(rings) < 2:
            return []
        n = len(rings[0])
        bm_rings = []
        for ring in rings:
            bm_rings.append([self.bm.verts.new(Vector(p)) for p in ring])
        created_faces = []
        for i in range(len(bm_rings) - 1):
            rA = bm_rings[i]
            rB = bm_rings[i + 1]
            for j in range(n):
                jn = (j + 1) % n
                try:
                    f = self.bm.faces.new((rA[j], rA[jn], rB[jn], rB[j]))
                    f.material_index = mat_idx
                    f.smooth = smooth
                    created_faces.append(f)
                except ValueError:
                    pass
        if cap_start:
            c0 = sum((Vector(p) for p in rings[0]), Vector()) / n
            vc = self.bm.verts.new(c0)
            r0 = bm_rings[0]
            for j in range(n):
                jn = (j + 1) % n
                try:
                    f = self.bm.faces.new((r0[jn], r0[j], vc))
                    f.material_index = mat_idx
                    f.smooth = smooth
                    created_faces.append(f)
                except ValueError:
                    pass
        if cap_end:
            c1 = sum((Vector(p) for p in rings[-1]), Vector()) / n
            vc = self.bm.verts.new(c1)
            r1 = bm_rings[-1]
            for j in range(n):
                jn = (j + 1) % n
                try:
                    f = self.bm.faces.new((r1[j], r1[jn], vc))
                    f.material_index = mat_idx
                    f.smooth = smooth
                    created_faces.append(f)
                except ValueError:
                    pass
        # Fix winding on this loft island
        if created_faces:
            bmesh.ops.recalc_face_normals(self.bm, faces=created_faces)
        return created_faces

    def add_torus(
        self,
        center,
        major_r,
        minor_r,
        major_segs=28,
        minor_segs=10,
        axis="Y",
        mat_idx=0,
    ):
        rings = []
        for i in range(major_segs):
            phi = 2.0 * math.pi * i / major_segs
            cp, sp = math.cos(phi), math.sin(phi)
            ring = []
            for j in range(minor_segs):
                theta = 2.0 * math.pi * j / minor_segs
                ct, st = math.cos(theta), math.sin(theta)
                r = major_r + minor_r * ct
                if axis == "Y":
                    p = Vector((r * cp, minor_r * st, r * sp))
                elif axis == "X":
                    p = Vector((minor_r * st, r * cp, r * sp))
                else:  # Z
                    p = Vector((r * cp, r * sp, minor_r * st))
                ring.append(p + Vector(center))
            rings.append(ring)
        # Close loop by wrapping last to first
        n = minor_segs
        bm_rings = [[self.bm.verts.new(p) for p in ring] for ring in rings]
        faces = []
        for i in range(major_segs):
            rA = bm_rings[i]
            rB = bm_rings[(i + 1) % major_segs]
            for j in range(n):
                jn = (j + 1) % n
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

    def add_gear(
        self,
        center,
        outer_r,
        thickness,
        teeth=12,
        tooth_depth=0.032,
        hub_r=None,
        axis="X",
        mat_idx=0,
    ):
        """Creates a real toothed steampunk cogwheel."""
        inner_r = outer_r - tooth_depth
        n_pts = teeth * 4
        half_t = thickness * 0.5
        ring_front = []
        ring_back = []
        for k in range(n_pts):
            ang = 2.0 * math.pi * k / n_pts
            phase = k % 4
            r = outer_r if phase in (1, 2) else inner_r
            a_val = r * math.cos(ang)
            b_val = r * math.sin(ang)
            if axis == "X":
                pA = Vector((half_t, a_val, b_val)) + Vector(center)
                pB = Vector((-half_t, a_val, b_val)) + Vector(center)
            elif axis == "Y":
                pA = Vector((a_val, half_t, b_val)) + Vector(center)
                pB = Vector((a_val, -half_t, b_val)) + Vector(center)
            else:
                pA = Vector((a_val, b_val, half_t)) + Vector(center)
                pB = Vector((a_val, b_val, -half_t)) + Vector(center)
            ring_front.append(pA)
            ring_back.append(pB)
        faces = self.add_loft([ring_back, ring_front], cap_start=True, cap_end=True, mat_idx=mat_idx, smooth=False)
        # Central raised axle hub
        if hub_r is None:
            hub_r = inner_r * 0.36
        c = Vector(center)
        if axis == "X":
            d = Vector((thickness * 0.85, 0, 0))
        elif axis == "Y":
            d = Vector((0, thickness * 0.85, 0))
        else:
            d = Vector((0, 0, thickness * 0.85))
        self.add_cylinder_between(c - d, c + d, hub_r, hub_r, segs=12, bevel_caps=0.004, mat_idx=mat_idx)
        return faces

    def add_planar_panel(
        self,
        center,
        width,
        height,
        thickness=0.012,
        mat_idx=0,
        back_mat_idx=None,
    ):
        """
        Creates a clean watertight 3D panel facing +Z whose front (+Z) face has
        exact [0..1, 0..1] planar UVs:
          U=0 at viewer's left (-X), U=1 at viewer's right (+X)
          V=0 at bottom (-Y),        V=1 at top (+Y)
        """
        if back_mat_idx is None:
            back_mat_idx = mat_idx
        cx, cy, cz = center
        hw, hh, ht = width * 0.5, height * 0.5, thickness * 0.5
        # 8 corners
        f0 = self.bm.verts.new(Vector((cx - hw, cy - hh, cz + ht)))  # BL front
        f1 = self.bm.verts.new(Vector((cx + hw, cy - hh, cz + ht)))  # BR front
        f2 = self.bm.verts.new(Vector((cx + hw, cy + hh, cz + ht)))  # TR front
        f3 = self.bm.verts.new(Vector((cx - hw, cy + hh, cz + ht)))  # TL front
        b0 = self.bm.verts.new(Vector((cx - hw, cy - hh, cz - ht)))
        b1 = self.bm.verts.new(Vector((cx + hw, cy - hh, cz - ht)))
        b2 = self.bm.verts.new(Vector((cx + hw, cy + hh, cz - ht)))
        b3 = self.bm.verts.new(Vector((cx - hw, cy + hh, cz - ht)))

        front = self.bm.faces.new((f0, f1, f2, f3))
        front.material_index = mat_idx
        front.smooth = False
        uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        for loop, uv in zip(front.loops, uvs):
            loop[self.uv_layer].uv = uv
        self.custom_uv_faces.add(front)

        side_quads = [
            (b1, b0, b3, b2),  # back
            (b0, b1, f1, f0),  # bottom
            (f3, f2, b2, b3),  # top
            (b0, f0, f3, b3),  # left
            (f1, b1, b2, f2),  # right
        ]
        for q in side_quads:
            sf = self.bm.faces.new(q)
            sf.material_index = back_mat_idx
            sf.smooth = False
        return front

    def apply_box_uvs(self, scale=1.0):
        """Seamless triplanar box UV projection for all non-custom faces."""
        self.bm.faces.ensure_lookup_table()
        for f in self.bm.faces:
            if f in self.custom_uv_faces:
                continue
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

    def build_object(
        self,
        pivot=(0.0, 0.0, 0.0),
        parent=None,
        uv_scale=1.2,
        auto_smooth_deg=45.0,
    ):
        self.bm.normal_update()
        self.apply_box_uvs(scale=uv_scale)
        # Convert all geometry from Three.js Y-up space to Blender Z-up space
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


def ellipse_ring(center, rx, rz, segs=14, deform_fn=None, tilt_x=0.0):
    """Build a horizontal ring in Three.js space around `center`."""
    cx, cy, cz = center
    pts = []
    ct, st = math.cos(tilt_x), math.sin(tilt_x)
    for i in range(segs):
        a = 2.0 * math.pi * i / segs
        lx = math.cos(a) * rx
        lz = math.sin(a) * rz
        ly = 0.0
        if deform_fn is not None:
            lx, ly, lz = deform_fn(a, lx, ly, lz)
        # Apply pitch tilt around X
        ty = ly * ct - lz * st
        tz = ly * st + lz * ct
        pts.append(Vector((cx + lx, cy + ty, cz + tz)))
    return pts


def vertical_ring_z(center, rx, ry, segs=14, deform_fn=None):
    """Build a cross-section ring in the XY plane (for quadruped bodies along Z)."""
    cx, cy, cz = center
    pts = []
    for i in range(segs):
        a = 2.0 * math.pi * i / segs
        lx = math.cos(a) * rx
        ly = math.sin(a) * ry
        lz = 0.0
        if deform_fn is not None:
            lx, ly, lz = deform_fn(a, lx, ly, lz)
        pts.append(Vector((cx + lx, cy + ly, cz + lz)))
    return pts


# =============================================================================
# 1. ZOMBIE (~1.82m tall, facing +Z, feet at Y=0)
#    Nodes: Torso -> Head [EyeL, EyeR], ArmL, ArmR; LegL, LegR
# =============================================================================

def build_zombie():
    clear_scene()
    m_coat = make_tex_mat("Mat_ZombieCoat", "zombie_coat.jpg", roughness=0.86, metallic=0.02)
    m_skin = make_tex_mat("Mat_ZombieSkin", "zombie_skin.jpg", roughness=0.72, metallic=0.0)
    m_blood = make_pbr_mat("Mat_ZombieBlood", (0.095, 0.010, 0.008), roughness=0.38, metallic=0.0)
    m_cavity = make_pbr_mat("Mat_ZombieCavity", (0.032, 0.012, 0.012), roughness=0.85, metallic=0.0)
    m_bone = make_pbr_mat("Mat_ZombieBone", (0.64, 0.58, 0.45), roughness=0.58)
    m_leather = make_pbr_mat("Mat_ZombieLeather", (0.072, 0.050, 0.034), roughness=0.52, metallic=0.06)
    m_brass = make_pbr_mat("Mat_ZombieBrass", (0.44, 0.34, 0.15), roughness=0.38, metallic=0.84)
    m_eye = make_pbr_mat(
        "Mat_ZombieEye",
        (1.0, 0.68, 0.08),
        roughness=0.14,
        emission=(1.0, 0.54, 0.04),
        emission_strength=3.6,
    )
    mats = [m_coat, m_skin, m_blood, m_bone, m_leather, m_brass, m_eye, m_cavity]

    # --- TORSO (pivot at waist Y = 0.95) ---
    tb = MeshBuilder("Torso", mats)
    # Sculpted tattered WW2 field coat with natural sloped shoulders & ragged flared hem
    torso_spec = [
        # (y, rx, rz, z_off, ragged_amp)
        (-0.24, 0.215, 0.148, -0.012, 0.032),
        (-0.14, 0.202, 0.138, -0.008, 0.012),
        (-0.02, 0.182, 0.122,  0.000, 0.000),  # cinched waist
        ( 0.12, 0.205, 0.134,  0.006, 0.000),
        ( 0.26, 0.236, 0.148,  0.014, 0.000),  # chest/ribcage
        ( 0.40, 0.256, 0.144,  0.016, 0.000),  # broad upper chest
        ( 0.48, 0.215, 0.122,  0.018, 0.000),  # sloped trapezius shoulder curve
        ( 0.53, 0.112, 0.092,  0.020, 0.000),  # collar base
    ]
    rings = []
    for idx, (y, rx, rz, zoff, rag) in enumerate(torso_spec):
        def _def(a, lx, ly, lz, _rag=rag, _idx=idx):
            back_dip = -0.016 * max(0.0, -math.sin(a)) ** 2
            chest_bump = 0.014 * max(0.0, math.sin(a)) * (1.0 if _idx in (4, 5) else 0.0)
            hem_tear = -_rag * (0.5 + 0.5 * math.sin(a * 5.0 + 0.7)) if _rag > 0 else 0.0
            return lx, ly + hem_tear, lz + back_dip + chest_bump
        rings.append(ellipse_ring((0, y, zoff), rx, rz, segs=16, deform_fn=_def))
    tb.add_loft(rings, cap_start=True, cap_end=True, mat_idx=0)

    # Rounded shoulder socket caps on Torso for seamless blending into ArmL/ArmR
    for side in (-1, 1):
        tb.add_sphere((side * 0.225, 0.445, 0.010), (0.082, 0.078, 0.095), u_segs=12, v_segs=10, mat_idx=0)
        # Coat lapels
        tb.add_box((side * 0.082, 0.435, 0.138), (0.068, 0.165, 0.022), bevel=0.007,
                   rot_euler=(0.08, -side * 0.24, side * 0.20), mat_idx=0)
        # Shoulder epaulette straps & brass buttons
        tb.add_box((side * 0.175, 0.500, 0.012), (0.115, 0.018, 0.048), bevel=0.005,
                   rot_euler=(0.0, 0.0, -side * 0.26), mat_idx=0)
        tb.add_sphere((side * 0.125, 0.520, 0.016), 0.010, u_segs=6, v_segs=5, mat_idx=5)

    # Upturned frayed military collar
    collar_rings = [
        ellipse_ring((0, 0.50, 0.020), 0.110, 0.102, segs=14),
        ellipse_ring((0, 0.56, 0.012), 0.118, 0.108, segs=14,
                     deform_fn=lambda a, x, y, z: (x, y - 0.030 * max(0.0, math.sin(a)), z)),
    ]
    tb.add_loft(collar_rings, cap_start=False, cap_end=False, mat_idx=0)

    # Recessed dark torn-coat chest wound with exposed curved rib arches!
    tb.add_sphere((0.015, 0.27, 0.148), (0.095, 0.105, 0.020), u_segs=12, v_segs=8, mat_idx=7)
    tb.add_sphere((0.018, 0.26, 0.153), (0.075, 0.085, 0.014), u_segs=10, v_segs=8, mat_idx=2)
    for r_i in range(4):
        ry = 0.205 + r_i * 0.040
        tb.add_cylinder_between((-0.068, ry, 0.156), (0.005, ry + 0.008, 0.168), 0.009, 0.011, segs=7, mat_idx=3)
        tb.add_cylinder_between((0.005, ry + 0.008, 0.168), (0.088, ry - 0.002, 0.158), 0.011, 0.008, segs=7, mat_idx=3)
    tb.add_cylinder_between((0.008, 0.195, 0.165), (0.012, 0.345, 0.168), 0.013, 0.011, segs=7, mat_idx=3)

    # Heavy leather military belt, brass buckle & twin ammo pouches
    belt_rings = [
        ellipse_ring((0, -0.028, 0.002), 0.194, 0.134, segs=16),
        ellipse_ring((0,  0.026, 0.002), 0.194, 0.134, segs=16),
    ]
    tb.add_loft(belt_rings, cap_start=True, cap_end=True, mat_idx=4)
    tb.add_box((0.0, 0.0, 0.140), (0.070, 0.062, 0.020), bevel=0.006, mat_idx=5)
    tb.add_box((-0.142, -0.005, 0.102), (0.074, 0.086, 0.046), bevel=0.008, rot_euler=(0, -0.55, 0), mat_idx=4)
    tb.add_box(( 0.146, -0.005, 0.098), (0.074, 0.086, 0.046), bevel=0.008, rot_euler=(0,  0.55, 0), mat_idx=4)

    # Sinewy undead neck rising from Torso to Head pivot (0.57)
    neck_rings = [
        ellipse_ring((0, 0.49, 0.018), 0.068, 0.066, segs=12),
        ellipse_ring((0, 0.55, 0.024), 0.056, 0.056, segs=12),
        ellipse_ring((0, 0.60, 0.028), 0.054, 0.058, segs=12),
    ]
    tb.add_loft(neck_rings, cap_start=True, cap_end=True, mat_idx=1)

    torso_obj = tb.build_object(pivot=(0.0, 0.95, 0.0), uv_scale=2.0, auto_smooth_deg=65.0)

    # --- HEAD (child of Torso, pivot at neck (0, 0.57, 0.02) -> world Y = 1.52, top ~1.82) ---
    hb = MeshBuilder("Head", mats)

    def _skull_deform(p: Vector) -> Vector:
        x, y, z = p.x, p.y, p.z
        # Prominent menacing brow ridge
        if z > 0.04 and 0.030 < y < 0.082:
            z += 0.020 * math.exp(-((y - 0.054) / 0.020) ** 2) * (1.0 - min(1.0, abs(x) / 0.105))
        # Deep sunken eye sockets around (±0.044, +0.018, +0.095)
        for sx in (-0.044, 0.044):
            d2 = ((x - sx) / 0.030) ** 2 + ((y - 0.018) / 0.025) ** 2
            if z > 0.04 and d2 < 1.6:
                z -= 0.034 * math.exp(-d2 * 1.5)
        # Sunken gaunt hollow cheeks below cheekbones
        if z > -0.01 and -0.065 < y < 0.005 and abs(x) > 0.042:
            cheek_in = math.exp(-((y + 0.032) / 0.026) ** 2)
            x *= (1.0 - 0.22 * cheek_in)
        # High sharp cheekbones
        if z > 0.02 and -0.015 < y < 0.015 and 0.044 < abs(x) < 0.095:
            z += 0.015
        # Narrow tapered skull base toward neck
        if y < -0.03:
            t = min(1.0, (-0.03 - y) / 0.09)
            x *= (1.0 - 0.28 * t)
            z *= (1.0 - 0.14 * t)
        # Pinched skeletal nasal bridge
        if z > 0.06 and abs(x) < 0.022 and -0.022 < y < 0.032:
            z += 0.022 * (1.0 - abs(x) / 0.022) * math.exp(-((y - 0.002) / 0.024) ** 2)
        return Vector((x, y, z))

    # Main sculpted cranium centered at local (0, 0.168, 0.012) -> top at 0.30 (world 1.82!)
    hb.add_sphere(
        (0.0, 0.168, 0.012),
        (0.102, 0.132, 0.120),
        u_segs=20,
        v_segs=16,
        deform_fn=_skull_deform,
        mat_idx=1,
    )
    # Deep dark charred orbital eye-socket hollows
    for sx in (-0.044, 0.044):
        hb.add_sphere((sx, 0.184, 0.092), (0.026, 0.022, 0.014), u_segs=10, v_segs=8, mat_idx=7)

    # Gaunt sculpted hanging lower jaw
    jaw_rings = [
        ellipse_ring((0, 0.026, 0.032), 0.048, 0.055, segs=12),
        ellipse_ring((0, 0.062, 0.024), 0.066, 0.072, segs=12),
        ellipse_ring((0, 0.106, 0.015), 0.078, 0.078, segs=12),
    ]
    hb.add_loft(jaw_rings, cap_start=True, cap_end=True, mat_idx=1)

    # Dark sunken mouth cavity tucked inside jaw + jagged yellowed teeth!
    hb.add_box((0.0, 0.074, 0.086), (0.064, 0.032, 0.034), bevel=0.005, mat_idx=7)
    for ti in range(-2, 3):
        tx = ti * 0.0125
        hb.add_cylinder_between((tx, 0.088, 0.101), (tx, 0.076, 0.103), 0.0046, 0.0026, segs=5, mat_idx=3)
        hb.add_cylinder_between((tx, 0.058, 0.098), (tx, 0.068, 0.100), 0.0044, 0.0024, segs=5, mat_idx=3)

    # Sculpted weathered ears
    for side in (-1, 1):
        hb.add_sphere((side * 0.101, 0.158, -0.006), (0.014, 0.032, 0.020), u_segs=8, v_segs=6, mat_idx=1)

    head_obj = hb.build_object(pivot=(0.0, 0.57, 0.02), parent=torso_obj, uv_scale=3.2, auto_smooth_deg=70.0)

    # --- EYE L & EYE R (children of Head, glowing yellow-orange eyes inside sunken sockets!) ---
    for name, sx in (("EyeL", 0.044), ("EyeR", -0.044)):
        eb = MeshBuilder(name, [m_eye])
        eb.add_sphere((0.0, 0.0, 0.0), (0.015, 0.014, 0.015), u_segs=10, v_segs=8, mat_idx=0)
        eb.build_object(pivot=(sx, 0.185, 0.104), parent=head_obj, uv_scale=1.0, auto_smooth_deg=70.0)

    # --- ARM L & ARM R (children of Torso, pivots at shoulders (±0.265, 0.455, 0.0) -> world Y=1.405) ---
    for name, side in (("ArmL", 1.0), ("ArmR", -1.0)):
        ab = MeshBuilder(name, mats)
        # Smooth rounded deltoid shoulder cap so arm blends seamlessly at EVERY rotation angle!
        ab.add_sphere((0.0, 0.0, 0.0), (0.070, 0.076, 0.074), u_segs=12, v_segs=10, mat_idx=0)
        # Sculpted upper sleeve tapering down from rounded shoulder to ragged cuff
        upper_rings = [
            ellipse_ring((0.0,  0.030, 0.000), 0.046, 0.048, segs=12),
            ellipse_ring((0.0, -0.030, 0.002), 0.068, 0.070, segs=12),
            ellipse_ring((0.0, -0.170, 0.006), 0.060, 0.062, segs=12),
            ellipse_ring((0.0, -0.305, 0.014), 0.054, 0.056, segs=12),
            # Tattered jagged cuff edge
            ellipse_ring((0.0, -0.348, 0.020), 0.060, 0.062, segs=12,
                         deform_fn=lambda a, x, y, z, s=side: (x, y - 0.016 * math.sin(a * 4 + s), z)),
        ]
        ab.add_loft(upper_rings, cap_start=True, cap_end=True, mat_idx=0)

        # Exposed gaunt undead forearm angled slightly forward (+Z) from elbow to wrist
        fore_rings = [
            ellipse_ring((0.0, -0.315, 0.016), 0.042, 0.044, segs=12),
            ellipse_ring((0.0, -0.455, 0.040), 0.036, 0.038, segs=12),
            ellipse_ring((0.0, -0.575, 0.062), 0.029, 0.031, segs=12),
        ]
        ab.add_loft(fore_rings, cap_start=True, cap_end=True, mat_idx=1)

        # Clawed undead hand (palm + 4 curved fingers + thumb)
        ab.add_box((0.0, -0.615, 0.072), (0.040, 0.072, 0.068), bevel=0.012, rot_euler=(-0.18, 0, 0), mat_idx=1)
        for fi in range(4):
            fz = 0.045 + fi * 0.017
            fx = -side * 0.005
            ab.add_cylinder_between((fx, -0.650, fz), (fx - side * 0.012, -0.695, fz + 0.013), 0.008, 0.006, segs=6, mat_idx=1)
            ab.add_cylinder_between((fx - side * 0.012, -0.695, fz + 0.013), (fx - side * 0.022, -0.720, fz + 0.004), 0.006, 0.0028, segs=6, mat_idx=2)
        ab.add_cylinder_between((-side * 0.014, -0.618, 0.102), (-side * 0.026, -0.660, 0.118), 0.0085, 0.0045, segs=6, mat_idx=2)

        ab.build_object(pivot=(side * 0.265, 0.455, 0.0), parent=torso_obj, uv_scale=2.2, auto_smooth_deg=65.0)

    # --- LEG L & LEG R (root-level, pivots at hips (±0.12, 0.88, 0.0), boots at Y = 0.0!) ---
    for name, side in (("LegL", 1.0), ("LegR", -1.0)):
        lb = MeshBuilder(name, mats)
        # Rounded hip cap tucked neatly under coat hem
        lb.add_sphere((0.0, 0.0, 0.0), (0.092, 0.088, 0.098), u_segs=12, v_segs=8, mat_idx=0)
        # Sculpted tattered trouser thigh -> knee -> calf -> ankle
        leg_rings = [
            ellipse_ring((0.0,  0.01,  0.000), 0.092, 0.098, segs=14),
            ellipse_ring((0.0, -0.15,  0.005), 0.086, 0.092, segs=14),
            ellipse_ring((0.0, -0.34,  0.014), 0.070, 0.076, segs=14),  # knee
            ellipse_ring((0.0, -0.52, -0.010), 0.066, 0.074, segs=14),  # calf bulge back
            ellipse_ring((0.0, -0.70, -0.006), 0.054, 0.058, segs=14),  # boot cuff top
        ]
        lb.add_loft(leg_rings, cap_start=True, cap_end=True, mat_idx=0)

        # Heavy WW2 military leather combat boot (bottom strictly at Y_local = -0.88 -> world Y = 0.0!)
        boot_shaft = [
            ellipse_ring((0.0, -0.67, -0.006), 0.060, 0.064, segs=12),
            ellipse_ring((0.0, -0.78,  0.000), 0.056, 0.064, segs=12),
            ellipse_ring((0.0, -0.835, 0.012), 0.060, 0.074, segs=12),
        ]
        lb.add_loft(boot_shaft, cap_start=True, cap_end=True, mat_idx=4)
        # Sculpted boot vamp & rounded toe box
        lb.add_box((0.0, -0.836, 0.048), (0.110, 0.070, 0.175), bevel=0.024, bevel_segs=2, mat_idx=4)
        # Treaded sole bottoming cleanly at -0.880
        lb.add_box((0.0, -0.867, 0.042), (0.118, 0.026, 0.228), bevel=0.006, bevel_segs=1, mat_idx=4)
        # Brass boot strap buckle
        lb.add_box((side * 0.058, -0.73, 0.010), (0.011, 0.022, 0.028), bevel=0.003, mat_idx=5)

        lb.build_object(pivot=(side * 0.12, 0.88, 0.0), uv_scale=2.0, auto_smooth_deg=60.0)

    export_glb("zombie.glb")


# =============================================================================
# 2. HELLHOUND (~0.95m tall, ~1.45m long, facing +Z, paws at Y=0)
#    Nodes: Body -> Head [EyeL, EyeR], LegFL, LegFR, LegBL, LegBR, Tail
# =============================================================================

def build_hellhound():
    clear_scene()
    m_hide = make_pbr_mat("Mat_HoundHide", (0.055, 0.040, 0.038), roughness=0.76, metallic=0.04)
    m_flesh = make_tex_mat("Mat_HoundFlesh", "zombie_skin.jpg", roughness=0.68, metallic=0.0)
    m_bone = make_pbr_mat("Mat_HoundBone", (0.66, 0.56, 0.42), roughness=0.52)
    m_ember = make_pbr_mat(
        "Mat_HoundEmber",
        (1.0, 0.30, 0.03),
        roughness=0.28,
        emission=(1.0, 0.26, 0.02),
        emission_strength=3.6,
    )
    m_eye = make_pbr_mat(
        "Mat_HoundEye",
        (1.0, 0.20, 0.02),
        roughness=0.12,
        emission=(1.0, 0.18, 0.01),
        emission_strength=4.2,
    )
    mats = [m_hide, m_flesh, m_bone, m_ember, m_eye]

    # --- BODY (pivot at (0, 0.54, 0.0)) ---
    bb = MeshBuilder("Body", mats)
    # Arching predatory muscular canine spine along Z (-0.44 rump to +0.44 chest)
    spine_spec = [
        # (z, y_off, rx, ry)
        (-0.44,  0.00, 0.115, 0.115),  # rump
        (-0.32,  0.03, 0.155, 0.150),  # hindquarters / hips
        (-0.14,  0.04, 0.120, 0.115),  # gaunt tucked waist
        ( 0.06,  0.06, 0.165, 0.165),  # arched mid-ribcage
        ( 0.26,  0.05, 0.195, 0.185),  # deep muscular barrel chest
        ( 0.42,  0.09, 0.150, 0.145),  # broad shoulder-neck base
    ]
    body_rings = []
    for z, yoff, rx, ry in spine_spec:
        def _bdef(a, lx, ly, lz):
            # Sharp dorsal spine ridge at top (sin(a) ~ +1)
            ridge = 0.024 * max(0.0, math.sin(a)) ** 4
            return lx, ly + ridge, lz
        body_rings.append(vertical_ring_z((0, yoff, z), rx, ry, segs=16, deform_fn=_bdef))
    bb.add_loft(body_rings, cap_start=True, cap_end=True, mat_idx=0)

    # Exposed molten glowing magma inner chest core & glowing ribcage magma cracks!
    bb.add_sphere((0.0, 0.045, 0.08), (0.172, 0.152, 0.24), u_segs=14, v_segs=10, mat_idx=3)

    # 5 pairs of sculpted curved bone ribcage plates + dorsal spine spikes!
    for r_i in range(5):
        rz = 0.29 - r_i * 0.112
        ry_c = 0.055 - abs(r_i - 1.5) * 0.008
        r_rad = 0.190 - r_i * 0.010
        for side in (-1, 1):
            p_top = (side * 0.045, ry_c + r_rad * 0.88, rz)
            p_mid = (side * (r_rad + 0.012), ry_c + 0.02, rz + 0.018)
            p_bot = (side * 0.075, ry_c - r_rad * 0.72, rz + 0.030)
            bb.add_cylinder_between(p_top, p_mid, 0.016, 0.019, segs=7, mat_idx=2)
            bb.add_cylinder_between(p_mid, p_bot, 0.018, 0.012, segs=7, mat_idx=2)
        # Jagged swept-back bony spine spike
        bb.add_cylinder_between(
            (0.0, ry_c + r_rad * 0.90, rz),
            (0.0, ry_c + r_rad * 0.90 + 0.125, rz - 0.072),
            0.026,
            0.005,
            segs=6,
            mat_idx=2,
        )

    # Sculpted muscular charred shoulder & haunch caps + subtle magma fissure veins
    for side in (-1, 1):
        bb.add_sphere((side * 0.142, 0.03,  0.27), (0.086, 0.105, 0.125), u_segs=12, v_segs=8, mat_idx=0)
        bb.add_sphere((side * 0.128, 0.02, -0.32), (0.082, 0.105, 0.125), u_segs=12, v_segs=8, mat_idx=0)
        bb.add_cylinder_between((side * 0.145, 0.07, -0.31), (side * 0.130, 0.06, -0.05), 0.011, 0.008, segs=6, mat_idx=3)
        bb.add_cylinder_between((side * 0.165, 0.03,  0.19), (side * 0.140, 0.11,  0.35), 0.011, 0.007, segs=6, mat_idx=3)

    body_obj = bb.build_object(pivot=(0.0, 0.54, 0.0), uv_scale=2.2, auto_smooth_deg=65.0)

    # --- HEAD (child of Body, pivot at neck base (0, 0.11, 0.40) -> world (0, 0.65, 0.40)) ---
    hb = MeshBuilder("Head", mats)
    # Thick muscular arched neck leading forward/upward to skull
    neck_rings = [
        vertical_ring_z((0, -0.02, -0.04), 0.132, 0.130, segs=14),
        vertical_ring_z((0,  0.06,  0.07), 0.118, 0.114, segs=14),
        vertical_ring_z((0,  0.11,  0.16), 0.128, 0.120, segs=14),
    ]
    hb.add_loft(neck_rings, cap_start=True, cap_end=True, mat_idx=0)

    # Sculpted predatory lupine cranium + tapered rounded snout (NO flat pipe nose!)
    head_rings = [
        vertical_ring_z((0, 0.115, 0.13), 0.134, 0.116, segs=14),
        vertical_ring_z((0, 0.120, 0.23), 0.124, 0.102, segs=14),  # brow / orbital ridge
        vertical_ring_z((0, 0.095, 0.32), 0.074, 0.062, segs=14),  # tapered muzzle mid
        vertical_ring_z((0, 0.086, 0.40), 0.048, 0.040, segs=14),  # tapered nose bridge
        vertical_ring_z((0, 0.084, 0.435), 0.022, 0.020, segs=14), # rounded snout tip
    ]
    hb.add_loft(head_rings, cap_start=True, cap_end=True, mat_idx=0)
    # Sculpted rounded wolf nose pad & snarling flared nostril ridges
    hb.add_sphere((0.0, 0.088, 0.432), (0.032, 0.024, 0.022), u_segs=10, v_segs=8, mat_idx=0)
    for side in (-1, 1):
        # Fierce angled brow ridges above eyes
        hb.add_box((side * 0.072, 0.184, 0.245), (0.058, 0.022, 0.078), bevel=0.008, rot_euler=(0.15, side * 0.22, -side * 0.25), mat_idx=0)

    # Glowing magma brow fissure & fiery molten throat interior
    hb.add_cylinder_between((0.0, 0.205, 0.16), (0.0, 0.145, 0.34), 0.010, 0.006, segs=6, mat_idx=3)
    hb.add_sphere((0.0, 0.066, 0.26), (0.050, 0.036, 0.082), u_segs=10, v_segs=8, mat_idx=3)

    # Tapered snarling agape lower jaw with rounded chin
    jaw_rings = [
        vertical_ring_z((0, 0.040, 0.20), 0.080, 0.040, segs=10),
        vertical_ring_z((0, 0.008, 0.31), 0.056, 0.028, segs=10),
        vertical_ring_z((0, -0.004, 0.39), 0.038, 0.020, segs=10),
        vertical_ring_z((0, -0.002, 0.415), 0.018, 0.012, segs=10),
    ]
    hb.add_loft(jaw_rings, cap_start=True, cap_end=True, mat_idx=0)

    # Curved razor canine fangs + jagged molars (upper & lower)
    for side in (-1, 1):
        hb.add_cylinder_between((side * 0.038, 0.056, 0.390), (side * 0.036, -0.002, 0.402), 0.0105, 0.002, segs=6, mat_idx=2)
        hb.add_cylinder_between((side * 0.030, 0.014, 0.378), (side * 0.032,  0.062, 0.390), 0.0085, 0.002, segs=6, mat_idx=2)
        for tz in (0.33, 0.29):
            hb.add_cylinder_between((side * 0.048, 0.060, tz), (side * 0.046, 0.030, tz), 0.0075, 0.002, segs=5, mat_idx=2)
            hb.add_cylinder_between((side * 0.040, 0.016, tz), (side * 0.042, 0.042, tz), 0.0068, 0.002, segs=5, mat_idx=2)

    # Tall pointed swept-back demonic ears (tip reaches local Y = +0.30 -> world Y = 0.95!)
    for side in (-1, 1):
        hb.add_cylinder_between(
            (side * 0.095, 0.195, 0.165),
            (side * 0.145, 0.305, 0.065),
            0.042,
            0.006,
            segs=7,
            mat_idx=0,
        )
        hb.add_cylinder_between(
            (side * 0.098, 0.200, 0.180),
            (side * 0.138, 0.280, 0.090),
            0.018,
            0.004,
            segs=6,
            mat_idx=3,
        )

    head_obj = hb.build_object(pivot=(0.0, 0.11, 0.40), parent=body_obj, uv_scale=2.5, auto_smooth_deg=65.0)

    # --- HELLHOUND EYE L & EYE R (children of Head) ---
    for name, sx in (("EyeL", 0.072), ("EyeR", -0.072)):
        eb = MeshBuilder(name, [m_eye])
        eb.add_sphere((0.0, 0.0, 0.0), (0.024, 0.020, 0.024), u_segs=10, v_segs=8, mat_idx=0)
        eb.build_object(pivot=(sx, 0.152, 0.252), parent=head_obj, uv_scale=1.0, auto_smooth_deg=70.0)

    # --- FRONT LEGS: LegFL, LegFR (children of Body, shoulder at (±0.155, -0.02, 0.27) -> world Y = 0.52) ---
    for name, side in (("LegFL", 1.0), ("LegFR", -1.0)):
        lb = MeshBuilder(name, mats)
        # Smooth spherical shoulder cap nestled into torso so ZERO flat top ever shows!
        lb.add_sphere((0.0, 0.01, 0.0), (0.068, 0.078, 0.082), u_segs=12, v_segs=8, mat_idx=0)
        pts = [
            ((0.0,  0.03,  0.00), 0.046, 0.056),
            ((0.0, -0.04,  0.00), 0.066, 0.076),
            ((0.0, -0.15, -0.02), 0.054, 0.062),
            ((0.0, -0.27, -0.03), 0.044, 0.050),  # elbow
            ((0.0, -0.40, -0.01), 0.036, 0.040),
            ((0.0, -0.48,  0.01), 0.035, 0.042),  # wrist
        ]
        rings = [ellipse_ring(c, rx, rz, segs=12) for c, rx, rz in pts]
        lb.add_loft(rings, cap_start=True, cap_end=True, mat_idx=0)
        # Subtle recessed magma crack vein along foreleg
        lb.add_cylinder_between((side * 0.028, -0.08, 0.015), (side * 0.020, -0.36, 0.010), 0.008, 0.005, segs=6, mat_idx=3)
        # Sculpted paw resting flat at Y_local = -0.52
        lb.add_box((0.0, -0.495, 0.045), (0.086, 0.050, 0.118), bevel=0.018, bevel_segs=2, mat_idx=0)
        lb.add_sphere((0.0, -0.505, 0.045), (0.036, 0.014, 0.046), u_segs=8, v_segs=6, mat_idx=3)
        for ci in (-1, 0, 1):
            lb.add_cylinder_between((ci * 0.025, -0.502, 0.095), (ci * 0.029, -0.518, 0.145), 0.009, 0.002, segs=6, mat_idx=2)
        lb.build_object(pivot=(side * 0.155, -0.02, 0.27), parent=body_obj, uv_scale=2.5, auto_smooth_deg=65.0)

    # --- BACK LEGS: LegBL, LegBR (children of Body, hip at (±0.135, -0.01, -0.32) -> world Y = 0.53) ---
    for name, side in (("LegBL", 1.0), ("LegBR", -1.0)):
        lb = MeshBuilder(name, mats)
        # Smooth spherical hip/haunch cap nestled cleanly inside rear torso!
        lb.add_sphere((0.0, 0.01, 0.0), (0.072, 0.086, 0.096), u_segs=12, v_segs=8, mat_idx=0)
        pts = [
            ((0.0,  0.04,  0.00), 0.048, 0.060),
            ((0.0, -0.04,  0.00), 0.070, 0.088),
            ((0.0, -0.15,  0.02), 0.060, 0.076),  # knee forward
            ((0.0, -0.29, -0.08), 0.044, 0.054),  # sharp canine hock back
            ((0.0, -0.43, -0.03), 0.035, 0.040),
            ((0.0, -0.49,  0.00), 0.034, 0.040),
        ]
        rings = [ellipse_ring(c, rx, rz, segs=12) for c, rx, rz in pts]
        lb.add_loft(rings, cap_start=True, cap_end=True, mat_idx=0)
        # Subtle recessed magma crack along thigh
        lb.add_cylinder_between((side * 0.038, -0.06, 0.01), (side * 0.024, -0.28, -0.06), 0.008, 0.005, segs=6, mat_idx=3)
        # Paw resting flat at Y_local = -0.53
        lb.add_box((0.0, -0.505, 0.042), (0.084, 0.050, 0.115), bevel=0.018, bevel_segs=2, mat_idx=0)
        lb.add_sphere((0.0, -0.515, 0.042), (0.034, 0.014, 0.044), u_segs=8, v_segs=6, mat_idx=3)
        for ci in (-1, 0, 1):
            lb.add_cylinder_between((ci * 0.024, -0.512, 0.090), (ci * 0.028, -0.528, 0.138), 0.009, 0.002, segs=6, mat_idx=2)
        lb.build_object(pivot=(side * 0.135, -0.01, -0.32), parent=body_obj, uv_scale=2.5, auto_smooth_deg=65.0)

    # --- TAIL (child of Body, pivot at rump (0, 0.06, -0.42), total hound length ~1.47m) ---
    tailb = MeshBuilder("Tail", mats)
    tail_pts = [
        ((0.0,  0.00,  0.00), 0.038, 0.038),
        ((0.0,  0.05, -0.06), 0.030, 0.030),
        ((0.0,  0.10, -0.13), 0.022, 0.022),
        ((0.0,  0.09, -0.19), 0.014, 0.014),
        ((0.0,  0.05, -0.23), 0.007, 0.007),
    ]
    tail_rings = [vertical_ring_z(c, rx, ry, segs=10) for c, rx, ry in tail_pts]
    tailb.add_loft(tail_rings, cap_start=True, cap_end=True, mat_idx=0)
    # Barbed tail spines & glowing tip ember
    for tz, ty in ((-0.07, 0.065), (-0.14, 0.105), (-0.20, 0.090)):
        tailb.add_cylinder_between((0.0, ty, tz), (0.0, ty + 0.050, tz - 0.028), 0.010, 0.002, segs=5, mat_idx=2)
    tailb.add_sphere((0.0, 0.05, -0.23), 0.016, u_segs=8, v_segs=6, mat_idx=3)
    tailb.build_object(pivot=(0.0, 0.06, -0.42), parent=body_obj, uv_scale=3.0, auto_smooth_deg=65.0)

    export_glb("hellhound.glb")


# =============================================================================
# 3. BRUTE (~2.25m tall, broad terrifying Panzer-style armored zombie, facing +Z)
#    Nodes: Torso -> Head [Helmet [Visor]], ArmL, ArmR; LegL, LegR
# =============================================================================

def build_brute():
    clear_scene()
    m_armor = make_tex_mat("Mat_BruteArmor", "rusted_metal.jpg", roughness=0.40, metallic=0.84)
    m_iron = make_pbr_mat("Mat_BruteDarkIron", (0.10, 0.105, 0.115), roughness=0.36, metallic=0.90)
    m_coat = make_tex_mat("Mat_BruteUnderSuit", "zombie_coat.jpg", roughness=0.86, metallic=0.04)
    m_skin = make_tex_mat("Mat_BruteSkin", "zombie_skin.jpg", roughness=0.70, metallic=0.0)
    m_brass = make_pbr_mat("Mat_BruteBrass", (0.52, 0.38, 0.14), roughness=0.32, metallic=0.88)
    m_core = make_pbr_mat(
        "Mat_BruteCore",
        (1.0, 0.56, 0.06),
        roughness=0.18,
        emission=(1.0, 0.48, 0.03),
        emission_strength=3.8,
    )
    m_visor = make_pbr_mat(
        "Mat_BruteVisor",
        (0.05, 0.92, 1.0),
        roughness=0.10,
        emission=(0.0, 0.88, 1.0),
        emission_strength=4.2,
    )
    m_eye = make_pbr_mat(
        "Mat_BruteEye",
        (1.0, 0.25, 0.04),
        roughness=0.14,
        emission=(1.0, 0.22, 0.02),
        emission_strength=3.6,
    )
    mats = [m_armor, m_iron, m_coat, m_skin, m_brass, m_core, m_visor, m_eye]

    # --- TORSO (pivot at waist Y = 1.15) ---
    tb = MeshBuilder("Torso", mats)
    # Armored under-body bulk
    under_rings = [
        ellipse_ring((0, -0.16, 0.0), 0.28, 0.20, segs=16),
        ellipse_ring((0,  0.02, 0.0), 0.27, 0.19, segs=16),
        ellipse_ring((0,  0.26, 0.01), 0.34, 0.23, segs=16),
        ellipse_ring((0,  0.54, 0.01), 0.38, 0.24, segs=16),
        ellipse_ring((0,  0.66, 0.01), 0.22, 0.16, segs=16),
    ]
    tb.add_loft(under_rings, cap_start=True, cap_end=True, mat_idx=2)

    # Massive beveled riveted Panzer chest cuirass (front + back armor shells)
    tb.add_box((0.0, 0.36, 0.14), (0.64, 0.48, 0.24), bevel=0.042, bevel_segs=2, mat_idx=0)
    tb.add_box((0.0, 0.42, 0.22), (0.50, 0.30, 0.12), bevel=0.032, bevel_segs=2, mat_idx=0)
    # Abdominal layered steel plates & heavy iron hip tassets
    tb.add_box((0.0, 0.06, 0.15), (0.52, 0.16, 0.18), bevel=0.024, bevel_segs=2, mat_idx=1)
    for side in (-1, 1):
        tb.add_box((side * 0.23, -0.10, 0.12), (0.20, 0.24, 0.06), bevel=0.015, rot_euler=(-0.12, side * 0.28, 0), mat_idx=0)
    # Center codpiece armor plate
    tb.add_box((0.0, -0.12, 0.17), (0.18, 0.22, 0.07), bevel=0.018, rot_euler=(-0.10, 0, 0), mat_idx=1)

    # Glowing Amber Chest Reactor Core + Brass Bezel + Protective Iron Cage Bars!
    tb.add_torus((0.0, 0.38, 0.278), 0.115, 0.022, major_segs=20, minor_segs=8, axis="Z", mat_idx=4)
    tb.add_sphere((0.0, 0.38, 0.268), (0.098, 0.098, 0.042), u_segs=14, v_segs=10, mat_idx=5)
    for ang in (0.0, math.pi * 0.5):
        c, s = math.cos(ang), math.sin(ang)
        tb.add_cylinder_between(
            (-0.105 * c, 0.38 - 0.105 * s, 0.300),
            ( 0.105 * c, 0.38 + 0.105 * s, 0.300),
            0.012, 0.012, segs=6, mat_idx=1
        )

    # Heavy riveted armored collar gorget
    tb.add_torus((0.0, 0.64, 0.02), 0.185, 0.052, major_segs=18, minor_segs=8, axis="Y", mat_idx=1)

    # MASSIVE beveled layered Shoulder Pauldrons!
    for side in (-1, 1):
        tb.add_box((side * 0.45, 0.58, 0.00), (0.28, 0.24, 0.36), bevel=0.048, bevel_segs=2,
                   rot_euler=(0.0, 0.0, -side * 0.26), mat_idx=0)
        tb.add_box((side * 0.48, 0.64, 0.00), (0.22, 0.12, 0.30), bevel=0.028, bevel_segs=2,
                   rot_euler=(0.0, 0.0, -side * 0.32), mat_idx=1)
        # Rivet bolts along pauldron ridge
        for rz in (-0.10, 0.0, 0.10):
            tb.add_sphere((side * 0.54, 0.67, rz), 0.016, u_segs=8, v_segs=6, mat_idx=4)

    # Heavy Diesel/Panzer Back Power Pack + twin vertical exhaust pipes!
    tb.add_box((0.0, 0.36, -0.24), (0.48, 0.52, 0.22), bevel=0.036, bevel_segs=2, mat_idx=0)
    for side in (-1, 1):
        tb.add_cylinder_between((side * 0.16, 0.55, -0.26), (side * 0.18, 0.88, -0.29), 0.042, 0.036, segs=10, bevel_caps=0.006, mat_idx=1)
        tb.add_torus((side * 0.18, 0.86, -0.29), 0.044, 0.010, major_segs=12, minor_segs=6, axis="Y", mat_idx=4)
        # Glowing furnace slit on back pack
        tb.add_box((side * 0.12, 0.34, -0.355), (0.10, 0.22, 0.02), bevel=0.004, mat_idx=5)

    # Thick scarred neck stub inside gorget
    tb.add_cylinder_between((0.0, 0.58, 0.015), (0.0, 0.72, 0.020), 0.095, 0.088, segs=12, mat_idx=3)

    torso_obj = tb.build_object(pivot=(0.0, 1.15, 0.0), uv_scale=1.6, auto_smooth_deg=42.0)

    # --- HEAD (child of Torso, pivot at neck (0, 0.68, 0.02) -> world Y = 1.83) ---
    # Horrifying scarred undead brute head revealed when Helmet shatters!
    hb = MeshBuilder("Head", mats)
    hb.add_sphere((0.0, 0.175, 0.010), (0.125, 0.155, 0.138), u_segs=18, v_segs=14, mat_idx=3)
    hb.add_box((0.0, 0.065, 0.035), (0.145, 0.105, 0.130), bevel=0.028, bevel_segs=2, mat_idx=3)
    # Glowing enraged undead eyes under helmet
    for sx in (-0.052, 0.052):
        hb.add_sphere((sx, 0.195, 0.132), (0.022, 0.018, 0.018), u_segs=10, v_segs=8, mat_idx=7)
    # Industrial cybernetic forehead bolts
    for sx in (-0.075, 0.075):
        hb.add_cylinder_between((sx, 0.255, 0.085), (sx, 0.255, 0.128), 0.016, 0.016, segs=8, mat_idx=1)

    head_obj = hb.build_object(pivot=(0.0, 0.68, 0.02), parent=torso_obj, uv_scale=2.8, auto_smooth_deg=65.0)

    # --- HELMET (child of Head, pivot (0, 0, 0), detachable on headshots! Top reaches world Y = 2.25m!) ---
    hlb = MeshBuilder("Helmet", mats)
    # Heavy welded octagonal/domed Panzer diving-assault helmet (local Y: 0.02..0.42 -> world 1.85..2.25!)
    helm_rings = [
        ellipse_ring((0, 0.01, 0.015), 0.178, 0.192, segs=16),  # armored lower rim
        ellipse_ring((0, 0.12, 0.020), 0.186, 0.202, segs=16),  # cheek plates
        ellipse_ring((0, 0.25, 0.018), 0.184, 0.198, segs=16),  # visor band
        ellipse_ring((0, 0.34, 0.010), 0.152, 0.165, segs=16),  # dome shoulder
        ellipse_ring((0, 0.40, 0.005), 0.082, 0.092, segs=16),  # crown cap
    ]
    hlb.add_loft(helm_rings, cap_start=True, cap_end=True, mat_idx=0)
    # Heavy welded central steel mohawk crest up to local Y = 0.42 (world 2.25m!)
    hlb.add_box((0.0, 0.36, 0.01), (0.056, 0.115, 0.33), bevel=0.016, bevel_segs=1, mat_idx=1)
    # Armored brow overhang hood above visor
    hlb.add_box((0.0, 0.258, 0.175), (0.285, 0.058, 0.11), bevel=0.014, bevel_segs=1, rot_euler=(0.14, 0, 0), mat_idx=1)
    # Protective vertical iron grille struts mounted on Helmet across the glowing Visor
    for sx in (-0.068, 0.0, 0.068):
        hlb.add_box((sx, 0.198, 0.214), (0.016, 0.068, 0.014), bevel=0.003, mat_idx=1)
    # Respirator grille canister & cheek bolts
    hlb.add_box((0.0, 0.075, 0.195), (0.165, 0.095, 0.072), bevel=0.016, bevel_segs=1, mat_idx=1)
    for gx in (-0.045, 0.0, 0.045):
        hlb.add_box((gx, 0.075, 0.232), (0.018, 0.068, 0.012), bevel=0.002, mat_idx=4)
    for side in (-1, 1):
        hlb.add_cylinder_between((side * 0.175, 0.18, 0.01), (side * 0.215, 0.18, 0.01), 0.062, 0.054, segs=12, bevel_caps=0.008, mat_idx=1)
        hlb.add_sphere((side * 0.135, 0.11, 0.178), 0.016, u_segs=6, v_segs=5, mat_idx=4)

    helmet_obj = hlb.build_object(pivot=(0.0, 0.0, 0.0), parent=head_obj, uv_scale=2.2, auto_smooth_deg=40.0)

    # --- VISOR (child of Helmet, single-material glowing cyan visor slit!) ---
    vb = MeshBuilder("Visor", [m_visor])
    vb.add_box((0.0, 0.0, 0.0), (0.245, 0.058, 0.042), bevel=0.010, bevel_segs=1, mat_idx=0)
    vb.build_object(pivot=(0.0, 0.198, 0.192), parent=helmet_obj, uv_scale=1.0, auto_smooth_deg=35.0)

    # --- ARM L & ARM R (children of Torso, pivots at shoulders (±0.44, 0.52, 0.0) -> world Y=1.67) ---
    for name, side in (("ArmL", 1.0), ("ArmR", -1.0)):
        ab = MeshBuilder(name, mats)
        # Heavy armored bicep sleeve
        upper_rings = [
            ellipse_ring((0.0,  0.03, 0.00), 0.115, 0.120, segs=12),
            ellipse_ring((0.0, -0.18, 0.00), 0.106, 0.110, segs=12),
            ellipse_ring((0.0, -0.37, 0.01), 0.098, 0.102, segs=12),
        ]
        ab.add_loft(upper_rings, cap_start=True, cap_end=True, mat_idx=2)
        # Riveted steel upper arm guard + heavy elbow couter
        ab.add_box((side * 0.03, -0.18, 0.0), (0.20, 0.28, 0.22), bevel=0.032, bevel_segs=1, mat_idx=0)
        ab.add_sphere((0.0, -0.37, -0.02), (0.112, 0.108, 0.112), u_segs=10, v_segs=8, mat_idx=1)

        # Massive welded steel siege gauntlet forearm
        ab.add_box((0.0, -0.56, 0.028), (0.215, 0.34, 0.225), bevel=0.036, bevel_segs=1, rot_euler=(-0.10, 0, 0), mat_idx=0)
        # Brass hydraulic piston rod along outer forearm
        ab.add_cylinder_between((side * 0.115, -0.38, -0.01), (side * 0.118, -0.68, 0.03), 0.022, 0.018, segs=8, mat_idx=4)
        # Heavy armored fist + knuckle spikes
        ab.add_box((0.0, -0.77, 0.048), (0.175, 0.155, 0.185), bevel=0.030, bevel_segs=1, mat_idx=1)
        for ki in range(-1, 2):
            ab.add_sphere((ki * 0.048, -0.845, 0.075), 0.022, u_segs=6, v_segs=5, mat_idx=4)

        ab.build_object(pivot=(side * 0.44, 0.52, 0.0), parent=torso_obj, uv_scale=1.8, auto_smooth_deg=42.0)

    # --- LEG L & LEG R (root-level, pivots at hips (±0.18, 1.08, 0.0), stomping boots at Y = 0.0!) ---
    for name, side in (("LegL", 1.0), ("LegR", -1.0)):
        lb = MeshBuilder(name, mats)
        # Thick under-leg
        leg_rings = [
            ellipse_ring((0.0,  0.04, 0.00), 0.140, 0.148, segs=12),
            ellipse_ring((0.0, -0.24, 0.01), 0.128, 0.136, segs=12),
            ellipse_ring((0.0, -0.46, 0.01), 0.115, 0.122, segs=12),
            ellipse_ring((0.0, -0.84, 0.00), 0.112, 0.120, segs=12),
        ]
        lb.add_loft(leg_rings, cap_start=True, cap_end=True, mat_idx=2)
        # Riveted steel thigh plate
        lb.add_box((side * 0.02, -0.22, 0.03), (0.26, 0.36, 0.27), bevel=0.036, bevel_segs=1, mat_idx=0)
        # Heavy domed armored knee guard
        lb.add_box((0.0, -0.47, 0.115), (0.21, 0.18, 0.12), bevel=0.036, bevel_segs=1, mat_idx=1)
        # Welded Panzer steel shin greave
        lb.add_box((0.0, -0.74, 0.025), (0.245, 0.38, 0.255), bevel=0.034, bevel_segs=1, mat_idx=0)
        # Oversized stomping iron-shod Panzer boot (bottom strictly at Y_local = -1.08 -> world Y = 0.0!)
        lb.add_box((0.0, -0.985, 0.068), (0.245, 0.135, 0.340), bevel=0.032, bevel_segs=1, mat_idx=1)
        lb.add_box((0.0, -1.052, 0.060), (0.265, 0.056, 0.375), bevel=0.010, bevel_segs=1, mat_idx=0)
        # Brass ankle bolt accents
        lb.add_sphere((side * 0.132, -0.95, 0.02), 0.022, u_segs=6, v_segs=5, mat_idx=4)

        lb.build_object(pivot=(side * 0.18, 1.08, 0.0), uv_scale=1.8, auto_smooth_deg=42.0)

    export_glb("brute.glb")


# =============================================================================
# 4. PACK-A-PUNCH (~2.30m tall, ~1.50m wide, ~1.10m deep, facing +Z, base Y=0)
#    Named mesh: Faceplate (mapped with pap_faceplate.jpg 512x768!)
# =============================================================================

def build_pack_a_punch():
    clear_scene()
    m_iron = make_tex_mat("Mat_PaPCastIron", "rusted_metal.jpg", roughness=0.46, metallic=0.80)
    m_brass = make_pbr_mat("Mat_PaPBrass", (0.66, 0.48, 0.17), roughness=0.28, metallic=0.90)
    m_dark = make_pbr_mat("Mat_PaPChuteDark", (0.055, 0.060, 0.072), roughness=0.45, metallic=0.72)
    m_face = make_tex_mat("Mat_PaPFaceplate", "pap_faceplate.jpg", roughness=0.38, metallic=0.22, emit_strength=0.42)
    m_blue = make_pbr_mat(
        "Mat_PaPBlueGlow",
        (0.14, 0.58, 1.0),
        roughness=0.10,
        emission=(0.10, 0.52, 1.0),
        emission_strength=3.8,
    )
    m_amber = make_pbr_mat(
        "Mat_PaPAmberGlow",
        (1.0, 0.68, 0.22),
        roughness=0.14,
        emission=(1.0, 0.58, 0.14),
        emission_strength=3.2,
    )
    mats = [m_iron, m_brass, m_dark, m_face, m_blue, m_amber]

    cb = MeshBuilder("Cabinet", mats)

    # Heavy stepped cast-iron pedestal base (Y: 0.00..0.18, width 1.50, depth 1.10)
    cb.add_box((0.0, 0.055, 0.0), (1.50, 0.11, 1.10), bevel=0.022, bevel_segs=1, mat_idx=0)
    cb.add_box((0.0, 0.145, 0.0), (1.42, 0.07, 1.02), bevel=0.016, bevel_segs=1, mat_idx=1)

    # Lower cabinet body below intake chute (Y: 0.18..0.58)
    cb.add_box((0.0, 0.38, -0.02), (1.36, 0.40, 0.96), bevel=0.026, bevel_segs=1, mat_idx=0)
    # Lower front armored brass service doors & vent bars
    for side in (-1, 1):
        cb.add_box((side * 0.34, 0.37, 0.468), (0.46, 0.28, 0.032), bevel=0.008, mat_idx=1)
        cb.add_box((side * 0.34, 0.37, 0.482), (0.38, 0.20, 0.018), bevel=0.004, mat_idx=0)

    # --- RECESSED GLOWING INTAKE CHUTE BAY (Y: 0.58..0.94, centered on front +Z!) ---
    # Back block behind chute
    cb.add_box((0.0, 0.76, -0.22), (1.36, 0.36, 0.56), bevel=0.020, bevel_segs=1, mat_idx=0)
    # Left & right thick pillars flanking the chute opening (chute opening X: -0.44..+0.44)
    for side in (-1, 1):
        cb.add_box((side * 0.56, 0.76, 0.26), (0.24, 0.36, 0.44), bevel=0.018, bevel_segs=1, mat_idx=0)
        # Glowing vertical cobalt-blue plasma emitter rails inside chute walls
        cb.add_box((side * 0.432, 0.76, 0.24), (0.022, 0.28, 0.34), bevel=0.004, mat_idx=4)
    # Recessed dark chute bay floor, ceiling & glowing cobalt back energy core
    cb.add_box((0.0, 0.595, 0.26), (0.88, 0.035, 0.44), bevel=0.006, mat_idx=2)
    cb.add_box((0.0, 0.925, 0.26), (0.88, 0.035, 0.44), bevel=0.006, mat_idx=2)
    cb.add_box((0.0, 0.76, 0.068), (0.76, 0.26, 0.030), bevel=0.006, mat_idx=4)  # glowing intake portal back
    # Brass conveyor feed rollers inside chute + protruding brass intake lip tray!
    for rz in (0.18, 0.28, 0.38, 0.48):
        cb.add_cylinder_between((-0.41, 0.625, rz), (0.41, 0.625, rz), 0.022, 0.022, segs=8, mat_idx=1)
    cb.add_box((0.0, 0.59, 0.515), (0.94, 0.055, 0.14), bevel=0.014, bevel_segs=1, mat_idx=1)
    # Ornate brass frame around intake chute opening
    cb.add_box((0.0, 0.945, 0.485), (0.96, 0.048, 0.065), bevel=0.010, mat_idx=1)

    # --- UPPER MAIN CABINET HOUSING (Y: 0.94..1.98) ---
    cb.add_box((0.0, 1.46, -0.02), (1.36, 1.04, 0.96), bevel=0.032, bevel_segs=2, mat_idx=0)

    # Vertical antique brass corner pilasters & flanking glowing cobalt glass conduit tubes
    for side in (-1, 1):
        # Front & back vertical brass corner rails
        cb.add_box((side * 0.68, 1.08,  0.46), (0.072, 1.82, 0.072), bevel=0.016, bevel_segs=1, mat_idx=1)
        cb.add_box((side * 0.68, 1.08, -0.48), (0.072, 1.82, 0.072), bevel=0.016, bevel_segs=1, mat_idx=1)
        # Flanking glowing cobalt vertical plasma tubes beside Faceplate!
        cb.add_cylinder_between((side * 0.52, 1.04, 0.495), (side * 0.52, 1.90, 0.495), 0.032, 0.032, segs=10, mat_idx=4)
        for ty in (1.03, 1.47, 1.91):
            cb.add_cylinder_between((side * 0.52, ty - 0.032, 0.495), (side * 0.52, ty + 0.032, 0.495), 0.048, 0.048, segs=10, bevel_caps=0.006, mat_idx=1)

    # Ornate beveled brass bezel framing the 2:3 Faceplate (Faceplate is 0.72m x 1.08m centered at Y=1.50)
    cb.add_box((0.0, 1.50, 0.478), (0.80, 1.15, 0.046), bevel=0.014, bevel_segs=1, mat_idx=1)

    # --- ORNATE ARCHED TOP HEADER CROWN (Y: 1.96..2.14) ---
    arch_segs = 11
    arch_rings = []
    for k in range(2):
        z_a = -0.44 + k * 0.88
        ring = []
        for i in range(arch_segs):
            t = i / (arch_segs - 1)
            ang = math.pi * (1.0 - t)
            x = math.cos(ang) * 0.68
            y = 1.96 + math.sin(ang) * 0.20
            ring.append(Vector((x, y, z_a)))
        # Close bottom edge across base of arch
        ring.append(Vector((0.68, 1.94, z_a)))
        ring.append(Vector((-0.68, 1.94, z_a)))
        arch_rings.append(ring)
    cb.add_loft(arch_rings, cap_start=True, cap_end=True, mat_idx=0, smooth=True)
    # Brass arch trim ribs front & back
    for za in (-0.45, 0.45):
        for i in range(arch_segs - 1):
            a0 = math.pi * (1.0 - i / (arch_segs - 1))
            a1 = math.pi * (1.0 - (i + 1) / (arch_segs - 1))
            p0 = (math.cos(a0) * 0.69, 1.96 + math.sin(a0) * 0.21, za)
            p1 = (math.cos(a1) * 0.69, 1.96 + math.sin(a1) * 0.21, za)
            cb.add_cylinder_between(p0, p1, 0.026, 0.026, segs=8, mat_idx=1)

    # --- 5 GLOWING COBALT-BLUE GLASS VACUUM TUBES ON TOP ARCH (reaching Y = 2.30m!) ---
    tube_xs = (-0.46, -0.23, 0.0, 0.23, 0.46)
    for tx in tube_xs:
        base_y = 1.96 + math.sqrt(max(0.01, 1.0 - (tx / 0.68) ** 2)) * 0.19
        h_tube = 0.20 if abs(tx) < 0.05 else (0.18 if abs(tx) < 0.30 else 0.16)
        top_y = min(2.30, base_y + h_tube)
        # Stepped brass vacuum socket
        cb.add_cylinder_between((tx, base_y - 0.03, 0.06), (tx, base_y + 0.04, 0.06), 0.062, 0.052, segs=12, bevel_caps=0.006, mat_idx=1)
        # Glowing cobalt-blue glass envelope
        cb.add_cylinder_between((tx, base_y + 0.04, 0.06), (tx, top_y - 0.03, 0.06), 0.040, 0.038, segs=12, mat_idx=4)
        cb.add_sphere((tx, top_y - 0.03, 0.06), (0.038, 0.032, 0.038), u_segs=12, v_segs=8, mat_idx=4)
        # Warm glowing brass/amber cap ring
        cb.add_torus((tx, base_y + 0.095, 0.06), 0.046, 0.009, major_segs=14, minor_segs=6, axis="Y", mat_idx=5)

    # Overhead curved brass conduit linking tubes
    cb.add_cylinder_between((-0.46, 2.12, -0.14), (0.46, 2.12, -0.14), 0.024, 0.024, segs=10, mat_idx=1)
    for side in (-1, 1):
        cb.add_cylinder_between((side * 0.46, 1.95, -0.14), (side * 0.46, 2.12, -0.14), 0.024, 0.024, segs=10, mat_idx=1)

    # --- SIDE STEAMPUNK BRASS COGWHEELS & COPPER PIPES (both sides X = ±0.72!) ---
    for side in (-1, 1):
        sx = side * 0.715
        cb.add_gear((sx, 1.56,  0.04), outer_r=0.22, thickness=0.050, teeth=10, tooth_depth=0.034, axis="X", mat_idx=1)
        cb.add_gear((sx, 1.24, -0.18), outer_r=0.16, thickness=0.048, teeth=8,  tooth_depth=0.028, axis="X", mat_idx=1)
        cb.add_gear((sx, 1.26,  0.24), outer_r=0.13, thickness=0.046, teeth=8,  tooth_depth=0.025, axis="X", mat_idx=1)
        # Heavy copper boiler pipe running down rear side flank
        cb.add_cylinder_between((side * 0.71, 0.25, -0.34), (side * 0.71, 1.90, -0.34), 0.036, 0.036, segs=10, mat_idx=1)
        for py in (0.48, 1.05, 1.65):
            cb.add_torus((side * 0.71, py, -0.34), 0.046, 0.012, major_segs=10, minor_segs=6, axis="Y", mat_idx=0)

    cb.build_object(pivot=(0.0, 0.0, 0.0), uv_scale=1.1, auto_smooth_deg=40.0)

    # --- FACEPLATE (single-material THREE.Mesh, exact 2:3 ratio matching pap_faceplate.jpg 512x768, facing +Z!) ---
    fb = MeshBuilder("Faceplate", [m_face])
    # Width 0.72m, Height 1.08m (exact 2:3!), centered at (0, 1.50, 0.506)
    fb.add_planar_panel(center=(0.0, 1.50, 0.506), width=0.72, height=1.08, thickness=0.014, mat_idx=0, back_mat_idx=0)
    fb.build_object(pivot=(0.0, 0.0, 0.0), uv_scale=1.0, auto_smooth_deg=35.0)

    export_glb("pack_a_punch.glb")


# =============================================================================
# 5. MYSTERY BOX (~1.80m wide, ~0.78m tall, ~0.75m deep, facing +Z, base Y=0)
#    Nodes: Base, Lid (pivoted along back top edge!)
# =============================================================================

def _apply_mystery_wood_uvs(builder: MeshBuilder, x_range, y_range, z_range):
    """Map horizontal wood planks + vertical straps + golden runes cleanly on box faces."""
    xmin, xmax = x_range
    ymin, ymax = y_range
    zmin, zmax = z_range
    dx = max(xmax - xmin, 1e-4)
    dy = max(ymax - ymin, 1e-4)
    dz = max(zmax - zmin, 1e-4)
    builder.bm.faces.ensure_lookup_table()
    for f in builder.bm.faces:
        if f.material_index != 0:
            continue
        n = f.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for loop in f.loops:
            co = loop.vert.co
            if az >= ax and az >= ay:
                # Front / back: U spans width (so straps sit at ~17% & 83% of length!), V spans height
                u = (co.x - xmin) / dx
                v = (co.y - ymin) / dy
            elif ay >= ax and ay >= az:
                # Top / bottom: U spans width, V spans depth
                u = (co.x - xmin) / dx
                v = (co.z - zmin) / dz
            else:
                # Left / right end panels
                u = (co.z - zmin) / dz
                v = (co.y - ymin) / dy
            loop[builder.uv_layer].uv = (u, v)
        builder.custom_uv_faces.add(f)


def build_mystery_box():
    clear_scene()
    m_wood = make_tex_mat("Mat_BoxWood", "mystery_box_wood.jpg", roughness=0.76, metallic=0.05)
    m_iron = make_tex_mat("Mat_BoxIron", "rusted_metal.jpg", roughness=0.46, metallic=0.84)
    m_brass = make_pbr_mat("Mat_BoxBrass", (0.64, 0.46, 0.16), roughness=0.30, metallic=0.90)
    m_gold = make_pbr_mat(
        "Mat_BoxGoldGlow",
        (1.0, 0.84, 0.28),
        roughness=0.30,
        emission=(1.0, 0.74, 0.14),
        emission_strength=3.0,
    )
    m_lining = make_pbr_mat("Mat_BoxLining", (0.14, 0.045, 0.032), roughness=0.88)
    mats = [m_wood, m_iron, m_brass, m_gold, m_lining]

    W, D = 1.68, 0.68
    BASE_H = 0.57  # Hinge height! Lid rises 0.195m above -> total ~0.775m!

    # --- BASE (open-top hollow footlocker, feet at Y = 0.0!) ---
    bb = MeshBuilder("Base", mats)
    wall_t = 0.072
    foot_h = 0.045

    # 4 heavy iron skid corner feet (bottom strictly at Y = 0.0!)
    for sx in (-1, 1):
        for sz in (-1, 1):
            bb.add_box((sx * (W * 0.5 - 0.11), foot_h * 0.5, sz * (D * 0.5 - 0.08)), (0.20, foot_h, 0.16), bevel=0.008, mat_idx=1)

    # Floor slab of chest
    bb.add_box((0.0, foot_h + 0.045, 0.0), (W, 0.09, D), bevel=0.010, mat_idx=0)
    # Front & Back wooden plank walls (Y: foot_h..BASE_H)
    wall_h = BASE_H - foot_h
    wall_cy = foot_h + wall_h * 0.5
    bb.add_box((0.0, wall_cy,  D * 0.5 - wall_t * 0.5), (W, wall_h, wall_t), bevel=0.012, bevel_segs=1, mat_idx=0)
    bb.add_box((0.0, wall_cy, -D * 0.5 + wall_t * 0.5), (W, wall_h, wall_t), bevel=0.012, bevel_segs=1, mat_idx=0)
    # Left & Right wooden plank walls
    bb.add_box((-W * 0.5 + wall_t * 0.5, wall_cy, 0.0), (wall_t, wall_h, D - wall_t * 1.6), bevel=0.012, bevel_segs=1, mat_idx=0)
    bb.add_box(( W * 0.5 - wall_t * 0.5, wall_cy, 0.0), (wall_t, wall_h, D - wall_t * 1.6), bevel=0.012, bevel_segs=1, mat_idx=0)

    # Apply aligned horizontal-plank + rune UV mapping on wood faces BEFORE adding iron trims
    _apply_mystery_wood_uvs(bb, (-W * 0.5, W * 0.5), (foot_h, BASE_H), (-D * 0.5, D * 0.5))

    # Recessed dark crimson inner lining rim + BLAZING GOLDEN INTERIOR BED!
    bb.add_box((0.0, 0.22, 0.0), (W - wall_t * 2.1, 0.06, D - wall_t * 2.1), bevel=0.010, mat_idx=3)
    # Recessed decorative wooden slats framing golden glow bed
    for sz in (-1, 1):
        bb.add_box((0.0, 0.26, sz * (D * 0.5 - wall_t - 0.02)), (W - wall_t * 2.05, 0.04, 0.04), bevel=0.005, mat_idx=4)

    # Heavy riveted L-shaped iron corner brackets (all 4 corners, top & bottom)
    for sx in (-1, 1):
        for sz in (-1, 1):
            cx = sx * (W * 0.5 - 0.01)
            cz = sz * (D * 0.5 - 0.01)
            # Vertical iron corner angle strip
            bb.add_box((cx, wall_cy, cz), (0.065, wall_h + 0.015, 0.065), bevel=0.008, mat_idx=1)
            # Corner top & bottom gusset caps + brass rivets
            for cy in (foot_h + 0.04, BASE_H - 0.04):
                bb.add_box((sx * (W * 0.5 - 0.075), cy, sz * (D * 0.5 + 0.005)), (0.14, 0.075, 0.020), bevel=0.004, mat_idx=1)
                bb.add_sphere((sx * (W * 0.5 - 0.105), cy, sz * (D * 0.5 + 0.018)), 0.011, u_segs=6, v_segs=4, mat_idx=2)

    # 2 Heavy riveted vertical iron strapping bands aligned with mystery_box_wood.jpg straps (at ±33% width)
    for sx in (-1, 1):
        bx = sx * (W * 0.33)
        for sz in (-1, 1):
            bb.add_box((bx, wall_cy, sz * (D * 0.5 + 0.006)), (0.088, wall_h + 0.01, 0.018), bevel=0.004, mat_idx=1)
            for ry in (0.14, 0.31, 0.48):
                bb.add_sphere((bx, ry, sz * (D * 0.5 + 0.018)), 0.010, u_segs=6, v_segs=4, mat_idx=2)

    # Upper iron rim collar around chest opening
    bb.add_box((0.0, BASE_H - 0.016,  D * 0.5 + 0.004), (W + 0.03, 0.040, 0.022), bevel=0.005, mat_idx=1)
    bb.add_box((0.0, BASE_H - 0.016, -D * 0.5 - 0.004), (W + 0.03, 0.040, 0.022), bevel=0.005, mat_idx=1)

    # Heavy forged iron carry handles on LEFT & RIGHT sides (overall X spans ~±0.90!)
    for side in (-1, 1):
        hx = side * (W * 0.5 + 0.008)
        # Mounting plate + 4 rivets
        bb.add_box((hx, 0.34, 0.0), (0.022, 0.14, 0.24), bevel=0.005, mat_idx=1)
        for rz in (-0.085, 0.085):
            bb.add_sphere((hx + side * 0.014, 0.375, rz), 0.010, u_segs=6, v_segs=4, mat_idx=2)
            bb.add_sphere((hx + side * 0.014, 0.305, rz), 0.010, u_segs=6, v_segs=4, mat_idx=2)
        # Pivot lugs + hanging U-bail iron handle
        for rz in (-0.075, 0.075):
            bb.add_box((hx + side * 0.025, 0.36, rz), (0.042, 0.032, 0.026), bevel=0.005, mat_idx=1)
            bb.add_cylinder_between((hx + side * 0.036, 0.36, rz), (hx + side * 0.046, 0.24, rz), 0.014, 0.014, segs=8, mat_idx=1)
        bb.add_cylinder_between((hx + side * 0.046, 0.24, -0.078), (hx + side * 0.046, 0.24, 0.078), 0.016, 0.016, segs=8, mat_idx=1)

    # Ornate brass front lock plate & keyhole escutcheon
    bb.add_box((0.0, 0.445, D * 0.5 + 0.014), (0.19, 0.17, 0.024), bevel=0.007, bevel_segs=1, mat_idx=2)
    bb.add_box((0.0, 0.435, D * 0.5 + 0.028), (0.032, 0.056, 0.012), bevel=0.003, mat_idx=4)  # keyhole dark
    bb.add_sphere((0.0, 0.458, D * 0.5 + 0.028), 0.016, u_segs=6, v_segs=5, mat_idx=4)
    for rx in (-0.070, 0.070):
        for ry in (0.385, 0.505):
            bb.add_sphere((rx, ry, D * 0.5 + 0.028), 0.009, u_segs=6, v_segs=4, mat_idx=1)

    # 3 Rear hinge knuckles along the back top edge (Z = -D/2, Y = BASE_H)
    for hx in (-0.54, 0.0, 0.54):
        bb.add_cylinder_between((hx - 0.055, BASE_H, -D * 0.5 - 0.012), (hx + 0.055, BASE_H, -D * 0.5 - 0.012), 0.022, 0.022, segs=10, mat_idx=1)

    bb.build_object(pivot=(0.0, 0.0, 0.0), uv_scale=1.5, auto_smooth_deg=40.0)

    # --- LID (pivoted EXACTLY along back top edge at (0, BASE_H=0.57, -D/2=-0.34)!) ---
    lb = MeshBuilder("Lid", mats)
    lid_w = W + 0.03
    lid_d = D + 0.022
    lid_h = 0.195

    # Gently vaulted/beveled plank lid lofted along X (-lid_w/2 to +lid_w/2)
    arch_prof = [
        (0.00, 0.00),
        (0.00, 0.115),
        (0.09, 0.178),
        (lid_d * 0.5, lid_h),
        (lid_d - 0.09, 0.178),
        (lid_d, 0.115),
        (lid_d, 0.00),
    ]
    lid_rings = []
    for x_pos in (-lid_w * 0.5, -lid_w * 0.48, lid_w * 0.48, lid_w * 0.5):
        inset = 0.012 if abs(x_pos) > lid_w * 0.49 else 0.0
        ring = [Vector((x_pos, max(0.0, y - inset), z)) for z, y in arch_prof]
        lid_rings.append(ring)
    lb.add_loft(lid_rings, cap_start=True, cap_end=True, mat_idx=0, smooth=False)

    # Map mystery_box_wood.jpg cleanly across Lid top & sides!
    _apply_mystery_wood_uvs(lb, (-lid_w * 0.5, lid_w * 0.5), (0.0, lid_h), (0.0, lid_d))

    # Glowing golden-tinted underside plaque inside the Lid
    lb.add_box((0.0, 0.006, lid_d * 0.5), (W - 0.18, 0.016, D - 0.16), bevel=0.004, mat_idx=3)

    # Arched iron strapping bands over the lid (matching Base straps at ±33% width + end caps!)
    for sx in (-1, 1):
        for bx, bw in ((sx * (W * 0.33), 0.092), (sx * (lid_w * 0.5 - 0.028), 0.068)):
            for i in range(len(arch_prof) - 1):
                z0, y0 = arch_prof[i]
                z1, y1 = arch_prof[i + 1]
                mid_z = (z0 + z1) * 0.5
                mid_y = (y0 + y1) * 0.5 + 0.008
                seg_len = math.hypot(z1 - z0, y1 - y0) + 0.012
                ang = math.atan2(y1 - y0, z1 - z0)
                lb.add_box((bx, mid_y, mid_z), (bw, 0.020, seg_len), bevel=0.004, rot_euler=(-ang, 0, 0), mat_idx=1)

    # Front overhanging iron trim lip & brass lock hasp clasp dropping onto Base lock plate!
    lb.add_box((0.0, 0.032, lid_d + 0.005), (lid_w + 0.01, 0.056, 0.024), bevel=0.006, mat_idx=1)
    # Brass clasp hasp
    lb.add_box((0.0, -0.025, lid_d + 0.022), (0.072, 0.155, 0.022), bevel=0.006, mat_idx=2)
    lb.add_sphere((0.0, -0.082, lid_d + 0.032), 0.016, u_segs=8, v_segs=6, mat_idx=2)

    lb.build_object(pivot=(0.0, BASE_H, -D * 0.5), uv_scale=1.5, auto_smooth_deg=38.0)

    export_glb("mystery_box.glb")


# =============================================================================
# 6. PERK MACHINE (~2.25m tall, ~0.95m wide, ~0.78m deep, facing +Z, base Y=0)
#    Nodes: Body, MarqueePanel (exact 0..1 planar UVs, 2:3 ratio for Perk posters!)
# =============================================================================

def build_perk_machine():
    clear_scene()
    m_enamel = make_pbr_mat(
        "Mat_PerkBody",
        (0.26, 0.28, 0.30),
        metallic=0.32,
        roughness=0.34,
        coat=0.45,
        coat_roughness=0.14,
    )
    m_chrome = make_pbr_mat("Mat_PerkChrome", (0.86, 0.88, 0.91), metallic=0.96, roughness=0.14)
    m_dark = make_pbr_mat("Mat_PerkDarkSteel", (0.085, 0.090, 0.100), metallic=0.72, roughness=0.50)
    m_marquee = make_pbr_mat(
        "Mat_PerkMarquee",
        (0.95, 0.92, 0.86),
        metallic=0.05,
        roughness=0.30,
        emission=(0.24, 0.24, 0.24),
        emission_strength=0.40,
    )
    m_glow = make_pbr_mat(
        "Mat_PerkBeaconGlow",
        (1.0, 0.95, 0.82),
        roughness=0.18,
        emission=(1.0, 0.90, 0.72),
        emission_strength=1.8,
    )
    mats = [m_enamel, m_chrome, m_dark, m_marquee, m_glow]

    W, D = 0.95, 0.78
    bb = MeshBuilder("Body", mats)

    # --- Base plinth & 4 rubberized leveling feet (Y: 0.00..0.10) ---
    for sx in (-1, 1):
        for sz in (-1, 1):
            bb.add_cylinder_between(
                (sx * 0.38, 0.00, sz * 0.30),
                (sx * 0.38, 0.05, sz * 0.30),
                0.048, 0.042, segs=12, mat_idx=2,
            )
    bb.add_box((0.0, 0.085, 0.0), (W - 0.04, 0.09, D - 0.04), bevel=0.014, mat_idx=2)

    # --- Main 1950s Rounded-Corner Cabinet Shell (Y: 0.12..1.90) ---
    # Build true rounded-rectangle cross-section lofted vertically + curving into rounded top dome canopy!
    def rounded_rect_ring(y_val, half_w, half_d, rad, segs_per_corner=4):
        pts = []
        r = min(rad, half_w * 0.45, half_d * 0.45)
        corners = [
            ( half_w - r,  half_d - r, 0.0),
            (-half_w + r,  half_d - r, math.pi * 0.5),
            (-half_w + r, -half_d + r, math.pi),
            ( half_w - r, -half_d + r, math.pi * 1.5),
        ]
        for cx, cz, start_a in corners:
            for k in range(segs_per_corner):
                a = start_a + (math.pi * 0.5) * (k / segs_per_corner)
                pts.append(Vector((cx + math.cos(a) * r, y_val, cz + math.sin(a) * r)))
        return pts

    # Loft body + iconic smooth 1950s curved upper dome canopy up to Y = 2.25m!
    hw0, hd0 = W * 0.5, D * 0.5
    dome_levels = [
        (0.12, hw0,        hd0,        0.10),
        (0.24, hw0,        hd0,        0.10),
        (1.84, hw0,        hd0,        0.10),
        (1.94, hw0 * 0.985, hd0 * 0.97, 0.11),
        (2.04, hw0 * 0.935, hd0 * 0.90, 0.12),
        (2.13, hw0 * 0.835, hd0 * 0.78, 0.12),
        (2.20, hw0 * 0.670, hd0 * 0.60, 0.10),
        (2.24, hw0 * 0.420, hd0 * 0.36, 0.06),
        (2.25, hw0 * 0.160, hd0 * 0.14, 0.03),
    ]
    cab_rings = [rounded_rect_ring(y, hw, hd, r, segs_per_corner=4) for y, hw, hd, r in dome_levels]
    bb.add_loft(cab_rings, cap_start=True, cap_end=True, mat_idx=0, smooth=True)

    # --- Chrome 1950s Trim Strips, Speed Ribs & Dome Header Light ---
    # Mid-belt chrome wrap molding
    bb.add_box((0.0, 0.78, 0.01), (W + 0.025, 0.042, D + 0.022), bevel=0.014, bevel_segs=2, mat_idx=1)
    # Upper crown chrome band right below dome
    bb.add_box((0.0, 1.88, 0.01), (W + 0.022, 0.036, D + 0.020), bevel=0.012, bevel_segs=2, mat_idx=1)
    # Iconic 3 vertical chrome speed-fins arching across front of dome canopy
    for sx in (-0.22, 0.0, 0.22):
        bb.add_box((sx, 2.04, 0.335), (0.026, 0.16, 0.065), bevel=0.008, rot_euler=(-0.55, 0, 0), mat_idx=1)
    # Illuminated warm top dome canopy header strip (curved brow beacon!)
    bb.add_box((0.0, 1.98, 0.358), (0.58, 0.072, 0.045), bevel=0.014, rot_euler=(-0.38, 0, 0), mat_idx=4)
    bb.add_box((0.0, 1.98, 0.348), (0.63, 0.102, 0.038), bevel=0.014, rot_euler=(-0.38, 0, 0), mat_idx=1)

    # --- Raised Chrome Bezel Framing MarqueePanel (Y: 0.84..1.86, exact 2:3!) ---
    # MarqueePanel will be 0.66m wide x 0.99m tall centered at (0, 1.35, 0.404)
    bb.add_box((0.0, 1.35, 0.388), (0.73, 1.06, 0.036), bevel=0.014, bevel_segs=2, mat_idx=1)

    # --- Recessed Lower Bottle Delivery Chute (Y: 0.24..0.64, on front +Z!) ---
    # Heavy chrome chute surround frame protruding cleanly on front
    bb.add_box((-0.26, 0.44, 0.392), (0.055, 0.42, 0.055), bevel=0.012, mat_idx=1)
    bb.add_box(( 0.26, 0.44, 0.392), (0.055, 0.42, 0.055), bevel=0.012, mat_idx=1)
    bb.add_box(( 0.00, 0.63, 0.392), (0.56,  0.052, 0.055), bevel=0.012, mat_idx=1)
    bb.add_box(( 0.00, 0.25, 0.405), (0.56,  0.055, 0.095), bevel=0.014, mat_idx=1)  # catch tray lip
    # Dark recessed interior cavity + hinged angled chrome flap door + glowing chute header
    bb.add_box((0.0, 0.44, 0.382), (0.46, 0.34, 0.025), bevel=0.004, mat_idx=2)
    bb.add_box((0.0, 0.48, 0.396), (0.42, 0.22, 0.018), bevel=0.006, rot_euler=(-0.18, 0, 0), mat_idx=1)
    bb.add_box((0.0, 0.59, 0.398), (0.38, 0.024, 0.016), bevel=0.003, mat_idx=4)

    # --- Chrome Coin Mechanism, Slot & Pull Crank Handle (right flank of lower front!) ---
    bb.add_box((0.365, 0.54, 0.398), (0.125, 0.28, 0.032), bevel=0.009, mat_idx=1)
    bb.add_box((0.365, 0.62, 0.415), (0.016, 0.042, 0.012), bevel=0.002, mat_idx=2)  # vertical coin slot
    # Chrome crank handle & red/chrome cap
    bb.add_cylinder_between((0.365, 0.51, 0.412), (0.365, 0.51, 0.455), 0.020, 0.018, segs=10, mat_idx=1)
    bb.add_box((0.365, 0.46, 0.450), (0.028, 0.11, 0.022), bevel=0.006, mat_idx=1)
    # Coin return cup
    bb.add_box((0.365, 0.36, 0.398), (0.088, 0.072, 0.038), bevel=0.008, mat_idx=2)

    # --- Side Cooling Louver Vents (both left & right sides X = ±0.475) ---
    for side in (-1, 1):
        bb.add_box((side * (W * 0.5 + 0.004), 0.45, -0.02), (0.016, 0.52, 0.48), bevel=0.005, mat_idx=2)
        for vi in range(7):
            vy = 0.24 + vi * 0.068
            bb.add_box((side * (W * 0.5 + 0.014), vy, -0.02), (0.022, 0.026, 0.42), bevel=0.004,
                       rot_euler=(0, 0, side * 0.38), mat_idx=0)
        # Side vertical chrome trim spear
        bb.add_box((side * (W * 0.5 + 0.008), 1.34, 0.12), (0.022, 1.02, 0.036), bevel=0.008, mat_idx=1)

    # --- Rear Condenser Cooling Coils (back -Z) ---
    for ci in range(5):
        cy = 0.35 + ci * 0.28
        bb.add_cylinder_between((-0.34, cy, -D * 0.5 - 0.018), (0.34, cy, -D * 0.5 - 0.018), 0.016, 0.016, segs=8, mat_idx=2)

    bb.build_object(pivot=(0.0, 0.0, 0.0), uv_scale=1.2, auto_smooth_deg=42.0)

    # --- MARQUEEPANEL (single-material THREE.Mesh, exact 0..1 planar UVs, 2:3 ratio!) ---
    mb = MeshBuilder("MarqueePanel", [m_marquee])
    # Width 0.66m, Height 0.99m (exact 2:3 matching all 5 512x768 Nano Banana perk posters!)
    mb.add_planar_panel(center=(0.0, 1.35, 0.408), width=0.66, height=0.99, thickness=0.010, mat_idx=0, back_mat_idx=0)
    mb.build_object(pivot=(0.0, 0.0, 0.0), uv_scale=1.0, auto_smooth_deg=35.0)

    export_glb("perk_machine.glb")


# =============================================================================
# 7. TEDDY BEAR (~0.42m tall, facing +Z, creepy stitched Mystery Box Teddy!)
# =============================================================================

def build_teddy_bear():
    clear_scene()
    m_felt = make_pbr_mat("Mat_TeddyFelt", (0.30, 0.185, 0.105), roughness=0.92, sheen=0.45)
    m_patch = make_pbr_mat("Mat_TeddyPatch", (0.50, 0.37, 0.23), roughness=0.90, sheen=0.35)
    m_dark = make_pbr_mat("Mat_TeddyDarkFelt", (0.18, 0.11, 0.065), roughness=0.92)
    m_button = make_pbr_mat("Mat_TeddyButton", (0.035, 0.030, 0.032), roughness=0.18, metallic=0.08)
    m_thread = make_pbr_mat("Mat_TeddyThread", (0.82, 0.76, 0.66), roughness=0.84)
    m_bow = make_pbr_mat("Mat_TeddyBowTie", (0.52, 0.055, 0.048), roughness=0.82, sheen=0.30)
    mats = [m_felt, m_patch, m_dark, m_button, m_thread, m_bow]

    # --- PLUMP SEATED TORSO + STITCHED PATCHES + LIMBS (Y: 0.00..0.24) ---
    tb = MeshBuilder("TeddyBody", mats)
    # Plump pear-shaped stuffed torso (bottom sits cleanly at Y = 0.00!)
    torso_spec = [
        (0.000, 0.088, 0.082),
        (0.035, 0.112, 0.106),
        (0.095, 0.116, 0.110),
        (0.165, 0.098, 0.092),
        (0.220, 0.068, 0.064),
    ]
    tb.add_loft([ellipse_ring((0, y, 0), rx, rz, segs=16) for y, rx, rz in torso_spec], cap_start=True, cap_end=True, mat_idx=0)
    # Lighter tan oval belly patch
    tb.add_sphere((0.0, 0.105, 0.086), (0.068, 0.072, 0.036), u_segs=14, v_segs=10, mat_idx=1)
    # Creepy ragged center stitch seam across belly
    for si in range(5):
        sy = 0.062 + si * 0.022
        tb.add_cylinder_between((-0.014, sy, 0.120), (0.014, sy + 0.004, 0.120), 0.0032, 0.0032, segs=5, mat_idx=4)
    # Square cloth patch on left belly flank with cross stitches
    tb.add_box((0.072, 0.088, 0.078), (0.042, 0.044, 0.012), bevel=0.003, rot_euler=(0.08, 0.65, 0.14), mat_idx=2)

    # Seated outstretched chubby stuffed legs + forward-facing tan paw pads (bottom at Y = 0.0!)
    for side in (-1, 1):
        tb.add_cylinder_between(
            (side * 0.068, 0.058, 0.025),
            (side * 0.102, 0.048, 0.145),
            0.052, 0.046, segs=12, mat_idx=0,
        )
        tb.add_sphere((side * 0.105, 0.048, 0.148), (0.048, 0.048, 0.036), u_segs=12, v_segs=10, mat_idx=0)
        # Lighter tan paw sole facing forward (+Z)
        tb.add_sphere((side * 0.108, 0.048, 0.174), (0.034, 0.036, 0.014), u_segs=10, v_segs=8, mat_idx=1)

    # Stubby outstretched stuffed arms reaching slightly forward & outward
    for side in (-1, 1):
        tb.add_cylinder_between(
            (side * 0.082, 0.185, 0.010),
            (side * 0.152, 0.132, 0.075),
            0.042, 0.035, segs=12, mat_idx=0,
        )
        tb.add_sphere((side * 0.156, 0.128, 0.080), (0.038, 0.036, 0.038), u_segs=10, v_segs=8, mat_idx=0)
        tb.add_sphere((side * 0.154, 0.122, 0.104), (0.022, 0.022, 0.014), u_segs=8, v_segs=6, mat_idx=1)

    # Little round tail nub at back
    tb.add_sphere((0.0, 0.055, -0.105), 0.032, u_segs=10, v_segs=8, mat_idx=0)

    # Crooked tattered crimson Bow Tie tucked under chin!
    tb.add_sphere((0.0, 0.218, 0.074), (0.020, 0.018, 0.016), u_segs=8, v_segs=6, mat_idx=5)
    tb.add_box((-0.038, 0.222, 0.074), (0.058, 0.038, 0.016), bevel=0.006, rot_euler=(0.0, 0.18,  0.22), mat_idx=5)
    tb.add_box(( 0.038, 0.212, 0.074), (0.058, 0.038, 0.016), bevel=0.006, rot_euler=(0.0, -0.18, 0.12), mat_idx=5)

    tb.build_object(pivot=(0.0, 0.0, 0.0), uv_scale=3.0, auto_smooth_deg=70.0)

    # --- CREEPY STITCHED ROUND HEAD (tilted slightly for eerie vibe, top ~0.42m!) ---
    hb = MeshBuilder("TeddyHead", mats)
    # Oversized round stuffed cranium (centered at local Y = 0.095 -> world 0.315, top ~0.405 + ears ~0.425)
    hb.add_sphere((0.0, 0.095, 0.005), (0.102, 0.094, 0.098), u_segs=18, v_segs=14, mat_idx=0)

    # Rounded tan stitched muzzle + glossy black button nose
    hb.add_sphere((0.0, 0.070, 0.088), (0.048, 0.038, 0.038), u_segs=14, v_segs=10, mat_idx=1)
    hb.add_sphere((0.0, 0.086, 0.122), (0.020, 0.015, 0.015), u_segs=10, v_segs=8, mat_idx=3)
    # Sewn crooked grin mouth stitches
    hb.add_cylinder_between((0.0, 0.080, 0.124), (0.0, 0.054, 0.122), 0.003, 0.003, segs=5, mat_idx=3)
    hb.add_cylinder_between((-0.024, 0.058, 0.116), (0.0, 0.052, 0.123), 0.0032, 0.0032, segs=5, mat_idx=3)
    hb.add_cylinder_between((0.0, 0.052, 0.123), (0.026, 0.062, 0.115), 0.0032, 0.0032, segs=5, mat_idx=3)

    # Forehead scar stitch line
    for si in range(4):
        sx = -0.028 + si * 0.018
        sy = 0.148 + si * 0.006
        hb.add_cylinder_between((sx - 0.004, sy - 0.009, 0.076), (sx + 0.004, sy + 0.009, 0.072), 0.0028, 0.0028, segs=5, mat_idx=4)

    # Iconic creepy round BUTTON X EYES!
    for side in (-1, 1):
        ex, ey, ez = side * 0.044, 0.112, 0.088
        # Slightly oversized black button disc
        hb.add_cylinder_between((ex, ey, ez - 0.006), (ex + side * 0.005, ey, ez + 0.010), 0.022, 0.021, segs=14, bevel_caps=0.004, mat_idx=3)
        # Raised pale sewing-thread "X" stitched right through button holes!
        r_x = 0.011
        hb.add_cylinder_between((ex - r_x + side * 0.003, ey - r_x, ez + 0.012), (ex + r_x + side * 0.005, ey + r_x, ez + 0.012), 0.0032, 0.0032, segs=5, mat_idx=4)
        hb.add_cylinder_between((ex - r_x + side * 0.003, ey + r_x, ez + 0.012), (ex + r_x + side * 0.005, ey - r_x, ez + 0.012), 0.0032, 0.0032, segs=5, mat_idx=4)

    # Twin cupped stuffed round ears (one slightly drooped/cocked for uncanny charm!)
    for side, dy, rot_z in ((1.0, 0.172, -0.25), (-1.0, 0.162, 0.45)):
        hb.add_sphere((side * 0.086, dy, -0.004), (0.036, 0.036, 0.018), u_segs=12, v_segs=10, rot_euler=(0, 0, rot_z), mat_idx=0)
        hb.add_sphere((side * 0.086, dy,  0.008), (0.022, 0.022, 0.010), u_segs=10, v_segs=8, rot_euler=(0, 0, rot_z), mat_idx=2)

    hb.build_object(pivot=(0.0, 0.220, 0.005), uv_scale=3.0, auto_smooth_deg=70.0)

    export_glb("teddy_bear.glb")


# =============================================================================
# 8. TESLA CORE (~4.40m tall, ~1.80m diameter, Generator Hall column, base Y=0)
#    Nodes: BasePedestal, Buttresses, CentralCore, TorusCrown
# =============================================================================

def build_tesla_core():
    clear_scene()
    m_iron = make_tex_mat("Mat_TeslaIron", "rusted_metal.jpg", roughness=0.45, metallic=0.82)
    m_steel = make_pbr_mat("Mat_TeslaSteel", (0.14, 0.155, 0.175), roughness=0.36, metallic=0.88)
    m_copper = make_pbr_mat("Mat_TeslaCopper", (0.78, 0.38, 0.15), roughness=0.24, metallic=0.94)
    m_ceramic = make_pbr_mat(
        "Mat_TeslaCeramic",
        (0.80, 0.77, 0.70),
        roughness=0.18,
        metallic=0.0,
        coat=0.65,
        coat_roughness=0.10,
    )
    m_cyan = make_pbr_mat(
        "Mat_TeslaCyanGlow",
        (0.14, 0.90, 1.0),
        roughness=0.10,
        emission=(0.06, 0.86, 1.0),
        emission_strength=3.8,
    )
    mats = [m_iron, m_steel, m_copper, m_ceramic, m_cyan]

    # --- 1. HEAVY OCTAGONAL RIVETED IRON BASE PEDESTAL (Y: 0.00..0.76, diam ~1.80m!) ---
    pb = MeshBuilder("BasePedestal", mats)
    oct_tiers = [
        (0.00, 0.90),
        (0.24, 0.88),
        (0.32, 0.80),
        (0.58, 0.76),
        (0.68, 0.64),
        (0.76, 0.56),
    ]
    pb.add_loft([ellipse_ring((0, y, 0), r, r, segs=8) for y, r in oct_tiers], cap_start=True, cap_end=True, mat_idx=0, smooth=False)

    # Rivet bolts & heavy bolted inspection plates around the 8 octagonal faces
    for i in range(8):
        ang = (i + 0.5) * (2.0 * math.pi / 8.0)
        ca, sa = math.cos(ang), math.sin(ang)
        # Inspection hatch plate on alternating faces
        if i % 2 == 0:
            pb.add_box((ca * 0.74, 0.44, sa * 0.74), (0.34, 0.24, 0.05), bevel=0.008, rot_euler=(0, -ang + math.pi * 0.5, 0), mat_idx=1)
        else:
            # Copper ground-conduit pipe arching into base
            pb.add_cylinder_between((ca * 0.88, 0.06, sa * 0.88), (ca * 0.74, 0.46, sa * 0.74), 0.036, 0.036, segs=8, mat_idx=2)
        # Corner anchor bolts
        a_cor = i * (2.0 * math.pi / 8.0)
        pb.add_cylinder_between(
            (math.cos(a_cor) * 0.83, 0.24, math.sin(a_cor) * 0.83),
            (math.cos(a_cor) * 0.83, 0.30, math.sin(a_cor) * 0.83),
            0.034, 0.030, segs=6, mat_idx=1,
        )
    # Glowing cyan intake ring at pedestal crown
    pb.add_torus((0.0, 0.74, 0.0), 0.58, 0.030, major_segs=24, minor_segs=8, axis="Y", mat_idx=4)
    pb.build_object(pivot=(0.0, 0.0, 0.0), uv_scale=0.9, auto_smooth_deg=35.0)

    # --- 2. THREE VERTICAL STRUCTURAL STEEL BUTTRESSES (120° apart, Y: 0.40..3.68m!) ---
    btb = MeshBuilder("Buttresses", mats)
    for bi in range(3):
        ang = bi * (2.0 * math.pi / 3.0) + math.pi / 6.0
        ca, sa = math.cos(ang), math.sin(ang)
        # Main heavy vertical tapered structural girder column
        btb.add_cylinder_between((ca * 0.78, 0.20, sa * 0.78), (ca * 0.62, 3.68, sa * 0.62), 0.115, 0.082, segs=8, bevel_caps=0.012, mat_idx=0)
        # Outer steel I-beam flange rib
        btb.add_box(
            (ca * 0.76, 1.94, sa * 0.76),
            (0.08, 3.30, 0.14),
            bevel=0.012,
            rot_euler=(0, -ang + math.pi * 0.5, 0),
            mat_idx=1,
        )
        # Exterior vertical copper busbar conduit pipe running parallel to buttress
        btb.add_cylinder_between((ca * 0.86, 0.55, sa * 0.86), (ca * 0.71, 3.60, sa * 0.71), 0.028, 0.028, segs=8, mat_idx=2)
        # Diagonal lower gusset strut anchoring into octagonal pedestal
        btb.add_cylinder_between((ca * 0.86, 0.30, sa * 0.86), (ca * 0.50, 1.05, sa * 0.50), 0.055, 0.048, segs=8, mat_idx=1)
        # 3 Horizontal ceramic standoff insulator clamps tying buttress to central turbine column!
        for sy, sr in ((1.35, 0.70), (2.35, 0.66), (3.35, 0.62)):
            btb.add_cylinder_between((ca * 0.38, sy, sa * 0.38), (ca * sr, sy, sa * sr), 0.046, 0.046, segs=10, mat_idx=3)
            btb.add_cylinder_between((ca * 0.48, sy, sa * 0.48), (ca * 0.56, sy, sa * 0.56), 0.072, 0.072, segs=10, mat_idx=3)

    # Structural steel collar rings tying all 3 buttresses together at mid & upper height
    btb.add_torus((0.0, 2.35, 0.0), 0.66, 0.042, major_segs=18, minor_segs=6, axis="Y", mat_idx=1)
    btb.add_torus((0.0, 3.58, 0.0), 0.60, 0.048, major_segs=18, minor_segs=6, axis="Y", mat_idx=1)
    btb.build_object(pivot=(0.0, 0.0, 0.0), uv_scale=0.9, auto_smooth_deg=38.0)

    # --- 3. CENTRAL CORE: GLOWING PLASMA COLUMN + STACKED COPPER COIL RINGS + CERAMIC INSULATORS ---
    cb = MeshBuilder("CentralCore", mats)
    # Glowing inner cyan electric plasma core column (Y: 0.72..3.78m)
    cb.add_cylinder_between((0.0, 0.72, 0.0), (0.0, 3.78, 0.0), 0.24, 0.21, segs=16, mat_idx=4)
    # Dark structural steel spline ribs running inside plasma core
    for ri in range(6):
        ra = ri * (math.pi / 3.0)
        cb.add_cylinder_between((math.cos(ra) * 0.255, 0.74, math.sin(ra) * 0.255), (math.cos(ra) * 0.225, 3.72, math.sin(ra) * 0.225), 0.022, 0.020, segs=6, mat_idx=1)

    # 10 Stacked Heavy Copper Induction Coil Rings in 3 harmonic tiers!
    coil_ys = [
        0.96, 1.12, 1.28,
        1.74, 1.92, 2.10, 2.26,
        2.70, 2.92, 3.16,
    ]
    for cy in coil_ys:
        # Gently taper coil radius slightly upward for classic Tesla coil silhouette
        r_maj = 0.42 - (cy - 0.96) * 0.026
        cb.add_torus((0.0, cy, 0.0), r_maj, 0.046, major_segs=16, minor_segs=6, axis="Y", mat_idx=2)

    # 3 Prominent Stacked Glazed Ceramic High-Voltage Insulator Disc Assemblies!
    for ins_y, base_r in ((1.50, 0.50), (2.46, 0.48), (3.44, 0.46)):
        for di in range(3):
            dy = ins_y - 0.075 + di * 0.075
            cb.add_cylinder_between((0.0, dy - 0.024, 0.0), (0.0, dy + 0.024, 0.0), base_r, base_r * 0.90, segs=14, bevel_caps=0.008, mat_idx=3)
            cb.add_cylinder_between((0.0, dy + 0.024, 0.0), (0.0, dy + 0.052, 0.0), base_r * 0.64, base_r * 0.64, segs=12, mat_idx=1)

    cb.build_object(pivot=(0.0, 0.0, 0.0), uv_scale=1.2, auto_smooth_deg=45.0)

    # --- 4. GLOWING CYAN ELECTRIC TORUS CROWN (Y: 3.65..4.40m!) ---
    crb = MeshBuilder("TorusCrown", mats)
    # Flared copper collector collar
    crb.add_cylinder_between((0.0, 3.62, 0.0), (0.0, 3.84, 0.0), 0.34, 0.48, segs=16, bevel_caps=0.012, mat_idx=2)
    # Primary massive glowing cyan electric torus crown (centered Y = 4.02, outer diam ~1.66m!)
    crb.add_torus((0.0, 4.02, 0.0), major_r=0.68, minor_r=0.145, major_segs=24, minor_segs=10, axis="Y", mat_idx=4)
    # Armored copper clamp ribs hugging the glowing cyan torus
    for ci in range(6):
        ang = ci * (math.pi / 3.0)
        ca, sa = math.cos(ang), math.sin(ang)
        crb.add_cylinder_between((ca * 0.38, 3.84, sa * 0.38), (ca * 0.66, 3.92, sa * 0.66), 0.036, 0.032, segs=8, mat_idx=2)
        # Radial discharge spark-gap electrode needles projecting outward!
        crb.add_cylinder_between((ca * 0.80, 4.02, sa * 0.80), (ca * 0.90, 4.02, sa * 0.90), 0.024, 0.008, segs=6, mat_idx=2)
        crb.add_sphere((ca * 0.90, 4.02, sa * 0.90), 0.024, u_segs=6, v_segs=5, mat_idx=4)

    # Secondary upper copper ring & central glowing spire finial crowning at Y = 4.40m!
    crb.add_torus((0.0, 4.22, 0.0), major_r=0.38, minor_r=0.048, major_segs=18, minor_segs=6, axis="Y", mat_idx=2)
    crb.add_cylinder_between((0.0, 3.84, 0.0), (0.0, 4.32, 0.0), 0.14, 0.045, segs=12, mat_idx=1)
    crb.add_sphere((0.0, 4.35, 0.0), 0.055, u_segs=10, v_segs=8, mat_idx=4)  # top at Y = 4.405m!

    crb.build_object(pivot=(0.0, 0.0, 0.0), uv_scale=1.0, auto_smooth_deg=45.0)

    export_glb("tesla_core.glb")


# =============================================================================
# Main Entrypoint
# =============================================================================

def main():
    print("=" * 68)
    print("DEAD SECTOR — Building all 8 sculpted Blender .glb models...")
    print("=" * 68)
    build_zombie()
    build_hellhound()
    build_brute()
    build_pack_a_punch()
    build_mystery_box()
    build_perk_machine()
    build_teddy_bear()
    build_tesla_core()
    print("=" * 68)
    print("ALL 8 MODELS EXPORTED SUCCESSFULLY!")
    print("=" * 68)


if __name__ == "__main__":
    main()
