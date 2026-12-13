"""
Project Lazarus — Zombie & Lazarus Warden Boss Multi-Clip Animation Pipeline (Blender 5.3)
==========================================================================================
Authors stride-matched horror locomotion, telegraphed attacks, hit stagger, and grounded death
collapse animations onto:
  1. `native/assets/models/characters/zombie_hazmat.glb`  (Trooper & Brute — 6 clips: 0..5)
  2. `native/assets/models/characters/zombie_shambler.glb` (Sprinter — 6 clips: 0..5)
  3. `native/assets/models/hero/lazarus_warden.glb`       (Raid Boss — preserves 0..3, adds 4..7!)

Zero external scratch dependencies: loads clean backed-up originals when present (idempotent!).
Always renders studio verification previews so every pose is visually audited.

Run headless:
  "C:/Program Files/Blender Foundation/Blender 5.3/blender.exe" --background --python assets_pipeline/build_zombie_anims.py
"""
from __future__ import annotations

import math
import tempfile
from pathlib import Path
import numpy as np
import bpy
from mathutils import Euler, Matrix, Quaternion, Vector

ROOT = Path(__file__).resolve().parent.parent
CHAR_DIR = ROOT / "native" / "assets" / "models" / "characters"
HERO_DIR = ROOT / "native" / "assets" / "models" / "hero"
BACKUP_DIR = Path(r"C:\Users\Goat\.gemini\antigravity\brain\29f3397c-c617-4385-9d28-b787c899181f\scratch\orig_backups")
PREVIEW_DIR = Path(r"C:\Users\Goat\.gemini\antigravity\brain\29f3397c-c617-4385-9d28-b787c899181f\scratch\anim_previews")

FPS = 24.0


def strip_extra_uvs_and_junk() -> None:
    """Strips redundant UV layers (`TEXCOORD_1..6`) & stray bone-shape meshes so Bevy loads with 0 warnings."""
    for obj in list(bpy.context.scene.objects):
        if obj.type != "MESH":
            continue
        if obj.name.startswith("Icosphere") and len(obj.data.materials) == 0:
            bpy.data.objects.remove(obj, do_unlink=True)
            continue
        m = obj.data
        while len(m.uv_layers) > 1:
            m.uv_layers.remove(m.uv_layers[-1])
        while len(m.color_attributes) > 1:
            m.color_attributes.remove(m.color_attributes[-1])


def darken_warden_base_armor() -> None:
    """Grades the Warden's underlying Mixamo armor diffuse to charred scorched obsidian-iron so his molten chest pops!"""
    for img in list(bpy.data.images):
        nm = img.name.lower()
        if "vanguard" in nm and "diffuse" in nm:
            _ = img.pixels[0]
            px = np.array(img.pixels[:], dtype=np.float32).reshape(-1, 4)
            lum = 0.299 * px[:, 0] + 0.587 * px[:, 1] + 0.114 * px[:, 2]
            # Charred industrial dark gunmetal-iron preserving panel seams & scratches (zero pale cream!)
            px[:, 0] = np.clip(lum * 0.28 + px[:, 0] * 0.10, 0.015, 0.36)
            px[:, 1] = np.clip(lum * 0.24 + px[:, 1] * 0.08, 0.014, 0.30)
            px[:, 2] = np.clip(lum * 0.25 + px[:, 2] * 0.08, 0.016, 0.31)
            img.pixels.foreach_set(px.ravel())
            tmp_dir = Path(tempfile.gettempdir()) / "lazarus_warden_tex"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            tmp_jpg = tmp_dir / "warden_body_dark.jpg"
            bpy.context.scene.render.image_settings.file_format = "JPEG"
            bpy.context.scene.render.image_settings.quality = 86
            img.filepath_raw = str(tmp_jpg)
            img.file_format = "JPEG"
            img.save()
            img2 = bpy.data.images.load(str(tmp_jpg), check_existing=False)
            img2.name = "WardenBody_CharredDiffuse"
            img2.colorspace_settings.name = "sRGB"
            img2.pack()
            for mat in bpy.data.materials:
                if mat.use_nodes and mat.node_tree:
                    for node in mat.node_tree.nodes:
                        if node.type == "TEX_IMAGE" and node.image == img:
                            node.image = img2
            bpy.data.images.remove(img)
            try:
                tmp_jpg.unlink()
            except OSError:
                pass
            print("  [WARDEN] Darkened base body armor diffuse to charred gunmetal-iron", flush=True)


def find_bone(arm: bpy.types.Object, key: str) -> str | None:
    """Finds Mixamo bone matching `key` (works for both `mixamorig:Hips` and `mixamorig:Hips_01`!)."""
    kl = key.lower()
    # Exact match first
    for b in arm.pose.bones:
        if b.name.lower() == kl or b.name.lower() == f"mixamorig:{kl}":
            return b.name
    # Prefix match ignoring trailing `_0xx` suffix and excluding finger/end bones
    for b in arm.pose.bones:
        nm = b.name.lower()
        if f":{kl}_" in nm or nm.endswith(f":{kl}"):
            return b.name
    return None


def reset_pose(arm: bpy.types.Object, root_joint_scale: float | None = None, base_hips_z: float | None = None) -> None:
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
        pb.scale = (1.0, 1.0, 1.0)
    if root_joint_scale is not None and "_rootJoint" in arm.pose.bones:
        arm.pose.bones["_rootJoint"].scale = (root_joint_scale, root_joint_scale, root_joint_scale)
    bpy.context.view_layer.update()
    if base_hips_z is not None:
        set_hips_world_z(arm, base_hips_z)


def set_hips_world_z(arm: bpy.types.Object, target_z: float, shift_xy: tuple[float, float] = (0.0, 0.0)) -> None:
    hips_n = find_bone(arm, "Hips")
    if not hips_n:
        return
    pb = arm.pose.bones[hips_n]
    pb.location = (0.0, 0.0, 0.0)
    bpy.context.view_layer.update()
    cur_w = arm.matrix_world @ pb.head
    delta_w = Vector((shift_xy[0], shift_xy[1], target_z - cur_w.z))
    # Convert world delta into bone-local translation space (accounting for `_rootJoint` scale!)
    m_bone_w = arm.matrix_world @ pb.matrix
    # Pure bone-local basis including scale:
    inv3 = m_bone_w.to_3x3().inverted()
    pb.location = inv3 @ delta_w
    bpy.context.view_layer.update()


def rot_world(arm: bpy.types.Object, key: str, deg_xyz: tuple[float, float, float], order: str = "XYZ") -> None:
    """Applies a clean Blender world-space Euler delta rotation to bone `key` (zero twist artifacts!)."""
    bn = find_bone(arm, key)
    if not bn:
        return
    pb = arm.pose.bones[bn]
    pb.rotation_mode = "QUATERNION"
    q_world = Euler((math.radians(deg_xyz[0]), math.radians(deg_xyz[1]), math.radians(deg_xyz[2])), order).to_quaternion()
    cur_m = (arm.matrix_world @ pb.matrix).to_3x3().normalized()
    target_m = q_world.to_matrix() @ cur_m
    delta_local = cur_m.transposed() @ target_m
    pb.rotation_quaternion = (pb.rotation_quaternion @ delta_local.to_quaternion()).normalized()
    bpy.context.view_layer.update()


def keyframe_rig(arm: bpy.types.Object, frame: int, lock_root_scale: float | None = None) -> None:
    hips_n = find_bone(arm, "Hips")
    for pb in arm.pose.bones:
        pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)
        if pb.name == hips_n:
            pb.keyframe_insert(data_path="location", frame=frame)
        if lock_root_scale is not None and pb.name == "_rootJoint":
            pb.scale = (lock_root_scale, lock_root_scale, lock_root_scale)
            pb.keyframe_insert(data_path="scale", frame=frame)


def build_clip(
    arm: bpy.types.Object,
    name: str,
    num_frames: int,
    pose_fn,
    step: int = 3,
    lock_root_scale: float | None = None,
    base_hips_z: float | None = None,
) -> tuple[str, int, bpy.types.Action]:
    """Authors an isolated Action with NLA disabled & action detached during reset_pose (ZERO Frame-0 drift!)."""
    act = bpy.data.actions.new(name=name)
    act.use_fake_user = True
    if not arm.animation_data:
        arm.animation_data_create()
    arm.animation_data.use_nla = False
    frames = list(range(0, num_frames + 1, step))
    if frames[-1] != num_frames:
        frames.append(num_frames)
    for fr in frames:
        phase = fr / max(num_frames, 1)
        arm.animation_data.action = None
        reset_pose(arm, root_joint_scale=lock_root_scale, base_hips_z=base_hips_z)
        pose_fn(arm, phase)
        arm.animation_data.action = act
        if hasattr(arm.animation_data, "action_slot") and len(act.slots) > 0:
            arm.animation_data.action_slot = act.slots[0]
        keyframe_rig(arm, fr, lock_root_scale=lock_root_scale)
    arm.animation_data.action = None
    return (name, num_frames, act)


# =============================================================================
# 1. ZOMBIE RIGS (`zombie_hazmat.glb` & `zombie_shambler.glb`)
# Coordinate convention (verified by Blender probe):
#   Front = -Y_blender (+Z_gltf), Left = +X, Right = -X, Up = +Z
#   +X rot: pitches +Z torso FORWARD toward -Y; swings -Z leg BACK toward +Y
#   -X rot: pitches +Z torso BACKWARD toward +Y; swings -Z leg FORWARD toward -Y
#   LeftArm (+X): +Y rot lowers arm DOWN; -Z rot swings arm FORWARD (-Y)
#   RightArm (-X): -Y rot lowers arm DOWN; +Z rot swings arm FORWARD (-Y)
# =============================================================================
def author_zombie_rig(src: Path, dst: Path, lock_root_scale: float | None, base_hips_z: float, is_shambler: bool) -> None:
    print(f"\n[ZOMBIE ANIM] Authoring 6 clips for {dst.name} (src={src.name})...", flush=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.render.fps = int(FPS)
    bpy.ops.import_scene.gltf(filepath=str(src))
    arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    arm.data.pose_position = "POSE"
    if not arm.animation_data:
        arm.animation_data_create()
    for tr in list(arm.animation_data.nla_tracks):
        arm.animation_data.nla_tracks.remove(tr)
    arm.animation_data.action = None
    for a in list(bpy.data.actions):
        bpy.data.actions.remove(a)

    # Subtle character-specific hunch asymmetry (Hazmat Trooper drags left shoulder; Shambler reaches hungrily!)
    arm_reach = 56.0 if is_shambler else 40.0
    elbow_bend = 36.0 if is_shambler else 52.0

    # --- A00_Walk_Hunched (1.33s = 32f, natural speed 1.95 m/s) ---
    def pose_walk_hunched(a, p):
        t = p * math.tau
        s = math.sin(t)
        c = math.cos(t)
        # Asymmetric limping hips drop + lateral sway (grounded & tight to entity origin!)
        set_hips_world_z(a, base_hips_z - 0.05 + abs(c) * 0.040, (s * 0.035, 0.0))
        rot_world(a, "Hips", (4.0, s * 4.5, -s * 6.0))
        # Menacing ~21-deg horror hunch (keeps head cleanly aligned over hitbox — zero 58cm forward overhang!)
        rot_world(a, "Spine", (7.0 + abs(s) * 2.0, -4.0 + s * 3.0, s * 5.0))
        rot_world(a, "Spine1", (6.0, -3.0, s * 4.0))
        rot_world(a, "Spine2", (5.0, 2.5, s * 3.5))
        rot_world(a, "Neck", (-8.0, 4.0, -s * 5.0))
        rot_world(a, "Head", (-7.0, 8.0 + c * 3.5, -s * 4.0))
        # Striding bent legs (Left & Right opposite phase)
        l_hip = -s * 34.0 - 8.0
        l_knee = max(12.0, (c * 32.0) + 28.0)
        r_hip = s * 34.0 - 8.0
        r_knee = max(12.0, (-c * 32.0) + 28.0)
        rot_world(a, "LeftUpLeg", (l_hip, 0.0, 4.0))
        rot_world(a, "LeftLeg", (l_knee, 0.0, 0.0))
        rot_world(a, "LeftFoot", (-l_hip - l_knee * 0.65, 0.0, 0.0))
        rot_world(a, "RightUpLeg", (r_hip, 0.0, -4.0))
        rot_world(a, "RightLeg", (r_knee, 0.0, 0.0))
        rot_world(a, "RightFoot", (-r_hip - r_knee * 0.65, 0.0, 0.0))
        # Hunched clawing arms lowered cleanly from shoulders & bent forward toward victim (-Y!)
        rot_world(a, "LeftArm", (0.0, 50.0, -(58.0 + s * 14.0)), order="ZYX")
        rot_world(a, "LeftForeArm", (-(54.0 + s * 12.0), 0.0, -10.0), order="ZYX")
        rot_world(a, "RightArm", (0.0, -50.0, 62.0 - s * 14.0), order="ZYX")
        rot_world(a, "RightForeArm", (-(52.0 - s * 10.0), 0.0, 10.0), order="ZYX")

    # --- A01_Run_Feral (0.71s = 17f, natural speed 4.10 m/s — kills 6x-10x foot sliding!) ---
    def pose_run_feral(a, p):
        t = p * math.tau
        s = math.sin(t)
        c = math.cos(t)
        set_hips_world_z(a, base_hips_z - 0.06 + abs(c) * 0.060, (s * 0.030, 0.0))
        rot_world(a, "Hips", (6.0, s * 5.0, -s * 9.0))
        rot_world(a, "Spine", (9.0, s * 3.5, s * 7.5))
        rot_world(a, "Spine1", (7.0, -2.5, s * 6.5))
        rot_world(a, "Spine2", (5.0, 2.0, s * 5.5))
        rot_world(a, "Neck", (-11.0, 3.5, -s * 6.5))
        rot_world(a, "Head", (-10.0, 5.0, -s * 5.0))
        # Long athletic feral sprint stride!
        l_hip = -s * 48.0 - 10.0
        l_knee = max(14.0, c * 48.0 + 40.0)
        r_hip = s * 48.0 - 10.0
        r_knee = max(14.0, -c * 48.0 + 40.0)
        rot_world(a, "LeftUpLeg", (l_hip, 0.0, 3.0))
        rot_world(a, "LeftLeg", (l_knee, 0.0, 0.0))
        rot_world(a, "LeftFoot", (-l_hip * 0.55 - l_knee * 0.45, 0.0, 0.0))
        rot_world(a, "RightUpLeg", (r_hip, 0.0, -3.0))
        rot_world(a, "RightLeg", (r_knee, 0.0, 0.0))
        rot_world(a, "RightFoot", (-r_hip * 0.55 - r_knee * 0.45, 0.0, 0.0))
        # Aggressive lunging arms driving forward toward victim (-Y)!
        rot_world(a, "LeftArm", (0.0, 44.0, -(66.0 - s * 18.0)), order="ZYX")
        rot_world(a, "LeftForeArm", (-62.0, 0.0, -12.0), order="ZYX")
        rot_world(a, "RightArm", (0.0, -44.0, 68.0 + s * 18.0), order="ZYX")
        rot_world(a, "RightForeArm", (-60.0, 0.0, 12.0), order="ZYX")

    # --- A02_Attack_Lunge (0.79s = 19f: 0..0.35 windup -> 0.35..0.60 violent claw slash -> 0.60..1.0 recovery) ---
    def pose_attack_lunge(a, p):
        if p < 0.35:
            u = p / 0.35
            e = u * u * (3.0 - 2.0 * u)
            torso_p = 10.0 - e * 22.0       # rears back!
            torso_y = -e * 28.0             # coils right shoulder back
            r_lift = e * 55.0               # raises right claw high!
            r_fwd = 45.0 - e * 30.0
            l_fwd = 50.0 + e * 18.0
            lunge_y = e * 0.05
        elif p < 0.60:
            u = (p - 0.35) / 0.25
            e = 1.0 - (1.0 - u) ** 3
            torso_p = -12.0 + e * 38.0      # violent lunge forward!
            torso_y = -28.0 + e * 62.0      # whips torso left across target!
            r_lift = 55.0 - e * 95.0        # downward claw slash!
            r_fwd = 15.0 + e * 82.0
            l_fwd = 68.0 - e * 35.0
            lunge_y = 0.05 - e * 0.14
        else:
            u = (p - 0.60) / 0.40
            e = u * u * (3.0 - 2.0 * u)
            torso_p = 26.0 - e * 16.0
            torso_y = 34.0 - e * 34.0
            r_lift = -40.0 + e * 40.0
            r_fwd = 97.0 - e * 52.0
            l_fwd = 33.0 + e * 17.0
            lunge_y = -0.09 + e * 0.09
        set_hips_world_z(a, base_hips_z - 0.08, (0.0, lunge_y))
        rot_world(a, "LeftUpLeg", (-26.0, 0.0, 5.0))
        rot_world(a, "LeftLeg", (32.0, 0.0, 0.0))
        rot_world(a, "RightUpLeg", (18.0, 0.0, -5.0))
        rot_world(a, "RightLeg", (26.0, 0.0, 0.0))
        rot_world(a, "Spine", (torso_p * 0.55, 0.0, torso_y * 0.45))
        rot_world(a, "Spine2", (torso_p * 0.45, 0.0, torso_y * 0.55))
        rot_world(a, "Head", (-torso_p * 0.5, 8.0, -torso_y * 0.4))
        rot_world(a, "RightArm", (0.0, r_lift, r_fwd), order="ZYX")
        rot_world(a, "RightForeArm", (42.0, 0.0, 20.0))
        rot_world(a, "LeftArm", (24.0, 18.0, -l_fwd), order="ZYX")
        rot_world(a, "LeftForeArm", (48.0, 0.0, -16.0))

    # --- A03_Hit_Stagger (0.46s = 11f: sharp knockback whip + stumble recovery — ZERO T-pose!) ---
    def pose_hit_stagger(a, p):
        k = math.sin(min(p * 1.25, 1.0) * math.pi)
        set_hips_world_z(a, base_hips_z - 0.06 - k * 0.05, (0.0, k * 0.07))
        rot_world(a, "Hips", (-k * 16.0, k * 6.0, k * 14.0))
        rot_world(a, "Spine", (-k * 20.0, 0.0, k * 12.0))
        rot_world(a, "Spine2", (-k * 24.0, -k * 8.0, k * 10.0))
        rot_world(a, "Head", (-k * 38.0, k * 16.0, -k * 14.0))
        rot_world(a, "LeftUpLeg", (-14.0 - k * 18.0, 0.0, 6.0))
        rot_world(a, "LeftLeg", (26.0 + k * 24.0, 0.0, 0.0))
        rot_world(a, "RightUpLeg", (16.0, 0.0, -6.0))
        rot_world(a, "RightLeg", (22.0 + k * 16.0, 0.0, 0.0))
        # Lowered bent arms recoiling naturally across chest (NEVER horizontal T-pose!)
        rot_world(a, "LeftArm", (0.0, 56.0 - k * 14.0, -(38.0 - k * 16.0)), order="ZYX")
        rot_world(a, "LeftForeArm", (-62.0, 0.0, -14.0), order="ZYX")
        rot_world(a, "RightArm", (0.0, -(56.0 - k * 14.0), 38.0 - k * 16.0), order="ZYX")
        rot_world(a, "RightForeArm", (-58.0, 0.0, 14.0), order="ZYX")

    # --- A04_Death_Back (1.04s = 25f: knees buckle -> limp collapse flat on back onto Z=0, ZERO T-pose!) ---
    def pose_death_back(a, p):
        if p < 0.32:
            u = p / 0.32
            e = u * u
            hip_z = base_hips_z - 0.12 - e * 0.36
            hip_rx = -e * 38.0
            knee_b = 20.0 + e * 65.0
            arm_drop = 56.0 + e * 10.0
        elif p < 0.80:
            u = (p - 0.32) / 0.48
            e = u * u
            hip_z = (base_hips_z - 0.48) * (1.0 - e) + 0.16 * e
            hip_rx = -38.0 - e * 50.0  # hits -88 deg flat on back!
            knee_b = 85.0 - e * 52.0
            arm_drop = 66.0 + e * 4.0
        else:
            u = (p - 0.80) / 0.20
            bounce = math.sin(u * math.pi) * 0.03
            hip_z = 0.16 + bounce
            hip_rx = -88.0
            knee_b = 33.0 - u * 12.0
            arm_drop = 70.0
        # Pose torso, bent legs, and LIMP LOWERED ARMS while upright FIRST, then tip Hips backward LAST
        # so parent inheritance carries the limp arms cleanly down onto the floor with ZERO T-pose!
        set_hips_world_z(a, hip_z, (0.0, min(p, 0.8) * 0.35))
        rot_world(a, "Spine", (-6.0 * p, 0.0, 4.0 * p))
        rot_world(a, "Head", (-12.0 * p, 16.0 * p, 10.0 * p))
        rot_world(a, "LeftUpLeg", (-14.0 * (1.0 - p * 0.5), 0.0, 10.0 * p))
        rot_world(a, "LeftLeg", (knee_b, 0.0, 0.0))
        rot_world(a, "RightUpLeg", (-10.0 * (1.0 - p * 0.5), 0.0, -12.0 * p))
        rot_world(a, "RightLeg", (knee_b * 0.85, 0.0, 0.0))
        rot_world(a, "LeftArm", (0.0, arm_drop, -(24.0 - 10.0 * p)), order="ZYX")
        rot_world(a, "LeftForeArm", (-46.0 + 18.0 * p, 0.0, -10.0), order="ZYX")
        rot_world(a, "RightArm", (0.0, -arm_drop, 26.0 - 12.0 * p), order="ZYX")
        rot_world(a, "RightForeArm", (-42.0 + 16.0 * p, 0.0, 12.0), order="ZYX")
        rot_world(a, "Hips", (hip_rx, 0.0, 8.0 * min(p, 1.0)))

    # --- A05_Death_Forward (0.96s = 23f: crumpled face-down collapse onto Z=0, ZERO T-pose!) ---
    def pose_death_forward(a, p):
        if p < 0.35:
            u = p / 0.35
            e = u * u
            hip_z = base_hips_z - 0.10 - e * 0.44
            hip_rx = 16.0 + e * 30.0
            knee_b = 30.0 + e * 80.0
        elif p < 0.82:
            u = (p - 0.35) / 0.47
            e = u * u
            hip_z = (base_hips_z - 0.54) * (1.0 - e) + 0.17 * e
            hip_rx = 46.0 + e * 42.0   # +88 deg flat face-down!
            knee_b = 110.0 - e * 75.0
        else:
            u = (p - 0.82) / 0.18
            hip_z = 0.17 + math.sin(u * math.pi) * 0.025
            hip_rx = 88.0
            knee_b = 35.0 - u * 15.0
        # Pose crumpled limbs & arms curled inward FIRST, then pitch Hips forward +88 deg LAST!
        set_hips_world_z(a, hip_z, (0.0, -min(p, 0.8) * 0.32))
        rot_world(a, "Spine", (8.0 * p, 0.0, -6.0 * p))
        rot_world(a, "Head", (10.0 * p, 24.0 * p, -12.0 * p))
        rot_world(a, "LeftUpLeg", (-18.0 * (1.0 - p * 0.7), 0.0, 10.0 * p))
        rot_world(a, "LeftLeg", (knee_b, 0.0, 0.0))
        rot_world(a, "RightUpLeg", (-12.0 * (1.0 - p * 0.7), 0.0, -12.0 * p))
        rot_world(a, "RightLeg", (knee_b * 0.9, 0.0, 0.0))
        rot_world(a, "LeftArm", (0.0, 62.0, -(34.0 + 14.0 * p)), order="ZYX")
        rot_world(a, "LeftForeArm", (-64.0, 0.0, -18.0), order="ZYX")
        rot_world(a, "RightArm", (0.0, -62.0, 30.0 + 14.0 * p), order="ZYX")
        rot_world(a, "RightForeArm", (-58.0, 0.0, 16.0), order="ZYX")
        rot_world(a, "Hips", (hip_rx, 0.0, -10.0 * min(p, 1.0)))

    clips = [
        ("A00_Walk_Hunched", 32, pose_walk_hunched),
        ("A01_Run_Feral", 17, pose_run_feral),
        ("A02_Attack_Lunge", 19, pose_attack_lunge),
        ("A03_Hit_Stagger", 11, pose_hit_stagger),
        ("A04_Death_Back", 25, pose_death_back),
        ("A05_Death_Forward", 23, pose_death_forward),
    ]
    built_clips = []
    for cname, nf, fn in clips:
        built_clips.append(build_clip(arm, cname, nf, fn, step=2, lock_root_scale=lock_root_scale, base_hips_z=base_hips_z))
        print(f"  [{dst.stem}] Authored {cname} ({nf}f = {nf / FPS:.2f}s)", flush=True)

    # Register all NLA tracks ONLY AFTER every clip is authored cleanly (zero Frame-0 NLA bleed!)
    arm.animation_data.action = None
    for cname, nf, act in built_clips:
        tr = arm.animation_data.nla_tracks.new()
        tr.name = cname
        st = tr.strips.new(cname, 0, act)
        st.action_frame_start = 0
        st.action_frame_end = nf
    arm.animation_data.use_nla = True
    reset_pose(arm, root_joint_scale=lock_root_scale, base_hips_z=base_hips_z)
    strip_extra_uvs_and_junk()
    bpy.ops.export_scene.gltf(
        filepath=str(dst),
        export_format="GLB",
        export_yup=True,
        export_image_format="JPEG",
        export_image_quality=84,
        export_materials="EXPORT",
        export_normals=True,
        export_animations=True,
        export_nla_strips=True,
        export_animation_mode="NLA_TRACKS",
    )
    print(f"  -> Exported {dst.name} ({dst.stat().st_size / 1024:.1f} KB)", flush=True)


# =============================================================================
# 2. THE LAZARUS WARDEN RAID BOSS (`lazarus_warden.glb` — env-artist polished!)
# Coordinate convention (same as soldier_rigged.glb):
#   Front = +Y_blender (+Z_gltf), Right = +X, Left = -X, Up = +Z
#   -X rot: pitches +Z torso FORWARD toward +Y; swings -Z leg BACK toward -Y
#   +X rot: pitches +Z torso BACK toward -Y; swings -Z leg FORWARD toward +Y
#   RightArm (+X): +Y rot lowers arm DOWN; +Z rot swings arm FORWARD (+Y)
#   LeftArm (-X):  -Y rot lowers arm DOWN; -Z rot swings arm FORWARD (+Y)
# =============================================================================
def author_warden_boss(src: Path, dst: Path) -> None:
    print(f"\n[WARDEN ANIM] Adding clips 4..7 onto env-artist polished {src.name}...", flush=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.render.fps = int(FPS)
    bpy.ops.import_scene.gltf(filepath=str(src))
    arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    arm.data.pose_position = "POSE"
    if not arm.animation_data:
        arm.animation_data_create()
    for tr in list(arm.animation_data.nla_tracks):
        arm.animation_data.nla_tracks.remove(tr)

    # Preserve ONLY env-artist's exact original 4 base clips (`Idle`, `Run`, `TPose`, `Walk`) at indices 0..3!
    # Keep NLA disabled while authoring X04..X07 so Idle/Walk NEVER corrupt Frame 0!
    orig_actions = sorted([a for a in bpy.data.actions if a.name in ("Idle", "Run", "TPose", "Walk")], key=lambda a: a.name)
    for a in list(bpy.data.actions):
        if a not in orig_actions:
            bpy.data.actions.remove(a)
    for act in orig_actions:
        act.use_fake_user = True
    arm.animation_data.action = None
    arm.animation_data.use_nla = False

    reset_pose(arm)
    darken_warden_base_armor()
    strip_extra_uvs_and_junk()
    base_hips_z = (arm.matrix_world @ arm.pose.bones["mixamorig:Hips"].head).z
    print(f"  [WARDEN] Rest Hips Z = {base_hips_z:.3f}m, preserved clips = {[a.name for a in orig_actions]}", flush=True)

    # --- X04_Shockwave_Stomp (1.25s = 30f): heavy brawler stance -> raised-boot/twin-fist overhead telegraph -> SLAM! ---
    # Uses `order="ZYX"` so Y lowers arms cleanly BEFORE Z swings forward; NEVER passes through horizontal T-pose!
    def pose_shockwave_stomp(a, p):
        if p < 0.56:
            # 0.70s unmistakable boss telegraph: rears chest back showing furnace core, lifts right boot, raises twin fists IN FRONT!
            u = p / 0.56
            e = u * u * (3.0 - 2.0 * u)
            hip_z = base_hips_z - 0.10 + e * 0.06
            torso_x = -4.0 + e * 22.0
            r_leg_lift = e * 74.0
            r_knee_b = -e * 82.0
            arm_drop = 62.0 - e * 108.0   # sweeps smoothly from lowered guard (+62) up-forward to overhead (-46)!
            arm_fwd = 36.0 + e * 44.0     # stays firmly IN FRONT (+36..+80 deg) so arms NEVER splay sideways!
            elbow_bend = 56.0 + e * 40.0
        elif p < 0.66:
            # 0.12s explosive downward STOMP + twin-fist ground pound!
            u = (p - 0.56) / 0.10
            e = u * u
            hip_z = (base_hips_z - 0.04) - e * 0.40
            torso_x = 18.0 - e * 50.0
            r_leg_lift = 74.0 - e * 42.0
            r_knee_b = -82.0 + e * 42.0
            arm_drop = -46.0 + e * 114.0  # slams violently down to +68 deg!
            arm_fwd = 80.0 - e * 22.0
            elbow_bend = 96.0 - e * 48.0
        else:
            # 0.42s heavy ground-impact shock recovery back into hunched brawler guard!
            u = (p - 0.66) / 0.34
            e = u * u * (3.0 - 2.0 * u)
            hip_z = (base_hips_z - 0.44) + e * 0.34
            torso_x = -32.0 + e * 28.0
            r_leg_lift = 32.0 - e * 32.0
            r_knee_b = -40.0 + e * 40.0
            arm_drop = 68.0 - e * 6.0     # settles into lowered heavy guard (+62 deg), NEVER splayed out!
            arm_fwd = 58.0 - e * 22.0
            elbow_bend = 48.0 + e * 8.0
        set_hips_world_z(a, hip_z)
        rot_world(a, "LeftUpLeg", (18.0, 0.0, -6.0))
        rot_world(a, "LeftLeg", (-30.0, 0.0, 0.0))
        rot_world(a, "RightUpLeg", (r_leg_lift, 0.0, 6.0))
        rot_world(a, "RightLeg", (r_knee_b, 0.0, 0.0))
        rot_world(a, "Spine", (torso_x * 0.5, 0.0, 0.0))
        rot_world(a, "Spine2", (torso_x * 0.5, 0.0, 0.0))
        rot_world(a, "Head", (-torso_x * 0.35, 0.0, 0.0))
        rot_world(a, "RightArm", (0.0, arm_drop, arm_fwd), order="ZYX")
        rot_world(a, "RightForeArm", (elbow_bend, 0.0, 18.0), order="ZYX")
        rot_world(a, "LeftArm", (0.0, -arm_drop, -arm_fwd), order="ZYX")
        rot_world(a, "LeftForeArm", (elbow_bend, 0.0, -18.0), order="ZYX")

    # --- X05_Boss_Melee_Slam (0.96s = 23f): devastating right-arm cleaver smash w/ tucked left brawler guard ---
    def pose_boss_melee(a, p):
        if p < 0.38:
            u = p / 0.38
            e = u * u * (3.0 - 2.0 * u)
            torso_x = e * 16.0
            torso_z = -e * 30.0
            r_drop = 58.0 - e * 114.0     # lowers -> coils overhead in front!
            r_fwd = 36.0 + e * 22.0
            r_elb = 55.0 + e * 35.0
        elif p < 0.58:
            u = (p - 0.38) / 0.20
            e = 1.0 - (1.0 - u) ** 3
            torso_x = 16.0 - e * 46.0
            torso_z = -30.0 + e * 68.0
            r_drop = -56.0 + e * 124.0    # slams down hard!
            r_fwd = 58.0 + e * 22.0
            r_elb = 90.0 - e * 48.0
        else:
            u = (p - 0.58) / 0.42
            e = u * u * (3.0 - 2.0 * u)
            torso_x = -30.0 + e * 26.0
            torso_z = 38.0 - e * 38.0
            r_drop = 68.0 - e * 10.0
            r_fwd = 80.0 - e * 44.0
            r_elb = 42.0 + e * 13.0
        set_hips_world_z(a, base_hips_z - 0.14)
        rot_world(a, "LeftUpLeg", (24.0, 0.0, -6.0))
        rot_world(a, "LeftLeg", (-34.0, 0.0, 0.0))
        rot_world(a, "RightUpLeg", (-16.0, 0.0, 6.0))
        rot_world(a, "RightLeg", (-22.0, 0.0, 0.0))
        rot_world(a, "Spine", (torso_x * 0.5, 0.0, torso_z * 0.5))
        rot_world(a, "Spine2", (torso_x * 0.5, 0.0, torso_z * 0.5))
        rot_world(a, "Head", (-torso_x * 0.3, 0.0, -torso_z * 0.4))
        rot_world(a, "RightArm", (0.0, r_drop, r_fwd), order="ZYX")
        rot_world(a, "RightForeArm", (r_elb, 0.0, 16.0), order="ZYX")
        # Left arm stays TIGHTLY tucked in protective heavy brawler guard (NEVER horizontal T-pose!)
        rot_world(a, "LeftArm", (0.0, -64.0, -40.0), order="ZYX")
        rot_world(a, "LeftForeArm", (72.0, 0.0, -24.0), order="ZYX")

    # --- X06_Boss_Phase_Roar (1.33s = 32f): clenched-fist juggernaut chest-thrust roar (ZERO T-pose!) ---
    def pose_boss_roar(a, p):
        k = math.sin(min(p, 1.0) * math.pi)
        trem = math.sin(p * math.tau * 6.0) * 3.0 * k
        set_hips_world_z(a, base_hips_z - 0.16 * k)
        rot_world(a, "LeftUpLeg", (18.0 * k, 0.0, -14.0 * k))
        rot_world(a, "LeftLeg", (-28.0 * k, 0.0, 0.0))
        rot_world(a, "RightUpLeg", (18.0 * k, 0.0, 14.0 * k))
        rot_world(a, "RightLeg", (-28.0 * k, 0.0, 0.0))
        rot_world(a, "Spine", (14.0 * k, 0.0, 0.0))
        rot_world(a, "Spine2", (18.0 * k + trem, 0.0, 0.0))
        rot_world(a, "Head", (28.0 * k + trem, 0.0, 0.0))
        # Powerful flexed juggernaut arms: elbows tight at ribs, armored fists clenched upward & slightly back!
        rot_world(a, "RightArm", (0.0, 62.0 - 16.0 * k, 32.0 - 38.0 * k), order="ZYX")
        rot_world(a, "RightForeArm", (56.0 + 42.0 * k, 0.0, 18.0), order="ZYX")
        rot_world(a, "LeftArm", (0.0, -(62.0 - 16.0 * k), -(32.0 - 38.0 * k)), order="ZYX")
        rot_world(a, "LeftForeArm", (56.0 + 42.0 * k, 0.0, -18.0), order="ZYX")

    # --- X07_Boss_Death (1.83s = 44f): staggers onto both knees -> heavy collapse forward onto floor! ---
    def pose_boss_death(a, p):
        if p < 0.45:
            # Collapses onto both knees clutching chest
            u = p / 0.45
            e = u * u * (3.0 - 2.0 * u)
            hip_z = base_hips_z * (1.0 - e * 0.52)
            hip_x = -e * 24.0
            knee_b = -e * 115.0
            arm_in = e * 55.0
        elif p < 0.85:
            # Topples forward onto floor (Z = 0.25)
            u = (p - 0.45) / 0.40
            e = u * u
            hip_z = base_hips_z * 0.48 * (1.0 - e) + 0.28 * e
            hip_x = -24.0 - e * 62.0  # hits -86 deg face down!
            knee_b = -115.0 + e * 82.0
            arm_in = 55.0 - e * 25.0
        else:
            u = (p - 0.85) / 0.15
            hip_z = 0.28 + math.sin(u * math.pi) * 0.04
            hip_x = -86.0
            knee_b = -33.0 + u * 10.0
            arm_in = 30.0
        set_hips_world_z(a, hip_z, (0.0, min(p, 0.85) * 0.48))
        rot_world(a, "Hips", (hip_x, 0.0, 8.0 * p))
        rot_world(a, "Spine", (-12.0 * p, 0.0, 0.0))
        rot_world(a, "Head", (-18.0 * p, 15.0 * p, 0.0))
        rot_world(a, "LeftUpLeg", (26.0 * (1.0 - p * 0.6), 0.0, -10.0 * p))
        rot_world(a, "LeftLeg", (knee_b, 0.0, 0.0))
        rot_world(a, "RightUpLeg", (22.0 * (1.0 - p * 0.6), 0.0, 10.0 * p))
        rot_world(a, "RightLeg", (knee_b * 0.92, 0.0, 0.0))
        rot_world(a, "RightArm", (0.0, 48.0, arm_in))
        rot_world(a, "RightForeArm", (0.0, 0.0, 40.0))
        rot_world(a, "LeftArm", (0.0, -48.0, -arm_in))
        rot_world(a, "LeftForeArm", (0.0, 0.0, -40.0))

    built_warden = []
    for cname, nf, fn in [
        ("X04_Shockwave_Stomp", 30, pose_shockwave_stomp),
        ("X05_Boss_Melee_Slam", 23, pose_boss_melee),
        ("X06_Boss_Phase_Roar", 32, pose_boss_roar),
        ("X07_Boss_Death", 44, pose_boss_death),
    ]:
        built_warden.append(build_clip(arm, cname, nf, fn, step=2))
        print(f"  [WARDEN] Authored {cname} ({nf}f = {nf / FPS:.2f}s)", flush=True)

    # Register all 8 NLA tracks cleanly in exact index order (0..3 originals, 4..7 boss actions)
    arm.animation_data.action = None
    for act in orig_actions:
        tr = arm.animation_data.nla_tracks.new()
        tr.name = act.name
        st = tr.strips.new(act.name, int(act.frame_range[0]), act)
        st.action_frame_end = act.frame_range[1]
    for cname, nf, act in built_warden:
        tr = arm.animation_data.nla_tracks.new()
        tr.name = cname
        st = tr.strips.new(cname, 0, act)
        st.action_frame_end = nf
    arm.animation_data.use_nla = True
    reset_pose(arm)
    reset_pose(arm)
    bpy.ops.export_scene.gltf(
        filepath=str(dst),
        export_format="GLB",
        export_yup=True,
        export_image_format="JPEG",
        export_image_quality=84,
        export_materials="EXPORT",
        export_normals=True,
        export_animations=True,
        export_nla_strips=True,
        export_animation_mode="NLA_TRACKS",
    )
    print(f"  -> Exported {dst.name} ({dst.stat().st_size / 1024:.1f} KB)", flush=True)


def render_zombie_warden_lineup() -> None:
    """Renders visual verification lineup: Hazmat Run, Hazmat Attack, Shambler Feral, Hazmat Death, Warden Stomp!"""
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 1024
    scene.render.resolution_y = 512
    scene.world = bpy.data.worlds.new("Studio")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs[0].default_value = (0.03, 0.04, 0.055, 1.0)
    scene.world.node_tree.nodes["Background"].inputs[1].default_value = 0.7

    bpy.ops.mesh.primitive_plane_add(size=18.0, location=(0.0, 0.0, 0.0))

    # Lineup facing camera at Blender -Y (so zombies facing -Y need yaw=0, Warden facing +Y needs yaw=PI!)
    lineup = [
        (CHAR_DIR / "zombie_hazmat.glb", "A01_Run_Feral", 4, (-2.8, 0.0, 0.0), 0.25),
        (CHAR_DIR / "zombie_hazmat.glb", "A02_Attack_Lunge", 9, (-1.4, 0.0, 0.0), 0.15),
        (HERO_DIR / "lazarus_warden.glb", "X04_Shockwave_Stomp", 15, (0.2, 0.4, 0.0), math.pi - 0.12),
        (CHAR_DIR / "zombie_shambler.glb", "A01_Run_Feral", 5, (1.8, 0.0, 0.0), -0.20),
        (CHAR_DIR / "zombie_hazmat.glb", "A04_Death_Back", 24, (3.1, -0.2, 0.0), 0.35),
    ]
    for path, clip_sub, fr, loc, yaw in lineup:
        before_objs = set(scene.objects)
        before_acts = set(bpy.data.actions)
        bpy.ops.import_scene.gltf(filepath=str(path))
        added_objs = set(scene.objects) - before_objs
        added_acts = set(bpy.data.actions) - before_acts
        roots = [o for o in added_objs if o.parent is None]
        arm = next(o for o in added_objs if o.type == "ARMATURE")
        piv = bpy.data.objects.new(f"Piv_{clip_sub}", None)
        piv.location = loc
        piv.rotation_euler = (0.0, 0.0, yaw)
        scene.collection.objects.link(piv)
        for r in roots:
            r.parent = piv
        act = next((a for a in added_acts if clip_sub in a.name), None)
        if act:
            if not arm.animation_data:
                arm.animation_data_create()
            for tr in list(arm.animation_data.nla_tracks):
                arm.animation_data.nla_tracks.remove(tr)
            arm.animation_data.action = act
            if hasattr(arm.animation_data, "action_slot") and len(act.slots) > 0:
                arm.animation_data.action_slot = act.slots[0]
            scene.frame_set(fr)
            bpy.context.view_layer.update()
            # Bake current pose onto frame 0 so every character shows its target showcase frame simultaneously!
            pose_copy = {pb.name: (pb.location.copy(), pb.rotation_quaternion.copy(), pb.scale.copy()) for pb in arm.pose.bones}
            arm.animation_data.action = None
            for pb in arm.pose.bones:
                pb.rotation_mode = "QUATERNION"
                pb.location, pb.rotation_quaternion, pb.scale = pose_copy[pb.name]

    cam_d = bpy.data.cameras.new("LineupCam")
    cam_d.lens = 34.0
    cam = bpy.data.objects.new("LineupCam", cam_d)
    cam.location = (0.15, -6.2, 1.65)
    cam.rotation_euler = (Vector((0.15, 0.0, 1.25)) - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(cam)
    scene.camera = cam

    for nm, loc, en, col in [
        ("Key", (2.5, -5.5, 4.2), 700.0, (0.95, 0.96, 1.0)),
        ("Fill", (-3.5, -4.5, 2.2), 260.0, (0.65, 0.82, 1.0)),
        ("Rim", (0.0, 4.2, 3.0), 420.0, (1.0, 0.35, 0.16)),
    ]:
        ld = bpy.data.lights.new(nm, type="AREA")
        ld.energy = en
        ld.color = col
        ld.size = 3.5
        lo = bpy.data.objects.new(nm, ld)
        lo.location = loc
        lo.rotation_euler = (Vector((0.0, 0.0, 1.2)) - lo.location).to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(lo)

    out_png = PREVIEW_DIR / "preview_zombies_and_warden_anims.png"
    scene.render.filepath = str(out_png)
    bpy.ops.render.render(write_still=True)
    print(f"  [PREVIEW] Rendered {out_png.name}", flush=True)


def main() -> None:
    haz_src = BACKUP_DIR / "zombie_hazmat.glb" if (BACKUP_DIR / "zombie_hazmat.glb").exists() else CHAR_DIR / "zombie_hazmat.glb"
    sham_src = BACKUP_DIR / "zombie_shambler.glb" if (BACKUP_DIR / "zombie_shambler.glb").exists() else CHAR_DIR / "zombie_shambler.glb"
    ward_src = (
        BACKUP_DIR / "lazarus_warden_env_polished.glb"
        if (BACKUP_DIR / "lazarus_warden_env_polished.glb").exists()
        else HERO_DIR / "lazarus_warden.glb"
    )

    author_zombie_rig(haz_src, CHAR_DIR / "zombie_hazmat.glb", lock_root_scale=0.01, base_hips_z=1.16, is_shambler=False)
    author_zombie_rig(sham_src, CHAR_DIR / "zombie_shambler.glb", lock_root_scale=None, base_hips_z=1.24, is_shambler=True)
    author_warden_boss(ward_src, HERO_DIR / "lazarus_warden.glb")
    render_zombie_warden_lineup()


if __name__ == "__main__":
    main()
