"""
Project Lazarus — Tactical Operator Rig & Multi-Clip Weapon Stance Authoring (Blender 5.3)
==========================================================================================
Authors 11 AAA tactical upper-body, crouch, downed, and Title hero stance clips directly onto
`native/assets/models/characters/soldier_rigged.glb` while preserving Mixamo's original
indices 0..3 (`Idle`, `Run`, `TPose`, `Walk`) 100% untouched for zero regressions!

Character Coordinate Convention in Blender (verified visually):
  - Character Front = +Y_blender (exports to +Z_gltf; Bevy rotates yaw + PI to face -Z)
  - Character Right = +X_blender (RightShoulder = +0.068, LeftShoulder = -0.068)
  - Character Up    = +Z_blender (+Y_gltf)

Uses an exact 2-bone analytical IK solver in Blender world space so BOTH `mixamorig:RightHand`
and `mixamorig:LeftHand` lock cleanly onto the pistol grip & handguard of every weapon using ONE
unified `WeaponSocket_R` transform on `mixamorig:RightHand`!

Exported Clips (alphabetically deterministic in glTF):
   0: Idle                 (Mixamo original, 1.967s)
   1: Run                  (Mixamo original, 0.700s, natural speed 3.50 m/s)
   2: TPose                (Mixamo original, 0.033s)
   3: Walk                 (Mixamo original, 1.033s, natural speed 1.66 m/s)
   4: X04_Rifle_LowReady   (Upper-body tactical low-ready carry + breathing, 2.0s)
   5: X05_Rifle_Aim        (Upper-body shouldered combat aim + subtle breathe, 1.6s)
   6: X06_Rifle_TacSprint  (Upper-body angled high-ready tactical sprint sway, 0.71s)
   7: X07_Pistol_Ready     (Upper-body two-handed Isosceles handgun stance, 1.8s)
   8: X08_Crouch_Idle      (Full-body athletic combat crouch + rifle ready, 1.8s)
   9: X09_Crouch_Walk      (Full-body tactical crouch stride, 0.92s, 1.35 m/s)
  10: X10_Downed_Bleedout  (Full-body grounded bleedout seated/propped pose, 2.2s)
  11: X11_Title_Pointman   (Title Alpha: hero low-ready stance + subtle scan, 2.4s)
  12: X12_Title_Overwatch  (Title Bravo: shouldered combat overwatch left, 2.6s)
  13: X13_Title_Kneel      (Title Charlie: one-knee tactical crouch aiming forward-right, 2.5s)
  14: X14_Title_RearGuard  (Title Delta: high-alert rear patrol ready, 2.8s)

Run headless:
  "C:/Program Files/Blender Foundation/Blender 5.3/blender.exe" --background --python assets_pipeline/build_operator_rig.py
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
WEP_DIR = ROOT / "native" / "assets" / "models" / "weapons"
BACKUP_SRC = Path(r"C:\Users\Goat\.gemini\antigravity\brain\29f3397c-c617-4385-9d28-b787c899181f\scratch\orig_backups\soldier_rigged.glb")
PREVIEW_DIR = Path(r"C:\Users\Goat\.gemini\antigravity\brain\29f3397c-c617-4385-9d28-b787c899181f\scratch\anim_previews")

FPS = 24.0
WEAPON_3P_SCALE = 1.12

# Weapon local coordinates in Blender (+X right, +Y barrel forward, +Z sights up):
RIFLE_GRIP_LOCAL_IN_WEP = Vector((0.0, -0.062, -0.058))
RIFLE_FOREND_LOCAL_IN_WEP = Vector((0.0, 0.210, -0.010))
PISTOL_GRIP_LOCAL_IN_WEP = Vector((0.0, -0.050, -0.052))
PISTOL_SUPPORT_LOCAL_IN_WEP = Vector((0.0, -0.030, -0.055))


def reset_pose(arm: bpy.types.Object) -> None:
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
        pb.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()


def set_bone_world_rot(arm: bpy.types.Object, bone_name: str, desired_world_rot: Matrix) -> None:
    pb = arm.pose.bones[bone_name]
    pb.rotation_mode = "QUATERNION"
    cur_m = (arm.matrix_world @ pb.matrix).to_3x3().normalized()
    delta_local = cur_m.transposed() @ desired_world_rot.normalized()
    pb.rotation_quaternion = (pb.rotation_quaternion @ delta_local.to_quaternion()).normalized()
    bpy.context.view_layer.update()


def rotate_bone_world_delta(arm: bpy.types.Object, bone_name: str, world_rot_quat: Quaternion) -> None:
    pb = arm.pose.bones[bone_name]
    pb.rotation_mode = "QUATERNION"
    cur_m = (arm.matrix_world @ pb.matrix).to_3x3().normalized()
    target_m = world_rot_quat.to_matrix() @ cur_m
    set_bone_world_rot(arm, bone_name, target_m)


def make_basis_y_up(y_dir: Vector, z_hint: Vector) -> Matrix:
    """Builds orthonormal 3x3 basis with column 1 (+Y) = y_dir, column 2 (+Z) near z_hint."""
    y = y_dir.normalized()
    x = y.cross(z_hint)
    if x.length < 1e-5:
        x = y.cross(Vector((1.0, 0.0, 0.0)))
    x.normalize()
    z = x.cross(y).normalized()
    return Matrix((
        (x.x, y.x, z.x),
        (x.y, y.y, z.y),
        (x.z, y.z, z.z),
    ))


def solve_2bone_ik(
    arm: bpy.types.Object,
    upper_name: str,
    lower_name: str,
    end_name: str,
    target_world: Vector,
    pole_world: Vector,
    upper_z_sign: float = 1.0,
) -> Vector:
    pb_u = arm.pose.bones[upper_name]
    pb_l = arm.pose.bones[lower_name]
    pb_e = arm.pose.bones[end_name]

    bpy.context.view_layer.update()
    A = arm.matrix_world @ pb_u.head
    B0 = arm.matrix_world @ pb_l.head
    C0 = arm.matrix_world @ pb_e.head
    L1 = (B0 - A).length
    L2 = (C0 - B0).length

    to_t = target_world - A
    d = max(0.02, min(to_t.length, L1 + L2 - 0.004))
    t_dir = to_t.normalized()

    pole_vec = pole_world - A
    bend_dir = pole_vec - t_dir * pole_vec.dot(t_dir)
    if bend_dir.length < 1e-4:
        bend_dir = Vector((0.0, 0.0, -1.0))
    bend_dir.normalize()

    cos_a = max(-1.0, min(1.0, (L1 * L1 + d * d - L2 * L2) / (2.0 * L1 * d)))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
    B = A + t_dir * (L1 * cos_a) + bend_dir * (L1 * sin_a)

    d1 = (B - A).normalized()
    d2 = (target_world - B).normalized()
    plane_z = bend_dir * upper_z_sign
    set_bone_world_rot(arm, upper_name, make_basis_y_up(d1, plane_z))
    set_bone_world_rot(arm, lower_name, make_basis_y_up(d2, plane_z))
    return B


def curl_fingers(arm: bpy.types.Object, side: str, curl_rad: float = 1.10, trigger_index: bool = False) -> None:
    pref = f"mixamorig:{side}Hand"
    for fname in ("Index", "Middle", "Ring", "Pinky"):
        c = curl_rad * (0.32 if (trigger_index and fname == "Index") else 1.0)
        for seg, mult in ((1, 0.72), (2, 0.95), (3, 0.65)):
            bn = f"{pref}{fname}{seg}"
            if bn in arm.pose.bones:
                pb = arm.pose.bones[bn]
                pb.rotation_mode = "QUATERNION"
                s = 1.0 if side == "Right" else -1.0
                pb.rotation_quaternion = Euler((c * mult * 0.25, 0.0, s * c * mult), "XYZ").to_quaternion()
    for seg, ang in ((1, 0.45), (2, 0.35), (3, 0.25)):
        bn = f"{pref}Thumb{seg}"
        if bn in arm.pose.bones:
            pb = arm.pose.bones[bn]
            pb.rotation_mode = "QUATERNION"
            s = 1.0 if side == "Right" else -1.0
            pb.rotation_quaternion = Euler((ang * 0.4, s * ang * 0.5, s * ang * 0.6), "XYZ").to_quaternion()


def rifle_world_matrix(origin: Vector, barrel_dir: Vector, up_hint: Vector = Vector((0.0, 0.0, 1.0))) -> Matrix:
    """
    Blender world matrix for an imported weapon `.glb`:
      +Y_blender = barrel forward (`barrel_dir`)
      +Z_blender = sights up (`up_hint`)
      +X_blender = weapon right (`barrel_dir x up_hint`)
    """
    y = barrel_dir.normalized()
    x = y.cross(up_hint).normalized()
    z = x.cross(y).normalized()
    return Matrix((
        (x.x, y.x, z.x, origin.x),
        (x.y, y.y, z.y, origin.y),
        (x.z, y.z, z.z, origin.z),
        (0.0, 0.0, 0.0, 1.0),
    ))


def pose_weapon_arms(
    arm: bpy.types.Object,
    wep_origin: Vector,
    barrel_dir: Vector,
    up_hint: Vector,
    is_pistol: bool = False,
    r_elbow_offset: Vector = Vector((0.32, -0.18, -0.24)),
    l_elbow_offset: Vector = Vector((-0.30, -0.10, -0.28)),
) -> Matrix:
    """Poses BOTH arms via exact 2-bone IK so RightHand & LeftHand lock cleanly onto the weapon in front (+Y)!"""
    mwep = rifle_world_matrix(wep_origin, barrel_dir, up_hint)
    w_scale = WEAPON_3P_SCALE
    grip_local = (PISTOL_GRIP_LOCAL_IN_WEP if is_pistol else RIFLE_GRIP_LOCAL_IN_WEP) * w_scale
    fore_local = (PISTOL_SUPPORT_LOCAL_IN_WEP if is_pistol else RIFLE_FOREND_LOCAL_IN_WEP) * w_scale

    wx = Vector((mwep[0][0], mwep[1][0], mwep[2][0])).normalized()  # weapon right
    wy = Vector((mwep[0][1], mwep[1][1], mwep[2][1])).normalized()  # barrel forward
    wz = Vector((mwep[0][2], mwep[1][2], mwep[2][2])).normalized()  # sights up

    grip_world = mwep @ grip_local
    fore_world = mwep @ fore_local

    # Wrists sit cleanly below palm centers (extra -2.4cm Z drop on left hand prevents armored gauntlet
    # from clipping wooden/polymer rifle receivers!)
    r_wrist = grip_world - wy * 0.055 - wz * 0.032 + wx * 0.018
    l_wrist = fore_world - wy * 0.038 - wz * 0.068 - wx * 0.022

    solve_2bone_ik(arm, "mixamorig:RightArm", "mixamorig:RightForeArm", "mixamorig:RightHand", r_wrist, r_wrist + r_elbow_offset, upper_z_sign=1.0)
    solve_2bone_ik(arm, "mixamorig:LeftArm", "mixamorig:LeftForeArm", "mixamorig:LeftHand", l_wrist, l_wrist + l_elbow_offset, upper_z_sign=-1.0)

    # Deterministic RightHand orientation relative to weapon frame (wx, wy, wz):
    # guarantees ONE universal WeaponSocket_R across ALL tactical clips!
    rhand_y = (wy * 0.94 - wz * 0.34).normalized()
    set_bone_world_rot(arm, "mixamorig:RightHand", make_basis_y_up(rhand_y, wz))

    # LeftHand cradles under forend curving slightly up-right
    lhand_y = (wy * 0.78 + wx * 0.52 + wz * 0.34).normalized()
    set_bone_world_rot(arm, "mixamorig:LeftHand", make_basis_y_up(lhand_y, -wz))

    curl_fingers(arm, "Right", curl_rad=1.05, trigger_index=True)
    curl_fingers(arm, "Left", curl_rad=0.88, trigger_index=False)
    return mwep


def set_hips_world_z(arm: bpy.types.Object, target_hips_z: float, shift_xy: tuple[float, float] = (0.0, 0.0)) -> None:
    pb = arm.pose.bones["mixamorig:Hips"]
    rest_z = (arm.matrix_world @ arm.data.bones["mixamorig:Hips"].head_local).z
    dz = target_hips_z - rest_z
    bm_inv = (arm.matrix_world @ arm.data.bones["mixamorig:Hips"].matrix_local).to_3x3().inverted()
    pb.location = bm_inv @ Vector((shift_xy[0], shift_xy[1], dz))
    bpy.context.view_layer.update()


def pose_legs_ik(
    arm: bpy.types.Object,
    l_foot_world: Vector,
    r_foot_world: Vector,
    l_knee_pole: Vector,
    r_knee_pole: Vector,
    l_foot_pitch_deg: float = 0.0,
    r_foot_pitch_deg: float = 0.0,
) -> None:
    # Mixamo UpLeg/Leg rest +Z points backward (-Y_blender), so upper_z_sign=-1.0 keeps hip/knee/ankle 100% untwisted!
    solve_2bone_ik(arm, "mixamorig:LeftUpLeg", "mixamorig:LeftLeg", "mixamorig:LeftFoot", l_foot_world, l_knee_pole, upper_z_sign=-1.0)
    solve_2bone_ik(arm, "mixamorig:RightUpLeg", "mixamorig:RightLeg", "mixamorig:RightFoot", r_foot_world, r_knee_pole, upper_z_sign=-1.0)
    # Mixamo Foot rest +Z points DOWN (-Z_blender), keeping boot soles planted flat on the floor!
    for side, pdeg in (("Left", l_foot_pitch_deg), ("Right", r_foot_pitch_deg)):
        bn = f"mixamorig:{side}Foot"
        pr = math.radians(pdeg)
        f_dir = Vector((0.0, math.cos(pr), math.sin(pr)))
        set_bone_world_rot(arm, bn, make_basis_y_up(f_dir, Vector((0.0, 0.0, -1.0))))


def keyframe_all_pose_bones(arm: bpy.types.Object, frame: int) -> None:
    for pb in arm.pose.bones:
        pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)
        if pb.name == "mixamorig:Hips":
            pb.keyframe_insert(data_path="location", frame=frame)


def build_action(arm: bpy.types.Object, name: str, num_frames: int, pose_fn) -> bpy.types.Action:
    act = bpy.data.actions.new(name=name)
    act.use_fake_user = True
    if not arm.animation_data:
        arm.animation_data_create()
    arm.animation_data.action = act
    for fr in range(0, num_frames + 1, 4):
        phase = fr / max(num_frames, 1)
        reset_pose(arm)
        pose_fn(arm, phase)
        keyframe_all_pose_bones(arm, fr)
    if num_frames % 4 != 0:
        reset_pose(arm)
        pose_fn(arm, 1.0)
        keyframe_all_pose_bones(arm, num_frames)
    track = arm.animation_data.nla_tracks.new()
    track.name = name
    strip = track.strips.new(name, 0, act)
    strip.action_frame_start = 0
    strip.action_frame_end = num_frames
    return act


def author_all_operator_clips(arm: bpy.types.Object) -> tuple[Vector, Quaternion]:
    if not arm.animation_data:
        arm.animation_data_create()
    for tr in list(arm.animation_data.nla_tracks):
        arm.animation_data.nla_tracks.remove(tr)
    orig_actions = sorted(list(bpy.data.actions), key=lambda a: a.name)
    for act in orig_actions:
        act.use_fake_user = True
        tr = arm.animation_data.nla_tracks.new()
        tr.name = act.name
        st = tr.strips.new(act.name, int(act.frame_range[0]), act)
        st.action_frame_end = act.frame_range[1]

    # Calibrate universal WeaponSocket_R transform from canonical forward Rifle_Aim pose (+Y front!)
    reset_pose(arm)
    mwep_ref = pose_weapon_arms(
        arm,
        wep_origin=Vector((0.10, 0.34, 1.38)),
        barrel_dir=Vector((-0.04, 0.998, -0.02)),
        up_hint=Vector((0.0, 0.0, 1.0)),
    )
    bpy.context.view_layer.update()
    pb_rh = arm.pose.bones["mixamorig:RightHand"]
    m_rh_world = arm.matrix_world @ pb_rh.matrix
    m_rh_no_scale = Matrix.Translation(m_rh_world.translation) @ m_rh_world.to_3x3().normalized().to_4x4()
    m_sock_metric = m_rh_no_scale.inverted() @ mwep_ref
    sock_loc_m = m_sock_metric.translation
    sock_quat_b = m_sock_metric.to_quaternion().normalized()
    print(f"  [SOCKET CALIBRATED] RightHand->Weapon Blender metric loc  = {[round(x, 4) for x in sock_loc_m]}", flush=True)
    print(f"  [SOCKET CALIBRATED] RightHand->Weapon Blender quat (wxyz) = {[round(x, 4) for x in sock_quat_b]}", flush=True)

    # Convert to exact Bevy/glTF child-of-RightHand coordinates!
    # In Blender: weapon +Y = barrel, +Z = up, +X = right.
    # In glTF/Bevy: weapon -Z = barrel, +Y = up, +X = right (rotated +90 deg X relative to Blender weapon!).
    # And Mixamo RightHand bone local axes in glTF are identical to Blender bone local axes EXCEPT
    # scaled by 0.01 (Character root scale), so child translation in RightHand space = sock_loc_m * 100!
    # Compute exact glTF local transform by mapping both RightHand and Weapon through Blender->glTF change of basis C:
    # C maps Blender (x, y, z) -> glTF (x, z, -y)
    C = Matrix((
        (1.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, 1.0, 0.0),
        (0.0, -1.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    ))
    # Note: Mixamo bone nodes in glTF keep Blender bone-local axes directly (Blender exporter does NOT C-conjugate
    # internal bone axes, only world root!). Wait: weapon mesh root IS C-transformed relative to Blender!
    # So M_wep_gltf_world = C @ M_wep_blender @ C^-1, and M_bone_gltf_world = C @ M_bone_blender (since bone local
    # matrix in glTF retains Y-along-bone!). Thus M_sock_gltf = M_bone_gltf_world^-1 @ M_wep_gltf_world
    # = M_bone_blender^-1 @ M_wep_blender @ C^-1 = m_sock_metric @ C^-1 !!
    m_sock_gltf = m_sock_metric @ C.inverted()
    gltf_t = m_sock_gltf.translation * 100.0  # multiply by 100 for Character's 0.01 scale!
    gltf_q = m_sock_gltf.to_quaternion().normalized()
    print(f"  [BEVY SOCKET] RightHand child translation (x100) = Vec3::new({gltf_t.x:.3}, {gltf_t.y:.3}, {gltf_t.z:.3})", flush=True)
    print(f"  [BEVY SOCKET] RightHand child rotation (xyzw)    = Quat::from_xyzw({gltf_q.x:.4}, {gltf_q.y:.4}, {gltf_q.z:.4}, {gltf_q.w:.4})", flush=True)

    # -------------------------------------------------------------------------
    # X04_Rifle_LowReady (2.0s = 48f): tactical patrol carry across front chest (+Y!)
    # -------------------------------------------------------------------------
    def pose_low_ready(a, p):
        br = math.sin(p * math.tau)
        # Forward lean toward +Y = negative X rotation; bladed tactical stance = slight +Z turn
        rotate_bone_world_delta(a, "mixamorig:Spine", Euler((math.radians(-4.0 + br * 1.2), 0.0, math.radians(-10.0)), "XYZ").to_quaternion())
        rotate_bone_world_delta(a, "mixamorig:Spine2", Euler((math.radians(-3.0 + br * 1.0), 0.0, math.radians(-6.0)), "XYZ").to_quaternion())
        rotate_bone_world_delta(a, "mixamorig:Head", Euler((math.radians(3.0), 0.0, math.radians(14.0)), "XYZ").to_quaternion())
        pose_weapon_arms(
            a,
            wep_origin=Vector((0.06, 0.30, 1.22 + br * 0.010)),
            barrel_dir=Vector((-0.44, 0.84, -0.32)),
            up_hint=Vector((-0.14, -0.10, 0.98)),
        )

    # -------------------------------------------------------------------------
    # X05_Rifle_Aim (1.58s = 38f): crisp shouldered combat aiming stance (+Y!)
    # -------------------------------------------------------------------------
    def pose_rifle_aim(a, p):
        br = math.sin(p * math.tau)
        rotate_bone_world_delta(a, "mixamorig:Spine", Euler((math.radians(-7.0), 0.0, math.radians(-18.0)), "XYZ").to_quaternion())
        rotate_bone_world_delta(a, "mixamorig:Spine2", Euler((math.radians(-4.0 + br * 0.8), 0.0, math.radians(-10.0)), "XYZ").to_quaternion())
        rotate_bone_world_delta(a, "mixamorig:Head", Euler((math.radians(6.0), math.radians(-5.0), math.radians(26.0)), "XYZ").to_quaternion())
        pose_weapon_arms(
            a,
            wep_origin=Vector((0.08, 0.34, 1.38 + br * 0.006)),
            barrel_dir=Vector((-0.04, 0.998, -0.02)),
            up_hint=Vector((0.0, 0.0, 1.0)),
            r_elbow_offset=Vector((0.24, -0.18, -0.26)),
        )

    # -------------------------------------------------------------------------
    # X06_Rifle_TacSprint (0.71s = 17f): aggressive diagonal high-ready sprint (+Y!)
    # -------------------------------------------------------------------------
    def pose_tac_sprint(a, p):
        sw = math.sin(p * math.tau)
        sw2 = math.cos(p * math.tau * 2.0)
        rotate_bone_world_delta(a, "mixamorig:Spine", Euler((math.radians(-13.0), 0.0, math.radians(-8.0 + sw * 4.0)), "XYZ").to_quaternion())
        rotate_bone_world_delta(a, "mixamorig:Spine2", Euler((math.radians(-7.0), 0.0, math.radians(-8.0 + sw * 5.0)), "XYZ").to_quaternion())
        rotate_bone_world_delta(a, "mixamorig:Head", Euler((math.radians(15.0), 0.0, math.radians(14.0 - sw * 6.0)), "XYZ").to_quaternion())
        pose_weapon_arms(
            a,
            wep_origin=Vector((0.04 + sw * 0.032, 0.32, 1.28 + sw2 * 0.020)),
            barrel_dir=Vector((-0.62, 0.68, 0.38)),
            up_hint=Vector((-0.26, -0.22, 0.94)),
        )

    # -------------------------------------------------------------------------
    # X07_Pistol_Ready (1.79s = 43f): two-handed Isosceles handgun stance (+Y!)
    # -------------------------------------------------------------------------
    def pose_pistol_ready(a, p):
        br = math.sin(p * math.tau)
        rotate_bone_world_delta(a, "mixamorig:Spine", Euler((math.radians(-5.0), 0.0, math.radians(-6.0)), "XYZ").to_quaternion())
        rotate_bone_world_delta(a, "mixamorig:Spine2", Euler((math.radians(-3.0 + br * 0.8), 0.0, math.radians(-4.0)), "XYZ").to_quaternion())
        rotate_bone_world_delta(a, "mixamorig:Head", Euler((math.radians(5.0), 0.0, math.radians(10.0)), "XYZ").to_quaternion())
        pose_weapon_arms(
            a,
            wep_origin=Vector((0.02, 0.50, 1.38 + br * 0.008)),
            barrel_dir=Vector((0.0, 0.998, -0.02)),
            up_hint=Vector((0.0, 0.0, 1.0)),
            is_pistol=True,
            r_elbow_offset=Vector((0.26, -0.24, -0.24)),
            l_elbow_offset=Vector((-0.26, -0.24, -0.24)),
        )

    # -------------------------------------------------------------------------
    # X08_Crouch_Idle (1.79s = 43f): athletic combat crouch + rifle ready (+Y!)
    # -------------------------------------------------------------------------
    def pose_crouch_idle(a, p):
        br = math.sin(p * math.tau)
        set_hips_world_z(a, 0.68 + br * 0.010, (0.0, -0.04))
        pose_legs_ik(
            a,
            l_foot_world=Vector((-0.16, 0.22, 0.132)),
            r_foot_world=Vector((0.18, -0.16, 0.132)),
            l_knee_pole=Vector((-0.26, 0.78, 0.54)),
            r_knee_pole=Vector((0.32, 0.35, 0.44)),
        )
        rotate_bone_world_delta(a, "mixamorig:Spine", Euler((math.radians(-11.0), 0.0, math.radians(-14.0)), "XYZ").to_quaternion())
        rotate_bone_world_delta(a, "mixamorig:Spine2", Euler((math.radians(-5.0), 0.0, math.radians(-8.0)), "XYZ").to_quaternion())
        rotate_bone_world_delta(a, "mixamorig:Head", Euler((math.radians(13.0), 0.0, math.radians(20.0)), "XYZ").to_quaternion())
        pose_weapon_arms(
            a,
            wep_origin=Vector((0.07, 0.38, 1.02 + br * 0.008)),
            barrel_dir=Vector((-0.06, 0.995, -0.03)),
            up_hint=Vector((0.0, 0.0, 1.0)),
        )

    # -------------------------------------------------------------------------
    # X09_Crouch_Walk (0.92s = 22f): low combat crouch stride (+Y!)
    # -------------------------------------------------------------------------
    def pose_crouch_walk(a, p):
        ang = p * math.tau
        s1 = math.sin(ang)
        c1 = math.cos(ang)
        set_hips_world_z(a, 0.70 + abs(c1) * 0.032, (s1 * 0.02, -0.02))
        l_y = 0.05 + s1 * 0.28
        l_z = 0.132 + max(0.0, c1) * 0.09
        r_y = 0.05 - s1 * 0.28
        r_z = 0.132 + max(0.0, -c1) * 0.09
        pose_legs_ik(
            a,
            l_foot_world=Vector((-0.14, l_y, l_z)),
            r_foot_world=Vector((0.14, r_y, r_z)),
            l_knee_pole=Vector((-0.24, l_y + 0.55, 0.52)),
            r_knee_pole=Vector((0.24, r_y + 0.55, 0.52)),
        )
        rotate_bone_world_delta(a, "mixamorig:Spine", Euler((math.radians(-13.0), 0.0, math.radians(-12.0 + s1 * 4.0)), "XYZ").to_quaternion())
        rotate_bone_world_delta(a, "mixamorig:Head", Euler((math.radians(11.0), 0.0, math.radians(12.0)), "XYZ").to_quaternion())
        pose_weapon_arms(
            a,
            wep_origin=Vector((0.07, 0.38, 1.04 + abs(c1) * 0.018)),
            barrel_dir=Vector((-0.08, 0.99, -0.04)),
            up_hint=Vector((0.0, 0.0, 1.0)),
        )

    # -------------------------------------------------------------------------
    # X10_Downed_Bleedout (2.21s = 53f): collapsed seated propped on left arm (+Y front!)
    # -------------------------------------------------------------------------
    def pose_downed(a, p):
        br = math.sin(p * math.tau)
        set_hips_world_z(a, 0.24, (0.0, -0.08))
        rotate_bone_world_delta(a, "mixamorig:Hips", Euler((math.radians(38.0), 0.0, math.radians(-10.0)), "XYZ").to_quaternion())
        pose_legs_ik(
            a,
            l_foot_world=Vector((-0.22, 0.68, 0.132)),
            r_foot_world=Vector((0.26, 0.54, 0.132)),
            l_knee_pole=Vector((-0.38, 0.45, 0.52)),
            r_knee_pole=Vector((0.42, 0.35, 0.44)),
        )
        rotate_bone_world_delta(a, "mixamorig:Spine", Euler((math.radians(-16.0 + br * 3.0), 0.0, math.radians(6.0)), "XYZ").to_quaternion())
        rotate_bone_world_delta(a, "mixamorig:Spine2", Euler((math.radians(-12.0 + br * 2.5), 0.0, math.radians(4.0)), "XYZ").to_quaternion())
        rotate_bone_world_delta(a, "mixamorig:Head", Euler((math.radians(-14.0), 0.0, math.radians(4.0)), "XYZ").to_quaternion())
        pose_weapon_arms(
            a,
            wep_origin=Vector((0.12, 0.36, 0.58 + br * 0.015)),
            barrel_dir=Vector((-0.08, 0.96, 0.24)),
            up_hint=Vector((0.0, 0.0, 1.0)),
            is_pistol=True,
        )
        # Prop left hand cleanly onto floor behind hip
        solve_2bone_ik(a, "mixamorig:LeftArm", "mixamorig:LeftForeArm", "mixamorig:LeftHand", Vector((-0.32, -0.24, 0.08)), Vector((-0.52, -0.36, 0.36)), upper_z_sign=-1.0)

    # -------------------------------------------------------------------------
    # X11_Title_Pointman (2.42s = 58f): Alpha hero low-ready stance (front center!)
    # -------------------------------------------------------------------------
    def pose_title_pointman(a, p):
        br = math.sin(p * math.tau)
        scan = math.sin(p * math.tau * 0.5)
        set_hips_world_z(a, 1.02 + br * 0.008, (0.0, 0.0))
        pose_legs_ik(
            a,
            l_foot_world=Vector((-0.18, 0.14, 0.132)),
            r_foot_world=Vector((0.19, -0.12, 0.132)),
            l_knee_pole=Vector((-0.24, 0.60, 0.56)),
            r_knee_pole=Vector((0.26, 0.35, 0.56)),
        )
        rotate_bone_world_delta(a, "mixamorig:Spine", Euler((math.radians(-3.0), 0.0, math.radians(-14.0)), "XYZ").to_quaternion())
        rotate_bone_world_delta(a, "mixamorig:Spine2", Euler((math.radians(-2.0 + br * 1.0), 0.0, math.radians(-6.0)), "XYZ").to_quaternion())
        rotate_bone_world_delta(a, "mixamorig:Head", Euler((math.radians(3.0), 0.0, math.radians(18.0 + scan * 5.0)), "XYZ").to_quaternion())
        pose_weapon_arms(
            a,
            wep_origin=Vector((0.075, 0.35, 1.245 + br * 0.008)),
            barrel_dir=Vector((-0.44, 0.86, -0.24)),
            up_hint=Vector((-0.14, -0.08, 0.98)),
        )

    # -------------------------------------------------------------------------
    # X12_Title_Overwatch (2.58s = 62f): Bravo shouldered combat overwatch left!
    # -------------------------------------------------------------------------
    def pose_title_overwatch(a, p):
        br = math.sin(p * math.tau)
        set_hips_world_z(a, 1.00 + br * 0.006, (0.0, 0.0))
        pose_legs_ik(
            a,
            l_foot_world=Vector((-0.20, 0.18, 0.132)),
            r_foot_world=Vector((0.16, -0.18, 0.132)),
            l_knee_pole=Vector((-0.30, 0.68, 0.56)),
            r_knee_pole=Vector((0.28, 0.30, 0.56)),
        )
        rotate_bone_world_delta(a, "mixamorig:Spine", Euler((math.radians(-6.0), 0.0, math.radians(-20.0)), "XYZ").to_quaternion())
        rotate_bone_world_delta(a, "mixamorig:Spine2", Euler((math.radians(-4.0 + br * 0.8), 0.0, math.radians(-10.0)), "XYZ").to_quaternion())
        rotate_bone_world_delta(a, "mixamorig:Head", Euler((math.radians(6.0), math.radians(-4.0), math.radians(26.0)), "XYZ").to_quaternion())
        pose_weapon_arms(
            a,
            wep_origin=Vector((0.075, 0.35, 1.38 + br * 0.006)),
            barrel_dir=Vector((-0.12, 0.990, 0.05)),
            up_hint=Vector((0.0, 0.0, 1.0)),
            r_elbow_offset=Vector((0.24, -0.18, -0.26)),
        )

    # -------------------------------------------------------------------------
    # X13_Title_Kneel (2.50s = 60f): Charlie ONE-KNEE TACTICAL CROUCH!
    # -------------------------------------------------------------------------
    def pose_title_kneel(a, p):
        br = math.sin(p * math.tau)
        set_hips_world_z(a, 0.56 + br * 0.006, (0.02, -0.04))
        pose_legs_ik(
            a,
            l_foot_world=Vector((-0.18, 0.36, 0.132)),
            r_foot_world=Vector((0.16, -0.44, 0.132)),
            l_knee_pole=Vector((-0.24, 0.82, 0.58)),
            r_knee_pole=Vector((0.24, 0.18, 0.06)),
            r_foot_pitch_deg=-55.0,
        )
        rotate_bone_world_delta(a, "mixamorig:Spine", Euler((math.radians(-8.0), 0.0, math.radians(-18.0)), "XYZ").to_quaternion())
        rotate_bone_world_delta(a, "mixamorig:Spine2", Euler((math.radians(-4.0 + br * 0.8), 0.0, math.radians(-10.0)), "XYZ").to_quaternion())
        rotate_bone_world_delta(a, "mixamorig:Head", Euler((math.radians(10.0), math.radians(-3.0), math.radians(32.0)), "XYZ").to_quaternion())
        pose_weapon_arms(
            a,
            wep_origin=Vector((0.075, 0.38, 0.95 + br * 0.006)),
            barrel_dir=Vector((-0.18, 0.980, 0.04)),
            up_hint=Vector((0.0, 0.0, 1.0)),
            r_elbow_offset=Vector((0.24, -0.18, -0.24)),
        )

    # -------------------------------------------------------------------------
    # X14_Title_RearGuard (2.79s = 67f): Delta high-alert rear patrol ready!
    # -------------------------------------------------------------------------
    def pose_title_rearguard(a, p):
        br = math.sin(p * math.tau)
        scan = math.sin(p * math.tau)
        set_hips_world_z(a, 1.03 + br * 0.008, (0.0, 0.0))
        pose_legs_ik(
            a,
            l_foot_world=Vector((-0.18, -0.08, 0.132)),
            r_foot_world=Vector((0.18, 0.10, 0.132)),
            l_knee_pole=Vector((-0.24, 0.42, 0.56)),
            r_knee_pole=Vector((0.26, 0.58, 0.56)),
        )
        rotate_bone_world_delta(a, "mixamorig:Spine", Euler((math.radians(-2.0), 0.0, math.radians(-10.0)), "XYZ").to_quaternion())
        rotate_bone_world_delta(a, "mixamorig:Spine2", Euler((math.radians(-2.0 + br * 1.0), 0.0, math.radians(-4.0)), "XYZ").to_quaternion())
        rotate_bone_world_delta(a, "mixamorig:Head", Euler((math.radians(4.0), 0.0, math.radians(10.0 + scan * 7.0)), "XYZ").to_quaternion())
        pose_weapon_arms(
            a,
            wep_origin=Vector((0.06, 0.31, 1.24 + br * 0.008)),
            barrel_dir=Vector((-0.55, 0.78, -0.26)),
            up_hint=Vector((-0.20, -0.12, 0.97)),
        )

    clips = [
        ("X04_Rifle_LowReady", 48, pose_low_ready),
        ("X05_Rifle_Aim", 38, pose_rifle_aim),
        ("X06_Rifle_TacSprint", 17, pose_tac_sprint),
        ("X07_Pistol_Ready", 43, pose_pistol_ready),
        ("X08_Crouch_Idle", 43, pose_crouch_idle),
        ("X09_Crouch_Walk", 22, pose_crouch_walk),
        ("X10_Downed_Bleedout", 53, pose_downed),
        ("X11_Title_Pointman", 58, pose_title_pointman),
        ("X12_Title_Overwatch", 62, pose_title_overwatch),
        ("X13_Title_Kneel", 60, pose_title_kneel),
        ("X14_Title_RearGuard", 67, pose_title_rearguard),
    ]
    for cname, nframes, fn in clips:
        build_action(arm, cname, nframes, fn)
        print(f"  [OP RIG] Authored {cname} ({nframes}f = {nframes / FPS:.2f}s)", flush=True)

    arm.animation_data.action = None
    reset_pose(arm)
    return sock_loc_m, sock_quat_b


def render_operator_preview(sock_loc_m: Vector, sock_quat_b: Quaternion) -> None:
    """Renders front-facing 4-operator Title V-formation with ACTUAL rifles mounted onto `mixamorig:RightHand`!"""
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 960
    scene.render.resolution_y = 540
    scene.world = bpy.data.worlds.new("Studio")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs[0].default_value = (0.035, 0.048, 0.068, 1.0)
    scene.world.node_tree.nodes["Background"].inputs[1].default_value = 0.7

    bpy.ops.mesh.primitive_plane_add(size=12.0, location=(0.0, 0.0, 0.0))

    # Stage 4 operators facing +Y toward front hero camera (offset Delta clearly visible between Alpha & Charlie!)
    staging = [
        ("X11_Title_Pointman", "m14.glb", (-0.10, 0.65, 0.0), -0.08),
        ("X12_Title_Overwatch", "stg44.glb", (-1.22, -0.10, 0.0), 0.22),
        ("X13_Title_Kneel", "galil.glb", (1.22, 0.10, 0.0), -0.58),
        ("X14_Title_RearGuard", "stakeout.glb", (0.58, -1.05, 0.0), -0.06),
    ]
    for clip_name, wep_file, loc, yaw in staging:
        before_objs = set(scene.objects)
        before_acts = set(bpy.data.actions)
        bpy.ops.import_scene.gltf(filepath=str(CHAR_DIR / "soldier_rigged.glb"))
        added_objs = set(scene.objects) - before_objs
        added_acts = set(bpy.data.actions) - before_acts
        arm = next(o for o in added_objs if o.type == "ARMATURE")
        arm.location = loc
        arm.rotation_euler = (0.0, 0.0, yaw)
        act = next((a for a in added_acts if clip_name in a.name), None)
        if act:
            if not arm.animation_data:
                arm.animation_data_create()
            for tr in list(arm.animation_data.nla_tracks):
                arm.animation_data.nla_tracks.remove(tr)
            arm.animation_data.action = act
            if hasattr(arm.animation_data, "action_slot") and len(act.slots) > 0:
                arm.animation_data.action_slot = act.slots[0]
        scene.frame_set(12)
        bpy.context.view_layer.update()

        pb_rh = arm.pose.bones["mixamorig:RightHand"]
        m_rh_w = arm.matrix_world @ pb_rh.matrix
        m_rh_unit = Matrix.Translation(m_rh_w.translation) @ m_rh_w.to_3x3().normalized().to_4x4()
        m_sock = Matrix.Translation(sock_loc_m) @ sock_quat_b.to_matrix().to_4x4()
        m_wep_world = m_rh_unit @ m_sock

        w_before = set(scene.objects)
        bpy.ops.import_scene.gltf(filepath=str(WEP_DIR / wep_file))
        imported_w = [wo for wo in (set(scene.objects) - w_before) if wo.parent is None]
        w_root = bpy.data.objects.new(f"Wep_{clip_name}", None)
        w_root.matrix_world = m_wep_world
        w_root.scale = (WEAPON_3P_SCALE, WEAPON_3P_SCALE, WEAPON_3P_SCALE)
        scene.collection.objects.link(w_root)
        for wo in imported_w:
            wo.parent = w_root

    # Front hero camera looking back at the +Y facing armed fireteam!
    cam_d = bpy.data.cameras.new("TitleCam")
    cam_d.lens = 36.0
    cam = bpy.data.objects.new("TitleCam", cam_d)
    cam.location = (0.0, 3.85, 1.36)
    cam.rotation_euler = (Vector((0.0, -0.15, 1.04)) - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(cam)
    scene.camera = cam

    for nm, loc, en, col in [
        ("Key", (2.4, 3.6, 3.4), 460.0, (0.94, 0.96, 1.0)),
        ("WarmFill", (-2.6, 2.6, 1.9), 180.0, (1.0, 0.72, 0.48)),
        ("CrimsonRim", (0.2, -3.4, 2.3), 280.0, (0.98, 0.28, 0.18)),
    ]:
        ld = bpy.data.lights.new(nm, type="AREA")
        ld.energy = en
        ld.color = col
        ld.size = 2.5
        lo = bpy.data.objects.new(nm, ld)
        lo.location = loc
        lo.rotation_euler = (Vector((0.0, 0.0, 1.1)) - lo.location).to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(lo)

    out_png = PREVIEW_DIR / "preview_operators_title_4armed.png"
    scene.render.filepath = str(out_png)
    bpy.ops.render.render(write_still=True)
    print(f"  [PREVIEW] Rendered {out_png.name}", flush=True)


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


def grade_dark_ops_armor() -> None:
    """
    Grades bright cream-white Mixamo stormtrooper armor into gritty Tier-1 dark-ops tactical
    slate-charcoal plates (#3C444E) + dark matte undersuit + muted crimson/slate tactical markings!
    """
    for img in list(bpy.data.images):
        nm = img.name.lower()
        if "vanguard" in nm and "diffuse" in nm:
            _ = img.pixels[0]
            px = np.array(img.pixels[:], dtype=np.float32).reshape(-1, 4)
            r, g, b = px[:, 0], px[:, 1], px[:, 2]
            lum = 0.299 * r + 0.587 * g + 0.114 * b
            sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
            # Desaturate warm cream armor & pull into gritty cool gunmetal-slate; keep subtle tactical accents!
            neutral_r = lum * 0.44
            neutral_g = lum * 0.48
            neutral_b = lum * 0.53
            # Preserve ~45% of strong red/cyan markings darkened for realistic military contrast
            keep_chroma = np.clip((sat - 0.10) * 3.5, 0.0, 0.65)
            px[:, 0] = np.clip(neutral_r * (1.0 - keep_chroma) + r * 0.46 * keep_chroma, 0.015, 0.62)
            px[:, 1] = np.clip(neutral_g * (1.0 - keep_chroma) + g * 0.46 * keep_chroma, 0.018, 0.62)
            px[:, 2] = np.clip(neutral_b * (1.0 - keep_chroma) + b * 0.50 * keep_chroma, 0.022, 0.65)
            img.pixels.foreach_set(px.ravel())

            tmp_dir = Path(tempfile.gettempdir()) / "lazarus_op_tex"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            tmp_jpg = tmp_dir / "operator_darkops_diffuse.jpg"
            bpy.context.scene.render.image_settings.file_format = "JPEG"
            bpy.context.scene.render.image_settings.quality = 88
            img.filepath_raw = str(tmp_jpg)
            img.file_format = "JPEG"
            img.save()
            img2 = bpy.data.images.load(str(tmp_jpg), check_existing=False)
            img2.name = "Operator_DarkOps_Diffuse"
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
            print("  [OP RIG] Graded operator armor diffuse to dark-ops slate-charcoal", flush=True)


def main() -> None:
    src = BACKUP_SRC if BACKUP_SRC.exists() else (CHAR_DIR / "soldier_rigged.glb")
    print(f"[OP RIG] Loading clean source: {src}", flush=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.render.fps = int(FPS)
    bpy.ops.import_scene.gltf(filepath=str(src))
    arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    arm.data.pose_position = "POSE"

    strip_extra_uvs_and_junk()
    grade_dark_ops_armor()
    sock_loc_m, sock_quat_b = author_all_operator_clips(arm)

    out_glb = CHAR_DIR / "soldier_rigged.glb"
    bpy.ops.export_scene.gltf(
        filepath=str(out_glb),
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
    print(f"[OP RIG] Exported {out_glb.name} ({out_glb.stat().st_size / 1024:.1f} KB)", flush=True)
    render_operator_preview(sock_loc_m, sock_quat_b)


if __name__ == "__main__":
    main()
