//! True AAA 3rd-Person Operator Animation, Dual-Layer Bone Masking, Stride Synchronization,
//! Real `mixamorig:RightHand` Weapon Bone-Socket Attachment & Post-Anim Aim/Recoil Bone Pass.

use bevy::animation::AnimationTarget;
use bevy::gltf::GltfAssetLabel;
use bevy::prelude::*;

use crate::animation::springs::SpringF32;
use crate::animation::transitions::LayeredAnimTransitions;
use crate::core::components::{
    OperatorBody, OperatorIffMarker, PaPWeaponTarget,
};
use crate::core::events::{MatchResetEvent, WeaponFireEvent};
use crate::core::state::{GameMode, GameWorldState};
use crate::weapons::{get_weapon_spec, WeaponId};

const MASK_LOWER_BODY: u32 = 0;
const MASK_UPPER_BODY: u32 = 1;

// Measured natural cycle speeds & durations from `soldier_rigged.glb`
const SOLDIER_IDLE_DUR: f32 = 1.967;
const SOLDIER_WALK_DUR: f32 = 1.033;
const SOLDIER_RUN_DUR: f32 = 0.700;
const SOLDIER_WALK_NATURAL_SPEED: f32 = 1.66;
const SOLDIER_RUN_NATURAL_SPEED: f32 = 3.50;
const SOLDIER_CROUCH_WALK_NATURAL_SPEED: f32 = 1.35;

// Numerically verified glTF/Bevy child transform on `mixamorig:RightHand`
// (compensates `Character`'s 0.01 root scale -> 100.0 * 1.12 = 112.0!).
const SOCKET_POS_RH: Vec3 = Vec3::new(-1.8, 8.4, 13.4);
const SOCKET_ROT_RH: Quat = Quat::from_xyzw(0.8186, 0.0, 0.0, 0.5744);
const SOCKET_SCALE_RIFLE: f32 = 112.0;
const SOCKET_SCALE_PISTOL: f32 = 108.0;

#[derive(Resource)]
pub struct SoldierAnimLibrary {
    pub graph: Handle<AnimationGraph>,
    pub masks_registered: bool,
    // Lower-body masked clips (Hips + Legs)
    pub idle: AnimationNodeIndex,
    pub walk: AnimationNodeIndex,
    pub run: AnimationNodeIndex,
    // Upper-body masked clips (Spine + Head + Arms + Hands)
    pub rifle_low_ready: AnimationNodeIndex,
    pub rifle_aim: AnimationNodeIndex,
    pub rifle_tac_sprint: AnimationNodeIndex,
    pub pistol_ready: AnimationNodeIndex,
    // Full-body unmasked clips (Crouch / Downed / 4 Hero Title Stances)
    pub crouch_idle: AnimationNodeIndex,
    pub crouch_walk: AnimationNodeIndex,
    pub downed: AnimationNodeIndex,
    pub title_poses: [AnimationNodeIndex; 4],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LocoState {
    Idle,
    Walk,
    Run,
    CrouchIdle,
    CrouchWalk,
    Downed,
    Title,
}

#[derive(Component)]
pub struct SoldierAnimBound {
    pub op_idx: usize,
    loco_state: LocoState,
    full_override_blend: f32,
    // Cached bone entities for zero-cost `PostAnimBonePass`
    pub spine: Option<Entity>,
    pub spine1: Option<Entity>,
    pub spine2: Option<Entity>,
    pub head: Option<Entity>,
    pub right_arm: Option<Entity>,
    // Procedural upper-body springs
    pub aim_pitch_spring: SpringF32,
    pub fire_kick_spring: SpringF32,
}

#[derive(Component)]
pub struct OperatorWeaponSocket {
    pub op_idx: usize,
    pub mounted: Option<(WeaponId, u8)>,
    pub visual_child: Option<Entity>,
}

#[derive(Component)]
pub struct OperatorWeaponVisual;

/// Startup system (`StartupSet::AttachSubsystems`): builds the dual-layer masked `AnimationGraph`
/// referencing all 15 verified clips (`0..14`) inside `soldier_rigged.glb`.
pub fn init_soldier_anim_library(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    mut anim_graphs: ResMut<Assets<AnimationGraph>>,
) {
    let glb = "models/characters/soldier_rigged.glb";
    let mut g = AnimationGraph::new();

    // Lower-body blend node masks OUT upper body (1 << MASK_UPPER_BODY)
    let lower_node = g.add_blend_with_mask(1 << MASK_UPPER_BODY, 1.0, g.root);
    // Upper-body blend node masks OUT lower body (1 << MASK_LOWER_BODY)
    let upper_node = g.add_blend_with_mask(1 << MASK_LOWER_BODY, 1.0, g.root);
    // Full-body unmasked sibling overrides both when weight > 0
    let full_node = g.add_blend(1.0, g.root);

    let load_clip = |idx: usize| asset_server.load(GltfAssetLabel::Animation(idx).from_asset(glb));

    let idle = g.add_clip(load_clip(0), 1.0, lower_node);
    let run = g.add_clip(load_clip(1), 1.0, lower_node);
    let walk = g.add_clip(load_clip(3), 1.0, lower_node);

    let rifle_low_ready = g.add_clip(load_clip(4), 1.0, upper_node);
    let rifle_aim = g.add_clip(load_clip(5), 1.0, upper_node);
    let rifle_tac_sprint = g.add_clip(load_clip(6), 1.0, upper_node);
    let pistol_ready = g.add_clip(load_clip(7), 1.0, upper_node);

    let crouch_idle = g.add_clip(load_clip(8), 1.0, full_node);
    let crouch_walk = g.add_clip(load_clip(9), 1.0, full_node);
    let downed = g.add_clip(load_clip(10), 1.0, full_node);
    let title_poses = [
        g.add_clip(load_clip(11), 1.0, full_node),
        g.add_clip(load_clip(12), 1.0, full_node),
        g.add_clip(load_clip(13), 1.0, full_node),
        g.add_clip(load_clip(14), 1.0, full_node),
    ];

    commands.insert_resource(SoldierAnimLibrary {
        graph: anim_graphs.add(g),
        masks_registered: false,
        idle,
        walk,
        run,
        rifle_low_ready,
        rifle_aim,
        rifle_tac_sprint,
        pistol_ready,
        crouch_idle,
        crouch_walk,
        downed,
        title_poses,
    });
}

/// Binds newly spawned `soldier_rigged.glb` `AnimationPlayer`s, registers exact `AnimationTargetId`
/// Lower/Upper mask groups once, caches spine/head/arm bones, and spawns `OperatorWeaponSocket`
/// directly on `mixamorig:RightHand`!
pub fn bind_operator_rigs(
    mut commands: Commands,
    mut lib: ResMut<SoldierAnimLibrary>,
    mut anim_graphs: ResMut<Assets<AnimationGraph>>,
    parents: Query<&Parent>,
    op_bodies: Query<&OperatorBody>,
    targets_q: Query<(Entity, &Name, &AnimationTarget)>,
    mut unbound_players: Query<(Entity, &mut AnimationPlayer), Without<SoldierAnimBound>>,
) {
    for (player_ent, mut player) in unbound_players.iter_mut() {
        let mut cur = player_ent;
        let mut found_idx = None;
        for _ in 0..8 {
            if let Ok(ob) = op_bodies.get(cur) {
                found_idx = Some(ob.idx);
                break;
            }
            if let Ok(p) = parents.get(cur) {
                cur = p.get();
            } else {
                break;
            }
        }
        let Some(op_idx) = found_idx else {
            continue;
        };

        // Gather all `AnimationTarget` bone entities belonging to THIS player
        let mut spine = None;
        let mut spine1 = None;
        let mut spine2 = None;
        let mut head = None;
        let mut right_arm = None;
        let mut right_hand = None;
        let mut lower_ids = Vec::with_capacity(12);
        let mut upper_ids = Vec::with_capacity(42);

        for (bone_ent, name, target) in targets_q.iter() {
            if target.player != player_ent {
                continue;
            }
            let s = name.as_str();
            let is_lower = s.contains("Hips")
                || s.contains("UpLeg")
                || s.contains("Leg")
                || s.contains("Foot")
                || s.contains("Toe");
            if is_lower {
                lower_ids.push(target.id);
            } else {
                upper_ids.push(target.id);
            }

            if s == "mixamorig:Spine" {
                spine = Some(bone_ent);
            } else if s == "mixamorig:Spine1" {
                spine1 = Some(bone_ent);
            } else if s == "mixamorig:Spine2" {
                spine2 = Some(bone_ent);
            } else if s == "mixamorig:Head" {
                head = Some(bone_ent);
            } else if s == "mixamorig:RightArm" {
                right_arm = Some(bone_ent);
            } else if s == "mixamorig:RightHand" {
                right_hand = Some(bone_ent);
            }
        }

        // Wait a tick if scene hierarchy children haven't finished attaching yet
        if right_hand.is_none() {
            continue;
        }

        // Register exact Lower/Upper bone mask groups once onto the shared AnimationGraph!
        if !lib.masks_registered && !lower_ids.is_empty() && !upper_ids.is_empty() {
            if let Some(graph) = anim_graphs.get_mut(&lib.graph) {
                for id in lower_ids {
                    graph.add_target_to_mask_group(id, MASK_LOWER_BODY);
                }
                for id in upper_ids {
                    graph.add_target_to_mask_group(id, MASK_UPPER_BODY);
                }
                lib.masks_registered = true;
            }
        }

        // Spawn real 3rd-person weapon bone socket child directly on `mixamorig:RightHand`!
        if let Some(rh_ent) = right_hand {
            let sock_ent = commands
                .spawn((
                    Name::new(format!("OperatorWeaponSocket_{}", op_idx)),
                    OperatorWeaponSocket {
                        op_idx,
                        mounted: None,
                        visual_child: None,
                    },
                    Transform {
                        translation: SOCKET_POS_RH,
                        rotation: SOCKET_ROT_RH,
                        scale: Vec3::splat(SOCKET_SCALE_RIFLE),
                    },
                    Visibility::Inherited,
                ))
                .id();
            commands.entity(rh_ent).add_child(sock_ent);
        }

        // Start cleanly in Hero Title pose with staggered phase desync (zero clone sync!)
        let mut trans = LayeredAnimTransitions::dual_layer_operator();
        trans.primary.layer_weight = 0.0;
        trans.upper.layer_weight = 0.0;
        trans.full_override.layer_weight = 1.0;
        let title_node = lib.title_poses[op_idx % 4];
        trans
            .full_override
            .transition_to(&mut player, title_node, 2.5, 0.0, true, false, 1.0);
        if let Some(a) = player.animation_mut(title_node) {
            a.set_seek_time((op_idx as f32 * 0.63) % 2.4);
        }

        commands.entity(player_ent).insert((
            AnimationGraphHandle(lib.graph.clone()),
            trans,
            SoldierAnimBound {
                op_idx,
                loco_state: LocoState::Title,
                full_override_blend: 1.0,
                spine,
                spine1,
                spine2,
                head,
                right_arm,
                aim_pitch_spring: SpringF32::new(0.0),
                fire_kick_spring: SpringF32::new(0.0),
            },
        ));
    }
}

/// Syncs `OperatorBody` root transforms (hero-close Title V-formation right-of-center for CoD rail,
/// and exact interpolated `-Z` facing in live combat with ZERO fake sine vertical hop!).
pub fn sync_operator_roots(
    fixed_time: Res<Time<Fixed>>,
    state: Res<GameWorldState>,
    mut body_q: Query<(&OperatorBody, &mut Transform, &mut Visibility), Without<OperatorIffMarker>>,
    mut iff_q: Query<&mut Visibility, With<OperatorIffMarker>>,
) {
    let is_title = state.mode == GameMode::Title;
    for mut iv in iff_q.iter_mut() {
        *iv = if is_title {
            Visibility::Hidden
        } else {
            Visibility::Visible
        };
    }

    // Asymmetric hero-close CoD Black Ops V-formation staged right-of-center on the Atrium Bridge
    // (leaves left 34% clear for the Title UI command rail while framing all 4 armed operators!).
    // Note: `soldier_rigged.glb` faces -Z in glTF, so `PI ± angle` turns them straight into the +Z camera!
    const TITLE_STAGING: [(Vec3, f32); 4] = [
        (Vec3::new(0.45, 0.0, 4.45), std::f32::consts::PI - 0.14), // ALPHA: Pointman (M14)
        (Vec3::new(-0.78, 0.0, 3.25), std::f32::consts::PI + 0.24), // BRAVO: Overwatch (STG-44)
        (Vec3::new(1.48, 0.0, 3.55), std::f32::consts::PI - 0.62), // CHARLIE: One-Knee 3/4 Profile (Galil)
        (Vec3::new(0.16, 0.0, 2.05), std::f32::consts::PI + 0.08), // DELTA: Rear Guard (Stakeout)
    ];

    let alpha = if state.paused {
        1.0
    } else {
        fixed_time.overstep_fraction().clamp(0.0, 1.0)
    };
    let show_all = is_title || state.cam_idx == 4;

    for (body, mut tf, mut vis) in body_q.iter_mut() {
        if is_title {
            let (pos, yaw) = TITLE_STAGING[body.idx % 4];
            *vis = Visibility::Visible;
            tf.translation = pos;
            tf.rotation = Quat::from_rotation_y(yaw);
            continue;
        }
        if body.idx >= state.operators.len() {
            *vis = Visibility::Hidden;
            continue;
        }
        let op = &state.operators[body.idx];
        let is_active_pov = !show_all && body.idx == state.cam_idx;
        *vis = if is_active_pov {
            Visibility::Hidden
        } else {
            Visibility::Visible
        };

        // Grounded interpolated position (zero artificial sine bob — skeletal hips drive true stride!)
        tf.translation = op.prev_pos.lerp(op.pos, alpha);
        // `soldier_rigged.glb` faces -Z in glTF, matching `op.look_dir()` at `op.yaw` directly!
        tf.rotation = Quat::from_rotation_y(op.yaw);
    }
}

/// Drives smooth dual-layer cross-faded locomotion + weapon stances + velocity stride-speed sync
/// and mounts/swaps the operator's active weapon mesh on `mixamorig:RightHand`!
pub fn drive_operator_animations_and_weapons(
    time: Res<Time>,
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    state: Res<GameWorldState>,
    lib: Res<SoldierAnimLibrary>,
    mut bound_q: Query<(&mut AnimationPlayer, &mut LayeredAnimTransitions, &mut SoldierAnimBound)>,
    mut sock_q: Query<(Entity, &mut OperatorWeaponSocket, &mut Transform)>,
) {
    let dt = time.delta_secs().min(0.05);
    let is_title = state.mode == GameMode::Title;

    // 1. Update dual-layer skeletal animation states & stride-matched playback speed
    for (mut player, mut trans, mut bound) in bound_q.iter_mut() {
        if is_title {
            let title_node = lib.title_poses[bound.op_idx % 4];
            if bound.loco_state != LocoState::Title {
                bound.loco_state = LocoState::Title;
                trans
                    .full_override
                    .transition_to(&mut player, title_node, 2.5, 0.25, true, false, 1.0);
                if let Some(a) = player.animation_mut(title_node) {
                    a.set_seek_time((bound.op_idx as f32 * 0.63) % 2.4);
                }
            }
            bound.full_override_blend = (bound.full_override_blend + dt * 5.0).min(1.0);
            trans.full_override.layer_weight = bound.full_override_blend;
            trans.primary.layer_weight = 1.0 - bound.full_override_blend;
            trans.upper.layer_weight = 1.0 - bound.full_override_blend;
            continue;
        }

        let Some(op) = state.operators.get(bound.op_idx) else {
            continue;
        };

        let horiz_spd = Vec2::new(op.vel.x, op.vel.z).length();
        let is_pistol = matches!(op.cur_weapon().id, WeaponId::M1911 | WeaponId::Raygun);

        // Determine desired locomotion state with speed hysteresis (zero chatter!)
        let desired_loco = if op.is_downed {
            LocoState::Downed
        } else if op.is_crouching || op.is_sliding {
            if horiz_spd > 0.35 {
                LocoState::CrouchWalk
            } else {
                LocoState::CrouchIdle
            }
        } else {
            match bound.loco_state {
                LocoState::Run => {
                    if horiz_spd < 0.22 {
                        LocoState::Idle
                    } else if horiz_spd < 3.65 {
                        LocoState::Walk
                    } else {
                        LocoState::Run
                    }
                }
                LocoState::Walk => {
                    if horiz_spd < 0.20 {
                        LocoState::Idle
                    } else if horiz_spd > 4.25 {
                        LocoState::Run
                    } else {
                        LocoState::Walk
                    }
                }
                _ => {
                    if horiz_spd > 4.25 {
                        LocoState::Run
                    } else if horiz_spd > 0.35 {
                        LocoState::Walk
                    } else {
                        LocoState::Idle
                    }
                }
            }
        };

        let needs_full_override = matches!(
            desired_loco,
            LocoState::Downed | LocoState::CrouchIdle | LocoState::CrouchWalk
        );

        let target_full = if needs_full_override { 1.0 } else { 0.0 };
        let blend_rate = if op.is_downed { 4.5 } else { 7.5 };
        bound.full_override_blend +=
            (target_full - bound.full_override_blend) * (blend_rate * dt).min(1.0);
        trans.full_override.layer_weight = bound.full_override_blend;
        trans.primary.layer_weight = 1.0 - bound.full_override_blend;
        trans.upper.layer_weight = 1.0 - bound.full_override_blend;

        if needs_full_override {
            let (node, dur, speed) = match desired_loco {
                LocoState::Downed => (lib.downed, 2.21, 1.0),
                LocoState::CrouchWalk => (
                    lib.crouch_walk,
                    0.92,
                    (horiz_spd / SOLDIER_CROUCH_WALK_NATURAL_SPEED).clamp(0.60, 1.95),
                ),
                _ => (lib.crouch_idle, 1.79, 1.0),
            };
            if bound.loco_state != desired_loco {
                let sync = matches!(
                    (bound.loco_state, desired_loco),
                    (LocoState::Walk | LocoState::Run, LocoState::CrouchWalk)
                );
                trans
                    .full_override
                    .transition_to(&mut player, node, dur, 0.18, true, sync, speed);
                bound.loco_state = desired_loco;
            } else {
                trans.full_override.set_main_speed(&mut player, speed);
            }
        } else {
            // Dual-layer standing locomotion: Lower body drives stride, Upper body holds weapon!
            let (lower_node, lower_dur, lower_speed) = match desired_loco {
                LocoState::Run => (
                    lib.run,
                    SOLDIER_RUN_DUR,
                    (horiz_spd / SOLDIER_RUN_NATURAL_SPEED).clamp(0.85, 2.25),
                ),
                LocoState::Walk => (
                    lib.walk,
                    SOLDIER_WALK_DUR,
                    (horiz_spd / SOLDIER_WALK_NATURAL_SPEED).clamp(0.65, 2.35),
                ),
                _ => (lib.idle, SOLDIER_IDLE_DUR, 1.0),
            };

            if bound.loco_state != desired_loco {
                let sync_gait = matches!(
                    (bound.loco_state, desired_loco),
                    (LocoState::Walk, LocoState::Run) | (LocoState::Run, LocoState::Walk)
                );
                trans.primary.transition_to(
                    &mut player,
                    lower_node,
                    lower_dur,
                    0.18,
                    true,
                    sync_gait,
                    lower_speed,
                );
                bound.loco_state = desired_loco;
            } else {
                trans.primary.set_main_speed(&mut player, lower_speed);
            }

            // Select tactical upper-body weapon stance
            let (upper_node, upper_dur, upper_speed) = if is_pistol {
                (lib.pistol_ready, 1.79, 1.0)
            } else if op.is_sprinting && horiz_spd > 4.6 && op.ads_blend < 0.25 && op.fire_cd <= 0.0
            {
                (lib.rifle_tac_sprint, SOLDIER_RUN_DUR, lower_speed.clamp(0.9, 1.6))
            } else if op.ads_blend > 0.20 || op.fire_cd > 0.0 || op.last_action.fire {
                (lib.rifle_aim, 1.58, 1.0)
            } else {
                (lib.rifle_low_ready, 2.00, 1.0)
            };

            if trans.upper.active_node() != Some(upper_node) {
                trans.upper.transition_to(
                    &mut player,
                    upper_node,
                    upper_dur,
                    0.16,
                    true,
                    false,
                    upper_speed,
                );
            } else {
                trans.upper.set_main_speed(&mut player, upper_speed);
            }
        }
    }

    // 2. Mount & hot-swap real 3rd-person weapons on every operator's `mixamorig:RightHand` socket!
    const TITLE_WEAPONS: [WeaponId; 4] = [
        WeaponId::M14,
        WeaponId::Stg44,
        WeaponId::Galil,
        WeaponId::Stakeout,
    ];
    for (sock_ent, mut sock, mut sock_tf) in sock_q.iter_mut() {
        let (wid, pap_tier) = if is_title {
            (TITLE_WEAPONS[sock.op_idx % 4], 0u8)
        } else if let Some(op) = state.operators.get(sock.op_idx) {
            (op.cur_weapon().id, op.cur_weapon().pap_tier)
        } else {
            continue;
        };

        if sock.mounted != Some((wid, pap_tier)) {
            if let Some(old_vis) = sock.visual_child.take() {
                commands.entity(old_vis).despawn_recursive();
            }
            let spec = get_weapon_spec(wid);
            let is_pistol = matches!(wid, WeaponId::M1911 | WeaponId::Raygun);
            sock_tf.scale = Vec3::splat(if is_pistol {
                SOCKET_SCALE_PISTOL
            } else {
                SOCKET_SCALE_RIFLE
            });
            let vis_ent = commands
                .spawn((
                    Name::new(format!("OpWeapon3P_{}_{}", sock.op_idx, spec.name)),
                    OperatorWeaponVisual,
                    PaPWeaponTarget { pap_tier },
                    SceneRoot(asset_server.load(GltfAssetLabel::Scene(0).from_asset(spec.glb_path))),
                    Transform::IDENTITY,
                ))
                .id();
            commands.entity(sock_ent).add_child(vis_ent);
            sock.mounted = Some((wid, pap_tier));
            sock.visual_child = Some(vis_ent);
        }
    }
}

/// Resets operator procedural recoil/aim springs cleanly on match reset (unconditional `Update`).
pub fn reset_operator_anim_on_match_reset(
    mut reset_ev: EventReader<MatchResetEvent>,
    mut bound_q: Query<&mut SoldierAnimBound>,
) {
    let mut any_reset = false;
    for _ in reset_ev.read() {
        any_reset = true;
    }
    if !any_reset {
        return;
    }
    for mut bound in bound_q.iter_mut() {
        bound.aim_pitch_spring.reset(0.0);
        bound.fire_kick_spring.reset(0.0);
    }
}

/// `PostUpdate` Procedural Bone Pass (`.after(bevy::app::Animation).before(TransformSystem::TransformPropagate)`):
/// Distributes 3-floor vertical aim pitch across `Spine/Spine1/Spine2/Head` and adds visceral
/// 3rd-person firing kickback onto `Spine2` & `RightArm` whenever an operator fires!
pub fn apply_operator_procedural_bones(
    time: Res<Time>,
    state: Res<GameWorldState>,
    mut fire_ev: EventReader<WeaponFireEvent>,
    mut bound_q: Query<&mut SoldierAnimBound>,
    mut bone_tf_q: Query<&mut Transform>,
) {
    let dt = time.delta_secs().min(0.05);

    // Collect firing impulses per operator
    let mut fire_impulses = [0.0_f32; 4];
    for ev in fire_ev.read() {
        if ev.operator_idx < 4 {
            let kick = (ev.recoil_impulse.x.abs() * 14.0).clamp(0.45, 1.85);
            fire_impulses[ev.operator_idx] = fire_impulses[ev.operator_idx].max(kick);
        }
    }

    if state.mode == GameMode::Title {
        return;
    }

    for mut bound in bound_q.iter_mut() {
        let Some(op) = state.operators.get(bound.op_idx) else {
            continue;
        };
        let op_idx = bound.op_idx;
        if op_idx < 4 && fire_impulses[op_idx] > 0.0 {
            let imp = fire_impulses[op_idx] * 9.0;
            bound.fire_kick_spring.impulse(imp);
        }

        let target_pitch = if op.is_downed {
            0.0
        } else {
            op.pitch.clamp(-0.62, 0.62)
        };
        let pitch = bound.aim_pitch_spring.step(target_pitch, 0.045, dt);
        let kick = bound.fire_kick_spring.step(0.0, 0.055, dt).clamp(-0.25, 0.40);

        if pitch.abs() < 1e-4 && kick.abs() < 1e-4 {
            continue;
        }

        // Apply aim pitch smoothly across vertebrae (Mixamo Spine local X tilts forward/back!)
        if let Some(e) = bound.spine {
            if let Ok(mut tf) = bone_tf_q.get_mut(e) {
                tf.rotation = tf.rotation * Quat::from_rotation_x(-pitch * 0.20);
            }
        }
        if let Some(e) = bound.spine1 {
            if let Ok(mut tf) = bone_tf_q.get_mut(e) {
                tf.rotation = tf.rotation * Quat::from_rotation_x(-pitch * 0.25);
            }
        }
        if let Some(e) = bound.spine2 {
            if let Ok(mut tf) = bone_tf_q.get_mut(e) {
                tf.rotation = tf.rotation * Quat::from_rotation_x(-pitch * 0.30 - kick * 0.14);
            }
        }
        if let Some(e) = bound.head {
            if let Ok(mut tf) = bone_tf_q.get_mut(e) {
                tf.rotation = tf.rotation * Quat::from_rotation_x(-pitch * 0.25 + kick * 0.06);
            }
        }
        if kick.abs() > 1e-4 {
            if let Some(e) = bound.right_arm {
                if let Ok(mut tf) = bone_tf_q.get_mut(e) {
                    tf.rotation = tf.rotation * Quat::from_rotation_x(-kick * 0.18);
                }
            }
        }
    }
}
