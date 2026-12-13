//! True AAA First-Person Viewmodel Kinematics (Call of Duty MWIII / Black Ops 6 / Titanfall 2):
//! - Critically damped 2nd-order analytical springs (`SpringF32`, `SpringVec3`, `SpringQuat`)
//! - Exact measured optical ADS sight alignment (`ads_y = -(sight_y * 0.86)` across all 8 guns!)
//! - Lissajous idle breathing, walk/sprint figure-8 bob, strafe roll, landing dip, tactical slide cant
//! - Frame-exact mouse-look translational + rotational inertia lag (tightened 3x in ADS)
//! - Angled high-ready tactical sprint pose & recoil kickback + Z-axis bolt punch + roll torque
//! - 5-stage procedural reload animating REAL GLB `Magazine` mesh + articulated `L_Arm_Pivot`
//! - Live mechanical sub-parts: `M1911.Camo_Slide` blowback/lockback, `Stakeout.Wood_Pump` rack,
//!   `Raygun.Glow_Dial` pulse
//! - Weapon equip/draw rise, `[V]` diagonal `knife.glb` slash arc + `R_Arm_Pivot`, `[I]` inspect
//! - Exact per-weapon `MuzzleSocket` & `EjectionPortSocket` child markers for `RenderFxPlugin`

use bevy::ecs::system::SystemParam;
use bevy::gltf::GltfAssetLabel;
use bevy::prelude::*;

use crate::animation::springs::{smoothstep, SpringF32, SpringQuat, SpringVec3};
use crate::core::components::{
    EjectionPortSocket, MuzzleSocket, PaPWeaponTarget, ViewmodelMesh, ViewmodelRoot,
};
use crate::core::events::{
    MatchResetEvent, MovementEvent, WeaponFireEvent, WeaponStateEvent,
};
use crate::core::state::{GameMode, GameWorldState, HumanInputState, ReloadStage};
use crate::weapons::{get_weapon_spec, WeaponId};

const VM_WEAPON_SCALE: f32 = 0.86;

#[derive(Debug, Clone, Copy)]
struct WeaponVmProfile {
    hip_pos: Vec3,
    hip_rot_euler: Vec3, // (yaw, pitch, roll)
    ads_pos: Vec3,       // exact optical alignment: y = -(measured_sight_y * 0.86)
    muzzle_local: Vec3,
    ejection_local: Vec3,
    left_hand_offset: Vec3,
    recoil_kick_z: f32,
    recoil_pitch: f32,
    recoil_roll: f32,
    recoil_halflife: f32,
    sway_halflife: f32,
    is_pistol: bool,
}

fn weapon_vm_profile(id: WeaponId) -> WeaponVmProfile {
    match id {
        WeaponId::M1911 => WeaponVmProfile {
            hip_pos: Vec3::new(0.148, -0.128, -0.35),
            hip_rot_euler: Vec3::new(0.03, 0.015, -0.02),
            ads_pos: Vec3::new(0.0, -0.0374, -0.255),
            muzzle_local: Vec3::new(0.0, 0.023, -0.180),
            ejection_local: Vec3::new(0.014, 0.028, -0.035),
            left_hand_offset: Vec3::ZERO,
            recoil_kick_z: 0.036,
            recoil_pitch: 0.145,
            recoil_roll: 0.065,
            recoil_halflife: 0.038,
            sway_halflife: 0.042,
            is_pistol: true,
        },
        WeaponId::M14 => WeaponVmProfile {
            hip_pos: Vec3::new(0.185, -0.158, -0.39),
            hip_rot_euler: Vec3::new(0.035, 0.012, -0.025),
            ads_pos: Vec3::new(0.0, -0.0421, -0.275),
            muzzle_local: Vec3::new(0.0, 0.022, -0.540),
            ejection_local: Vec3::new(0.020, 0.030, -0.020),
            left_hand_offset: Vec3::new(0.0, 0.002, 0.0),
            recoil_kick_z: 0.058,
            recoil_pitch: 0.185,
            recoil_roll: 0.085,
            recoil_halflife: 0.048,
            sway_halflife: 0.056,
            is_pistol: false,
        },
        WeaponId::Mp40 => WeaponVmProfile {
            hip_pos: Vec3::new(0.175, -0.152, -0.37),
            hip_rot_euler: Vec3::new(0.03, 0.010, -0.02),
            ads_pos: Vec3::new(0.0, -0.0417, -0.265),
            muzzle_local: Vec3::new(0.0, 0.022, -0.440),
            ejection_local: Vec3::new(0.018, 0.026, -0.060),
            left_hand_offset: Vec3::new(0.0, -0.014, 0.042),
            recoil_kick_z: 0.030,
            recoil_pitch: 0.092,
            recoil_roll: 0.052,
            recoil_halflife: 0.036,
            sway_halflife: 0.048,
            is_pistol: false,
        },
        WeaponId::Ak74u => WeaponVmProfile {
            hip_pos: Vec3::new(0.178, -0.154, -0.37),
            hip_rot_euler: Vec3::new(0.032, 0.012, -0.022),
            ads_pos: Vec3::new(0.0, -0.0417, -0.268),
            muzzle_local: Vec3::new(0.0, 0.018, -0.380),
            ejection_local: Vec3::new(0.020, 0.028, -0.030),
            left_hand_offset: Vec3::new(0.0, -0.002, 0.030),
            recoil_kick_z: 0.036,
            recoil_pitch: 0.115,
            recoil_roll: 0.064,
            recoil_halflife: 0.038,
            sway_halflife: 0.048,
            is_pistol: false,
        },
        WeaponId::Stg44 => WeaponVmProfile {
            hip_pos: Vec3::new(0.184, -0.158, -0.39),
            hip_rot_euler: Vec3::new(0.035, 0.012, -0.025),
            ads_pos: Vec3::new(0.0, -0.0439, -0.275),
            muzzle_local: Vec3::new(0.0, 0.015, -0.510),
            ejection_local: Vec3::new(0.020, 0.026, -0.040),
            left_hand_offset: Vec3::new(0.0, 0.004, 0.014),
            recoil_kick_z: 0.038,
            recoil_pitch: 0.112,
            recoil_roll: 0.060,
            recoil_halflife: 0.040,
            sway_halflife: 0.052,
            is_pistol: false,
        },
        WeaponId::Galil => WeaponVmProfile {
            hip_pos: Vec3::new(0.184, -0.158, -0.38),
            hip_rot_euler: Vec3::new(0.032, 0.012, -0.022),
            ads_pos: Vec3::new(0.0, -0.0525, -0.240), // Galil Glow_Reticle reflex exact dead-center!
            muzzle_local: Vec3::new(0.0, 0.019, -0.520),
            ejection_local: Vec3::new(0.022, 0.028, -0.025),
            left_hand_offset: Vec3::ZERO,
            recoil_kick_z: 0.034,
            recoil_pitch: 0.105,
            recoil_roll: 0.055,
            recoil_halflife: 0.038,
            sway_halflife: 0.052,
            is_pistol: false,
        },
        WeaponId::Stakeout => WeaponVmProfile {
            hip_pos: Vec3::new(0.188, -0.162, -0.40),
            hip_rot_euler: Vec3::new(0.038, 0.014, -0.028),
            ads_pos: Vec3::new(0.0, -0.0397, -0.285),
            muzzle_local: Vec3::new(0.0, 0.026, -0.500),
            ejection_local: Vec3::new(0.020, 0.026, -0.020),
            left_hand_offset: Vec3::new(0.0, -0.008, -0.035),
            recoil_kick_z: 0.088,
            recoil_pitch: 0.280,
            recoil_roll: 0.125,
            recoil_halflife: 0.055,
            sway_halflife: 0.058,
            is_pistol: false,
        },
        WeaponId::Raygun => WeaponVmProfile {
            hip_pos: Vec3::new(0.152, -0.132, -0.35),
            hip_rot_euler: Vec3::new(0.03, 0.015, -0.02),
            ads_pos: Vec3::new(0.0, -0.0516, -0.260),
            muzzle_local: Vec3::new(0.0, 0.022, -0.280),
            ejection_local: Vec3::ZERO,
            left_hand_offset: Vec3::ZERO,
            recoil_kick_z: 0.040,
            recoil_pitch: 0.135,
            recoil_roll: 0.055,
            recoil_halflife: 0.044,
            sway_halflife: 0.046,
            is_pistol: true,
        },
    }
}

#[derive(Component)]
pub struct ViewmodelKnifeHolder;

#[derive(Resource)]
pub struct ViewmodelRigState {
    pub mounted: Option<(WeaponId, u8)>,
    pub weapon_holder: Option<Entity>,
    pub arms_holder: Option<Entity>,
    pub knife_holder: Option<Entity>,
    pub knife_parented_to_hand: bool,
    pub subnodes_bound: bool,
    // Cached live mechanical & articulated sub-node entities + rest transforms
    pub mag_node: Option<(Entity, Transform)>,
    pub slide_node: Option<(Entity, Transform)>,
    pub pump_node: Option<(Entity, Transform)>,
    pub dial_node: Option<(Entity, Transform)>,
    pub l_arm_pivot: Option<(Entity, Transform)>,
    pub r_arm_pivot: Option<(Entity, Transform)>,
    // 2nd-order critically damped viewmodel springs
    pub ads_spring: SpringF32,
    pub sprint_spring: SpringF32,
    pub slide_spring: SpringF32,
    pub land_dip_spring: SpringF32,
    pub look_pos_spring: SpringVec3,
    pub look_rot_spring: SpringQuat,
    pub recoil_pos_spring: SpringVec3,
    pub recoil_rot_spring: SpringQuat,
    pub slide_blowback_spring: SpringF32,
    // Action timelines
    pub equip_timer: f32,
    pub equip_dur: f32,
    pub melee_timer: f32,
    pub inspect_timer: f32,
    pub pump_timer: f32,
    pub shot_parity: f32,
    pub mag_seat_bumped: bool,
    pub bolt_rack_bumped: bool,
}

impl Default for ViewmodelRigState {
    fn default() -> Self {
        Self {
            mounted: None,
            weapon_holder: None,
            arms_holder: None,
            knife_holder: None,
            knife_parented_to_hand: false,
            subnodes_bound: false,
            mag_node: None,
            slide_node: None,
            pump_node: None,
            dial_node: None,
            l_arm_pivot: None,
            r_arm_pivot: None,
            ads_spring: SpringF32::new(0.0),
            sprint_spring: SpringF32::new(0.0),
            slide_spring: SpringF32::new(0.0),
            land_dip_spring: SpringF32::new(0.0),
            look_pos_spring: SpringVec3::new(Vec3::ZERO),
            look_rot_spring: SpringQuat::new(Quat::IDENTITY),
            recoil_pos_spring: SpringVec3::new(Vec3::ZERO),
            recoil_rot_spring: SpringQuat::new(Quat::IDENTITY),
            slide_blowback_spring: SpringF32::new(0.0),
            equip_timer: 0.0,
            equip_dur: 0.42,
            melee_timer: 0.0,
            inspect_timer: 0.0,
            pump_timer: 0.0,
            shot_parity: 1.0,
            mag_seat_bumped: false,
            bolt_rack_bumped: false,
        }
    }
}

impl ViewmodelRigState {
    fn clear_subnode_cache(&mut self) {
        self.subnodes_bound = false;
        self.mag_node = None;
        self.slide_node = None;
        self.pump_node = None;
        self.dial_node = None;
        self.l_arm_pivot = None;
        self.r_arm_pivot = None;
    }

    fn reset_kinematics(&mut self) {
        self.ads_spring.reset(0.0);
        self.sprint_spring.reset(0.0);
        self.slide_spring.reset(0.0);
        self.land_dip_spring.reset(0.0);
        self.look_pos_spring.reset(Vec3::ZERO);
        self.look_rot_spring.reset(Quat::IDENTITY);
        self.recoil_pos_spring.reset(Vec3::ZERO);
        self.recoil_rot_spring.reset(Quat::IDENTITY);
        self.slide_blowback_spring.reset(0.0);
        self.equip_timer = 0.36;
        self.equip_dur = 0.36;
        self.melee_timer = 0.0;
        self.inspect_timer = 0.0;
        self.pump_timer = 0.0;
        self.mag_seat_bumped = false;
        self.bolt_rack_bumped = false;
    }
}

/// Bundled event readers keeping `drive_fps_viewmodel` cleanly under Bevy 0.15's 16-param cap!
#[derive(SystemParam)]
pub struct ViewmodelEvents<'w, 's> {
    fire: EventReader<'w, 's, WeaponFireEvent>,
    weapon_state: EventReader<'w, 's, WeaponStateEvent>,
    movement: EventReader<'w, 's, MovementEvent>,
}

/// Resets viewmodel cache cleanly on match reset (unconditional `Update`).
pub fn reset_viewmodel_on_match_reset(
    mut reset_ev: EventReader<MatchResetEvent>,
    mut vm: ResMut<ViewmodelRigState>,
) {
    let mut any = false;
    for _ in reset_ev.read() {
        any = true;
    }
    if any {
        vm.mounted = None;
        vm.clear_subnode_cache();
        vm.reset_kinematics();
    }
}

/// Main 144Hz+ First-Person Viewmodel Rig & Spring Kinematics Controller (`FrameSet::Animation`).
pub fn drive_fps_viewmodel(
    time: Res<Time>,
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    state: Res<GameWorldState>,
    input: Res<HumanInputState>,
    mut events: ViewmodelEvents,
    mut vm: ResMut<ViewmodelRigState>,
    mut vm_root_q: Query<(Entity, &mut Transform, &mut Visibility), With<ViewmodelRoot>>,
    vm_mesh_q: Query<Entity, With<ViewmodelMesh>>,
    parents: Query<&Parent>,
    named_q: Query<(Entity, &Name)>,
    mut sub_tf_q: Query<
        (&mut Transform, Option<&mut Visibility>),
        (Without<ViewmodelRoot>, Without<ViewmodelKnifeHolder>),
    >,
    mut knife_q: Query<
        (&mut Transform, &mut Visibility),
        (With<ViewmodelKnifeHolder>, Without<ViewmodelRoot>),
    >,
) {
    let Ok((root_ent, mut vm_tf, mut root_vis)) = vm_root_q.get_single_mut() else {
        return;
    };

    if state.mode == GameMode::Title || state.operators.is_empty() || state.cam_idx == 4 {
        *root_vis = Visibility::Hidden;
        // Drain events so stale impulses never fire on next match entry
        for _ in events.fire.read() {}
        for _ in events.weapon_state.read() {}
        for _ in events.movement.read() {}
        return;
    }

    let dt = time.delta_secs().min(0.05);
    let t_sec = time.elapsed_secs();
    let obs_idx = if state.cam_idx < state.operators.len() {
        state.cam_idx
    } else {
        0
    };
    let op = &state.operators[obs_idx];
    let wid = op.cur_weapon().id;
    let pap_tier = op.cur_weapon().pap_tier;
    let profile = weapon_vm_profile(wid);

    // -------------------------------------------------------------------------
    // 1. Mount / Swap Active Weapon + Articulated Sculpted FPS Arms + Sockets!
    // -------------------------------------------------------------------------
    if vm.mounted != Some((wid, pap_tier)) {
        vm.mounted = Some((wid, pap_tier));
        if let Some(old_k) = vm.knife_holder.take() {
            if !vm.knife_parented_to_hand {
                commands.entity(old_k).despawn_recursive();
            }
        }
        vm.clear_subnode_cache();
        for e in vm_mesh_q.iter() {
            commands.entity(e).despawn_recursive();
        }

        let spec = get_weapon_spec(wid);
        let arms_path = if profile.is_pistol {
            "models/weapons/fps_arms_pistol.glb"
        } else {
            "models/weapons/fps_arms_rifle.glb"
        };

        // Weapon visual + exact barrel `MuzzleSocket` & `EjectionPortSocket` children!
        let wp_holder = commands
            .spawn((
                Name::new(format!("VM_Weapon_{}", spec.name)),
                ViewmodelMesh { weapon_id: wid },
                PaPWeaponTarget { pap_tier },
                SceneRoot(asset_server.load(GltfAssetLabel::Scene(0).from_asset(spec.glb_path))),
                Transform::from_scale(Vec3::splat(VM_WEAPON_SCALE)),
                Visibility::Inherited,
            ))
            .with_children(|wp| {
                wp.spawn((
                    Name::new("MuzzleSocket"),
                    MuzzleSocket,
                    Transform::from_translation(profile.muzzle_local),
                    Visibility::Inherited,
                ));
                wp.spawn((
                    Name::new("EjectionPortSocket"),
                    EjectionPortSocket,
                    Transform::from_translation(profile.ejection_local),
                    Visibility::Inherited,
                ));
            })
            .id();

        let arms_holder = commands
            .spawn((
                Name::new("VM_SculptedArms"),
                ViewmodelMesh { weapon_id: wid },
                SceneRoot(asset_server.load(GltfAssetLabel::Scene(0).from_asset(arms_path))),
                Transform::IDENTITY,
                Visibility::Inherited,
            ))
            .id();

        // Tactical Combat Knife child (strictly hidden & zero-scaled until reparented inside `R_Arm_Pivot`!)
        let knife_holder = commands
            .spawn((
                Name::new("VM_TacticalKnife"),
                ViewmodelKnifeHolder,
                SceneRoot(
                    asset_server.load(GltfAssetLabel::Scene(0).from_asset("models/weapons/knife.glb")),
                ),
                Transform::from_scale(Vec3::ZERO),
                Visibility::Hidden,
            ))
            .id();

        commands
            .entity(root_ent)
            .add_children(&[wp_holder, arms_holder, knife_holder]);

        vm.weapon_holder = Some(wp_holder);
        vm.arms_holder = Some(arms_holder);
        vm.knife_holder = Some(knife_holder);
        vm.knife_parented_to_hand = false;
        vm.equip_dur = if profile.is_pistol { 0.34 } else { 0.44 };
        vm.equip_timer = vm.equip_dur;
        vm.inspect_timer = 0.0;
        vm.pump_timer = 0.0;
    }

    // Lazily bind live GLB sub-nodes (`Magazine`, `Camo_Slide`, `Wood_Pump`, `Glow_Dial`, `L_Arm_Pivot`, `R_Arm_Pivot`)
    // and lock `VM_TacticalKnife` strictly as a child of `R_Arm_Pivot` so it can NEVER detach from the right glove!
    if !vm.subnodes_bound {
        if let (Some(wp_root), Some(arms_root)) = (vm.weapon_holder, vm.arms_holder) {
            let mut found_any_arm = false;
            for (ent, name) in named_q.iter() {
                let s = name.as_str();
                let interesting = matches!(
                    s,
                    "Magazine" | "Camo_Slide" | "Wood_Pump" | "Glow_Dial" | "L_Arm_Pivot" | "R_Arm_Pivot"
                );
                if !interesting {
                    continue;
                }
                let Ok((tf, _)) = sub_tf_q.get(ent) else {
                    continue;
                };
                let rest_tf = *tf;
                let mut cur = ent;
                let mut under_wp = false;
                let mut under_arms = false;
                for _ in 0..6 {
                    if cur == wp_root {
                        under_wp = true;
                        break;
                    }
                    if cur == arms_root {
                        under_arms = true;
                        break;
                    }
                    if let Ok(p) = parents.get(cur) {
                        cur = p.get();
                    } else {
                        break;
                    }
                }
                if under_wp {
                    match s {
                        "Magazine" => vm.mag_node = Some((ent, rest_tf)),
                        "Camo_Slide" => vm.slide_node = Some((ent, rest_tf)),
                        "Wood_Pump" => vm.pump_node = Some((ent, rest_tf)),
                        "Glow_Dial" => vm.dial_node = Some((ent, rest_tf)),
                        _ => {}
                    }
                } else if under_arms {
                    match s {
                        "L_Arm_Pivot" => {
                            vm.l_arm_pivot = Some((ent, rest_tf));
                            found_any_arm = true;
                        }
                        "R_Arm_Pivot" => {
                            vm.r_arm_pivot = Some((ent, rest_tf));
                            found_any_arm = true;
                            if let Some(k_ent) = vm.knife_holder {
                                commands.entity(ent).add_child(k_ent);
                                vm.knife_parented_to_hand = true;
                            }
                        }
                        _ => {}
                    }
                }
            }
            if found_any_arm {
                vm.subnodes_bound = true;
            }
        }
    }

    // -------------------------------------------------------------------------
    // 2. Consume Combat & Movement Events into Viewmodel Spring Impulses!
    // -------------------------------------------------------------------------
    for ev in events.fire.read() {
        if ev.operator_idx == obs_idx || ev.is_observed_pov {
            vm.shot_parity = -vm.shot_parity;
            let parity = vm.shot_parity;
            vm.inspect_timer = 0.0;
            let ads_damp = 1.0 - op.ads_blend * 0.42;
            // Instant backward Z bolt-punch + upward vertical pop
            vm.recoil_pos_spring.impulse(Vec3::new(
                parity * 0.08 * ads_damp,
                0.28 * ads_damp,
                profile.recoil_kick_z * 28.0 * ads_damp,
            ));
            // Rotational muzzle climb + sharp micro roll torque!
            vm.recoil_rot_spring.impulse(Vec3::new(
                profile.recoil_pitch * 24.0 * ads_damp,
                parity * profile.recoil_roll * 5.0 * ads_damp,
                parity * profile.recoil_roll * 20.0 * ads_damp,
            ));
            if wid == WeaponId::M1911 {
                vm.slide_blowback_spring.impulse(1.85);
            } else if wid == WeaponId::Stakeout {
                vm.pump_timer = 0.38;
            }
        }
    }

    for ev in events.weapon_state.read() {
        match *ev {
            WeaponStateEvent::WeaponSwitched { operator_idx, .. } if operator_idx == obs_idx => {
                vm.equip_dur = if profile.is_pistol { 0.34 } else { 0.44 };
                vm.equip_timer = vm.equip_dur;
                vm.inspect_timer = 0.0;
                vm.melee_timer = 0.0;
            }
            WeaponStateEvent::MeleeSlash { operator_idx, .. } if operator_idx == obs_idx => {
                vm.melee_timer = 0.44;
                vm.inspect_timer = 0.0;
            }
            WeaponStateEvent::WeaponInspect { operator_idx } if operator_idx == obs_idx => {
                vm.inspect_timer = 2.40;
            }
            WeaponStateEvent::InspectCancelled { operator_idx } if operator_idx == obs_idx => {
                vm.inspect_timer = 0.0;
            }
            WeaponStateEvent::ReloadStarted { operator_idx, .. } if operator_idx == obs_idx => {
                vm.inspect_timer = 0.0;
                vm.mag_seat_bumped = false;
                vm.bolt_rack_bumped = false;
            }
            WeaponStateEvent::DryFire { operator_idx } if operator_idx == obs_idx => {
                // Crisp subtle trigger click micro-jolt
                vm.recoil_pos_spring.impulse(Vec3::new(0.0, -0.05, 0.14));
            }
            _ => {}
        }
    }

    for ev in events.movement.read() {
        match *ev {
            MovementEvent::Land {
                operator_idx,
                impact_speed,
                ..
            } if operator_idx == obs_idx => {
                let dip = -(impact_speed * 0.085).clamp(0.08, 0.55);
                vm.land_dip_spring.impulse(dip);
            }
            MovementEvent::Jump { operator_idx, .. } if operator_idx == obs_idx => {
                vm.land_dip_spring.impulse(0.22);
            }
            _ => {}
        }
    }

    // Cancel inspect if player begins sprinting, aiming, firing, or reloading
    if op.ads_blend > 0.1 || op.is_sprinting || op.reload_timer > 0.0 || op.fire_cd > 0.0 {
        vm.inspect_timer = 0.0;
    }

    // Advance action timers
    vm.equip_timer = (vm.equip_timer - dt).max(0.0);
    vm.melee_timer = (vm.melee_timer - dt).max(0.0);
    vm.inspect_timer = (vm.inspect_timer - dt).max(0.0);
    vm.pump_timer = (vm.pump_timer - dt).max(0.0);

    // -------------------------------------------------------------------------
    // 3. Evaluate 9-Layer Critically Damped Spring Stack!
    // -------------------------------------------------------------------------
    let move_spd = Vec2::new(op.vel.x, op.vel.z).length();
    let ads_t = vm.ads_spring.step(op.ads_blend, 0.042, dt).clamp(0.0, 1.0);
    let ads_smooth = smoothstep(0.0, 1.0, ads_t);
    let hip_weight = 1.0 - ads_smooth;

    let want_sprint = if op.is_sprinting
        && move_spd > 4.4
        && !op.is_sliding
        && op.reload_timer <= 0.0
        && op.ads_blend < 0.15
        && vm.melee_timer <= 0.0
    {
        1.0
    } else {
        0.0
    };
    let sprint_f = vm.sprint_spring.step(want_sprint, 0.062, dt);
    let slide_f = vm
        .slide_spring
        .step(if op.is_sliding { 1.0 } else { 0.0 }, 0.055, dt);
    let land_dip = vm.land_dip_spring.step(0.0, 0.068, dt).clamp(-0.075, 0.045);

    // Layer 1: Base Stance (Hipfire <-> Exact Optical ADS Alignment!)
    let mut pos = profile.hip_pos.lerp(profile.ads_pos, ads_smooth);
    let hip_rot = Quat::from_euler(
        EulerRot::YXZ,
        profile.hip_rot_euler.x,
        profile.hip_rot_euler.y,
        profile.hip_rot_euler.z,
    );
    let mut rot = hip_rot.slerp(Quat::IDENTITY, ads_smooth);

    // Layer 2: Lissajous Idle Breathing Figure-8 (suppressed 85% in ADS)
    let breath_scale = 1.0 - ads_smooth * 0.85;
    pos.x += (t_sec * 1.45).sin() * 0.0020 * breath_scale;
    pos.y += (t_sec * 2.90 + 0.4).sin() * 0.0024 * breath_scale;
    rot = rot * Quat::from_rotation_z((t_sec * 1.45).cos() * 0.005 * breath_scale);

    // Layer 3: Walk / Sprint Figure-8 Bob + Strafe Banking + Landing Dip
    let speed_norm = (move_spd / 7.5).clamp(0.0, 1.15);
    let bob_atten = (1.0 - ads_smooth * 0.82) * if op.is_grounded { 1.0 } else { 0.2 };
    let amp_x = (0.011 + sprint_f * 0.014) * speed_norm * bob_atten;
    let amp_y = (0.010 + sprint_f * 0.014) * speed_norm * bob_atten;
    let bob_x = (op.bob_phase * 0.5).cos() * amp_x;
    let bob_y = -(op.bob_phase * 0.5).sin().abs() * amp_y;
    let strafe_bank = -op.last_action.move_strafe * (0.046 * hip_weight + 0.010 * ads_smooth);
    pos += Vec3::new(bob_x, bob_y + land_dip, 0.0);
    rot = rot
        * Quat::from_euler(
            EulerRot::YXZ,
            0.0,
            land_dip * 1.25,
            (op.bob_phase * 0.5).cos() * 0.022 * speed_norm * bob_atten + strafe_bank,
        );

    // Layer 4: Mouse-Look Translational & Rotational Inertia Lag (tightened 2.5x during ADS!)
    let md = if op.is_human {
        input.mouse_look_delta
    } else {
        Vec2::ZERO
    };
    let lag_atten = 1.0 - ads_smooth * 0.72;
    let look_hl = profile.sway_halflife * (1.0 - ads_smooth * 0.55);
    let target_look_pos = Vec3::new(
        (-md.x * 0.00055 * lag_atten).clamp(-0.030, 0.030),
        (md.y * 0.00042 * lag_atten).clamp(-0.022, 0.022),
        0.0,
    );
    let target_look_rot = Quat::from_euler(
        EulerRot::YXZ,
        (-md.x * 0.0018 * lag_atten).clamp(-0.095, 0.095),
        (md.y * 0.0014 * lag_atten).clamp(-0.075, 0.075),
        (-md.x * 0.0024 * lag_atten).clamp(-0.135, 0.135),
    );
    pos += vm.look_pos_spring.step(target_look_pos, look_hl, dt);
    rot = rot * vm.look_rot_spring.step(target_look_rot, look_hl * 0.92, dt);

    // Layer 5: Angled Tactical Sprint Pose + Tactical Slide Cant
    if sprint_f > 0.001 {
        let (sp_pos, sp_rot) = if profile.is_pistol {
            // CoD MWIII high-ready tactical pistol sprint (stays readable & crisp in frame!)
            (
                Vec3::new(-0.036, -0.018, 0.024),
                Quat::from_euler(EulerRot::YXZ, 0.34, 0.32, -0.22),
            )
        } else {
            (
                Vec3::new(-0.068, -0.042, 0.032),
                Quat::from_euler(EulerRot::YXZ, 0.50, -0.20, -0.34),
            )
        };
        pos += sp_pos * sprint_f;
        rot = rot * Quat::IDENTITY.slerp(sp_rot, sprint_f);
    }
    if slide_f > 0.001 {
        pos += Vec3::new(-0.038, -0.036, 0.022) * slide_f * hip_weight;
        rot = rot
            * Quat::IDENTITY.slerp(
                Quat::from_euler(EulerRot::YXZ, -0.14, 0.06, 0.36),
                slide_f * (0.45 + 0.55 * hip_weight),
            );
    }

    // Layer 6: Critically Damped Recoil Kickback + Z-Axis Bolt Punch + Roll Torque
    let rec_pos = vm
        .recoil_pos_spring
        .step(Vec3::ZERO, profile.recoil_halflife, dt);
    let rec_rot = vm
        .recoil_rot_spring
        .step(Quat::IDENTITY, profile.recoil_halflife * 1.15, dt);
    pos += rec_pos.clamp(Vec3::new(-0.04, -0.04, -0.02), Vec3::new(0.04, 0.06, 0.12));
    rot = rot * rec_rot;

    // Layer 7: 5-Stage Procedural Reload Sequence (Weapon Cant + Live Magazine Mesh + Left Arm!)
    let mut mag_offset = Vec3::ZERO;
    let mut mag_hidden = false;
    let mut l_arm_offset = profile.left_hand_offset;
    let mut l_arm_rot = Quat::IDENTITY;
    let mut pump_offset_z = 0.0_f32;

    if op.reload_timer > 0.0 {
        let total_dur = if op.reload_duration > 0.05 {
            op.reload_duration
        } else {
            op.cur_weapon().spec().reload_time
        };
        let u = (1.0 - (op.reload_timer / total_dur.max(0.05))).clamp(0.0, 1.0);

        if wid == WeaponId::Stakeout || op.reload_stage == ReloadStage::ShellInsert {
            // Tube shotgun: cant sideways, rhythmic shell-load bumps, crisp final pump rack!
            let cant = smoothstep(0.0, 0.12, u) * (1.0 - smoothstep(0.88, 1.0, u));
            let shell_pulse = if u > 0.14 && u < 0.78 {
                ((u - 0.14) * 18.0).sin().max(0.0)
            } else {
                0.0
            };
            pos += Vec3::new(-0.035 * cant, -0.03 * cant + shell_pulse * 0.012, 0.03 * cant);
            rot = rot
                * Quat::from_euler(
                    EulerRot::YXZ,
                    0.26 * cant,
                    0.24 * cant + shell_pulse * 0.05,
                    -0.52 * cant,
                );
            l_arm_offset += Vec3::new(0.02 * cant, -0.08 * cant + shell_pulse * 0.045, 0.14 * cant);
            if u >= 0.78 {
                let pu = (u - 0.78) / 0.22;
                pump_offset_z = (pu * std::f32::consts::PI).sin() * 0.095;
            }
        } else {
            // Standard 5-Stage Tactical Magazine Reload:
            //   1. Cant (0.00..0.16)
            //   2. Mag Release & Drop (0.16..0.42)
            //   3. Fresh Mag Reach (0.42..0.58)
            //   4. Mag Slam Seat (0.58..0.78)
            //   5. Bolt / Slide Rack (0.78..1.00)
            let cant_in = smoothstep(0.0, 0.16, u);
            let cant_out = 1.0 - smoothstep(0.84, 1.0, u);
            let rack_w = smoothstep(0.76, 0.84, u) * (1.0 - smoothstep(0.92, 1.0, u));

            // Base reload cant tilting magwell cleanly INTO lower-right viewport (never hidden below screen!)
            let r_roll = 0.44 * cant_in * (1.0 - smoothstep(0.74, 0.84, u)) - 0.18 * rack_w;
            let r_pitch = 0.24 * cant_in * cant_out - 0.08 * rack_w;
            let r_yaw = 0.22 * cant_in * cant_out;
            pos += Vec3::new(-0.032 * cant_in * cant_out, 0.014 * cant_in * cant_out, 0.036 * cant_in * cant_out);
            rot = rot * Quat::from_euler(EulerRot::YXZ, r_yaw, r_pitch, r_roll);

            if u < 0.16 {
                // Left hand detaches from forend and reaches cleanly to magazine base
                let t = smoothstep(0.0, 0.16, u);
                l_arm_offset += Vec3::new(0.015, -0.075, 0.12) * t;
                l_arm_rot = Quat::from_rotation_x(-0.35 * t);
            } else if u < 0.42 {
                // Magazine detaches & drops down with left hand!
                let t = smoothstep(0.16, 0.42, u);
                mag_offset = Vec3::new(0.0, -0.24 * t, 0.025 * t);
                l_arm_offset += Vec3::new(0.015 - 0.03 * t, -0.075 - 0.18 * t, 0.12 + 0.03 * t);
                l_arm_rot = Quat::from_rotation_x(-0.35 - 0.25 * t);
            } else if u < 0.58 {
                // Fresh mag reach off bottom-left
                mag_hidden = u < 0.54;
                let t = smoothstep(0.42, 0.58, u);
                mag_offset = Vec3::new(0.0, -0.24, 0.025);
                l_arm_offset += Vec3::new(-0.015 + 0.03 * t, -0.255 + 0.04 * t, 0.15);
                l_arm_rot = Quat::from_rotation_x(-0.55);
            } else if u < 0.78 {
                // Magazine slams smoothly UP into magwell!
                let t = smoothstep(0.58, 0.76, u);
                mag_offset = Vec3::new(0.0, -0.24 * (1.0 - t), 0.025 * (1.0 - t));
                l_arm_offset += Vec3::new(0.015, -0.215 * (1.0 - t) - 0.070 * t, 0.12);
                l_arm_rot = Quat::from_rotation_x(-0.55 * (1.0 - t) - 0.25 * t);
                if u >= 0.74 && !vm.mag_seat_bumped {
                    vm.mag_seat_bumped = true;
                    vm.recoil_pos_spring.impulse(Vec3::new(0.0, 0.22, -0.10));
                    vm.recoil_rot_spring.impulse(Vec3::new(-0.9, 0.0, -1.2));
                }
            } else {
                // Bolt / Charging Handle Rack + return cleanly to handguard C-clamp!
                let reach = smoothstep(0.78, 0.85, u);
                let pull = smoothstep(0.85, 0.91, u) * (1.0 - smoothstep(0.91, 0.96, u));
                let ret = smoothstep(0.92, 1.0, u);
                let w = reach * (1.0 - ret);
                l_arm_offset += Vec3::new(-0.018 * w, 0.038 * w, (0.14 + pull * 0.085) * w);
                l_arm_rot = Quat::from_rotation_z(0.28 * w);
                if u >= 0.86 && !vm.bolt_rack_bumped {
                    vm.bolt_rack_bumped = true;
                    vm.recoil_pos_spring.impulse(Vec3::new(0.0, -0.08, 0.34));
                    vm.recoil_rot_spring.impulse(Vec3::new(0.75, 0.0, 1.4));
                }
            }
        }
    }

    // Layer 8: Weapon Equip / Draw Rise Curve
    if vm.equip_timer > 0.0 {
        let u = 1.0 - (vm.equip_timer / vm.equip_dur.max(0.05)).clamp(0.0, 1.0);
        let ease = 1.0 - (1.0 - u).powi(3);
        let rem = 1.0 - ease;
        pos += Vec3::new(-0.04 * rem, -0.26 * rem, 0.08 * rem);
        rot = rot * Quat::from_euler(EulerRot::YXZ, 0.18 * rem, -0.68 * rem, -0.32 * rem);
    }

    // Layer 9: Tactical Weapon Inspect (`[I]`)
    if vm.inspect_timer > 0.0 {
        let u = (1.0 - vm.inspect_timer / 2.40).clamp(0.0, 1.0);
        let env = smoothstep(0.0, 0.16, u) * (1.0 - smoothstep(0.84, 1.0, u));
        let flip = smoothstep(0.42, 0.58, u);
        let roll_insp = (0.72 * (1.0 - flip) - 0.58 * flip) * env;
        let yaw_insp = (0.48 * (1.0 - flip) - 0.32 * flip) * env;
        pos += Vec3::new(-0.065 * env, 0.028 * env, 0.06 * env);
        rot = rot * Quat::from_euler(EulerRot::YXZ, yaw_insp, 0.16 * env, roll_insp);
    }

    // Layer 10: Tactical Melee Knife Slash Arc (`[V]`) — Knife is strictly parented to `R_Arm_Pivot`!
    // Right gloved hand + combat knife move as ONE rigid unit; primary weapon & left hand dip cleanly out of frame.
    const KNIFE_HAND_POS: Vec3 = Vec3::new(-0.006, 0.004, -0.056);
    let knife_hand_rot = Quat::from_euler(EulerRot::YXZ, 0.12, 0.08, -0.22);

    let mut weapon_drop_y = 0.0_f32;
    let mut r_arm_offset = Vec3::ZERO;
    let mut r_arm_rot = Quat::IDENTITY;
    let mut show_knife_now = false;

    if vm.melee_timer > 0.0 {
        let u = (1.0 - vm.melee_timer / 0.44).clamp(0.0, 1.0);
        let hide_wep = smoothstep(0.0, 0.14, u) * (1.0 - smoothstep(0.78, 1.0, u));
        weapon_drop_y = -0.34 * hide_wep;
        l_arm_offset.y -= 0.22 * hide_wep;

        if vm.knife_parented_to_hand && u > 0.06 && u < 0.84 {
            show_knife_now = true;
            let wind_t = smoothstep(0.06, 0.20, u);
            let slash_t = smoothstep(0.20, 0.58, u);
            let recov_t = smoothstep(0.60, 0.84, u);

            // Rigid right-hand + knife arc: upper-right draw -> fast center lunge-slash -> lower-left follow-through!
            let p_draw = Vec3::new(0.06, 0.10, -0.03);
            let p_mid = Vec3::new(-0.14, 0.03, -0.18);
            let p_end = Vec3::new(-0.26, -0.08, -0.05);
            let hand_p = if slash_t <= 0.001 {
                Vec3::new(0.02, -0.14, 0.04).lerp(p_draw, wind_t)
            } else if slash_t < 0.5 {
                p_draw.lerp(p_mid, slash_t * 2.0)
            } else {
                p_mid.lerp(p_end, (slash_t - 0.5) * 2.0)
            };
            r_arm_offset = hand_p.lerp(Vec3::new(0.0, -0.18, 0.04), recov_t);

            let q_draw = Quat::from_euler(EulerRot::YXZ, 0.36, 0.20, -0.62);
            let q_mid = Quat::from_euler(EulerRot::YXZ, -0.25, -0.10, 0.22);
            let q_end = Quat::from_euler(EulerRot::YXZ, -0.88, -0.26, 1.02);
            let hand_q = if slash_t < 0.5 {
                q_draw.slerp(q_mid, slash_t * 2.0)
            } else {
                q_mid.slerp(q_end, (slash_t - 0.5) * 2.0)
            };
            r_arm_rot = hand_q.slerp(Quat::IDENTITY, recov_t);
        }
    }

    // Rock-solid visibility enforcement across ALL knife holders (zero get_single_mut drop, zero lingering blade!)
    for (mut k_tf, mut k_vis) in knife_q.iter_mut() {
        if show_knife_now {
            *k_vis = Visibility::Inherited;
            k_tf.translation = KNIFE_HAND_POS;
            k_tf.rotation = knife_hand_rot;
            k_tf.scale = Vec3::splat(0.95);
        } else {
            *k_vis = Visibility::Hidden;
            k_tf.scale = Vec3::ZERO;
        }
    }

    // Apply primary weapon drop during melee without disturbing the knife arc!
    if let Some(wp_ent) = vm.weapon_holder {
        if let Ok((mut wp_tf, _)) = sub_tf_q.get_mut(wp_ent) {
            wp_tf.translation = Vec3::new(0.0, weapon_drop_y, 0.0);
        }
    }

    // Write final spring-composed transform onto `ViewmodelRoot`
    *root_vis = Visibility::Visible;
    vm_tf.translation = pos;
    vm_tf.rotation = rot;

    // -------------------------------------------------------------------------
    // 4. Drive Live Mechanical Weapon Parts & Articulated FPS Arm Pivots!
    // -------------------------------------------------------------------------
    // Shotgun post-shot pump action (`Stakeout.Wood_Pump` + `L_Arm_Pivot` in exact lockstep!)
    if wid == WeaponId::Stakeout && vm.pump_timer > 0.0 && op.reload_timer <= 0.0 {
        let pu = (1.0 - vm.pump_timer / 0.38).clamp(0.0, 1.0);
        // Short 0.10s recoil delay, then crisp backward pull & forward slam!
        let cyc = if pu > 0.22 {
            let s = ((pu - 0.22) / 0.78).clamp(0.0, 1.0);
            (s * std::f32::consts::PI).sin() * 0.098
        } else {
            0.0
        };
        pump_offset_z = pump_offset_z.max(cyc);
    }

    // Magazine mesh transform & visibility during 5-stage reload
    if let Some((ent, rest)) = vm.mag_node {
        if let Ok((mut tf, vis_opt)) = sub_tf_q.get_mut(ent) {
            tf.translation = rest.translation + mag_offset;
            if let Some(mut vis) = vis_opt {
                *vis = if mag_hidden {
                    Visibility::Hidden
                } else {
                    Visibility::Inherited
                };
            }
        }
    }

    // M1911 live slide blowback + empty-mag slide lockback!
    let slide_target = if wid == WeaponId::M1911 && op.cur_weapon().mag_ammo == 0 && op.reload_timer <= 0.0 {
        0.038
    } else {
        0.0
    };
    let slide_z = vm
        .slide_blowback_spring
        .step(slide_target, 0.022, dt)
        .clamp(0.0, 0.046);
    if let Some((ent, rest)) = vm.slide_node {
        if let Ok((mut tf, _)) = sub_tf_q.get_mut(ent) {
            tf.translation = rest.translation + Vec3::new(0.0, 0.0, slide_z);
        }
    }

    // Stakeout pump-action forend slide
    if let Some((ent, rest)) = vm.pump_node {
        if let Ok((mut tf, _)) = sub_tf_q.get_mut(ent) {
            tf.translation = rest.translation + Vec3::new(0.0, 0.0, pump_offset_z);
        }
    }

    // Raygun charge dial spin
    if let Some((ent, rest)) = vm.dial_node {
        if let Ok((mut tf, _)) = sub_tf_q.get_mut(ent) {
            let spin = t_sec * (2.4 + op.recoil_pitch * 22.0);
            tf.rotation = rest.rotation * Quat::from_rotation_z(spin);
        }
    }

    // Articulated Left Arm Pivot (per-weapon forend spacing + reload mag/bolt + shotgun pump!)
    if let Some((ent, rest)) = vm.l_arm_pivot {
        if let Ok((mut tf, _)) = sub_tf_q.get_mut(ent) {
            tf.translation = rest.translation
                + l_arm_offset
                + Vec3::new(0.0, weapon_drop_y * 0.85, pump_offset_z * VM_WEAPON_SCALE);
            tf.rotation = rest.rotation * l_arm_rot;
        }
    }

    // Articulated Right Arm Pivot (follows pistol grip + sweeps cleanly during melee knife!)
    if let Some((ent, rest)) = vm.r_arm_pivot {
        if let Ok((mut tf, _)) = sub_tf_q.get_mut(ent) {
            tf.translation = rest.translation + r_arm_offset;
            tf.rotation = rest.rotation * r_arm_rot;
        }
    }
}
