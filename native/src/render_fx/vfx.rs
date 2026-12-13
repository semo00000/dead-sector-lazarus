use bevy::ecs::system::SystemParam;
use bevy::pbr::NotShadowCaster;
use bevy::prelude::*;
use rand::Rng;

use crate::core::components::{
    EjectionPortSocket, MainCamera, MuzzleFlashLight, MuzzleSocket, ShockwaveRingFx, SparkFx,
    TracerFx, ViewmodelRoot,
};
use crate::core::events::{
    BossEvent, BulletImpactEvent, FieldUpgradeEvent, GrenadeDetonateEvent, InteractionEvent,
    InteractionKind, MatchResetEvent, WeaponFireEvent,
};
use crate::core::state::{
    CameraRigState, ExplosionKind, FieldUpgradeKind, GameWorldState, ImpactSurfaceKind,
};
use crate::map::FacilityMap;
use crate::render_fx::materials::{
    BallisticVfxMaterial, ShockwaveRingMaterial, ShockwaveRingUniform, VfxAssetCache,
};

// =============================================================================
// AAA Zero-Leak Combat, Ballistic & Boss VFX Pipeline
// - Replaces blocky 3-cube muzzle star -> crossed 3-fin volumetric gas-jet plume
// - Replaces fat tracer cylinders -> tapered additive HDR ballistic ribbons
// - Replaces giant glossy red blood balls -> depth-faded dark-crimson mist puffs
//   + micro directional splatter streaks
// - Replaces flat orange Warden torus -> turbulent magma-plasma shockwave shader
// - Reuses pre-allocated `VfxAssetCache` handles (zero per-shot GPU leaks!)
// =============================================================================

#[derive(Component)]
pub struct MuzzleConeFx {
    pub timer: f32,
    pub max_time: f32,
    pub is_energy_or_pap: bool,
}

#[derive(Component)]
pub struct ShellCasingFx {
    pub vel: Vec3,
    pub ang_vel: Vec3,
    pub timer: f32,
}

#[derive(Component)]
pub struct TransientPuffFx {
    pub vel: Vec3,
    pub timer: f32,
    pub max_time: f32,
    pub base_scale: f32,
    pub grow_rate: f32,
}

#[derive(Component)]
pub struct SparkStreakFx {
    pub vel: Vec3,
    pub timer: f32,
    pub max_time: f32,
    pub is_blood_drop: bool,
}

#[derive(Component)]
pub struct TracerStreakFx {
    pub timer: f32,
}

#[derive(Component)]
pub struct ShockwaveVisualFx {
    pub radius: f32,
    pub max_radius: f32,
    pub speed: f32,
    pub mat_handle: Handle<ShockwaveRingMaterial>,
}

#[derive(Component)]
pub struct TransientFlashLight {
    pub timer: f32,
    pub max_time: f32,
    pub peak_intensity: f32,
}

#[derive(Component)]
pub struct FallbackMuzzleCone;

/// Attaches a 3-fin volumetric muzzle flash mesh to every existing `MuzzleSocket` (or a
/// `ViewmodelRoot` fallback until `animation::viewmodel` spawns per-weapon `MuzzleSocket`s).
pub fn attach_muzzle_cone_to_viewmodel(
    mut commands: Commands,
    cache: Res<VfxAssetCache>,
    socket_q: Query<Entity, With<MuzzleSocket>>,
    vm_q: Query<Entity, With<ViewmodelRoot>>,
) {
    let mut attached_any = false;
    for sock in socket_q.iter() {
        attached_any = true;
        commands.entity(sock).with_children(|p| {
            p.spawn((
                Name::new("VolumetricMuzzleCone"),
                MuzzleConeFx {
                    timer: 0.0,
                    max_time: 0.088,
                    is_energy_or_pap: false,
                },
                NotShadowCaster,
                Mesh3d(cache.muzzle_plume_mesh.clone()),
                MeshMaterial3d(cache.muzzle_ballistic_mat.clone()),
                Transform::IDENTITY,
                Visibility::Hidden,
            ));
        });
    }
    if !attached_any {
        if let Ok(vm_ent) = vm_q.get_single() {
            commands.entity(vm_ent).with_children(|p| {
                p.spawn((
                    Name::new("VolumetricMuzzleConeFallback"),
                    FallbackMuzzleCone,
                    MuzzleConeFx {
                        timer: 0.0,
                        max_time: 0.088,
                        is_energy_or_pap: false,
                    },
                    NotShadowCaster,
                    Mesh3d(cache.muzzle_plume_mesh.clone()),
                    MeshMaterial3d(cache.muzzle_ballistic_mat.clone()),
                    Transform::from_xyz(0.0, 0.015, -0.48),
                    Visibility::Hidden,
                ));
            });
        }
    }
}

/// Attaches a `MuzzleConeFx` child onto EVERY newly spawned per-weapon `MuzzleSocket`
/// (inactive weapon sockets automatically inherit `Visibility::Hidden` from `ViewmodelMesh`!)
/// and removes any temporary `FallbackMuzzleCone` on `ViewmodelRoot`.
pub fn sync_muzzle_cone_socket(
    mut commands: Commands,
    cache: Res<VfxAssetCache>,
    added_sock: Query<Entity, Added<MuzzleSocket>>,
    fallback_q: Query<Entity, With<FallbackMuzzleCone>>,
) {
    let mut any_added = false;
    for sock in added_sock.iter() {
        any_added = true;
        commands.entity(sock).with_children(|p| {
            p.spawn((
                Name::new("VolumetricMuzzleCone"),
                MuzzleConeFx {
                    timer: 0.0,
                    max_time: 0.088,
                    is_energy_or_pap: false,
                },
                NotShadowCaster,
                Mesh3d(cache.muzzle_plume_mesh.clone()),
                MeshMaterial3d(cache.muzzle_ballistic_mat.clone()),
                Transform::IDENTITY,
                Visibility::Hidden,
            ));
        });
    }
    if any_added {
        for fb in fallback_q.iter() {
            commands.entity(fb).despawn_recursive();
        }
    }
}

#[derive(SystemParam)]
pub struct VfxEventReaders<'w, 's> {
    pub reset: EventReader<'w, 's, MatchResetEvent>,
    pub fire: EventReader<'w, 's, WeaponFireEvent>,
    pub impact: EventReader<'w, 's, BulletImpactEvent>,
    pub boss: EventReader<'w, 's, BossEvent>,
    pub field: EventReader<'w, 's, FieldUpgradeEvent>,
    pub grenade: EventReader<'w, 's, GrenadeDetonateEvent>,
    pub interact: EventReader<'w, 's, InteractionEvent>,
}

/// Consumes all combat, ballistic, explosion, field upgrade, interaction, boss shockwave,
/// and match-reset events unconditionally every frame (`FrameSet::RenderFx`).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn handle_combat_and_boss_vfx_events(
    mut commands: Commands,
    state: Res<GameWorldState>,
    map: Res<FacilityMap>,
    cache: Res<VfxAssetCache>,
    mut rig: ResMut<CameraRigState>,
    mut ballistic_mats: ResMut<Assets<BallisticVfxMaterial>>,
    mut shock_mats: ResMut<Assets<ShockwaveRingMaterial>>,
    mut events: VfxEventReaders,
    eject_q: Query<&GlobalTransform, With<EjectionPortSocket>>,
    mut muzzle_light_q: Query<(&mut MuzzleFlashLight, &mut PointLight)>,
    mut cone_q: Query<(&mut MuzzleConeFx, &mut MeshMaterial3d<BallisticVfxMaterial>, &mut Transform, &mut Visibility)>,
    transient_q: Query<
        (Entity, Option<&ShockwaveVisualFx>),
        Or<(
            With<TracerStreakFx>,
            With<SparkStreakFx>,
            With<ShellCasingFx>,
            With<TransientPuffFx>,
            With<ShockwaveVisualFx>,
            With<TransientFlashLight>,
            With<TracerFx>,
            With<SparkFx>,
            With<ShockwaveRingFx>,
        )>,
    >,
) {
    // 1. Unconditional MatchResetEvent cleanup (prevents ghost VFX across restarts!)
    let mut did_reset = false;
    for _ in events.reset.read() {
        did_reset = true;
    }
    if did_reset {
        for (ent, sw_opt) in transient_q.iter() {
            if let Some(sw) = sw_opt {
                shock_mats.remove(&sw.mat_handle);
            }
            commands.entity(ent).despawn_recursive();
        }
        for (mut mf, mut pl) in muzzle_light_q.iter_mut() {
            mf.timer = 0.0;
            pl.intensity = 0.0;
        }
        for (mut cone, _, _, mut vis) in cone_q.iter_mut() {
            cone.timer = 0.0;
            *vis = Visibility::Hidden;
        }
        rig.muzzle_flash_timer = 0.0;
    }

    let mut rng = rand::thread_rng();
    let max_fire = if state.sim_speed > 1 { 3 } else { 8 };
    let max_imp = if state.sim_speed > 1 { 6 } else { 14 };

    // 2. WeaponFireEvent -> Volumetric Muzzle Plume + Muzzle Light + Brass Casing + Gunsmoke Wisp
    let mut fire_count = 0usize;
    for ev in events.fire.read() {
        if fire_count >= max_fire {
            continue;
        }
        fire_count += 1;
        let energy_or_pap = ev.is_energy || ev.pap_tier > 0;

        if ev.is_observed_pov {
            let light_col = if ev.is_energy {
                Color::srgb(0.24, 0.96, 0.72)
            } else if ev.pap_tier > 0 {
                Color::srgb(0.68, 0.42, 1.0)
            } else {
                Color::srgb(1.0, 0.72, 0.30)
            };
            for (mut mf, mut pl) in muzzle_light_q.iter_mut() {
                mf.timer = 0.088;
                pl.color = light_col;
                pl.intensity = 115_000.0;
            }
            rig.muzzle_flash_timer = 0.088;

            let roll = rng.gen_range(0.0..std::f32::consts::TAU);
            let scale_j = rng.gen_range(0.88..1.16);
            let seed = rng.gen_range(0.0..100.0);
            let mat_h = if energy_or_pap {
                cache.muzzle_energy_mat.clone()
            } else {
                cache.muzzle_ballistic_mat.clone()
            };
            if let Some(m) = ballistic_mats.get_mut(&mat_h) {
                m.uniform.params.z = 0.0;
                m.uniform.params.w = seed;
            }
            for (mut cone, mut mat_comp, mut tf, mut vis) in cone_q.iter_mut() {
                cone.timer = 0.088;
                cone.max_time = 0.088;
                cone.is_energy_or_pap = energy_or_pap;
                mat_comp.0 = mat_h.clone();
                tf.rotation = Quat::from_rotation_z(roll);
                tf.scale = Vec3::splat(scale_j);
                *vis = Visibility::Visible;
            }

            // Eject tiny dark-brass casing cleanly clear of the near-lens cone + subtle gunsmoke
            if !ev.is_energy {
                let up_v = ev.right_dir.cross(ev.aim_dir).normalize_or_zero();
                let base_eject = eject_q
                    .iter()
                    .next()
                    .map(|g| g.translation())
                    .unwrap_or_else(|| ev.muzzle_origin - ev.aim_dir * 0.24 + ev.right_dir * 0.08);
                let eject_origin = base_eject + ev.aim_dir * 0.14 + ev.right_dir * 0.10;

                let c_vel = ev.right_dir * rng.gen_range(2.85..3.85)
                    + up_v * rng.gen_range(1.35..1.95)
                    + ev.aim_dir * rng.gen_range(0.55..0.95);
                commands.spawn((
                    ShellCasingFx {
                        vel: c_vel,
                        ang_vel: Vec3::new(
                            rng.gen_range(-28.0..28.0),
                            rng.gen_range(-28.0..28.0),
                            rng.gen_range(-28.0..28.0),
                        ),
                        timer: 0.95,
                    },
                    NotShadowCaster,
                    Mesh3d(cache.brass_casing_mesh.clone()),
                    MeshMaterial3d(cache.brass_mat.clone()),
                    Transform::from_translation(eject_origin),
                ));

                // Soft depth-faded gunsmoke wisp well forward of barrel exit
                commands.spawn((
                    TransientPuffFx {
                        vel: ev.aim_dir * 0.75 + Vec3::Y * rng.gen_range(0.35..0.60),
                        timer: 0.28,
                        max_time: 0.28,
                        base_scale: 0.11,
                        grow_rate: 0.90,
                    },
                    NotShadowCaster,
                    Mesh3d(cache.puff_quad_mesh.clone()),
                    MeshMaterial3d(cache.gunsmoke_puff_mat.clone()),
                    Transform::from_translation(ev.muzzle_origin + ev.aim_dir * 0.22)
                        .with_scale(Vec3::splat(0.11)),
                ));
            }
        } else {
            // 3P AI squadmate firing flash (compact transient world point light -> readable squad crossfire!)
            let col = if ev.is_energy {
                Color::srgb(0.20, 0.95, 0.68)
            } else if ev.pap_tier > 0 {
                Color::srgb(0.65, 0.38, 1.0)
            } else {
                Color::srgb(1.0, 0.72, 0.32)
            };
            commands.spawn((
                TransientFlashLight {
                    timer: 0.055,
                    max_time: 0.055,
                    peak_intensity: 58_000.0,
                },
                PointLight {
                    color: col,
                    intensity: 58_000.0,
                    range: 7.5,
                    radius: 0.05,
                    shadows_enabled: false,
                    ..default()
                },
                Transform::from_translation(ev.muzzle_origin),
            ));
        }
    }

    // 3. BulletImpactEvent -> Tapered Ballistic Tracer Ribbon + Surface-Accurate Impact VFX
    let mut imp_count = 0usize;
    for ev in events.impact.read() {
        if imp_count >= max_imp {
            break;
        }
        imp_count += 1;

        let seg = ev.hit_pos - ev.start_pos;
        let seg_len = seg.length();
        if seg_len > 0.35 {
            let dir = seg / seg_len;
            let rot = Quat::from_rotation_arc(Vec3::Y, dir);
            let tracer_mat = if ev.is_energy {
                cache.tracer_energy_mat.clone()
            } else if ev.pap_tier > 0 {
                cache.tracer_pap_mat.clone()
            } else {
                cache.tracer_ballistic_mat.clone()
            };
            let draw_len = seg_len.min(28.0);
            let mid = ev.hit_pos - dir * (draw_len * 0.5);
            commands.spawn((
                TracerStreakFx { timer: 0.095 },
                NotShadowCaster,
                Mesh3d(cache.tracer_ribbon_mesh.clone()),
                MeshMaterial3d(tracer_mat),
                Transform::from_translation(mid)
                    .with_rotation(rot)
                    .with_scale(Vec3::new(1.0, draw_len, 1.0)),
            ));
        }

        let nrm = ev.hit_normal.normalize_or_zero();
        let up_bias = if nrm.length_squared() < 0.1 { Vec3::Y } else { nrm };

        match ev.surface {
            ImpactSurfaceKind::Metal | ImpactSurfaceKind::BossArmor => {
                let spark_mat = if ev.is_energy || ev.pap_tier > 0 {
                    cache.spark_energy_mat.clone()
                } else {
                    cache.spark_metal_mat.clone()
                };
                let count = if matches!(ev.surface, ImpactSurfaceKind::BossArmor) { 8 } else { 5 };
                for _ in 0..count {
                    let spread = Vec3::new(
                        rng.gen_range(-2.6..2.6),
                        rng.gen_range(0.8..3.8),
                        rng.gen_range(-2.6..2.6),
                    );
                    let vel = up_bias * rng.gen_range(2.2..4.6) + spread;
                    let dir = vel.normalize_or_zero();
                    let rot = if dir.length_squared() > 0.01 {
                        Quat::from_rotation_arc(Vec3::Y, dir)
                    } else {
                        Quat::IDENTITY
                    };
                    let life = rng.gen_range(0.18..0.34);
                    commands.spawn((
                        SparkStreakFx {
                            vel,
                            timer: life,
                            max_time: life,
                            is_blood_drop: false,
                        },
                        NotShadowCaster,
                        Mesh3d(cache.spark_streak_mesh.clone()),
                        MeshMaterial3d(spark_mat.clone()),
                        Transform::from_translation(ev.hit_pos + up_bias * 0.03)
                            .with_rotation(rot)
                            .with_scale(Vec3::new(0.95, 0.22, 0.95)),
                    ));
                }
                commands.spawn((
                    TransientFlashLight {
                        timer: 0.06,
                        max_time: 0.06,
                        peak_intensity: 28_000.0,
                    },
                    PointLight {
                        color: if ev.pap_tier > 0 {
                            Color::srgb(0.68, 0.42, 1.0)
                        } else {
                            Color::srgb(1.0, 0.64, 0.22)
                        },
                        intensity: 28_000.0,
                        range: 4.0,
                        radius: 0.04,
                        shadows_enabled: false,
                        ..default()
                    },
                    Transform::from_translation(ev.hit_pos + up_bias * 0.06),
                ));
            }
            ImpactSurfaceKind::Concrete => {
                // Flint sparks + soft depth-faded concrete dust puff (zero chunky spheres!)
                for _ in 0..3 {
                    let vel = up_bias * rng.gen_range(1.6..3.2)
                        + Vec3::new(
                            rng.gen_range(-1.9..1.9),
                            rng.gen_range(0.5..2.4),
                            rng.gen_range(-1.9..1.9),
                        );
                    let dir = vel.normalize_or_zero();
                    let rot = if dir.length_squared() > 0.01 {
                        Quat::from_rotation_arc(Vec3::Y, dir)
                    } else {
                        Quat::IDENTITY
                    };
                    let life = rng.gen_range(0.14..0.24);
                    commands.spawn((
                        SparkStreakFx {
                            vel,
                            timer: life,
                            max_time: life,
                            is_blood_drop: false,
                        },
                        NotShadowCaster,
                        Mesh3d(cache.spark_streak_mesh.clone()),
                        MeshMaterial3d(cache.spark_concrete_mat.clone()),
                        Transform::from_translation(ev.hit_pos + up_bias * 0.02)
                            .with_rotation(rot)
                            .with_scale(Vec3::new(0.75, 0.14, 0.75)),
                    ));
                }
                for _ in 0..2 {
                    let life = rng.gen_range(0.28..0.44);
                    commands.spawn((
                        TransientPuffFx {
                            vel: up_bias * rng.gen_range(0.35..0.85)
                                + Vec3::new(rng.gen_range(-0.4..0.4), rng.gen_range(0.15..0.55), rng.gen_range(-0.4..0.4)),
                            timer: life,
                            max_time: life,
                            base_scale: 0.18,
                            grow_rate: 1.35,
                        },
                        NotShadowCaster,
                        Mesh3d(cache.puff_quad_mesh.clone()),
                        MeshMaterial3d(cache.concrete_dust_mat.clone()),
                        Transform::from_translation(ev.hit_pos + up_bias * 0.04)
                            .with_scale(Vec3::splat(0.18)),
                    ));
                }
            }
            ImpactSurfaceKind::Flesh => {
                // Soft dark-crimson bio-mist puffs + directional splatter streaks (ZERO giant glossy balls!)
                let puff_count = if ev.is_headshot { 4 } else { 2 };
                let drop_count = if ev.is_headshot { 6 } else { 4 };
                for _ in 0..puff_count {
                    let life = rng.gen_range(0.24..0.38);
                    let base = if ev.is_headshot { 0.28 } else { 0.22 };
                    commands.spawn((
                        TransientPuffFx {
                            vel: up_bias * rng.gen_range(0.4..1.1)
                                + Vec3::new(rng.gen_range(-0.6..0.6), rng.gen_range(0.1..0.7), rng.gen_range(-0.6..0.6)),
                            timer: life,
                            max_time: life,
                            base_scale: base,
                            grow_rate: 1.45,
                        },
                        NotShadowCaster,
                        Mesh3d(cache.puff_quad_mesh.clone()),
                        MeshMaterial3d(cache.blood_mist_mat.clone()),
                        Transform::from_translation(
                            ev.hit_pos
                                + Vec3::new(
                                    rng.gen_range(-0.08..0.08),
                                    rng.gen_range(-0.06..0.08),
                                    rng.gen_range(-0.08..0.08),
                                ),
                        )
                        .with_scale(Vec3::splat(base)),
                    ));
                }
                for _ in 0..drop_count {
                    let vel = up_bias * rng.gen_range(1.2..2.8)
                        + Vec3::new(
                            rng.gen_range(-2.2..2.2),
                            rng.gen_range(0.4..2.4),
                            rng.gen_range(-2.2..2.2),
                        );
                    let dir = vel.normalize_or_zero();
                    let rot = if dir.length_squared() > 0.01 {
                        Quat::from_rotation_arc(Vec3::Y, dir)
                    } else {
                        Quat::IDENTITY
                    };
                    let life = rng.gen_range(0.18..0.30);
                    commands.spawn((
                        SparkStreakFx {
                            vel,
                            timer: life,
                            max_time: life,
                            is_blood_drop: true,
                        },
                        NotShadowCaster,
                        Mesh3d(cache.blood_drop_mesh.clone()),
                        MeshMaterial3d(cache.blood_drop_mat.clone()),
                        Transform::from_translation(ev.hit_pos)
                            .with_rotation(rot)
                            .with_scale(Vec3::new(0.85, 0.12, 0.85)),
                    ));
                }
            }
        }
    }

    // 4. BossEvent::ShockwaveEmitted -> Custom `ShockwaveRingMaterial` Expanding Magma-Plasma Wave!
    for ev in events.boss.read() {
        if let BossEvent::ShockwaveEmitted {
            origin,
            max_radius,
            speed,
            ..
        } = *ev
        {
            let floor_y = map.resolve_support_y(origin.x, origin.y + 0.5, origin.z, 1.0);
            let spawn_pos = Vec3::new(origin.x, origin.y.max(floor_y + 0.16), origin.z);
            let start_radius = 1.65_f32;
            let init_progress = (start_radius / max_radius.max(1.0)).clamp(0.08, 0.5);

            let mat_handle = shock_mats.add(ShockwaveRingMaterial {
                uniform: ShockwaveRingUniform {
                    core_color: LinearRgba::new(1.0, 0.80, 0.36, 1.0),
                    outer_color: LinearRgba::new(1.0, 0.18, 0.05, 1.0),
                    params: Vec4::new(init_progress, 4.6, 0.24, 0.28),
                },
            });
            let quad_scale = start_radius / 0.92;
            commands.spawn((
                Name::new("WardenPlasmaShockwave"),
                ShockwaveVisualFx {
                    radius: start_radius,
                    max_radius,
                    speed,
                    mat_handle: mat_handle.clone(),
                },
                NotShadowCaster,
                Mesh3d(cache.shockwave_quad_mesh.clone()),
                MeshMaterial3d(mat_handle),
                Transform::from_translation(spawn_pos)
                    .with_scale(Vec3::new(quad_scale, 1.0, quad_scale)),
            ));

            commands.spawn((
                TransientFlashLight {
                    timer: 0.42,
                    max_time: 0.42,
                    peak_intensity: 260_000.0,
                },
                PointLight {
                    color: Color::srgb(1.0, 0.32, 0.10),
                    intensity: 260_000.0,
                    range: 16.0,
                    radius: 0.35,
                    shadows_enabled: false,
                    ..default()
                },
                Transform::from_translation(spawn_pos + Vec3::Y * 0.8),
            ));
        }
    }

    // 5. GrenadeDetonateEvent -> Blast Flash + Radial Sparks + Expanding Smoke Plume
    for ev in events.grenade.read() {
        let (flash_col, spark_mat) = match ev.kind {
            ExplosionKind::EnergyMine => (Color::srgb(0.22, 0.88, 1.0), cache.spark_energy_mat.clone()),
            ExplosionKind::PapExplosive => (Color::srgb(0.68, 0.32, 1.0), cache.spark_energy_mat.clone()),
            ExplosionKind::RaygunSplash => (Color::srgb(0.18, 1.0, 0.56), cache.spark_energy_mat.clone()),
            ExplosionKind::FragGrenade => (Color::srgb(1.0, 0.58, 0.18), cache.spark_metal_mat.clone()),
        };
        commands.spawn((
            TransientFlashLight {
                timer: 0.32,
                max_time: 0.32,
                peak_intensity: 240_000.0,
            },
            PointLight {
                color: flash_col,
                intensity: 240_000.0,
                range: (ev.radius * 2.2).clamp(8.0, 18.0),
                radius: 0.25,
                shadows_enabled: false,
                ..default()
            },
            Transform::from_translation(ev.world_pos + Vec3::Y * 0.45),
        ));
        for _ in 0..12 {
            let vel = Vec3::new(
                rng.gen_range(-6.2..6.2),
                rng.gen_range(2.2..7.5),
                rng.gen_range(-6.2..6.2),
            );
            let dir = vel.normalize_or_zero();
            let rot = Quat::from_rotation_arc(Vec3::Y, dir);
            let life = rng.gen_range(0.26..0.46);
            commands.spawn((
                SparkStreakFx {
                    vel,
                    timer: life,
                    max_time: life,
                    is_blood_drop: false,
                },
                NotShadowCaster,
                Mesh3d(cache.spark_streak_mesh.clone()),
                MeshMaterial3d(spark_mat.clone()),
                Transform::from_translation(ev.world_pos + Vec3::Y * 0.25)
                    .with_rotation(rot)
                    .with_scale(Vec3::new(1.1, 0.32, 1.1)),
            ));
        }
        for _ in 0..5 {
            let life = rng.gen_range(0.55..0.85);
            commands.spawn((
                TransientPuffFx {
                    vel: Vec3::new(
                        rng.gen_range(-1.4..1.4),
                        rng.gen_range(0.9..2.2),
                        rng.gen_range(-1.4..1.4),
                    ),
                    timer: life,
                    max_time: life,
                    base_scale: 0.48,
                    grow_rate: 2.2,
                },
                NotShadowCaster,
                Mesh3d(cache.puff_quad_mesh.clone()),
                MeshMaterial3d(cache.concrete_dust_mat.clone()),
                Transform::from_translation(ev.world_pos + Vec3::Y * 0.35)
                    .with_scale(Vec3::splat(0.48)),
            ));
        }
    }

    // 6. FieldUpgradeEvent & Major InteractionEvent -> Crisp Energy Surge Flash
    for ev in events.field.read() {
        let col = match ev.kind {
            FieldUpgradeKind::AetherShroud => Color::srgb(0.62, 0.32, 1.0),
            FieldUpgradeKind::HealingAura => Color::srgb(0.20, 0.96, 0.56),
            FieldUpgradeKind::RingOfFire => Color::srgb(1.0, 0.42, 0.12),
            FieldUpgradeKind::EnergyMine => Color::srgb(0.18, 0.86, 1.0),
        };
        commands.spawn((
            TransientFlashLight {
                timer: 0.45,
                max_time: 0.45,
                peak_intensity: 140_000.0,
            },
            PointLight {
                color: col,
                intensity: 140_000.0,
                range: 11.0,
                radius: 0.20,
                shadows_enabled: false,
                ..default()
            },
            Transform::from_translation(ev.world_pos + Vec3::Y * 1.1),
        ));
    }

    for ev in events.interact.read() {
        let flash_col = match ev.kind {
            InteractionKind::PackAPunched { .. } => Some(Color::srgb(0.66, 0.34, 1.0)),
            InteractionKind::PowerRestored => Some(Color::srgb(0.28, 0.92, 1.0)),
            InteractionKind::RelayCompleted(_) => Some(Color::srgb(0.20, 0.96, 0.52)),
            _ => None,
        };
        if let Some(col) = flash_col {
            commands.spawn((
                TransientFlashLight {
                    timer: 0.50,
                    max_time: 0.50,
                    peak_intensity: 130_000.0,
                },
                PointLight {
                    color: col,
                    intensity: 130_000.0,
                    range: 10.5,
                    radius: 0.18,
                    shadows_enabled: false,
                    ..default()
                },
                Transform::from_translation(ev.world_pos + Vec3::Y * 1.3),
            ));
        }
    }
}

#[derive(SystemParam)]
pub struct TransientVfxAssets<'w> {
    pub map: Res<'w, FacilityMap>,
    pub cache: Res<'w, VfxAssetCache>,
    pub rig: ResMut<'w, CameraRigState>,
    pub ballistic_mats: ResMut<'w, Assets<BallisticVfxMaterial>>,
    pub shock_mats: ResMut<'w, Assets<ShockwaveRingMaterial>>,
}

/// Advances muzzle flash quadratic decay, tracers, floor-bouncing sparks, tumbling brass casings,
/// camera-facing puffs, expanding Warden shockwaves, and transient impact flash lights.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn animate_transient_vfx(
    mut commands: Commands,
    time: Res<Time>,
    mut assets: TransientVfxAssets,
    cam_q: Query<&GlobalTransform, With<MainCamera>>,
    mut muzzle_light_q: Query<(&mut MuzzleFlashLight, &mut PointLight), Without<TransientFlashLight>>,
    mut cone_q: Query<(&mut MuzzleConeFx, &mut Visibility)>,
    mut tracer_q: Query<(Entity, &mut TracerStreakFx)>,
    mut spark_q: Query<
        (Entity, &mut SparkStreakFx, &mut Transform),
        (Without<ShellCasingFx>, Without<TransientPuffFx>, Without<ShockwaveVisualFx>),
    >,
    mut casing_q: Query<
        (Entity, &mut ShellCasingFx, &mut Transform),
        (Without<SparkStreakFx>, Without<TransientPuffFx>, Without<ShockwaveVisualFx>),
    >,
    mut puff_q: Query<
        (Entity, &mut TransientPuffFx, &mut Transform),
        (Without<SparkStreakFx>, Without<ShellCasingFx>, Without<ShockwaveVisualFx>),
    >,
    mut ring_q: Query<
        (Entity, &mut ShockwaveVisualFx, &mut Transform),
        (Without<SparkStreakFx>, Without<ShellCasingFx>, Without<TransientPuffFx>),
    >,
    mut flash_q: Query<(Entity, &mut TransientFlashLight, &mut PointLight), Without<MuzzleFlashLight>>,
) {
    let dt = time.delta_secs();
    if dt <= 0.0 {
        return;
    }

    // 1. Muzzle Flash Light (smooth quadratic decay)
    assets.rig.muzzle_flash_timer = (assets.rig.muzzle_flash_timer - dt).max(0.0);
    for (mut mf, mut pl) in muzzle_light_q.iter_mut() {
        if mf.timer > 0.0 {
            mf.timer = (mf.timer - dt).max(0.0);
            let u = (mf.timer / 0.088).clamp(0.0, 1.0);
            pl.intensity = 115_000.0 * u * u;
        } else {
            pl.intensity = 0.0;
        }
    }

    // 2. Volumetric Muzzle Cone Age & Hide
    for (mut cone, mut vis) in cone_q.iter_mut() {
        if cone.timer > 0.0 {
            cone.timer = (cone.timer - dt).max(0.0);
            let age = (1.0 - cone.timer / cone.max_time.max(0.001)).clamp(0.0, 1.0);
            let h = if cone.is_energy_or_pap {
                &assets.cache.muzzle_energy_mat
            } else {
                &assets.cache.muzzle_ballistic_mat
            };
            if let Some(m) = assets.ballistic_mats.get_mut(h) {
                m.uniform.params.z = age;
            }
            if cone.timer <= 0.0 {
                *vis = Visibility::Hidden;
            }
        }
    }

    // 3. Ballistic Tracer Ribbons
    for (e, mut tr) in tracer_q.iter_mut() {
        tr.timer -= dt;
        if tr.timer <= 0.0 {
            commands.entity(e).despawn_recursive();
        }
    }

    // 4. Velocity-Stretched Impact Sparks & Blood Droplet Streaks (with floor bounce!)
    for (e, mut sp, mut tf) in spark_q.iter_mut() {
        sp.timer -= dt;
        sp.vel.y -= 11.2 * dt;
        tf.translation += sp.vel * dt;

        // Ground collision bounce for metal/concrete ricochet sparks
        if !sp.is_blood_drop && sp.vel.y < 0.0 {
            let floor_y = assets.map.resolve_support_y(
                tf.translation.x,
                tf.translation.y + 0.35,
                tf.translation.z,
                0.4,
            );
            if tf.translation.y < floor_y + 0.03 {
                tf.translation.y = floor_y + 0.03;
                sp.vel.y = -sp.vel.y * 0.42;
                sp.vel.x *= 0.68;
                sp.vel.z *= 0.68;
            }
        }

        let spd = sp.vel.length();
        if spd > 0.05 {
            tf.rotation = Quat::from_rotation_arc(Vec3::Y, sp.vel / spd);
            let life_frac = (sp.timer / sp.max_time.max(0.01)).clamp(0.0, 1.0);
            let len = if sp.is_blood_drop {
                (spd * 0.028).clamp(0.04, 0.14) * life_frac
            } else {
                (spd * 0.052).clamp(0.06, 0.32) * (0.45 + 0.55 * life_frac)
            };
            tf.scale = Vec3::new(0.85, len.max(0.02), 0.85);
        }

        if sp.timer <= 0.0 {
            commands.entity(e).despawn_recursive();
        }
    }

    // 5. Tumbling Brass Shell Casings (with floor bounce!)
    for (e, mut cs, mut tf) in casing_q.iter_mut() {
        cs.timer -= dt;
        cs.vel.y -= 9.8 * dt;
        tf.translation += cs.vel * dt;
        tf.rotate_local_x(cs.ang_vel.x * dt);
        tf.rotate_local_y(cs.ang_vel.y * dt);
        tf.rotate_local_z(cs.ang_vel.z * dt);

        if cs.vel.y < 0.0 {
            let floor_y = assets.map.resolve_support_y(
                tf.translation.x,
                tf.translation.y + 0.35,
                tf.translation.z,
                0.4,
            );
            if tf.translation.y < floor_y + 0.015 {
                tf.translation.y = floor_y + 0.015;
                cs.vel.y = -cs.vel.y * 0.35;
                cs.vel.x *= 0.55;
                cs.vel.z *= 0.55;
                cs.ang_vel *= 0.5;
            }
        }

        if cs.timer <= 0.0 {
            commands.entity(e).despawn_recursive();
        }
    }

    // 6. Camera-Facing Soft Gunsmoke, Concrete Dust & Crimson Bio-Mist Puffs
    let cam_rot = cam_q
        .get_single()
        .map(|g| g.to_scale_rotation_translation().1)
        .unwrap_or(Quat::IDENTITY);
    for (e, mut puff, mut tf) in puff_q.iter_mut() {
        puff.timer -= dt;
        puff.vel *= (1.0 - 2.6 * dt).max(0.0);
        tf.translation += puff.vel * dt;
        tf.rotation = cam_rot;
        let age = (1.0 - puff.timer / puff.max_time.max(0.01)).clamp(0.0, 1.0);
        let s = puff.base_scale * (1.0 + age * puff.grow_rate);
        tf.scale = Vec3::splat(s);
        if puff.timer <= 0.0 {
            commands.entity(e).despawn_recursive();
        }
    }

    // 7. Expanding Lazarus Warden Plasma Shockwave Rings (with explicit asset removal on despawn!)
    for (e, mut sw, mut tf) in ring_q.iter_mut() {
        sw.radius += sw.speed * dt;
        let progress = (sw.radius / sw.max_radius.max(1.0)).clamp(0.0, 1.0);
        let quad_scale = sw.radius / 0.92;
        tf.scale = Vec3::new(quad_scale, 1.0, quad_scale);
        if let Some(m) = assets.shock_mats.get_mut(&sw.mat_handle) {
            m.uniform.params.x = progress;
        }
        if sw.radius >= sw.max_radius {
            assets.shock_mats.remove(&sw.mat_handle);
            commands.entity(e).despawn_recursive();
        }
    }

    // 8. Transient Impact / Explosion / Surge Flash Lights
    for (e, mut fl, mut pl) in flash_q.iter_mut() {
        fl.timer -= dt;
        let u = (fl.timer / fl.max_time.max(0.001)).clamp(0.0, 1.0);
        pl.intensity = fl.peak_intensity * u * u;
        if fl.timer <= 0.0 {
            commands.entity(e).despawn_recursive();
        }
    }
}
