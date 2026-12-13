use bevy::ecs::system::SystemParam;
use bevy::pbr::{FogVolume, NotShadowCaster};
use bevy::prelude::*;
use rand::Rng;

use crate::core::components::{MainCamera, PackAPunchVisual, PaPWeaponTarget};
use crate::core::state::GameWorldState;
use crate::map::FacilityMap;
use crate::render_fx::lighting::PowerSurgeState;
use crate::render_fx::materials::{
    AetherCamoExtension, AetherCamoMaterial, AetherFieldMaterial, ElectricArcMaterial,
    ElectricArcUniform, ReactorPlasmaMaterial, SteamVentMaterial, SteamVentUniform, VfxAssetCache,
};

// =============================================================================
// Volumetric Atmosphere, Spinning Exhaust Turbines, Steam Vents, Electrical Arcs,
// Dust Motes & Automatic glTF Custom World/PaP Shader Binding
// =============================================================================

#[derive(Component)]
pub struct CeilingExhaustFan {
    pub speed: f32,
}

#[derive(Component)]
pub struct DustMote {
    pub base: Vec3,
    pub phase: f32,
    pub speed: f32,
    pub amp: f32,
}

#[derive(Component)]
pub struct SteamVentBillboard;

#[derive(Component)]
pub struct ElectricArcLight {
    pub base_intensity: f32,
    pub seed: f32,
    pub period: f32,
    pub always_on: bool,
}

#[derive(Component)]
pub struct BoundShaderNode;

#[derive(Component)]
pub struct FallbackPaPVortex;

#[derive(Component)]
pub struct PaPOriginalBaseMaterial(pub Handle<StandardMaterial>);

#[derive(Component)]
pub struct PaPApplied {
    pub tier: u8,
}

#[allow(clippy::too_many_arguments)]
pub fn spawn_world_atmosphere(
    mut commands: Commands,
    cache: Res<VfxAssetCache>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut std_mats: ResMut<Assets<StandardMaterial>>,
    mut steam_mats: ResMut<Assets<SteamVentMaterial>>,
    mut arc_mats: ResMut<Assets<ElectricArcMaterial>>,
    pap_q: Query<Entity, With<PackAPunchVisual>>,
) {
    // 1. Oversized Raymarched Volumetric FogVolume spanning all 3 decks + beyond camera bounds.
    //    Paired with `ClusterConfig::Single` on `MainCamera` -> eliminates the Bevy 0.15
    //    near-plane rectangular fog cutout artifact (`bevy_03`)!
    commands.spawn((
        Name::new("FacilityVolumetricFogVolume"),
        FogVolume {
            fog_color: Color::srgb(0.40, 0.56, 0.74),
            density_factor: 0.0125,
            absorption: 0.32,
            scattering: 0.27,
            scattering_asymmetry: 0.64,
            light_tint: Color::srgb(0.92, 0.96, 1.0),
            light_intensity: 0.185,
            ..default()
        },
        Transform::from_xyz(0.0, 2.0, -2.0).with_scale(Vec3::new(68.0, 26.0, 78.0)),
    ));

    // 2. Two Upgraded 5-Blade Shrouded Ceiling Exhaust Turbines under the Atrium Volumetric Shafts.
    //    Rotating steel blades slice `Light_AtriumSouthShaft` & `Light_AtriumNorthShaft` into
    //    sweeping cinematic volumetric god-rays across all 3 decks!
    let fan_mat = std_mats.add(StandardMaterial {
        base_color: Color::srgb(0.12, 0.14, 0.16),
        metallic: 0.86,
        perceptual_roughness: 0.38,
        ..default()
    });
    let shroud_mat = std_mats.add(StandardMaterial {
        base_color: Color::srgb(0.17, 0.19, 0.21),
        metallic: 0.72,
        perceptual_roughness: 0.52,
        ..default()
    });
    let blade_mesh = meshes.add(Cuboid::new(2.25, 0.075, 0.52));
    let hub_mesh = meshes.add(Cylinder::new(0.48, 0.34));
    let shroud_seg_mesh = meshes.add(Cuboid::new(1.18, 0.42, 0.14));

    for (idx, fz, spd) in [(0, 2.2_f32, 0.62_f32), (1, -6.5_f32, -0.50_f32)] {
        // Rotating 5-blade rotor
        commands
            .spawn((
                Name::new(format!("AtriumExhaustFan_{}", idx)),
                CeilingExhaustFan { speed: spd },
                Transform::from_xyz(0.0, 7.12, fz),
                Visibility::Visible,
            ))
            .with_children(|fan| {
                fan.spawn((Mesh3d(hub_mesh.clone()), MeshMaterial3d(fan_mat.clone())));
                for b in 0..5 {
                    let ang = (b as f32) * (std::f32::consts::TAU / 5.0);
                    let dir_x = ang.cos();
                    let dir_z = -ang.sin();
                    let radial = 1.28;
                    fan.spawn((
                        Mesh3d(blade_mesh.clone()),
                        MeshMaterial3d(fan_mat.clone()),
                        Transform::from_xyz(dir_x * radial, 0.0, dir_z * radial)
                            .with_rotation(Quat::from_rotation_y(ang) * Quat::from_rotation_x(0.26)),
                    ));
                }
            });

        // Stationary 12-segment octagonal duct shroud collar around rotor
        commands
            .spawn((
                Name::new(format!("AtriumExhaustShroud_{}", idx)),
                Transform::from_xyz(0.0, 7.22, fz),
                Visibility::Visible,
            ))
            .with_children(|shroud| {
                for s in 0..12 {
                    let ang = (s as f32) * (std::f32::consts::TAU / 12.0);
                    let r = 2.55;
                    shroud.spawn((
                        Mesh3d(shroud_seg_mesh.clone()),
                        MeshMaterial3d(shroud_mat.clone()),
                        Transform::from_xyz(ang.sin() * r, 0.0, ang.cos() * r)
                            .with_rotation(Quat::from_rotation_y(ang)),
                    ));
                }
            });
    }

    // 3. 14 Soft Depth-Faded Volumetric Steam / Coolant Vents (`steam_vent.wgsl`)
    //    Anchored to exact `@env-artist` floor grates, Atrium valves, Courtyard drain & Vault vents!
    struct VentSpec {
        pos: Vec3,
        scale: Vec2,
        base: LinearRgba,
        lit: LinearRgba,
        opacity: f32,
        speed: f32,
        seed: f32,
    }
    let coolant_base = LinearRgba::new(0.16, 0.30, 0.40, 1.0);
    let coolant_lit = LinearRgba::new(0.36, 0.64, 0.80, 1.0);
    let industrial_base = LinearRgba::new(0.20, 0.25, 0.31, 1.0);
    let industrial_lit = LinearRgba::new(0.44, 0.52, 0.62, 1.0);
    let sodium_base = LinearRgba::new(0.22, 0.24, 0.28, 1.0);
    let sodium_lit = LinearRgba::new(0.48, 0.52, 0.56, 1.0);
    let biolab_base = LinearRgba::new(0.14, 0.30, 0.28, 1.0);
    let biolab_lit = LinearRgba::new(0.32, 0.68, 0.58, 1.0);

    let vents = [
        // Sub-Level Reactor Vault primary floor grates (`@env-artist` §8.1) — subtle cool grey-cyan <= 0.21
        VentSpec { pos: Vec3::new(-2.85, -4.18, -2.50), scale: Vec2::new(1.25, 2.75), base: coolant_base, lit: coolant_lit, opacity: 0.20, speed: 0.68, seed: 0.3 },
        VentSpec { pos: Vec3::new(2.85, -4.18, -2.50),  scale: Vec2::new(1.25, 2.75), base: coolant_base, lit: coolant_lit, opacity: 0.20, speed: 0.64, seed: 1.7 },
        VentSpec { pos: Vec3::new(0.0, -4.18, -5.35),   scale: Vec2::new(1.30, 2.85), base: coolant_base, lit: coolant_lit, opacity: 0.21, speed: 0.72, seed: 3.1 },
        VentSpec { pos: Vec3::new(0.0, -4.18, 0.35),    scale: Vec2::new(1.20, 2.60), base: coolant_base, lit: coolant_lit, opacity: 0.19, speed: 0.62, seed: 4.5 },
        // Central Atrium wall coolant pipe valves (`@env-artist` §8.1)
        VentSpec { pos: Vec3::new(-13.4, 0.15, 7.8),    scale: Vec2::new(1.15, 2.50), base: industrial_base, lit: industrial_lit, opacity: 0.19, speed: 0.76, seed: 5.9 },
        VentSpec { pos: Vec3::new(13.4, 0.15, 7.8),     scale: Vec2::new(1.15, 2.50), base: industrial_base, lit: industrial_lit, opacity: 0.19, speed: 0.70, seed: 7.2 },
        // Courtyard floor drain (`@env-artist` §8.1)
        VentSpec { pos: Vec3::new(-9.5, 0.10, 20.3),    scale: Vec2::new(1.20, 2.15), base: sodium_base, lit: sodium_lit, opacity: 0.17, speed: 0.54, seed: 8.6 },
        // Secondary facility steam / cryo / turbine vents
        VentSpec { pos: Vec3::new(-8.5, -4.18, -8.2),   scale: Vec2::new(1.18, 2.55), base: coolant_base, lit: coolant_lit, opacity: 0.18, speed: 0.58, seed: 10.1 },
        VentSpec { pos: Vec3::new(8.5, -4.18, -8.2),    scale: Vec2::new(1.18, 2.55), base: coolant_base, lit: coolant_lit, opacity: 0.18, speed: 0.61, seed: 11.4 },
        VentSpec { pos: Vec3::new(17.2, 0.12, 5.2),     scale: Vec2::new(1.05, 2.15), base: biolab_base, lit: biolab_lit, opacity: 0.19, speed: 0.52, seed: 12.8 },
        VentSpec { pos: Vec3::new(-17.4, 0.15, 7.4),    scale: Vec2::new(1.05, 2.15), base: sodium_base, lit: sodium_lit, opacity: 0.16, speed: 0.56, seed: 14.2 },
        VentSpec { pos: Vec3::new(-6.2, 0.12, -23.4),   scale: Vec2::new(1.22, 2.65), base: industrial_base, lit: industrial_lit, opacity: 0.20, speed: 0.74, seed: 15.6 },
        VentSpec { pos: Vec3::new(6.2, 0.12, -23.4),    scale: Vec2::new(1.22, 2.65), base: industrial_base, lit: industrial_lit, opacity: 0.20, speed: 0.78, seed: 16.9 },
        VentSpec { pos: Vec3::new(0.0, 4.22, -19.2),    scale: Vec2::new(1.15, 2.30), base: industrial_base, lit: industrial_lit, opacity: 0.17, speed: 0.60, seed: 18.3 },
    ];

    for (idx, v) in vents.iter().enumerate() {
        let mat = steam_mats.add(SteamVentMaterial {
            uniform: SteamVentUniform {
                base_color: v.base,
                lit_tint: v.lit,
                params: Vec4::new(v.opacity, v.speed, v.seed, 0.55),
                extra: Vec4::new(0.0, 3.1, 0.0, 0.0),
            },
        });
        commands.spawn((
            Name::new(format!("SteamVent_{}", idx)),
            SteamVentBillboard,
            NotShadowCaster,
            Mesh3d(cache.steam_quad_mesh.clone()),
            MeshMaterial3d(mat),
            Transform::from_translation(v.pos).with_scale(Vec3::new(v.scale.x, v.scale.y, 1.0)),
        ));
    }

    // 4. 8 Procedural High-Voltage Electric Arc Conduit Hazards (`electric_arc.wgsl`)
    //    Exact `@env-artist` §8.1 anchors + 3 Generator/Vault busbars, paired with synced micro PointLights!
    struct ArcSpec {
        pos: Vec3,
        yaw: f32,
        scale: Vec2,
        seed: f32,
        period: f32,
        violet_tint: bool,
    }
    let arcs = [
        // Primary `@env-artist` §8.1 anchors
        ArcSpec { pos: Vec3::new(0.0, 3.35, 13.6),     yaw: 0.0,                       scale: Vec2::new(1.55, 0.56), seed: 0.15, period: 3.8, violet_tint: false },
        ArcSpec { pos: Vec3::new(-13.7, 3.55, 14.5),   yaw: std::f32::consts::FRAC_PI_2, scale: Vec2::new(1.25, 0.48), seed: 1.40, period: 4.6, violet_tint: false },
        ArcSpec { pos: Vec3::new(13.7, 3.55, 14.5),    yaw: std::f32::consts::FRAC_PI_2, scale: Vec2::new(1.25, 0.48), seed: 2.75, period: 4.1, violet_tint: false },
        ArcSpec { pos: Vec3::new(-2.05, 6.45, -17.85), yaw: 0.35,                      scale: Vec2::new(1.15, 0.52), seed: 3.90, period: 3.1, violet_tint: true },
        ArcSpec { pos: Vec3::new(2.05, 6.45, -17.85),  yaw: -0.35,                     scale: Vec2::new(1.15, 0.52), seed: 5.10, period: 3.4, violet_tint: true },
        // Secondary Generator Hall & Sub-Level Vault conduits
        ArcSpec { pos: Vec3::new(0.0, 3.85, -26.2),    yaw: 0.0,                       scale: Vec2::new(1.65, 0.54), seed: 6.20, period: 4.9, violet_tint: false },
        ArcSpec { pos: Vec3::new(-6.8, -1.65, -2.5),   yaw: std::f32::consts::FRAC_PI_2, scale: Vec2::new(1.35, 0.48), seed: 7.35, period: 3.6, violet_tint: false },
        ArcSpec { pos: Vec3::new(6.8, -1.65, -2.5),    yaw: std::f32::consts::FRAC_PI_2, scale: Vec2::new(1.35, 0.48), seed: 8.60, period: 4.2, violet_tint: false },
    ];

    for (idx, a) in arcs.iter().enumerate() {
        let (core, corona, light_col) = if a.violet_tint {
            (
                LinearRgba::new(0.88, 0.80, 1.0, 1.0),
                LinearRgba::new(0.56, 0.24, 1.0, 1.0),
                Color::srgb(0.68, 0.42, 1.0),
            )
        } else {
            (
                LinearRgba::new(0.86, 0.96, 1.0, 1.0),
                LinearRgba::new(0.18, 0.68, 1.0, 1.0),
                Color::srgb(0.45, 0.82, 1.0),
            )
        };
        let mat = arc_mats.add(ElectricArcMaterial {
            uniform: ElectricArcUniform {
                core_color: core,
                corona_color: corona,
                params: Vec4::new(4.2, a.seed, a.period, 0.0),
            },
        });
        commands
            .spawn((
                Name::new(format!("ElectricArcHazard_{}", idx)),
                Transform::from_translation(a.pos).with_rotation(Quat::from_rotation_y(a.yaw)),
                Visibility::Visible,
            ))
            .with_children(|p| {
                // Crossed quad pair (0° + 60° around X) so arcs stay volumetric from below & eye level!
                p.spawn((
                    NotShadowCaster,
                    Mesh3d(cache.arc_quad_mesh.clone()),
                    MeshMaterial3d(mat.clone()),
                    Transform::from_scale(Vec3::new(a.scale.x, a.scale.y, 1.0)),
                ));
                p.spawn((
                    NotShadowCaster,
                    Mesh3d(cache.arc_quad_mesh.clone()),
                    MeshMaterial3d(mat),
                    Transform::from_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_3))
                        .with_scale(Vec3::new(a.scale.x, a.scale.y, 1.0)),
                ));
                p.spawn((
                    ElectricArcLight {
                        base_intensity: 26_000.0,
                        seed: a.seed,
                        period: a.period,
                        always_on: false,
                    },
                    PointLight {
                        color: light_col,
                        intensity: 0.0,
                        range: 4.5,
                        radius: 0.06,
                        shadows_enabled: false,
                        ..default()
                    },
                    Transform::IDENTITY,
                ));
            });
    }

    // 5. Fallback Pack-a-Punch Aether Vortex Cylinder (automatically despawned if hero
    //    `PaP_AetherCoreMesh` loads from `pack_a_punch_mk2.glb`!)
    if let Ok(pap_ent) = pap_q.get_single() {
        commands.entity(pap_ent).with_children(|p| {
            p.spawn((
                Name::new("FallbackPaPAetherVortex"),
                FallbackPaPVortex,
                NotShadowCaster,
                Mesh3d(cache.aether_cyl_mesh.clone()),
                MeshMaterial3d(cache.pap_field_mat.clone()),
                Transform::from_xyz(0.0, 1.12, 0.0),
            ));
        });
    }

    // 6. 120 Micro Airborne Dust, Coolant Haze & Furnace Ember Motes (`r = 0.0065m`, zero bloom smear!)
    let mote_mesh = meshes.add(Sphere::new(0.0065));
    let mote_cool = std_mats.add(StandardMaterial {
        base_color: Color::srgba(0.62, 0.78, 0.94, 0.42),
        emissive: LinearRgba::new(0.45, 0.76, 1.02, 1.0),
        alpha_mode: AlphaMode::Blend,
        unlit: true,
        ..default()
    });
    let mote_ember = std_mats.add(StandardMaterial {
        base_color: Color::srgba(1.0, 0.50, 0.20, 0.42),
        emissive: LinearRgba::new(0.95, 0.34, 0.08, 1.0),
        alpha_mode: AlphaMode::Blend,
        unlit: true,
        ..default()
    });
    let mote_aether = std_mats.add(StandardMaterial {
        base_color: Color::srgba(0.72, 0.48, 1.0, 0.46),
        emissive: LinearRgba::new(0.85, 0.36, 1.35, 1.0),
        alpha_mode: AlphaMode::Blend,
        unlit: true,
        ..default()
    });

    let mut rng = rand::thread_rng();
    for i in 0..120 {
        let (x, y, z, mat) = if i < 28 {
            // Sub-Level Reactor Pit & Warden Furnace embers
            (
                rng.gen_range(-10.5..10.5),
                rng.gen_range(-3.7..-0.6),
                rng.gen_range(-11.0..6.5),
                mote_ember.clone(),
            )
        } else if i < 46 {
            // Upper Command Overlook Pack-a-Punch Aether motes
            (
                rng.gen_range(-5.5..5.5),
                rng.gen_range(4.6..7.4),
                rng.gen_range(-19.0..-12.5),
                mote_aether.clone(),
            )
        } else {
            // Central Atrium shafts & Courtyard dusty air
            (
                rng.gen_range(-13.5..13.5),
                rng.gen_range(0.5..6.8),
                rng.gen_range(-14.5..20.5),
                mote_cool.clone(),
            )
        };
        let base = Vec3::new(x, y, z);
        commands.spawn((
            DustMote {
                base,
                phase: rng.gen_range(0.0..std::f32::consts::TAU),
                speed: rng.gen_range(0.28..0.82),
                amp: rng.gen_range(0.16..0.52),
            },
            NotShadowCaster,
            Mesh3d(mote_mesh.clone()),
            MeshMaterial3d(mat),
            Transform::from_translation(base),
        ));
    }
}

/// SystemParam bundle keeping `bind_gltf_world_shaders` clean & well under Bevy's 16-param cap.
#[derive(SystemParam)]
pub struct ShaderBindAssets<'w> {
    pub cache: ResMut<'w, VfxAssetCache>,
    pub std_mats: Res<'w, Assets<StandardMaterial>>,
    pub camo_mats: ResMut<'w, Assets<AetherCamoMaterial>>,
}

/// Automatically binds custom 3D WGSL shaders (`ReactorPlasmaMaterial`, `AetherFieldMaterial`,
/// and `ExtendedMaterial<StandardMaterial, AetherCamoExtension>`) onto asynchronously loaded
/// glTF scene nodes & `PaPWeaponTarget` weapons without touching `core/` or `animation/`.
#[allow(clippy::type_complexity)]
pub fn bind_gltf_world_shaders(
    mut commands: Commands,
    map: Res<FacilityMap>,
    mut assets: ShaderBindAssets,
    named_meshes: Query<
        (Entity, &Name, &GlobalTransform),
        (With<Mesh3d>, Without<BoundShaderNode>),
    >,
    fallback_pap_q: Query<Entity, With<FallbackPaPVortex>>,
    parent_q: Query<&Parent>,
    pap_targets: Query<&PaPWeaponTarget>,
    weapon_std_meshes: Query<
        (Entity, &MeshMaterial3d<StandardMaterial>, Option<&PaPOriginalBaseMaterial>),
        (With<Mesh3d>, Without<BoundShaderNode>),
    >,
    weapon_pap_meshes: Query<
        (Entity, &PaPOriginalBaseMaterial, &PaPApplied),
        With<MeshMaterial3d<AetherCamoMaterial>>,
    >,
) {
    // 1. Named Hero Architecture & Interactable glTF Nodes
    for (ent, name, gtf) in named_meshes.iter() {
        let s = name.as_str();
        if s.contains("reactor_core_glow") || s.contains("LazarusReactorCorePlasma") {
            commands
                .entity(ent)
                .remove::<MeshMaterial3d<StandardMaterial>>()
                .insert((
                    MeshMaterial3d(assets.cache.reactor_plasma_mat.clone()),
                    NotShadowCaster,
                    BoundShaderNode,
                ));
        } else if s.contains("PaP_AetherCoreMesh") {
            commands
                .entity(ent)
                .remove::<MeshMaterial3d<StandardMaterial>>()
                .insert((
                    MeshMaterial3d(assets.cache.pap_field_mat.clone()),
                    NotShadowCaster,
                    BoundShaderNode,
                ));
            // Despawn fallback cylinder once authentic hero PaP core mesh binds!
            for fb in fallback_pap_q.iter() {
                commands.entity(fb).despawn_recursive();
            }
        } else if s.contains("Relay_PlasmaCoreMesh") {
            // Match nearest Containment Relay in FacilityMap
            let pos = gtf.translation();
            let mut best_idx = 0usize;
            let mut best_d2 = f32::INFINITY;
            for (idx, r) in map.data.relays.iter().enumerate() {
                let d2 = pos.distance_squared(Vec3::new(r.x, r.y + 1.0, r.z));
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_idx = idx;
                }
            }
            if let Some(mat_h) = assets.cache.relay_field_mats.get(best_idx) {
                commands
                    .entity(ent)
                    .remove::<MeshMaterial3d<StandardMaterial>>()
                    .insert((
                        MeshMaterial3d(mat_h.clone()),
                        NotShadowCaster,
                        BoundShaderNode,
                    ));
            }
        }
    }

    // Helper: walk up to 6 ancestor levels to find enclosing `PaPWeaponTarget`
    let resolve_pap_tier = |start: Entity| -> Option<u8> {
        let mut cur = start;
        for _ in 0..7 {
            if let Ok(t) = pap_targets.get(cur) {
                return Some(t.pap_tier);
            }
            if let Ok(parent) = parent_q.get(cur) {
                cur = parent.get();
            } else {
                break;
            }
        }
        None
    };

    // 2. Upgrade newly Pack-a-Punched StandardMaterial weapon meshes -> AetherCamoMaterial
    //    (Zero handle leak via `VfxAssetCache.pap_camo_cache`!)
    if !pap_targets.is_empty() {
        for (ent, std_mat_comp, orig_opt) in weapon_std_meshes.iter() {
            let Some(tier) = resolve_pap_tier(ent) else {
                continue;
            };
            if tier == 0 {
                continue;
            }
            let base_handle = orig_opt.map(|o| o.0.clone()).unwrap_or_else(|| std_mat_comp.0.clone());
            let key = (base_handle.id(), tier.clamp(1, 3));
            let ext_handle = if let Some(cached) = assets.cache.pap_camo_cache.get(&key) {
                cached.clone()
            } else if let Some(base_mat) = assets.std_mats.get(&base_handle) {
                let h = assets.camo_mats.add(AetherCamoMaterial {
                    base: base_mat.clone(),
                    extension: AetherCamoExtension::for_tier(tier),
                });
                assets.cache.pap_camo_cache.insert(key, h.clone());
                h
            } else {
                continue;
            };

            commands
                .entity(ent)
                .remove::<MeshMaterial3d<StandardMaterial>>()
                .insert((
                    MeshMaterial3d(ext_handle),
                    PaPOriginalBaseMaterial(base_handle),
                    PaPApplied { tier },
                ));
        }

        // 3. Re-tier or revert already-upgraded PaP weapon meshes if weapon switches/upgrades!
        for (ent, orig, applied) in weapon_pap_meshes.iter() {
            let tier = resolve_pap_tier(ent).unwrap_or(0);
            if tier == applied.tier {
                continue;
            }
            if tier == 0 {
                commands
                    .entity(ent)
                    .remove::<MeshMaterial3d<AetherCamoMaterial>>()
                    .remove::<PaPApplied>()
                    .insert(MeshMaterial3d(orig.0.clone()));
            } else {
                let key = (orig.0.id(), tier.clamp(1, 3));
                let ext_handle = if let Some(cached) = assets.cache.pap_camo_cache.get(&key) {
                    cached.clone()
                } else if let Some(base_mat) = assets.std_mats.get(&orig.0) {
                    let h = assets.camo_mats.add(AetherCamoMaterial {
                        base: base_mat.clone(),
                        extension: AetherCamoExtension::for_tier(tier),
                    });
                    assets.cache.pap_camo_cache.insert(key, h.clone());
                    h
                } else {
                    continue;
                };
                commands
                    .entity(ent)
                    .insert((MeshMaterial3d(ext_handle), PaPApplied { tier }));
            }
        }
    }
}

/// Animates spinning exhaust turbines, floating dust motes, Y-axis steam vent billboarding,
/// Reactor Plasma / Pack-a-Punch / Relay shader uniforms, and synced Electric Arc point lights.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn animate_atmosphere_and_world_shaders(
    time: Res<Time>,
    state: Res<GameWorldState>,
    surge: Res<PowerSurgeState>,
    cache: Res<VfxAssetCache>,
    mut plasma_mats: ResMut<Assets<ReactorPlasmaMaterial>>,
    mut field_mats: ResMut<Assets<AetherFieldMaterial>>,
    cam_q: Query<&GlobalTransform, With<MainCamera>>,
    mut fans_q: Query<(&CeilingExhaustFan, &mut Transform), (Without<DustMote>, Without<SteamVentBillboard>)>,
    mut motes_q: Query<(&DustMote, &mut Transform), (Without<CeilingExhaustFan>, Without<SteamVentBillboard>)>,
    mut steam_q: Query<&mut Transform, (With<SteamVentBillboard>, Without<CeilingExhaustFan>, Without<DustMote>)>,
    mut arc_lights_q: Query<(&ElectricArcLight, &mut PointLight)>,
) {
    let dt = time.delta_secs();
    let t = time.elapsed_secs();

    // 1. Spin Atrium Ceiling Exhaust Turbines (faster once facility grid power comes online!)
    let fan_power_mult = 0.72 + 0.48 * surge.power_blend;
    for (fan, mut tf) in fans_q.iter_mut() {
        tf.rotate_y(fan.speed * fan_power_mult * dt);
    }

    // 2. Drift micro atmospheric dust motes gently through volumetric shafts
    for (mote, mut tf) in motes_q.iter_mut() {
        let a = t * mote.speed + mote.phase;
        tf.translation = mote.base
            + Vec3::new(
                a.sin() * mote.amp,
                (a * 0.72).cos() * mote.amp * 0.65,
                (a * 0.56).sin() * mote.amp,
            );
    }

    // 3. Y-axis billboard all floor-anchored steam plumes toward MainCamera
    if let Ok(cam_gtf) = cam_q.get_single() {
        let cam_pos = cam_gtf.translation();
        for mut tf in steam_q.iter_mut() {
            let to_cam = Vec3::new(cam_pos.x - tf.translation.x, 0.0, cam_pos.z - tf.translation.z);
            if to_cam.length_squared() > 1e-4 {
                let yaw = to_cam.x.atan2(to_cam.z);
                tf.rotation = Quat::from_rotation_y(yaw);
            }
        }
    }

    // 4. Sync Reactor Core Plasma Shader (`reactor_plasma.wgsl`) with Power Grid & Warden Phase!
    if let Some(mat) = plasma_mats.get_mut(&cache.reactor_plasma_mat) {
        let overdrive = if state.warden_spawned {
            match state.warden_phase {
                3 => 1.0,
                2 => 0.52,
                _ => 0.18,
            }
        } else {
            0.0
        };
        mat.uniform.params = Vec4::new(
            (overdrive + surge.warden_flash * 0.35).clamp(0.0, 1.0),
            surge.power_blend,
            0.95 + overdrive * 0.75,
            1.75 + 0.55 * surge.power_blend + 0.65 * overdrive,
        );
    }

    // 5. Sync Pack-a-Punch Mk.II Forge Vortex & 3 Containment Relay Energy Sheaths (`aether_field.wgsl`)
    if let Some(pap_mat) = field_mats.get_mut(&cache.pap_field_mat) {
        pap_mat.uniform.params.x = 0.85 + 1.15 * surge.power_blend;
        pap_mat.uniform.params.y = 0.75 + 0.65 * surge.power_blend;
    }

    for (idx, mat_h) in cache.relay_field_mats.iter().enumerate() {
        if let (Some(rs), Some(mat)) = (state.relays.get(idx), field_mats.get_mut(mat_h)) {
            match rs.state {
                0 => {
                    mat.uniform.primary_color = LinearRgba::new(0.45, 0.10, 0.10, 1.0);
                    mat.uniform.accent_color = LinearRgba::new(0.85, 0.25, 0.14, 1.0);
                    mat.uniform.params.x = 0.45;
                    mat.uniform.params.y = 0.55;
                }
                1 => {
                    mat.uniform.primary_color = LinearRgba::new(0.95, 0.56, 0.10, 1.0);
                    mat.uniform.accent_color = LinearRgba::new(1.0, 0.84, 0.35, 1.0);
                    mat.uniform.params.x = 1.15;
                    mat.uniform.params.y = 0.95;
                }
                2 => {
                    mat.uniform.primary_color = LinearRgba::new(0.10, 0.78, 1.0, 1.0);
                    mat.uniform.accent_color = LinearRgba::new(0.65, 0.96, 1.0, 1.0);
                    mat.uniform.params.x = 1.95;
                    mat.uniform.params.y = 1.65;
                }
                _ => {
                    mat.uniform.primary_color = LinearRgba::new(0.14, 0.88, 0.46, 1.0);
                    mat.uniform.accent_color = LinearRgba::new(0.55, 1.0, 0.78, 1.0);
                    mat.uniform.params.x = 1.40;
                    mat.uniform.params.y = 0.85;
                }
            }
        }
    }

    // 6. Sync Electric Arc Micro PointLights with `electric_arc.wgsl`'s exact burst envelope!
    for (arc, mut pl) in arc_lights_q.iter_mut() {
        let period = arc.period.max(0.8);
        let cycle = ((t + arc.seed * 3.7) / period).fract();
        let envelope = if arc.always_on {
            1.0
        } else if cycle < 0.26 {
            let f1 = (cycle / 0.03).clamp(0.0, 1.0);
            let f2 = 1.0 - ((cycle - 0.18) / 0.08).clamp(0.0, 1.0);
            let strobe = 0.55 + 0.45 * ((t * 48.0).floor() * 19.3 + arc.seed).sin().abs();
            f1 * f2 * strobe
        } else {
            0.0
        };
        pl.intensity = arc.base_intensity * envelope;
    }
}
