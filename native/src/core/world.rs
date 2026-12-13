use bevy::audio::SpatialListener;
use bevy::gltf::GltfAssetLabel;
use bevy::prelude::*;
use bevy::render::view::Msaa;
use std::path::PathBuf;

use crate::core::assets::resolve_assets_dir;
use crate::core::components::{
    BlastDoorVisual, FlashlightMount, MainCamera, MuzzleFlashLight, OperatorBody,
    OperatorIffMarker, PackAPunchVisual, PerkMachineVisual, PowerSwitchVisual, ReactorCoreVisual,
    ViewmodelRoot,
};
use crate::core::proof_capture::{ProofCaptureConfig, RecordRunConfig};
use crate::core::state::{GameMode, GameWorldState, MatchSettings};
use crate::map::FacilityMap;

/// Lighting- and post-FX-free startup world loader (`StartupSet::LoadWorld`).
/// Spawns map geometry, static props, hero interactables (with drop-in M1 PBR fallbacks),
/// 4 rigged operator roots, and the bare HDR `MainCamera` + spatial listener + viewmodel root.
/// All lights, IBL, FogVolume, shaders, and post-FX attach cleanly in `StartupSet::AttachSubsystems`
/// inside `RenderFxPlugin`!
pub fn load_world_scene(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    settings: Res<MatchSettings>,
) {
    let assets_dir = resolve_assets_dir();
    let mut map = FacilityMap::load_from_file(assets_dir.join("maps/facility_lazarus.json"))
        .expect("Failed to load assets/maps/facility_lazarus.json");

    // 1. 3-Floor PBR Facility Lazarus architecture (.glb)
    commands.spawn((
        Name::new("FacilityLazarusMap"),
        SceneRoot(asset_server.load(GltfAssetLabel::Scene(0).from_asset(map.data.glb.clone()))),
        Transform::IDENTITY,
    ));

    // 2. Sculpted Poly Haven CC0 industrial props
    for (i, p) in map.data.props.iter().enumerate() {
        commands.spawn((
            Name::new(format!("Prop_{}", i)),
            SceneRoot(asset_server.load(GltfAssetLabel::Scene(0).from_asset(p.model.clone()))),
            Transform::from_xyz(p.x, p.y, p.z)
                .with_rotation(Quat::from_rotation_y(p.ry))
                .with_scale(Vec3::splat(p.scale)),
        ));
    }

    // 3. Reactor Core anchor marker (Sub-Level Reactor Vault)
    commands.spawn((
        Name::new("ReactorCoreAnchor"),
        ReactorCoreVisual,
        Transform::from_xyz(0.0, -4.2, -2.5),
        Visibility::Visible,
    ));

    // 4. Hero Pack-a-Punch Mk.II Forge on Upper Command Overlook (+4.2m)
    let pap = &map.data.pack_a_punch;
    let pap_asset = if assets_dir.join("models/hero/pack_a_punch_mk2.glb").exists() {
        "models/hero/pack_a_punch_mk2.glb"
    } else {
        "models/legacy/pack_a_punch.glb"
    };
    commands.spawn((
        Name::new("PackAPunchMk2"),
        PackAPunchVisual,
        SceneRoot(asset_server.load(GltfAssetLabel::Scene(0).from_asset(pap_asset))),
        Transform::from_xyz(pap.x, pap.y, pap.z),
    ));

    // 5. Hero Containment Relay Pylons across all 3 floors (beacon lights owned by RenderFxPlugin)
    let relay_asset = if assets_dir.join("models/hero/containment_relay.glb").exists() {
        "models/hero/containment_relay.glb"
    } else {
        "models/legacy/tesla_core.glb"
    };
    for r in &map.data.relays {
        commands.spawn((
            Name::new(format!("Relay_{}", r.id)),
            SceneRoot(asset_server.load(GltfAssetLabel::Scene(0).from_asset(relay_asset))),
            Transform::from_xyz(r.x, r.y, r.z),
        ));
    }

    // 6. Power Switch Console (auto-upgrades to M1 PBR `power_switch_console.glb` when present!)
    let ps = &map.data.power_switch;
    if assets_dir.join("models/hero/power_switch_console.glb").exists() {
        commands.spawn((
            Name::new("PowerSwitchConsole"),
            PowerSwitchVisual,
            SceneRoot(
                asset_server.load(GltfAssetLabel::Scene(0).from_asset("models/hero/power_switch_console.glb")),
            ),
            Transform::from_xyz(ps.x, ps.y, ps.z),
        ));
    } else {
        let switch_mat = materials.add(StandardMaterial {
            base_color: Color::srgb(0.18, 0.20, 0.22),
            metallic: 0.85,
            perceptual_roughness: 0.42,
            ..default()
        });
        let lever_mat = materials.add(StandardMaterial {
            base_color: Color::srgb(0.92, 0.16, 0.12),
            emissive: LinearRgba::new(3.2, 0.25, 0.16, 1.0),
            ..default()
        });
        commands
            .spawn((
                Name::new("PowerSwitchConsole"),
                PowerSwitchVisual,
                Mesh3d(meshes.add(Cuboid::new(0.95, 2.0, 0.45))),
                MeshMaterial3d(switch_mat),
                Transform::from_xyz(ps.x, ps.y + 1.0, ps.z),
            ))
            .with_children(|p| {
                p.spawn((
                    Mesh3d(meshes.add(Cuboid::new(0.45, 0.22, 0.55))),
                    MeshMaterial3d(lever_mat),
                    Transform::from_xyz(0.0, 0.55, 0.18),
                ));
            });
    }

    // 7. Dynamic Sliding Steel Blast Doors (auto-upgrades to M1 PBR `blast_door_heavy.glb`!)
    let has_pbr_door = assets_dir.join("models/hero/blast_door_heavy.glb").exists();
    let door_scene = if has_pbr_door {
        Some(asset_server.load(GltfAssetLabel::Scene(0).from_asset("models/hero/blast_door_heavy.glb")))
    } else {
        None
    };
    let door_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(0.24, 0.21, 0.19),
        metallic: 0.78,
        perceptual_roughness: 0.54,
        ..default()
    });
    let stripe_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(0.88, 0.56, 0.08),
        emissive: LinearRgba::new(1.5, 0.75, 0.08, 1.0),
        ..default()
    });
    for (i, d) in map.data.doors.iter().enumerate() {
        let closed_y = d.y + d.h * 0.5;
        if let Some(ref sc) = door_scene {
            let sx = (d.w / 0.55).clamp(0.4, 8.0);
            let sy = (d.h / 3.5).clamp(0.4, 4.0);
            let sz = (d.d / 4.0).clamp(0.4, 4.0);
            commands.spawn((
                Name::new(format!("BlastDoor_{}", i)),
                BlastDoorVisual { door_idx: i, closed_y },
                SceneRoot(sc.clone()),
                Transform::from_xyz(d.x, closed_y, d.z).with_scale(Vec3::new(sx, sy, sz)),
            ));
        } else {
            commands
                .spawn((
                    Name::new(format!("BlastDoor_{}", i)),
                    BlastDoorVisual { door_idx: i, closed_y },
                    Mesh3d(meshes.add(Cuboid::new(d.w, d.h, d.d))),
                    MeshMaterial3d(door_mat.clone()),
                    Transform::from_xyz(d.x, closed_y, d.z),
                ))
                .with_children(|p| {
                    p.spawn((
                        Mesh3d(meshes.add(Cuboid::new(d.w + 0.06, 0.26, d.d - 0.25))),
                        MeshMaterial3d(stripe_mat.clone()),
                        Transform::IDENTITY,
                    ));
                });
        }
    }

    // 8. Perk Machines (auto-upgrades to M1 PBR `perk_machine_pbr.glb` when present!)
    let perk_asset = if assets_dir.join("models/hero/perk_machine_pbr.glb").exists() {
        "models/hero/perk_machine_pbr.glb"
    } else {
        "models/legacy/perk_machine.glb"
    };
    let perk_scene = asset_server.load(GltfAssetLabel::Scene(0).from_asset(perk_asset));
    for pk in &map.data.perks {
        commands.spawn((
            Name::new(format!("Perk_{}", pk.perk_id)),
            PerkMachineVisual { perk_id: pk.perk_id.clone() },
            SceneRoot(perk_scene.clone()),
            Transform::from_xyz(pk.x, pk.y, pk.z),
        ));
    }

    // 9. Four Rigged Tactical Squad Operators (`soldier_rigged.glb`)
    let op_colors = [
        (Color::srgb(0.22, 0.74, 0.97), LinearRgba::new(0.25, 1.1, 1.8, 1.0)),
        (Color::srgb(0.20, 0.83, 0.60), LinearRgba::new(0.15, 1.4, 0.8, 1.0)),
        (Color::srgb(0.96, 0.62, 0.04), LinearRgba::new(1.6, 0.85, 0.08, 1.0)),
        (Color::srgb(0.66, 0.33, 0.97), LinearRgba::new(1.1, 0.35, 1.8, 1.0)),
    ];
    let soldier_scene =
        asset_server.load(GltfAssetLabel::Scene(0).from_asset("models/characters/soldier_rigged.glb"));
    let strobe_mesh = meshes.add(Sphere::new(0.024));
    for i in 0..4 {
        let sp = &map.data.squad_spawns[i % map.data.squad_spawns.len()];
        let (col, em) = op_colors[i];
        let strobe_mat = materials.add(StandardMaterial {
            base_color: col,
            emissive: em,
            ..default()
        });
        commands
            .spawn((
                Name::new(format!("OperatorBody_{}", i)),
                OperatorBody { idx: i },
                Transform::from_xyz(sp.x, sp.y, sp.z),
                Visibility::Hidden,
            ))
            .with_children(|parent| {
                parent.spawn((
                    SceneRoot(soldier_scene.clone()),
                    Transform::from_scale(Vec3::splat(1.02)),
                ));
                parent.spawn((
                    OperatorIffMarker,
                    Mesh3d(strobe_mesh.clone()),
                    MeshMaterial3d(strobe_mat),
                    Transform::from_xyz(0.0, 1.88, -0.02),
                ));
            });
    }

    // 10. Bare HDR MainCamera + Spatial Audio Listener + Flashlight + MuzzleFlashLight + ViewmodelRoot.
    //     Deferred PBR, Exposure, IBL, SSR, SSAO, TAA, CAS, VolumetricFog, DoF, CA attach in RenderFxPlugin!
    commands
        .spawn((
            Name::new("MainCamera"),
            MainCamera,
            Camera3d::default(),
            Camera {
                hdr: true,
                ..default()
            },
            Msaa::Off,
            Projection::Perspective(PerspectiveProjection {
                fov: settings.base_fov_deg.to_radians(),
                near: 0.05,
                far: 150.0,
                ..default()
            }),
            SpatialListener::new(0.65),
            Transform::from_xyz(0.0, 1.48, 7.35).looking_at(Vec3::new(0.0, 1.32, 2.2), Vec3::Y),
        ))
        .with_children(|cam| {
            cam.spawn((
                Name::new("FlashlightMount"),
                FlashlightMount,
                SpotLight {
                    color: Color::srgb(0.95, 0.97, 1.0),
                    intensity: if settings.flashlight_on { 245_000.0 } else { 0.0 },
                    range: 44.0,
                    outer_angle: 0.56,
                    inner_angle: 0.22,
                    shadows_enabled: true,
                    ..default()
                },
                Transform::from_xyz(0.16, -0.10, -0.95),
            ));
            cam.spawn((
                Name::new("MuzzleFlashLight"),
                MuzzleFlashLight { timer: 0.0 },
                PointLight {
                    color: Color::srgb(1.0, 0.72, 0.28),
                    intensity: 0.0,
                    range: 14.0,
                    shadows_enabled: false,
                    ..default()
                },
                Transform::from_xyz(0.22, -0.16, -0.82),
            ));
            cam.spawn((
                Name::new("ViewmodelRoot"),
                ViewmodelRoot,
                Transform::from_xyz(0.21, -0.21, -0.45),
                Visibility::Hidden,
            ));
        });

    // Proof capture (`--capture-proof <dir>`) & unstaged video recorder (`--record-run <dir> [--seconds 30] [--fps 10] [--mode solo|squad]`)
    let args: Vec<String> = std::env::args().collect();
    let record_dir = args
        .windows(2)
        .find(|w| w[0] == "--record-run")
        .map(|w| PathBuf::from(&w[1]));
    let record_seconds = args
        .windows(2)
        .find(|w| w[0] == "--seconds")
        .and_then(|w| w[1].parse::<f32>().ok())
        .unwrap_or(30.0)
        .clamp(2.0, 180.0);
    let record_fps = args
        .windows(2)
        .find(|w| w[0] == "--fps")
        .and_then(|w| w[1].parse::<f32>().ok())
        .unwrap_or(10.0)
        .clamp(1.0, 30.0);
    let record_mode = args
        .windows(2)
        .find(|w| w[0] == "--mode")
        .map(|w| w[1].as_str())
        .map(|m| match m {
            "squad" | "4ai" => GameMode::Squad4Ai,
            _ => GameMode::Solo1Ai,
        })
        .unwrap_or(GameMode::Solo1Ai);

    if let Some(ref d) = record_dir {
        let _ = std::fs::create_dir_all(d);
    }

    let capture_dir = if record_dir.is_some() {
        None
    } else {
        args.windows(2)
            .find(|w| w[0] == "--capture-proof")
            .map(|w| PathBuf::from(&w[1]))
    };

    let mut state = GameWorldState::new();
    state.reset_match(GameMode::Title, &mut map);

    commands.insert_resource(map);
    commands.insert_resource(state);
    commands.insert_resource(ProofCaptureConfig {
        out_dir: capture_dir,
        stage: 0,
        timer: 4.5,
    });
    commands.insert_resource(RecordRunConfig::new(
        record_dir,
        record_seconds,
        record_fps,
        record_mode,
    ));
}
