use bevy::pbr::{LightProbe, VolumetricLight};
use bevy::prelude::*;

use crate::core::components::{
    FlashlightMount, MuzzleFlashLight, RelayBeaconLight, TitleHeroLight, ZombieEntity, ZombieKind,
};
use crate::core::events::{BossEvent, InteractionEvent, InteractionKind, MatchResetEvent};
use crate::core::state::{GameMode, GameWorldState, MatchSettings};
use crate::map::FacilityMap;
use crate::render_fx::ibl::IblLibrary;

// =============================================================================
// 3-Tier AAA Industrial Horror Lighting Rig, 4 Zone LightProbes & Dynamic States
// - Disciplined Kelvin palette (3200K sodium, 6400K mercury, 380nm PaP violet,
//   Cerenkov cyan, Warden furnace crimson-amber) — ZERO laser-tag RGB washes!
// - Hard cap: <= 6 active shadow-casting lights for 144+ FPS on RTX 5060 Ti.
// - Mandatory Bevy 0.15.3 invariant: every `VolumetricLight` SpotLight keeps
//   `shadow_map_near_z: 0.1` (`volumetric_fog.wgsl:476`).
// - Downward-aimed Armory/Bio-Lab spots eliminate Courtyard partition bleed!
// =============================================================================

#[derive(Component)]
pub struct PowerResponsiveSpot {
    pub standby_intensity: f32,
    pub online_intensity: f32,
    pub flicker_phase: f32,
}

#[derive(Component)]
pub struct PowerSwitchIndicatorLight;

#[derive(Component)]
pub struct ReactorCoreLight;

#[derive(Component)]
pub struct WardenCoreLight;

#[derive(Component)]
pub struct WardenRimSpotLight;

#[derive(Resource)]
pub struct PowerSurgeState {
    pub power_blend: f32, // 0.0 = emergency standby, 1.0 = full grid online
    pub surge_timer: f32, // > 0.0 during 1.8s power-on turbine ramp
    pub warden_flash: f32,
}

impl Default for PowerSurgeState {
    fn default() -> Self {
        Self {
            power_blend: 0.0,
            surge_timer: 0.0,
            warden_flash: 0.0,
        }
    }
}

pub fn spawn_facility_lighting_and_probes(
    mut commands: Commands,
    map: Res<FacilityMap>,
    ibl: Res<IblLibrary>,
    mut flashlight_q: Query<(&mut SpotLight, &mut Transform), (With<FlashlightMount>, Without<MuzzleFlashLight>)>,
    mut muzzle_fl_q: Query<&mut Transform, (With<MuzzleFlashLight>, Without<FlashlightMount>)>,
) {
    // 1. Calibrate Helmet-Mounted Tactical Headlamp (`(-0.22, +0.16, -0.15)`):
    //    - Only 15cm ahead of eye -> NEVER clips through walls/closed blast doors at point-blank!
    //    - 1P rifle barrel & left arm lie strictly outside its 0.48 rad cone -> ZERO muzzle/wrist glare!
    for (mut fl, mut tf) in flashlight_q.iter_mut() {
        fl.color = Color::srgb(0.96, 0.95, 0.91);
        fl.range = 34.0;
        fl.radius = 0.05;
        fl.inner_angle = 0.18;
        fl.outer_angle = 0.48;
        fl.shadows_enabled = true;
        fl.shadow_depth_bias = 0.015;
        fl.shadow_normal_bias = 1.1;
        fl.shadow_map_near_z = 0.25;
        *tf = Transform::from_xyz(-0.22, 0.16, -0.15).looking_at(Vec3::new(0.0, -0.02, -14.0), Vec3::Y);
    }
    for mut mtf in muzzle_fl_q.iter_mut() {
        *mtf = Transform::from_xyz(0.14, -0.10, -1.15);
    }

    // 2. Subtle shadowless architectural zenith sky-fill (keeps trusses & doorway jambs legible in motion)
    commands.spawn((
        Name::new("BunkerArchitecturalFill"),
        DirectionalLight {
            color: Color::srgb(0.64, 0.76, 0.92),
            illuminance: 32.0,
            shadows_enabled: false,
            ..default()
        },
        Transform::from_xyz(6.0, 20.0, 10.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));

    // 3. Four Zone-Localized Vulkan Bindless Reflection Probes (`LightProbe` + `EnvironmentMapLight`)
    //    Full horizontal width (`48m`) ensures East Bio-Lab & West Armory wings get full indirect IBL!
    let probes = [
        (
            "Probe_CourtyardArmory",
            Vec3::new(0.0, 2.3, 15.0),
            Vec3::new(48.0, 6.0, 22.0),
            &ibl.courtyard_armory,
            248.0,
        ),
        (
            "Probe_CentralAtrium",
            Vec3::new(0.0, 3.0, -2.5),
            Vec3::new(48.0, 12.5, 22.0),
            &ibl.central_atrium,
            245.0,
        ),
        (
            "Probe_UpperOverlookPaP",
            Vec3::new(0.0, 6.2, -15.5),
            Vec3::new(30.0, 5.0, 10.0),
            &ibl.upper_overlook,
            255.0,
        ),
        (
            "Probe_SubLevelVault",
            Vec3::new(0.0, -2.1, -2.5),
            Vec3::new(30.0, 4.8, 21.0),
            &ibl.sublevel_vault,
            245.0,
        ),
    ];
    for (name, pos, scale, (diff, spec), intensity) in probes {
        commands.spawn((
            Name::new(name),
            LightProbe,
            EnvironmentMapLight {
                diffuse_map: diff.clone(),
                specular_map: spec.clone(),
                intensity,
                rotation: Quat::IDENTITY,
            },
            Transform::from_translation(pos).with_scale(scale),
        ));
    }

    // 4. Tier-2 Motivated Industrial Key Pools (6 zones, <= 5 static shadow spots + 1 flashlight = 6 max)
    // Helper function for clean Volumetric Shadow SpotLights (strict `shadow_map_near_z: 0.1` invariant!)
    #[allow(clippy::too_many_arguments)]
    fn spawn_hero_spot(
        commands: &mut Commands,
        name: &'static str,
        pos: Vec3,
        target: Vec3,
        color: Color,
        standby_lm: f32,
        online_lm: f32,
        range: f32,
        inner: f32,
        outer: f32,
        shadows: bool,
        volumetric: bool,
        flicker_phase: f32,
    ) {
        let up = if (target - pos).normalize_or_zero().y.abs() > 0.98 {
            Vec3::Z
        } else {
            Vec3::Y
        };
        let mut ent = commands.spawn((
            Name::new(name),
            PowerResponsiveSpot {
                standby_intensity: standby_lm,
                online_intensity: online_lm,
                flicker_phase,
            },
            SpotLight {
                color,
                intensity: standby_lm,
                range,
                radius: 0.14,
                inner_angle: inner,
                outer_angle: outer,
                shadows_enabled: shadows,
                shadow_depth_bias: 0.016,
                shadow_normal_bias: 1.15,
                shadow_map_near_z: if volumetric { 0.1 } else { 0.22 },
                ..default()
            },
            Transform::from_translation(pos).looking_at(target, up),
        ));
        if volumetric && shadows {
            ent.insert(VolumetricLight);
        }
    }

    // Courtyard (Floor 0 South): Warm 3200K sodium industrial checkpoint key (Shadow #1, Volumetric)
    spawn_hero_spot(
        &mut commands,
        "Light_CourtyardSodiumKey",
        Vec3::new(0.0, 4.30, 16.0),
        Vec3::new(0.0, 0.0, 15.2),
        Color::srgb(1.00, 0.78, 0.52),
        340_000.0,
        430_000.0,
        24.0,
        0.48,
        1.12,
        true,
        true,
        0.4,
    );
    // Courtyard side fills (desaturated warm amber & cool slate — kills raw neon red/cyan!)
    commands.spawn((
        Name::new("Light_CourtyardWestAmber"),
        PointLight {
            color: Color::srgb(1.00, 0.64, 0.36),
            intensity: 52_000.0,
            range: 14.5,
            radius: 0.12,
            shadows_enabled: false,
            ..default()
        },
        Transform::from_xyz(-9.5, 3.55, 18.5),
    ));
    commands.spawn((
        Name::new("Light_CourtyardEastSlate"),
        PointLight {
            color: Color::srgb(0.64, 0.80, 0.96),
            intensity: 48_000.0,
            range: 14.5,
            radius: 0.12,
            shadows_enabled: false,
            ..default()
        },
        Transform::from_xyz(9.5, 3.55, 18.5),
    ));

    // Central Double-Height Atrium: Dual 6400K/6800K mercury volumetric shafts directly above spinning fans!
    // (Shadow #2 & #3, Volumetric -> dramatic rotating fan-blade god-rays!)
    spawn_hero_spot(
        &mut commands,
        "Light_AtriumSouthShaft",
        Vec3::new(0.0, 7.85, 2.2),
        Vec3::new(0.0, -4.2, 2.2),
        Color::srgb(0.76, 0.88, 1.00),
        620_000.0,
        760_000.0,
        32.0,
        0.36,
        0.96,
        true,
        true,
        1.7,
    );
    spawn_hero_spot(
        &mut commands,
        "Light_AtriumNorthShaft",
        Vec3::new(0.0, 7.85, -6.5),
        Vec3::new(0.0, -4.2, -6.5),
        Color::srgb(0.64, 0.84, 1.00),
        480_000.0,
        620_000.0,
        32.0,
        0.34,
        0.94,
        true,
        true,
        2.9,
    );

    // Upper Command Overlook: Unmistakable 380nm Pack-a-Punch Mk.II Violet Forge Spotlight (Shadow #4, Volumetric)
    // + local chamber glow so the altar, cables & deck floor radiate rich Dark Aether violet!
    spawn_hero_spot(
        &mut commands,
        "Light_PackAPunchForge",
        Vec3::new(0.0, 7.75, -15.4),
        Vec3::new(0.0, 4.4, -16.8),
        Color::srgb(0.62, 0.26, 1.00),
        340_000.0,
        560_000.0,
        19.0,
        0.32,
        0.80,
        true,
        true,
        4.1,
    );
    commands.spawn((
        Name::new("Light_PackAPunchChamber"),
        PointLight {
            color: Color::srgb(0.60, 0.22, 1.00),
            intensity: 105_000.0,
            range: 9.2,
            radius: 0.16,
            shadows_enabled: false,
            ..default()
        },
        Transform::from_xyz(0.0, 5.20, -16.15),
    ));

    // Upper Catwalks & Overlook Console Rim Fills (moody contrast while preserving silhouette legibility)
    for (name, pos, intensity) in [
        ("Light_CatwalkWest", Vec3::new(-11.8, 7.10, -4.5), 60_000.0),
        ("Light_CatwalkEast", Vec3::new(11.8, 7.10, -4.5), 60_000.0),
        ("Light_OverlookWestConsole", Vec3::new(-8.2, 6.45, -14.8), 46_000.0),
        ("Light_OverlookEastConsole", Vec3::new(8.2, 6.45, -14.8), 46_000.0),
    ] {
        commands.spawn((
            Name::new(name),
            PointLight {
                color: Color::srgb(0.74, 0.84, 0.96),
                intensity,
                range: 17.5,
                radius: 0.12,
                shadows_enabled: false,
                ..default()
            },
            Transform::from_translation(pos),
        ));
    }

    // North Generator Hall overhead mercury spot (shadowless -> stays within 6-shadow budget)
    spawn_hero_spot(
        &mut commands,
        "Light_GeneratorMercury",
        Vec3::new(0.0, 7.55, -23.0),
        Vec3::new(0.0, 0.0, -23.5),
        Color::srgb(0.82, 0.90, 1.00),
        310_000.0,
        470_000.0,
        26.0,
        0.42,
        1.02,
        false,
        false,
        5.3,
    );

    // West Armory & East Bio-Lab: Tight downward SpotLights (`range: 11.0m`) -> ZERO bleed through wall_part_e into Courtyard!
    spawn_hero_spot(
        &mut commands,
        "Light_ArmoryTungsten",
        Vec3::new(-18.0, 4.15, 5.0),
        Vec3::new(-18.0, 0.0, 5.0),
        Color::srgb(1.00, 0.70, 0.40),
        115_000.0,
        145_000.0,
        11.0,
        0.42,
        0.98,
        false,
        false,
        0.9,
    );
    spawn_hero_spot(
        &mut commands,
        "Light_BioLabContainmentTeal",
        Vec3::new(18.0, 4.15, 2.0),
        Vec3::new(18.0, 0.0, 2.0),
        Color::srgb(0.32, 0.86, 0.68),
        110_000.0,
        135_000.0,
        11.0,
        0.40,
        0.94,
        false,
        false,
        2.3,
    );

    // Compact Wing Doorway & Courtyard Back-Wall Sconce Fills (zero shadows -> keeps doorway jambs,
    // blast doors & sprint turns completely free of crushed #000000 black pockets!)
    for (name, pos, color, intensity, range) in [
        ("Light_BioLabSouthDoorway",  Vec3::new(15.2, 3.25, 13.8),  Color::srgb(0.36, 0.86, 0.72), 46_000.0, 10.5),
        ("Light_BioLabNorthGate",     Vec3::new(15.2, 3.25, -3.5),  Color::srgb(0.34, 0.84, 0.70), 44_000.0, 10.5),
        ("Light_ArmorySouthDoorway",  Vec3::new(-15.2, 3.25, 13.8), Color::srgb(1.00, 0.74, 0.46), 46_000.0, 10.5),
        ("Light_ArmoryNorthGate",     Vec3::new(-15.2, 3.25, -3.5), Color::srgb(1.00, 0.72, 0.44), 44_000.0, 10.5),
        ("Light_CourtyardSouthWall",  Vec3::new(0.0, 3.55, 22.8),   Color::srgb(0.86, 0.78, 0.68), 48_000.0, 13.0),
    ] {
        commands.spawn((
            Name::new(name),
            PointLight {
                color,
                intensity,
                range,
                radius: 0.12,
                shadows_enabled: false,
                ..default()
            },
            Transform::from_translation(pos),
        ));
    }

    // Sub-Level Reactor Vault (-4.2m): Cerenkov Plasma Core Radiance + Warden Pit Furnace Spot (Shadow #5)
    commands.spawn((
        Name::new("Light_ReactorCoreCerenkov"),
        ReactorCoreLight,
        PointLight {
            color: Color::srgb(0.16, 0.80, 0.98),
            intensity: 190_000.0,
            range: 22.0,
            radius: 0.35,
            shadows_enabled: false,
            ..default()
        },
        Transform::from_xyz(0.0, -2.15, -2.5),
    ));
    spawn_hero_spot(
        &mut commands,
        "Light_WardenPitFurnace",
        Vec3::new(0.0, -0.55, -9.8),
        Vec3::new(0.0, -4.2, -7.2),
        Color::srgb(1.00, 0.36, 0.16),
        280_000.0,
        360_000.0,
        20.0,
        0.38,
        0.96,
        true,
        false,
        3.6,
    );
    for (name, x) in [("Light_VaultPerimeterW", -9.8), ("Light_VaultPerimeterE", 9.8)] {
        commands.spawn((
            Name::new(name),
            PointLight {
                color: Color::srgb(0.48, 0.68, 0.84),
                intensity: 64_000.0,
                range: 16.5,
                radius: 0.15,
                shadows_enabled: false,
                ..default()
            },
            Transform::from_xyz(x, -1.60, -4.0),
        ));
    }

    // Power Switch Indicator Light (North Generator Hall)
    let ps = &map.data.power_switch;
    commands.spawn((
        Name::new("Light_PowerSwitchIndicator"),
        PowerSwitchIndicatorLight,
        PointLight {
            color: Color::srgb(0.95, 0.22, 0.14),
            intensity: 24_000.0,
            range: 7.5,
            radius: 0.08,
            shadows_enabled: false,
            ..default()
        },
        Transform::from_xyz(ps.x, ps.y + 1.9, ps.z + 0.55),
    ));

    // Containment Relay Beacon Lights (3 floors, state-reactive)
    for (r_idx, r) in map.data.relays.iter().enumerate() {
        commands.spawn((
            Name::new(format!("RelayBeaconLight_{}", r_idx)),
            RelayBeaconLight { relay_idx: r_idx },
            PointLight {
                color: Color::srgb(0.55, 0.14, 0.12),
                intensity: 18_000.0,
                range: 9.5,
                radius: 0.10,
                shadows_enabled: false,
                ..default()
            },
            Transform::from_xyz(r.x, r.y + 1.85, r.z),
        ));
    }

    // Tight Cabinet Halos on Perk Machines (`range: 5.5m`, `14_000 lm` -> ZERO floor neon stain!)
    for pk in &map.data.perks {
        let col = match pk.perk_id.as_str() {
            "juggernog" => Color::srgb(0.90, 0.26, 0.24),
            "speed_cola" => Color::srgb(0.28, 0.80, 0.44),
            "double_tap" => Color::srgb(0.92, 0.60, 0.18),
            _ => Color::srgb(0.92, 0.78, 0.28),
        };
        commands.spawn((
            Name::new(format!("PerkHalo_{}", pk.perk_id)),
            PointLight {
                color: col,
                intensity: 14_000.0,
                range: 5.5,
                radius: 0.10,
                shadows_enabled: false,
                ..default()
            },
            Transform::from_xyz(pk.x, pk.y + 1.85, pk.z),
        ));
    }

    // 5. Tier-3 Dedicated Title Screen 3-Point Cinema Rig (`TitleHeroLight`, hidden during gameplay!)
    // Sculpted directional key + deep slate shadow fill + punchy cyan/crimson shoulder rims!
    commands.spawn((
        Name::new("TitleHero_KeySpot"),
        TitleHeroLight,
        SpotLight {
            color: Color::srgb(0.98, 0.96, 0.93),
            intensity: 225_000.0, // Sculpted directional key -> deeper crease shading on armor!
            range: 18.0,
            radius: 0.16,
            inner_angle: 0.30,
            outer_angle: 0.78,
            shadows_enabled: true,
            shadow_depth_bias: 0.015,
            shadow_normal_bias: 1.1,
            shadow_map_near_z: 0.25,
            ..default()
        },
        Transform::from_xyz(3.1, 4.45, 7.1).looking_at(Vec3::new(0.2, 1.20, 3.6), Vec3::Y),
    ));
    commands.spawn((
        Name::new("TitleHero_SoftSlateFill"),
        TitleHeroLight,
        PointLight {
            color: Color::srgb(0.50, 0.68, 0.88),
            intensity: 42_000.0,
            range: 11.5,
            radius: 0.25,
            shadows_enabled: false,
            ..default()
        },
        Transform::from_xyz(-3.2, 1.9, 6.8),
    ));
    commands.spawn((
        Name::new("TitleHero_CyanRightRim"),
        TitleHeroLight,
        SpotLight {
            color: Color::srgb(0.20, 0.84, 1.00),
            intensity: 285_000.0,
            range: 12.0,
            radius: 0.12,
            inner_angle: 0.20,
            outer_angle: 0.56,
            shadows_enabled: false,
            ..default()
        },
        Transform::from_xyz(2.7, 2.45, 0.4).looking_at(Vec3::new(0.3, 1.40, 3.6), Vec3::Y),
    ));
    commands.spawn((
        Name::new("TitleHero_AmberCrimsonLeftRim"),
        TitleHeroLight,
        SpotLight {
            color: Color::srgb(1.00, 0.34, 0.16),
            intensity: 230_000.0,
            range: 10.5,
            radius: 0.12,
            inner_angle: 0.18,
            outer_angle: 0.48,
            shadows_enabled: false,
            ..default()
        },
        Transform::from_xyz(-2.7, 2.35, 0.7).looking_at(Vec3::new(-0.2, 1.48, 3.6), Vec3::Y),
    ));
}

/// Attaches calibrated dual Core + Silhouette Rim lights onto The Lazarus Warden on spawn.
/// Replaces legacy 340k overhead point light that blew out the Reactor Vault ceiling!
pub fn attach_warden_dual_lights(
    mut commands: Commands,
    added_z: Query<(Entity, &ZombieEntity), Added<ZombieEntity>>,
) {
    for (ent, z) in added_z.iter() {
        if z.kind == ZombieKind::WardenBoss {
            commands.entity(ent).with_children(|p| {
                // Tight chest reactor magma glow (short range 9.5m -> zero ceiling blowout!)
                p.spawn((
                    Name::new("WardenCoreGlowLight"),
                    WardenCoreLight,
                    PointLight {
                        color: Color::srgb(1.0, 0.28, 0.08),
                        intensity: 85_000.0,
                        range: 9.5,
                        radius: 0.16,
                        shadows_enabled: false,
                        ..default()
                    },
                    Transform::from_xyz(0.0, 1.48, 0.42),
                ));
                // Dedicated top-rear rim spotlight so the Warden silhouette pops against dark pillars!
                p.spawn((
                    Name::new("WardenSilhouetteRimSpot"),
                    WardenRimSpotLight,
                    SpotLight {
                        color: Color::srgb(1.0, 0.36, 0.14),
                        intensity: 145_000.0,
                        range: 7.8,
                        radius: 0.12,
                        inner_angle: 0.28,
                        outer_angle: 0.72,
                        shadows_enabled: false,
                        ..default()
                    },
                    Transform::from_xyz(0.0, 3.15, -0.85)
                        .looking_at(Vec3::new(0.0, 1.35, 0.15), Vec3::Y),
                ));
            });
        }
    }
}

/// Drives Title Hero rig visibility, Flashlight sync, Power-On 1.8s turbine surge,
/// Reactor Core pulse, Relay beacons, and Lazarus Warden Phase I–III escalation!
#[allow(clippy::too_many_arguments)]
pub fn update_facility_lights_and_power(
    real_time: Res<Time<Real>>,
    state: Res<GameWorldState>,
    settings: Res<MatchSettings>,
    mut surge: ResMut<PowerSurgeState>,
    mut interact_ev: EventReader<InteractionEvent>,
    mut boss_ev: EventReader<BossEvent>,
    mut reset_ev: EventReader<MatchResetEvent>,
    mut title_lights_q: Query<&mut Visibility, With<TitleHeroLight>>,
    mut flashlight_q: Query<
        (&mut SpotLight, &mut Visibility),
        (With<FlashlightMount>, Without<TitleHeroLight>, Without<PowerResponsiveSpot>, Without<WardenRimSpotLight>),
    >,
    mut power_spots_q: Query<
        (&PowerResponsiveSpot, &mut SpotLight),
        (Without<FlashlightMount>, Without<WardenRimSpotLight>),
    >,
    mut relay_l_q: Query<
        (&RelayBeaconLight, &mut PointLight),
        (Without<PowerSwitchIndicatorLight>, Without<ReactorCoreLight>, Without<WardenCoreLight>),
    >,
    mut switch_l_q: Query<
        &mut PointLight,
        (With<PowerSwitchIndicatorLight>, Without<RelayBeaconLight>, Without<ReactorCoreLight>, Without<WardenCoreLight>),
    >,
    mut reactor_l_q: Query<
        &mut PointLight,
        (With<ReactorCoreLight>, Without<RelayBeaconLight>, Without<PowerSwitchIndicatorLight>, Without<WardenCoreLight>),
    >,
    mut warden_core_q: Query<
        &mut PointLight,
        (With<WardenCoreLight>, Without<RelayBeaconLight>, Without<PowerSwitchIndicatorLight>, Without<ReactorCoreLight>),
    >,
    mut warden_rim_q: Query<
        &mut SpotLight,
        (With<WardenRimSpotLight>, Without<FlashlightMount>, Without<PowerResponsiveSpot>),
    >,
) {
    let dt = real_time.delta_secs().min(0.05);
    let t = real_time.elapsed_secs();

    for _ in reset_ev.read() {
        surge.power_blend = if state.power_on { 1.0 } else { 0.0 };
        surge.surge_timer = 0.0;
        surge.warden_flash = 0.0;
    }

    for ev in interact_ev.read() {
        if matches!(ev.kind, InteractionKind::PowerRestored) {
            surge.surge_timer = 1.8;
        }
    }

    for ev in boss_ev.read() {
        match *ev {
            BossEvent::PhaseChanged { .. } | BossEvent::ShockwaveEmitted { .. } => {
                surge.warden_flash = 1.0;
            }
            _ => {}
        }
    }

    surge.warden_flash = (surge.warden_flash - dt * 1.8).max(0.0);

    // Smooth Power-On turbine surge curve (0.15s brief dip -> smooth ramp to 100%)
    let target_power = if state.power_on { 1.0 } else { 0.0 };
    if surge.surge_timer > 0.0 {
        surge.surge_timer = (surge.surge_timer - dt).max(0.0);
        let elapsed = 1.8 - surge.surge_timer;
        surge.power_blend = if elapsed < 0.16 {
            0.28 // Dramatic electrical dip as turbines catch
        } else {
            ((elapsed - 0.16) / 1.64).clamp(0.0, 1.0).powf(0.75)
        };
    } else {
        surge.power_blend += (target_power - surge.power_blend) * (4.0 * dt).min(1.0);
    }

    // 1. Title Hero Rig vs Gameplay Flashlight toggle (keeps active shadows <= 6!)
    let is_title = state.mode == GameMode::Title;
    for mut v in title_lights_q.iter_mut() {
        *v = if is_title { Visibility::Visible } else { Visibility::Hidden };
    }
    for (mut fl, mut vis) in flashlight_q.iter_mut() {
        let on = !is_title && settings.flashlight_on && state.cam_idx < 4;
        *vis = if on { Visibility::Visible } else { Visibility::Hidden };
        fl.intensity = if on { 145_000.0 } else { 0.0 };
    }

    // 2. Facility Power-Responsive Hero Spotlights (gentle industrial ballast micro-flicker on standby)
    for (cfg, mut spot) in power_spots_q.iter_mut() {
        let base = cfg.standby_intensity
            + (cfg.online_intensity - cfg.standby_intensity) * surge.power_blend;
        let standby_flicker = (1.0 - surge.power_blend)
            * 0.024
            * (t * 17.0 + cfg.flicker_phase).sin()
            * (t * 6.3 + cfg.flicker_phase * 2.1).cos();
        spot.intensity = base * (1.0 + standby_flicker);
    }

    // 3. Power Switch Indicator (Emergency Red -> Online Emerald)
    for mut pl in switch_l_q.iter_mut() {
        let pulse = 0.78 + 0.22 * (t * 4.5).sin();
        if state.power_on {
            pl.color = Color::srgb(0.18, 0.92, 0.45);
            pl.intensity = 28_000.0;
        } else {
            pl.color = Color::srgb(0.95, 0.20, 0.12);
            pl.intensity = 24_000.0 * pulse;
        }
    }

    // 4. Containment Relay Beacons (Locked Red -> Ready Amber -> Active Cyan -> Done Emerald)
    let relay_pulse = 0.5 + 0.5 * (t * 5.2).sin();
    for (rl, mut pl) in relay_l_q.iter_mut() {
        if let Some(rs) = state.relays.get(rl.relay_idx) {
            match rs.state {
                0 => {
                    pl.color = Color::srgb(0.55, 0.14, 0.12);
                    pl.intensity = 16_000.0;
                }
                1 => {
                    pl.color = Color::srgb(0.96, 0.62, 0.16);
                    pl.intensity = 34_000.0 + relay_pulse * 22_000.0;
                }
                2 => {
                    pl.color = Color::srgb(0.14, 0.86, 1.0);
                    pl.intensity = 62_000.0 + relay_pulse * 42_000.0;
                }
                _ => {
                    pl.color = Color::srgb(0.20, 0.90, 0.48);
                    pl.intensity = 52_000.0;
                }
            }
        }
    }

    // 5. Sub-Level Reactor Core Cerenkov Radiance (escalates with Power & Warden Phase overdrive!)
    let overdrive = if state.warden_spawned {
        match state.warden_phase {
            3 => 1.0,
            2 => 0.48,
            _ => 0.15,
        }
    } else {
        0.0
    };
    let core_pulse = 0.90 + 0.10 * (t * (3.0 + overdrive * 5.0)).sin();
    for mut pl in reactor_l_q.iter_mut() {
        let base_c = Vec3::new(0.16, 0.80, 0.98);
        let over_c = Vec3::new(1.00, 0.34, 0.14);
        let c = base_c.lerp(over_c, overdrive * 0.55 + surge.warden_flash * 0.25);
        pl.color = Color::srgb(c.x, c.y, c.z);
        pl.intensity = (175_000.0 + 65_000.0 * surge.power_blend + 55_000.0 * surge.warden_flash) * core_pulse;
    }

    // 6. Lazarus Warden Boss Dual Core + Rim Pulse
    let phase_mult = match state.warden_phase {
        3 => 1.85,
        2 => 1.38,
        _ => 1.0,
    };
    let boss_pulse = 0.85 + 0.15 * (t * (4.0 + phase_mult * 2.2)).sin();
    for mut pl in warden_core_q.iter_mut() {
        pl.intensity = (85_000.0 * phase_mult + 45_000.0 * surge.warden_flash) * boss_pulse;
    }
    for mut sp in warden_rim_q.iter_mut() {
        sp.intensity = (145_000.0 * (0.9 + phase_mult * 0.18) + 40_000.0 * surge.warden_flash) * boss_pulse;
    }
}
