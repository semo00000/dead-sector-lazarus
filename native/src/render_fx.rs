mod atmosphere;
mod ibl;
mod lighting;
mod materials;
mod post_fx;
mod vfx;

use bevy::core_pipeline::experimental::taa::TemporalAntiAliasPlugin;
use bevy::pbr::{
    DefaultOpaqueRendererMethod, DirectionalLightShadowMap, MaterialPlugin, PointLightShadowMap,
};
use bevy::prelude::*;

use crate::core::{FrameSet, StartupSet};
use crate::map::FacilityMap;

// =============================================================================
// AAA Vulkan Deferred PBR Rendering, Multi-Mip GGX IBL, 3-Tier Lighting,
// Volumetric Atmosphere, 7 Custom 3D WGSL Shaders & Zero-Leak Combat VFX Plugin
// =============================================================================

pub struct RenderFxPlugin;

impl Plugin for RenderFxPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(DefaultOpaqueRendererMethod::deferred())
            .insert_resource(PointLightShadowMap { size: 2048 })
            .insert_resource(DirectionalLightShadowMap { size: 2048 })
            .insert_resource(AmbientLight {
                color: Color::srgb(0.32, 0.44, 0.58),
                brightness: 62.0,
            })
            .insert_resource(ClearColor(Color::srgb(0.012, 0.016, 0.024)))
            .init_resource::<lighting::PowerSurgeState>()
            .add_plugins((
                TemporalAntiAliasPlugin,
                // Opaque/Deferred custom world & Pack-a-Punch weapon materials (write prepass depth/motion)
                MaterialPlugin::<materials::ReactorPlasmaMaterial>::default(),
                MaterialPlugin::<materials::AetherCamoMaterial>::default(),
                // Translucent / Additive world & combat VFX materials (prepass & shadows disabled)
                MaterialPlugin::<materials::AetherFieldMaterial> {
                    prepass_enabled: false,
                    shadows_enabled: false,
                    ..default()
                },
                MaterialPlugin::<materials::SteamVentMaterial> {
                    prepass_enabled: false,
                    shadows_enabled: false,
                    ..default()
                },
                MaterialPlugin::<materials::ElectricArcMaterial> {
                    prepass_enabled: false,
                    shadows_enabled: false,
                    ..default()
                },
                MaterialPlugin::<materials::ShockwaveRingMaterial> {
                    prepass_enabled: false,
                    shadows_enabled: false,
                    ..default()
                },
                MaterialPlugin::<materials::BallisticVfxMaterial> {
                    prepass_enabled: false,
                    shadows_enabled: false,
                    ..default()
                },
            ))
            .add_systems(
                Startup,
                (
                    init_ibl_and_vfx_cache,
                    apply_deferred,
                    (
                        post_fx::attach_camera_deferred_stack,
                        lighting::spawn_facility_lighting_and_probes,
                        atmosphere::spawn_world_atmosphere,
                        vfx::attach_muzzle_cone_to_viewmodel,
                    ),
                )
                    .chain()
                    .in_set(StartupSet::AttachSubsystems),
            )
            .add_systems(
                Update,
                (
                    (
                        lighting::attach_warden_dual_lights,
                        lighting::update_facility_lights_and_power,
                        atmosphere::bind_gltf_world_shaders,
                        atmosphere::animate_atmosphere_and_world_shaders,
                    )
                        .chain(),
                    (
                        vfx::sync_muzzle_cone_socket,
                        vfx::animate_transient_vfx,
                        vfx::handle_combat_and_boss_vfx_events,
                    )
                        .chain(),
                    post_fx::drive_cinema_post_fx,
                )
                    .in_set(FrameSet::RenderFx),
            );
    }
}

/// Builds the 5-zone multi-mip GGX HDR IBL cubemap library (`IblLibrary`) and the shared
/// zero-leak `VfxAssetCache` once at startup before camera, lights, atmosphere, and VFX attach.
#[allow(clippy::too_many_arguments)]
fn init_ibl_and_vfx_cache(
    mut commands: Commands,
    map: Res<FacilityMap>,
    mut images: ResMut<Assets<Image>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut std_mats: ResMut<Assets<StandardMaterial>>,
    mut plasma_mats: ResMut<Assets<materials::ReactorPlasmaMaterial>>,
    mut aether_field_mats: ResMut<Assets<materials::AetherFieldMaterial>>,
    mut steam_mats: ResMut<Assets<materials::SteamVentMaterial>>,
    mut ballistic_mats: ResMut<Assets<materials::BallisticVfxMaterial>>,
) {
    let ibl_lib = ibl::build_facility_ibl_library(&mut images);
    let vfx_cache = materials::build_vfx_asset_cache(
        &mut meshes,
        &mut std_mats,
        &mut plasma_mats,
        &mut aether_field_mats,
        &mut steam_mats,
        &mut ballistic_mats,
        map.data.relays.len(),
    );
    commands.insert_resource(ibl_lib);
    commands.insert_resource(vfx_cache);
}
