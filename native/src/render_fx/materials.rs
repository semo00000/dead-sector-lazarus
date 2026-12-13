#![allow(dead_code)] // Silences encase 0.10.0 ShaderType helper `fn check` warnings on rustc 1.97.1

use bevy::pbr::{
    ExtendedMaterial, MaterialExtension, MaterialPipeline, MaterialPipelineKey,
};
use bevy::prelude::*;
use bevy::render::mesh::{Indices, MeshVertexBufferLayoutRef, PrimitiveTopology};
use bevy::render::render_asset::RenderAssetUsages;
use bevy::render::render_resource::{
    AsBindGroup, RenderPipelineDescriptor, ShaderRef, ShaderType, SpecializedMeshPipelineError,
};
use std::collections::HashMap;

// =============================================================================
// 7 Custom 3D World & VFX Bevy 0.15.3 WGSL Materials + Zero-Leak VfxAssetCache
// =============================================================================

#[allow(dead_code)]
#[derive(ShaderType, Debug, Clone, Copy)]
pub struct ReactorPlasmaUniform {
    pub core_color: LinearRgba,
    pub hot_color: LinearRgba,
    pub overdrive_color: LinearRgba,
    /// x = overdrive (0..1), y = power_on (0..1), z = pulse_speed, w = hdr_gain
    pub params: Vec4,
}

#[allow(dead_code)]
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
pub struct ReactorPlasmaMaterial {
    #[uniform(0)]
    pub uniform: ReactorPlasmaUniform,
}

impl Material for ReactorPlasmaMaterial {
    fn fragment_shader() -> ShaderRef {
        "shaders/reactor_plasma.wgsl".into()
    }

    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Opaque
    }
}

// -----------------------------------------------------------------------------
// Pack-a-Punch Dark Aether Weapon Camo (`ExtendedMaterial<StandardMaterial, AetherCamoExtension>`)
// Full Deferred + Forward PBR extension at @group(2) @binding(100)!
// -----------------------------------------------------------------------------

#[allow(dead_code)]
#[derive(ShaderType, Debug, Clone, Copy)]
pub struct AetherCamoUniform {
    pub primary_color: LinearRgba,
    pub secondary_color: LinearRgba,
    /// x = pap_tier (1..3), y = flow_speed, z = emissive_strength, w = vein_scale
    pub params: Vec4,
}

#[allow(dead_code)]
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
pub struct AetherCamoExtension {
    #[uniform(100)]
    pub uniform: AetherCamoUniform,
}

impl MaterialExtension for AetherCamoExtension {
    fn fragment_shader() -> ShaderRef {
        "shaders/pap_aether.wgsl".into()
    }

    fn deferred_fragment_shader() -> ShaderRef {
        "shaders/pap_aether.wgsl".into()
    }
}

pub type AetherCamoMaterial = ExtendedMaterial<StandardMaterial, AetherCamoExtension>;

impl AetherCamoExtension {
    pub fn for_tier(tier: u8) -> Self {
        let (primary, secondary, flow, strength) = match tier {
            1 => (
                LinearRgba::new(0.58, 0.20, 1.0, 1.0),   // 380nm Dark Aether Amethyst
                LinearRgba::new(0.20, 0.82, 1.0, 1.0),   // Electric Cerenkov highlight
                1.05,
                2.05,
            ),
            2 => (
                LinearRgba::new(1.0, 0.16, 0.12, 1.0),   // Magma Crimson Aether
                LinearRgba::new(1.0, 0.56, 0.14, 1.0),   // Molten gold surge
                1.35,
                2.25,
            ),
            _ => (
                LinearRgba::new(0.14, 0.88, 1.0, 1.0),   // Hyper-Cyan Solar Aether
                LinearRgba::new(1.0, 0.82, 0.26, 1.0),   // Golden plasma filaments
                1.65,
                2.45,
            ),
        };
        Self {
            uniform: AetherCamoUniform {
                primary_color: primary,
                secondary_color: secondary,
                params: Vec4::new(tier.clamp(1, 3) as f32, flow, strength, 26.0),
            },
        }
    }
}

// -----------------------------------------------------------------------------
// Pack-a-Punch Forge Vortex & Containment Relay Sheath (`aether_field.wgsl`)
// -----------------------------------------------------------------------------

#[allow(dead_code)]
#[derive(ShaderType, Debug, Clone, Copy)]
pub struct AetherFieldUniform {
    pub primary_color: LinearRgba,
    pub accent_color: LinearRgba,
    /// x = intensity, y = scroll_speed, z = helix_freq, w = soft_depth_fade_m
    pub params: Vec4,
}

#[allow(dead_code)]
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
pub struct AetherFieldMaterial {
    #[uniform(0)]
    pub uniform: AetherFieldUniform,
}

impl Material for AetherFieldMaterial {
    fn fragment_shader() -> ShaderRef {
        "shaders/aether_field.wgsl".into()
    }

    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Add
    }

    fn specialize(
        _pipeline: &MaterialPipeline<Self>,
        descriptor: &mut RenderPipelineDescriptor,
        _layout: &MeshVertexBufferLayoutRef,
        _key: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        descriptor.primitive.cull_mode = None;
        Ok(())
    }
}

// -----------------------------------------------------------------------------
// Soft Depth-Faded Volumetric Steam Vents, Gunsmoke & Bio-Mist (`steam_vent.wgsl`)
// -----------------------------------------------------------------------------

#[allow(dead_code)]
#[derive(ShaderType, Debug, Clone, Copy)]
pub struct SteamVentUniform {
    pub base_color: LinearRgba,
    pub lit_tint: LinearRgba,
    /// x = opacity, y = rise_speed, z = seed_phase, w = soft_depth_fade_m
    pub params: Vec4,
    /// x = mode (0=vent jet, 1=radial puff), y = noise_scale, z = age (0..1), w = unused
    pub extra: Vec4,
}

#[allow(dead_code)]
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
pub struct SteamVentMaterial {
    #[uniform(0)]
    pub uniform: SteamVentUniform,
}

impl Material for SteamVentMaterial {
    fn fragment_shader() -> ShaderRef {
        "shaders/steam_vent.wgsl".into()
    }

    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Blend
    }

    fn specialize(
        _pipeline: &MaterialPipeline<Self>,
        descriptor: &mut RenderPipelineDescriptor,
        _layout: &MeshVertexBufferLayoutRef,
        _key: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        descriptor.primitive.cull_mode = None;
        Ok(())
    }
}

// -----------------------------------------------------------------------------
// Procedural High-Voltage Electrical Arc Hazard (`electric_arc.wgsl`)
// -----------------------------------------------------------------------------

#[allow(dead_code)]
#[derive(ShaderType, Debug, Clone, Copy)]
pub struct ElectricArcUniform {
    pub core_color: LinearRgba,
    pub corona_color: LinearRgba,
    /// x = intensity, y = seed_phase, z = burst_period_sec, w = always_on (0/1)
    pub params: Vec4,
}

#[allow(dead_code)]
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
pub struct ElectricArcMaterial {
    #[uniform(0)]
    pub uniform: ElectricArcUniform,
}

impl Material for ElectricArcMaterial {
    fn fragment_shader() -> ShaderRef {
        "shaders/electric_arc.wgsl".into()
    }

    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Add
    }

    fn specialize(
        _pipeline: &MaterialPipeline<Self>,
        descriptor: &mut RenderPipelineDescriptor,
        _layout: &MeshVertexBufferLayoutRef,
        _key: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        descriptor.primitive.cull_mode = None;
        Ok(())
    }
}

// -----------------------------------------------------------------------------
// Lazarus Warden Plasma Shockwave Ring (`shockwave_ring.wgsl`)
// -----------------------------------------------------------------------------

#[allow(dead_code)]
#[derive(ShaderType, Debug, Clone, Copy)]
pub struct ShockwaveRingUniform {
    pub core_color: LinearRgba,
    pub outer_color: LinearRgba,
    /// x = progress (0..1), y = hdr_intensity, z = ring_thickness, w = soft_depth_fade_m
    pub params: Vec4,
}

#[allow(dead_code)]
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
pub struct ShockwaveRingMaterial {
    #[uniform(0)]
    pub uniform: ShockwaveRingUniform,
}

impl Material for ShockwaveRingMaterial {
    fn fragment_shader() -> ShaderRef {
        "shaders/shockwave_ring.wgsl".into()
    }

    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Add
    }

    fn specialize(
        _pipeline: &MaterialPipeline<Self>,
        descriptor: &mut RenderPipelineDescriptor,
        _layout: &MeshVertexBufferLayoutRef,
        _key: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        descriptor.primitive.cull_mode = None;
        Ok(())
    }
}

// -----------------------------------------------------------------------------
// Volumetric Muzzle Flash Star/Cone, Tapered Tracer Ribbon & Spark Streaks (`muzzle_cone.wgsl`)
// -----------------------------------------------------------------------------

#[allow(dead_code)]
#[derive(ShaderType, Debug, Clone, Copy)]
pub struct BallisticVfxUniform {
    pub core_color: LinearRgba,
    pub outer_color: LinearRgba,
    /// x = mode (0=muzzle cone, 1=tracer ribbon, 2=spark streak), y = intensity, z = age, w = seed
    pub params: Vec4,
}

#[allow(dead_code)]
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
pub struct BallisticVfxMaterial {
    #[uniform(0)]
    pub uniform: BallisticVfxUniform,
}

impl Material for BallisticVfxMaterial {
    fn fragment_shader() -> ShaderRef {
        "shaders/muzzle_cone.wgsl".into()
    }

    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Add
    }

    fn specialize(
        _pipeline: &MaterialPipeline<Self>,
        descriptor: &mut RenderPipelineDescriptor,
        _layout: &MeshVertexBufferLayoutRef,
        _key: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        descriptor.primitive.cull_mode = None;
        Ok(())
    }
}

// =============================================================================
// Shared Pre-Allocated VFX Asset Cache (ZERO per-shot GPU handle leaks!)
// =============================================================================

#[derive(Resource)]
pub struct VfxAssetCache {
    // Meshes
    pub muzzle_plume_mesh: Handle<Mesh>,
    pub tracer_ribbon_mesh: Handle<Mesh>,
    pub spark_streak_mesh: Handle<Mesh>,
    pub brass_casing_mesh: Handle<Mesh>,
    pub puff_quad_mesh: Handle<Mesh>,
    pub shockwave_quad_mesh: Handle<Mesh>,
    pub blood_drop_mesh: Handle<Mesh>,
    pub steam_quad_mesh: Handle<Mesh>,
    pub arc_quad_mesh: Handle<Mesh>,
    pub aether_cyl_mesh: Handle<Mesh>,

    // Shared standard materials
    pub brass_mat: Handle<StandardMaterial>,
    pub blood_drop_mat: Handle<StandardMaterial>,

    // Shared shader material pools
    pub muzzle_ballistic_mat: Handle<BallisticVfxMaterial>,
    pub muzzle_energy_mat: Handle<BallisticVfxMaterial>,
    pub tracer_ballistic_mat: Handle<BallisticVfxMaterial>,
    pub tracer_pap_mat: Handle<BallisticVfxMaterial>,
    pub tracer_energy_mat: Handle<BallisticVfxMaterial>,
    pub spark_metal_mat: Handle<BallisticVfxMaterial>,
    pub spark_concrete_mat: Handle<BallisticVfxMaterial>,
    pub spark_energy_mat: Handle<BallisticVfxMaterial>,
    pub gunsmoke_puff_mat: Handle<SteamVentMaterial>,
    pub blood_mist_mat: Handle<SteamVentMaterial>,
    pub concrete_dust_mat: Handle<SteamVentMaterial>,
    pub reactor_plasma_mat: Handle<ReactorPlasmaMaterial>,
    pub pap_field_mat: Handle<AetherFieldMaterial>,
    pub relay_field_mats: Vec<Handle<AetherFieldMaterial>>,

    // Cached Pack-a-Punch weapon camo conversions: (Base StandardMaterial AssetId, tier) -> Extended Handle
    pub pap_camo_cache: HashMap<(AssetId<StandardMaterial>, u8), Handle<AetherCamoMaterial>>,
}

/// Builds a crossed 3-fin volumetric muzzle flash mesh oriented along -Z (Bevy forward).
/// `uv.x = 0.0` at barrel exit (`z = 0.0`), `uv.x = 1.0` at plume tip (`z = -length`).
pub fn build_muzzle_plume_mesh(length: f32, half_width: f32) -> Mesh {
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();

    // 3 longitudinal fins rotated at 0°, 60°, 120° around -Z
    for i in 0..3 {
        let ang = (i as f32) * std::f32::consts::FRAC_PI_3;
        let dx = ang.cos() * half_width;
        let dy = ang.sin() * half_width;
        let nx = -ang.sin();
        let ny = ang.cos();
        let base = positions.len() as u32;
        positions.extend_from_slice(&[
            [-dx, -dy, 0.0],
            [dx, dy, 0.0],
            [dx, dy, -length],
            [-dx, -dy, -length],
        ]);
        normals.extend_from_slice(&[[nx, ny, 0.0]; 4]);
        uvs.extend_from_slice(&[[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]]);
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    // Lateral muzzle-brake cross-star plane perpendicular to barrel at z = -0.04
    let r = half_width * 1.15;
    let base = positions.len() as u32;
    positions.extend_from_slice(&[
        [-r, -r, -0.035],
        [r, -r, -0.035],
        [r, r, -0.035],
        [-r, r, -0.035],
    ]);
    normals.extend_from_slice(&[[0.0, 0.0, 1.0]; 4]);
    uvs.extend_from_slice(&[[0.15, 0.0], [0.15, 1.0], [0.55, 1.0], [0.55, 0.0]]);
    indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);

    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::RENDER_WORLD,
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

/// Builds a crossed 2-plane unit-length ribbon centered at origin along +Y (`y = -0.5 .. +0.5`).
/// `uv.x = 0.0` at tail (`-0.5`), `uv.x = 1.0` at leading tip (`+0.5`).
pub fn build_crossed_ribbon_mesh(half_width: f32) -> Mesh {
    let positions = vec![
        // Plane A (XY)
        [-half_width, -0.5, 0.0],
        [half_width, -0.5, 0.0],
        [half_width, 0.5, 0.0],
        [-half_width, 0.5, 0.0],
        // Plane B (ZY)
        [0.0, -0.5, -half_width],
        [0.0, -0.5, half_width],
        [0.0, 0.5, half_width],
        [0.0, 0.5, -half_width],
    ];
    let normals = vec![
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ];
    let uvs = vec![
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
        [1.0, 0.0],
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
        [1.0, 0.0],
    ];
    let indices = vec![0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7];

    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::RENDER_WORLD,
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

/// Builds a vertical 1×1 quad in XY facing +Z (`x = -0.5..0.5`, `y = 0.0..1.0` if bottom-anchored,
/// or centered `y = -0.5..0.5`). `uv.y = 1.0` at bottom (`y_min`), `uv.y = 0.0` at top (`y_max`).
pub fn build_vertical_quad_mesh(bottom_anchored: bool) -> Mesh {
    let (y0, y1) = if bottom_anchored { (0.0, 1.0) } else { (-0.5, 0.5) };
    let positions = vec![
        [-0.5, y0, 0.0],
        [0.5, y0, 0.0],
        [0.5, y1, 0.0],
        [-0.5, y1, 0.0],
    ];
    let normals = vec![[0.0, 0.0, 1.0]; 4];
    let uvs = vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
    let indices = vec![0, 1, 2, 0, 2, 3];

    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::RENDER_WORLD,
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

/// Builds a horizontal 2×2 quad in XZ facing +Y (`x, z = -1..1`) for ground shockwaves.
pub fn build_ground_quad_mesh() -> Mesh {
    let positions = vec![
        [-1.0, 0.0, -1.0],
        [1.0, 0.0, -1.0],
        [1.0, 0.0, 1.0],
        [-1.0, 0.0, 1.0],
    ];
    let normals = vec![[0.0, 1.0, 0.0]; 4];
    let uvs = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let indices = vec![0, 2, 1, 0, 3, 2];

    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::RENDER_WORLD,
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

#[allow(clippy::too_many_arguments)]
pub fn build_vfx_asset_cache(
    meshes: &mut Assets<Mesh>,
    std_mats: &mut Assets<StandardMaterial>,
    plasma_mats: &mut Assets<ReactorPlasmaMaterial>,
    aether_field_mats: &mut Assets<AetherFieldMaterial>,
    steam_mats: &mut Assets<SteamVentMaterial>,
    ballistic_mats: &mut Assets<BallisticVfxMaterial>,
    relay_count: usize,
) -> VfxAssetCache {
    let muzzle_plume_mesh = meshes.add(build_muzzle_plume_mesh(0.24, 0.085));
    let tracer_ribbon_mesh = meshes.add(build_crossed_ribbon_mesh(0.010));
    let spark_streak_mesh = meshes.add(build_crossed_ribbon_mesh(0.011));
    let brass_casing_mesh = meshes.add(Cylinder::new(0.0028, 0.014));
    let puff_quad_mesh = meshes.add(build_vertical_quad_mesh(false));
    let shockwave_quad_mesh = meshes.add(build_ground_quad_mesh());
    let blood_drop_mesh = meshes.add(build_crossed_ribbon_mesh(0.008));
    let steam_quad_mesh = meshes.add(build_vertical_quad_mesh(true));
    let arc_quad_mesh = meshes.add(build_vertical_quad_mesh(false));
    let aether_cyl_mesh = meshes.add(Cylinder::new(0.42, 1.65));

    let brass_mat = std_mats.add(StandardMaterial {
        base_color: Color::srgb(0.54, 0.40, 0.16),
        metallic: 0.94,
        perceptual_roughness: 0.28,
        ..default()
    });
    let blood_drop_mat = std_mats.add(StandardMaterial {
        base_color: Color::srgb(0.22, 0.015, 0.018),
        metallic: 0.0,
        perceptual_roughness: 0.55,
        ..default()
    });

    let muzzle_ballistic_mat = ballistic_mats.add(BallisticVfxMaterial {
        uniform: BallisticVfxUniform {
            core_color: LinearRgba::new(1.0, 0.88, 0.52, 1.0),
            outer_color: LinearRgba::new(1.0, 0.38, 0.04, 1.0),
            params: Vec4::new(0.0, 4.6, 0.0, 1.0),
        },
    });
    let muzzle_energy_mat = ballistic_mats.add(BallisticVfxMaterial {
        uniform: BallisticVfxUniform {
            core_color: LinearRgba::new(0.75, 0.95, 1.0, 1.0),
            outer_color: LinearRgba::new(0.48, 0.22, 1.0, 1.0),
            params: Vec4::new(0.0, 4.4, 0.0, 2.0),
        },
    });

    let tracer_ballistic_mat = ballistic_mats.add(BallisticVfxMaterial {
        uniform: BallisticVfxUniform {
            core_color: LinearRgba::new(1.0, 0.92, 0.68, 1.0),
            outer_color: LinearRgba::new(1.0, 0.52, 0.12, 1.0),
            params: Vec4::new(1.0, 5.5, 0.0, 0.0),
        },
    });
    let tracer_pap_mat = ballistic_mats.add(BallisticVfxMaterial {
        uniform: BallisticVfxUniform {
            core_color: LinearRgba::new(0.86, 0.72, 1.0, 1.0),
            outer_color: LinearRgba::new(0.55, 0.20, 1.0, 1.0),
            params: Vec4::new(1.0, 6.2, 0.0, 0.0),
        },
    });
    let tracer_energy_mat = ballistic_mats.add(BallisticVfxMaterial {
        uniform: BallisticVfxUniform {
            core_color: LinearRgba::new(0.72, 1.0, 0.92, 1.0),
            outer_color: LinearRgba::new(0.10, 0.92, 0.55, 1.0),
            params: Vec4::new(1.0, 6.5, 0.0, 0.0),
        },
    });

    let spark_metal_mat = ballistic_mats.add(BallisticVfxMaterial {
        uniform: BallisticVfxUniform {
            core_color: LinearRgba::new(1.0, 0.95, 0.78, 1.0),
            outer_color: LinearRgba::new(1.0, 0.42, 0.06, 1.0),
            params: Vec4::new(2.0, 6.8, 0.12, 0.0),
        },
    });
    let spark_concrete_mat = ballistic_mats.add(BallisticVfxMaterial {
        uniform: BallisticVfxUniform {
            core_color: LinearRgba::new(1.0, 0.86, 0.62, 1.0),
            outer_color: LinearRgba::new(0.95, 0.46, 0.12, 1.0),
            params: Vec4::new(2.0, 4.4, 0.18, 0.0),
        },
    });
    let spark_energy_mat = ballistic_mats.add(BallisticVfxMaterial {
        uniform: BallisticVfxUniform {
            core_color: LinearRgba::new(0.78, 0.95, 1.0, 1.0),
            outer_color: LinearRgba::new(0.48, 0.24, 1.0, 1.0),
            params: Vec4::new(2.0, 6.4, 0.12, 0.0),
        },
    });

    let gunsmoke_puff_mat = steam_mats.add(SteamVentMaterial {
        uniform: SteamVentUniform {
            base_color: LinearRgba::new(0.24, 0.27, 0.32, 1.0),
            lit_tint: LinearRgba::new(0.46, 0.50, 0.56, 1.0),
            params: Vec4::new(0.16, 0.8, 0.0, 0.25),
            extra: Vec4::new(1.0, 3.2, 0.20, 0.0),
        },
    });
    let blood_mist_mat = steam_mats.add(SteamVentMaterial {
        uniform: SteamVentUniform {
            base_color: LinearRgba::new(0.16, 0.008, 0.010, 1.0),
            lit_tint: LinearRgba::new(0.32, 0.018, 0.022, 1.0),
            params: Vec4::new(0.34, 0.6, 1.3, 0.22),
            extra: Vec4::new(1.0, 3.8, 0.18, 0.0),
        },
    });
    let concrete_dust_mat = steam_mats.add(SteamVentMaterial {
        uniform: SteamVentUniform {
            base_color: LinearRgba::new(0.24, 0.26, 0.28, 1.0),
            lit_tint: LinearRgba::new(0.42, 0.44, 0.46, 1.0),
            params: Vec4::new(0.20, 0.5, 2.7, 0.25),
            extra: Vec4::new(1.0, 3.4, 0.18, 0.0),
        },
    });

    let reactor_plasma_mat = plasma_mats.add(ReactorPlasmaMaterial {
        uniform: ReactorPlasmaUniform {
            core_color: LinearRgba::new(0.03, 0.56, 0.92, 1.0),
            hot_color: LinearRgba::new(0.45, 0.92, 1.0, 1.0),
            overdrive_color: LinearRgba::new(1.0, 0.24, 0.08, 1.0),
            params: Vec4::new(0.0, 0.0, 1.0, 1.85),
        },
    });

    let pap_field_mat = aether_field_mats.add(AetherFieldMaterial {
        uniform: AetherFieldUniform {
            primary_color: LinearRgba::new(0.56, 0.24, 1.0, 1.0),
            accent_color: LinearRgba::new(0.28, 0.78, 1.0, 1.0),
            params: Vec4::new(1.45, 1.0, 3.0, 0.35),
        },
    });

    let mut relay_field_mats = Vec::with_capacity(relay_count.max(3));
    for _ in 0..relay_count.max(3) {
        relay_field_mats.push(aether_field_mats.add(AetherFieldMaterial {
            uniform: AetherFieldUniform {
                primary_color: LinearRgba::new(0.45, 0.10, 0.10, 1.0),
                accent_color: LinearRgba::new(0.95, 0.35, 0.18, 1.0),
                params: Vec4::new(0.45, 0.7, 2.0, 0.30),
            },
        }));
    }

    VfxAssetCache {
        muzzle_plume_mesh,
        tracer_ribbon_mesh,
        spark_streak_mesh,
        brass_casing_mesh,
        puff_quad_mesh,
        shockwave_quad_mesh,
        blood_drop_mesh,
        steam_quad_mesh,
        arc_quad_mesh,
        aether_cyl_mesh,
        brass_mat,
        blood_drop_mat,
        muzzle_ballistic_mat,
        muzzle_energy_mat,
        tracer_ballistic_mat,
        tracer_pap_mat,
        tracer_energy_mat,
        spark_metal_mat,
        spark_concrete_mat,
        spark_energy_mat,
        gunsmoke_puff_mat,
        blood_mist_mat,
        concrete_dust_mat,
        reactor_plasma_mat,
        pap_field_mat,
        relay_field_mats,
        pap_camo_cache: HashMap::new(),
    }
}
