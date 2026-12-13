use bevy::image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor};
use bevy::prelude::*;
use bevy::render::render_asset::RenderAssetUsages;
use bevy::render::render_resource::{
    Extent3d, TextureDimension, TextureFormat, TextureViewDescriptor, TextureViewDimension,
};

// =============================================================================
// Multi-Mip GGX-Convolved Procedural HDR IBL Cubemaps (Rgba16Float, LayerMajor)
// - Eliminates single-mip mirror/lacquer weapon artifacts across all roughnesses
// - Provides cool-slate indirect floor (#242D38..#343F4D) so zero #000000 crush
// - Powers global view EnvironmentMapLight + 4 localized Zone LightProbes!
// =============================================================================

#[derive(Clone, Copy)]
struct IblLobe {
    dir: Vec3,
    color: Vec3,
    sharpness: f32,
}

#[derive(Clone, Copy)]
struct ZoneIblProfile {
    base_shell: Vec3,
    zenith_color: Vec3,
    zenith_sharpness: f32,
    floor_bounce: Vec3,
    floor_sharpness: f32,
    lobes: [IblLobe; 4],
}

#[derive(Resource, Clone)]
pub struct IblLibrary {
    pub global: (Handle<Image>, Handle<Image>),
    pub courtyard_armory: (Handle<Image>, Handle<Image>),
    pub central_atrium: (Handle<Image>, Handle<Image>),
    pub upper_overlook: (Handle<Image>, Handle<Image>),
    pub sublevel_vault: (Handle<Image>, Handle<Image>),
}

#[inline]
fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let frac = bits & 0x007f_ffff;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (frac | 0x0080_0000) >> (1 - exp);
        return sign | ((m + 0x1000) >> 13) as u16;
    }
    if exp >= 31 {
        return sign | 0x7c00;
    }
    sign | ((exp as u16) << 10) | ((frac + 0x1000) >> 13) as u16
}

#[inline]
fn cubemap_dir(face: u32, u: f32, v: f32) -> Vec3 {
    // OpenGL / wgpu cubemap face basis (+X, -X, +Y, -Y, +Z, -Z).
    // Note: Bevy's `environment_map.wgsl` negates sample_dir.z before sampling,
    // so we flip z here to keep world +Z/-Z directions aligned 1:1 with the map!
    let d = match face {
        0 => Vec3::new(1.0, -v, u),
        1 => Vec3::new(-1.0, -v, -u),
        2 => Vec3::new(u, 1.0, -v),
        3 => Vec3::new(u, -1.0, v),
        4 => Vec3::new(u, -v, -1.0),
        _ => Vec3::new(-u, -v, 1.0),
    };
    d.normalize()
}

/// Evaluates analytic GGX-convolved directional radiance for a given perceptual roughness.
/// Lower roughness -> tight crisp specular fixture reflections (puddles, glass).
/// Medium roughness -> broad silky satin sheen (gunmetal weapons, brushed steel).
/// High roughness / diffuse -> smooth hemispherical indirect bounce (concrete).
fn eval_profile(profile: &ZoneIblProfile, dir: Vec3, perceptual_roughness: f32, diffuse_only: bool) -> Vec3 {
    let alpha = if diffuse_only {
        1.0
    } else {
        (perceptual_roughness * perceptual_roughness).max(0.018)
    };
    let alpha2 = alpha * alpha;

    // Energy-conserving analytic spherical-lobe convolution:
    // n_eff = 1 / (1/n_base + alpha^2 / 2), scaled by (n_eff + 2)/(n_base + 2)
    let convolve = |cos_theta: f32, n_base: f32| -> f32 {
        let n_eff = if diffuse_only {
            1.15_f32.min(n_base)
        } else {
            1.0 / (1.0 / n_base.max(0.5) + alpha2 * 0.52)
        };
        let energy_norm = ((n_eff + 2.0) / (n_base + 2.0)).clamp(0.14, 1.0);
        cos_theta.max(0.0).powf(n_eff) * energy_norm
    };

    // Deep cool steel-slate indirect floor (prevents #000000 ink crush!)
    let mut col = profile.base_shell;

    // Overhead industrial fixture bay (+Y) with soft linear strip modulation on crisp mips
    let up = dir.y.max(0.0);
    let strip_sharp = if diffuse_only {
        1.0
    } else {
        let s = (1.0 - (dir.x.abs() * 2.6).min(1.0)).powf(1.0 + (1.0 - perceptual_roughness) * 3.0);
        0.55 + 0.65 * s
    };
    col += profile.zenith_color * convolve(up, profile.zenith_sharpness) * strip_sharp;

    // Floor / subterranean reactor bounce (-Y)
    let down = (-dir.y).max(0.0);
    col += profile.floor_bounce * convolve(down, profile.floor_sharpness);

    // 4 directional zone bounce lobes
    for lobe in &profile.lobes {
        let cos_t = dir.dot(lobe.dir).max(0.0);
        if cos_t > 0.0 {
            col += lobe.color * convolve(cos_t, lobe.sharpness);
        }
    }

    col
}

fn build_cubemap_pair(images: &mut Assets<Image>, profile: &ZoneIblProfile) -> (Handle<Image>, Handle<Image>) {
    // 1. Diffuse Lambertian irradiance cubemap (32x32, 1 mip)
    let diff_img = make_multimip_cubemap(32, 1, true, profile);

    // 2. Specular GGX-prefiltered cubemap (128x128 down to 1x1 = 8 mips, LayerMajor)
    let spec_img = make_multimip_cubemap(128, 8, false, profile);

    (images.add(diff_img), images.add(spec_img))
}

fn make_multimip_cubemap(
    base_size: u32,
    mip_count: u32,
    diffuse_only: bool,
    profile: &ZoneIblProfile,
) -> Image {
    // Calculate exact byte size across 6 faces × all mips (Rgba16Float = 8 bytes/texel)
    let mut per_face_texels = 0usize;
    for m in 0..mip_count {
        let s = (base_size >> m).max(1) as usize;
        per_face_texels += s * s;
    }
    let mut bytes = Vec::with_capacity(per_face_texels * 6 * 8);

    // CRITICAL VERIFIED LAYOUT: `wgpu::util::TextureDataOrder::default()` is `LayerMajor`:
    //   Face0[Mip0..MipN] | Face1[Mip0..MipN] | ... | Face5[Mip0..MipN]
    let max_mip_f = (mip_count.saturating_sub(1)).max(1) as f32;
    for face in 0..6u32 {
        for mip in 0..mip_count {
            let size = (base_size >> mip).max(1);
            let inv = 1.0 / size as f32;
            let perceptual_roughness = if mip_count <= 1 {
                1.0
            } else {
                mip as f32 / max_mip_f
            };
            for y in 0..size {
                let v = (y as f32 + 0.5) * inv * 2.0 - 1.0;
                for x in 0..size {
                    let u = (x as f32 + 0.5) * inv * 2.0 - 1.0;
                    let dir = cubemap_dir(face, u, v);
                    let rgb = eval_profile(profile, dir, perceptual_roughness, diffuse_only);
                    for ch in [rgb.x, rgb.y, rgb.z, 1.0] {
                        bytes.extend_from_slice(&f32_to_f16_bits(ch).to_le_bytes());
                    }
                }
            }
        }
    }

    // Construct directly instead of `Image::new` (which debug-asserts single-mip byte length!)
    let mut img = Image {
        data: bytes,
        ..default()
    };
    img.texture_descriptor.size = Extent3d {
        width: base_size,
        height: base_size,
        depth_or_array_layers: 6,
    };
    img.texture_descriptor.mip_level_count = mip_count;
    img.texture_descriptor.dimension = TextureDimension::D2;
    img.texture_descriptor.format = TextureFormat::Rgba16Float;
    img.asset_usage = RenderAssetUsages::RENDER_WORLD;
    img.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        label: Some("lazarus_ibl_trilinear_sampler".into()),
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        address_mode_u: ImageAddressMode::ClampToEdge,
        address_mode_v: ImageAddressMode::ClampToEdge,
        address_mode_w: ImageAddressMode::ClampToEdge,
        ..default()
    });
    img.texture_view_descriptor = Some(TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        mip_level_count: Some(mip_count),
        ..default()
    });
    img
}

pub fn build_facility_ibl_library(images: &mut Assets<Image>) -> IblLibrary {
    // 1. Global underground bunker baseline (cool desaturated steel-slate floor + neutral mercury overhead)
    let global_prof = ZoneIblProfile {
        base_shell: Vec3::new(0.115, 0.148, 0.195),
        zenith_color: Vec3::new(0.95, 1.12, 1.32),
        zenith_sharpness: 6.5,
        floor_bounce: Vec3::new(0.10, 0.24, 0.34),
        floor_sharpness: 1.8,
        lobes: [
            IblLobe {
                dir: Vec3::new(-0.65, 0.45, 0.60).normalize(),
                color: Vec3::new(0.92, 0.64, 0.36),
                sharpness: 9.0,
            },
            IblLobe {
                dir: Vec3::new(0.68, 0.40, -0.55).normalize(),
                color: Vec3::new(0.58, 0.78, 0.96),
                sharpness: 8.5,
            },
            IblLobe {
                dir: Vec3::new(0.0, 0.22, -0.97).normalize(),
                color: Vec3::new(0.42, 0.26, 0.78),
                sharpness: 10.0,
            },
            IblLobe {
                dir: Vec3::new(0.0, -0.35, 0.92).normalize(),
                color: Vec3::new(0.26, 0.32, 0.40),
                sharpness: 3.0,
            },
        ],
    };

    // 2. Courtyard & West Armory: Warm 3200K sodium industrial bounce + cool quarry slate shadow fill
    let courtyard_prof = ZoneIblProfile {
        base_shell: Vec3::new(0.125, 0.145, 0.180),
        zenith_color: Vec3::new(1.28, 0.96, 0.64),
        zenith_sharpness: 5.5,
        floor_bounce: Vec3::new(0.18, 0.19, 0.22),
        floor_sharpness: 1.6,
        lobes: [
            IblLobe {
                dir: Vec3::new(-0.72, 0.52, 0.45).normalize(),
                color: Vec3::new(1.35, 0.82, 0.42),
                sharpness: 8.0,
            },
            IblLobe {
                dir: Vec3::new(0.70, 0.48, 0.52).normalize(),
                color: Vec3::new(0.68, 0.84, 0.98),
                sharpness: 8.5,
            },
            IblLobe {
                dir: Vec3::new(0.0, 0.32, -0.94).normalize(),
                color: Vec3::new(0.42, 0.66, 0.92),
                sharpness: 6.0,
            },
            IblLobe {
                dir: Vec3::new(0.0, 0.18, 0.98).normalize(),
                color: Vec3::new(0.45, 0.38, 0.32),
                sharpness: 4.0,
            },
        ],
    };

    // 3. Central 3-Story Atrium & Cross-Bridge: Cold 6500K mercury zenith + deep Cerenkov cyan pit glow
    let atrium_prof = ZoneIblProfile {
        base_shell: Vec3::new(0.112, 0.152, 0.205),
        zenith_color: Vec3::new(0.92, 1.15, 1.42),
        zenith_sharpness: 7.5,
        floor_bounce: Vec3::new(0.08, 0.46, 0.68),
        floor_sharpness: 2.4,
        lobes: [
            IblLobe {
                dir: Vec3::new(0.0, 0.28, -0.96).normalize(),
                color: Vec3::new(0.52, 0.32, 0.92),
                sharpness: 10.5,
            },
            IblLobe {
                dir: Vec3::new(0.0, 0.25, 0.96).normalize(),
                color: Vec3::new(0.88, 0.66, 0.42),
                sharpness: 7.0,
            },
            IblLobe {
                dir: Vec3::new(-0.82, 0.32, 0.0).normalize(),
                color: Vec3::new(0.55, 0.72, 0.88),
                sharpness: 5.0,
            },
            IblLobe {
                dir: Vec3::new(0.82, 0.32, 0.0).normalize(),
                color: Vec3::new(0.48, 0.76, 0.84),
                sharpness: 5.0,
            },
        ],
    };

    // 4. Upper Command Overlook & Pack-a-Punch Mk.II: Crisp mercury overhead + focused 380nm amethyst north glow
    let overlook_prof = ZoneIblProfile {
        base_shell: Vec3::new(0.120, 0.145, 0.200),
        zenith_color: Vec3::new(0.86, 1.02, 1.28),
        zenith_sharpness: 6.5,
        floor_bounce: Vec3::new(0.12, 0.26, 0.38),
        floor_sharpness: 1.8,
        lobes: [
            IblLobe {
                dir: Vec3::new(0.0, 0.24, -0.97).normalize(),
                color: Vec3::new(0.78, 0.42, 1.38),
                sharpness: 11.0,
            },
            IblLobe {
                dir: Vec3::new(-0.76, 0.36, -0.52).normalize(),
                color: Vec3::new(0.64, 0.80, 0.98),
                sharpness: 7.5,
            },
            IblLobe {
                dir: Vec3::new(0.76, 0.36, -0.52).normalize(),
                color: Vec3::new(0.64, 0.80, 0.98),
                sharpness: 7.5,
            },
            IblLobe {
                dir: Vec3::new(0.0, -0.25, 0.96).normalize(),
                color: Vec3::new(0.28, 0.56, 0.78),
                sharpness: 4.0,
            },
        ],
    };

    // 5. Sub-Level Reactor Vault / Warden Boss Pit: Cerenkov cyan balanced against molten crimson-amber furnace
    let vault_prof = ZoneIblProfile {
        base_shell: Vec3::new(0.105, 0.148, 0.190),
        zenith_color: Vec3::new(0.64, 0.86, 1.08),
        zenith_sharpness: 5.0,
        floor_bounce: Vec3::new(0.14, 0.28, 0.36),
        floor_sharpness: 1.8,
        lobes: [
            IblLobe {
                dir: Vec3::new(0.0, 0.08, 0.99).normalize(),
                color: Vec3::new(0.14, 0.86, 1.18),
                sharpness: 6.5,
            },
            IblLobe {
                dir: Vec3::new(0.0, 0.12, -0.99).normalize(),
                color: Vec3::new(1.12, 0.38, 0.18),
                sharpness: 7.5,
            },
            IblLobe {
                dir: Vec3::new(-0.88, 0.28, 0.20).normalize(),
                color: Vec3::new(0.32, 0.68, 0.88),
                sharpness: 5.5,
            },
            IblLobe {
                dir: Vec3::new(0.88, 0.28, 0.20).normalize(),
                color: Vec3::new(0.32, 0.68, 0.88),
                sharpness: 5.5,
            },
        ],
    };

    IblLibrary {
        global: build_cubemap_pair(images, &global_prof),
        courtyard_armory: build_cubemap_pair(images, &courtyard_prof),
        central_atrium: build_cubemap_pair(images, &atrium_prof),
        upper_overlook: build_cubemap_pair(images, &overlook_prof),
        sublevel_vault: build_cubemap_pair(images, &vault_prof),
    }
}
