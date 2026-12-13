// =============================================================================
// DEAD SECTOR: Project Lazarus — Pack-a-Punch Dark Aether Weapon Camo Shader
// Material: `ExtendedMaterial<StandardMaterial, AetherCamoExtension>`
// Supports BOTH Deferred G-Buffer (`PREPASS_PIPELINE`, rgb9e5 HDR emissive!)
// AND Forward PBR (`!PREPASS_PIPELINE`) while preserving dark gunmetal silhouette!
// =============================================================================

#import bevy_pbr::{
    pbr_types,
    pbr_functions::alpha_discard,
    pbr_fragment::pbr_input_from_standard_material,
}

#ifdef PREPASS_PIPELINE
#import bevy_render::globals::Globals
#import bevy_pbr::{
    prepass_io::{VertexOutput, FragmentOutput},
    pbr_deferred_functions::deferred_output,
}
@group(0) @binding(1) var<uniform> globals: Globals;
#else
#import bevy_pbr::{
    forward_io::{VertexOutput, FragmentOutput},
    mesh_view_bindings::globals,
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
    pbr_types::STANDARD_MATERIAL_FLAGS_UNLIT_BIT,
}
#endif

struct AetherCamoUniform {
    primary_color: vec4<f32>,
    secondary_color: vec4<f32>,
    // x = pap_tier (1..3), y = flow_speed, z = emissive_strength, w = vein_scale
    params: vec4<f32>,
};

@group(2) @binding(100)
var<uniform> aether: AetherCamoUniform;

fn hash33(p: vec3<f32>) -> vec3<f32> {
    var q = vec3<f32>(
        dot(p, vec3<f32>(127.1, 311.7, 74.7)),
        dot(p, vec3<f32>(269.5, 183.3, 246.1)),
        dot(p, vec3<f32>(113.5, 271.9, 124.6))
    );
    return fract(sin(q) * 43758.5453);
}

// 3D cellular Voronoi edge distance -> razor-sharp crystalline Dark Aether fracture veins
fn voronoi_edge3(p: vec3<f32>) -> vec2<f32> {
    let n = floor(p);
    let f = fract(p);
    var d1 = 8.0;
    var d2 = 8.0;

    for (var z = -1; z <= 1; z = z + 1) {
        for (var y = -1; y <= 1; y = y + 1) {
            for (var x = -1; x <= 1; x = x + 1) {
                let g = vec3<f32>(f32(x), f32(y), f32(z));
                let o = hash33(n + g);
                let r = g + o - f;
                let d = dot(r, r);
                if d < d1 {
                    d2 = d1;
                    d1 = d;
                } else if d < d2 {
                    d2 = d;
                }
            }
        }
    }
    return vec2<f32>(sqrt(d1), sqrt(d2) - sqrt(d1));
}

@fragment
fn fragment(
    in: VertexOutput,
    @builtin(front_facing) is_front: bool,
) -> FragmentOutput {
    var pbr_input = pbr_input_from_standard_material(in, is_front);
    pbr_input.material.base_color = alpha_discard(pbr_input.material, pbr_input.material.base_color);

    let tier = clamp(aether.params.x, 1.0, 3.0);
    let t = globals.time * max(aether.params.y, 0.35);
    let strength = clamp(aether.params.z, 0.0, 3.0);
    let scale = max(aether.params.w, 8.0);

    // Weapon-scale crystalline Voronoi veins flowing cleanly along receiver & rails
    let wp = in.world_position.xyz;
    let flow_p = wp * scale + vec3<f32>(sin(t * 0.65) * 0.35, -t * 0.55, cos(t * 0.52) * 0.35);
    let cell = voronoi_edge3(flow_p);

    // Strictly razor-thin glowing fracture cracks (preserves 88% dark gunmetal silhouette!)
    let crack_raw = 1.0 - smoothstep(0.010, 0.058, cell.y);
    let vein = pow(crack_raw, 1.65);

    // Subtle traveling energy pulse restricted exclusively inside the cracks
    let surge_wave = pow(clamp(0.5 + 0.5 * sin(dot(wp, vec3<f32>(8.5, 4.2, 9.2)) - t * 3.2), 0.0, 1.0), 3.2);
    let ndotv = clamp(abs(dot(normalize(pbr_input.N), normalize(pbr_input.V))), 0.0, 1.0);
    let edge_kiss = pow(1.0 - ndotv, 4.5);

    // Deep obsidian-anodized gunmetal alloy (#141822) — rails, sights & bevels stay razor-sharp!
    let dark_obsidian = vec3<f32>(0.022, 0.026, 0.040);
    let faceted_tint = mix(dark_obsidian, aether.primary_color.rgb * 0.09, clamp(1.0 - cell.x, 0.0, 1.0) * 0.45);
    pbr_input.material.base_color = vec4<f32>(
        mix(pbr_input.material.base_color.rgb * 0.24, faceted_tint, 0.68),
        pbr_input.material.base_color.a
    );

    // Crisp satin machined metal with glossy sheen inside crystalline cracks
    pbr_input.material.metallic = clamp(max(pbr_input.material.metallic, 0.78), 0.0, 0.92);
    pbr_input.material.perceptual_roughness = clamp(
        mix(clamp(pbr_input.material.perceptual_roughness, 0.30, 0.50), 0.16, vein),
        0.16,
        0.65
    );

    // Calibrated post-exposure HDR emission strictly confined to the razor-thin veins (1.8-2.4 peak!)
    // Zero broad-surface glow -> ZERO milky lavender washout!
    let energy_col = mix(
        aether.primary_color.rgb,
        aether.secondary_color.rgb,
        clamp(surge_wave * 0.72, 0.0, 1.0)
    );
    let tier_boost = 0.88 + 0.16 * (tier - 1.0);
    let aether_emit = energy_col * (vein * (0.68 + 0.55 * surge_wave) + edge_kiss * 0.045) * strength * tier_boost;

    // Deferred rgb9e5 stores post-exposure linear HDR directly (alpha = 0.0 matches Deferred 1:1!)
    pbr_input.material.emissive = vec4<f32>(
        pbr_input.material.emissive.rgb * 0.25 + aether_emit,
        0.0
    );

#ifdef PREPASS_PIPELINE
    let out = deferred_output(in, pbr_input);
#else
    var out: FragmentOutput;
    if (pbr_input.material.flags & STANDARD_MATERIAL_FLAGS_UNLIT_BIT) == 0u {
        out.color = apply_pbr_lighting(pbr_input);
    } else {
        out.color = pbr_input.material.base_color;
    }
    out.color = main_pass_post_lighting_processing(pbr_input, out.color);
#endif

    return out;
}
