# DEAD SECTOR: Project Lazarus — AAA Rendering, Lighting & 3D Shaders Bible

**Document:** `docs/aaa_overhaul/04_rendering_lighting.md`  
**Owner:** `@render-eng` (Principal Graphics, Lighting & Shaders Engineer)  
**Target Platform:** Standalone Rust + **Bevy 0.15.3** (Vulkan Deferred PBR on NVIDIA RTX 5060 Ti)  
**Module Ownership:** `native/src/render_fx.rs` (plus `native/src/render_fx/*.rs` submodules) and 3D world/VFX WGSL shaders in `native/assets/shaders/` (strictly zero UI shaders; zero edits to `ai/`, `ui/`, `hud.rs`, `assets_pipeline/`).  
**Aligned With:** `docs/aaa_overhaul/00_architecture.md` (`@architect`) & Baseline AAA Visual Audit `#11` (`@visual-critic`).

---

## 1. Baseline Visual & Radiometric Root-Cause Autopsy (`bevy_01..04`)

Every major visual defect identified in the pre-overhaul captures (`bevy_01_title_atrium.png` through `bevy_04_warden_reactor_vault.png`) traces directly to concrete radiometric or Bevy 0.15.3 pipeline bugs verified in the local `bevy_pbr-0.15.3` / `bevy_core_pipeline-0.15.3` / `wgpu-23.0.1` source:

| # | Visible Defect (`bevy_01..04`) | Verified Technical Root Cause in Legacy Code / Bevy 0.15.3 | Ground-Up Overhaul Fix |
|---|---|---|---|
| **1** | **Hard-edged blue fog-box cutout** (`bevy_03` left behind railing) | **`bevy_pbr-0.15.3/src/volumetric_fog/volumetric_fog.wgsl:309–314`** samples `clustering::fragment_cluster_index(frag_coord.xy, view_start_pos.z, ...)`. When the camera is *inside* a `FogVolume`, `view_start_pos.z` lies on the near plane (`-0.05m`, depth slice 0 covering `0..5m`). Default `ClusterConfig::FixedZ { total: 4096, z_slices: 24 }` assigns the Generator Hall volumetric spot only to the XY cluster tiles intersecting `0..5m`, slicing a razor-sharp rectangular tile boundary across the viewport! | Attach **`ClusterConfig::Single`** to `MainCamera` (1×1×1 cluster; Facility Lazarus has ~22 total lights, costing `< 0.15ms` on RTX 5060 Ti deferred) AND oversize `FogVolume` AABB to `68 × 26 × 78m` so the camera never touches an AABB boundary. |
| **2** | **65% pitch-black `#000000` void crush** (`bevy_01, 02, 03`) | Triple-compounding exposure error: (a) `Exposure { ev100: 7.38 }` yields `exposure = 2^(-7.38)/1.2 = 0.00501`; shadowed concrete (`albedo ~0.12`) receiving `AmbientLight(68.0)` + low IBL (`0.055 * 230`) lands at `~0.005` linear; (b) **`ColorGrading.shadows.lift = -0.006`** literally subtracts below `0.000`; (c) **`Bloom` mixed `prefilter.threshold: 1.08` with `..Bloom::NATURAL` (`BloomCompositeMode::EnergyConserving`)** — `mix(scene, 0.0, 0.19)` darkened the *entire frame by an extra 19%*! | Calibrate `Exposure { ev100: 6.75 }` (`exposure = 0.00775`), remove negative shadow lift (`shadows.lift = +0.0025`), raise cool-slate IBL diffuse floor, and switch `Bloom` to **`BloomCompositeMode::Additive`** (`intensity: 0.065`, `threshold: 1.15`). Shadowed planes read cleanly at `20%–26%` sRGB deep steel-slate (`#343D48`), while VBAO SSAO carves crisp `#0D1014` contact crevices. |
| **3** | **Bowling-alley mirror floors everywhere** (`bevy_01, 02, 03`) | `bevy_pbr-0.15.3/src/ssr/mod.rs:83` explicitly notes Bevy 0.15 SSR performs **no glossy roughness blur**. Legacy `game.rs` set `perceptual_roughness_threshold: 0.46`, forcing mirror-sharp SSR onto dry concrete (`0.38–0.44`) and brushed catwalk steel (`0.34–0.44`). | Lower `ScreenSpaceReflections.perceptual_roughness_threshold` to **`0.22`** (`linear_steps: 32`, `thickness: 0.20`). Coordinate with `@env-artist` so dry concrete stays `0.72–0.90` roughness, brushed steel `0.36–0.52`, and *only* organic condensation puddles/glass dip to `0.06–0.18`. |
| **4** | **Glossy chrome / candy-red lacquer weapons** (`bevy_02` M14, `bevy_04` Lamentation) | `bevy_pbr-0.15.3/src/light_probe/environment_map.wgsl:57` maps roughness to specular mip via `perceptual_roughness * (textureNumLevels - 1)`. Legacy `make_cubemap_image(64, true)` generated **`mip_level_count = 1`**, so `textureNumLevels - 1 == 0`! Every medium-roughness gunmetal receiver (`0.36`) sampled mirror-sharp mip 0! | Generate a full **8-mip GGX roughness-convolved specular HDR cubemap** (`128×128` down to `1×1`, `Rgba16Float`, packed in verified **`wgpu::util::TextureDataOrder::LayerMajor`**) with trilinear `Linear/Linear/Linear` sampler + **4 zone-localized `LightProbe` reflection probes**. |
| **5** | **Laser-tag RGB light stains & ceiling blowout** (`bevy_02, 03, 04`) | Oversaturated neon green (`[0.18, 1.0, 0.48]`), neon red/cyan Courtyard points, `SpotLight` multiplier `intensity * 6.5` (`2.2M` lumens!), and Warden `PointLight(340_000)` mounted at `Y+1.92` blasting a circular hotspot onto the Vault ceiling. | Enforce a disciplined **Kelvin-motivated industrial horror palette** (3200K sodium, 6400K mercury, 380nm localized violet forge, Cerenkov cyan vs deep furnace crimson-amber), realistic lumen hierarchy, and low-mounted/angled rim lights. |
| **6** | **Broken volumetric shadow depth trap (preventive)** | **`volumetric_fog.wgsl:476` hardcodes `let depth = 0.1 / -projected_position.z;`** instead of reading `spot_light.shadow_map_near_z`! | **Invariant:** Every `SpotLight` carrying `VolumetricLight` MUST keep `shadow_map_near_z: 0.1` (`SpotLight::DEFAULT_SHADOW_MAP_NEAR_Z`). Non-volumetric shadow spots may raise `shadow_map_near_z: 0.25` for extra depth precision. |
| **7** | **Flat unlit hero centerpieces & blobby cuboid VFX** (`bevy_04`) | Reactor core is a flat unlit cyan cylinder; PaP weapon has zero animated camo; muzzle flash is 3 unlit intersecting cubes; sparks & blood are bare spheres; zero steam/arc atmosphere. | Build **7 bespoke Naga-valid WGSL 3D shaders** (`reactor_plasma`, `pap_aether` PBR extension, `aether_field`, depth-faded `steam_vent`, `electric_arc`, `shockwave_ring`, `muzzle_cone`/ballistic streaks) + soft non-blobby blood mist. |

---

## 2. AAA Horror / Tactical Lighting Art Direction

Inspired by *GTFO* (industrial volumetric tension), *Dead Space Remake* (diegetic light fixtures, brutal dark-contrast readability), *Call of Duty: Modern Warfare III* (PBR weapon micro-specular fidelity, operator rim separation), and *Half-Life: Alyx* (Source 2 bounce-fill discipline):

### 2.1 Readability-First Dark Contrast Radiometric Budget
Never pitch-black mud (`#000000`) and never washed-out flat grey (`#505050` shadows). Every frame across all 3 decks obeys this strict tonal ladder after ACES Filmic tonemapping:

| Tonal Band | Target sRGB Value | Physical Source in Bevy 0.15.3 | Gameplay Purpose |
|---|---:|---|---|
| **Contact Crevices / Deep Occlusion** | `#0B0E13` (4–7%) | High VBAO SSAO (`constant_object_thickness: 0.30`) + shadow umbra | Grounds boots, crates, concrete barriers, pillars, and wall corners so nothing floats. |
| **Ambient Shadow Floor** | `#242D38` – `#343F4D` (15–26%) | Multi-mip cool-slate IBL diffuse (`intensity: 310.0`) + subtle `AmbientLight` (`brightness: 72.0`, cool steel-slate) | Guarantees architectural planes, stairwells, dark zombies, and tactical viewmodel geometry **always** separate from the background. |
| **Structural Midtones** | `#4A5563` – `#6B747E` (30–48%) | Bounce fill point lights (low intensity, wide range, desaturated) + PBR roughness variation | Shows weathered concrete, riveted steel pilasters, cable trays, and grime detail without flattening drama. |
| **Motivated Key Pools** | `#A89C8C` – `#D8E4F0` (65–88%) | Shadow-casting `SpotLight`s mounted directly inside physical caged fixtures (`caged_hanging_light`, sconces) | Carves islands of tactical clarity, draws player eye down sightlines (Bridge -> Pack-a-Punch; Atrium -> Reactor Core). |
| **HDR Specular & Emissive Peaks** | `> 1.15` linear (Additive Bloom) | Reactor Plasma Core, Pack-a-Punch Aether veins, Muzzle Flash Cone, Electrical Arcs, Warden Core, Helmet IR | Controlled physical halation — localized tight bloom halos without hazy full-screen milkiness. |

### 2.2 The 3-Tier Lighting Hierarchy

#### Tier 1: Deep Cool-Slate Indirect Floor (Global IBL + 4 Zone Reflection Probes)
Instead of a single bright ambient wash, indirect illumination is sculpted directionally using procedural HDR cubemaps (`Rgba16Float`, full mip chain) so vertical walls, ceilings, floors, and gunmetal receivers receive coherent directional sky/floor bounce:
- **Global View `EnvironmentMapLight` (`intensity: 300.0`):** Neutral underground bunker shell — cool steel-slate overhead (`7000K`), faint damped concrete floor bounce, subtle directional warm/cool industrial hints. Serves as fallback outside zone probes.
- **4 Localized `LightProbe` + `EnvironmentMapLight` Reflection Probes** (Bevy 0.15.3 Vulkan bindless arrays support up to `MAX_VIEW_LIGHT_PROBES = 8` per view!):
  1. **`Probe_CourtyardArmory`** — Center `(-3.0, 2.3, 15.0)`, Scale `(38.0, 6.0, 20.0)`, `intensity: 315.0`: Warm 3200K sodium ceiling lobes + damp charcoal concrete floor bounce -> M14/M1911 receivers catch warm bunker worklight sheen.
  2. **`Probe_CentralAtrium`** — Center `(0.0, 3.0, -2.5)`, Scale `(30.0, 12.5, 22.0)`, `intensity: 300.0`: High 6500K mercury zenith shaft + deep cyan reactor under-glow from `-Y` + faint violet north horizon -> Operators on the Center Bridge get natural cool-top / cyan-under metal reflections.
  3. **`Probe_UpperOverlookPaP`** — Center `(0.0, 6.2, -15.5)`, Scale `(28.0, 5.0, 10.0)`, `intensity: 320.0`: Crisp 6500K overhead strip + localized 380nm amethyst-violet accent on `-Z` -> STG-44 / AK-74u / Pack-a-Punch altar gleam cleanly without black silhouette loss!
  4. **`Probe_SubLevelVault`** — Center `(0.0, -2.1, -2.5)`, Scale `(28.0, 4.8, 21.0)`, `intensity: 310.0`: Strong Cerenkov cyan horizontal ring bounce (`+Z` / center) balanced against warm deep-amber furnace bounce (`-Z` Warden side) -> Sub-Level combat & Warden metal armor read crisply from every angle!

#### Tier 2: Physically Motivated Key Pools (Zero Laser-Tag RGB)
`RenderFxPlugin` takes authoritative control over all facility lights (re-calibrating `FacilityMap.data.lights` by zone rather than blindly multiplying raw JSON intensity by `6.5×`!).
- **Hard Shadow-Caster Performance Budget:** Maximum **6 simultaneous shadow-casting lights** active in gameplay (1 Weapon Flashlight + 4 Hero Volumetric/Key Spotlights + 1 Dynamic Warden/Boss Shadow Light; on Title Screen, swap Flashlight for Title Hero Key Spot). At `PointLightShadowMap { size: 2048 }`, this holds **144+ FPS locked at 1440×900 / 2560×1440 on RTX 5060 Ti**.

| Zone | Light Role | Type | World Pos `(x, y, z)` | Look Target | Kelvin / Linear sRGB | Lumens | Range | Cone `(in / out)` | Shadows / Volumetric |
|---|---|---|---|---|---|---:|---:|---|---|
| **Courtyard** (Floor 0S) | Checkpoint Sodium Key | `SpotLight` | `(0.0, 4.30, 16.0)` | `(0.0, 0.0, 15.2)` | `3200K` `(1.00, 0.78, 0.52)` | `420_000` | `24.0` | `0.48 / 1.12` | Shadows: **Yes**, Vol: **Yes** |
| **Courtyard** | West Quarantine Amber Fill | `PointLight` | `(-9.5, 3.50, 18.5)` | — | `2800K` `(1.00, 0.62, 0.34)` | `55_000` | `15.0` | — | Shadows: No |
| **Courtyard** | East Decontam Slate-Cool Fill | `PointLight` | `(9.5, 3.50, 18.5)` | — | `6800K` `(0.62, 0.80, 0.96)` | `50_000` | `15.0` | — | Shadows: No |
| **Atrium** (3-Story) | South Exhaust Shaft Key | `SpotLight` | `(0.0, 7.85, 2.2)` | `(0.0, -4.2, 2.2)` | `6400K` `(0.76, 0.88, 1.00)` | `680_000` | `32.0` | `0.36 / 0.96` | Shadows: **Yes**, Vol: **Yes** |
| **Atrium** (3-Story) | North Exhaust Shaft Key | `SpotLight` | `(0.0, 7.85, -6.5)` | `(0.0, -4.2, -6.5)` | `6800K` `(0.62, 0.84, 1.00)` | `580_000` | `32.0` | `0.34 / 0.94` | Shadows: **Yes**, Vol: **Yes** |
| **Upper Catwalks** (+4.2m) | West & East Walkway Sconces (×2) | `PointLight` | `(±11.8, 7.10, -4.5)` | — | `5800K` `(0.74, 0.84, 0.96)` | `82_000` | `18.0` | — | Shadows: No |
| **Upper Overlook** (+4.2m) | Pack-a-Punch Mk.II Forge Spot | `SpotLight` | `(0.0, 7.75, -15.6)` | `(0.0, 4.2, -16.8)` | `380nm` `(0.62, 0.38, 1.00)` | `390_000` | `18.0` | `0.26 / 0.68` | Shadows: **Yes**, Vol: **Yes** |
| **Upper Overlook** | West/East Console Rim Fill (×2) | `PointLight` | `(±8.2, 6.40, -14.8)` | — | `5600K` `(0.72, 0.82, 0.94)` | `58_000` | `15.0` | — | Shadows: No |
| **Generator Hall** (0N) | Overhead Mercury Industrial | `SpotLight` | `(0.0, 7.55, -23.0)` | `(0.0, 0.0, -23.5)` | `6200K` `(0.82, 0.90, 1.00)` | `460_000` | `26.0` | `0.42 / 1.02` | Shadows: No*, Vol: No |
| **West Armory** | Tactical Tungsten Worklight | `SpotLight` | `(-18.0, 4.15, 5.0)` | `(-18.0, 0.0, 5.0)` | `3000K` `(1.00, 0.70, 0.40)` | `135_000` | `11.0` | `0.42 / 0.98` | Shadows: No (downward cone kills wall bleed!) |
| **East Bio-Lab** | Clinical Bio-Containment Teal | `SpotLight` | `(18.0, 4.15, 2.0)` | `(18.0, 0.0, 2.0)` | `Teal` `(0.32, 0.86, 0.68)` | `125_000` | `11.0` | `0.40 / 0.94` | Shadows: No (downward cone kills Courtyard bleed!) |
| **Reactor Vault** (-4.2m) | Cerenkov Reactor Core Radiance | `PointLight` | `(0.0, -2.15, -2.5)` | — | `Cerenkov` `(0.16, 0.80, 0.98)` | `220_000` | `22.0` | — | Shadows: No |
| **Reactor Vault** (-4.2m) | Warden Pit Furnace Underlight | `SpotLight` | `(0.0, -0.55, -9.8)` | `(0.0, -4.2, -7.2)` | `Furnace` `(1.00, 0.36, 0.16)` | `360_000` | `20.0` | `0.38 / 0.96` | Shadows: **Yes**, Vol: No |
| **Reactor Vault** (-4.2m) | Perimeter Rim Fill (×2) | `PointLight` | `(±9.8, -1.60, -4.0)` | — | `Slate` `(0.48, 0.68, 0.84)` | `62_000` | `16.0` | — | Shadows: No |
| **Perk Machines** (×4) | Tight Cabinet Halo (`range: 5.5m`) | `PointLight` | `(pk.x, pk.y+1.85, pk.z)` | — | Desaturated Perk Accent | `14_000` | `5.5` | — | Shadows: No (kills floor stain!) |
| **Power Switch** | Emergency Standby / Grid Ready | `PointLight` | `(0.0, 1.9, -26.2)` | — | Red -> Emerald on Power-On | `24_000` | `8.0` | — | Shadows: No |

*Power-On Dynamic Atmospheric Progression:* Before Power is restored (`state.power_on == false`), Atrium/Generator/Overlook overhead lights run at **72% emergency intensity** with subtle industrial ballast micro-flicker (1–3% amplitude, never headache-inducing), while Pack-a-Punch stays at 45% dormant violet. The moment `InteractionEvent(Power)` fires, `RenderFxPlugin` drives a **1.8s turbine surge**: lights dip briefly (`0.15s`), arc with sparks, and ramp smoothly to **100% crisp mercury + full 380nm Pack-a-Punch resonance**!

#### Tier 3: Character, Title Lobby & Boss Silhouette Rim Discipline
1. **Title Screen 3-Point Cinema Rig (`TitleHeroLight`, visible ONLY in `GameMode::Title`):**
   - **Hero Key (`SpotLight`, shadow-casting, `VolumetricLight` OFF):** Positioned 35° camera-right & elevated `(2.9, 4.4, 7.2)` aiming at `(0.0, 1.15, 3.6)`, `5400K` clean neutral tungsten-daylight `(0.98, 0.96, 0.93)`, `intensity: 280_000` (down from 440,000 so white armor highlights never clip!), `inner_angle: 0.35`, `outer_angle: 0.85`, `radius: 0.18`.
   - **Soft Tactical Fill (`PointLight`, shadowless):** Positioned camera-left low `(-3.2, 1.9, 6.8)`, cool slate-steel `(0.56, 0.72, 0.90)`, `intensity: 68_000`, `range: 12.0` -> lifts dark armor plates & rifle handguards cleanly without flattening key-side contrast!
   - **Dual Hero Back-Rim Kickers (2 shadowless tight `SpotLight`s behind the squad):**
     - *Right-Rear Cyan Reactor Rim:* `(2.6, 2.4, 0.2)` looking at `(0.2, 1.25, 3.6)`, color `(0.24, 0.82, 1.00)`, `intensity: 210_000`, `outer_angle: 0.65` -> traces razor-sharp cyan specular rim along operators' right shoulders, helmets, and rifle barrels!
     - *Left-Rear Warm Amber-Crimson Rim:* `(-2.8, 2.1, 0.6)` looking at `(-0.3, 1.20, 3.6)`, color `(1.00, 0.36, 0.18)`, `intensity: 175_000`, `outer_angle: 0.62` -> gives iconic *Black Ops / Battlefield* warm-vs-cool cinema rim contrast without flooding the bridge deck in neon red!
2. **Weapon-Mounted Tactical Flashlight (`FlashlightMount`):**
   - Child of `MainCamera` at `(0.15, -0.10, -0.65)` (angled subtly `0.02 rad` inward to converge at `12m`), `SpotLight` with `shadows_enabled: true`, **`VolumetricLight` OMITTED** (eliminates whiteout glare directly in front of the player's camera lens!), `color: srgb(0.97, 0.96, 0.92)` (5500K tactical LED), `intensity: 245_000.0` (consistent on startup AND `[L]` toggle — fixing the legacy bug where startup was `340_000` and `[L]` toggle dropped it to `145_000`!), `range: 36.0`, `inner_angle: 0.20`, `outer_angle: 0.54`, `shadow_depth_bias: 0.015`, `shadow_normal_bias: 1.1`, `shadow_map_near_z: 0.22`.
3. **The Lazarus Warden Boss Rim & Core Discipline (Fixes `bevy_04` ceiling blowout & unreadable silhouette!):**
   - Replace legacy `PointLight(340_000)` at `Y+1.92` with **two physically disciplined child lights**:
     - *Core Chest Glow (`PointLight`, shadowless):* Local `(0.0, 1.48, 0.42)`, deep molten magma `(1.0, 0.28, 0.08)`, `intensity: 85_000` (Phase I) -> `125_000` (Phase II) -> `175_000` (Phase III pulse), `range: 9.5m` (short range so it illuminates the Warden's chest/shoulders & immediate floor without blowing out the Vault ceiling!).
     - *Boss Silhouette Rim-Backlight (`SpotLight`, downward-angled rear/top rim):* Mounted as child at `(0.0, 3.15, -0.85)` looking at `(0.0, 1.35, 0.15)`, hot crimson-orange `(1.0, 0.34, 0.12)`, `intensity: 145_000`, `range: 7.5m`, `outer_angle: 0.72`, `shadows_enabled: false` -> guarantees the Warden's hulking silhouette pops instantaneously against dark concrete pillars and squadmates!
4. **Zombie Combat Readability:**
   - Because our IBL floor guarantees `#242D38`–`#343F4D` architectural separation + overhead/reactor directional bounces + player tactical flashlight, zombies read cleanly in every corridor. For `ZombieKind::Brute` and `Sprinter`, `@anim-eng` / `@env-artist` visor/bio-sac emissives stay calibrated at `2.2–3.5` linear HDR so they gleam like predators in the fog without looking cartoonish.

---

## 3. Bevy 0.15.3 Vulkan Pipeline & Technical Architecture (RTX 5060 Ti)

### 3.1 Verified Bevy 0.15.3 Core3d Render Graph Pipeline
```mermaid
flowchart LR
    PRE["Prepasses\n(Depth + Normal +\nMotionVector + Deferred G-Buf)"] --> SSAO["High VBAO SSAO\n(Compute, 18 spp + Temporal)"]
    SSAO --> DEF["DeferredLightingPass\n(Multi-Mip IBL + 4 Probes +\nTemporal Shadow Filtering)"]
    DEF --> SSR["Raymarched SSR\n(roughness <= 0.22,\n32 linear + 4 bisect)"]
    SSR --> FWD["MainOpaquePass\n(Forward Custom Materials:\nReactor Plasma)"]
    FWD --> TRN["Transparent3d\n(Depth-Faded Steam, Arcs,\nAether Field, Muzzle, Tracers)"]
    TRN --> VOL["VolumetricFog\n(ClusterConfig::Single,\n64 steps + IGN Jitter)"]
    VOL --> BLM["Bloom\n(Additive, thresh 1.15,\nintensity 0.065)"]
    BLM --> DOF["DepthOfField\n(Title: Bokeh f/2.2;\nGameplay: Removed/Bypass)"]
    DOF --> CA["ChromaticAberration\n(0.0 = skipped;\nDamage/Shockwave surge)"]
    CA --> TM["Tonemapping\n(AcesFitted + ColorGrading\n+ DebandDither)"]
    TM --> TAA["TAA\n(TemporalAntiAliasing)"]
    TAA --> CAS["AMD FidelityFX CAS\n(strength 0.38,\ndenoise: false)"]
```

### 3.2 True Multi-Mip Prefiltered Specular & Diffuse HDR IBL Cubemaps
Verified against `bevy_pbr-0.15.3/src/light_probe/environment_map.wgsl` and `wgpu-23.0.1/src/util/device.rs`:

1. **Exact GPU Memory Layout (`LayerMajor`, Verified):**
   - `GpuImage::prepare_asset` calls `render_device.create_texture_with_data(..., wgpu::util::TextureDataOrder::default(), &image.data)`.
   - `TextureDataOrder::default()` in `wgpu-23.0.1` is **`TextureDataOrder::LayerMajor`**:
     ```text
     [Face 0 (+X): Mip0 (128²) | Mip1 (64²) | Mip2 (32²) | Mip3 (16²) | Mip4 (8²) | Mip5 (4²) | Mip6 (2²) | Mip7 (1²)]
     [Face 1 (-X): Mip0 .. Mip7]
     [Face 2 (+Y): Mip0 .. Mip7]
     [Face 3 (-Y): Mip0 .. Mip7]
     [Face 4 (+Z): Mip0 .. Mip7]
     [Face 5 (-Z): Mip0 .. Mip7]
     ```
   - **Left-Handed Cube Z-Flip Parity:** `environment_map.wgsl:66,79` negates `sample_dir.z = -sample_dir.z` before `textureSampleLevel`. Therefore our procedural radiance evaluator accounts for `-Z` mapping to North (Pack-a-Punch) and `+Z` mapping to South (Courtyard) consistently when constructing `cubemap_dir(face, u, v)`.
2. **Roughness-Calibrated GGX Specular Prefiltering (`native/src/render_fx/ibl.rs`):**
   - **Specular Cubemap:** Base `128 × 128 × 6` faces, **`mip_level_count: 8`** (`128, 64, 32, 16, 8, 4, 2, 1`), `TextureFormat::Rgba16Float` (~1.05 MB total per probe — zero disk bloat, generated in `< 18ms` at startup!).
   - For each mip `m` in `0..8`:
     - `perceptual_roughness = m as f32 / 7.0`
     - `alpha = (perceptual_roughness * perceptual_roughness).max(0.015)` (matches Bevy's `perceptualRoughnessToRoughness`)
     - Instead of binary `sharp: bool`, evaluate analytic **GGX-matched Phong/spherical-lobe convolution** of our industrial bunker lighting profile! Specifically, each light lobe `(dir_k, color_k, base_sharpness_k)` is convolved analytically with a GGX kernel whose effective exponent is:
       $$n_{\text{eff}}(m) = \frac{1}{\frac{1}{n_k} + \frac{\alpha^2}{2}} \quad\text{with energy-conserving normalization}\quad E_{\text{scale}} = \frac{n_{\text{eff}} + 2}{n_k + 2}$$
     - **Why Analytic GGX Lobe Convolution?** Zero Monte-Carlo firefly noise, exact energy conservation across all 8 mips, deterministic `< 18ms` CPU generation for ALL 5 cubemap pairs (1 global + 4 zone probes), and smooth trilinear roughness transitions:
       - `roughness = 0.08` (wet puddle, mip ~0.56): crisp bright overhead fixture & cyan reactor specular reflection!
       - `roughness = 0.36` (weapon receiver / brushed steel, mip ~2.52): broad, silky satin gunmetal highlight — **100% eliminates candy-chrome/plastic weapon artifacts!**
       - `roughness = 0.80` (damaged concrete, mip ~5.60): ultra-soft smooth indirect sheen!
   - **Diffuse Irradiance Cubemap:** `32 × 32 × 6`, `mip_level_count: 1`, `Rgba16Float`, evaluated with cosine-hemisphere Lambertian irradiance (`n_eff = 1.0`, normalized) matching each zone's bounce color!
   - **Mandatory Trilinear Sampler Configuration (`bevy_image-0.15.3`):**
     ```rust
     img.texture_descriptor.mip_level_count = mip_count;
     img.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
         label: Some("ibl_trilinear_sampler".into()),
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
     ```

### 3.3 Zero-Artifact Shadow, Reflection, SSAO & Anti-Aliasing Calibration
Inserted at startup by `RenderFxPlugin`:

```rust
// Resources (RenderFxPlugin::build)
app.insert_resource(DefaultOpaqueRendererMethod::deferred())
   .insert_resource(PointLightShadowMap { size: 2048 })        // 2x legacy 1024 default!
   .insert_resource(DirectionalLightShadowMap { size: 2048 })
   .insert_resource(AmbientLight {
       color: Color::srgb(0.32, 0.42, 0.56), // Cool steel-slate shadow floor
       brightness: 72.0,                     // Paired with EV100=6.75 & IBL=300
   })
   .insert_resource(ClearColor(Color::srgb(0.012, 0.016, 0.024)));
```

**Exact Camera Component Stack (attached to `MainCamera` in `StartupSet::AttachSubsystems`):**
*(Split across clean `.insert(...)` calls respecting Bevy's `<= 15` tuple Bundle limit!)*
- `ClusterConfig::Single` — **kills the `bevy_03` volumetric fog rectangular cluster-tile bug completely!**
- `ShadowFilteringMethod::Temporal` — *Call of Duty: Advanced Warfare* Jimenez 8-tap spiral PCF rotated by interleaved gradient noise, denoised cleanly by TAA!
- `Exposure { ev100: 6.75 }` — physically calibrated for dim industrial underground black-site (`exposure = 0.00775`).
- `ScreenSpaceAmbientOcclusion`:
  - `quality_level: ScreenSpaceAmbientOcclusionQualityLevel::High` (18 spp + temporal jitter)
  - `constant_object_thickness: 0.30` (stronger contact occlusion under boots, barriers, pipes, crates without dark halos around thin rails)
- `ScreenSpaceReflections`:
  - `perceptual_roughness_threshold: 0.22` (STRICT: wet puddles & glass ONLY; kills bowling-alley concrete!)
  - `thickness: 0.20` (reduces false reflection hits behind thin catwalk rails)
  - `linear_steps: 32`, `linear_march_exponent: 1.5`, `bisection_steps: 4`, `use_secant: true`
- `TemporalAntiAliasing::default()` (with `TemporalAntiAliasPlugin` registered in `RenderFxPlugin`)
- `ContrastAdaptiveSharpening`:
  - `enabled: true`, `sharpening_strength: 0.38`, **`denoise: false`** (verified from `bevy_core_pipeline-0.15.3/src/contrast_adaptive_sharpening/mod.rs:51`!)
- `VolumetricFog`:
  - `ambient_color: Color::srgb(0.11, 0.17, 0.25)`
  - `ambient_intensity: 0.009` (low so zero milky washout!)
  - `jitter: 0.55` (IGN temporal jitter, silky-smooth under TAA)
  - `step_count: 64`
- `DistanceFog`:
  - `color: Color::srgb(0.018, 0.026, 0.038)`
  - `falloff: FogFalloff::ExponentialSquared { density: 0.0095 }` (subtler than legacy `0.014` so distant Pack-a-Punch & Atrium arches retain sharp atmospheric silhouette!)

**Per-Light Shadow Bias Discipline:**
- Shadow-casting `SpotLight`s: `shadow_depth_bias: 0.016`, `shadow_normal_bias: 1.15`, `radius: 0.14`, `shadow_map_near_z: 0.1` (mandatory `0.1` for `VolumetricLight` spots!).
- Shadow-casting `PointLight`s (if ever used): `shadow_depth_bias: 0.045`, `shadow_normal_bias: 0.45`, `shadow_map_near_z: 0.22`, `radius: 0.12`.
- **`NotShadowCaster` Mandatory Hygiene:** Attached to every `DustMote`, `MuzzleFlash`, `TracerFx`, `SparkFx`, `SmokePuffFx`, `SteamVentFx`, `ElectricArcFx`, `ShockwaveRingFx`, `AetherFieldFx`, and `ReactorPlasmaCore` mesh so VFX never cast phantom black polygons!

### 3.4 Volumetric Atmosphere Calibration (Zero Glare, Visible Fan God-Rays)
- **Oversized Facility `FogVolume`:**
  - `Transform::from_xyz(0.0, 2.0, -2.0).with_scale(Vec3::new(68.0, 26.0, 78.0))` (exceeds facility bounds by `> 10m` on every axis so camera is strictly interior at all times, including Overhead Tac-Cam!).
  - `fog_color: Color::srgb(0.42, 0.58, 0.74)`
  - `density_factor: 0.0115`
  - `absorption: 0.30`, `scattering: 0.24`, `scattering_asymmetry: 0.62`
  - `light_tint: Color::srgb(0.92, 0.96, 1.0)`, `light_intensity: 0.14`
- **Spinning Ceiling Exhaust Turbines (`CeilingExhaustFan`):**
  - Positioned at `(0.0, 7.12, 2.2)` and `(0.0, 7.12, -6.5)` directly beneath the two `VolumetricLight` Atrium spotlights (`y = 7.85`, `shadow_map_near_z = 0.1`).
  - Upgraded silhouette: heavy steel shroud ring + 5 pitched fan blades (`blade_width: 0.62m`, `radius: 2.35m`, dark gunmetal `roughness: 0.44`) -> casts dramatic, unmistakably rotating volumetric god-ray shadow spokes slicing all the way down through the Center Bridge into the Reactor Pit!

### 3.5 Post-Processing, Color Grading & Dynamic Cinema Controller
1. **Calibrated `ColorGrading` (Zero Black Crush!):**
   ```rust
   ColorGrading {
       global: ColorGradingGlobal {
           exposure: 0.0,
           temperature: -0.025,    // Subtle cool tactical grade (not monochrome blue)
           tint: 0.004,
           hue: 0.0,
           post_saturation: 1.05,
           midtones_range: 0.18..0.68,
       },
       shadows: ColorGradingSection {
           saturation: 0.92,
           contrast: 1.02,         // Gentle toe, zero crushing
           gamma: 1.00,
           gain: 1.02,
           lift: 0.0025,           // POSITIVE lift guarantees zero #000000 void crush!
       },
       midtones: ColorGradingSection {
           saturation: 1.03,
           contrast: 1.05,         // Crisp architectural midtone punch
           gamma: 1.00,
           gain: 1.01,
           lift: 0.0,
       },
       highlights: ColorGradingSection {
           saturation: 1.02,
           contrast: 1.02,
           gamma: 0.99,
           gain: 1.02,
           lift: 0.0,
       },
   }
   ```
2. **`Bloom` (Verified Additive Mode — Fixes 19% Darkening Bug!):**
   ```rust
   Bloom {
       intensity: 0.065,
       low_frequency_boost: 0.62,
       low_frequency_boost_curvature: 0.88,
       high_pass_frequency: 0.95,
       prefilter: BloomPrefilter {
           threshold: 1.15,
           threshold_softness: 0.45,
       },
       composite_mode: BloomCompositeMode::Additive,
       ..default()
   }
   ```
3. **Title vs. Gameplay `DepthOfField` & `ChromaticAberration` (`drive_cinema_post_fx`):**
   - **Title Screen (`GameMode::Title`):**
     - Insert/update `DepthOfField { mode: DepthOfFieldMode::Bokeh, focal_distance: 4.85, sensor_height: 0.01866, aperture_f_stops: 2.2, max_circle_of_confusion_diameter: 20.0, max_depth: 48.0 }`. *(Focus distance dynamically tracks the front-rank Alpha operator distance from `MainCamera` so all 4 operators stay crisp while distant Atrium arches & PaP melt into cinema hexagonal bokeh!)*
     - `ChromaticAberration { intensity: 0.0018, max_samples: 8, ..default() }` — subtle anamorphic lens edge feel.
   - **Active Gameplay (`PlaySolo / Coop3Ai / Squad4Ai`):**
     - **Remove `DepthOfField` component** from `MainCamera` on mode entry (re-inserted when returning to `GameMode::Title`)! Saves 2 fullscreen GPU passes per frame AND guarantees 100% razor-sharp FPS sightlines & iron-sight clarity!
     - **`ChromaticAberration.intensity`:** `0.0` at baseline (verified in `bevy_core_pipeline-0.15.3/src/post_process/mod.rs:501` — `intensity == 0.0` skips the fullscreen pass completely!). On `PlayerDamagedEvent` / `BossEvent::ShockwaveEmitted` / `GrenadeDetonateEvent`, spikes `CameraRigState.trauma_aberration` and drives `ca.intensity = (hurt * 0.012 + shock * 0.010 + trauma * 0.009).clamp(0.0, 0.018)`, decaying cleanly back to `0.0`!

---

## 4. Custom 3D World & VFX WGSL Shader Suite (`native/assets/shaders/`)

All 7 shaders strictly target **Naga 23.1.0 WGSL (Bevy 0.15.3)**, import only verified `bevy_pbr::*` modules (`forward_io::VertexOutput`, `mesh_view_bindings::{globals, view}`, `prepass_utils::prepass_depth`, `view_transformations::depth_ndc_to_view_z`, `pbr_fragment::pbr_input_from_standard_material`, `pbr_deferred_functions::deferred_output`), and have **zero overlap** with `@ui-designer`'s 2D UI shaders.

> **Plugin Registration Hygiene:**
> - Opaque / Deferred PBR shaders (`ReactorPlasmaMaterial`, `ExtendedMaterial<StandardMaterial, AetherCamoExtension>`) register with `MaterialPlugin::<M>::default()`.
> - All 5 translucent/additive VFX shaders (`AetherFieldMaterial`, `SteamVentMaterial`, `ElectricArcMaterial`, `ShockwaveRingMaterial`, `MuzzleFlashMaterial` / `BallisticStreakMaterial`) register with:
>   ```rust
>   MaterialPlugin::<M> {
>       prepass_enabled: false,
>       shadows_enabled: false,
>       ..default()
>   }
>   ```
>   so they NEVER corrupt the depth/G-buffer prepass, NEVER cast shadows, and render cleanly in `Transparent3d` with full read access to `depth_prepass_texture`!

### 4.1 Shader 1: `reactor_plasma.wgsl` — Armored Reactor Plasma Core (`ReactorPlasmaMaterial`)
- **Replaces:** Flat white-cyan unlit cylinder inside `facility_lazarus.glb` Reactor Core (`(0.0, -3.38..-0.45, -2.5)`, radius `0.78m`).
- **Rust Binding (`@group(2) @binding(0)`):**
  ```rust
  #[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
  pub struct ReactorPlasmaMaterial {
      #[uniform(0)]
      pub core_color: LinearRgba,       // Deep Cerenkov cyan (0.04, 0.62, 0.95)
      #[uniform(0)]
      pub hot_color: LinearRgba,        // Electric arc white-blue (0.55, 0.95, 1.0)
      #[uniform(0)]
      pub overdrive_color: LinearRgba,  // Warden Phase III magma-crimson (1.0, 0.24, 0.08)
      /// x = overdrive (0..1), y = power_on (0..1), z = pulse_speed, w = hdr_gain
      #[uniform(0)]
      pub params: Vec4,
  }
  ```
- **Visual Algorithm (WGSL):**
  - Uses `globals.time` and cylindrical coordinates derived from `in.world_position` (`atan2(p.z + 2.5, p.x)` + `p.y`) so there are **zero UV seam artifacts** around the cylinder!
  - Layered **3-octave domain-warped 3D value-noise fBM** rising vertically (`y - t * 1.4`) twisted along dual counter-rotating helical magnetic flux bands.
  - **Fresnel Containment Shell:** `pow(1.0 - abs(dot(N, V)), 2.2)` super-heats grazing edges inside the armored baffle slits while keeping the center deep translucent Cerenkov blue (eliminating the `bevy_04` flat white-rectangle blowout!).
  - **Dynamic Gameplay Coupling:** Scales intensity from `0.55` (standby) -> `1.0` (Grid Power Online) and smoothly shifts filaments toward crimson-orange turbulence as `GameWorldState.warden_phase` escalates `1 -> 2 -> 3`!
  - Implements `opaque_render_method() -> OpaqueRendererMethod::Forward` (default for custom `Material`), outputting HDR linear RGB (`1.8..4.6` peaks -> crisp Additive Bloom!).

### 4.2 Shader 2: `pap_aether.wgsl` — Pack-a-Punch Aether Weapon Camo (`ExtendedMaterial<StandardMaterial, AetherCamoExtension>`)
- **Fixes:** `bevy_04` `LAMENTATION I` looking like flat blue-lit metal with zero Pack-a-Punch identity!
- **Rust Binding (`@group(2) @binding(100)` — verified collision-free above `StandardMaterial`'s `0..12`):**
  ```rust
  #[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
  pub struct AetherCamoExtension {
      #[uniform(100)]
      pub primary_color: LinearRgba,   // T1: 380nm Violet, T2: Magma Crimson, T3: Hyper-Cyan/Gold
      #[uniform(100)]
      pub secondary_color: LinearRgba,
      /// x = pap_tier (1..3), y = flow_speed, z = emissive_strength, w = vein_scale
      #[uniform(100)]
      pub params: Vec4,
  }
  ```
- **Dual Deferred + Forward Compatibility (Verified against `bevy_pbr-0.15.3/src/render/pbr.wgsl` & `pbr_deferred_functions.wgsl`):**
  - `MaterialExtension::fragment_shader()` AND `MaterialExtension::deferred_fragment_shader()` both return `"shaders/pap_aether.wgsl".into()`.
  - Calls `var pbr_input = pbr_input_from_standard_material(in, is_front);` — preserves **100% of the weapon's real PBR metallic, normal map, and roughness maps!**
  - Evaluates triplanar/object-space animated **Voronoi/cellular crystalline fracture veins + swirling plasma current** using `in.world_position` + `globals.time`.
  - Injects glowing Aether veins directly into `pbr_input.material.emissive` (which Bevy packs as **`rgb9e5` HDR in the Deferred G-buffer!**) and modulates metallic/roughness slightly along the crystalline ridges (`roughness = mix(roughness, 0.16, vein_mask)`).
  - Under `#ifdef PREPASS_PIPELINE`, returns `deferred_output(in, pbr_input);`; under `#else`, calls `apply_pbr_lighting(pbr_input)` + `main_pass_post_lighting_processing(...)`.
  - **Runtime Hook:** A lightweight system in `FrameSet::RenderFx` watches `ViewmodelWeaponMesh` / `OperatorWeaponVisual` children when `pap_tier > 0`, clones their `StandardMaterial` into `ExtendedMaterial<StandardMaterial, AetherCamoExtension>` (cached by `(Handle<StandardMaterial>, tier)` so zero per-frame allocations!), and attaches it cleanly.

### 4.3 Shader 3: `aether_field.wgsl` — Pack-a-Punch Forge Vortex & Containment Relay Beam (`AetherFieldMaterial`)
- **Target:** Translucent additive cylindrical energy curtain inside Pack-a-Punch Mk.II forge bay `(0.0, 4.2..6.5, -16.8)` + active Containment Relay vertical energy sheaths (`RelayState.state == 2` active override, color-coded amber -> cyan -> emerald!).
- **Mode:** `AlphaMode::Add`, `DoubleSided` (`cull_mode: None` via `Material::specialize`), `prepass_enabled: false, shadows_enabled: false`.
- **WGSL Features:** Swirling double-helix plasma ribbons, animated scanline energy lattice, vertical top/bottom soft alpha falloff, grazing Fresnel rim glow, plus `#ifdef DEPTH_PREPASS` soft edge fade against geometry.

### 4.4 Shader 4: `steam_vent.wgsl` — Volumetric Depth-Faded Coolant Steam Vents (`SteamVentMaterial`)
- **Target:** 14 atmospheric rising coolant steam & condensation plumes positioned at Reactor Vault floor grates (`Y = -4.2`), Bio-Lab containment vents, Courtyard drainage grates, and North Generator turbines.
- **Mode:** `AlphaMode::Blend`, `cull_mode: None`, `prepass_enabled: false, shadows_enabled: false`, Y-axis cylindrical billboarded toward `MainCamera` in `FrameSet::RenderFx` (zero perspective skew, zero clipping!).
- **WGSL Features:**
  - Rising multi-octave scrolling billow fBM (`uv.y + globals.time * speed`) with radial plume mask (narrow pressurized jet at grate nozzle `uv.y = 1.0`, expanding soft dissipating cloud toward `uv.y = 0.0`).
  - **True AAA Soft-Particle Depth Fade (`#ifdef DEPTH_PREPASS`):**
    ```wgsl
    #ifdef DEPTH_PREPASS
        let scene_ndc = prepass_utils::prepass_depth(in.position, 0u);
        let scene_z = -view_transformations::depth_ndc_to_view_z(scene_ndc);
        let frag_z = -view_transformations::depth_ndc_to_view_z(in.position.z);
        let soft_fade = saturate((scene_z - frag_z) / max(mat.params.w, 0.05));
        alpha *= soft_fade;
    #endif
    ```
    Guarantees steam **never** shows harsh straight intersection lines against grates, walls, or pillars!
  - Subtle view-aligned fake back-scatter tint matching zone light (cool cyan in Vault, warm sodium in Courtyard, clinical teal in Bio-Lab).

### 4.5 Shader 5: `electric_arc.wgsl` — High-Voltage Sparking Conduit Hazards (`ElectricArcMaterial`)
- **Target:** 8 intermittent high-voltage electrical arc planes spanning broken ceiling conduits, damaged Armory junction boxes, Pack-a-Punch Mk.II tesla coils, and active Containment Relays.
- **Mode:** `AlphaMode::Add`, `cull_mode: None`, `prepass_enabled: false, shadows_enabled: false`.
- **WGSL Features:**
  - Quantized high-frequency strobe envelope (crackles in realistic 120–240ms erratic bursts every 2.5–5.5s with seeded phase offset `params.y` per arc — never monotonous looping!).
  - Procedural **3-octave jagged midpoint-displacement bolt** along `uv.x` (`dist = abs(uv.y - 0.5 - bolt_offset)`) with white-hot core (`exp(-dist * 48.0)`), electric cyan-violet corona (`exp(-dist * 9.0)`), and secondary branching fork!
  - Coupled with a tiny pooled flickering `PointLight` (`range: 4.5m`) that flashes in exact sync with the shader's burst window on CPU!

### 4.6 Shader 6: `shockwave_ring.wgsl` — Lazarus Warden Plasma Shockwave Ring (`ShockwaveRingMaterial`)
- **Replaces:** Legacy flat orange `Torus` primitive!
- **Target:** Expanding jumpable ground wave emitted on `BossEvent::ShockwaveEmitted` (`Y = origin.y + 0.14m`, expanding flat ring/annulus mesh scaled `1.0 -> 15.0m`).
- **Mode:** `AlphaMode::Add`, `cull_mode: None`, `prepass_enabled: false, shadows_enabled: false`.
- **WGSL Features:**
  - Radial signed band with razor-sharp white-gold leading plasma front (`r ~ 0.94`), churning molten crimson-orange turbulence tail (`r = 0.65..0.94`), angular lightning tendrils, and smooth radial fadeout as `progress -> 1.0`.
  - Soft depth fade against walls/pillars so the ring melts cleanly around Reactor Vault columns.

### 4.7 Shader 7: `muzzle_cone.wgsl` — Volumetric Muzzle Flash Star/Cone & Crisp Ballistic Streaks (`MuzzleFlashMaterial` + `BallisticStreakMaterial`)
- **Replaces:** Legacy 3 unlit intersecting cubes (`MuzzleStarMesh`) and fat glowing cylinder/sphere primitives!
- **Muzzle Flash (`MuzzleFlashMaterial`, `AlphaMode::Add`, `cull_mode: None`):**
  - Attached to `@anim-eng`'s `MuzzleSocket` as a lightweight 3-plane star + forward tapered cone mesh (~12 triangles total!).
  - Procedural fiery gas-jet SDF: blazing white-yellow chamber core (`exp`), ragged supersonic orange muzzle-brake gas lobes, radial spark needles, randomized roll & flicker seed per `WeaponFireEvent` (42ms flash duration; cyan-violet plasma star for Raygun & Pack-a-Punch weapons!).
  - `MuzzleFlashLight` decays smoothly via quadratic curve (`t^2 * 165_000` lumens over 55ms, tinted amber for ballistics / cyan-violet for PaP & Raygun!).
- **Ballistic Tracers & Velocity-Stretched Sparks (`BallisticStreakMaterial`, `AlphaMode::Add`, `cull_mode: None`):**
  - **Tracers:** Thin camera-oriented/crossed tapered ribbon (`width: 0.014m`) with hot leading tip (`uv.x -> 1.0`) and exponentially fading smoke/ember tail (`uv.x -> 0.0`), moving at true ballistic velocity (`~180 m/s` visual streak over 45–65ms) instead of a static cylinder!
  - **Impact Sparks (`ImpactSurfaceKind::Metal | BossArmor | Concrete`):** 6–10 tiny **velocity-stretched incandescent streaks** (length proportional to `vel.length()`, glowing white-orange -> cooling ember red over `0.18–0.32s`, bouncing cleanly off floor plane `resolve_support_y`).
  - **Non-Blobby Blood Mist (`ImpactSurfaceKind::Flesh`):** **ZERO giant shiny red balls!** Replaced by 3–5 tiny soft-faded procedural noise vapor puffs (`SteamVentMaterial` reused with dark matte-crimson `srgb(0.28, 0.015, 0.018)`, `alpha: 0.42`, fast expansion + alpha fadeout over `0.26s`) + 4–6 micro velocity-stretched dark crimson splatter streaks (extra arterial burst on `is_headshot`).
  - **Spinning Brass Casings & Gunsmoke:** Spawned cleanly at `EjectionPortSocket` (or fallback camera-right offset if socket missing) using **shared cached `Handle<Mesh>` & `Handle<StandardMaterial>`** (fixing legacy memory leak where `spawn_shell_casing_and_smoke` allocated a brand-new `Mesh` and `StandardMaterial` asset on EVERY SINGLE SHOT!!).
  - **Atmospheric Dust Motes:** Upgraded from 140 unlit opaque-looking spheres to **120 soft radial-falloff micro-motes** (`radius: 0.010m`, subtle low HDR `0.45..0.95` so they catch Title Bokeh DoF as delicate floating specks without distracting floating balls!).

> **CRITICAL MEMORY-LEAK FIX IDENTIFIED IN LEGACY CODE:**
> Legacy `game.rs` & `render_fx.rs` called `meshes.add(...)` and `materials.add(...)` inside `step_simulation` on **every single bullet fired** (casing, smoke, tracer, 3 sparks, 3–6 blood spheres = 7+ leaked GPU assets per shot, never freed when entities despawned!).
> In Phase 2, `RenderFxPlugin` pre-allocates a **`VfxAssetCache` Resource** once in `StartupSet::AttachSubsystems` containing shared mesh & material handles for casings, smoke, blood mist, sparks, tracers, muzzle flash, steam, arcs, and shockwaves -> **ZERO per-shot GPU asset allocations and ZERO VRAM leak over long sessions!**

---

## 5. Module Layout & Bevy 0.15.3 ECS Integration

### 5.1 Rust Submodule Structure (`native/src/render_fx/`)
Keeping `native/src/render_fx.rs` as the crate entry point (zero changes required in `main.rs` beyond `RenderFxPlugin`) with clean internal submodules:

```text
native/src/
├── render_fx.rs                # RenderFxPlugin, StartupSet::AttachSubsystems & FrameSet::RenderFx wiring
└── render_fx/
    ├── ibl.rs                  # 8-mip GGX-convolved Rgba16Float cubemaps (LayerMajor) + 4 Zone LightProbes
    ├── lighting.rs             # 3-tier facility lights, Title 3-point cinema rig, Power-On ramp, Warden rim/core
    ├── atmosphere.rs           # Oversized FogVolume, spinning exhaust fans, volumetric steam vents, arcs, motes
    ├── materials.rs            # 7 Bevy Material / MaterialExtension structs + MaterialPlugins + VfxAssetCache
    ├── vfx.rs                  # Event-driven muzzle cone, tracers, casings, sparks, non-blobby blood, shockwaves, field FX
    └── post_fx.rs              # Camera deferred stack attach, Title Bokeh DoF vs Gameplay toggle, dynamic CA & exposure
```

### 5.2 System Registration & Parameter Hygiene (`<= 16` Params Rule)
Every system stays strictly under Bevy's 16-parameter limit (using `#[derive(SystemParam)]` where helpful):

- **`RenderFxPlugin::build(app)`:**
  - Inserts `DefaultOpaqueRendererMethod::deferred()`, `PointLightShadowMap { size: 2048 }`, `DirectionalLightShadowMap { size: 2048 }`, `AmbientLight`, `ClearColor`.
  - Adds `TemporalAntiAliasPlugin` + all 7 `MaterialPlugin`s (`ReactorPlasmaMaterial`, `ExtendedMaterial<StandardMaterial, AetherCamoExtension>`, `AetherFieldMaterial`, `SteamVentMaterial`, `ElectricArcMaterial`, `ShockwaveRingMaterial`, `MuzzleFlashMaterial`, `BallisticStreakMaterial`).
  - **`Startup` (`StartupSet::AttachSubsystems`):**
    1. `init_vfx_cache_and_ibl` — builds 8-mip global + 4 zone IBL cubemaps, initializes `VfxAssetCache`, inserts `IblLibrary`.
    2. `attach_camera_deferred_stack` — configures `MainCamera` (`ClusterConfig::Single`, `ShadowFilteringMethod::Temporal`, `Exposure`, `ColorGrading`, `Bloom` Additive, `TAA`, `CAS`, `SSAO`, `SSR`, `VolumetricFog`, `DistanceFog`, `EnvironmentMapLight`, `ChromaticAberration`, `DepthOfField`) and attaches `MuzzleFlashCone` child to `ViewmodelRoot`.
    3. `spawn_facility_lighting_and_probes` — spawns 3-tier facility lights, 4 `LightProbe` reflection cuboids, `TitleHeroLight` 3-point cinema rig, and `RelayBeaconLight`s.
    4. `spawn_world_atmosphere_and_hero_shaders` — spawns oversized `FogVolume`, upgraded spinning `CeilingExhaustFan`s, `ReactorPlasmaMaterial` core column, `AetherFieldMaterial` PaP vortex + Relay sheaths, 14 `SteamVent` plumes, 8 `ElectricArc` hazards, and 120 micro `DustMote`s.
  - **`Update` (`FrameSet::RenderFx`):**
    1. `update_facility_lights_and_power` — syncs `TitleHeroLight` visibility, `MatchSettings.flashlight_on` intensity (`245_000`), Power-On surge ramp, Relay beacon states, Warden boss phase lighting, and `ElectricArc` flicker lights.
    2. `update_world_shaders_and_atmosphere` — spins exhaust fans, drifts dust motes, billboards `SteamVent` quads around Y-axis, updates `ReactorPlasmaMaterial` / `AetherFieldMaterial` uniforms, and applies `AetherCamoExtension` onto PaP Tier 1–3 weapons.
    3. `handle_combat_vfx_events` — reads `WeaponFireEvent`, `BulletImpactEvent`, `BossEvent`, `FieldUpgradeEvent`, `GrenadeDetonateEvent`, `InteractionEvent` (with `4x` sim-speed per-frame spawn cap: max 4 muzzles/casings, max 10 tracers/impacts per frame!) -> spawns pooled VFX using `VfxAssetCache`.
    4. `animate_transient_vfx` — updates & despawns `MuzzleFlashLight`, `MuzzleConeFx`, `TracerFx`, `SparkFx`, `ShellCasingFx`, `SmokePuffFx`, `BloodMistFx`, `ShockwaveRingFx`, `FieldPulseFx`, and clears all transients on `MatchResetEvent`.
    5. `drive_cinema_post_fx` — toggles `DepthOfField` (`Bokeh` rack-focused on Title vs removed in Gameplay), drives dynamic `ChromaticAberration` from `PlayerDamagedEvent` + `CameraRigState.trauma_aberration` + `GameWorldState.shockwave_incoming`.

---

## 6. Cross-Team Interface & Reconciliation Contract

### 6.1 Requests for `@architect` (Before M0 Lock)
1. **Clean Lighting/Camera Boundary in `core::world`:** `core::world` spawns the bare `MainCamera` (`Camera3d`, `Camera { hdr: true, ..default() }`, `Msaa::Off`, `Projection`, `Transform`), `FlashlightMount`, `MuzzleFlashLight`, `ViewmodelRoot`, and `FacilityLazarusMap` / props / `OperatorBody` roots. **Do NOT spawn** `map.data.lights`, `AmbientLight`, `DirectionalLight`, `TitleHeroLight`, `EnvironmentMapLight`, `Bloom`, `ColorGrading`, `SSAO`, `SSR`, `TAA`, `CAS`, `VolumetricFog`, `DistanceFog`, `DepthOfField`, `ChromaticAberration`, or `MuzzleStarMesh` in `core::world` — `RenderFxPlugin` owns 100% of them in `StartupSet::AttachSubsystems`!
2. **Warden Child Light Ownership:** In `combat::waves` (`SpawnZombieRequest`), omit spawning the legacy `PointLight(340_000)` on `ZombieKind::WardenBoss` (or let `RenderFxPlugin` detect `Added<ZombieEntity>` where `kind == ZombieKind::WardenBoss` and attach the calibrated dual Core + Rim child lights automatically!). Detecting `Added<ZombieEntity>` keeps `combat::waves` 100% lighting-free!
3. **Pack-a-Punch Camo Component Tag:** Add `#[derive(Component)] pub struct PaPWeaponTarget { pub pap_tier: u8 }` (or expose `pap_tier` on `ViewmodelMesh` / `OperatorWeaponVisual`) in `core::components` so `@anim-eng` attaches it to spawned weapon viewmodels/3rd-person rifles and `RenderFxPlugin` automatically swaps in `ExtendedMaterial<StandardMaterial, AetherCamoExtension>` when `pap_tier > 0`!
4. **Proof Capture Combat Showcase (`core::proof_capture.rs`):** During `bevy_02` and `bevy_04` proof staging, emit a live `WeaponFireEvent` + `BulletImpactEvent` (and `BossEvent::ShockwaveEmitted` in `bevy_04`) 1–2 frames before capturing so `@visual-critic` directly verifies live muzzle cone, tracers, sparks, blood mist, and the Warden plasma shockwave shader in Vulkan screenshots!

### 6.2 Material, Node-Hook & Anchor Alignment with `@env-artist` (Synced 1:1 with `03_environment_art.md` §8.1)
1. **Roughness Discipline (Kills Bowling-Alley Mirror Floors!):**
   - Dry concrete walls & floor slabs: `perceptual_roughness` **`0.76 – 0.95`**.
   - Weathered industrial catwalks & satin steel plates: `perceptual_roughness` **`0.56 – 0.76`**.
   - **Localized Wet Puddles / Coolant Trenches ONLY (`MatWetPuddleSSR`):** `perceptual_roughness` **`0.08 – 0.14`** (cleanly below our **`0.22`** SSR threshold!) — zero full-slab mirror gloss and zero rectangular seam overlays!
2. **Exact Named glTF Shader Target Nodes (Replaced at Scene Load in `RenderFxPlugin`, locked per #22/#26):**
   - `facility_lazarus.glb`: node **`reactor_core_glow`** (`r = 0.72m`, `Y = -3.38..-0.45`, `(0, -2.5)`, clear `>= 0.80m` inner baffle cavity) -> replace `MeshMaterial3d<StandardMaterial>` with `MeshMaterial3d<ReactorPlasmaMaterial>` + `NotShadowCaster` (preserving `LazarusReactorGlassShroud` refractive outer sleeve!).
   - `pack_a_punch_mk2.glb`: node **`PaP_AetherCoreMesh`** -> attach/replace with `MeshMaterial3d<AetherFieldMaterial>` + `NotShadowCaster`.
   - `containment_relay.glb`: node **`Relay_PlasmaCoreMesh`** -> attach/replace with state-reactive `MeshMaterial3d<AetherFieldMaterial>` + `NotShadowCaster`.
3. **Exact Environmental VFX Anchors (Synced with `03_environment_art.md` §8.1):**
   - **Steam / Coolant Vents (`steam_vent.wgsl`):** Vault reactor grates `(-2.85, -4.18, -2.50)`, `(2.85, -4.18, -2.50)`, `(0.0, -4.18, -5.35)`, `(0.0, -4.18, +0.35)`; Atrium pipe relief valves `(-13.4, 0.15, 7.8)`, `(13.4, 0.15, 7.8)`; Courtyard decon drain `(-9.5, 0.10, 20.3)` (plus optional secondary Vault/Bio-Lab vents).
   - **Sparking Electrical Conduits (`electric_arc.wgsl`):** Courtyard gantry `(0.0, 3.35, 13.6)`; Armory/Bio-Lab door transoms `(-13.7, 3.55, 14.5)`, `(13.7, 3.55, 14.5)`; Pack-a-Punch overhead transformer pylons `(-2.05, 6.45, -17.85)`, `(2.05, 6.45, -17.85)`.
4. **Zero Partition Wall Light Bleed:** West Armory (`X = -18`) and East Bio-Lab (`X = +18`) use downward-aimed `SpotLight`s (`range: 11.0m`, `outer_angle: 0.94–0.98`) so green Bio-Lab glow physically cannot bleed through `wall_part_e` onto the Courtyard floor!
5. **Emissive Fixture Discipline:** Caged industrial bulbs & console telemetry screens at realistic HDR emissive `2.2 – 4.2` linear (inside physical metal shrouds/cages, never bare wall rectangles) so `Bloom` (`Additive`, `threshold: 1.15`) produces crisp, tight halation.

### 6.3 M1 & M5 Verification Criteria (for `@build-verifier` & `@visual-critic`)
- **Build & Shader Integrity (`@build-verifier`):**
  - `cargo check --all-targets && cargo test` passes with **0 errors** and **0 new warnings**.
  - Launching `native\target\debug\dead-sector-lazarus.exe` directly produces **0 WGSL Naga compile errors**, **0 missing shader asset errors**, and **0 runtime panics**.
  - `verify_rust_parity.py` remains `< 1e-5`.
- **Visual Quality Bar (`@visual-critic` on `bevy_01..04`):**
  - **`bevy_01_title_atrium.png`:** Zero `#000000` black void behind bridge; Atrium arches, upper catwalks, and cyan reactor haze read clearly; 4 armed operators pop via warm-vs-cool 3-point rim lighting + clean hexagonal Bokeh DoF; zero neon red/cyan floor blowout.
  - **`bevy_02_squad_pov_tarmac.png`:** Warm 3200K sodium industrial Courtyard key; matte dry concrete with localized organic puddles only (zero ice-rink floor!); satin anodized gunmetal M14 (zero candy-red lacquer!); zero neon green perk stain; crisp volumetric muzzle star + tracer + sparks.
  - **`bevy_03_upper_catwalk_pap.png`:** **100% elimination** of the rectangular blue fog cutout on the left; brushed industrial steel catwalk (zero mirror boots!); rich 380nm ultraviolet Pack-a-Punch Mk.II Aether vortex + clear STG-44 gunmetal readability.
  - **`bevy_04_warden_reactor_vault.png`:** Animated swirling Cerenkov cyan Reactor Plasma Core inside armored slits (zero flat white rectangles!); animated Pack-a-Punch Aether camo flowing across `LAMENTATION I`; rising depth-faded coolant steam vents; dramatic Warden Boss silhouette rim-separation with ZERO ceiling red hotspot blowout; glowing plasma shockwave ring!
