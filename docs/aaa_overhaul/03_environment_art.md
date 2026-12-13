# DEAD SECTOR: Project Lazarus — AAA Environment Art Bible & 3D Asset Pipeline Specification

**Document:** `docs/aaa_overhaul/03_environment_art.md`  
**Owner:** `@env-artist` (Principal Environment Artist & 3D Asset Pipeline Engineer)  
**Target Stack:** Blender 5.3.1 Headless Python Pipeline (`bmesh` + `numpy`) -> glTF 2.0 `.glb` + Single-Source-of-Truth `.json` -> Rust + **Bevy 0.15.3** Vulkan Deferred PBR  
**Owned Implementation Files (Phase 2):**
- `assets_pipeline/build_facility_lazarus.py`
- `assets_pipeline/build_pro_assets.py`
- `native/assets/maps/facility_lazarus.glb` & `native/assets/maps/facility_lazarus.json`
- `native/assets/models/hero/{pack_a_punch_mk2,containment_relay,blast_door_heavy,power_switch_console,perk_machine_pbr}.glb` (+ Warden armor-mesh cleanup coordinated with `@anim-eng`)

**Hard Constraints:**
1. **100% Neural AI Parity (`GEN 550 v5 ADAPTABLE TarMAC`):** Every single entry in `walkable_surfaces` (18), `colliders` (61 core structural AABBs), `doors` (4), `nav_nodes` (37), `nav_edges` (48), `bounds`, `squad_spawns`, `zombie_spawns`, `power_switch`, `pack_a_punch`, `relays`, `warden_spawn`, `wall_buys`, and `perks` in `facility_lazarus.json` MUST remain mathematically invariant. Zero new blocking colliders in AI paths or LoS lanes.
2. **Disk Discipline (`~19.4 GB` free on `C:`):** Zero multi-GB downloads. Reuse the 7 existing 2K Poly Haven CC0 PBR texture sets (`native/assets/textures/pbr/*`), the 8 existing Poly Haven `.gltf` industrial props (`native/assets/models/props/*`), and deterministic `numpy`-synthesized micro-atlases packed inside `.glb`. Shrink `facility_lazarus.glb` from **50.15 MB -> ~9–12 MB** (net **~38 MB disk savings**!).
3. **Blender 5.3 Pixel-Buffer Safety:** NEVER pack an unloaded `bpy.data.images.load()` texture. Always force pixel decode via `_ = img.pixels[0]` before `img.scale()` and write scaled pixels into a fresh generated image buffer before `img.pack()` so glTF export compresses the true resized 1024×1024 data rather than dumping raw 2K disk streams or blank black pixels.
4. **File Boundary:** Never edit `native/src/`. Coordinate hero `.glb` drop-ins and shader-hook mesh names with `@architect` and `@render-eng`.

---

## 1. Pre-Overhaul Forensic Audit (`bevy_01..04`, `pro_previews`, GLB & glTF Inspection)

Direct forensic inspection of the baseline Vulkan renders (`bevy_01_title_atrium.png` through `bevy_04_warden_reactor_vault.png`), studio previews (`01_pack_a_punch_mk2.png` through `03_lazarus_warden.png`), binary GLB header of `facility_lazarus.glb`, and glTF bounding-box accessors of all 8 Poly Haven props exposed **11 root causes** behind the current "amateur procedural/boxy" look:

### 1.1 Architectural & Silhouette Failures
| # | Observed Defect | Evidence (`bevy_01..04` / Code) | Root Cause |
|---|---|---|---|
| **A1** | **Boxy 90° Rooms & Bare Slabs** | `bevy_01`, `bevy_03`, `bevy_04`: flat ceilings meeting vertical walls at razor 90° edges; floating thin slabs for Upper Catwalks (`0.28m`) and Center Bridge (`0.36m`) | No chamfered crown coves, no wall-floor plinth coves, no cantilevered steel I-beam brackets, no triangulated under-bridge trusses, no overhead crane gantry or cable trays. |
| **A2** | **Bare Glowing Rectangles Everywhere** | `bevy_01..04`: raw floating red/yellow/cyan emissive bars (`lbulb`, `beacon_door`, `drop_strip_w/e/c`, Bevy cuboid blast-door stripe) | Emissive boxes placed directly onto flat walls/floors without metal cages, angled cowls, glass diffuser tubes, mounting bolts, or conduit power runs. |
| **A3** | **Minecraft-Voxel Reactor Baffles** | `bevy_04` (left): blocky unrotated black cubes around a flat blown-out white-cyan cylinder | `build_facility_lazarus.py:903` calls `add_box(sx±0.24, ..., sz±0.24)` with **zero radial rotation**! No curved turbine rings, no coolant intake manifolds from walls, no drainage trenches. |
| **A4** | **Stretched Blurry Underside Tread** | `bevy_04` (top-center over Warden): giant blurry diamond-grate stretching across the ceiling | `slab_center_bridge` and `ramp_down_*` expose raw unframed bottom faces textured with `uv_scale=0.34` (`1 tile = 2.94m`, making each tread lug ~30cm wide!) plus 16 serrated stair bottoms with no steel under-soffit or girder carriage. |
| **A5** | **Empty Command Overlook & Sparse Storytelling** | `bevy_02`, `bevy_03`: vast barren decks with a few isolated crates and jersey barriers | Zero tactical consoles, zero server racks, zero snaking Pack-a-Punch power cables, zero quarantine checkpoint gantry or decontamination arch, zero environmental stencils/grime decals. |

### 1.2 Material, Roughness & Asset Pipeline Failures
| # | Observed Defect | Evidence | Root Cause |
|---|---|---|---|
| **M1** | **Ice-Rink Mirror Concrete & Steel Floors** | `bevy_01`, `bevy_02`, `bevy_03`: entire concrete floor reflects operators upside-down like black glass | `mat_floor` (`roughness_mult=0.46`), `mat_vault_floor` (`0.42`), `mat_plate` (`0.34`) push **100% of dry floor area** below Bevy SSR `perceptual_roughness_threshold = 0.46`! Dry concrete MUST stay matte (`0.78–0.94`), reserving low roughness (`0.08–0.14`) strictly for **localized wet puddles and coolant drainage trenches**. |
| **M2** | **50.15 MB GLB Bloat (47.15 MB Raw 2K JPEGs)** | Binary GLB audit: `img 3 normal = 4,824 KB`, `img 15 normal = 4,828 KB` (exact unscaled disk sizes!) | Calling `img.scale(1024)` + `img.pack()` on a `bpy.data.images.load()` JPEG still embeds the original on-disk JPEG stream in Blender 5.3 unless pixels are copied into a fresh `bpy.data.images.new()` buffer! |
| **M3** | **723 Static Draw Calls + Unused Micro-AO** | Binary GLB audit: `723 nodes / 723 meshes`; all 7 Poly Haven `arm.jpg` files ignored | Every stair tread, stanchion, flange, and corner angle-iron is exported as its own mesh node; `arm.jpg` (R=AO, G=Roughness, B=Metallic) is never hooked to glTF Occlusion! |
| **M4** | **Half-Buried & Floating Poly Haven Props** | glTF accessor audit + `bevy_02`, `bevy_03`, `bevy_04` | `modular_industrial_pipes_01` has `minY = -0.977m` (placed at `y = floor_y` -> **sunk 1m underground**, leaving only U-bends visible in `bevy_04`!); `old_military_crate` has `minY = -0.102m, maxY = +0.258m` (sunk into floor while `ammo_box` at `y = +0.68` **floats 38cm in mid-air**!); `caged_hanging_light` (`maxY = 0, minY = -0.75`) placed at `y = 7.85` floats 0.55m below the `8.4m` ceiling and clips the spinning ceiling fan at `y = 7.15m`! |
| **M5** | **`build_pro_assets.py` Unloaded-Pack Bug & Primitive Interactables** | `build_pro_assets.py:52-89`, `01_pack_a_punch_mk2.png`, `03_lazarus_warden.png`, `game.rs:632-696` | `make_pbr_tex_mat()` omits `_ = img.pixels[0]` before `img.scale(512, 512)`; PaP marquee/screens clip flat white; Warden chest plate clips through torso mesh; Blast Doors & Power Switch are bare Bevy cuboids; `legacy/perk_machine.glb` has `0` textures. |
| **M6** | **Blown-Out Emissives & Flat Solid Trims** | `bevy_01..04`, `01_pack_a_punch_mk2.png` | Emissive strengths `3.6–9.5` clip straight to white under ACES + Bloom; solid flat yellow/amber bars (`PaP_Hazard`, `Rel_Hazard`, `Warden_Hazard`, door stripes) read as untextured plastic. |

---

## 2. AAA Dark Sci-Fi Horror Reference & Design Pillars

Synthesizing production environment art pipelines from ***GTFO*** (10 Chambers), ***Dead Space (2023)*** (Motive), ***Doom 3*** (id Software), ***Half-Life: Alyx*** (Valve Source 2), and ***Call of Duty: Black Ops Zombies*** (Treyarch):

### Pillar 1: Structural Load-Path Believability ("Industrial Gothic / Macro-Engineering")
- **Rule of Zero Floating Slabs:** Every elevated platform (`slab_center_bridge`, `slab_catwalk_w/e`, `slab_command_overlook`, all 4 staircases) MUST visually transfer its weight into the structure through **triangulated Warren steel under-trusses**, **deep I-beam stringers**, **45° diagonal knee-brace gussets**, and **bolted steel column capitals**.
- **Rule of Zero Bare 90° Joints:** Every major wall-to-ceiling seam gets a **chamfered concrete crown cove** (`0.45m × 0.45m` 45° bevel) plus an overhead cable-tray or pipe chase; every wall-to-floor seam gets a **beveled armored concrete/steel skirting plinth** (`0.18m` deep × `0.26m` high) plus per-vertex baked contact AO darkening (`COLOR_0`).
- **Bevel Discipline:** Every silhouette-forming concrete or steel edge receives a crisp 1–2 segment bevel (`0.012m–0.06m`) so directional key lights and IBL specular lobes catch razor-clean metallic edge highlights even in deep darkness.

### Pillar 2: Calibrated Material Contrast & Selective Wetness (Coordinated with `@render-eng`)
- **Dry Matte Dominant Field (`85%` of floor area):** Bunkers are poured weathered concrete (`roughness 0.80–0.94`), coarse aggregate vault floors (`0.76–0.90`), and scuffed painted steel plate (`0.56–0.74`). They diffuse light softly without mirror glare.
- **Selective Wet / Machined Specular Accents (`15%` of area):** Only **localized organic wet puddles** beneath overhead pipes/vents, **recessed coolant drainage trenches**, and **machined brass/copper induction coils** drop below Bevy's SSR roughness threshold (`0.08–0.28`), creating dramatic *Half-Life: Alyx* / *Dead Space* roughness contrast.
- **Zero Untextured Plastic:** Every painted hazard accent uses weathered chipped black/ochre chevron trim textures (`TexTrimHazardChevron`) with normal/roughness variation — never solid flat yellow/orange RGB colors.

### Pillar 3: Four Distinct Environmental Storytelling Zones & Macro-Landmarks
Following *Black Ops Zombies* sightline & zone-identity mastery:
- Players navigating at sprint speed (or watching the Title Atrium diorama) MUST know which floor and zone they are in within **200 milliseconds** purely from architectural silhouette, material palette, and motivated fixture color temperature:
  1. **Airlock Courtyard (Floor 0 South):** Warm `3200K` sodium worklights + breached military concrete/sandbag quarantine checkpoint + overhead hazard gantry + decon arch.
  2. **Central Atrium & Cross-Bridge (3-Story Focal Shaft):** Cool `6500K` steel overhead shafts slicing past the parked overhead bridge crane & backlit ventilation louvers, with unobstructed dramatic sightlines **down** to the armored Plasma Reactor and **north-up** to Pack-a-Punch Mk.II!
  3. **Upper Command Catwalk & Pack-a-Punch Forge (Floor +1):** Cold tactical dark-steel gallery lined with angled glowing telemetry consoles, server racks, braided deck power cables, and the framed violet-accented Pack-a-Punch Mk.II altar.
  4. **Sub-Level Reactor Vault / Warden Boss Pit (Floor -1):** Oppressive heavy containment chamber dominated by the multi-layered radial Plasma Turbine Reactor, massive overhead/wall coolant intake manifolds, riveted blast plates, and encircling grated coolant drainage trenches.

### Pillar 4: Motivated Fixtures & Non-Destructive Storytelling Decals
- **Zero Naked Emissive Boxes:** Every light emitter in the facility is housed inside a modeled mechanical shroud, steel protective wire cage, recessed cylindrical diffuser tube, or beveled bulkhead bezel — connected by physical steel electrical conduits back to wall junction boxes or overhead cable trays.
- **Diegetic Stencils & Grime Layering:** Deterministic procedural stencil decals (`SECTOR 04`, `QUARANTINE`, `BSL-4`, `REACTOR CORE -1`, `HIGH VOLTAGE`, floor chevron borders, oil/soot leaks) plus per-vertex baked height-gradient grime (`COLOR_0`) eliminate repeating concrete tile monotony.

---

## 3. Structural Trim-Sheet & Hard-Surface Modular Kit (`build_facility_lazarus.py`)

All architectural primitives below are pure Blender 5.3 `bmesh` generators exporting into zone-batched static meshes (zero collision changes except existing 61 AABBs).

### 3.1 Universal Architectural Breakup Primitives
1. **Chamfered Concrete Crown Coves (`add_crown_cove`)**:
   - Extruded 45° chamfer prism (`0.42m` horizontal × `0.42m` vertical, beveled lips) lining ALL perimeter ceiling-to-wall intersections across Courtyard (`Y = 4.5m`), Armory/Bio-Lab (`Y = 4.4m`), Atrium/Generator (`Y = 8.4m`), and Sub-Level Vault (`Y = 0.0m` perimeter walls).
   - Paired with a bottom **Armored Floor Plinth Skirting** (`0.14m` projection × `0.24m` height, 30° chamfer top edge) at wall bases so walls seat solidly into floors.
2. **True Structural I-Beam & Cathedral Warren Roof Trusses (`add_roof_truss_bay`)**:
   - Replaces the 6 flat rectangular `arch_beam` / `arch_haunch` blocks at `Z ∈ [-24, -18, -12, -6, 0, +6]`:
     - Top flange (`0.46m × 0.08m`), bottom flange (`0.46m × 0.08m`), recessed center web (`0.14m × 0.72m`) forming a true deep steel H/I-girder spanning `X = -14.0..+14.0` at `Y = 7.55..8.40m`.
     - **Triangulated Warren diagonal web struts** (`8` alternating 45° steel diagonals per bay) + bolted steel gusset splice plates at each node!
     - **45° Angled Concrete-and-Steel Portal Haunches** (`X = ±14.0 -> ±11.8`, `Y = 6.2 -> 7.65m`) replacing the boxy `arch_haunch` cubes.
3. **Center Bridge Triangulated Under-Truss (`add_bridge_under_truss`)**:
   - Mounted directly beneath `slab_center_bridge` (`X ∈ [-2.4, +2.4]`, `Z ∈ [-12.0, +6.5]`, `Y = -0.36m` down to `Y = -1.18m`):
     - Twin longitudinal side steel I-girders at `X = ±2.22m` (`Y = -1.18..-0.34m`), painted dark gunmetal with riveted bolt strips.
     - **9-bay triangulated Pratt/Warren diagonal web bracing** along both side faces + transverse cross-bracing frames every `2.0m` along Z + recessed ribbed soffit utility ceiling (`Y = -0.44m`, `mat_dark_steel` with proper `uv_scale=0.65`) carrying twin longitudinal coolant/power pipe runs underneath the bridge!
     - **Headroom Guarantee:** Bottom chord at `Y = -1.18m` leaves **`3.02m` clear vertical headroom** above `Y_SUB = -4.20m` (easily clearing the `2.75m` Lazarus Warden boss with `0.27m` margin!).
4. **Upper Catwalk & Overlook Cantilever Under-Girders (`add_catwalk_brackets`)**:
   - Under `slab_catwalk_w` (`X = -14.0..-9.8`), `slab_catwalk_e` (`X = +9.8..+14.0`), and `slab_command_overlook` (`Z = -18.5..-12.0`):
     - Heavy perimeter fascia C-channel edge beam (`0.38m` deep, `mat_dark_steel`) hiding thin slab edges, lined with riveted web stiffeners every `1.5m`.
     - **45° Diagonal Steel Cantilever Knee-Braces & Gusset Plates** anchored into the `X = ±14.0` perimeter walls every `3.2m` (extending from `Y = +2.35m` at the wall up to `Y = +3.92m` beneath the catwalk outer rail — staying `>= 2.35m` above `Y_GND = 0.0m` for full operator headroom beneath!).
     - Clean dark ribbed steel underside soffit panels (replacing raw exposed slab bottoms).
5. **Upgraded Industrial Staircase Carriages (`add_ramp_staircase` v2)**:
   - Keeps **100% identical** JSON `walkable_surfaces` (`kind: "ramp"`) and side `stair_rail` colliders!
   - Upgrades visuals: solid angled steel C-channel stringer box beams (`0.34m` deep), anti-slip checkered steel treads with high-res `uv_scale=0.95` and thin beveled amber safety nosing lips, **continuous smooth dark-steel underside soffit plate + transverse I-ribs** completely hiding the stepped undersides (eliminates the stretched serrated diamond ceiling seen in `bevy_04`!), and bolted steel top/bottom transition landing plates.
6. **Overhead Suspended Cable Trays & Armored Conduits (`add_cable_tray`)**:
   - Ladder-style perforated dark-steel cable trays (`0.55m` wide with side rails, rungs every `0.6m`, and 3 bundled cylindrical dark-rubber insulated cables resting inside) suspended by vertical threaded rods from ceiling trusses along Atrium East/West (`X = ±12.6, Y = 7.25m`), Courtyard (`X = ±4.5, Y = 4.05m`), and Generator Hall (`X = ±2.8, Y = 7.1m` curving cleanly into the Command Overlook Pack-a-Punch busbar drop!).
7. **Realistic Light-Fixture Assemblies (ZERO Bare Glowing Rectangles!)**:
   - **`add_caged_wall_sconce()`**: Replaces every `lbulb` strip in `add_wall_pilasters_and_trim()`. Bolted cast-steel wall plate (`0.22m × 0.95m`) + angled upper glare cowl + recessed cylindrical frosted glass diffuser (`r = 0.042m`, controlled emissive `2.2–2.8`) + 5 bent steel protective cage hoops + vertical `0.032m` steel electrical conduit pipe connecting straight up to the wall conduit rail (`Y + 2.85m`).
   - **`add_bulkhead_door_beacon()`**: Replaces every `beacon_door` strip above the 4 blast doors. Heavy riveted cast-iron double-beacon housing with slanted visor shroud, wire protective guard bars, recessed dual crimson beacon lenses (`strength = 2.6`), and conduit feed into the transom bulkhead.
   - **`add_drop_ledge_curb()`**: Replaces every blinding bare `drop_strip_w/e/c` bar on Floor +1 catwalks (`Z ∈ [-5.7, -3.1]` at `X = ±9.9`, and `X ∈ [-1.7, +1.7]` at `Z = -12.1`). Low `0.03m` beveled dark-steel edge curb textured with weathered `TexTrimHazardChevron` + 3 recessed hooded micro-LED step-down pips (`0.12m × 0.018m`, recessed under angled steel hoods so they guide eyes to tactical drops without blowing out into white bars!).
   - **`add_overhead_bay_fixture()`**: Industrial twin-tube vapor-tight high-bay luminaire with chamfered reflector hood, twin glass tubes, wire guard basket, and dual rigid steel hanger conduits extending flush all the way into the ceiling/trusses (`Y = 8.4m` or `4.5m`).

---

## 4. Four Hero Environmental Storytelling Zones (+ Secondary Wings)

### Zone 1: Airlock Courtyard (Floor 0 South — `X ∈ [-14, +14]`, `Z ∈ [+6.5, +24.0]`, `Y = 0..4.5m`)
**Visual Identity:** *Breached Military Quarantine Checkpoint* (inspired by *Half-Life: Alyx* Combine checkpoints & *BO1 Five/Der Riese* spawn defenses).  
**Color Temperature:** Warm `3200K` sodium industrial worklight pools contrasted with cold `6500K` spill from the open Atrium shaft ahead and localized emergency crimson near breached airlock seals.
**Hero Architectural Additions (Zero AI Collider Changes):**
- **Overhead Quarantine Security Gantry (`Z = +13.6m`, `Y = 3.15..4.50m`)**: Massive riveted steel portal arch spanning between the existing concrete pillars at `(-6.5, 11.5)` and `(+6.5, 11.5)` (and framing the `Z = 13.6m` checkpoint line!) with angled steel truss beam, mounted surveillance camera pods, weathered stencil signboard (`SECTOR 04 // QUARANTINE CHECKPOINT`), dual downward hooded sodium worklight cages, and hanging armored power loops. Bottom clearance `3.15m` — zero gameplay obstruction.
- **Breached South Airlock Bulkhead Framing (`Z = +24.0m`)**: Recessed monumental double-leaf steel blast-airlock door silhouette embedded into `wall_south_outer` (`X ∈ [-4.5, +4.5]`, `Y = 0..3.9m`) with heavy hydraulic locking rams, jammed/tilted outer steel blast plate (visual relief `<= 0.25m` from wall, behind squad spawns at `Z = 21.5m`), shattered warning bezel, and stenciled `AIRLOCK 04-S // BREACH PROTOCOL` header.
- **Emergency Decontamination Shower Frame**: Industrial galvanized steel pipe-frame decon arch with overhead spray nozzle manifold, yellow/black weathered floor stencil mat (`DECON ZONE`), and steel drainage pan flush with the floor, tucked cleanly into the flanking East/West outer spawn alcoves (`X = -10.5..-8.2, Z = 19.5..21.2` — well outside nav edges `[0,1]`, `[1,4]` and squad spawns!).
- **Reinforced Checkpoint Firing Positions (`Z ≈ 13.6..15.0m`, `X = ±4.1..±5.8`)**: Ground the existing Poly Haven `concrete_road_barrier_02` props with custom modeled stacked burlap sandbag bolsters (beveled sculpted sandbag clusters nestled tight behind the barriers), steel tripod floodlight stands, properly grounded `old_military_crate` (`y = 0.0 + 0.102 * s`) + properly seated `ammo_box` resting flush on top (`y = 0.360 * s_crate + 0.021 * s_ammo`), and subtle floor chevron lane decals + localized wet puddle decals (`roughness = 0.10`) near the decon drain and airlock seal!
- **Pillar Armor & Wall Cabinets**: Upgrade `pil_court_0..3` with chamfered concrete reveal bands, bolted corner steel bumper guards with weathered chevron bumper wraps (`Y = 0.85..1.15m`), and recessed steel safety wall cabinets holding `korean_fire_extinguisher_01` cleanly off the open walkway!

### Zone 2: Central Atrium & Cross-Bridge (3-Story Focal Hero Space — `X ∈ [-14, +14]`, `Z ∈ [-12.0, +6.5]`, `Y = -4.2..+8.4m`)
**Visual Identity:** *Cathedral-Scale Underground Industrial Shaft* (Title Screen Hero Panorama + Central Combat Hub, inspired by *GTFO* vertical shafts & *Dead Space* Engineering).  
**Color Temperature:** Cool `6500K` volumetric overhead shafts through spinning ceiling turbines, deep slate ambient walls, warm amber/crimson edge rim accents on the bridge, cyan underglow rising from the Reactor Vault below, and focused violet altar framing north on Pack-a-Punch Mk.II.
**Hero Architectural Additions:**
- **Overhead Bridge Crane Gantry (`Y = 6.75..7.55m`)**:
  - Dual heavy yellow-weathered/dark-steel longitudinal **Crane Gantry Rails** running along `X = ±11.6m` from `Z = -24.0` to `Z = +10.0`, supported on cantilevered steel corbel brackets bolted to the perimeter pilasters and the 4 massive vertical shaft columns!
  - **Parked Twin-Girder Industrial Bridge Crane** spanning `X = -11.6..+11.6m` at `Z = -2.5m` (directly aligned vertically above the Sub-Level Reactor Core — telling the story of how the reactor core was lowered into the shaft!). Complete with triangulated box-girders, catwalk service grate on top, weathered hazard hoist trolley at `X = +4.2m` (asymmetric off-center placement for dynamic *GTFO* silhouette!), cable drum, and two heavy industrial **Steel Hoist Chains + Hook Block** descending near `X = +4.2m, Z = -2.5m` down to `Y = +3.6m` (high above the bridge and well clear of both catwalks and the Title Camera sightline!).
- **Backlit Industrial Ventilation Louver Bays**: Recessed into the Upper Atrium West & East walls (`X = ±13.95m`, `Y = 5.35..7.10m`, `Z ∈ [-9.5..-5.5]` and `[-2.5..+1.5]`): dark framed ventilation housings filled with 10 angled dark-steel louver blades (`30°` tilt) with subtle cool-steel interior back-glow strips hidden behind the louvers so light leaks dramatically between blades without a single exposed glowing box!
- **Hero Center Cross-Bridge (`X ∈ [-2.4, +2.4]`, `Z ∈ [-12.0, +6.5]`)**:
  - Crisp fine-scaled steel grating deck (`uv_scale = 0.85`, dry satin roughness `0.62–0.78`) bordered by **bolted solid steel side curb plates** (`0.22m` wide), transverse expansion joint strips every `3.0m`, subtle localized wet condensation streaks (`roughness = 0.11`) along the gutter edges, heavy triangulated **Warren Under-Truss** (`Y = -0.36..-1.18m`), and upgraded industrial railings with diagonal wind-brace corner posts and recessed bolted base gussets.
- **4 Monumental Shaft Columns (`pil_vault_0..3` at `(±9.4, -10.0)` and `(±9.4, +5.2)`, `12.6m` tall)**:
  - Multi-tier heavy bolted steel collar rings at `Y = -4.2, 0.0, +4.2, +8.4m`, diagonal steel knee-brace struts tying each column into the catwalk edge girders and roof trusses, vertical armored twin-conduit risers running all 12.6m up the outer faces, and stenciled floor-level markings (`LVL -1`, `LVL 00`, `LVL +1`) readable from across the shaft!
- **Title Screen Sightline Discipline:** Keep `X ∈ [-3.2, +3.2]`, `Y ∈ [0.2, 5.8]`, `Z ∈ [-16.0, +9.0]` completely crisp and unobstructed so the Title Camera frames the 4 armed operators foreground-close on the textured bridge, the Reactor glow plunging beneath the bridge trusses, the crane gantry & volumetric shafts overhead, and the framed Pack-a-Punch Mk.II altar dead-center at the north horizon!

### Zone 3: Upper Command Catwalk & Pack-a-Punch Forge (Floor +1 — `Y = +4.2m`, `Z ∈ [-18.5, +2.0]`)
**Visual Identity:** *Raised Tactical Observation & Aether Weapon-Forge Gallery* (inspired by *Doom 3* Delta Labs & *BO2/BO3* Pack-a-Punch sanctums).  
**Color Temperature:** Cool tactical steel deck illumination (`6200K`), crisp glowing cyan/amber console telemetry screens, and a rich, localized violet/indigo forge pool framing Pack-a-Punch Mk.II (zero muddy neon wash across the entire catwalk!).
**Hero Architectural Additions:**
- **Pack-a-Punch Mk.II Forge Altar (`X = 0.0, Y = 4.2, Z = -16.8`)**:
  - Flush octagonal beveled dark-steel deck riser plate (`+0.022m` visual relief, `r = 2.1m`, zero collision change) ringed by subtle weathered `TexTrimHazardChevron` edge trim.
  - Twin **Armored Overhead Transformer Pylons** flanking the forge against the north railing (`X = ±2.05m, Z = -17.9m, Y = 4.2..8.3m`) connected by an arched steel overhead busbar frame directly above Pack-a-Punch, suspending the central forge spotlight & caged pendant cleanly from real steelwork (`Y = 7.75m`)!
  - **Snaking 3D Floor Power Cables**: 6 thick curved `0.045m`-radius braided rubber-sheathed power cables (generated via smooth Catmull-Rom / cubic Bezier tube sweeps in `bmesh` hugging `Y = 4.23m`, crossing under beveled metal cable-protector ramps!) snaking from the flanking Command Consoles, Server Racks, and North Generator busbar drop straight into the left and right hydraulic intake ports of Pack-a-Punch Mk.II!
- **Angled Tactical Command Consoles (4 Workstations)**:
  - Positioned neatly along the North Command Overlook railing (`Z = -18.15..-17.35`, `X = -8.4..-5.2` and `X = +5.2..+8.4`) facing south across the 3-story Atrium — keeping the entire `Z ∈ [-16.5, -12.0]` main walkway and Pack-a-Punch front approach 100% open!
  - Hard-surface beveled dark-steel sloped control desks with triple angled monitor hoods displaying crisp procedural `TexConsoleTelemetry` screens (Reactor Thermal Schematic, 3-Floor Sector Breach Map, Relay Oscilloscopes), glowing recessed status button banks, physical keyboard decks, and rear armored cable chutes dropping cleanly through the floor deck!
- **Industrial Server Racks (4 Full-Height Racks)**:
  - Positioned flush against the West & East Overlook walls (`X = -13.45` and `+13.45`, `Z = -15.4..-12.6`, `Y = 4.2..6.5m` — safely south of Double Tap `(-12.2, -16.8)` and Speed Cola `(+12.2, -16.8)` and west/east of all walkways!).
  - Perforated `TexServerRackFront` doors with pinpoint status LEDs, side ventilation grilles, and overhead steel cable ladder trays bridging directly from the top of the server racks to the Pack-a-Punch transformer pylons!
- **Reinforced Observation Railing & North Framing**:
  - Upgrade `rail_overlook_n` (`Z = -18.4m`) with structural vertical steel observation mullions rising to the ceiling trusses at `X = ±9.4m` and `X = ±4.2m` plus an overhead glazed steel observation header transom (`Y = 7.1..8.4m`) so looking north across the overlook (`bevy_03` left!) frames the Generator Hall through dramatic steel industrial mullions instead of a flat void!
  - Replace bare `drop_strip_w/e/c` bars with `add_drop_ledge_curb()` (weathered chevron bevel curb + 3 recessed hooded micro-LED pips).
  - Relocate the loose floor fire extinguisher (`bevy_03` bottom-left) cleanly into a recessed bolted wall safety cabinet at `(-13.75, 4.75, -11.2)`.

### Zone 4: Sub-Level Reactor Vault / Warden Boss Pit (Floor -1 — `X ∈ [-14, +14]`, `Z ∈ [-12.5, +7.5]`, `Y = -4.2..0.0m`)
**Visual Identity:** *Heavy Pressurized Plasma Containment Chamber* (Boss Arena, inspired by *Dead Space* Centrifuge / Engine Room & *Doom 3* Reactor Core).  
**Color Temperature:** Deep electric cyan plasma glow radiating horizontally through armored vertical reactor slits, warm molten amber/crimson containment warning underlights flanking the Warden spawn (`Z = -8.5`), and dark wet-metal/matte-aggregate contrast across the arena floor.
**Hero Architectural Additions:**
- **Monumental Multi-Layered Armored Plasma Turbine Reactor (`0.0, -4.2, -2.5`)**:
  - **Collider Invariance:** Outer collision footprint remains bit-exact (`X ∈ [-1.75, +1.75]`, `Z ∈ [-4.25, -0.75]`, `Y ∈ [-4.2, -0.35]`). All lower structural skirt details taper smoothly inside/at the pedestal radius (`r <= 2.38m` below knee or tight to `1.75m` above `Y = -3.8m`).
  - **Stepped 16-Sided Armored Pedestal (`Y = -4.2..-3.40m`)**: Riveted steel blast skirt (`r = 2.25m`), beveled chamfered collar (`r = 1.92m`), weathered chevron perimeter caution band (`TexTrimHazardChevron`), 8 radially-oriented diagonal steel anchor gussets with bolt heads, and 4 pressure-gauge valve manifolds at cardinal quadrants!
  - **8 Radially-Rotated Armored Containment Baffles (`Y = -3.45..-0.42m`)**: FIXED! Each baffle is constructed in local radial space and rotated by `ang = k * pi/4` around `(0, -2.5)` so its curved/tapered beveled armor shield faces outward radially, flanked by twin recessed copper-trimmed cooling louver fins (`r = 1.18..1.66m`). Shields ~62% of the circumference to create razor-sharp vertical glowing plasma slits!
  - **3 Tiered Magnetic Turbine Containment Rings (`Y = -2.95, -2.15, -1.35m`)**: Multi-part beveled dark-iron rotor shrouds (`r = 1.56m`) with recessed copper induction coil torus bands (`mat_copper`), 8 ceramic insulator clamp blocks around each ring, and thin inner cyan specular accent rings!
  - **Shader-Ready Central Plasma Core (`reactor_core_glow` + `LazarusReactorGlassShroud`)**:
    - Named standalone glTF mesh **`reactor_core_glow`** (`r = 0.72m`, `Y = -3.38..-0.45m`, 32-seg smooth cylinder with clean cylindrical UV `U ∈ [0,1], V ∈ [0,1]` inside a clear `>= 0.80m` radial baffle cavity — aligned 1:1 with `@render-eng` #18!) using named material `MatReactorPlasmaShaderTarget` (fallback controlled HDR deep cyan `strength = 2.4`; `@render-eng` binds `reactor_plasma.wgsl` directly to `reactor_core_glow`!).
    - Concentric outer fluted glass containment tube `LazarusReactorGlassShroud` (`r = 0.94m`, low roughness `0.08`, subtle alpha `0.16`) catching dynamic reflections.
  - **4 Massive Curved Coolant Intake Manifolds**:
    - Heavy segmented `0.36m`-diameter industrial steel pipes with bolted flange collars every `1.8m`, elbow bends, analog pressure gauge housings, and red handwheel shutoff valves:
      - **West & East Overhead Coolant Feeds**: Emerge from heavy wall bulkhead collars at `X = ±13.9, Y = -0.95m, Z = -2.5m`, span straight inward at `Y = -0.95m` (leaving **`3.25m` clear headroom** over `Y_SUB = -4.2m` — zero boss or player collision!), curve via bolted 90° elbows directly into the Reactor Upper Collar (`r = 1.95m, Y = -0.75m`)!
      - **North-West & North-East Lower Wall Coolant Risers**: Emerge from the North Vault bulkhead (`Z = -12.0, X = ±4.5m`), run vertically up the riveted blast wall into the ceiling soffit at `Y = -0.65m`, then sweep forward into the Reactor Upper Collar — framing the Lazarus Warden's boss entrance at `(0, -4.2, -8.5)` like a cathedral reactor altar!
- **Flush Recessed Grated Coolant Drainage Trenches (`Y = -4.20m`)**:
  - Octagonal perimeter coolant trench encircling the Reactor (`r = 2.45m..3.25m`) + 4 radial feeder trenches running to the vault walls:
    - Outer beveled steel trench curb frame (`+0.006m` flush) + crisp dark-steel slotted bar grate (`Y = -4.200m`, fine `uv_scale = 1.15`) + dark recessed wet coolant sump (`Y = -4.26m` visual channel with `roughness = 0.08` localized SSR sheen and subtle cyan/emerald coolant tint underneath the grate bars!).
    - Zero change to `slab_reactor_vault` walkable plane (`Y = -4.2m`)!
- **Vault Blast Walls & Grounded Pipe Manifolds**:
  - Heavy riveted steel blast-shield panels (`mat_plate` + vertical bolt ribs + `TexDecalWallStencils` `"SUB-LEVEL -1 // REACTOR CONTAINMENT"`) lining the North (`Z = -12.0`), South (`Z = +7.2`), West (`X = -13.9`), and East (`X = +13.9`) vault walls.
  - Fix all 4 Vault `modular_industrial_pipes_01` props from `y = -4.2` -> `y = -4.2 + 0.977 * scale` (grounded cleanly with modeled steel wall-clamp straps and concrete base collars — no more half-buried U-hooks!), plus asymmetric barrel/crate maintenance clusters with oil-drip wet puddles (`roughness = 0.10`)!

### Secondary Wings (Floor 0 — West Armory, East Bio-Lab, North Generator Hall)
- **West Armory (`X ∈ [-22, -14]`, `Z ∈ [-8, +18]`)**: Flush wall-mounted armored weapon locker banks (`X = -21.7m`), ballistic steel plate storage racks, overhead warm-amber caged worklights, stenciled `ARMORY // SEC-04` wall decals, grounded ammo/crate pallets, and beveled blast-door bulkhead framing around both doorways (`Z = +14.5` and `Z = -3.5`).
- **East Bio-Containment Lab (`X ∈ [+14, +22]`, `Z ∈ [-8, +18]`)**: Upgrade all 3 Bio-Containment Specimen Vats (`X = 20.4, Z = 7.5, 2.0, -3.5`): multi-layered translucent glass outer cylinder (`alpha = 0.28, roughness = 0.08`) over a dimmer bio-luminescent fluid core (`strength = 2.2`, never blown-out solid green!), internal structural specimen tether cage + dark organic silhouette core inside, overhead flexible filtration tubes connecting each vat cap straight into the ceiling bio-scrubber duct, floor drain grates underneath, and `BSL-4 // BIO-CONTAINMENT` wall/floor stencils!
- **North Generator Hall (`X ∈ [-14, +14]`, `Z ∈ [-28, -12]`)**: Heavy riveted high-voltage transformer cabinets lining `Z = -27.7m` flanking the Power Switch (`0.0, 0.0, -26.8`), overhead steel insulator busbar rack carrying 3 thick insulated power conduits straight up `Z = -27.6m` and across the ceiling (`Y = 7.5m`) directly into the Pack-a-Punch Forge on Floor +1 (clear diegetic leading lines connecting Power -> Pack-a-Punch!), and framed structural bracing around the Vault Descent Ramps (`ramp_down_west/east`).

---

## 5. PBR Material Calibration, UV Discipline & GLB Optimization Pipeline

### 5.1 Master PBR Material Calibration Table (Real `arm.jpg` ORM Packing!)

Every architectural material uses **Blender glTF ORM packing** via `ShaderNodeSeparateColor` on our existing Poly Haven `arm.jpg` textures:
- `arm.jpg [R]` -> `glTF Material Output` (`Occlusion`) -> **Free baked micro-Ambient Occlusion** in Bevy 0.15!
- `arm.jpg [G]` -> clamped `Math(MULTIPLY)` / `MapRange` -> `Principled BSDF.Roughness` (**calibrated against `@render-eng` #18 SSR threshold `0.22` & 8-mip GGX IBL!**)
- `arm.jpg [B]` (or calibrated override) -> `Principled BSDF.Metallic`

| Material Name | Poly Haven Folder | Tint (Linear RGB) | Roughness Calib. (Effective Range) | Metallic | Normal Str. | World UV Scale (tiles/m) | SSR Behavior & Role |
|---|---|---|---|---:|---:|---:|---|
| `MatBunkerConcreteWall` | `concrete_wall_006` | `(0.52, 0.55, 0.58)` | `0.78–0.90` (mult `1.00`) | `0.00` | `1.10` | `0.26` | Matte poured bunker walls, coves, pillars |
| `MatBunkerConcreteFloor` | `concrete_floor_damaged_01` | `(0.48, 0.51, 0.54)` | **`0.74–0.90`** (mult `0.94`) | `0.00` | `1.05` | `0.25` | **DRY matte concrete** (kills ice-rink mirror!) |
| `MatVaultAsphalt` | `asphalt_02` | `(0.38, 0.42, 0.46)` | **`0.72–0.88`** (mult `0.92`) | `0.00` | `1.15` | `0.28` | Matte aggregate Reactor Vault boss arena floor |
| `MatHeavySteelPlate` | `metal_plate_02` | `(0.42, 0.46, 0.52)` | **`0.42–0.56`** (mult `0.62`) | `0.78` | `0.95` | `0.42` | Brushed/painted deck plate (8-mip IBL satin sheen, above `0.22` SSR!) |
| `MatCatwalkGrate` | `metal_grate_rusty` | `(0.50, 0.54, 0.58)` | **`0.46–0.64`** (mult `0.66`) | `0.78` | `1.00` | **`0.85`** | Crisp fine steel grating (kills giant lugs & moiré!) |
| `MatStructuralSteel` | `metal_plate_02` | `(0.22, 0.25, 0.29)` | **`0.38–0.52`** (mult `0.56`) | `0.84` | `0.90` | `0.55` | I-beams, trusses, pilasters, railings, under-soffits |
| `MatCorrodedBulkhead` | `rust_coarse_01` | `(0.50, 0.42, 0.36)` | `0.72–0.88` (mult `0.90`) | `0.52` | `1.10` | `0.36` | Rusted transoms, blast trim, weathered plinths |
| `MatCorrugatedDuct` | `corrugated_iron_02` | `(0.42, 0.46, 0.50)` | `0.44–0.58` (mult `0.62`) | `0.80` | `0.95` | `0.32` | Overhead HVAC ductwork & louver housings |
| `MatBrushedRailTrim` | `metal_plate_02` | `(0.48, 0.44, 0.36)` | **`0.38–0.48`** (mult `0.48`) | `0.82` | `0.75` | `0.65` | Handrail tops & worn edge caps (catches crisp IBL rim!) |
| `MatCopperInductor` | `metal_plate_02` | `(0.74, 0.42, 0.20)` | `0.28–0.40` (mult `0.40`) | `0.92` | `0.60` | `0.90` | Reactor coils, busbars, PaP Tesla coils |
| `MatRubberCable` | `asphalt_02` | `(0.10, 0.11, 0.13)` | `0.72–0.84` (mult `0.86`) | `0.04` | `0.65` | `1.40` | Snaking PaP floor power cables & cable-tray bundles |
| `MatWetPuddleSSR` | `concrete_floor_damaged_01` | `(0.18, 0.21, 0.24)` | **`0.08–0.16`** (clamp) | `0.06` | `0.30` | `0.45` | **Localized irregular puddles & sunken drain sumps (strictly `< 0.22` SSR!)** |
| `MatHazardChevron` | *Procedural `TexTrimHazardChevron`* | `(1.0, 1.0, 1.0)` | `0.58–0.78` (mapped) | `0.18` | `0.80` | Face-fit | Weathered black/ochre warning curbs, gantry, reactor skirt |
| `MatReactorGlass` | Glass dielectric | `(0.26, 0.58, 0.68)` | `0.08` | `0.05` | `0.00` | `1.0` | `Alpha = 0.18` `BLEND` Reactor & Bio-Vat glass shells |

### 5.2 Controlled HDR Emissive Calibration (Zero ACES White-Clipping!)
Every emissive surface is toned down from `3.6–9.5` into rich, non-clipping HDR values (`2.0–3.0`) housed strictly inside physical metal cages/shrouds:
- `MatReactorPlasmaShaderTarget` (Core): Base `(0.04, 0.56, 0.84)`, Emissive `(0.04, 0.62, 0.92)`, Strength `2.4` *(replaced at runtime by `@render-eng`'s `reactor_plasma.wgsl`)*
- `MatGlowBioFluid`: `(0.06, 0.68, 0.30)`, Strength `2.1` (inside multi-ribbed translucent Bio-Vat glass)
- `MatGlowSodiumTube`: `(0.98, 0.62, 0.22)`, Strength `2.6` (inside caged Courtyard/Armory sconces & high-bays)
- `MatGlowMercuryTube`: `(0.62, 0.80, 0.98)`, Strength `2.5` (inside caged Atrium/Overlook sconces & louvered vents)
- `MatGlowBeaconRed`: `(0.96, 0.10, 0.08)`, Strength `2.8` (inside hooded cast-iron blast-door & Vault beacons)
- `MatGlowAmberPip`: `(0.96, 0.48, 0.06)`, Strength `2.4` (tiny recessed drop-ledge micro-LED pips only!)

### 5.3 Localized Organic Wet Puddle & Per-Vertex Contact AO (`COLOR_0`) Systems
1. **Localized Wet Puddles (`add_organic_puddle`)**:
   - Instead of making whole floors shiny, generate 12–16 **irregular 14-vertex organic multi-lobed puddle polygons** (`r = 0.9m..2.6m`, `y = floor_y + 0.004m`, `MatWetPuddleSSR` with `ALPHA_BLEND` feathered edge via radial vertex alpha or procedural soft-edge alpha mask!) placed ONLY where physically motivated:
     - Underneath the Courtyard decon shower drain & breached airlock (`(-9.4, 0, 20.3)`, `(0.8, 0, 22.1)`)
     - Beneath the overhead HVAC duct drip seams along the Center Bridge curbs (`(±1.5, 0, -1.8)`, `(±1.4, 0, 3.2)`)
     - Inside the recessed Reactor Vault coolant drainage trenches (`Y = -4.25m`) and next to leaking pipe manifolds (`(-11.8, -4.2, -2.5)`, `(11.8, -4.2, -2.5)`)
     - Near the East Bio-Lab specimen vats (`(18.6, 0, 2.2)`).
   - Result: crisp, motivated *Half-Life: Alyx* SSR reflections in puddles surrounded by dry, gritty matte concrete!
2. **Per-Vertex Baked Contact AO & Wall-Height Grime (`bake_vertex_ao_grime`)**:
   - Before exporting each merged zone mesh, create a `CORNER` `BYTE_COLOR` attribute (`COLOR_0`) on every architectural concrete/steel mesh:
     - **Wall-to-floor damp grime ramp:** `0.56` RGB multiplier at `y == floor_y` ramping smoothly over `0.85m` to `1.00`.
     - **Wall-to-ceiling cove darkening:** `0.70` RGB multiplier within `0.55m` of ceiling planes.
     - **Under-slab shadow occlusion:** `0.62` RGB multiplier on all soffit / under-truss / stairwell faces.
   - Bevy 0.15 `StandardMaterial` multiplies glTF `COLOR_0` natively with zero shader cost, grounding every corner and eliminating clean CGI tiling!

### 5.4 Five Deterministic `numpy`-Synthesized Procedural Textures (Zero Downloads, ~420 KB Total)
Synthesized directly inside Blender 5.3 via `numpy 2.3.4` -> `bpy.data.images.new()` -> `pixels.foreach_set()` -> `pack()`:
1. **`TexTrimHazardChevron` (`512×512` Diffuse + Roughness + Normal):** 45° black & weathered ochre stripes with chipped paint masks, micro-scratches, and oil grime along edges.
2. **`TexDecalFloorMarkings` (`1024×1024` RGBA Alpha-Blend):** 2×2 modular floor stencil atlas:
   - Quadrant A: Quarantine dashed lane stripes + `"SECTOR 04 // QUARANTINE"`
   - Quadrant B: Weathered yellow/black safety perimeter border for drop ledges & decon mat
   - Quadrant C: `"BSL-4 // BIOHAZARD"` containment floor ring stencil
   - Quadrant D: Dark oil/soot/rust floor drain & leak splatter decal!
3. **`TexDecalWallStencils` (`1024×512` RGBA Alpha-Blend):** 4×2 bulkhead stencil & rust-leak atlas (`"AIRLOCK 04"`, `"ARMORY"`, `"BIO-LAB BSL-4"`, `"REACTOR VAULT -1"`, `"COMMAND DECK +1"`, `"HIGH VOLTAGE"`, plus vertical bolted rust drip streaks placed beneath ducts and wall pipes!).
4. **`TexConsoleTelemetry` (`1024×512` Emissive + Dark-Glass Base):** 2×2 tactical CRT/LCD screen atlas with dark scanlines and crisp pixel-drawn graphics:
   - Screen 0: Concentric Plasma Reactor Core thermal plot (cyan/amber)
   - Screen 1: 3-Floor Facility Wireframe Map with flashing Sub-Level `-1` breach alert (cyan/red)
   - Screen 2: 3-Relay Grid Voltage Oscilloscope waveforms (emerald/cyan)
   - Screen 3: Pack-a-Punch Mk.II Aether Harmonic Accelerator readout (violet/cyan — reused on PaP marquee & diagnostic screen!).
5. **`TexServerRackFront` (`512×512` Diffuse + Normal + Emissive):** Perforated charcoal steel rack door mesh, U-slot drive bay lines, brushed rack handles, and sparse pinpoint amber/emerald/cyan status LEDs.

### 5.5 Blender 5.3 Image Compression Fix & Static Mesh Zone-Batching
**Fixing the 50.15 MB GLB Bloat Bug & `build_pro_assets.py` Unloaded-Pack Bug:**
```python
def load_resized_pbr_image(path: Path, max_dim: int = 1024, colorspace: str = "sRGB") -> bpy.types.Image | None:
    if not path.exists():
        return None
    cache_key = (str(path.resolve()), max_dim, colorspace)
    if cache_key in IMG_CACHE:
        return IMG_CACHE[cache_key]
    src = bpy.data.images.load(str(path), check_existing=False)
    # MANDATORY: force full pixel buffer decode BEFORE img.scale()!
    _ = src.pixels[0]
    w, h = src.size[0], src.size[1]
    if w > max_dim or h > max_dim:
        src.scale(min(w, max_dim), min(h, max_dim))
        w, h = src.size[0], src.size[1]
    # Copy resized float buffer into a FRESH generated image so Blender glTF exporter
    # compresses the true 1024x1024 buffer at JPEG Q84 instead of dumping the raw 2K disk stream!
    buf = np.empty(w * h * 4, dtype=np.float32)
    src.pixels.foreach_get(buf)
    dst = bpy.data.images.new(name=f"{path.parent.name}_{path.stem}_{max_dim}", width=w, height=h, alpha=False)
    dst.colorspace_settings.name = colorspace
    dst.pixels.foreach_set(buf)
    dst.pack()
    bpy.data.images.remove(src)
    IMG_CACHE[cache_key] = dst
    return dst
```
- **Expected Result:**
  - `facility_lazarus.glb` shrinks from **50.15 MB -> ~9–12 MB** (even WITH 5× richer architectural geometry + 5 procedural decal/telemetry atlases!) because 7 ORM maps + 7 diffuse + 7 normal at 1024×1024 JPEG Q84–88 = ~6.5 MB total!
  - Zero risk of black/unloaded packed images anywhere in `build_facility_lazarus.py` OR `build_pro_assets.py`.

**Static Mesh Zone-Batching (723 Draw Calls -> ~45 Frustum-Cullable Draw Calls):**
- Group static architectural geometry into **8 spatial frustum-culling zones** (`Zone_Courtyard`, `Zone_Atrium`, `Zone_Bridge`, `Zone_Catwalks`, `Zone_Overlook`, `Zone_Vault`, `Zone_Armory`, `Zone_BioLab`, `Zone_Generator`), joining static objects that share the same material within each zone into single multi-part `bmesh` meshes before export (baking world transforms + world-space UVs + `COLOR_0` contact AO).
- Keep shader-target hero meshes (`reactor_core_glow`, `LazarusReactorGlassShroud`) as **standalone named glTF nodes** so `@render-eng` can match them by `Name` cleanly!

### 5.6 Grounded Poly Haven Prop Pivot & Placement Corrections
Verified directly from each prop's glTF `POSITION` accessor `min`/`max`:

| Poly Haven Prop | Native Dims `(X, Y, Z)` m | `minY` / `maxY` m | Legacy Bug | Phase 2 Grounded Placement Formula |
|---|---:|---:|---|---|
| `modular_industrial_pipes_01` | `0.61 × 1.96 × 0.31` | `-0.977 / +0.977` | Placed at `y = floor_y` -> **sunk 1m into floor!** | `y = floor_y + 0.977 * scale` (+ wall steel bracket collars) |
| `old_military_crate` | `0.93 × 0.36 × 0.68` | `-0.102 / +0.258` | Placed at `y = floor_y` -> sunk 12cm; stacked ammo floated! | `y = floor_y + 0.102 * scale` (top surface = `floor_y + 0.360 * scale`) |
| `ammo_box` | `0.09 × 0.18 × 0.26` | `-0.021 / +0.159` | Placed at `y = +0.68` -> **floated 38cm in mid-air!** | On floor: `floor_y + 0.021 * s`; On crate: `floor_y + 0.360 * s_crate + 0.021 * s_ammo` |
| `caged_hanging_light` | `1.16 × 0.75 × 0.32` | `-0.750 / 0.000` | Placed at `y = 7.85, s=2.1` -> floated below 8.4m ceiling & clipped fan! | Mount flush to ceiling/beam underside: `y = beam_bottom_y` (`7.55m` or `4.50m`), `s = 1.15–1.35`, clear of fans (`Z = 2.2, -6.5`) |
| `concrete_road_barrier_02` | `1.57 × 1.11 × 0.44` | `-0.003 / +1.109` | Isolated bare grey blocks on mirror floor | `y = floor_y + 0.003 * s`, reinforced with sculpted sandbags + crate nests + hazard floor chevrons |
| `Barrel_01` | `0.56 × 0.88 × 0.56` | `-0.007 / +0.873` | Isolated bright cherry-red drums in Vault | `y = floor_y + 0.007 * s`, grouped in believable 2–3 barrel maintenance clusters with containment pallets & oil puddles |
| `industrial_wall_lamp` | `0.27 × 0.43 × 0.14` | `-0.215 / +0.215` | Mounted on bare walls without wiring | Flush to wall pilasters (`±13.72m`), backed by modeled steel junction boxes + vertical conduit pipes |
| `korean_fire_extinguisher_01` | `0.28 × 0.66 × 0.37` | `0.000 / +0.659` | Loose in middle of Upper Catwalk walkway (`bevy_03`) | Mounted inside recessed bolted wall safety brackets/alcoves (`scale = 0.95`) off open traffic lanes |

---

## 6. Hero Asset Overhaul (`assets_pipeline/build_pro_assets.py`)

All hero models will use `load_resized_pbr_image()` (fixing the missing `_ = img.pixels[0]` bug and ORM packing) and render updated 640×640 studio verification previews to `scratch/pro_previews/`:

| Asset Path | Status | AAA Hard-Surface Upgrade Spec | Origin & Scale Contract |
|---|---|---|---|
| `models/hero/pack_a_punch_mk2.glb` | **Upgrade** | Replace stretched chunky `FrontVentGrate` with fine louvered dark-steel vent slats (`uv_scale=2.2`); replace blown-out flat white marquee & screen with `TexConsoleTelemetry` (Screen 3) framed in recessed dark-steel bezels; add hydraulic collar clamps, braided side hoses, pressure gauges, riveted gunmetal corner plates, weathered `TexTrimHazardChevron` base strip, multi-ribbed ceramic Tesla insulators; expose named node **`PaP_AetherCoreMesh`** (mat `MatPaPFieldShaderTarget`) for `@render-eng`'s `pap_aether.wgsl`! | Base at `Y = 0.0`, `1.62m (W) × 2.48m (H) × 1.06m (D)`, faces `+Z` (south toward Atrium!) |
| `models/hero/containment_relay.glb` | **Upgrade** | Replace flat yellow base ring with weathered `TexTrimHazardChevron`; fix stabilizer feet corner clipping with bolted steel base flange brackets & floor cable junction ports; add segmented spiral copper emitter armature inside the translucent glass chamber + named **`Relay_PlasmaCoreMesh`** (controlled cyan HDR `2.4`) so core never clips flat white; add beveled top telemetry dish + caged beacon crown. | Base at `Y = 0.0`, `1.52m × 2.88m × 1.52m` |
| `models/hero/blast_door_heavy.glb` | **NEW** | Replaces bare brown cuboid + flat yellow bar in `core::world`! Heavy riveted dark-steel armored blast bulkhead with raised diagonal X-brace girder ribs, recessed hydraulic bolt locks on left/right edges, bolted inspection louver panel, weathered stenciled `TexTrimHazardChevron` center band, hooded status LED lens, and rubber perimeter seal gasket. | **Centered at `(0, 0, 0)`** spanning `0.55m (X) × 3.50m (Y) × 4.00m (Z)` (exact 1:1 drop-in for `BlastDoorVisual`!) |
| `models/hero/power_switch_console.glb` | **NEW** | Replaces two bare cuboids at `power_switch (0, 0, -26.8)`! Heavy bolted dark-steel high-voltage switchgear cabinet with recessed copper dual-blade knife throw switch + red insulated grip handle, dual backlit analog voltmeter/ammeter gauges (`TexConsoleTelemetry`), caged emergency warning beacon on top, and dual vertical armored busbar risers. | Base at `Y = 0.0`, `1.10m (W) × 2.25m (H) × 0.56m (D)`, faces `+Z` |
| `models/hero/perk_machine_pbr.glb` | **NEW** | Replaces 0-texture `models/legacy/perk_machine.glb`! Riveted weathered dark-steel retro-industrial military containment dispenser using Poly Haven steel/rust PBR + recessed illuminated glass canister showcase + beveled marquee visor + bolted side compressor coils + side dispensing bay. | Base at `Y = 0.0`, `1.02m (W) × 2.25m (H) × 0.88m (D)` (exact match to legacy bounds!) |
| `models/hero/lazarus_warden.glb` | **Coord. w/ `@anim-eng`** | Fix `WardenChestPlate` torso-clipping artifact (offset forward `+0.05m` with beveled collar flange seating cleanly over `Spine2` sternum), replace flat yellow pauldron bars with weathered `TexTrimHazardChevron` armor trim, darken & matte-weather the glossy chocolate-brown base armor into battle-scarred blackened gunmetal iron (`metallic=0.82, roughness=0.46`). Preserve exact armature & animation clips untouched for `@anim-eng`! | Exact existing `2.75m` rigged skeleton & animation indices preserved |

---

## 7. Ironclad AI Compatibility & Parity Guarantee (`GEN 550 v5 ADAPTABLE TarMAC`)

`gpu_trainer/train_multimap_v5.py` and `native/src/map.rs` consume `facility_lazarus.json` as the single source of truth for 3-floor physics, 12-ray 3D Lidar, bullet LoS, and 37-node multi-floor A* routing.

### 7.1 Immutable JSON Keys (Bit-Exact Verification Gate)
In Phase 2, `build_facility_lazarus.py` will include an **automated parity assertion** comparing the newly exported `facility_lazarus.json` against a frozen baseline snapshot before succeeding:
- `bounds`: **100% identical**
- `walkable_surfaces` (18 flat + 4 ramp entries): **100% identical** (all coordinates, slopes, floor indices)
- `colliders` (61 structural entries: 8 `stair_rail`, 15 `railing`, 24 `wall`, 10 `pillar`, 1 `reactor_core`, 3 Bio-Vat `prop`): **100% identical** (zero added, removed, or resized colliders!)
- `doors` (4 entries): **100% identical**
- `nav_nodes` (37 entries) & `nav_edges` (48 entries): **100% identical**
- `squad_spawns`, `zombie_spawns`, `power_switch`, `pack_a_punch`, `relays`, `warden_spawn`, `wall_buys`, `perks`: **100% identical**
- **Allowed Mutable JSON Keys (Visual Only — Never Read by AI/CUDA):**
  - `lights` (tuned coordinates/intensities/colors synchronized with `@render-eng` and seated directly inside modeled fixtures)
  - `props` (upgraded grounded Poly Haven prop coordinates with exact `minY` fixes and storytelling clusters outside nav corridors)

### 7.2 Spatial Clearance Envelopes (Zero Visual-vs-Collision Mismatch)
- **Vertical Headroom:** All overhead beams, trusses, bridge under-trusses, crane chains, gantry arches, and Vault coolant manifolds maintain:
  - Courtyard / Armory / Bio-Lab (`Y_GND = 0.0`): clear headroom `>= 3.10m`
  - Sub-Level Reactor Vault (`Y_SUB = -4.2`): clear headroom `>= 3.02m` (safely clears the `2.75m` Lazarus Warden!)
  - Upper Catwalks / Overlook (`Y_UP = +4.2`): clear headroom `>= 2.95m`
- **Horizontal Walkways:** All decorative wall pilasters, wainscoting, consoles (`Z ∈ [-18.15, -17.35]`), server racks (`|X| >= 13.35`), sandbags (hugging existing barriers), and cable bundles stay cleanly outside every operator/bot path and door threshold.
- **Flush Floor Details:** Drainage trenches, floor decals, organic wet puddles, and PaP riser trim stay within `±0.022m` of floor height so character feet never clip or hover.

---

## 8. Cross-Team Interface Contracts (M1 Coordination)

### 8.1 Contract with `@render-eng` (`native/src/render_fx.rs` & 3D WGSL Shaders)
1. **Named Shader-Target Nodes & Materials in `.glb`:**
   - `facility_lazarus.glb`:
     - Node **`reactor_core_glow`** (Material `MatReactorPlasmaShaderTarget`) -> target for `reactor_plasma.wgsl` (clean cylindrical UVs `U ∈ [0,1], V ∈ [0,1]`, world `(0.0, -3.38..-0.45, -2.5)`, `r = 0.72m`, clear `>= 0.80m` inner baffle cavity — aligned 1:1 with #18!).
     - Node `LazarusReactorGlassShroud` -> transparent refractive containment sleeve (`r = 0.94m`).
   - `pack_a_punch_mk2.glb`:
     - Node `PaP_AetherCoreMesh` (Material `MatPaPFieldShaderTarget`) -> target for `aether_field.wgsl`.
   - `containment_relay.glb`:
     - Node `Relay_PlasmaCoreMesh` -> optional plasma pulse hook.
2. **Exact Environmental VFX Anchor Coordinates (for `steam_vent.wgsl` & `electric_arc.wgsl`):**
   - **Steam / Coolant Floor Grate Vents (Floor -1 Reactor Trench & Atrium):**
     - `(-2.85, -4.18, -2.50)`, `(2.85, -4.18, -2.50)`, `(0.0, -4.18, -5.35)`, `(0.0, -4.18, +0.35)` (Vault reactor coolant grates)
     - `(-13.4, 0.15, 7.8)`, `(13.4, 0.15, 7.8)` (Atrium pipe manifold relief valves)
     - `(-9.5, 0.10, 20.3)` (Courtyard decon drain steam)
   - **Exposed Sparking Electrical Conduit Anchors (`electric_arc.wgsl`):**
     - `(0.0, 3.35, 13.6)` (Breached Courtyard quarantine gantry junction)
     - `(-13.7, 3.55, 14.5)` & `(13.7, 3.55, 14.5)` (Damaged Armory/Bio-Lab blast-door transoms)
     - `(-2.05, 6.45, -17.85)` & `(2.05, 6.45, -17.85)` (Pack-a-Punch overhead transformer pylons)
3. **Roughness / SSR Handoff (Aligned with #18 `SSR threshold = 0.22` & 8-mip GGX IBL):** Dry concrete (`0.72–0.90`) and brushed steel (`0.38–0.56`) sit cleanly above `0.22` SSR while catching soft GGX specular lobes; ONLY `MatWetPuddleSSR` (`0.08–0.16`) and sunken drain sumps (`0.08`) trigger real-time SSR reflections!
4. **Fixture-Aligned Lighting:** Every light in `facility_lazarus.json["lights"]` will be positioned inside a modeled caged high-bay luminaire, wall sconce, or reactor baffle cavity; note that East Bio-Lab (`X = +18`) and West Armory (`X = -18`) point lights should use tighter `range` (`11.0–13.0m`) or shadows in `render_fx.rs` so green Bio-Lab glow does NOT bleed through `wall_part_e` onto the Courtyard concrete floor (as seen in `bevy_02`).

### 8.2 Contract with `@architect` (`native/src/core/world.rs`)
- Zero required breaking changes to `map.rs` or `facility_lazarus.json` schema.
- **Optional Drop-In Upgrade in `core::world` (M1):** When present on disk (`assets_dir.join("models/hero/...")`), `core::world` can spawn:
  - `models/hero/blast_door_heavy.glb` for each `BlastDoorVisual` (exact `0.55×3.5×4.0m` centered mesh — replaces flat brown cuboid + yellow stripe!)
  - `models/hero/power_switch_console.glb` for `PowerSwitchVisual` (replaces 2 cuboids!)
  - `models/hero/perk_machine_pbr.glb` for `PerkMachineVisual` (replaces untextured `legacy/perk_machine.glb`!)
  - Fallback to existing geometry if not yet built so M0 compiles cleanly on day one!

### 8.3 Contract with `@anim-eng`
- `@env-artist` owns `build_pro_assets.py` for static hero props (`pack_a_punch_mk2`, `containment_relay`, `blast_door_heavy`, `power_switch_console`, `perk_machine_pbr`) and will coordinate any cosmetic mesh/material cleanup on `lazarus_warden.glb` so `@anim-eng`'s bone hierarchy and animation clip indices remain 100% untouched.

---

## 9. Phase 2 Execution & Verification Plan (Milestone M1)

1. **Step 1 — Upgrade `assets_pipeline/build_pro_assets.py`**:
   - Implement `load_resized_pbr_image()` (mandatory `_ = src.pixels[0]` + fresh packed buffer + ORM AO channel) + deterministic `numpy` procedural textures (`TexTrimHazardChevron`, `TexConsoleTelemetry`).
   - Rebuild `pack_a_punch_mk2.glb` (`PaP_AetherCoreMesh`), `containment_relay.glb` (`Relay_PlasmaCoreMesh`), and build new `blast_door_heavy.glb`, `power_switch_console.glb`, `perk_machine_pbr.glb` (+ Warden chest/pauldron cleanup coordinated with `@anim-eng`).
   - Visually inspect ALL rendered 640×640 studio previews via `read_file` before advancing.
2. **Step 2 — Rebuild `assets_pipeline/build_facility_lazarus.py`**:
   - Implement ORM AO+Roughness+Metallic material pipeline, dry-vs-wet roughness calibration, `numpy` procedural decal/stencil/telemetry/rack atlases, and `COLOR_0` contact AO vertex painting.
   - Build full architectural kit (crown coves, floor plinths, Warren roof trusses, overhead bridge crane + hoist chains, Center Bridge triangulated under-truss with `3.02m` Vault clearance, catwalk cantilever knee-braces, smooth staircase under-soffits, backlit louver bays, caged light fixtures, recessed chevron drop-ledge curbs).
   - Build all 4 Environmental Storytelling Zones + 3 Secondary Wings (Quarantine Courtyard gantry/decon/sandbags, Cathedral Atrium, Command Overlook consoles/server racks/snaking PaP power cables, radial Armored Plasma Turbine Reactor + 4 coolant intake manifolds + flush grated coolant drainage trenches).
   - Fix all 8 Poly Haven prop `minY` pivot offsets, add organic localized wet puddles, and enable per-zone static mesh batching (**723 -> ~45 draw calls**).
   - Run automated JSON AI-parity assertion (`walkable_surfaces`, `colliders`, `doors`, `nav_nodes`, `nav_edges`, landmarks **100% bit-exact**), verify GLB size (`<= 14 MB`), and inspect Blender preview renders + hand off to `@render-eng`, `@build-verifier`, and `@visual-critic` for **Visual Critic Gate #1**!
