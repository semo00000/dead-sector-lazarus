# DEAD SECTOR: Project Lazarus — Modern AAA HUD, UI & Motion Design Bible

**Owner:** `@ui-designer` (Principal AAA UI/UX & Motion Designer)  
**Target Engine:** Rust + Bevy `0.15.3` (`bevy_ui`, `UiMaterial`, `MaterialNode`, WGSL / Naga)  
**Design Pillars:** *Call of Duty: Black Ops 6 Zombies* • *Modern Warfare III* • *GTFO*  
**Scope:**
- **Rust UI Architecture:** `native/src/ui/` (complete modular replacement of legacy `native/src/hud.rs`)
- **UI WGSL Shaders:** `native/assets/shaders/` (`tactical_panel.wgsl`, `plasma_bar.wgsl`, `damage_arc.wgsl`, `reticle_sdf.wgsl`, `sdf_icon.wgsl`, `vignette_fx.wgsl`)

---

## 1. Forensic Audit of Legacy UI (`hud.rs` & Baseline `bevy_01..04.png`)

Auditing the existing 1,921-line `native/src/hud.rs`, `tactical_panel.wgsl`, `plasma_bar.wgsl`, and live Vulkan captures (`bevy_01_title_atrium.png` through `bevy_04_warden_reactor_vault.png`) plus `@visual-critic`'s baseline gap audit (#11) identified seven root-cause failures that make the legacy UI read as an indie prototype:

| Area | Legacy Failure (Root Cause) | AAA Rebuild Resolution |
|---|---|---|
| **Title Screen (`bevy_01`)** | 3 equal-width flat horizontal boxes span the bottom edge, fighting the central Atrium bridge; `PROJECT LAZARUS` blurs into the dark railing; `DEAD SECTOR` crowds card `01`; plain-text keybind footer lacks keycaps; zero hover framing motion. | **Left-anchored asymmetric CoD command stack** (`width: 390px`) leaving the central & right 65% of the live 3D Atrium & 4 armed operators unobstructed. Distinct Primary CTA (`CO-OP WITH 3 AI`) vs. secondary mode rows (`4-AI TARMAC SQUAD`, `PLAY SOLO`), subtle title camera framing pull on hover, chamfered keycap badges, and clean left-side atmospheric scrim. |
| **Pause / Settings (`ESC`)** | `game.rs` silently unlocks cursor on 1st `ESC` with zero UI, then destroys the entire match on 2nd `ESC`. Zero sensitivity/FOV/HUD settings. | **Flat AAA Tactical Pause Overlay (`ESC`)** (`GlobalZIndex(60)`) with dark smoked-glass backdrop, instant **Resume / Restart Match / Return to Lobby**, interactive **Mouse Sensitivity**, **Base FOV**, **Flashlight**, **TarMAC Drawer**, and **HUD Opacity** controls. |
| **Combat Feedback (`bevy_02..04`)** | Static 5-box crosshair with no contrast halo; 12 blocky 3×3px divs pretending to be an X hitmarker; zero directional damage indicator; zero reload indicator; zero perk tray despite `OperatorState` tracking all 4 perks; no weapon class icon or PaP tier pips. | **100% GPU SDF Combat Suite**: `damage_arc.wgsl` (360° 4-slot directional threat crescents), `reticle_sdf.wgsl` (dark-outlined dynamic weapon-class reticle + animated double-tick crimson headshot hitmarker + radial reload arc with tactical notch), `sdf_icon.wgsl` (crisp Perk Badge Tray, Weapon Class Silhouette, PaP Crystal Pips, Field Upgrade glyph). |
| **Contrast & Spacing (`bevy_02..04`)** | Bottom-left `03 HOSTILES` crowds armor plates; dim steel zone text (`SUB-LEVEL REACTOR VAULT (-4m)`) disappears over bright concrete (`bevy_04`); Top-left chamfer plate turns muddy grey over bright Reactor glow; Boss Bar lacks emblem, phase ticks, and ghost damage trail. | **GPU `vignette_fx.wgsl`** provides smooth adaptive dark corner scrims + deeper obsidian plate base (`#06090E` @ `0.88` alpha); disciplined 8px vertical rhythm; upgraded `plasma_bar.wgsl` with **ghost damage-lag drain trail**, Boss Phase II/III vertical tick marks, and SDF Warden Threat Emblem. |
| **TarMAC 4x4 Matrix (`bevy_02..04`)** | Missing column headers (`ALP/BRV/CHR/DLT`) so attention weights are unreadable; cells use flat low-contrast mid-blue; no live neural intent indicator; abrupt pop hide/show on `[N]`. | Full row + column callsign headers, **perceptual 4-stop thermal/cyan heat ramp** with peak-attention highlight border, live neural intent tag (`COMBAT` / `RELAY` / `REVIVE` / `KITE` / `LOOT`) per operator, and smooth spring slide-collapse drawer on `[N]`. |
| **3D-to-2D Diegetic Markers (`bevy_02..04`)** | Hardcoded 1440×900 clamp bounds (`310..1130`, `84..710`) break on resize; bare unrotated squares (`11x11px`); zero off-screen directional edge arrows; `WARDEN 9m` / `DELTA 9m` stack on top of each other right in the aiming lane (`bevy_04`). | Dynamic `Camera::logical_viewport_size()` safe-zone clamping outside all 4 HUD corners + Boss Bar; GPU SDF icons (45° diamond, Warden skull, medical cross, rotated off-screen edge arrows, up/down floor chevrons); **center-reticle proximity fade** + **vertical anti-collision de-stacking**. |
| **Architecture & Bevy Limits** | 1,921-line `hud.rs` monolith; `update_hud_vitals_and_bars` sits at 15/16 system params; directly mutates `GameWorldState` & despawns zombies; CPU-generated vignette `Image` buffers; 6 `encase`/`AsBindGroup` dead-code warnings. | Modular `native/src/ui/` (10 focused files), every system **≤ 12 params**, every spawn tuple **≤ 8 components**, decoupled `crate::core::events` (`UiCommandEvent`, `PlayerDamagedEvent`, `HitConfirmEvent`, `KillEvent`, `RoundChangedEvent`, `InteractionEvent`, `BossEvent`, `FieldUpgradeEvent`, `MatchResetEvent`), zero CPU vignette textures, zero compiler warnings. |

---

## 2. Visual Identity & Design System

### 2.1 Color Palette (Obsidian / Gunmetal / Crimson / Ice-Cyan / Amber)

All colors are defined in `native/src/ui/theme.rs` with both `Color::srgba` (for `TextColor` / `BackgroundColor`) and `LinearRgba` (for GPU WGSL uniforms — preventing accidental sRGB/linear washout!).

| Token | Hex (sRGB) | `LinearRgba` (Shader) | Semantic Usage |
|---|---|---|---|
| `OBSIDIAN_DEEP` | `#06090F` | `(0.002, 0.004, 0.009, 0.90)` | Primary smoked-glass HUD plate & modal base |
| `GUNMETAL_PLATE` | `#0E141E` | `(0.007, 0.013, 0.025, 0.84)` | Secondary cards, control tracks, keycap fill |
| `SLATE_HAIRLINE` | `#4A586B` | `(0.068, 0.098, 0.147, 0.55)` | 1px chamfer rim outlines, structural dividers |
| `TEXT_PRIMARY` | `#F4F7FA` | `(0.905, 0.938, 0.965, 1.00)` | Hero wordmarks, mag count, callsigns, active labels |
| `TEXT_SECONDARY` | `#9CA8B8` | `(0.332, 0.391, 0.480, 1.00)` | Reserve ammo, floor zone tag, secondary metadata |
| `CRIMSON_THREAT` | `#E6282E` | `(0.791, 0.021, 0.027, 1.00)` | Primary CTA accent, Round numeral, Boss Bar, Damage Arc, Headshot Crit, Low Ammo |
| `ICE_CYAN_TACTICAL` | `#34CEFA` | `(0.034, 0.617, 0.956, 1.00)` | Armor plates, Field Upgrade charge, TarMAC neural link, Relays, Alpha IFF |
| `AMBER_OBJECTIVE` | `#F7B024` | `(0.929, 0.434, 0.018, 1.00)` | Primary Objective, Currency `$`, Interact `[F]` keycap, Active Field Upgrade |
| `AETHER_VIOLET` | `#B86BFF` | `(0.480, 0.147, 1.000, 1.00)` | Pack-a-Punch weapon name, PaP Tier I–III crystal pips, Delta IFF |
| `SQUAD_EMERALD` | `#2EE09A` | `(0.027, 0.745, 0.323, 1.00)` | Bravo IFF, Healing Aura, Speed Cola badge accent |

**Strict Aesthetic Rules (Non-Negotiable):**
- **ZERO AI Micro-Text Clutter:** No 10px filler footnotes, no `•` middle-dot fluff strips, no poetic filler lore copy, no decorative hexadecimal telemetry gibberish. Every visible character must carry gameplay information.
- **ZERO Missing Unicode Glyphs:** `Text::new(...)` uses strictly printable ASCII (`A-Z 0-9 / - : + % $ [ ] .`). All symbols (chevrons, skulls, shields, arrows, diamonds, perk emblems, weapon silhouettes) are GPU WGSL SDF shapes.
- **Crisp Action CTAs:** `CO-OP WITH 3 AI`, `4-AI TARMAC SQUAD`, `PLAY SOLO`, `RESUME`, `SETTINGS`, `RESTART`, `MAIN MENU`.
- **Mandatory Picking Discipline:** Every non-interactive overlay, scrim, vignette, crosshair, damage arc, splash banner, and 3D marker MUST have `PickingBehavior::IGNORE`.

### 2.2 Typography Scale (Verified Installed Fonts)

Uses the 4 existing font assets under `native/assets/fonts/` (zero extra disk cost):

| Role | Font File | Size (px) | Case / Tracking / Usage |
|---|---|---|---|
| **Hero Wordmark** | `BarlowCondensed-ExtraBold.ttf` | `84.0` | `DEAD SECTOR` (Title Screen only) |
| **Round Splash Giant** | `BarlowCondensed-ExtraBold.ttf` | `92.0` | Center-upper animated `ROUND 02` transition |
| **Primary Counter** | `BarlowCondensed-ExtraBold.ttf` | `66.0` | Bottom-left Round numeral (`01`), Bottom-right Mag Ammo (`35`) |
| **Secondary Display** | `BarlowCondensed-SemiBold.ttf` | `30.0` | Primary CTA title (`CO-OP WITH 3 AI`), Points (`$1250`), Reserve (`/ 240`) |
| **Section / Objective** | `BarlowCondensed-SemiBold.ttf` | `22.0` | Objective title (`RESTORE GENERATOR POWER`), Boss Name (`THE LAZARUS WARDEN`), Secondary CTA |
| **Tactical Label** | `Rajdhani-Bold.ttf` | `15.0–17.0` | Weapon name (`LAMENTATION I`), Prompt action, Pause menu labels, HP numeric (`150`) |
| **Compact Telemetry** | `Rajdhani-Bold.ttf` | `12.5–13.5` | Squad callsigns, Killfeed rows, 3D Marker tags (`WARDEN 9m`), TarMAC headers/cells, Keycap text |
| **Sub-Label (Floor Minimum)** | `Rajdhani-SemiBold.ttf` | `12.0` | **Hard minimum size: 12px** (never sub-11px!). Zone label, Field Upgrade charge, CTA 5-word subtitle. |

### 2.3 Motion Language & Spring Physics

All UI transitions run in `native/src/ui/motion.rs` using framerate-independent exponential smoothing and critically damped 2nd-order springs (zero sluggish unskippable animations — per MWIII/BO6 UX lessons, frequent interactions must respond within **100–160ms**):

```rust
/// Critically damped 2nd-order UI spring (no bouncy cartoon overshoot!)
pub struct UiSpring {
    pub value: f32,
    pub velocity: f32,
    pub target: f32,
    pub omega: f32, // Angular frequency rad/s (18.0 = snappy military lock, 10.0 = cinematic slide)
}

impl UiSpring {
    pub fn step(&mut self, dt: f32) -> f32 {
        let dt = dt.min(0.05);
        let x = self.value - self.target;
        let exp = (-self.omega * dt).exp();
        let new_x = (x + (self.velocity + self.omega * x) * dt) * exp;
        self.velocity = (self.velocity - (self.velocity + self.omega * x) * self.omega * dt) * exp;
        self.value = self.target + new_x;
        self.value
    }
}
```

| Interaction / Event | Motion Primitive | Timing / Easing | Visual Effect |
|---|---|---|---|
| **Title CTA Hover** | `UiSpring` (`omega = 22.0`) | `~110ms` settle | Left crimson/cyan rail slides +8px right, card width/padding shifts +6px, WGSL hover glow & diagonal light sweep ramp `0 -> 1`, Title camera smoothly lerps framing offset! |
| **Pause Menu Open/Close (`ESC`)** | Exponential ease-out (`k = 20.0`) | `~120ms` | Backdrop dims smoothly (`0 -> 0.72` obsidian blur-sim), left command rail slides from `-28px -> 0px`. Instant click-responsiveness on frame 1! |
| **Damage-Drain Ghost Bar** | Hold `0.28s`, then linear drain `0.55/s` | Classic AAA Souls/CoD | When HP or Boss HP drops, bright white/amber ghost segment stays at previous fill briefly before burning down to current HP. |
| **Hitmarker Impact** | Instant attack `0ms`, decay `0.15s` (normal) / `0.24s` (headshot kill) | `ease_out_cubic` | SDF X-ticks punch outward (`1.35x -> 1.0x`) on impact; headshot kill flashes double-chevron crimson X. |
| **360° Directional Damage Arc** | Attack `0.04s`, hold `0.35s`, fade `0.90s` | `pow(1.0 - age, 1.6)` | Crimson tapered crescent punches radially inward toward reticle on hit, then slowly fades out. |
| **Perk Purchase Pulse** | Spring scale-glow `omega = 14.0`, decay `1.4s` | Shader `pulse` uniform | Newly bought perk badge lights up from dimmed slot (`0.22`) to full neon enamel + expanding chamfer halo ring. |
| **Round Splash (`ROUND 02`)** | In `0.35s` (scale `1.22 -> 1.0`), Hold `2.1s`, Out `0.55s` | Smoothstep + accent line wipe | Center-upper crimson horizontal accent rule wipes from center outward (`0% -> 100%`) as `ROUND 02` fades in cleanly above reticle without blocking aim. |
| **TarMAC Drawer (`[N]`)** | `UiSpring` (`omega = 16.0`) | `~180ms` | Smoothly slides right (`0px -> +290px`) off-screen edge instead of snapping `Display::None`, reducing to a compact 1-line `[N] TARMAC` tab pill when collapsed. |
| **Killfeed Row Entry** | `UiSpring` (`omega = 20.0`) + `4.8s` TTL (`0.8s` fade) | Slide from `+24px` right | Crisp right-aligned row slides in smoothly; oldest row fades gracefully. |

---

## 3. Screen-by-Screen UX & Spatial Layout Architecture

### 3.1 Cinematic Title Screen & Lobby Flow (Fixing `bevy_01`)

Instead of 3 equal-width bottom boxes fighting the 3D Atrium bridge, we adopt the **Call of Duty: Black Ops 6 / Modern Warfare Left-Anchored Asymmetric Command Rail**, leaving the center & right **66% of the viewport completely open** to showcase the 4 armed operators, bridge trusses, spinning overhead fans, and Pack-a-Punch altar in full 3-point lighting & bokeh DOF:

```
+-----------------------------------------------------------------------------------+
| [| FACILITY LAZARUS  //  SECTOR 04 ]               [ * TARMAC 4x4 NEURAL ONLINE ] |  <- Top bar (28px pad)
|                                                                                   |
|   [====] PROJECT LAZARUS                                                          |
|   DEAD SECTOR                                        ( Open Live 3D Atrium        |
|                                                        4 Armed Operators Staged   |
|   +------------------------------------+               with Bokeh DOF & Subtle    |
|   | [01]  CO-OP WITH 3 AI           >  |  <- PRIMARY   Hover Camera Framing Pull )|
|   |       Deploy as Alpha with 3 AI    |     (tall 86px, crimson rail & glow)     |
|   +------------------------------------+                                          |
|   +----------------------------------+                                            |
|   | [02]  4-AI TARMAC SQUAD          |    <- SECONDARY (compact 64px, ice-cyan)   |
|   |       Spectate autonomous squad  |                                            |
|   +----------------------------------+                                            |
|   +----------------------------------+                                            |
|   | [03]  PLAY SOLO                  |    <- SECONDARY (compact 64px, gunmetal)   |
|   |       Enter black-site alone     |                                            |
|   +----------------------------------+                                            |
|   [ESC] SETTINGS                                                                  |
|                                                                                   |
|  [WASD] MOVE  [SHIFT] SPRINT  [C] SLIDE  [F] INTERACT  [Q] FIELD  [N] TARMAC      |  <- SDF Keycap Pills
+-----------------------------------------------------------------------------------+
```

**Interactive Title Lobby Choreography:**
1. **Asymmetric Left Scrim (`vignette_fx.wgsl`, Title Mode):** A soft horizontal obsidian gradient (`left=0.82 -> x=0.46: 0.0`) backs ONLY the left wordmark and mode stack, making `PROJECT LAZARUS` and `DEAD SECTOR` razor-sharp with zero blurring into the dark bridge railing while leaving the right 60% crystal clear.
2. **Primary CTA Hierarchy:** `CO-OP WITH 3 AI` is visually dominant (`388px × 86px`, crimson accent rail, subtle breathing diagonal specular sweep, keyboard focus default). `4-AI TARMAC SQUAD` (`360px × 64px`, ice-cyan rail) and `PLAY SOLO` (`360px × 64px`, brushed steel rail) sit underneath with clear visual weight separation.
3. **Live Camera Framing Synergy (via shared `TitleUiState` resource in `core::state`):**
   - Hovering or keyboard-selecting (`W/S`, `Up/Down`, or `1/2/3`) a mode writes `TitleUiState.hovered_mode: Option<GameMode>`.
   - `core::camera` reads `TitleUiState` and smoothly lerps the title camera target/FOV offset:
     - `Coop3Ai`: Hero medium-close framing on Alpha front-center with Bravo/Charlie/Delta staggered behind (`look_at = (0.6, 1.38, 0.2)`, subtle right-shift so operators sit cleanly in the open right 60% rule-of-thirds zone!).
     - `Squad4Ai`: Pulls slightly wider (`+1.2m` Z, `+4°` FOV) to showcase the entire 4-operator neural wedge + overhead catwalks.
     - `PlaySolo`: Tightens dramatically (`-1.4m` Z, `-3°` FOV) onto Alpha alone in moody low-angle silhouette.
4. **Keyboard + Mouse Parity:** Full keyboard navigation (`W/S` or `Up/Down` + `Enter`, plus instant `[1]`, `[2]`, `[3]` quick deploy, and `[ESC]` to open Settings from the Title Screen as well).
5. **Keycap Footer:** Individual chamfered keycap pills (`[WASD]`, `[SHIFT]`, `[C]`, `[F]`, `[Q]`, `[L]`, `[N]`) with clean borders and high-contrast labels instead of raw spaced text.

---

### 3.2 Tactical Pause & Settings Overlay (`ESC`)

Replaces the jarring silent-unlock / accidental-abort behavior in legacy `game.rs`:

- **Single `ESC` press during gameplay** emits `UiCommandEvent::TogglePause` (handled by `core::lifecycle`):
  - Unlocks cursor (`CursorGrabMode::None`, `visible = true`).
  - Freezes simulation via `Time<Virtual>::pause()` & `GameWorldState.paused = true` (while UI animations & shaders continue smoothly on `Time<Real>`!).
  - Opens the **Tactical Pause Overlay** (`GlobalZIndex(60)`), blocking clicks to the 3D world while visible and `Display::None` when closed.
- **Second `ESC` press** emits `UiCommandEvent::ResumeMatch` (cleanly resumes `Time<Virtual>` + re-locks cursor for human modes).
- **Layout (Flat 2-Column Command Panel — zero nested sub-menus!):**
  - **Left Column (`300px`):** `PAUSED // SECTOR 04` header + 4 crisp chamfered buttons:
    1. `RESUME OPERATION` (Crimson Primary CTA -> `UiCommandEvent::ResumeMatch`)
    2. `RESTART MATCH` (Amber Accent -> `UiCommandEvent::RestartMatch`)
    3. `RETURN TO LOBBY` (Gunmetal -> `UiCommandEvent::ReturnToTitle`)
    4. `QUIT TO DESKTOP` (Subtle Crimson Dim -> `UiCommandEvent::QuitGame`)
  - **Right Column (`420px`):** Live **Tactical Settings Panel** (mutates `MatchSettings` directly with instant feedback, zero extra sub-tab clicks!):
    - **MOUSE SENSITIVITY:** Interactive clickable/draggable chamfered slider (`0.0008` – `0.0060`, displayed as `0.36x` – `2.73x`, default `1.00x = 0.0022`, step buttons `[-]` `[+]`).
    - **FIELD OF VIEW (FOV):** Interactive slider (`65°` – `105°`, default `80°`, step buttons `[-]` `[+]`).
    - **MASTER VOLUME:** Interactive slider (`0%` – `100%`, default `85%`, step buttons `[-]` `[+]`).
    - **HUD OPACITY:** Interactive slider (`50%` – `100%`, default `95%`).
    - **TACTICAL FLASHLIGHT (`[L]`):** Crisp `ON / OFF` toggle pill (`UiCommandEvent::ToggleFlashlight`).
    - **TARMAC 4x4 DRAWER (`[N]`):** Crisp `VISIBLE / COLLAPSED` toggle pill (`UiCommandEvent::ToggleTarmacHud`).
    - **INVERT MOUSE Y:** Crisp `OFF / ON` toggle pill (`MatchSettings.invert_y`).
    - **ACTIVE CONTROLS QUICK CARD:** Compact 2-column keycap reference (`WASD`, `LMB/RMB`, `R`, `V` Knife, `G` Grenade, `F` Interact, `Q` Field Upgrade, `1-2` Weapon Swap, `1-5` Spec Cam in 4-AI mode).

---

### 3.3 Next-Gen Reactive In-Game Combat HUD

#### Screen Safe-Zone Map (Resolution-Independent Percentages & Logical Pixels)

All 4 corners + top-center are strictly reserved; **3D Diegetic Markers** dynamically compute safe-zone bounds from `Camera::logical_viewport_size()` so zero elements ever overlap at 720p, 900p, 1080p, 1440p, or 4K!

```
+---------------------------------------------------------------------------------------+
| [TOP-LEFT: 284px]            [TOP-CENTER: Boss Bar 38%]         [TOP-RIGHT: 268px]    |
|  OBSIDIAN CHAMFER PLATE       (Only during Warden Boss)          TARMAC 4x4 DRAWER    |
|  - Primary Objective          [SKULL] THE LAZARUS WARDEN         Header + Cols A/B/C/D|
|  - 4-Operator Squad Roster    [====|====|====|====] PH II        4x4 Heatmap + Intent |
|    (Callsign, HP, Armor,      (Ghost drain + phase ticks)        ([N] Collapsible)    |
|     Kills, $, Floor, Down)                                                            |
|                                                                  [RIGHT-MID]          |
|                               [UPPER-MID: 14% top]               KILLFEED (4 rows)    |
|                               Cinematic ROUND 02 Splash          [ALP][SKULL] TROOPER |
|                               & Milestone Announcements                               |
|                                                                                       |
|                                    /   (Arc)   \                                      |
|                                  (  -  +  -   )  <- Center Reticle SDF                |
|                                    \  (Reload) /    + 360° Damage Arcs                |
|                                                     + Animated Hitmarker X            |
|                                                                                       |
|                               [LOWER-MID: 22% bottom]                                 |
|                               [[F]] RESTORE POWER / BUY JUGGERNOG ($2500)             |
|                                                                                       |
| [BOTTOM-LEFT: 360px]                                            [BOTTOM-RIGHT: 310px] |
|  [PERK TRAY: JUG | SPD | DBL | STM]                             [WPN SILHOUETTE + PaP]|
|  [ROUND] | $1250   08 HOSTILES                                  [1] M14  [2] GALIL    |
|  [  02 ] | [===] [===] [===]  (3 Cyan Armor Plates)                35 / 315           |
|          | [===========--] 150 (Ghost-Trail Plasma HP)          LAMENTATION I  ***    |
|          | GROUND CONTAINMENT DECK                              [[Q]] AETHER SHROUD   |
|                                                                 [==============---]   |
+---------------------------------------------------------------------------------------+
```

#### Detailed Component Breakdown

1. **Center Combat Cluster (`reticle_sdf.wgsl` + `damage_arc.wgsl`, `PickingBehavior::IGNORE`)**:
   - **Dynamic SDF Tactical Reticle (`96×96px` centered node)**:
     - Every tick/ring/dot renders with a **1.5px dark obsidian shadow halo (`#05080D` @ `0.75`)** behind bright off-white (`#F5F9FF`) strokes — guaranteeing razor-sharp readability whether aiming into a pitch-dark corridor OR directly into the white-cyan Plasma Reactor!
     - **Weapon-Class Reticle Geometry**:
       - `M1911`, `M14`, `MP40`, `AK-74u`, `STG-44`, `Galil`: Precision 4-tick military crosshair + 1.5px center dot. Gap smoothly expands with movement speed, jump/airborne, and firing bloom (`spread_px = 6.0 + move_bloom + fire_bloom`), and tightens/fades smoothly (`alpha *= 1.0 - ads_blend * 0.85`) when aiming down sights so iron sights/reflex optics stay crystal clear!
       - `Stakeout` (Shotgun): 4 curved quarter-arc spread brackets accurately reflecting pellet cone diameter.
       - `Raygun` (Energy): Sleek glowing cyan-mint sci-fi inverted-chevron + twin side range ticks.
     - **Animated SDF Hitmarker**:
       - Standard hit: Crisp 45° diagonal white X strokes (`len = 9px`, `thickness = 2.0px`, `gap = 5px`) with punch-out expansion (`scale 1.32 -> 1.0`).
       - **Headshot / Critical Hit**: Intense crimson-orange (`#FF2A2E`) X ticks.
       - **Headshot Kill Confirmation**: **Double-tick crimson X** (inner primary X + outer secondary crimson chevron ticks!) for unmistakable Black Ops 6 headshot dopamine punch.
     - **Radial Reload Progress Arc**:
       - When `op.reload_timer > 0.0`, a sleek `2.5px`-thick glowing circular progress arc (`radius = 28px`) sweeps clockwise around the crosshair from `0% -> 100%`, with a subtle amber tick mark at the `75%` magazine-seated threshold and a faint `RELOADING` tag cleanly below (`top: +38px`).
   - **360° Directional Red Damage Indicator (`damage_arc.wgsl`, `320×320px` centered node)**:
     - Supports up to **4 simultaneous directional threat arcs** packed into a single uniform array (`[Vec4; 4]`).
     - Angle computed in operator horizontal look-space:
       ```rust
       let to_src = (source_world_pos - op.pos).xz();
       let fwd = Vec2::new(-op.yaw.sin(), -op.yaw.cos());
       let right = Vec2::new(op.yaw.cos(), -op.yaw.sin());
       // angle = 0.0 at top (front), +PI/2 right, PI bottom (behind), -PI/2 left
       let rel_angle = f32::atan2(to_src.dot(right), to_src.dot(fwd));
       ```
     - Each arc renders a tapered, barbed crimson crescent (`±22°` half-span, sharper central apex pointing directly toward the attacker, glowing inner core + soft red bloom falloff). Heavy/Warden hits widen to `±30°` with intense orange-crimson highlight!

2. **Bottom-Left Vitals + Perk Badge Tray (Fixing `bevy_02..04` Contrast & Crowding)**:
   - Backed cleanly by the adaptive bottom-left corner scrim in `vignette_fx.wgsl` (zero boxed border clutter, pure Black Ops Zombies open-corner silhouette with guaranteed readability over bright floors!).
   - **Perk Badge Tray** (anchored directly above `$POINTS`, `row_gap: 8px`, 4 chamfered hexagonal `34×34px` GPU SDF emblems via `sdf_icon.wgsl`):
     - Slot 0: **JUGGERNOG** (Crimson shield + armored cross)
     - Slot 1: **SPEED COLA** (Emerald twin speed chevrons + mag)
     - Slot 2: **DOUBLE TAP II** (Amber twin ballistic rounds)
     - Slot 3: **STAMIN-UP** (Gold-cyan kinetic sprint bolt)
     - **State clarity**: Unowned perks either stay hidden (zero clutter when none owned) OR show ultra-subtle ghost sockets (`opacity 0.14`) once the player purchases their first perk; purchased perks glow crisply with enamel color, metallic chamfer rim, and trigger a `1.4s` radial acquisition pulse!
   - **Giant Crimson Round Numeral (`66px`)** + subtle vertical crimson divider (`2px × 58px`) + clean 4-row vitals stack (`row_gap: 6px`, zero crowding!):
     - Row 1: `$510` (`28px` Amber Bold) + gap `18px` + `08 HOSTILES` (`14px` Off-White in subtle dark pill chip).
     - Row 2: **3 Segmented Cyan Armor Plates** (`228px × 6px`, `5px` gaps, chamfered ends, glow bright cyan when full, flash red-white on plate break!).
     - Row 3: **GPU Plasma Health Bar** (`228px × 11px`) with **delayed white/crimson ghost-lag damage drain** + crisp `150` numeric (`18px` Bold). Pulses crimson below 35% HP.
     - Row 4: **Floor / Sector Zone Tag** (`12.5px` high-contrast `#C8D4E2` over dark scrim): `GROUND CONTAINMENT DECK`, `UPPER COMMAND CATWALK (+4m)`, `SUB-LEVEL REACTOR VAULT (-4m)`.

3. **Bottom-Right Weapon Silhouette, Ammo, PaP Pips & `[Q]` Field Upgrade**:
   - **Weapon Loadout Header**:
     - Compact GPU SDF **Weapon Class Silhouette Icon** (`56×22px`, `sdf_icon.wgsl`: distinct vector silhouettes for Pistol, DMR/Rifle, SMG, Shotgun, Raygun) paired with **Pack-a-Punch Tier Pips** (3 small diamond crystal pips that light up glowing Aether Violet `#B86BFF` for Tier I / II / III!) and compact `[1]` / `[2]` slot pills showing the stowed secondary weapon name dimly (`M1911`).
   - **Giant Condensed Ammo Readout**:
     - `35` (`66px BarlowCondensed-ExtraBold`, right-aligned) + `/ 315` (`26px BarlowCondensed-SemiBold`, secondary steel).
     - **Low-Ammo Pulse**: When `mag_ammo <= 25%` of `mag_size()`, magazine numeral shifts to `#FF3036` and pulses smoothly (`0.72..1.0` alpha at `5.5 Hz`); at `0` ammo, displays a compact crimson `[R] RELOAD` indicator directly above the ammo count!
   - **Active Weapon Name**: `LAMENTATION I` (`16.5px Rajdhani-Bold`, white or Aether Violet when PaP'd).
   - **`[Q]` Field Upgrade Cluster**:
     - Compact GPU SDF **Field Upgrade Emblem** (`22×22px`) + crisp `[Q]` keycap badge + `AETHER SHROUD  66%` (or `READY` pulsing ice-cyan at 100%, or `ACTIVE 5.4s` burning down in glowing amber!).
     - GPU `plasma_bar.wgsl` meter (`220px × 8px`) with animated electric plasma sweep and bright cyan pulse edge when ready.

4. **Top-Left Objective & 4-Operator Squad Plate**:
   - Upgraded `tactical_panel.wgsl` (`style = 2`, obsidian `#06090F @ 0.88`, sharp chamfered corners, subtle metallic micro-brackets — eliminates the muddy brownish-grey bleed seen on `bevy_04`).
   - **Primary Objective Header**: Amber `OBJECTIVE` micro-tag + crisp 1-line `RESTORE GENERATOR POWER` / `OVERRIDE RELAYS (2/3)` / `ELIMINATE LAZARUS WARDEN` + optional `[4x]` badge in 4-AI Spectator mode.
   - **4-Operator Squad Roster**:
     - Each row has operator color rail (`ALPHA` cyan, `BRAVO` emerald, `CHARLIE` amber, `DELTA` violet), callsign + active POV/YOU marker, compact stats (`4K  $910  F0`), dual stacked micro-bars (2px cyan Armor + 4px operator HP), and pulsing crimson `DOWN 24s` bleedout warning bar when downed!
     - In `PlaySolo` mode, the squad roster cleanly collapses out so only the sleek 1-block Objective header remains (zero dead empty rows!).

5. **Top-Center Lazarus Warden Raid Boss Bar (Fixing `bevy_04`)**:
   - Only visible when Warden is active (`warden_hp_ratio > 0.0`), smooth spring drop-in from top (`-40px -> 20px`).
   - Upgraded obsidian-crimson chamfer plate (`width: 40%`, `max_width: 560px`) containing:
     - Left: GPU SDF **Warden Threat Emblem** (`24×24px` armored reactor skull sigil, pulsing ember-orange in Phase III).
     - Header row: `THE LAZARUS WARDEN` (`23px` Bold) + right-aligned phase chip (`PHASE I  //  93%`, `PHASE II SURGE`, `PHASE III OVERDRIVE`).
     - Upgraded `plasma_bar.wgsl`: `14px` tall crimson plasma bar with **10 structural segments**, **2 bold vertical Phase Threshold Ticks at 66% and 33%**, **bright amber-white ghost damage-drain trail**, and hot volcanic ember flow in Phase III!

6. **Top-Right Collapsible `TARMAC 4x4` Neural Attention Drawer (`[N]`) (Fixing `bevy_02..04`)**:
   - Smoothly toggles via `[N]` between **Expanded Drawer** (`268px` wide) and **Collapsed Pill** (`[N] TARMAC 4x4` compact 1-line tab at top-right). Hidden in `PlaySolo`.
   - **Added Column Headers**: `TO:` + `ALP` / `BRV` / `CHR` / `DLT` colored with each operator's exact squad accent color so every cell `(row -> col)` reads instantaneously!
   - **High-Contrast Perceptual Heatmap**:
     - `0%–18%`: Deep slate obsidian (`#0A1522`) with muted text (`#7A90A8`)
     - `19%–35%`: Tactical cyan (`#0E3A54`) with clean off-white text
     - `36%–55%`: Electric ice-cyan (`#18709C`) with bright white text + cyan bottom rail
     - `> 55%` (Dominant Attention Link): Vivid amber-cyan hot highlight with crisp glowing border!
   - **Live Neural Intent Strip** (optional compact right column or 1-word tag per row fed by `@ai-guardian` telemetry, e.g. `ATK`, `RLY`, `REV`, `BUY`, `MOV`) showing what each pure-neural TarMAC operator is actively prioritizing without adding micro-text clutter!

7. **Right-Mid Animated Killfeed**:
   - Anchored dynamically beneath the TarMAC drawer (shifts smoothly up to `top: 66px` when TarMAC is collapsed so there's never an awkward floating gap!).
   - Up to 4 compact dark chamfered strips with colored right accent bar, structured via `Text` + `TextSpan` + `sdf_icon.wgsl` **Headshot Skull** badge:
     - `[DELTA]` (violet)  `[RIFLE ICON]`  `HAZMAT TROOPER`  `[CRIT SKULL]` (crimson)
   - Smooth slide-in from right and alpha fade over final `0.8s`.

8. **Cinematic Animated Round Splash (`ROUND 01` -> `ROUND 02`) & Contextual Interact Prompt**:
   - **Round Splash**: Positioned cleanly in upper-center (`top: 15%`, strictly above reticle and below Boss Bar). Features a sharp crimson horizontal accent rule that wipes outward from center, bold `ROUND 02` (`88px BarlowCondensed-ExtraBold`) with smooth scale settle (`1.18 -> 1.0`) and alpha fade, plus optional 3-word sub-tag (`WARDEN BREACH` / `POWER RESTORED`). Zero opaque box behind it — pure cinematic floating horror typography with dark edge glow.
   - **Contextual `[F]` Interact Prompt (`bottom: 21%`)**: Sleek compact chamfered pill sized tightly to content (NOT fixed `32%` screen width!) with a dedicated amber `[F]` SDF keycap badge + crisp uppercase action text (`RESTORE FACILITY POWER`, `BUY JUGGERNOG  $2500`, `REVIVE BRAVO` + live hold-progress fill bar inside the prompt plate!).

9. **3D-to-2D Diegetic World & Off-Screen Edge Markers (Fixing `bevy_02..04`)**:
   - **Dynamic Viewport Safe-Zone Clamping**: Reads `camera.logical_viewport_size()` every frame and defines an inner safe oval/rect margin (`left: 6%`, `right: 6%`, `top: 11%`, `bottom: 14%`), plus explicit exclusion checks against the 4 corner HUD bounding rects so a marker NEVER overlaps the Squad Plate, TarMAC Drawer, Boss Bar, Vitals, or Ammo cluster at any resolution!
   - **True GPU SDF Marker Icons** (`sdf_icon.wgsl`, zero bare squares):
     - Primary Objective: 45° chamfered rotating diamond + Power Bolt / Relay Dish / Warden Skull / Pack-a-Punch Star icon + distance (`POWER 24m`, `RELAY B 16m`, `WARDEN 9m`).
     - Downed Squadmate (`HIGHEST PRIORITY`): Pulsing crimson SDF Medical Cross + `REVIVE BRAVO 11m` + bleedout ring!
     - Active Squadmates: Crisp colored tactical chevron + `BRAVO 10m` + **SDF Elevation Arrow** (tiny up-chevron if `dy > 2.2m`, down-chevron if `dy < -2.2m` — essential in our 3-floor vertical facility!).
   - **Off-Screen Edge Indicators**: When the Primary Objective or a Downed Squadmate is behind the camera (`dot(to_target, cam_fwd) < 0`) or outside the viewport frustum, project onto the safe viewport perimeter ellipse and render a **rotated GPU SDF Edge Arrow** pointing directly toward the off-screen target along with distance!
   - **Sightline De-Cluttering & Anti-Stacking (Fixing `bevy_04` Warden/Delta pileup)**:
     - **Center-Reticle Proximity Fade**: Any non-critical marker within `110px` of screen center smoothly reduces opacity to `0.28` (and hides distance sub-text while aiming directly through it) so aiming sightlines are 100% unobstructed!
     - **Screen-Space Repulsion Pass**: Lightweight O(N²) (N ≤ 5 markers) vertical separation pass ensures if two markers project within `(|dx| < 88px && |dy| < 26px)`, the lower-priority marker smoothly nudges vertically (`±26px`) — completely eliminating the `WARDEN 9m` / `DELTA 9m` text collision seen in `bevy_04`!

10. **Spectator / 4-AI Squad Mode Strip (`GameMode::Squad4Ai`)**:
    - Ultra-slim top-center pill (when Warden Boss Bar is inactive) or bottom-center micro-bar: `SPECTATING: ALPHA  [1-4] POV  [5] TAC-CAM  [F1-F3] 1x/2x/4x` using crisp keycap styling — zero clutter during human gameplay.

---

## 4. Custom WGSL UI Shader Specifications (Bevy 0.15.3 Naga-Validated)

All 6 UI shaders live in `native/assets/shaders/` and conform strictly to Bevy `0.15.3`'s `UiMaterial` contract:
- Import: `#import bevy_ui::ui_vertex_output::UiVertexOutput`
- Bind Group: `@group(1) @binding(0) var<uniform> u: ...;`
- **16-byte Uniform Alignment Rule**: Every Rust `#[derive(ShaderType)]` uniform struct uses ONLY `LinearRgba`, `Vec4`, and `[Vec4; N]` (zero raw `f32`/`vec3` padding hazards in Naga/encase).
- **Physical Pixel Anti-Aliasing**: Uses `let sz = max(in.size, vec2<f32>(2.0, 2.0)); let px = in.uv * sz;` with `smoothstep(-0.75, 0.75, d)` so every vector edge is razor-sharp at 720p, 1080p, 1440p, and 4K.

### 4.1 `tactical_panel.wgsl` (Upgraded Chamfered Smoked-Glass Plates)
- **Rust Uniform (`TacticalPanelUniform`)**:
  ```rust
  #[derive(ShaderType, Debug, Clone, Copy)]
  pub struct TacticalPanelUniform {
      pub bg_color: LinearRgba,     // Deep obsidian base (0.002, 0.004, 0.009, 0.90)
      pub accent_color: LinearRgba, // Crimson / Ice-Cyan / Amber / Gunmetal
      pub params: Vec4,             // x=time_sec, y=chamfer_px, z=hover_01, w=style (0=primary_cta, 1=secondary_cta, 2=hud_plate, 3=prompt_or_modal)
      pub extra: Vec4,              // x=progress_fill_01 (for hold-to-revive/interact), y=alert_pulse_01, z=opacity_mult, w=unused
  }
  ```
- **Visual Upgrades over Legacy**:
  - Deeper smoked-obsidian interior + subtle radial dark core so bright 3D scenes (Reactor glow) never bleach panel contrast.
  - Micro-chamfered 45° corners (`top-right` and `bottom-left`), crisp `1.2px` gunmetal rim highlight, subtle diagonal carbon micro-texture, and precision **corner tactical registration ticks** on `style == 0` (Primary CTA) and `style == 3` (Modal/Prompt).
  - Optional integrated bottom progress rail (`extra.x > 0.0`) so `[F]` Revive / Relay Override prompts smoothly fill from left to right inside the chamfered plate!

### 4.2 `plasma_bar.wgsl` (Upgraded Ghost-Trail Health, Boss & Field Upgrade Bars)
- **Rust Uniform (`PlasmaBarUniform`)**:
  ```rust
  #[derive(ShaderType, Debug, Clone, Copy)]
  pub struct PlasmaBarUniform {
      pub fill_color: LinearRgba,
      pub bg_color: LinearRgba,
      pub ghost_color: LinearRgba,  // Delayed damage-drain trail color (warm white / amber)
      pub params: Vec4,             // x=time_sec, y=fill_ratio_01, z=ghost_ratio_01, w=chamfer_px
      pub style: Vec4,              // x=segment_count (0 or 10), y=phase_ticks_flag (0 or 1 -> bold ticks at 0.33 & 0.66), z=pulse_intensity, w=slant_amt
  }
  ```
- **Visual Upgrades over Legacy**:
  - Renders **ghost damage-lag segment** between `fill_ratio` and `ghost_ratio` with soft bright decay so every zombie hit and every burst on the Lazarus Warden registers viscerally!
  - Bold high-contrast vertical **Phase Threshold Markers** at `33.3%` and `66.7%` when `style.y > 0.5` (Boss Bar).
  - Flowing plasma sheen + hot white leading edge + subtle overdrive pulse when Field Upgrade is READY (`100%`) or Warden enters Phase III.

### 4.3 `damage_arc.wgsl` (**NEW** — 360° 4-Slot Directional Threat Arc)
- **Rust Uniform (`DamageArcUniform`)**:
  ```rust
  #[derive(ShaderType, Debug, Clone, Copy)]
  pub struct DamageArcUniform {
      pub color_normal: LinearRgba, // Crimson (0.88, 0.03, 0.04, 1.0)
      pub color_heavy: LinearRgba,  // Lava orange-red for Brute/Warden hits
      // Up to 4 simultaneous incoming damage indicators:
      // x = rel_angle_rad (0 = top/front, +PI/2 = right, PI = behind, -PI/2 = left)
      // y = intensity_01 (fades 1 -> 0 over ~1.25s)
      // z = heavy_flag (0.0 normal, 1.0 brute/warden/shockwave)
      // w = punch_01 (fast 0.12s inward punch on fresh hit)
      pub slots: [Vec4; 4],
      pub params: Vec4,             // x=time_sec, y=inner_radius_norm (0.58), z=thickness_norm (0.14), w=opacity_mult
  }
  ```
- **Fragment Algorithm**:
  - Convert `uv` to centered polar coordinates `(r, theta)` where `theta = atan2(p.x, -p.y)` (so `0` = straight up = threat ahead, `+PI/2` = threat right, `±PI` = threat behind).
  - Loop `i in 0..4`: skip if `slots[i].y <= 0.005`. Compute shortest wrapped angular difference `da = abs(atan2(sin(theta - ang), cos(theta - ang)))`.
  - Half-span tapers from `0.38 rad` (normal) or `0.52 rad` (heavy) down to sharp pointed tips; radial thickness peaks at `da = 0` with a sharp **directional outer chevron spike** pointing outward toward the attacker!
  - Combine slots via soft additive screen-clamp (`1.0 - (1.0 - acc) * (1.0 - contrib)`) so flanking attacks from multiple zombies simultaneously stay clear and readable.
  - `PickingBehavior::IGNORE` mandatory!

### 4.4 `reticle_sdf.wgsl` (**NEW** — Dynamic Crosshair + Animated Hitmarker + Reload Arc)
- **Rust Uniform (`ReticleSdfUniform`)**:
  ```rust
  #[derive(ShaderType, Debug, Clone, Copy)]
  pub struct ReticleSdfUniform {
      pub reticle_color: LinearRgba,   // Crisp off-white (or mint-cyan for Raygun)
      pub hitmarker_color: LinearRgba, // White (normal) or Crimson (crit/headshot)
      pub reload_color: LinearRgba,    // Ice-cyan (reloading) / Amber (tactical threshold passed)
      // x=gap_px (6..26), y=tick_len_px (8..13), z=reticle_alpha (fades on ADS), w=weapon_style (0=4tick, 1=shotgun_arcs, 2=raygun_chevron, 3=dot_only)
      pub reticle_params: Vec4,
      // x=hm_alpha (0..1), y=hm_scale (1.0..1.38), z=hm_double_tick (0.0 or 1.0 for headshot kill!), w=unused
      pub hitmarker_params: Vec4,
      // x=reload_progress (0..1, <=0 hidden), y=tactical_notch (0.75), z=time_sec, w=opacity_mult
      pub reload_params: Vec4,
  }
  ```
- **Fragment Algorithm (all in physical pixels centered on node)**:
  1. **Crosshair SDF (`d_ret`)**:
     - Style `0`: 4 precision capsule ticks along `±X / ±Y` starting at `gap_px` + `1.4px` center dot.
     - Style `1` (Shotgun): 4 curved `48°` ring arcs at radius `gap_px * 1.45` with `2.0px` stroke.
     - Style `2` (Raygun): Centered crisp dot + 2 sleek angled lower-side chevrons + faint range bracket.
     - Composite **dark contrast halo** (`d_ret - 1.4px` in `#04070C @ 0.72`) BEFORE foreground stroke — readable over any brightness!
  2. **Animated Hitmarker SDF (`d_hm`)** when `hm_alpha > 0.005`:
     - Rotate `p` by `45°` (`p45 = vec2(p.x + p.y, p.y - p.x) * 0.70710678`), evaluate 4 razor-sharp diagonal strokes from `6.0 * hm_scale` to `15.0 * hm_scale`.
     - If `hm_double_tick > 0.5` (Headshot Kill!): add secondary outer diagonal tick pair from `19.0 * hm_scale` to `24.0 * hm_scale` with crimson glow bloom!
  3. **Radial Reload Progress Ring** when `reload_progress > 0.001`:
     - Ring at `radius = 30.0px`, `thickness = 2.4px`, clockwise angle `0..2*PI` starting at 12 o'clock (`atan2(p.x, -p.y)` remapped to `[0, 1]`).
     - Dim track behind active filled arc + bright `2px` radial notch at `0.75` tactical reload threshold!

### 4.5 `sdf_icon.wgsl` (**NEW** — Infinite-DPI GPU Procedural Vector Icon Library)
- **Rust Uniform (`SdfIconUniform`)**:
  ```rust
  #[derive(ShaderType, Debug, Clone, Copy)]
  pub struct SdfIconUniform {
      pub primary_color: LinearRgba,
      pub secondary_color: LinearRgba, // Backing plate / frame rim
      // x=icon_id (u32 cast to f32), y=angle_rad (for rotated off-screen arrows), z=pulse_01, w=active_state (0=dim/locked, 1=active, 2=alert)
      pub params: Vec4,
      pub extra: Vec4, // x=time_sec, y=pap_tier (0..3 for PaP pips), z=fill_ratio_01 (for bleedout ring), w=opacity_mult
  }
  ```
- **Supported `icon_id` Catalogue (Pure Exact 2D SDF Primitives — Zero Textures, Zero Missing Glyphs!)**:
  - `0..3` **Perks (with hexagonal chamfered badge frame + enamel fill + pulse halo)**:
    - `0 = PerkJuggernog`: Heavy tactical shield + crisp centered medical cross.
    - `1 = PerkSpeedCola`: Angled dual forward chevrons (`>>`) + compact magazine bar.
    - `2 = PerkDoubleTap`: Twin parallel pointed ballistic cartridges (`||`).
    - `3 = PerkStaminUp`: Dynamic slanted lightning/sprint bolt inside badge.
  - `10..17` **Diegetic World, Boss & Edge Icons**:
    - `10 = ObjDiamond`: True 45° chamfered diamond with inner hollow core.
    - `11 = PowerBolt`: Sharp industrial lightning bolt.
    - `12 = RelayBeacon`: Central emitter dot + 2 concentric signal arcs.
    - `13 = WardenSkull`: Angular armored tactical skull/visor silhouette (Boss Bar + Warden marker + Headshot Killfeed!).
    - `14 = PackAPunchStar`: 4-point Aether diamond star + orbiting corner brackets.
    - `15 = ReviveCross`: Crisp medical cross + circular bleedout progress ring (`extra.z`).
    - `16 = OffscreenArrow`: Sleek barbed tactical chevron rotated by `params.y` (`angle_rad`)!
    - `17 = ElevChevron`: Compact up/down altitude chevron (`params.y = 0` up, `PI` down).
  - `20..24` **Weapon Class Silhouettes (Bottom-Right Loadout Cluster)**:
    - `20 = WpnPistol` (M1911 compact slide + angled grip)
    - `21 = WpnRifle` (M14 / STG-44 / Galil receiver + barrel + curved mag + stock)
    - `22 = WpnSmg` (MP40 / AK-74u compact receiver + forward mag + folded stock)
    - `23 = WpnShotgun` (Stakeout long barrel + pump forend + stock)
    - `24 = WpnRaygun` (Sci-fi tapered emitter fins + barrel rings + grip)
  - `30..34` **Field Upgrades & Tactical Controls**:
    - `30 = FieldAetherShroud` (Cloak diamond eye)
    - `31 = FieldHealingAura` (Radiant medical halo)
    - `32 = FieldRingOfFire` (Flame chevron ring)
    - `33 = FieldEnergyMine` (Hex pulse mine)
    - `34 = PapTierPips` (3 horizontal chamfered diamond crystals lit up to `extra.y`)

### 4.6 `vignette_fx.wgsl` (**NEW** — Full-Screen Atmosphere, Corner Scrim & Damage Pulse)
- Replaces all 6 CPU-generated `Image` textures (`make_radial_vignette`, `make_vertical_gradient`) with ONE lightweight full-screen GPU `UiMaterial` node (`PickingBehavior::IGNORE`, `GlobalZIndex(-5)`).
- **Rust Uniform (`VignetteFxUniform`)**:
  ```rust
  #[derive(ShaderType, Debug, Clone, Copy)]
  pub struct VignetteFxUniform {
      pub tint_color: LinearRgba, // Crimson for damage, Cyan for Aether Shroud, Obsidian for idle
      // x=time_sec, y=mode (0=title_left_scrim, 1=gameplay_hud), z=damage_flash_01, w=low_hp_01
      pub params: Vec4,
      // x=shroud_active_01, y=shockwave_pulse_01, z=corner_scrim_strength (0.72), w=hud_opacity_mult
      pub fx: Vec4,
  }
  ```
- **Behavior**:
  - **Title Mode (`mode == 0`)**: Subtle cinematic perimeter vignette + smooth **left-edge obsidian scrim** (`x < 0.46`) backing the title wordmark & command stack while keeping the 3D Atrium operators crisp.
  - **Gameplay Mode (`mode == 1`)**:
    - Soft **bottom-left & bottom-right adaptive dark corner scrims** (`radial falloff`) ensuring white/amber/steel text reads with WCAG-AAA contrast even when standing in front of bright Reactor glass!
    - **Low-HP Heartbeat Vignette (`low_hp_01 > 0`)**: Smooth organic double-beat (`72 BPM`) crimson perimeter pulse + slight corner blood-vein darkening without blinding center vision.
    - **Hit Flash & Warden Shockwave Ring**: Instant red edge pulse on damage; brief expanding electric amber-crimson screen-edge ring when Warden shockwave hits.
    - **Aether Shroud Active**: Subtle cool cyan-violet edge shimmer (`fx.x`).

---

## 5. Cross-Specialist ECS Interface Contract (Reconciled with `00_architecture.md`)

To guarantee **ZERO file-ownership collisions** and an acyclic DAG across the swarm, `native/src/ui/` imports **exclusively** from `crate::core::*`, `crate::map::*`, and `crate::weapons::*` (zero imports from `ai`, `combat`, `animation`, or `render_fx`).

### 5.1 Schedule Placement & Clocking
- **Startup:** `setup_ui_root` runs in `StartupSet::AttachSubsystems` (spawns Title, Pause, HUD, Markers, TarMAC, Killfeed + registers all 6 `UiMaterialPlugin<M>` types).
- **Update:** All HUD, Title, Pause, TarMAC, Killfeed, and shader clock systems run in `FrameSet::Ui` and step UI springs/fades from **`Time<Real>`** so Pause Menu & Title hover remain 144Hz-smooth even when `Time<Virtual>::pause()` is active!
- **PostUpdate (Zero-Lag 3D Markers):** `update_world_space_markers` runs in `PostUpdate.after(TransformSystem::TransformPropagate)` (per `@architect`'s `00_architecture.md` recommendation) so 3D-to-2D objective & squad markers project against the freshly propagated `MainCamera` `GlobalTransform` with **zero 1-frame mouse-turn lag**!

### 5.2 Shared Core Types Consumed & Requested Additions for `@architect` (M0)

All core resources and events match `docs/aaa_overhaul/00_architecture.md` verbatim:

- **Resources Read / Mutated**:
  - `GameWorldState` (read-only by UI; `mode`, `paused`, `cam_idx`, `sim_speed`, `round`, `round_to_spawn`, `mission_stage`, `relays`, `operators`, `announcement`, `announcement_timer`, `active_prompt_text`, `warden_hp_ratio`, `warden_phase`, `shockwave_incoming`).
  - `MatchSettings` (edited by `ui::pause`: `mouse_sensitivity`, `base_fov_deg`, `master_volume`, `flashlight_on`, `show_tarmac_hud`, plus **2 small requested additions**: `pub hud_opacity: f32` [default `0.95`] and `pub invert_y: bool` [default `false`]).
  - `TitleUiState` (written by `ui::title`: `hovered_mode: Option<GameMode>`).
  - `AiTelemetry` (read-only from `@ai-guardian` via `core::state`: `brain_label`, `generation`, `attn_matrix: [[f32; 4]; 4]`, `bot_intent: [AiBotIntent; 4]` — UI derives crisp 1-word intent badges `ATK` / `RLD` / `INT` / `RUN` / `OVW` directly from `AiBotIntent` booleans!).
  - `ProofCaptureConfig` (read-only: skips keyboard hotkeys during automated captures while rendering full HUD cleanly).
  - `FacilityMap` (read-only: power switch & Pack-a-Punch world coords for 3D objective markers).
- **Events Emitted by `ui` -> `core::lifecycle`**:
  - `UiCommandEvent`: uses all variants in `00_architecture.md` (`StartMode(GameMode)`, `ResumeMatch`, `TogglePause`, `ReturnToTitle`, `SetSimSpeed(u32)`, `SetCameraIndex(usize)`, `ToggleFlashlight`, `ToggleTarmacHud`) plus **2 small requested variants**: `RestartMatch` and `QuitGame` (for the Pause menu buttons).
- **Events Consumed by `ui` (from `@combat-eng` & `core`)**:
  - `MatchResetEvent` (resets ghost bars, clears damage arcs, killfeed rows, round splash & perk pulse timers).
  - `PlayerDamagedEvent` (`operator_idx`, `damage`, `source_world_pos`, `is_shockwave`, `downed` -> pushes into 4-slot 360° `DamageArcBuffer` + triggers vignette hit pulse!).
  - `HitConfirmEvent` (`operator_idx`, `is_headshot`, `is_kill`, `damage` -> triggers SDF hitmarker X or double-tick crimson Headshot Kill X!).
  - `KillEvent` (`killer_idx`, `killer_callsign`, `killer_color`, `victim_kind`, `weapon_id`, `is_headshot`, `is_melee`, `is_explosive`, `streak_count` -> pushes animated structured killfeed row with SDF headshot skull!).
  - `RoundChangedEvent` (`round`, `total_hostiles` -> triggers cinematic animated `ROUND 02` splash!).
  - `InteractionEvent` (`operator_idx`, `kind: InteractionKind`, `world_pos`, `cost` -> triggers Perk Badge acquisition pulse on perk purchase & Pack-a-Punch tier flash!).
  - `BossEvent` (`Spawned`, `PhaseChanged`, `ShockwaveEmitted`, `Defeated` -> drives Warden Boss Bar drop-in, phase flash, and shockwave screen pulse!).
  - `FieldUpgradeEvent` (`operator_idx`, `kind` -> triggers Field Upgrade activation burst!).
- **Zero-Warning Rust 1.97 / `encase` Hygiene**:
  - Per `@build-verifier`'s baseline report (#13), `#[derive(AsBindGroup)]` generates internal `check()` helpers that Rust 1.97 flags with `dead_code` warnings unless silenced; `native/src/ui/materials.rs` will apply `#![allow(dead_code)]` scoped strictly to the uniform/material definitions module so `cargo check --all-targets` achieves **0 UI warnings**.

---

## 6. Clean Modular File Structure (`native/src/ui/`)

Replaces the 1,921-line `native/src/hud.rs` monolith with 10 focused modules aligned with `00_architecture.md`, where **every system has ≤ 12 parameters** and **every spawn tuple has ≤ 8 components**:

| File | Responsibility | System Parameter Budget |
|---|---|---|
| `native/src/ui/mod.rs` | `HudPlugin`: registers all 6 `UiMaterialPlugin<M>` types, initializes UI runtime resources (`DamageArcBuffer`, `GhostBarTracker`, `RoundSplashState`, `PerkPulseState`, `KillfeedState`), registers `StartupSet::AttachSubsystems`, `FrameSet::Ui`, and `PostUpdate` marker system. | Plugin setup only |
| `native/src/ui/theme.rs` | Single source of truth for palette (`Color` + `LinearRgba`), typography handles (`UiFonts`), spacing constants, and reusable helper builders (chamfered keycap pill, divider hairline). | Resource + helpers |
| `native/src/ui/materials.rs` | Rust `#[derive(AsBindGroup, Asset, TypePath)]` + `UiMaterial` bindings for all 6 WGSL shaders (`TacticalPanelMaterial`, `PlasmaBarMaterial`, `DamageArcMaterial`, `ReticleSdfMaterial`, `SdfIconMaterial`, `VignetteFxMaterial`) + `tick_ui_shader_clocks` (`Time<Real>`). | ≤ 7 params |
| `native/src/ui/motion.rs` | `UiSpring`, `GhostBarTracker` (HP & Boss ghost-drain logic), `DamageArcBuffer` (4-slot ring buffer), `RoundSplashState`, `PerkPulseState`, `reset_ui_on_match_reset` (`MatchResetEvent`). | Pure data + 1 tick system (6 params) |
| `native/src/ui/title.rs` | Left-anchored AAA Title Screen spawn + keyboard/mouse hover spring choreography + `TitleUiState.hovered_mode` update + emits `UiCommandEvent::StartMode`. | ≤ 9 params |
| `native/src/ui/pause.rs` | `ESC` Pause & live `MatchSettings` Overlay (`GlobalZIndex(60)`): Resume/Restart/Lobby/Quit buttons + interactive Sensitivity/FOV/Volume/HUD-Opacity sliders & Flashlight/TarMAC/Invert-Y toggles. | ≤ 10 params |
| `native/src/ui/hud.rs` | Bottom-Left Vitals + Perk Badge Tray, Bottom-Right Weapon Silhouette/PaP Pips/Ammo/Field Upgrade, Center SDF Reticle/Hitmarker/Reload Arc, 360° Damage Arcs, Full-Screen GPU Vignette, Cinematic Round Splash, Contextual `[F]` Interact Prompt, Top-Left Objective & Squad Plate, Top-Center Warden Boss Bar, Spectator Bar. Split into 5 focused systems (`update_vignette_and_visibility`, `update_reticle_and_damage_arcs`, `update_vitals_and_perks`, `update_ammo_and_field_upgrade`, `update_objective_squad_and_boss`). | ≤ 11 params per system |
| `native/src/ui/tarmac_drawer.rs` | Top-Right collapsible `[N]` `TARMAC 4x4` Neural Attention Drawer with spring slide animation, `ALP/BRV/CHR/DLT` row & column headers, 4-stop thermal heatmap contrast, and `AiTelemetry.bot_intent` badges. | ≤ 9 params |
| `native/src/ui/killfeed.rs` | Right-Mid animated Killfeed consuming `KillEvent`, dynamically anchored below TarMAC drawer, using `TextSpan` + `SdfIconMaterial` headshot skull badge and smooth fade/slide motion. | ≤ 8 params |
| `native/src/ui/markers.rs` | `PostUpdate.after(TransformSystem::TransformPropagate)` dynamic-viewport 3D-to-2D diegetic markers (Objective, Downed Revive, 4 Squad IFF), off-screen rotated edge arrows, SDF elevation chevrons, center-reticle proximity fade, and O(N²) vertical anti-stacking repulsion! | ≤ 10 params |

**Bundle & Parameter Verification Guarantee:**
- Zero `Query` chains with 9+ `Without<...>` clauses — each widget subsystem uses cleanly scoped queries or a small `#[derive(SystemParam)]` wrapper so compile times stay fast and Bevy's 16-param / 15-bundle limits are never approached.
- Proof-capture compatibility: During `--capture-proof`, `ui` respects `ProofCaptureConfig` (e.g., stays responsive to staged states so screenshots cleanly showcase Title Screen, Combat HUD + Perks + TarMAC + Killfeed, Upper Catwalk + Objective/Squad markers, and Warden Boss Bar + Damage Arc + PaP Pips!).

---

## 7. Phase 2 Implementation Milestones & Acceptance Criteria

Once `@architect` locks `native/src/core/` module boundaries and `@coordinator` greenlights Phase 2:

1. **Milestone UI-1 (Shader Foundation & Modular Scaffold):**
   - Implement & compile all 6 WGSL shaders (`tactical_panel.wgsl`, `plasma_bar.wgsl`, `damage_arc.wgsl`, `reticle_sdf.wgsl`, `sdf_icon.wgsl`, `vignette_fx.wgsl`) + `native/src/ui/{mod,theme,materials,motion}.rs`.
   - Gate: `cargo check --all-targets` & live Vulkan boot with ZERO WGSL Naga errors.
2. **Milestone UI-2 (Title Screen + `ESC` Pause/Settings Overlay):**
   - Implement `title.rs` and `pause.rs` with left-anchored CTA hierarchy, keycap pills, camera hover focus resource, and interactive Sensitivity/FOV/Toggle controls.
   - Gate: Visual verification on `bevy_01_title_atrium.png` + interactive `ESC` pause test.
3. **Milestone UI-3 (Reactive Combat HUD, SDF Reticle/Damage Arc, Perks, Boss Bar, TarMAC, World Markers):**
   - Implement `hud.rs`, `tarmac_drawer.rs`, `killfeed.rs`, and `markers.rs`; remove legacy `native/src/hud.rs`.
   - Gate: Full Vulkan `--capture-proof` audit by `@visual-critic` confirming:
     - Zero overlapping text/markers at 1440×900 and resized viewports.
     - Zero missing Unicode glyphs (100% SDF icons).
     - Razor-sharp legibility over both dark Atrium shadows and bright Reactor Vault floors.
     - Visible Perk Badge Tray, Weapon Silhouette + PaP Pips, TarMAC column headers + heatmap contrast, Warden threat emblem + phase ticks + ghost trail, dynamic SDF crosshair + hitmarker + directional damage arc, and clean Round Splash.
