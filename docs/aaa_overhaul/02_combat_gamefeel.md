# DEAD SECTOR: Project Lazarus — AAA Combat, Movement, Gunplay & Procedural Audio Specification

**Owner:** `@combat-eng` (Principal Combat, Movement, Gunplay & Audio Systems Engineer)  
**Target Stack:** Standalone Rust + Bevy `0.15.3` (Windows x64, Vulkan, `bevy_audio` / Rodio, zero heavy external crate bloat)  
**Owned Modules (Phase 2):** `native/src/combat/`, `native/src/weapons.rs`, `native/src/audio.rs`  
**Preserved Contracts:** 100% pure-neural `GEN 550 v5 ADAPTABLE TarMAC` (`native/src/ai/`, exact 20 Hz `AI_DECISION_DT = 0.05`, `< 1e-5` PyTorch parity)

---

## 0. Audit of Current Implementation & Critical Gaps

An exhaustive audit of `native/src/game.rs`, `native/src/weapons.rs`, `native/src/audio.rs`, and `gpu_trainer/train_multimap_v5.py`, combined with the Art Director's Baseline Visual Gap Audit (`#11`), identifies the root causes behind the current "prototype" combat feel:

| Subsystem | Current Prototype Behavior (Exact Locations) | Root Cause / Feel Defect | AAA Overhaul Target |
| :--- | :--- | :--- | :--- |
| **Movement Physics** | `game.rs:1500-1588`: Uniform lerp `vel += (target - vel) * (14.0 * dt)`; no coyote time; no jump buffer; static slide speed; instant eye-height snaps (`1.65 / 1.12 / 0.88 / 0.55`). | Floaty counter-strafing, eaten ledge/pre-landing jumps, jarring camera snap on stairs/crouch/slide, zero landing weight, no slide-cancel or momentum carry. | Decoupled accel/friction/counter-strafe curves, 100ms coyote time, 120ms jump buffer, critically damped eye-height & stair step-up springs, momentum-preserving slide + slide-cancel, velocity-scaled landing dip, dynamic FOV & roll banking. |
| **Weapon Differentiation** | `weapons.rs:14-170`: 13 minimal fields; `game.rs:1605` ignores `spec.automatic == false` (holding LMB fires semi-auto weapons full-auto!); zero sprint-to-fire, zero inspect, zero shell-by-shell reload. | All rifles feel identical; M1911/M14/Stakeout behave like full-auto lasers; zero tactical handling rhythm; PaP only bumps flat numbers. | Full 8-weapon tuning matrix with recoil patterns, bloom curves, ADS/draw/sprint-to-fire timings, semi-auto trigger buffer, reload-cancel threshold, Stakeout interruptible shell-by-shell reload, weapon inspect (`[I]`), and transformative Pack-a-Punch traits. |
| **Recoil & Aim-Punch** | `game.rs:1433,1615`: Single scalar `recoil_pitch *= exp(-13*dt)`. Zero yaw kick, zero recoil recovery vs manual mouse-pull awareness, zero hit flinch. | "Springy rubber-band" pitch bounce with no controllable pattern or recovery rhythm; taking damage gives zero physical impact. | Dual-layer recoil (deterministic pattern + variance + smart recovery spring deducting player mouse compensation) + dynamic bloom cone + directional armor-scaled aim-punch flinch. |
| **Hit-Feel, Grenades & Combat VFX Bridge** | `game.rs:1216,1623,1663,1834`: `act.grenade` (`[G]`) does nothing; `pending_ring` discarded; muzzle/casings/SFX skipped for AI squadmates (`i != cur_cam_idx`); zombies have zero knockback/stagger and instantly vanish on death; no incoming damage bearing. | **Direct cause of `#11` "Dead combat feel in-frame"** — boss fight shows no muzzle flash/tracers/casings/impacts; no directional damage arc; no grenade tactics; flat hit reactions. | 3-zone hitboxes (Head/Torso/Legs) + bullet penetration + directional stagger/knockback + cookable bouncing Frag Grenades + active Ring of Fire zone + multi-kill/headshot streak engine + rich decoupled ECS Events emitted for **all** operators (human & AI) feeding `@render-eng`, `@anim-eng`, and `@ui-designer`. |
| **Audio Engine** | `audio.rs:1-164`: 22,050 Hz mono toy beeps; 6 weapons share 1 `rifle_shot`; `round_horn` clones `warden_roar`; `buy_chime` reused for 6 unrelated actions; zero reverb, zero footsteps, zero ambience, zero spatialization. | Thin, repetitive, lifeless arcade audio that fails to sell industrial horror atmosphere or firearm lethality. | 44.1 kHz pure-Rust DSP synthesizer (Cytomic SVF, Moorer concrete bunker reverb, tanh saturation, metallic modal resonator) generating 5-layer weapon audio (3 variants/gun + PaP harmonic layer), multi-stage reloads, surface footsteps, spatialized zombie/boss audio, horror brass round sting, PaP chime, power spool-up, and seamless looping reactor drone. |

### 0.1 Non-Negotiable AI Parity Firewall (Contract with `@ai-guardian`)

Auditing `gpu_trainer/train_multimap_v5.py` (lines 678–760) and `native/src/ai/sensors.rs` reveals the exact physics distribution the `GEN 550 v5 ADAPTABLE TarMAC` policy was trained on:
- Fixed decision cadence: `AI_DECISION_DT = 0.05` (20 Hz).
- Exact AI constants: `BASE_WALK_SPEED = 5.25`, `AI_SPRINT_SPEED = 7.60` (or `5.25 * 1.50` in current runtime), `GRAVITY = -17.0`, `JUMP_VEL = 5.85`, `PLAYER_RADIUS = 0.38`, `step_up = 0.72`, `stair_glue = 0.55`, `AI_PITCH_DAMPING = 2.8`, `MAX_TURN_YAW_RATE = 4.6`, `MAX_AIM_PITCH_RATE = 2.6`, `hurt_cd < 0.65` hit-grace, stamina `-22/+26`, `field_timer = 7.5`.
- Direct horizontal velocity tracking (`vel.xz = wish * spd`) and pure look-ray alignment without recoil-induced pitch drift or aim-punch corruption.

**Architectural Rule — Strict Human vs. AI Kinematics Separation:**
1. **Human Operators (`op.is_human == true`)** execute the full AAA Kinesthetic Controller (counter-strafe braking curves, coyote time, jump buffering, momentum slide + slide-cancel, semi-auto trigger discipline, full recoil climb + smart recovery, sprint-to-fire delay, directional aim-punch, grenade cooking).
2. **AI Operators (`op.is_human == false`)** retain **100% training-faithful kinematics** (`train_multimap_v5.py` velocity response, exact `AI_PITCH_DAMPING = 2.8`, zero aim-punch perturbing `op.pitch`/`op.yaw`, zero sprint-to-fire lockout eating 20 Hz boolean fire decisions, `0.04 * (dt / 0.05)` dt-scaled `stuck_score` threshold at 60 Hz per `#15`, `out[7] = 0.0` preserved in `sensors.rs`).
3. **Presentation Layer Is Unified:** Both Human and AI operators emit identical **ECS Combat, Movement, and Audio Events** (`WeaponFireEvent`, `BulletImpactEvent`, `KillEvent`, `FootstepEvent`, `ReloadStageEvent`, etc.), AND whenever the player spectates an AI bot (`cam_idx` in `0..3` during `Squad4Ai`), the camera rig applies the exact same **stair smoothing spring, eye-height spring, dynamic FOV, camera roll banking, and procedural recoil viewkick** cosmetically without mutating AI simulation state!

---

## 1. AAA FPS Movement & Camera Kinesthetics

Target feel benchmark: **Call of Duty: Modern Warfare III / Black Ops 6** grounded tactical crispness blended with **Titanfall 2 / Apex Legends** momentum-preserving slides and forgiveness polish.

### 1.1 Horizontal Acceleration, Friction & Counter-Strafing (Human Path)

Replace the uniform `lerp` with a 3-regime planar velocity integrator operating on `vel_xz = Vec2(vel.x, vel.z)` and unit `wish_dir` (`wish_mag = wish.length().min(1.0)`):

```rust
pub struct MovementTuning {
    pub walk_speed: f32,            // 5.25 m/s (matches map scale & AI)
    pub sprint_mult: f32,           // 1.50 (7.875 m/s)
    pub crouch_mult: f32,           // 0.62 (3.255 m/s)
    pub ads_mult: f32,              // 0.64 (3.36 m/s; weapon-scaled in §2.1)
    pub strafe_mult: f32,           // 0.94 (subtle directional weight)
    pub backpedal_mult: f32,        // 0.86
    pub ground_accel: f32,          // 48.0 m/s² (snappy 0 -> walk in ~110ms)
    pub ground_friction: f32,       // 42.0 m/s² (crisp stop in ~125ms, zero ice-skating)
    pub counter_strafe_mult: f32,   // 1.85x accel when reversing direction (dot < -0.15)
    pub air_accel: f32,             // 14.0 m/s²
    pub air_wish_speed_cap: f32,    // 2.60 m/s (Source/Titanfall projection cap)
    pub air_drag: f32,              // 0.45 /s (minimal drag preserves slide-hop carry)
}
```

**Algorithm (per substep `dt`):**
1. **Directional Target Speed:** Compute `target_speed = walk_speed * stance_mult * perk_mult * dir_mult`, where `dir_mult` blends `1.0` (forward), `0.94` (lateral), `0.86` (backward) when not sprinting.
2. **Grounded Regime (`is_grounded && !is_sliding`):**
   - If `wish_mag < 0.01`: apply crisp linear friction deceleration toward zero: `speed = (speed - ground_friction * dt).max(0.0)`.
   - Else: compute `alignment = vel_xz.normalize_or_zero().dot(wish_dir)`.
     - If `speed > 0.5 && alignment < -0.15` (counter-strafe / direction snap): apply boosted braking rate `rate = ground_accel * counter_strafe_mult` (`88.8 m/s²`) toward `wish_dir * target_speed`.
     - Else: move `vel_xz` toward `wish_dir * target_speed` at `ground_accel * dt` (if currently exceeding `target_speed`, e.g., immediately post-slide-cancel, decay excess speed smoothly at `ground_friction * 0.55 * dt` so momentum bleeds off organically instead of hitting a brick wall!).
3. **Airborne Regime (`!is_grounded`):**
   - Source/Quake/Titanfall-style `air_accelerate`:
     ```rust
     let current_proj = vel_xz.dot(wish_dir);
     let add_speed = (air_wish_speed_cap * wish_mag - current_proj).max(0.0);
     let accel_speed = (air_accel * target_speed * dt).min(add_speed);
     vel_xz += wish_dir * accel_speed;
     vel_xz *= (-air_drag * dt).exp();
     ```
   - Result: Jumping out of a sprint or tactical slide **conserves horizontal velocity** while still letting the player subtly curve around pillars and dodge Warden shockwaves in mid-air without infinite bunny-hop exploits.

### 1.2 Forgiveness Architecture: Coyote Time, Jump Buffering & Apex Hang

| Parameter | Value | Exact Rule |
| :--- | :--- | :--- |
| `COYOTE_TIME` | `0.100 s` (100 ms) | Reset to `0.100` on every grounded frame. Decrements by `dt` while airborne. Set to `0.0` immediately when a jump executes (prevents double-jump!). |
| `JUMP_BUFFER_TIME` | `0.120 s` (120 ms) | Set to `0.120` on `keys.just_pressed(Space)`. Decrements by `dt`. Consumed immediately on the first frame where `coyote_timer > 0.0 || is_sliding` (triggers Jump or Slide-Cancel Hop!). |
| `JUMP_VEL` | `5.85 m/s` | Exact match with `FacilityMap` & Warden shockwave clearance (`peak = 1.01m > 0.72m`). |
| `GRAVITY` | `-17.0 m/s²` | Apex hang-time polish: while `!is_grounded && vel.y.abs() < 1.15`, scale effective gravity by `0.86` for tactile air-control feel (adds only `+0.03m` peak height, negligible gameplay drift). |
| `FALL_GRAVITY_MULT` | `1.12` | When `vel.y < -1.15`, slightly snappier descent prevents floaty "moon gravity" feel when dropping from Upper Catwalk (`+4.2m`). |

### 1.3 Stair Step-Up Smoothing & Critically Damped Eye-Height Spring

**Root Cause Analysis:** `FacilityMap::resolve_support_y(x, cur_y, z, 0.72)` jumps `pos.y` discretely up to `0.72m` when transitioning onto staircase lips (`stair_up_west/east`, `ramp_down_west/east`) or curb ledges, and `OperatorState::eye_pos()` switches instantaneously between `1.65 / 1.12 / 0.88 / 0.55`.

**Critically Damped 2nd-Order Spring Primitive (`DamperSpring`):**
Used across camera height, stair smoothing, FOV, camera roll, landing dip, and recoil recovery. Analytical/semi-implicit integration guarantees unconditional stability at any FPS (30 Hz to 360 Hz):

```rust
#[derive(Debug, Clone, Copy, Default)]
pub struct ScalarSpring {
    pub value: f32,
    pub velocity: f32,
}

impl ScalarSpring {
    /// Exact analytical critically-damped (zeta = 1.0) or underdamped step.
    /// Stable for any dt; zero oscillation when zeta >= 1.0.
    pub fn step_critical(&mut self, target: f32, omega: f32, dt: f32) -> f32 {
        let x = self.value - target;
        let e = (-omega * dt).exp();
        let c1 = x;
        let c2 = self.velocity + omega * x;
        self.value = target + (c1 + c2 * dt) * e;
        self.velocity = (c2 - omega * (c1 + c2 * dt)) * e;
        self.value
    }

    pub fn impulse(&mut self, dv: f32) {
        self.velocity += dv;
    }
}
```

**Camera Vertical Composition (`eye_y_final`):**
1. **Stair Step-Up Smoother (`stair_offset: ScalarSpring`):**
   - Whenever an operator stays grounded (`was_grounded && is_grounded`) and `let dy = new_pos.y - prev_pos.y;` satisfies `0.015 < dy.abs() <= 0.75` (a step-up or ramp-seam pop):
     - Offset `stair_offset.value = (stair_offset.value - dy).clamp(-0.65, 0.65);`
   - Each frame: `stair_offset.step_critical(0.0, 24.0, dt)` (~95% settled in 125ms; zero upward camera pop!).
2. **Stance Eye-Height Spring (`stance_eye: ScalarSpring`):**
   - Target heights (unified 1:1 with `sensors.rs` & `@ai-guardian` `#15`): Stand `1.65 m`, Crouch `1.05 m`, Slide `0.82 m`, Downed `0.55 m`.
   - `stance_eye.step_critical(target_eye, 19.0, dt)`.
3. **Landing Dip Spring (`landing_dip: ScalarSpring`):**
   - On transition `!was_grounded && is_grounded`, compute `fall_speed = (-pre_land_vel_y).max(0.0)`.
   - If `fall_speed > 2.2`:
     - `let norm = ((fall_speed - 2.2) / 10.0).clamp(0.0, 1.0);`
     - Inject impulse `landing_dip.impulse(-1.8 - norm * 4.4)` (produces `-0.04m` light hop dip up to `-0.22m` heavy catwalk drop dip!).
     - Inject subtle camera pitch nod `landing_pitch_dip.impulse(-0.22 - norm * 0.65)`.
     - Emit `MovementEvent::Land { operator_idx, pos, impact_speed: fall_speed }` (drives viewmodel weight drop + scaled landing thud SFX!).
   - Each frame: `landing_dip.step_critical(0.0, 18.0, dt)` (clamped to `[-0.26, 0.04]`).
4. **Final Camera Eye Position:**
   `cam_eye = op.pos + Vec3::Y * (stance_eye.value + stair_offset.value + landing_dip.value + bob_y)`
   *(Note: Ballistic raycasts for humans use `op.pos + Vec3::Y * stance_eye.value` so shots always align dead-center with the rendered crosshair!)*

### 1.4 Momentum-Preserving Tactical Slide & Slide-Cancel

- **Activation:** `act.crouch_slide_pressed` (or held while entering sprint threshold) when `is_grounded && !is_sliding && slide_cd <= 0.0 && stamina >= 18.0 && horiz_speed >= 6.0`.
- **Entry Velocity:**
  - `slide_dir = vel_xz.normalize_or_zero()` (falls back to `wish_dir`).
  - `slide_speed = horiz_speed.max(BASE_WALK_SPEED * SPRINT_MULT) * 1.35` -> clamped to `[10.4, 12.2] m/s` (scales naturally with Stamin-Up `+15%` and Aether Shroud `+30%`!).
  - Deduct `18.0` stamina; set `slide_timer = 0.68 s`, `slide_cd = 0.72 s`, `slide_elapsed = 0.0`.
- **Slope Momentum Carry (Titanfall/Apex Ramp Physics):**
  - Probe `ahead_y = map.resolve_support_y(pos.x + slide_dir.x * 0.8, pos.y, pos.z + slide_dir.z * 0.8, 0.72)`.
  - `slope = (ahead_y - pos.y) / 0.8`.
  - If `slope < -0.10` (sliding *down* West/East staircases or Sub-Level Reactor ramps!): reduce slide friction by `65%` and grant `+3.8 * (-slope) * dt` downhill acceleration (capped at `13.2 m/s`) while pausing `slide_timer` decay up to `0.45s` extra!
  - If `slope > 0.12` (sliding *uphill*): increase deceleration `1.7x` so uphill slides end naturally.
- **Lateral Carve:** Player strafe input rotates `slide_dir` smoothly at up to `±0.42 rad/s` (`~24°/s`) for steering around pillars/zombies.
- **Slide-Cancel Mechanics (Two Authentic CoD/Apex Cancels):**
  1. **Jump Slide-Cancel (Slide-Hop):** Pressing Jump (`jump_buffer_timer > 0.0`) after `slide_elapsed >= 0.07 s`:
     - Immediately exits slide (`is_sliding = false`, `is_crouching = false`).
     - Executes Jump (`vel.y = JUMP_VEL * 1.03`), preserving horizontal slide momentum capped at `9.2 m/s`!
     - Resets `sprint_to_fire_timer = 0.0` so the player can shoot immediately mid-hop!
     - Emits `MovementEvent::SlideCancel`.
  2. **Crouch/ADS Slide-Cancel:** Re-pressing Crouch OR engaging ADS after `slide_elapsed >= 0.14 s`:
     - Immediately exits slide into crisp ready stance, decaying horizontal speed smoothly via ground friction (`vel_xz *= 0.78`), halving ADS entry time for snappy corner peeks!

### 1.5 Dynamic FOV Punch & Camera Roll Banking

Driven by two critically damped springs on `PlayerMovementState` (applied to `Projection::Perspective(p)` and `Transform::rotation` on `MainCamera` in `core::camera`):

| State / Event | Target FOV Offset (from `MatchSettings.base_fov_deg`, default `80.0°`) | Target Camera Roll | Spring Frequency (`omega`) |
| :--- | :--- | :--- | :--- |
| **Idle / Walk** | `0.0°` (`80.0°`) | `0.0°` | `14.0 rad/s` |
| **Strafing (A/D)** | `0.0°` | `±1.5°` (attenuated `×0.25` in ADS) | `18.0 rad/s` |
| **Sprinting** | `+5.5°` (`85.5°`) | Strafe roll `±1.8°` | `13.0 rad/s` |
| **Tactical Slide** | `+8.5°` (`88.5°`, scaled by `speed / 10.6`) | `±3.8°` (toward strafe dir, or `+3.2°` right tactical lean) | `16.0 rad/s` |
| **ADS Zoom** | Weapon-specific: `-10°` (Pistol/SMG/Shotgun), `-14°` (AR/Raygun), `-18°` (M14 DMR) | `0.0°` (level horizon for sight alignment) | `22.0 rad/s` |
| **Heavy Shot / Explosion FOV Kick** | Instant impulse `-0.5°` to `-2.4°` (brief recoil punch) | Trauma micro-roll | `28.0 rad/s` |

### 1.6 Floor Surface Classification & Stride-Synced Footsteps

Using `FacilityMap::data.walkable_surfaces`, classify the active surface under `op.pos` (zero map JSON changes required!):
- `FloorMaterialKind::Concrete`: `slab_courtyard`, `slab_armory`, `slab_biolab`, `slab_generator_*`
- `FloorMaterialKind::MetalGrate`: `slab_catwalk_w/e`, `slab_command_overlook`, `slab_center_bridge`, `stair_up_west/east`
- `FloorMaterialKind::WetSteel`: `slab_reactor_vault`, `ramp_down_west/east`

Each grounded operator accumulates planar distance `footstep_accum += horiz_speed * dt`. Crossing the stride threshold (`2.15m` walk, `2.70m` sprint, `1.60m` crouch) resets `footstep_accum` and emits `MovementEvent::Footstep { operator_idx, pos, sprinting, floor_kind }`, driving spatialized/first-person footsteps AND synchronizing subtle camera bob peaks.

---

## 2. AAA Gunplay, Ballistics, Recoil & Hit-Feel Architecture

### 2.1 Complete 8-Weapon Mechanical Tuning Matrix (`native/src/weapons.rs`)

Every firearm receives a distinct combat identity, handling cadence, recoil curve, spread envelope, penetration rating, and Pack-a-Punch evolution:

| Weapon (`WeaponId`) | Class / Mode | Base Dmg × Pellets | HS Mult | Range Dropoff (Start–End / Min) | RPM | Mag / Res | Reload (Tac / Empty / MagIn%) | ADS In / S2F (ms) | ADS FOV Δ | Hip Spread (Min→Max) / ADS | Recoil Pitch / Yaw / 1st-Kick | Recov ω | Pierce | Stagger / Knockback |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M1911`** | Sidearm (Semi) | `48 × 1` | `2.6×` | `14–32m / 0.65` | `400` | `8 / 80` | `1.30 / 1.55s / 62%` | `120 / 95` | `-10°` | `0.014→0.042 / 0.0025` | `0.030 / ±0.008 / 1.15×` | `19.0` | `1` | `0.14s / 1.2` |
| **`M14`** | Battle DMR (Semi) | `124 × 1` | `3.0×` | `26–58m / 0.78` | `320` | `10 / 110` | `1.85 / 2.20s / 65%` | `215 / 210` | `-18°` | `0.022→0.062 / 0.0012` | `0.052 / +0.007 / 1.35×` | `15.5` | `2` | `0.28s / 2.8` |
| **`MP40`** | Heavy SMG (Auto) | `84 × 1` | `2.2×` | `14–34m / 0.60` | `560` | `32 / 224` | `1.90 / 2.25s / 64%` | `155 / 125` | `-11°` | `0.015→0.048 / 0.0042` | `0.021 / ±0.011 / 1.10×` | `18.0` | `1` | `0.12s / 1.4` |
| **`AK-74u`** | Compact SMG (Auto) | `96 × 1` | `2.3×` | `16–38m / 0.64` | `660` | `30 / 240` | `1.80 / 2.15s / 62%` | `165 / 135` | `-11°` | `0.017→0.055 / 0.0046` | `0.027 / +0.012 / 1.25×` | `16.5` | `1` | `0.15s / 1.7` |
| **`STG-44`** | Assault Rifle (Auto) | `112 × 1` | `2.5×` | `22–48m / 0.72` | `600` | `30 / 270` | `1.95 / 2.30s / 66%` | `195 / 175` | `-14°` | `0.020→0.056 / 0.0028` | `0.025 / -0.008 / 1.20×` | `17.0` | `2` | `0.18s / 2.0` |
| **`Galil`** | Elite AR (Auto) | `136 × 1` | `2.6×` | `24–54m / 0.76` | `690` | `35 / 315` | `2.05 / 2.45s / 67%` | `205 / 185` | `-14°` | `0.019→0.054 / 0.0024` | `0.023 / +0.009 / 1.15×` | `17.5` | `2` | `0.20s / 2.2` |
| **`Stakeout`** | Pump Shotgun (Semi, Shell-by-Shell) | `58 × 8` | `1.9×` | `8–20m / 0.32` | `88` | `6 / 54` | `0.44s/shell (interruptible)` | `210 / 200` | `-9°` | `0.056→0.078 / 0.036` | `0.078 / ±0.018 / 1.10×` | `13.5` | `1` | `0.45s / 5.4` |
| **`Raygun`** | Wonder Plasma (Semi, Splash) | `440 × 1` (`+240` splash 2.6m) | `2.2×` | `No dropoff` | `205` | `20 / 160` | `2.10 / 2.35s / 70%` | `160 / 130` | `-12°` | `0.009→0.026 / 0.0015` | `0.032 / ±0.006 / 1.05×` | `20.0` | `1` | `0.38s / 4.2` |

*Notes:*
- **Stakeout** moves from 6 pellets to **8 tighter-ring pellets** (1 center-weighted + 7 golden-angle ring pellets with small jitter) so close-range blasts feel devastating and predictable instead of RNG whiffs!
- **Semi-Auto Trigger Discipline (Humans Only):** Weapons with `automatic == false` (`M1911`, `M14`, `Stakeout`, `Raygun`) require `mouse.just_pressed(Left)` (with an **80ms trigger-input buffer** so rapid clicking just before `fire_cd` finishes fires cleanly on frame 0!). AI operators continue evaluating their 20 Hz `act.fire` boolean directly.

### 2.2 Pack-a-Punch Evolution (Tier 0 -> Tier I -> Tier II -> Tier III)

Pack-a-Punch is no longer just a flat damage multiplier — each tier visibly, audibly, and mechanically transforms the weapon:

| Tier | Damage | Mag Size | Reserve | RPM | Recoil Mult | ADS & Reload Speed | Audio / VFX Signature |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Tier 0** | `1.0×` | `1.0×` | `1.0×` | `1.00×` | `1.00×` | `1.00×` | Standard caliber muzzle flash (amber), brass tracers, dry ballistic audio |
| **Tier I** | `2.1×` | `1.5×` | `1.40×` | `1.10×` | `0.84×` | `1.14×` | Cyan-violet Aether tracer, Tier-I plasma harmonic audio overlay |
| **Tier II** | `3.4×` | `1.8×` | `1.65×` | `1.18×` | `0.72×` | `1.24×` | Bright violet-cyan double-core tracer, deeper harmonic shimmer |
| **Tier III** | `5.0×` | `2.1×` | `1.90×` | `1.26×` | `0.62×` | `1.34×` | Overcharged crimson-violet Aether arc tracer + heavy resonant plasma tail |

**Weapon-Specific Pack-a-Punch Signature Traits (active at `pap_tier >= 1`):**
- **`M1911` -> `MUSTANG MK.II`:** Fires micro-explosive Aether rounds (`2.2m` splash radius, `0.65×` splash damage, radial zombie stagger, zero self-damage at Tier II+!).
- **`M14` -> `MNESIA DMR`:** Penetration upgraded to **3 zombies** + `+0.5×` bonus headshot multiplier (`3.5×` total!).
- **`Stakeout` -> `RAID BREACHER`:** Reloads **2 shells per pump insertion** + tighter choke (`0.82×` spread) + incendiary stagger shockwave!
- **`Raygun` -> `PORTER X2`:** Splash radius expanded `2.6m -> 3.6m`, **zero self-damage**, and `+25%` knockback impulse!
- **Auto Rifles/SMGs (`MP40`, `AK-74u`, `STG-44`, `Galil`):** `+1` extra zombie penetration and enhanced horizontal recoil stabilization (`0.65×` yaw drift).

### 2.3 True Recoil Pattern, Smart Recovery Spring & Dynamic Bloom

**Architecture (in `native/src/combat/recoil.rs`):**
Every human operator maintains a `RecoilState`:
```rust
#[derive(Debug, Clone, Default)]
pub struct RecoilState {
    /// Current persistent aim climb offset (pitch > 0 = up, yaw = horizontal)
    pub aim_offset: Vec2,
    /// Portion of aim_offset eligible for automatic recovery (reduced if player pulls down!)
    pub recovery_budget: Vec2,
    /// Short-duration snappy viewkick spring (visual camera punch + roll)
    pub view_punch_pitch: ScalarSpring,
    pub view_punch_yaw: ScalarSpring,
    pub view_punch_roll: ScalarSpring,
    /// Consecutive shots in current burst (indexes deterministic pattern curve)
    pub burst_shot_idx: u32,
    /// Seconds since last shot (controls recovery delay & burst reset)
    pub time_since_shot: f32,
    /// Dynamic bloom accumulation (0.0..1.0 normalized between hip_min and hip_max)
    pub bloom: f32,
    /// Directional aim-punch flinch springs (from incoming zombie/boss damage)
    pub flinch_pitch: ScalarSpring,
    pub flinch_yaw: ScalarSpring,
    pub flinch_roll: ScalarSpring,
}
```

**On Each Shot (`on_weapon_fire`):**
1. **Deterministic Pattern Curve + Bounded Jitter:**
   - Each weapon defines an 8-shot directional bias curve `(pitch_scale, yaw_bias)` (e.g., `AK-74u` kicks sharp up-right on shots 1–4 then whips left on 5–8; `STG-44` climbs steady up-left; `Galil` is tight vertical with gentle S-curve; `M14` has strong 1.35× first-shot vertical snap).
   - Shots past index 7 cycle smoothly across indices 4..8 with `±15%` bounded PRNG variation.
   - Multiplied by: ADS recoil factor (`0.72×`), crouch/slide stability (`0.78×`), Pack-a-Punch recoil reduction (`0.84 / 0.72 / 0.62×`).
2. **Apply to Aim Offset & View-Punch:**
   - `aim_offset.y = (aim_offset.y + dpitch).clamp(0.0, 0.34);`
   - `aim_offset.x = (aim_offset.x + dyaw).clamp(-0.18, 0.18);`
   - `recovery_budget += Vec2::new(dyaw, dpitch);`
   - Inject crisp view-punch impulse into `view_punch_pitch` (`+dpitch * 14.0`), `view_punch_yaw` (`dyaw * 10.0`), and `view_punch_roll` (`(rng ± 1.0) * dpitch * 6.5` — subtle barrel torque roll!).
   - Expand `bloom = (bloom + spec.bloom_per_shot).min(1.0);`
   - Emit `WeaponFireEvent` carrying `recoil_impulse` so `@anim-eng` kicks the viewmodel Z-axis + muzzle climb in lockstep!
3. **Mouse-Compensation-Aware Recovery (`step_recoil`):**
   - When the human drags the mouse **down** (`mouse_delta.y > 0.0`, compensating pitch) while `recovery_budget.y > 0.0`:
     - Convert mouse pitch delta `comp = (mouse_delta.y * sens).min(recovery_budget.y)`.
     - Subtract `comp` directly from `aim_offset.y` AND `recovery_budget.y` (instead of dragging `op.pitch` blindly down!).
     - Result: pulling down cleanly fights the climb, and releasing the trigger **never** dips the crosshair below the target!
   - When `time_since_shot > (60.0 / rpm) * 1.25`:
     - Spring `recovery_budget` back to zero at `spec.recoil_recovery_omega` (`13.5..20.0 rad/s`), dragging `aim_offset` down by the exact same delta until original pre-burst aim is restored.
   - `bloom` decays smoothly at `spec.bloom_decay_rate * dt` (faster while ADS or crouched).
   - `burst_shot_idx` resets to `0` once `time_since_shot > 0.28 s`.

**Effective Spread Cone (`compute_current_spread_rad`):**
```rust
let base_hip = spec.hip_spread_min.lerp(spec.hip_spread_max, recoil.bloom);
let base = base_hip.lerp(spec.ads_spread * (1.0 + recoil.bloom * 0.35), op.ads_blend);
let move_factor = 1.0 + (horiz_speed / BASE_WALK_SPEED).clamp(0.0, 1.5) * 0.35 * (1.0 - op.ads_blend * 0.70);
let air_factor = if !op.is_grounded { 1.85 } else { 1.0 };
let stance_factor = if op.is_crouching || op.is_sliding { 0.78 } else { 1.0 };
let spread_rad = (base * move_factor * air_factor * stance_factor).clamp(0.0008, 0.14);
```
This exact `spread_rad` is stored on `OperatorState.current_spread_rad` so `@ui-designer`'s dynamic tactical crosshair opens and tightens in exact 1:1 visual correspondence with actual bullet dispersion!

**Directional Aim-Punch (Flinch on Damage):**
- Triggered only on human operators (`is_human == true`).
- Damage factor `f = (dmg / 40.0).clamp(0.35, 1.6) * if armor > 0.0 { 0.50 } else { 1.0 }`.
- Using camera-relative damage bearing `bearing_rad`:
  - `flinch_pitch.impulse(1.8 * f)` (brief upward jolt)
  - `flinch_roll.impulse(-bearing_rad.sin() * 2.4 * f)` (head snaps *away* from blow direction!)
  - `flinch_yaw.impulse(-bearing_rad.sin() * 1.1 * f)`
- Decays cleanly via critically damped springs (`omega = 20.0 rad/s`, settled in ~150ms — visceral impact without motion sickness).

### 2.4 Localized Hitboxes, Bullet Penetration, Stagger/Knockback & Directional Damage

1. **3-Zone Analytical Ray-Zombie Intersection (`combat/weapons_sim.rs`):**
   - **Zone 1 — Head Sphere:** center `z.pos + Y * z.head_y`, radius `0.30m` (`0.50m` Warden). Priority tolerance: if both head and torso intersect and `t_head <= t_torso + 0.18`, award **Headshot**!
   - **Zone 2 — Upper Torso Capsule:** segment `[z.pos + Y * (head_y * 0.48), z.pos + Y * (head_y * 0.88)]`, radius `z.radius * 1.08`. Multiplier `1.0×`.
   - **Zone 3 — Lower Legs Capsule:** segment `[z.pos + Y * 0.10, z.pos + Y * (head_y * 0.48)]`, radius `z.radius * 0.92`. Multiplier `0.80×` + applies a `0.35s` leg-stumble slow (`0.65×` speed).
   - **Penetration:** Collect up to `spec.penetration_count` (+ PaP bonus) unique zombie hits sorted by ray `t < wall_dist`, scaling damage by `0.75^(pass_idx)` per zombie pierced!
   - **Range Dropoff:** Linear attenuation between `range_dropoff_start` and `range_dropoff_end` down to `min_damage_ratio`.

2. **Zombie Knockback, Stagger & Death-Collapse Handoff (`ZombieEntity` + `ZombieDying`):**
   - Each zombie carries `knockback_vel: Vec3` (damped at `exp(-11.0 * dt)`), `stagger_timer: f32`, `leg_slow_timer: f32`, and `alive: bool`.
   - On bullet/melee/explosion hit:
     - Apply horizontal impulse `knockback_vel += hit_dir_xz * spec.knockback_force * mass_inv` (`mass_inv`: Sprinter `1.25`, Trooper `1.0`, Brute `0.45`, Warden `0.12`).
     - Headshots & shotgun blasts trigger `stagger_timer` (`0.18–0.45s` movement speed damped to `25%`, attack cooldown extended `+0.25s`; Warden resists regular bullet stagger except on explosions & phase shifts).
     - Emit `DamageDealtEvent { attacker_idx, target_entity, target_kind, damage, hit_pos, hit_dir, is_headshot, is_melee, is_explosive, remaining_hp }` so `@anim-eng` fires upper-body hit-flinch procedural bone recoil!
   - **Clean Death-Collapse Lifecycle (eliminating instant vanishing):**
     - When `z.hp <= 0.0`, instead of `despawn_recursive()` on frame 0: set `z.alive = false`, insert `ZombieDying { timer: 1.65, max_time: 1.65, hit_dir, is_headshot }` (Warden `3.2s`), exclude immediately from `SensorZombie` snapshot & hitboxes & zombie AI attacks, and emit `KillEvent` so `@anim-eng` plays a smooth ragdoll/collapse fall animation before despawn at `timer <= 0.0`! *(Note: `active_z` wave counter counts `z.alive && z.hp > 0.0` so round transitions never stall!)*

3. **Directional Incoming Damage Vector (`PlayerDamagedEvent`):**
   - `apply_damage_to_operator(op, dmg, source_world_pos: Option<Vec3>, is_shockwave: bool)`:
   - Computes exact camera-relative angle in `[-PI, PI]` where `0 = dead ahead`, `+PI/2 = right`, `-PI/2 = left`, `±PI = directly behind`:
     ```rust
     let bearing_rad = if let Some(src) = source_world_pos {
         let delta = src - op.pos;
         let fwd = Vec2::new(-op.yaw.sin(), -op.yaw.cos());
         let right = Vec2::new(op.yaw.cos(), -op.yaw.sin());
         let d2 = Vec2::new(delta.x, delta.z);
         d2.dot(right).atan2(d2.dot(fwd))
     } else {
         0.0
     };
     ```
   - Emits `PlayerDamagedEvent { operator_idx, damage, armor_absorbed, armor_broke, source_world_pos, relative_bearing_rad: bearing_rad, is_shockwave, downed }` directly to `@ui-designer`'s 360° `damage_arc.wgsl`, `core::camera` aim-punch, and `audio.rs`!

4. **Multi-Kill & Headshot Streak Engine (`OperatorState.kill_streak` / `headshot_streak`):**
   - Per-operator `kill_streak_timer = 2.6 s`, `kill_streak`, `headshot_streak`.
   - Packed into `KillEvent { streak_count, headshot_streak, .. }`:
     - Rapid kills: `2 = DOUBLE KILL`, `3 = TRIPLE KILL`, `4 = QUAD FEED`, `5+ = CARNAGE`
     - Consecutive headshots: `3 / 5 / 10` awards bonus points (`+50 / +150 / +300`) and triggers ascending streak audio chimes in `audio.rs`!

5. **Frag Grenade Physics & Concussion Wave (`combat/explosives.rs`):**
   - Human operators start with `2` Frag Grenades (max `4`, `+2` resupplied on every round transition).
   - **Cooking (`[G]`):** Pressing `G` pulls the pin (`grenade_cook_timer = 3.2 s`, emits `WeaponStateEvent::GrenadeCookStart`). Releasing `G` (or auto-release at `0.15s` remaining) spawns `GrenadeEntity` at `eye + fwd * 0.45 + right * 0.15` with velocity `look_dir * 16.5 + Vec3::Y * 3.4 + op.vel * 0.35` and emits `WeaponStateEvent::GrenadeThrown`.
   - **3D Multi-Floor Bounce Physics:** Integrates `GRAVITY = -17.0` against `FacilityMap::resolve_horizontal` and `resolve_support_y`. Detects wall/floor collisions via delta-normal reflection with restitution `0.42`, tangential friction `0.72`, spin damping, and spatialized `grenade_bounce` clinks (speed-gated `> 1.4 m/s`).
   - **Detonation (`fuse <= 0.0`):**
     - Blast radius `6.8 m`, max damage `680.0` at center with smooth `(1.0 - (d / 6.8).powf(1.4))` falloff, attenuated to `35%` behind solid cover (`!map.has_los`).
     - Radial launch/knockback impulse (`+9.5 m/s` horizontal + stagger `0.65s`) on all affected zombies (Warden takes `10%` max HP cap + brief `0.35s` stagger).
     - Concussion shockwave on nearby operators within `11.0m`: distance-scaled `CameraRigState.shake_trauma`, `trauma_aberration`, FOV punch, and subtle self-damage (`<= 38` if `< 4.2m`, never fatal at `> 50` HP).
     - Emits `GrenadeDetonateEvent { owner_idx, world_pos, radius: 6.8, kind: ExplosionKind::FragGrenade }` for `@render-eng` fireball/debris/light flash and `audio.rs` boom!

6. **Tactile Weapon Handling States:**
   - **Sprint-to-Fire (`sprint_to_fire_timer`):** While sprinting, `sprint_to_fire_timer` charges up to `spec.sprint_to_fire_time` (fast ramp). Stopping sprint or pulling trigger counts down `sprint_to_fire_timer` before firing. Slide-cancel immediately zeroes `sprint_to_fire_timer`!
   - **Interruptible & Staged Reload:**
     - Tracks `reload_stage: ReloadStage (None | MagOut | MagInsert | BoltRack | ShellInsert)` and normalized progress `1.0 - (reload_timer / reload_duration)`.
     - Emits `WeaponStateEvent::ReloadStageReached { operator_idx, stage }` at exact timestamps (`0.12` MagOut, `spec.reload_mag_in_frac` MagInsert, `0.84` BoltRack) so `@anim-eng` and `audio.rs` stay frame-locked!
     - **Reload-Cancel:** Ammo commits to `mag_ammo` at `reload_mag_in_frac` (`reload_mag_committed = true`). Sprinting or quick-swapping after `MagInsert` keeps the loaded magazine and immediately returns to combat ready; interrupting *before* `MagInsert` emits `WeaponStateEvent::ReloadCancelled` without losing reserve ammo.
     - **Stakeout Shell-by-Shell:** Cycles `0.44s` per shell (`0.26s` with Speed Cola; 2 shells/cycle when Pack-a-Punched!). Pulling the trigger mid-reload finishes the current shell and fires immediately!
   - **Weapon Inspect (`[I]`):** Enters `inspect_timer = 2.8 s` when idle/walking, emitting `WeaponStateEvent::WeaponInspect { operator_idx }` to `@anim-eng`. Any combat input (Fire, ADS, Sprint, Reload, Knife, Grenade, Switch) cancels inspect on frame 0 with zero delay (`WeaponStateEvent::InspectCancelled`).
   - **Tactical Melee Knife (`[V]`):** Checks forward `2.8m` cone (`dot > 0.55`). If a zombie is in range, grants a crisp `0.11s` forward lunge velocity boost (`+3.2 m/s`, clamped before zombie radius so zero clipping), deals `165.0` base damage (`+120` bonus if PaP weapon active), applies heavy `4.2 m/s` knockback + `0.45s` stagger, triggers hitmarker & gore VFX, and emits `WeaponStateEvent::MeleeSlash { operator_idx, hit }`.
   - **Ring of Fire Fix (`RingOfFireZone`):** Actually spawns the `7.5s`, `3.8m` radius zone entity at cast location! Every operator standing inside gets `+60%` weapon damage, `+25%` RPM, and draws shots directly from reserve ammo (when available), emitting `FieldUpgradeEvent` so `@render-eng` renders the glowing fire ring.

---

## 3. AAA Procedural & Layered FPS Audio Design (`native/src/audio.rs`)

### 3.1 Architecture & Pure-Rust 44.1 kHz DSP Pipeline

**Zero external crate bloat:** Everything synthesizes deterministically in pure Rust at startup into Bevy `Assets<AudioSource>` at **44,100 Hz, 16-bit PCM WAV** (~140 ms startup build time, ~7 MB RAM, **0 bytes on disk**).

**Core DSP Building Blocks (`native/src/audio.rs`):**
1. **`TptSvf` (Cytomic Linear Trapezoidal State Variable Filter):**
   - Simultaneously produces `lp`, `bp`, `hp`, `notch` with unconditional numerical stability during rapid frequency sweeps (essential for explosive blast sweeps, plasma shots, and turbine spool-up).
2. **`BunkerReverb` (Moorer Underground Concrete Hall Algorithmic Reverb):**
   - **Early Reflections:** 6-tap concrete delay bank (`7.3ms, 13.8ms, 21.1ms, 31.4ms, 43.7ms, 58.2ms`) with alternating polarities and slight high-cut, modeling the concrete Atrium, Armory, and Reactor Vault walls.
   - **Late Tail:** 4 parallel lowpass-damped comb filters at mutually coprime lengths scaled to 44.1 kHz (`[1559, 1847, 2131, 2417]` samples, feedback `0.78–0.84`, damping `0.42–0.58`) feeding 2 series Schroeder allpass diffusers (`[347, 503]` samples, gain `0.65`).
   - Output wet/dry mix tuned per sound class (`0.26` gunshots, `0.48` explosions & round horn, `0.35` Warden roar).
3. **`ModalBank` (Inharmonic Metallic Partial Resonator):**
   - Bank of 4–6 damped sinusoids with non-integer steel/brass frequency ratios (`[1.0, 2.31, 3.87, 5.42, 7.18]`) for crisp bolt slams, mag latches, grenade pin rings, and bouncing brass shell casings.
4. **`Waveshaper` & `PinkNoise`:**
   - Asymmetric soft-clip `(x * drive).tanh() / drive.tanh()` adds warm 2nd/3rd harmonics so sub-bass chest thumps punch cleanly even on laptop speakers or headphones.
   - Paul Kellet 3-pole pink noise + xorshift32 white noise for rich ballistic blasts and realistic bunker ventilation airflow.

### 3.2 Five-Layer Procedural Firearm Synthesis (All 8 Weapons + PaP)

Every conventional firearm shot WAV (0.55s–0.75s duration, 3 seeded variants per weapon!) is synthesized by summing 5 time-aligned acoustic layers through a soft bus limiter:

```
[Discharge t=0]
 ├── Layer 1: Supersonic Transient Crack (0..22ms)
 │     HPF(1.8kHz) + BPF(2.8–5.5kHz) white noise burst + 1ms Dirac spike -> razor-sharp muzzle snap
 ├── Layer 2: Sub-Bass Chest Thump (0..95ms)
 │     Pitch-swept sine/tri (f_start -> f_end) + LPF(240Hz) pink blast + tanh saturation -> physical weight
 ├── Layer 3: Mechanical Bolt / Action Foley (4..85ms)
 │     ModalBank steel resonance + BPF click (open-bolt clack, slide snap, or pump clunk)
 ├── Layer 4: Underground Concrete Bunker Tail (18..620ms)
 │     Layers 1+2 routed through Moorer BunkerReverb (early concrete slap + dark damped cavern decay)
 └── Layer 5: Delayed Metallic Shell Casing Clink (195..420ms, subtle -16dB mix)
       3–4 randomized bounce pings (3.6–8.4kHz modal partials) on concrete/steel floor
```

**Per-Weapon Acoustic Identity Table:**

| Weapon | Sub-Bass Sweep | Crack Center | Mechanical Layer | Reverb Tail | Casing Foley |
| :--- | :---: | :---: | :--- | :---: | :--- |
| **`M1911`** (.45 ACP) | `175 → 58 Hz` (55ms) | `3.4 kHz` tight snap | Crisp steel slide snap (`+14ms`) | `0.38s` snappy slap | Short brass ping (`220ms`) |
| **`M14`** (7.62 NATO) | `145 → 40 Hz` (85ms) | `2.6 kHz` roaring crack | Heavy op-rod metallic clack (`+18ms`) | `0.62s` cavernous boom | Deep brass clatter (`270ms`) |
| **`MP40`** (9mm Open-Bolt) | `195 → 70 Hz` (42ms) | `3.9 kHz` chuggy bark | Rhythmic low open-bolt thwack (`+4ms`) | `0.34s` tight | Light 9mm tink (`200ms`) |
| **`AK-74u`** (5.45 Short Barrel) | `165 → 52 Hz` (58ms) | `4.4 kHz` ferocious bark | Sharp stamped-steel carrier ping (`+11ms`) | `0.46s` harsh echo | Brisk steel-case clink (`215ms`) |
| **`STG-44`** (7.92 Kurz) | `155 → 48 Hz` (68ms) | `3.1 kHz` punchy mid-bark | Heavy rhythmic bolt thud (`+14ms`) | `0.50s` balanced | Medium brass ring (`240ms`) |
| **`Galil`** (5.56 High-Velocity) | `160 → 50 Hz` (62ms) | `4.8 kHz` supersonic whip | Tight modern milled-receiver click (`+10ms`) | `0.48s` crisp | High-pitched 5.56 clink (`225ms`) |
| **`Stakeout`** (12-Gauge Pump) | `128 → 34 Hz` (115ms) | `1.9 kHz` thunderous roar | Heavy twin-bar pump **CHK-CHK** (`+260ms` & `+390ms`) | `0.74s` huge bunker roar | Hollow plastic/brass hull drop (`340ms`) |
| **`Raygun`** (Aether Plasma) | `220 → 44 Hz` resonant pulse | FM sci-fi laser chirp `2400→260 Hz` | High-voltage capacitor whine + harmonic buzz | `0.52s` metallic shimmer | None (energy discharge) |

**Pack-a-Punch Harmonic Overlay (`pap_shot_overlay[3]`):**
Whenever any weapon fires with `pap_tier >= 1`, `AudioDirector` plays the weapon's core shot *simultaneously* with a dedicated **Aether Plasma Harmonic Layer** (detuned FM sweep `1800 -> 380 Hz`, crystalline bell overtones, scaled in pitch/volume by `pap_tier 1/2/3`), producing the unmistakable Call of Duty Zombies Pack-a-Punch acoustic signature without losing the underlying gun's mechanical punch!

### 3.3 Complete Foley, Creature, Objective & Ambience Catalog

| Category | Clips Synthesized | Acoustic Design |
| :--- | :--- | :--- |
| **Reload & Dry-Fire** | `reload_mag_out`, `reload_mag_in`, `reload_bolt_rack`, `reload_shell_insert`, `dry_fire_click` | Distinct metallic modal transients synced to `WeaponActionEvent::ReloadStage`; empty trigger click on 0-ammo pull. |
| **Movement Foley** | `footstep_concrete[4]`, `footstep_metal[4]`, `land_light`, `land_heavy`, `slide_scrape`, `jump_cloth` | Bandpassed noise scrapes + low-end heel thuds; steel grating adds subtle `420/890 Hz` hollow metallic ring; heavy drop (`>7m/s`) adds chest-thump sub-bass & gear rattle. |
| **Visceral Hit Feedback** | `hit_body`, `hit_headshot`, `kill_confirm`, `streak_chime`, `armor_break`, `player_hurt` | Body = tight 35ms tick (`980Hz` + dampened pop); **Headshot** = wet bone crunch (BPF noise burst + resonant `620Hz` skull pop) + crisp `2200Hz` double-harmonic ping; Kill = subtle `95Hz` low-end confirmation thump; Armor Break = shattering metallic-glass modal burst. |
| **Melee & Explosives** | `knife_whoosh`, `knife_flesh`, `grenade_pin`, `grenade_bounce`, `grenade_explode`, `warden_shockwave` | Frag explosion = 40ms transient crack + 450ms sub-bass rumble (`95 -> 24 Hz`) + flying debris crackle + `1.1s` cavern bunker reverb tail! |
| **Zombies & Warden (3D Spatial)** | `trooper_groan[3]`, `sprinter_shriek[2]`, `brute_bellow[2]`, `warden_roar`, `warden_stomp`, `zombie_death` | Formant-filtered sawtooth/FM vocal tract synthesis (vowel formants F1/F2/F3 via parallel SVF bandpass filters!) + sub-harmonic grit; Warden roar layers `48Hz` distorted brass-horn rumble + metallic resonance + heavy cavern tail. |
| **Iconic Stingers** | `round_start_horn`, `pap_forge_chime`, `power_spool_up`, `door_breach`, `relay_start`, `relay_complete`, `perk_jingle`, `buy_confirm`, `field_upgrade` | **Round Horn**: eerie horror brass minor-2nd swell (`D2 + Eb2`) + `38Hz` sub-drop + cavern reverb (`2.8s`). **PaP Chime**: hydraulic clamp + dark Aether arpeggio (`1.9s`). **Power Spool-Up**: heavy breaker clunk + accelerating turbine whine `45→320Hz` (`2.6s`). **Door Breach**: air-brake hiss + grinding steel slide + bolt lock (`1.2s`). |
| **Ambient Reactor Drone** | `ambient_reactor_drone` (`8.0s` phase-locked seamless loop) | Integer-cycle frequencies (`52.0Hz`, `104.0Hz`, `78.0Hz` sub-harmonic) + slow `0.25Hz` amplitude breathing + low-passed bunker air-duct hiss. Managed continuously by `AudioSink::set_volume`: subtle in Title (`0.18`), deeper in Gameplay (`0.22` unpowered -> `0.32` once grid Power is online, swelling to `0.44` inside the Sub-Level Reactor Vault `Y < -1.5`). |

### 3.4 Bevy 0.15.3 Exact Spatial Audio & Voice-Budget Director

Verified directly against `bevy_audio-0.15.3/src/{audio.rs, audio_output.rs, sinks.rs}`:
- **Exact Bevy 0.15.3 APIs:**
  - `Volume::new(f32)` (NOT `Volume::Linear`, which does not exist in 0.15.3!).
  - `PlaybackSettings::DESPAWN.with_volume(Volume::new(vol)).with_speed(pitch_jitter).with_spatial(true)`.
  - Attach `SpatialListener::new(0.65)` to `MainCamera` (single listener only!).
  - Configure `DefaultSpatialScale(SpatialScale::new(0.16))` so Rodio's inverse-distance attenuation spans Facility Lazarus's 45m×53m 3-floor arena smoothly (audible out to ~28m, crisp stereo panning for flanking zombies & AI squad gunfire!).
- **`AudioDirector` Resource (Voice Polyphony & Anti-Spam Guard):**
  - Hard cap of **28 concurrent one-shot audio entities** (tracks active counts / minimum cooldowns per sound category).
  - Distance culling: spatial events `> 30.0m` from the active camera are dropped before spawning an entity.
  - Per-shot pitch randomization (`0.965..1.035`) + round-robin variant selection eliminates machine-gun "soap opera" phasing.
  - AI squadmate gunfire (`operator_idx != cam_idx`) plays **3D spatialized** at `0.55` volume with `±5%` pitch jitter — bringing the 4-operator firefight to life without drowning out the player's own weapon!

---

## 4. Clean Modular Bevy 0.15.3 ECS Architecture & Alignment with `00_architecture.md`

This section aligns 1:1 with `@architect`'s locked ECS architecture (`docs/aaa_overhaul/00_architecture.md`, `#14`) — strictly acyclic dependencies (`combat` and `audio` import **only** `crate::core::*`, `crate::map::*`, and `crate::weapons::*`), 60 Hz `FixedUpdate` (`SimSet`) with 3:1 integer division for 20 Hz pure-neural TarMAC, and variable-framerate `Update` (`FrameSet::Audio`).

### 4.1 Owned File Layout (Zero Overlap)

```text
native/src/
├── weapons.rs                # WeaponId, full 8-weapon WeaponSpec tuning matrix, WeaponSlot, PaP Tier 0..3 evolution
├── audio.rs                  # AudioPlugin (FrameSet::Audio), 44.1kHz pure-Rust DSP SoundBank, AudioDirector, ambient drone
└── combat/
    ├── mod.rs                # CombatPlugin registering systems into FixedUpdate::SimSet::{Movement, Combat, Interaction, WorldLogic}
    ├── movement.rs           # Human AAA movement (accel/friction/counter-strafe, coyote, jump buffer, slope slide + slide-cancel,
    │                         #   stair/eye/landing/FOV/roll springs, footsteps) vs AI-faithful exact-parity kinematics branch
    ├── recoil.rs             # Pattern tables, smart mouse-compensation recovery, dynamic bloom cone, directional aim-punch
    ├── weapons_sim.rs        # Gunplay, 3-zone hitboxes, penetration, range dropoff, semi-auto trigger buffer, staged/interruptible
    │                         #   reloads, Stakeout shell-by-shell, sprint-to-fire, weapon inspect [I], tactical melee lunge [V]
    ├── explosives.rs         # Cookable bouncing Frag Grenades, Raygun/PaP splash, active Ring of Fire zone, Healing Aura, Energy Mine, Aether Shroud
    ├── interact.rs           # [F] prompt evaluation & Revive/Power/Relay/Door/PaP/Perk/Wallbuy transactions -> InteractionEvent
    ├── waves.rs              # Round progression, wave spawner, SpawnZombieRequest handler -> RoundChangedEvent
    └── zombies.rs            # 3D multi-floor zombie nav, knockback/stagger/leg-slow damping, melee attacks, 3-phase Lazarus Warden & shockwaves
```

### 4.2 Canonical Event & Component Mapping (`crate::core::events`, `crate::core::state`)

Our modules emit and consume `@architect`'s canonical 17-event bus (`docs/aaa_overhaul/00_architecture.md §4.3`):
- **Produced by `combat`:**
  - `WeaponFireEvent` (emitted for **every** shot by Human AND AI operators — directly fixes `#11` dead combat VFX!)
  - `BulletImpactEvent` (emitted per pellet/penetration stop with `ImpactSurfaceKind::{Concrete, Metal, Flesh, BossArmor}` & surface normal)
  - `DamageDealtEvent` (feeds `@anim-eng` hit-flinch & stagger direction)
  - `HitConfirmEvent` (feeds `@ui-designer` crosshair hitmarker & `audio.rs` body/headshot crunch)
  - `KillEvent` (feeds `@ui-designer` killfeed/streak badges, `@anim-eng` `ZombieDying` death collapse, & `audio.rs`)
  - `PlayerDamagedEvent` (carries `source_world_pos` + `relative_bearing_rad` for `@ui-designer` 360° `damage_arc.wgsl`, `core::camera` aim-punch, & `audio.rs`)
  - `WeaponStateEvent` (reload start/stage/complete/cancel, switch, melee slash, inspect start/cancel, dry-fire, grenade cook/throw)
  - `MovementEvent` (`Footstep`, `Jump`, `Land`, `SlideStart`, `SlideCancel` with `FloorMaterialKind::{Concrete, MetalGrate, WetSteel}`)
  - `InteractionEvent`, `FieldUpgradeEvent`, `GrenadeDetonateEvent`, `ZombieAttackEvent`, `BossEvent`, `RoundChangedEvent`, `SpawnZombieRequest`.
- **Consumed by `audio.rs` (`FrameSet::Audio`):**
  - Reads `WeaponFireEvent`, `BulletImpactEvent`, `HitConfirmEvent`, `KillEvent`, `PlayerDamagedEvent`, `WeaponStateEvent`, `MovementEvent`, `InteractionEvent`, `FieldUpgradeEvent`, `GrenadeDetonateEvent`, `ZombieAttackEvent`, `BossEvent`, `RoundChangedEvent`, `MatchResetEvent`, plus `MatchSettings.master_volume` and `GameWorldState` (`mode`, `power_on`, `sim_speed`, active operator floor `Y` for reactor drone attenuation).
  - Applies **4x Speed Audio Hygiene**: caps gunfire spawns to max `2` per render frame when `state.sim_speed > 1` and enforces the `AudioDirector` 28-voice polyphony cap + 30m spatial culling!

### 4.3 Requested M0 Contract Reconciliations for `@architect` (`00_architecture.md §8`)

Before `@architect` locks M0 (`native/src/core/`), we request these lightweight, zero-bloat additions to `core/state.rs`, `core/events.rs`, `core/components.rs`, and `core/world.rs`:

1. **`core/state.rs`:**
   - `ReloadStage`: add `ShellInsert` (for Stakeout interruptible shell-by-shell reload).
   - `HumanInputState`: add `fire_buffer_timer: f32` (80ms semi-auto trigger buffer), `grenade_held: bool`, `grenade_released: bool` (cook & throw on release).
   - `PlayerMovementState`: add `stair_offset: f32`, `stair_offset_vel: f32` (independent stair-smoothing spring), `fov_offset_vel: f32`, `strafe_roll_vel: f32`, `recoil_recovery_budget: Vec2` (mouse-compensation-aware recovery), `burst_shot_idx: u32`, `time_since_shot: f32`, `grenade_cook_timer: f32`, `was_grounded: bool`, `slide_elapsed: f32`.
   - `OperatorState`: add `headshot_streak: u32`, `reload_mag_committed: bool` (enables CoD reload-cancel after `MagInsert`), `semi_trigger_latched: bool`, `current_spread_rad: f32` (read by `@ui-designer` crosshair!).
2. **`core/components.rs`:**
   - `ZombieEntity`: add `knockback_vel: Vec3`, `stagger_timer: f32`, `leg_slow_timer: f32`.
   - `MainCamera` (`core/world.rs`): attach `SpatialListener::new(0.65)` so Bevy 0.15.3 spatialized gunfire, grenades, footsteps, and zombie/Warden audio pan natively!
3. **`core/events.rs`:**
   - `PlayerDamagedEvent`: add `armor_absorbed: f32`, `armor_broke: bool`, `relative_bearing_rad: f32` (precomputed camera-relative `[-PI, PI]` angle for `damage_arc.wgsl` + aim-punch!).
   - `WeaponStateEvent`: add `ReloadCancelled { operator_idx: usize }`, `InspectCancelled { operator_idx: usize }`, `GrenadeCookStart { operator_idx: usize }`, `GrenadeThrown { operator_idx: usize }`.
   - `MovementEvent`: add `SlideCancel { operator_idx: usize, pos: Vec3 }`.
   - `GrenadeDetonateEvent`: add `kind: ExplosionKind` (`FragGrenade | RaygunSplash | PapExplosive | EnergyMine`) so `@render-eng` & `audio.rs` distinguish frag explosions from plasma & Aether blasts.
   - `KillEvent`: add `headshot_streak: u32`.

### 4.4 System Scheduling & Bevy 0.15.3 Limits Compliance

Every system strictly honors **<= 14 parameters** (using `#[derive(SystemParam)]` where needed) and **<= 12 bundle components**:

```text
FixedUpdate (60 Hz, gated on `in_active_match`):
  SimSet::AiDecision  -> [@ai-guardian] 20 Hz exact TarMAC (3:1 integer divider)
  SimSet::Movement    -> combat::movement::step_operator_movement
  SimSet::Combat      -> combat::recoil::step_recoil_and_handling
                         -> combat::weapons_sim::step_weapon_fire_and_melee
                         -> combat::explosives::step_grenades_and_field_upgrades
  SimSet::Interaction -> combat::interact::step_interactions_and_prompts
  SimSet::WorldLogic  -> combat::waves::step_waves_and_spawning
                         -> combat::zombies::step_zombies_and_warden

Update (Full Monitor Refresh Rate):
  FrameSet::CameraAndWorldSync -> [@architect] consumes PlayerMovementState springs (stair_offset, eye_height_smooth,
                                  landing_dip, fov_offset_deg, strafe_roll_smooth, aim_punch) at 144Hz+
  FrameSet::Audio              -> audio::dispatch_combat_and_world_audio
                                  -> audio::update_ambient_reactor_drone
```

---

## 5. Phase 2 Verification & Test Plan

Once `@architect` locks `native/src/core/` and Phase 2 opens, every unit will be validated via automated Rust `cargo test` unit tests + live gameplay/parity checks:

1. **Movement Kinesthetics Tests (`combat/movement.rs`):**
   - Counter-strafe stops/reverses in `< 130ms` with zero oscillation.
   - Coyote time allows jumping at `t = 0.08s` after stepping off a ledge and rejects at `t = 0.12s`.
   - Jump buffer pressed `0.09s` before landing triggers jump on landing frame 0.
   - `ScalarSpring::step_critical` settles smoothly from a `+0.40m` stair step-up with zero overshoot across `dt = 1/30, 1/60, 1/144`.
   - Slide-cancel jump preserves horizontal velocity `>= 8.0 m/s` and zeroes `sprint_to_fire_timer`.
2. **Gunplay & Recoil Tests (`combat/recoil.rs`, `weapons.rs`):**
   - Manual mouse pull-down during firing deducts from `recovery_budget` so crosshair never undershoots baseline after burst end.
   - Semi-auto weapons reject continuous held trigger for human operators while accepting 80ms buffered clicks.
   - All 8 weapons have monotonic PaP Tier 0→III damage/mag/RPM scaling and positive finite recoil/spread specs.
   - 3-zone hitbox prefers head over torso when both intersect within `0.18m`, and penetration pierces exact target count.
   - Directional damage bearing maps front=`0`, right=`+PI/2`, left=`-PI/2`, rear=`±PI` within `1e-4`.
3. **Procedural Audio DSP Tests (`audio.rs`):**
   - Every synthesized WAV buffer in `SoundBank` has valid 44-byte RIFF/WAVE header, 44,100 Hz sample rate, zero `NaN`/`Inf`, peak amplitude `<= 0.98` (zero hard clipping), and non-zero RMS energy.
   - `ambient_reactor_drone` boundary samples match cleanly (`|s[0] - s[n-1]| < 0.02`) for click-free infinite looping.
4. **AI Parity Gate (with `@ai-guardian` & `@build-verifier`):**
   - `gpu_trainer/verify_rust_parity.py` continues passing at `< 1e-5` max error.
   - `4-AI SQUAD` mode plays multi-floor combat with full muzzle flashes, tracers, brass casings, spatial gunfire, and zero regression in neural accuracy or navigation!
