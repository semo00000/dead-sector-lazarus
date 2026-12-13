# 06 — Neural AI Integration, Simulation Parity & Telemetry Specification

**Owner:** `@ai-guardian` (Neural AI & Simulation Parity Guardian)
**Target Runtime:** Standalone Rust + Bevy `0.15.3` (`native/src/ai/`)
**Authoritative Checkpoint:** `native/assets/ai/champion_v5.json` (`gru_v5_adaptable_3d_tarmac`, **GEN 550**, `539,728` trainable Float32 weights + `336` ObsNorm stats = `540,064` IEEE-754 Float16 values / `1,080,128` decoded bytes)
**Baseline Parity Gate (Verified Pre-Overhaul):**
- `Max Action Err`: **`6.557e-07`** (threshold `< 1.000e-05`)
- `Max Attn Err`: **`5.960e-08`** (threshold `< 1.000e-05`)
- Recurrent test window: `20` steps × `4` agents × `16` outputs + `4×4` TarMAC attention (`gpu_trainer/verify_rust_parity.py`)

---

## 1. Non-Negotiable Pure-Neural Mandate

1. **100% Pure Neural Decision-Making:** Zero scripted aimbots, zero aim-assist/target-snapping, zero hard-coded kiting/orbiting/path-following steering overrides, and zero fake behavior trees injected over AI operator actions. Every movement, turn, pitch, trigger pull, ADS toggle, reload, knife, crouch/slide, jump, interact/revive, weapon switch, and Field Upgrade decision for AI operators (`!op.is_human`) MUST come exclusively from `LazarusSquadBrain::forward_squad`.
2. **Bit-Accurate PyTorch Parity (`< 1e-5`):** `native/src/ai/tarmac.rs` MUST remain mathematically identical to `gpu_trainer/model_v4.py::LazarusSquadGRU`:
   - IEEE-754 Float16 subnormal-exact decoder (`f16_to_f32`, 0 ULP error).
   - `ObsNorm` finite guard (`NaN`/`Inf` → `0.0`) + `((raw - mean) * inv_std).clamp(-5.0, 5.0)`.
   - `Linear(168 → 256) + LayerNorm(eps=1e-5) + SiLU`.
   - `GRU(256 → 256)` in exact PyTorch gate order `[reset (0..256), update (256..512), new (512..768)]`: `h_t = (1 - z) * n + z * h_{t-1}`.
   - **TarMAC 4×4 Multi-Head Squad Attention:** `4` heads × `16` dim (`64` total), `Q/K/V = Linear(256 → 64)`, scaled dot-product `softmax(Q @ K^T / sqrt(16))`, residual fusion `h_fused = h + comm_out(ctx)`, recording head-averaged row-stochastic `attn_matrix[4][4]`.
   - `Head1`: `Linear(256 → 128) + LayerNorm(eps=1e-5) + SiLU`.
   - `Head2`: `Linear(128 → 16)` with `tanh` on `[0..4]` and `sigmoid` on `[4..16]`.
   - Zero heap allocations per tick (pre-allocated scratch buffers in `LazarusSquadBrain`, `< 0.15 ms` for all 4 bots in release).
3. **Locked 20 Hz Neural Decision Cadence (`AI_DECISION_DT = 0.05`):**
   - Never run neural inference per variable render frame. Accumulate simulation `dt` against `AI_DECISION_DT = 0.05` inside the simulation substep loop so `Squad4Ai` speed multipliers (`1x`, `2x`, `4x`) advance AI ticks proportionally with physics.
   - Reset recurrent hidden memory (`brain.reset_memory()`) on every `reset_match` / return to lobby.
4. **Co-Op Human-in-the-Loop TarMAC Rule (`Coop3Ai`):**
   - When the user plays as **Human Alpha** (`slot 0`) alongside 3 neural squadmates (`Bravo`, `Charlie`, `Delta`), slot `0` MUST STILL extract Alpha's live 168-dim sensor vector and pass through `forward_squad(&obs_batch)`!
   - This encodes the human player's live health, ammo, downed state, position, threat pressure, and mission bearing into slot `0`'s GRU-256 latent state and broadcasts it through 4×4 TarMAC Attention to the 3 AI squadmates. Only `acts[0]` is discarded (`if !op.is_human { op.last_action = acts[i]; }`).
   - In `PlaySolo` mode (all operators human, `op_count == 1`), `forward_squad` may be skipped to save CPU without affecting `Coop3Ai` or `Squad4Ai`.

---

## 2. Codebase Audit & Pre-Overhaul Findings

Audited files: `native/src/ai/mod.rs`, `native/src/ai/tarmac.rs`, `native/src/ai/sensors.rs`, `native/src/map.rs`, `native/src/main.rs`, `native/src/game.rs`, `native/src/hud.rs`, `native/src/weapons.rs`, `native/assets/maps/facility_lazarus.json`, `gpu_trainer/model_v4.py`, `gpu_trainer/train_multimap_v5.py`, `gpu_trainer/env_cuda.py`, `gpu_trainer/verify_rust_parity.py`.

### 2.1 Action Space Decoding (`SquadAction::from_outputs`)

| Output Index | Field | Activation & Decoding | Notes |
|---|---|---|---|
| `0` | `move_forward` | `tanh` ∈ `[-1, 1]` | Local forward wish (`+1` forward) |
| `1` | `move_strafe` | `tanh` ∈ `[-1, 1]` | Local right wish (`+1` right) |
| `2` | `turn_yaw_rate` | `tanh * 4.6` rad/s | Positive yaw turns **LEFT** (Bevy RH Y-up) |
| `3` | `aim_pitch_rate` | `tanh * 2.6` rad/s | Horizon-damped: `pitch += (rate - pitch * 2.8) * dt`, clamped `[-0.85, 0.65]` |
| `4` | `sprint` | `sigmoid > 0.5` | Requires `!crouching && stamina > 2.0 && move_forward > 0.25` |
| `5` | `fire` | `sigmoid > 0.5` | Continuous Bernoulli level per 50ms tick (NOT rising-edge!) |
| `6` | `ads` | `sigmoid > 0.5` | Tightens spread (`* (1 - 0.65 * ads_blend)`), drives 3P/1P ADS |
| `7` | `reload` | `sigmoid > 0.5` | Plus auto-reload on empty mag |
| `8` | `knife` | `sigmoid > 0.5` | `0.52s` cooldown, `2.55m` cone, `165` dmg |
| `9` | `interact` | `sigmoid > 0.5` | Priority: Revive > Power > Relay > Door > PaP > Perk > Wall-Buy |
| `10` | `grenade` | `sigmoid > 0.5` | Currently unwired in Rust; trained in `env_cuda.py` (`cd=2.4s`, `r=5.2m`) |
| `11` | `switch_weapon` | `sigmoid > 0.5` | Gated by `switch_cd = 0.65s` so AI never thrash-swaps |
| `12` | `jump` | `sigmoid > 0.5` | Clears Warden shockwave rings (`dy >= 0.72m`) & ledges |
| `13` | `crouch_slide` | `sigmoid > 0.5` | Triggers Tactical Slide if `sprint && grounded && slide_cd <= 0 && stamina >= 18` |
| `14` | `monkey_bomb` | `sigmoid > 0.5` | Reserved (`out[8] = 0.0`, `out[77] = 0.0`) |
| `15` | `field_upgrade` | `sigmoid > 0.5` | Activates when `field_charge >= 0.999` (`7.5s` duration) |

### 2.2 Complete 168-Dim Sensor Contract (`extract_adaptable_3d_sensors`)

**Coordinate Basis (IMMUTABLE):** Bevy right-handed Y-up:
- `fwd = (-yaw.sin(), 0.0, -yaw.cos())`
- `right = (yaw.cos(), 0.0, -yaw.sin())`
- `look = (fwd.x * pitch.cos(), pitch.sin(), fwd.z * pitch.cos())`
- **Critical Yaw Error Sign:** `yaw_err = (-local_right).atan2(local_fwd) / PI` (positive when target is to the LEFT, matching `op.yaw += turn_yaw_rate * dt`). NEVER flip this sign.

| Bank | Indices | Feature Definition & Normalization Constants | Parity Sensitivity |
|---|---|---|---|
| **Bank 0** | `0..19` | `0`: `hp/max_hp`; `1`: `armor/150`; `2`: `hurt_cd < 0.65`; `3`: `stamina/100`; `4`: `mag/mag_size`; `5`: `reserve/max_reserve`; `6`: `is_reloading`; `7`: `grenades/4` (currently `0.0`); `8`: `monkey/2` (`0.0`); `9`: `ln(1+pts/250)/ln(101)`; `10..11`: local `(right, fwd)` vel `/ 12.0`; `12`: **raw** `op.pitch / 0.85`; `13`: `stuck_score`; `14`: `is_sliding`; `15`: `is_crouching`; `16`: **true physical** `is_grounded`; `17`: `slide_ready`; `18`: `has_juggernog`; `19`: `has_phd` (`0.0`). | **CRITICAL:** `out[12]` must read un-shaken `op.pitch`; `out[16]` must NOT include human coyote-time grace. |
| **Bank 1** | `20..43` | Top-3 nearest living zombies × 8, sorted by `horiz_sq + (dy_floor * 1.45)^2`: `[dist/24, local_right, local_fwd, atan2(-local_right, local_fwd)/PI, clamp(target_pitch - op.pitch, -1, 1), has_los_3d, speed/6, closing_vel/8]`. Empty slot → `dist = 1.0`, rest `0.0`. | **CRITICAL:** Exclude dying/collapsing zombies (`hp <= 0.0`) immediately! |
| **Bank 2** | `44..55` | 12-ray egocentric Wall Lidar (`0°..330°` step `30°`), `LIDAR_MAX_RANGE = 14.0`, `bullets_only = false` (hits walls, pillars, closed doors, railings). Origin `y = pos.y + (0.72 slide / 0.88 crouch / 1.12 stand)`. | Depends on clean structural colliders in `facility_lazarus.json`. |
| **Bank 3** | `56..67` | 12-sector 360° Zombie-Gap Radar aligned 1:1 with Lidar (`|dy_floor| < 2.6`, `ZGAP_MAX_RANGE = 10.0`, weight `prox^1.5`, clamped `[0, 1]`). | Same-floor check (`2.6m` < `4.2m` floor height). |
| **Bank 4** | `68..79` | `68`: Gaussian 3D head alignment (`HEAD_ALIGN_MAX_RANGE = 22.0`, `sigma = 0.34 + radius * 0.22`, strict `has_los`, uses raw `op.yaw`/`op.pitch`); `69`: `close_z(<=4m)/6`; `70`: `mid_z(<=9m)/12`; `71`: `power_on`; `72`: `weapon_power`; `73`: `pap_tier/3`; `74`: `alt_weapon_power`; `75`: `owned_perks/8`; `76`: `boss_active`; `77`: `monkey_active (0)`; `78`: `round/25`; `79`: `claim_ready (0)`. | Head hitbox geometry must stay calibrated to `sigma` & `head_y`. |
| **Bank 5** | `80..91` | Exact `[F]` interact prompt: `80`: `has_prompt`; `81`: `can_afford`; `82`: log cost; `83..90`: one-hot (`Door`, `Power\|Relay`, `Perk`, `PaP`, `ArmorBench`, `AmmoRefill`, `WallbuyGun`, `Revive`); `91`: `weapon_delta`. | Keep interact radii (`2.9–3.4m`) & priority order intact. |
| **Bank 6a** | `92..101` | Map-Agnostic 3D + RL² sensors: `92..95`: 4 directional floor-drop probes at `2.2m` (`+fwd, +right, -fwd, -right`) via `probe_floor_delta(..., 0.75) = (sy - y)/4.2`; `96`: ramp slope `0.9m` ahead `(sy - y)/0.8`; `97`: `(op.y - z0.y)/4.2`; `98`: `hurt_recent` (`hurt_flash`); `99`: `hit_confirmed_recent` (`hit_flash`); `100..101`: `prev_move_fwd`, `prev_move_str`. | Vertical normalization `4.2m` matches exact floor tier height! |
| **Bank 6b** | `102..111` | 3D A* navmesh-routed beacons (`BEACON_MAX_RANGE = 28.0`): `102..104`: drop (unused → `102=1.0`); `105..107`: nearest closed door; `108..110`: nearest affordable upgrade station; `111`: `op.pos.y / 4.2`. | Requires 37-node 3D navmesh & 4 door indices `0..3`. |
| **Bank 7** | `112..149` | `112..115`: role one-hot (`0..3`); `116`: `field_charge`; `117`: `field_active`; `118`: `is_downed`; `119`: `(mission_wp.y - op.y)/4.2`; `120..149`: 3 teammates × 10 (`dist3/45, right, fwd, hp_or_-1, log_pts, field_q, field_act, reloading, threat_pressure, bleedout_ratio`). | Populated for all 4 slots including Human Alpha in Co-Op. |
| **Bank 8** | `150..167` | `150`: `mission_stage/3`; `151..153`: 3D A* mission waypoint (`path_dist/45, right, fwd`); `154..162`: 3 relays × 3 (`state/3, progress, dist3/45`); `163`: `boss_phase/3`; `164`: `boss_hp_ratio`; `165`: `in_hazard`; `166`: `shockwave_incoming`; `167`: `0.0`. | Warden phases `1/2/3` never revert; `shockwave_incoming` decays smoothly. |

### 2.3 Subtle Pre-Existing Drifts & Edge Cases to Clean Up in Phase 2

1. **Eye-Height Discrepancy (`0.06–0.07m`):**
   - `sensors.rs` (`L163–171`) and `env_cuda.py` (`L48–50`) use `downed: 0.55`, `sliding: 0.82`, `crouching: 1.05`, `standing: 1.65`.
   - `game.rs::OperatorState::eye_pos()` (`L192–203`) currently uses `sliding: 0.88`, `crouching: 1.12`.
   - **Phase 2 Fix:** Unify `OperatorState::eye_pos()` to `0.55 / 0.82 / 1.05 / 1.65` across sensors, physics, and ballistics. Any visual stair smoothing or landing dip applies strictly to the rendered camera `Transform` offset.
2. **Stale Release Binary Trap in `gpu_trainer/verify_rust_parity.py`:**
   - `find_native_exe()` checks `native/target/release/dead-sector-lazarus.exe` BEFORE `native/target/debug/dead-sector-lazarus.exe`. During Phase 2 debug iteration, a stale `release/` binary can silently mask debug regressions unless either `release/` is absent/rebuilt OR `--exe` is verified against the freshly built target. Phase 2 verification MUST verify the printed exe path & rebuild release before final sign-off.
3. **Headless `--parity-check` Early Exit in `native/src/main.rs`:**
   - `maybe_run_parity_check(&asset_root)` MUST execute **before** `App::new()` (no window/Vulkan device required) and MUST continue resolving `native/assets/ai/champion_v5.json` via `resolve_assets_dir()` from any working directory (`native/`, repo root, or `native/target/debug/`).
4. **Dying/Collapsing Zombie Exclusion (New Risk from `@anim-eng`):**
   - Currently `game.rs` despawns zombies immediately when `z.hp <= 0.0`. Once `@anim-eng` introduces death-collapse animations (keeping zombie entities alive for ~1.5–2.5s after fatal blow), `SensorZombie` extraction MUST filter on `z.hp > 0.0 && !z.is_dying` so AI bots immediately acquire the next living threat instead of mag-dumping into falling corpses.
5. **Idle Inference Skip in `PlaySolo`:**
   - Currently `game.rs` runs 4× sensor extraction + `forward_squad` every 50ms even in `PlaySolo` (1 human, 0 AI). Skip inference when `state.operators.iter().all(|o| o.is_human)`.
6. **Optional Frag Grenade Channel (`out[7]` / `act.grenade`):**
   - `env_cuda.py` trained `out[7] = (grenades / 4.0).clamp(0.0, 1.0)` and action `out[10] > 0.5` (`grenade_cd = 2.4s`, `start = 2`, `max = 4`, `+2/round`, blast radius `5.2m`, self-hurt if `< 2.2m`). If `@combat-eng` implements grenades in Phase 2, adding `pub grenades: u8` to `SensorOperator` and setting `out[7] = (op.grenades as f32 / 4.0).clamp(0.0, 1.0)` unlocks genuine neural grenade usage with zero re-training!

---

## 3. Cross-Team Interface & Parity Contracts

### 3.1 Contract with `@architect` (`native/src/core/` & `native/src/ai/`)

Aligned 1:1 with `docs/aaa_overhaul/00_architecture.md` (zero cross-specialist imports, strictly acyclic DAG):

- **Dedicated Module Ownership:** `@ai-guardian` owns `native/src/ai/`:
  - `native/src/ai/mod.rs` — exports `tarmac`, `sensors`, `plugin::NeuralAiPlugin`
  - `native/src/ai/tarmac.rs` — bit-exact `LazarusSquadBrain` & `SquadAction` (DO NOT alter math!)
  - `native/src/ai/sensors.rs` — 168-dim `extract_adaptable_3d_sensors` + parity/map-integrity unit tests
  - `native/src/ai/plugin.rs` — `NeuralAiPlugin` (owns `LazarusSquadBrain` as private/internal ECS `Resource`, runs in `FixedUpdate::SimSet::AiDecision`, listens to `MatchResetEvent`, publishes read-only `crate::core::state::AiTelemetry`)
- **60 Hz `FixedUpdate` → Exact 20 Hz 3:1 Integer Divider:**
  - `CorePlugin` runs `Time::<Fixed>::from_hz(60.0)` (`FIXED_DT = 1/60s`).
  - `NeuralAiPlugin` maintains an integer `fixed_tick_counter: u32` (reset to `0` alongside `brain.reset_memory()` on `MatchResetEvent`).
  - Whenever `fixed_tick_counter % 3 == 0` (`3 * (1/60) = 0.050000s = AI_DECISION_DT` with **zero floating-point accumulator drift**), `SimSet::AiDecision` snapshots living zombies (`z.alive && z.hp > 0.0`, excluding `ZombieDying`), teammates, relays, beacons, and `[F]` prompts → runs `extract_adaptable_3d_sensors` → runs `brain.forward_squad(&obs_batch)` → writes `op.last_action` for `!op.is_human` → publishes `AiTelemetry`.
  - On `MatchResetEvent`, `fixed_tick_counter = 0` ensures inference fires immediately on tick `0` (no 50ms idle startup stall!).
  - `Time<Virtual>` scaling (`1x / 2x / 4x` in `Squad4Ai`, paused on `ESC`) automatically scales `FixedUpdate` 60 Hz ticks and 20 Hz AI decisions in exact lockstep.
- **CRITICAL Shared Query Helper Request for `@architect` (`core::queries`):**
  - Because `ai/` and `combat/` MUST NOT import each other (acyclic DAG in `00_architecture.md`), the pure read-only spatial/prompt helpers currently in `game.rs` — `evaluate_interact_prompt` (returning `PromptKind` + `can_afford` + `cost` + `weapon_delta` + HUD text), `compute_mission_target`, `compute_door_target`, and `compute_upgrade_target` — MUST live in `crate::core` (e.g. `core/queries.rs`) so BOTH `ai::plugin` (for Bank 5 `[80..91]`, Bank 6b `[105..110]`, Bank 8 `[151..153]`) and `combat::interact` use the **exact same single source of truth** with zero prompt/sensor drift!
- **CRITICAL 60 Hz `stuck_score` Scaling Trap (Flagged for `@combat-eng` & `@architect`):**
  - In `train_multimap_v5.py` (`dt = 0.05`), stuck detection checks `moved < 0.04` (`0.80 m/s` threshold). At **60 Hz** (`dt = 1/60`), `combat::movement.rs` MUST scale the threshold by `0.04 * (dt / 0.05)` (`= 0.01333 m` per 60 Hz tick, i.e. `moved / dt < 0.80 m/s`) — NEVER compare raw 60 Hz displacement against `0.04` (which would falsely max out `out[13] = 1.0` while walking normally!).
- **CLI Entrypoint Preservation:** `native/src/main.rs` MUST keep `maybe_run_parity_check(&asset_root)` before `App::new()`.
- **Corpse Filtering Contract:** `ai::plugin` filters `Query<&ZombieEntity, Without<ZombieDying>>` AND checks `z.alive && z.hp > 0.0` so collapsing zombie corpses played by `@anim-eng` never enter `SensorZombie`.
- **Single-Source Eye Height:** `OperatorState::eye_pos()` in `core/state.rs` MUST use exact `0.55` (downed) / `0.82` (sliding) / `1.05` (crouching) / `1.65` (standing) to match `sensors.rs` and `env_cuda.py` 1:1. Visual stair smoothing lives strictly in `PlayerMovementState::eye_height_smooth` applied to `MainCamera` in `core/camera.rs`.

---

### 3.2 Contract with `@combat-eng` (Human Gamefeel vs. AI Kinematics Parity)

To achieve true Call of Duty / Titanfall / Apex gunplay & movement feel **without** shifting the dynamics that `GEN 550 v5` trained on (`train_multimap_v5.py` / `env_cuda.py`), every new mechanic MUST fall cleanly into one of three tiers:

| Feature / Parameter | Tier | Human (`op.is_human`) | Neural AI (`!op.is_human`) | Parity Rationale |
|---|---|---|---|---|
| **Base physics constants** (`GRAVITY=-17.0`, `JUMP_VEL=5.85`, `BASE_WALK_SPEED=5.25`, `SPRINT_MULT=1.50`, `CROUCH_MULT=0.62`, `SLIDE_SPEED=10.6`, `SLIDE_DUR=0.62..0.68`, `PLAYER_RADIUS=0.38`, `step_up=0.72`, `stair_glue=0.55`) | **Parity-Locked** | Exact match (feel tuned via curves/juice) | **MUST STAY EXACT** | Neural network velocity (`out[10..11]`), jump clearance of `0.72m` shockwaves, and ramp navigation depend on these exact numbers. |
| **Ground acceleration / counter-strafe** | **Shared (Safe)** | Snappy CoD/Apex accel (`16.0–22.0`) | **`>= 14.0` (ideal `14.0–20.0`)** | Trainer (`train_multimap_v5.py`) snaps velocity per 50ms step (~`20.0` equiv). Never lower AI accel below `14.0` or add icy momentum! |
| **Coyote time (`100ms`) & Jump buffer (`120ms`)** | **Human-Only** | Enabled (`if op.is_human`) | **DISABLED** | `out[16]` (`is_grounded`) must report exact physical ground state; AI jump timing is learned from physical landing. |
| **Stair step-up smoothing, landing dip, strafe/slide roll, dynamic FOV (`+8°` / `-14°`), camera shake** | **Visual Camera-Only** | Applied to `MainCamera` `Transform`/`Projection` | Applied when spectating AI POV (`cam_idx == i`), **NEVER** to `op.pos` / `op.yaw` / `op.pitch` | Gives spectated AI POV AAA smoothness with 0.0 simulation drift! |
| **Momentum-preserving Slide-Cancel** | **Human-Only / Safe** | Jump/Sprint cancels slide cleanly after `0.22s` | Jump already cancels slide (`env_cuda.py` trained `SLIDE_CANCEL_SPRINT_MIN = 0.22`); keep AI slide speed `10.6` (`11.8` w/ Stamin-Up) | Compatible with v4/v5 slide training if speed/duration bounds match. |
| **Vertical & Horizontal Recoil + Recovery Spring** | **Split Sim/Visual** | Full per-weapon recoil pattern + recovery spring + visual camera punch | Store in separate transient `recoil_pitch` (capped `<= 0.24`, decay `exp(-13*dt)`); **ZERO** permanent mutation of `op.yaw`/`op.pitch` | `sensors.rs` reads canonical `op.yaw`/`op.pitch`. Mutating `op.yaw`/`op.pitch` permanently breaks `out[12]`, `out[23..24]`, and `out[68]`! |
| **Aim-Punch when hit by zombies** | **Visual / Human-Only** | Subtle camera/aim punch on hit | **Visual camera kick only (if spectated); ZERO mutation of `op.yaw`/`op.pitch`** | Prevents zombie hits from desyncing AI head tracking. |
| **Sprint-to-Fire Lockout Delay** | **Human-Only** | Realistic weapon-raise timing (`120–240ms`) | **DISABLED** (auto-fires while sprinting, matching trainer `L744`) | AI bots frequently output `sprint=true` + `fire=true` simultaneously while kiting; a sprint-to-fire lockout would silence AI guns! |
| **Semi-Auto Trigger Release (`!spec.automatic`)** | **Human-Only** | Require click-per-shot on M1911/M14/Stakeout/Raygun | **DISABLED** (respect `fire_cd = 60 / rpm` directly when `act.fire == true`) | Neural policy outputs continuous Bernoulli `out[5] > 0.5` every 50ms, holding `fire=true` across consecutive ticks while locked on target. |
| **Weapon Inspect / Reload Interruption** | **Human-Only** | Full tactile inspect & sprint-cancel reload | **DISABLED** for AI | Prevents AI from accidentally canceling its own reloads mid-horde. |
| **Zombie Hitboxes (`head_y`, `head_r`, `body_r`)** | **Parity-Locked** | Exact head (`0.30m`, Warden `0.50m`) & torso (`radius * 1.15`) spheres | Same ray-sphere checks | Must stay aligned with `sensors.rs` Gaussian head alignment (`sigma = 0.34 + radius * 0.22`, `head_y = 1.64 / 1.58 / 2.04 / 2.52`). |
| **Zombie Knockback / Hit-Stagger Impulse** | **Bounded Shared** | Visceral flinch + impulse | Bound knockback `<= 0.35m` per hit & resolve through `FacilityMap::resolve_horizontal` + `resolve_support_y` | Keeps zombies inside navigable bounds & aligned with `z.pos` / `z.head_y`. |
| **Directional Damage Vector + RL² Hurt/Hit Flashes** | **Shared Events** | Feeds 360° HUD damage arc + audio + camera punch | Still sets `op.hurt_cd = 0.0`, `op.hurt_flash = 1.0` on damage & `op.hit_flash = 1.0` on hit | Directly feeds RL² adaptation sensors `out[2]`, `out[98]`, `out[99]`. |
| **Frag Grenades (`[G]` / `act.grenade`)** | **Optional Shared** | Physics arc + fuse + concussion + VFX | Wire `SensorOperator.grenades` → `out[7] = (g / 4.0).clamp(0, 1)`, cooldown `>= 2.4s`, safe throw arc | Matches `env_cuda.py` trained grenade channel (`out[7]` / `act[10]`). |

**AI Camera Turn & Pitch Equations (IMMUTABLE for `!op.is_human`):**
```rust
op.yaw += act.turn_yaw_rate * dt; // act.turn_yaw_rate = out[2].clamp(-1.0, 1.0) * 4.6
op.pitch = (op.pitch + (act.aim_pitch_rate - op.pitch * 2.8) * dt).clamp(-0.85, 0.65); // out[3] * 2.6, AI_PITCH_DAMPING = 2.8
```

---

### 3.3 Contract with `@env-artist` (`facility_lazarus.json` 3-Floor & Navmesh Integrity)

`GEN 550 v5` trained directly on `native/assets/maps/facility_lazarus.json` (`gpu_trainer/train_multimap_v5.py`). Visual upgrades in `build_facility_lazarus.py` and `facility_lazarus.glb` can be as richly detailed as desired **provided the exported `facility_lazarus.json` preserves every contract below:**

1. **Exact Bounds & 3-Floor Vertical Tiers:**
   - `bounds`: `min_x = -22.5, max_x = 22.5, min_y = -4.8, max_y = 8.6, min_z = -28.5, max_z = 24.5`.
   - Exact floor elevations: **Sub-Level Reactor Vault `Y = -4.2`**, **Ground Deck `Y = 0.0`**, **Upper Command Catwalks & Overlook `Y = +4.2`**. (`sensors.rs` normalizes vertical deltas by `4.2`!).
2. **All 18 `walkable_surfaces` Preserved:**
   - 14 flat slabs (`slab_courtyard`, `slab_armory`, `slab_biolab`, `slab_atrium_w`, `slab_atrium_e`, `slab_center_bridge`, `slab_generator_w/c/e/n`, `slab_reactor_vault`, `slab_catwalk_w/e`, `slab_command_overlook`).
   - 4 Z-aligned sloped staircases/ramps (`stair_up_west`, `stair_up_east`, `ramp_down_west`, `ramp_down_east`) — note `WalkableSurface::height_at(z)` interpolates linearly along **Z**, so staircase footprints and `(y_min_z, y_max_z)` endpoints MUST stay intact.
3. **Exact 4 `doors` Array Order & Zone Mapping (`map.rs::is_edge_passable`):**
   - Index `0`: `door_armory` (`courtyard ↔ armory`, `x=-14, z=14.5`, `4.0m` aperture)
   - Index `1`: `door_biolab` (`courtyard ↔ biolab`, `x=14, z=14.5`, `4.0m` aperture)
   - Index `2`: `door_armory_north` (`atrium ↔ armory`, `x=-14, z=-3.5`, `4.0m` aperture)
   - Index `3`: `door_biolab_north` (`atrium ↔ biolab`, `x=14, z=-3.5`, `4.0m` aperture)
   - **DO NOT** reorder, delete, or rename zones referenced by `is_edge_passable()`.
4. **All 37 `nav_nodes` (`0..36`) & 48 `nav_edges` Intact & Unobstructed:**
   - Preserve all 37 node IDs, positions, floors, zones (`courtyard`, `atrium`, `armory`, `biolab`, `generator`, `catwalk`, `overlook`, `vault`), and all 48 edges.
   - Maintain **`>= 1.2 m` clear walkable radius** around every `nav_node`, all 4 `squad_spawns`, all 12 `zombie_spawns`, all 4 staircase entries/exits, all 4 blast door apertures, and across the full `slab_center_bridge` (`X ∈ [-2.4, 2.4]`).
5. **Collider & `blocks_bullets` Discipline for New AAA Geometry:**
   - Keep `blocks_bullets: false` on ALL **23** railing & stair guardrail colliders (`tag: "railing" | "stair_rail"`) so AI retains cross-floor sightlines across the Atrium shaft, Catwalks, Center Bridge, and Reactor Vault!
   - Keep tactical **jump-drop gaps** open in the railings: Upper Catwalks (`Z ∈ [-5.7, -3.1]` at `X = ±9.9`), Command Overlook south (`X ∈ [-1.7, 1.7]` at `Z = -12.1`), and Ground Atrium Pit (`Z ∈ [-3.8, -1.0]` at `X = ±9.55`).
   - **Visual-Only Rule for Detail Geometry:** Overhead trusses, crane rails, ceiling fans, hanging chains, under-bridge girders, wall pilasters, wainscoting, crown coves, recessed light shrouds, floor grates, cables, and decals MUST NOT export micro-colliders into `colliders`! Micro-colliders cause player/AI wall-snagging and corrupt 12-ray Wall Lidar.
   - If any new solid cover props (e.g., courtyard jersey barriers, control consoles) are added as colliders, place them along perimeter/pillar edges outside all nav lanes, keep waist-high barriers `max_y <= 1.05` with `blocks_bullets: false` if players/AI should shoot over them, and never encroach on `power_switch`, `pack_a_punch`, `relays`, `perks`, or `wall_buys` (keep landmark coordinates within `<= 0.5 m` of baseline).

---

### 3.4 Contract with `@ui-designer` & `@anim-eng` (Rich Neural Telemetry & Action Signals)

Per `docs/aaa_overhaul/00_architecture.md`, `AiTelemetry` lives in `crate::core::state` so `@ui-designer` and `@anim-eng` read live neural state **without importing `crate::ai`**. `@ai-guardian` (`NeuralAiPlugin`) populates `ResMut<AiTelemetry>` every 20 Hz tick.

**Requested Enrichment to `crate::core::state::AiTelemetry` & `AiBotIntent` (for `@architect` to fold into M0):**

```rust
/// Purely observational tactical intent label derived from live neural outputs & world context.
/// NEVER alters AI actions or policy math — strictly for HUD/spectator readability.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AiIntentTag {
    #[default]
    Patrol,
    Human,
    Engaging,       // firing or high Gaussian head-align (>0.55) with visible threat
    Reloading,      // reload_timer > 0
    Reviving,       // interacting near downed teammate
    Objective,      // interacting/routing toward Power, Relay, Door, or PaP
    Sliding,        // tactical slide active
    Sprinting,      // tactical sprint
    FieldSurge,     // Field Upgrade active
    Downed,         // bleeding out, requesting revive
}

#[derive(Debug, Clone, Copy, Default)]
pub struct AiBotIntent {
    pub tag: AiIntentTag,
    pub active_floor: i32,          // -1 = Vault, 0 = Ground, +1 = Upper Catwalk
    pub nearest_threat_dist: f32,
    pub head_align_score: f32,      // live sensor[68] (0..1)
    pub threat_pressure: f32,       // live close-zombie pressure (0..1)
    pub is_firing: bool,
    pub is_ads: bool,
    pub is_sprinting: bool,
    pub is_reloading: bool,
    pub is_interacting: bool,
    pub is_reviving: bool,
    pub field_active: bool,
}

#[derive(Resource, Debug, Clone)]
pub struct AiTelemetry {
    pub brain_label: String,
    pub generation: u32,
    pub active_ai_count: usize,
    pub attn_matrix: [[f32; 4]; 4],     // live 4x4 TarMAC head-averaged weights (row-sum = 1.0)
    pub attn_top_partner: [usize; 4],   // strongest non-self teammate attention index per bot
    pub bot_intent: [AiBotIntent; 4],
    pub last_inference_us: u32,         // microsecond latency per 4-bot forward pass
}
```

**Animation & HUD Data Flow (Zero Redundant Structs — Single Source of Truth in `core::state::OperatorState` + `AiTelemetry` + `core::events`):**
All 4 operators (Human Alpha + AI Bravo/Charlie/Delta) share the exact same `OperatorState` fields and emit the exact same `core::events` (`WeaponFireEvent`, `WeaponStateEvent`, `MovementEvent`, `FieldUpgradeEvent`, `InteractionEvent`), guaranteeing that **AI squadmates automatically play full AAA 3rd-person (and spectated 1st-person) animations**:

| Signal Source (`core::state` / `core::events`) | Purpose for `@anim-eng` & `@ui-designer` |
|---|---|
| `op.vel`, `op.prev_pos`, `op.yaw` | Horizontal `ground_speed`, local forward/strafe velocity → stride-speed sync (**zero foot-sliding**) & directional lean |
| `op.is_sprinting`, `op.is_crouching`, `op.is_sliding`, `op.is_grounded`, `op.is_downed`, `op.revive_progress` | Smooth `AnimationTransitions` state machine (Idle / Walk / Sprint / Crouch / Slide / Downed) + Squad Roster / 3D `REVIVE` markers |
| `op.ads_blend`, `op.pitch`, `op.last_action.turn_yaw_rate` | Rifle shoulder/ADS alignment for BOTH human & AI bots (`act.ads`), plus subtle spine/head aim-pitch & turn-in-place lead on 3P AI squadmates |
| `op.reload_timer`, `op.reload_duration`, `op.reload_stage`, `WeaponStateEvent::Reload*` | Multi-stage procedural reload (`MagOut → MagInsert → BoltRack`) & HUD reload arc in both 1P human/spectate & 3P squadmates |
| `op.cur_weapon()` (`id`, `pap_tier`, `mag_ammo`), `WeaponStateEvent::WeaponSwitched` | Swaps 3rd-person hand-socket weapon `.glb` on AI squadmates whenever AI buys wall-buys or switches slots (`act.switch_weapon`), triggers equip/draw transition |
| `op.recoil_pitch`, `op.recoil_yaw`, `WeaponFireEvent`, `WeaponStateEvent::MeleeSlash` | Upper-body recoil kick, muzzle flash/cone, tracers, casings, melee slash arc for AI & human alike |
| `AiTelemetry` (`attn_matrix`, `attn_top_partner`, `bot_intent`, `brain_label`, `generation`, `last_inference_us`) | Collapsible `[N]` `TARMAC 4x4` heatmap (with `ALP / BRV / CHR / DLT` headers), Squad Roster live intent/floor/kills/Field Upgrades, spectator diagnostics |

---

## 4. Phase 2 Verification & Parity Checklist

Every Phase 2 milestone touching `core/`, `ai/`, `combat/`, `animation/`, `ui/`, or `facility_lazarus.json` MUST pass **all 4 gates** before sign-off:

### Gate 1 — Automated Rust Unit Tests (`Set-Location native; cargo test`)
- [ ] `ai::tarmac::tests::verifies_f16_subnormals_and_tarmac_squad_inference` passes.
- [ ] `map::tests::verifies_3_floor_overhangs_and_3d_navmesh` passes.
- [ ] *(New in Phase 2)* `ai::sensors::tests::verifies_168_dim_sensor_contract_and_yaw_sign`: asserts finite outputs, exact `-atan2(local_right, local_fwd)/PI` yaw error sign, Gaussian head alignment with 3D wall occlusion, 12-ray Lidar, 4 directional drop probes, ramp slope, and RL² `hurt`/`hit` feedback.
- [ ] *(New in Phase 2)* `ai::sensors::tests::verifies_facility_map_ai_integrity`: loads `facility_lazarus.json`, asserts `18` walkable surfaces, `4` doors in exact index order, `37` nav nodes + `48` edges, every nav node sits on a valid walkable surface (`|support_y - node.y| < 0.25`) and clears every static solid collider by `>= 0.45m`, all 23 railings have `blocks_bullets == false`, and 3D A* connects Courtyard ↔ Armory ↔ BioLab ↔ Generator ↔ Upper Overlook ↔ Sub-Level Vault.
- [ ] *(New in Phase 2)* `ai::plugin::tests::verifies_tarmac_row_sums_and_read_only_intent`: verifies `attn_matrix` row sums = `1.0 ± 1e-4` and `AiTelemetry` updates cleanly without altering `SquadAction`.

### Gate 2 — Bit-Accurate Rust ↔ PyTorch Float16 Parity (`< 1e-5`)
- [ ] Run `.\gpu_trainer\.venv\Scripts\python.exe gpu_trainer\verify_rust_parity.py`.
- [ ] Confirm printed binary matches freshly compiled target (no stale `native/target/release/dead-sector-lazarus.exe` shadowing a new `debug` build!).
- [ ] Confirm `Loaded Brain: GEN 550 v5 ADAPTABLE TarMAC (Gen 550 vs JSON Gen 550)`.
- [ ] Confirm `Max Action Err < 1.000e-05` (baseline `6.557e-07`) AND `Max Attn Err < 1.000e-05` (baseline `5.960e-08`).

### Gate 3 — ECS & Kinematics Drift Audit
- [ ] `AI_DECISION_DT == 0.05` (20 Hz fixed accumulator), advancing proportionally with `sim_speed` (`1x/2x/4x`).
- [ ] Zero scripted aim assist, zero sprint-to-fire lockout for AI, zero semi-auto edge-trigger lockout for AI, zero coyote time leaking into `out[16]`, zero camera shake/recoil/aim-punch mutating canonical AI `op.yaw`/`op.pitch`.
- [ ] Dying/collapsing zombies (`hp <= 0.0`) excluded from `SensorZombie` snapshots on the exact tick they die.
- [ ] `Coop3Ai` feeds Human Alpha's live sensors into slot `0` of `forward_squad` for true 4×4 TarMAC coordination while discarding only `acts[0]`.

### Gate 4 — Live Behavioral Smoke Verification (`Squad4Ai` & `Coop3Ai`)
- [ ] 4-AI Squad actively engages & lands headshots, reloads, buys doors/upgrades, climbs staircases to Upper Command Overlook (`+4.2m`), descends ramps to Reactor Vault (`-4.2m`), activates Power & all 3 Containment Relays, triggers Field Upgrades at 100%, revives downed squadmates (including Human Alpha in Co-Op), and plays full 3P armed locomotion/ADS/fire/reload animations via `OperatorAnimSignals`.
- [ ] `TARMAC 4x4` HUD drawer (`[N]`) displays live non-uniform attention weights summing to 100% per row.
