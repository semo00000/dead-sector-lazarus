# 07 — Ruthless Pro Game Critique & Live-Video Playtest Rubric

> **Cardinal Anti-Bullshot Rule:** Static staged screenshots (`--capture-proof`) verify asset and shader compilation ONLY — they carry a **hard score ceiling of 4.0 / 10** for overall game quality. A game that looks great in still frames while having empty waves, tiny broken hitboxes, snagged map flow, or stiff animations in motion is a **FAIL**. Every milestone verdict MUST be grounded in watching an **unstaged live 1.0x `.mp4` gameplay recording** paired with frame-by-frame **`run_telemetry.json`** forensics.

This rubric synthesizes five real-world industry critique frameworks adapted specifically for **DEAD SECTOR: Project Lazarus** (PvE 3-floor wave-survival FPS + Pure-Neural `GEN 550 v5 ADAPTABLE TarMAC` AI):
1. **Digital Foundry** — In-motion temporal stability, animation sampling, lighting coherence, and visual clutter vs. combat readability.
2. **Vlambeer (*The Art of Screenshake*) / GMTK / Steve Swink (*Game Feel*)** — ADSR input/response envelopes, hit-feedback amplification ("juice"), recoil weight, and combat crunch.
3. **Treyarch *Call of Duty: Zombies* & Valve *Left 4 Dead* AI Director** — Unlocked-zone spawn activation, Time-to-First-Contact (TTFC), combat uptime, straggler despawn/respawn rubberbanding, and spawn-room kiting loops.
4. **AAA FPS Ballistics & Hit-Registration Engineering** — Animated bone-aligned hurtboxes, volumetric bullet-sphere sweeps (PvE magnetism), phantom-miss zero tolerance, and cover-clearance geometry.
5. **Dual-Lens AI vs. Game Engine Forensics** — Cleanly separating engine/map/hitbox defects from neural policy weaknesses during unstaged solo-AI runs.

---

## 1. Mandatory Capture Protocol (Zero Staged Bullshots)

Every real evaluation uses the live unstaged CLI recorder:
```powershell
.\dead-sector-lazarus.exe --record-run <out_dir> --seconds 30 --fps 10
.\gpu_trainer\.venv\Scripts\python.exe scripts\encode_run_mp4.py <out_dir> <out_dir>\gameplay_solo_ai.mp4 --fps 10
```
- **Unstaged Ground Truth:** Starts naturally from Round 1 at Courtyard spawn, `1.0x` real simulation speed, 1 autonomous neural AI playing Solo first-person POV, zero teleports, zero scripted boss drops, zero synthetic combat VFX events.
- **Direct Video Inspection:** The critic MUST watch the actual `.mp4` via `read_file` AND audit `run_telemetry.json` AND spot-check key extracted PNG frames at failure timestamps (`t = MM:SS`).
- **Two Separate Audits in Every Report:**
  1. **THE GAME** (waves, spawns, pacing, hitboxes, map flow, gunplay juice, in-motion visuals/animation, HUD legibility).
  2. **THE AI** (aim acquisition, yaw/pitch tracking, firing discipline, kiting/spacing, obstacle avoidance, economy/objective choices, sensor-to-world parity).

---

## 2. Six-Pillar Weighted Scoring Framework (10-Point Scale)

| Pillar | Weight | Primary Methodology | What Gets Audited in Motion |
| :--- | :---: | :--- | :--- |
| **1. Wave Pacing & Spawn Director** | **25%** | Treyarch Zombies + L4D AI Director | TTFC, combat uptime, unlocked-zone spawns, floor proximity, straggler relocation |
| **2. Hit Registration & Hitbox Veracity** | **20%** | AAA FPS Ballistics / Swink Spatial Veracity | Animated-mesh hurtbox alignment, bullet-sphere forgiveness, phantom-miss rate, cover clipping |
| **3. Combat Game Feel & Juice** | **20%** | Vlambeer / GMTK / Steve Swink ADSR | Recoil/recovery, hitmarkers, zombie hit-flinch/knockback/collapse, TTK, melee fairness |
| **4. Level Flow & Map Playability** | **15%** | CoD Spawn Room Loop + Nav Ergonomics | Unobstructed kiting loop, stair/doorway smoothness, prop snags, sightlines to doors/buys |
| **5. In-Motion Visuals, Anim & HUD** | **10%** | Digital Foundry Motion Test | Foot-sliding, blend pops, TAA ghosting, SSR boiling, enemy silhouette readability in motion |
| **6. Pure-Neural AI Live Play** | **10%** | RL Behavioral Forensics | Aim tracking, trigger execution, kiting IQ, stuck rate, wall-buy/door engagement |

### Hard Score Caps (Anti-Inflation Guardrails)
Even if visuals/shaders are 10/10, the overall build score is **HARD-CAPPED** when core gameplay fails:
- **Cap at `3.5 / 10` (BROKEN):** `kills == 0` in 30s live run, OR player/AI permanently trapped/stuck `>= 6s`, OR `> 50%` of alive zombies stuck or unreachable behind locked doors.
- **Cap at `4.5 / 10` (P0 GAMEPLAY DEFECT):** ANY P0 Gate fails (`TTFC > 7.0s`, combat dead-air `> 8.0s` with living zombies, phantom misses on `<= 2.5°` unobstructed shots at `<= 18m`, hit rate `< 30%` on active engagements, or `>= 2` stuck zombies).
- **Cap at `6.5 / 10` (MEDIOCRE / "BUNS" GAMEPLAY):** Waves work and shots connect, but pacing feels sluggish (`combat_uptime < 55%`), hit-feedback feels numb, movement snags on stairs/crates, or animations skate/pop in motion.
- **Eligible for `8.5+ / 10` (GENUINE AAA PLAYABLE):** ZERO P0 blockers, ALL quantitative telemetry targets green, `.mp4` motion looks crisp and visceral, AND live combat loop feels genuinely tense, snappy, and replayable!

---

## 3. Quantitative Telemetry Gates (`run_telemetry.json`)

| Metric | P0 FAIL (Broken) | Target (Good) | AAA Gold Standard |
| :--- | :---: | :---: | :---: |
| **Time to First Visual Contact (TTFC)** | `> 7.0 s` | `<= 4.5 s` | `2.0 – 3.5 s` |
| **Time to First Shot / Engagement** | `> 10.0 s` | `<= 6.0 s` | `<= 4.5 s` |
| **Combat Uptime** (`>=1` zombie `< 16m`, same floor) | `< 35%` | `>= 60%` | `>= 75%` |
| **Max Dead-Air Gap** (while zombies alive) | `> 8.0 s` | `<= 5.0 s` | `<= 3.0 s` |
| **Locked-Zone / Wrong-Floor Spawn Leakage** | `> 0%` | `0%` | `0%` (100% unlocked adjacent) |
| **Stuck Zombies** (`moved < 0.4m` for `>= 3.0s`) | `>= 2` | `0` | `0` (relocated seamlessly) |
| **Far Stragglers** (`> 28m` unseen for `> 6.0s`) | `>= 1` | `0` | `0` (auto-relocated ahead) |
| **Phantom Misses** (unobstructed LoS, `ang_err <= 2.5°`, `dist <= 18m`) | `>= 2` | `0` | `0` |
| **Live Engagement Hit Rate** (`hits / shots_fired`, `>= 10` shots) | `< 30%` | `>= 50%` | `>= 65%` |
| **30s Solo Round-1 Kills** | `<= 1` | `>= 4` | `>= 6` (Round 1 actively progressing) |
| **Player / AI Movement Stuck Time** | `>= 3.0 s` | `< 0.5 s` | `0.0 s` |

---

## 4. Detailed Audit Checklists per Pillar

### Pillar 1: Wave Pacing, Spawning & Director (Treyarch + Valve L4D)
- **Unlocked Zone Activation:** Do zombies spawn ONLY in unlocked zones connected to the player's current room/floor? If doors to Armory/Bio-Lab/Sub-Level are closed, ZERO spawns may fire behind them.
- **Proximity Weighting:** Are spawns weighted to `10–22m` entry lanes feeding directly into the player's zone (outside direct camera cone so they don't pop in onscreen, yet close enough to arrive in `2–4s`)?
- **Pressure Curve:** Does Round 1 open smoothly (`1.0–1.5s` stagger between early spawns, `6–10` concurrent active zombies) rather than trickling 1 zombie every 8 seconds or spawning 1 zombie 45 meters away on Floor `-1`?
- **Straggler Despawn/Respawn:** When the player kites to another wing or floor, do distant unseen stragglers (`> 28m` or different floor for `> 6s`) cleanly relocate to an unseen spawn ahead of the player so the wave NEVER stalls?

### Pillar 2: Hit Registration & Hitbox Veracity (AAA FPS Ballistics)
- **Animated Bone-to-Hurtbox Parity:** Do hitboxes match the ACTUAL animated hunched `Walk_Hunched` / `Run_Feral` / `Attack_Lunge` head (`forward_lean_z`, crouched `y`) and torso meshes — NOT an upright idle cylinder?
- **PvE Bullet Magnetism (Volumetric Sweep):** Does hitscan use a forgiving sphere/capsule sweep (`~0.06–0.08m` head, `~0.08–0.10m` torso) rather than an unforgiving 0-width laser against erratic weaving zombies?
- **Headshot Priority & Feedback:** When aiming at the upper chest/neck/head of a hunched zombie, does the head volume register reliably instead of being occluded by hunched shoulders or whiffing just above the skull?
- **Cover & Railing Clearance:** Do bullets pass cleanly through open catwalk railings (`blocks_bullets: false`) and skim cleanly over waist-high sandbags/barriers without invisible collision boxes swallowing shots?

### Pillar 3: Combat Game Feel & Juice (Vlambeer / GMTK / Swink)
- **ADSR Firing Envelope:** Instantaneous Attack (`0ms` click-to-muzzle), punchy Recoil Decay (predictable vertical climb + crisp recovery), distinct Sustain rhythm per firearm, clean Release.
- **Visceral Hit-Confirmation:** Every hit must deliver simultaneous audiovisual feedback: crosshair hitmarker flash (crimson double-tick on headshot), crisp impact spark/bio-mist, audible flesh thud / headshot skull-crunch, and visible zombie upper-body hit-flinch + knockback stagger.
- **Death Payoff:** Kills must trigger an unmistakable collapse animation (never instantaneous vanishing or awkward mid-air floating).
- **TTK & Melee Telegraphing:** Early-round TTK must feel snappy and empowering (`M1911` `1–2` HS / `3–4` body on Round 1; `M14` `1` HS / `2` body); zombie melee must telegraph cleanly with fair reach (zero phantom 3-meter slaps!).

### Pillar 4: Level Flow, Navigation & Collision Ergonomics
- **Spawn Courtyard Kiting Loop:** Can a player run clean circular/figure-8 trains around the Courtyard without snagging on jersey barriers, sandbags, ammo crates, or narrow stair entries?
- **3D Navigation & Stair Smoothing:** Do both zombies and operators traverse all 4 staircases and drop-ledges smoothly without getting wedged on railings, door jambs, or pillar corners?
- **Spatial Signposting:** Within 2 seconds of spawning, are the first wall-buy (`M14`), breakable/buyable doors, and zombie approach lanes immediately legible without squinting?

### Pillar 5: In-Motion Visuals, Animation & HUD (Digital Foundry Motion Test)
- **Temporal Stability:** Inspect `.mp4` panning and strafing for TAA ghosting trails behind dark arms/zombies, SSR disocclusion boiling on wet puddles, specular aliasing on metal grates/railings, or volumetric banding.
- **Animation Integrity in Motion:** Verify zero foot-sliding (stride speed matches real ground velocity), smooth cross-fades (zero harsh snaps or 1-frame T-pose glitches), natural viewmodel walk/sprint bob, and clean reload/knife transitions.
- **Readability Under Fire:** Can dark-ops enemies and hunched hazmat zombies be spotted immediately against dark facility walls while turning rapidly? Do muzzle flashes, tracers, or blood mist ever blind the sightline?

### Pillar 6: Neural AI Live-Play Forensics (`GEN 550 v5 ADAPTABLE TarMAC`)
Every unstaged AI video MUST classify each failure into **ENGINE BUG** vs. **AI POLICY WEAKNESS**:
- **Engine/Bridge Bugs Affecting AI:** Wrong aim yaw/pitch sign, semi-auto trigger latch blocking AI bursts, sprint-to-fire lockout eating AI fire commands, hitbox mismatch causing AI's head-aligned shots to whiff, or newly placed props blocking trained nav nodes.
- **Neural Policy Behaviors to Measure:**
  - *Target Acquisition:* Does the AI snap/track toward visible threats or stare at empty walls/corners?
  - *Trigger & Reload Discipline:* Does it fire cleanly when `head_align` is high and reload safely behind cover/spacing?
  - *Kiting & Survival:* Does it maintain spacing (`3–8m`) or back into corners and get corner-trapped?
  - *Navigation & Objective Drive:* Does it move smoothly through Courtyard/Atrium/stairs or oscillate/jitter in place?

---

## 5. Mandatory Timestamped Critique Output Format

Every live-video audit posted on the swarm board MUST contain:
1. **Overall Score (`X.X / 10`)** + explicit notice of any **Hard Score Cap** triggered.
2. **Video & Telemetry Evidence Paths** (saved inside critic's artifact folder + coordinator handoff path).
3. **Telemetry Scorecard Table** (TTFC, Combat Uptime %, Max Dead-Air, Stuck Zombies, Shots/Hits/HS/Phantom Misses, Kills, Player Stuck Sec).
4. **Timestamped `.mp4` Play-by-Play (`00:00` – `00:30`)** citing exact visual/gameplay failures seen in motion.
5. **Dual Root-Cause Breakdown**:
   - **A. THE GAME — Brutal Defect List** (P0 / P1 / P2 mapped directly to `@combat-eng`, `@env-artist`, `@anim-eng`, `@render-eng`, `@ui-designer`, `@architect`).
   - **B. THE AI — Neural Play & Parity Critique** (separating engine-caused AI failures vs. genuine neural policy limits, mapped to `@ai-guardian` / `@combat-eng`).
6. **Key Failure Frame Screenshots** (`Screenshot: <abs_path> | <10-word defect summary>`) extracted from the unstaged `.mp4` run.
