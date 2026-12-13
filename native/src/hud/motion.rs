use bevy::prelude::*;

use crate::core::components::ZombieKind;
use crate::core::events::{
    BossEvent, HitConfirmEvent, InteractionEvent, InteractionKind, KillEvent, MatchResetEvent,
    PlayerDamagedEvent, RoundChangedEvent,
};
use crate::core::state::{GameMode, GameWorldState, PerkKind};
use crate::weapons::WeaponId;

// =============================================================================
// Analytical Critically-Damped 2nd-Order UI Spring (Zero Cartoon Overshoot)
// =============================================================================

#[derive(Debug, Clone, Copy)]
pub struct UiSpring {
    pub value: f32,
    pub velocity: f32,
    pub target: f32,
    pub omega: f32,
}

impl UiSpring {
    pub fn new(initial: f32, omega: f32) -> Self {
        Self {
            value: initial,
            velocity: 0.0,
            target: initial,
            omega,
        }
    }

    pub fn step(&mut self, dt: f32) -> f32 {
        let dt = dt.clamp(0.0, 0.05);
        let x = self.value - self.target;
        let exp = (-self.omega * dt).exp();
        let new_x = (x + (self.velocity + self.omega * x) * dt) * exp;
        self.velocity = (self.velocity - (self.velocity + self.omega * x) * self.omega * dt) * exp;
        self.value = self.target + new_x;
        self.value
    }
}

// =============================================================================
// Ghost Damage-Drain Trail Tracker (HP & Warden Boss Bar)
// =============================================================================

#[derive(Debug, Clone, Copy)]
pub struct GhostBarTracker {
    pub ghost: f32,
    pub hold_timer: f32,
    pub last_fill: f32,
}

impl GhostBarTracker {
    pub fn new(initial: f32) -> Self {
        Self {
            ghost: initial,
            hold_timer: 0.0,
            last_fill: initial,
        }
    }

    pub fn reset(&mut self, value: f32) {
        self.ghost = value;
        self.last_fill = value;
        self.hold_timer = 0.0;
    }

    pub fn update(&mut self, current_fill: f32, dt: f32) -> f32 {
        let fill = current_fill.clamp(0.0, 1.0);
        if fill < self.last_fill - 0.004 {
            self.ghost = self.ghost.max(self.last_fill);
            self.hold_timer = 0.28;
        } else if fill > self.ghost {
            self.ghost = fill;
            self.hold_timer = 0.0;
        }
        self.last_fill = fill;

        if self.hold_timer > 0.0 {
            self.hold_timer = (self.hold_timer - dt).max(0.0);
        } else if self.ghost > fill {
            self.ghost = (self.ghost - dt * 0.55).max(fill);
        }
        self.ghost
    }
}

// =============================================================================
// 4-Slot 360-Degree Directional Damage Arc Ring Buffer
// =============================================================================

#[derive(Debug, Clone, Copy, Default)]
pub struct DamageArcSlot {
    pub rel_angle_rad: f32,
    pub age: f32,
    pub max_life: f32,
    pub is_heavy: bool,
}

impl DamageArcSlot {
    pub fn to_shader_vec4(&self) -> Vec4 {
        if self.max_life <= 0.0 || self.age >= self.max_life {
            return Vec4::ZERO;
        }
        let norm_age = (self.age / self.max_life).clamp(0.0, 1.0);
        let intensity = (1.0 - norm_age).powf(1.55);
        let punch = (1.0 - (self.age / 0.14).clamp(0.0, 1.0)).powf(2.0);
        Vec4::new(
            self.rel_angle_rad,
            intensity,
            if self.is_heavy { 1.0 } else { 0.0 },
            punch,
        )
    }
}

// =============================================================================
// Structured Animated Killfeed Row
// =============================================================================

#[derive(Debug, Clone)]
pub struct KillfeedEntry {
    pub killer_callsign: &'static str,
    pub killer_color: Color,
    pub weapon_short: &'static str,
    pub victim_label: &'static str,
    pub is_headshot: bool,
    pub age: f32,
    pub ttl: f32,
}

// =============================================================================
// Unified HUD Runtime Motion & Feedback State Resource
// =============================================================================

#[derive(Resource)]
pub struct HudMotionState {
    pub hp_ghost: GhostBarTracker,
    pub boss_ghost: GhostBarTracker,
    pub damage_slots: [DamageArcSlot; 4],
    pub next_damage_slot: usize,
    pub vignette_dmg_flash: f32,
    pub vignette_shockwave: f32,
    pub armor_break_flash: f32,
    // Hitmarker state
    pub hm_timer: f32,
    pub hm_max_time: f32,
    pub hm_is_headshot: bool,
    pub hm_is_kill: bool,
    // Perk acquisition pulse timers (Juggernog, SpeedCola, DoubleTap, StaminUp)
    pub perk_pulses: [f32; 4],
    // Round / milestone cinematic splash
    pub splash_headline: String,
    pub splash_subtitle: String,
    pub splash_timer: f32,
    pub splash_duration: f32,
    // Boss bar drop-in spring
    pub boss_drop_spring: UiSpring,
    // TarMAC collapsible drawer spring (0.0 = expanded, 1.0 = collapsed)
    pub tarmac_collapse_spring: UiSpring,
    // Pause overlay open animation (0.0 = closed, 1.0 = open) & Title-screen settings toggle
    pub pause_open_spring: UiSpring,
    pub title_settings_open: bool,
    // Structured animated killfeed (max 4 entries)
    pub killfeed: Vec<KillfeedEntry>,
    // Track last seen round/operator so proof_capture & switches reset cleanly
    pub last_round: u32,
    pub last_obs_idx: usize,
}

impl Default for HudMotionState {
    fn default() -> Self {
        Self {
            hp_ghost: GhostBarTracker::new(1.0),
            boss_ghost: GhostBarTracker::new(1.0),
            damage_slots: [DamageArcSlot::default(); 4],
            next_damage_slot: 0,
            vignette_dmg_flash: 0.0,
            vignette_shockwave: 0.0,
            armor_break_flash: 0.0,
            hm_timer: 0.0,
            hm_max_time: 0.16,
            hm_is_headshot: false,
            hm_is_kill: false,
            perk_pulses: [0.0; 4],
            splash_headline: "ROUND 01".into(),
            splash_subtitle: String::new(),
            splash_timer: 0.0,
            splash_duration: 3.1,
            boss_drop_spring: UiSpring::new(0.0, 14.0),
            tarmac_collapse_spring: UiSpring::new(0.0, 16.0),
            pause_open_spring: UiSpring::new(0.0, 20.0),
            title_settings_open: false,
            killfeed: Vec::new(),
            last_round: 1,
            last_obs_idx: 0,
        }
    }
}

impl HudMotionState {
    pub fn reset_for_match(&mut self, mode: GameMode) {
        self.hp_ghost.reset(1.0);
        self.boss_ghost.reset(1.0);
        self.damage_slots = [DamageArcSlot::default(); 4];
        self.next_damage_slot = 0;
        self.vignette_dmg_flash = 0.0;
        self.vignette_shockwave = 0.0;
        self.armor_break_flash = 0.0;
        self.hm_timer = 0.0;
        self.hm_is_headshot = false;
        self.hm_is_kill = false;
        self.perk_pulses = [0.0; 4];
        self.killfeed.clear();
        self.boss_drop_spring = UiSpring::new(0.0, 14.0);
        self.title_settings_open = false;
        self.last_round = 1;

        if mode != GameMode::Title {
            self.trigger_round_splash(1, "FACILITY LAZARUS");
        } else {
            self.splash_timer = 0.0;
        }
    }

    pub fn trigger_splash(&mut self, headline: impl Into<String>, subtitle: &str, duration: f32) {
        self.splash_headline = headline.into();
        self.splash_subtitle = subtitle.to_string();
        self.splash_duration = duration;
        self.splash_timer = duration;
    }

    pub fn trigger_round_splash(&mut self, round: u32, subtitle: &str) {
        self.trigger_splash(format!("ROUND {:02}", round), subtitle, 2.8);
    }

    pub fn push_damage_arc(&mut self, rel_angle_rad: f32, is_heavy: bool) {
        // Refresh existing slot if another hit comes from nearly the same angle (< 24 deg)
        for s in &mut self.damage_slots {
            if s.max_life > 0.0 && s.age < s.max_life {
                let da = (s.rel_angle_rad - rel_angle_rad)
                    .sin()
                    .atan2((s.rel_angle_rad - rel_angle_rad).cos())
                    .abs();
                if da < 0.42 {
                    s.rel_angle_rad = rel_angle_rad;
                    s.age = 0.0;
                    s.max_life = if is_heavy { 1.45 } else { 1.15 };
                    s.is_heavy |= is_heavy;
                    return;
                }
            }
        }
        let idx = self.next_damage_slot % 4;
        self.damage_slots[idx] = DamageArcSlot {
            rel_angle_rad,
            age: 0.0,
            max_life: if is_heavy { 1.45 } else { 1.15 },
            is_heavy,
        };
        self.next_damage_slot = (idx + 1) % 4;
    }
}

pub fn weapon_short_tag(id: WeaponId, is_melee: bool, is_explosive: bool) -> &'static str {
    if is_melee {
        return "KNIFE";
    }
    if is_explosive {
        return "FRAG";
    }
    match id {
        WeaponId::M1911 => "M1911",
        WeaponId::M14 => "M14",
        WeaponId::Mp40 => "MP40",
        WeaponId::Ak74u => "AK-74u",
        WeaponId::Stg44 => "STG-44",
        WeaponId::Galil => "GALIL",
        WeaponId::Stakeout => "STAKEOUT",
        WeaponId::Raygun => "RAY GUN",
    }
}

/// Consumes core combat/match events and advances all HUD feedback timers (`FrameSet::Ui`).
/// Unconditionally handles `MatchResetEvent` in `Update` (per #23 cross-schedule safety).
pub fn consume_hud_events_and_tick_motion(
    real_time: Res<Time<Real>>,
    state: Res<GameWorldState>,
    mut motion: ResMut<HudMotionState>,
    mut reset_ev: EventReader<MatchResetEvent>,
    mut dmg_ev: EventReader<PlayerDamagedEvent>,
    mut hit_ev: EventReader<HitConfirmEvent>,
    mut kill_ev: EventReader<KillEvent>,
    mut round_ev: EventReader<RoundChangedEvent>,
    mut interact_ev: EventReader<InteractionEvent>,
    mut boss_ev: EventReader<BossEvent>,
) {
    let dt = real_time.delta_secs().clamp(0.0, 0.05);

    for ev in reset_ev.read() {
        motion.reset_for_match(ev.mode);
    }

    let obs_idx = if state.cam_idx < state.operators.len() {
        state.cam_idx
    } else {
        0
    };
    if obs_idx != motion.last_obs_idx {
        motion.last_obs_idx = obs_idx;
        if let Some(op) = state.operators.get(obs_idx) {
            motion.hp_ghost.reset((op.hp / op.max_hp.max(1.0)).clamp(0.0, 1.0));
        }
    }

    // 1. Directional damage arcs & vignette hit/armor-break flash
    for ev in dmg_ev.read() {
        if ev.operator_idx == obs_idx {
            let angle = if ev.relative_bearing_rad.is_finite() {
                ev.relative_bearing_rad
            } else if let Some(op) = state.operators.get(obs_idx) {
                let to_src = (ev.source_world_pos - op.pos).xz();
                let fwd = Vec2::new(-op.yaw.sin(), -op.yaw.cos());
                let right = Vec2::new(op.yaw.cos(), -op.yaw.sin());
                f32::atan2(to_src.dot(right), to_src.dot(fwd))
            } else {
                0.0
            };
            let is_heavy = ev.is_shockwave || ev.damage >= 34.0;
            motion.push_damage_arc(angle, is_heavy);
            motion.vignette_dmg_flash = 1.0;
            if ev.armor_broke {
                motion.armor_break_flash = 1.0;
            }
            if ev.is_shockwave {
                motion.vignette_shockwave = 1.0;
            }
        }
    }

    // 2. Hitmarker + Double-tick crimson headshot kill
    for ev in hit_ev.read() {
        if ev.operator_idx == obs_idx {
            let dur = if ev.is_headshot && ev.is_kill {
                0.24
            } else if ev.is_headshot {
                0.19
            } else {
                0.14
            };
            motion.hm_max_time = dur;
            motion.hm_timer = dur;
            motion.hm_is_headshot = ev.is_headshot;
            motion.hm_is_kill = ev.is_kill;
        }
    }

    // 3. Structured Killfeed entries
    for ev in kill_ev.read() {
        let victim_label = match ev.victim_kind {
            ZombieKind::WardenBoss => "LAZARUS WARDEN",
            ZombieKind::Brute => "BIO-BRUTE",
            ZombieKind::Sprinter => "SHAMBLER",
            ZombieKind::Trooper => "HAZMAT TROOPER",
        };
        motion.killfeed.insert(
            0,
            KillfeedEntry {
                killer_callsign: ev.killer_callsign,
                killer_color: ev.killer_color,
                weapon_short: weapon_short_tag(ev.weapon_id, ev.is_melee, ev.is_explosive),
                victim_label,
                is_headshot: ev.is_headshot,
                age: 0.0,
                ttl: 4.8,
            },
        );
        if motion.killfeed.len() > 4 {
            motion.killfeed.truncate(4);
        }
    }

    // 4. Cinematic Round Splash (event-driven + fallback sync if round changes directly)
    for ev in round_ev.read() {
        motion.last_round = ev.round;
        let sub = if state.warden_spawned {
            "WARDEN BREACH"
        } else {
            "HOSTILES INBOUND"
        };
        motion.trigger_round_splash(ev.round, sub);
    }
    if state.mode != GameMode::Title && state.round > motion.last_round {
        motion.last_round = state.round;
        motion.trigger_round_splash(state.round, "HOSTILES INBOUND");
    }

    // 5. Perk acquisition pulses & major milestones
    for ev in interact_ev.read() {
        if ev.operator_idx == obs_idx {
            match &ev.kind {
                InteractionKind::PerkPurchased(pk) => {
                    let slot = match pk {
                        PerkKind::Juggernog => 0,
                        PerkKind::SpeedCola => 1,
                        PerkKind::DoubleTap => 2,
                        PerkKind::StaminUp => 3,
                    };
                    motion.perk_pulses[slot] = 1.0;
                }
                InteractionKind::PowerRestored => {
                    motion.trigger_splash("POWER ONLINE", "CONTAINMENT RELAYS UNLOCKED", 2.4);
                }
                _ => {}
            }
        }
    }

    // 6. Boss & Field Upgrade pulses
    for ev in boss_ev.read() {
        match ev {
            BossEvent::Spawned { .. } => {
                // Keep Boss Arena sightline unobstructed — Warden Raid Boss Bar drops in cleanly at top-center!
                motion.boss_ghost.reset(1.0);
                motion.splash_timer = 0.0;
            }
            BossEvent::PhaseChanged { phase, .. } => {
                if *phase == 2 {
                    motion.vignette_shockwave = motion.vignette_shockwave.max(0.55);
                } else if *phase >= 3 {
                    motion.vignette_shockwave = 0.90;
                }
            }
            BossEvent::ShockwaveEmitted { .. } => {
                motion.vignette_shockwave = motion.vignette_shockwave.max(0.85);
            }
            BossEvent::Defeated { .. } => {
                motion.trigger_splash("WARDEN ELIMINATED", "OPERATION LAZARUS COMPLETE", 3.2);
            }
            BossEvent::ShockwaveTelegraph { .. } => {}
        }
    }

    // 7. Decay real-time HUD animation states (freeze combat timers while paused)
    if !state.paused {
        for slot in &mut motion.damage_slots {
            if slot.max_life > 0.0 {
                slot.age += dt;
                if slot.age >= slot.max_life {
                    *slot = DamageArcSlot::default();
                }
            }
        }
        motion.vignette_dmg_flash = (motion.vignette_dmg_flash - dt * 2.4).max(0.0);
        motion.vignette_shockwave = (motion.vignette_shockwave - dt * 2.4).max(0.0);
        motion.armor_break_flash = (motion.armor_break_flash - dt * 3.0).max(0.0);
        motion.hm_timer = (motion.hm_timer - dt).max(0.0);
        motion.splash_timer = (motion.splash_timer - dt).max(0.0);

        for p in &mut motion.perk_pulses {
            *p = (*p - dt * 0.72).max(0.0);
        }
        for entry in &mut motion.killfeed {
            entry.age += dt;
            entry.ttl -= dt;
        }
        motion.killfeed.retain(|e| e.ttl > 0.0);

        if let Some(op) = state.operators.get(obs_idx) {
            let hp_r = (op.hp / op.max_hp.max(1.0)).clamp(0.0, 1.0);
            motion.hp_ghost.update(hp_r, dt);
        }
        if state.warden_hp_ratio > 0.0 {
            motion.boss_ghost.update(state.warden_hp_ratio, dt);
        }
    }
}
