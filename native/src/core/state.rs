#![allow(dead_code)] // Shared M0-M4 contract fields consumed by specialist plugins

use bevy::prelude::*;

use crate::ai::tarmac::SquadAction;
use crate::map::FacilityMap;
use crate::weapons::{WeaponId, WeaponSlot};

/// Exact 20 Hz decision cadence matching PyTorch CUDA (`train_multimap_v5.py`).
/// At 60 Hz `FixedUpdate`, this executes via an exact 3:1 integer tick divider.
pub const AI_DECISION_DT: f32 = 0.05;
pub const FIXED_SIM_HZ: f64 = 60.0;
pub const AI_TICK_DIVISOR: u32 = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum GameMode {
    #[default]
    Title,
    PlaySolo,
    Solo1Ai,
    Coop3Ai,
    Squad4Ai,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FieldUpgradeKind {
    AetherShroud,
    HealingAura,
    RingOfFire,
    EnergyMine,
}

impl FieldUpgradeKind {
    pub fn label(&self) -> &'static str {
        match self {
            Self::AetherShroud => "AETHER SHROUD",
            Self::HealingAura => "HEALING AURA",
            Self::RingOfFire => "RING OF FIRE",
            Self::EnergyMine => "ENERGY MINE",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ReloadStage {
    #[default]
    None,
    MagOut,
    MagInsert,
    BoltRack,
    ShellInsert,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PerkKind {
    Juggernog,
    SpeedCola,
    DoubleTap,
    StaminUp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ImpactSurfaceKind {
    Concrete,
    Metal,
    Flesh,
    BossArmor,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FloorMaterialKind {
    Concrete,
    MetalGrate,
    WetSteel,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExplosionKind {
    FragGrenade,
    RaygunSplash,
    PapExplosive,
    EnergyMine,
}

/// Persistent player-adjustable settings (edited via Pause/Settings UI & hotkeys).
#[derive(Resource, Debug, Clone)]
pub struct MatchSettings {
    pub mouse_sensitivity: f32,
    pub base_fov_deg: f32,
    pub master_volume: f32,
    pub hud_opacity: f32,
    pub invert_y: bool,
    pub flashlight_on: bool,
    pub show_tarmac_hud: bool,
}

impl Default for MatchSettings {
    fn default() -> Self {
        Self {
            mouse_sensitivity: 0.0022,
            base_fov_deg: 80.0,
            master_volume: 0.85,
            hud_opacity: 0.95,
            invert_y: false,
            flashlight_on: true,
            show_tarmac_hud: true,
        }
    }
}

/// Bridge between Title UI hover state and Title Hero Camera framing.
#[derive(Resource, Debug, Clone, Default)]
pub struct TitleUiState {
    pub hovered_mode: Option<GameMode>,
    pub title_orbit_t: f32,
}

/// Variable-framerate human input capture populated in `BeforeFixedMainLoop`
/// so `FixedUpdate` never drops edge-triggered clicks or key presses.
#[derive(Resource, Debug, Clone, Default)]
pub struct HumanInputState {
    pub move_forward: f32,
    pub move_strafe: f32,
    pub sprint_held: bool,
    pub fire_held: bool,
    pub fire_just_pressed: bool,
    pub fire_buffer_timer: f32,
    pub ads_held: bool,
    pub crouch_held: bool,
    pub crouch_just_pressed: bool,
    pub interact_held: bool,
    pub grenade_held: bool,
    pub grenade_released: bool,
    // Latched one-shot queues consumed in FixedUpdate
    pub jump_buffer_timer: f32,
    pub reload_queued: bool,
    pub knife_queued: bool,
    pub grenade_queued: bool,
    pub switch_queued: bool,
    pub field_queued: bool,
    pub inspect_queued: bool,
    // Exact 1-frame mouse velocity delta (reset every render frame in BeforeFixedMainLoop)
    pub mouse_look_delta: Vec2,
}

/// AAA human-only movement, recoil recovery & camera kinesthetics state.
/// Strictly isolated from AI kinematics so GEN 550 v5 TarMAC retains 0-drift parity.
#[derive(Resource, Debug, Clone)]
pub struct PlayerMovementState {
    pub coyote_timer: f32,
    pub stair_offset: f32,
    pub stair_offset_vel: f32,
    pub eye_height_smooth: f32,
    pub eye_height_vel: f32,
    pub landing_dip: f32,
    pub landing_dip_vel: f32,
    pub strafe_roll_smooth: f32,
    pub strafe_roll_vel: f32,
    pub fov_offset_deg: f32,
    pub fov_offset_vel: f32,
    pub sprint_to_fire_timer: f32,
    pub footstep_accum: f32,
    pub prev_vertical_vel: f32,
    pub recoil_recovery_budget: Vec2,
    pub burst_shot_idx: u32,
    pub time_since_shot: f32,
    pub bloom_rad: f32,
    pub aim_punch: Vec3,
    pub aim_punch_vel: Vec3,
    pub grenade_cook_timer: f32,
    pub was_grounded: bool,
    pub slide_elapsed: f32,
    pub slide_cancel_boost: f32,
}

impl Default for PlayerMovementState {
    fn default() -> Self {
        Self {
            coyote_timer: 0.0,
            stair_offset: 0.0,
            stair_offset_vel: 0.0,
            eye_height_smooth: 1.65,
            eye_height_vel: 0.0,
            landing_dip: 0.0,
            landing_dip_vel: 0.0,
            strafe_roll_smooth: 0.0,
            strafe_roll_vel: 0.0,
            fov_offset_deg: 0.0,
            fov_offset_vel: 0.0,
            sprint_to_fire_timer: 0.0,
            footstep_accum: 0.0,
            prev_vertical_vel: 0.0,
            recoil_recovery_budget: Vec2::ZERO,
            burst_shot_idx: 0,
            time_since_shot: 1.0,
            bloom_rad: 0.0,
            aim_punch: Vec3::ZERO,
            aim_punch_vel: Vec3::ZERO,
            grenade_cook_timer: 0.0,
            was_grounded: true,
            slide_elapsed: 0.0,
            slide_cancel_boost: 0.0,
        }
    }
}

/// Shared camera trauma, FOV & post-FX bridge (written by Combat/Core, read by Camera & RenderFx).
#[derive(Resource, Debug, Clone)]
pub struct CameraRigState {
    pub shake_trauma: f32,
    pub trauma_aberration: f32,
    pub look_sway: Vec2,
    pub muzzle_flash_timer: f32,
    pub current_fov_deg: f32,
    pub current_eye_world: Vec3,
}

impl Default for CameraRigState {
    fn default() -> Self {
        Self {
            shake_trauma: 0.0,
            trauma_aberration: 0.0,
            look_sway: Vec2::ZERO,
            muzzle_flash_timer: 0.0,
            current_fov_deg: 80.0,
            current_eye_world: Vec3::new(0.0, 1.65, 0.0),
        }
    }
}

/// Live state of each squad operator (index 0..3).
#[derive(Debug, Clone)]
pub struct OperatorState {
    pub idx: usize,
    pub callsign: &'static str,
    pub color: Color,
    pub is_human: bool,
    pub field_kind: FieldUpgradeKind,
    // Kinematics & render interpolation
    pub pos: Vec3,
    pub prev_pos: Vec3,
    pub vel: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    // Vitals & economy
    pub hp: f32,
    pub max_hp: f32,
    pub armor: f32,
    pub max_armor: f32,
    pub stamina: f32,
    pub points: i32,
    pub kills: u32,
    pub headshots: u32,
    pub kill_streak: u32,
    pub kill_streak_timer: f32,
    pub headshot_streak: u32,
    pub grenades: u8,
    // Weapons & handling timers
    pub weapons: [WeaponSlot; 2],
    pub active_slot: usize,
    pub fire_cd: f32,
    pub reload_timer: f32,
    pub reload_duration: f32,
    pub reload_stage: ReloadStage,
    pub reload_mag_committed: bool,
    pub semi_trigger_latched: bool,
    pub equip_timer: f32,
    pub knife_cd: f32,
    pub melee_anim_timer: f32,
    pub inspect_timer: f32,
    pub switch_cd: f32,
    // Stance & locomotion
    pub is_grounded: bool,
    pub is_sprinting: bool,
    pub is_crouching: bool,
    pub is_sliding: bool,
    pub slide_timer: f32,
    pub slide_cd: f32,
    pub slide_dir: Vec3,
    // Downed / revive
    pub is_downed: bool,
    pub bleedout_timer: f32,
    pub revive_progress: f32,
    // Feedback & ballistics
    pub hurt_cd: f32,
    pub hurt_flash: f32,
    pub hit_flash: f32,
    pub last_damage_world_pos: Vec3,
    pub last_damage_timer: f32,
    pub recoil_pitch: f32,
    pub recoil_yaw: f32,
    pub spread_bloom: f32,
    pub current_spread_rad: f32,
    pub ads_blend: f32,
    pub bob_phase: f32,
    // Field upgrade & perks
    pub field_charge: f32,
    pub field_timer: f32,
    pub speed_cola: bool,
    pub double_tap: bool,
    pub stamin_up: bool,
    pub juggernog: bool,
    // Neural AI parity fields
    pub stuck_score: f32,
    pub last_action: SquadAction,
}

impl OperatorState {
    pub fn new(idx: usize, spawn: Vec3, is_human: bool) -> Self {
        let (callsign, color, field_kind) = match idx {
            0 => ("ALPHA", Color::srgb(0.22, 0.74, 0.97), FieldUpgradeKind::AetherShroud),
            1 => ("BRAVO", Color::srgb(0.20, 0.83, 0.60), FieldUpgradeKind::HealingAura),
            2 => ("CHARLIE", Color::srgb(0.96, 0.62, 0.04), FieldUpgradeKind::RingOfFire),
            _ => ("DELTA", Color::srgb(0.66, 0.33, 0.97), FieldUpgradeKind::EnergyMine),
        };
        Self {
            idx,
            callsign,
            color,
            is_human,
            field_kind,
            pos: spawn,
            prev_pos: spawn,
            vel: Vec3::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            hp: 150.0,
            max_hp: 150.0,
            armor: 100.0,
            max_armor: 150.0,
            stamina: 100.0,
            points: 500,
            kills: 0,
            headshots: 0,
            kill_streak: 0,
            kill_streak_timer: 0.0,
            headshot_streak: 0,
            grenades: 2,
            weapons: [WeaponSlot::new(WeaponId::M1911), WeaponSlot::new(WeaponId::M14)],
            active_slot: 0,
            fire_cd: 0.0,
            reload_timer: 0.0,
            reload_duration: 0.0,
            reload_stage: ReloadStage::None,
            reload_mag_committed: false,
            semi_trigger_latched: false,
            equip_timer: 0.0,
            knife_cd: 0.0,
            melee_anim_timer: 0.0,
            inspect_timer: 0.0,
            switch_cd: 0.0,
            is_grounded: true,
            is_sprinting: false,
            is_crouching: false,
            is_sliding: false,
            slide_timer: 0.0,
            slide_cd: 0.0,
            slide_dir: Vec3::NEG_Z,
            is_downed: false,
            bleedout_timer: 30.0,
            revive_progress: 0.0,
            hurt_cd: 9.0,
            hurt_flash: 0.0,
            hit_flash: 0.0,
            last_damage_world_pos: Vec3::ZERO,
            last_damage_timer: 0.0,
            recoil_pitch: 0.0,
            recoil_yaw: 0.0,
            spread_bloom: 0.0,
            current_spread_rad: 0.014,
            ads_blend: 0.0,
            bob_phase: 0.0,
            field_charge: 0.35,
            field_timer: 0.0,
            speed_cola: false,
            double_tap: false,
            stamin_up: false,
            juggernog: false,
            stuck_score: 0.0,
            last_action: SquadAction::default(),
        }
    }

    #[inline]
    pub fn cur_weapon(&self) -> &WeaponSlot {
        &self.weapons[self.active_slot]
    }

    #[inline]
    pub fn cur_weapon_mut(&mut self) -> &mut WeaponSlot {
        &mut self.weapons[self.active_slot]
    }

    /// Unified canonical eye height matching `ai/sensors.rs` & `gpu_trainer/env_cuda.py` 1:1
    /// (`0.55` downed / `0.82` sliding / `1.05` crouching / `1.65` standing).
    #[inline]
    pub fn stance_eye_height(&self) -> f32 {
        if self.is_downed {
            0.55
        } else if self.is_sliding {
            0.82
        } else if self.is_crouching {
            1.05
        } else {
            1.65
        }
    }

    #[inline]
    pub fn eye_pos(&self) -> Vec3 {
        self.pos + Vec3::Y * self.stance_eye_height()
    }

    #[inline]
    pub fn look_dir(&self) -> Vec3 {
        let p = (self.pitch + self.recoil_pitch).clamp(-1.42, 1.42);
        let y = self.yaw + self.recoil_yaw;
        let cp = p.cos();
        Vec3::new(-y.sin() * cp, p.sin(), -y.cos() * cp).normalize_or_zero()
    }
}

#[derive(Debug, Clone)]
pub struct RelayState {
    pub name: String,
    pub pos: Vec3,
    pub state: u8, // 0=locked, 1=ready, 2=active, 3=done
    pub progress: f32,
}

/// Core match progression & squad state (decoupled from `LazarusSquadBrain`).
#[derive(Resource)]
pub struct GameWorldState {
    pub mode: GameMode,
    pub paused: bool,
    pub cam_idx: usize, // 0..3 = operator POV, 4 = Overhead Cinematic Tac-Cam
    pub sim_speed: u32, // 1, 2, 4
    pub round: u32,
    pub round_to_spawn: u32,
    pub between_round_timer: f32,
    pub spawn_timer: f32,
    pub power_on: bool,
    pub mission_stage: u8, // 0=Power, 1=Relays, 2=Warden Boss, 3=Cleared
    pub relays: Vec<RelayState>,
    pub operators: Vec<OperatorState>,
    pub announcement: String,
    pub announcement_timer: f32,
    pub active_prompt_text: String,
    pub warden_spawned: bool,
    pub warden_hp_ratio: f32,
    pub warden_phase: u8,
    pub shockwave_incoming: f32,
    pub elapsed_match: f32,
    pub cursor_locked: bool,
    // Legacy HUD transition fields (retained cleanly until M4 ui/ replaces hud.rs)
    pub hitmarker_timer: f32,
    pub hitmarker_crit: bool,
    pub killfeed: Vec<(String, Color, f32)>,
}

impl GameWorldState {
    pub fn new() -> Self {
        Self {
            mode: GameMode::Title,
            paused: false,
            cam_idx: 0,
            sim_speed: 1,
            round: 1,
            round_to_spawn: 12,
            between_round_timer: 1.5,
            spawn_timer: 0.8,
            power_on: false,
            mission_stage: 0,
            relays: Vec::new(),
            operators: Vec::new(),
            announcement: String::new(),
            announcement_timer: 0.0,
            active_prompt_text: String::new(),
            warden_spawned: false,
            warden_hp_ratio: 0.0,
            warden_phase: 0,
            shockwave_incoming: 0.0,
            elapsed_match: 0.0,
            cursor_locked: false,
            hitmarker_timer: 0.0,
            hitmarker_crit: false,
            killfeed: Vec::new(),
        }
    }

    pub fn push_killfeed(&mut self, msg: impl Into<String>, col: Color) {
        self.killfeed.insert(0, (msg.into(), col, 5.0));
        if self.killfeed.len() > 4 {
            self.killfeed.truncate(4);
        }
    }

    pub fn announce(&mut self, msg: impl Into<String>, secs: f32) {
        self.announcement = msg.into();
        self.announcement_timer = secs;
    }

    pub fn active_op(&self) -> &OperatorState {
        let idx = if self.cam_idx < 4 { self.cam_idx } else { 0 };
        &self.operators[idx.min(self.operators.len().saturating_sub(1))]
    }

    pub fn reset_match(&mut self, mode: GameMode, map: &mut FacilityMap) {
        self.mode = mode;
        self.paused = false;
        self.cam_idx = 0;
        self.sim_speed = 1;
        self.round = 1;
        self.round_to_spawn = 12;
        self.between_round_timer = 1.2;
        self.spawn_timer = 0.6;
        self.power_on = false;
        self.mission_stage = 0;
        self.warden_spawned = false;
        self.warden_hp_ratio = 0.0;
        self.warden_phase = 0;
        self.shockwave_incoming = 0.0;
        self.elapsed_match = 0.0;
        self.hitmarker_timer = 0.0;
        self.hitmarker_crit = false;
        self.active_prompt_text.clear();
        self.killfeed.clear();

        for d in &mut map.door_open {
            *d = false;
        }
        self.relays = map
            .data
            .relays
            .iter()
            .map(|r| RelayState {
                name: r.name.clone(),
                pos: Vec3::new(r.x, r.y, r.z),
                state: 0,
                progress: 0.0,
            })
            .collect();

        let count = if matches!(mode, GameMode::PlaySolo | GameMode::Solo1Ai) {
            1
        } else {
            4
        };
        self.operators.clear();
        for i in 0..count {
            let sp = &map.data.squad_spawns[i % map.data.squad_spawns.len()];
            let is_human = (mode == GameMode::PlaySolo || mode == GameMode::Coop3Ai) && i == 0;
            self.operators.push(OperatorState::new(i, Vec3::new(sp.x, sp.y, sp.z), is_human));
        }

        match mode {
            GameMode::Coop3Ai => self.announce("CO-OP DEPLOYED // YOU ARE ALPHA - 3 NEURAL SQUADMATES ONLINE", 4.0),
            GameMode::Squad4Ai => self.announce("4-AI TARMAC SQUAD DEPLOYED // [1-4] POV | [5] TAC-CAM", 4.0),
            GameMode::PlaySolo => self.announce("SOLO DEPLOYMENT // FACILITY LAZARUS - ROUND 1", 3.5),
            GameMode::Solo1Ai => self.announce("SOLO 1-AI SLOW-RUN // ROUND 1", 2.5),
            GameMode::Title => {
                self.announcement.clear();
                self.announcement_timer = 0.0;
            }
        }
    }
}

/// Purely observational tactical intent label derived from live neural outputs & world context.
/// NEVER alters AI actions or policy math — strictly for HUD/spectator readability.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AiIntentTag {
    #[default]
    Patrol,
    Human,
    Engaging,
    Reloading,
    Reviving,
    Objective,
    Sliding,
    Sprinting,
    FieldSurge,
    Downed,
}

impl AiIntentTag {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Patrol => "PATROL",
            Self::Human => "HUMAN",
            Self::Engaging => "ENGAGING",
            Self::Reloading => "RELOAD",
            Self::Reviving => "REVIVING",
            Self::Objective => "OBJECTIVE",
            Self::Sliding => "SLIDE",
            Self::Sprinting => "SPRINT",
            Self::FieldSurge => "SURGE",
            Self::Downed => "DOWNED",
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct AiBotIntent {
    pub tag: AiIntentTag,
    pub active_floor: i32,
    pub nearest_threat_dist: f32,
    pub head_align_score: f32,
    pub threat_pressure: f32,
    pub is_firing: bool,
    pub is_ads: bool,
    pub is_sprinting: bool,
    pub is_reloading: bool,
    pub is_interacting: bool,
    pub is_reviving: bool,
    pub field_active: bool,
}

/// Read-only live neural telemetry populated by `NeuralAiPlugin` every 20 Hz tick.
/// Allows UI and Animation plugins to consume live TarMAC attention & intent without importing `crate::ai`.
#[derive(Resource, Debug, Clone)]
pub struct AiTelemetry {
    pub brain_label: String,
    pub generation: u32,
    pub active_ai_count: usize,
    pub attn_matrix: [[f32; 4]; 4],
    pub attn_top_partner: [usize; 4],
    pub bot_intent: [AiBotIntent; 4],
    pub last_inference_us: u32,
}

impl Default for AiTelemetry {
    fn default() -> Self {
        Self {
            brain_label: "GEN 550 v5 ADAPTABLE TarMAC".into(),
            generation: 550,
            active_ai_count: 0,
            attn_matrix: [[0.25; 4]; 4],
            attn_top_partner: [1, 0, 3, 2],
            bot_intent: [AiBotIntent::default(); 4],
            last_inference_us: 0,
        }
    }
}
