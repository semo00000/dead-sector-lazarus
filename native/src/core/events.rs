#![allow(dead_code)] // Shared M0-M4 event bus consumed across specialist plugins

use bevy::prelude::*;

use crate::core::components::ZombieKind;
use crate::core::state::{
    ExplosionKind, FieldUpgradeKind, FloorMaterialKind, GameMode, ImpactSurfaceKind, PerkKind,
    ReloadStage,
};
use crate::weapons::WeaponId;

/// Commands emitted by UI buttons, Pause menu, global hotkeys, or ProofCapture.
/// Handled exclusively by `core::lifecycle` so UI never directly mutates map/world entities.
#[derive(Event, Debug, Clone)]
pub enum UiCommandEvent {
    StartMode(GameMode),
    ResumeMatch,
    TogglePause,
    RestartMatch,
    ReturnToTitle,
    QuitGame,
    SetSimSpeed(u32),
    SetCameraIndex(usize),
    ToggleFlashlight,
    ToggleTarmacHud,
}

/// Broadcast by `core::lifecycle` whenever a match starts, restarts, or returns to Title.
#[derive(Event, Debug, Clone)]
pub struct MatchResetEvent {
    pub mode: GameMode,
}

/// Emitted whenever ANY operator (Human or AI) fires a weapon.
#[derive(Event, Debug, Clone)]
pub struct WeaponFireEvent {
    pub operator_idx: usize,
    pub weapon_id: WeaponId,
    pub pap_tier: u8,
    pub muzzle_origin: Vec3,
    pub aim_dir: Vec3,
    pub right_dir: Vec3,
    pub is_energy: bool,
    pub is_ads: bool,
    pub recoil_impulse: Vec2,
    pub is_observed_pov: bool,
}

/// Emitted per ballistic ray/pellet impact on world geometry or zombies.
#[derive(Event, Debug, Clone)]
pub struct BulletImpactEvent {
    pub operator_idx: usize,
    pub start_pos: Vec3,
    pub hit_pos: Vec3,
    pub hit_normal: Vec3,
    pub hit_zombie: Option<Entity>,
    pub is_headshot: bool,
    pub is_energy: bool,
    pub pap_tier: u8,
    pub surface: ImpactSurfaceKind,
}

/// Emitted when damage is applied to a zombie or the Lazarus Warden (drives hit-flinch & stagger).
#[derive(Event, Debug, Clone)]
pub struct DamageDealtEvent {
    pub attacker_idx: usize,
    pub target_entity: Entity,
    pub target_kind: ZombieKind,
    pub damage: f32,
    pub hit_pos: Vec3,
    pub hit_dir: Vec3,
    pub is_headshot: bool,
    pub is_melee: bool,
    pub is_explosive: bool,
    pub remaining_hp: f32,
}

/// Emitted when an operator lands a confirmed hit (drives reticle hitmarker & hit crunch SFX).
#[derive(Event, Debug, Clone)]
pub struct HitConfirmEvent {
    pub operator_idx: usize,
    pub is_headshot: bool,
    pub is_kill: bool,
    pub damage: f32,
}

/// Emitted on zombie/boss death (drives killfeed, streak chimes, and `ZombieDying` collapse).
#[derive(Event, Debug, Clone)]
pub struct KillEvent {
    pub killer_idx: usize,
    pub killer_callsign: &'static str,
    pub killer_color: Color,
    pub victim_entity: Entity,
    pub victim_kind: ZombieKind,
    pub weapon_id: WeaponId,
    pub is_headshot: bool,
    pub is_melee: bool,
    pub is_explosive: bool,
    pub hit_dir: Vec3,
    pub streak_count: u32,
    pub headshot_streak: u32,
}

/// Emitted whenever an operator takes damage (drives 360° SDF damage arc, aim-punch, CA, armor SFX).
#[derive(Event, Debug, Clone)]
pub struct PlayerDamagedEvent {
    pub operator_idx: usize,
    pub damage: f32,
    pub armor_absorbed: f32,
    pub armor_broke: bool,
    pub source_world_pos: Vec3,
    /// Precomputed camera-relative bearing in `[-PI, PI]` (`0=front`, `+PI/2=right`, `-PI/2=left`).
    pub relative_bearing_rad: f32,
    pub is_shockwave: bool,
    pub downed: bool,
}

/// Emitted on discrete weapon handling transitions (reloads, swaps, melee, inspect, grenades).
#[derive(Event, Debug, Clone)]
pub enum WeaponStateEvent {
    ReloadStarted {
        operator_idx: usize,
        weapon_id: WeaponId,
        duration: f32,
    },
    ReloadStageReached {
        operator_idx: usize,
        stage: ReloadStage,
    },
    ReloadCompleted {
        operator_idx: usize,
        weapon_id: WeaponId,
    },
    ReloadCancelled {
        operator_idx: usize,
    },
    WeaponSwitched {
        operator_idx: usize,
        from: WeaponId,
        to: WeaponId,
    },
    MeleeSlash {
        operator_idx: usize,
        hit: bool,
    },
    WeaponInspect {
        operator_idx: usize,
    },
    InspectCancelled {
        operator_idx: usize,
    },
    DryFire {
        operator_idx: usize,
    },
    GrenadeCookStart {
        operator_idx: usize,
    },
    GrenadeThrown {
        operator_idx: usize,
    },
}

/// Emitted on grounded footsteps, jumps, landings, slides, and slide-cancels.
#[derive(Event, Debug, Clone)]
pub enum MovementEvent {
    Footstep {
        operator_idx: usize,
        pos: Vec3,
        sprinting: bool,
        floor_kind: FloorMaterialKind,
    },
    Jump {
        operator_idx: usize,
        pos: Vec3,
    },
    Land {
        operator_idx: usize,
        pos: Vec3,
        impact_speed: f32,
    },
    SlideStart {
        operator_idx: usize,
        pos: Vec3,
    },
    SlideCancel {
        operator_idx: usize,
        pos: Vec3,
    },
}

#[derive(Debug, Clone)]
pub enum InteractionKind {
    PowerRestored,
    RelayStarted(usize),
    RelayCompleted(usize),
    DoorBreached(usize, String),
    PackAPunched { weapon: WeaponId, tier: u8 },
    PerkPurchased(PerkKind),
    WeaponPurchased(WeaponId),
    AmmoRefilled(WeaponId),
    TeammateRevived(usize),
}

#[derive(Event, Debug, Clone)]
pub struct InteractionEvent {
    pub operator_idx: usize,
    pub kind: InteractionKind,
    pub world_pos: Vec3,
    pub cost: i32,
}

#[derive(Event, Debug, Clone)]
pub struct FieldUpgradeEvent {
    pub operator_idx: usize,
    pub kind: FieldUpgradeKind,
    pub world_pos: Vec3,
}

#[derive(Event, Debug, Clone)]
pub struct GrenadeDetonateEvent {
    pub owner_idx: usize,
    pub world_pos: Vec3,
    pub radius: f32,
    pub kind: ExplosionKind,
}

#[derive(Event, Debug, Clone)]
pub struct ZombieAttackEvent {
    pub zombie_entity: Entity,
    pub kind: ZombieKind,
    pub target_op_idx: usize,
    pub world_pos: Vec3,
}

#[derive(Event, Debug, Clone)]
pub enum BossEvent {
    Spawned {
        entity: Entity,
        world_pos: Vec3,
    },
    PhaseChanged {
        entity: Entity,
        phase: u8,
    },
    ShockwaveTelegraph {
        entity: Entity,
        origin: Vec3,
    },
    ShockwaveEmitted {
        entity: Entity,
        origin: Vec3,
        max_radius: f32,
        speed: f32,
    },
    Defeated {
        world_pos: Vec3,
    },
}

#[derive(Event, Debug, Clone)]
pub struct RoundChangedEvent {
    pub round: u32,
    pub total_hostiles: u32,
}

/// Authoritative request consumed by `combat::waves` to spawn a zombie or Lazarus Warden.
#[derive(Event, Debug, Clone)]
pub struct SpawnZombieRequest {
    pub kind: ZombieKind,
    pub pos: Vec3,
    pub round: u32,
    pub squad_size: u32,
}
