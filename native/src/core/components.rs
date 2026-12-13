#![allow(dead_code)] // Shared M0-M4 marker components consumed across specialist plugins

use bevy::prelude::*;

use crate::weapons::WeaponId;

#[derive(Component)]
pub struct MainCamera;

#[derive(Component)]
pub struct FlashlightMount;

#[derive(Component)]
pub struct ViewmodelRoot;

#[derive(Component)]
pub struct ViewmodelMesh {
    pub weapon_id: WeaponId,
}

/// Child marker attached by `animation::viewmodel` at the active firearm barrel tip.
#[derive(Component)]
pub struct MuzzleSocket;

/// Child marker attached by `animation::viewmodel` at the active firearm ejection port.
#[derive(Component)]
pub struct EjectionPortSocket;

/// Marker tagged onto spawned weapon visuals (1P viewmodel & 3P hand-socket weapons)
/// so `RenderFxPlugin` automatically upgrades their material to Pack-a-Punch Aether Camo.
#[derive(Component, Debug, Clone, Copy)]
pub struct PaPWeaponTarget {
    pub pap_tier: u8,
}

#[derive(Component)]
pub struct MuzzleFlashLight {
    pub timer: f32,
}

#[derive(Component)]
pub struct OperatorBody {
    pub idx: usize,
}

#[derive(Component)]
pub struct OperatorIffMarker;

#[derive(Component)]
pub struct TitleHeroLight;

#[derive(Component)]
pub struct BlastDoorVisual {
    pub door_idx: usize,
    pub closed_y: f32,
}

#[derive(Component)]
pub struct RelayBeaconLight {
    pub relay_idx: usize,
}

#[derive(Component)]
pub struct PowerSwitchVisual;

#[derive(Component)]
pub struct PackAPunchVisual;

#[derive(Component)]
pub struct ReactorCoreVisual;

#[derive(Component)]
pub struct PerkMachineVisual {
    pub perk_id: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ZombieKind {
    Trooper,
    Sprinter,
    Brute,
    WardenBoss,
}

#[derive(Component)]
pub struct ZombieEntity {
    pub kind: ZombieKind,
    pub pos: Vec3,
    pub prev_pos: Vec3,
    pub vel: Vec3,
    pub yaw: f32,
    pub hp: f32,
    pub max_hp: f32,
    pub speed: f32,
    pub head_y: f32,
    pub radius: f32,
    pub alive: bool,
    pub attack_cd: f32,
    pub attack_telegraph: f32,
    pub flinch_timer: f32,
    pub flinch_headshot: bool,
    pub flinch_dir: Vec3,
    pub knockback_vel: Vec3,
    pub stagger_timer: f32,
    pub leg_slow_timer: f32,
    pub walk_phase: f32,
    pub boss_phase: u8,
    pub shockwave_cd: f32,
    pub shockwave_telegraph: f32,
}

/// Inserted when a zombie dies so `animation::zombie` plays a grounded death-collapse
/// before despawn, while AI sensors & hitboxes ignore the corpse immediately.
#[derive(Component, Debug, Clone)]
pub struct ZombieDying {
    pub timer: f32,
    pub max_time: f32,
    pub hit_dir: Vec3,
    pub is_headshot: bool,
}

#[derive(Component)]
pub struct TracerFx {
    pub timer: f32,
}

#[derive(Component)]
pub struct SparkFx {
    pub vel: Vec3,
    pub timer: f32,
}

#[derive(Component)]
pub struct ShockwaveRingFx {
    pub origin: Vec3,
    pub radius: f32,
    pub max_radius: f32,
    pub speed: f32,
    pub hit_mask: u8,
}
