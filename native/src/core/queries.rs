use bevy::prelude::*;

use crate::ai::sensors::{SensorPrompt, SensorPromptKind, SensorZombie};
use crate::core::components::ZombieKind;
use crate::core::state::{GameWorldState, OperatorState};
use crate::map::FacilityMap;
use crate::weapons::{get_weapon_spec, parse_weapon_id};

/// Canonical 1:1 world-space forward head lean (meters along zombie facing `+fwd`)
/// measured directly from Blender 5.3 animated bone bounds (`#77`).
#[inline]
pub fn zombie_head_forward_lean(kind: ZombieKind) -> f32 {
    match kind {
        ZombieKind::Trooper => 0.14,
        ZombieKind::Brute => 0.16,
        ZombieKind::Sprinter => 0.16,
        ZombieKind::WardenBoss => 0.10,
    }
}

/// Single authoritative world-space zombie head center shared across
/// `combat/weapons_sim.rs`, `ai/plugin.rs`, `ai/sensors.rs`, and `core/proof_capture.rs`
/// so animated meshes, 3-zone hitboxes, and AI head-alignment sensors agree 1:1.
#[inline]
pub fn zombie_head_world_pos(kind: ZombieKind, pos: Vec3, yaw: f32, head_y: f32) -> Vec3 {
    let fwd = Vec3::new(-yaw.sin(), 0.0, -yaw.cos());
    pos + fwd * zombie_head_forward_lean(kind) + Vec3::Y * head_y
}

/// Single authoritative source of truth for mission target routing, door/upgrade beacons,
/// and `[F]` interact prompt evaluation — shared cleanly between `ai::plugin` (Banks 5/6b/8)
/// and `combat::interact` with zero cross-specialist imports.

pub fn compute_mission_target(
    state: &GameWorldState,
    map: &FacilityMap,
    zombies: &[SensorZombie],
) -> Option<Vec3> {
    match state.mission_stage {
        0 => Some(Vec3::new(
            map.data.power_switch.x,
            map.data.power_switch.y,
            map.data.power_switch.z,
        )),
        1 => state
            .relays
            .iter()
            .find(|r| r.state == 2)
            .or_else(|| state.relays.iter().find(|r| r.state == 1))
            .map(|r| r.pos),
        2 => zombies.iter().find(|z| z.is_boss).map(|z| z.pos),
        _ => None,
    }
}

pub fn compute_door_target(op: &OperatorState, map: &FacilityMap) -> Option<Vec3> {
    let mut best: Option<(f32, Vec3)> = None;
    for (i, d) in map.data.doors.iter().enumerate() {
        if !map.door_open[i] {
            let p = Vec3::new(d.x, d.y, d.z);
            let dist = op.pos.distance(p);
            if best.map_or(true, |(bd, _)| dist < bd) {
                best = Some((dist, p));
            }
        }
    }
    best.map(|(_, p)| p)
}

pub fn compute_upgrade_target(
    op: &OperatorState,
    state: &GameWorldState,
    map: &FacilityMap,
) -> Option<Vec3> {
    let mut best: Option<(f32, Vec3)> = None;
    let mut consider = |p: Vec3| {
        let d = op.pos.distance(p);
        if best.map_or(true, |(bd, _)| d < bd) {
            best = Some((d, p));
        }
    };
    for (i, d) in map.data.doors.iter().enumerate() {
        if !map.door_open[i] && op.points >= d.cost {
            consider(Vec3::new(d.x, d.y, d.z));
        }
    }
    if state.power_on {
        if op.cur_weapon().pap_tier == 0 && op.points >= 5000 {
            consider(Vec3::new(
                map.data.pack_a_punch.x,
                map.data.pack_a_punch.y,
                map.data.pack_a_punch.z,
            ));
        }
        for pk in &map.data.perks {
            let owned = match pk.perk_id.as_str() {
                "juggernog" => op.juggernog,
                "speed_cola" => op.speed_cola,
                "double_tap" => op.double_tap,
                "stamin_up" => op.stamin_up,
                _ => true,
            };
            if !owned && op.points >= pk.cost {
                consider(Vec3::new(pk.x, pk.y, pk.z));
            }
        }
    }
    for wb in &map.data.wall_buys {
        let wid = parse_weapon_id(&wb.weapon_id);
        if op.points >= wb.cost
            && get_weapon_spec(wid).power_rating > op.cur_weapon().spec().power_rating
        {
            consider(Vec3::new(wb.x, wb.y, wb.z));
        }
    }
    best.map(|(_, p)| p)
}

pub fn evaluate_interact_prompt(
    op: &OperatorState,
    state: &GameWorldState,
    map: &FacilityMap,
) -> (SensorPrompt, String) {
    let pos = op.pos;
    for m in &state.operators {
        if m.idx != op.idx && m.is_downed && m.pos.distance(pos) <= 2.9 {
            return (
                SensorPrompt {
                    kind: SensorPromptKind::Revive,
                    can_afford: true,
                    cost: 0,
                    weapon_delta: 0.0,
                },
                format!(
                    "[F] HOLD TO REVIVE {} ({:.0}%)",
                    m.callsign,
                    m.revive_progress * 100.0
                ),
            );
        }
    }
    let ps = Vec3::new(
        map.data.power_switch.x,
        map.data.power_switch.y,
        map.data.power_switch.z,
    );
    if !state.power_on && pos.distance(ps) <= 3.1 {
        return (
            SensorPrompt {
                kind: SensorPromptKind::Power,
                can_afford: true,
                cost: 0,
                weapon_delta: 0.0,
            },
            "[F] RESTORE FACILITY GRID POWER".into(),
        );
    }
    if state.power_on {
        for r in &state.relays {
            if r.state == 1 && pos.distance(r.pos) <= 3.1 {
                return (
                    SensorPrompt {
                        kind: SensorPromptKind::Relay,
                        can_afford: true,
                        cost: 0,
                        weapon_delta: 0.0,
                    },
                    format!("[F] INITIATE {} OVERRIDE", r.name),
                );
            }
        }
    }
    for (i, d) in map.data.doors.iter().enumerate() {
        if !map.door_open[i] && pos.distance(Vec3::new(d.x, d.y, d.z)) <= 3.4 {
            return (
                SensorPrompt {
                    kind: SensorPromptKind::Door,
                    can_afford: op.points >= d.cost,
                    cost: d.cost,
                    weapon_delta: 0.0,
                },
                format!("[F] BREACH {} - ${}", d.name, d.cost),
            );
        }
    }
    let pap_p = Vec3::new(
        map.data.pack_a_punch.x,
        map.data.pack_a_punch.y,
        map.data.pack_a_punch.z,
    );
    if state.power_on && pos.distance(pap_p) <= 3.2 {
        let tier = op.cur_weapon().pap_tier;
        if tier < 3 {
            let cost = match tier {
                0 => 5000,
                1 => 12000,
                _ => 20000,
            };
            return (
                SensorPrompt {
                    kind: SensorPromptKind::Pap,
                    can_afford: op.points >= cost,
                    cost,
                    weapon_delta: 0.1,
                },
                format!("[F] PACK-A-PUNCH TIER {} - ${}", tier + 1, cost),
            );
        }
    }
    if state.power_on {
        for pk in &map.data.perks {
            if pos.distance(Vec3::new(pk.x, pk.y, pk.z)) <= 2.9 {
                let owned = match pk.perk_id.as_str() {
                    "juggernog" => op.juggernog,
                    "speed_cola" => op.speed_cola,
                    "double_tap" => op.double_tap,
                    "stamin_up" => op.stamin_up,
                    _ => false,
                };
                if !owned {
                    return (
                        SensorPrompt {
                            kind: SensorPromptKind::Perk,
                            can_afford: op.points >= pk.cost,
                            cost: pk.cost,
                            weapon_delta: 0.0,
                        },
                        format!("[F] BUY {} - ${}", pk.name, pk.cost),
                    );
                }
            }
        }
    }
    for wb in &map.data.wall_buys {
        if pos.distance(Vec3::new(wb.x, wb.y, wb.z)) <= 2.9 {
            let wid = parse_weapon_id(&wb.weapon_id);
            let spec = get_weapon_spec(wid);
            let cur_pow = op.cur_weapon().spec().power_rating * 0.7
                + op.cur_weapon().pap_tier as f32 * 0.1;
            let new_pow = spec.power_rating * 0.7;
            let is_ammo = op.cur_weapon().id == wid;
            let cost = if is_ammo { wb.cost / 2 } else { wb.cost };
            return (
                SensorPrompt {
                    kind: if is_ammo {
                        SensorPromptKind::AmmoRefill
                    } else {
                        SensorPromptKind::WallbuyGun
                    },
                    can_afford: op.points >= cost,
                    cost,
                    weapon_delta: if is_ammo {
                        0.0
                    } else {
                        (new_pow - cur_pow).clamp(-1.0, 1.0)
                    },
                },
                format!("[F] {} - ${}", spec.name, cost),
            );
        }
    }
    (SensorPrompt::default(), String::new())
}
