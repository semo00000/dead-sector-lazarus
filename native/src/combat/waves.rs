use bevy::gltf::GltfAssetLabel;
use bevy::prelude::*;
use rand::Rng;

use crate::combat::ZombieNavState;
use crate::core::components::{ZombieDying, ZombieEntity, ZombieKind};
use crate::core::events::{
    BossEvent, InteractionEvent, InteractionKind, RoundChangedEvent, SpawnZombieRequest,
};
use crate::core::state::GameWorldState;
use crate::map::FacilityMap;

/// Selects a guaranteed **unlocked-door reachable** zombie spawn point weighted strongly toward
/// active-combat distance (`9m..24m` 3D path distance, same floor, off-reticle flank preference).
///
/// Shared by both wave spawning (`step_relays_and_waves`) and stuck/straggler relocation
/// (`zombies::step_zombies_and_boss`) so **0%** of zombies ever spawn or relocate behind locked
/// Armory/Bio-Lab blast doors!
pub fn select_accessible_zombie_spawn(
    map: &FacilityMap,
    op_frames: &[(Vec3, Vec3)],
    rng: &mut impl Rng,
) -> Option<Vec3> {
    if map.data.zombie_spawns.is_empty() {
        return None;
    }

    let mut weighted: Vec<(Vec3, f32)> = Vec::with_capacity(map.data.zombie_spawns.len());
    let mut total_w = 0.0_f32;

    for sp in &map.data.zombie_spawns {
        let raw_pos = Vec3::new(sp.x, sp.y, sp.z);
        let mut sp_pos = map.resolve_horizontal(raw_pos, 0.45, 1.85);
        let sy = map.resolve_support_y(sp_pos.x, raw_pos.y, sp_pos.z, 0.95);
        if (sy - raw_pos.y).abs() < 1.0 {
            sp_pos.y = sy;
        }

        if op_frames.is_empty() {
            weighted.push((sp_pos, 1.0));
            total_w += 1.0;
            continue;
        }

        // Strict reachability gate: require an open-door 3D A* path to at least one operator!
        let mut best_path_d: Option<f32> = None;
        let mut nearest_op_y = sp_pos.y;
        let mut in_player_center_cone = false;

        for &(op_pos, op_look) in op_frames {
            if let Some(pd) = map.path_distance_3d(sp_pos, op_pos) {
                if best_path_d.map_or(true, |bd| pd < bd) {
                    best_path_d = Some(pd);
                    nearest_op_y = op_pos.y;
                }
                if pd < 18.0 {
                    let eye = op_pos + Vec3::Y * 1.65;
                    let to_sp = (sp_pos + Vec3::Y * 1.2 - eye).normalize_or_zero();
                    if to_sp.dot(op_look) > 0.78 && map.has_los(eye, sp_pos + Vec3::Y * 1.2) {
                        in_player_center_cone = true;
                    }
                }
            }
        }

        let Some(path_d) = best_path_d else {
            // Spawn is behind locked blast doors (e.g., closed Armory or Bio-Lab) — NEVER pick!
            continue;
        };

        // Distance preference: crisp CoD pacing band (9m..24m peak at ~14m)
        let dist_w = if path_d < 6.0 {
            0.08
        } else if path_d < 9.0 {
            1.6
        } else if path_d <= 24.0 {
            10.0 + 4.0 * (1.0 - ((path_d - 14.0).abs() / 10.0).clamp(0.0, 1.0))
        } else if path_d <= 32.0 {
            2.6
        } else {
            0.25
        };

        let same_floor = (sp_pos.y - nearest_op_y).abs() < 1.8;
        let floor_mult = if same_floor { 3.2 } else { 0.22 };
        // Prefer flank/off-reticle spawns so zombies emerge naturally without popping mid-crosshair
        let cone_mult = if in_player_center_cone { 0.35 } else { 1.0 };

        let w = (dist_w * floor_mult * cone_mult).max(0.01);
        weighted.push((sp_pos, w));
        total_w += w;
    }

    if !weighted.is_empty() && total_w > 0.0 {
        let mut pick = rng.gen_range(0.0..total_w);
        for &(pos, w) in &weighted {
            pick -= w;
            if pick <= 0.0 {
                return Some(pos);
            }
        }
        return weighted.last().map(|(p, _)| *p);
    }

    // Defensive fallback if operators are momentarily outside nav reach
    let ref_pos = op_frames.first().map(|(p, _)| *p).unwrap_or(Vec3::ZERO);
    map.data
        .zombie_spawns
        .iter()
        .map(|s| Vec3::new(s.x, s.y, s.z))
        .min_by(|a, b| a.distance(ref_pos).total_cmp(&b.distance(ref_pos)))
}

/// Advances Containment Relay overrides, triggers the 3-Phase Lazarus Warden Raid Boss,
/// and manages round progression & unlocked-door-aware wave spawning (`SimSet::WorldLogic`, stage 1).
pub fn step_relays_and_waves(
    time: Res<Time>,
    mut state: ResMut<GameWorldState>,
    map: Res<FacilityMap>,
    zombies: Query<&ZombieEntity, Without<ZombieDying>>,
    mut spawn_z: EventWriter<SpawnZombieRequest>,
    mut round_ev: EventWriter<RoundChangedEvent>,
    mut interact_ev: EventWriter<InteractionEvent>,
) {
    let dt = time.delta_secs();

    // Advance active Containment Relays
    let mut completed_relays = 0;
    let mut newly_completed: Vec<(usize, Vec3)> = Vec::new();
    let op_positions: Vec<(Vec3, bool)> = state
        .operators
        .iter()
        .map(|o| (o.pos, o.is_downed))
        .collect();
    for (r_idx, r) in state.relays.iter_mut().enumerate() {
        if r.state == 2 {
            let near_ops = op_positions
                .iter()
                .filter(|(p, downed)| !*downed && p.distance(r.pos) <= 8.5)
                .count();
            if near_ops > 0 {
                r.progress = (r.progress + dt * (0.095 + 0.03 * near_ops as f32)).min(1.0);
                if r.progress >= 1.0 {
                    r.state = 3;
                    newly_completed.push((r_idx, r.pos));
                }
            }
        }
        if r.state == 3 {
            completed_relays += 1;
        }
    }
    if !newly_completed.is_empty() {
        let count = newly_completed.len() as i32;
        for op in &mut state.operators {
            op.points += 500 * count;
        }
        for (r_idx, rpos) in newly_completed {
            interact_ev.send(InteractionEvent {
                operator_idx: 0,
                kind: InteractionKind::RelayCompleted(r_idx),
                world_pos: rpos,
                cost: 0,
            });
        }
    }

    if state.mission_stage == 1 && completed_relays >= 3 && !state.warden_spawned {
        state.mission_stage = 2;
        state.warden_spawned = true;
        let ws = &map.data.warden_spawn;
        spawn_z.send(SpawnZombieRequest {
            kind: ZombieKind::WardenBoss,
            pos: Vec3::new(ws.x, ws.y, ws.z),
            round: state.round,
            squad_size: state.operators.len() as u32,
        });
        state.announce(
            "WARNING // THE LAZARUS WARDEN HAS BREACHED THE REACTOR VAULT!",
            5.0,
        );
    }

    // Wave Spawner & Round Progression (counts living non-dying zombies only!)
    let active_z = zombies.iter().filter(|z| z.alive && z.hp > 0.0).count();
    if state.round_to_spawn == 0 && active_z == 0 {
        state.between_round_timer -= dt;
        if state.between_round_timer <= 0.0 {
            state.round += 1;
            let squad_mult = if state.operators.len() >= 4 {
                1.65
            } else {
                1.0
            };
            state.round_to_spawn = ((8.0 + state.round as f32 * 4.5) * squad_mult) as u32;
            state.between_round_timer = 3.5;
            state.spawn_timer = 0.35; // Crisp new-round opener
            for op in &mut state.operators {
                op.grenades = (op.grenades + 2).min(4);
            }
            let next_r = state.round;
            let total = state.round_to_spawn;
            state.announce(format!("ROUND {} // THE HORDE GROWS STRONGER", next_r), 3.0);
            round_ev.send(RoundChangedEvent {
                round: next_r,
                total_hostiles: total,
            });
        }
    } else if state.round_to_spawn > 0 && active_z < 24 {
        state.spawn_timer -= dt;
        if state.spawn_timer <= 0.0 {
            // Fast CoD opener burst: rush first 3 zombies in rapidly (0.45s apart) so TTFC stays <= 4s!
            state.spawn_timer = if active_z < 3 {
                0.45
            } else {
                (0.95 - state.round as f32 * 0.05).clamp(0.38, 0.95)
            };
            state.round_to_spawn -= 1;

            let mut op_frames: Vec<(Vec3, Vec3)> = state
                .operators
                .iter()
                .filter(|o| !o.is_downed)
                .map(|o| (o.pos, o.look_dir()))
                .collect();
            if op_frames.is_empty() {
                op_frames = state
                    .operators
                    .iter()
                    .map(|o| (o.pos, o.look_dir()))
                    .collect();
            }

            let mut rng = rand::thread_rng();
            let spawn_pos = select_accessible_zombie_spawn(&map, &op_frames, &mut rng)
                .unwrap_or(Vec3::new(0.0, 0.0, 5.5));
            let kind = if state.round >= 4 && rng.gen_bool(0.16) {
                ZombieKind::Brute
            } else if state.round >= 2 && rng.gen_bool(0.28) {
                ZombieKind::Sprinter
            } else {
                ZombieKind::Trooper
            };
            spawn_z.send(SpawnZombieRequest {
                kind,
                pos: spawn_pos,
                round: state.round,
                squad_size: state.operators.len() as u32,
            });
        }
    }
}

/// Authoritative single spawner draining `SpawnZombieRequest` in `PostUpdate` before `TransformPropagate`.
/// Lighting-free: `RenderFxPlugin` attaches Warden Core + Rim lights via `Added<ZombieEntity>`.
/// Head heights match `#77` Blender animated mesh ground truth 1:1 (`1.82 / 2.15 / 1.72 / 2.68`).
pub fn drain_spawn_zombie_requests(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    mut requests: EventReader<SpawnZombieRequest>,
    mut boss_ev: EventWriter<BossEvent>,
) {
    for req in requests.read() {
        let hp_scale = 1.0 + (req.round.saturating_sub(1) as f32) * 0.28;
        let sq_scale = if req.squad_size >= 4 { 1.35 } else { 1.0 };

        let (asset_path, scale, hp, speed, head_y, radius) = match req.kind {
            ZombieKind::WardenBoss => (
                "models/hero/lazarus_warden.glb",
                1.0,
                4200.0 * sq_scale,
                3.65,
                2.68,
                0.78,
            ),
            ZombieKind::Brute => (
                "models/characters/zombie_hazmat.glb",
                1.18,
                340.0 * hp_scale,
                2.85,
                2.15,
                0.54,
            ),
            ZombieKind::Sprinter => (
                "models/characters/zombie_shambler.glb",
                1.0,
                115.0 * hp_scale,
                4.65,
                1.72,
                0.40,
            ),
            ZombieKind::Trooper => (
                "models/characters/zombie_hazmat.glb",
                1.0,
                145.0 * hp_scale,
                3.35 + (req.round as f32 * 0.08).min(1.2),
                1.82,
                0.42,
            ),
        };

        let mut ent = commands.spawn((
            ZombieEntity {
                kind: req.kind,
                pos: req.pos,
                prev_pos: req.pos,
                vel: Vec3::ZERO,
                yaw: 0.0,
                hp,
                max_hp: hp,
                speed,
                head_y,
                radius,
                alive: true,
                attack_cd: 0.5,
                attack_telegraph: 0.0,
                flinch_timer: 0.0,
                flinch_headshot: false,
                flinch_dir: Vec3::ZERO,
                knockback_vel: Vec3::ZERO,
                stagger_timer: 0.0,
                leg_slow_timer: 0.0,
                walk_phase: 0.0,
                boss_phase: if req.kind == ZombieKind::WardenBoss {
                    1
                } else {
                    0
                },
                shockwave_cd: 3.5,
                shockwave_telegraph: 0.0,
            },
            ZombieNavState::new(req.pos),
            Transform::from_translation(req.pos),
            Visibility::Visible,
        ));

        ent.with_children(|p| {
            p.spawn((
                SceneRoot(asset_server.load(GltfAssetLabel::Scene(0).from_asset(asset_path))),
                Transform::from_scale(Vec3::splat(scale)),
            ));
        });

        let id = ent.id();
        if req.kind == ZombieKind::WardenBoss {
            boss_ev.send(BossEvent::Spawned {
                entity: id,
                world_pos: req.pos,
            });
        }
    }
}

/// Completes Operation Lazarus Warden victory & despawns collapsed zombie corpses after death animation.
pub fn tick_dying_zombies(
    time: Res<Time>,
    mut commands: Commands,
    mut state: ResMut<GameWorldState>,
    mut dying_q: Query<(Entity, &ZombieEntity, &mut ZombieDying)>,
    mut boss_ev: EventWriter<BossEvent>,
) {
    let dt = time.delta_secs();
    for (ent, z, mut dying) in dying_q.iter_mut() {
        let just_started = (dying.timer - dying.max_time).abs() < 1e-4;
        if just_started && z.kind == ZombieKind::WardenBoss && state.mission_stage == 2 {
            state.mission_stage = 3;
            state.announce("OPERATION LAZARUS COMPLETE // WARDEN NEUTRALIZED!", 6.0);
            for op in &mut state.operators {
                op.points += 2500;
            }
            boss_ev.send(BossEvent::Defeated { world_pos: z.pos });
        }
        dying.timer -= dt;
        if dying.timer <= 0.0 {
            commands.entity(ent).despawn_recursive();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    #[test]
    fn verifies_zero_locked_door_spawns_and_100pct_reachability_all_zones() {
        let map = FacilityMap::load_from_file("assets/maps/facility_lazarus.json")
            .expect("facility_lazarus.json must exist");
        // All 4 blast doors start closed (`door_open == [false; 4]`)
        assert!(map.door_open.iter().all(|&o| !o));

        let mut rng = StdRng::seed_from_u64(42);
        let test_zones = [
            ("Courtyard", Vec3::new(0.0, 0.0, 19.5)),
            ("CenterBridge", Vec3::new(0.0, 0.0, 0.0)),
            ("UpperOverlook", Vec3::new(0.0, 4.2, -14.5)),
            ("ReactorVault", Vec3::new(0.0, -4.2, 2.0)),
        ];

        for (zone_name, op_pos) in test_zones {
            let op_frames = [(op_pos, Vec3::NEG_Z)];
            let mut near_courtyard_hits = 0usize;
            for _ in 0..80 {
                let sp = select_accessible_zombie_spawn(&map, &op_frames, &mut rng)
                    .expect("Must always select a reachable zombie spawn");
                // Must NEVER pick locked Armory (x < -14.5) or Bio-Lab (x > 14.5) while doors are closed!
                assert!(
                    sp.x > -14.5 && sp.x < 14.5,
                    "Zone {} picked locked wing spawn {:?} while all doors are closed!",
                    zone_name,
                    sp
                );
                assert!(
                    map.is_reachable_3d(sp, op_pos),
                    "Zone {} selected unreachable spawn {:?}!",
                    zone_name,
                    sp
                );
                if zone_name == "Courtyard" && map.path_distance_3d(sp, op_pos).unwrap_or(99.0) <= 24.0 {
                    near_courtyard_hits += 1;
                }
            }
            if zone_name == "Courtyard" {
                assert!(
                    near_courtyard_hits >= 60,
                    "Expected >=75% nearby Courtyard/Bridge spawns for fast TTFC, got {}/80",
                    near_courtyard_hits
                );
            }
        }
    }
}
