use bevy::prelude::*;
use std::time::Instant;

use crate::ai::sensors::{
    extract_adaptable_3d_sensors, SensorOperator, SensorRelay, SensorTeammate, SensorZombie,
};
use crate::ai::tarmac::{LazarusSquadBrain, SquadAction, NN_INPUT_SIZE};
use crate::core::assets::resolve_assets_dir;
use crate::core::components::{ZombieDying, ZombieEntity, ZombieKind};
use crate::core::events::MatchResetEvent;
use crate::core::queries::{
    compute_door_target, compute_mission_target, compute_upgrade_target, evaluate_interact_prompt,
    zombie_head_world_pos,
};
use crate::core::state::{
    AiBotIntent, AiIntentTag, AiTelemetry, GameMode, GameWorldState, OperatorState,
    AI_TICK_DIVISOR,
};
use crate::core::{FrameSet, SimSet, StartupSet};
use crate::map::FacilityMap;
use crate::weapons::{get_weapon_spec, parse_weapon_id};

/// Owns the loaded pure-Rust `GEN 550 v5 ADAPTABLE TarMAC` brain and its exact 3:1 integer tick divider.
#[derive(Resource)]
pub struct NeuralAiBrain {
    pub brain: LazarusSquadBrain,
    pub fixed_tick: u32,
}

pub struct NeuralAiPlugin;

impl Plugin for NeuralAiPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, init_neural_brain.in_set(StartupSet::AttachSubsystems))
            .add_systems(FixedUpdate, step_neural_ai_decisions.in_set(SimSet::AiDecision))
            // Unconditional Update listener prevents >120Hz cross-schedule event drops on MatchResetEvent
            .add_systems(
                Update,
                reset_neural_memory_on_match_reset.after(FrameSet::Lifecycle),
            );
    }
}

fn init_neural_brain(mut commands: Commands, mut telemetry: ResMut<AiTelemetry>) {
    let assets_dir = resolve_assets_dir();
    let brain = LazarusSquadBrain::load_best_available(&assets_dir);
    info!(
        "Loaded Project Lazarus neural brain: {} (Gen {})",
        brain.label, brain.generation
    );
    telemetry.brain_label = brain.label.clone();
    telemetry.generation = brain.generation;
    commands.insert_resource(NeuralAiBrain {
        brain,
        fixed_tick: 0,
    });
}

fn reset_neural_memory_on_match_reset(
    mut reset_ev: EventReader<MatchResetEvent>,
    mut ai_brain: ResMut<NeuralAiBrain>,
    mut telemetry: ResMut<AiTelemetry>,
) {
    for ev in reset_ev.read() {
        ai_brain.brain.reset_memory();
        ai_brain.fixed_tick = 0;
        telemetry.attn_matrix = [[0.25; 4]; 4];
        telemetry.attn_top_partner = [1, 0, 3, 2];
        telemetry.bot_intent = [AiBotIntent::default(); 4];
        telemetry.last_inference_us = 0;
        telemetry.active_ai_count = match ev.mode {
            GameMode::Squad4Ai => 4,
            GameMode::Coop3Ai => 3,
            GameMode::Solo1Ai => 1,
            GameMode::Title | GameMode::PlaySolo => 0,
        };
    }
}

#[inline]
fn floor_from_y(y: f32) -> i32 {
    if y > 2.2 {
        1
    } else if y < -2.2 {
        -1
    } else {
        0
    }
}

/// Returns the highest-attention non-self squad partner index `0..4` for operator `agent_idx`.
#[inline]
fn strongest_tarmac_partner(attn_row: &[f32; 4], agent_idx: usize) -> usize {
    let mut best_partner = (agent_idx + 1) % 4;
    let mut best_w = -1.0_f32;
    for c in 0..4 {
        if c != agent_idx && attn_row[c] > best_w {
            best_w = attn_row[c];
            best_partner = c;
        }
    }
    best_partner
}

/// Purely observational tactical intent classification derived from live neural outputs & world state.
/// NEVER modifies `SquadAction` or policy math — strictly for HUD/spectator readability.
#[inline]
fn classify_ai_intent(
    op: &OperatorState,
    act: &SquadAction,
    head_align: f32,
    has_prompt: bool,
    holding_relay: bool,
    is_reviving: bool,
    sprinting_now: bool,
) -> AiIntentTag {
    if op.is_human {
        AiIntentTag::Human
    } else if op.is_downed {
        AiIntentTag::Downed
    } else if is_reviving {
        AiIntentTag::Reviving
    } else if op.field_timer > 0.0 {
        AiIntentTag::FieldSurge
    } else if op.reload_timer > 0.0 {
        AiIntentTag::Reloading
    } else if act.fire || head_align > 0.55 {
        AiIntentTag::Engaging
    } else if (act.interact && has_prompt) || holding_relay {
        AiIntentTag::Objective
    } else if op.is_sliding {
        AiIntentTag::Sliding
    } else if sprinting_now {
        AiIntentTag::Sprinting
    } else {
        AiIntentTag::Patrol
    }
}

/// Returns the nearest reachable approach face (`±(thickness/2 + 1.10m)` clear of the closed door
/// collider) for a closed blast door that this operator can CURRENTLY afford (`points >= cost`).
/// Returns `None` when no closed door is affordable (`out[105] = 1.0`, matching `train_multimap_v5.py:569`),
/// preventing broke bots from nose-pressing unaffordable locked bulkheads.
fn compute_affordable_door_beacon(op: &OperatorState, map: &FacilityMap) -> Option<Vec3> {
    let mut best: Option<(f32, Vec3)> = None;
    for (i, d) in map.data.doors.iter().enumerate() {
        if map.door_open[i] || op.points < d.cost {
            continue;
        }
        let normal = if d.w <= d.d { Vec3::X } else { Vec3::Z };
        let center = Vec3::new(d.x, d.y, d.z);
        let offset = (d.w.min(d.d) * 0.5) + 1.10;
        for sign in [-1.0_f32, 1.0_f32] {
            let approach = center + normal * (sign * offset);
            if let Some(path_d) = map.path_distance_3d(op.pos, approach) {
                if best.map_or(true, |(bd, _)| path_d < bd) {
                    best = Some((path_d, approach));
                }
            }
        }
    }
    best.map(|(_, p)| p)
}

/// Resolves the nearest REACHABLE affordable upgrade target (breachable door approach face,
/// Pack-a-Punch, unowned perk, or stronger wall-buy) by 3D walkable A* path distance so bots never
/// steer into solid partition walls toward stations locked inside closed wing rooms.
fn compute_reachable_upgrade_beacon(
    op: &OperatorState,
    state: &GameWorldState,
    map: &FacilityMap,
    affordable_door: Option<Vec3>,
) -> Option<Vec3> {
    let mut best: Option<(f32, Vec3)> = None;
    let mut consider = |p: Vec3| {
        if let Some(path_d) = map.path_distance_3d(op.pos, p) {
            if best.map_or(true, |(bd, _)| path_d < bd) {
                best = Some((path_d, p));
            }
        }
    };
    if let Some(dp) = affordable_door {
        consider(dp);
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

/// Ensures the per-operator mission beacon (`Bank 8 out[150..153]` + `out[119]`) prefers an
/// open, walkable objective when Stage-1 relays include rooms behind still-locked blast doors.
fn resolve_reachable_mission_target(
    op: &OperatorState,
    state: &GameWorldState,
    map: &FacilityMap,
    base_target: Option<Vec3>,
    affordable_door: Option<Vec3>,
) -> Option<Vec3> {
    let mt = base_target?;
    if map.is_reachable_3d(op.pos, mt) {
        return Some(mt);
    }
    if state.mission_stage == 1 {
        if let Some(r) = state
            .relays
            .iter()
            .find(|r| r.state == 2 && map.is_reachable_3d(op.pos, r.pos))
            .or_else(|| {
                state
                    .relays
                    .iter()
                    .find(|r| r.state == 1 && map.is_reachable_3d(op.pos, r.pos))
            })
        {
            return Some(r.pos);
        }
    }
    affordable_door.or(Some(mt))
}

/// Runs pure-neural 4x4 TarMAC inference at exact 20 Hz (`fixed_tick % 3 == 0` at 60 Hz `FixedUpdate`).
/// - `PlaySolo`: skips inference (zero CPU overhead) while still keeping Alpha telemetry fresh.
/// - `Solo1Ai`: runs full neural TarMAC for Alpha in single-operator AI verification runs.
/// - `Coop3Ai`: encodes Human Alpha in slot 0 for real 4x4 squad attention comms while discarding `acts[0]`.
/// - `Squad4Ai`: applies all 4 neural action heads cleanly with zero scripted overrides.
fn step_neural_ai_decisions(
    mut state: ResMut<GameWorldState>,
    map: Res<FacilityMap>,
    mut ai_brain: ResMut<NeuralAiBrain>,
    mut telemetry: ResMut<AiTelemetry>,
    zombies: Query<&ZombieEntity, Without<ZombieDying>>,
) {
    let op_count = state.operators.len();
    if op_count == 0 {
        return;
    }

    let run_tick = ai_brain.fixed_tick % AI_TICK_DIVISOR == 0;
    ai_brain.fixed_tick = ai_brain.fixed_tick.wrapping_add(1);
    if !run_tick {
        return;
    }

    // Build active living zombie snapshot (strictly excluding dying/collapsing corpses!)
    let mut z_snaps: Vec<SensorZombie> = Vec::with_capacity(32);
    let mut warden_hp = 0.0_f32;
    let mut warden_ph = 0u8;
    for z in zombies.iter() {
        if !z.alive || z.hp <= 0.0 {
            continue;
        }
        z_snaps.push(SensorZombie {
            pos: z.pos,
            vel: z.vel,
            head_pos: zombie_head_world_pos(z.kind, z.pos, z.yaw, z.head_y),
            head_y: z.head_y,
            body_radius: z.radius,
            speed: z.speed,
            hp_ratio: (z.hp / z.max_hp.max(1.0)).clamp(0.0, 1.0),
            is_boss: z.kind == ZombieKind::WardenBoss,
        });
        if z.kind == ZombieKind::WardenBoss {
            warden_hp = (z.hp / z.max_hp.max(1.0)).clamp(0.0, 1.0);
            warden_ph = z.boss_phase;
        }
    }
    state.warden_hp_ratio = warden_hp;
    state.warden_phase = warden_ph;

    // Skip neural forward pass only when zero AI operators are active (e.g. Human PlaySolo)
    // while allowing 1-AI Solo runs (`PlaySolo` with `!operators[0].is_human`) to run full TarMAC!
    if state.operators.iter().all(|o| o.is_human) {
        telemetry.active_ai_count = 0;
        telemetry.last_inference_us = 0;
        telemetry.attn_matrix = [[0.25; 4]; 4];
        telemetry.attn_top_partner = [1, 0, 3, 2];
        telemetry.bot_intent = [AiBotIntent::default(); 4];
        if let Some(op) = state.operators.first() {
            let act = op.last_action;
            let nearest_d = z_snaps
                .iter()
                .map(|z| z.pos.distance(op.pos))
                .fold(99.0_f32, f32::min);
            let close_same_floor = z_snaps
                .iter()
                .filter(|z| {
                    let dy = (z.pos.y - op.pos.y).abs();
                    let dx = z.pos.x - op.pos.x;
                    let dz = z.pos.z - op.pos.z;
                    dy < 2.6 && dx * dx + dz * dz <= 16.0
                })
                .count() as f32;
            telemetry.bot_intent[0] = AiBotIntent {
                tag: AiIntentTag::Human,
                active_floor: floor_from_y(op.pos.y),
                nearest_threat_dist: nearest_d,
                head_align_score: 0.0,
                threat_pressure: (close_same_floor / 6.0).clamp(0.0, 1.0),
                is_firing: act.fire,
                is_ads: act.ads,
                is_sprinting: op.is_sprinting,
                is_reloading: op.reload_timer > 0.0,
                is_interacting: act.interact,
                is_reviving: false,
                field_active: op.field_timer > 0.0,
            };
        }
        return;
    }

    let mut obs_batch = [[0.0_f32; NN_INPUT_SIZE]; 4];
    let relay_snaps: [SensorRelay; 3] = std::array::from_fn(|r| {
        state.relays.get(r).map_or(
            SensorRelay {
                pos: Vec3::ZERO,
                state: 0,
                progress: 0.0,
            },
            |rs| SensorRelay {
                pos: rs.pos,
                state: rs.state,
                progress: rs.progress,
            },
        )
    });
    let mission_target = compute_mission_target(&state, &map, &z_snaps);

    for i in 0..4 {
        let op_ref = &state.operators[i.min(op_count - 1)];
        let mut mates = [SensorTeammate {
            pos: op_ref.pos,
            hp_ratio: 1.0,
            points: 500,
            field_charge: 0.5,
            field_active: false,
            is_downed: false,
            is_reloading: false,
            bleedout_ratio: 1.0,
            threat_pressure: 0.0,
        }; 3];
        let mut m_slot = 0;
        for j in 0..op_count {
            if j == i || m_slot >= 3 {
                continue;
            }
            let m = &state.operators[j];
            // Exact 1:1 parity with train_multimap_v5.py `close_cnt`: same floor (< 2.6m) & horiz <= 4.0m
            let near_z = z_snaps
                .iter()
                .filter(|z| {
                    let dy = (z.pos.y - m.pos.y).abs();
                    let dx = z.pos.x - m.pos.x;
                    let dz = z.pos.z - m.pos.z;
                    dy < 2.6 && dx * dx + dz * dz <= 16.0
                })
                .count() as f32;
            mates[m_slot] = SensorTeammate {
                pos: m.pos,
                hp_ratio: m.hp / m.max_hp.max(1.0),
                points: m.points,
                field_charge: m.field_charge,
                field_active: m.field_timer > 0.0,
                is_downed: m.is_downed,
                is_reloading: m.reload_timer > 0.0,
                bleedout_ratio: (m.bleedout_timer / 30.0).clamp(0.0, 1.0),
                threat_pressure: (near_z / 4.0).clamp(0.0, 1.0),
            };
            m_slot += 1;
        }

        let (prompt, _) = evaluate_interact_prompt(op_ref, &state, &map);
        let door_tgt = if compute_door_target(op_ref, &map).is_some() {
            compute_affordable_door_beacon(op_ref, &map)
        } else {
            None
        };
        let upgrade_tgt = if compute_upgrade_target(op_ref, &state, &map).is_some() {
            compute_reachable_upgrade_beacon(op_ref, &state, &map, door_tgt)
        } else {
            None
        };
        let op_mission_target =
            resolve_reachable_mission_target(op_ref, &state, &map, mission_target, door_tgt);
        let alt_idx = 1 - op_ref.active_slot;
        let alt_has_ammo =
            op_ref.weapons[alt_idx].mag_ammo + op_ref.weapons[alt_idx].reserve_ammo > 0;
        let owned_perks = (op_ref.juggernog as u8)
            + (op_ref.speed_cola as u8)
            + (op_ref.double_tap as u8)
            + (op_ref.stamin_up as u8);

        let sop = SensorOperator {
            role_idx: i,
            pos: op_ref.pos,
            vel: op_ref.vel,
            yaw: op_ref.yaw,
            pitch: op_ref.pitch,
            hp: op_ref.hp,
            max_hp: op_ref.max_hp,
            armor: op_ref.armor,
            max_armor: op_ref.max_armor,
            hit_grace_active: op_ref.hurt_cd < 0.65,
            stamina: op_ref.stamina,
            max_stamina: 100.0,
            points: op_ref.points,
            mag_ammo: op_ref.cur_weapon().mag_ammo,
            mag_size: op_ref.cur_weapon().mag_size(),
            reserve_ammo: op_ref.cur_weapon().reserve_ammo,
            max_reserve: op_ref.cur_weapon().max_reserve(),
            is_reloading: op_ref.reload_timer > 0.0,
            is_grounded: op_ref.is_grounded,
            is_crouching: op_ref.is_crouching,
            is_sliding: op_ref.is_sliding,
            slide_ready: op_ref.slide_cd <= 0.0 && op_ref.stamina >= 18.0,
            has_juggernog: op_ref.juggernog,
            owned_perks,
            is_downed: op_ref.is_downed,
            field_charge: op_ref.field_charge,
            field_active: op_ref.field_timer > 0.0,
            weapon_power: (op_ref.cur_weapon().spec().power_rating * 0.7
                + op_ref.cur_weapon().pap_tier as f32 * 0.1)
                .clamp(0.0, 1.0),
            pap_tier: op_ref.cur_weapon().pap_tier,
            alt_weapon_power: if alt_has_ammo {
                (op_ref.weapons[alt_idx].spec().power_rating * 0.7
                    + op_ref.weapons[alt_idx].pap_tier as f32 * 0.1)
                    .clamp(0.0, 1.0)
            } else {
                0.0
            },
            stuck_score: op_ref.stuck_score,
            hurt_recent: op_ref.hurt_flash,
            hit_confirmed_recent: op_ref.hit_flash,
            prev_move_fwd: op_ref.last_action.move_forward,
            prev_move_str: op_ref.last_action.move_strafe,
        };

        extract_adaptable_3d_sensors(
            &sop,
            &map,
            &z_snaps,
            &mates,
            &relay_snaps,
            (state.mission_stage as f32 / 3.0).clamp(0.0, 1.0),
            op_mission_target,
            door_tgt,
            upgrade_tgt,
            &prompt,
            state.round,
            state.power_on,
            (state.warden_phase as f32 / 3.0).clamp(0.0, 1.0),
            state.warden_hp_ratio,
            0.0,
            state.shockwave_incoming,
            &mut obs_batch[i],
        );
    }

    let t0 = Instant::now();
    let acts = ai_brain.brain.forward_squad(&obs_batch);
    telemetry.last_inference_us = t0.elapsed().as_micros() as u32;
    telemetry.attn_matrix = ai_brain.brain.attn_matrix;
    telemetry.active_ai_count = state.operators.iter().filter(|o| !o.is_human).count();

    for i in 0..op_count {
        if !state.operators[i].is_human {
            state.operators[i].last_action = acts[i];
        }
    }

    // Populate purely observational read-only telemetry for UI & Animation
    for i in 0..4 {
        telemetry.attn_top_partner[i] = strongest_tarmac_partner(&telemetry.attn_matrix[i], i);

        let Some(op) = state.operators.get(i) else {
            telemetry.bot_intent[i] = AiBotIntent::default();
            continue;
        };
        let act = op.last_action;
        let nearest_d = z_snaps
            .iter()
            .map(|z| z.pos.distance(op.pos))
            .fold(99.0_f32, f32::min);
        let head_align = obs_batch[i][68];
        let threat_pressure = obs_batch[i][69];
        let has_prompt = obs_batch[i][80] > 0.5;
        let holding_relay = !op.is_downed
            && state
                .relays
                .iter()
                .any(|r| r.state == 2 && r.pos.distance(op.pos) <= 8.5);
        let is_reviving = !op.is_downed
            && act.interact
            && state
                .operators
                .iter()
                .any(|m| m.idx != i && m.is_downed && m.pos.distance(op.pos) <= 2.9);
        let sprinting_now = !op.is_downed
            && !op.is_crouching
            && !op.is_sliding
            && (op.is_sprinting || (act.sprint && op.stamina > 2.0 && act.move_forward > 0.25));

        let tag = classify_ai_intent(
            op,
            &act,
            head_align,
            has_prompt,
            holding_relay,
            is_reviving,
            sprinting_now,
        );

        telemetry.bot_intent[i] = AiBotIntent {
            tag,
            active_floor: floor_from_y(op.pos.y),
            nearest_threat_dist: nearest_d,
            head_align_score: head_align,
            threat_pressure,
            is_firing: act.fire,
            is_ads: act.ads,
            is_sprinting: sprinting_now,
            is_reloading: op.reload_timer > 0.0,
            is_interacting: act.interact,
            is_reviving,
            field_active: op.field_timer > 0.0,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn verifies_tarmac_telemetry_and_read_only_intent() {
        // 1. Verify exact 3:1 integer tick divider (60 Hz FixedUpdate -> exact 20.000 Hz AI cadence)
        let mut fired_ticks = 0u32;
        for tick in 0..60u32 {
            if tick % AI_TICK_DIVISOR == 0 {
                fired_ticks += 1;
            }
        }
        assert_eq!(fired_ticks, 20, "60 fixed ticks must fire exactly 20 AI decisions");

        // 2. Verify live TarMAC 4x4 row-stochastic sums & non-self top partner selection
        let mut brain = LazarusSquadBrain::load_best_available(Path::new("assets"));
        let mut obs = [[0.0_f32; NN_INPUT_SIZE]; 4];
        for a in 0..4 {
            obs[a][0] = 1.0;
            obs[a][112 + a] = 1.0;
            obs[a][20] = 0.22;
            obs[a][22] = 0.96;
            obs[a][25] = 1.0;
            obs[a][68] = 0.88;
        }
        let acts = brain.forward_squad(&obs);
        for a in 0..4 {
            let row_sum: f32 = brain.attn_matrix[a].iter().sum();
            assert!(
                (row_sum - 1.0).abs() < 1e-4,
                "TarMAC attention row {} sum drifted: {}",
                a,
                row_sum
            );
            let partner = strongest_tarmac_partner(&brain.attn_matrix[a], a);
            assert_ne!(partner, a, "top partner must never point to self");
            assert!(partner < 4);
        }

        // 3. Verify purely observational AiIntentTag classification leaves SquadAction untouched
        let mut op = OperatorState::new(1, Vec3::new(0.0, 4.2, -14.5), false);
        assert_eq!(floor_from_y(op.pos.y), 1);
        assert_eq!(floor_from_y(-4.2), -1);
        assert_eq!(floor_from_y(0.0), 0);

        let before_fwd = acts[1].move_forward;
        let before_fire = acts[1].fire;

        let mut engage_act = acts[1];
        engage_act.fire = true;
        assert_eq!(
            classify_ai_intent(&op, &engage_act, 0.9, false, false, false, false),
            AiIntentTag::Engaging
        );

        op.reload_timer = 1.2;
        assert_eq!(
            classify_ai_intent(&op, &engage_act, 0.9, false, false, false, false),
            AiIntentTag::Reloading
        );
        op.reload_timer = 0.0;

        op.field_timer = 4.0;
        assert_eq!(
            classify_ai_intent(&op, &engage_act, 0.9, false, false, false, false),
            AiIntentTag::FieldSurge
        );
        op.field_timer = 0.0;

        let mut rev_act = SquadAction::default();
        rev_act.interact = true;
        assert_eq!(
            classify_ai_intent(&op, &rev_act, 0.0, true, false, true, false),
            AiIntentTag::Reviving
        );
        assert_eq!(
            classify_ai_intent(&op, &rev_act, 0.0, true, false, false, false),
            AiIntentTag::Objective
        );

        op.is_downed = true;
        assert_eq!(
            classify_ai_intent(&op, &rev_act, 0.0, false, false, false, false),
            AiIntentTag::Downed
        );

        let human = OperatorState::new(0, Vec3::ZERO, true);
        assert_eq!(
            classify_ai_intent(&human, &engage_act, 0.9, false, false, false, true),
            AiIntentTag::Human
        );

        // Original neural action remains completely unmodified
        assert_eq!(acts[1].move_forward, before_fwd);
        assert_eq!(acts[1].fire, before_fire);
    }

    #[test]
    fn verifies_affordable_door_and_reachable_beacon_routing() {
        let mut map = FacilityMap::load_from_file("assets/maps/facility_lazarus.json")
            .expect("facility_lazarus.json must exist");
        let mut state = GameWorldState::new();
        state.reset_match(GameMode::Solo1Ai, &mut map);

        // 1. Regression for #82 Bio-Lab nose-press trap:
        //    Alpha inside Bio-Lab at (14.7, 0.0, -5.1) with door_biolab OPEN, door_biolab_north CLOSED ($1250),
        //    and only $210 points -> door beacon MUST be None (out[105] = 1.0) and POWER mission MUST route
        //    cleanly back East/South inside Bio-Lab (never West through closed door_biolab_north!).
        map.door_open[1] = true; // door_biolab open
        map.door_open[3] = false; // door_biolab_north closed ($1250)
        let mut op = OperatorState::new(0, Vec3::new(14.7, 0.0, -5.1), false);
        op.points = 210;
        assert!(
            compute_affordable_door_beacon(&op, &map).is_none(),
            "broke operator ($210) must not receive an unaffordable closed-door beacon"
        );
        let power = compute_mission_target(&state, &map, &[]);
        let resolved_power =
            resolve_reachable_mission_target(&op, &state, &map, power, None).expect("power target");
        let (wp, path_d) = map.next_waypoint_3d(op.pos, resolved_power);
        assert!(
            wp.x > 14.0 && path_d > 15.0,
            "Bio-Lab POWER route must exit inside Bio-Lab (x > 14.0), got wp={:?} dist={}",
            wp,
            path_d
        );

        // 2. Same position with $1500 points: door_biolab_north IS affordable -> beacon must sit on
        //    the reachable Bio-Lab side of the bulkhead (x > 14.5) and within 3.4m [F] interact radius.
        op.points = 1500;
        let rich_door = compute_affordable_door_beacon(&op, &map)
            .expect("rich operator ($1500) must get reachable affordable door face");
        assert!(
            rich_door.x > 14.5 && rich_door.distance(Vec3::new(14.0, 0.0, -3.5)) < 2.0,
            "affordable door beacon must target reachable Bio-Lab approach face, got {:?}",
            rich_door
        );

        // 3. Stage-1 Relays with ALL doors closed: Courtyard operator must route to an open relay
        //    (Generator or Vault), NEVER locked Bio-Lab Relay 0!
        map.door_open = vec![false; map.data.doors.len()];
        state.power_on = true;
        state.mission_stage = 1;
        for r in &mut state.relays {
            r.state = 1;
        }
        let mut cy_op = OperatorState::new(0, Vec3::new(-11.0, 0.0, 10.0), false);
        cy_op.points = 1000;
        let base_relay = compute_mission_target(&state, &map, &[]);
        let chosen_relay =
            resolve_reachable_mission_target(&cy_op, &state, &map, base_relay, None)
                .expect("reachable relay target");
        assert!(
            map.is_reachable_3d(cy_op.pos, chosen_relay),
            "Stage-1 relay target must be walkable without breaching closed Bio-Lab doors: {:?}",
            chosen_relay
        );
        assert!(
            chosen_relay.x < 14.0,
            "Stage-1 must skip locked Bio-Lab relay (x=17.5), got {:?}",
            chosen_relay
        );

        // 4. Upgrade beacon near Courtyard-West (-11, 0, 10) with Armory CLOSED and $1000:
        //    must NEVER route through solid wall to Armory MP40 (x=-18.5)!
        let cy_door = compute_affordable_door_beacon(&cy_op, &map);
        let upgrade = compute_reachable_upgrade_beacon(&cy_op, &state, &map, cy_door)
            .expect("reachable Courtyard upgrade target");
        assert!(
            upgrade.x > -14.0 && map.is_reachable_3d(cy_op.pos, upgrade),
            "upgrade beacon must stay on reachable Courtyard side (x > -14.0), got {:?}",
            upgrade
        );
    }
}
