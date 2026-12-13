use bevy::prelude::*;

use crate::combat::CombatRuntimeState;
use crate::core::events::{InteractionEvent, InteractionKind};
use crate::core::queries::evaluate_interact_prompt;
use crate::core::state::{GameWorldState, PerkKind};
use crate::map::FacilityMap;
use crate::weapons::{get_weapon_spec, parse_weapon_id, WeaponSlot};

/// Evaluates `[F]` prompts for the observed operator and executes all squad interactions
/// (Revive > Power Switch > Containment Relays > Blast Doors > Pack-a-Punch > Perks > Wall-Buys).
/// Discrete purchases are cleanly debounced (`0.22s`) while teammate Revive remains continuous hold.
pub fn step_interactions_and_prompts(
    time: Res<Time>,
    mut state: ResMut<GameWorldState>,
    mut runtime: ResMut<CombatRuntimeState>,
    mut map: ResMut<FacilityMap>,
    mut interact_ev: EventWriter<InteractionEvent>,
) {
    let dt = time.delta_secs();
    if state.operators.is_empty() {
        return;
    }

    let obs_idx = if state.cam_idx < state.operators.len() {
        state.cam_idx
    } else {
        0
    };
    let (_, txt) = evaluate_interact_prompt(&state.operators[obs_idx], &state, &map);
    state.active_prompt_text = txt;

    let op_count = state.operators.len();
    for i in 0..op_count {
        if i < 4 {
            runtime.interact_purchase_cd[i] = (runtime.interact_purchase_cd[i] - dt).max(0.0);
        }
        if state.operators[i].is_downed || !state.operators[i].last_action.interact {
            continue;
        }
        let pos = state.operators[i].pos;

        // A) Revive downed teammate (continuous hold — never debounced!)
        let mut revived_any = false;
        for j in 0..op_count {
            if j == i || !state.operators[j].is_downed {
                continue;
            }
            if state.operators[j].pos.distance(pos) <= 2.9 {
                state.operators[j].revive_progress += dt / 2.8;
                revived_any = true;
                if state.operators[j].revive_progress >= 1.0 {
                    state.operators[j].is_downed = false;
                    state.operators[j].hp = state.operators[j].max_hp * 0.75;
                    state.operators[j].bleedout_timer = 30.0;
                    state.operators[j].revive_progress = 0.0;
                    state.operators[i].points += 250;
                    let cs = state.operators[j].callsign;
                    let rev_pos = state.operators[j].pos;
                    state.announce(format!("{} REVIVED!", cs), 2.5);
                    interact_ev.send(InteractionEvent {
                        operator_idx: i,
                        kind: InteractionKind::TeammateRevived(j),
                        world_pos: rev_pos,
                        cost: 0,
                    });
                }
                break;
            }
        }
        if revived_any {
            continue;
        }

        // Gate discrete purchases/activations behind 0.22s debounce so holding [F] never double-buys!
        if i < 4 && runtime.interact_purchase_cd[i] > 0.0 {
            continue;
        }

        // B) Power Switch
        let ps = Vec3::new(
            map.data.power_switch.x,
            map.data.power_switch.y,
            map.data.power_switch.z,
        );
        if !state.power_on && pos.distance(ps) <= 3.0 {
            state.power_on = true;
            state.mission_stage = 1;
            for r in &mut state.relays {
                r.state = 1;
            }
            for op in &mut state.operators {
                op.points += 350;
            }
            state.announce(
                "GRID POWER ONLINE // ACTIVATE ALL 3 CONTAINMENT RELAYS!",
                4.0,
            );
            interact_ev.send(InteractionEvent {
                operator_idx: i,
                kind: InteractionKind::PowerRestored,
                world_pos: ps,
                cost: 0,
            });
            if i < 4 {
                runtime.interact_purchase_cd[i] = 0.22;
            }
            continue;
        }

        // C) Containment Relays
        if state.power_on {
            let mut hit_relay: Option<(usize, String, Vec3)> = None;
            for (r_idx, r) in state.relays.iter_mut().enumerate() {
                if r.state == 1 && pos.distance(r.pos) <= 3.1 {
                    r.state = 2;
                    hit_relay = Some((r_idx, r.name.clone(), r.pos));
                    break;
                }
            }
            if let Some((r_idx, rname, rpos)) = hit_relay {
                state.announce(format!("OVERRIDING {} - HOLD POSITION!", rname), 3.0);
                interact_ev.send(InteractionEvent {
                    operator_idx: i,
                    kind: InteractionKind::RelayStarted(r_idx),
                    world_pos: rpos,
                    cost: 0,
                });
                if i < 4 {
                    runtime.interact_purchase_cd[i] = 0.22;
                }
                continue;
            }
        }

        // D) Blast Doors
        let mut bought_door = false;
        for d_idx in 0..map.data.doors.len() {
            if map.door_open[d_idx] {
                continue;
            }
            let (d_pos, d_cost, d_name) = {
                let d = &map.data.doors[d_idx];
                (Vec3::new(d.x, d.y, d.z), d.cost, d.name.clone())
            };
            if pos.distance(d_pos) <= 3.4 && state.operators[i].points >= d_cost {
                state.operators[i].points -= d_cost;
                map.door_open[d_idx] = true;
                state.announce(format!("{} BREACHED", d_name), 2.5);
                interact_ev.send(InteractionEvent {
                    operator_idx: i,
                    kind: InteractionKind::DoorBreached(d_idx, d_name),
                    world_pos: d_pos,
                    cost: d_cost,
                });
                if i < 4 {
                    runtime.interact_purchase_cd[i] = 0.22;
                }
                bought_door = true;
                break;
            }
        }
        if bought_door {
            continue;
        }

        // E) Pack-a-Punch Mk.II Forge
        let pap_p = Vec3::new(
            map.data.pack_a_punch.x,
            map.data.pack_a_punch.y,
            map.data.pack_a_punch.z,
        );
        if state.power_on && pos.distance(pap_p) <= 3.2 {
            let tier = state.operators[i].cur_weapon().pap_tier;
            let cost = match tier {
                0 => 5000,
                1 => 12000,
                2 => 20000,
                _ => 999999,
            };
            if tier < 3 && state.operators[i].points >= cost {
                state.operators[i].points -= cost;
                state.operators[i].cur_weapon_mut().pap_tier += 1;
                state.operators[i].cur_weapon_mut().refill_full();
                let new_tier = state.operators[i].cur_weapon().pap_tier;
                let wid = state.operators[i].cur_weapon().id;
                let wn = state.operators[i].cur_weapon().display_name();
                state.announce(format!("PACK-A-PUNCHED -> {}", wn), 3.0);
                interact_ev.send(InteractionEvent {
                    operator_idx: i,
                    kind: InteractionKind::PackAPunched {
                        weapon: wid,
                        tier: new_tier,
                    },
                    world_pos: pap_p,
                    cost,
                });
                if i < 4 {
                    runtime.interact_purchase_cd[i] = 0.22;
                }
                continue;
            }
        }

        // F) Perk Machines
        if state.power_on {
            let mut bought_perk = false;
            for pk in &map.data.perks {
                let ppos = Vec3::new(pk.x, pk.y, pk.z);
                if pos.distance(ppos) <= 2.9 && state.operators[i].points >= pk.cost {
                    let op = &mut state.operators[i];
                    let purchased = match pk.perk_id.as_str() {
                        "juggernog" if !op.juggernog => {
                            op.juggernog = true;
                            op.max_hp = 250.0;
                            op.hp = 250.0;
                            Some(PerkKind::Juggernog)
                        }
                        "speed_cola" if !op.speed_cola => {
                            op.speed_cola = true;
                            Some(PerkKind::SpeedCola)
                        }
                        "double_tap" if !op.double_tap => {
                            op.double_tap = true;
                            Some(PerkKind::DoubleTap)
                        }
                        "stamin_up" if !op.stamin_up => {
                            op.stamin_up = true;
                            Some(PerkKind::StaminUp)
                        }
                        _ => None,
                    };
                    if let Some(kind) = purchased {
                        op.points -= pk.cost;
                        interact_ev.send(InteractionEvent {
                            operator_idx: i,
                            kind: InteractionKind::PerkPurchased(kind),
                            world_pos: ppos,
                            cost: pk.cost,
                        });
                        if i < 4 {
                            runtime.interact_purchase_cd[i] = 0.22;
                        }
                        bought_perk = true;
                        break;
                    }
                }
            }
            if bought_perk {
                continue;
            }
        }

        // G) Wall-Buys (upgrade or ammo refill — never downgrade)
        for wb in &map.data.wall_buys {
            let wpos = Vec3::new(wb.x, wb.y, wb.z);
            if pos.distance(wpos) <= 2.9 {
                let wid = parse_weapon_id(&wb.weapon_id);
                let op = &mut state.operators[i];
                let cur_id = op.cur_weapon().id;
                if cur_id == wid {
                    let ammo_cost = wb.cost / 2;
                    if op.cur_weapon().reserve_ammo < op.cur_weapon().max_reserve()
                        && op.points >= ammo_cost
                    {
                        op.points -= ammo_cost;
                        op.cur_weapon_mut().refill_full();
                        interact_ev.send(InteractionEvent {
                            operator_idx: i,
                            kind: InteractionKind::AmmoRefilled(wid),
                            world_pos: wpos,
                            cost: ammo_cost,
                        });
                        if i < 4 {
                            runtime.interact_purchase_cd[i] = 0.22;
                        }
                    }
                } else if op.points >= wb.cost
                    && get_weapon_spec(wid).power_rating > op.cur_weapon().spec().power_rating
                {
                    op.points -= wb.cost;
                    let slot = op.active_slot;
                    op.weapons[slot] = WeaponSlot::new(wid);
                    op.reload_timer = 0.0;
                    op.reload_mag_committed = false;
                    interact_ev.send(InteractionEvent {
                        operator_idx: i,
                        kind: InteractionKind::WeaponPurchased(wid),
                        world_pos: wpos,
                        cost: wb.cost,
                    });
                    if i < 4 {
                        runtime.interact_purchase_cd[i] = 0.22;
                    }
                }
                break;
            }
        }
    }
}
