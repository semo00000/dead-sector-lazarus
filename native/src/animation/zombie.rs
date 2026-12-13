//! AAA Zombie & Lazarus Warden Boss Animation System:
//! - Stride-speed matched hunched stalk & feral sprint (zero 6x–10x foot sliding!)
//! - Smooth `LayeredAnimTransitions` cross-fades into `Attack_Lunge`, `Hit_Stagger`, and directional
//!   grounded `Death_Collapse` (`ZombieDying`) instead of instant vanishing!
//! - `PostAnimBonePass` directional bullet hit-flinch springs on `Spine1`/`Spine2` & headshot whip-back
//!   on `Neck`/`Head` (never interrupts running gait!).
//! - Lazarus Warden 3-Phase overdrive Walk->Run cross-fade, `Shockwave_Stomp` 0.75s telegraph slam,
//!   `Boss_Phase_Roar`, `Boss_Death`, and live `WardenReactorCore`/`WardenTankGlow` emissive pulse sync!

use bevy::animation::AnimationTarget;
use bevy::gltf::GltfAssetLabel;
use bevy::prelude::*;

use crate::animation::springs::SpringVec3;
use crate::animation::transitions::LayeredAnimTransitions;
use crate::core::components::{ZombieDying, ZombieEntity, ZombieKind};
use crate::core::events::{BossEvent, DamageDealtEvent, ZombieAttackEvent};
use crate::core::state::GameWorldState;

// Measured/authored natural locomotion speeds & clip durations
const ZOMBIE_WALK_DUR: f32 = 1.333;
const ZOMBIE_RUN_DUR: f32 = 0.708;
const ZOMBIE_ATTACK_DUR: f32 = 0.792;
const ZOMBIE_STAGGER_DUR: f32 = 0.458;
const ZOMBIE_DEATH_BACK_DUR: f32 = 1.042;
const ZOMBIE_DEATH_FWD_DUR: f32 = 0.958;
const ZOMBIE_WALK_NATURAL_SPD: f32 = 1.95;
const ZOMBIE_RUN_NATURAL_SPD: f32 = 4.10;

const WARDEN_WALK_DUR: f32 = 1.000;
const WARDEN_RUN_DUR: f32 = 0.667;
const WARDEN_STOMP_DUR: f32 = 1.250;
const WARDEN_MELEE_DUR: f32 = 0.958;
const WARDEN_ROAR_DUR: f32 = 1.333;
const WARDEN_DEATH_DUR: f32 = 1.833;
const WARDEN_WALK_NATURAL_SPD: f32 = 3.10;
const WARDEN_RUN_NATURAL_SPD: f32 = 5.49;

#[derive(Clone, Copy)]
pub struct ZombieClipSet {
    pub walk: AnimationNodeIndex,
    pub run: AnimationNodeIndex,
    pub attack: AnimationNodeIndex,
    pub stagger: AnimationNodeIndex,
    pub death_back: AnimationNodeIndex,
    pub death_fwd: AnimationNodeIndex,
}

#[derive(Resource)]
pub struct ZombieAnimLibrary {
    pub hazmat_graph: Handle<AnimationGraph>,
    pub hazmat: ZombieClipSet,
    pub shambler_graph: Handle<AnimationGraph>,
    pub shambler: ZombieClipSet,
    pub warden_graph: Handle<AnimationGraph>,
    pub warden_idle: AnimationNodeIndex,
    pub warden_walk: AnimationNodeIndex,
    pub warden_run: AnimationNodeIndex,
    pub warden_stomp: AnimationNodeIndex,
    pub warden_melee: AnimationNodeIndex,
    pub warden_roar: AnimationNodeIndex,
    pub warden_death: AnimationNodeIndex,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ZombieAnimState {
    Idle,
    Walk,
    Run,
    Attack,
    Stagger,
    BossStomp,
    BossRoar,
    Dying,
}

#[derive(Component)]
pub struct ZombieAnimBound {
    pub zombie_ent: Entity,
    pub kind: ZombieKind,
    state: ZombieAnimState,
    action_lock_timer: f32,
    // Cached bone entities for zero-overhead `PostAnimBonePass`
    pub spine1: Option<Entity>,
    pub spine2: Option<Entity>,
    pub neck: Option<Entity>,
    pub head: Option<Entity>,
    // Cached emissive material handles on Warden chest core & fuel tank rings
    pub warden_glow_mats: Vec<Handle<StandardMaterial>>,
    // Critically damped hit-flinch angular springs (x=pitch, y=yaw, z=roll)
    pub torso_flinch: SpringVec3,
    pub head_flinch: SpringVec3,
}

/// Startup system (`StartupSet::AttachSubsystems`): loads all multi-clip zombie & Warden graphs.
pub fn init_zombie_anim_library(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    mut anim_graphs: ResMut<Assets<AnimationGraph>>,
) {
    let build_zombie_set = |glb: &'static str, anim_graphs: &mut Assets<AnimationGraph>| {
        let mut g = AnimationGraph::new();
        let lc = |i: usize| asset_server.load(GltfAssetLabel::Animation(i).from_asset(glb));
        let set = ZombieClipSet {
            walk: g.add_clip(lc(0), 1.0, g.root),
            run: g.add_clip(lc(1), 1.0, g.root),
            attack: g.add_clip(lc(2), 1.0, g.root),
            stagger: g.add_clip(lc(3), 1.0, g.root),
            death_back: g.add_clip(lc(4), 1.0, g.root),
            death_fwd: g.add_clip(lc(5), 1.0, g.root),
        };
        (anim_graphs.add(g), set)
    };

    let (hazmat_graph, hazmat) =
        build_zombie_set("models/characters/zombie_hazmat.glb", &mut anim_graphs);
    let (shambler_graph, shambler) =
        build_zombie_set("models/characters/zombie_shambler.glb", &mut anim_graphs);

    let wglb = "models/hero/lazarus_warden.glb";
    let mut wg = AnimationGraph::new();
    let lw = |i: usize| asset_server.load(GltfAssetLabel::Animation(i).from_asset(wglb));
    let warden_idle = wg.add_clip(lw(0), 1.0, wg.root);
    let warden_run = wg.add_clip(lw(1), 1.0, wg.root);
    let warden_walk = wg.add_clip(lw(3), 1.0, wg.root);
    let warden_stomp = wg.add_clip(lw(4), 1.0, wg.root);
    let warden_melee = wg.add_clip(lw(5), 1.0, wg.root);
    let warden_roar = wg.add_clip(lw(6), 1.0, wg.root);
    let warden_death = wg.add_clip(lw(7), 1.0, wg.root);

    commands.insert_resource(ZombieAnimLibrary {
        hazmat_graph,
        hazmat,
        shambler_graph,
        shambler,
        warden_graph: anim_graphs.add(wg),
        warden_idle,
        warden_walk,
        warden_run,
        warden_stomp,
        warden_melee,
        warden_roar,
        warden_death,
    });
}

/// Binds newly spawned zombie & Warden `AnimationPlayer`s, caches Spine/Neck/Head bones and
/// Warden glowing chest materials, and offsets initial stride phase so hordes never march in sync!
pub fn bind_zombie_rigs(
    mut commands: Commands,
    lib: Res<ZombieAnimLibrary>,
    parents: Query<&Parent>,
    zombies: Query<&ZombieEntity>,
    targets_q: Query<(Entity, &Name, &AnimationTarget)>,
    warden_meshes_q: Query<(Entity, &Name, &MeshMaterial3d<StandardMaterial>)>,
    mut unbound_players: Query<
        (Entity, &mut AnimationPlayer),
        (Without<crate::animation::character::SoldierAnimBound>, Without<ZombieAnimBound>),
    >,
) {
    for (player_ent, mut player) in unbound_players.iter_mut() {
        let mut cur = player_ent;
        let mut found_z: Option<(Entity, ZombieKind, f32)> = None;
        for _ in 0..8 {
            if let Ok(z) = zombies.get(cur) {
                found_z = Some((cur, z.kind, z.speed));
                break;
            }
            if let Ok(p) = parents.get(cur) {
                cur = p.get();
            } else {
                break;
            }
        }
        let Some((z_ent, kind, speed)) = found_z else {
            continue;
        };

        let mut spine1 = None;
        let mut spine2 = None;
        let mut neck = None;
        let mut head = None;
        for (bone_ent, name, target) in targets_q.iter() {
            if target.player != player_ent {
                continue;
            }
            let s = name.as_str();
            if s.contains("Spine1") {
                spine1 = Some(bone_ent);
            } else if s.contains("Spine2") {
                spine2 = Some(bone_ent);
            } else if s.contains("Neck") {
                neck = Some(bone_ent);
            } else if s.contains("Head") && !s.contains("End") {
                head = Some(bone_ent);
            }
        }

        // Wait one frame if bones haven't finished spawning
        if spine2.is_none() && head.is_none() {
            continue;
        }

        // Cache Warden glowing chest core & fuel tank ring material handles for phase pulse sync!
        let mut warden_glow_mats = Vec::new();
        if kind == ZombieKind::WardenBoss {
            for (m_ent, name, mat_h) in warden_meshes_q.iter() {
                let s = name.as_str();
                if s.contains("WardenReactorCore") || s.contains("WardenTankGlow") {
                    // Verify it descends from this Warden root
                    let mut pcur = m_ent;
                    for _ in 0..8 {
                        if pcur == z_ent {
                            warden_glow_mats.push(mat_h.0.clone());
                            break;
                        }
                        if let Ok(p) = parents.get(pcur) {
                            pcur = p.get();
                        } else {
                            break;
                        }
                    }
                }
            }
        }

        let (graph, start_node, start_dur, start_rate, start_state) = match kind {
            ZombieKind::WardenBoss => (
                lib.warden_graph.clone(),
                lib.warden_walk,
                WARDEN_WALK_DUR,
                (speed / WARDEN_WALK_NATURAL_SPD).clamp(0.85, 1.45),
                ZombieAnimState::Walk,
            ),
            ZombieKind::Sprinter => (
                lib.shambler_graph.clone(),
                lib.shambler.run,
                ZOMBIE_RUN_DUR,
                (speed / ZOMBIE_RUN_NATURAL_SPD).clamp(0.85, 1.35),
                ZombieAnimState::Run,
            ),
            ZombieKind::Brute => (
                lib.hazmat_graph.clone(),
                lib.hazmat.walk,
                ZOMBIE_WALK_DUR,
                (speed / (ZOMBIE_WALK_NATURAL_SPD * 1.18)).clamp(0.80, 1.35),
                ZombieAnimState::Walk,
            ),
            ZombieKind::Trooper => {
                if speed >= 2.75 {
                    (
                        lib.hazmat_graph.clone(),
                        lib.hazmat.run,
                        ZOMBIE_RUN_DUR,
                        (speed / ZOMBIE_RUN_NATURAL_SPD).clamp(0.75, 1.35),
                        ZombieAnimState::Run,
                    )
                } else {
                    (
                        lib.hazmat_graph.clone(),
                        lib.hazmat.walk,
                        ZOMBIE_WALK_DUR,
                        (speed / ZOMBIE_WALK_NATURAL_SPD).clamp(0.75, 1.35),
                        ZombieAnimState::Walk,
                    )
                }
            }
        };

        let mut trans = LayeredAnimTransitions::single_layer();
        trans
            .primary
            .transition_to(&mut player, start_node, start_dur, 0.0, true, false, start_rate);
        // Desync stride phase across horde so zombies NEVER march like clones!
        if let Some(a) = player.animation_mut(start_node) {
            let phase_off = ((z_ent.index() as f32) * 0.37) % start_dur;
            a.set_seek_time(phase_off);
        }

        commands.entity(player_ent).insert((
            AnimationGraphHandle(graph),
            trans,
            ZombieAnimBound {
                zombie_ent: z_ent,
                kind,
                state: start_state,
                action_lock_timer: 0.0,
                spine1,
                spine2,
                neck,
                head,
                warden_glow_mats,
                torso_flinch: SpringVec3::new(Vec3::ZERO),
                head_flinch: SpringVec3::new(Vec3::ZERO),
            },
        ));
    }
}

/// Interpolates living zombie & Warden root transforms at full monitor refresh rate,
/// aligning each rig's verified glTF front axis (`+Z` for Hazmat/Shambler, `-Z` for Warden!).
/// Grounded dying corpses settle flat at `z.pos` via skeletal `Death_Collapse` and sink smoothly
/// only during the final 0.55s before despawn.
pub fn sync_zombie_and_corpse_roots(
    fixed_time: Res<Time<Fixed>>,
    state: Res<GameWorldState>,
    mut q: Query<(&ZombieEntity, Option<&ZombieDying>, &mut Transform)>,
) {
    let alpha = if state.paused {
        1.0
    } else {
        fixed_time.overstep_fraction().clamp(0.0, 1.0)
    };

    for (z, dying, mut tf) in q.iter_mut() {
        // Hazmat/Shambler face +Z in glTF -> `yaw + PI` aligns with movement `dir` (-Z at yaw=0).
        // Lazarus Warden (soldier rig) faces -Z in glTF -> `yaw` directly points his chest core at squad!
        let facing_yaw = if z.kind == ZombieKind::WardenBoss {
            z.yaw
        } else {
            z.yaw + std::f32::consts::PI
        };
        tf.rotation = Quat::from_rotation_y(facing_yaw);
        match z.kind {
            // Shambler raw mesh stands ~2.12m grounded -> 0.86x gives an agile 1.82m Sprinter matching head_y ~1.58m!
            ZombieKind::Sprinter => tf.scale = Vec3::splat(0.86),
            // Lazarus Warden raw mesh already stands ~2.95m tall (1.64x an operator!) matching boss head_y ~2.64m!
            ZombieKind::WardenBoss => tf.scale = Vec3::ONE,
            _ => {}
        }

        if let Some(d) = dying {
            // Keep corpse planted cleanly on floor while collapse clip plays; sink softly over final 22%
            let progress = (1.0 - d.timer / d.max_time.max(0.01)).clamp(0.0, 1.0);
            let sink = ((progress - 0.78) / 0.22).clamp(0.0, 1.0);
            let sink_ease = sink * sink;
            tf.translation = z.pos - Vec3::Y * (sink_ease * 0.85);
        } else {
            tf.translation = z.prev_pos.lerp(z.pos, alpha);
        }
    }
}

/// Drives smooth zombie & Lazarus Warden state transitions (stride-matched Walk/Run, Attack Lunge,
/// Stagger, directional Death Collapse, Warden Stomp Telegraph, Phase Roar, and Glowing Chest Pulse!).
pub fn drive_zombie_and_warden_anims(
    time: Res<Time>,
    lib: Res<ZombieAnimLibrary>,
    mut attack_ev: EventReader<ZombieAttackEvent>,
    mut boss_ev: EventReader<BossEvent>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    zombies: Query<(&ZombieEntity, Option<&ZombieDying>)>,
    mut bound_q: Query<(&mut AnimationPlayer, &mut LayeredAnimTransitions, &mut ZombieAnimBound)>,
) {
    let dt = time.delta_secs().min(0.05);
    let t_sec = time.elapsed_secs();

    // Collect one-shot attack & boss triggers for this frame
    let mut attacking_zombies: Vec<Entity> = Vec::new();
    for ev in attack_ev.read() {
        attacking_zombies.push(ev.zombie_entity);
    }

    let mut stomp_boss: Option<Entity> = None;
    let mut roar_boss: Option<Entity> = None;
    for ev in boss_ev.read() {
        match *ev {
            BossEvent::ShockwaveTelegraph { entity, .. } => stomp_boss = Some(entity),
            BossEvent::PhaseChanged { entity, .. } => roar_boss = Some(entity),
            _ => {}
        }
    }

    for (mut player, mut trans, mut bound) in bound_q.iter_mut() {
        let Ok((z, dying)) = zombies.get(bound.zombie_ent) else {
            continue;
        };

        bound.action_lock_timer = (bound.action_lock_timer - dt).max(0.0);

        // 1. Warden glowing chest reactor & tank pulse sync (synced to Phase I/II/III + Stomp!)
        if bound.kind == ZombieKind::WardenBoss && !bound.warden_glow_mats.is_empty() {
            let intensity = if dying.is_some() || !z.alive {
                // Sputter & dim on death
                let p = dying
                    .map(|d| (d.timer / d.max_time.max(0.01)).clamp(0.0, 1.0))
                    .unwrap_or(0.0);
                let flicker = ((t_sec * 32.0).sin() * 0.5 + 0.5) * p;
                1.5 + flicker * 6.0
            } else if z.shockwave_telegraph > 0.0 {
                // Blinding furnace surge peaking right at stomp impact (0.75s -> 0.0s)!
                let charge = (1.0 - (z.shockwave_telegraph / 0.75)).clamp(0.0, 1.0);
                9.5 + charge * charge * 22.0
            } else {
                let (base, amp, hz) = match z.boss_phase {
                    3 => (16.0, 8.0, 5.2),
                    2 => (12.5, 5.0, 2.8),
                    _ => (10.5, 3.5, 1.5),
                };
                base + amp * (t_sec * std::f32::consts::TAU * hz).sin()
            };
            let em = LinearRgba::new(intensity, intensity * 0.25, intensity * 0.05, 1.0);
            for h in &bound.warden_glow_mats {
                if let Some(m) = materials.get_mut(h) {
                    m.emissive = em;
                }
            }
        }

        // 2. Grounded Directional Death Collapse (highest priority, plays once!)
        if let Some(d) = dying {
            if bound.state != ZombieAnimState::Dying {
                bound.state = ZombieAnimState::Dying;
                bound.action_lock_timer = d.max_time + 1.0;
                if bound.kind == ZombieKind::WardenBoss {
                    trans.primary.transition_to(
                        &mut player,
                        lib.warden_death,
                        WARDEN_DEATH_DUR,
                        0.12,
                        false,
                        false,
                        1.0,
                    );
                } else {
                    let set = if bound.kind == ZombieKind::Sprinter {
                        lib.shambler
                    } else {
                        lib.hazmat
                    };
                    // Pick fall direction matching bullet impact vector in zombie local space!
                    let z_fwd = Vec3::new(-z.yaw.sin(), 0.0, -z.yaw.cos());
                    let hit_from_front = d.hit_dir.dot(z_fwd) < 0.25;
                    let (node, dur) = if hit_from_front && !d.is_headshot {
                        (set.death_back, ZOMBIE_DEATH_BACK_DUR)
                    } else if d.is_headshot {
                        // Headshots snap backward violently!
                        (set.death_back, ZOMBIE_DEATH_BACK_DUR)
                    } else {
                        (set.death_fwd, ZOMBIE_DEATH_FWD_DUR)
                    };
                    trans
                        .primary
                        .transition_to(&mut player, node, dur, 0.09, false, false, 1.08);
                }
            }
            continue;
        }

        // 3. Boss special telegraphed animations (Shockwave Stomp > Phase Roar > Melee Slam)
        if bound.kind == ZombieKind::WardenBoss {
            if stomp_boss == Some(bound.zombie_ent)
                || (z.shockwave_telegraph > 0.0 && bound.state != ZombieAnimState::BossStomp)
            {
                bound.state = ZombieAnimState::BossStomp;
                bound.action_lock_timer = WARDEN_STOMP_DUR;
                trans.primary.transition_to(
                    &mut player,
                    lib.warden_stomp,
                    WARDEN_STOMP_DUR,
                    0.12,
                    false,
                    false,
                    1.0,
                );
                continue;
            }
            if roar_boss == Some(bound.zombie_ent) && bound.state != ZombieAnimState::BossStomp {
                bound.state = ZombieAnimState::BossRoar;
                bound.action_lock_timer = WARDEN_ROAR_DUR;
                trans.primary.transition_to(
                    &mut player,
                    lib.warden_roar,
                    WARDEN_ROAR_DUR,
                    0.14,
                    false,
                    false,
                    1.0,
                );
                continue;
            }
            if attacking_zombies.contains(&bound.zombie_ent) && bound.action_lock_timer <= 0.05 {
                bound.state = ZombieAnimState::Attack;
                bound.action_lock_timer = WARDEN_MELEE_DUR * 0.88;
                trans.primary.transition_to(
                    &mut player,
                    lib.warden_melee,
                    WARDEN_MELEE_DUR,
                    0.12,
                    false,
                    false,
                    1.05,
                );
                continue;
            }

            if bound.action_lock_timer > 0.0 {
                continue;
            }

            // Phase I/II Idle/Walk -> Phase III Overdrive Run smooth phase-matched cross-fade!
            let horiz_spd = Vec2::new(z.vel.x, z.vel.z).length();
            if horiz_spd < 0.15 {
                if bound.state != ZombieAnimState::Idle {
                    bound.state = ZombieAnimState::Idle;
                    trans.primary.transition_to(
                        &mut player,
                        lib.warden_idle,
                        1.958,
                        0.22,
                        true,
                        false,
                        1.0,
                    );
                }
            } else if z.boss_phase >= 3 {
                let rate = (horiz_spd / WARDEN_RUN_NATURAL_SPD).clamp(0.72, 1.25);
                if bound.state != ZombieAnimState::Run {
                    let sync = bound.state == ZombieAnimState::Walk;
                    bound.state = ZombieAnimState::Run;
                    trans.primary.transition_to(
                        &mut player,
                        lib.warden_run,
                        WARDEN_RUN_DUR,
                        0.28,
                        true,
                        sync,
                        rate,
                    );
                } else {
                    trans.primary.set_main_speed(&mut player, rate);
                }
            } else {
                let rate = (horiz_spd / WARDEN_WALK_NATURAL_SPD).clamp(0.85, 1.45);
                if bound.state != ZombieAnimState::Walk {
                    bound.state = ZombieAnimState::Walk;
                    trans.primary.transition_to(
                        &mut player,
                        lib.warden_walk,
                        WARDEN_WALK_DUR,
                        0.24,
                        true,
                        false,
                        rate,
                    );
                } else {
                    trans.primary.set_main_speed(&mut player, rate);
                }
            }
            continue;
        }

        // 4. Regular Zombies (Trooper / Sprinter / Brute): Attack Lunge > Heavy Stagger > Stride Locomotion
        let set = if bound.kind == ZombieKind::Sprinter {
            lib.shambler
        } else {
            lib.hazmat
        };

        if (attacking_zombies.contains(&bound.zombie_ent) || z.attack_telegraph > 0.0)
            && bound.state != ZombieAnimState::Attack
            && bound.action_lock_timer <= 0.05
        {
            bound.state = ZombieAnimState::Attack;
            bound.action_lock_timer = ZOMBIE_ATTACK_DUR * 0.85;
            trans.primary.transition_to(
                &mut player,
                set.attack,
                ZOMBIE_ATTACK_DUR,
                0.10,
                false,
                false,
                1.10,
            );
            continue;
        }

        if z.stagger_timer > 0.15
            && bound.state != ZombieAnimState::Stagger
            && bound.action_lock_timer <= 0.05
        {
            bound.state = ZombieAnimState::Stagger;
            bound.action_lock_timer = ZOMBIE_STAGGER_DUR * 0.85;
            trans.primary.transition_to(
                &mut player,
                set.stagger,
                ZOMBIE_STAGGER_DUR,
                0.08,
                false,
                false,
                1.15,
            );
            continue;
        }

        if bound.action_lock_timer > 0.0 {
            continue;
        }

        let horiz_spd = Vec2::new(z.vel.x, z.vel.z).length();
        let scale_mult = if bound.kind == ZombieKind::Brute {
            1.18
        } else {
            1.0
        };
        let want_run = match bound.kind {
            ZombieKind::Sprinter => horiz_spd > 2.2,
            ZombieKind::Brute => false, // Brutes stalk heavily & menacingly!
            _ => horiz_spd > 2.75,
        };

        if want_run {
            let rate = (horiz_spd / (ZOMBIE_RUN_NATURAL_SPD * scale_mult)).clamp(0.72, 1.35);
            if bound.state != ZombieAnimState::Run {
                let sync = bound.state == ZombieAnimState::Walk;
                bound.state = ZombieAnimState::Run;
                trans.primary.transition_to(
                    &mut player,
                    set.run,
                    ZOMBIE_RUN_DUR,
                    0.20,
                    true,
                    sync,
                    rate,
                );
            } else {
                trans.primary.set_main_speed(&mut player, rate);
            }
        } else {
            let rate = (horiz_spd / (ZOMBIE_WALK_NATURAL_SPD * scale_mult)).clamp(0.55, 1.45);
            if bound.state != ZombieAnimState::Walk {
                let sync = bound.state == ZombieAnimState::Run;
                bound.state = ZombieAnimState::Walk;
                trans.primary.transition_to(
                    &mut player,
                    set.walk,
                    ZOMBIE_WALK_DUR,
                    0.20,
                    true,
                    sync,
                    rate,
                );
            } else {
                trans.primary.set_main_speed(&mut player, rate);
            }
        }
    }
}

/// `PostUpdate` Procedural Bone Pass (`.after(bevy::app::Animation).before(TransformSystem::TransformPropagate)`):
/// Layers crisp directional bullet hit-flinch & headshot whip-back springs onto zombie `Spine1/2`
/// and `Neck/Head` directly from `DamageDealtEvent` without breaking their running stride!
pub fn apply_zombie_procedural_flinch(
    time: Res<Time>,
    mut dmg_ev: EventReader<DamageDealtEvent>,
    zombies: Query<&ZombieEntity, Without<ZombieDying>>,
    mut bound_q: Query<&mut ZombieAnimBound>,
    mut bone_tf_q: Query<&mut Transform>,
) {
    let dt = time.delta_secs().min(0.05);

    // Map incoming hits directly onto matching `ZombieAnimBound` springs
    let hits: Vec<(Entity, Vec3, bool, f32)> = dmg_ev
        .read()
        .map(|e| (e.target_entity, e.hit_dir, e.is_headshot, e.damage))
        .collect();

    for mut bound in bound_q.iter_mut() {
        let Ok(z) = zombies.get(bound.zombie_ent) else {
            continue;
        };

        for &(target_e, hit_dir, is_hs, dmg) in &hits {
            if target_e != bound.zombie_ent {
                continue;
            }
            // Convert world hit direction into zombie local frame
            let yaw = if bound.kind == ZombieKind::WardenBoss {
                z.yaw
            } else {
                z.yaw + std::f32::consts::PI
            };
            let local_hit = Quat::from_rotation_y(-yaw) * hit_dir.normalize_or_zero();
            let weight_scale = match bound.kind {
                ZombieKind::WardenBoss => 0.22,
                ZombieKind::Brute => 0.48,
                _ => 1.0,
            };
            let power = (dmg / 90.0).clamp(0.65, 1.85) * weight_scale;

            // Pitch back from frontal hits, twist shoulder on flanking shots!
            let pitch_imp = -local_hit.z * 5.2 * power;
            let yaw_imp = local_hit.x * 4.4 * power;
            let roll_imp = -local_hit.x * 2.4 * power;
            bound
                .torso_flinch
                .impulse(Vec3::new(pitch_imp, yaw_imp, roll_imp));

            if is_hs {
                bound.head_flinch.impulse(Vec3::new(
                    -local_hit.z * 11.5 * weight_scale.max(0.45),
                    local_hit.x * 7.0 * weight_scale.max(0.45),
                    (if local_hit.x >= 0.0 { 1.0 } else { -1.0 }) * 5.5 * weight_scale.max(0.45),
                ));
            }
        }

        let torso = bound.torso_flinch.step(Vec3::ZERO, 0.075, dt);
        let head = bound.head_flinch.step(Vec3::ZERO, 0.095, dt);

        if torso.length_squared() > 1e-6 {
            let t_clamped = torso.clamp(Vec3::splat(-0.42), Vec3::splat(0.42));
            let q1 = Quat::from_euler(EulerRot::YXZ, t_clamped.y * 0.45, t_clamped.x * 0.45, t_clamped.z * 0.45);
            let q2 = Quat::from_euler(EulerRot::YXZ, t_clamped.y * 0.55, t_clamped.x * 0.55, t_clamped.z * 0.55);
            if let Some(e) = bound.spine1 {
                if let Ok(mut tf) = bone_tf_q.get_mut(e) {
                    tf.rotation = tf.rotation * q1;
                }
            }
            if let Some(e) = bound.spine2 {
                if let Ok(mut tf) = bone_tf_q.get_mut(e) {
                    tf.rotation = tf.rotation * q2;
                }
            }
        }

        if head.length_squared() > 1e-6 {
            let h_clamped = head.clamp(Vec3::splat(-0.62), Vec3::splat(0.62));
            let qn = Quat::from_euler(EulerRot::YXZ, h_clamped.y * 0.4, h_clamped.x * 0.4, h_clamped.z * 0.4);
            let qh = Quat::from_euler(EulerRot::YXZ, h_clamped.y * 0.6, h_clamped.x * 0.6, h_clamped.z * 0.6);
            if let Some(e) = bound.neck {
                if let Ok(mut tf) = bone_tf_q.get_mut(e) {
                    tf.rotation = tf.rotation * qn;
                }
            }
            if let Some(e) = bound.head {
                if let Ok(mut tf) = bone_tf_q.get_mut(e) {
                    tf.rotation = tf.rotation * qh;
                }
            }
        }
    }
}
