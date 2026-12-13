use bevy::prelude::*;

use crate::core::components::{MainCamera, ZombieEntity, ZombieKind};
use crate::core::state::{GameMode, GameWorldState, MatchSettings};
use crate::hud::materials::SdfIconMaterial;
use crate::hud::theme::*;
use crate::map::FacilityMap;

// =============================================================================
// 3D-to-2D Diegetic World & Off-Screen Edge Marker Components
// Runs in `PostUpdate.after(TransformSystem::TransformPropagate)` (zero 1-frame lag!)
// =============================================================================

#[derive(Component)]
pub struct DiegeticMarkerRoot {
    /// 0 = Primary Objective (Power / Relay / Warden / Pack-a-Punch)
    /// 1..=4 = Squadmate IFF / Downed Revive (operator index = slot - 1)
    pub slot: usize,
}

#[derive(Component)]
pub struct DiegeticMarkerIcon {
    pub slot: usize,
    pub mat_handle: Handle<SdfIconMaterial>,
}

#[derive(Component)]
pub struct DiegeticMarkerElev {
    pub slot: usize,
    pub mat_handle: Handle<SdfIconMaterial>,
}

#[derive(Component)]
pub struct DiegeticMarkerText {
    pub slot: usize,
}

pub fn spawn_world_markers(
    commands: &mut Commands,
    fonts: &UiFonts,
    icon_mats: &mut Assets<SdfIconMaterial>,
) {
    for slot in 0..5 {
        let init_icon = if slot == 0 {
            ICON_POWER_BOLT
        } else {
            ICON_OBJ_DIAMOND
        };
        let init_col = if slot == 0 {
            LIN_AMBER
        } else {
            SQUAD_LINEAR[(slot - 1).min(3)]
        };
        let icon_mat = icon_mats.add(SdfIconMaterial::new(init_icon, init_col, LIN_OBSIDIAN_DEEP));
        let elev_mat = icon_mats.add(SdfIconMaterial::new(
            ICON_ELEV_CHEVRON,
            init_col,
            LIN_OBSIDIAN_DEEP,
        ));

        commands
            .spawn((
                DiegeticMarkerRoot { slot },
                PickingBehavior::IGNORE,
                GlobalZIndex(5),
                Node {
                    position_type: PositionType::Absolute,
                    left: Val::Px(0.0),
                    top: Val::Px(0.0),
                    flex_direction: FlexDirection::Row,
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(5.0),
                    padding: UiRect::axes(Val::Px(6.0), Val::Px(2.0)),
                    display: Display::None,
                    ..default()
                },
                BackgroundColor(Color::srgba(0.012, 0.018, 0.030, 0.68)),
            ))
            .with_children(|m| {
                m.spawn((
                    DiegeticMarkerIcon {
                        slot,
                        mat_handle: icon_mat.clone(),
                    },
                    MaterialNode(icon_mat),
                    PickingBehavior::IGNORE,
                    Node {
                        width: Val::Px(if slot == 0 { 16.0 } else { 13.0 }),
                        height: Val::Px(if slot == 0 { 16.0 } else { 13.0 }),
                        ..default()
                    },
                ));

                m.spawn((
                    DiegeticMarkerElev {
                        slot,
                        mat_handle: elev_mat.clone(),
                    },
                    MaterialNode(elev_mat),
                    PickingBehavior::IGNORE,
                    Node {
                        width: Val::Px(10.0),
                        height: Val::Px(10.0),
                        display: Display::None,
                        ..default()
                    },
                ));

                m.spawn((
                    DiegeticMarkerText { slot },
                    PickingBehavior::IGNORE,
                    Text::new(""),
                    TextFont {
                        font: fonts.bold.clone(),
                        font_size: if slot == 0 { 12.5 } else { 11.5 },
                        ..default()
                    },
                    TextColor(COL_TEXT_PRIMARY),
                ));
            });
    }
}

#[derive(Clone)]
struct ProjectedMarker {
    slot: usize,
    priority: u8, // 0 = Downed Revive (highest), 1 = Objective/Warden, 2 = Healthy Squad
    screen_pos: Vec2,
    icon_id: f32,
    icon_angle: f32,
    icon_color: LinearRgba,
    text_color: Color,
    label: String,
    opacity: f32,
    is_alert: bool,
    bleedout_ratio: f32,
    elev_dir: i8, // -1 down, 0 same floor, +1 up
}

/// Projects 3D objective & squad markers into dynamic viewport space, computes off-screen edge
/// arrows, applies center-reticle proximity fade, and resolves screen-space stacking collisions.
/// Strictly <= 10 parameters.
pub fn update_world_space_markers(
    state: Res<GameWorldState>,
    settings: Res<MatchSettings>,
    map: Res<FacilityMap>,
    cam_q: Query<(&Camera, &GlobalTransform), With<MainCamera>>,
    zombies: Query<&ZombieEntity>,
    mut icon_mats: ResMut<Assets<SdfIconMaterial>>,
    mut root_q: Query<(&DiegeticMarkerRoot, &mut Node, &mut BackgroundColor), Without<DiegeticMarkerElev>>,
    icon_q: Query<&DiegeticMarkerIcon>,
    mut elev_q: Query<(&DiegeticMarkerElev, &mut Node), Without<DiegeticMarkerRoot>>,
    mut text_q: Query<(&DiegeticMarkerText, &mut Text, &mut TextColor)>,
) {
    let active = state.mode != GameMode::Title && !state.paused && !state.operators.is_empty();
    if !active {
        for (_, mut n, _) in root_q.iter_mut() {
            n.display = Display::None;
        }
        return;
    }

    let Ok((camera, cam_gtf)) = cam_q.get_single() else {
        return;
    };
    let vp_size = camera
        .logical_viewport_size()
        .unwrap_or(Vec2::new(1440.0, 900.0));
    let vp_center = vp_size * 0.5;
    let cam_pos = cam_gtf.translation();
    let cam_fwd = cam_gtf.forward().as_vec3();
    let cam_right = cam_gtf.right().as_vec3();
    let cam_up = cam_gtf.up().as_vec3();
    let hud_op = settings.hud_opacity.clamp(0.50, 1.0);

    let obs_idx = if state.cam_idx < state.operators.len() {
        state.cam_idx
    } else {
        0
    };
    let obs_y = state.operators[obs_idx].pos.y;

    // Safe viewport margins keeping markers strictly outside corner HUD & Boss Bar
    let safe_min_x = (vp_size.x * 0.06).max(36.0);
    let safe_max_x = (vp_size.x * 0.94 - 96.0).max(safe_min_x + 40.0);
    let safe_min_y = if state.warden_hp_ratio > 0.0 {
        118.0
    } else {
        (vp_size.y * 0.09).max(62.0)
    };
    let safe_max_y = (vp_size.y * 0.85).max(safe_min_y + 40.0);

    let mut projected: Vec<ProjectedMarker> = Vec::with_capacity(5);

    // Helper closure: clamp a screen point away from all 4 reserved corner HUD plates
    let clamp_away_from_corners = |mut p: Vec2| -> Vec2 {
        p.x = p.x.clamp(safe_min_x, safe_max_x);
        p.y = p.y.clamp(safe_min_y, safe_max_y);
        // Top-left Squad plate exclusion (~326 x 240)
        if p.x < 330.0 && p.y < 248.0 {
            if (330.0 - p.x) < (248.0 - p.y) {
                p.x = 330.0;
            } else {
                p.y = 248.0;
            }
        }
        // Top-right TarMAC + Killfeed exclusion (compact height in Solo1Ai, none in PlaySolo)
        let tr_excl_h = if state.mode == GameMode::Solo1Ai { 96.0 } else { 215.0 };
        if state.mode != GameMode::PlaySolo && p.x > vp_size.x - 365.0 && p.y < tr_excl_h {
            p.x = (vp_size.x - 365.0).max(safe_min_x);
        }
        // Bottom-left Vitals + Perk Tray exclusion (~385 x 205)
        if p.x < 390.0 && p.y > vp_size.y - 210.0 {
            p.y = (vp_size.y - 210.0).min(safe_max_y);
        }
        // Bottom-right Ammo + Field exclusion (~335 x 195)
        if p.x > vp_size.x - 355.0 && p.y > vp_size.y - 200.0 {
            p.y = (vp_size.y - 200.0).min(safe_max_y);
        }
        p
    };

    // Helper closure: compute on-screen or off-screen edge arrow projection
    let project_target = |world_pos: Vec3, allow_offscreen: bool| -> Option<(Vec2, bool, f32)> {
        let to_t = world_pos - cam_pos;
        let in_front = to_t.dot(cam_fwd) > 0.15;
        if in_front {
            if let Ok(vp) = camera.world_to_viewport(cam_gtf, world_pos) {
                if vp.x >= safe_min_x
                    && vp.x <= safe_max_x
                    && vp.y >= safe_min_y
                    && vp.y <= safe_max_y
                {
                    return Some((clamp_away_from_corners(vp - Vec2::new(42.0, 14.0)), false, 0.0));
                }
            }
        }
        if !allow_offscreen {
            return None;
        }
        // Off-screen directional ellipse projection + arrow angle (0=UP, +PI/2=RIGHT, PI=DOWN, -PI/2=LEFT)
        let dir_x = to_t.dot(cam_right);
        let dir_y = -to_t.dot(cam_up); // +Y down in Bevy UI
        let mut dir_2d = Vec2::new(dir_x, dir_y);
        if dir_2d.length_squared() < 1e-4 {
            dir_2d = Vec2::new(0.0, 1.0);
        } else {
            dir_2d = dir_2d.normalize();
        }
        let edge_rx = (vp_size.x * 0.42).min(560.0);
        let edge_ry = (vp_size.y * 0.36).min(300.0);
        let raw_edge = vp_center + Vec2::new(dir_2d.x * edge_rx, dir_2d.y * edge_ry) - Vec2::new(42.0, 12.0);
        let angle = f32::atan2(dir_2d.x, -dir_2d.y);
        Some((clamp_away_from_corners(raw_edge), true, angle))
    };

    // -------------------------------------------------------------------------
    // 1. Primary 3D Objective Marker (always tracks on-screen OR off-screen edge!)
    // -------------------------------------------------------------------------
    let (obj_world, obj_label, obj_icon, obj_col, obj_lin, is_boss_obj) = match state.mission_stage {
        0 => (
            Some(Vec3::new(
                map.data.power_switch.x,
                map.data.power_switch.y + 2.0,
                map.data.power_switch.z,
            )),
            "POWER",
            ICON_POWER_BOLT,
            COL_AMBER,
            LIN_AMBER,
            false,
        ),
        1 => {
            let rel = state
                .relays
                .iter()
                .find(|r| r.state == 2)
                .or_else(|| state.relays.iter().find(|r| r.state == 1));
            (
                rel.map(|r| r.pos + Vec3::Y * 2.3),
                "RELAY",
                ICON_RELAY_BEACON,
                COL_ICE_CYAN,
                LIN_ICE_CYAN,
                false,
            )
        }
        2 => {
            let boss_p = zombies
                .iter()
                .find(|z| z.kind == ZombieKind::WardenBoss && z.alive && z.hp > 0.0)
                .map(|z| z.pos + Vec3::Y * 3.15);
            (
                boss_p,
                "WARDEN",
                ICON_WARDEN_SKULL,
                COL_CRIMSON_HOT,
                LIN_CRIMSON,
                true,
            )
        }
        _ => (
            Some(Vec3::new(
                map.data.pack_a_punch.x,
                map.data.pack_a_punch.y + 2.4,
                map.data.pack_a_punch.z,
            )),
            "PACK-A-PUNCH",
            ICON_PAP_STAR,
            COL_AETHER,
            LIN_AETHER,
            false,
        ),
    };

    if let Some(wp) = obj_world {
        let dist = (wp - cam_pos).length();
        if dist > 3.0 {
            if let Some((sp, is_off, ang)) = project_target(wp, true) {
                let dy = wp.y - (obs_y + 1.6);
                let elev = if dy > 2.4 {
                    1
                } else if dy < -2.4 {
                    -1
                } else {
                    0
                };
                let center_d = ((sp + Vec2::new(42.0, 12.0)) - vp_center).length();
                let aim_fade = if !is_off && center_d < 115.0 {
                    0.35 + (center_d / 115.0) * 0.65
                } else {
                    1.0
                };
                projected.push(ProjectedMarker {
                    slot: 0,
                    priority: 1,
                    screen_pos: sp,
                    icon_id: if is_off { ICON_OFFSCREEN_ARROW } else { obj_icon },
                    icon_angle: if is_off { ang } else { 0.0 },
                    icon_color: obj_lin,
                    text_color: obj_col,
                    label: format!("{}  {:.0}m", obj_label, dist),
                    opacity: aim_fade * hud_op,
                    is_alert: is_boss_obj,
                    bleedout_ratio: 1.0,
                    elev_dir: if is_off { 0 } else { elev },
                });
            }
        }
    }

    // -------------------------------------------------------------------------
    // 2. Squadmate IFF & High-Priority Downed Revive Markers (slots 1..=4)
    // -------------------------------------------------------------------------
    let show_self = state.cam_idx == 4;
    for (i, op) in state.operators.iter().enumerate().take(4) {
        if !show_self && i == state.cam_idx {
            continue;
        }
        let wp = op.pos + Vec3::Y * 2.18;
        let dist = (wp - cam_pos).length();
        if !op.is_downed && dist > 42.0 {
            continue;
        }
        if let Some((sp, is_off, ang)) = project_target(wp, op.is_downed) {
            let dy = op.pos.y - obs_y;
            let elev = if dy > 2.2 {
                1
            } else if dy < -2.2 {
                -1
            } else {
                0
            };
            let center_d = ((sp + Vec2::new(40.0, 12.0)) - vp_center).length();
            let aim_fade = if !op.is_downed && !is_off && center_d < 115.0 {
                0.28 + (center_d / 115.0) * 0.72
            } else {
                1.0
            };
            let sq_lin = SQUAD_LINEAR[i];
            projected.push(ProjectedMarker {
                slot: i + 1,
                priority: if op.is_downed { 0 } else { 2 },
                screen_pos: sp,
                icon_id: if is_off {
                    ICON_OFFSCREEN_ARROW
                } else if op.is_downed {
                    ICON_REVIVE_CROSS
                } else {
                    ICON_OBJ_DIAMOND
                },
                icon_angle: if is_off { ang } else { 0.0 },
                icon_color: if op.is_downed { LIN_CRIMSON } else { sq_lin },
                text_color: if op.is_downed {
                    COL_CRIMSON_HOT
                } else {
                    COL_TEXT_PRIMARY
                },
                label: if op.is_downed {
                    format!("REVIVE {}  {:.0}m", op.callsign, dist)
                } else {
                    format!("{}  {:.0}m", op.callsign, dist)
                },
                opacity: aim_fade * hud_op,
                is_alert: op.is_downed,
                bleedout_ratio: (op.bleedout_timer / 30.0).clamp(0.0, 1.0),
                elev_dir: if is_off { 0 } else { elev },
            });
        }
    }

    // -------------------------------------------------------------------------
    // 3. O(N^2) Screen-Space Anti-Stacking Repulsion (fixes Warden/Delta overlap!)
    // -------------------------------------------------------------------------
    projected.sort_by_key(|m| m.priority);
    for i in 1..projected.len() {
        for j in 0..i {
            let dx = (projected[i].screen_pos.x - projected[j].screen_pos.x).abs();
            let dy = projected[i].screen_pos.y - projected[j].screen_pos.y;
            if dx < 96.0 && dy.abs() < 26.0 {
                let push = if dy >= 0.0 { 28.0 - dy } else { -28.0 - dy };
                projected[i].screen_pos.y =
                    (projected[i].screen_pos.y + push).clamp(safe_min_y, safe_max_y);
            }
        }
    }

    // -------------------------------------------------------------------------
    // 4. Write Projected Marker Transforms, SDF Icons, Elevation Chevrons & Text
    // -------------------------------------------------------------------------
    let find_slot = |slot: usize| projected.iter().find(|m| m.slot == slot);

    for (mr, mut node, mut bg) in root_q.iter_mut() {
        if let Some(m) = find_slot(mr.slot) {
            node.display = Display::Flex;
            node.left = Val::Px(m.screen_pos.x);
            node.top = Val::Px(m.screen_pos.y);
            *bg = BackgroundColor(Color::srgba(0.012, 0.018, 0.030, 0.68 * m.opacity));
        } else {
            node.display = Display::None;
        }
    }

    for ic in icon_q.iter() {
        if let Some(m) = find_slot(ic.slot) {
            if let Some(mat) = icon_mats.get_mut(&ic.mat_handle) {
                mat.uniform.primary_color = m.icon_color;
                mat.uniform.params.x = m.icon_id;
                mat.uniform.params.y = m.icon_angle;
                mat.uniform.params.w = if m.is_alert { 2.0 } else { 1.0 };
                mat.uniform.extra.z = m.bleedout_ratio;
                mat.uniform.extra.w = m.opacity;
            }
        }
    }

    for (el, mut node) in elev_q.iter_mut() {
        if let Some(m) = find_slot(el.slot) {
            if m.elev_dir != 0 {
                node.display = Display::Flex;
                if let Some(mat) = icon_mats.get_mut(&el.mat_handle) {
                    mat.uniform.primary_color = m.icon_color;
                    mat.uniform.params.y = if m.elev_dir > 0 {
                        0.0
                    } else {
                        std::f32::consts::PI
                    };
                    mat.uniform.extra.w = m.opacity;
                }
            } else {
                node.display = Display::None;
            }
        } else {
            node.display = Display::None;
        }
    }

    for (mt, mut txt, mut tc) in text_q.iter_mut() {
        if let Some(m) = find_slot(mt.slot) {
            **txt = m.label.clone();
            *tc = TextColor(m.text_color.with_alpha(m.opacity));
        }
    }
}
