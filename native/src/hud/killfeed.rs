use bevy::prelude::*;

use crate::core::state::{GameMode, GameWorldState, MatchSettings};
use crate::hud::materials::SdfIconMaterial;
use crate::hud::motion::HudMotionState;
use crate::hud::theme::*;

#[derive(Component)]
pub struct HudKillfeedContainer;

#[derive(Component)]
pub struct HudKillfeedRow(pub usize);

#[derive(Component)]
pub struct HudKillfeedKiller(pub usize);

#[derive(Component)]
pub struct HudKillfeedWeapon(pub usize);

#[derive(Component)]
pub struct HudKillfeedVictim(pub usize);

#[derive(Component)]
pub struct HudKillfeedCritIcon {
    pub row: usize,
    pub mat_handle: Handle<SdfIconMaterial>,
}

pub fn spawn_killfeed(
    commands: &mut Commands,
    fonts: &UiFonts,
    icon_mats: &mut Assets<SdfIconMaterial>,
) {
    commands
        .spawn((
            HudKillfeedContainer,
            PickingBehavior::IGNORE,
            GlobalZIndex(11),
            Node {
                position_type: PositionType::Absolute,
                right: Val::Px(26.0),
                top: Val::Px(206.0),
                flex_direction: FlexDirection::Column,
                align_items: AlignItems::FlexEnd,
                row_gap: Val::Px(4.0),
                display: Display::None,
                ..default()
            },
        ))
        .with_children(|kf| {
            for i in 0..4 {
                let crit_mat = icon_mats.add(SdfIconMaterial::new(
                    ICON_WARDEN_SKULL,
                    LIN_CRIMSON,
                    LIN_OBSIDIAN_DEEP,
                ));
                kf.spawn((
                    HudKillfeedRow(i),
                    PickingBehavior::IGNORE,
                    Node {
                        padding: UiRect::axes(Val::Px(10.0), Val::Px(4.0)),
                        border: UiRect::right(Val::Px(3.0)),
                        flex_direction: FlexDirection::Row,
                        align_items: AlignItems::Center,
                        column_gap: Val::Px(7.0),
                        display: Display::None,
                        ..default()
                    },
                    BackgroundColor(Color::srgba(0.012, 0.018, 0.030, 0.80)),
                    BorderColor(COL_CRIMSON),
                ))
                .with_children(|r| {
                    r.spawn((
                        HudKillfeedKiller(i),
                        PickingBehavior::IGNORE,
                        Text::new("ALPHA"),
                        TextFont {
                            font: fonts.bold.clone(),
                            font_size: 13.0,
                            ..default()
                        },
                        TextColor(COL_ICE_CYAN),
                    ));
                    r.spawn((
                        HudKillfeedWeapon(i),
                        PickingBehavior::IGNORE,
                        Text::new("[M14]"),
                        TextFont {
                            font: fonts.ui.clone(),
                            font_size: 12.0,
                            ..default()
                        },
                        TextColor(COL_TEXT_SECONDARY),
                    ));
                    r.spawn((
                        HudKillfeedCritIcon {
                            row: i,
                            mat_handle: crit_mat.clone(),
                        },
                        MaterialNode(crit_mat),
                        PickingBehavior::IGNORE,
                        Node {
                            width: Val::Px(14.0),
                            height: Val::Px(14.0),
                            display: Display::None,
                            ..default()
                        },
                    ));
                    r.spawn((
                        HudKillfeedVictim(i),
                        PickingBehavior::IGNORE,
                        Text::new("HAZMAT TROOPER"),
                        TextFont {
                            font: fonts.bold.clone(),
                            font_size: 13.0,
                            ..default()
                        },
                        TextColor(COL_TEXT_PRIMARY),
                    ));
                });
            }
        });
}

/// Updates animated structured Killfeed rows with dynamic top offset synced to TarMAC drawer.
/// Strictly <= 8 parameters.
pub fn update_killfeed_hud(
    state: Res<GameWorldState>,
    settings: Res<MatchSettings>,
    motion: Res<HudMotionState>,
    mut icon_mats: ResMut<Assets<SdfIconMaterial>>,
    mut container_q: Query<&mut Node, (With<HudKillfeedContainer>, Without<HudKillfeedRow>, Without<HudKillfeedCritIcon>)>,
    mut rows_q: Query<(&HudKillfeedRow, &mut Node, &mut BackgroundColor, &mut BorderColor), (Without<HudKillfeedContainer>, Without<HudKillfeedCritIcon>)>,
    mut crit_q: Query<(&HudKillfeedCritIcon, &mut Node), (Without<HudKillfeedContainer>, Without<HudKillfeedRow>)>,
    mut texts_q: Query<
        (
            &mut Text,
            &mut TextColor,
            Option<&HudKillfeedKiller>,
            Option<&HudKillfeedWeapon>,
            Option<&HudKillfeedVictim>,
        ),
    >,
) {
    let show = state.mode != GameMode::Title;
    if let Ok(mut cn) = container_q.get_single_mut() {
        cn.display = if show { Display::Flex } else { Display::None };
        let is_solo_ai = state.mode == GameMode::Solo1Ai || state.operators.len() <= 1;
        let tarmac_expanded = state.mode != GameMode::PlaySolo && settings.show_tarmac_hud;
        let target_top = if state.mode == GameMode::PlaySolo {
            22.0
        } else if tarmac_expanded {
            let base = if is_solo_ai { 104.0 } else { 206.0 };
            base - motion.tarmac_collapse_spring.value * (base - 64.0)
        } else {
            64.0
        };
        cn.top = Val::Px(target_top);
    }
    if !show {
        return;
    }

    let hud_op = settings.hud_opacity.clamp(0.50, 1.0);

    for (row, mut node, mut bg, mut bd) in rows_q.iter_mut() {
        if let Some(entry) = motion.killfeed.get(row.0) {
            node.display = Display::Flex;
            let slide_in = 1.0 - (entry.age / 0.18).clamp(0.0, 1.0);
            let ease_slide = slide_in * slide_in;
            node.margin.right = Val::Px(-ease_slide * 24.0);
            let fade = (entry.ttl / 0.85).clamp(0.0, 1.0) * hud_op;
            *bg = BackgroundColor(Color::srgba(0.012, 0.018, 0.030, 0.80 * fade));
            let accent = if entry.is_headshot {
                COL_CRIMSON_HOT
            } else {
                entry.killer_color
            };
            *bd = BorderColor(accent.with_alpha(fade));
        } else {
            node.display = Display::None;
        }
    }

    for (crit, mut node) in crit_q.iter_mut() {
        if let Some(entry) = motion.killfeed.get(crit.row) {
            let fade = (entry.ttl / 0.85).clamp(0.0, 1.0) * hud_op;
            node.display = if entry.is_headshot {
                Display::Flex
            } else {
                Display::None
            };
            if let Some(m) = icon_mats.get_mut(&crit.mat_handle) {
                m.uniform.extra.w = fade;
            }
        } else {
            node.display = Display::None;
        }
    }

    for (mut txt, mut tc, is_k, is_w, is_v) in texts_q.iter_mut() {
        if let Some(k) = is_k {
            if let Some(e) = motion.killfeed.get(k.0) {
                let fade = (e.ttl / 0.85).clamp(0.0, 1.0) * hud_op;
                **txt = e.killer_callsign.into();
                *tc = TextColor(e.killer_color.with_alpha(fade));
            }
        } else if let Some(w) = is_w {
            if let Some(e) = motion.killfeed.get(w.0) {
                let fade = (e.ttl / 0.85).clamp(0.0, 1.0) * hud_op;
                **txt = format!("[{}]", e.weapon_short);
                *tc = TextColor(COL_TEXT_SECONDARY.with_alpha(fade));
            }
        } else if let Some(v) = is_v {
            if let Some(e) = motion.killfeed.get(v.0) {
                let fade = (e.ttl / 0.85).clamp(0.0, 1.0) * hud_op;
                **txt = e.victim_label.into();
                let col = if e.is_headshot {
                    Color::srgb(1.0, 0.72, 0.68)
                } else {
                    COL_TEXT_PRIMARY
                };
                *tc = TextColor(col.with_alpha(fade));
            }
        }
    }
}
