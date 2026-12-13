use bevy::prelude::*;

use crate::core::state::{AiIntentTag, AiTelemetry, GameMode, GameWorldState, MatchSettings};
use crate::hud::materials::HudShaderHandles;
use crate::hud::motion::HudMotionState;
use crate::hud::theme::*;

#[derive(Component)]
pub struct HudTarmacDrawerRoot;

#[derive(Component)]
pub struct HudTarmacCollapsedTab;

#[derive(Component)]
pub struct HudTarmacTabLabel;

#[derive(Component)]
pub struct HudTarmacBrainLabel;

#[derive(Component)]
pub struct HudTarmacColHeader;

#[derive(Component)]
pub struct HudTarmacRow(pub usize);

#[derive(Component)]
pub struct HudTarmacSoloRow;

#[derive(Component)]
pub struct HudTarmacSoloIntent;

#[derive(Component)]
pub struct HudTarmacSoloMeta;

#[derive(Component)]
pub struct HudTarmacCellBg {
    pub r: usize,
    pub c: usize,
}

#[derive(Component)]
pub struct HudTarmacCellText {
    pub r: usize,
    pub c: usize,
}

#[derive(Component)]
pub struct HudTarmacIntentText(pub usize);

pub fn spawn_tarmac_drawer(
    commands: &mut Commands,
    fonts: &UiFonts,
    handles: &HudShaderHandles,
) {
    // Collapsed 1-line tab pill (visible when TarMAC drawer is slid shut via [N])
    commands
        .spawn((
            HudTarmacCollapsedTab,
            PickingBehavior::IGNORE,
            GlobalZIndex(11),
            Node {
                position_type: PositionType::Absolute,
                right: Val::Px(26.0),
                top: Val::Px(22.0),
                padding: UiRect::axes(Val::Px(12.0), Val::Px(6.0)),
                border: UiRect::left(Val::Px(3.0)),
                flex_direction: FlexDirection::Row,
                align_items: AlignItems::Center,
                column_gap: Val::Px(8.0),
                display: Display::None,
                ..default()
            },
            BackgroundColor(Color::srgba(0.012, 0.020, 0.034, 0.84)),
            BorderColor(COL_ICE_CYAN),
        ))
        .with_children(|tab| {
            tab.spawn((
                HudTarmacTabLabel,
                PickingBehavior::IGNORE,
                Text::new("[N] TARMAC 4x4"),
                TextFont {
                    font: fonts.bold.clone(),
                    font_size: 12.5,
                    ..default()
                },
                TextColor(COL_ICE_CYAN),
            ));
        });

    // Expanded Obsidian Chamfered TarMAC 4x4 Neural Attention Drawer
    commands
        .spawn((
            HudTarmacDrawerRoot,
            MaterialNode(handles.tarmac_plate.clone()),
            PickingBehavior::IGNORE,
            GlobalZIndex(11),
            Node {
                position_type: PositionType::Absolute,
                right: Val::Px(26.0),
                top: Val::Px(22.0),
                width: Val::Px(308.0),
                padding: UiRect {
                    left: Val::Px(14.0),
                    right: Val::Px(14.0),
                    top: Val::Px(10.0),
                    bottom: Val::Px(12.0),
                },
                flex_direction: FlexDirection::Column,
                row_gap: Val::Px(4.0),
                display: Display::None,
                ..default()
            },
        ))
        .with_children(|tm| {
            // Header row: Generation label + [N] collapse hint
            tm.spawn((
                PickingBehavior::IGNORE,
                Node {
                    width: Val::Percent(100.0),
                    flex_direction: FlexDirection::Row,
                    justify_content: JustifyContent::SpaceBetween,
                    align_items: AlignItems::Center,
                    margin: UiRect::bottom(Val::Px(2.0)),
                    ..default()
                },
            ))
            .with_children(|hdr| {
                hdr.spawn((
                    HudTarmacBrainLabel,
                    PickingBehavior::IGNORE,
                    Text::new("TARMAC 4x4  //  GEN 550 v5"),
                    TextFont {
                        font: fonts.bold.clone(),
                        font_size: 13.0,
                        ..default()
                    },
                    TextColor(COL_ICE_CYAN),
                ));
                hdr.spawn((
                    PickingBehavior::IGNORE,
                    Text::new("[N]"),
                    TextFont {
                        font: fonts.bold.clone(),
                        font_size: 12.0,
                        ..default()
                    },
                    TextColor(COL_TEXT_MUTED),
                ));
            });

            // Column Header Row: FROM\TO + ALP / BRV / CHR / DLT + INTENT (4-operator squad modes only)
            tm.spawn((
                HudTarmacColHeader,
                PickingBehavior::IGNORE,
                Node {
                    width: Val::Percent(100.0),
                    flex_direction: FlexDirection::Row,
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(3.0),
                    ..default()
                },
            ))
            .with_children(|chdr| {
                chdr.spawn((
                    PickingBehavior::IGNORE,
                    Text::new("ATTN"),
                    TextFont {
                        font: fonts.bold.clone(),
                        font_size: 11.5,
                        ..default()
                    },
                    TextColor(COL_TEXT_MUTED),
                    Node {
                        width: Val::Px(30.0),
                        ..default()
                    },
                ));
                for c in 0..4 {
                    chdr.spawn((
                        PickingBehavior::IGNORE,
                        Node {
                            flex_grow: 1.0,
                            flex_basis: Val::Px(0.0),
                            justify_content: JustifyContent::Center,
                            align_items: AlignItems::Center,
                            ..default()
                        },
                    ))
                    .with_children(|col_cell| {
                        col_cell.spawn((
                            PickingBehavior::IGNORE,
                            Text::new(SQUAD_TAGS[c]),
                            TextFont {
                                font: fonts.bold.clone(),
                                font_size: 11.5,
                                ..default()
                            },
                            TextColor(SQUAD_COLORS[c]),
                        ));
                    });
                }
                chdr.spawn((
                    PickingBehavior::IGNORE,
                    Node {
                        width: Val::Px(64.0),
                        justify_content: JustifyContent::FlexEnd,
                        ..default()
                    },
                ))
                .with_children(|ih| {
                    ih.spawn((
                        PickingBehavior::IGNORE,
                        Text::new("INTENT"),
                        TextFont {
                            font: fonts.bold.clone(),
                            font_size: 11.5,
                            ..default()
                        },
                        TextColor(COL_TEXT_MUTED),
                    ));
                });
            });

            // Compact 1-Row Solo Neural AI Telemetry Strip (Solo1Ai mode only — zero phantom squad rows!)
            tm.spawn((
                HudTarmacSoloRow,
                PickingBehavior::IGNORE,
                Node {
                    width: Val::Percent(100.0),
                    flex_direction: FlexDirection::Row,
                    justify_content: JustifyContent::SpaceBetween,
                    align_items: AlignItems::Center,
                    padding: UiRect::axes(Val::Px(8.0), Val::Px(5.0)),
                    border: UiRect::left(Val::Px(3.0)),
                    display: Display::None,
                    ..default()
                },
                BackgroundColor(Color::srgba(0.03, 0.09, 0.16, 0.72)),
                BorderColor(SQUAD_COLORS[0]),
            ))
            .with_children(|solo| {
                solo.spawn((
                    PickingBehavior::IGNORE,
                    Node {
                        flex_direction: FlexDirection::Row,
                        align_items: AlignItems::Center,
                        column_gap: Val::Px(8.0),
                        ..default()
                    },
                ))
                .with_children(|left| {
                    left.spawn((
                        PickingBehavior::IGNORE,
                        Text::new("ALPHA"),
                        TextFont {
                            font: fonts.bold.clone(),
                            font_size: 12.5,
                            ..default()
                        },
                        TextColor(SQUAD_COLORS[0]),
                    ));
                    left.spawn((
                        HudTarmacSoloIntent,
                        PickingBehavior::IGNORE,
                        Text::new("PATROL"),
                        TextFont {
                            font: fonts.bold.clone(),
                            font_size: 12.5,
                            ..default()
                        },
                        TextColor(COL_TEXT_PRIMARY),
                    ));
                });

                solo.spawn((
                    HudTarmacSoloMeta,
                    PickingBehavior::IGNORE,
                    Text::new("CLEAR  //  AIM 0%"),
                    TextFont {
                        font: fonts.ui.clone(),
                        font_size: 12.0,
                        ..default()
                    },
                    TextColor(COL_TEXT_SECONDARY),
                ));
            });

            // 4x4 Heatmap Rows + Live Neural Intent Column (Coop3Ai / Squad4Ai)
            for r in 0..4 {
                tm.spawn((
                    HudTarmacRow(r),
                    PickingBehavior::IGNORE,
                    Node {
                        width: Val::Percent(100.0),
                        flex_direction: FlexDirection::Row,
                        align_items: AlignItems::Center,
                        column_gap: Val::Px(3.0),
                        ..default()
                    },
                ))
                .with_children(|row| {
                    row.spawn((
                        PickingBehavior::IGNORE,
                        Text::new(SQUAD_TAGS[r]),
                        TextFont {
                            font: fonts.bold.clone(),
                            font_size: 12.0,
                            ..default()
                        },
                        TextColor(SQUAD_COLORS[r]),
                        Node {
                            width: Val::Px(30.0),
                            ..default()
                        },
                    ));

                    for c in 0..4 {
                        row.spawn((
                            HudTarmacCellBg { r, c },
                            PickingBehavior::IGNORE,
                            Node {
                                flex_grow: 1.0,
                                flex_basis: Val::Px(0.0),
                                height: Val::Px(20.0),
                                justify_content: JustifyContent::Center,
                                align_items: AlignItems::Center,
                                border: UiRect::bottom(Val::Px(2.0)),
                                ..default()
                            },
                            BackgroundColor(Color::srgba(0.04, 0.14, 0.24, 0.65)),
                            BorderColor(Color::srgba(0.20, 0.78, 0.98, 0.30)),
                        ))
                        .with_children(|cell| {
                            cell.spawn((
                                HudTarmacCellText { r, c },
                                PickingBehavior::IGNORE,
                                Text::new("25%"),
                                TextFont {
                                    font: fonts.bold.clone(),
                                    font_size: 11.5,
                                    ..default()
                                },
                                TextColor(COL_TEXT_PRIMARY),
                            ));
                        });
                    }

                    // Live Neural Intent Tag (e.g., ENGAGING / OBJECTIVE / RELOAD / HUMAN)
                    row.spawn((
                        PickingBehavior::IGNORE,
                        Node {
                            width: Val::Px(64.0),
                            justify_content: JustifyContent::FlexEnd,
                            ..default()
                        },
                    ))
                    .with_children(|int_box| {
                        int_box.spawn((
                            HudTarmacIntentText(r),
                            PickingBehavior::IGNORE,
                            Text::new("PATROL"),
                            TextFont {
                                font: fonts.bold.clone(),
                                font_size: 11.5,
                                ..default()
                            },
                            TextColor(COL_TEXT_SECONDARY),
                        ));
                    });
                });
            }
        });
}

/// High-contrast 4-stop perceptual heatmap ramp for TarMAC attention weights.
fn tarmac_heat_colors(w: f32, is_peak: bool) -> (Color, Color, Color) {
    let w = w.clamp(0.0, 1.0);
    if is_peak && w >= 0.30 {
        // Dominant attention link: electric cyan-amber highlight!
        let bg = Color::srgba(0.14, 0.56, 0.78, (0.68 + w * 0.30).min(0.95));
        let border = if w >= 0.45 { COL_AMBER } else { COL_ICE_CYAN };
        (bg, border, Color::WHITE)
    } else if w >= 0.34 {
        (
            Color::srgba(0.10, 0.44, 0.68, 0.80),
            Color::srgba(0.24, 0.82, 0.98, 0.85),
            COL_TEXT_PRIMARY,
        )
    } else if w >= 0.20 {
        (
            Color::srgba(0.05, 0.22, 0.36, 0.68),
            Color::srgba(0.20, 0.66, 0.88, 0.45),
            Color::srgb(0.84, 0.90, 0.96),
        )
    } else {
        (
            Color::srgba(0.025, 0.065, 0.11, 0.54),
            Color::srgba(0.18, 0.34, 0.48, 0.24),
            COL_TEXT_MUTED,
        )
    }
}

fn intent_tag_color(tag: AiIntentTag) -> Color {
    match tag {
        AiIntentTag::Engaging => COL_CRIMSON_HOT,
        AiIntentTag::Objective => COL_AMBER,
        AiIntentTag::Reviving => COL_EMERALD,
        AiIntentTag::FieldSurge => COL_ICE_CYAN,
        AiIntentTag::Reloading => Color::srgb(0.95, 0.78, 0.36),
        AiIntentTag::Downed => COL_CRIMSON,
        AiIntentTag::Human => COL_ICE_CYAN,
        AiIntentTag::Sliding | AiIntentTag::Sprinting => COL_TEXT_PRIMARY,
        AiIntentTag::Patrol => COL_TEXT_SECONDARY,
    }
}

/// Animates collapsible `[N]` TarMAC drawer:
/// - `PlaySolo` / `Title`: completely hidden.
/// - `Solo1Ai`: compact 1-row Solo Neural AI telemetry card (zero phantom BRV/CHR/DLT 25% rows!).
/// - `Coop3Ai` / `Squad4Ai`: full 4x4 TarMAC attention heatmap + live `AiTelemetry` intents.
/// Strictly <= 8 parameters.
pub fn update_tarmac_drawer(
    real_time: Res<Time<Real>>,
    state: Res<GameWorldState>,
    settings: Res<MatchSettings>,
    telemetry: Res<AiTelemetry>,
    mut motion: ResMut<HudMotionState>,
    mut nodes_q: Query<
        (
            &mut Node,
            Option<&HudTarmacDrawerRoot>,
            Option<&HudTarmacCollapsedTab>,
            Option<&HudTarmacColHeader>,
            Option<&HudTarmacRow>,
            Option<&HudTarmacSoloRow>,
        ),
    >,
    mut cell_bg_q: Query<(&HudTarmacCellBg, &mut BackgroundColor, &mut BorderColor)>,
    mut texts_q: Query<
        (
            &mut Text,
            &mut TextColor,
            Option<&HudTarmacBrainLabel>,
            Option<&HudTarmacTabLabel>,
            Option<&HudTarmacCellText>,
            Option<&HudTarmacIntentText>,
            Option<&HudTarmacSoloIntent>,
            Option<&HudTarmacSoloMeta>,
        ),
    >,
) {
    let dt = real_time.delta_secs().clamp(0.0, 0.05);
    let enabled = !matches!(state.mode, GameMode::Title | GameMode::PlaySolo);
    let is_solo_ai = state.mode == GameMode::Solo1Ai || state.operators.len() <= 1;

    if !enabled {
        for (mut n, is_drawer, is_tab, _, _, _) in nodes_q.iter_mut() {
            if is_drawer.is_some() || is_tab.is_some() {
                n.display = Display::None;
            }
        }
        return;
    }

    motion.tarmac_collapse_spring.target = if settings.show_tarmac_hud { 0.0 } else { 1.0 };
    let c_t = motion.tarmac_collapse_spring.step(dt).clamp(0.0, 1.0);

    for (mut n, is_drawer, is_tab, is_hdr, row_opt, is_solo) in nodes_q.iter_mut() {
        if is_drawer.is_some() {
            n.display = if c_t < 0.98 { Display::Flex } else { Display::None };
            n.right = Val::Px(26.0 - c_t * 340.0);
        } else if is_tab.is_some() {
            n.display = if c_t > 0.65 { Display::Flex } else { Display::None };
        } else if is_hdr.is_some() {
            n.display = if is_solo_ai { Display::None } else { Display::Flex };
        } else if let Some(row) = row_opt {
            n.display = if !is_solo_ai && row.0 < state.operators.len() {
                Display::Flex
            } else {
                Display::None
            };
        } else if is_solo.is_some() {
            n.display = if is_solo_ai { Display::Flex } else { Display::None };
        }
    }

    if c_t >= 0.98 {
        for (mut txt, _, _, is_tab_lbl, _, _, _, _) in texts_q.iter_mut() {
            if is_tab_lbl.is_some() {
                **txt = if is_solo_ai {
                    "[N] TARMAC SOLO"
                } else {
                    "[N] TARMAC 4x4"
                }
                .into();
            }
        }
        return;
    }

    if !is_solo_ai {
        for (cell, mut bg, mut bd) in cell_bg_q.iter_mut() {
            let w = telemetry.attn_matrix[cell.r][cell.c];
            let is_peak = telemetry.attn_top_partner[cell.r] == cell.c;
            let (bg_c, bd_c, _) = tarmac_heat_colors(w, is_peak);
            *bg = BackgroundColor(bg_c);
            *bd = BorderColor(bd_c);
        }
    }

    let solo_bot = telemetry.bot_intent[0];
    let solo_meta = if solo_bot.nearest_threat_dist < 45.0 {
        format!(
            "THREAT {:.0}m  //  AIM {:.0}%",
            solo_bot.nearest_threat_dist,
            (solo_bot.head_align_score * 100.0).clamp(0.0, 100.0)
        )
    } else {
        format!(
            "CLEAR  //  AIM {:.0}%",
            (solo_bot.head_align_score * 100.0).clamp(0.0, 100.0)
        )
    };

    for (mut txt, mut tc, is_lbl, is_tab_lbl, cell_t, intent_t, is_solo_int, is_solo_meta) in
        texts_q.iter_mut()
    {
        if is_lbl.is_some() {
            **txt = if is_solo_ai {
                format!("TARMAC SOLO  //  GEN {} v5", telemetry.generation)
            } else {
                format!("TARMAC 4x4  //  GEN {} v5", telemetry.generation)
            };
        } else if is_tab_lbl.is_some() {
            **txt = if is_solo_ai {
                "[N] TARMAC SOLO"
            } else {
                "[N] TARMAC 4x4"
            }
            .into();
        } else if is_solo_int.is_some() {
            **txt = solo_bot.tag.label().into();
            *tc = TextColor(intent_tag_color(solo_bot.tag));
        } else if is_solo_meta.is_some() {
            **txt = solo_meta.clone();
        } else if !is_solo_ai {
            if let Some(ct) = cell_t {
                let w = telemetry.attn_matrix[ct.r][ct.c];
                let is_peak = telemetry.attn_top_partner[ct.r] == ct.c;
                let (_, _, text_c) = tarmac_heat_colors(w, is_peak);
                **txt = format!("{:.0}%", w * 100.0);
                *tc = TextColor(text_c);
            } else if let Some(it) = intent_t {
                let tag = telemetry.bot_intent[it.0].tag;
                **txt = tag.label().into();
                *tc = TextColor(intent_tag_color(tag));
            }
        }
    }
}
