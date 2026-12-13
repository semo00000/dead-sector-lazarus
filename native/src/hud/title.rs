use bevy::prelude::*;

use crate::core::events::UiCommandEvent;
use crate::core::proof_capture::ProofCaptureConfig;
use crate::core::state::{GameMode, GameWorldState, TitleUiState};
use crate::hud::materials::TacticalPanelMaterial;
use crate::hud::motion::{HudMotionState, UiSpring};
use crate::hud::theme::*;

#[derive(Component)]
pub struct TitleScreenRoot;

#[derive(Component)]
pub struct TitleModeBtn {
    pub index: usize,
    pub mode: GameMode,
    pub mat_handle: Handle<TacticalPanelMaterial>,
    pub hover_spring: UiSpring,
    pub was_pressed: bool,
}

#[derive(Component)]
pub struct TitleSettingsBtn {
    pub mat_handle: Handle<TacticalPanelMaterial>,
    pub hover_spring: UiSpring,
    pub was_pressed: bool,
}

#[derive(Resource, Default)]
pub struct TitleSelectionState {
    pub focused_index: usize,
}

pub fn spawn_title_screen(
    commands: &mut Commands,
    fonts: &UiFonts,
    panel_mats: &mut Assets<TacticalPanelMaterial>,
) {
    commands
        .spawn((
            TitleScreenRoot,
            PickingBehavior::IGNORE,
            GlobalZIndex(10),
            Node {
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                position_type: PositionType::Absolute,
                flex_direction: FlexDirection::Column,
                justify_content: JustifyContent::SpaceBetween,
                ..default()
            },
        ))
        .with_children(|root| {
            // -----------------------------------------------------------------
            // TOP MINIMALIST CLASSIFIED STATUS BAR
            // -----------------------------------------------------------------
            root.spawn((
                PickingBehavior::IGNORE,
                Node {
                    width: Val::Percent(100.0),
                    padding: UiRect {
                        left: Val::Px(54.0),
                        right: Val::Px(54.0),
                        top: Val::Px(28.0),
                        bottom: Val::Px(0.0),
                    },
                    flex_direction: FlexDirection::Row,
                    justify_content: JustifyContent::SpaceBetween,
                    align_items: AlignItems::Center,
                    ..default()
                },
            ))
            .with_children(|top| {
                top.spawn((
                    PickingBehavior::IGNORE,
                    Node {
                        flex_direction: FlexDirection::Row,
                        align_items: AlignItems::Center,
                        padding: UiRect::left(Val::Px(12.0)),
                        border: UiRect::left(Val::Px(3.0)),
                        ..default()
                    },
                    BorderColor(COL_CRIMSON),
                ))
                .with_children(|st| {
                    st.spawn((
                        PickingBehavior::IGNORE,
                        Text::new("FACILITY LAZARUS  //  SECTOR 04"),
                        TextFont {
                            font: fonts.bold.clone(),
                            font_size: 15.0,
                            ..default()
                        },
                        TextColor(COL_TEXT_PRIMARY),
                    ));
                });

                top.spawn((
                    PickingBehavior::IGNORE,
                    Node {
                        flex_direction: FlexDirection::Row,
                        align_items: AlignItems::Center,
                        column_gap: Val::Px(9.0),
                        ..default()
                    },
                ))
                .with_children(|rt| {
                    rt.spawn((
                        PickingBehavior::IGNORE,
                        Node {
                            width: Val::Px(7.0),
                            height: Val::Px(7.0),
                            ..default()
                        },
                        BackgroundColor(COL_ICE_CYAN),
                    ));
                    rt.spawn((
                        PickingBehavior::IGNORE,
                        Text::new("TARMAC 4x4 NEURAL SQUAD ONLINE"),
                        TextFont {
                            font: fonts.bold.clone(),
                            font_size: 14.5,
                            ..default()
                        },
                        TextColor(COL_ICE_CYAN),
                    ));
                });
            });

            // -----------------------------------------------------------------
            // LEFT-ANCHORED ASYMMETRIC CALL OF DUTY COMMAND STACK
            // Leaves right 65% live 3D Atrium & 4 armed operators unobstructed!
            // -----------------------------------------------------------------
            root.spawn((
                PickingBehavior::IGNORE,
                Node {
                    width: Val::Px(460.0),
                    padding: UiRect {
                        left: Val::Px(54.0),
                        right: Val::Px(0.0),
                        top: Val::Px(24.0),
                        bottom: Val::Px(0.0),
                    },
                    flex_direction: FlexDirection::Column,
                    align_items: AlignItems::FlexStart,
                    row_gap: Val::Px(12.0),
                    ..default()
                },
            ))
            .with_children(|col| {
                // Hero Wordmark Lockup (clean vertical rhythm, backed by left vignette scrim)
                col.spawn((
                    PickingBehavior::IGNORE,
                    Node {
                        flex_direction: FlexDirection::Column,
                        row_gap: Val::Px(2.0),
                        margin: UiRect::bottom(Val::Px(14.0)),
                        ..default()
                    },
                ))
                .with_children(|hdr| {
                    hdr.spawn((
                        PickingBehavior::IGNORE,
                        Node {
                            flex_direction: FlexDirection::Row,
                            align_items: AlignItems::Center,
                            column_gap: Val::Px(12.0),
                            ..default()
                        },
                    ))
                    .with_children(|sub| {
                        sub.spawn((
                            PickingBehavior::IGNORE,
                            Node {
                                width: Val::Px(42.0),
                                height: Val::Px(3.0),
                                ..default()
                            },
                            BackgroundColor(COL_CRIMSON),
                        ));
                        sub.spawn((
                            PickingBehavior::IGNORE,
                            Text::new("PROJECT LAZARUS"),
                            TextFont {
                                font: fonts.bold.clone(),
                                font_size: 19.0,
                                ..default()
                            },
                            TextColor(COL_CRIMSON),
                        ));
                    });

                    // Stacked tight AAA key-art wordmark ("DEAD" / "SECTOR") w/ crisp subtle drop-shadow
                    hdr.spawn((
                        PickingBehavior::IGNORE,
                        Node {
                            flex_direction: FlexDirection::Column,
                            align_items: AlignItems::FlexStart,
                            margin: UiRect::top(Val::Px(4.0)),
                            ..default()
                        },
                    ))
                    .with_children(|wm| {
                        for (line, bot_margin) in [("DEAD", -18.0_f32), ("SECTOR", 0.0_f32)] {
                            wm.spawn((
                                PickingBehavior::IGNORE,
                                Node {
                                    position_type: PositionType::Relative,
                                    margin: UiRect::bottom(Val::Px(bot_margin)),
                                    ..default()
                                },
                            ))
                            .with_children(|word| {
                                // Crisp offset obsidian shadow for depth over live Atrium lighting
                                word.spawn((
                                    PickingBehavior::IGNORE,
                                    Node {
                                        position_type: PositionType::Absolute,
                                        left: Val::Px(3.0),
                                        top: Val::Px(4.0),
                                        ..default()
                                    },
                                    Text::new(line),
                                    TextFont {
                                        font: fonts.display.clone(),
                                        font_size: 86.0,
                                        ..default()
                                    },
                                    TextColor(Color::srgba(0.0, 0.0, 0.0, 0.72)),
                                ));
                                word.spawn((
                                    PickingBehavior::IGNORE,
                                    Text::new(line),
                                    TextFont {
                                        font: fonts.display.clone(),
                                        font_size: 86.0,
                                        ..default()
                                    },
                                    TextColor(COL_TEXT_PRIMARY),
                                ));
                            });
                        }
                    });
                });

                // Mode CTAs: 1 Primary Hero Plate + 2 Crisp Secondary Mode Plates
                let modes: [(usize, &str, &str, &str, GameMode, bool, Color, LinearRgba, LinearRgba); 3] = [
                    (
                        0,
                        "01",
                        "CO-OP WITH 3 AI",
                        "Deploy as Alpha alongside 3 neural squadmates",
                        GameMode::Coop3Ai,
                        true,
                        COL_CRIMSON,
                        LIN_OBSIDIAN_CRIMSON,
                        LIN_CRIMSON,
                    ),
                    (
                        1,
                        "02",
                        "4-AI TARMAC SQUAD",
                        "Spectate the autonomous 4-operator raid",
                        GameMode::Squad4Ai,
                        false,
                        COL_ICE_CYAN,
                        LIN_OBSIDIAN_CYAN,
                        LIN_ICE_CYAN,
                    ),
                    (
                        2,
                        "03",
                        "PLAY SOLO",
                        "Enter the 3-floor black-site alone",
                        GameMode::PlaySolo,
                        false,
                        COL_TEXT_SECONDARY,
                        LIN_GUNMETAL,
                        LIN_STEEL,
                    ),
                ];

                for (idx, num, title, desc, mode, is_primary, acc_col, bg_lin, acc_lin) in modes {
                    let style_id = if is_primary { 0.0 } else { 1.0 };
                    let chamfer = if is_primary { 18.0 } else { 14.0 };
                    let card_mat = panel_mats.add(TacticalPanelMaterial::new(
                        bg_lin, acc_lin, chamfer, style_id,
                    ));
                    let w = if is_primary { 392.0 } else { 360.0 };
                    let pad_v = if is_primary { 18.0 } else { 13.0 };
                    let title_sz = if is_primary { 30.0 } else { 23.0 };
                    let desc_sz = if is_primary { 14.0 } else { 13.0 };

                    col.spawn((
                        Button,
                        TitleModeBtn {
                            index: idx,
                            mode,
                            mat_handle: card_mat.clone(),
                            hover_spring: UiSpring::new(if is_primary { 0.35 } else { 0.0 }, 22.0),
                            was_pressed: false,
                        },
                        MaterialNode(card_mat),
                        Node {
                            width: Val::Px(w),
                            padding: UiRect {
                                left: Val::Px(22.0),
                                right: Val::Px(20.0),
                                top: Val::Px(pad_v),
                                bottom: Val::Px(pad_v),
                            },
                            flex_direction: FlexDirection::Column,
                            row_gap: Val::Px(4.0),
                            ..default()
                        },
                    ))
                    .with_children(|card| {
                        card.spawn((
                            PickingBehavior::IGNORE,
                            Node {
                                width: Val::Percent(100.0),
                                flex_direction: FlexDirection::Row,
                                justify_content: JustifyContent::SpaceBetween,
                                align_items: AlignItems::Center,
                                ..default()
                            },
                        ))
                        .with_children(|top_r| {
                            top_r.spawn((
                                PickingBehavior::IGNORE,
                                Text::new(title),
                                TextFont {
                                    font: fonts.cond.clone(),
                                    font_size: title_sz,
                                    ..default()
                                },
                                TextColor(COL_TEXT_PRIMARY),
                            ));
                            top_r.spawn((
                                PickingBehavior::IGNORE,
                                Text::new(num),
                                TextFont {
                                    font: fonts.bold.clone(),
                                    font_size: 15.0,
                                    ..default()
                                },
                                TextColor(acc_col),
                            ));
                        });

                        card.spawn((
                            PickingBehavior::IGNORE,
                            Text::new(desc),
                            TextFont {
                                font: fonts.ui.clone(),
                                font_size: desc_sz,
                                ..default()
                            },
                            TextColor(if is_primary {
                                Color::srgb(0.82, 0.86, 0.91)
                            } else {
                                COL_TEXT_SECONDARY
                            }),
                        ));
                    });
                }

                // Compact Settings Trigger Button directly below mode stack
                let settings_mat = panel_mats.add(TacticalPanelMaterial::new(
                    LIN_OBSIDIAN_DEEP,
                    LIN_STEEL,
                    10.0,
                    3.0,
                ));
                col.spawn((
                    Button,
                    TitleSettingsBtn {
                        mat_handle: settings_mat.clone(),
                        hover_spring: UiSpring::new(0.0, 22.0),
                        was_pressed: false,
                    },
                    MaterialNode(settings_mat),
                    Node {
                        width: Val::Px(204.0),
                        margin: UiRect::top(Val::Px(6.0)),
                        padding: UiRect::axes(Val::Px(16.0), Val::Px(9.0)),
                        flex_direction: FlexDirection::Row,
                        justify_content: JustifyContent::SpaceBetween,
                        align_items: AlignItems::Center,
                        ..default()
                    },
                ))
                .with_children(|btn| {
                    btn.spawn((
                        PickingBehavior::IGNORE,
                        Text::new("SETTINGS"),
                        TextFont {
                            font: fonts.bold.clone(),
                            font_size: 15.0,
                            ..default()
                        },
                        TextColor(COL_TEXT_PRIMARY),
                    ));
                    btn.spawn((
                        PickingBehavior::IGNORE,
                        Text::new("[ESC]"),
                        TextFont {
                            font: fonts.bold.clone(),
                            font_size: 12.5,
                            ..default()
                        },
                        TextColor(COL_TEXT_SECONDARY),
                    ));
                });
            });

            // -----------------------------------------------------------------
            // BOTTOM CRISP KEYCAP PILL FOOTER
            // -----------------------------------------------------------------
            root.spawn((
                PickingBehavior::IGNORE,
                Node {
                    width: Val::Percent(100.0),
                    padding: UiRect {
                        left: Val::Px(54.0),
                        right: Val::Px(54.0),
                        top: Val::Px(0.0),
                        bottom: Val::Px(26.0),
                    },
                    flex_direction: FlexDirection::Row,
                    justify_content: JustifyContent::SpaceBetween,
                    align_items: AlignItems::Center,
                    ..default()
                },
            ))
            .with_children(|foot| {
                foot.spawn((
                    PickingBehavior::IGNORE,
                    Node {
                        flex_direction: FlexDirection::Row,
                        align_items: AlignItems::Center,
                        column_gap: Val::Px(16.0),
                        ..default()
                    },
                ))
                .with_children(|keys_row| {
                    spawn_keycap_hint(keys_row, fonts, "WASD", "MOVE", COL_KEYCAP_BORDER);
                    spawn_keycap_hint(keys_row, fonts, "SHIFT", "SPRINT", COL_KEYCAP_BORDER);
                    spawn_keycap_hint(keys_row, fonts, "C", "SLIDE", COL_KEYCAP_BORDER);
                    spawn_keycap_hint(keys_row, fonts, "F", "INTERACT", COL_AMBER);
                    spawn_keycap_hint(keys_row, fonts, "Q", "FIELD", COL_ICE_CYAN);
                    spawn_keycap_hint(keys_row, fonts, "L", "LIGHT", COL_KEYCAP_BORDER);
                    spawn_keycap_hint(keys_row, fonts, "N", "TARMAC", COL_ICE_CYAN);
                });

                spawn_keycap_hint(foot, fonts, "1-3", "QUICK DEPLOY", COL_CRIMSON);
            });
        });
}

/// Interactive Title Screen controller: spring hover choreography, keyboard nav,
/// camera hover framing (`TitleUiState.hovered_mode`), and `UiCommandEvent::StartMode` dispatch.
/// Strictly <= 11 parameters.
pub fn update_title_screen(
    real_time: Res<Time<Real>>,
    keys: Res<ButtonInput<KeyCode>>,
    capture_cfg: Res<ProofCaptureConfig>,
    state: Res<GameWorldState>,
    mut title_ui: ResMut<TitleUiState>,
    mut selection: ResMut<TitleSelectionState>,
    mut motion: ResMut<HudMotionState>,
    mut panel_mats: ResMut<Assets<TacticalPanelMaterial>>,
    mut ui_cmds: EventWriter<UiCommandEvent>,
    mut root_q: Query<&mut Node, (With<TitleScreenRoot>, Without<TitleModeBtn>, Without<TitleSettingsBtn>)>,
    mut btn_q: Query<(&Interaction, &mut TitleModeBtn, &mut Node), Without<TitleSettingsBtn>>,
    mut set_btn_q: Query<(&Interaction, &mut TitleSettingsBtn), Without<TitleModeBtn>>,
) {
    let is_title = state.mode == GameMode::Title;
    if let Ok(mut root_n) = root_q.get_single_mut() {
        root_n.display = if is_title { Display::Flex } else { Display::None };
    }
    if !is_title || capture_cfg.out_dir.is_some() {
        return;
    }

    let dt = real_time.delta_secs().clamp(0.0, 0.05);

    // Toggle settings drawer on Title Screen with ESC
    if keys.just_pressed(KeyCode::Escape) {
        motion.title_settings_open = !motion.title_settings_open;
    }

    for (inter, mut sbtn) in set_btn_q.iter_mut() {
        let is_pressed = *inter == Interaction::Pressed;
        if is_pressed && !sbtn.was_pressed {
            motion.title_settings_open = !motion.title_settings_open;
        }
        sbtn.was_pressed = is_pressed;
        let target = match *inter {
            Interaction::Pressed | Interaction::Hovered => 1.0,
            Interaction::None => 0.0,
        };
        sbtn.hover_spring.target = target;
        let v = sbtn.hover_spring.step(dt);
        if let Some(m) = panel_mats.get_mut(&sbtn.mat_handle) {
            m.uniform.params.z = v;
        }
    }

    // Freeze mode-deploy keys while Title Settings overlay is open
    if motion.title_settings_open {
        return;
    }

    let mut chosen: Option<GameMode> = None;
    if keys.just_pressed(KeyCode::ArrowDown) || keys.just_pressed(KeyCode::KeyS) {
        selection.focused_index = (selection.focused_index + 1) % 3;
    } else if keys.just_pressed(KeyCode::ArrowUp) || keys.just_pressed(KeyCode::KeyW) {
        selection.focused_index = (selection.focused_index + 2) % 3;
    }

    if keys.just_pressed(KeyCode::Digit1) {
        chosen = Some(GameMode::Coop3Ai);
    } else if keys.just_pressed(KeyCode::Digit2) {
        chosen = Some(GameMode::Squad4Ai);
    } else if keys.just_pressed(KeyCode::Digit3) {
        chosen = Some(GameMode::PlaySolo);
    } else if keys.just_pressed(KeyCode::Enter) {
        chosen = Some(match selection.focused_index {
            0 => GameMode::Coop3Ai,
            1 => GameMode::Squad4Ai,
            _ => GameMode::PlaySolo,
        });
    }

    let mut hovered_mode: Option<GameMode> = None;
    for (inter, mut btn, mut node) in btn_q.iter_mut() {
        let is_pressed = *inter == Interaction::Pressed;
        if is_pressed && !btn.was_pressed {
            selection.focused_index = btn.index;
            hovered_mode = Some(btn.mode);
            chosen = Some(btn.mode);
        } else if *inter == Interaction::Hovered {
            selection.focused_index = btn.index;
            hovered_mode = Some(btn.mode);
        }
        btn.was_pressed = is_pressed;

        let is_active = matches!(*inter, Interaction::Hovered | Interaction::Pressed)
            || selection.focused_index == btn.index;
        btn.hover_spring.target = if matches!(*inter, Interaction::Hovered | Interaction::Pressed) {
            1.0
        } else if is_active {
            0.48
        } else {
            0.0
        };
        let hv = btn.hover_spring.step(dt);
        // Subtle tactile slide-out on hover/focus (0..10px right shift)
        node.margin.left = Val::Px(hv * 10.0);
        if let Some(m) = panel_mats.get_mut(&btn.mat_handle) {
            m.uniform.params.z = hv;
        }
    }

    title_ui.hovered_mode = hovered_mode.or(Some(match selection.focused_index {
        0 => GameMode::Coop3Ai,
        1 => GameMode::Squad4Ai,
        _ => GameMode::PlaySolo,
    }));

    if let Some(mode) = chosen {
        ui_cmds.send(UiCommandEvent::StartMode(mode));
    }
}
