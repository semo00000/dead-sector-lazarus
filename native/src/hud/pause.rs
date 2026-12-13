use bevy::prelude::*;
use bevy::ui::{FocusPolicy, RelativeCursorPosition};

use crate::core::events::UiCommandEvent;
use crate::core::state::{GameMode, GameWorldState, MatchSettings};
use crate::hud::materials::TacticalPanelMaterial;
use crate::hud::motion::{HudMotionState, UiSpring};
use crate::hud::theme::*;

#[derive(Component)]
pub struct PauseOverlayRoot;

#[derive(Component)]
pub struct PauseCommandColumn;

#[derive(Component)]
pub struct PauseHeaderTitle;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PauseAction {
    Resume,
    Restart,
    ReturnToLobby,
    Quit,
}

#[derive(Component)]
pub struct PauseActionBtn {
    pub action: PauseAction,
    pub mat_handle: Handle<TacticalPanelMaterial>,
    pub hover_spring: UiSpring,
    pub was_pressed: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SliderKind {
    Sensitivity,
    Fov,
    MasterVolume,
    HudOpacity,
}

#[derive(Component)]
pub struct SettingSliderTrack {
    pub kind: SliderKind,
}

#[derive(Component)]
pub struct SettingSliderFill {
    pub kind: SliderKind,
}

#[derive(Component)]
pub struct SettingSliderValueText {
    pub kind: SliderKind,
}

#[derive(Component)]
pub struct SettingStepBtn {
    pub kind: SliderKind,
    pub delta: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToggleKind {
    Flashlight,
    TarmacDrawer,
    InvertY,
}

#[derive(Component)]
pub struct SettingToggleBtn {
    pub kind: ToggleKind,
}

#[derive(Component)]
pub struct SettingToggleLabel {
    pub kind: ToggleKind,
}

pub fn spawn_pause_overlay(
    commands: &mut Commands,
    fonts: &UiFonts,
    panel_mats: &mut Assets<TacticalPanelMaterial>,
) {
    let settings_plate_mat = panel_mats.add(TacticalPanelMaterial::new(
        LIN_OBSIDIAN_DEEP,
        LIN_ICE_CYAN,
        16.0,
        3.0,
    ));

    commands
        .spawn((
            PauseOverlayRoot,
            GlobalZIndex(60),
            FocusPolicy::Block,
            Node {
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                position_type: PositionType::Absolute,
                left: Val::Px(0.0),
                top: Val::Px(0.0),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                display: Display::None,
                ..default()
            },
            BackgroundColor(Color::srgba(0.012, 0.018, 0.030, 0.80)),
        ))
        .with_children(|overlay| {
            // Flat 2-column command + live settings container
            overlay
                .spawn((
                    PickingBehavior::IGNORE,
                    Node {
                        flex_direction: FlexDirection::Row,
                        align_items: AlignItems::FlexStart,
                        column_gap: Val::Px(32.0),
                        ..default()
                    },
                ))
                .with_children(|grid| {
                    // ---------------------------------------------------------
                    // LEFT COLUMN: OPERATION PAUSED COMMAND ACTIONS
                    // ---------------------------------------------------------
                    grid.spawn((
                        PauseCommandColumn,
                        PickingBehavior::IGNORE,
                        Node {
                            width: Val::Px(310.0),
                            flex_direction: FlexDirection::Column,
                            row_gap: Val::Px(11.0),
                            ..default()
                        },
                    ))
                    .with_children(|left| {
                        left.spawn((
                            PickingBehavior::IGNORE,
                            Node {
                                flex_direction: FlexDirection::Column,
                                row_gap: Val::Px(3.0),
                                margin: UiRect::bottom(Val::Px(10.0)),
                                padding: UiRect::left(Val::Px(12.0)),
                                border: UiRect::left(Val::Px(3.5)),
                                ..default()
                            },
                            BorderColor(COL_CRIMSON),
                        ))
                        .with_children(|hdr| {
                            hdr.spawn((
                                PickingBehavior::IGNORE,
                                Text::new("FACILITY LAZARUS  //  SECTOR 04"),
                                TextFont {
                                    font: fonts.bold.clone(),
                                    font_size: 12.5,
                                    ..default()
                                },
                                TextColor(COL_CRIMSON),
                            ));
                            hdr.spawn((
                                PauseHeaderTitle,
                                PickingBehavior::IGNORE,
                                Text::new("OPERATION PAUSED"),
                                TextFont {
                                    font: fonts.display.clone(),
                                    font_size: 38.0,
                                    ..default()
                                },
                                TextColor(COL_TEXT_PRIMARY),
                            ));
                        });

                        let actions = [
                            (
                                "RESUME OPERATION",
                                "ESC",
                                PauseAction::Resume,
                                LIN_OBSIDIAN_CRIMSON,
                                LIN_CRIMSON,
                                0.0,
                            ),
                            (
                                "RESTART MATCH",
                                "01",
                                PauseAction::Restart,
                                LIN_OBSIDIAN_DEEP,
                                LIN_AMBER,
                                1.0,
                            ),
                            (
                                "RETURN TO LOBBY",
                                "02",
                                PauseAction::ReturnToLobby,
                                LIN_GUNMETAL,
                                LIN_STEEL,
                                1.0,
                            ),
                            (
                                "QUIT TO DESKTOP",
                                "03",
                                PauseAction::Quit,
                                LIN_OBSIDIAN_DEEP,
                                LIN_CRIMSON,
                                1.0,
                            ),
                        ];

                        for (label, tag, action, bg_lin, acc_lin, style_id) in actions {
                            let bmat = panel_mats.add(TacticalPanelMaterial::new(
                                bg_lin, acc_lin, 13.0, style_id,
                            ));
                            left.spawn((
                                Button,
                                PauseActionBtn {
                                    action,
                                    mat_handle: bmat.clone(),
                                    hover_spring: UiSpring::new(0.0, 22.0),
                                    was_pressed: false,
                                },
                                MaterialNode(bmat),
                                Node {
                                    width: Val::Percent(100.0),
                                    padding: UiRect::axes(Val::Px(18.0), Val::Px(13.0)),
                                    flex_direction: FlexDirection::Row,
                                    justify_content: JustifyContent::SpaceBetween,
                                    align_items: AlignItems::Center,
                                    ..default()
                                },
                            ))
                            .with_children(|btn| {
                                btn.spawn((
                                    PickingBehavior::IGNORE,
                                    Text::new(label),
                                    TextFont {
                                        font: fonts.cond.clone(),
                                        font_size: 21.0,
                                        ..default()
                                    },
                                    TextColor(COL_TEXT_PRIMARY),
                                ));
                                btn.spawn((
                                    PickingBehavior::IGNORE,
                                    Text::new(tag),
                                    TextFont {
                                        font: fonts.bold.clone(),
                                        font_size: 13.0,
                                        ..default()
                                    },
                                    TextColor(COL_TEXT_SECONDARY),
                                ));
                            });
                        }
                    });

                    // ---------------------------------------------------------
                    // RIGHT COLUMN: LIVE TACTICAL SETTINGS PANEL
                    // ---------------------------------------------------------
                    grid.spawn((
                        MaterialNode(settings_plate_mat),
                        Node {
                            width: Val::Px(468.0),
                            padding: UiRect {
                                left: Val::Px(24.0),
                                right: Val::Px(24.0),
                                top: Val::Px(20.0),
                                bottom: Val::Px(20.0),
                            },
                            flex_direction: FlexDirection::Column,
                            row_gap: Val::Px(13.0),
                            ..default()
                        },
                    ))
                    .with_children(|panel| {
                        // Header row
                        panel
                            .spawn((
                                PickingBehavior::IGNORE,
                                Node {
                                    width: Val::Percent(100.0),
                                    flex_direction: FlexDirection::Row,
                                    justify_content: JustifyContent::SpaceBetween,
                                    align_items: AlignItems::Center,
                                    ..default()
                                },
                            ))
                            .with_children(|hdr| {
                                hdr.spawn((
                                    PickingBehavior::IGNORE,
                                    Text::new("TACTICAL SETTINGS"),
                                    TextFont {
                                        font: fonts.cond.clone(),
                                        font_size: 24.0,
                                        ..default()
                                    },
                                    TextColor(COL_TEXT_PRIMARY),
                                ));
                                hdr.spawn((
                                    PickingBehavior::IGNORE,
                                    Text::new("LIVE APPLY"),
                                    TextFont {
                                        font: fonts.bold.clone(),
                                        font_size: 12.5,
                                        ..default()
                                    },
                                    TextColor(COL_ICE_CYAN),
                                ));
                            });

                        panel.spawn((
                            PickingBehavior::IGNORE,
                            Node {
                                width: Val::Percent(100.0),
                                height: Val::Px(1.0),
                                ..default()
                            },
                            BackgroundColor(COL_HAIRLINE),
                        ));

                        // 4 Sliders
                        spawn_slider_row(panel, fonts, "MOUSE SENSITIVITY", SliderKind::Sensitivity, 0.0002, COL_CRIMSON);
                        spawn_slider_row(panel, fonts, "FIELD OF VIEW", SliderKind::Fov, 2.0, COL_ICE_CYAN);
                        spawn_slider_row(panel, fonts, "MASTER VOLUME", SliderKind::MasterVolume, 0.05, COL_AMBER);
                        spawn_slider_row(panel, fonts, "HUD OPACITY", SliderKind::HudOpacity, 0.05, COL_ICE_CYAN);

                        panel.spawn((
                            PickingBehavior::IGNORE,
                            Node {
                                width: Val::Percent(100.0),
                                height: Val::Px(1.0),
                                ..default()
                            },
                            BackgroundColor(COL_HAIRLINE),
                        ));

                        // 3 Crisp Toggle Rows
                        spawn_toggle_row(panel, fonts, "TACTICAL FLASHLIGHT  [L]", ToggleKind::Flashlight);
                        spawn_toggle_row(panel, fonts, "TARMAC 4x4 DRAWER  [N]", ToggleKind::TarmacDrawer);
                        spawn_toggle_row(panel, fonts, "INVERT MOUSE Y", ToggleKind::InvertY);

                        panel.spawn((
                            PickingBehavior::IGNORE,
                            Node {
                                width: Val::Percent(100.0),
                                height: Val::Px(1.0),
                                ..default()
                            },
                            BackgroundColor(COL_HAIRLINE),
                        ));

                        // Compact Combat Controls Keycap Reference
                        panel
                            .spawn((
                                PickingBehavior::IGNORE,
                                Node {
                                    width: Val::Percent(100.0),
                                    flex_direction: FlexDirection::Row,
                                    flex_wrap: FlexWrap::Wrap,
                                    column_gap: Val::Px(14.0),
                                    row_gap: Val::Px(8.0),
                                    ..default()
                                },
                            ))
                            .with_children(|ctrl| {
                                spawn_keycap_hint(ctrl, fonts, "LMB/RMB", "FIRE/ADS", COL_CRIMSON);
                                spawn_keycap_hint(ctrl, fonts, "R", "RELOAD", COL_KEYCAP_BORDER);
                                spawn_keycap_hint(ctrl, fonts, "V", "KNIFE", COL_KEYCAP_BORDER);
                                spawn_keycap_hint(ctrl, fonts, "G", "FRAG", COL_AMBER);
                                spawn_keycap_hint(ctrl, fonts, "1-2", "SWAP", COL_KEYCAP_BORDER);
                                spawn_keycap_hint(ctrl, fonts, "1-5", "SPEC CAM", COL_ICE_CYAN);
                            });
                    });
                });
        });
}

fn spawn_slider_row(
    parent: &mut ChildBuilder,
    fonts: &UiFonts,
    label: &str,
    kind: SliderKind,
    step: f32,
    fill_col: Color,
) {
    parent
        .spawn((
            PickingBehavior::IGNORE,
            Node {
                width: Val::Percent(100.0),
                flex_direction: FlexDirection::Column,
                row_gap: Val::Px(5.0),
                ..default()
            },
        ))
        .with_children(|row| {
            row.spawn((
                PickingBehavior::IGNORE,
                Node {
                    width: Val::Percent(100.0),
                    flex_direction: FlexDirection::Row,
                    justify_content: JustifyContent::SpaceBetween,
                    align_items: AlignItems::Center,
                    ..default()
                },
            ))
            .with_children(|top| {
                top.spawn((
                    PickingBehavior::IGNORE,
                    Text::new(label),
                    TextFont {
                        font: fonts.bold.clone(),
                        font_size: 13.5,
                        ..default()
                    },
                    TextColor(COL_TEXT_PRIMARY),
                ));
                top.spawn((
                    SettingSliderValueText { kind },
                    PickingBehavior::IGNORE,
                    Text::new("1.00x"),
                    TextFont {
                        font: fonts.bold.clone(),
                        font_size: 13.5,
                        ..default()
                    },
                    TextColor(fill_col),
                ));
            });

            row.spawn((
                PickingBehavior::IGNORE,
                Node {
                    width: Val::Percent(100.0),
                    flex_direction: FlexDirection::Row,
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(8.0),
                    ..default()
                },
            ))
            .with_children(|ctrl| {
                spawn_step_button(ctrl, fonts, "-", kind, -step);

                // Interactive clickable/draggable track (RelativeCursorPosition normalized [0..1] in Bevy 0.15.3)
                ctrl.spawn((
                    Button,
                    SettingSliderTrack { kind },
                    RelativeCursorPosition::default(),
                    Node {
                        flex_grow: 1.0,
                        height: Val::Px(14.0),
                        padding: UiRect::all(Val::Px(2.0)),
                        border: UiRect::all(Val::Px(1.0)),
                        ..default()
                    },
                    BackgroundColor(Color::srgba(0.03, 0.05, 0.09, 0.90)),
                    BorderColor(Color::srgba(0.45, 0.54, 0.66, 0.45)),
                ))
                .with_children(|track| {
                    track.spawn((
                        SettingSliderFill { kind },
                        PickingBehavior::IGNORE,
                        Node {
                            width: Val::Percent(50.0),
                            height: Val::Percent(100.0),
                            ..default()
                        },
                        BackgroundColor(fill_col),
                    ));
                });

                spawn_step_button(ctrl, fonts, "+", kind, step);
            });
        });
}

fn spawn_step_button(
    parent: &mut ChildBuilder,
    fonts: &UiFonts,
    text: &str,
    kind: SliderKind,
    delta: f32,
) {
    parent
        .spawn((
            Button,
            SettingStepBtn { kind, delta },
            Node {
                width: Val::Px(24.0),
                height: Val::Px(22.0),
                border: UiRect::all(Val::Px(1.0)),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                ..default()
            },
            BackgroundColor(COL_KEYCAP_BG),
            BorderColor(COL_KEYCAP_BORDER),
        ))
        .with_children(|b| {
            b.spawn((
                PickingBehavior::IGNORE,
                Text::new(text),
                TextFont {
                    font: fonts.bold.clone(),
                    font_size: 14.0,
                    ..default()
                },
                TextColor(COL_TEXT_PRIMARY),
            ));
        });
}

fn spawn_toggle_row(parent: &mut ChildBuilder, fonts: &UiFonts, label: &str, kind: ToggleKind) {
    parent
        .spawn((
            PickingBehavior::IGNORE,
            Node {
                width: Val::Percent(100.0),
                flex_direction: FlexDirection::Row,
                justify_content: JustifyContent::SpaceBetween,
                align_items: AlignItems::Center,
                ..default()
            },
        ))
        .with_children(|row| {
            row.spawn((
                PickingBehavior::IGNORE,
                Text::new(label),
                TextFont {
                    font: fonts.bold.clone(),
                    font_size: 13.5,
                    ..default()
                },
                TextColor(COL_TEXT_PRIMARY),
            ));

            row.spawn((
                Button,
                SettingToggleBtn { kind },
                Node {
                    width: Val::Px(96.0),
                    height: Val::Px(26.0),
                    border: UiRect::all(Val::Px(1.0)),
                    justify_content: JustifyContent::Center,
                    align_items: AlignItems::Center,
                    ..default()
                },
                BackgroundColor(Color::srgba(0.06, 0.22, 0.34, 0.85)),
                BorderColor(COL_ICE_CYAN),
            ))
            .with_children(|btn| {
                btn.spawn((
                    SettingToggleLabel { kind },
                    PickingBehavior::IGNORE,
                    Text::new("ON"),
                    TextFont {
                        font: fonts.bold.clone(),
                        font_size: 13.0,
                        ..default()
                    },
                    TextColor(COL_TEXT_PRIMARY),
                ));
            });
        });
}

/// System 1: Pause Overlay visibility, spring slide, and left-column action buttons (<= 11 params).
pub fn update_pause_actions(
    real_time: Res<Time<Real>>,
    state: Res<GameWorldState>,
    mut motion: ResMut<HudMotionState>,
    mut panel_mats: ResMut<Assets<TacticalPanelMaterial>>,
    mut ui_cmds: EventWriter<UiCommandEvent>,
    mut root_q: Query<(&mut Node, &mut BackgroundColor), (With<PauseOverlayRoot>, Without<PauseCommandColumn>, Without<PauseActionBtn>)>,
    mut cmd_col_q: Query<&mut Node, (With<PauseCommandColumn>, Without<PauseOverlayRoot>, Without<PauseActionBtn>)>,
    mut header_q: Query<&mut Text, With<PauseHeaderTitle>>,
    mut btn_q: Query<(&Interaction, &mut PauseActionBtn, &mut Node), (Without<PauseOverlayRoot>, Without<PauseCommandColumn>)>,
) {
    let dt = real_time.delta_secs().clamp(0.0, 0.05);
    let show_in_match = state.mode != GameMode::Title && state.paused;
    let show_in_title = state.mode == GameMode::Title && motion.title_settings_open;
    let visible = show_in_match || show_in_title;

    motion.pause_open_spring.target = if visible { 1.0 } else { 0.0 };
    let open_t = motion.pause_open_spring.step(dt).clamp(0.0, 1.0);

    if let Ok((mut root_n, mut bg)) = root_q.get_single_mut() {
        root_n.display = if visible { Display::Flex } else { Display::None };
        *bg = BackgroundColor(Color::srgba(0.012, 0.018, 0.030, 0.80 * open_t));
    }
    if !visible {
        return;
    }

    if let Ok(mut hdr) = header_q.get_single_mut() {
        **hdr = if show_in_title {
            "LOBBY SETTINGS".into()
        } else {
            "OPERATION PAUSED".into()
        };
    }

    if let Ok(mut col_n) = cmd_col_q.get_single_mut() {
        col_n.margin.left = Val::Px((1.0 - open_t) * -26.0);
    }

    for (inter, mut btn, mut node) in btn_q.iter_mut() {
        // On Title Screen, show only RESUME (closes settings) and QUIT
        let show_btn = !show_in_title
            || matches!(btn.action, PauseAction::Resume | PauseAction::Quit);
        node.display = if show_btn { Display::Flex } else { Display::None };
        if !show_btn {
            continue;
        }

        let is_pressed = *inter == Interaction::Pressed;
        if is_pressed && !btn.was_pressed {
            match btn.action {
                PauseAction::Resume => {
                    if show_in_title {
                        motion.title_settings_open = false;
                    } else {
                        ui_cmds.send(UiCommandEvent::ResumeMatch);
                    }
                }
                PauseAction::Restart => {
                    ui_cmds.send(UiCommandEvent::RestartMatch);
                }
                PauseAction::ReturnToLobby => {
                    ui_cmds.send(UiCommandEvent::ReturnToTitle);
                }
                PauseAction::Quit => {
                    ui_cmds.send(UiCommandEvent::QuitGame);
                }
            }
        }
        btn.was_pressed = is_pressed;
        let target = match *inter {
            Interaction::Pressed | Interaction::Hovered => 1.0,
            Interaction::None => 0.0,
        };
        btn.hover_spring.target = target;
        let hv = btn.hover_spring.step(dt);
        node.margin.left = Val::Px(hv * 8.0);
        if let Some(m) = panel_mats.get_mut(&btn.mat_handle) {
            m.uniform.params.z = hv;
        }
    }
}

/// System 2: Live Pause/Settings Sliders, Step Buttons, and Toggle Pills (<= 11 params).
pub fn update_pause_settings_controls(
    mouse: Res<ButtonInput<MouseButton>>,
    state: Res<GameWorldState>,
    motion: Res<HudMotionState>,
    mut settings: ResMut<MatchSettings>,
    mut ui_cmds: EventWriter<UiCommandEvent>,
    track_q: Query<(&SettingSliderTrack, &Interaction, &RelativeCursorPosition)>,
    step_q: Query<(&SettingStepBtn, &Interaction), Changed<Interaction>>,
    mut toggle_q: Query<(&SettingToggleBtn, &Interaction, &mut BackgroundColor, &mut BorderColor)>,
    mut toggle_txt_q: Query<(&SettingToggleLabel, &mut Text), Without<SettingSliderValueText>>,
    mut fill_q: Query<(&SettingSliderFill, &mut Node)>,
    mut val_txt_q: Query<(&SettingSliderValueText, &mut Text), Without<SettingToggleLabel>>,
) {
    let visible = (state.mode != GameMode::Title && state.paused)
        || (state.mode == GameMode::Title && motion.title_settings_open);
    if !visible {
        return;
    }

    // 1. Click/drag slider tracks
    if mouse.pressed(MouseButton::Left) {
        for (track, inter, rel) in track_q.iter() {
            if matches!(*inter, Interaction::Pressed | Interaction::Hovered) {
                if let Some(pos) = rel.normalized {
                    let t = pos.x.clamp(0.0, 1.0);
                    match track.kind {
                        SliderKind::Sensitivity => {
                            settings.mouse_sensitivity = 0.0008 + t * (0.0060 - 0.0008);
                        }
                        SliderKind::Fov => {
                            settings.base_fov_deg = (65.0 + t * (105.0 - 65.0)).round();
                        }
                        SliderKind::MasterVolume => {
                            settings.master_volume = (t * 20.0).round() / 20.0;
                        }
                        SliderKind::HudOpacity => {
                            settings.hud_opacity = 0.50 + ((t * 10.0).round() / 10.0) * 0.50;
                        }
                    }
                }
            }
        }
    }

    // 2. Step buttons (`-` / `+`)
    for (btn, inter) in step_q.iter() {
        if *inter == Interaction::Pressed {
            match btn.kind {
                SliderKind::Sensitivity => {
                    settings.mouse_sensitivity =
                        (settings.mouse_sensitivity + btn.delta).clamp(0.0008, 0.0060);
                }
                SliderKind::Fov => {
                    settings.base_fov_deg = (settings.base_fov_deg + btn.delta).clamp(65.0, 105.0);
                }
                SliderKind::MasterVolume => {
                    settings.master_volume = (settings.master_volume + btn.delta).clamp(0.0, 1.0);
                }
                SliderKind::HudOpacity => {
                    settings.hud_opacity = (settings.hud_opacity + btn.delta).clamp(0.50, 1.0);
                }
            }
        }
    }

    // 3. Toggle buttons (trigger on just_pressed to avoid firing every frame while held)
    let clicked_now = mouse.just_pressed(MouseButton::Left);
    for (btn, inter, mut bg, mut bd) in toggle_q.iter_mut() {
        if clicked_now && matches!(*inter, Interaction::Pressed | Interaction::Hovered) {
            match btn.kind {
                ToggleKind::Flashlight => {
                    ui_cmds.send(UiCommandEvent::ToggleFlashlight);
                }
                ToggleKind::TarmacDrawer => {
                    ui_cmds.send(UiCommandEvent::ToggleTarmacHud);
                }
                ToggleKind::InvertY => {
                    settings.invert_y = !settings.invert_y;
                }
            }
        }

        let is_on = match btn.kind {
            ToggleKind::Flashlight => settings.flashlight_on,
            ToggleKind::TarmacDrawer => settings.show_tarmac_hud,
            ToggleKind::InvertY => settings.invert_y,
        };
        if is_on {
            *bg = BackgroundColor(Color::srgba(0.06, 0.24, 0.36, 0.90));
            *bd = BorderColor(COL_ICE_CYAN);
        } else {
            *bg = BackgroundColor(Color::srgba(0.04, 0.06, 0.10, 0.86));
            *bd = BorderColor(COL_KEYCAP_BORDER);
        }
    }

    for (lbl, mut txt) in toggle_txt_q.iter_mut() {
        **txt = match lbl.kind {
            ToggleKind::Flashlight => if settings.flashlight_on { "ON" } else { "OFF" }.into(),
            ToggleKind::TarmacDrawer => {
                if settings.show_tarmac_hud {
                    "VISIBLE"
                } else {
                    "COLLAPSED"
                }
                .into()
            }
            ToggleKind::InvertY => if settings.invert_y { "ON" } else { "OFF" }.into(),
        };
    }

    // 4. Sync slider bar fills & numeric readouts
    for (fill, mut node) in fill_q.iter_mut() {
        let ratio = match fill.kind {
            SliderKind::Sensitivity => {
                ((settings.mouse_sensitivity - 0.0008) / (0.0060 - 0.0008)).clamp(0.0, 1.0)
            }
            SliderKind::Fov => ((settings.base_fov_deg - 65.0) / (105.0 - 65.0)).clamp(0.0, 1.0),
            SliderKind::MasterVolume => settings.master_volume.clamp(0.0, 1.0),
            SliderKind::HudOpacity => ((settings.hud_opacity - 0.50) / 0.50).clamp(0.0, 1.0),
        };
        node.width = Val::Percent(ratio * 100.0);
    }

    for (vt, mut txt) in val_txt_q.iter_mut() {
        **txt = match vt.kind {
            SliderKind::Sensitivity => format!("{:.2}x", settings.mouse_sensitivity / 0.0022),
            SliderKind::Fov => format!("{:.0} DEG", settings.base_fov_deg),
            SliderKind::MasterVolume => format!("{:.0}%", settings.master_volume * 100.0),
            SliderKind::HudOpacity => format!("{:.0}%", settings.hud_opacity * 100.0),
        };
    }
}
