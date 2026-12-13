use bevy::prelude::*;

use crate::core::components::ZombieEntity;
use crate::core::state::{GameMode, GameWorldState, MatchSettings};
use crate::hud::materials::{
    DamageArcMaterial, HudShaderHandles, PlasmaBarMaterial, ReticleSdfMaterial, SdfIconMaterial,
    TacticalPanelMaterial, VignetteFxMaterial,
};
use crate::hud::motion::HudMotionState;
use crate::hud::theme::*;

// =============================================================================
// Combat HUD Marker Components
// =============================================================================

#[derive(Component)]
pub struct InGameHudRoot;

#[derive(Component)]
pub struct HudReticleNode;

#[derive(Component)]
pub struct HudDamageArcNode;

#[derive(Component)]
pub struct HudReloadLabel;

#[derive(Component)]
pub struct HudRoundNumberText;

#[derive(Component)]
pub struct HudHostilesText;

#[derive(Component)]
pub struct HudLocationText;

#[derive(Component)]
pub struct HudHpNumberText;

#[derive(Component)]
pub struct HudPointsText;

#[derive(Component)]
pub struct HudArmorPlateFill(pub usize);

#[derive(Component)]
pub struct HudWeaponNameText;

#[derive(Component)]
pub struct HudSecondaryWeaponText;

#[derive(Component)]
pub struct HudGrenadeText;

#[derive(Component)]
pub struct HudAmmoMagText;

#[derive(Component)]
pub struct HudAmmoReserveText;

#[derive(Component)]
pub struct HudLowAmmoTag;

#[derive(Component)]
pub struct HudFieldLabelText;

#[derive(Component)]
pub struct HudMissionText;

#[derive(Component)]
pub struct HudSquadDivider;

#[derive(Component)]
pub struct HudSquadRow(pub usize);

#[derive(Component)]
pub struct HudSquadNameText(pub usize);

#[derive(Component)]
pub struct HudSquadMetaText(pub usize);

#[derive(Component)]
pub struct HudSquadHpFill(pub usize);

#[derive(Component)]
pub struct HudSquadArmorFill(pub usize);

#[derive(Component)]
pub struct HudBossBarRoot;

#[derive(Component)]
pub struct HudBossPhaseText;

#[derive(Component)]
pub struct HudRoundSplashRoot;

#[derive(Component)]
pub struct HudRoundSplashTitle;

#[derive(Component)]
pub struct HudRoundSplashRule;

#[derive(Component)]
pub struct HudRoundSplashSub;

#[derive(Component)]
pub struct HudAnnounceRoot;

#[derive(Component)]
pub struct HudAnnounceText;

#[derive(Component)]
pub struct HudPromptRoot;

#[derive(Component)]
pub struct HudPromptText;

#[derive(Component)]
pub struct HudSpectatorBar;

#[derive(Component)]
pub struct HudSpectatorLabel;

// =============================================================================
// Combat HUD Construction (`StartupSet::AttachSubsystems`)
// =============================================================================

pub fn spawn_combat_hud(
    commands: &mut Commands,
    fonts: &UiFonts,
    handles: &HudShaderHandles,
    panel_mats: &mut Assets<TacticalPanelMaterial>,
) {
    let announce_plate_mat = panel_mats.add(TacticalPanelMaterial::new(
        LIN_OBSIDIAN_DEEP,
        LIN_CRIMSON,
        12.0,
        3.0,
    ));

    // Layer 0 (Always active behind Title AND Gameplay): GPU Procedural Vignette & Corner Scrims
    commands.spawn((
        MaterialNode(handles.vignette.clone()),
        PickingBehavior::IGNORE,
        GlobalZIndex(-5),
        Node {
            position_type: PositionType::Absolute,
            left: Val::Px(0.0),
            top: Val::Px(0.0),
            width: Val::Percent(100.0),
            height: Val::Percent(100.0),
            ..default()
        },
    ));

    // In-Game Combat HUD Root (PickingBehavior::IGNORE throughout!)
    commands
        .spawn((
            InGameHudRoot,
            PickingBehavior::IGNORE,
            GlobalZIndex(10),
            Node {
                position_type: PositionType::Absolute,
                left: Val::Px(0.0),
                top: Val::Px(0.0),
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                display: Display::None,
                ..default()
            },
        ))
        .with_children(|hud| {
            // -----------------------------------------------------------------
            // CENTER COMBAT SUITE: 360-deg Damage Arc + SDF Reticle/Hitmarker/Reload
            // -----------------------------------------------------------------
            hud.spawn((
                PickingBehavior::IGNORE,
                Node {
                    position_type: PositionType::Absolute,
                    left: Val::Px(0.0),
                    top: Val::Px(0.0),
                    width: Val::Percent(100.0),
                    height: Val::Percent(100.0),
                    justify_content: JustifyContent::Center,
                    align_items: AlignItems::Center,
                    ..default()
                },
            ))
            .with_children(|center| {
                // 360-degree 4-slot GPU SDF Directional Damage Indicator
                center.spawn((
                    HudDamageArcNode,
                    MaterialNode(handles.damage_arc.clone()),
                    PickingBehavior::IGNORE,
                    Node {
                        position_type: PositionType::Absolute,
                        width: Val::Px(320.0),
                        height: Val::Px(320.0),
                        ..default()
                    },
                ));

                // Unified Dynamic Crosshair + Animated Double-Tick Hitmarker + Reload Arc
                center.spawn((
                    HudReticleNode,
                    MaterialNode(handles.reticle.clone()),
                    PickingBehavior::IGNORE,
                    Node {
                        position_type: PositionType::Absolute,
                        width: Val::Px(108.0),
                        height: Val::Px(108.0),
                        ..default()
                    },
                ));

                // Compact Reloading Sub-Tag below Reload Arc
                center.spawn((
                    HudReloadLabel,
                    PickingBehavior::IGNORE,
                    Node {
                        position_type: PositionType::Absolute,
                        margin: UiRect::top(Val::Px(96.0)),
                        padding: UiRect::axes(Val::Px(8.0), Val::Px(2.0)),
                        display: Display::None,
                        ..default()
                    },
                    BackgroundColor(Color::srgba(0.015, 0.025, 0.042, 0.72)),
                ))
                .with_children(|rl| {
                    rl.spawn((
                        PickingBehavior::IGNORE,
                        Text::new("RELOADING"),
                        TextFont {
                            font: fonts.bold.clone(),
                            font_size: 12.0,
                            ..default()
                        },
                        TextColor(COL_ICE_CYAN),
                    ));
                });
            });

            // -----------------------------------------------------------------
            // TOP-LEFT: Obsidian Chamfered Objective + 4-Operator Squad Plate
            // -----------------------------------------------------------------
            hud.spawn((
                MaterialNode(handles.squad_plate.clone()),
                PickingBehavior::IGNORE,
                Node {
                    position_type: PositionType::Absolute,
                    left: Val::Px(26.0),
                    top: Val::Px(22.0),
                    width: Val::Px(286.0),
                    padding: UiRect {
                        left: Val::Px(16.0),
                        right: Val::Px(18.0),
                        top: Val::Px(12.0),
                        bottom: Val::Px(13.0),
                    },
                    flex_direction: FlexDirection::Column,
                    row_gap: Val::Px(8.0),
                    ..default()
                },
            ))
            .with_children(|tl| {
                tl.spawn((
                    PickingBehavior::IGNORE,
                    Node {
                        flex_direction: FlexDirection::Column,
                        row_gap: Val::Px(1.0),
                        ..default()
                    },
                ))
                .with_children(|ob| {
                    ob.spawn((
                        PickingBehavior::IGNORE,
                        Text::new("PRIMARY OBJECTIVE"),
                        TextFont {
                            font: fonts.bold.clone(),
                            font_size: 12.0,
                            ..default()
                        },
                        TextColor(COL_AMBER),
                    ));
                    ob.spawn((
                        HudMissionText,
                        PickingBehavior::IGNORE,
                        Text::new("RESTORE GENERATOR POWER"),
                        TextFont {
                            font: fonts.cond.clone(),
                            font_size: 21.0,
                            ..default()
                        },
                        TextColor(COL_TEXT_PRIMARY),
                    ));
                });

                tl.spawn((
                    HudSquadDivider,
                    PickingBehavior::IGNORE,
                    Node {
                        width: Val::Percent(100.0),
                        height: Val::Px(1.0),
                        ..default()
                    },
                    BackgroundColor(COL_HAIRLINE),
                ));

                tl.spawn((
                    PickingBehavior::IGNORE,
                    Node {
                        flex_direction: FlexDirection::Column,
                        row_gap: Val::Px(7.0),
                        width: Val::Percent(100.0),
                        ..default()
                    },
                ))
                .with_children(|sq| {
                    let sq_init = ["ALPHA", "BRAVO", "CHARLIE", "DELTA"];
                    for i in 0..4 {
                        sq.spawn((
                            HudSquadRow(i),
                            PickingBehavior::IGNORE,
                            Node {
                                flex_direction: FlexDirection::Column,
                                row_gap: Val::Px(3.0),
                                width: Val::Percent(100.0),
                                padding: UiRect::left(Val::Px(8.0)),
                                border: UiRect::left(Val::Px(3.0)),
                                ..default()
                            },
                            BorderColor(SQUAD_COLORS[i]),
                        ))
                        .with_children(|row| {
                            row.spawn((
                                PickingBehavior::IGNORE,
                                Node {
                                    flex_direction: FlexDirection::Row,
                                    justify_content: JustifyContent::SpaceBetween,
                                    align_items: AlignItems::Center,
                                    width: Val::Percent(100.0),
                                    ..default()
                                },
                            ))
                            .with_children(|line| {
                                line.spawn((
                                    HudSquadNameText(i),
                                    PickingBehavior::IGNORE,
                                    Text::new(sq_init[i]),
                                    TextFont {
                                        font: fonts.bold.clone(),
                                        font_size: 13.5,
                                        ..default()
                                    },
                                    TextColor(COL_TEXT_PRIMARY),
                                ));
                                line.spawn((
                                    HudSquadMetaText(i),
                                    PickingBehavior::IGNORE,
                                    Text::new("0K  $500  F0"),
                                    TextFont {
                                        font: fonts.ui.clone(),
                                        font_size: 12.0,
                                        ..default()
                                    },
                                    TextColor(COL_TEXT_SECONDARY),
                                ));
                            });

                            // Stacked micro Armor (2px) + HP (3.5px) bars
                            row.spawn((
                                PickingBehavior::IGNORE,
                                Node {
                                    width: Val::Percent(100.0),
                                    height: Val::Px(2.0),
                                    ..default()
                                },
                                BackgroundColor(Color::srgba(0.20, 0.80, 0.98, 0.14)),
                            ))
                            .with_children(|tr| {
                                tr.spawn((
                                    HudSquadArmorFill(i),
                                    PickingBehavior::IGNORE,
                                    Node {
                                        width: Val::Percent(66.0),
                                        height: Val::Percent(100.0),
                                        ..default()
                                    },
                                    BackgroundColor(COL_ICE_CYAN),
                                ));
                            });

                            row.spawn((
                                PickingBehavior::IGNORE,
                                Node {
                                    width: Val::Percent(100.0),
                                    height: Val::Px(3.5),
                                    ..default()
                                },
                                BackgroundColor(Color::srgba(1.0, 1.0, 1.0, 0.12)),
                            ))
                            .with_children(|tr| {
                                tr.spawn((
                                    HudSquadHpFill(i),
                                    PickingBehavior::IGNORE,
                                    Node {
                                        width: Val::Percent(100.0),
                                        height: Val::Percent(100.0),
                                        ..default()
                                    },
                                    BackgroundColor(SQUAD_COLORS[i]),
                                ));
                            });
                        });
                    }
                });
            });

            // -----------------------------------------------------------------
            // TOP-CENTER: Lazarus Warden Raid Boss Bar (Skull + Ghost-Trail + Phase Ticks)
            // -----------------------------------------------------------------
            hud.spawn((
                PickingBehavior::IGNORE,
                Node {
                    position_type: PositionType::Absolute,
                    top: Val::Px(20.0),
                    left: Val::Px(0.0),
                    width: Val::Percent(100.0),
                    justify_content: JustifyContent::Center,
                    ..default()
                },
            ))
            .with_children(|top_c| {
                top_c
                    .spawn((
                        HudBossBarRoot,
                        MaterialNode(handles.boss_plate.clone()),
                        PickingBehavior::IGNORE,
                        Node {
                            width: Val::Percent(40.0),
                            max_width: Val::Px(560.0),
                            min_width: Val::Px(380.0),
                            padding: UiRect {
                                left: Val::Px(18.0),
                                right: Val::Px(18.0),
                                top: Val::Px(10.0),
                                bottom: Val::Px(12.0),
                            },
                            flex_direction: FlexDirection::Column,
                            row_gap: Val::Px(7.0),
                            display: Display::None,
                            ..default()
                        },
                    ))
                    .with_children(|boss| {
                        boss.spawn((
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
                                Node {
                                    flex_direction: FlexDirection::Row,
                                    align_items: AlignItems::Center,
                                    column_gap: Val::Px(9.0),
                                    ..default()
                                },
                            ))
                            .with_children(|left_h| {
                                left_h.spawn((
                                    MaterialNode(handles.boss_skull.clone()),
                                    PickingBehavior::IGNORE,
                                    Node {
                                        width: Val::Px(24.0),
                                        height: Val::Px(24.0),
                                        ..default()
                                    },
                                ));
                                left_h.spawn((
                                    PickingBehavior::IGNORE,
                                    Text::new("THE LAZARUS WARDEN"),
                                    TextFont {
                                        font: fonts.display.clone(),
                                        font_size: 23.0,
                                        ..default()
                                    },
                                    TextColor(COL_TEXT_PRIMARY),
                                ));
                            });

                            hdr.spawn((
                                HudBossPhaseText,
                                PickingBehavior::IGNORE,
                                Text::new("PHASE I  //  100%"),
                                TextFont {
                                    font: fonts.bold.clone(),
                                    font_size: 13.5,
                                    ..default()
                                },
                                TextColor(COL_CRIMSON),
                            ));
                        });

                        boss.spawn((
                            MaterialNode(handles.boss_bar.clone()),
                            PickingBehavior::IGNORE,
                            Node {
                                width: Val::Percent(100.0),
                                height: Val::Px(13.0),
                                ..default()
                            },
                        ));
                    });
            });

            // -----------------------------------------------------------------
            // UPPER-CENTER: Cinematic Animated Round Splash (`ROUND 01` -> `ROUND 02`)
            // -----------------------------------------------------------------
            hud.spawn((
                HudRoundSplashRoot,
                PickingBehavior::IGNORE,
                Node {
                    position_type: PositionType::Absolute,
                    top: Val::Percent(14.0),
                    left: Val::Px(0.0),
                    width: Val::Percent(100.0),
                    flex_direction: FlexDirection::Column,
                    align_items: AlignItems::Center,
                    row_gap: Val::Px(4.0),
                    display: Display::None,
                    ..default()
                },
            ))
            .with_children(|sp| {
                sp.spawn((
                    HudRoundSplashTitle,
                    PickingBehavior::IGNORE,
                    Text::new("ROUND 01"),
                    TextFont {
                        font: fonts.display.clone(),
                        font_size: 86.0,
                        ..default()
                    },
                    TextColor(COL_TEXT_PRIMARY),
                ));
                sp.spawn((
                    HudRoundSplashRule,
                    PickingBehavior::IGNORE,
                    Node {
                        width: Val::Px(260.0),
                        height: Val::Px(3.0),
                        ..default()
                    },
                    BackgroundColor(COL_CRIMSON),
                ));
                sp.spawn((
                    HudRoundSplashSub,
                    PickingBehavior::IGNORE,
                    Text::new("FACILITY LAZARUS"),
                    TextFont {
                        font: fonts.bold.clone(),
                        font_size: 15.0,
                        ..default()
                    },
                    TextColor(COL_TEXT_SECONDARY),
                ));
            });

            // -----------------------------------------------------------------
            // UPPER-MID: Compact Tactical Announcement Strip (Hidden during Splash)
            // -----------------------------------------------------------------
            hud.spawn((
                PickingBehavior::IGNORE,
                Node {
                    position_type: PositionType::Absolute,
                    top: Val::Px(106.0),
                    left: Val::Px(0.0),
                    width: Val::Percent(100.0),
                    justify_content: JustifyContent::Center,
                    ..default()
                },
            ))
            .with_children(|an_wrap| {
                an_wrap
                    .spawn((
                        HudAnnounceRoot,
                        MaterialNode(announce_plate_mat),
                        PickingBehavior::IGNORE,
                        Node {
                            padding: UiRect::axes(Val::Px(24.0), Val::Px(9.0)),
                            justify_content: JustifyContent::Center,
                            align_items: AlignItems::Center,
                            display: Display::None,
                            ..default()
                        },
                    ))
                    .with_children(|an| {
                        an.spawn((
                            HudAnnounceText,
                            PickingBehavior::IGNORE,
                            Text::new(""),
                            TextFont {
                                font: fonts.cond.clone(),
                                font_size: 21.0,
                                ..default()
                            },
                            TextColor(COL_TEXT_PRIMARY),
                        ));
                    });
            });

            // -----------------------------------------------------------------
            // LOWER-CENTER: Compact Contextual [F] Interact Prompt Pill
            // -----------------------------------------------------------------
            hud.spawn((
                PickingBehavior::IGNORE,
                Node {
                    position_type: PositionType::Absolute,
                    bottom: Val::Percent(20.0),
                    left: Val::Px(0.0),
                    width: Val::Percent(100.0),
                    justify_content: JustifyContent::Center,
                    ..default()
                },
            ))
            .with_children(|pr_wrap| {
                pr_wrap
                    .spawn((
                        HudPromptRoot,
                        MaterialNode(handles.prompt_plate.clone()),
                        PickingBehavior::IGNORE,
                        Node {
                            padding: UiRect::axes(Val::Px(18.0), Val::Px(10.0)),
                            flex_direction: FlexDirection::Row,
                            align_items: AlignItems::Center,
                            column_gap: Val::Px(10.0),
                            display: Display::None,
                            ..default()
                        },
                    ))
                    .with_children(|pr| {
                        // Crisp amber [F] keycap
                        pr.spawn((
                            PickingBehavior::IGNORE,
                            Node {
                                padding: UiRect::axes(Val::Px(7.0), Val::Px(2.0)),
                                border: UiRect::all(Val::Px(1.5)),
                                ..default()
                            },
                            BackgroundColor(Color::srgba(0.18, 0.12, 0.02, 0.90)),
                            BorderColor(COL_AMBER),
                        ))
                        .with_children(|cap| {
                            cap.spawn((
                                PickingBehavior::IGNORE,
                                Text::new("F"),
                                TextFont {
                                    font: fonts.bold.clone(),
                                    font_size: 14.0,
                                    ..default()
                                },
                                TextColor(COL_AMBER),
                            ));
                        });

                        pr.spawn((
                            HudPromptText,
                            PickingBehavior::IGNORE,
                            Text::new("RESTORE FACILITY POWER"),
                            TextFont {
                                font: fonts.bold.clone(),
                                font_size: 16.0,
                                ..default()
                            },
                            TextColor(COL_TEXT_PRIMARY),
                        ));
                    });
            });

            // -----------------------------------------------------------------
            // BOTTOM-LEFT: Perk Badge Tray + Giant Crimson Round + MW Armor + Ghost Plasma HP
            // -----------------------------------------------------------------
            hud.spawn((
                PickingBehavior::IGNORE,
                Node {
                    position_type: PositionType::Absolute,
                    left: Val::Px(34.0),
                    bottom: Val::Px(26.0),
                    flex_direction: FlexDirection::Column,
                    align_items: AlignItems::FlexStart,
                    row_gap: Val::Px(10.0),
                    ..default()
                },
            ))
            .with_children(|bl_col| {
                // Perk Badge Tray (4 GPU SDF Enamel Emblems: Juggernog, Speed Cola, Double Tap, Stamin-Up)
                bl_col
                    .spawn((
                        PickingBehavior::IGNORE,
                        Node {
                            flex_direction: FlexDirection::Row,
                            align_items: AlignItems::Center,
                            column_gap: Val::Px(8.0),
                            ..default()
                        },
                    ))
                    .with_children(|tray| {
                        for i in 0..4 {
                            tray.spawn((
                                MaterialNode(handles.perk_icons[i].clone()),
                                PickingBehavior::IGNORE,
                                Node {
                                    width: Val::Px(34.0),
                                    height: Val::Px(34.0),
                                    ..default()
                                },
                            ));
                        }
                    });

                // Round Numeral + Vitals Row
                bl_col
                    .spawn((
                        PickingBehavior::IGNORE,
                        Node {
                            flex_direction: FlexDirection::Row,
                            align_items: AlignItems::FlexEnd,
                            column_gap: Val::Px(20.0),
                            ..default()
                        },
                    ))
                    .with_children(|bl| {
                        // Iconic Giant Crimson Round Block
                        bl.spawn((
                            PickingBehavior::IGNORE,
                            Node {
                                flex_direction: FlexDirection::Column,
                                align_items: AlignItems::Center,
                                padding: UiRect::right(Val::Px(18.0)),
                                border: UiRect::right(Val::Px(2.0)),
                                ..default()
                            },
                            BorderColor(Color::srgba(0.90, 0.16, 0.18, 0.65)),
                        ))
                        .with_children(|rd| {
                            rd.spawn((
                                PickingBehavior::IGNORE,
                                Text::new("ROUND"),
                                TextFont {
                                    font: fonts.bold.clone(),
                                    font_size: 12.0,
                                    ..default()
                                },
                                TextColor(COL_CRIMSON),
                            ));
                            rd.spawn((
                                HudRoundNumberText,
                                PickingBehavior::IGNORE,
                                Text::new("01"),
                                TextFont {
                                    font: fonts.display.clone(),
                                    font_size: 68.0,
                                    ..default()
                                },
                                TextColor(COL_CRIMSON),
                            ));
                        });

                        // Disciplined 4-Row Vitals Stack (zero crowding!)
                        bl.spawn((
                            PickingBehavior::IGNORE,
                            Node {
                                flex_direction: FlexDirection::Column,
                                row_gap: Val::Px(7.0),
                                ..default()
                            },
                        ))
                        .with_children(|vit| {
                            // Row 1: Points + Hostiles Pill
                            vit.spawn((
                                PickingBehavior::IGNORE,
                                Node {
                                    flex_direction: FlexDirection::Row,
                                    align_items: AlignItems::Center,
                                    column_gap: Val::Px(16.0),
                                    ..default()
                                },
                            ))
                            .with_children(|top_v| {
                                top_v.spawn((
                                    HudPointsText,
                                    PickingBehavior::IGNORE,
                                    Text::new("$500"),
                                    TextFont {
                                        font: fonts.display.clone(),
                                        font_size: 28.0,
                                        ..default()
                                    },
                                    TextColor(COL_AMBER),
                                ));
                                top_v
                                    .spawn((
                                        PickingBehavior::IGNORE,
                                        Node {
                                            padding: UiRect::axes(Val::Px(8.0), Val::Px(2.0)),
                                            border: UiRect::left(Val::Px(2.0)),
                                            ..default()
                                        },
                                        BackgroundColor(Color::srgba(0.02, 0.03, 0.06, 0.72)),
                                        BorderColor(COL_CRIMSON),
                                    ))
                                    .with_children(|chip| {
                                        chip.spawn((
                                            HudHostilesText,
                                            PickingBehavior::IGNORE,
                                            Text::new("08 HOSTILES"),
                                            TextFont {
                                                font: fonts.bold.clone(),
                                                font_size: 13.0,
                                                ..default()
                                            },
                                            TextColor(COL_TEXT_PRIMARY),
                                        ));
                                    });
                            });

                            // Row 2: 3 Segmented Modern Warfare Cyan Armor Plates
                            vit.spawn((
                                PickingBehavior::IGNORE,
                                Node {
                                    width: Val::Px(228.0),
                                    height: Val::Px(6.0),
                                    flex_direction: FlexDirection::Row,
                                    column_gap: Val::Px(5.0),
                                    ..default()
                                },
                            ))
                            .with_children(|plates| {
                                for p in 0..3 {
                                    plates
                                        .spawn((
                                            PickingBehavior::IGNORE,
                                            Node {
                                                flex_grow: 1.0,
                                                height: Val::Percent(100.0),
                                                ..default()
                                            },
                                            BackgroundColor(Color::srgba(0.20, 0.80, 0.98, 0.16)),
                                        ))
                                        .with_children(|slot| {
                                            slot.spawn((
                                                HudArmorPlateFill(p),
                                                PickingBehavior::IGNORE,
                                                Node {
                                                    width: Val::Percent(100.0),
                                                    height: Val::Percent(100.0),
                                                    ..default()
                                                },
                                                BackgroundColor(COL_ICE_CYAN),
                                            ));
                                        });
                                }
                            });

                            // Row 3: Ghost-Trail GPU Plasma Health Bar + Numeric HP
                            vit.spawn((
                                PickingBehavior::IGNORE,
                                Node {
                                    flex_direction: FlexDirection::Row,
                                    align_items: AlignItems::Center,
                                    column_gap: Val::Px(10.0),
                                    ..default()
                                },
                            ))
                            .with_children(|hp_row| {
                                hp_row.spawn((
                                    MaterialNode(handles.hp_bar.clone()),
                                    PickingBehavior::IGNORE,
                                    Node {
                                        width: Val::Px(228.0),
                                        height: Val::Px(11.0),
                                        ..default()
                                    },
                                ));
                                hp_row.spawn((
                                    HudHpNumberText,
                                    PickingBehavior::IGNORE,
                                    Text::new("150"),
                                    TextFont {
                                        font: fonts.bold.clone(),
                                        font_size: 18.0,
                                        ..default()
                                    },
                                    TextColor(COL_TEXT_PRIMARY),
                                ));
                            });

                            // Row 4: High-Contrast Floor / Sector Zone Tag (over adaptive corner scrim)
                            vit.spawn((
                                HudLocationText,
                                PickingBehavior::IGNORE,
                                Text::new("GROUND CONTAINMENT DECK"),
                                TextFont {
                                    font: fonts.bold.clone(),
                                    font_size: 12.5,
                                    ..default()
                                },
                                TextColor(Color::srgb(0.80, 0.85, 0.91)),
                            ));
                        });
                    });
            });

            // -----------------------------------------------------------------
            // BOTTOM-RIGHT: Weapon Silhouette + PaP Pips + Giant Ammo + [Q] Field Upgrade
            // -----------------------------------------------------------------
            hud.spawn((
                PickingBehavior::IGNORE,
                Node {
                    position_type: PositionType::Absolute,
                    right: Val::Px(34.0),
                    bottom: Val::Px(26.0),
                    flex_direction: FlexDirection::Column,
                    align_items: AlignItems::FlexEnd,
                    row_gap: Val::Px(5.0),
                    ..default()
                },
            ))
            .with_children(|br| {
                // Row 1: Stowed Secondary + Frag Count + SDF Weapon Silhouette + PaP Tier Pips
                br.spawn((
                    PickingBehavior::IGNORE,
                    Node {
                        flex_direction: FlexDirection::Row,
                        align_items: AlignItems::Center,
                        column_gap: Val::Px(11.0),
                        ..default()
                    },
                ))
                .with_children(|loadout| {
                    loadout.spawn((
                        HudSecondaryWeaponText,
                        PickingBehavior::IGNORE,
                        Text::new("[2] M14"),
                        TextFont {
                            font: fonts.bold.clone(),
                            font_size: 12.5,
                            ..default()
                        },
                        TextColor(COL_TEXT_SECONDARY),
                    ));
                    loadout.spawn((
                        HudGrenadeText,
                        PickingBehavior::IGNORE,
                        Text::new("[G] 2"),
                        TextFont {
                            font: fonts.bold.clone(),
                            font_size: 12.5,
                            ..default()
                        },
                        TextColor(COL_AMBER),
                    ));
                    loadout.spawn((
                        MaterialNode(handles.weapon_silhouette.clone()),
                        PickingBehavior::IGNORE,
                        Node {
                            width: Val::Px(62.0),
                            height: Val::Px(24.0),
                            ..default()
                        },
                    ));
                    loadout.spawn((
                        MaterialNode(handles.pap_pips.clone()),
                        PickingBehavior::IGNORE,
                        Node {
                            width: Val::Px(52.0),
                            height: Val::Px(16.0),
                            ..default()
                        },
                    ));
                });

                // Row 2: Pulsing [R] RELOAD Alert (hidden unless empty)
                br.spawn((
                    HudLowAmmoTag,
                    PickingBehavior::IGNORE,
                    Node {
                        padding: UiRect::axes(Val::Px(8.0), Val::Px(2.0)),
                        display: Display::None,
                        ..default()
                    },
                    BackgroundColor(Color::srgba(0.45, 0.04, 0.06, 0.85)),
                ))
                .with_children(|la| {
                    la.spawn((
                        PickingBehavior::IGNORE,
                        Text::new("[R] RELOAD"),
                        TextFont {
                            font: fonts.bold.clone(),
                            font_size: 12.5,
                            ..default()
                        },
                        TextColor(COL_TEXT_PRIMARY),
                    ));
                });

                // Row 3: Giant Condensed Mag / Reserve Ammo
                br.spawn((
                    PickingBehavior::IGNORE,
                    Node {
                        flex_direction: FlexDirection::Row,
                        align_items: AlignItems::Baseline,
                        column_gap: Val::Px(9.0),
                        ..default()
                    },
                ))
                .with_children(|ammo| {
                    ammo.spawn((
                        HudAmmoMagText,
                        PickingBehavior::IGNORE,
                        Text::new("30"),
                        TextFont {
                            font: fonts.display.clone(),
                            font_size: 66.0,
                            ..default()
                        },
                        TextColor(COL_TEXT_PRIMARY),
                    ));
                    ammo.spawn((
                        HudAmmoReserveText,
                        PickingBehavior::IGNORE,
                        Text::new("/ 240"),
                        TextFont {
                            font: fonts.cond.clone(),
                            font_size: 26.0,
                            ..default()
                        },
                        TextColor(COL_TEXT_SECONDARY),
                    ));
                });

                // Row 4: Active Weapon Name
                br.spawn((
                    HudWeaponNameText,
                    PickingBehavior::IGNORE,
                    Text::new("M14"),
                    TextFont {
                        font: fonts.bold.clone(),
                        font_size: 17.5,
                        ..default()
                    },
                    TextColor(COL_TEXT_PRIMARY),
                ));

                // Row 5: [Q] Field Upgrade SDF Emblem + Keycap + Plasma Bar
                br.spawn((
                    PickingBehavior::IGNORE,
                    Node {
                        flex_direction: FlexDirection::Column,
                        align_items: AlignItems::FlexEnd,
                        row_gap: Val::Px(5.0),
                        margin: UiRect::top(Val::Px(4.0)),
                        ..default()
                    },
                ))
                .with_children(|fld| {
                    fld.spawn((
                        PickingBehavior::IGNORE,
                        Node {
                            flex_direction: FlexDirection::Row,
                            align_items: AlignItems::Center,
                            column_gap: Val::Px(7.0),
                            ..default()
                        },
                    ))
                    .with_children(|fh| {
                        fh.spawn((
                            MaterialNode(handles.field_icon.clone()),
                            PickingBehavior::IGNORE,
                            Node {
                                width: Val::Px(19.0),
                                height: Val::Px(19.0),
                                ..default()
                            },
                        ));
                        fh.spawn((
                            PickingBehavior::IGNORE,
                            Node {
                                padding: UiRect::axes(Val::Px(5.0), Val::Px(1.0)),
                                border: UiRect::all(Val::Px(1.0)),
                                ..default()
                            },
                            BackgroundColor(COL_KEYCAP_BG),
                            BorderColor(COL_ICE_CYAN),
                        ))
                        .with_children(|cap| {
                            cap.spawn((
                                PickingBehavior::IGNORE,
                                Text::new("Q"),
                                TextFont {
                                    font: fonts.bold.clone(),
                                    font_size: 12.0,
                                    ..default()
                                },
                                TextColor(COL_ICE_CYAN),
                            ));
                        });
                        fh.spawn((
                            HudFieldLabelText,
                            PickingBehavior::IGNORE,
                            Text::new("AETHER SHROUD  35%"),
                            TextFont {
                                font: fonts.bold.clone(),
                                font_size: 13.0,
                                ..default()
                            },
                            TextColor(COL_ICE_CYAN),
                        ));
                    });

                    fld.spawn((
                        MaterialNode(handles.field_bar.clone()),
                        PickingBehavior::IGNORE,
                        Node {
                            width: Val::Px(220.0),
                            height: Val::Px(8.0),
                            ..default()
                        },
                    ));
                });
            });

            // -----------------------------------------------------------------
            // BOTTOM-CENTER: Slim Spectator Bar (4-AI TARMAC SQUAD mode only)
            // -----------------------------------------------------------------
            hud.spawn((
                PickingBehavior::IGNORE,
                Node {
                    position_type: PositionType::Absolute,
                    bottom: Val::Px(14.0),
                    left: Val::Px(0.0),
                    width: Val::Percent(100.0),
                    justify_content: JustifyContent::Center,
                    ..default()
                },
            ))
            .with_children(|spec_wrap| {
                spec_wrap
                    .spawn((
                        HudSpectatorBar,
                        PickingBehavior::IGNORE,
                        Node {
                            padding: UiRect::axes(Val::Px(16.0), Val::Px(6.0)),
                            border: UiRect::bottom(Val::Px(2.0)),
                            flex_direction: FlexDirection::Row,
                            align_items: AlignItems::Center,
                            column_gap: Val::Px(14.0),
                            display: Display::None,
                            ..default()
                        },
                        BackgroundColor(Color::srgba(0.012, 0.018, 0.030, 0.80)),
                        BorderColor(COL_ICE_CYAN),
                    ))
                    .with_children(|sp| {
                        sp.spawn((
                            HudSpectatorLabel,
                            PickingBehavior::IGNORE,
                            Text::new("POV: ALPHA  [1x]"),
                            TextFont {
                                font: fonts.bold.clone(),
                                font_size: 13.0,
                                ..default()
                            },
                            TextColor(COL_ICE_CYAN),
                        ));
                        spawn_keycap_hint(sp, fonts, "1-4", "POV", COL_KEYCAP_BORDER);
                        spawn_keycap_hint(sp, fonts, "5", "TAC-CAM", COL_KEYCAP_BORDER);
                        spawn_keycap_hint(sp, fonts, "F1-F3", "SPEED", COL_AMBER);
                    });
            });
        });
}

// =============================================================================
// System 1: HUD Visibility & Full-Screen GPU Vignette FX (<= 8 params)
// =============================================================================

pub fn update_vignette_and_visibility(
    state: Res<GameWorldState>,
    settings: Res<MatchSettings>,
    motion: Res<HudMotionState>,
    handles: Res<HudShaderHandles>,
    mut vignettes: ResMut<Assets<VignetteFxMaterial>>,
    mut panels: ResMut<Assets<TacticalPanelMaterial>>,
    mut hud_q: Query<&mut Node, With<InGameHudRoot>>,
) {
    let is_title = state.mode == GameMode::Title;
    if let Ok(mut n) = hud_q.get_single_mut() {
        n.display = if is_title { Display::None } else { Display::Flex };
    }

    let hud_op = settings.hud_opacity.clamp(0.50, 1.0);
    for h in [
        &handles.squad_plate,
        &handles.boss_plate,
        &handles.prompt_plate,
        &handles.tarmac_plate,
    ] {
        if let Some(m) = panels.get_mut(h) {
            m.uniform.extra.z = hud_op;
        }
    }

    if let Some(vm) = vignettes.get_mut(&handles.vignette) {
        if is_title {
            vm.uniform.params.y = 0.0;
            vm.uniform.params.z = 0.0;
            vm.uniform.params.w = 0.0;
            vm.uniform.fx.x = 0.0;
            vm.uniform.fx.y = 0.0;
            vm.uniform.fx.w = 1.0;
        } else {
            let obs_idx = if state.cam_idx < state.operators.len() {
                state.cam_idx
            } else {
                0
            };
            let (low_hp, hurt_flash, shroud_01) = state
                .operators
                .get(obs_idx)
                .map(|op| {
                    let ratio = (op.hp / op.max_hp.max(1.0)).clamp(0.0, 1.0);
                    let low = ((0.38 - ratio) / 0.38).clamp(0.0, 1.0);
                    let sh = if op.field_timer > 0.0 { 1.0 } else { 0.0 };
                    (low, op.hurt_flash, sh)
                })
                .unwrap_or((0.0, 0.0, 0.0));

            vm.uniform.params.y = 1.0;
            vm.uniform.params.z = motion.vignette_dmg_flash.max(hurt_flash).clamp(0.0, 1.0);
            vm.uniform.params.w = low_hp;
            vm.uniform.fx.x = shroud_01;
            vm.uniform.fx.y = motion.vignette_shockwave.max(state.shockwave_incoming * 0.6).clamp(0.0, 1.0);
            vm.uniform.fx.z = 0.80;
            vm.uniform.fx.w = hud_op;
        }
    }
}

// =============================================================================
// System 2: SDF Reticle, Animated Hitmarker, Reload Arc & 360° Damage Arcs (<= 8 params)
// =============================================================================

pub fn update_reticle_and_damage_arcs(
    state: Res<GameWorldState>,
    settings: Res<MatchSettings>,
    motion: Res<HudMotionState>,
    handles: Res<HudShaderHandles>,
    mut reticles: ResMut<Assets<ReticleSdfMaterial>>,
    mut arcs: ResMut<Assets<DamageArcMaterial>>,
    mut ret_node_q: Query<&mut Node, (With<HudReticleNode>, Without<HudDamageArcNode>, Without<HudReloadLabel>)>,
    mut arc_node_q: Query<&mut Node, (With<HudDamageArcNode>, Without<HudReticleNode>, Without<HudReloadLabel>)>,
    mut rel_lbl_q: Query<&mut Node, (With<HudReloadLabel>, Without<HudReticleNode>, Without<HudDamageArcNode>)>,
) {
    if state.mode == GameMode::Title || state.operators.is_empty() {
        return;
    }

    let show_fp = state.cam_idx < 4 && !state.paused;
    if let Ok(mut n) = ret_node_q.get_single_mut() {
        n.display = if show_fp { Display::Flex } else { Display::None };
    }
    if let Ok(mut n) = arc_node_q.get_single_mut() {
        n.display = if show_fp { Display::Flex } else { Display::None };
    }

    let obs_idx = if state.cam_idx < state.operators.len() {
        state.cam_idx
    } else {
        0
    };
    let op = &state.operators[obs_idx];
    let hud_op = settings.hud_opacity.clamp(0.50, 1.0);

    // 1. Update 360° 4-slot Damage Arc uniform
    if let Some(am) = arcs.get_mut(&handles.damage_arc) {
        for i in 0..4 {
            am.uniform.slots[i] = motion.damage_slots[i].to_shader_vec4();
        }
        am.uniform.params.w = hud_op;
    }

    // 2. Update Unified SDF Reticle + Animated Hitmarker + Radial Reload Ring
    let move_spd = Vec2::new(op.vel.x, op.vel.z).length();
    let air_bloom = if op.is_grounded { 0.0 } else { 7.5 };
    let fire_bloom = (op.spread_bloom * 120.0).clamp(0.0, 14.0);
    let gap_px = ((6.5 + move_spd * 0.82 + air_bloom + fire_bloom) * (1.0 - op.ads_blend * 0.62))
        .clamp(4.0, 26.0);
    let ret_alpha = (1.0 - op.ads_blend * 0.88).clamp(0.12, 0.94);

    let w_id = op.cur_weapon().id;
    let w_style = if op.ads_blend > 0.72 {
        3.0
    } else {
        weapon_reticle_style(w_id)
    };

    let (hm_alpha, hm_scale, hm_double, hm_col) = if motion.hm_timer > 0.0 {
        let t_rem = (motion.hm_timer / motion.hm_max_time.max(0.01)).clamp(0.0, 1.0);
        let punch = 1.0 + t_rem * t_rem * 0.36;
        let col = if motion.hm_is_headshot {
            LIN_CRIMSON
        } else {
            LIN_OFF_WHITE
        };
        let dbl = if motion.hm_is_headshot && motion.hm_is_kill {
            1.0
        } else {
            0.0
        };
        (t_rem.powf(0.65), punch, dbl, col)
    } else if state.hitmarker_timer > 0.0 {
        // Fallback bridge for legacy hitmarker_timer
        let t_rem = (state.hitmarker_timer / 0.16).clamp(0.0, 1.0);
        let col = if state.hitmarker_crit {
            LIN_CRIMSON
        } else {
            LIN_OFF_WHITE
        };
        (t_rem, 1.0 + t_rem * 0.28, 0.0, col)
    } else {
        (0.0, 1.0, 0.0, LIN_OFF_WHITE)
    };

    let reload_prog = if op.reload_timer > 0.0 {
        let denom = if op.reload_duration > 0.05 {
            op.reload_duration
        } else {
            op.cur_weapon().spec().reload_time.max(0.5)
        };
        (1.0 - op.reload_timer / denom).clamp(0.01, 1.0)
    } else {
        0.0
    };

    if let Ok(mut rn) = rel_lbl_q.get_single_mut() {
        rn.display = if show_fp && reload_prog > 0.01 {
            Display::Flex
        } else {
            Display::None
        };
    }

    if let Some(rm) = reticles.get_mut(&handles.reticle) {
        rm.uniform.reticle_color = if op.cur_weapon().spec().is_energy {
            LIN_ICE_CYAN
        } else {
            LIN_OFF_WHITE
        };
        rm.uniform.hitmarker_color = hm_col;
        rm.uniform.reticle_params = Vec4::new(gap_px, 9.5, ret_alpha, w_style);
        rm.uniform.hitmarker_params = Vec4::new(hm_alpha, hm_scale, hm_double, 0.0);
        rm.uniform.reload_params.x = reload_prog;
        rm.uniform.reload_params.y = op.cur_weapon().spec().reload_mag_in_frac.clamp(0.25, 0.90);
        rm.uniform.reload_params.w = hud_op;
    }
}

// =============================================================================
// System 3: Bottom-Left Vitals, Armor Plates, Ghost-Trail HP & Perk Badge Tray (<= 11 params)
// =============================================================================

pub fn update_vitals_and_perks(
    state: Res<GameWorldState>,
    settings: Res<MatchSettings>,
    motion: Res<HudMotionState>,
    handles: Res<HudShaderHandles>,
    zombies: Query<&ZombieEntity>,
    mut bar_mats: ResMut<Assets<PlasmaBarMaterial>>,
    mut icon_mats: ResMut<Assets<SdfIconMaterial>>,
    mut texts_q: Query<
        (
            &mut Text,
            Option<&HudRoundNumberText>,
            Option<&HudHostilesText>,
            Option<&HudLocationText>,
            Option<&HudHpNumberText>,
            Option<&HudPointsText>,
        ),
    >,
    mut armor_q: Query<(&HudArmorPlateFill, &mut Node, &mut BackgroundColor)>,
) {
    if state.mode == GameMode::Title || state.operators.is_empty() {
        return;
    }

    let obs_idx = if state.cam_idx < state.operators.len() {
        state.cam_idx
    } else {
        0
    };
    let op = &state.operators[obs_idx];
    let hud_op = settings.hud_opacity.clamp(0.50, 1.0);
    let alive_z = zombies.iter().filter(|z| z.alive && z.hp > 0.0).count() as u32 + state.round_to_spawn;

    let zone_str = if op.pos.y > 2.2 {
        "UPPER COMMAND CATWALK  (+4m)"
    } else if op.pos.y < -2.2 {
        "SUB-LEVEL REACTOR VAULT  (-4m)"
    } else {
        "GROUND CONTAINMENT DECK"
    };

    for (mut txt, is_rd, is_host, is_loc, is_hp, is_pts) in texts_q.iter_mut() {
        if is_rd.is_some() {
            **txt = format!("{:02}", state.round);
        } else if is_host.is_some() {
            **txt = format!("{:02} HOSTILES", alive_z);
        } else if is_loc.is_some() {
            **txt = zone_str.into();
        } else if is_hp.is_some() {
            **txt = format!("{:.0}", op.hp.max(0.0));
        } else if is_pts.is_some() {
            **txt = format!("${}", op.points);
        }
    }

    // Ghost-Trail Plasma HP Bar
    let hp_ratio = (op.hp / op.max_hp.max(1.0)).clamp(0.0, 1.0);
    if let Some(hp_m) = bar_mats.get_mut(&handles.hp_bar) {
        hp_m.uniform.params.y = hp_ratio;
        hp_m.uniform.params.z = motion.hp_ghost.ghost;
        hp_m.uniform.style.z = if hp_ratio < 0.35 { 1.0 } else { 0.0 };
        hp_m.uniform.style.w = hud_op;
        hp_m.uniform.fill_color = if hp_ratio < 0.35 {
            LIN_CRIMSON
        } else {
            LIN_OFF_WHITE
        };
    }

    // 3 MW Cyan Armor Plates + armor-break flash
    let break_col = if motion.armor_break_flash > 0.1 {
        Color::srgb(1.0, 0.35, 0.30)
    } else {
        COL_ICE_CYAN
    };
    for (plate, mut node, mut bg) in armor_q.iter_mut() {
        let plate_start = plate.0 as f32 * 50.0;
        let fill = ((op.armor - plate_start) / 50.0).clamp(0.0, 1.0);
        node.width = Val::Percent(fill * 100.0);
        *bg = BackgroundColor(break_col);
    }

    // 4 Perk Badge SDF Enamel Emblems (Juggernog, Speed Cola, Double Tap II, Stamin-Up)
    let owned = [op.juggernog, op.speed_cola, op.double_tap, op.stamin_up];
    for i in 0..4 {
        if let Some(pm) = icon_mats.get_mut(&handles.perk_icons[i]) {
            pm.uniform.params.z = motion.perk_pulses[i];
            pm.uniform.params.w = if owned[i] { 1.0 } else { 0.0 };
            pm.uniform.extra.w = hud_op;
        }
    }
}

// =============================================================================
// System 4: Bottom-Right Weapon Silhouette, PaP Pips, Ammo & [Q] Field Upgrade (<= 10 params)
// =============================================================================

pub fn update_ammo_and_field_upgrade(
    real_time: Res<Time<Real>>,
    state: Res<GameWorldState>,
    settings: Res<MatchSettings>,
    handles: Res<HudShaderHandles>,
    mut bar_mats: ResMut<Assets<PlasmaBarMaterial>>,
    mut icon_mats: ResMut<Assets<SdfIconMaterial>>,
    mut low_ammo_q: Query<&mut Node, With<HudLowAmmoTag>>,
    mut ammo_texts_q: Query<
        (
            &mut Text,
            &mut TextColor,
            Option<&HudWeaponNameText>,
            Option<&HudSecondaryWeaponText>,
            Option<&HudGrenadeText>,
            Option<&HudAmmoMagText>,
            Option<&HudAmmoReserveText>,
            Option<&HudFieldLabelText>,
        ),
    >,
) {
    if state.mode == GameMode::Title || state.operators.is_empty() {
        return;
    }

    let obs_idx = if state.cam_idx < state.operators.len() {
        state.cam_idx
    } else {
        0
    };
    let op = &state.operators[obs_idx];
    let hud_op = settings.hud_opacity.clamp(0.50, 1.0);
    let t = real_time.elapsed_secs();

    let w = op.cur_weapon();
    let other_slot = 1 - op.active_slot.min(1);
    let other_w = &op.weapons[other_slot];
    let low_ammo = (w.mag_ammo as f32) <= (w.mag_size().max(1) as f32 * 0.25);
    let empty_mag = w.mag_ammo <= 0;

    if let Ok(mut ln) = low_ammo_q.get_single_mut() {
        ln.display = if empty_mag && op.reload_timer <= 0.0 {
            Display::Flex
        } else {
            Display::None
        };
    }

    // SDF Weapon Silhouette + PaP Crystal Pips + Field Upgrade Emblem
    if let Some(wm) = icon_mats.get_mut(&handles.weapon_silhouette) {
        wm.uniform.params.x = weapon_silhouette_icon_id(w.id);
        wm.uniform.primary_color = if w.pap_tier > 0 { LIN_AETHER } else { LIN_OFF_WHITE };
        wm.uniform.extra.w = hud_op;
    }
    if let Some(pm) = icon_mats.get_mut(&handles.pap_pips) {
        pm.uniform.extra.y = w.pap_tier as f32;
        pm.uniform.extra.w = hud_op;
    }
    if let Some(fm) = icon_mats.get_mut(&handles.field_icon) {
        fm.uniform.params.x = field_upgrade_icon_id(op.field_kind);
        fm.uniform.primary_color = if op.field_timer > 0.0 {
            LIN_AMBER
        } else if op.field_charge >= 0.999 {
            LIN_ICE_CYAN
        } else {
            LIN_STEEL
        };
        fm.uniform.params.w = if op.field_charge >= 0.999 || op.field_timer > 0.0 {
            2.0
        } else {
            1.0
        };
        fm.uniform.extra.w = hud_op;
    }

    // [Q] Field Upgrade Plasma Bar
    if let Some(fb) = bar_mats.get_mut(&handles.field_bar) {
        let frac = if op.field_timer > 0.0 {
            (op.field_timer / 7.5).clamp(0.0, 1.0)
        } else {
            op.field_charge.clamp(0.0, 1.0)
        };
        fb.uniform.params.y = frac;
        fb.uniform.params.z = frac;
        fb.uniform.style.z = if op.field_charge >= 0.999 || op.field_timer > 0.0 {
            1.0
        } else {
            0.0
        };
        fb.uniform.style.w = hud_op;
        fb.uniform.fill_color = if op.field_timer > 0.0 {
            LIN_AMBER
        } else if op.field_charge >= 0.999 {
            LinearRgba::new(0.18, 0.92, 1.0, 0.98)
        } else {
            LIN_ICE_CYAN
        };
    }

    let low_pulse = 0.72 + 0.28 * (t * 11.0).sin().abs();
    let pct = (op.field_charge * 100.0).round() as i32;

    for (mut txt, mut tc, is_wp, is_sec, is_gr, is_mag, is_res, is_fld) in ammo_texts_q.iter_mut() {
        if is_wp.is_some() {
            **txt = w.display_name();
            *tc = TextColor(if w.pap_tier > 0 { COL_AETHER } else { COL_TEXT_PRIMARY });
        } else if is_sec.is_some() {
            **txt = format!("[{}] {}", other_slot + 1, other_w.spec().name);
        } else if is_gr.is_some() {
            **txt = format!("[G] {}", op.grenades);
            *tc = TextColor(if op.grenades > 0 { COL_AMBER } else { COL_TEXT_MUTED });
        } else if is_mag.is_some() {
            **txt = format!("{}", w.mag_ammo);
            *tc = TextColor(if low_ammo {
                COL_CRIMSON_HOT.with_alpha(low_pulse)
            } else {
                COL_TEXT_PRIMARY
            });
        } else if is_res.is_some() {
            **txt = format!("/ {}", w.reserve_ammo);
        } else if is_fld.is_some() {
            if op.field_timer > 0.0 {
                **txt = format!("{} ACTIVE  {:.1}s", op.field_kind.label(), op.field_timer);
                *tc = TextColor(COL_AMBER);
            } else if pct >= 100 {
                **txt = format!("{}  READY", op.field_kind.label());
                *tc = TextColor(Color::srgb(0.32, 0.96, 1.0));
            } else {
                **txt = format!("{}  {}%", op.field_kind.label(), pct);
                *tc = TextColor(COL_TEXT_SECONDARY);
            }
        }
    }
}

// =============================================================================
// System 5: Top-Left Objective/Squad Plate & Top-Center Warden Boss Bar (<= 11 params)
// =============================================================================

pub fn update_squad_and_boss_hud(
    real_time: Res<Time<Real>>,
    state: Res<GameWorldState>,
    settings: Res<MatchSettings>,
    mut motion: ResMut<HudMotionState>,
    handles: Res<HudShaderHandles>,
    mut bar_mats: ResMut<Assets<PlasmaBarMaterial>>,
    mut icon_mats: ResMut<Assets<SdfIconMaterial>>,
    mut panel_mats: ResMut<Assets<TacticalPanelMaterial>>,
    mut layout_q: Query<
        (
            &mut Node,
            Option<&HudSquadDivider>,
            Option<&HudSquadRow>,
            Option<&HudSquadHpFill>,
            Option<&HudSquadArmorFill>,
            Option<&HudBossBarRoot>,
        ),
    >,
    mut texts_q: Query<
        (
            &mut Text,
            &mut TextColor,
            Option<&HudMissionText>,
            Option<&HudBossPhaseText>,
            Option<&HudSquadNameText>,
            Option<&HudSquadMetaText>,
        ),
    >,
) {
    if state.mode == GameMode::Title {
        return;
    }

    let dt = real_time.delta_secs().clamp(0.0, 0.05);
    let hud_op = settings.hud_opacity.clamp(0.50, 1.0);
    let show_squad = state.mode != GameMode::PlaySolo;
    let boss_active = state.warden_hp_ratio > 0.0;

    motion.boss_drop_spring.target = if boss_active { 1.0 } else { 0.0 };
    let boss_t = motion.boss_drop_spring.step(dt).clamp(0.0, 1.0);

    // Update Warden Boss Bar GPU Plasma Material + Threat Skull + Plate Alert Pulse
    if let Some(bm) = bar_mats.get_mut(&handles.boss_bar) {
        bm.uniform.params.y = state.warden_hp_ratio.clamp(0.0, 1.0);
        bm.uniform.params.z = motion.boss_ghost.ghost;
        bm.uniform.style.z = if state.warden_phase >= 3 { 1.0 } else { 0.25 };
        bm.uniform.style.w = hud_op;
        bm.uniform.fill_color = match state.warden_phase {
            3 => LIN_LAVA_HEAVY,
            2 => LinearRgba::new(0.95, 0.08, 0.08, 0.98),
            _ => LIN_CRIMSON,
        };
    }
    if let Some(sk) = icon_mats.get_mut(&handles.boss_skull) {
        sk.uniform.primary_color = if state.warden_phase >= 3 {
            LIN_LAVA_HEAVY
        } else {
            LIN_CRIMSON
        };
        sk.uniform.params.w = if state.warden_phase >= 3 { 2.0 } else { 1.0 };
        sk.uniform.extra.w = hud_op;
    }
    if let Some(bp) = panel_mats.get_mut(&handles.boss_plate) {
        bp.uniform.extra.y = if state.warden_phase >= 3 { 1.0 } else { 0.2 };
    }

    // Update Layout Nodes (Squad collapse in PlaySolo, HP/Armor fills, Boss drop-in)
    for (mut node, is_div, sq_row, sq_hp, sq_arm, is_boss) in layout_q.iter_mut() {
        if is_div.is_some() {
            node.display = if show_squad { Display::Flex } else { Display::None };
        } else if let Some(row) = sq_row {
            node.display = if show_squad && row.0 < state.operators.len() {
                Display::Flex
            } else {
                Display::None
            };
        } else if let Some(hp) = sq_hp {
            if let Some(op) = state.operators.get(hp.0) {
                let ratio = if op.is_downed {
                    (op.bleedout_timer / 30.0).clamp(0.0, 1.0)
                } else {
                    (op.hp / op.max_hp.max(1.0)).clamp(0.0, 1.0)
                };
                node.width = Val::Percent(ratio * 100.0);
            }
        } else if let Some(arm) = sq_arm {
            if let Some(op) = state.operators.get(arm.0) {
                let ratio = (op.armor / op.max_armor.max(1.0)).clamp(0.0, 1.0);
                node.width = Val::Percent(ratio * 100.0);
            }
        } else if is_boss.is_some() {
            node.display = if boss_active { Display::Flex } else { Display::None };
            node.margin.top = Val::Px((1.0 - boss_t) * -36.0);
        }
    }

    // Update Texts (Objective, Boss Phase, Squad Callsigns & Stats)
    let done_rel = state.relays.iter().filter(|r| r.state == 3).count();
    let spd_tag = if state.mode == GameMode::Squad4Ai && state.sim_speed > 1 {
        format!("  [{}x]", state.sim_speed)
    } else {
        String::new()
    };
    let mission_str = match state.mission_stage {
        0 => format!("RESTORE GENERATOR POWER{}", spd_tag),
        1 => format!("OVERRIDE CONTAINMENT RELAYS ({}/3){}", done_rel, spd_tag),
        2 => format!("ELIMINATE THE LAZARUS WARDEN{}", spd_tag),
        _ => format!("OPERATION LAZARUS COMPLETE{}", spd_tag),
    };
    let ph_lbl = match state.warden_phase {
        3 => "PHASE III OVERDRIVE",
        2 => "PHASE II SURGE",
        _ => "PHASE I",
    };

    for (mut txt, mut tc, is_mis, is_bph, sq_name, sq_meta) in texts_q.iter_mut() {
        if is_mis.is_some() {
            **txt = mission_str.clone();
        } else if is_bph.is_some() {
            **txt = format!("{}  //  {:.0}%", ph_lbl, state.warden_hp_ratio * 100.0);
            *tc = TextColor(if state.warden_phase >= 3 {
                COL_AMBER
            } else {
                COL_CRIMSON
            });
        } else if let Some(sn) = sq_name {
            if let Some(op) = state.operators.get(sn.0) {
                let tag = if op.is_human { "  (YOU)" } else { "" };
                let down = if op.is_downed {
                    format!("  DOWN {:.0}s", op.bleedout_timer.max(0.0))
                } else {
                    String::new()
                };
                **txt = format!("{}{}{}", op.callsign, tag, down);
                *tc = TextColor(if op.is_downed {
                    COL_CRIMSON_HOT
                } else if sn.0 == state.cam_idx {
                    Color::WHITE
                } else {
                    COL_TEXT_PRIMARY
                });
            }
        } else if let Some(sm) = sq_meta {
            if let Some(op) = state.operators.get(sm.0) {
                let fl = if op.pos.y > 2.2 {
                    "F+1"
                } else if op.pos.y < -2.2 {
                    "F-1"
                } else {
                    "F0"
                };
                **txt = format!("{}K  ${}  {}", op.kills, op.points, fl);
            }
        }
    }
}

// =============================================================================
// System 6: Cinematic Round Splash, Contextual [F] Prompt & Spectator Strip (<= 9 params)
// =============================================================================

pub fn update_splash_prompt_and_spectator(
    state: Res<GameWorldState>,
    motion: Res<HudMotionState>,
    handles: Res<HudShaderHandles>,
    mut panel_mats: ResMut<Assets<TacticalPanelMaterial>>,
    mut containers_q: Query<
        (
            &mut Node,
            Option<&HudRoundSplashRoot>,
            Option<&HudRoundSplashRule>,
            Option<&HudAnnounceRoot>,
            Option<&HudPromptRoot>,
            Option<&HudSpectatorBar>,
        ),
    >,
    mut texts_q: Query<
        (
            &mut Text,
            &mut TextColor,
            &mut TextFont,
            Option<&HudRoundSplashTitle>,
            Option<&HudRoundSplashSub>,
            Option<&HudAnnounceText>,
            Option<&HudPromptText>,
            Option<&HudSpectatorLabel>,
        ),
    >,
) {
    if state.mode == GameMode::Title {
        return;
    }

    // Round Splash choreography (ease-in 0.35s -> hold -> ease-out 0.55s)
    let splash_active = motion.splash_timer > 0.0 && !state.paused;
    let (splash_alpha, splash_scale, rule_w) = if splash_active {
        let elapsed = (motion.splash_duration - motion.splash_timer).max(0.0);
        let in_t = (elapsed / 0.35).clamp(0.0, 1.0);
        let out_t = (motion.splash_timer / 0.55).clamp(0.0, 1.0);
        let smooth_in = in_t * in_t * (3.0 - 2.0 * in_t);
        let smooth_out = out_t * out_t * (3.0 - 2.0 * out_t);
        let alpha = smooth_in.min(smooth_out);
        let scale = 1.0 + (1.0 - smooth_in) * 0.16;
        (alpha, scale, 260.0 * alpha)
    } else {
        (0.0, 1.0, 0.0)
    };

    let obs_idx = if state.cam_idx < state.operators.len() {
        state.cam_idx
    } else {
        0
    };
    let (viewing_human_alive, viewing_downed) = state
        .operators
        .get(obs_idx)
        .map(|op| (op.is_human && !op.is_downed, op.is_downed))
        .unwrap_or((false, false));

    let show_ann = !splash_active && state.announcement_timer > 0.0 && !state.announcement.is_empty();
    let has_prompt = !state.active_prompt_text.is_empty() && !state.paused;
    // Strictly hide Spectator bar whenever viewing an active live Human POV!
    let show_spec = !state.paused
        && ((state.mode == GameMode::Squad4Ai && !viewing_human_alive)
            || (state.mode == GameMode::Coop3Ai && viewing_downed));
    let revive_p = state
        .operators
        .iter()
        .filter(|o| o.is_downed)
        .map(|o| o.revive_progress)
        .fold(0.0_f32, f32::max);
    let relay_p = state
        .relays
        .iter()
        .find(|r| r.state == 2)
        .map(|r| r.progress)
        .unwrap_or(0.0);
    if let Some(pm) = panel_mats.get_mut(&handles.prompt_plate) {
        pm.uniform.extra.x = revive_p.max(relay_p).clamp(0.0, 1.0);
    }

    for (mut node, is_sp, is_rule, is_ann, is_pr, is_spec) in containers_q.iter_mut() {
        if is_sp.is_some() {
            node.display = if splash_active { Display::Flex } else { Display::None };
        } else if is_rule.is_some() {
            node.width = Val::Px(rule_w);
        } else if is_ann.is_some() {
            node.display = if show_ann { Display::Flex } else { Display::None };
        } else if is_pr.is_some() {
            node.display = if has_prompt { Display::Flex } else { Display::None };
        } else if is_spec.is_some() {
            node.display = if show_spec { Display::Flex } else { Display::None };
        }
    }

    // Strip redundant "[F] " prefix since we render a crisp dedicated amber [F] keycap
    let clean_prompt = state
        .active_prompt_text
        .strip_prefix("[F] ")
        .or_else(|| state.active_prompt_text.strip_prefix("[F]"))
        .unwrap_or(&state.active_prompt_text)
        .trim()
        .to_string();

    let spec_pov = if state.cam_idx == 4 {
        "TAC-CAM".to_string()
    } else {
        state
            .operators
            .get(obs_idx)
            .map(|o| o.callsign.to_string())
            .unwrap_or_else(|| "ALPHA".to_string())
    };

    for (mut txt, mut tc, mut tf, is_st, is_ss, is_at, is_pt, is_sl) in texts_q.iter_mut() {
        if is_st.is_some() {
            **txt = motion.splash_headline.clone();
            tf.font_size = 86.0 * splash_scale;
            *tc = TextColor(COL_TEXT_PRIMARY.with_alpha(splash_alpha));
        } else if is_ss.is_some() {
            **txt = motion.splash_subtitle.clone();
            *tc = TextColor(COL_CRIMSON.with_alpha(splash_alpha));
        } else if is_at.is_some() {
            **txt = if show_ann {
                state.announcement.clone()
            } else {
                String::new()
            };
        } else if is_pt.is_some() {
            **txt = clean_prompt.clone();
        } else if is_sl.is_some() {
            **txt = format!("SPECTATING: {}  [{}x]", spec_pov, state.sim_speed);
        }
    }
}
