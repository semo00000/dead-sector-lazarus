use bevy::prelude::*;

use crate::core::state::FieldUpgradeKind;
use crate::weapons::WeaponId;

// =============================================================================
// Authoritative AAA Palette (Black Ops 6 Zombies / MWIII / GTFO)
// Obsidian / Gunmetal / Crimson / Ice-Cyan / Amber / Aether Violet
// =============================================================================

pub const COL_CRIMSON: Color = Color::srgb(0.90, 0.16, 0.18);
pub const COL_CRIMSON_HOT: Color = Color::srgb(1.0, 0.24, 0.22);
pub const COL_AMBER: Color = Color::srgb(0.97, 0.69, 0.14);
pub const COL_ICE_CYAN: Color = Color::srgb(0.20, 0.81, 0.98);
pub const COL_AETHER: Color = Color::srgb(0.72, 0.42, 1.0);
pub const COL_EMERALD: Color = Color::srgb(0.18, 0.88, 0.60);
pub const COL_TEXT_PRIMARY: Color = Color::srgb(0.96, 0.97, 0.99);
pub const COL_TEXT_SECONDARY: Color = Color::srgb(0.68, 0.74, 0.82);
pub const COL_TEXT_MUTED: Color = Color::srgb(0.48, 0.55, 0.64);
pub const COL_KEYCAP_BG: Color = Color::srgba(0.05, 0.08, 0.13, 0.90);
pub const COL_KEYCAP_BORDER: Color = Color::srgba(0.50, 0.58, 0.68, 0.62);
pub const COL_HAIRLINE: Color = Color::srgba(1.0, 1.0, 1.0, 0.11);

pub const SQUAD_COLORS: [Color; 4] = [
    Color::srgb(0.20, 0.80, 0.98), // ALPHA
    Color::srgb(0.18, 0.88, 0.60), // BRAVO
    Color::srgb(0.97, 0.67, 0.12), // CHARLIE
    Color::srgb(0.70, 0.40, 0.98), // DELTA
];

pub const SQUAD_LINEAR: [LinearRgba; 4] = [
    LIN_ICE_CYAN, // ALPHA
    LIN_EMERALD,  // BRAVO
    LIN_AMBER,    // CHARLIE
    LIN_AETHER,   // DELTA
];

pub const SQUAD_TAGS: [&str; 4] = ["ALP", "BRV", "CHR", "DLT"];

// LinearRgba constants for WGSL uniforms (calibrated directly in linear space!)
pub const LIN_OBSIDIAN_DEEP: LinearRgba = LinearRgba::new(0.0025, 0.0045, 0.0095, 0.90);
pub const LIN_OBSIDIAN_CRIMSON: LinearRgba = LinearRgba::new(0.022, 0.004, 0.006, 0.90);
pub const LIN_OBSIDIAN_CYAN: LinearRgba = LinearRgba::new(0.004, 0.011, 0.020, 0.88);
pub const LIN_GUNMETAL: LinearRgba = LinearRgba::new(0.008, 0.013, 0.024, 0.86);
pub const LIN_CRIMSON: LinearRgba = LinearRgba::new(0.86, 0.024, 0.028, 1.0);
pub const LIN_LAVA_HEAVY: LinearRgba = LinearRgba::new(1.0, 0.16, 0.025, 1.0);
pub const LIN_AMBER: LinearRgba = LinearRgba::new(0.94, 0.44, 0.02, 1.0);
pub const LIN_ICE_CYAN: LinearRgba = LinearRgba::new(0.036, 0.62, 0.96, 1.0);
pub const LIN_AETHER: LinearRgba = LinearRgba::new(0.48, 0.15, 1.0, 1.0);
pub const LIN_EMERALD: LinearRgba = LinearRgba::new(0.03, 0.75, 0.34, 1.0);
pub const LIN_STEEL: LinearRgba = LinearRgba::new(0.55, 0.62, 0.72, 1.0);
pub const LIN_OFF_WHITE: LinearRgba = LinearRgba::new(0.92, 0.95, 0.98, 1.0);
pub const LIN_TRACK_DARK: LinearRgba = LinearRgba::new(0.007, 0.010, 0.018, 0.88);
pub const LIN_GHOST_WHITE: LinearRgba = LinearRgba::new(0.95, 0.88, 0.72, 0.95);

// SDF Icon ID catalogue (exact match with native/assets/shaders/sdf_icon.wgsl)
pub const ICON_PERK_JUGGERNOG: f32 = 0.0;
pub const ICON_PERK_SPEED_COLA: f32 = 1.0;
pub const ICON_PERK_DOUBLE_TAP: f32 = 2.0;
pub const ICON_PERK_STAMIN_UP: f32 = 3.0;
pub const ICON_OBJ_DIAMOND: f32 = 10.0;
pub const ICON_POWER_BOLT: f32 = 11.0;
pub const ICON_RELAY_BEACON: f32 = 12.0;
pub const ICON_WARDEN_SKULL: f32 = 13.0;
pub const ICON_PAP_STAR: f32 = 14.0;
pub const ICON_REVIVE_CROSS: f32 = 15.0;
pub const ICON_OFFSCREEN_ARROW: f32 = 16.0;
pub const ICON_ELEV_CHEVRON: f32 = 17.0;
pub const ICON_WPN_PISTOL: f32 = 20.0;
pub const ICON_WPN_RIFLE: f32 = 21.0;
pub const ICON_WPN_SMG: f32 = 22.0;
pub const ICON_WPN_SHOTGUN: f32 = 23.0;
pub const ICON_WPN_RAYGUN: f32 = 24.0;
pub const ICON_FIELD_SHROUD: f32 = 30.0;
pub const ICON_FIELD_HEALING: f32 = 31.0;
pub const ICON_FIELD_RING: f32 = 32.0;
pub const ICON_FIELD_MINE: f32 = 33.0;
pub const ICON_PAP_PIPS: f32 = 34.0;

#[derive(Resource, Clone)]
pub struct UiFonts {
    pub display: Handle<Font>,
    pub cond: Handle<Font>,
    pub bold: Handle<Font>,
    pub ui: Handle<Font>,
}

impl UiFonts {
    pub fn load(asset_server: &AssetServer) -> Self {
        Self {
            display: asset_server.load("fonts/BarlowCondensed-ExtraBold.ttf"),
            cond: asset_server.load("fonts/BarlowCondensed-SemiBold.ttf"),
            bold: asset_server.load("fonts/Rajdhani-Bold.ttf"),
            ui: asset_server.load("fonts/Rajdhani-SemiBold.ttf"),
        }
    }
}

pub fn weapon_silhouette_icon_id(id: WeaponId) -> f32 {
    match id {
        WeaponId::M1911 => ICON_WPN_PISTOL,
        WeaponId::M14 | WeaponId::Stg44 | WeaponId::Galil => ICON_WPN_RIFLE,
        WeaponId::Mp40 | WeaponId::Ak74u => ICON_WPN_SMG,
        WeaponId::Stakeout => ICON_WPN_SHOTGUN,
        WeaponId::Raygun => ICON_WPN_RAYGUN,
    }
}

pub fn weapon_reticle_style(id: WeaponId) -> f32 {
    match id {
        WeaponId::Stakeout => 1.0,
        WeaponId::Raygun => 2.0,
        _ => 0.0,
    }
}

pub fn field_upgrade_icon_id(kind: FieldUpgradeKind) -> f32 {
    match kind {
        FieldUpgradeKind::AetherShroud => ICON_FIELD_SHROUD,
        FieldUpgradeKind::HealingAura => ICON_FIELD_HEALING,
        FieldUpgradeKind::RingOfFire => ICON_FIELD_RING,
        FieldUpgradeKind::EnergyMine => ICON_FIELD_MINE,
    }
}

/// Spawns a crisp chamfered-feel tactical keycap pill + action label (zero raw space-padded text!).
pub fn spawn_keycap_hint(
    parent: &mut ChildBuilder,
    fonts: &UiFonts,
    key_label: &str,
    action_label: &str,
    accent: Color,
) {
    parent
        .spawn((
            PickingBehavior::IGNORE,
            Node {
                flex_direction: FlexDirection::Row,
                align_items: AlignItems::Center,
                column_gap: Val::Px(6.0),
                ..default()
            },
        ))
        .with_children(|item| {
            item.spawn((
                PickingBehavior::IGNORE,
                Node {
                    padding: UiRect::axes(Val::Px(6.0), Val::Px(2.0)),
                    border: UiRect::all(Val::Px(1.0)),
                    justify_content: JustifyContent::Center,
                    align_items: AlignItems::Center,
                    ..default()
                },
                BackgroundColor(COL_KEYCAP_BG),
                BorderColor(accent.with_alpha(0.75)),
            ))
            .with_children(|cap| {
                cap.spawn((
                    PickingBehavior::IGNORE,
                    Text::new(key_label),
                    TextFont {
                        font: fonts.bold.clone(),
                        font_size: 12.0,
                        ..default()
                    },
                    TextColor(COL_TEXT_PRIMARY),
                ));
            });

            if !action_label.is_empty() {
                item.spawn((
                    PickingBehavior::IGNORE,
                    Text::new(action_label),
                    TextFont {
                        font: fonts.ui.clone(),
                        font_size: 12.5,
                        ..default()
                    },
                    TextColor(COL_TEXT_SECONDARY),
                ));
            }
        });
}
