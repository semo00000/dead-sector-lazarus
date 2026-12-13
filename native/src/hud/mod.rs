mod combat_hud;
mod killfeed;
mod markers;
mod materials;
mod motion;
mod pause;
mod tarmac_drawer;
mod theme;
mod title;

use bevy::prelude::*;
use bevy::transform::TransformSystem;

use crate::core::{FrameSet, StartupSet};
use crate::hud::combat_hud::{
    spawn_combat_hud, update_ammo_and_field_upgrade, update_reticle_and_damage_arcs,
    update_splash_prompt_and_spectator, update_squad_and_boss_hud,
    update_vignette_and_visibility, update_vitals_and_perks,
};
use crate::hud::killfeed::{spawn_killfeed, update_killfeed_hud};
use crate::hud::markers::{spawn_world_markers, update_world_space_markers};
use crate::hud::materials::{
    tick_ui_shader_clocks, DamageArcMaterial, HudShaderHandles, PlasmaBarMaterial,
    ReticleSdfMaterial, SdfIconMaterial, TacticalPanelMaterial, VignetteFxMaterial,
};
use crate::hud::motion::{consume_hud_events_and_tick_motion, HudMotionState};
use crate::hud::pause::{spawn_pause_overlay, update_pause_actions, update_pause_settings_controls};
use crate::hud::tarmac_drawer::{spawn_tarmac_drawer, update_tarmac_drawer};
use crate::hud::theme::*;
use crate::hud::title::{spawn_title_screen, update_title_screen, TitleSelectionState};

pub struct HudPlugin;

impl Plugin for HudPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins((
            UiMaterialPlugin::<TacticalPanelMaterial>::default(),
            UiMaterialPlugin::<PlasmaBarMaterial>::default(),
            UiMaterialPlugin::<DamageArcMaterial>::default(),
            UiMaterialPlugin::<ReticleSdfMaterial>::default(),
            UiMaterialPlugin::<SdfIconMaterial>::default(),
            UiMaterialPlugin::<VignetteFxMaterial>::default(),
        ))
        .init_resource::<HudMotionState>()
        .init_resource::<TitleSelectionState>()
        .add_systems(Startup, setup_hud.in_set(StartupSet::AttachSubsystems))
        .add_systems(
            Update,
            (
                tick_ui_shader_clocks,
                consume_hud_events_and_tick_motion,
                update_title_screen,
                update_pause_actions,
                update_pause_settings_controls,
            )
                .chain()
                .in_set(FrameSet::Ui),
        )
        .add_systems(
            Update,
            (
                update_vignette_and_visibility,
                update_reticle_and_damage_arcs,
                update_vitals_and_perks,
                update_ammo_and_field_upgrade,
                update_squad_and_boss_hud,
                update_splash_prompt_and_spectator,
                update_tarmac_drawer,
                update_killfeed_hud,
            )
                .chain()
                .after(consume_hud_events_and_tick_motion)
                .in_set(FrameSet::Ui),
        )
        // Zero 1-frame mouse-turn lag for 3D-to-2D diegetic objective & squad markers!
        .add_systems(
            PostUpdate,
            update_world_space_markers.after(TransformSystem::TransformPropagate),
        );
    }
}

/// Initializes all GPU SDF `UiMaterial` handles and spawns Title Screen, ESC Pause/Settings,
/// Reactive Combat HUD, Collapsible TarMAC 4x4 Drawer, Killfeed, and Diegetic Markers.
/// Strictly <= 9 parameters.
fn setup_hud(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    mut panel_mats: ResMut<Assets<TacticalPanelMaterial>>,
    mut bar_mats: ResMut<Assets<PlasmaBarMaterial>>,
    mut arc_mats: ResMut<Assets<DamageArcMaterial>>,
    mut ret_mats: ResMut<Assets<ReticleSdfMaterial>>,
    mut icon_mats: ResMut<Assets<SdfIconMaterial>>,
    mut vig_mats: ResMut<Assets<VignetteFxMaterial>>,
) {
    let fonts = UiFonts::load(&asset_server);

    let handles = HudShaderHandles {
        vignette: vig_mats.add(VignetteFxMaterial::default()),
        damage_arc: arc_mats.add(DamageArcMaterial::default()),
        reticle: ret_mats.add(ReticleSdfMaterial::default()),
        hp_bar: bar_mats.add(PlasmaBarMaterial::new(
            LIN_OFF_WHITE,
            LIN_TRACK_DARK,
            4.0,
            0.0,
            false,
        )),
        field_bar: bar_mats.add(PlasmaBarMaterial::new(
            LIN_ICE_CYAN,
            LIN_TRACK_DARK,
            3.0,
            0.0,
            false,
        )),
        boss_bar: bar_mats.add(PlasmaBarMaterial::new(
            LIN_CRIMSON,
            LinearRgba::new(0.035, 0.008, 0.012, 0.88),
            6.0,
            10.0,
            true,
        )),
        squad_plate: panel_mats.add(TacticalPanelMaterial::new(
            LIN_OBSIDIAN_DEEP,
            LIN_AMBER,
            14.0,
            2.0,
        )),
        boss_plate: panel_mats.add(TacticalPanelMaterial::new(
            LIN_OBSIDIAN_CRIMSON,
            LIN_CRIMSON,
            12.0,
            2.0,
        )),
        prompt_plate: panel_mats.add(TacticalPanelMaterial::new(
            LIN_OBSIDIAN_DEEP,
            LIN_AMBER,
            10.0,
            3.0,
        )),
        tarmac_plate: panel_mats.add(TacticalPanelMaterial::new(
            LIN_OBSIDIAN_DEEP,
            LIN_ICE_CYAN,
            14.0,
            2.0,
        )),
        perk_icons: [
            icon_mats.add(SdfIconMaterial::new(
                ICON_PERK_JUGGERNOG,
                LIN_CRIMSON,
                LIN_OBSIDIAN_DEEP,
            )),
            icon_mats.add(SdfIconMaterial::new(
                ICON_PERK_SPEED_COLA,
                LIN_EMERALD,
                LIN_OBSIDIAN_DEEP,
            )),
            icon_mats.add(SdfIconMaterial::new(
                ICON_PERK_DOUBLE_TAP,
                LIN_AMBER,
                LIN_OBSIDIAN_DEEP,
            )),
            icon_mats.add(SdfIconMaterial::new(
                ICON_PERK_STAMIN_UP,
                LIN_ICE_CYAN,
                LIN_OBSIDIAN_DEEP,
            )),
        ],
        weapon_silhouette: icon_mats.add(SdfIconMaterial::new(
            ICON_WPN_RIFLE,
            LIN_OFF_WHITE,
            LIN_OBSIDIAN_DEEP,
        )),
        pap_pips: icon_mats.add(SdfIconMaterial::new(
            ICON_PAP_PIPS,
            LIN_AETHER,
            LIN_STEEL,
        )),
        field_icon: icon_mats.add(SdfIconMaterial::new(
            ICON_FIELD_SHROUD,
            LIN_ICE_CYAN,
            LIN_OBSIDIAN_DEEP,
        )),
        boss_skull: icon_mats.add(SdfIconMaterial::new(
            ICON_WARDEN_SKULL,
            LIN_CRIMSON,
            LIN_OBSIDIAN_DEEP,
        )),
    };

    spawn_combat_hud(&mut commands, &fonts, &handles, &mut panel_mats);
    spawn_tarmac_drawer(&mut commands, &fonts, &handles);
    spawn_killfeed(&mut commands, &fonts, &mut icon_mats);
    spawn_world_markers(&mut commands, &fonts, &mut icon_mats);
    spawn_title_screen(&mut commands, &fonts, &mut panel_mats);
    spawn_pause_overlay(&mut commands, &fonts, &mut panel_mats);

    commands.insert_resource(handles);
    commands.insert_resource(fonts);
}
