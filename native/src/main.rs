mod ai;
mod animation;
mod audio;
mod combat;
mod core;
mod hud;
mod map;
mod render_fx;
mod weapons;

use ai::plugin::NeuralAiPlugin;
use animation::AnimationPlugin;
use audio::GameAudioPlugin;
use bevy::prelude::*;
use combat::CombatPlugin;
use core::assets::resolve_assets_dir;
use core::CorePlugin;
use hud::HudPlugin;
use render_fx::RenderFxPlugin;

fn find_asset_root() -> String {
    resolve_assets_dir().to_string_lossy().into_owned()
}

fn maybe_run_parity_check(asset_root: &str) -> bool {
    let args: Vec<String> = std::env::args().collect();
    let Some(pos) = args.iter().position(|a| a == "--parity-check") else {
        return false;
    };
    let in_path = args.get(pos + 1).expect("missing input JSON for --parity-check");
    let out_path = args.get(pos + 2).expect("missing output JSON for --parity-check");
    let raw = std::fs::read_to_string(in_path).expect("read parity input json");
    let seq: Vec<Vec<Vec<f32>>> = serde_json::from_str(&raw).expect("parse parity obs [T][4][168]");
    let mut brain = ai::tarmac::LazarusSquadBrain::load_best_available(std::path::Path::new(asset_root));
    let mut all_out: Vec<Vec<Vec<f32>>> = Vec::with_capacity(seq.len());
    let mut all_attn: Vec<Vec<Vec<f32>>> = Vec::with_capacity(seq.len());
    for step in &seq {
        let mut obs = [[0.0_f32; ai::tarmac::NN_INPUT_SIZE]; 4];
        for a in 0..4 {
            for i in 0..ai::tarmac::NN_INPUT_SIZE {
                obs[a][i] = step[a][i];
            }
        }
        let _ = brain.forward_squad(&obs);
        all_out.push((0..4).map(|a| brain.last_outputs[a].to_vec()).collect());
        all_attn.push((0..4).map(|a| brain.attn_matrix[a].to_vec()).collect());
    }
    let payload = serde_json::json!({
        "label": brain.label,
        "generation": brain.generation,
        "outputs": all_out,
        "attn": all_attn,
    });
    std::fs::write(out_path, serde_json::to_string(&payload).unwrap()).expect("write parity out");
    true
}

fn main() {
    let asset_root = find_asset_root();
    if maybe_run_parity_check(&asset_root) {
        return;
    }
    App::new()
        .add_plugins(
            DefaultPlugins
                .set(WindowPlugin {
                    primary_window: Some(Window {
                        title: "DEAD SECTOR // PROJECT LAZARUS (RUST + BEVY)".into(),
                        resolution: (1440.0_f32, 900.0_f32).into(),
                        resizable: true,
                        ..default()
                    }),
                    ..default()
                })
                .set(AssetPlugin {
                    file_path: asset_root,
                    ..default()
                }),
        )
        .add_plugins((
            CorePlugin,
            NeuralAiPlugin,
            CombatPlugin,
            GameAudioPlugin,
            AnimationPlugin,
            RenderFxPlugin,
            HudPlugin,
        ))
        .run();
}
