//! DEAD SECTOR: Project Lazarus — AAA Animation & Viewmodel Kinematics Plugin (`AnimationPlugin`).
//!
//! Zero-overlap specialist module owning:
//! - `springs.rs`     : Critically damped 2nd-order analytical `SpringF32`, `SpringVec3`, `SpringQuat`
//! - `transitions.rs` : Bug-free per-entity, per-layer `LayeredAnimTransitions` (replaces Bevy 0.15.3's
//!                      stock `AnimationTransitions` which leaks `remaining_weight` across entities)
//! - `character.rs`   : 3rd-person masked dual-layer operator animations, velocity stride sync,
//!                      real `mixamorig:RightHand` weapon sockets, 4 Title hero stances, post-anim pitch/recoil
//! - `zombie.rs`      : Stride-matched zombie hunched/feral/lunge/stagger/collapse + Lazarus Warden
//!                      stomp/roar/Phase III/reactor core pulse + post-anim directional bullet flinch
//! - `viewmodel.rs`   : 144Hz+ Call of Duty / Titanfall 2 spring-damped viewmodel kinematics, exact
//!                      measured optical ADS alignment, 5-stage live-magazine reload, slide/pump parts,
//!                      tactical knife slash arc, and `MuzzleSocket` / `EjectionPortSocket`

pub mod character;
pub mod springs;
pub mod transitions;
pub mod viewmodel;
pub mod zombie;

use bevy::app::Animation as BevyAnimationSet;
use bevy::prelude::*;
use bevy::transform::TransformSystem;

use crate::core::{FrameSet, StartupSet};

/// Post-skeletal procedural bone layering pass running strictly AFTER `bevy::app::Animation`
/// (`animate_targets`) and BEFORE `TransformSystem::TransformPropagate` so procedural aim-pitch,
/// recoil, and bullet hit-flinch offsets bake directly into GPU skinning with zero 1-frame lag!
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub struct PostAnimBonePass;

pub struct AnimationPlugin;

impl Plugin for AnimationPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<viewmodel::ViewmodelRigState>()
            // Startup: build dual-layer operator & multi-clip zombie/Warden AnimationGraphs
            .add_systems(
                Startup,
                (
                    character::init_soldier_anim_library,
                    zombie::init_zombie_anim_library,
                )
                    .in_set(StartupSet::AttachSubsystems),
            )
            // Unconditional Update match-reset listeners (never dropped across FixedUpdate!)
            .add_systems(
                Update,
                (
                    character::reset_operator_anim_on_match_reset,
                    viewmodel::reset_viewmodel_on_match_reset,
                )
                    .after(FrameSet::Lifecycle)
                    .before(FrameSet::Animation),
            )
            // Core Animation FrameSet (runs in parallel with RenderFx, Audio, and Ui!)
            .add_systems(
                Update,
                (
                    (
                        character::bind_operator_rigs,
                        character::sync_operator_roots,
                        character::drive_operator_animations_and_weapons,
                    )
                        .chain(),
                    (
                        zombie::bind_zombie_rigs,
                        zombie::sync_zombie_and_corpse_roots,
                        zombie::drive_zombie_and_warden_anims,
                    )
                        .chain(),
                    transitions::advance_layered_transitions,
                    viewmodel::drive_fps_viewmodel,
                )
                    .chain()
                    .in_set(FrameSet::Animation),
            )
            // Post-Animation Procedural Bone Layer (after Bevy skeletal evaluation, before TransformPropagate!)
            .configure_sets(
                PostUpdate,
                PostAnimBonePass
                    .after(BevyAnimationSet)
                    .before(TransformSystem::TransformPropagate),
            )
            .add_systems(
                PostUpdate,
                (
                    character::apply_operator_procedural_bones,
                    zombie::apply_zombie_procedural_flinch,
                )
                    .in_set(PostAnimBonePass),
            );
    }
}
