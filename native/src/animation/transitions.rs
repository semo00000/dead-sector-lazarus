//! Bug-Free Multi-Layer Cross-Fade Controller (`LayeredAnimTransitions`) for Bevy 0.15.3.
//!
//! Replaces Bevy 0.15.3's stock `AnimationTransitions` (which has an upstream bug at
//! `bevy_animation-0.15.3/src/transition.rs:120` declaring `remaining_weight = 1.0` OUTSIDE
//! the per-entity query loop, corrupting blend weights whenever >1 character transitions at once!).
//!
//! Features:
//! - Strictly per-entity, per-layer normalized weight accumulation (zero cross-entity corruption).
//! - Independent `LayerSlot` channels (`lower_or_full` + `upper`) so operators simultaneously
//!   cross-fade Lower-Body locomotion (`Idle`/`Walk`/`Run`) AND Upper-Body weapon stances
//!   (`Rifle_LowReady`/`Rifle_Aim`/`Rifle_TacSprint`/`Pistol_Ready`) on a single `AnimationPlayer`.
//! - Smoothstep (cubic Hermite) cross-fade curves + phase-synchronized `Walk <-> Run` transfers.
//! - Clean `player.stop(node)` cleanup when faded-out clips hit `weight <= 0.001`.

use bevy::prelude::*;

#[derive(Debug, Clone, Copy)]
struct FadingOutClip {
    node: AnimationNodeIndex,
    /// Raw linear fade remaining in `[0.0, 1.0]`, mapped through cubic smoothstep for weight.
    alpha: f32,
    /// Rate at which `alpha` declines per second (`1.0 / transition_secs`).
    decline_per_sec: f32,
    /// Initial weight captured at the moment fade-out started (prevents mid-transition pops!).
    start_weight: f32,
}

#[derive(Debug, Clone, Default)]
pub struct LayerSlot {
    main: Option<AnimationNodeIndex>,
    main_duration: f32,
    /// Overall layer master gain (`0.0..=1.0`), enabling full-body clips (Downed / Title) to
    /// smoothly silence upper-body overlay clips and vice versa.
    pub layer_weight: f32,
    fading: Vec<FadingOutClip>,
}

impl LayerSlot {
    pub fn new(layer_weight: f32) -> Self {
        Self {
            main: None,
            main_duration: 1.0,
            layer_weight,
            fading: Vec::with_capacity(4),
        }
    }

    #[inline]
    pub fn active_node(&self) -> Option<AnimationNodeIndex> {
        self.main
    }

    /// Smoothly cross-fades this layer to `new_node` over `fade_secs`.
    /// - If `sync_phase` is true and the old clip has positive duration, transfers normalized gait
    ///   phase `seek_time / old_dur` onto `new_node` so Walk<->Run feet stay 100% in step!
    /// - If `repeat` is true, loops forever; otherwise plays once and holds final frame.
    pub fn transition_to(
        &mut self,
        player: &mut AnimationPlayer,
        new_node: AnimationNodeIndex,
        new_duration: f32,
        fade_secs: f32,
        repeat: bool,
        sync_phase: bool,
        speed: f32,
    ) {
        if self.main == Some(new_node) {
            if let Some(a) = player.animation_mut(new_node) {
                a.set_speed(speed);
            }
            return;
        }

        let mut inherited_phase: Option<f32> = None;
        if let Some(old_node) = self.main.replace(new_node) {
            if let Some(old_anim) = player.animation(old_node) {
                if sync_phase && self.main_duration > 0.05 {
                    inherited_phase = Some((old_anim.seek_time() / self.main_duration).fract().abs());
                }
                if fade_secs > 0.005 {
                    let start_w = (old_anim.weight() / self.layer_weight.max(0.01)).clamp(0.0, 1.0);
                    if start_w > 0.01 {
                        // Avoid duplicate fade entries for same node
                        self.fading.retain(|f| f.node != old_node);
                        self.fading.push(FadingOutClip {
                            node: old_node,
                            alpha: 1.0,
                            decline_per_sec: 1.0 / fade_secs,
                            start_weight: start_w,
                        });
                    } else {
                        player.stop(old_node);
                    }
                } else {
                    player.stop(old_node);
                }
            }
        }
        self.main_duration = new_duration.max(0.05);

        // If `new_node` was currently fading out, reclaim it seamlessly without snapping!
        let reclaimed_w = self
            .fading
            .iter()
            .find(|f| f.node == new_node)
            .map(|f| f.start_weight * smoothstep01(f.alpha));
        self.fading.retain(|f| f.node != new_node);

        let initial_w = if fade_secs <= 0.005 {
            self.layer_weight
        } else {
            reclaimed_w.unwrap_or(0.01) * self.layer_weight
        };

        let anim = if reclaimed_w.is_some() {
            player.play(new_node)
        } else {
            player.start(new_node)
        };
        if repeat {
            anim.repeat();
        } else {
            anim.set_repeat(bevy::animation::RepeatAnimation::Never);
        }
        anim.set_speed(speed).set_weight(initial_w);
        if let Some(phi) = inherited_phase {
            anim.set_seek_time(phi * self.main_duration);
        }
    }

    /// Sets playback speed on the currently active clip of this layer (for real-time stride sync!).
    pub fn set_main_speed(&self, player: &mut AnimationPlayer, speed: f32) {
        if let Some(node) = self.main {
            if let Some(a) = player.animation_mut(node) {
                a.set_speed(speed);
            }
        }
    }

    /// Advances fade-outs and updates normalized per-layer clip weights on `player`.
    pub fn advance(&mut self, player: &mut AnimationPlayer, dt: f32) {
        let master = self.layer_weight.clamp(0.0, 1.0);
        let mut remaining = 1.0_f32;

        // Greedy top-down normalized blend strictly scoped to THIS entity & THIS layer!
        for f in self.fading.iter_mut().rev() {
            f.alpha = (f.alpha - f.decline_per_sec * dt).max(0.0);
            let smooth = smoothstep01(f.alpha) * f.start_weight;
            let w = (smooth * remaining).clamp(0.0, remaining);
            remaining = (remaining - w).max(0.0);
            if let Some(anim) = player.animation_mut(f.node) {
                anim.set_weight(w * master);
            }
        }

        if let Some(main_node) = self.main {
            if let Some(anim) = player.animation_mut(main_node) {
                anim.set_weight(remaining * master);
            }
        }

        // Cleanly stop & prune completed fade-outs
        self.fading.retain(|f| {
            let done = f.alpha <= 0.001;
            if done {
                player.stop(f.node);
            }
            !done
        });
    }

    /// Stops every clip managed by this layer cleanly.
    #[allow(dead_code)]
    pub fn clear(&mut self, player: &mut AnimationPlayer) {
        if let Some(m) = self.main.take() {
            player.stop(m);
        }
        for f in self.fading.drain(..) {
            player.stop(f.node);
        }
    }
}

/// Attached to every animated character & zombie `AnimationPlayer` entity.
#[derive(Component, Debug, Clone)]
pub struct LayeredAnimTransitions {
    /// Primary channel (Lower-Body locomotion for operators; Full-Body for zombies/boss).
    pub primary: LayerSlot,
    /// Secondary masked channel (Upper-Body weapon stances for operators; unused weight 0 for zombies).
    pub upper: LayerSlot,
    /// Full-body override channel (Title hero stances / Downed bleedout on operators).
    pub full_override: LayerSlot,
}

impl LayeredAnimTransitions {
    pub fn single_layer() -> Self {
        Self {
            primary: LayerSlot::new(1.0),
            upper: LayerSlot::new(0.0),
            full_override: LayerSlot::new(0.0),
        }
    }

    pub fn dual_layer_operator() -> Self {
        Self {
            primary: LayerSlot::new(1.0),
            upper: LayerSlot::new(1.0),
            full_override: LayerSlot::new(0.0),
        }
    }
}

#[inline]
fn smoothstep01(t: f32) -> f32 {
    let x = t.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Runs in `Update::FrameSet::Animation` to advance every character's independent layers cleanly.
pub fn advance_layered_transitions(
    time: Res<Time>,
    mut q: Query<(&mut LayeredAnimTransitions, &mut AnimationPlayer)>,
) {
    let dt = time.delta_secs().min(0.05);
    for (mut trans, mut player) in q.iter_mut() {
        trans.primary.advance(&mut player, dt);
        trans.upper.advance(&mut player, dt);
        trans.full_override.advance(&mut player, dt);
    }
}
