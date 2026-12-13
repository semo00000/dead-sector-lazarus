use bevy::audio::{AudioSink, AudioSinkPlayback, DefaultSpatialScale, SpatialScale, Volume};
use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use std::f32::consts::{PI, TAU};

use crate::core::components::ZombieKind;
use crate::core::events::{
    BossEvent, FieldUpgradeEvent, GrenadeDetonateEvent, HitConfirmEvent, InteractionEvent,
    InteractionKind, KillEvent, MovementEvent, PlayerDamagedEvent, RoundChangedEvent,
    WeaponFireEvent, WeaponStateEvent, ZombieAttackEvent,
};
use crate::core::state::{
    CameraRigState, ExplosionKind, FloorMaterialKind, GameMode, GameWorldState, MatchSettings,
    ReloadStage,
};
use crate::core::{FrameSet, StartupSet};
use crate::weapons::WeaponId;

pub const SAMPLE_RATE: u32 = 44_100;
const SPATIAL_CULL_DIST: f32 = 30.0;

// =============================================================================
// Pure-Rust 44.1 kHz DSP Primitives (Cytomic TPT SVF, Moorer Bunker Reverb,
// Modal Metallic Resonator, Paul Kellet Pink Noise & Asymmetric Soft-Clipper)
// =============================================================================

struct Rng32(u32);

impl Rng32 {
    #[inline]
    fn new(seed: u32) -> Self {
        Self(seed.max(1))
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }

    #[inline]
    fn white(&mut self) -> f32 {
        ((self.next_u32() >> 8) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
    }

    #[inline]
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u32() >> 8) as f32 / ((1u32 << 24) as f32);
        lo + (hi - lo) * u
    }
}

/// Paul Kellet 3-pole pink noise filter for warm ballistic blasts & bunker airflow.
struct PinkNoise {
    rng: Rng32,
    b0: f32,
    b1: f32,
    b2: f32,
}

impl PinkNoise {
    fn new(seed: u32) -> Self {
        Self {
            rng: Rng32::new(seed),
            b0: 0.0,
            b1: 0.0,
            b2: 0.0,
        }
    }

    #[inline]
    fn next(&mut self) -> f32 {
        let w = self.rng.white();
        self.b0 = 0.99765 * self.b0 + w * 0.0990460;
        self.b1 = 0.96300 * self.b1 + w * 0.2965164;
        self.b2 = 0.57000 * self.b2 + w * 1.0526913;
        (self.b0 + self.b1 + self.b2 + w * 0.1848) * 0.22
    }
}

/// Cytomic Linear Trapezoidal State Variable Filter (unconditionally stable under rapid sweeps).
struct TptSvf {
    ic1eq: f32,
    ic2eq: f32,
}

impl TptSvf {
    fn new() -> Self {
        Self {
            ic1eq: 0.0,
            ic2eq: 0.0,
        }
    }

    /// Processes 1 sample and returns `(lowpass, bandpass, highpass)`.
    #[inline]
    fn process(&mut self, v0: f32, cutoff_hz: f32, q: f32, sr: f32) -> (f32, f32, f32) {
        let fc = cutoff_hz.clamp(20.0, sr * 0.45);
        let g = (PI * fc / sr).tan();
        let k = 1.0 / q.max(0.35);
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        let v3 = v0 - self.ic2eq;
        let v1 = a1 * self.ic1eq + a2 * v3;
        let v2 = self.ic2eq + a2 * self.ic1eq + a3 * v3;
        self.ic1eq = 2.0 * v1 - self.ic1eq;
        self.ic2eq = 2.0 * v2 - self.ic2eq;
        let lp = v2;
        let bp = v1;
        let hp = v0 - k * v1 - v2;
        (lp, bp, hp)
    }
}

struct LpComb {
    buf: Vec<f32>,
    idx: usize,
    lp: f32,
    feedback: f32,
    damp: f32,
}

impl LpComb {
    fn new(len: usize, feedback: f32, damp: f32) -> Self {
        Self {
            buf: vec![0.0; len.max(16)],
            idx: 0,
            lp: 0.0,
            feedback,
            damp,
        }
    }

    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        let y = self.buf[self.idx];
        self.lp = y * (1.0 - self.damp) + self.lp * self.damp;
        self.buf[self.idx] = x + self.lp * self.feedback;
        self.idx += 1;
        if self.idx >= self.buf.len() {
            self.idx = 0;
        }
        y
    }
}

struct Allpass {
    buf: Vec<f32>,
    idx: usize,
    gain: f32,
}

impl Allpass {
    fn new(len: usize, gain: f32) -> Self {
        Self {
            buf: vec![0.0; len.max(8)],
            idx: 0,
            gain,
        }
    }

    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        let b = self.buf[self.idx];
        let v = x + b * self.gain;
        self.buf[self.idx] = v;
        self.idx += 1;
        if self.idx >= self.buf.len() {
            self.idx = 0;
        }
        b - v * self.gain
    }
}

/// Moorer-style Underground Concrete Bunker Reverb:
/// 6 concrete early-reflection taps + 4 parallel LP-damped comb filters + 2 series allpass diffusers.
struct BunkerReverb {
    er_buf: Vec<f32>,
    er_idx: usize,
    combs: [LpComb; 4],
    aps: [Allpass; 2],
}

impl BunkerReverb {
    fn new(feedback: f32, damp: f32) -> Self {
        Self {
            er_buf: vec![0.0; 2800], // ~63.5ms at 44.1kHz
            er_idx: 0,
            combs: [
                LpComb::new(1559, feedback, damp),
                LpComb::new(1847, feedback * 0.985, damp + 0.03),
                LpComb::new(2131, feedback * 0.97, damp + 0.05),
                LpComb::new(2417, feedback * 0.955, damp + 0.07),
            ],
            aps: [Allpass::new(347, 0.62), Allpass::new(503, 0.58)],
        }
    }

    fn process(&mut self, x: f32) -> f32 {
        const TAPS: [(usize, f32); 6] = [
            (322, 0.34),
            (609, -0.28),
            (931, 0.24),
            (1385, -0.19),
            (1927, 0.15),
            (2567, -0.11),
        ];
        self.er_buf[self.er_idx] = x;
        let len = self.er_buf.len();
        let mut er = 0.0_f32;
        for &(delay, g) in &TAPS {
            let ri = (self.er_idx + len - delay) % len;
            er += self.er_buf[ri] * g;
        }
        self.er_idx += 1;
        if self.er_idx >= len {
            self.er_idx = 0;
        }

        let comb_in = x + er * 0.45;
        let mut tail = 0.0_f32;
        for c in &mut self.combs {
            tail += c.process(comb_in);
        }
        tail *= 0.25;
        for ap in &mut self.aps {
            tail = ap.process(tail);
        }
        er * 0.45 + tail * 0.75
    }
}

#[inline]
fn soft_clip(x: f32, drive: f32) -> f32 {
    let d = drive.max(0.1);
    (x * d).tanh() / d.tanh()
}

/// Evaluates an inharmonic metallic modal burst (steel bolt, brass casing, pin ring).
#[inline]
fn modal_metal(t: f32, base_hz: f32, decay: f32) -> f32 {
    if t < 0.0 {
        return 0.0;
    }
    const RATIOS: [(f32, f32, f32); 5] = [
        (1.00, 1.00, 1.00),
        (2.31, 0.62, 1.35),
        (3.87, 0.38, 1.80),
        (5.42, 0.24, 2.30),
        (7.18, 0.14, 2.95),
    ];
    let mut sum = 0.0_f32;
    for &(r, amp, dm) in &RATIOS {
        sum += (TAU * base_hz * r * t).sin() * (-t * decay * dm).exp() * amp;
    }
    sum * 0.42
}

/// Soft-limits and normalizes peak cleanly below `target_peak` (guarantees zero NaN/clipping).
fn finalize_buffer(buf: &mut [f32], target_peak: f32) {
    let mut max_abs = 0.0_f32;
    for s in buf.iter_mut() {
        if !s.is_finite() {
            *s = 0.0;
        }
        *s = soft_clip(*s, 1.25);
        max_abs = max_abs.max(s.abs());
    }
    if max_abs > 1e-6 {
        let gain = (target_peak / max_abs).min(1.65);
        for s in buf.iter_mut() {
            *s = (*s * gain).clamp(-0.97, 0.97);
        }
    }
    // 2ms fade-out tail prevents end-of-buffer click
    let fade = (SAMPLE_RATE as usize / 500).min(buf.len());
    let n = buf.len();
    for i in 0..fade {
        let k = (fade - i) as f32 / fade as f32;
        buf[n - fade + i] *= k;
    }
}

fn encode_wav_i16(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let num_samples = samples.len() as u32;
    let data_bytes = num_samples * 2;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // Mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        let clamped = (s.clamp(-1.0, 1.0) * 32760.0) as i16;
        out.extend_from_slice(&clamped.to_le_bytes());
    }
    out
}

// =============================================================================
// 5-Layer Procedural Firearm & Foley Synthesizers (44,100 Hz)
// =============================================================================

struct WeaponAudioRecipe {
    dur: f32,
    sub_start_hz: f32,
    sub_end_hz: f32,
    sub_decay: f32,
    crack_hz: f32,
    crack_decay: f32,
    body_lp_hz: f32,
    body_decay: f32,
    bolt_delay: f32,
    bolt_hz: f32,
    pump_action: bool,
    reverb_mix: f32,
    reverb_fb: f32,
    casing_delay: f32,
    casing_hz: f32,
    drive: f32,
}

fn weapon_recipe(id: WeaponId) -> WeaponAudioRecipe {
    match id {
        WeaponId::M1911 => WeaponAudioRecipe {
            dur: 0.42,
            sub_start_hz: 175.0,
            sub_end_hz: 58.0,
            sub_decay: 28.0,
            crack_hz: 3400.0,
            crack_decay: 95.0,
            body_lp_hz: 1150.0,
            body_decay: 26.0,
            bolt_delay: 0.014,
            bolt_hz: 1650.0,
            pump_action: false,
            reverb_mix: 0.24,
            reverb_fb: 0.74,
            casing_delay: 0.21,
            casing_hz: 4100.0,
            drive: 2.2,
        },
        WeaponId::M14 => WeaponAudioRecipe {
            dur: 0.62,
            sub_start_hz: 145.0,
            sub_end_hz: 40.0,
            sub_decay: 16.0,
            crack_hz: 2600.0,
            crack_decay: 68.0,
            body_lp_hz: 860.0,
            body_decay: 14.0,
            bolt_delay: 0.018,
            bolt_hz: 1180.0,
            pump_action: false,
            reverb_mix: 0.34,
            reverb_fb: 0.82,
            casing_delay: 0.26,
            casing_hz: 3350.0,
            drive: 2.8,
        },
        WeaponId::Mp40 => WeaponAudioRecipe {
            dur: 0.38,
            sub_start_hz: 195.0,
            sub_end_hz: 70.0,
            sub_decay: 32.0,
            crack_hz: 3900.0,
            crack_decay: 110.0,
            body_lp_hz: 1450.0,
            body_decay: 30.0,
            bolt_delay: 0.004,
            bolt_hz: 920.0,
            pump_action: false,
            reverb_mix: 0.22,
            reverb_fb: 0.72,
            casing_delay: 0.195,
            casing_hz: 4850.0,
            drive: 2.1,
        },
        WeaponId::Ak74u => WeaponAudioRecipe {
            dur: 0.48,
            sub_start_hz: 165.0,
            sub_end_hz: 52.0,
            sub_decay: 22.0,
            crack_hz: 4400.0,
            crack_decay: 82.0,
            body_lp_hz: 1320.0,
            body_decay: 20.0,
            bolt_delay: 0.011,
            bolt_hz: 1850.0,
            pump_action: false,
            reverb_mix: 0.28,
            reverb_fb: 0.78,
            casing_delay: 0.215,
            casing_hz: 4300.0,
            drive: 2.6,
        },
        WeaponId::Stg44 => WeaponAudioRecipe {
            dur: 0.52,
            sub_start_hz: 155.0,
            sub_end_hz: 48.0,
            sub_decay: 20.0,
            crack_hz: 3100.0,
            crack_decay: 78.0,
            body_lp_hz: 1020.0,
            body_decay: 18.0,
            bolt_delay: 0.014,
            bolt_hz: 1340.0,
            pump_action: false,
            reverb_mix: 0.28,
            reverb_fb: 0.79,
            casing_delay: 0.235,
            casing_hz: 3850.0,
            drive: 2.5,
        },
        WeaponId::Galil => WeaponAudioRecipe {
            dur: 0.50,
            sub_start_hz: 160.0,
            sub_end_hz: 50.0,
            sub_decay: 22.0,
            crack_hz: 4800.0,
            crack_decay: 86.0,
            body_lp_hz: 1220.0,
            body_decay: 21.0,
            bolt_delay: 0.010,
            bolt_hz: 2100.0,
            pump_action: false,
            reverb_mix: 0.27,
            reverb_fb: 0.78,
            casing_delay: 0.22,
            casing_hz: 5150.0,
            drive: 2.4,
        },
        WeaponId::Stakeout => WeaponAudioRecipe {
            dur: 0.72,
            sub_start_hz: 128.0,
            sub_end_hz: 34.0,
            sub_decay: 11.5,
            crack_hz: 1900.0,
            crack_decay: 48.0,
            body_lp_hz: 680.0,
            body_decay: 10.5,
            bolt_delay: 0.018,
            bolt_hz: 780.0,
            pump_action: true,
            reverb_mix: 0.38,
            reverb_fb: 0.84,
            casing_delay: 0.34,
            casing_hz: 1750.0,
            drive: 3.2,
        },
        WeaponId::Raygun => WeaponAudioRecipe {
            dur: 0.52,
            sub_start_hz: 220.0,
            sub_end_hz: 44.0,
            sub_decay: 14.0,
            crack_hz: 2400.0,
            crack_decay: 40.0,
            body_lp_hz: 1600.0,
            body_decay: 16.0,
            bolt_delay: 0.0,
            bolt_hz: 0.0,
            pump_action: false,
            reverb_mix: 0.30,
            reverb_fb: 0.80,
            casing_delay: 0.0,
            casing_hz: 0.0,
            drive: 2.0,
        },
    }
}

fn synth_weapon_shot_samples(id: WeaponId, variant: u32) -> Vec<f32> {
    if id == WeaponId::Raygun {
        return synth_raygun_samples(variant);
    }
    let r = weapon_recipe(id);
    let sr = SAMPLE_RATE as f32;
    let n = (sr * r.dur) as usize;
    let mut buf = vec![0.0_f32; n];
    let seed = (id.index() as u32 + 1) * 1337 + variant * 9199 + 17;
    let mut rng = Rng32::new(seed);
    let mut pink = PinkNoise::new(seed.wrapping_add(77));
    let mut crack_svf = TptSvf::new();
    let mut body_svf = TptSvf::new();
    let mut pump_svf = TptSvf::new();
    let mut reverb = BunkerReverb::new(r.reverb_fb, 0.46);

    let pitch_jit = 0.965 + (variant as f32) * 0.035;
    let mut sub_phase = 0.0_f32;

    // 3 randomized shell casing bounce timestamps
    let c0 = r.casing_delay + rng.range(-0.015, 0.022);
    let c1 = c0 + rng.range(0.055, 0.088);
    let c2 = c1 + rng.range(0.035, 0.062);

    for i in 0..n {
        let t = i as f32 / sr;
        let w = rng.white();
        let p = pink.next();

        // Layer 1: Supersonic Transient Crack (0..25ms)
        let (_, crack_bp, crack_hp) =
            crack_svf.process(w, r.crack_hz * pitch_jit, 1.35, sr);
        let dirac = if i < 24 { (1.0 - i as f32 / 24.0) * 0.85 } else { 0.0 };
        let crack = (crack_bp * 0.72 + crack_hp * 0.45 + dirac) * (-t * r.crack_decay).exp();

        // Layer 2: Sub-Bass Chest Thump + Propellant Blast Body
        let sub_f = (r.sub_end_hz + (r.sub_start_hz - r.sub_end_hz) * (-t * 42.0).exp()) * pitch_jit;
        sub_phase += TAU * sub_f / sr;
        let sub_osc = (sub_phase.sin() * 0.78 + (sub_phase * 2.0).sin() * 0.22)
            * (-t * r.sub_decay).exp();
        let (body_lp, _, _) =
            body_svf.process(p * 1.45 + w * 0.35, r.body_lp_hz * (-t * 6.0).exp().max(0.28), 0.85, sr);
        let body = body_lp * (-t * r.body_decay).exp();
        let punch = soft_clip(sub_osc * 0.88 + body * 0.78, r.drive);

        // Layer 3: Mechanical Bolt / Action Foley (+ Twin-Bar Pump CHK-CHK on Stakeout!)
        let bolt = modal_metal(t - r.bolt_delay, r.bolt_hz * pitch_jit, 95.0) * 0.34;
        let mut pump = 0.0_f32;
        if r.pump_action {
            let p1 = t - 0.255;
            let p2 = t - 0.375;
            let (_, p_bp, _) = pump_svf.process(w, 1650.0, 2.2, sr);
            if p1 > 0.0 && p1 < 0.085 {
                pump += (p_bp * 0.42 + modal_metal(p1, 920.0, 58.0) * 0.55) * (-p1 * 38.0).exp();
            }
            if p2 > 0.0 && p2 < 0.095 {
                pump += (p_bp * 0.48 + modal_metal(p2, 1280.0, 62.0) * 0.60) * (-p2 * 42.0).exp();
            }
        }

        // Layer 4: Underground Concrete Bunker Reverb Tail
        let dry_blast = crack * 0.78 + punch * 0.92;
        let rev = reverb.process(dry_blast * 0.65);

        // Layer 5: Delayed Metallic Brass Shell Casing Clinks (-16 dB tactile detail)
        let casing = (modal_metal(t - c0, r.casing_hz * pitch_jit, 85.0) * 1.0
            + modal_metal(t - c1, r.casing_hz * pitch_jit * 1.04, 105.0) * 0.62
            + modal_metal(t - c2, r.casing_hz * pitch_jit * 0.97, 130.0) * 0.36)
            * 0.14;

        buf[i] = dry_blast * (1.0 - r.reverb_mix * 0.35) + rev * r.reverb_mix + bolt + pump * 0.55 + casing;
    }

    finalize_buffer(&mut buf, 0.92);
    buf
}

fn synth_raygun_samples(variant: u32) -> Vec<f32> {
    let sr = SAMPLE_RATE as f32;
    let dur = 0.50_f32;
    let n = (sr * dur) as usize;
    let mut buf = vec![0.0_f32; n];
    let mut rng = Rng32::new(8080 + variant * 131);
    let mut reverb = BunkerReverb::new(0.80, 0.32);
    let mut p_main = 0.0_f32;
    let mut p_sub = 0.0_f32;
    let jit = 0.97 + variant as f32 * 0.03;

    for i in 0..n {
        let t = i as f32 / sr;
        let freq = (2400.0 * (-t * 15.5).exp() + 240.0) * jit;
        let fm = (TAU * 52.0 * t).sin() * 140.0 * (-t * 6.0).exp();
        p_main += TAU * (freq + fm) / sr;

        let sub_f = (220.0 * (-t * 28.0).exp() + 44.0) * jit;
        p_sub += TAU * sub_f / sr;

        let chirp = (p_main.sin() * 0.65 + (p_main * 2.01).sin() * 0.25 + (p_main * 3.0).sin() * 0.12)
            * (-t * 9.5).exp();
        let sub = p_sub.sin() * (-t * 14.0).exp() * 0.62;
        let buzz = rng.white() * (-t * 55.0).exp() * 0.22;
        let dry = soft_clip(chirp + sub + buzz, 1.8);
        let rev = reverb.process(dry * 0.55);
        buf[i] = dry * 0.82 + rev * 0.32;
    }
    finalize_buffer(&mut buf, 0.88);
    buf
}

/// Pack-a-Punch Aether Harmonic Plasma Overlay layered concurrently on `pap_tier >= 1` shots!
fn synth_pap_overlay_samples(tier: u8) -> Vec<f32> {
    let sr = SAMPLE_RATE as f32;
    let dur = 0.36_f32;
    let n = (sr * dur) as usize;
    let mut buf = vec![0.0_f32; n];
    let mut p1 = 0.0_f32;
    let mut p2 = 0.0_f32;
    let base_mult = match tier {
        1 => 1.0,
        2 => 1.16,
        _ => 1.32,
    };
    for i in 0..n {
        let t = i as f32 / sr;
        let f1 = (1850.0 * (-t * 18.0).exp() + 360.0) * base_mult;
        let f2 = f1 * 1.498; // Perfect fifth Aether harmonic
        p1 += TAU * f1 / sr;
        p2 += TAU * f2 / sr;
        let env = (t * 250.0).min(1.0) * (-t * 11.5).exp();
        let shimmer = (TAU * 2950.0 * base_mult * t).sin() * (-t * 16.0).exp() * 0.25;
        buf[i] = (p1.sin() * 0.62 + p2.sin() * 0.34 + shimmer) * env * 0.65;
    }
    finalize_buffer(&mut buf, 0.72);
    buf
}

fn synth_reload_stage_samples(stage: ReloadStage) -> Vec<f32> {
    let sr = SAMPLE_RATE as f32;
    let dur = match stage {
        ReloadStage::BoltRack => 0.28,
        ReloadStage::ShellInsert => 0.16,
        _ => 0.22,
    };
    let n = (sr * dur) as usize;
    let mut buf = vec![0.0_f32; n];
    let mut rng = Rng32::new(7100 + stage as u32 * 997);
    let mut svf = TptSvf::new();

    for i in 0..n {
        let t = i as f32 / sr;
        let w = rng.white();
        let s = match stage {
            ReloadStage::MagOut => {
                let (_, bp, _) = svf.process(w, 1450.0, 2.0, sr);
                let latch = modal_metal(t, 1280.0, 95.0) * 0.75;
                let slide = bp * (-t * 32.0).exp() * 0.45;
                latch + slide
            }
            ReloadStage::MagInsert => {
                let (_, bp, _) = svf.process(w, 920.0, 1.5, sr);
                let thud = (TAU * 145.0 * t).sin() * (-t * 48.0).exp() * 0.70;
                let click = modal_metal(t - 0.032, 1920.0, 88.0) * 0.85;
                thud + bp * (-t * 44.0).exp() * 0.40 + click
            }
            ReloadStage::BoltRack => {
                let (_, bp, _) = svf.process(w, 2300.0, 2.4, sr);
                let pull = (modal_metal(t, 1520.0, 70.0) + bp * (-t * 35.0).exp() * 0.45) * 0.72;
                let slam = modal_metal(t - 0.105, 1180.0, 62.0) * 0.95
                    + (TAU * 180.0 * (t - 0.105).max(0.0)).sin()
                        * (-(t - 0.105).max(0.0) * 55.0).exp()
                        * if t > 0.105 { 0.45 } else { 0.0 };
                pull + slam
            }
            ReloadStage::ShellInsert => {
                let (_, bp, _) = svf.process(w, 1650.0, 2.6, sr);
                modal_metal(t, 1420.0, 95.0) * 0.65 + bp * (-t * 62.0).exp() * 0.55
            }
            ReloadStage::None => modal_metal(t, 2400.0, 140.0) * 0.55, // Dry fire / switch click
        };
        buf[i] = s;
    }
    finalize_buffer(&mut buf, 0.72);
    buf
}

fn synth_footstep_samples(surface: FloorMaterialKind, variant: u32) -> Vec<f32> {
    let sr = SAMPLE_RATE as f32;
    let dur = 0.15_f32;
    let n = (sr * dur) as usize;
    let mut buf = vec![0.0_f32; n];
    let mut rng = Rng32::new(3300 + (surface as u32) * 503 + variant * 97);
    let mut svf = TptSvf::new();
    let jit = 0.92 + variant as f32 * 0.055;

    for i in 0..n {
        let t = i as f32 / sr;
        let w = rng.white();
        let heel = (TAU * (96.0 * jit) * t).sin() * (-t * 58.0).exp();
        let s = match surface {
            FloorMaterialKind::Concrete => {
                let (lp, bp, _) = svf.process(w, 680.0 * jit, 1.1, sr);
                heel * 0.55 + (lp * 0.5 + bp * 0.45) * (-t * 42.0).exp()
            }
            FloorMaterialKind::MetalGrate => {
                let (_, bp, _) = svf.process(w, 1950.0 * jit, 2.2, sr);
                let ring = modal_metal(t, 440.0 * jit, 34.0) * 0.52;
                heel * 0.35 + bp * (-t * 46.0).exp() * 0.42 + ring
            }
            FloorMaterialKind::WetSteel => {
                let (_, bp, hp) = svf.process(w, 2600.0 * jit, 1.8, sr);
                let ring = modal_metal(t, 360.0 * jit, 42.0) * 0.38;
                let splash = hp * (-t * 36.0).exp() * 0.32;
                heel * 0.48 + bp * (-t * 40.0).exp() * 0.30 + ring + splash
            }
        };
        buf[i] = s;
    }
    finalize_buffer(&mut buf, 0.58);
    buf
}

fn synth_land_samples(heavy: bool) -> Vec<f32> {
    let sr = SAMPLE_RATE as f32;
    let dur = if heavy { 0.36 } else { 0.19 };
    let n = (sr * dur) as usize;
    let mut buf = vec![0.0_f32; n];
    let mut pink = PinkNoise::new(if heavy { 9901 } else { 9902 });
    let mut svf = TptSvf::new();
    let mut ph = 0.0_f32;
    for i in 0..n {
        let t = i as f32 / sr;
        let f = if heavy { 95.0 * (-t * 16.0).exp() + 34.0 } else { 115.0 * (-t * 24.0).exp() + 52.0 };
        ph += TAU * f / sr;
        let thud = ph.sin() * (-t * if heavy { 14.0 } else { 28.0 }).exp();
        let (lp, bp, _) = svf.process(pink.next(), if heavy { 420.0 } else { 780.0 }, 1.0, sr);
        let gear = if heavy { modal_metal(t - 0.025, 1150.0, 55.0) * 0.22 } else { 0.0 };
        buf[i] = thud * 0.82 + (lp * 0.55 + bp * 0.25) * (-t * 22.0).exp() + gear;
    }
    finalize_buffer(&mut buf, if heavy { 0.86 } else { 0.64 });
    buf
}

fn synth_slide_scrape_samples() -> Vec<f32> {
    let sr = SAMPLE_RATE as f32;
    let dur = 0.54_f32;
    let n = (sr * dur) as usize;
    let mut buf = vec![0.0_f32; n];
    let mut pink = PinkNoise::new(4123);
    let mut svf = TptSvf::new();
    for i in 0..n {
        let t = i as f32 / sr;
        let env = (t * 28.0).min(1.0) * (-(t / dur) * 2.4).exp();
        let fc = 1900.0 * (1.0 - t / dur * 0.55) + 420.0;
        let (_, bp, hp) = svf.process(pink.next() * 1.4, fc, 1.4, sr);
        buf[i] = (bp * 0.65 + hp * 0.22) * env;
    }
    finalize_buffer(&mut buf, 0.55);
    buf
}

fn synth_hit_feedback_samples(headshot: bool) -> Vec<f32> {
    let sr = SAMPLE_RATE as f32;
    let dur = if headshot { 0.18 } else { 0.07 };
    let n = (sr * dur) as usize;
    let mut buf = vec![0.0_f32; n];
    let mut rng = Rng32::new(if headshot { 99123 } else { 44123 });
    let mut svf = TptSvf::new();
    for i in 0..n {
        let t = i as f32 / sr;
        let w = rng.white();
        if headshot {
            // Visceral wet skull crunch + crisp double-harmonic crit ping!
            let (_, crunch_bp, _) = svf.process(w, 1450.0, 1.5, sr);
            let crunch = crunch_bp * (-t * 42.0).exp() * 0.95;
            let skull_pop = (TAU * (640.0 * (-t * 25.0).exp() + 260.0) * t).sin() * (-t * 36.0).exp() * 0.70;
            let ping = ((TAU * 2240.0 * t).sin() * 0.65 + (TAU * 3360.0 * t).sin() * 0.35)
                * (-t * 22.0).exp()
                * 0.58;
            buf[i] = crunch + skull_pop + ping;
        } else {
            let (_, bp, _) = svf.process(w, 1200.0, 1.8, sr);
            let tick = (TAU * 980.0 * t).sin() * (-t * 68.0).exp() * 0.68;
            buf[i] = tick + bp * (-t * 85.0).exp() * 0.38;
        }
    }
    finalize_buffer(&mut buf, if headshot { 0.85 } else { 0.64 });
    buf
}

fn synth_kill_thump_samples() -> Vec<f32> {
    let sr = SAMPLE_RATE as f32;
    let n = (sr * 0.14) as usize;
    let mut buf = vec![0.0_f32; n];
    for i in 0..n {
        let t = i as f32 / sr;
        let thump = (TAU * 98.0 * t).sin() * (-t * 28.0).exp() * 0.72;
        let snap = (TAU * 1480.0 * t).sin() * (-t * 55.0).exp() * 0.32;
        buf[i] = thump + snap;
    }
    finalize_buffer(&mut buf, 0.66);
    buf
}

fn synth_explosion_samples(is_energy: bool) -> Vec<f32> {
    let sr = SAMPLE_RATE as f32;
    let dur = if is_energy { 0.75 } else { 1.35 };
    let n = (sr * dur) as usize;
    let mut buf = vec![0.0_f32; n];
    let mut pink = PinkNoise::new(if is_energy { 5511 } else { 6622 });
    let mut rng = Rng32::new(if is_energy { 7733 } else { 8844 });
    let mut svf = TptSvf::new();
    let mut reverb = BunkerReverb::new(0.86, 0.52);
    let mut sub_p = 0.0_f32;

    for i in 0..n {
        let t = i as f32 / sr;
        let sub_f = if is_energy {
            165.0 * (-t * 14.0).exp() + 40.0
        } else {
            98.0 * (-t * 9.0).exp() + 26.0
        };
        sub_p += TAU * sub_f / sr;
        let sub = sub_p.sin() * (-t * if is_energy { 6.5 } else { 3.6 }).exp();
        let fc = if is_energy {
            2400.0 * (-t * 6.0).exp() + 260.0
        } else {
            1800.0 * (-t * 4.5).exp() + 140.0
        };
        let (lp, bp, _) = svf.process(pink.next() * 1.8 + rng.white() * 0.45, fc, 1.1, sr);
        let crack = rng.white() * (-t * 65.0).exp() * 0.85;
        let debris = if !is_energy && t > 0.12 && t < 0.75 {
            let g = rng.white();
            if g > 0.94 { g * (-t * 2.5).exp() * 0.45 } else { 0.0 }
        } else {
            0.0
        };
        let dry = soft_clip(sub * 0.95 + lp * (-t * 3.8).exp() * 0.85 + bp * 0.35 + crack, 2.8);
        let rev = reverb.process(dry * 0.55);
        buf[i] = dry * 0.78 + rev * 0.48 + debris;
    }
    finalize_buffer(&mut buf, 0.94);
    buf
}

fn synth_armor_or_hurt_samples(armor_break: bool) -> Vec<f32> {
    let sr = SAMPLE_RATE as f32;
    let dur = if armor_break { 0.34 } else { 0.22 };
    let n = (sr * dur) as usize;
    let mut buf = vec![0.0_f32; n];
    let mut rng = Rng32::new(if armor_break { 9191 } else { 8181 });
    let mut svf = TptSvf::new();
    for i in 0..n {
        let t = i as f32 / sr;
        let w = rng.white();
        if armor_break {
            // Ceramic plate shatter + metallic scatter
            let (_, bp, hp) = svf.process(w, 3400.0, 1.6, sr);
            let shatter = (bp * 0.55 + hp * 0.55) * (-t * 18.0).exp();
            let shards = modal_metal(t, 2850.0, 26.0) * 0.65 + modal_metal(t - 0.045, 3920.0, 32.0) * 0.50;
            buf[i] = shatter + shards;
        } else {
            let thud = (TAU * (110.0 * (-t * 22.0).exp() + 42.0) * t).sin() * (-t * 18.0).exp();
            let (lp, _, _) = svf.process(w, 520.0, 1.0, sr);
            buf[i] = thud * 0.82 + lp * (-t * 26.0).exp() * 0.55;
        }
    }
    finalize_buffer(&mut buf, 0.82);
    buf
}

fn synth_knife_samples(hit_flesh: bool) -> Vec<f32> {
    let sr = SAMPLE_RATE as f32;
    let dur = 0.20_f32;
    let n = (sr * dur) as usize;
    let mut buf = vec![0.0_f32; n];
    let mut rng = Rng32::new(if hit_flesh { 5151 } else { 4141 });
    let mut svf = TptSvf::new();
    for i in 0..n {
        let t = i as f32 / sr;
        let w = rng.white();
        let fc = 2800.0 * (-t * 14.0).exp() + 480.0;
        let (_, bp, _) = svf.process(w, fc, 1.9, sr);
        let whoosh = bp * (t * 45.0).min(1.0) * (-t * 22.0).exp();
        let slice = if hit_flesh {
            (TAU * 135.0 * t).sin() * (-t * 32.0).exp() * 0.65 + modal_metal(t, 1680.0, 75.0) * 0.35
        } else {
            0.0
        };
        buf[i] = whoosh * 0.72 + slice;
    }
    finalize_buffer(&mut buf, 0.78);
    buf
}

/// Formant-filtered zombie vocal tract & Warden biomechanical horn-roar synthesis!
fn synth_creature_vocal_samples(kind: ZombieKind, variant: u32) -> Vec<f32> {
    let sr = SAMPLE_RATE as f32;
    let (dur, f0, fm_rate, f1, f2, rev_mix) = match kind {
        ZombieKind::WardenBoss => (1.65, 48.0, 16.0, 320.0, 780.0, 0.44),
        ZombieKind::Brute => (0.85, 72.0, 19.0, 410.0, 920.0, 0.32),
        ZombieKind::Sprinter => (0.48, 225.0 + variant as f32 * 24.0, 34.0, 880.0, 2150.0, 0.26),
        ZombieKind::Trooper => (0.64, 112.0 + variant as f32 * 14.0, 22.0, 520.0, 1280.0, 0.28),
    };
    let n = (sr * dur) as usize;
    let mut buf = vec![0.0_f32; n];
    let mut rng = Rng32::new(27182 + (kind as u32) * 313 + variant * 101);
    let mut svf1 = TptSvf::new();
    let mut svf2 = TptSvf::new();
    let mut reverb = BunkerReverb::new(0.84, 0.45);
    let mut ph = 0.0_f32;

    for i in 0..n {
        let t = i as f32 / sr;
        let u = t / dur;
        let env = (t * 10.0).min(1.0) * (1.0 - u).powf(1.45);
        let pitch_contour = f0 * (1.0 + 0.14 * (TAU * 1.4 * u).sin() - 0.18 * u);
        let vibrato = (TAU * fm_rate * t).sin() * (pitch_contour * 0.12);
        ph += TAU * (pitch_contour + vibrato) / sr;

        // Glottal sawtooth-like rich source + guttural breath grit
        let glottal = (ph.sin() + 0.52 * (2.0 * ph).sin() + 0.30 * (3.0 * ph).sin() + 0.18 * (4.0 * ph).sin()) * 0.55;
        let src = soft_clip(glottal + rng.white() * 0.28, 2.2);
        let (_, form1, _) = svf1.process(src, f1 * (1.0 - 0.2 * u), 3.2, sr);
        let (_, form2, _) = svf2.process(src, f2 * (1.0 - 0.15 * u), 3.6, sr);
        let mut dry = (form1 * 0.72 + form2 * 0.48) * env;

        if kind == ZombieKind::WardenBoss {
            // Distorted sub-horn resonance + mechanical metallic groan
            let horn = soft_clip((ph * 0.5).sin() * 0.8 + (ph * 1.01).sin() * 0.5, 3.0) * env;
            dry = dry * 0.65 + horn * 0.62;
        }
        let rev = reverb.process(dry * 0.55);
        buf[i] = dry * (1.0 - rev_mix * 0.3) + rev * rev_mix;
    }
    finalize_buffer(&mut buf, if kind == ZombieKind::WardenBoss { 0.92 } else { 0.72 });
    buf
}

/// Iconic Round-Start Horror Brass / Sub-Bass Horn Sting (D2 + Eb2 minor-2nd tension + 38Hz drop + cavern reverb).
fn synth_round_start_horn_samples() -> Vec<f32> {
    let sr = SAMPLE_RATE as f32;
    let dur = 2.40_f32;
    let n = (sr * dur) as usize;
    let mut buf = vec![0.0_f32; n];
    let mut svf = TptSvf::new();
    let mut reverb = BunkerReverb::new(0.88, 0.42);
    let mut ph_a = 0.0_f32;
    let mut ph_b = 0.0_f32;
    let mut ph_sub = 0.0_f32;

    for i in 0..n {
        let t = i as f32 / sr;
        let u = t / dur;
        let swell = (t / 0.28).min(1.0) * (-(t - 0.28).max(0.0) * 1.35).exp();
        // Eerie horror brass minor second (D2 = 73.42 Hz & Eb2 = 77.78 Hz) drooping slightly
        let drop = 1.0 - 0.035 * u;
        ph_a += TAU * 73.42 * drop / sr;
        ph_b += TAU * 77.78 * drop / sr;
        ph_sub += TAU * (42.0 * (-t * 1.2).exp() + 34.0) / sr;

        let brass_a = soft_clip(ph_a.sin() + 0.55 * (2.0 * ph_a).sin() + 0.35 * (3.0 * ph_a).sin() + 0.22 * (5.0 * ph_a).sin(), 2.4);
        let brass_b = soft_clip(ph_b.sin() + 0.50 * (2.0 * ph_b).sin() + 0.30 * (3.0 * ph_b).sin(), 2.2);
        let raw_brass = (brass_a * 0.62 + brass_b * 0.44) * swell;
        let (filt_brass, _, _) = svf.process(raw_brass, 380.0 + 720.0 * swell, 1.3, sr);
        let sub = ph_sub.sin() * (t / 0.12).min(1.0) * (-t * 1.1).exp() * 0.65;
        let dry = filt_brass * 0.78 + sub;
        let rev = reverb.process(dry * 0.62);
        buf[i] = dry * 0.70 + rev * 0.52;
    }
    finalize_buffer(&mut buf, 0.88);
    buf
}

/// Pack-a-Punch Forge Chime: heavy hydraulic clamp + ascending crystalline Aether FM arpeggio!
fn synth_pap_forge_chime_samples() -> Vec<f32> {
    let sr = SAMPLE_RATE as f32;
    let dur = 1.80_f32;
    let n = (sr * dur) as usize;
    let mut buf = vec![0.0_f32; n];
    let mut reverb = BunkerReverb::new(0.84, 0.28);
    const NOTES: [(f32, f32); 5] = [
        (0.08, 293.66), // D4
        (0.22, 369.99), // F#4
        (0.36, 440.00), // A4
        (0.50, 554.37), // C#5
        (0.66, 659.25), // E5
    ];
    for i in 0..n {
        let t = i as f32 / sr;
        let clamp = modal_metal(t, 640.0, 38.0) * 0.55;
        let mut arp = 0.0_f32;
        for &(start, freq) in &NOTES {
            if t >= start {
                let u = t - start;
                let env = (u * 90.0).min(1.0) * (-u * 3.4).exp();
                let fm = (TAU * freq * 2.0 * u).sin() * 1.4 * (-u * 8.0).exp();
                arp += ((TAU * freq * u + fm).sin() * 0.65 + (TAU * freq * 3.0 * u).sin() * 0.22)
                    * env;
            }
        }
        let dry = clamp + arp * 0.42;
        let rev = reverb.process(dry * 0.55);
        buf[i] = dry * 0.76 + rev * 0.44;
    }
    finalize_buffer(&mut buf, 0.86);
    buf
}

/// Grid Power-On Turbine Spool-Up: heavy steel breaker throw + 45Hz -> 320Hz accelerating turbine + arc lock!
fn synth_power_spool_samples() -> Vec<f32> {
    let sr = SAMPLE_RATE as f32;
    let dur = 2.30_f32;
    let n = (sr * dur) as usize;
    let mut buf = vec![0.0_f32; n];
    let mut rng = Rng32::new(12045);
    let mut svf = TptSvf::new();
    let mut reverb = BunkerReverb::new(0.82, 0.38);
    let mut ph_t = 0.0_f32;

    for i in 0..n {
        let t = i as f32 / sr;
        let u = (t / dur).clamp(0.0, 1.0);
        let breaker = modal_metal(t, 420.0, 32.0) * 0.85
            + (TAU * 85.0 * t).sin() * (-t * 24.0).exp() * 0.70;
        let turb_f = 45.0 + 275.0 * u * u;
        ph_t += TAU * turb_f / sr;
        let spool_env = (t / 0.25).min(1.0) * (1.0 - (u - 0.82).max(0.0) / 0.18).clamp(0.0, 1.0);
        let turbine = (ph_t.sin() * 0.55 + (2.0 * ph_t).sin() * 0.28 + (3.0 * ph_t).sin() * 0.14)
            * spool_env
            * 0.55;
        let (_, arc, _) = svf.process(rng.white(), 1200.0 + 2400.0 * u, 2.8, sr);
        let spark = arc * (-((t - 0.18).abs()) * 22.0).exp() * 0.45;
        let dry = breaker + turbine + spark;
        let rev = reverb.process(dry * 0.50);
        buf[i] = dry * 0.78 + rev * 0.38;
    }
    finalize_buffer(&mut buf, 0.88);
    buf
}

/// Heavy Pneumatic Steel Blast Door Breach: air-brake hiss + grinding steel + lock thump.
fn synth_door_breach_samples() -> Vec<f32> {
    let sr = SAMPLE_RATE as f32;
    let dur = 1.15_f32;
    let n = (sr * dur) as usize;
    let mut buf = vec![0.0_f32; n];
    let mut pink = PinkNoise::new(7741);
    let mut svf = TptSvf::new();
    for i in 0..n {
        let t = i as f32 / sr;
        let hiss_env = (t * 40.0).min(1.0) * (-t * 5.2).exp();
        let (_, bp, hp) = svf.process(pink.next() * 1.5, 2200.0, 1.4, sr);
        let hiss = (bp * 0.55 + hp * 0.55) * hiss_env;
        let grind = ((TAU * 68.0 * t).sin() * (TAU * 13.0 * t).sin() * 0.45 + modal_metal(t - 0.08, 310.0, 6.0) * 0.35)
            * (t * 8.0).min(1.0)
            * (1.0 - t / dur);
        let lock = (TAU * 72.0 * (t - 0.92).max(0.0)).sin()
            * (-(t - 0.92).max(0.0) * 24.0).exp()
            * if t > 0.92 { 0.85 } else { 0.0 };
        buf[i] = hiss * 0.65 + grind * 0.60 + lock;
    }
    finalize_buffer(&mut buf, 0.82);
    buf
}

fn synth_chime_samples(freqs: &[f32], step_s: f32, dur: f32) -> Vec<f32> {
    let sr = SAMPLE_RATE as f32;
    let n = (sr * dur) as usize;
    let mut buf = vec![0.0_f32; n];
    let mut reverb = BunkerReverb::new(0.76, 0.32);
    for i in 0..n {
        let t = i as f32 / sr;
        let mut sum = 0.0_f32;
        for (k, &f) in freqs.iter().enumerate() {
            let start = k as f32 * step_s;
            if t >= start {
                let u = t - start;
                let env = (u * 120.0).min(1.0) * (-u * (4.2 / (dur - start).max(0.15))).exp();
                sum += ((TAU * f * u).sin() * 0.68 + (TAU * f * 2.0 * u).sin() * 0.24) * env;
            }
        }
        let dry = sum * 0.55;
        let rev = reverb.process(dry * 0.45);
        buf[i] = dry * 0.80 + rev * 0.35;
    }
    finalize_buffer(&mut buf, 0.78);
    buf
}

/// Seamless Phase-Locked 6.0-Second Underground Reactor Drone (exact integer cycle counts => zero loop seam!).
fn synth_ambient_reactor_drone_samples() -> Vec<f32> {
    let sr = SAMPLE_RATE as f32;
    let dur = 6.0_f32;
    let n = (sr * dur) as usize;
    let mut buf = vec![0.0_f32; n];
    let mut pink = PinkNoise::new(5060);
    let mut svf = TptSvf::new();

    // Generate filtered air-duct hiss over 1.25x duration so we can cross-fade tail into head seamlessly
    let pad = n / 5;
    let mut air = vec![0.0_f32; n + pad];
    for s in air.iter_mut() {
        let (lp, _, _) = svf.process(pink.next(), 240.0, 0.75, sr);
        *s = lp;
    }

    for i in 0..n {
        let t = i as f32 / sr;
        // Exact integer cycles in 6.0 seconds: 312, 468, 624, 936, and 2-cycle breathing LFO
        let lfo = 0.82 + 0.18 * (TAU * (2.0 / dur) * t).sin();
        let h1 = (TAU * (312.0 / dur) * t).sin() * 0.46; // 52.0 Hz fundamental turbine
        let h2 = (TAU * (468.0 / dur) * t).sin() * 0.24; // 78.0 Hz fifth resonance
        let h3 = (TAU * (624.0 / dur) * t).sin() * 0.18; // 104.0 Hz second harmonic
        let h4 = (TAU * (936.0 / dur) * t).sin() * 0.08; // 156.0 Hz subtle coil whine

        // Cross-fade last `pad` samples with beginning for click-free noise loop
        let vent = if i < pad {
            let alpha = i as f32 / pad as f32;
            air[i] * alpha + air[n + i] * (1.0 - alpha)
        } else {
            air[i]
        };

        buf[i] = ((h1 + h2 + h3 + h4) * lfo + vent * 0.36) * 0.62;
    }
    // Gentle peak clamp WITHOUT end fade-out (loop must stay seamless!)
    for s in buf.iter_mut() {
        *s = soft_clip(*s, 1.15).clamp(-0.92, 0.92);
    }
    buf
}

// =============================================================================
// SoundBank Resource, AudioDirector Polyphony Guard & GameAudioPlugin
// =============================================================================

#[derive(Resource)]
pub struct SoundBank {
    /// 8 weapons x 3 seeded 5-layer 44.1kHz variants
    pub weapon_shots: [[Handle<AudioSource>; 3]; 8],
    /// 3 Pack-a-Punch Aether harmonic overlays (Tiers I, II, III)
    pub pap_overlays: [Handle<AudioSource>; 3],
    // Reload & handling foley
    pub reload_mag_out: Handle<AudioSource>,
    pub reload_mag_in: Handle<AudioSource>,
    pub reload_bolt_rack: Handle<AudioSource>,
    pub reload_shell_insert: Handle<AudioSource>,
    pub dry_fire: Handle<AudioSource>,
    // Movement foley
    pub footstep_concrete: [Handle<AudioSource>; 4],
    pub footstep_metal: [Handle<AudioSource>; 4],
    pub footstep_wet: [Handle<AudioSource>; 4],
    pub land_light: Handle<AudioSource>,
    pub land_heavy: Handle<AudioSource>,
    pub slide_scrape: Handle<AudioSource>,
    // Visceral combat feedback
    pub hit_body: Handle<AudioSource>,
    pub hit_headshot: Handle<AudioSource>,
    pub kill_confirm: Handle<AudioSource>,
    pub streak_chime: Handle<AudioSource>,
    pub armor_break: Handle<AudioSource>,
    pub player_hurt: Handle<AudioSource>,
    pub knife_whoosh: Handle<AudioSource>,
    pub knife_flesh: Handle<AudioSource>,
    pub grenade_pin: Handle<AudioSource>,
    pub frag_explode: Handle<AudioSource>,
    pub plasma_explode: Handle<AudioSource>,
    // Spatialized creature vocals
    pub trooper_groan: [Handle<AudioSource>; 2],
    pub sprinter_shriek: [Handle<AudioSource>; 2],
    pub brute_bellow: Handle<AudioSource>,
    pub warden_roar: Handle<AudioSource>,
    // Iconic objective stingers & seamless ambient reactor drone
    pub round_start_horn: Handle<AudioSource>,
    pub pap_forge_chime: Handle<AudioSource>,
    pub power_spool_up: Handle<AudioSource>,
    pub door_breach: Handle<AudioSource>,
    pub relay_start: Handle<AudioSource>,
    pub relay_complete: Handle<AudioSource>,
    pub perk_jingle: Handle<AudioSource>,
    pub buy_confirm: Handle<AudioSource>,
    pub revive_chime: Handle<AudioSource>,
    pub field_surge: Handle<AudioSource>,
    pub ambient_reactor_drone: Handle<AudioSource>,
}

pub fn build_sound_bank(assets: &mut Assets<AudioSource>) -> SoundBank {
    let mut add = |samples: Vec<f32>| -> Handle<AudioSource> {
        let wav = encode_wav_i16(&samples, SAMPLE_RATE);
        assets.add(AudioSource { bytes: wav.into() })
    };

    let weapon_shots: [[Handle<AudioSource>; 3]; 8] = std::array::from_fn(|wi| {
        let wid = WeaponId::ALL[wi];
        std::array::from_fn(|v| add(synth_weapon_shot_samples(wid, v as u32)))
    });
    let pap_overlays = [
        add(synth_pap_overlay_samples(1)),
        add(synth_pap_overlay_samples(2)),
        add(synth_pap_overlay_samples(3)),
    ];

    SoundBank {
        weapon_shots,
        pap_overlays,
        reload_mag_out: add(synth_reload_stage_samples(ReloadStage::MagOut)),
        reload_mag_in: add(synth_reload_stage_samples(ReloadStage::MagInsert)),
        reload_bolt_rack: add(synth_reload_stage_samples(ReloadStage::BoltRack)),
        reload_shell_insert: add(synth_reload_stage_samples(ReloadStage::ShellInsert)),
        dry_fire: add(synth_reload_stage_samples(ReloadStage::None)),
        footstep_concrete: std::array::from_fn(|v| {
            add(synth_footstep_samples(FloorMaterialKind::Concrete, v as u32))
        }),
        footstep_metal: std::array::from_fn(|v| {
            add(synth_footstep_samples(FloorMaterialKind::MetalGrate, v as u32))
        }),
        footstep_wet: std::array::from_fn(|v| {
            add(synth_footstep_samples(FloorMaterialKind::WetSteel, v as u32))
        }),
        land_light: add(synth_land_samples(false)),
        land_heavy: add(synth_land_samples(true)),
        slide_scrape: add(synth_slide_scrape_samples()),
        hit_body: add(synth_hit_feedback_samples(false)),
        hit_headshot: add(synth_hit_feedback_samples(true)),
        kill_confirm: add(synth_kill_thump_samples()),
        streak_chime: add(synth_chime_samples(&[587.33, 880.0, 1174.66], 0.06, 0.45)),
        armor_break: add(synth_armor_or_hurt_samples(true)),
        player_hurt: add(synth_armor_or_hurt_samples(false)),
        knife_whoosh: add(synth_knife_samples(false)),
        knife_flesh: add(synth_knife_samples(true)),
        grenade_pin: add(synth_chime_samples(&[2450.0, 3180.0], 0.03, 0.18)),
        frag_explode: add(synth_explosion_samples(false)),
        plasma_explode: add(synth_explosion_samples(true)),
        trooper_groan: [
            add(synth_creature_vocal_samples(ZombieKind::Trooper, 0)),
            add(synth_creature_vocal_samples(ZombieKind::Trooper, 1)),
        ],
        sprinter_shriek: [
            add(synth_creature_vocal_samples(ZombieKind::Sprinter, 0)),
            add(synth_creature_vocal_samples(ZombieKind::Sprinter, 1)),
        ],
        brute_bellow: add(synth_creature_vocal_samples(ZombieKind::Brute, 0)),
        warden_roar: add(synth_creature_vocal_samples(ZombieKind::WardenBoss, 0)),
        round_start_horn: add(synth_round_start_horn_samples()),
        pap_forge_chime: add(synth_pap_forge_chime_samples()),
        power_spool_up: add(synth_power_spool_samples()),
        door_breach: add(synth_door_breach_samples()),
        relay_start: add(synth_chime_samples(&[329.63, 493.88, 659.25], 0.09, 0.65)),
        relay_complete: add(synth_chime_samples(&[392.0, 493.88, 587.33, 783.99], 0.08, 0.95)),
        perk_jingle: add(synth_chime_samples(&[440.0, 554.37, 659.25, 880.0], 0.085, 1.05)),
        buy_confirm: add(synth_chime_samples(&[523.25, 783.99], 0.055, 0.34)),
        revive_chime: add(synth_chime_samples(&[392.0, 523.25, 659.25], 0.075, 0.65)),
        field_surge: add(synth_chime_samples(&[261.63, 392.0, 523.25, 783.99], 0.05, 0.62)),
        ambient_reactor_drone: add(synth_ambient_reactor_drone_samples()),
    }
}

#[derive(Component)]
struct AmbientReactorDrone;

/// Voice-budget, round-robin variant & cooldown director preventing Rodio saturation.
#[derive(Resource)]
struct AudioDirector {
    rng: Rng32,
    variant_cursor: usize,
    zombie_vocal_cd: f32,
    footstep_cd: f32,
    rolling_voices: f32,
}

impl Default for AudioDirector {
    fn default() -> Self {
        Self {
            rng: Rng32::new(0x5EED_A0D1),
            variant_cursor: 0,
            zombie_vocal_cd: 0.0,
            footstep_cd: 0.0,
            rolling_voices: 0.0,
        }
    }
}

impl AudioDirector {
    fn next_variant(&mut self, len: usize) -> usize {
        self.variant_cursor = self.variant_cursor.wrapping_add(1);
        self.variant_cursor % len.max(1)
    }

    fn jitter_speed(&mut self, spread: f32) -> f32 {
        self.rng.range(1.0 - spread, 1.0 + spread)
    }

    fn try_consume_voice(&mut self) -> bool {
        if self.rolling_voices >= 26.0 {
            return false;
        }
        self.rolling_voices += 1.0;
        true
    }
}

#[derive(SystemParam)]
struct CombatAudioEvents<'w, 's> {
    fire: EventReader<'w, 's, WeaponFireEvent>,
    hit: EventReader<'w, 's, HitConfirmEvent>,
    kill: EventReader<'w, 's, KillEvent>,
    player_dmg: EventReader<'w, 's, PlayerDamagedEvent>,
    weapon_state: EventReader<'w, 's, WeaponStateEvent>,
    movement: EventReader<'w, 's, MovementEvent>,
    interact: EventReader<'w, 's, InteractionEvent>,
    field: EventReader<'w, 's, FieldUpgradeEvent>,
    detonate: EventReader<'w, 's, GrenadeDetonateEvent>,
    zombie_atk: EventReader<'w, 's, ZombieAttackEvent>,
    boss: EventReader<'w, 's, BossEvent>,
    round: EventReader<'w, 's, RoundChangedEvent>,
}

/// AAA 44.1 kHz Multi-Layered Procedural & Spatial Audio Plugin (`GameAudioPlugin`).
pub struct GameAudioPlugin;

impl Plugin for GameAudioPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<AudioDirector>()
            .add_systems(Startup, init_audio_engine.in_set(StartupSet::AttachSubsystems))
            .add_systems(
                Update,
                (dispatch_combat_audio, update_ambient_reactor_drone).in_set(FrameSet::Audio),
            );
    }
}

fn init_audio_engine(
    mut commands: Commands,
    mut audio_assets: ResMut<Assets<AudioSource>>,
    mut spatial_scale: ResMut<DefaultSpatialScale>,
) {
    // Tune Rodio inverse-distance spatial falloff to span Facility Lazarus's 45x53m 3-floor arena
    spatial_scale.0 = SpatialScale::new(0.16);
    let bank = build_sound_bank(&mut audio_assets);

    // Spawn persistent seamless underground reactor drone loop
    commands.spawn((
        Name::new("AmbientReactorDrone"),
        AmbientReactorDrone,
        AudioPlayer::new(bank.ambient_reactor_drone.clone()),
        PlaybackSettings::LOOP.with_volume(Volume::new(0.14)),
    ));

    commands.insert_resource(bank);
}

fn spawn_2d(
    commands: &mut Commands,
    director: &mut AudioDirector,
    clip: Handle<AudioSource>,
    vol: f32,
    speed: f32,
) {
    if vol <= 0.005 || !director.try_consume_voice() {
        return;
    }
    commands.spawn((
        AudioPlayer::new(clip),
        PlaybackSettings::DESPAWN
            .with_volume(Volume::new(vol.clamp(0.0, 1.5)))
            .with_speed(speed.clamp(0.5, 2.0)),
    ));
}

fn spawn_spatial(
    commands: &mut Commands,
    director: &mut AudioDirector,
    clip: Handle<AudioSource>,
    pos: Vec3,
    listener_pos: Vec3,
    vol: f32,
    speed: f32,
) {
    if vol <= 0.005 || pos.distance(listener_pos) > SPATIAL_CULL_DIST || !director.try_consume_voice() {
        return;
    }
    // Strict #23 compliance: EVERY spatial AudioPlayer spawns with Transform::from_translation(pos)
    commands.spawn((
        AudioPlayer::new(clip),
        PlaybackSettings::DESPAWN
            .with_volume(Volume::new(vol.clamp(0.0, 1.5)))
            .with_speed(speed.clamp(0.5, 2.0))
            .with_spatial(true),
        Transform::from_translation(pos),
    ));
}

fn dispatch_combat_audio(
    real_time: Res<Time<Real>>,
    mut commands: Commands,
    sounds: Res<SoundBank>,
    state: Res<GameWorldState>,
    settings: Res<MatchSettings>,
    rig: Res<CameraRigState>,
    mut director: ResMut<AudioDirector>,
    mut events: CombatAudioEvents,
) {
    let dt = real_time.delta_secs().min(0.05);
    director.zombie_vocal_cd = (director.zombie_vocal_cd - dt).max(0.0);
    director.footstep_cd = (director.footstep_cd - dt).max(0.0);
    director.rolling_voices = (director.rolling_voices - dt * 28.0).max(0.0);

    let master = settings.master_volume.clamp(0.0, 1.0);
    if master <= 0.001 {
        // Drain readers cleanly so muted events don't backlog
        let _ = events.fire.read().count();
        let _ = events.hit.read().count();
        let _ = events.kill.read().count();
        let _ = events.player_dmg.read().count();
        let _ = events.weapon_state.read().count();
        let _ = events.movement.read().count();
        let _ = events.interact.read().count();
        let _ = events.field.read().count();
        let _ = events.detonate.read().count();
        let _ = events.zombie_atk.read().count();
        let _ = events.boss.read().count();
        let _ = events.round.read().count();
        return;
    }

    let listener_pos = rig.current_eye_world;
    let obs_idx = if state.cam_idx < state.operators.len() {
        state.cam_idx
    } else {
        0
    };
    let max_shots_per_frame = if state.sim_speed > 1 { 2 } else { 6 };
    let mut shots_played = 0usize;

    // 1. Multi-Layered Firearm Discharges (Observed POV 2D + Squadmates 3D Spatial + PaP Layer!)
    for ev in events.fire.read() {
        if shots_played >= max_shots_per_frame {
            continue;
        }
        shots_played += 1;
        let v_idx = director.next_variant(3);
        let clip = sounds.weapon_shots[ev.weapon_id.index()][v_idx].clone();
        let spd = director.jitter_speed(0.035);

        if ev.is_observed_pov {
            spawn_2d(&mut commands, &mut director, clip, master * 0.88, spd);
            if ev.pap_tier > 0 {
                let pap_clip = sounds.pap_overlays[(ev.pap_tier as usize - 1).min(2)].clone();
                spawn_2d(&mut commands, &mut director, pap_clip, master * 0.50, spd);
            }
        } else {
            let sq_spd = director.jitter_speed(0.05);
            spawn_spatial(
                &mut commands,
                &mut director,
                clip,
                ev.muzzle_origin,
                listener_pos,
                master * 0.56,
                sq_spd,
            );
            if ev.pap_tier > 0 {
                let pap_clip = sounds.pap_overlays[(ev.pap_tier as usize - 1).min(2)].clone();
                spawn_spatial(
                    &mut commands,
                    &mut director,
                    pap_clip,
                    ev.muzzle_origin,
                    listener_pos,
                    master * 0.30,
                    sq_spd,
                );
            }
        }
    }

    // 2. Hit Confirmations (Body Tick, Headshot Skull-Crunch + Ping, Kill Thump)
    for ev in events.hit.read() {
        if ev.operator_idx != obs_idx {
            continue;
        }
        let spd = director.jitter_speed(0.04);
        if ev.is_headshot {
            spawn_2d(&mut commands, &mut director, sounds.hit_headshot.clone(), master * 0.78, spd);
        } else {
            spawn_2d(&mut commands, &mut director, sounds.hit_body.clone(), master * 0.58, spd);
        }
        if ev.is_kill {
            spawn_2d(&mut commands, &mut director, sounds.kill_confirm.clone(), master * 0.54, 1.0);
        }
    }

    // 3. Multi-Kill & Headshot Streak Ascending Chimes
    for ev in events.kill.read() {
        if ev.killer_idx == obs_idx && (ev.streak_count >= 2 || ev.headshot_streak == 3 || ev.headshot_streak == 5) {
            let pitch = (1.0 + (ev.streak_count.saturating_sub(2) as f32) * 0.08).min(1.35);
            spawn_2d(&mut commands, &mut director, sounds.streak_chime.clone(), master * 0.48, pitch);
        }
    }

    // 4. Incoming Player Damage & Armor Shatter
    for ev in events.player_dmg.read() {
        if ev.operator_idx != obs_idx {
            continue;
        }
        let spd = director.jitter_speed(0.05);
        spawn_2d(&mut commands, &mut director, sounds.player_hurt.clone(), master * 0.80, spd);
        if ev.armor_broke {
            spawn_2d(&mut commands, &mut director, sounds.armor_break.clone(), master * 0.88, 1.0);
        }
    }

    // 5. Staged Reloads, Dry-Fire, Melee Slash & Grenade Pin
    for ev in events.weapon_state.read() {
        match *ev {
            WeaponStateEvent::ReloadStageReached { operator_idx, stage } if operator_idx == obs_idx => {
                let clip = match stage {
                    ReloadStage::MagOut => sounds.reload_mag_out.clone(),
                    ReloadStage::MagInsert => sounds.reload_mag_in.clone(),
                    ReloadStage::BoltRack => sounds.reload_bolt_rack.clone(),
                    ReloadStage::ShellInsert => sounds.reload_shell_insert.clone(),
                    ReloadStage::None => continue,
                };
                let spd = director.jitter_speed(0.03);
                spawn_2d(&mut commands, &mut director, clip, master * 0.68, spd);
            }
            WeaponStateEvent::DryFire { operator_idx } if operator_idx == obs_idx => {
                spawn_2d(&mut commands, &mut director, sounds.dry_fire.clone(), master * 0.62, 1.0);
            }
            WeaponStateEvent::WeaponSwitched { operator_idx, .. } if operator_idx == obs_idx => {
                spawn_2d(&mut commands, &mut director, sounds.reload_mag_out.clone(), master * 0.42, 1.18);
            }
            WeaponStateEvent::MeleeSlash { operator_idx, hit } if operator_idx == obs_idx => {
                let clip = if hit {
                    sounds.knife_flesh.clone()
                } else {
                    sounds.knife_whoosh.clone()
                };
                let spd = director.jitter_speed(0.05);
                spawn_2d(&mut commands, &mut director, clip, master * 0.78, spd);
            }
            WeaponStateEvent::GrenadeCookStart { operator_idx } if operator_idx == obs_idx => {
                spawn_2d(&mut commands, &mut director, sounds.grenade_pin.clone(), master * 0.72, 1.0);
            }
            WeaponStateEvent::GrenadeThrown { operator_idx } if operator_idx == obs_idx => {
                spawn_2d(&mut commands, &mut director, sounds.knife_whoosh.clone(), master * 0.55, 0.88);
            }
            _ => {}
        }
    }

    // 6. Surface-Aware Footsteps, Velocity-Scaled Landings & Tactical Slides
    for ev in events.movement.read() {
        match *ev {
            MovementEvent::Footstep {
                operator_idx,
                pos,
                sprinting,
                floor_kind,
            } => {
                let is_obs = operator_idx == obs_idx;
                if !is_obs && director.footstep_cd > 0.0 {
                    continue;
                }
                let v = director.next_variant(4);
                let clip = match floor_kind {
                    FloorMaterialKind::Concrete => sounds.footstep_concrete[v].clone(),
                    FloorMaterialKind::MetalGrate => sounds.footstep_metal[v].clone(),
                    FloorMaterialKind::WetSteel => sounds.footstep_wet[v].clone(),
                };
                let spd = director.jitter_speed(0.06) * if sprinting { 1.06 } else { 0.98 };
                let vol = master * if sprinting { 0.34 } else { 0.24 };
                if is_obs {
                    spawn_2d(&mut commands, &mut director, clip, vol, spd);
                } else {
                    director.footstep_cd = 0.09;
                    spawn_spatial(&mut commands, &mut director, clip, pos, listener_pos, vol * 0.85, spd);
                }
            }
            MovementEvent::Land {
                operator_idx,
                pos,
                impact_speed,
            } => {
                let heavy = impact_speed > 6.5;
                let clip = if heavy {
                    sounds.land_heavy.clone()
                } else {
                    sounds.land_light.clone()
                };
                let gain = ((impact_speed - 1.8) / 8.5).clamp(0.30, 1.0) * master * 0.76;
                let spd = director.jitter_speed(0.05);
                if operator_idx == obs_idx {
                    spawn_2d(&mut commands, &mut director, clip, gain, spd);
                } else {
                    spawn_spatial(&mut commands, &mut director, clip, pos, listener_pos, gain * 0.75, spd);
                }
            }
            MovementEvent::SlideStart { operator_idx, pos } => {
                let spd = director.jitter_speed(0.04);
                if operator_idx == obs_idx {
                    spawn_2d(&mut commands, &mut director, sounds.slide_scrape.clone(), master * 0.56, spd);
                } else {
                    spawn_spatial(
                        &mut commands,
                        &mut director,
                        sounds.slide_scrape.clone(),
                        pos,
                        listener_pos,
                        master * 0.45,
                        spd,
                    );
                }
            }
            MovementEvent::Jump { operator_idx, .. } if operator_idx == obs_idx => {
                spawn_2d(&mut commands, &mut director, sounds.knife_whoosh.clone(), master * 0.22, 0.78);
            }
            _ => {}
        }
    }

    // 7. Explosions (Frag Grenades, Raygun Plasma, PaP Explosives, Energy Mine)
    for ev in events.detonate.read() {
        let clip = match ev.kind {
            ExplosionKind::FragGrenade => sounds.frag_explode.clone(),
            ExplosionKind::RaygunSplash | ExplosionKind::PapExplosive | ExplosionKind::EnergyMine => {
                sounds.plasma_explode.clone()
            }
        };
        let spd = director.jitter_speed(0.06);
        if ev.world_pos.distance(listener_pos) < 8.5 {
            spawn_2d(&mut commands, &mut director, clip, master * 0.94, spd);
        } else {
            spawn_spatial(&mut commands, &mut director, clip, ev.world_pos, listener_pos, master * 0.95, spd);
        }
    }

    // 8. Spatialized Zombie Attacks & Vocals
    for ev in events.zombie_atk.read() {
        if director.zombie_vocal_cd > 0.0 {
            continue;
        }
        director.zombie_vocal_cd = 0.36;
        let clip = match ev.kind {
            ZombieKind::WardenBoss => sounds.warden_roar.clone(),
            ZombieKind::Brute => sounds.brute_bellow.clone(),
            ZombieKind::Sprinter => {
                let v = director.next_variant(2);
                sounds.sprinter_shriek[v].clone()
            }
            ZombieKind::Trooper => {
                let v = director.next_variant(2);
                sounds.trooper_groan[v].clone()
            }
        };
        let spd = director.jitter_speed(0.07);
        spawn_spatial(
            &mut commands,
            &mut director,
            clip,
            ev.world_pos,
            listener_pos,
            master * 0.78,
            spd,
        );
    }

    // 9. Interactions (Power Spool-Up, Pack-a-Punch Forge Chime, Blast Door Breach, Relays, Perks!)
    for ev in events.interact.read() {
        let (clip, vol, spatial) = match &ev.kind {
            InteractionKind::PowerRestored => (sounds.power_spool_up.clone(), 0.92, false),
            InteractionKind::PackAPunched { .. } => (sounds.pap_forge_chime.clone(), 0.90, false),
            InteractionKind::DoorBreached(_, _) => (sounds.door_breach.clone(), 0.85, true),
            InteractionKind::RelayStarted(_) => (sounds.relay_start.clone(), 0.82, false),
            InteractionKind::RelayCompleted(_) => (sounds.relay_complete.clone(), 0.88, false),
            InteractionKind::PerkPurchased(_) => (sounds.perk_jingle.clone(), 0.84, false),
            InteractionKind::TeammateRevived(_) => (sounds.revive_chime.clone(), 0.80, false),
            InteractionKind::WeaponPurchased(_) | InteractionKind::AmmoRefilled(_) => {
                (sounds.buy_confirm.clone(), 0.72, false)
            }
        };
        if spatial && ev.operator_idx != obs_idx {
            spawn_spatial(&mut commands, &mut director, clip, ev.world_pos, listener_pos, master * vol, 1.0);
        } else {
            spawn_2d(&mut commands, &mut director, clip, master * vol, 1.0);
        }
    }

    // 10. Field Upgrades
    for ev in events.field.read() {
        let is_human = state
            .operators
            .get(ev.operator_idx)
            .map_or(false, |o| o.is_human);
        if ev.operator_idx == obs_idx || is_human {
            spawn_2d(&mut commands, &mut director, sounds.field_surge.clone(), master * 0.82, 1.0);
        } else {
            spawn_spatial(
                &mut commands,
                &mut director,
                sounds.field_surge.clone(),
                ev.world_pos,
                listener_pos,
                master * 0.65,
                1.0,
            );
        }
    }

    // 11. Lazarus Warden Boss Roars, Shockwave Telegraphs & Blasts
    for ev in events.boss.read() {
        match *ev {
            BossEvent::Spawned { .. } | BossEvent::PhaseChanged { .. } => {
                spawn_2d(&mut commands, &mut director, sounds.warden_roar.clone(), master * 0.96, 1.0);
            }
            BossEvent::ShockwaveTelegraph { origin, .. } => {
                spawn_spatial(
                    &mut commands,
                    &mut director,
                    sounds.brute_bellow.clone(),
                    origin,
                    listener_pos,
                    master * 0.85,
                    0.78,
                );
            }
            BossEvent::ShockwaveEmitted { origin, .. } => {
                spawn_spatial(
                    &mut commands,
                    &mut director,
                    sounds.frag_explode.clone(),
                    origin,
                    listener_pos,
                    master * 0.92,
                    0.82,
                );
            }
            BossEvent::Defeated { .. } => {
                spawn_2d(&mut commands, &mut director, sounds.relay_complete.clone(), master * 0.95, 0.92);
            }
        }
    }

    // 12. Iconic Horror Brass Round-Start Horn Sting
    for _ in events.round.read() {
        spawn_2d(&mut commands, &mut director, sounds.round_start_horn.clone(), master * 0.92, 1.0);
    }
}

/// Continuously modulates the seamless underground reactor drone by mode, grid power, pause & floor depth!
fn update_ambient_reactor_drone(
    state: Res<GameWorldState>,
    settings: Res<MatchSettings>,
    rig: Res<CameraRigState>,
    drone_q: Query<&AudioSink, With<AmbientReactorDrone>>,
) {
    let Ok(sink) = drone_q.get_single() else {
        return;
    };
    let master = settings.master_volume.clamp(0.0, 1.0);
    let (base_vol, pitch) = if state.mode == GameMode::Title {
        (0.16, 0.96)
    } else if state.paused {
        (0.07, 0.90)
    } else {
        let in_vault = rig.current_eye_world.y < -1.4;
        match (state.power_on, in_vault) {
            (false, false) => (0.18, 0.94),
            (false, true) => (0.28, 0.98),
            (true, false) => (0.26, 1.03),
            (true, true) => (0.38, 1.08),
        }
    };
    sink.set_volume((base_vol * master).clamp(0.0, 1.0));
    sink.set_speed(pitch);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_valid_pcm_buffer(name: &str, samples: &[f32]) {
        assert!(!samples.is_empty(), "{} must not be empty", name);
        let mut peak = 0.0_f32;
        let mut sq_sum = 0.0_f64;
        for &s in samples {
            assert!(s.is_finite(), "{} contains NaN/Inf", name);
            peak = peak.max(s.abs());
            sq_sum += (s as f64) * (s as f64);
        }
        let rms = (sq_sum / samples.len() as f64).sqrt();
        assert!(peak <= 0.98, "{} clipped: peak={}", name, peak);
        assert!(rms > 0.005, "{} is silent: rms={}", name, rms);

        let wav = encode_wav_i16(samples, SAMPLE_RATE);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        let sr = u32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]);
        assert_eq!(sr, SAMPLE_RATE);
    }

    #[test]
    fn verifies_all_procedural_44k_weapon_and_stinger_buffers() {
        for wid in WeaponId::ALL {
            let s = synth_weapon_shot_samples(wid, 0);
            assert_valid_pcm_buffer(&format!("{:?}", wid), &s);
        }
        assert_valid_pcm_buffer("pap_t1", &synth_pap_overlay_samples(1));
        assert_valid_pcm_buffer("headshot", &synth_hit_feedback_samples(true));
        assert_valid_pcm_buffer("frag_explode", &synth_explosion_samples(false));
        assert_valid_pcm_buffer("round_horn", &synth_round_start_horn_samples());
        assert_valid_pcm_buffer("pap_chime", &synth_pap_forge_chime_samples());
        assert_valid_pcm_buffer("power_spool", &synth_power_spool_samples());
        assert_valid_pcm_buffer("warden_roar", &synth_creature_vocal_samples(ZombieKind::WardenBoss, 0));

        // Seamless loop boundary check on 6-second underground reactor drone!
        let drone = synth_ambient_reactor_drone_samples();
        assert_valid_pcm_buffer("reactor_drone", &drone);
        let seam = (drone[0] - drone[drone.len() - 1]).abs();
        assert!(seam < 0.05, "Ambient reactor drone loop seam too large: {}", seam);
    }
}
