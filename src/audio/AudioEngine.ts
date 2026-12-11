import type {
  AmmoModId,
  IAudioEngine,
  PerkId,
  PowerUpType,
  WeaponClass,
  ZombieKind,
} from '../types';

type AudioContextConstructor = typeof AudioContext;

function getAudioContextConstructor(): AudioContextConstructor | null {
  if (typeof window === 'undefined') return null;
  const w = window as unknown as {
    AudioContext?: AudioContextConstructor;
    webkitAudioContext?: AudioContextConstructor;
  };
  return w.AudioContext ?? w.webkitAudioContext ?? null;
}

/**
 * Procedural Web Audio synthesizer for DEAD SECTOR.
 * Zero external audio assets; safe no-op fallback when AudioContext is unavailable.
 */
export class AudioEngine implements IAudioEngine {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private sfxBus: GainNode | null = null;
  private compressor: DynamicsCompressorNode | null = null;
  private reverbNode: ConvolverNode | null = null;
  private reverbSend: GainNode | null = null;
  private reverbLow: GainNode | null = null;
  private reverbMed: GainNode | null = null;
  private reverbHigh: GainNode | null = null;

  private whiteNoise: AudioBuffer | null = null;
  private pinkNoise: AudioBuffer | null = null;
  private crackNoise: AudioBuffer | null = null;
  private softClipCurve: Float32Array<ArrayBuffer> | null = null;
  private hardClipCurve: Float32Array<ArrayBuffer> | null = null;

  private volume = 0.7;
  private ambientEnabled = false;
  private ambientGain: GainNode | null = null;
  private ambientNodes: AudioNode[] = [];

  // Rate limiters to prevent polyphony clipping during intense swarms
  private lastGroanTime = 0;
  private lastHitmarkerTime = 0;
  private lastTearTime = 0;

  public unlock(): void {
    const ctx = this.ensureContext();
    if (!ctx) return;
    if (ctx.state === 'suspended') {
      ctx.resume().catch(() => {
        // Ignore autoplay rejection until next user gesture
      });
    }
    if (this.ambientEnabled && !this.ambientGain) {
      this.startAmbientNodes();
    }
  }

  public setVolume(volume: number): void {
    this.volume = Math.max(0, Math.min(1, Number.isFinite(volume) ? volume : 0.7));
    if (this.masterGain && this.ctx) {
      const now = this.ctx.currentTime;
      this.masterGain.gain.cancelScheduledValues(now);
      this.masterGain.gain.setTargetAtTime(this.volume, now, 0.02);
    }
  }

  public getVolume(): number {
    return this.volume;
  }

  // ============================================================================
  // Weapons & Combat
  // ============================================================================

  public playGunshot(weaponClass: WeaponClass, upgraded: boolean): void {
    const ctx = this.readyContext();
    if (!ctx || !this.sfxBus) return;
    const t = ctx.currentTime;
    const jitter = 0.96 + Math.random() * 0.08;

    switch (weaponClass) {
      case 'pistol': {
        // Crisp transient crack + punchy low body + slide click
        this.noiseBurst(t, 0.065, 'highpass', 1750 * jitter, 1.2, 0.42, this.crackNoise, 0.14);
        this.noiseBurst(t, 0.11, 'bandpass', 720 * jitter, 0.9, 0.36, this.whiteNoise, 0.18);
        this.toneSweep(t, 0.095, 'triangle', 225 * jitter, 54, 0.52, true, 0.12);
        this.noiseBurst(t + 0.012, 0.032, 'bandpass', 3300, 2.5, 0.16, this.whiteNoise, 0);
        break;
      }

      case 'rifle': {
        // Deep booming mid-low thump + commanding crack + metallic bolt snap
        this.toneSweep(t, 0.15, 'sine', 180 * jitter, 40, 0.68, true, 0.22);
        this.toneSweep(t, 0.11, 'sawtooth', 140 * jitter, 52, 0.24, true, 0.15);
        this.noiseBurst(t, 0.17, 'bandpass', 920 * jitter, 0.75, 0.56, this.whiteNoise, 0.3);
        this.noiseBurst(t, 0.05, 'highpass', 2400 * jitter, 1.0, 0.38, this.crackNoise, 0.2);
        this.noiseBurst(t + 0.022, 0.045, 'bandpass', 3100, 3.0, 0.18, this.whiteNoise, 0.05);
        break;
      }

      case 'smg': {
        // Tight rapid pop + crisp high-frequency burst
        this.toneSweep(t, 0.068, 'triangle', 250 * jitter, 68, 0.46, true, 0.08);
        this.noiseBurst(t, 0.075, 'bandpass', 1550 * jitter, 1.1, 0.42, this.crackNoise, 0.12);
        this.noiseBurst(t, 0.045, 'highpass', 2900, 1.4, 0.26, this.whiteNoise, 0.06);
        break;
      }

      case 'shotgun': {
        // Massive low-end blast + wide gritty noise tail + bunker reverb
        this.toneSweep(t, 0.26, 'sine', 138 * jitter, 28, 0.85, true, 0.35);
        this.toneSweep(t, 0.18, 'triangle', 96 * jitter, 34, 0.55, true, 0.25);
        this.sweptNoise(t, 0.36, 'lowpass', 2800 * jitter, 260, 0.9, 0.72, this.pinkNoise, 0.45);
        this.noiseBurst(t, 0.08, 'highpass', 1600, 0.8, 0.5, this.crackNoise, 0.32);
        this.noiseBurst(t + 0.03, 0.16, 'bandpass', 620, 1.2, 0.32, this.whiteNoise, 0.28);
        break;
      }

      case 'lmg': {
        // Heavy rhythmic mechanical thud + gritty mid-chug + metallic bolt clack
        this.toneSweep(t, 0.125, 'sine', 155 * jitter, 45, 0.62, true, 0.2);
        this.toneSweep(t, 0.1, 'sawtooth', 120 * jitter, 48, 0.28, true, 0.16);
        this.noiseBurst(t, 0.135, 'bandpass', 820 * jitter, 0.85, 0.52, this.pinkNoise, 0.24);
        this.noiseBurst(t + 0.015, 0.042, 'bandpass', 2600, 2.8, 0.24, this.crackNoise, 0.08);
        break;
      }

      case 'sniper': {
        // Thunderous high-caliber supersonic crack + earth-shaking punch + cavernous decay
        this.toneSweep(t, 0.34, 'sine', 132 * jitter, 26, 0.88, true, 0.48);
        this.noiseBurst(t, 0.075, 'highpass', 2100 * jitter, 0.9, 0.65, this.crackNoise, 0.55);
        this.sweptNoise(t, 0.52, 'lowpass', 3600, 220, 0.8, 0.62, this.whiteNoise, 0.65);
        this.toneSweep(t + 0.01, 0.22, 'sawtooth', 260 * jitter, 58, 0.26, true, 0.35);
        break;
      }

      case 'wonder_ray': {
        // Iconic retro sci-fi Ray Gun plasma downward sweep + resonant synth zap
        this.playRayGunBlast(t, jitter, upgraded);
        break;
      }

      case 'wonder_ray_burst': {
        // Crisp razor-tight high-energy laser zap designed for rapid 3-round Mark II bursts
        const dur = 0.12;
        const osc = ctx.createOscillator();
        osc.type = 'sawtooth';
        const fStart = (upgraded ? 2350 : 2050) * jitter;
        osc.frequency.setValueAtTime(fStart, t);
        osc.frequency.exponentialRampToValueAtTime(340, t + dur);

        const bp = ctx.createBiquadFilter();
        bp.type = 'bandpass';
        bp.Q.value = 5.5;
        bp.frequency.setValueAtTime(3600 * jitter, t);
        bp.frequency.exponentialRampToValueAtTime(680, t + dur);

        const gain = ctx.createGain();
        gain.gain.setValueAtTime(0.0001, t);
        gain.gain.linearRampToValueAtTime(0.42, t + 0.005);
        gain.gain.exponentialRampToValueAtTime(0.0001, t + dur);

        osc.connect(bp);
        bp.connect(gain);
        this.connectToBus(gain, 0.16);
        osc.start(t);
        osc.stop(t + dur + 0.02);

        this.toneSweep(t, 0.08, 'sine', 640 * jitter, 145, 0.3, false, 0.1);
        this.noiseBurst(t, 0.024, 'highpass', 3800, 1.4, 0.24, this.crackNoise, 0.08);
        break;
      }

      case 'wonder_waffle': {
        // Group 935 Wunderwaffe DG-2: fierce Tesla coil crack + sizzling arc + high-voltage hum
        this.noiseBurst(t, 0.075, 'highpass', 2800 * jitter, 1.1, 0.62, this.crackNoise, 0.35);
        this.sweptNoise(t, 0.38, 'bandpass', 4600 * jitter, 920, 2.2, 0.48, this.crackNoise, 0.35);
        this.toneSweep(t, 0.28, 'sine', 165 * jitter, 42, 0.62, true, 0.3);

        // High-voltage 120Hz/240Hz buzzing Tesla coil hum with crackling FM modulation
        const dur = 0.44;
        const hum1 = ctx.createOscillator();
        const hum2 = ctx.createOscillator();
        hum1.type = 'sawtooth';
        hum2.type = 'square';
        hum1.frequency.setValueAtTime(120 * jitter, t);
        hum1.frequency.exponentialRampToValueAtTime(86, t + dur);
        hum2.frequency.setValueAtTime(244 * jitter, t);
        hum2.frequency.exponentialRampToValueAtTime(170, t + dur);

        const fmLfo = ctx.createOscillator();
        const fmGain = ctx.createGain();
        fmLfo.frequency.value = upgraded ? 92 : 74;
        fmGain.gain.value = 58;
        fmLfo.connect(fmGain);
        fmGain.connect(hum2.frequency);

        const shaper = this.createShaper(true);
        const bp = ctx.createBiquadFilter();
        bp.type = 'bandpass';
        bp.Q.value = 2.8;
        bp.frequency.setValueAtTime(2200, t);
        bp.frequency.exponentialRampToValueAtTime(520, t + dur);

        const gain = ctx.createGain();
        gain.gain.setValueAtTime(0.0001, t);
        gain.gain.linearRampToValueAtTime(0.36, t + 0.012);
        gain.gain.exponentialRampToValueAtTime(0.0001, t + dur);

        hum1.connect(shaper);
        hum2.connect(shaper);
        shaper.connect(bp);
        bp.connect(gain);
        this.connectToBus(gain, 0.36);

        hum1.start(t);
        hum2.start(t);
        fmLfo.start(t);
        hum1.stop(t + dur + 0.02);
        hum2.stop(t + dur + 0.02);
        fmLfo.stop(t + dur + 0.02);
        break;
      }

      case 'wonder_thunder': {
        // Colossal sub-bass air-cannon shockwave boom + pressurized pneumatic hiss
        this.toneSweep(t, 0.68, 'sine', 96 * jitter, 20, 0.95, true, 0.55);
        this.toneSweep(t, 0.42, 'triangle', 148 * jitter, 30, 0.5, true, 0.4);
        this.sweptNoise(t, 0.58, 'bandpass', 640, 120, 1.4, 0.72, this.pinkNoise, 0.5);
        this.sweptNoise(t + 0.02, 0.48, 'highpass', 3800, 1100, 1.2, 0.34, this.whiteNoise, 0.22);
        this.noiseBurst(t, 0.09, 'lowpass', 420, 1.0, 0.6, this.crackNoise, 0.35);
        break;
      }
    }

    if (upgraded) {
      const chirpBoost =
        weaponClass === 'wonder_ray' || weaponClass === 'wonder_waffle'
          ? 1.15
          : weaponClass === 'wonder_ray_burst'
            ? 0.75
            : 1.0;
      this.playPackAPunchChirp(t, chirpBoost);
    }
  }

  public playDryFire(): void {
    const ctx = this.readyContext();
    if (!ctx || !this.sfxBus) return;
    const t = ctx.currentTime;
    this.noiseBurst(t, 0.018, 'bandpass', 2700, 4.0, 0.28, this.crackNoise, 0.03);
    this.noiseBurst(t + 0.016, 0.015, 'bandpass', 4300, 5.0, 0.2, this.whiteNoise, 0.02);
  }

  public playReload(stage: 'start' | 'end'): void {
    const ctx = this.readyContext();
    if (!ctx || !this.sfxBus) return;
    const t = ctx.currentTime;

    if (stage === 'start') {
      // Magazine release click + sliding pull
      this.noiseBurst(t, 0.024, 'bandpass', 2400, 4.5, 0.26, this.crackNoise, 0.04);
      this.sweptNoise(t + 0.05, 0.1, 'bandpass', 1400, 620, 2.2, 0.2, this.whiteNoise, 0.05);
      this.toneSweep(t + 0.045, 0.07, 'triangle', 320, 180, 0.12, false, 0);
    } else {
      // Firm mag seat thud + two-stage metallic bolt rack
      this.toneSweep(t, 0.065, 'triangle', 220, 95, 0.28, false, 0.05);
      this.noiseBurst(t, 0.035, 'bandpass', 1100, 2.0, 0.24, this.whiteNoise, 0.05);
      this.sweptNoise(t + 0.095, 0.055, 'bandpass', 1900, 3100, 3.5, 0.26, this.crackNoise, 0.06);
      this.noiseBurst(t + 0.165, 0.028, 'bandpass', 3500, 4.2, 0.3, this.crackNoise, 0.06);
      this.toneSweep(t + 0.165, 0.04, 'sine', 940, 420, 0.12, false, 0.04);
    }
  }

  public playKnifeSwing(): void {
    const ctx = this.readyContext();
    if (!ctx || !this.sfxBus) return;
    const t = ctx.currentTime;
    this.sweptNoise(t, 0.14, 'bandpass', 1750, 390, 1.8, 0.36, this.whiteNoise, 0.06);
    this.toneSweep(t, 0.11, 'sine', 340, 120, 0.1, false, 0);
  }

  public playKnifeHit(): void {
    const ctx = this.readyContext();
    if (!ctx || !this.sfxBus) return;
    const t = ctx.currentTime;
    // Visceral wet impact thud + sharp blade slash
    this.toneSweep(t, 0.14, 'triangle', 175, 44, 0.62, true, 0.1);
    this.noiseBurst(t, 0.07, 'bandpass', 1350, 1.2, 0.42, this.crackNoise, 0.08);
    this.noiseBurst(t + 0.015, 0.09, 'lowpass', 620, 1.0, 0.35, this.pinkNoise, 0.08);
  }

  public playHitmarker(headshot: boolean, killed: boolean): void {
    const ctx = this.readyContext();
    if (!ctx || !this.sfxBus) return;
    const t = ctx.currentTime;
    if (t - this.lastHitmarkerTime < 0.025) return;
    this.lastHitmarkerTime = t;

    // Classic crisp CoD tactical tick
    this.noiseBurst(t, 0.024, 'bandpass', 3600, 3.5, 0.34, this.crackNoise, 0);
    this.toneSweep(t, 0.028, 'triangle', 1950, 1200, 0.18, false, 0);

    if (headshot) {
      // Visceral skull crunch + sharp metallic dink!
      this.noiseBurst(t, 0.075, 'bandpass', 1850, 1.4, 0.44, this.crackNoise, 0.08);
      this.toneSweep(t, 0.11, 'sine', 2420, 2180, 0.28, false, 0.06);
      this.toneSweep(t, 0.095, 'triangle', 3680, 3410, 0.18, false, 0.05);
      this.toneSweep(t, 0.06, 'sine', 320, 110, 0.24, false, 0);
    } else if (killed) {
      // Subtle satisfying confirmation punch
      this.toneSweep(t + 0.01, 0.055, 'sine', 460, 180, 0.22, false, 0.03);
    }
  }

  public playExplosion(): void {
    const ctx = this.readyContext();
    if (!ctx || !this.sfxBus) return;
    const t = ctx.currentTime;

    // Sub-bass shockwave boom
    this.toneSweep(t, 0.82, 'sine', 112, 22, 0.95, true, 0.6);
    this.toneSweep(t, 0.45, 'sawtooth', 78, 26, 0.42, true, 0.45);
    // Fiery lowpass blast wave
    this.sweptNoise(t, 1.05, 'lowpass', 1300, 85, 0.8, 0.82, this.pinkNoise, 0.65);
    this.noiseBurst(t, 0.12, 'highpass', 1400, 0.9, 0.46, this.crackNoise, 0.35);
    // Crackling debris tail
    this.noiseBurst(t + 0.16, 0.18, 'bandpass', 1100, 1.5, 0.2, this.crackNoise, 0.22);
    this.noiseBurst(t + 0.34, 0.22, 'bandpass', 750, 1.6, 0.16, this.crackNoise, 0.2);
  }

  public playSlide(): void {
    const ctx = this.readyContext();
    if (!ctx || !this.sfxBus) return;
    const t = ctx.currentTime;

    // Initial knee-pad floor impact thud + gritty concrete floor-scrape swoosh (~0.35s)
    this.toneSweep(t, 0.09, 'triangle', 120, 44, 0.26, false, 0.06);
    this.sweptNoise(t, 0.36, 'bandpass', 1850, 460, 1.35, 0.34, this.pinkNoise, 0.12);
    this.sweptNoise(t + 0.02, 0.32, 'bandpass', 2700, 820, 1.9, 0.2, this.whiteNoise, 0.08);
    this.noiseBurst(t + 0.03, 0.14, 'highpass', 3200, 1.2, 0.1, this.crackNoise, 0.04);
  }

  public playArmorHit(broken: boolean): void {
    const ctx = this.readyContext();
    if (!ctx || !this.sfxBus) return;
    const t = ctx.currentTime;

    // Metallic/ceramic armor plate clink
    this.noiseBurst(t, 0.042, 'bandpass', 2900, 3.2, 0.36, this.crackNoise, 0.08);
    this.toneSweep(t, 0.095, 'triangle', 1880, 1420, 0.26, false, 0.08);
    this.toneSweep(t, 0.08, 'sine', 3180, 2650, 0.2, false, 0.06);
    this.toneSweep(t, 0.07, 'sine', 240, 110, 0.22, false, 0.04);

    if (broken) {
      // Crisp ceramic/glass plate shatter chime + downward shield-break drop
      this.noiseBurst(t + 0.015, 0.2, 'highpass', 3800, 1.1, 0.44, this.crackNoise, 0.2);
      this.playBellNote(t + 0.01, 3729.31, 0.26, 0.22); // Bb7 shard
      this.playBellNote(t + 0.045, 4698.63, 0.22, 0.18); // D8 shard
      this.playBellNote(t + 0.08, 2959.96, 0.32, 0.2); // F#7 shard
      this.playBellNote(t + 0.12, 2217.46, 0.34, 0.16); // C#7 shard
      this.toneSweep(t + 0.02, 0.28, 'sawtooth', 620, 155, 0.24, true, 0.16);
    }
  }

  public playAmmoMod(mod: Exclude<AmmoModId, 'none'>): void {
    const ctx = this.readyContext();
    if (!ctx || !this.sfxBus) return;
    const t = ctx.currentTime;

    switch (mod) {
      case 'dead_wire': {
        // High-voltage crackling electric arc zap
        this.noiseBurst(t, 0.07, 'highpass', 3200, 1.5, 0.44, this.crackNoise, 0.18);
        this.sweptNoise(t, 0.24, 'bandpass', 4200, 950, 2.8, 0.36, this.crackNoise, 0.2);
        this.toneSweep(t, 0.18, 'sawtooth', 1650, 240, 0.26, true, 0.18);
        this.toneSweep(t + 0.04, 0.16, 'square', 880, 190, 0.18, true, 0.15);
        break;
      }

      case 'cryofreeze': {
        // Shimmering crystalline ice chime + frosty wind hiss
        this.sweptNoise(t, 0.34, 'highpass', 5200, 2200, 1.4, 0.24, this.whiteNoise, 0.24);
        this.playBellNote(t, 2637.02, 0.38, 0.22); // E7
        this.playBellNote(t + 0.04, 3135.96, 0.42, 0.2); // G7
        this.playBellNote(t + 0.085, 3951.07, 0.48, 0.22); // B7
        this.playBellNote(t + 0.13, 5274.04, 0.4, 0.14); // E8
        break;
      }

      case 'napalm_burst': {
        // Fiery pressurized ignition whoosh + crackling embers
        this.toneSweep(t, 0.28, 'sine', 160, 42, 0.52, true, 0.22);
        this.sweptNoise(t, 0.42, 'bandpass', 420, 1650, 1.1, 0.46, this.pinkNoise, 0.26);
        this.sweptNoise(t + 0.12, 0.36, 'lowpass', 1800, 280, 0.9, 0.32, this.pinkNoise, 0.22);
        this.noiseBurst(t + 0.06, 0.18, 'highpass', 2600, 1.6, 0.22, this.crackNoise, 0.12);
        break;
      }

      case 'shatter_blast': {
        // Heavy armor-shattering bass crack + concussive shockwave
        this.toneSweep(t, 0.38, 'sine', 138, 24, 0.8, true, 0.35);
        this.toneSweep(t, 0.2, 'sawtooth', 260, 48, 0.34, true, 0.24);
        this.noiseBurst(t, 0.11, 'bandpass', 1850, 1.4, 0.54, this.crackNoise, 0.28);
        this.playBellNote(t + 0.02, 1760, 0.28, 0.2);
        this.playBellNote(t + 0.055, 2489.02, 0.26, 0.16);
        break;
      }
    }
  }

  public playMonkeyBomb(stage: 'throw' | 'jingle' | 'detonate'): void {
    const ctx = this.readyContext();
    if (!ctx || !this.sfxBus) return;
    const t = ctx.currentTime;

    if (stage === 'throw') {
      // Toy wind-up click + toss whoosh
      this.noiseBurst(t, 0.022, 'bandpass', 3100, 4.0, 0.22, this.crackNoise, 0.04);
      this.sweptNoise(t + 0.02, 0.16, 'bandpass', 1500, 480, 1.6, 0.3, this.whiteNoise, 0.08);
      this.toneSweep(t + 0.02, 0.12, 'triangle', 420, 180, 0.14, false, 0.04);
      return;
    }

    if (stage === 'jingle') {
      // Creepy carnival music-box melody + rhythmic brass cymbal claps!
      const notes = [
        { f: 1046.5, dt: 0.0 }, // C6
        { f: 1318.51, dt: 0.2 }, // E6
        { f: 1567.98, dt: 0.4 }, // G6
        { f: 1479.98, dt: 0.6 }, // F#6 (unsettling twist)
        { f: 1318.51, dt: 0.8 }, // E6
        { f: 1046.5, dt: 1.0 }, // C6
        { f: 1567.98, dt: 1.2 }, // G6
        { f: 2093.0, dt: 1.42 }, // C7
      ];
      for (const n of notes) {
        const detune = 0.994 + Math.random() * 0.012;
        this.playBellNote(t + n.dt, n.f * detune, 0.36, 0.18);
      }
      // Sharp metallic cymbal claps on beats
      const claps = [0.18, 0.58, 0.98, 1.38];
      for (const dt of claps) {
        this.noiseBurst(t + dt, 0.12, 'highpass', 5800, 1.2, 0.28, this.whiteNoise, 0.18);
        this.noiseBurst(t + dt, 0.06, 'bandpass', 7400, 3.2, 0.24, this.crackNoise, 0.14);
        this.playBellNote(t + dt, 3520, 0.14, 0.1);
      }
      return;
    }

    // 'detonate': massive deep bunker-shaking detonation boom + cymbal aftermath
    this.toneSweep(t, 0.96, 'sine', 102, 18, 0.98, true, 0.65);
    this.toneSweep(t, 0.56, 'sawtooth', 72, 22, 0.48, true, 0.5);
    this.sweptNoise(t, 1.2, 'lowpass', 1600, 75, 0.8, 0.86, this.pinkNoise, 0.7);
    this.noiseBurst(t, 0.14, 'highpass', 1600, 0.9, 0.52, this.crackNoise, 0.4);
    this.noiseBurst(t + 0.08, 0.22, 'highpass', 5400, 1.4, 0.22, this.whiteNoise, 0.25);
  }

  public playBossCue(
    kind: 'spawn' | 'flamethrower' | 'jetpack' | 'beam' | 'charge' | 'stagger' | 'defeated'
  ): void {
    const ctx = this.readyContext();
    if (!ctx || !this.sfxBus) return;
    const t = ctx.currentTime;

    switch (kind) {
      case 'spawn': {
        // Ominous industrial klaxon brass horn (two heavy low blasts + siren drop)
        for (let i = 0; i < 2; i++) {
          const s = t + i * 0.58;
          this.playFilteredNote(s, 0.48, 'sawtooth', 92.5, 980, 0.34, 0.45); // F#2
          this.playFilteredNote(s, 0.48, 'sawtooth', 130.81, 1150, 0.28, 0.45); // C3 tritone
          this.playFilteredNote(s, 0.48, 'square', 65.41, 480, 0.22, 0.4); // C2 sub brass
        }
        this.toneSweep(t + 0.05, 0.95, 'sawtooth', 340, 210, 0.16, true, 0.42);
        this.toneSweep(t, 0.45, 'sine', 85, 28, 0.55, true, 0.35);
        break;
      }

      case 'flamethrower': {
        // Pressurized ignition pop + roaring turbulent propane flame jet
        this.toneSweep(t, 0.14, 'sine', 175, 48, 0.48, true, 0.18);
        this.sweptNoise(t, 0.58, 'bandpass', 420, 1280, 0.95, 0.54, this.pinkNoise, 0.28);
        this.sweptNoise(t + 0.04, 0.52, 'highpass', 2200, 950, 1.0, 0.26, this.whiteNoise, 0.16);
        this.noiseBurst(t, 0.065, 'bandpass', 1650, 1.5, 0.34, this.crackNoise, 0.12);
        break;
      }

      case 'jetpack': {
        // Rising turbine jet thruster whine + heavy exhaust roar
        this.toneSweep(t, 0.65, 'sawtooth', 210, 1340, 0.26, true, 0.28);
        this.toneSweep(t + 0.04, 0.6, 'triangle', 420, 2100, 0.16, false, 0.22);
        this.sweptNoise(t, 0.68, 'bandpass', 540, 2400, 1.1, 0.48, this.pinkNoise, 0.32);
        this.sweptNoise(t + 0.05, 0.6, 'lowpass', 950, 240, 0.9, 0.38, this.whiteNoise, 0.26);
        break;
      }

      case 'beam': {
        // High-voltage Tesla capacitor charge whine snapping into fierce arc zap
        this.toneSweep(t, 0.26, 'sawtooth', 320, 1980, 0.26, false, 0.22);
        this.toneSweep(t, 0.26, 'sine', 640, 2900, 0.16, false, 0.2);
        // Arc discharge snap at t + 0.24s
        const zap = t + 0.24;
        this.noiseBurst(zap, 0.12, 'highpass', 2800, 1.2, 0.56, this.crackNoise, 0.32);
        this.sweptNoise(zap, 0.42, 'bandpass', 4200, 780, 2.5, 0.44, this.crackNoise, 0.32);
        this.toneSweep(zap, 0.36, 'sawtooth', 160, 52, 0.46, true, 0.28);
        break;
      }

      case 'charge': {
        // Deep guttural monstrous/mechanical boss charge roar + heavy foot stomp
        const dur = 0.78;
        const osc1 = ctx.createOscillator();
        const osc2 = ctx.createOscillator();
        osc1.type = 'sawtooth';
        osc2.type = 'sawtooth';
        osc1.frequency.setValueAtTime(76, t);
        osc1.frequency.exponentialRampToValueAtTime(38, t + dur);
        osc2.frequency.setValueAtTime(81, t);
        osc2.frequency.exponentialRampToValueAtTime(35, t + dur);

        const shaper = this.createShaper(true);
        const bp = ctx.createBiquadFilter();
        bp.type = 'bandpass';
        bp.Q.value = 2.8;
        bp.frequency.setValueAtTime(280, t);
        bp.frequency.linearRampToValueAtTime(680, t + 0.22);
        bp.frequency.exponentialRampToValueAtTime(190, t + dur);

        const gain = ctx.createGain();
        gain.gain.setValueAtTime(0.0001, t);
        gain.gain.linearRampToValueAtTime(0.52, t + 0.06);
        gain.gain.exponentialRampToValueAtTime(0.0001, t + dur);

        osc1.connect(shaper);
        osc2.connect(shaper);
        shaper.connect(bp);
        bp.connect(gain);
        this.connectToBus(gain, 0.45);

        osc1.start(t);
        osc2.start(t);
        osc1.stop(t + dur + 0.02);
        osc2.stop(t + dur + 0.02);
        this.toneSweep(t, 0.32, 'sine', 96, 26, 0.65, true, 0.32);
        break;
      }

      case 'stagger': {
        // Metallic armor faceplate crunch + servo short-circuit power-down whine
        this.noiseBurst(t, 0.11, 'bandpass', 2100, 1.8, 0.56, this.crackNoise, 0.26);
        this.toneSweep(t, 0.18, 'triangle', 480, 110, 0.48, true, 0.22);
        this.playBellNote(t, 1320, 0.28, 0.24);
        this.toneSweep(t + 0.06, 0.46, 'sawtooth', 960, 170, 0.24, true, 0.24);
        break;
      }

      case 'defeated': {
        // Triumphant low-brass victory chord (D major power fanfare) + bright bell shimmer
        const chord = [73.42, 110.0, 146.83, 185.0, 220.0]; // D2 A2 D3 F#3 A3
        chord.forEach((freq, idx) => {
          this.playSwellDrone(t + idx * 0.03, 1.85, 'sawtooth', freq, 1450, 0.16);
        });
        this.playBellNote(t + 0.08, 587.33, 1.15, 0.2); // D5
        this.playBellNote(t + 0.18, 739.99, 1.2, 0.18); // F#5
        this.playBellNote(t + 0.28, 880.0, 1.35, 0.2); // A5
        this.playBellNote(t + 0.42, 1174.66, 1.5, 0.22); // D6
        break;
      }
    }
  }

  // ============================================================================
  // Zombies & Player
  // ============================================================================

  public playZombieGroan(kind: ZombieKind): void {
    const ctx = this.readyContext();
    if (!ctx || !this.sfxBus) return;
    const t = ctx.currentTime;
    if (t - this.lastGroanTime < 0.22) return;
    this.lastGroanTime = t;

    if (kind === 'hellhound') {
      // Snarling demonic hound bark/growl
      const dur = 0.34;
      const osc = ctx.createOscillator();
      osc.type = 'sawtooth';
      const base = 135 + Math.random() * 35;
      osc.frequency.setValueAtTime(base * 1.25, t);
      osc.frequency.exponentialRampToValueAtTime(base * 0.72, t + 0.11);
      osc.frequency.exponentialRampToValueAtTime(base * 1.4, t + 0.2);
      osc.frequency.exponentialRampToValueAtTime(base * 0.62, t + dur);

      const shaper = this.createShaper(true);
      const bp = ctx.createBiquadFilter();
      bp.type = 'bandpass';
      bp.frequency.setValueAtTime(980, t);
      bp.frequency.exponentialRampToValueAtTime(420, t + dur);
      bp.Q.value = 2.6;

      const gain = ctx.createGain();
      gain.gain.setValueAtTime(0.0001, t);
      gain.gain.linearRampToValueAtTime(0.32, t + 0.03);
      gain.gain.exponentialRampToValueAtTime(0.0001, t + dur);

      osc.connect(shaper);
      shaper.connect(bp);
      bp.connect(gain);
      this.connectToBus(gain, 0.2);

      osc.start(t);
      osc.stop(t + dur + 0.02);
      this.noiseBurst(t + 0.01, 0.22, 'bandpass', 1450, 1.8, 0.22, this.whiteNoise, 0.15);
      return;
    }

    if (
      kind === 'brute' ||
      kind === 'panzer_soldat' ||
      kind === 'tesla_abomination' ||
      kind === 'lazarus_warden'
    ) {
      // Deep resonant armored juggernaut / raid boss roar
      const dur = kind === 'lazarus_warden' ? 1.05 : kind === 'brute' ? 0.72 : 0.82;
      const osc1 = ctx.createOscillator();
      const osc2 = ctx.createOscillator();
      osc1.type = 'sawtooth';
      osc2.type = kind === 'tesla_abomination' || kind === 'lazarus_warden' ? 'square' : 'sawtooth';
      if (kind === 'tesla_abomination' || kind === 'lazarus_warden') {
        this.noiseBurst(t, 0.18, 'highpass', 3200, 1.8, 0.24, this.crackNoise, 0.18);
      }
      osc1.frequency.setValueAtTime(kind === 'lazarus_warden' ? 48 : 62, t);
      osc1.frequency.exponentialRampToValueAtTime(kind === 'lazarus_warden' ? 28 : 40, t + dur);
      osc2.frequency.setValueAtTime(kind === 'lazarus_warden' ? 51.5 : 65.5, t);
      osc2.frequency.exponentialRampToValueAtTime(kind === 'lazarus_warden' ? 29.5 : 38.5, t + dur);

      const shaper = this.createShaper(true);
      const formant = ctx.createBiquadFilter();
      formant.type = 'bandpass';
      formant.Q.value = 3.2;
      formant.frequency.setValueAtTime(290, t);
      formant.frequency.linearRampToValueAtTime(560, t + 0.22);
      formant.frequency.exponentialRampToValueAtTime(210, t + dur);

      const gain = ctx.createGain();
      gain.gain.setValueAtTime(0.0001, t);
      gain.gain.linearRampToValueAtTime(0.46, t + 0.08);
      gain.gain.setValueAtTime(0.42, t + 0.35);
      gain.gain.exponentialRampToValueAtTime(0.0001, t + dur);

      osc1.connect(shaper);
      osc2.connect(shaper);
      shaper.connect(formant);
      formant.connect(gain);
      this.connectToBus(gain, 0.42);

      osc1.start(t);
      osc2.start(t);
      osc1.stop(t + dur + 0.02);
      osc2.stop(t + dur + 0.02);
      this.toneSweep(t, 0.55, 'sine', 64, 32, 0.36, false, 0.3);
      return;
    }

    // Standard undead groan (walker / runner / sprinter / crawler) — formant-filtered sawtooth
    const isFast = kind === 'sprinter' || kind === 'runner';
    const isCrawler = kind === 'crawler';
    const dur = isFast ? 0.36 : isCrawler ? 0.52 : 0.48;
    const baseFreq = isFast
      ? 105 + Math.random() * 28
      : isCrawler
        ? 68 + Math.random() * 14
        : 78 + Math.random() * 24;

    const osc = ctx.createOscillator();
    osc.type = 'sawtooth';
    osc.frequency.setValueAtTime(baseFreq * 1.12, t);
    osc.frequency.exponentialRampToValueAtTime(baseFreq * 0.78, t + dur);

    // Throat rattle vibrato
    const lfo = ctx.createOscillator();
    const lfoGain = ctx.createGain();
    lfo.frequency.value = 18 + Math.random() * 12;
    lfoGain.gain.value = 9;
    lfo.connect(lfoGain);
    lfoGain.connect(osc.frequency);

    // Dual vocal formant filters
    const f1 = ctx.createBiquadFilter();
    f1.type = 'bandpass';
    f1.Q.value = 4.2;
    f1.frequency.setValueAtTime(isFast ? 520 : 410, t);
    f1.frequency.exponentialRampToValueAtTime(270, t + dur);

    const f2 = ctx.createBiquadFilter();
    f2.type = 'bandpass';
    f2.Q.value = 5.0;
    f2.frequency.setValueAtTime(isFast ? 1280 : 980, t);
    f2.frequency.exponentialRampToValueAtTime(640, t + dur);

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.0001, t);
    gain.gain.linearRampToValueAtTime(0.24, t + 0.07);
    gain.gain.exponentialRampToValueAtTime(0.0001, t + dur);

    osc.connect(f1);
    osc.connect(f2);
    f1.connect(gain);
    f2.connect(gain);
    this.connectToBus(gain, 0.25);

    osc.start(t);
    lfo.start(t);
    osc.stop(t + dur + 0.02);
    lfo.stop(t + dur + 0.02);

    // Subtle breath rasp
    this.sweptNoise(t, dur * 0.85, 'bandpass', 900, 480, 2.0, 0.07, this.pinkNoise, 0.14);
  }

  public playZombieAttack(): void {
    const ctx = this.readyContext();
    if (!ctx || !this.sfxBus) return;
    const t = ctx.currentTime;
    // Ferocious claw swipe + guttural hiss
    this.sweptNoise(t, 0.14, 'bandpass', 1550, 440, 1.5, 0.34, this.whiteNoise, 0.12);
    this.toneSweep(t, 0.16, 'sawtooth', 190, 74, 0.22, true, 0.1);
  }

  public playPlayerHurt(): void {
    const ctx = this.readyContext();
    if (!ctx || !this.sfxBus) return;
    const t = ctx.currentTime;
    // Heavy wet hit thud + adrenaline double heartbeat lub-dub
    this.toneSweep(t, 0.19, 'triangle', 142, 38, 0.65, true, 0.08);
    this.noiseBurst(t, 0.095, 'lowpass', 760, 1.0, 0.44, this.pinkNoise, 0.08);
    this.toneSweep(t + 0.11, 0.12, 'sine', 64, 38, 0.4, false, 0);
    this.toneSweep(t + 0.28, 0.13, 'sine', 56, 34, 0.32, false, 0);
  }

  // ============================================================================
  // World, Barriers, Economy & Machines
  // ============================================================================

  public playBarrierTear(): void {
    const ctx = this.readyContext();
    if (!ctx || !this.sfxBus) return;
    const t = ctx.currentTime;
    if (t - this.lastTearTime < 0.08) return;
    this.lastTearTime = t;

    // Sharp splintering wood snap
    this.noiseBurst(t, 0.045, 'bandpass', 1450, 1.8, 0.42, this.crackNoise, 0.12);
    this.noiseBurst(t + 0.032, 0.055, 'bandpass', 2200, 2.2, 0.35, this.crackNoise, 0.12);
    this.toneSweep(t, 0.085, 'triangle', 290, 95, 0.3, false, 0.08);
    this.noiseBurst(t + 0.068, 0.04, 'bandpass', 1100, 1.4, 0.26, this.whiteNoise, 0.1);
  }

  public playBarrierRepair(): void {
    const ctx = this.readyContext();
    if (!ctx || !this.sfxBus) return;
    const t = ctx.currentTime;
    // Heavy board slam + hammer nail thud
    this.toneSweep(t, 0.09, 'triangle', 195, 62, 0.48, false, 0.12);
    this.noiseBurst(t, 0.04, 'bandpass', 880, 1.5, 0.32, this.whiteNoise, 0.1);
    this.toneSweep(t + 0.055, 0.075, 'sine', 1680, 980, 0.16, false, 0.08);
    this.toneSweep(t + 0.055, 0.08, 'triangle', 235, 88, 0.38, false, 0.1);
  }

  public playPurchase(): void {
    const ctx = this.readyContext();
    if (!ctx || !this.sfxBus) return;
    const t = ctx.currentTime;
    // Cash register mechanical latch + sparkling metallic ka-ching!
    this.noiseBurst(t, 0.032, 'bandpass', 2200, 3.0, 0.22, this.crackNoise, 0.05);
    this.playBellNote(t + 0.04, 2093.0, 0.22, 0.2); // C7
    this.playBellNote(t + 0.085, 2637.0, 0.34, 0.22); // E7
    this.playBellNote(t + 0.095, 3135.96, 0.38, 0.16); // G7
  }

  public playDenied(): void {
    const ctx = this.readyContext();
    if (!ctx || !this.sfxBus) return;
    const t = ctx.currentTime;
    // Low gritty dual-pulse buzzer
    for (let i = 0; i < 2; i++) {
      const start = t + i * 0.13;
      this.playFilteredNote(start, 0.105, 'sawtooth', 112, 520, 0.24, 0.04);
      this.playFilteredNote(start, 0.105, 'square', 119, 480, 0.14, 0.04);
    }
  }

  public playDoorOpen(): void {
    const ctx = this.readyContext();
    if (!ctx || !this.sfxBus) return;
    const t = ctx.currentTime;
    // Heavy blast-door bolt clank + hydraulic stone/steel rumble
    this.toneSweep(t, 0.14, 'triangle', 210, 58, 0.52, true, 0.22);
    this.noiseBurst(t, 0.06, 'bandpass', 1800, 2.5, 0.32, this.crackNoise, 0.2);
    this.sweptNoise(t + 0.05, 0.92, 'lowpass', 260, 95, 1.2, 0.56, this.pinkNoise, 0.35);
    this.sweptNoise(t + 0.08, 0.8, 'bandpass', 620, 340, 2.2, 0.18, this.whiteNoise, 0.25);
    this.toneSweep(t + 0.85, 0.15, 'sine', 95, 38, 0.36, false, 0.25);
  }

  public playPowerOn(): void {
    const ctx = this.readyContext();
    if (!ctx || !this.sfxBus) return;
    const t = ctx.currentTime;

    // 1. Heavy industrial breaker lever clunk
    this.toneSweep(t, 0.13, 'triangle', 155, 42, 0.65, true, 0.2);
    this.noiseBurst(t, 0.045, 'bandpass', 2400, 3.0, 0.38, this.crackNoise, 0.18);

    // 2. High-voltage arc crackle
    this.noiseBurst(t + 0.12, 0.16, 'bandpass', 3600, 2.0, 0.26, this.crackNoise, 0.22);

    // 3. Rising Tesla turbine hum (55Hz -> 220Hz + fifth harmonic)
    const dur = 1.55;
    const osc1 = ctx.createOscillator();
    const osc2 = ctx.createOscillator();
    osc1.type = 'sawtooth';
    osc2.type = 'triangle';
    osc1.frequency.setValueAtTime(52, t + 0.1);
    osc1.frequency.exponentialRampToValueAtTime(220, t + 0.1 + dur);
    osc2.frequency.setValueAtTime(78, t + 0.1);
    osc2.frequency.exponentialRampToValueAtTime(330, t + 0.1 + dur);

    const lp = ctx.createBiquadFilter();
    lp.type = 'lowpass';
    lp.frequency.setValueAtTime(180, t + 0.1);
    lp.frequency.exponentialRampToValueAtTime(1800, t + 0.1 + dur);

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.0001, t + 0.1);
    gain.gain.linearRampToValueAtTime(0.32, t + 0.55);
    gain.gain.setValueAtTime(0.3, t + 1.35);
    gain.gain.exponentialRampToValueAtTime(0.0001, t + 0.1 + dur + 0.2);

    osc1.connect(lp);
    osc2.connect(lp);
    lp.connect(gain);
    this.connectToBus(gain, 0.35);

    osc1.start(t + 0.1);
    osc2.start(t + 0.1);
    osc1.stop(t + 0.1 + dur + 0.24);
    osc2.stop(t + 0.1 + dur + 0.24);

    // 4. Fluorescent relay lock-in snap + warm power-online chime
    this.noiseBurst(t + 1.48, 0.04, 'bandpass', 3200, 3.5, 0.32, this.crackNoise, 0.15);
    this.playBellNote(t + 1.5, 440, 0.65, 0.18);
    this.playBellNote(t + 1.52, 659.25, 0.65, 0.16);
    this.playBellNote(t + 1.54, 880, 0.72, 0.14);
  }

  public playPerkJingle(perk: PerkId): void {
    const ctx = this.readyContext();
    if (!ctx || !this.sfxBus) return;
    const t = ctx.currentTime;

    // Bottle cap pop + fizz right at onset
    this.noiseBurst(t, 0.03, 'bandpass', 3800, 3.0, 0.24, this.crackNoise, 0.05);
    this.sweptNoise(t + 0.02, 0.18, 'highpass', 4800, 2600, 1.0, 0.12, this.whiteNoise, 0.05);

    const start = t + 0.14;
    switch (perk) {
      case 'juggernog': {
        // Bold brassy march fanfare (C4 - G4 - C5 - B4 - C5 - G4)
        const notes = [
          { f: 261.63, dt: 0.0, d: 0.19 },
          { f: 392.0, dt: 0.2, d: 0.19 },
          { f: 523.25, dt: 0.4, d: 0.28 },
          { f: 493.88, dt: 0.72, d: 0.14 },
          { f: 523.25, dt: 0.88, d: 0.38 },
          { f: 392.0, dt: 1.28, d: 0.32 },
        ];
        for (const n of notes) {
          this.playFilteredNote(start + n.dt, n.d, 'sawtooth', n.f, 1600, 0.2, 0.14);
          this.playFilteredNote(start + n.dt, n.d, 'triangle', n.f * 0.5, 900, 0.14, 0.1);
        }
        break;
      }

      case 'speed_cola': {
        // Upbeat snappy ragtime riff (E5 - G5 - A5 - B5 - A5 - G5 - E5)
        const notes = [
          { f: 659.25, dt: 0.0, d: 0.11 },
          { f: 783.99, dt: 0.12, d: 0.11 },
          { f: 880.0, dt: 0.24, d: 0.11 },
          { f: 987.77, dt: 0.36, d: 0.16 },
          { f: 880.0, dt: 0.54, d: 0.11 },
          { f: 783.99, dt: 0.66, d: 0.11 },
          { f: 659.25, dt: 0.78, d: 0.28 },
        ];
        for (const n of notes) {
          this.playFilteredNote(start + n.dt, n.d, 'square', n.f, 2600, 0.13, 0.1);
          this.playBellNote(start + n.dt, n.f, n.d * 1.1, 0.1);
        }
        break;
      }

      case 'double_tap': {
        // Western saloon banjo/guitar twang (D4 - F4 - A4 - D5 - C5 - A4)
        const notes = [
          { f: 293.66, dt: 0.0, d: 0.17 },
          { f: 349.23, dt: 0.17, d: 0.17 },
          { f: 440.0, dt: 0.34, d: 0.17 },
          { f: 587.33, dt: 0.51, d: 0.26 },
          { f: 523.25, dt: 0.8, d: 0.16 },
          { f: 440.0, dt: 0.98, d: 0.36 },
        ];
        for (const n of notes) {
          this.playTwangNote(start + n.dt, n.f, n.d, 0.22);
        }
        break;
      }

      case 'quick_revive': {
        // Warm vintage soda-fountain jingle (F4 - A4 - C5 - D5 - C5 - A4)
        const notes = [
          { f: 349.23, dt: 0.0, d: 0.22 },
          { f: 440.0, dt: 0.22, d: 0.22 },
          { f: 523.25, dt: 0.44, d: 0.24 },
          { f: 587.33, dt: 0.7, d: 0.2 },
          { f: 523.25, dt: 0.92, d: 0.2 },
          { f: 440.0, dt: 1.14, d: 0.4 },
        ];
        for (const n of notes) {
          this.playFilteredNote(start + n.dt, n.d, 'triangle', n.f, 2000, 0.22, 0.18);
          this.playFilteredNote(start + n.dt, n.d, 'sine', n.f * 2, 2400, 0.07, 0.14);
        }
        break;
      }

      case 'stamin_up': {
        // Energetic ascending synth-brass arpeggio (G4 - B4 - D5 - G5 - F#5 - G5)
        const notes = [
          { f: 392.0, dt: 0.0, d: 0.13 },
          { f: 493.88, dt: 0.13, d: 0.13 },
          { f: 587.33, dt: 0.26, d: 0.13 },
          { f: 783.99, dt: 0.39, d: 0.22 },
          { f: 739.99, dt: 0.63, d: 0.14 },
          { f: 783.99, dt: 0.78, d: 0.38 },
        ];
        for (const n of notes) {
          this.playFilteredNote(start + n.dt, n.d, 'sawtooth', n.f, 2800, 0.16, 0.14);
          this.playFilteredNote(start + n.dt, n.d, 'triangle', n.f, 3200, 0.14, 0.12);
        }
        break;
      }

      case 'phd_slider': {
        // Funky retro synth-bass groove + booming sub-drop finale (E3 - G3 - A3 - B3 - D4 - E4)
        const notes = [
          { f: 164.81, dt: 0.0, d: 0.16 },
          { f: 196.0, dt: 0.16, d: 0.14 },
          { f: 220.0, dt: 0.3, d: 0.14 },
          { f: 246.94, dt: 0.44, d: 0.18 },
          { f: 293.66, dt: 0.64, d: 0.16 },
          { f: 329.63, dt: 0.82, d: 0.42 },
        ];
        for (const n of notes) {
          this.playFilteredNote(start + n.dt, n.d, 'sawtooth', n.f, 1950, 0.22, 0.16);
          this.playFilteredNote(start + n.dt, n.d, 'square', n.f * 0.5, 820, 0.14, 0.12);
        }
        this.toneSweep(start + 0.82, 0.34, 'sine', 130, 34, 0.42, true, 0.2);
        break;
      }

      case 'deadshot': {
        // Hard-rock power-chord guitar riff (E3 - G3 - A3 - Bb3 - A3 - G3 - E3) + sniper crit ping
        const notes = [
          { f: 164.81, dt: 0.0, d: 0.18 },
          { f: 196.0, dt: 0.18, d: 0.14 },
          { f: 220.0, dt: 0.32, d: 0.14 },
          { f: 233.08, dt: 0.46, d: 0.16 },
          { f: 220.0, dt: 0.62, d: 0.14 },
          { f: 196.0, dt: 0.76, d: 0.14 },
          { f: 164.81, dt: 0.9, d: 0.4 },
        ];
        for (const n of notes) {
          this.playTwangNote(start + n.dt, n.f, n.d, 0.22);
          this.playFilteredNote(start + n.dt, n.d, 'sawtooth', n.f * 1.498, 2200, 0.14, 0.14); // Power 5th
        }
        this.playBellNote(start + 0.94, 2637.02, 0.32, 0.16); // Crisp headshot dink
        break;
      }

      case 'mule_kick': {
        // Jaunty mariachi / cantina trumpet flourish (C5 - E5 - G5 - E5 - F5 - A5 - G5 - C6)
        const notes = [
          { f: 523.25, dt: 0.0, d: 0.11 },
          { f: 659.25, dt: 0.11, d: 0.11 },
          { f: 783.99, dt: 0.22, d: 0.14 },
          { f: 659.25, dt: 0.36, d: 0.1 },
          { f: 698.46, dt: 0.46, d: 0.12 },
          { f: 880.0, dt: 0.58, d: 0.14 },
          { f: 783.99, dt: 0.72, d: 0.14 },
          { f: 1046.5, dt: 0.88, d: 0.38 },
        ];
        for (const n of notes) {
          this.playFilteredNote(start + n.dt, n.d, 'sawtooth', n.f, 3200, 0.17, 0.16);
          this.playFilteredNote(start + n.dt, n.d, 'triangle', n.f * 0.5, 1600, 0.12, 0.12);
        }
        break;
      }
    }
  }

  public playMysteryBoxRoll(): void {
    const ctx = this.readyContext();
    if (!ctx || !this.sfxBus) return;
    const t = ctx.currentTime;

    // Creaky wooden box lid opening
    this.sweptNoise(t, 0.22, 'bandpass', 520, 940, 3.0, 0.18, this.pinkNoise, 0.15);

    // Eerie haunted music-box chime melody (minor/diminished waltz with subtle detune)
    const melody = [
      { f: 659.25, dt: 0.14 }, // E5
      { f: 783.99, dt: 0.38 }, // G5
      { f: 987.77, dt: 0.62 }, // B5
      { f: 932.33, dt: 0.86 }, // Bb5 (eerie)
      { f: 783.99, dt: 1.12 }, // G5
      { f: 698.46, dt: 1.36 }, // F5
      { f: 659.25, dt: 1.62 }, // E5
      { f: 783.99, dt: 1.86 }, // G5
      { f: 1046.5, dt: 2.12 }, // C6
      { f: 987.77, dt: 2.42 }, // B5
    ];
    for (const note of melody) {
      const detune = 0.996 + Math.random() * 0.008;
      this.playBellNote(t + note.dt, note.f * detune, 0.52, 0.17);
    }
  }

  public playTeddyLaugh(): void {
    const ctx = this.readyContext();
    if (!ctx || !this.sfxBus) return;
    const t = ctx.currentTime;

    // Iconic creepy pitch-modulated descending demonic laugh (6 ha-ha syllables)
    const pitches = [840, 740, 640, 550, 465, 370];
    pitches.forEach((freq, idx) => {
      const start = t + idx * 0.185;
      const dur = 0.155;

      const osc = ctx.createOscillator();
      osc.type = 'sawtooth';
      osc.frequency.setValueAtTime(freq * 1.1, start);
      osc.frequency.exponentialRampToValueAtTime(freq * 0.78, start + dur);

      const lfo = ctx.createOscillator();
      const lfoGain = ctx.createGain();
      lfo.frequency.value = 32;
      lfoGain.gain.value = 28;
      lfo.connect(lfoGain);
      lfoGain.connect(osc.frequency);

      const bp = ctx.createBiquadFilter();
      bp.type = 'bandpass';
      bp.Q.value = 4.5;
      bp.frequency.setValueAtTime(freq * 1.9, start);
      bp.frequency.exponentialRampToValueAtTime(freq * 1.15, start + dur);

      const gain = ctx.createGain();
      gain.gain.setValueAtTime(0.0001, start);
      gain.gain.linearRampToValueAtTime(0.28, start + 0.025);
      gain.gain.exponentialRampToValueAtTime(0.0001, start + dur);

      osc.connect(bp);
      bp.connect(gain);
      this.connectToBus(gain, 0.45);

      osc.start(start);
      lfo.start(start);
      osc.stop(start + dur + 0.02);
      lfo.stop(start + dur + 0.02);
    });
  }

  public playPackAPunch(stage: 'start' | 'ready'): void {
    const ctx = this.readyContext();
    if (!ctx || !this.sfxBus) return;
    const t = ctx.currentTime;

    if (stage === 'start') {
      // Mechanical gear intake + rising plasma forge whir
      this.toneSweep(t, 0.12, 'triangle', 180, 60, 0.45, false, 0.15);
      this.noiseBurst(t, 0.06, 'bandpass', 2000, 2.5, 0.3, this.crackNoise, 0.15);

      const dur = 1.45;
      const osc = ctx.createOscillator();
      osc.type = 'sawtooth';
      osc.frequency.setValueAtTime(125, t + 0.08);
      osc.frequency.exponentialRampToValueAtTime(580, t + 0.08 + dur);

      // Mechanical rhythmic chop LFO
      const ampLfo = ctx.createOscillator();
      const ampDepth = ctx.createGain();
      ampLfo.frequency.setValueAtTime(8, t + 0.08);
      ampLfo.frequency.linearRampToValueAtTime(22, t + 0.08 + dur);
      ampDepth.gain.value = 0.12;

      const bp = ctx.createBiquadFilter();
      bp.type = 'bandpass';
      bp.Q.value = 3.0;
      bp.frequency.setValueAtTime(360, t + 0.08);
      bp.frequency.exponentialRampToValueAtTime(2200, t + 0.08 + dur);

      const tremGain = ctx.createGain();
      tremGain.gain.value = 0.85;
      ampLfo.connect(ampDepth);
      ampDepth.connect(tremGain.gain);

      const gain = ctx.createGain();
      gain.gain.setValueAtTime(0.0001, t + 0.08);
      gain.gain.linearRampToValueAtTime(0.28, t + 0.28);
      gain.gain.exponentialRampToValueAtTime(0.0001, t + 0.08 + dur);

      osc.connect(bp);
      bp.connect(tremGain);
      tremGain.connect(gain);
      this.connectToBus(gain, 0.25);

      osc.start(t + 0.08);
      ampLfo.start(t + 0.08);
      osc.stop(t + 0.1 + dur);
      ampLfo.stop(t + 0.1 + dur);
    } else {
      // Triumphant metallic forged chord + pneumatic eject ding!
      this.playBellNote(t, 1567.98, 0.35, 0.2); // G6 ding
      const chord = [261.63, 392.0, 523.25, 659.25, 783.99]; // C major power chime
      chord.forEach((freq, idx) => {
        this.playFilteredNote(t + 0.05 + idx * 0.025, 0.95, 'sawtooth', freq, 2600, 0.12, 0.35);
        this.playBellNote(t + 0.05 + idx * 0.025, freq * 2, 0.85, 0.08);
      });
    }
  }

  public playPowerUp(type: PowerUpType): void {
    const ctx = this.readyContext();
    if (!ctx || !this.sfxBus) return;
    const t = ctx.currentTime;

    switch (type) {
      case 'nuke': {
        this.playExplosion();
        this.playBellNote(t + 0.05, 587.33, 0.9, 0.2);
        this.playBellNote(t + 0.14, 880.0, 1.1, 0.18);
        break;
      }
      case 'insta_kill': {
        // Sinister dark metallic tritone/minor sting
        this.playFilteredNote(t, 0.8, 'sawtooth', 146.83, 900, 0.26, 0.4);
        this.playBellNote(t, 587.33, 0.8, 0.22); // D5
        this.playBellNote(t + 0.08, 698.46, 0.8, 0.2); // F5
        this.playBellNote(t + 0.16, 830.61, 0.95, 0.22); // Ab5
        break;
      }
      case 'double_points': {
        // Golden ascending triad shimmer
        const notes = [523.25, 659.25, 783.99, 1046.5];
        notes.forEach((f, i) => this.playBellNote(t + i * 0.075, f, 0.65, 0.2));
        break;
      }
      case 'max_ammo': {
        // Militaristic brassy double chime + metallic bolt rack
        this.playFilteredNote(t, 0.24, 'sawtooth', 392.0, 1800, 0.22, 0.22);
        this.playFilteredNote(t + 0.16, 0.5, 'sawtooth', 523.25, 2200, 0.24, 0.28);
        this.playBellNote(t + 0.16, 1046.5, 0.55, 0.16);
        this.noiseBurst(t + 0.08, 0.03, 'bandpass', 3000, 3.5, 0.2, this.crackNoise, 0.05);
        break;
      }
      case 'carpenter': {
        // Double hammer strike + warm chord
        this.playBarrierRepair();
        this.playBellNote(t + 0.12, 440.0, 0.5, 0.18);
        this.playBellNote(t + 0.22, 554.37, 0.55, 0.18);
        this.playBellNote(t + 0.32, 659.25, 0.65, 0.18);
        break;
      }
      case 'fire_sale': {
        // Fast bright carnival flourish
        const notes = [523.25, 587.33, 659.25, 783.99, 880.0, 1046.5];
        notes.forEach((f, i) => this.playBellNote(t + i * 0.06, f, 0.45, 0.18));
        break;
      }
    }
  }

  public playRoundChange(isHellhound: boolean): void {
    const ctx = this.readyContext();
    if (!ctx || !this.sfxBus) return;
    const t = ctx.currentTime;

    if (isHellhound) {
      // Thunderclap + demonic tritone drone
      this.toneSweep(t, 0.9, 'sine', 92, 22, 0.85, true, 0.65);
      this.sweptNoise(t, 1.15, 'lowpass', 2800, 120, 0.8, 0.65, this.pinkNoise, 0.7);
      this.noiseBurst(t, 0.08, 'highpass', 2200, 1.0, 0.48, this.crackNoise, 0.5);

      const darkChord = [65.41, 92.5, 130.81, 185.0]; // C2 + F#2 tritone horror
      for (const f of darkChord) {
        this.playSwellDrone(t + 0.18, 2.3, 'sawtooth', f, 720, 0.14);
      }
      return;
    }

    // Classic spooky dissonant dark chord + gritty chalk scratch!
    const spookyChord = [73.42, 110.0, 155.56, 174.61]; // D2 + A2 + Eb3 + F3
    for (const f of spookyChord) {
      this.playSwellDrone(t, 2.5, 'sawtooth', f, 680, 0.13);
    }
    this.playBellNote(t + 0.08, 293.66, 2.0, 0.12); // Haunting D4 resonance

    // Gritty chalk scratch on concrete/slate
    this.sweptNoise(t + 0.55, 0.24, 'bandpass', 2800, 4100, 6.5, 0.16, this.whiteNoise, 0.22);
    this.sweptNoise(t + 0.84, 0.18, 'bandpass', 3400, 2300, 5.5, 0.12, this.whiteNoise, 0.18);
  }

  public playGameOver(): void {
    const ctx = this.readyContext();
    if (!ctx || !this.sfxBus) return;
    const t = ctx.currentTime;

    // Haunting descending minor piano/synth progression over deep D-minor pad
    this.playSwellDrone(t, 3.6, 'triangle', 73.42, 420, 0.2); // D2
    this.playSwellDrone(t, 3.6, 'sine', 110.0, 520, 0.14); // A2

    const descent = [
      { f: 587.33, dt: 0.12, d: 1.1 }, // D5
      { f: 523.25, dt: 0.68, d: 1.1 }, // C5
      { f: 466.16, dt: 1.24, d: 1.2 }, // Bb4
      { f: 440.0, dt: 1.82, d: 1.8 }, // A4
      { f: 293.66, dt: 2.35, d: 2.0 }, // D4
    ];
    for (const n of descent) {
      this.playBellNote(t + n.dt, n.f, n.d, 0.18);
      this.playFilteredNote(t + n.dt, n.d, 'triangle', n.f * 0.5, 850, 0.12, 0.45);
    }
  }

  public setAmbientEnabled(enabled: boolean): void {
    this.ambientEnabled = enabled;
    if (!this.ctx) return;

    if (enabled) {
      if (!this.ambientGain) {
        this.startAmbientNodes();
      } else {
        const now = this.ctx.currentTime;
        this.ambientGain.gain.cancelScheduledValues(now);
        this.ambientGain.gain.setTargetAtTime(1.0, now, 0.35);
      }
    } else if (this.ambientGain) {
      this.stopAmbientNodes();
    }
  }

  public dispose(): void {
    this.stopAmbientNodes();
    if (this.ctx) {
      this.ctx.close().catch(() => {});
      this.ctx = null;
    }
    this.sfxBus = null;
    this.compressor = null;
    this.masterGain = null;
    this.reverbNode = null;
    this.reverbSend = null;
    this.reverbLow = null;
    this.reverbMed = null;
    this.reverbHigh = null;
  }

  private stopAmbientNodes(): void {
    for (const node of this.ambientNodes) {
      try {
        if ('stop' in node && typeof (node as OscillatorNode).stop === 'function') {
          (node as OscillatorNode).stop();
        }
        node.disconnect();
      } catch {
        // Already stopped
      }
    }
    this.ambientNodes = [];
    if (this.ambientGain) {
      try {
        this.ambientGain.disconnect();
      } catch {
        // Ignore
      }
      this.ambientGain = null;
    }
  }

  // ============================================================================
  // Private Synthesis Helpers
  // ============================================================================

  private ensureContext(): AudioContext | null {
    if (this.ctx) return this.ctx;
    const Ctor = getAudioContextConstructor();
    if (!Ctor) return null;

    try {
      const ctx = new Ctor();
      this.ctx = ctx;

      this.sfxBus = ctx.createGain();
      this.sfxBus.gain.value = 1.0;

      this.compressor = ctx.createDynamicsCompressor();
      this.compressor.threshold.value = -14;
      this.compressor.knee.value = 18;
      this.compressor.ratio.value = 6;
      this.compressor.attack.value = 0.003;
      this.compressor.release.value = 0.16;

      this.masterGain = ctx.createGain();
      this.masterGain.gain.value = this.volume;

      this.sfxBus.connect(this.compressor);
      this.compressor.connect(this.masterGain);
      this.masterGain.connect(ctx.destination);

      // Procedural dark concrete bunker reverb + 3 fixed shared send sub-busses (zero per-shot GainNode leaks!)
      this.reverbSend = ctx.createGain();
      this.reverbSend.gain.value = 0.34;
      this.reverbNode = ctx.createConvolver();
      this.reverbNode.buffer = this.buildBunkerImpulse(ctx, 1.15);
      this.reverbSend.connect(this.reverbNode);
      this.reverbNode.connect(this.compressor);

      this.reverbLow = ctx.createGain();
      this.reverbLow.gain.value = 0.14;
      this.reverbLow.connect(this.reverbSend);

      this.reverbMed = ctx.createGain();
      this.reverbMed.gain.value = 0.28;
      this.reverbMed.connect(this.reverbSend);

      this.reverbHigh = ctx.createGain();
      this.reverbHigh.gain.value = 0.52;
      this.reverbHigh.connect(this.reverbSend);

      // Reusable noise buffers
      this.whiteNoise = this.buildWhiteNoise(ctx, 2.0);
      this.pinkNoise = this.buildPinkNoise(ctx, 2.0);
      this.crackNoise = this.buildCrackNoise(ctx, 0.5);

      this.softClipCurve = this.buildDistortionCurve(14);
      this.hardClipCurve = this.buildDistortionCurve(45);

      return ctx;
    } catch {
      this.ctx = null;
      return null;
    }
  }

  private readyContext(): AudioContext | null {
    const ctx = this.ensureContext();
    if (!ctx) return null;
    if (ctx.state === 'suspended') {
      ctx.resume().catch(() => {});
    }
    return ctx;
  }

  private startAmbientNodes(): void {
    if (!this.ctx || !this.compressor || !this.pinkNoise) return;
    if (this.ambientGain) return;

    const ctx = this.ctx;
    const now = ctx.currentTime;
    const ambMaster = ctx.createGain();
    ambMaster.gain.setValueAtTime(0.0001, now);
    ambMaster.gain.setTargetAtTime(1.0, now, 0.45);
    ambMaster.connect(this.compressor);
    this.ambientGain = ambMaster;

    // Subtle beating bunker sub-drone (46Hz & 46.7Hz)
    const oscA = ctx.createOscillator();
    oscA.type = 'sine';
    oscA.frequency.value = 46;
    const oscB = ctx.createOscillator();
    oscB.type = 'triangle';
    oscB.frequency.value = 46.7;

    const droneLp = ctx.createBiquadFilter();
    droneLp.type = 'lowpass';
    droneLp.frequency.value = 115;

    const droneGain = ctx.createGain();
    droneGain.gain.value = 0.042;

    oscA.connect(droneLp);
    oscB.connect(droneLp);
    droneLp.connect(droneGain);
    droneGain.connect(ambMaster);

    // Distant eerie hollow air-vent wind
    const windSrc = ctx.createBufferSource();
    windSrc.buffer = this.pinkNoise;
    windSrc.loop = true;

    const windBp = ctx.createBiquadFilter();
    windBp.type = 'bandpass';
    windBp.frequency.value = 165;
    windBp.Q.value = 2.4;

    const windLfo = ctx.createOscillator();
    const windLfoGain = ctx.createGain();
    windLfo.frequency.value = 0.08;
    windLfoGain.gain.value = 55;
    windLfo.connect(windLfoGain);
    windLfoGain.connect(windBp.frequency);

    const windGain = ctx.createGain();
    windGain.gain.value = 0.032;

    windSrc.connect(windBp);
    windBp.connect(windGain);
    windGain.connect(ambMaster);

    oscA.start(now);
    oscB.start(now);
    windSrc.start(now);
    windLfo.start(now);

    this.ambientNodes = [oscA, oscB, droneLp, droneGain, windSrc, windBp, windLfo, windLfoGain, windGain];
  }

  private connectToBus(node: AudioNode, reverbAmount = 0): void {
    if (!this.sfxBus) return;
    node.connect(this.sfxBus);
    if (reverbAmount > 0) {
      const bus =
        reverbAmount >= 0.4 ? this.reverbHigh : reverbAmount >= 0.2 ? this.reverbMed : this.reverbLow;
      if (bus) {
        node.connect(bus);
      }
    }
  }

  private createShaper(hard: boolean): WaveShaperNode {
    const shaper = this.ctx!.createWaveShaper();
    shaper.curve = hard ? this.hardClipCurve : this.softClipCurve;
    shaper.oversample = '2x';
    return shaper;
  }

  private playRayGunBlast(t: number, jitter: number, upgraded: boolean): void {
    const ctx = this.ctx!;
    const dur = 0.29;

    // Resonant plasma downward sweep
    const osc = ctx.createOscillator();
    osc.type = 'sawtooth';
    const startFreq = (upgraded ? 1560 : 1340) * jitter;
    osc.frequency.setValueAtTime(startFreq, t);
    osc.frequency.exponentialRampToValueAtTime(190, t + dur);

    // Alien shimmer warble
    const lfo = ctx.createOscillator();
    const lfoGain = ctx.createGain();
    lfo.frequency.value = upgraded ? 62 : 48;
    lfoGain.gain.value = 95;
    lfo.connect(lfoGain);
    lfoGain.connect(osc.frequency);

    const filter = ctx.createBiquadFilter();
    filter.type = 'bandpass';
    filter.Q.value = 6.5;
    filter.frequency.setValueAtTime(2800 * jitter, t);
    filter.frequency.exponentialRampToValueAtTime(340, t + dur);

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.0001, t);
    gain.gain.linearRampToValueAtTime(0.46, t + 0.008);
    gain.gain.exponentialRampToValueAtTime(0.0001, t + dur);

    osc.connect(filter);
    filter.connect(gain);
    this.connectToBus(gain, 0.25);

    osc.start(t);
    lfo.start(t);
    osc.stop(t + dur + 0.02);
    lfo.stop(t + dur + 0.02);

    // Sub-zap body + laser onset transient
    this.toneSweep(t, 0.16, 'sine', 620 * jitter, 110, 0.34, false, 0.16);
    this.noiseBurst(t, 0.035, 'highpass', 3200, 1.5, 0.24, this.crackNoise, 0.1);
  }

  private playPackAPunchChirp(t: number, intensity = 1.0): void {
    const ctx = this.ctx!;
    // Iconic metallic harmonic laser-pew chirp layered over Pack-a-Punched gunfire
    const dur = 0.145;

    const osc1 = ctx.createOscillator();
    const osc2 = ctx.createOscillator();
    osc1.type = 'triangle';
    osc2.type = 'sine';
    osc1.frequency.setValueAtTime(2680, t);
    osc1.frequency.exponentialRampToValueAtTime(760, t + dur);
    osc2.frequency.setValueAtTime(4020, t);
    osc2.frequency.exponentialRampToValueAtTime(1140, t + dur);

    const bp = ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.Q.value = 5.0;
    bp.frequency.setValueAtTime(3200, t);
    bp.frequency.exponentialRampToValueAtTime(980, t + dur);

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.0001, t);
    gain.gain.linearRampToValueAtTime(0.24 * intensity, t + 0.006);
    gain.gain.exponentialRampToValueAtTime(0.0001, t + dur);

    osc1.connect(bp);
    osc2.connect(bp);
    bp.connect(gain);
    this.connectToBus(gain, 0.2);

    osc1.start(t);
    osc2.start(t);
    osc1.stop(t + dur + 0.02);
    osc2.stop(t + dur + 0.02);

    // Subtle metallic harmonic echo chirp
    this.toneSweep(t + 0.04, 0.1, 'sine', 1950, 680, 0.09 * intensity, false, 0.18);
  }

  private toneSweep(
    startTime: number,
    duration: number,
    type: OscillatorType,
    startFreq: number,
    endFreq: number,
    peakGain: number,
    saturate: boolean,
    reverbSend: number
  ): void {
    const ctx = this.ctx!;
    const osc = ctx.createOscillator();
    osc.type = type;
    osc.frequency.setValueAtTime(Math.max(15, startFreq), startTime);
    osc.frequency.exponentialRampToValueAtTime(Math.max(15, endFreq), startTime + duration);

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.0001, startTime);
    gain.gain.linearRampToValueAtTime(peakGain, startTime + Math.min(0.006, duration * 0.15));
    gain.gain.exponentialRampToValueAtTime(0.0001, startTime + duration);

    if (saturate) {
      const shaper = this.createShaper(false);
      osc.connect(shaper);
      shaper.connect(gain);
    } else {
      osc.connect(gain);
    }

    this.connectToBus(gain, reverbSend);
    osc.start(startTime);
    osc.stop(startTime + duration + 0.02);
  }

  private noiseBurst(
    startTime: number,
    duration: number,
    filterType: BiquadFilterType,
    freq: number,
    q: number,
    peakGain: number,
    buffer: AudioBuffer | null,
    reverbSend: number
  ): void {
    const ctx = this.ctx!;
    if (!buffer) return;

    const src = ctx.createBufferSource();
    src.buffer = buffer;
    const maxOffset = Math.max(0, buffer.duration - duration - 0.02);
    const offset = maxOffset > 0 ? Math.random() * maxOffset : 0;

    const filter = ctx.createBiquadFilter();
    filter.type = filterType;
    filter.frequency.setValueAtTime(freq, startTime);
    filter.Q.value = q;

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.0001, startTime);
    gain.gain.linearRampToValueAtTime(peakGain, startTime + Math.min(0.005, duration * 0.2));
    gain.gain.exponentialRampToValueAtTime(0.0001, startTime + duration);

    src.connect(filter);
    filter.connect(gain);
    this.connectToBus(gain, reverbSend);

    src.start(startTime, offset, duration + 0.02);
  }

  private sweptNoise(
    startTime: number,
    duration: number,
    filterType: BiquadFilterType,
    startFreq: number,
    endFreq: number,
    q: number,
    peakGain: number,
    buffer: AudioBuffer | null,
    reverbSend: number
  ): void {
    const ctx = this.ctx!;
    if (!buffer) return;

    const src = ctx.createBufferSource();
    src.buffer = buffer;
    const maxOffset = Math.max(0, buffer.duration - duration - 0.02);
    const offset = maxOffset > 0 ? Math.random() * maxOffset : 0;

    const filter = ctx.createBiquadFilter();
    filter.type = filterType;
    filter.Q.value = q;
    filter.frequency.setValueAtTime(Math.max(40, startFreq), startTime);
    filter.frequency.exponentialRampToValueAtTime(Math.max(40, endFreq), startTime + duration);

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.0001, startTime);
    gain.gain.linearRampToValueAtTime(peakGain, startTime + Math.min(0.012, duration * 0.15));
    gain.gain.exponentialRampToValueAtTime(0.0001, startTime + duration);

    src.connect(filter);
    filter.connect(gain);
    this.connectToBus(gain, reverbSend);

    src.start(startTime, offset, duration + 0.02);
  }

  private playFilteredNote(
    startTime: number,
    duration: number,
    type: OscillatorType,
    freq: number,
    cutoff: number,
    peakGain: number,
    reverbSend: number
  ): void {
    const ctx = this.ctx!;
    const osc = ctx.createOscillator();
    osc.type = type;
    osc.frequency.setValueAtTime(freq, startTime);

    const lp = ctx.createBiquadFilter();
    lp.type = 'lowpass';
    lp.frequency.setValueAtTime(cutoff, startTime);
    lp.frequency.exponentialRampToValueAtTime(Math.max(240, cutoff * 0.45), startTime + duration);

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.0001, startTime);
    gain.gain.linearRampToValueAtTime(peakGain, startTime + 0.014);
    gain.gain.exponentialRampToValueAtTime(0.0001, startTime + duration);

    osc.connect(lp);
    lp.connect(gain);
    this.connectToBus(gain, reverbSend);

    osc.start(startTime);
    osc.stop(startTime + duration + 0.02);
  }

  private playTwangNote(startTime: number, freq: number, duration: number, peakGain: number): void {
    const ctx = this.ctx!;
    const osc = ctx.createOscillator();
    osc.type = 'sawtooth';
    osc.frequency.setValueAtTime(freq * 0.96, startTime);
    osc.frequency.exponentialRampToValueAtTime(freq, startTime + 0.035);

    const bp = ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.Q.value = 3.2;
    bp.frequency.setValueAtTime(freq * 2.8, startTime);
    bp.frequency.exponentialRampToValueAtTime(freq * 1.4, startTime + duration);

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.0001, startTime);
    gain.gain.linearRampToValueAtTime(peakGain, startTime + 0.006);
    gain.gain.exponentialRampToValueAtTime(0.0001, startTime + duration);

    osc.connect(bp);
    bp.connect(gain);
    this.connectToBus(gain, 0.14);

    osc.start(startTime);
    osc.stop(startTime + duration + 0.02);
  }

  private playBellNote(startTime: number, freq: number, duration: number, peakGain: number): void {
    const ctx = this.ctx!;
    const osc1 = ctx.createOscillator();
    const osc2 = ctx.createOscillator();
    osc1.type = 'sine';
    osc2.type = 'triangle';
    osc1.frequency.setValueAtTime(freq, startTime);
    osc2.frequency.setValueAtTime(freq * 2.756, startTime); // Metallic bell partial

    const g1 = ctx.createGain();
    g1.gain.setValueAtTime(0.0001, startTime);
    g1.gain.linearRampToValueAtTime(peakGain, startTime + 0.008);
    g1.gain.exponentialRampToValueAtTime(0.0001, startTime + duration);

    const g2 = ctx.createGain();
    g2.gain.setValueAtTime(0.0001, startTime);
    g2.gain.linearRampToValueAtTime(peakGain * 0.25, startTime + 0.005);
    g2.gain.exponentialRampToValueAtTime(0.0001, startTime + duration * 0.45);

    osc1.connect(g1);
    osc2.connect(g2);
    this.connectToBus(g1, 0.34);
    this.connectToBus(g2, 0.26);

    osc1.start(startTime);
    osc2.start(startTime);
    osc1.stop(startTime + duration + 0.02);
    osc2.stop(startTime + duration + 0.02);
  }

  private playSwellDrone(
    startTime: number,
    duration: number,
    type: OscillatorType,
    freq: number,
    cutoff: number,
    peakGain: number
  ): void {
    const ctx = this.ctx!;
    const osc = ctx.createOscillator();
    osc.type = type;
    osc.frequency.setValueAtTime(freq, startTime);

    const lp = ctx.createBiquadFilter();
    lp.type = 'lowpass';
    lp.frequency.setValueAtTime(cutoff * 0.45, startTime);
    lp.frequency.linearRampToValueAtTime(cutoff, startTime + duration * 0.32);
    lp.frequency.exponentialRampToValueAtTime(Math.max(120, cutoff * 0.25), startTime + duration);

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.0001, startTime);
    gain.gain.linearRampToValueAtTime(peakGain, startTime + duration * 0.26);
    gain.gain.exponentialRampToValueAtTime(0.0001, startTime + duration);

    osc.connect(lp);
    lp.connect(gain);
    this.connectToBus(gain, 0.5);

    osc.start(startTime);
    osc.stop(startTime + duration + 0.04);
  }

  private buildWhiteNoise(ctx: AudioContext, seconds: number): AudioBuffer {
    const len = Math.floor(ctx.sampleRate * seconds);
    const buf = ctx.createBuffer(1, len, ctx.sampleRate);
    const data = buf.getChannelData(0);
    for (let i = 0; i < len; i++) {
      data[i] = Math.random() * 2 - 1;
    }
    return buf;
  }

  private buildPinkNoise(ctx: AudioContext, seconds: number): AudioBuffer {
    const len = Math.floor(ctx.sampleRate * seconds);
    const buf = ctx.createBuffer(1, len, ctx.sampleRate);
    const data = buf.getChannelData(0);
    let b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0;
    for (let i = 0; i < len; i++) {
      const white = Math.random() * 2 - 1;
      b0 = 0.99886 * b0 + white * 0.0555179;
      b1 = 0.99332 * b1 + white * 0.0750759;
      b2 = 0.96900 * b2 + white * 0.1538520;
      b3 = 0.86650 * b3 + white * 0.3104856;
      b4 = 0.55000 * b4 + white * 0.5329522;
      b5 = -0.7616 * b5 - white * 0.0168980;
      data[i] = (b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362) * 0.11;
      b6 = white * 0.115926;
    }
    return buf;
  }

  private buildCrackNoise(ctx: AudioContext, seconds: number): AudioBuffer {
    const len = Math.floor(ctx.sampleRate * seconds);
    const buf = ctx.createBuffer(1, len, ctx.sampleRate);
    const data = buf.getChannelData(0);
    for (let i = 0; i < len; i++) {
      const r = Math.random() * 2 - 1;
      // Sharper high-crest transients for gunshots and wood splinters
      data[i] = Math.sign(r) * Math.pow(Math.abs(r), 0.6);
    }
    return buf;
  }

  private buildBunkerImpulse(ctx: AudioContext, seconds: number): AudioBuffer {
    const len = Math.floor(ctx.sampleRate * seconds);
    const buf = ctx.createBuffer(2, len, ctx.sampleRate);
    for (let ch = 0; ch < 2; ch++) {
      const data = buf.getChannelData(ch);
      let lp = 0;
      for (let i = 0; i < len; i++) {
        const t = i / len;
        const decay = Math.pow(1 - t, 2.75);
        const white = Math.random() * 2 - 1;
        // Dark concrete coloration via simple 1-pole lowpass
        lp = lp * 0.72 + white * 0.28;
        data[i] = lp * decay;
      }
    }
    return buf;
  }

  private buildDistortionCurve(amount: number): Float32Array<ArrayBuffer> {
    const n = 256;
    const curve = new Float32Array(new ArrayBuffer(n * 4));
    for (let i = 0; i < n; i++) {
      const x = (i * 2) / n - 1;
      curve[i] = ((3 + amount) * x * 20 * (Math.PI / 180)) / (Math.PI + amount * Math.abs(x));
    }
    return curve;
  }
}
