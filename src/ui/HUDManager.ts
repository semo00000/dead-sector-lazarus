import type {
  ActivePowerUp,
  AnnouncementEvent,
  DifficultyMode,
  GamePhase,
  GameSettings,
  GameStats,
  HUDState,
  MinimapSnapshot,
  PerkId,
  PowerUpType,
  ZoneId,
} from '../types';

export interface HUDCallbacks {
  onDeploy(difficulty: DifficultyMode): void;
  onDeployAI?(difficulty: DifficultyMode): void;
  onResume(): void;
  onRestart(): void;
  onReturnTitle(): void;
  onSettingsChange(partial: Partial<GameSettings>): void;
}

interface MinimapZoneRect {
  id: ZoneId;
  short: string;
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
}

const MINIMAP_ZONES: MinimapZoneRect[] = [
  { id: 'courtyard', short: 'SPAWN', minX: -12, maxX: 12, minZ: 2, maxZ: 22 },
  { id: 'armory', short: 'ARMORY', minX: -26, maxX: -12, minZ: -10, maxZ: 18 },
  { id: 'corridor', short: 'CORRIDOR', minX: 12, maxX: 26, minZ: -10, maxZ: 18 },
  { id: 'generator', short: 'POWER', minX: -12, maxX: 12, minZ: -24, maxZ: 2 },
];

const MINIMAP_BOUNDS = {
  minX: -28,
  maxX: 28,
  minZ: -26,
  maxZ: 24,
};

interface PerkMeta {
  id: PerkId;
  name: string;
  short: string;
  color: string;
  svg: string;
}

const PERK_META: PerkMeta[] = [
  {
    id: 'juggernog',
    name: 'Juggernog (250 Max HP)',
    short: 'JUG',
    color: '#dc2626',
    svg: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="square">
      <path d="M12 2L4 5.5V11.5C4 16.5 7.4 20.6 12 22C16.6 20.6 20 16.5 20 11.5V5.5L12 2Z" fill="rgba(220,38,38,0.28)" stroke="#fca5a5"/>
      <path d="M12 7V15M8 11H16" stroke="#fef2f2" stroke-width="2.6"/>
    </svg>`,
  },
  {
    id: 'speed_cola',
    name: 'Speed Cola (2x Reload & Repair)',
    short: 'SPD',
    color: '#16a34a',
    svg: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
      <rect x="4" y="6" width="8" height="12" rx="1" fill="rgba(22,163,74,0.28)" stroke="#86efac"/>
      <path d="M14 8L18 12L14 16M18 8L22 12L18 16" stroke="#dcfce7" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
    </svg>`,
  },
  {
    id: 'double_tap',
    name: 'Double Tap II (+33% ROF & 2x Bullets)',
    short: 'DT2',
    color: '#d97706',
    svg: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8">
      <path d="M7 19V9C7 6.5 8.5 4 9.5 4C10.5 4 12 6.5 12 9V19H7Z" fill="rgba(245,158,11,0.3)" stroke="#fde68a"/>
      <path d="M13 19V9C13 6.5 14.5 4 15.5 4C16.5 4 18 6.5 18 9V19H13Z" fill="rgba(245,158,11,0.3)" stroke="#fde68a"/>
      <line x1="6" y1="15" x2="19" y2="15" stroke="#fef3c7" stroke-width="1.6"/>
    </svg>`,
  },
  {
    id: 'quick_revive',
    name: 'Quick Revive (Auto Self-Revive)',
    short: 'QR',
    color: '#0284c7',
    svg: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
      <circle cx="12" cy="12" r="9" fill="rgba(56,189,248,0.24)" stroke="#7dd3fc"/>
      <path d="M6 12H9.2L11 8.5L13 15.5L14.8 12H18" stroke="#f0f9ff" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
    </svg>`,
  },
  {
    id: 'stamin_up',
    name: 'Stamin-Up (+18% Speed & 2x Stamina)',
    short: 'STM',
    color: '#ca8a04',
    svg: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
      <path d="M13.5 2L5 13.5H11.5L10.5 22L19 10.5H12.5L13.5 2Z" fill="rgba(234,179,8,0.32)" stroke="#fef08a" stroke-linejoin="round"/>
    </svg>`,
  },
];

const TIMED_POWERUPS: Array<{ type: PowerUpType; label: string; svg: string }> = [
  {
    type: 'insta_kill',
    label: 'INSTA-KILL',
    svg: `<svg class="ds-powerup-icon" viewBox="0 0 24 24" fill="none">
      <path d="M12 3C7.6 3 4 6.2 4 10.4C4 12.9 5.3 15 7.2 16.2V19.5C7.2 20.3 7.9 21 8.7 21H15.3C16.1 21 16.8 20.3 16.8 19.5V16.2C18.7 15 20 12.9 20 10.4C20 6.2 16.4 3 12 3Z" fill="rgba(239,68,68,0.24)" stroke="#fca5a5" stroke-width="1.8"/>
      <circle cx="9.2" cy="11" r="1.7" fill="#fef2f2"/>
      <circle cx="14.8" cy="11" r="1.7" fill="#fef2f2"/>
      <path d="M10 17.5V20.5M12 17.5V20.5M14 17.5V20.5" stroke="#fca5a5" stroke-width="1.5"/>
    </svg>`,
  },
  {
    type: 'double_points',
    label: 'DOUBLE PTS',
    svg: `<svg class="ds-powerup-icon" viewBox="0 0 24 24" fill="none">
      <rect x="2.5" y="4" width="19" height="16" fill="rgba(217,164,65,0.24)" stroke="#f2c66d" stroke-width="1.8"/>
      <text x="12" y="15.5" text-anchor="middle" fill="#fef3c7" font-size="11" font-weight="900" font-family="monospace">2X</text>
    </svg>`,
  },
  {
    type: 'fire_sale',
    label: 'FIRE SALE',
    svg: `<svg class="ds-powerup-icon" viewBox="0 0 24 24" fill="none">
      <path d="M3 11.5V4H10.5L20.5 14L13 21.5L3 11.5Z" fill="rgba(34,197,94,0.24)" stroke="#86efac" stroke-width="1.8"/>
      <circle cx="7.5" cy="8.5" r="1.5" fill="#dcfce7"/>
    </svg>`,
  },
];

const GRENADE_SVG = `<svg class="ds-grenade-icon" viewBox="0 0 20 22" fill="none" stroke="currentColor" stroke-width="1.5">
  <path d="M8 2H13L15 5" stroke-linecap="round"/>
  <rect x="7" y="4" width="5" height="3" fill="currentColor"/>
  <ellipse cx="9.5" cy="13.5" rx="6" ry="6.8" fill="currentColor" fill-opacity="0.28"/>
  <path d="M4.2 11.5H14.8M4.2 15.5H14.8M9.5 7V20" stroke-width="1.2"/>
</svg>`;

const KEYBINDS_HTML = `
  <div class="ds-keybind-item"><span>Move</span><span class="ds-kbd">W A S D</span></div>
  <div class="ds-keybind-item"><span>Sprint / Crouch / Jump</span><span class="ds-kbd">SHIFT / C / SPACE</span></div>
  <div class="ds-keybind-item"><span>Fire / Aim Down Sights</span><span class="ds-kbd">LMB / RMB</span></div>
  <div class="ds-keybind-item"><span>Reload / Melee Knife</span><span class="ds-kbd">R / V</span></div>
  <div class="ds-keybind-item"><span>Frag Grenade (Hold to Cook)</span><span class="ds-kbd">G</span></div>
  <div class="ds-keybind-item"><span>Interact / Rebuild Barrier</span><span class="ds-kbd">F or E</span></div>
  <div class="ds-keybind-item"><span>Switch Weapon</span><span class="ds-kbd">1 / 2 / SCROLL</span></div>
  <div class="ds-keybind-item"><span>Toggle Minimap / Pause</span><span class="ds-kbd">M / P or ESC</span></div>
  <div class="ds-keybind-item"><span>Fallback Look (No Lock)</span><span class="ds-kbd">DRAG / ARROWS</span></div>
`;

function formatTime(totalSeconds: number): string {
  const s = Math.max(0, Math.floor(totalSeconds));
  const mins = Math.floor(s / 60);
  const secs = s % 60;
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

function nowMs(): number {
  return typeof performance !== 'undefined' ? performance.now() : Date.now();
}

export class HUDManager {
  private root: HTMLElement;
  private container: HTMLElement;
  private callbacks: HUDCallbacks;

  private selectedDifficulty: DifficultyMode = 'classic';
  private cleanups: Array<() => void> = [];
  private popupTimers = new Set<number>();

  // Screens
  private screenTitle!: HTMLElement;
  private screenHud!: HTMLElement;
  private screenPause!: HTMLElement;
  private screenGameover!: HTMLElement;
  private manualModal!: HTMLElement;

  // FX layer
  private fxBlood!: HTMLElement;
  private fxDamageArc!: HTMLElement;
  private fxNuke!: HTMLElement;
  private fxRoundFlash!: HTMLElement;

  // Title controls
  private diffClassicBtn!: HTMLButtonElement;
  private diffHardcoreBtn!: HTMLButtonElement;
  private titleSensSlider!: HTMLInputElement;
  private titleSensVal!: HTMLElement;
  private titleVolSlider!: HTMLInputElement;
  private titleVolVal!: HTMLElement;

  // Pause controls
  private pauseSensSlider!: HTMLInputElement;
  private pauseSensVal!: HTMLElement;
  private pauseFovSlider!: HTMLInputElement;
  private pauseFovVal!: HTMLElement;
  private pauseVolSlider!: HTMLInputElement;
  private pauseVolVal!: HTMLElement;
  private pauseInvertCheck!: HTMLInputElement;
  private pauseMinimapCheck!: HTMLInputElement;

  // Top-left HUD
  private zoneNameEl!: HTMLElement;
  private powerPillEl!: HTMLElement;
  private powerLabelEl!: HTMLElement;
  private fpsEl!: HTMLElement;
  private minimapFrameEl!: HTMLElement;
  private minimapCanvas!: HTMLCanvasElement;
  private minimapCtx: CanvasRenderingContext2D | null = null;

  // Top-center HUD
  private pointerPillEl!: HTMLElement;
  private powerupEls = new Map<
    PowerUpType,
    { root: HTMLElement; fill: HTMLElement; sec: HTMLElement }
  >();
  private announceEl!: HTMLElement;
  private announceTitleEl!: HTMLElement;
  private announceSubEl!: HTMLElement;
  private activeAnnouncement: { ev: AnnouncementEvent; endsAt: number } | null = null;
  private announcementQueue: AnnouncementEvent[] = [];

  // Center HUD
  private crosshairEl!: HTMLElement;
  private chTop!: HTMLElement;
  private chBottom!: HTMLElement;
  private chLeft!: HTMLElement;
  private chRight!: HTMLElement;
  private hitmarkerEl!: HTMLElement;
  private cookEl!: HTMLElement;
  private cookRing!: SVGCircleElement;
  private promptEl!: HTMLElement;
  private promptKeyEl!: HTMLElement;
  private promptLabelEl!: HTMLElement;
  private promptCostEl!: HTMLElement;
  private promptSubEl!: HTMLElement;
  private promptHoldWrap!: HTMLElement;
  private promptHoldFill!: HTMLElement;
  private downedPanelEl!: HTMLElement;
  private downedFillEl!: HTMLElement;

  // Bottom-left HUD
  private perkEls = new Map<PerkId, HTMLElement>();
  private roundDisplayEl!: HTMLElement;
  private roundTallySvg!: SVGSVGElement;
  private roundTallyStrokes: SVGPathElement[] = [];
  private roundNumEl!: HTMLElement;
  private hellhoundBadgeEl!: HTMLElement;
  private zombiesLeftValEl!: HTMLElement;

  // Bottom-center HUD
  private hpValEl!: HTMLElement;
  private hpFillEl!: HTMLElement;
  private staminaWrapEl!: HTMLElement;
  private staminaFillEl!: HTMLElement;

  // Bottom-right HUD
  private pointsValEl!: HTMLElement;
  private pointPopupsEl!: HTMLElement;
  private weaponPanelEl!: HTMLElement;
  private slotEls: HTMLElement[] = [];
  private papBadgeEl!: HTMLElement;
  private weaponNameEl!: HTMLElement;
  private ammoMagEl!: HTMLElement;
  private ammoReserveEl!: HTMLElement;
  private reloadCueEl!: HTMLElement;
  private reloadWrapEl!: HTMLElement;
  private reloadFillEl!: HTMLElement;
  private grenadeEls: SVGElement[] = [];

  // Game Over debrief cells
  private goSurvivedEl!: HTMLElement;
  private statEls: Record<string, HTMLElement> = {};

  // Dirty-checking cache for zero-waste 60fps updates
  private prevPhase: GamePhase | null = null;
  private prevRound = -1;
  private prevHellhound = false;
  private prevZombiesLeft = -1;
  private prevPoints = -1;
  private prevZone = '';
  private prevPowerOn: boolean | null = null;
  private prevFps = -1;
  private prevPointerLocked: boolean | null = null;
  private prevWeaponKey = '';
  private prevAmmoKey = '';
  private prevSlotsKey = '';
  private prevPerksKey = '';
  private prevGrenadesKey = '';
  private prevHpKey = '';
  private prevPromptKey = '';
  private prevStatsKey = '';
  private prevMinimapVisible: boolean | null = null;
  private prevSettingsKey = '';
  private lastMinimapDraw = 0;

  constructor(root: HTMLElement, callbacks: HUDCallbacks) {
    this.root = root;
    this.callbacks = callbacks;

    this.container = document.createElement('div');
    this.container.className = 'ds-root';
    this.container.innerHTML = this.buildMarkup();
    this.root.appendChild(this.container);

    this.cacheElements();
    this.setupMinimapCanvas();
    this.bindEvents();
  }

  public update(state: HUDState): void {
    const now = nowMs();

    // 1. Phase visibility switching
    if (state.phase !== this.prevPhase) {
      this.prevPhase = state.phase;
      this.screenTitle.classList.toggle('is-active', state.phase === 'title');
      this.screenHud.classList.toggle(
        'is-active',
        state.phase === 'playing' || state.phase === 'paused'
      );
      this.screenPause.classList.toggle('is-active', state.phase === 'paused');
      this.screenGameover.classList.toggle('is-active', state.phase === 'gameover');
      if (state.phase !== 'title') {
        this.manualModal.classList.remove('is-open');
      }
      if (state.phase === 'title' || state.phase === 'gameover') {
        this.resetScreenFX();
        this.activeAnnouncement = null;
        this.announcementQueue = [];
        this.announceEl.classList.remove('is-visible');
      }
    }

    // 2. Sync settings controls (avoid fighting active pointer drag)
    this.syncSettingsUI(state.settings);

    // 3. Game Over Debrief stats
    if (state.phase === 'gameover') {
      this.syncGameOverStats(state.stats);
      this.resetScreenFX();
      return;
    }

    if (state.phase === 'title') {
      return;
    }

    // 4. Full-screen combat FX
    const hpRatio = state.maxHp > 0 ? Math.max(0, Math.min(1, state.hp / state.maxHp)) : 0;
    const lowHpIntensity = hpRatio < 0.52 ? (0.52 - hpRatio) / 0.52 : 0;
    const bloodAlpha = Math.max(
      0,
      Math.min(0.95, Math.max(state.hurtFlash, lowHpIntensity * 0.85))
    );
    this.fxBlood.style.opacity = bloodAlpha > 0.005 ? bloodAlpha.toFixed(3) : '0';
    this.fxBlood.classList.toggle('is-critical', hpRatio > 0 && hpRatio <= 0.32);

    if (state.damageDirection !== null && state.hurtFlash > 0.03) {
      this.fxDamageArc.style.opacity = Math.min(1, state.hurtFlash * 1.15).toFixed(3);
      this.fxDamageArc.style.transform = `rotate(${state.damageDirection.toFixed(3)}rad)`;
    } else if (this.fxDamageArc.style.opacity !== '0') {
      this.fxDamageArc.style.opacity = '0';
    }

    this.fxNuke.style.opacity = state.nukeFlash > 0.005 ? state.nukeFlash.toFixed(3) : '0';
    this.fxRoundFlash.style.opacity =
      state.roundTransitionFlash > 0.005 ? state.roundTransitionFlash.toFixed(3) : '0';

    // 5. Top-left: Zone, Power, FPS, Minimap
    if (state.zoneName !== this.prevZone) {
      this.prevZone = state.zoneName;
      this.zoneNameEl.textContent = state.zoneName.toUpperCase();
    }
    if (state.powerOn !== this.prevPowerOn) {
      this.prevPowerOn = state.powerOn;
      this.powerPillEl.classList.toggle('is-online', state.powerOn);
      this.powerLabelEl.textContent = state.powerOn ? 'POWER: ONLINE' : 'POWER: OFF';
    }
    const fpsRounded = Math.round(state.fps);
    if (fpsRounded !== this.prevFps) {
      this.prevFps = fpsRounded;
      this.fpsEl.textContent = `${fpsRounded} FPS`;
    }
    if (state.settings.showMinimap !== this.prevMinimapVisible) {
      this.prevMinimapVisible = state.settings.showMinimap;
      this.minimapFrameEl.classList.toggle('is-hidden', !state.settings.showMinimap);
    }
    if (state.settings.showMinimap && now - this.lastMinimapDraw >= 32) {
      this.lastMinimapDraw = now;
      this.drawMinimap(state.minimap);
    }

    // 6. Top-center: Pointer-lock pill, Power-ups, Announcement
    const showPointerPill = !state.pointerLocked && state.phase === 'playing';
    if (showPointerPill !== this.prevPointerLocked) {
      this.prevPointerLocked = showPointerPill;
      this.pointerPillEl.classList.toggle('is-visible', showPointerPill);
    }
    this.syncPowerUps(state.activePowerUps);
    this.tickAnnouncements(now);

    // 7. Center: Crosshair, Hitmarker, Grenade Cook, Prompt, Downed Bar
    this.crosshairEl.style.opacity = state.isAds || state.isDowned ? '0' : '1';
    const spreadPx = Math.max(5, Math.min(72, state.crosshairSpread));
    const s = spreadPx.toFixed(1);
    this.chTop.style.transform = `translateY(-${s}px)`;
    this.chBottom.style.transform = `translateY(${s}px)`;
    this.chLeft.style.transform = `translateX(-${s}px)`;
    this.chRight.style.transform = `translateX(${s}px)`;

    if (state.hitmarkerAlpha > 0.01 && state.hitmarkerType !== 'none') {
      this.hitmarkerEl.style.opacity = Math.min(1, state.hitmarkerAlpha).toFixed(3);
      this.hitmarkerEl.classList.toggle('is-headshot', state.hitmarkerType === 'headshot');
      this.hitmarkerEl.classList.toggle('is-kill', state.hitmarkerType === 'kill');
    } else if (this.hitmarkerEl.style.opacity !== '0') {
      this.hitmarkerEl.style.opacity = '0';
      this.hitmarkerEl.classList.remove('is-headshot', 'is-kill');
    }

    this.cookEl.classList.toggle('is-cooking', state.cookingGrenade);
    this.cookEl.classList.toggle(
      'is-urgent',
      state.cookingGrenade && state.grenadeCookRatio >= 0.65
    );
    if (state.cookingGrenade) {
      const clamped = Math.max(0, Math.min(1, state.grenadeCookRatio));
      this.cookRing.style.strokeDashoffset = (188.5 * (1 - clamped)).toFixed(1);
    }

    this.syncPrompt(state.prompt);

    this.downedPanelEl.classList.toggle('is-visible', state.isDowned);
    if (state.isDowned) {
      const pct = Math.max(0, Math.min(100, state.reviveProgress * 100));
      this.downedFillEl.style.width = `${pct.toFixed(1)}%`;
    }

    // 8. Bottom-left: Perks & Iconic Blood-Chalk Round Display
    const perksKey = state.perks.join(',');
    if (perksKey !== this.prevPerksKey) {
      this.prevPerksKey = perksKey;
      const owned = new Set(state.perks);
      for (const [id, el] of this.perkEls) {
        el.classList.toggle('is-owned', owned.has(id));
      }
    }

    if (state.round !== this.prevRound) {
      this.prevRound = state.round;
      const useTally = state.round >= 1 && state.round <= 5;
      this.roundTallySvg.classList.toggle('is-hidden', !useTally);
      this.roundNumEl.classList.toggle('is-visible', !useTally);
      if (useTally) {
        for (let i = 0; i < this.roundTallyStrokes.length; i++) {
          this.roundTallyStrokes[i].classList.toggle('is-visible', i < state.round);
        }
      } else {
        this.roundNumEl.textContent = String(Math.max(1, state.round));
      }
    }
    this.roundDisplayEl.classList.toggle('is-flashing', state.roundTransitionFlash > 0.08);

    if (state.isHellhoundRound !== this.prevHellhound) {
      this.prevHellhound = state.isHellhoundRound;
      this.hellhoundBadgeEl.classList.toggle('is-visible', state.isHellhoundRound);
    }

    if (state.zombiesRemaining !== this.prevZombiesLeft) {
      this.prevZombiesLeft = state.zombiesRemaining;
      this.zombiesLeftValEl.textContent = String(Math.max(0, state.zombiesRemaining));
    }

    // 9. Bottom-center: Compact Health & Stamina Bars
    const hpRounded = Math.ceil(state.hp);
    const maxHpRounded = Math.round(state.maxHp);
    const hpKey = `${hpRounded}/${maxHpRounded}`;
    if (hpKey !== this.prevHpKey) {
      this.prevHpKey = hpKey;
      this.hpValEl.textContent = hpKey;
      this.hpFillEl.style.width = `${(hpRatio * 100).toFixed(1)}%`;
      this.hpFillEl.classList.toggle('is-jugg', maxHpRounded > 150 && hpRatio > 0.45);
      this.hpFillEl.classList.toggle('is-warn', hpRatio <= 0.45 && hpRatio > 0.25);
      this.hpFillEl.classList.toggle('is-danger', hpRatio <= 0.25);
    }

    const stamClamped = Math.max(0, Math.min(1, state.staminaRatio));
    this.staminaWrapEl.classList.toggle('is-visible', stamClamped < 0.99);
    this.staminaFillEl.style.width = `${(stamClamped * 100).toFixed(1)}%`;

    // 10. Bottom-right: Points, Weapon, Ammo & Grenades
    const pts = Math.floor(state.points);
    if (pts !== this.prevPoints) {
      this.prevPoints = pts;
      this.pointsValEl.textContent = pts.toLocaleString();
    }

    const weaponKey = `${state.weaponName}|${state.weaponUpgraded}`;
    if (weaponKey !== this.prevWeaponKey) {
      this.prevWeaponKey = weaponKey;
      this.weaponNameEl.textContent = state.weaponName;
      this.weaponPanelEl.classList.toggle('is-pap', state.weaponUpgraded);
      this.papBadgeEl.classList.toggle('is-visible', state.weaponUpgraded);
    }

    const slotsKey = state.weaponSlots
      .map((sl) => `${sl.name}:${sl.upgraded ? 1 : 0}:${sl.active ? 1 : 0}`)
      .join('|');
    if (slotsKey !== this.prevSlotsKey) {
      this.prevSlotsKey = slotsKey;
      for (let i = 0; i < this.slotEls.length; i++) {
        const chip = this.slotEls[i];
        const slot = state.weaponSlots[i];
        if (slot) {
          chip.classList.add('is-present');
          chip.classList.toggle('is-active', slot.active);
          chip.classList.toggle('is-pap', slot.upgraded);
          chip.textContent = `[${i + 1}] ${slot.name}`;
        } else {
          chip.classList.remove('is-present', 'is-active', 'is-pap');
          chip.textContent = '';
        }
      }
    }

    const ammoKey = `${state.ammoInMag}/${state.magSize}/${state.reserveAmmo}/${state.isReloading}`;
    if (ammoKey !== this.prevAmmoKey) {
      this.prevAmmoKey = ammoKey;
      this.ammoMagEl.textContent = String(state.ammoInMag);
      this.ammoReserveEl.textContent = String(state.reserveAmmo);
      const isLow =
        state.magSize > 0 && state.ammoInMag / state.magSize <= 0.25;
      this.ammoMagEl.classList.toggle('is-low', isLow);
      this.ammoReserveEl.classList.toggle('is-empty', state.reserveAmmo <= 0);
      const showReloadCue =
        !state.isReloading && isLow && state.reserveAmmo > 0;
      this.reloadCueEl.classList.toggle('is-visible', showReloadCue);
      this.reloadCueEl.textContent =
        state.ammoInMag === 0 ? '[R] RELOAD REQUIRED' : '[R] LOW AMMO';
    }

    this.reloadWrapEl.classList.toggle('is-active', state.isReloading);
    if (state.isReloading) {
      const pct = Math.max(0, Math.min(100, state.reloadProgress * 100));
      this.reloadFillEl.style.width = `${pct.toFixed(1)}%`;
    }

    const grenadesKey = `${state.grenades}:${state.cookingGrenade ? 1 : 0}`;
    if (grenadesKey !== this.prevGrenadesKey) {
      this.prevGrenadesKey = grenadesKey;
      for (let i = 0; i < this.grenadeEls.length; i++) {
        const icon = this.grenadeEls[i];
        icon.classList.toggle('is-available', i < state.grenades);
        icon.classList.toggle(
          'is-cooking',
          state.cookingGrenade && i === state.grenades - 1
        );
      }
    }
  }

  public pushPointEvent(amount: number, label?: string, isNegative?: boolean): void {
    const neg = Boolean(isNegative) || amount < 0;
    const absVal = Math.abs(Math.round(amount));
    if (absVal === 0 && !label) return;

    // Cap concurrent popups to keep DOM light during massive explosions/nukes
    while (this.pointPopupsEl.childElementCount >= 9) {
      const first = this.pointPopupsEl.firstElementChild;
      if (first) first.remove();
      else break;
    }

    const el = document.createElement('div');
    const isBonus =
      !neg &&
      Boolean(label) &&
      (label!.toUpperCase().includes('HEAD') || label!.toUpperCase().includes('MELEE') || absVal >= 100);
    el.className = `ds-point-popup${neg ? ' is-negative' : ''}${isBonus ? ' is-bonus' : ''}`;
    el.style.right = `${Math.floor(Math.random() * 18)}px`;
    el.style.bottom = `${4 + Math.floor(Math.random() * 12)}px`;

    const numSpan = document.createElement('span');
    numSpan.textContent = `${neg ? '-' : '+'}${absVal}`;
    el.appendChild(numSpan);

    if (label) {
      const tagSpan = document.createElement('span');
      tagSpan.className = 'ds-point-popup-tag';
      tagSpan.textContent = label;
      el.appendChild(tagSpan);
    }

    this.pointPopupsEl.appendChild(el);

    const timerId = window.setTimeout(() => {
      this.popupTimers.delete(timerId);
      el.remove();
    }, 1180);
    this.popupTimers.add(timerId);
  }

  public pushAnnouncement(ev: AnnouncementEvent): void {
    const durationMs = Math.max(900, (ev.duration || 2.8) * 1000);
    const now = nowMs();

    // If an identical title is already up, refresh its timer; otherwise display immediately
    // for critical alerts or queue cleanly if another banner just started.
    if (this.activeAnnouncement && now < this.activeAnnouncement.endsAt - 400) {
      if (this.activeAnnouncement.ev.title === ev.title) {
        this.activeAnnouncement.endsAt = now + durationMs;
        return;
      }
      if (this.announcementQueue.length < 3) {
        this.announcementQueue.push(ev);
        return;
      }
    }

    this.showAnnouncementNow(ev, now, durationMs);
  }

  public dispose(): void {
    for (const fn of this.cleanups) {
      fn();
    }
    this.cleanups = [];
    for (const id of this.popupTimers) {
      window.clearTimeout(id);
    }
    this.popupTimers.clear();
    this.container.remove();
  }

  // ============================================================================
  // DOM Construction & Wiring
  // ============================================================================

  private buildMarkup(): string {
    const perksHtml = PERK_META.map(
      (p) => `
      <div class="ds-perk-badge" data-perk="${p.id}" data-short="${p.short}" title="${p.name}" style="--perk-color:${p.color}">
        ${p.svg}
      </div>`
    ).join('');

    const powerupsHtml = TIMED_POWERUPS.map(
      (pu) => `
      <div class="ds-powerup-badge" data-type="${pu.type}">
        ${pu.svg}
        <div class="ds-powerup-meta">
          <span class="ds-powerup-title">${pu.label}</span>
          <div class="ds-powerup-timer-row">
            <div class="ds-powerup-bar-bg"><div class="ds-powerup-bar-fill"></div></div>
            <span class="ds-powerup-sec">30s</span>
          </div>
        </div>
      </div>`
    ).join('');

    const grenadesHtml = `${GRENADE_SVG}${GRENADE_SVG}${GRENADE_SVG}${GRENADE_SVG}`;

    return `
      <div class="ds-grain-overlay"></div>

      <!-- Full-screen FX Layer -->
      <div class="ds-fx-layer">
        <div id="fx-blood-vignette" class="ds-blood-vignette"></div>
        <div id="fx-damage-arc" class="ds-damage-arc-wrap">
          <svg class="ds-damage-arc-svg" viewBox="0 0 240 240" fill="none">
            <path d="M 78 34 A 96 96 0 0 1 162 34 L 152 49 A 78 78 0 0 0 88 49 Z" fill="rgba(220, 26, 26, 0.92)"/>
            <path d="M 111 22 L 120 10 L 129 22 Z" fill="#fca5a5"/>
          </svg>
        </div>
        <div id="fx-nuke-flash" class="ds-nuke-flash"></div>
        <div id="fx-round-flash" class="ds-round-flash"></div>
      </div>

      <!-- 1. TITLE SCREEN -->
      <section id="screen-title" class="ds-screen ds-screen-interactive ds-screen-title is-active" aria-label="Dead Sector Main Menu">
        <div class="ds-title-shell">
          <div class="ds-title-stamp">SECTOR 09 // CONTAINMENT BREACH</div>

          <header class="ds-title-header">
            <h1 class="ds-logo">DEAD <span class="ds-logo-accent">SECTOR</span></h1>
            <svg class="ds-blood-slash" viewBox="0 0 380 18" preserveAspectRatio="none" aria-hidden="true">
              <path d="M2 11 C 75 6, 165 5, 250 8 C 305 10, 348 7, 376 4" stroke="#b91c1c" stroke-width="4.2" stroke-linecap="round" fill="none"/>
              <path d="M18 15 C 110 11, 210 12, 324 10" stroke="#7f1212" stroke-width="2" stroke-linecap="round" fill="none" opacity="0.85"/>
            </svg>
            <p class="ds-subtitle">Tactical Zombie Survival</p>
          </header>

          <div class="ds-title-panel">
            <div>
              <div class="ds-section-label">Operation Difficulty</div>
              <div class="ds-diff-grid">
                <button type="button" id="btn-diff-classic" class="ds-diff-btn is-selected" data-diff="classic">
                  <span class="ds-diff-name">Classic</span>
                  <span class="ds-diff-desc">Standard survival balance, 3 Solo Quick Revives.</span>
                </button>
                <button type="button" id="btn-diff-hardcore" class="ds-diff-btn" data-diff="hardcore">
                  <span class="ds-diff-name">Hardcore</span>
                  <span class="ds-diff-desc">Heavier undead hits, tougher scaling, unforgiving waves.</span>
                </button>
              </div>
            </div>

            <div class="ds-title-sliders">
              <label class="ds-control-row">
                <span class="ds-control-head">
                  <span>Mouse Sensitivity</span>
                  <span id="title-sens-val" class="ds-control-val">1.0</span>
                </span>
                <input id="title-sens" class="ds-range" type="range" min="0.2" max="3.0" step="0.1" value="1.0" />
              </label>

              <label class="ds-control-row">
                <span class="ds-control-head">
                  <span>Master Volume</span>
                  <span id="title-vol-val" class="ds-control-val">70%</span>
                </span>
                <input id="title-vol" class="ds-range" type="range" min="0" max="1" step="0.05" value="0.7" />
              </label>
            </div>

            <div class="ds-title-actions">
              <button type="button" id="btn-deploy" class="ds-btn ds-btn-primary">DEPLOY (HUMAN)</button>
              <button type="button" id="btn-deploy-ai" class="ds-btn ds-btn-ai">WATCH NEURAL AI PILOT</button>
              <button type="button" id="btn-manual-open" class="ds-btn ds-btn-ghost">FIELD MANUAL &amp; CONTROLS</button>
              ${typeof window !== 'undefined' && (window.location.hostname === '127.0.0.1' || window.location.hostname === 'localhost') && !(window as unknown as { __EMBEDDED_ASSETS__?: unknown }).__EMBEDDED_ASSETS__ ? '<a id="btn-download-portable" class="ds-btn ds-btn-ghost" href="./downloads/dead-sector-portable.zip" download="dead-sector-portable.zip" style="text-align:center;text-decoration:none;display:block">DOWNLOAD PORTABLE FOLDER (.ZIP)</a>' : ''}
            </div>
          </div>

          <div class="ds-title-footnote">WASD Move &bull; LMB Fire &bull; RMB ADS &bull; F/E Interact &bull; V Knife &bull; G Grenade</div>
        </div>
      </section>

      <!-- Field Manual Modal -->
      <div id="manual-modal" class="ds-manual-modal" role="dialog" aria-modal="true" aria-label="Field Manual and Controls">
        <div class="ds-manual-box">
          <div class="ds-manual-top">
            <h2 class="ds-manual-title">Field Manual // Survival Doctrine</h2>
            <button type="button" id="btn-manual-close" class="ds-btn ds-btn-ghost">CLOSE [ESC]</button>
          </div>
          <div class="ds-manual-grid">
            <div>
              <div class="ds-section-label">Keybinds &amp; Controls</div>
              <div class="ds-keybind-list">${KEYBINDS_HTML}</div>
            </div>
            <div>
              <div class="ds-section-label">Classic Zombies Tactical Tips</div>
              <ul class="ds-tips-list">
                <li><strong>Point Farming Early:</strong> On Round 1, shoot a zombie in the chest 4–5 times then finish with <strong>Knife [V] for +130 PTS</strong> (Headshots give +100 PTS).</li>
                <li><strong>Rebuild Barriers:</strong> Hold <strong>[F] or [E]</strong> at broken windows to hammer planks back on for extra early points and breathing room.</li>
                <li><strong>Restore Bunker Power:</strong> Buy your way through the West Armory or East Corridor to the north <strong>Generator Hall</strong> and pull the Power Switch.</li>
                <li><strong>Perk-a-Cola Priority:</strong> <strong>Quick Revive</strong> (Spawn) auto-revives you in solo. Once Power is ON, grab <strong>Juggernog (250 HP)</strong> and <strong>Speed Cola</strong>.</li>
                <li><strong>Mystery Box &amp; Pack-a-Punch:</strong> Follow the golden sky-beam to roll the Mystery Box (950 PTS) for the <strong>Ray Gun</strong> or <strong>Thundergun</strong>, then forge weapons in <strong>Pack-a-Punch (5000 PTS)</strong>!</li>
                <li><strong>Hellhound Waves:</strong> Every 5th wave brings flaming Hellhounds—surviving awards a guaranteed <strong>Max Ammo</strong>.</li>
              </ul>
            </div>
          </div>
        </div>
      </div>

      <!-- 2. IN-GAME HUD -->
      <section id="screen-hud" class="ds-screen ds-screen-hud" aria-label="Combat HUD">
        <!-- Top-Left -->
        <div class="ds-hud-top-left">
          <div class="ds-sector-bar">
            <span id="hud-zone-name" class="ds-zone-name">COURTYARD</span>
            <span id="hud-power-pill" class="ds-power-pill">
              <span class="ds-power-dot"></span>
              <span id="hud-power-label">POWER: OFF</span>
            </span>
            <span id="hud-fps" class="ds-fps-tag">60 FPS</span>
          </div>

          <div id="hud-minimap-frame" class="ds-minimap-frame">
            <canvas id="hud-minimap" class="ds-minimap-canvas" width="328" height="328"></canvas>
            <div class="ds-minimap-caption">
              <span>SECTOR RADAR</span>
              <span>[M] TOGGLE</span>
            </div>
          </div>
        </div>

        <!-- Top-Center -->
        <div class="ds-hud-top-center">
          <div id="hud-pointer-pill" class="ds-pointer-pill">
            Click viewport to lock mouse &bull; Drag or Arrow Keys also look &bull; [P] Pause
          </div>

          <div id="hud-powerups" class="ds-powerups-bar">${powerupsHtml}</div>

          <div id="hud-announcement" class="ds-announcement" data-accent="blood">
            <div id="hud-announcement-title" class="ds-announcement-title"></div>
            <div class="ds-announcement-rule"></div>
            <div id="hud-announcement-sub" class="ds-announcement-sub"></div>
          </div>
        </div>

        <!-- Center Combat Reticle -->
        <div id="hud-crosshair" class="ds-crosshair">
          <div class="ds-ch-dot"></div>
          <div id="ch-top" class="ds-ch-line ds-ch-top"></div>
          <div id="ch-bottom" class="ds-ch-line ds-ch-bottom"></div>
          <div id="ch-left" class="ds-ch-line ds-ch-left"></div>
          <div id="ch-right" class="ds-ch-line ds-ch-right"></div>
        </div>

        <div id="hud-hitmarker" class="ds-hitmarker">
          <svg class="ds-hitmarker-svg" viewBox="0 0 34 34" fill="none">
            <line x1="6" y1="6" x2="12.5" y2="12.5"/>
            <line x1="28" y1="6" x2="21.5" y2="12.5"/>
            <line x1="6" y1="28" x2="12.5" y2="21.5"/>
            <line x1="28" y1="28" x2="21.5" y2="21.5"/>
          </svg>
        </div>

        <div id="hud-grenade-cook" class="ds-grenade-cook">
          <svg class="ds-cook-svg" viewBox="0 0 72 72">
            <circle class="ds-cook-track" cx="36" cy="36" r="30"/>
            <circle id="hud-cook-ring" class="ds-cook-ring" cx="36" cy="36" r="30"/>
          </svg>
        </div>

        <!-- Context Interact Prompt -->
        <div id="hud-prompt" class="ds-prompt">
          <div class="ds-prompt-main">
            <div class="ds-prompt-left">
              <span id="hud-prompt-key" class="ds-prompt-key">F</span>
              <span id="hud-prompt-label" class="ds-prompt-label"></span>
            </div>
            <span id="hud-prompt-cost" class="ds-prompt-cost"></span>
          </div>
          <div id="hud-prompt-sub" class="ds-prompt-sub"></div>
          <div id="hud-prompt-hold-wrap" class="ds-prompt-hold-wrap">
            <div id="hud-prompt-hold-fill" class="ds-prompt-hold-fill"></div>
          </div>
        </div>

        <!-- Last Stand / Quick Revive Bar -->
        <div id="hud-downed" class="ds-downed-panel">
          <div class="ds-downed-title">REVIVING...</div>
          <div class="ds-downed-bar-bg">
            <div id="hud-downed-fill" class="ds-downed-bar-fill"></div>
          </div>
        </div>

        <!-- Bottom-Left: Perks & Blood Chalk Round Counter -->
        <div class="ds-hud-bottom-left">
          <div id="hud-perks" class="ds-perks-row">${perksHtml}</div>

          <div class="ds-round-block">
            <div id="hud-round" class="ds-round-display" aria-label="Current Round">
              <svg id="hud-round-tally" class="ds-round-tally-svg" viewBox="0 0 118 82">
                <defs>
                  <filter id="ds-chalk-rough" x="-15%" y="-15%" width="130%" height="130%">
                    <feTurbulence type="fractalNoise" baseFrequency="0.18" numOctaves="2" result="noise"/>
                    <feDisplacementMap in="SourceGraphic" in2="noise" scale="2.4" xChannelSelector="R" yChannelSelector="G"/>
                  </filter>
                </defs>
                <g filter="url(#ds-chalk-rough)">
                  <path class="ds-tally-stroke" d="M 20 9 Q 17 40 13 72"/>
                  <path class="ds-tally-stroke" d="M 42 8 Q 39 39 35 73"/>
                  <path class="ds-tally-stroke" d="M 64 10 Q 61 42 57 71"/>
                  <path class="ds-tally-stroke" d="M 86 9 Q 83 38 79 73"/>
                  <path class="ds-tally-stroke" d="M 7 61 Q 52 40 104 18"/>
                </g>
              </svg>
              <span id="hud-round-num" class="ds-round-num">1</span>
            </div>

            <div class="ds-round-meta">
              <div id="hud-hellhound-badge" class="ds-hellhound-badge">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                  <path d="M5 10L3 4L9 7L12 5L15 7L21 4L19 10L20 15L15 20H9L4 15L5 10Z" fill="rgba(234,88,12,0.35)"/>
                  <circle cx="9.5" cy="12" r="1.3" fill="#ffedd5"/>
                  <circle cx="14.5" cy="12" r="1.3" fill="#ffedd5"/>
                </svg>
                <span>HELLHOUNDS</span>
              </div>
              <div class="ds-zombies-left">HOSTILES <strong id="hud-zombies-left">0</strong></div>
            </div>
          </div>
        </div>

        <!-- Bottom-Center: Compact Health & Stamina -->
        <div class="ds-hud-bottom-center">
          <div class="ds-hp-wrap">
            <div class="ds-hp-head">
              <span>VITALS</span>
              <span id="hud-hp-val" class="ds-hp-val">100/100</span>
            </div>
            <div class="ds-hp-bar-bg">
              <div id="hud-hp-fill" class="ds-hp-bar-fill"></div>
            </div>
          </div>
          <div id="hud-stamina-wrap" class="ds-stamina-bg">
            <div id="hud-stamina-fill" class="ds-stamina-fill"></div>
          </div>
        </div>

        <!-- Bottom-Right: Points, Popups, Weapon & Ammo -->
        <div class="ds-hud-bottom-right">
          <div class="ds-points-anchor">
            <div id="hud-point-popups" class="ds-point-popups"></div>
            <span id="hud-points" class="ds-points-value">500</span>
            <span class="ds-points-unit">PTS</span>
          </div>

          <div id="hud-weapon-panel" class="ds-weapon-panel">
            <div class="ds-slots-row">
              <span id="hud-slot-0" class="ds-slot-chip"></span>
              <span id="hud-slot-1" class="ds-slot-chip"></span>
            </div>

            <div class="ds-weapon-title-row">
              <span id="hud-pap-badge" class="ds-pap-badge">[PAP]</span>
              <span id="hud-weapon-name" class="ds-weapon-name">M1911</span>
            </div>

            <div class="ds-ammo-row">
              <span id="hud-ammo-mag" class="ds-ammo-mag">8</span>
              <span class="ds-ammo-sep">/</span>
              <span id="hud-ammo-reserve" class="ds-ammo-reserve">80</span>
            </div>

            <div id="hud-reload-cue" class="ds-reload-cue">[R] LOW AMMO</div>

            <div id="hud-reload-wrap" class="ds-reload-bar-bg">
              <div id="hud-reload-fill" class="ds-reload-bar-fill"></div>
            </div>

            <div id="hud-grenades-row" class="ds-grenades-row">
              <span class="ds-grenades-label">[G] FRAG</span>
              ${grenadesHtml}
            </div>
          </div>
        </div>
      </section>

      <!-- 3. PAUSE MENU -->
      <section id="screen-pause" class="ds-screen ds-screen-interactive ds-screen-pause" aria-label="Pause Menu">
        <div class="ds-pause-card">
          <div class="ds-pause-header">
            <h2 class="ds-pause-title">OPERATION PAUSED</h2>
            <span class="ds-pause-sub">SECTOR 09 // STANDBY</span>
          </div>

          <div class="ds-pause-body">
            <div class="ds-pause-col">
              <div class="ds-section-label">Tactical Settings</div>

              <label class="ds-control-row">
                <span class="ds-control-head">
                  <span>Mouse Sensitivity</span>
                  <span id="pause-sens-val" class="ds-control-val">1.0</span>
                </span>
                <input id="pause-sens" class="ds-range" type="range" min="0.2" max="3.0" step="0.1" value="1.0" />
              </label>

              <label class="ds-control-row">
                <span class="ds-control-head">
                  <span>Field of View (FOV)</span>
                  <span id="pause-fov-val" class="ds-control-val">78&deg;</span>
                </span>
                <input id="pause-fov" class="ds-range" type="range" min="65" max="105" step="1" value="78" />
              </label>

              <label class="ds-control-row">
                <span class="ds-control-head">
                  <span>Master Volume</span>
                  <span id="pause-vol-val" class="ds-control-val">70%</span>
                </span>
                <input id="pause-vol" class="ds-range" type="range" min="0" max="1" step="0.05" value="0.7" />
              </label>

              <label class="ds-toggle-row">
                <span>Invert Y-Axis</span>
                <input id="pause-invert" type="checkbox" />
              </label>

              <label class="ds-toggle-row">
                <span>Show Tactical Minimap</span>
                <input id="pause-minimap" type="checkbox" checked />
              </label>
            </div>

            <div class="ds-pause-col">
              <div class="ds-section-label">Keybinds Reference</div>
              <div class="ds-keybind-list">${KEYBINDS_HTML}</div>
            </div>
          </div>

          <div class="ds-pause-actions">
            <button type="button" id="btn-resume" class="ds-btn ds-btn-primary">RESUME</button>
            <button type="button" id="btn-restart" class="ds-btn">RESTART MATCH</button>
            <button type="button" id="btn-pause-title" class="ds-btn ds-btn-ghost">RETURN TO TITLE</button>
          </div>
        </div>
      </section>

      <!-- 4. GAME OVER DEBRIEF -->
      <section id="screen-gameover" class="ds-screen ds-screen-interactive ds-screen-gameover" aria-label="Game Over Screen">
        <div class="ds-gameover-card">
          <div class="ds-gameover-head">
            <h2 class="ds-gameover-title">GAME OVER</h2>
            <p id="go-survived" class="ds-gameover-survived">YOU SURVIVED 1 ROUND</p>
          </div>

          <div class="ds-debrief-grid">
            <div class="ds-stat-cell is-highlight"><span class="ds-stat-label">Kills</span><span id="stat-kills" class="ds-stat-value">0</span></div>
            <div class="ds-stat-cell is-highlight"><span class="ds-stat-label">Headshots</span><span id="stat-headshots" class="ds-stat-value">0 (0%)</span></div>
            <div class="ds-stat-cell is-highlight"><span class="ds-stat-label">Total Points</span><span id="stat-points" class="ds-stat-value">0</span></div>
            <div class="ds-stat-cell"><span class="ds-stat-label">Melee Kills</span><span id="stat-melee" class="ds-stat-value">0</span></div>
            <div class="ds-stat-cell"><span class="ds-stat-label">Accuracy</span><span id="stat-accuracy" class="ds-stat-value">0%</span></div>
            <div class="ds-stat-cell"><span class="ds-stat-label">Time Survived</span><span id="stat-time" class="ds-stat-value">00:00</span></div>
            <div class="ds-stat-cell"><span class="ds-stat-label">Doors Opened</span><span id="stat-doors" class="ds-stat-value">0</span></div>
            <div class="ds-stat-cell"><span class="ds-stat-label">Barriers Repaired</span><span id="stat-barriers" class="ds-stat-value">0</span></div>
            <div class="ds-stat-cell"><span class="ds-stat-label">Mystery Box Rolls</span><span id="stat-box" class="ds-stat-value">0</span></div>
            <div class="ds-stat-cell"><span class="ds-stat-label">Pack-a-Punches</span><span id="stat-pap" class="ds-stat-value">0</span></div>
            <div class="ds-stat-cell"><span class="ds-stat-label">Downs</span><span id="stat-downs" class="ds-stat-value">0</span></div>
            <div class="ds-stat-cell"><span class="ds-stat-label">Round Reached</span><span id="stat-round" class="ds-stat-value">1</span></div>
          </div>

          <div class="ds-gameover-actions">
            <button type="button" id="btn-play-again" class="ds-btn ds-btn-primary">DEPLOY AGAIN</button>
            <button type="button" id="btn-gameover-title" class="ds-btn ds-btn-ghost">MAIN MENU</button>
          </div>
        </div>
      </section>
    `;
  }

  private q<T extends Element = HTMLElement>(selector: string): T {
    const el = this.container.querySelector(selector);
    if (!el) {
      throw new Error(`HUDManager: Missing element ${selector}`);
    }
    return el as T;
  }

  private cacheElements(): void {
    this.screenTitle = this.q('#screen-title');
    this.screenHud = this.q('#screen-hud');
    this.screenPause = this.q('#screen-pause');
    this.screenGameover = this.q('#screen-gameover');
    this.manualModal = this.q('#manual-modal');

    this.fxBlood = this.q('#fx-blood-vignette');
    this.fxDamageArc = this.q('#fx-damage-arc');
    this.fxNuke = this.q('#fx-nuke-flash');
    this.fxRoundFlash = this.q('#fx-round-flash');

    this.diffClassicBtn = this.q<HTMLButtonElement>('#btn-diff-classic');
    this.diffHardcoreBtn = this.q<HTMLButtonElement>('#btn-diff-hardcore');
    this.titleSensSlider = this.q<HTMLInputElement>('#title-sens');
    this.titleSensVal = this.q('#title-sens-val');
    this.titleVolSlider = this.q<HTMLInputElement>('#title-vol');
    this.titleVolVal = this.q('#title-vol-val');

    this.pauseSensSlider = this.q<HTMLInputElement>('#pause-sens');
    this.pauseSensVal = this.q('#pause-sens-val');
    this.pauseFovSlider = this.q<HTMLInputElement>('#pause-fov');
    this.pauseFovVal = this.q('#pause-fov-val');
    this.pauseVolSlider = this.q<HTMLInputElement>('#pause-vol');
    this.pauseVolVal = this.q('#pause-vol-val');
    this.pauseInvertCheck = this.q<HTMLInputElement>('#pause-invert');
    this.pauseMinimapCheck = this.q<HTMLInputElement>('#pause-minimap');

    this.zoneNameEl = this.q('#hud-zone-name');
    this.powerPillEl = this.q('#hud-power-pill');
    this.powerLabelEl = this.q('#hud-power-label');
    this.fpsEl = this.q('#hud-fps');
    this.minimapFrameEl = this.q('#hud-minimap-frame');
    this.minimapCanvas = this.q<HTMLCanvasElement>('#hud-minimap');

    this.pointerPillEl = this.q('#hud-pointer-pill');
    for (const pu of TIMED_POWERUPS) {
      const el = this.q(`.ds-powerup-badge[data-type="${pu.type}"]`);
      this.powerupEls.set(pu.type, {
        root: el,
        fill: el.querySelector('.ds-powerup-bar-fill') as HTMLElement,
        sec: el.querySelector('.ds-powerup-sec') as HTMLElement,
      });
    }

    this.announceEl = this.q('#hud-announcement');
    this.announceTitleEl = this.q('#hud-announcement-title');
    this.announceSubEl = this.q('#hud-announcement-sub');

    this.crosshairEl = this.q('#hud-crosshair');
    this.chTop = this.q('#ch-top');
    this.chBottom = this.q('#ch-bottom');
    this.chLeft = this.q('#ch-left');
    this.chRight = this.q('#ch-right');
    this.hitmarkerEl = this.q('#hud-hitmarker');
    this.cookEl = this.q('#hud-grenade-cook');
    this.cookRing = this.q<SVGCircleElement>('#hud-cook-ring');

    this.promptEl = this.q('#hud-prompt');
    this.promptKeyEl = this.q('#hud-prompt-key');
    this.promptLabelEl = this.q('#hud-prompt-label');
    this.promptCostEl = this.q('#hud-prompt-cost');
    this.promptSubEl = this.q('#hud-prompt-sub');
    this.promptHoldWrap = this.q('#hud-prompt-hold-wrap');
    this.promptHoldFill = this.q('#hud-prompt-hold-fill');

    this.downedPanelEl = this.q('#hud-downed');
    this.downedFillEl = this.q('#hud-downed-fill');

    for (const p of PERK_META) {
      this.perkEls.set(p.id, this.q(`.ds-perk-badge[data-perk="${p.id}"]`));
    }

    this.roundDisplayEl = this.q('#hud-round');
    this.roundTallySvg = this.q<SVGSVGElement>('#hud-round-tally');
    this.roundTallyStrokes = Array.from(
      this.roundTallySvg.querySelectorAll<SVGPathElement>('.ds-tally-stroke')
    );
    this.roundNumEl = this.q('#hud-round-num');
    this.hellhoundBadgeEl = this.q('#hud-hellhound-badge');
    this.zombiesLeftValEl = this.q('#hud-zombies-left');

    this.hpValEl = this.q('#hud-hp-val');
    this.hpFillEl = this.q('#hud-hp-fill');
    this.staminaWrapEl = this.q('#hud-stamina-wrap');
    this.staminaFillEl = this.q('#hud-stamina-fill');

    this.pointsValEl = this.q('#hud-points');
    this.pointPopupsEl = this.q('#hud-point-popups');
    this.weaponPanelEl = this.q('#hud-weapon-panel');
    this.slotEls = [this.q('#hud-slot-0'), this.q('#hud-slot-1')];
    this.papBadgeEl = this.q('#hud-pap-badge');
    this.weaponNameEl = this.q('#hud-weapon-name');
    this.ammoMagEl = this.q('#hud-ammo-mag');
    this.ammoReserveEl = this.q('#hud-ammo-reserve');
    this.reloadCueEl = this.q('#hud-reload-cue');
    this.reloadWrapEl = this.q('#hud-reload-wrap');
    this.reloadFillEl = this.q('#hud-reload-fill');
    this.grenadeEls = Array.from(
      this.q('#hud-grenades-row').querySelectorAll<SVGElement>('.ds-grenade-icon')
    );

    this.goSurvivedEl = this.q('#go-survived');
    this.statEls = {
      kills: this.q('#stat-kills'),
      headshots: this.q('#stat-headshots'),
      points: this.q('#stat-points'),
      melee: this.q('#stat-melee'),
      accuracy: this.q('#stat-accuracy'),
      time: this.q('#stat-time'),
      doors: this.q('#stat-doors'),
      barriers: this.q('#stat-barriers'),
      box: this.q('#stat-box'),
      pap: this.q('#stat-pap'),
      downs: this.q('#stat-downs'),
      round: this.q('#stat-round'),
    };
  }

  private setupMinimapCanvas(): void {
    try {
      this.minimapCtx = this.minimapCanvas.getContext('2d');
    } catch {
      this.minimapCtx = null;
    }
  }

  private on<K extends keyof HTMLElementEventMap>(
    el: EventTarget,
    event: K | string,
    handler: EventListener
  ): void {
    el.addEventListener(event, handler);
    this.cleanups.push(() => el.removeEventListener(event, handler));
  }

  private bindEvents(): void {
    // Difficulty selection
    const selectDiff = (diff: DifficultyMode) => {
      this.selectedDifficulty = diff;
      this.diffClassicBtn.classList.toggle('is-selected', diff === 'classic');
      this.diffHardcoreBtn.classList.toggle('is-selected', diff === 'hardcore');
      this.callbacks.onSettingsChange({ difficulty: diff });
    };
    this.on(this.diffClassicBtn, 'click', () => selectDiff('classic'));
    this.on(this.diffHardcoreBtn, 'click', () => selectDiff('hardcore'));

    // Primary flow buttons
    this.on(this.q('#btn-deploy'), 'click', () => {
      this.callbacks.onDeploy(this.selectedDifficulty);
    });
    this.on(this.q('#btn-deploy-ai'), 'click', () => {
      if (this.callbacks.onDeployAI) {
        this.callbacks.onDeployAI(this.selectedDifficulty);
      } else {
        this.callbacks.onDeploy(this.selectedDifficulty);
      }
    });
    this.on(this.q('#btn-resume'), 'click', () => {
      this.callbacks.onResume();
    });
    this.on(this.q('#btn-restart'), 'click', () => {
      this.callbacks.onRestart();
    });
    this.on(this.q('#btn-pause-title'), 'click', () => {
      this.callbacks.onReturnTitle();
    });
    this.on(this.q('#btn-play-again'), 'click', () => {
      this.callbacks.onRestart();
    });
    this.on(this.q('#btn-gameover-title'), 'click', () => {
      this.callbacks.onReturnTitle();
    });

    // Field Manual Modal
    this.on(this.q('#btn-manual-open'), 'click', () => {
      this.manualModal.classList.add('is-open');
    });
    this.on(this.q('#btn-manual-close'), 'click', () => {
      this.manualModal.classList.remove('is-open');
    });
    this.on(this.manualModal, 'click', (e) => {
      if (e.target === this.manualModal) {
        this.manualModal.classList.remove('is-open');
      }
    });
    this.on(window, 'keydown', (e) => {
      const ke = e as KeyboardEvent;
      if (ke.key === 'Escape' && this.manualModal.classList.contains('is-open')) {
        this.manualModal.classList.remove('is-open');
      }
    });

    // Title Sliders
    this.on(this.titleSensSlider, 'input', () => {
      const val = parseFloat(this.titleSensSlider.value);
      this.titleSensVal.textContent = val.toFixed(1);
      this.callbacks.onSettingsChange({ sensitivity: val });
    });
    this.on(this.titleVolSlider, 'input', () => {
      const val = parseFloat(this.titleVolSlider.value);
      this.titleVolVal.textContent = `${Math.round(val * 100)}%`;
      this.callbacks.onSettingsChange({ masterVolume: val });
    });

    // Pause Settings
    this.on(this.pauseSensSlider, 'input', () => {
      const val = parseFloat(this.pauseSensSlider.value);
      this.pauseSensVal.textContent = val.toFixed(1);
      this.callbacks.onSettingsChange({ sensitivity: val });
    });
    this.on(this.pauseFovSlider, 'input', () => {
      const val = parseInt(this.pauseFovSlider.value, 10);
      this.pauseFovVal.textContent = `${val}\u00b0`;
      this.callbacks.onSettingsChange({ fov: val });
    });
    this.on(this.pauseVolSlider, 'input', () => {
      const val = parseFloat(this.pauseVolSlider.value);
      this.pauseVolVal.textContent = `${Math.round(val * 100)}%`;
      this.callbacks.onSettingsChange({ masterVolume: val });
    });
    this.on(this.pauseInvertCheck, 'change', () => {
      this.callbacks.onSettingsChange({ invertY: this.pauseInvertCheck.checked });
    });
    this.on(this.pauseMinimapCheck, 'change', () => {
      this.callbacks.onSettingsChange({ showMinimap: this.pauseMinimapCheck.checked });
    });
  }

  // ============================================================================
  // Surgical UI Sync Helpers
  // ============================================================================

  private resetScreenFX(): void {
    this.fxBlood.style.opacity = '0';
    this.fxBlood.classList.remove('is-critical');
    this.fxDamageArc.style.opacity = '0';
    this.fxNuke.style.opacity = '0';
    this.fxRoundFlash.style.opacity = '0';
  }

  private syncSettingsUI(settings: GameSettings): void {
    const key = `${settings.sensitivity.toFixed(2)}|${settings.fov}|${settings.masterVolume.toFixed(2)}|${settings.invertY ? 1 : 0}|${settings.showMinimap ? 1 : 0}|${settings.difficulty}`;
    if (key === this.prevSettingsKey) return;
    this.prevSettingsKey = key;

    this.selectedDifficulty = settings.difficulty;
    this.diffClassicBtn.classList.toggle('is-selected', settings.difficulty === 'classic');
    this.diffHardcoreBtn.classList.toggle('is-selected', settings.difficulty === 'hardcore');

    const active = document.activeElement;
    if (active !== this.titleSensSlider) {
      this.titleSensSlider.value = settings.sensitivity.toFixed(1);
    }
    this.titleSensVal.textContent = settings.sensitivity.toFixed(1);

    if (active !== this.titleVolSlider) {
      this.titleVolSlider.value = settings.masterVolume.toFixed(2);
    }
    this.titleVolVal.textContent = `${Math.round(settings.masterVolume * 100)}%`;

    if (active !== this.pauseSensSlider) {
      this.pauseSensSlider.value = settings.sensitivity.toFixed(1);
    }
    this.pauseSensVal.textContent = settings.sensitivity.toFixed(1);

    if (active !== this.pauseFovSlider) {
      this.pauseFovSlider.value = String(Math.round(settings.fov));
    }
    this.pauseFovVal.textContent = `${Math.round(settings.fov)}\u00b0`;

    if (active !== this.pauseVolSlider) {
      this.pauseVolSlider.value = settings.masterVolume.toFixed(2);
    }
    this.pauseVolVal.textContent = `${Math.round(settings.masterVolume * 100)}%`;

    this.pauseInvertCheck.checked = settings.invertY;
    this.pauseMinimapCheck.checked = settings.showMinimap;
  }

  private syncPowerUps(active: ActivePowerUp[]): void {
    const activeMap = new Map<PowerUpType, ActivePowerUp>();
    for (let i = 0; i < active.length; i++) {
      activeMap.set(active[i].type, active[i]);
    }

    for (const [type, refs] of this.powerupEls) {
      const pu = activeMap.get(type);
      if (pu && pu.remaining > 0) {
        refs.root.classList.add('is-active');
        refs.root.classList.toggle('is-expiring', pu.remaining <= 5);
        const ratio = pu.duration > 0 ? Math.max(0, Math.min(1, pu.remaining / pu.duration)) : 0;
        refs.fill.style.transform = `scaleX(${ratio.toFixed(3)})`;
        const secText = `${Math.ceil(pu.remaining)}s`;
        if (refs.sec.textContent !== secText) {
          refs.sec.textContent = secText;
        }
      } else {
        refs.root.classList.remove('is-active', 'is-expiring');
      }
    }
  }

  private showAnnouncementNow(ev: AnnouncementEvent, now: number, durationMs: number): void {
    this.activeAnnouncement = { ev, endsAt: now + durationMs };
    this.announceEl.dataset.accent = ev.accent ?? 'blood';
    this.announceTitleEl.textContent = ev.title;
    this.announceSubEl.textContent = ev.subtitle ?? '';
    this.announceSubEl.style.display = ev.subtitle ? 'block' : 'none';
    this.announceEl.classList.add('is-visible');
  }

  private tickAnnouncements(now: number): void {
    if (!this.activeAnnouncement) return;
    if (now >= this.activeAnnouncement.endsAt) {
      const next = this.announcementQueue.shift();
      if (next) {
        const durMs = Math.max(900, (next.duration || 2.8) * 1000);
        this.showAnnouncementNow(next, now, durMs);
      } else {
        this.activeAnnouncement = null;
        this.announceEl.classList.remove('is-visible');
      }
    }
  }

  private syncPrompt(prompt: HUDState['prompt']): void {
    if (!prompt) {
      if (this.prevPromptKey !== '') {
        this.prevPromptKey = '';
        this.promptEl.classList.remove('is-visible');
      }
      return;
    }

    const key = `${prompt.id}|${prompt.label}|${prompt.sublabel ?? ''}|${prompt.cost ?? ''}|${prompt.canAfford ? 1 : 0}|${prompt.requiresHold ? 1 : 0}`;
    if (key !== this.prevPromptKey) {
      this.prevPromptKey = key;
      this.promptEl.classList.add('is-visible');
      this.promptEl.classList.toggle('is-unaffordable', !prompt.canAfford);
      this.promptKeyEl.textContent = prompt.requiresHold ? 'HOLD F' : 'F';
      this.promptLabelEl.textContent = prompt.label;

      if (prompt.cost !== undefined && prompt.cost > 0) {
        this.promptCostEl.textContent = `${prompt.cost.toLocaleString()} PTS`;
        this.promptCostEl.style.display = 'inline';
      } else {
        this.promptCostEl.textContent = '';
        this.promptCostEl.style.display = 'none';
      }

      if (prompt.sublabel) {
        this.promptSubEl.textContent = prompt.sublabel;
        this.promptSubEl.style.display = 'block';
      } else {
        this.promptSubEl.textContent = '';
        this.promptSubEl.style.display = 'none';
      }

      this.promptHoldWrap.classList.toggle('is-visible', Boolean(prompt.requiresHold));
    }

    if (prompt.requiresHold) {
      const pct = Math.max(0, Math.min(100, (prompt.holdProgress ?? 0) * 100));
      this.promptHoldFill.style.width = `${pct.toFixed(1)}%`;
    }
  }

  private syncGameOverStats(stats: GameStats): void {
    const key = `${stats.round}|${stats.kills}|${stats.headshots}|${stats.meleeKills}|${stats.shotsFired}|${stats.shotsHit}|${stats.doorsOpened}|${stats.barriersRepaired}|${stats.mysteryBoxUses}|${stats.packAPunches}|${stats.downs}|${Math.floor(stats.timeSurvived)}|${stats.totalPoints}`;
    if (key === this.prevStatsKey) return;
    this.prevStatsKey = key;

    const r = Math.max(1, stats.round);
    this.goSurvivedEl.textContent = `YOU SURVIVED ${r} ${r === 1 ? 'ROUND' : 'ROUNDS'}`;

    const hsPct = stats.kills > 0 ? Math.round((stats.headshots / stats.kills) * 100) : 0;
    const accPct = stats.shotsFired > 0 ? Math.round((stats.shotsHit / stats.shotsFired) * 100) : 0;

    this.statEls.kills.textContent = stats.kills.toLocaleString();
    this.statEls.headshots.textContent = `${stats.headshots.toLocaleString()} (${hsPct}%)`;
    this.statEls.points.textContent = Math.floor(stats.totalPoints).toLocaleString();
    this.statEls.melee.textContent = stats.meleeKills.toLocaleString();
    this.statEls.accuracy.textContent = `${accPct}%`;
    this.statEls.time.textContent = formatTime(stats.timeSurvived);
    this.statEls.doors.textContent = String(stats.doorsOpened);
    this.statEls.barriers.textContent = String(stats.barriersRepaired);
    this.statEls.box.textContent = String(stats.mysteryBoxUses);
    this.statEls.pap.textContent = String(stats.packAPunches);
    this.statEls.downs.textContent = String(stats.downs);
    this.statEls.round.textContent = String(r);
  }

  // ============================================================================
  // Tactical Canvas Minimap Renderer
  // ============================================================================

  private drawMinimap(snap: MinimapSnapshot): void {
    const ctx = this.minimapCtx;
    if (!ctx) return;

    const w = this.minimapCanvas.width;
    const h = this.minimapCanvas.height;
    const pad = 16;
    const spanX = MINIMAP_BOUNDS.maxX - MINIMAP_BOUNDS.minX;
    const spanZ = MINIMAP_BOUNDS.maxZ - MINIMAP_BOUNDS.minZ;
    const scale = Math.min((w - pad * 2) / spanX, (h - pad * 2) / spanZ);
    const offsetX = (w - spanX * scale) * 0.5;
    const offsetY = (h - spanZ * scale) * 0.5;

    const toX = (wx: number) => offsetX + (wx - MINIMAP_BOUNDS.minX) * scale;
    const toY = (wz: number) => offsetY + (wz - MINIMAP_BOUNDS.minZ) * scale;

    // Background & subtle radar grid
    ctx.fillStyle = '#090b0e';
    ctx.fillRect(0, 0, w, h);

    ctx.strokeStyle = 'rgba(231, 223, 211, 0.05)';
    ctx.lineWidth = 1;
    for (let gx = -24; gx <= 24; gx += 8) {
      const px = toX(gx);
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, h);
      ctx.stroke();
    }
    for (let gz = -24; gz <= 24; gz += 8) {
      const py = toY(gz);
      ctx.beginPath();
      ctx.moveTo(0, py);
      ctx.lineTo(w, py);
      ctx.stroke();
    }

    // Zones
    const unlocked = new Set(snap.unlockedZones);
    for (const z of MINIMAP_ZONES) {
      const x = toX(z.minX);
      const y = toY(z.minZ);
      const rw = (z.maxX - z.minX) * scale;
      const rh = (z.maxZ - z.minZ) * scale;
      const isOpen = unlocked.has(z.id);

      ctx.fillStyle = isOpen ? 'rgba(35, 42, 48, 0.72)' : 'rgba(18, 20, 24, 0.55)';
      ctx.fillRect(x, y, rw, rh);

      ctx.strokeStyle = isOpen ? 'rgba(231, 223, 211, 0.36)' : 'rgba(231, 223, 211, 0.14)';
      ctx.lineWidth = isOpen ? 2 : 1.2;
      ctx.strokeRect(x, y, rw, rh);

      ctx.fillStyle = isOpen ? 'rgba(231, 223, 211, 0.32)' : 'rgba(231, 223, 211, 0.14)';
      ctx.font = '700 13px monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(z.short, x + rw * 0.5, y + rh * 0.5);
    }

    // Buyable doors
    for (const d of snap.doors) {
      const dx = toX(d.x);
      const dy = toY(d.z);
      ctx.fillStyle = d.isOpen ? 'rgba(34, 197, 94, 0.55)' : '#d9a441';
      ctx.fillRect(dx - 4, dy - 7, 8, 14);
    }

    // Power Switch icon
    {
      const px = toX(snap.powerPos.x);
      const py = toY(snap.powerPos.z);
      ctx.fillStyle = snap.powerOn ? '#22c55e' : '#ef4444';
      ctx.beginPath();
      ctx.arc(px, py, 7, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#090b0e';
      ctx.font = '900 11px monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('P', px, py + 0.5);
    }

    // Pack-a-Punch diamond icon
    {
      const px = toX(snap.papPos.x);
      const py = toY(snap.papPos.z);
      ctx.save();
      ctx.translate(px, py);
      ctx.rotate(Math.PI / 4);
      ctx.fillStyle = snap.powerOn ? '#38bdf8' : 'rgba(56, 189, 248, 0.35)';
      ctx.fillRect(-5.5, -5.5, 11, 11);
      ctx.restore();
    }

    // Active Mystery Box marker
    if (snap.mysteryBoxPos) {
      const mx = toX(snap.mysteryBoxPos.x);
      const my = toY(snap.mysteryBoxPos.z);
      ctx.fillStyle = '#f2c66d';
      ctx.fillRect(mx - 6, my - 6, 12, 12);
      ctx.fillStyle = '#140f05';
      ctx.font = '900 11px monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('?', mx, my + 0.5);
    }

    // Zombies
    for (let i = 0; i < snap.zombies.length; i++) {
      const z = snap.zombies[i];
      const zx = toX(z.x);
      const zy = toY(z.z);
      if (z.kind === 'hellhound') {
        ctx.fillStyle = '#f97316';
        ctx.beginPath();
        ctx.moveTo(zx, zy - 5);
        ctx.lineTo(zx + 4.5, zy + 4);
        ctx.lineTo(zx - 4.5, zy + 4);
        ctx.closePath();
        ctx.fill();
      } else if (z.kind === 'brute') {
        ctx.fillStyle = '#dc2626';
        ctx.beginPath();
        ctx.arc(zx, zy, 5.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = '#fde68a';
        ctx.lineWidth = 1.5;
        ctx.stroke();
      } else {
        ctx.fillStyle = '#ef4444';
        ctx.beginPath();
        ctx.arc(zx, zy, 3.6, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Player FOV cone + directional arrow
    const plx = toX(snap.playerX);
    const ply = toY(snap.playerZ);
    // In Three.js Y-up with yaw=0 facing -Z (North = up = -Y on canvas):
    const fx = -Math.sin(snap.playerYaw);
    const fz = -Math.cos(snap.playerYaw);
    const heading = Math.atan2(fz, fx);

    ctx.save();
    ctx.translate(plx, ply);
    ctx.rotate(heading);

    // Subtle vision cone
    const grad = ctx.createRadialGradient(0, 0, 2, 0, 0, 34);
    grad.addColorStop(0, 'rgba(231, 223, 211, 0.34)');
    grad.addColorStop(1, 'rgba(231, 223, 211, 0)');
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.arc(0, 0, 34, -0.52, 0.52);
    ctx.closePath();
    ctx.fill();

    // Directional bone-white arrow
    ctx.fillStyle = '#f5efe6';
    ctx.strokeStyle = '#090b0e';
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(9, 0);
    ctx.lineTo(-6, -5.5);
    ctx.lineTo(-3, 0);
    ctx.lineTo(-6, 5.5);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    ctx.restore();

    // Cardinal North stamp
    ctx.fillStyle = 'rgba(217, 164, 65, 0.72)';
    ctx.font = '700 12px monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillText('N', w * 0.5, 4);
  }
}
