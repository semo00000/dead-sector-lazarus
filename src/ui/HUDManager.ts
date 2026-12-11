import type {
  ActivePowerUp,
  AmmoModId,
  AnnouncementEvent,
  BossHUDState,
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
  onDeploySquadAI?(difficulty: DifficultyMode): void;
  onDeployCoop3AI?(difficulty: DifficultyMode): void;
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
  { id: 'corridor', short: 'MESS', minX: 12, maxX: 26, minZ: -10, maxZ: 18 },
  { id: 'generator', short: 'POWER', minX: -12, maxX: 12, minZ: -24, maxZ: 2 },
  { id: 'reactor_yard', short: 'REACTOR', minX: -18, maxX: 18, minZ: -46, maxZ: -24 },
  { id: 'containment_lab', short: 'LAB', minX: -40, maxX: -26, minZ: -10, maxZ: 18 },
];

const MINIMAP_BOUNDS = {
  minX: -42,
  maxX: 28,
  minZ: -48,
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
    id: 'quick_revive',
    name: 'Quick Revive — Solo Self-Revive & Fast Regen',
    short: 'QR',
    color: '#38bdf8',
    svg: `<svg viewBox="0 0 24 24" fill="none">
      <circle cx="12" cy="12" r="9" fill="rgba(56,189,248,0.2)" stroke="#7dd3fc" stroke-width="1.8"/>
      <path d="M5.5 12H9L10.8 8.2L13.2 15.8L15 12H18.5" stroke="#f0f9ff" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
    </svg>`,
  },
  {
    id: 'juggernog',
    name: 'Juggernog — 250 Max Health',
    short: 'JUG',
    color: '#ef4444',
    svg: `<svg viewBox="0 0 24 24" fill="none">
      <path d="M12 2.5L4.5 5.8V11.6C4.5 16.4 7.7 20.4 12 21.8C16.3 20.4 19.5 16.4 19.5 11.6V5.8L12 2.5Z" fill="rgba(239,68,68,0.28)" stroke="#fca5a5" stroke-width="1.8"/>
      <path d="M12 7.5V15.5M8 11.5H16" stroke="#fff1f2" stroke-width="2.6" stroke-linecap="square"/>
    </svg>`,
  },
  {
    id: 'speed_cola',
    name: 'Speed Cola — 2x Reload, Plate & Repair Speed',
    short: 'SPD',
    color: '#22c55e',
    svg: `<svg viewBox="0 0 24 24" fill="none">
      <rect x="4" y="6" width="7.5" height="12" rx="1.2" fill="rgba(34,197,94,0.26)" stroke="#86efac" stroke-width="1.8"/>
      <path d="M13.5 8L17.5 12L13.5 16M17.5 8L21.5 12L17.5 16" stroke="#dcfce7" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
    </svg>`,
  },
  {
    id: 'double_tap',
    name: 'Double Tap II — +33% Fire Rate & Twin Rounds',
    short: 'DT2',
    color: '#f59e0b',
    svg: `<svg viewBox="0 0 24 24" fill="none">
      <path d="M6.8 19V9.2C6.8 6.8 8.2 4.4 9.2 4.4C10.2 4.4 11.6 6.8 11.6 9.2V19H6.8Z" fill="rgba(245,158,11,0.28)" stroke="#fde68a" stroke-width="1.7"/>
      <path d="M12.8 19V9.2C12.8 6.8 14.2 4.4 15.2 4.4C16.2 4.4 17.6 6.8 17.6 9.2V19H12.8Z" fill="rgba(245,158,11,0.28)" stroke="#fde68a" stroke-width="1.7"/>
      <line x1="5.5" y1="15.2" x2="18.8" y2="15.2" stroke="#fef3c7" stroke-width="1.6"/>
    </svg>`,
  },
  {
    id: 'stamin_up',
    name: 'Stamin-Up — +18% Move Speed & Faster Slides',
    short: 'STM',
    color: '#eab308',
    svg: `<svg viewBox="0 0 24 24" fill="none">
      <path d="M13.6 2.5L5.2 13.4H11.4L10.4 21.5L18.8 10.6H12.6L13.6 2.5Z" fill="rgba(234,179,8,0.32)" stroke="#fef08a" stroke-width="1.8" stroke-linejoin="round"/>
    </svg>`,
  },
  {
    id: 'phd_slider',
    name: 'PhD Slider — Explosive Slide & Self-Blast Immunity',
    short: 'PHD',
    color: '#a855f7',
    svg: `<svg viewBox="0 0 24 24" fill="none">
      <circle cx="12" cy="12" r="8.5" fill="rgba(168,85,247,0.26)" stroke="#d8b4fe" stroke-width="1.8"/>
      <path d="M12 6.5L14.2 10.4L18.5 11.2L15.3 14.1L16 18.2L12 16.1L8 18.2L8.7 14.1L5.5 11.2L9.8 10.4L12 6.5Z" fill="#f3e8ff"/>
    </svg>`,
  },
  {
    id: 'deadshot',
    name: 'Deadshot Daiquiri — +35% Crit Damage & Tighter Aim',
    short: 'DSH',
    color: '#f97316',
    svg: `<svg viewBox="0 0 24 24" fill="none">
      <circle cx="12" cy="12" r="7.5" fill="rgba(249,115,22,0.22)" stroke="#fdba74" stroke-width="1.8"/>
      <line x1="12" y1="2.5" x2="12" y2="7.5" stroke="#ffedd5" stroke-width="2" stroke-linecap="round"/>
      <line x1="12" y1="16.5" x2="12" y2="21.5" stroke="#ffedd5" stroke-width="2" stroke-linecap="round"/>
      <line x1="2.5" y1="12" x2="7.5" y2="12" stroke="#ffedd5" stroke-width="2" stroke-linecap="round"/>
      <line x1="16.5" y1="12" x2="21.5" y2="12" stroke="#ffedd5" stroke-width="2" stroke-linecap="round"/>
      <circle cx="12" cy="12" r="2.2" fill="#fb923c"/>
    </svg>`,
  },
  {
    id: 'mule_kick',
    name: 'Mule Kick — 3rd Weapon Slot & Ammo Recovery',
    short: 'MLK',
    color: '#10b981',
    svg: `<svg viewBox="0 0 24 24" fill="none">
      <rect x="4" y="5.5" width="16" height="3.2" rx="1" fill="#a7f3d0"/>
      <rect x="4" y="10.4" width="16" height="3.2" rx="1" fill="#6ee7b7"/>
      <rect x="4" y="15.3" width="16" height="3.2" rx="1" fill="#34d399"/>
    </svg>`,
  },
];

const AMMO_MOD_DISPLAY: Record<
  Exclude<AmmoModId, 'none'>,
  { label: string; color: string }
> = {
  dead_wire: { label: 'Dead Wire', color: '#38bdf8' },
  cryofreeze: { label: 'Cryofreeze', color: '#67e8f9' },
  napalm_burst: { label: 'Napalm', color: '#fb923c' },
  shatter_blast: { label: 'Shatter', color: '#facc15' },
};

const TIMED_POWERUPS: Array<{ type: PowerUpType; label: string; svg: string }> = [
  {
    type: 'insta_kill',
    label: 'INSTA-KILL',
    svg: `<svg class="ds-powerup-icon" viewBox="0 0 24 24" fill="none">
      <path d="M12 3C7.6 3 4 6.2 4 10.4C4 12.9 5.3 15 7.2 16.2V19.5C7.2 20.3 7.9 21 8.7 21H15.3C16.1 21 16.8 20.3 16.8 19.5V16.2C18.7 15 20 12.9 20 10.4C20 6.2 16.4 3 12 3Z" fill="rgba(239,68,68,0.22)" stroke="#fca5a5" stroke-width="1.8"/>
      <circle cx="9.2" cy="11" r="1.7" fill="#fef2f2"/>
      <circle cx="14.8" cy="11" r="1.7" fill="#fef2f2"/>
      <path d="M10 17.5V20.5M12 17.5V20.5M14 17.5V20.5" stroke="#fca5a5" stroke-width="1.5"/>
    </svg>`,
  },
  {
    type: 'double_points',
    label: 'DOUBLE POINTS',
    svg: `<svg class="ds-powerup-icon" viewBox="0 0 24 24" fill="none">
      <rect x="2.5" y="4" width="19" height="16" rx="2" fill="rgba(245,185,66,0.2)" stroke="#fbbf24" stroke-width="1.8"/>
      <text x="12" y="15.5" text-anchor="middle" fill="#fef3c7" font-size="11" font-weight="700" font-family="IBM Plex Mono, monospace">2X</text>
    </svg>`,
  },
  {
    type: 'fire_sale',
    label: 'FIRE SALE',
    svg: `<svg class="ds-powerup-icon" viewBox="0 0 24 24" fill="none">
      <path d="M3 11.5V4H10.5L20.5 14L13 21.5L3 11.5Z" fill="rgba(34,197,94,0.22)" stroke="#86efac" stroke-width="1.8"/>
      <circle cx="7.5" cy="8.5" r="1.5" fill="#dcfce7"/>
    </svg>`,
  },
];

const GRENADE_SVG = `<svg class="ds-equip-svg ds-grenade-icon" viewBox="0 0 20 22" fill="none" stroke="currentColor" stroke-width="1.6">
  <path d="M8 2H13L15 5" stroke-linecap="round"/>
  <rect x="7" y="4" width="5" height="3" fill="currentColor"/>
  <ellipse cx="9.5" cy="13.5" rx="5.8" ry="6.6" fill="currentColor" fill-opacity="0.24"/>
  <path d="M4.4 11.5H14.6M4.4 15.5H14.6M9.5 7V20" stroke-width="1.2"/>
</svg>`;

const MONKEY_SVG = `<svg class="ds-equip-svg ds-monkey-icon" viewBox="0 0 22 22" fill="none" stroke="currentColor" stroke-width="1.6">
  <circle cx="11" cy="11.5" r="6.2" fill="currentColor" fill-opacity="0.22"/>
  <circle cx="4.4" cy="10.5" r="2.1"/>
  <circle cx="17.6" cy="10.5" r="2.1"/>
  <path d="M8.5 5.6L11 2.5L13.5 5.6" stroke-linejoin="round"/>
  <circle cx="9" cy="10.8" r="1" fill="currentColor"/>
  <circle cx="13" cy="10.8" r="1" fill="currentColor"/>
  <path d="M8.5 14.2C9.5 15.2 12.5 15.2 13.5 14.2" stroke-linecap="round"/>
</svg>`;

const KEYBINDS_HTML = `
  <div class="ds-keybind-item"><span>Move</span><span class="ds-kbd">W A S D</span></div>
  <div class="ds-keybind-item"><span>Sprint</span><span class="ds-kbd">SHIFT</span></div>
  <div class="ds-keybind-item"><span>Crouch &amp; Sprint-Slide</span><span class="ds-kbd">C / CTRL</span></div>
  <div class="ds-keybind-item"><span>Jump &amp; Slide-Cancel</span><span class="ds-kbd">SPACE</span></div>
  <div class="ds-keybind-item"><span>Fire / Aim Down Sights</span><span class="ds-kbd">LMB / RMB</span></div>
  <div class="ds-keybind-item"><span>Reload / Melee Knife</span><span class="ds-kbd">R / V</span></div>
  <div class="ds-keybind-item"><span>Frag Grenade (Hold to Cook)</span><span class="ds-kbd">G</span></div>
  <div class="ds-keybind-item"><span>Monkey Bomb Decoy</span><span class="ds-kbd">T</span></div>
  <div class="ds-keybind-item"><span>Interact / Revive / Repair</span><span class="ds-kbd">F / E</span></div>
  <div class="ds-keybind-item"><span>Field Upgrade (Co-Op)</span><span class="ds-kbd">Q</span></div>
  <div class="ds-keybind-item"><span>Squad POV / Tac-Cam</span><span class="ds-kbd">1-4 / 5</span></div>
  <div class="ds-keybind-item"><span>AI Pilot Takeover / HUD</span><span class="ds-kbd">TAB / N</span></div>
  <div class="ds-keybind-item"><span>Switch Weapon</span><span class="ds-kbd">1 / 2 / 3 / SCROLL</span></div>
  <div class="ds-keybind-item"><span>Minimap / Pause</span><span class="ds-kbd">M / P / ESC</span></div>
  <div class="ds-keybind-item"><span>Fallback Look (No Lock)</span><span class="ds-kbd">DRAG / ARROWS</span></div>
`;

const DIFF_HELPER: Record<DifficultyMode, string> = {
  classic: 'Standard round scaling with 3 solo Quick Revives.',
  hardcore: 'Heavier undead hits, faster sprinters, unforgiving waves.',
};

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
  private fxArmorFlash!: HTMLElement;
  private fxDamageArc!: HTMLElement;
  private fxNuke!: HTMLElement;
  private fxRoundFlash!: HTMLElement;

  // Title controls
  private diffClassicBtn!: HTMLButtonElement;
  private diffHardcoreBtn!: HTMLButtonElement;
  private diffHelperEl!: HTMLElement;
  private titleAiBadgeEl!: HTMLElement;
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
  private missionCardEl!: HTMLElement;
  private missionTitleEl!: HTMLElement;
  private missionDetailEl!: HTMLElement;
  private missionBarFillEl!: HTMLElement;
  private squadStripEl!: HTMLElement;
  private squadCamEl!: HTMLElement;
  private squadCardEls: Array<{
    root: HTMLElement;
    call: HTMLElement;
    pts: HTMLElement;
    hp: HTMLElement;
    arm: HTMLElement;
    status: HTMLElement;
    meta: HTMLElement;
  }> = [];
  private prevSquadKeys: string[] = ['', '', '', ''];
  private prevSquadCamLabel = '';
  private prevMissionKey = '';
  private fieldPillEl!: HTMLElement;
  private fieldFillEl!: HTMLElement;
  private fieldTextEl!: HTMLElement;
  private prevFieldKey = '';

  // Top-center HUD (Boss Bar, Power-ups, Pointer Lock, Announcements)
  private pointerPillEl!: HTMLElement;
  private bossBarEl!: HTMLElement;
  private bossNameEl!: HTMLElement;
  private bossStatusEl!: HTMLElement;
  private bossArmorWrapEl!: HTMLElement;
  private bossArmorFillEl!: HTMLElement;
  private bossHpFillEl!: HTMLElement;
  private bossTelegraphEl!: HTMLElement;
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

  // Bottom-left HUD (Perks, Round Tally, Armor + HP + Stamina, Essence)
  private perkEls = new Map<PerkId, HTMLElement>();
  private roundDisplayEl!: HTMLElement;
  private roundTallySvg!: SVGSVGElement;
  private roundTallyStrokes: SVGPathElement[] = [];
  private roundNumEl!: HTMLElement;
  private hellhoundBadgeEl!: HTMLElement;
  private zombiesLeftValEl!: HTMLElement;
  private armorRowEl!: HTMLElement;
  private armorSegFills: HTMLElement[] = [];
  private armorValEl!: HTMLElement;
  private hpValEl!: HTMLElement;
  private hpFillEl!: HTMLElement;
  private staminaWrapEl!: HTMLElement;
  private staminaFillEl!: HTMLElement;
  private pointsValEl!: HTMLElement;
  private pointPopupsEl!: HTMLElement;

  // Bottom-right HUD (Weapon, PaP Tier, Ammo Mod, Mag/Reserve, Slots, Frag, Monkey, Posture)
  private weaponPanelEl!: HTMLElement;
  private slotEls: HTMLElement[] = [];
  private papBadgeEl!: HTMLElement;
  private ammoModEl!: HTMLElement;
  private weaponNameEl!: HTMLElement;
  private ammoMagEl!: HTMLElement;
  private ammoReserveEl!: HTMLElement;
  private reloadCueEl!: HTMLElement;
  private reloadWrapEl!: HTMLElement;
  private reloadFillEl!: HTMLElement;
  private posturePillEl!: HTMLElement;
  private grenadeCountEl!: HTMLElement;
  private grenadeGroupEl!: HTMLElement;
  private monkeyCountEl!: HTMLElement;
  private monkeyGroupEl!: HTMLElement;

  // Game Over scoreboard cells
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
  private prevEquipKey = '';
  private prevPostureKey = '';
  private prevHpKey = '';
  private prevArmorKey = '';
  private prevBossKey = '';
  private prevPromptKey = '';
  private prevStatsKey = '';
  private prevAiSummary = '';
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

    // 2. Sync settings controls & optional AI summary badge
    this.syncSettingsUI(state.settings);

    const aiLabel = state.aiSummaryLabel?.trim() || 'GEN 360 GRU';
    if (aiLabel !== this.prevAiSummary) {
      this.prevAiSummary = aiLabel;
      this.titleAiBadgeEl.textContent = aiLabel;
    }

    // 3. Game Over Scoreboard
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
    const lowHpIntensity = hpRatio < 0.48 ? (0.48 - hpRatio) / 0.48 : 0;
    const bloodAlpha = Math.max(
      0,
      Math.min(0.92, Math.max(state.hurtFlash, lowHpIntensity * 0.82))
    );
    this.fxBlood.style.opacity = bloodAlpha > 0.005 ? bloodAlpha.toFixed(3) : '0';
    this.fxBlood.classList.toggle('is-critical', hpRatio > 0 && hpRatio <= 0.3);

    const armorFlash = state.armorFlash ?? 0;
    this.fxArmorFlash.style.opacity =
      armorFlash > 0.01 ? Math.min(0.75, armorFlash).toFixed(3) : '0';

    if (state.damageDirection !== null && (state.hurtFlash > 0.03 || armorFlash > 0.03)) {
      const arcAlpha = Math.min(1, Math.max(state.hurtFlash, armorFlash) * 1.15);
      this.fxDamageArc.style.opacity = arcAlpha.toFixed(3);
      this.fxDamageArc.style.transform = `rotate(${state.damageDirection.toFixed(3)}rad)`;
    } else if (this.fxDamageArc.style.opacity !== '0') {
      this.fxDamageArc.style.opacity = '0';
    }

    this.fxNuke.style.opacity = state.nukeFlash > 0.005 ? state.nukeFlash.toFixed(3) : '0';
    this.fxRoundFlash.style.opacity =
      state.roundTransitionFlash > 0.005 ? state.roundTransitionFlash.toFixed(3) : '0';

    // 5. Top-left: Square Minimap + Clean Zone, Power & FPS below
    if (state.zoneName !== this.prevZone) {
      this.prevZone = state.zoneName;
      this.zoneNameEl.textContent = state.zoneName.toUpperCase();
    }
    if (state.powerOn !== this.prevPowerOn) {
      this.prevPowerOn = state.powerOn;
      this.powerPillEl.classList.toggle('is-online', state.powerOn);
      this.powerLabelEl.textContent = state.powerOn ? 'POWER ON' : 'POWER OFF';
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

    // 5b. v4 Squad Status Strip & 3-Step Mission Tracker (zero-innerHTML dirty-checked DOM updates)
    if (state.mission) {
      const wardenPct =
        state.mission.stage === 2 && state.activeBoss && state.activeBoss.maxHp > 0
          ? Math.round((1 - state.activeBoss.hp / state.activeBoss.maxHp) * 100)
          : state.mission.stage === 2
            ? 15
            : 100;
      const pct = state.mission.completed
        ? 100
        : state.mission.stage === 0
          ? 12
          : state.mission.stage === 1
            ? Math.round(((state.mission.relaysDone + state.mission.activeRelayProgress) / 3) * 100)
            : wardenPct;
      const mKey = `${state.mission.title}|${state.mission.detail}|${pct}`;
      if (mKey !== this.prevMissionKey) {
        this.prevMissionKey = mKey;
        this.missionCardEl.classList.add('is-visible');
        this.missionTitleEl.textContent = state.mission.title;
        this.missionDetailEl.textContent = state.mission.detail;
        this.missionBarFillEl.style.width = `${Math.max(4, Math.min(100, pct))}%`;
      }
    } else if (this.prevMissionKey !== '') {
      this.prevMissionKey = '';
      this.missionCardEl.classList.remove('is-visible');
    }

    if (state.squad && state.squad.length > 0) {
      this.squadStripEl.classList.add('is-visible');
      const camLabel = state.cameraLabel ?? 'CO-OP SQUAD • [Q] AETHER SHROUD';
      if (camLabel !== this.prevSquadCamLabel) {
        this.prevSquadCamLabel = camLabel;
        this.squadCamEl.textContent = camLabel;
      }
      const roleColors: Record<string, string> = {
        alpha: '#38bdf8',
        bravo: '#34d399',
        charlie: '#f59e0b',
        delta: '#a855f7',
      };
      for (let i = 0; i < this.squadCardEls.length; i++) {
        const card = this.squadCardEls[i];
        const m = state.squad[i];
        if (!m) {
          card.root.style.display = 'none';
          continue;
        }
        card.root.style.display = '';
        const hpPct = Math.max(0, Math.min(100, Math.round((m.hp / Math.max(1, m.maxHp)) * 100)));
        const armPct = Math.max(0, Math.min(100, Math.round((m.armor / Math.max(1, m.maxArmor)) * 100)));
        const fldPct = Math.round(m.fieldCharge * 100);
        const bleedSec = Math.round(m.bleedoutFrac * 30);
        const key = `${m.activeCam ? 1 : 0}|${m.isDowned ? 1 : 0}|${m.fieldActive ? 1 : 0}|${m.points}|${hpPct}|${armPct}|${fldPct}|${m.kills}|${bleedSec}|${m.weaponName}|${m.papTier}`;
        if (key === this.prevSquadKeys[i]) continue;
        this.prevSquadKeys[i] = key;

        const c = roleColors[m.role] ?? '#38bdf8';
        card.root.style.setProperty('--sq-accent', c);
        card.root.classList.toggle('is-cam', Boolean(m.activeCam));
        card.root.classList.toggle('is-downed', Boolean(m.isDowned));
        card.call.textContent = `[${m.index + 1}] ${m.callsign}${m.isHuman ? ' (YOU)' : ''}`;
        card.pts.textContent = `$${m.points}`;
        card.hp.style.width = `${hpPct}%`;
        card.arm.style.width = `${armPct}%`;
        card.status.textContent = m.isDowned
          ? bleedSec <= 0
            ? 'BLED OUT'
            : `DOWNED ${bleedSec}s`
          : m.fieldActive
            ? m.fieldUpgradeLabel
            : `${m.weaponName}${m.papTier > 0 ? ` +${m.papTier}` : ''}`;
        card.meta.textContent = `${m.kills}K • ${fldPct}%`;
      }
    } else if (this.prevSquadCamLabel !== '') {
      this.prevSquadCamLabel = '';
      this.squadStripEl.classList.remove('is-visible');
    }

    // 6. Top-center: Pointer-lock pill, Boss Bar, Power-ups, Announcement
    const showPointerPill = !state.pointerLocked && state.phase === 'playing';
    if (showPointerPill !== this.prevPointerLocked) {
      this.prevPointerLocked = showPointerPill;
      this.pointerPillEl.classList.toggle('is-visible', showPointerPill);
    }
    this.syncBossBar(state.activeBoss ?? null);
    this.syncPowerUps(state.activePowerUps);
    this.tickAnnouncements(now);

    // 7. Center: Crosshair, Hitmarker, Grenade Cook, Floating Interact Prompt, Downed Bar
    this.crosshairEl.style.opacity = state.isAds || state.isDowned || state.isTacCam ? '0' : '1';
    this.weaponPanelEl.style.opacity = state.isTacCam ? '0' : '1';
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

    // 8. Bottom-left: 8-Perk Row, Chalk Round Counter, 3-Plate Armor + HP + Stamina, Essence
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

    // Armor (3 segments)
    const armor = Math.max(0, state.armor ?? 0);
    const maxArmor = Math.max(1, state.maxArmor ?? 150);
    const armorFlashOn = armorFlash > 0.05;
    const armorKey = `${Math.round(armor)}/${Math.round(maxArmor)}:${armorFlashOn ? 1 : 0}`;
    if (armorKey !== this.prevArmorKey) {
      this.prevArmorKey = armorKey;
      const plateSize = maxArmor / 3;
      for (let i = 0; i < 3; i++) {
        const segFill = Math.max(0, Math.min(1, (armor - i * plateSize) / plateSize));
        this.armorSegFills[i].style.width = `${(segFill * 100).toFixed(1)}%`;
      }
      this.armorRowEl.classList.toggle('is-empty', armor <= 0.5);
      this.armorRowEl.classList.toggle('is-flashing', armorFlashOn);
      this.armorValEl.textContent = String(Math.ceil(armor));
    }

    // Health & Stamina
    const hpRounded = Math.ceil(state.hp);
    const maxHpRounded = Math.round(state.maxHp);
    const hpKey = `${hpRounded}/${maxHpRounded}`;
    if (hpKey !== this.prevHpKey) {
      this.prevHpKey = hpKey;
      this.hpValEl.textContent = String(hpRounded);
      this.hpFillEl.style.width = `${(hpRatio * 100).toFixed(1)}%`;
      this.hpFillEl.classList.toggle('is-warn', hpRatio <= 0.45 && hpRatio > 0.25);
      this.hpFillEl.classList.toggle('is-danger', hpRatio <= 0.25);
    }

    const stamClamped = Math.max(0, Math.min(1, state.staminaRatio));
    this.staminaWrapEl.classList.toggle('is-visible', stamClamped < 0.99);
    this.staminaFillEl.style.width = `${(stamClamped * 100).toFixed(1)}%`;

    // Essence / Points
    const pts = Math.floor(state.points);
    if (pts !== this.prevPoints) {
      this.prevPoints = pts;
      this.pointsValEl.textContent = pts.toLocaleString();
    }

    // 9. Bottom-right: Weapon Name, PaP Tier I/II/III, Ammo Mod, Mag/Reserve, Slots, Equipment, Posture
    const papTier: 0 | 1 | 2 | 3 =
      state.weaponPapTier ?? (state.weaponUpgraded ? 1 : 0);
    const ammoMod: AmmoModId = state.weaponAmmoMod ?? 'none';
    const weaponKey = `${state.weaponName}|${papTier}|${ammoMod}`;
    if (weaponKey !== this.prevWeaponKey) {
      this.prevWeaponKey = weaponKey;
      this.weaponNameEl.textContent = state.weaponName;
      this.weaponPanelEl.dataset.papTier = String(papTier);

      if (papTier > 0) {
        this.papBadgeEl.classList.add('is-visible');
        this.papBadgeEl.dataset.tier = String(papTier);
        this.papBadgeEl.textContent = papTier === 1 ? 'I' : papTier === 2 ? 'II' : 'III';
      } else {
        this.papBadgeEl.classList.remove('is-visible');
        this.papBadgeEl.dataset.tier = '0';
        this.papBadgeEl.textContent = '';
      }

      if (ammoMod !== 'none') {
        const meta = AMMO_MOD_DISPLAY[ammoMod];
        this.ammoModEl.classList.add('is-visible');
        this.ammoModEl.style.setProperty('--mod-color', meta.color);
        this.ammoModEl.textContent = meta.label;
      } else {
        this.ammoModEl.classList.remove('is-visible');
        this.ammoModEl.textContent = '';
      }
    }

    const slotsKey = state.weaponSlots
      .map((sl) => {
        const tier = sl.papTier ?? (sl.upgraded ? 1 : 0);
        return `${sl.name}:${tier}:${sl.active ? 1 : 0}`;
      })
      .join('|');
    if (slotsKey !== this.prevSlotsKey) {
      this.prevSlotsKey = slotsKey;
      for (let i = 0; i < this.slotEls.length; i++) {
        const chip = this.slotEls[i];
        const slot = state.weaponSlots[i];
        if (slot) {
          const tier = slot.papTier ?? (slot.upgraded ? 1 : 0);
          chip.classList.add('is-present');
          chip.classList.toggle('is-active', slot.active);
          chip.dataset.papTier = String(tier);
          chip.textContent = `${i + 1}`;
          chip.title = `[${i + 1}] ${slot.name}`;
        } else {
          chip.classList.remove('is-present', 'is-active');
          chip.dataset.papTier = '0';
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
        state.ammoInMag === 0 ? '[R] RELOAD' : '[R] LOW AMMO';
    }

    this.reloadWrapEl.classList.toggle('is-active', state.isReloading);
    if (state.isReloading) {
      const pct = Math.max(0, Math.min(100, state.reloadProgress * 100));
      this.reloadFillEl.style.width = `${pct.toFixed(1)}%`;
    }

    // Posture indicator (SLIDE / CROUCH)
    const posture = state.isSliding ? 'SLIDE' : state.isCrouching ? 'CROUCH' : '';
    if (posture !== this.prevPostureKey) {
      this.prevPostureKey = posture;
      this.posturePillEl.classList.toggle('is-visible', posture !== '');
      this.posturePillEl.classList.toggle('is-sliding', posture === 'SLIDE');
      this.posturePillEl.textContent = posture;
    }

    // Frags & Monkey Bombs
    const monkeys = Math.max(0, state.monkeyBombs ?? 0);
    const equipKey = `${state.grenades}:${state.cookingGrenade ? 1 : 0}:${monkeys}`;
    if (equipKey !== this.prevEquipKey) {
      this.prevEquipKey = equipKey;
      this.grenadeCountEl.textContent = String(Math.max(0, state.grenades));
      this.grenadeGroupEl.classList.toggle('is-empty', state.grenades <= 0);
      this.grenadeGroupEl.classList.toggle('is-cooking', state.cookingGrenade);

      this.monkeyCountEl.textContent = String(monkeys);
      this.monkeyGroupEl.classList.toggle('is-empty', monkeys <= 0);
      this.monkeyGroupEl.classList.toggle('is-ready', monkeys > 0);
    }

    // Field Upgrade [Q] Pill (Squad / Co-Op Modes)
    if (state.fieldUpgrade) {
      const pct = Math.max(0, Math.min(100, Math.round(state.fieldUpgrade.charge * 100)));
      const ready = pct >= 100 && !state.fieldUpgrade.active;
      const fKey = `${state.fieldUpgrade.label}|${pct}|${state.fieldUpgrade.active ? 1 : 0}`;
      if (fKey !== this.prevFieldKey) {
        this.prevFieldKey = fKey;
        this.fieldPillEl.classList.add('is-visible');
        this.fieldPillEl.classList.toggle('is-ready', ready);
        this.fieldPillEl.classList.toggle('is-active', state.fieldUpgrade.active);
        this.fieldFillEl.style.width = `${state.fieldUpgrade.active ? 100 : pct}%`;
        this.fieldTextEl.textContent = state.fieldUpgrade.active
          ? 'ACTIVE'
          : ready
            ? 'READY'
            : `${pct}%`;
        this.fieldPillEl.title = `${state.fieldUpgrade.label} [Q]`;
      }
    } else if (this.prevFieldKey !== '') {
      this.prevFieldKey = '';
      this.fieldPillEl.classList.remove('is-visible', 'is-ready', 'is-active');
    }
  }

  public pushPointEvent(amount: number, label?: string, isNegative?: boolean): void {
    const neg = Boolean(isNegative) || amount < 0;
    const absVal = Math.abs(Math.round(amount));
    if (absVal === 0 && !label) return;

    while (this.pointPopupsEl.childElementCount >= 8) {
      const first = this.pointPopupsEl.firstElementChild;
      if (first) first.remove();
      else break;
    }

    const el = document.createElement('div');
    const isBonus =
      !neg &&
      Boolean(label) &&
      (label!.toUpperCase().includes('HEAD') ||
        label!.toUpperCase().includes('MELEE') ||
        label!.toUpperCase().includes('BOSS') ||
        absVal >= 100);
    el.className = `ds-point-popup${neg ? ' is-negative' : ''}${isBonus ? ' is-bonus' : ''}`;
    el.style.left = `${Math.floor(Math.random() * 14)}px`;
    el.style.bottom = `${2 + Math.floor(Math.random() * 8)}px`;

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
    }, 1150);
    this.popupTimers.add(timerId);
  }

  public pushAnnouncement(ev: AnnouncementEvent): void {
    const durationMs = Math.max(900, (ev.duration || 2.8) * 1000);
    const now = nowMs();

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
      <div class="ds-perk-badge" data-perk="${p.id}" title="${p.name}" style="--perk-color:${p.color}">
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

    const squadCardsMarkup = [0, 1, 2, 3]
      .map(
        (idx) => `
          <div id="hud-squad-card-${idx}" class="ds-squad-card">
            <div class="ds-squad-head">
              <span class="ds-squad-call"></span>
              <span class="ds-squad-pts"></span>
            </div>
            <div class="ds-squad-bars">
              <div class="ds-squad-bar"><span class="is-hp"></span></div>
              <div class="ds-squad-bar"><span class="is-arm"></span></div>
            </div>
            <div class="ds-squad-foot">
              <span class="ds-squad-status"></span>
              <span class="ds-squad-meta"></span>
            </div>
          </div>`
      )
      .join('');

    return `
      <!-- Full-screen FX Layer -->
      <div class="ds-fx-layer">
        <div id="fx-blood-vignette" class="ds-blood-vignette"></div>
        <div id="fx-armor-flash" class="ds-armor-flash"></div>
        <div id="fx-damage-arc" class="ds-damage-arc-wrap">
          <svg class="ds-damage-arc-svg" viewBox="0 0 240 240" fill="none">
            <path d="M 78 34 A 96 96 0 0 1 162 34 L 152 49 A 78 78 0 0 0 88 49 Z" fill="rgba(220, 38, 38, 0.92)"/>
            <path d="M 111 22 L 120 10 L 129 22 Z" fill="#fca5a5"/>
          </svg>
        </div>
        <div id="fx-nuke-flash" class="ds-nuke-flash"></div>
        <div id="fx-round-flash" class="ds-round-flash"></div>
      </div>

      <!-- 1. TITLE SCREEN (Clean Left-Rail CoD Lobby over Live 3D Bunker) -->
      <section id="screen-title" class="ds-screen ds-screen-interactive ds-screen-title is-active" aria-label="Dead Sector Main Menu">
        <div class="ds-lobby-rail">
          <header class="ds-lobby-brand">
            <h1 class="ds-logo">DEAD <span class="ds-logo-accent">SECTOR</span></h1>
            <div class="ds-logo-rule" aria-hidden="true"></div>
            <p class="ds-logo-kicker">ZOMBIES</p>
          </header>

          <nav class="ds-rail-menu" aria-label="Primary Lobby Actions">
            <button type="button" id="btn-deploy" class="ds-rail-item is-primary">
              <span class="ds-rail-label">PLAY SOLO</span>
            </button>

            <button type="button" id="btn-deploy-coop3" class="ds-rail-item is-ai">
              <span class="ds-rail-label">CO-OP WITH 3 AI</span>
            </button>

            <div class="ds-rail-split">
              <button type="button" id="btn-deploy-squad-ai" class="ds-rail-item is-ai is-compact">
                <span class="ds-rail-label">4-AI SQUAD</span>
              </button>
              <button type="button" id="btn-deploy-ai" class="ds-rail-item is-compact">
                <span class="ds-rail-label">SOLO AI</span>
              </button>
            </div>

            <div class="ds-diff-block">
              <div class="ds-diff-header">
                <span class="ds-diff-label">DIFFICULTY</span>
                <div class="ds-diff-segment" role="group" aria-label="Difficulty Mode">
                  <button type="button" id="btn-diff-classic" class="ds-diff-seg-btn is-selected" data-diff="classic">CLASSIC</button>
                  <button type="button" id="btn-diff-hardcore" class="ds-diff-seg-btn" data-diff="hardcore">HARDCORE</button>
                </div>
              </div>
              <p id="title-diff-helper" class="ds-diff-helper">${DIFF_HELPER.classic}</p>
            </div>

            <button type="button" id="btn-manual-open" class="ds-rail-item">
              <span class="ds-rail-label">CONTROLS &amp; SETTINGS</span>
            </button>
          </nav>

          <div class="ds-lobby-hints">
            <span>WASD Move</span>
            <span>LMB Fire</span>
            <span>C Slide</span>
            <span>F Interact</span>
            <span>Q Field</span>
            <span>1-5 Cam</span>
          </div>
        </div>

        <aside class="ds-lobby-card" aria-label="Active Match Info">
          <div class="ds-lobby-card-row">
            <span class="ds-lobby-card-key">MAP</span>
            <span class="ds-lobby-card-val">BUNKER 04</span>
            <span class="ds-lobby-card-sub">6 Sectors</span>
          </div>
          <div class="ds-lobby-card-divider"></div>
          <div class="ds-lobby-card-row">
            <span class="ds-lobby-card-key">AI SQUAD</span>
            <span id="hud-ai-badge" class="ds-lobby-card-badge">GEN 360 v4 TarMAC</span>
          </div>
        </aside>
      </section>

      <!-- Controls & Settings Modal -->
      <div id="manual-modal" class="ds-manual-modal" role="dialog" aria-modal="true" aria-label="Controls and Settings">
        <div class="ds-manual-box">
          <div class="ds-manual-top">
            <div>
              <h2 class="ds-manual-title">CONTROLS &amp; SETTINGS</h2>
              <p class="ds-manual-sub">Keybinds, sensitivity, audio, and Bunker 04 survival overview</p>
            </div>
            <button type="button" id="btn-manual-close" class="ds-btn ds-btn-ghost">CLOSE [ESC]</button>
          </div>

          <div class="ds-manual-settings">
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

          <div class="ds-manual-grid">
            <div>
              <div class="ds-section-label">Keybinds</div>
              <div class="ds-keybind-list">${KEYBINDS_HTML}</div>
            </div>
            <div>
              <div class="ds-section-label">Bunker 04 Survival Guide</div>
              <ul class="ds-tips-list">
                <li><strong>Point Economy:</strong> Soften early zombies with body shots and finish with <strong>Knife [V] (+130)</strong> or <strong>Headshots (+100)</strong>. Hold <strong>[F]</strong> at broken windows to board planks.</li>
                <li><strong>Armor &amp; Benches:</strong> Replenish 3-segment cyan armor plates at Armor Benches in Spawn Courtyard and Containment Lab to absorb heavy hits.</li>
                <li><strong>6 Sectors &amp; Power:</strong> Open blast doors into West Armory, East Mess Hall, Generator Hall, North Reactor Yard, and Containment Lab. Pull the Generator Power Switch to enable perks and Pack-a-Punch.</li>
                <li><strong>8 Perk-a-Cola Machines:</strong> Combine <strong>Juggernog (250 HP)</strong>, <strong>Speed Cola</strong>, <strong>Double Tap II</strong>, <strong>Stamin-Up</strong>, <strong>PhD Slider</strong>, <strong>Deadshot</strong>, and <strong>Mule Kick (3rd weapon)</strong>.</li>
                <li><strong>Pack-a-Punch I–III &amp; Ammo Mods:</strong> Upgrade weapons up to Tier III and infuse elemental mods (<strong>Dead Wire</strong>, <strong>Cryofreeze</strong>, <strong>Napalm</strong>, <strong>Shatter</strong>).</li>
                <li><strong>Bosses &amp; Decoys:</strong> Watch boss telegraphs and break armor plates to expose weakpoints. Toss <strong>Monkey Bombs [T]</strong> to pull hordes away while reviving or reloading.</li>
              </ul>
            </div>
          </div>
        </div>
      </div>

      <!-- 2. IN-GAME COMBAT HUD (Frameless Call of Duty Zombies Style) -->
      <section id="screen-hud" class="ds-screen ds-screen-hud" aria-label="Combat HUD">
        <!-- Top-Left: Clean Square Minimap + Zone, Power & FPS below -->
        <div class="ds-hud-top-left">
          <div id="hud-minimap-frame" class="ds-minimap-frame">
            <canvas id="hud-minimap" class="ds-minimap-canvas" width="344" height="344"></canvas>
            <span class="ds-minimap-key">[M]</span>
          </div>

          <div class="ds-zone-cluster">
            <div id="hud-zone-name" class="ds-zone-name">SPAWN COURTYARD</div>
            <div class="ds-zone-meta">
              <span id="hud-power-pill" class="ds-power-pill">
                <svg class="ds-power-icon" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true">
                  <path d="M9.4 1.5L3.4 9H7.6L6.6 14.5L12.6 7H8.4L9.4 1.5Z"/>
                </svg>
                <span id="hud-power-label">POWER OFF</span>
              </span>
              <span class="ds-meta-dot" aria-hidden="true">&bull;</span>
              <span id="hud-fps" class="ds-fps-tag">60 FPS</span>
            </div>
          </div>

          <div id="hud-mission-card" class="ds-mission-card">
            <div id="hud-mission-title" class="ds-mission-title">STEP 1 // RESTORE GRID POWER</div>
            <div id="hud-mission-detail" class="ds-mission-detail"></div>
            <div class="ds-mission-track"><div id="hud-mission-fill" class="ds-mission-fill"></div></div>
          </div>

          <div id="hud-squad-strip" class="ds-squad-strip">
            <div id="hud-squad-cam" class="ds-squad-cam-pill"></div>
            <div class="ds-squad-grid">${squadCardsMarkup}</div>
          </div>
        </div>

        <!-- Top-Center: Pointer Lock Hint, Boss Health/Armor Bar, Power-Ups, Announcements -->
        <div class="ds-hud-top-center">
          <div id="hud-pointer-pill" class="ds-pointer-pill">
            Click viewport to lock aim &bull; [P] Pause
          </div>

          <div id="hud-boss-bar" class="ds-boss-bar" aria-live="polite">
            <div class="ds-boss-header">
              <div class="ds-boss-identity">
                <svg class="ds-boss-icon" viewBox="0 0 20 20" fill="none" aria-hidden="true">
                  <path d="M10 2L18 16.5H2L10 2Z" fill="rgba(220,38,38,0.28)" stroke="#ef4444" stroke-width="1.6" stroke-linejoin="round"/>
                  <path d="M10 7.5V11.5M10 13.8V14.8" stroke="#fecaca" stroke-width="1.8" stroke-linecap="round"/>
                </svg>
                <span id="hud-boss-name" class="ds-boss-name">PANZER SOLDAT</span>
              </div>
              <span id="hud-boss-status" class="ds-boss-status">ARMORED</span>
            </div>

            <div id="hud-boss-armor-wrap" class="ds-boss-armor-track">
              <div id="hud-boss-armor-fill" class="ds-boss-armor-fill"></div>
              <div class="ds-boss-armor-ticks" aria-hidden="true">
                <span></span><span></span><span></span>
              </div>
            </div>

            <div class="ds-boss-hp-track">
              <div id="hud-boss-hp-fill" class="ds-boss-hp-fill"></div>
            </div>

            <div id="hud-boss-telegraph" class="ds-boss-telegraph"></div>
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

        <!-- Clean Floating CoD Interact Prompt -->
        <div id="hud-prompt" class="ds-prompt">
          <div class="ds-prompt-line">
            <span id="hud-prompt-key" class="ds-prompt-key">F</span>
            <span id="hud-prompt-label" class="ds-prompt-label"></span>
            <span id="hud-prompt-cost" class="ds-prompt-cost"></span>
          </div>
          <div id="hud-prompt-sub" class="ds-prompt-sub"></div>
          <div id="hud-prompt-hold-wrap" class="ds-prompt-hold-wrap">
            <div id="hud-prompt-hold-fill" class="ds-prompt-hold-fill"></div>
          </div>
        </div>

        <!-- Last Stand / Quick Revive Bar -->
        <div id="hud-downed" class="ds-downed-panel">
          <div class="ds-downed-title">SELF-REVIVING</div>
          <div class="ds-downed-bar-bg">
            <div id="hud-downed-fill" class="ds-downed-bar-fill"></div>
          </div>
        </div>

        <!-- Bottom-Left: 8-Perk Row + Chalk Round Tally + Frameless Armor/HP + Essence -->
        <div class="ds-hud-bottom-left">
          <div id="hud-perks" class="ds-perks-row">${perksHtml}</div>

          <div class="ds-bl-main">
            <div class="ds-round-col">
              <div id="hud-round" class="ds-round-display" aria-label="Current Round">
                <svg id="hud-round-tally" class="ds-round-tally-svg" viewBox="0 0 116 80">
                  <defs>
                    <filter id="ds-chalk-rough" x="-15%" y="-15%" width="130%" height="130%">
                      <feTurbulence type="fractalNoise" baseFrequency="0.18" numOctaves="2" result="noise"/>
                      <feDisplacementMap in="SourceGraphic" in2="noise" scale="2.2" xChannelSelector="R" yChannelSelector="G"/>
                    </filter>
                  </defs>
                  <g filter="url(#ds-chalk-rough)">
                    <path class="ds-tally-stroke" d="M 19 9 Q 16 40 12 71"/>
                    <path class="ds-tally-stroke" d="M 41 8 Q 38 39 34 72"/>
                    <path class="ds-tally-stroke" d="M 63 10 Q 60 42 56 70"/>
                    <path class="ds-tally-stroke" d="M 85 9 Q 82 38 78 72"/>
                    <path class="ds-tally-stroke" d="M 6 60 Q 51 40 103 18"/>
                  </g>
                </svg>
                <span id="hud-round-num" class="ds-round-num">1</span>
              </div>

              <div class="ds-round-sub">
                <span id="hud-hellhound-badge" class="ds-hellhound-badge">HELLHOUNDS</span>
                <span class="ds-zombies-left"><strong id="hud-zombies-left">0</strong> LEFT</span>
              </div>
            </div>

            <div class="ds-vitals-cluster">
              <!-- 3-Segment Cyan Armor Plate Bar -->
              <div id="hud-armor-row" class="ds-armor-row">
                <svg class="ds-armor-shield" viewBox="0 0 16 18" fill="none" aria-hidden="true">
                  <path d="M8 1.2L2 3.8V8.8C2 12.6 4.6 15.8 8 16.8C11.4 15.8 14 12.6 14 8.8V3.8L8 1.2Z" fill="rgba(56,189,248,0.28)" stroke="#38bdf8" stroke-width="1.4"/>
                </svg>
                <div class="ds-armor-segments">
                  <div class="ds-armor-seg"><div id="hud-armor-seg-0" class="ds-armor-seg-fill"></div></div>
                  <div class="ds-armor-seg"><div id="hud-armor-seg-1" class="ds-armor-seg-fill"></div></div>
                  <div class="ds-armor-seg"><div id="hud-armor-seg-2" class="ds-armor-seg-fill"></div></div>
                </div>
                <span id="hud-armor-val" class="ds-armor-val">0</span>
              </div>

              <!-- Frameless White-to-Crimson HP Bar -->
              <div class="ds-hp-row">
                <div class="ds-hp-bar-bg">
                  <div id="hud-hp-fill" class="ds-hp-bar-fill"></div>
                </div>
                <span id="hud-hp-val" class="ds-hp-val">100</span>
              </div>

              <!-- Slim Auto-Hide Stamina Bar -->
              <div id="hud-stamina-wrap" class="ds-stamina-bg">
                <div id="hud-stamina-fill" class="ds-stamina-fill"></div>
              </div>

              <!-- Essence / Points Counter + Rising Score Feed -->
              <div class="ds-points-anchor">
                <div id="hud-point-popups" class="ds-point-popups"></div>
                <span class="ds-essence-diamond" aria-hidden="true"></span>
                <span id="hud-points" class="ds-points-value">500</span>
              </div>
            </div>
          </div>
        </div>

        <!-- Bottom-Right: Frameless CoD Weapon, PaP Tier, Ammo Mod, Mag/Reserve & Equipment -->
        <div class="ds-hud-bottom-right">
          <div id="hud-weapon-panel" class="ds-weapon-panel" data-pap-tier="0">
            <div class="ds-weapon-title-row">
              <span id="hud-ammo-mod" class="ds-ammo-mod"></span>
              <span id="hud-pap-badge" class="ds-pap-badge" data-tier="0"></span>
              <span id="hud-weapon-name" class="ds-weapon-name">M1911</span>
            </div>

            <div class="ds-ammo-row">
              <span id="hud-ammo-mag" class="ds-ammo-mag">8</span>
              <span class="ds-ammo-sep">/</span>
              <span id="hud-ammo-reserve" class="ds-ammo-reserve">80</span>
            </div>

            <div id="hud-reload-cue" class="ds-reload-cue">[R] RELOAD</div>

            <div id="hud-reload-wrap" class="ds-reload-bar-bg">
              <div id="hud-reload-fill" class="ds-reload-bar-fill"></div>
            </div>

            <div class="ds-tactical-footer">
              <span id="hud-posture-pill" class="ds-posture-pill"></span>

              <div class="ds-slots-row" aria-label="Weapon Slots">
                <span id="hud-slot-0" class="ds-slot-chip"></span>
                <span id="hud-slot-1" class="ds-slot-chip"></span>
                <span id="hud-slot-2" class="ds-slot-chip"></span>
              </div>

              <div class="ds-equip-divider" aria-hidden="true"></div>

              <div id="hud-grenades-row" class="ds-equip-pill" title="Frag Grenades [G]">
                ${GRENADE_SVG}
                <span id="hud-grenade-count" class="ds-equip-count">2</span>
                <span class="ds-equip-key">G</span>
              </div>

              <div id="hud-monkeys-row" class="ds-equip-pill is-monkey is-empty" title="Monkey Bombs [T]">
                ${MONKEY_SVG}
                <span id="hud-monkey-count" class="ds-equip-count">0</span>
                <span class="ds-equip-key">T</span>
              </div>

              <div id="hud-field-pill" class="ds-field-pill" title="Field Upgrade [Q]">
                <div id="hud-field-fill" class="ds-field-fill"></div>
                <span id="hud-field-text" class="ds-field-text">25%</span>
                <span class="ds-equip-key">Q</span>
              </div>
            </div>
          </div>
        </div>
      </section>

      <!-- 3. PAUSE OVERLAY (Left-Rail CoD Pause Menu) -->
      <section id="screen-pause" class="ds-screen ds-screen-interactive ds-screen-pause" aria-label="Pause Menu">
        <div class="ds-pause-layout">
          <div class="ds-pause-rail">
            <div class="ds-pause-brand">
              <h2 class="ds-pause-title">PAUSED</h2>
              <span class="ds-pause-sub">BUNKER 04</span>
            </div>

            <div class="ds-pause-actions">
              <button type="button" id="btn-resume" class="ds-rail-item is-primary">
                <span class="ds-rail-label">RESUME</span>
                <span class="ds-rail-meta">ESC</span>
              </button>
              <button type="button" id="btn-restart" class="ds-rail-item">
                <span class="ds-rail-label">RESTART MATCH</span>
              </button>
              <button type="button" id="btn-pause-title" class="ds-rail-item">
                <span class="ds-rail-label">MAIN MENU</span>
              </button>
            </div>
          </div>

          <div class="ds-pause-panel">
            <div class="ds-pause-col">
              <div class="ds-section-label">Settings</div>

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
              <div class="ds-section-label">Controls</div>
              <div class="ds-keybind-list">${KEYBINDS_HTML}</div>
            </div>
          </div>
        </div>
      </section>

      <!-- 4. GAME OVER POST-MATCH SCOREBOARD -->
      <section id="screen-gameover" class="ds-screen ds-screen-interactive ds-screen-gameover" aria-label="Game Over Scoreboard">
        <div class="ds-gameover-card">
          <div class="ds-gameover-head">
            <h2 class="ds-gameover-title">GAME OVER</h2>
            <p id="go-survived" class="ds-gameover-survived">YOU SURVIVED 1 ROUND</p>
          </div>

          <div class="ds-scoreboard-hero">
            <div class="ds-hero-stat">
              <span class="ds-stat-label">Round Reached</span>
              <span id="stat-round" class="ds-hero-val is-crimson">1</span>
            </div>
            <div class="ds-hero-stat">
              <span class="ds-stat-label">Eliminations</span>
              <span id="stat-kills" class="ds-hero-val">0</span>
            </div>
            <div class="ds-hero-stat">
              <span class="ds-stat-label">Bosses Eliminated</span>
              <span id="stat-bosses" class="ds-hero-val is-gold">0</span>
            </div>
            <div class="ds-hero-stat">
              <span class="ds-stat-label">Total Essence</span>
              <span id="stat-points" class="ds-hero-val is-gold">0</span>
            </div>
          </div>

          <div class="ds-debrief-grid">
            <div class="ds-stat-cell"><span class="ds-stat-label">Headshots</span><span id="stat-headshots" class="ds-stat-value">0 (0%)</span></div>
            <div class="ds-stat-cell"><span class="ds-stat-label">Accuracy</span><span id="stat-accuracy" class="ds-stat-value">0%</span></div>
            <div class="ds-stat-cell"><span class="ds-stat-label">Melee Kills</span><span id="stat-melee" class="ds-stat-value">0</span></div>
            <div class="ds-stat-cell"><span class="ds-stat-label">Time Survived</span><span id="stat-time" class="ds-stat-value">00:00</span></div>
            <div class="ds-stat-cell"><span class="ds-stat-label">Doors Opened</span><span id="stat-doors" class="ds-stat-value">0</span></div>
            <div class="ds-stat-cell"><span class="ds-stat-label">Barriers Repaired</span><span id="stat-barriers" class="ds-stat-value">0</span></div>
            <div class="ds-stat-cell"><span class="ds-stat-label">Mystery Box Rolls</span><span id="stat-box" class="ds-stat-value">0</span></div>
            <div class="ds-stat-cell"><span class="ds-stat-label">Pack-a-Punches</span><span id="stat-pap" class="ds-stat-value">0</span></div>
            <div class="ds-stat-cell"><span class="ds-stat-label">Downs</span><span id="stat-downs" class="ds-stat-value">0</span></div>
          </div>

          <div class="ds-gameover-actions">
            <button type="button" id="btn-play-again" class="ds-btn ds-btn-primary">PLAY AGAIN</button>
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
    this.fxArmorFlash = this.q('#fx-armor-flash');
    this.fxDamageArc = this.q('#fx-damage-arc');
    this.fxNuke = this.q('#fx-nuke-flash');
    this.fxRoundFlash = this.q('#fx-round-flash');

    this.diffClassicBtn = this.q<HTMLButtonElement>('#btn-diff-classic');
    this.diffHardcoreBtn = this.q<HTMLButtonElement>('#btn-diff-hardcore');
    this.diffHelperEl = this.q('#title-diff-helper');
    this.titleAiBadgeEl = this.q('#hud-ai-badge');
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
    this.missionCardEl = this.q('#hud-mission-card');
    this.missionTitleEl = this.q('#hud-mission-title');
    this.missionDetailEl = this.q('#hud-mission-detail');
    this.missionBarFillEl = this.q('#hud-mission-fill');
    this.squadStripEl = this.q('#hud-squad-strip');
    this.squadCamEl = this.q('#hud-squad-cam');
    this.squadCardEls = [0, 1, 2, 3].map((idx) => {
      const root = this.q(`#hud-squad-card-${idx}`);
      return {
        root,
        call: root.querySelector('.ds-squad-call') as HTMLElement,
        pts: root.querySelector('.ds-squad-pts') as HTMLElement,
        hp: root.querySelector('.is-hp') as HTMLElement,
        arm: root.querySelector('.is-arm') as HTMLElement,
        status: root.querySelector('.ds-squad-status') as HTMLElement,
        meta: root.querySelector('.ds-squad-meta') as HTMLElement,
      };
    });

    this.pointerPillEl = this.q('#hud-pointer-pill');
    this.bossBarEl = this.q('#hud-boss-bar');
    this.bossNameEl = this.q('#hud-boss-name');
    this.bossStatusEl = this.q('#hud-boss-status');
    this.bossArmorWrapEl = this.q('#hud-boss-armor-wrap');
    this.bossArmorFillEl = this.q('#hud-boss-armor-fill');
    this.bossHpFillEl = this.q('#hud-boss-hp-fill');
    this.bossTelegraphEl = this.q('#hud-boss-telegraph');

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

    this.armorRowEl = this.q('#hud-armor-row');
    this.armorSegFills = [
      this.q('#hud-armor-seg-0'),
      this.q('#hud-armor-seg-1'),
      this.q('#hud-armor-seg-2'),
    ];
    this.armorValEl = this.q('#hud-armor-val');
    this.hpValEl = this.q('#hud-hp-val');
    this.hpFillEl = this.q('#hud-hp-fill');
    this.staminaWrapEl = this.q('#hud-stamina-wrap');
    this.staminaFillEl = this.q('#hud-stamina-fill');
    this.pointsValEl = this.q('#hud-points');
    this.pointPopupsEl = this.q('#hud-point-popups');

    this.weaponPanelEl = this.q('#hud-weapon-panel');
    this.slotEls = [this.q('#hud-slot-0'), this.q('#hud-slot-1'), this.q('#hud-slot-2')];
    this.papBadgeEl = this.q('#hud-pap-badge');
    this.ammoModEl = this.q('#hud-ammo-mod');
    this.weaponNameEl = this.q('#hud-weapon-name');
    this.ammoMagEl = this.q('#hud-ammo-mag');
    this.ammoReserveEl = this.q('#hud-ammo-reserve');
    this.reloadCueEl = this.q('#hud-reload-cue');
    this.reloadWrapEl = this.q('#hud-reload-wrap');
    this.reloadFillEl = this.q('#hud-reload-fill');
    this.posturePillEl = this.q('#hud-posture-pill');
    this.grenadeGroupEl = this.q('#hud-grenades-row');
    this.grenadeCountEl = this.q('#hud-grenade-count');
    this.monkeyGroupEl = this.q('#hud-monkeys-row');
    this.monkeyCountEl = this.q('#hud-monkey-count');
    this.fieldPillEl = this.q('#hud-field-pill');
    this.fieldFillEl = this.q('#hud-field-fill');
    this.fieldTextEl = this.q('#hud-field-text');

    this.goSurvivedEl = this.q('#go-survived');
    this.statEls = {
      kills: this.q('#stat-kills'),
      headshots: this.q('#stat-headshots'),
      points: this.q('#stat-points'),
      bosses: this.q('#stat-bosses'),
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
      this.diffHelperEl.textContent = DIFF_HELPER[diff];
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
    this.on(this.q('#btn-deploy-squad-ai'), 'click', () => {
      if (this.callbacks.onDeploySquadAI) {
        this.callbacks.onDeploySquadAI(this.selectedDifficulty);
      }
    });
    this.on(this.q('#btn-deploy-coop3'), 'click', () => {
      if (this.callbacks.onDeployCoop3AI) {
        this.callbacks.onDeployCoop3AI(this.selectedDifficulty);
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

    // Controls & Settings Modal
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

    // Title / Controls Drawer Sliders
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
    this.fxArmorFlash.style.opacity = '0';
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
    this.diffHelperEl.textContent = DIFF_HELPER[settings.difficulty];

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

  private syncBossBar(boss: BossHUDState | null): void {
    if (!boss) {
      if (this.prevBossKey !== '') {
        this.prevBossKey = '';
        this.bossBarEl.classList.remove('is-visible', 'is-enraged');
      }
      return;
    }

    const hpRatio = boss.maxHp > 0 ? Math.max(0, Math.min(1, boss.hp / boss.maxHp)) : 0;
    const armorRatio =
      boss.maxArmorHp > 0 ? Math.max(0, Math.min(1, boss.armorHp / boss.maxArmorHp)) : 0;
    const key = `${boss.name}|${boss.phase}|${boss.weakpointExposed ? 1 : 0}|${Math.round(hpRatio * 400)}|${Math.round(armorRatio * 200)}|${boss.telegraphLabel ?? ''}`;
    if (key === this.prevBossKey) return;
    this.prevBossKey = key;

    this.bossBarEl.classList.add('is-visible');
    this.bossBarEl.classList.toggle('is-enraged', boss.phase >= 2);
    this.bossNameEl.textContent = boss.name.toUpperCase();

    if (boss.phase >= 3) {
      this.bossStatusEl.textContent = 'PHASE III OVERDRIVE';
      this.bossStatusEl.dataset.state = 'enraged';
    } else if (boss.phase === 2) {
      this.bossStatusEl.textContent = 'PHASE II ENRAGED';
      this.bossStatusEl.dataset.state = 'enraged';
    } else if (boss.weakpointExposed || (boss.maxArmorHp > 0 && boss.armorHp <= 0)) {
      this.bossStatusEl.textContent = 'ARMOR SHATTERED';
      this.bossStatusEl.dataset.state = 'shattered';
    } else if (boss.maxArmorHp > 0) {
      this.bossStatusEl.textContent = 'ARMORED';
      this.bossStatusEl.dataset.state = 'armored';
    } else {
      this.bossStatusEl.textContent = boss.subtitle.toUpperCase();
      this.bossStatusEl.dataset.state = 'armored';
    }

    const showArmor = boss.maxArmorHp > 0 && boss.armorHp > 0;
    this.bossArmorWrapEl.classList.toggle('is-visible', showArmor);
    if (showArmor) {
      this.bossArmorFillEl.style.width = `${(armorRatio * 100).toFixed(1)}%`;
    }

    this.bossHpFillEl.style.width = `${(hpRatio * 100).toFixed(1)}%`;

    if (boss.telegraphLabel) {
      this.bossTelegraphEl.textContent = boss.telegraphLabel.toUpperCase();
      this.bossTelegraphEl.classList.add('is-active');
    } else {
      this.bossTelegraphEl.textContent = '';
      this.bossTelegraphEl.classList.remove('is-active');
    }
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
        this.promptCostEl.textContent = `— ${prompt.cost.toLocaleString()}`;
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
    const bossKills = stats.bossKills ?? 0;
    const key = `${stats.round}|${stats.kills}|${bossKills}|${stats.headshots}|${stats.meleeKills}|${stats.shotsFired}|${stats.shotsHit}|${stats.doorsOpened}|${stats.barriersRepaired}|${stats.mysteryBoxUses}|${stats.packAPunches}|${stats.downs}|${Math.floor(stats.timeSurvived)}|${stats.totalPoints}`;
    if (key === this.prevStatsKey) return;
    this.prevStatsKey = key;

    const r = Math.max(1, stats.round);
    this.goSurvivedEl.textContent = `YOU SURVIVED ${r} ${r === 1 ? 'ROUND' : 'ROUNDS'}`;

    const hsPct = stats.kills > 0 ? Math.round((stats.headshots / stats.kills) * 100) : 0;
    const accPct = stats.shotsFired > 0 ? Math.round((stats.shotsHit / stats.shotsFired) * 100) : 0;

    this.statEls.round.textContent = String(r);
    this.statEls.kills.textContent = stats.kills.toLocaleString();
    this.statEls.bosses.textContent = bossKills.toLocaleString();
    this.statEls.points.textContent = Math.floor(stats.totalPoints).toLocaleString();
    this.statEls.headshots.textContent = `${stats.headshots.toLocaleString()} (${hsPct}%)`;
    this.statEls.accuracy.textContent = `${accPct}%`;
    this.statEls.melee.textContent = stats.meleeKills.toLocaleString();
    this.statEls.time.textContent = formatTime(stats.timeSurvived);
    this.statEls.doors.textContent = String(stats.doorsOpened);
    this.statEls.barriers.textContent = String(stats.barriersRepaired);
    this.statEls.box.textContent = String(stats.mysteryBoxUses);
    this.statEls.pap.textContent = String(stats.packAPunches);
    this.statEls.downs.textContent = String(stats.downs);
  }

  // ============================================================================
  // Square Tactical Canvas Minimap Renderer (6-Sector Bunker 04)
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

    // Clean tactical slate background
    ctx.fillStyle = '#0b0e13';
    ctx.fillRect(0, 0, w, h);

    // Subtle radar grid
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.045)';
    ctx.lineWidth = 1;
    for (let gx = -40; gx <= 24; gx += 8) {
      const px = Math.round(toX(gx)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, h);
      ctx.stroke();
    }
    for (let gz = -48; gz <= 24; gz += 8) {
      const py = Math.round(toY(gz)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(0, py);
      ctx.lineTo(w, py);
      ctx.stroke();
    }

    // 6 Bunker Sectors
    const unlocked = new Set(snap.unlockedZones);
    for (const z of MINIMAP_ZONES) {
      const x = toX(z.minX);
      const y = toY(z.minZ);
      const rw = (z.maxX - z.minX) * scale;
      const rh = (z.maxZ - z.minZ) * scale;
      const isOpen = unlocked.has(z.id);

      ctx.fillStyle = isOpen ? 'rgba(38, 46, 56, 0.78)' : 'rgba(18, 22, 28, 0.62)';
      ctx.fillRect(x, y, rw, rh);

      ctx.strokeStyle = isOpen ? 'rgba(226, 232, 240, 0.36)' : 'rgba(148, 163, 184, 0.14)';
      ctx.lineWidth = isOpen ? 1.8 : 1.1;
      ctx.strokeRect(x, y, rw, rh);

      ctx.fillStyle = isOpen ? 'rgba(226, 232, 240, 0.44)' : 'rgba(148, 163, 184, 0.2)';
      ctx.font = '600 11.5px "Inter", system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(z.short, x + rw * 0.5, y + rh * 0.5);
    }

    // Buyable blast doors
    for (const d of snap.doors) {
      const dx = toX(d.x);
      const dy = toY(d.z);
      const isHorizontal = d.orientation ? d.orientation === 'x' : Math.abs(d.z + 24) < 1.2;
      ctx.fillStyle = d.isOpen ? 'rgba(34, 197, 94, 0.6)' : '#f59e0b';
      if (isHorizontal) {
        ctx.fillRect(dx - 7, dy - 3, 14, 6);
      } else {
        ctx.fillRect(dx - 3, dy - 7, 6, 14);
      }
    }

    // Power Switch marker
    {
      const px = toX(snap.powerPos.x);
      const py = toY(snap.powerPos.z);
      ctx.fillStyle = snap.powerOn ? '#22c55e' : '#ef4444';
      ctx.beginPath();
      ctx.arc(px, py, 6.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#090c10';
      ctx.font = '700 10px "IBM Plex Mono", monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('P', px, py + 0.5);
    }

    // Pack-a-Punch diamond marker
    {
      const px = toX(snap.papPos.x);
      const py = toY(snap.papPos.z);
      ctx.save();
      ctx.translate(px, py);
      ctx.rotate(Math.PI / 4);
      ctx.fillStyle = snap.powerOn ? '#38bdf8' : 'rgba(56, 189, 248, 0.35)';
      ctx.fillRect(-5, -5, 10, 10);
      ctx.restore();
    }

    // Active Mystery Box marker
    if (snap.mysteryBoxPos) {
      const mx = toX(snap.mysteryBoxPos.x);
      const my = toY(snap.mysteryBoxPos.z);
      ctx.fillStyle = '#fbbf24';
      ctx.fillRect(mx - 5.5, my - 5.5, 11, 11);
      ctx.fillStyle = '#0f1217';
      ctx.font = '700 10px "IBM Plex Mono", monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('?', mx, my + 0.5);
    }

    // Containment Override Relays & Boss Hazard Rings on minimap (Squad Modes)
    if (snap.relays) {
      for (const r of snap.relays) {
        const rx = toX(r.x);
        const ry = toY(r.z);
        ctx.save();
        ctx.translate(rx, ry);
        ctx.rotate(Math.PI / 4);
        ctx.fillStyle =
          r.state === 'done'
            ? '#22c55e'
            : r.state === 'charging'
              ? '#38bdf8'
              : r.state === 'ready'
                ? '#f59e0b'
                : 'rgba(239, 68, 68, 0.5)';
        ctx.fillRect(-5, -5, 10, 10);
        ctx.restore();
      }
    }
    if (snap.hazards) {
      for (const hz of snap.hazards) {
        const hx = toX(hz.x);
        const hy = toY(hz.z);
        const hr = Math.max(4, hz.radius * scale);
        ctx.strokeStyle = 'rgba(239, 68, 68, 0.85)';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(hx, hy, hr, 0, Math.PI * 2);
        ctx.stroke();
      }
    }

    // Hostiles (Bosses, Brutes, Hellhounds, Zombies)
    for (let i = 0; i < snap.zombies.length; i++) {
      const z = snap.zombies[i];
      const zx = toX(z.x);
      const zy = toY(z.z);
      if (z.kind === 'panzer_soldat' || z.kind === 'tesla_abomination' || z.kind === 'lazarus_warden') {
        ctx.save();
        ctx.translate(zx, zy);
        ctx.rotate(Math.PI / 4);
        ctx.fillStyle =
          z.kind === 'lazarus_warden' ? '#f43f5e' : z.kind === 'tesla_abomination' ? '#38bdf8' : '#ef4444';
        const sz = z.kind === 'lazarus_warden' ? 8 : 6;
        ctx.fillRect(-sz, -sz, sz * 2, sz * 2);
        ctx.strokeStyle = '#fef08a';
        ctx.lineWidth = 2;
        ctx.strokeRect(-sz, -sz, sz * 2, sz * 2);
        ctx.restore();
      } else if (z.kind === 'hellhound') {
        ctx.fillStyle = '#fb923c';
        ctx.beginPath();
        ctx.moveTo(zx, zy - 4.5);
        ctx.lineTo(zx + 4, zy + 3.5);
        ctx.lineTo(zx - 4, zy + 3.5);
        ctx.closePath();
        ctx.fill();
      } else if (z.kind === 'brute') {
        ctx.fillStyle = '#dc2626';
        ctx.beginPath();
        ctx.arc(zx, zy, 5, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = '#fde68a';
        ctx.lineWidth = 1.4;
        ctx.stroke();
      } else {
        ctx.fillStyle = '#ef4444';
        ctx.beginPath();
        ctx.arc(zx, zy, 3.2, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Squadmate dots on minimap (color-coded by Alpha/Bravo/Charlie/Delta)
    if (snap.squadmates) {
      const roleColors: Record<string, string> = {
        alpha: '#38bdf8',
        bravo: '#34d399',
        charlie: '#f59e0b',
        delta: '#a855f7',
      };
      for (const sm of snap.squadmates) {
        if (sm.active) continue;
        const sx = toX(sm.x);
        const sy = toY(sm.z);
        ctx.fillStyle = sm.isDowned ? '#ef4444' : (roleColors[sm.role] ?? '#38bdf8');
        ctx.beginPath();
        ctx.arc(sx, sy, sm.isDowned ? 5.5 : 4.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = '#090c10';
        ctx.lineWidth = 1.4;
        ctx.stroke();
      }
    }

    // Player FOV cone + directional arrow
    const plx = toX(snap.playerX);
    const ply = toY(snap.playerZ);
    const fx = -Math.sin(snap.playerYaw);
    const fz = -Math.cos(snap.playerYaw);
    const heading = Math.atan2(fz, fx);

    ctx.save();
    ctx.translate(plx, ply);
    ctx.rotate(heading);

    const grad = ctx.createRadialGradient(0, 0, 2, 0, 0, 32);
    grad.addColorStop(0, 'rgba(248, 250, 252, 0.34)');
    grad.addColorStop(1, 'rgba(248, 250, 252, 0)');
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.arc(0, 0, 32, -0.52, 0.52);
    ctx.closePath();
    ctx.fill();

    ctx.fillStyle = '#f8fafc';
    ctx.strokeStyle = '#090c10';
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(8.5, 0);
    ctx.lineTo(-5.5, -5);
    ctx.lineTo(-2.8, 0);
    ctx.lineTo(-5.5, 5);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    ctx.restore();

    // Cardinal North indicator
    ctx.fillStyle = 'rgba(248, 250, 252, 0.65)';
    ctx.font = '700 11px "IBM Plex Mono", monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillText('N', w * 0.5, 5);
  }
}
