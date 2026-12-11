import './aiStyles.css';
import type { NeuralWeightViews } from './NeuralNet';
import {
  NN_ENCODER_SIZE,
  NN_GRU_HIDDEN_SIZE,
  NN_HEAD_HIDDEN_SIZE,
  NN_INPUT_SIZE,
  NN_OUTPUT_SIZE,
  type AIControlOutput,
  type DiscoveredTacticId,
  type GenerationLogEntry,
  type LiveAITelemetry,
  type NeuralActivations,
  type NeuralNetJSON,
  type TrainedBrainBundle,
} from './types';

export type { NeuralWeightViews };

export interface NeuralOverlayCallbacks {
  onSelectBrain(brainId: string): void;
  onSetSimSpeed(speed: number): void;
  onToggleAIPilot(): void;
  onEvolveGeneration(): void;
  onToggleAutoEvolve(): void;
  onSelectSquadCam?(camIndex: number): void;
}

interface TacticDisplayMeta {
  id: DiscoveredTacticId;
  shortLabel: string;
  tone: 'emerald' | 'sky' | 'crimson' | 'amber';
}

const TACTIC_CATALOG: readonly TacticDisplayMeta[] = [
  { id: 'horde_kiting', shortLabel: 'Horde Kiting', tone: 'emerald' },
  { id: 'headshot_precision', shortLabel: 'Headshot Lock', tone: 'crimson' },
  { id: 'knife_economy', shortLabel: 'Knife Economy', tone: 'crimson' },
  { id: 'wall_avoidance', shortLabel: 'Wall Avoid', tone: 'sky' },
  { id: 'safe_reload', shortLabel: 'Safe Reload', tone: 'amber' },
  { id: 'sector_expansion', shortLabel: 'Door Rush', tone: 'amber' },
  { id: 'power_perk_rush', shortLabel: 'Power & Perks', tone: 'sky' },
  { id: 'crowd_grenade', shortLabel: 'Frag Clear', tone: 'crimson' },
  { id: 'powerup_intercept', shortLabel: 'Drop Pickup', tone: 'emerald' },
  { id: 'weapon_upgrade', shortLabel: 'Upgrades', tone: 'sky' },
  { id: 'tactical_slide', shortLabel: 'Tactical Slide', tone: 'emerald' },
  { id: 'vent_escape', shortLabel: 'Vent Escape', tone: 'sky' },
  { id: 'monkey_decoy', shortLabel: 'Monkey Decoy', tone: 'amber' },
  { id: 'armor_breakthrough', shortLabel: 'Gap Breacher', tone: 'crimson' },
  { id: 'squad_revive', shortLabel: 'Squad Revive', tone: 'emerald' },
  { id: 'field_upgrade_clutch', shortLabel: 'Field Upgrade', tone: 'sky' },
  { id: 'relay_override', shortLabel: 'Relay Hold', tone: 'amber' },
  { id: 'boss_hazard_dodge', shortLabel: 'Hazard Dodge', tone: 'crimson' },
];

interface OutputMotorMeta {
  short: string;
  bipolar: boolean;
  activeColor: string;
  negColor: string;
}

const OUTPUT_MOTORS: readonly OutputMotorMeta[] = [
  { short: 'FWD', bipolar: true, activeColor: '#22c55e', negColor: '#f59e0b' },
  { short: 'STR', bipolar: true, activeColor: '#38bdf8', negColor: '#f59e0b' },
  { short: 'YAW', bipolar: true, activeColor: '#38bdf8', negColor: '#fbbf24' },
  { short: 'PIT', bipolar: true, activeColor: '#38bdf8', negColor: '#fbbf24' },
  { short: 'SPR', bipolar: false, activeColor: '#22c55e', negColor: '#22c55e' },
  { short: 'FIRE', bipolar: false, activeColor: '#ef4444', negColor: '#ef4444' },
  { short: 'ADS', bipolar: false, activeColor: '#38bdf8', negColor: '#38bdf8' },
  { short: 'RLD', bipolar: false, activeColor: '#fbbf24', negColor: '#fbbf24' },
  { short: 'KNF', bipolar: false, activeColor: '#ef4444', negColor: '#ef4444' },
  { short: 'USE', bipolar: false, activeColor: '#fbbf24', negColor: '#fbbf24' },
  { short: 'GRN', bipolar: false, activeColor: '#fb923c', negColor: '#fb923c' },
  { short: 'SWP', bipolar: false, activeColor: '#38bdf8', negColor: '#38bdf8' },
  { short: 'JMP', bipolar: false, activeColor: '#22c55e', negColor: '#22c55e' },
  { short: 'SLD', bipolar: false, activeColor: '#a855f7', negColor: '#a855f7' },
  { short: 'MNK', bipolar: false, activeColor: '#fbbf24', negColor: '#fbbf24' },
  { short: 'FLD', bipolar: false, activeColor: '#38bdf8', negColor: '#38bdf8' },
];

const SIM_SPEEDS: readonly number[] = [1, 2, 4];
const NET_REDRAW_INTERVAL_MS = 40; // ~25 Hz canvas refresh (<0.3ms/frame average)
const TACTIC_HOLD_MS = 480; // Keeps fast transient tactics legible without flicker
const MAX_TOP_EDGES = 56;

// Downsampled visual column sizes for crisp 380x210 canvas readability (zero-GC)
const VIS_IN_COUNT = 32;
const VIS_ENC_COUNT = 24;
const VIS_GRU_COUNT = 24;
const VIS_HEAD_COUNT = 16;

type ChartMode = 'fitness' | 'combat';

function formatShortBrainLabel(brain: NeuralNetJSON, compact: boolean): string {
  const lowerId = brain.id.toLowerCase();
  const lowerName = brain.name.toLowerCase();
  if (lowerId === 'champion' || lowerName.includes('champion')) {
    return compact ? 'Champ' : 'Champion';
  }
  if (lowerId.startsWith('live') || lowerName.includes('live')) {
    return `Live G${brain.generation}`;
  }
  return `Gen ${brain.generation}`;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

export class NeuralOverlay {
  private readonly hostRoot: HTMLElement;
  private readonly callbacks: NeuralOverlayCallbacks;
  private bundle: TrainedBrainBundle;

  // Root & panel elements
  private readonly rootEl: HTMLDivElement;
  private readonly panelEl: HTMLElement;
  private readonly statusPillEl: HTMLSpanElement;
  private readonly collapseBtnEl: HTMLButtonElement;
  private readonly pilotBtnEl: HTMLButtonElement;
  private readonly pilotBtnTextEl: HTMLSpanElement;
  private readonly speedBtnMap = new Map<number, HTMLButtonElement>();
  private readonly labBtnEl: HTMLButtonElement;
  private readonly labCountEl: HTMLSpanElement;

  // Brain selector
  private readonly brainPillsEl: HTMLDivElement;
  private readonly brainSelectEl: HTMLSelectElement;
  private readonly brainPillMap = new Map<string, HTMLButtonElement>();

  // Live Neural Canvas
  private readonly netCanvas: HTMLCanvasElement;
  private readonly netCtx: CanvasRenderingContext2D | null;
  private netLogicalW = 380;
  private netLogicalH = 210;
  private netDpr = 1;

  // Precomputed node positions (recomputed only when canvas logical size changes)
  private readonly posInX = new Float32Array(VIS_IN_COUNT);
  private readonly posInY = new Float32Array(VIS_IN_COUNT);
  private readonly posEncX = new Float32Array(VIS_ENC_COUNT);
  private readonly posEncY = new Float32Array(VIS_ENC_COUNT);
  private readonly posGruX = new Float32Array(VIS_GRU_COUNT);
  private readonly posGruY = new Float32Array(VIS_GRU_COUNT);
  private readonly posHeadX = new Float32Array(VIS_HEAD_COUNT);
  private readonly posHeadY = new Float32Array(VIS_HEAD_COUNT);
  private readonly posOutX = new Float32Array(NN_OUTPUT_SIZE);
  private readonly posOutY = new Float32Array(NN_OUTPUT_SIZE);
  private layoutCachedW = 0;
  private layoutCachedH = 0;

  // Pre-allocated pooled activation & top-K synapse scratch buffers (zero-GC)
  private readonly visInBuf = new Float32Array(VIS_IN_COUNT);
  private readonly visEncBuf = new Float32Array(VIS_ENC_COUNT);
  private readonly visGruBuf = new Float32Array(VIS_GRU_COUNT);
  private readonly visHeadBuf = new Float32Array(VIS_HEAD_COUNT);
  private readonly edgeSrc = new Int16Array(MAX_TOP_EDGES);
  private readonly edgeDst = new Int16Array(MAX_TOP_EDGES);
  private readonly edgeSig = new Float32Array(MAX_TOP_EDGES);
  private readonly edgeAbs = new Float32Array(MAX_TOP_EDGES);
  private readonly edgeIsMem = new Uint8Array(MAX_TOP_EDGES);

  // Decision & Tactics Strip + v4 Squad TarMAC Heatmap & Cam Tabs
  private readonly squadCamBarEl: HTMLDivElement;
  private readonly squadCamBtnEls: HTMLButtonElement[] = [];
  private readonly tarmacBoxEl: HTMLDivElement;
  private readonly tarmacRowEls: HTMLDivElement[] = [];
  private readonly tarmacCellEls: HTMLSpanElement[][] = [];
  private readonly tarmacRowNameEls: HTMLSpanElement[] = [];
  private readonly thoughtTextEl: HTMLSpanElement;
  private readonly tacticsEmptyEl: HTMLSpanElement;
  private readonly tacticPillEls = new Map<DiscoveredTacticId, HTMLSpanElement>();
  private readonly tacticHoldUntil = new Float64Array(TACTIC_CATALOG.length);

  // Live Evolution Controls
  private readonly evolveBtnEl: HTMLButtonElement;
  private readonly autoEvolveBtnEl: HTMLButtonElement;
  private readonly autoEvolveTextEl: HTMLSpanElement;
  private readonly genCounterEl: HTMLSpanElement;
  private readonly paramCounterEl: HTMLSpanElement;

  // AI Training Lab Modal
  private readonly labModalEl: HTMLDivElement;
  private readonly labCardEl: HTMLDivElement;
  private readonly labCloseBtnEl: HTMLButtonElement;
  private readonly labKpiGensEl: HTMLSpanElement;
  private readonly labKpiEpisodesEl: HTMLSpanElement;
  private readonly labKpiParamsEl: HTMLSpanElement;
  private readonly labKpiPeakRoundEl: HTMLSpanElement;
  private readonly labKpiPeakFitnessEl: HTMLSpanElement;
  private readonly labTabFitnessEl: HTMLButtonElement;
  private readonly labTabCombatEl: HTMLButtonElement;
  private readonly labChartCanvas: HTMLCanvasElement;
  private readonly labChartCtx: CanvasRenderingContext2D | null;
  private readonly labTooltipEl: HTMLDivElement;
  private readonly labTableCountEl: HTMLSpanElement;
  private readonly labTableBodyEl: HTMLTableSectionElement;
  private readonly labTacticsCountEl: HTMLSpanElement;
  private readonly labTacticsGridEl: HTMLDivElement;
  private readonly labTechCardEls = new Map<DiscoveredTacticId, HTMLElement>();
  private readonly labLoadBtnMap = new Map<string, HTMLButtonElement>();
  private readonly labRowMap = new Map<string, HTMLTableRowElement>();

  // State & dirty-check caches (avoid unnecessary DOM writes at 60fps)
  private visible = true;
  private collapsed = false;
  private labOpen = false;
  private chartMode: ChartMode = 'fitness';
  private chartHoverIdx = -1;
  private autoEvolveOn = false;

  private lastNetDrawMs = -1000;
  private lastTelemetry: LiveAITelemetry | null = null;
  private lastWeights: NeuralWeightViews | undefined = undefined;
  private resizeObserver: ResizeObserver | null = null;

  private cachedEnabled: boolean | null = null;
  private cachedEvolving: boolean | null = null;
  private cachedBrainId = '';
  private cachedSimSpeed = -1;
  private cachedLiveGenCount = -1;
  private cachedParamCount = -1;
  private cachedThought = '';
  private cachedTacticMask = -1;
  private cachedGameMode = '';
  private cachedActiveCamIdx = -1;
  private pulsePhase = 0;

  // Bound event listeners for clean dispose()
  private readonly onWindowKeyDown: (e: KeyboardEvent) => void;
  private readonly onWindowResize: () => void;
  private readonly cleanupFns: Array<() => void> = [];

  constructor(
    root: HTMLElement,
    bundle: TrainedBrainBundle,
    callbacks: NeuralOverlayCallbacks
  ) {
    this.hostRoot = root;
    this.bundle = bundle;
    this.callbacks = callbacks;

    // ------------------------------------------------------------------------
    // 1. Build Root Container & Top-Right Clean AI Pilot Instrumentation Panel
    // ------------------------------------------------------------------------
    this.rootEl = document.createElement('div');
    this.rootEl.className = 'nl-root';

    this.panelEl = document.createElement('section');
    this.panelEl.className = 'nl-panel';
    this.panelEl.setAttribute('aria-label', 'AI Pilot Telemetry Panel');
    this.blockCanvasEvents(this.panelEl);

    // Header
    const header = document.createElement('div');
    header.className = 'nl-header';

    const headerTop = document.createElement('div');
    headerTop.className = 'nl-header-top';

    const brand = document.createElement('div');
    brand.className = 'nl-brand';

    const statusDot = document.createElement('span');
    statusDot.className = 'nl-status-dot';
    statusDot.setAttribute('aria-hidden', 'true');

    const titleText = document.createElement('span');
    titleText.className = 'nl-panel-title';
    titleText.textContent = 'AI PILOT';

    this.statusPillEl = document.createElement('span');
    this.statusPillEl.className = 'nl-status-pill';
    this.statusPillEl.textContent = 'Active';

    brand.append(statusDot, titleText, this.statusPillEl);

    this.collapseBtnEl = document.createElement('button');
    this.collapseBtnEl.type = 'button';
    this.collapseBtnEl.className = 'nl-collapse-btn';
    this.collapseBtnEl.title = 'Toggle AI Pilot panel [N]';
    this.collapseBtnEl.textContent = 'Hide [N]';
    this.bindClick(this.collapseBtnEl, () => this.toggleCollapsed());

    headerTop.append(brand, this.collapseBtnEl);

    // Action Row: Take Over [Tab] | 1x 2x 4x | AI Lab
    const actionsRow = document.createElement('div');
    actionsRow.className = 'nl-actions-row';

    this.pilotBtnEl = document.createElement('button');
    this.pilotBtnEl.type = 'button';
    this.pilotBtnEl.className = 'nl-pilot-btn';
    this.pilotBtnTextEl = document.createElement('span');
    this.pilotBtnTextEl.textContent = 'Take Over';
    const tabKbd = document.createElement('span');
    tabKbd.className = 'nl-kbd-mini';
    tabKbd.textContent = 'Tab';
    this.pilotBtnEl.append(this.pilotBtnTextEl, tabKbd);
    this.bindClick(this.pilotBtnEl, () => this.callbacks.onToggleAIPilot());

    const speedGroup = document.createElement('div');
    speedGroup.className = 'nl-speed-group';
    speedGroup.setAttribute('role', 'group');
    speedGroup.setAttribute('aria-label', 'Simulation Speed');

    for (const spd of SIM_SPEEDS) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'nl-speed-btn' + (spd === 1 ? ' is-active' : '');
      btn.textContent = `${spd}x`;
      btn.title = `Set simulation speed to ${spd}x`;
      this.bindClick(btn, () => this.callbacks.onSetSimSpeed(spd));
      this.speedBtnMap.set(spd, btn);
      speedGroup.appendChild(btn);
    }

    this.labBtnEl = document.createElement('button');
    this.labBtnEl.type = 'button';
    this.labBtnEl.className = 'nl-lab-btn';
    this.labBtnEl.title = 'Open AI Training Lab';
    const labLabel = document.createElement('span');
    labLabel.textContent = 'AI Lab';
    this.labCountEl = document.createElement('span');
    this.labCountEl.className = 'nl-lab-count';
    this.labCountEl.textContent = String(bundle.discoveredTactics.length);
    this.labBtnEl.append(labLabel, this.labCountEl);
    this.bindClick(this.labBtnEl, () => this.setLabOpen(true));

    actionsRow.append(this.pilotBtnEl, speedGroup, this.labBtnEl);
    header.append(headerTop, actionsRow);

    // ------------------------------------------------------------------------
    // 2. Collapsible Body: Checkpoint Selector, Live Neural Graph, Decision, Tactics, Evolve
    // ------------------------------------------------------------------------
    const body = document.createElement('div');
    body.className = 'nl-body';

    // Checkpoint Selector Row
    const brainBar = document.createElement('div');
    brainBar.className = 'nl-brain-bar';

    const brainLabel = document.createElement('span');
    brainLabel.className = 'nl-brain-label';
    brainLabel.textContent = 'Model';

    this.brainPillsEl = document.createElement('div');
    this.brainPillsEl.className = 'nl-brain-pills';

    this.brainSelectEl = document.createElement('select');
    this.brainSelectEl.className = 'nl-brain-select';
    this.brainSelectEl.setAttribute('aria-label', 'Select Model Checkpoint');
    const onSelectChange = () => {
      if (this.brainSelectEl.value) {
        this.callbacks.onSelectBrain(this.brainSelectEl.value);
      }
    };
    this.brainSelectEl.addEventListener('change', onSelectChange);
    this.cleanupFns.push(() => this.brainSelectEl.removeEventListener('change', onSelectChange));

    brainBar.append(brainLabel, this.brainPillsEl, this.brainSelectEl);

    // Clickable [1..4] Operator POV + [5] Overhead Tac-Cam Bar (visible in squad_ai)
    this.squadCamBarEl = document.createElement('div');
    this.squadCamBarEl.className = 'nl-squad-cam-bar';
    const camTabs = [
      { idx: 0, label: '1 ALPHA', color: '#38bdf8' },
      { idx: 1, label: '2 BRAVO', color: '#34d399' },
      { idx: 2, label: '3 CHARLIE', color: '#f59e0b' },
      { idx: 3, label: '4 DELTA', color: '#a855f7' },
      { idx: 4, label: '5 TAC', color: '#e2e8f0' },
    ];
    for (const tab of camTabs) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'nl-cam-tab';
      btn.style.setProperty('--cam-accent', tab.color);
      btn.textContent = tab.label;
      this.bindClick(btn, () => this.callbacks.onSelectSquadCam?.(tab.idx));
      this.squadCamBtnEls.push(btn);
      this.squadCamBarEl.appendChild(btn);
    }

    // Live Neural Network Canvas Viewport (380x224 logical px)
    const canvasFrame = document.createElement('div');
    canvasFrame.className = 'nl-canvas-frame';

    this.netCanvas = document.createElement('canvas');
    this.netCanvas.className = 'nl-net-canvas';
    this.netCanvas.setAttribute('aria-label', 'Live Recurrent Neural Network Visualizer');
    this.netCtx = this.netCanvas.getContext('2d', { alpha: false });

    const canvasLegend = document.createElement('div');
    canvasLegend.className = 'nl-canvas-legend';

    const archSpan = document.createElement('span');
    archSpan.className = 'nl-arch-text';
    archSpan.textContent = `${NN_INPUT_SIZE}→${NN_ENCODER_SIZE}→GRU→TarMAC→${NN_HEAD_HIDDEN_SIZE}→${NN_OUTPUT_SIZE}`;

    const legendKeys = document.createElement('span');
    legendKeys.className = 'nl-legend-keys';
    legendKeys.append(
      this.makeLegendItem('nl-swatch-excite', 'Excite'),
      this.makeLegendItem('nl-swatch-mem', 'Memory'),
      this.makeLegendItem('nl-swatch-inhibit', 'Inhibit')
    );

    canvasLegend.append(archSpan, legendKeys);
    canvasFrame.append(this.netCanvas, canvasLegend);

    // Live 4x4 TarMAC Squad Attention Heatmap (visible in squad_ai & coop_3ai)
    this.tarmacBoxEl = document.createElement('div');
    this.tarmacBoxEl.className = 'nl-tarmac-box';

    const tmHead = document.createElement('div');
    tmHead.className = 'nl-tarmac-head';
    const tmTitle = document.createElement('span');
    tmTitle.className = 'nl-tarmac-title';
    tmTitle.textContent = 'TARMAC 4×4 SQUAD ATTENTION';
    const tmCols = document.createElement('div');
    tmCols.className = 'nl-tarmac-cols';
    for (const c of ['A', 'B', 'C', 'D']) {
      const sp = document.createElement('span');
      sp.textContent = c;
      tmCols.appendChild(sp);
    }
    tmHead.append(tmTitle, tmCols);
    this.tarmacBoxEl.appendChild(tmHead);

    const shortRoles = ['ALPHA', 'BRAVO', 'CHARLIE', 'DELTA'];
    const roleColors = ['#38bdf8', '#34d399', '#f59e0b', '#a855f7'];
    for (let r = 0; r < 4; r++) {
      const row = document.createElement('div');
      row.className = 'nl-tarmac-row';
      const rName = document.createElement('span');
      rName.className = 'nl-tarmac-rname';
      rName.style.color = roleColors[r];
      rName.textContent = shortRoles[r];
      const cells = document.createElement('div');
      cells.className = 'nl-tarmac-cells';
      const cellArr: HTMLSpanElement[] = [];
      for (let c = 0; c < 4; c++) {
        const cell = document.createElement('span');
        cell.className = 'nl-tarmac-cell';
        cell.textContent = '25%';
        cells.appendChild(cell);
        cellArr.push(cell);
      }
      row.append(rName, cells);
      this.tarmacBoxEl.appendChild(row);
      this.tarmacRowEls.push(row);
      this.tarmacRowNameEls.push(rName);
      this.tarmacCellEls.push(cellArr);
    }

    // Current Decision Pill
    const thoughtBar = document.createElement('div');
    thoughtBar.className = 'nl-thought-bar';

    const decisionTag = document.createElement('span');
    decisionTag.className = 'nl-decision-tag';
    decisionTag.textContent = 'Decision';

    this.thoughtTextEl = document.createElement('span');
    this.thoughtTextEl.className = 'nl-thought-text';
    this.thoughtTextEl.textContent = 'Scanning tactical perimeter...';

    thoughtBar.append(decisionTag, this.thoughtTextEl);

    // Compact Single-Row Live Active Tactics Strip (full 18-tactic showcase lives inside AI Lab modal!)
    const tacticsGrid = document.createElement('div');
    tacticsGrid.className = 'nl-tactics-grid is-compact-active';

    this.tacticsEmptyEl = document.createElement('span');
    this.tacticsEmptyEl.className = 'nl-tactics-idle';
    this.tacticsEmptyEl.textContent = 'Standing watch — open AI Lab for all 18 tactics';
    tacticsGrid.appendChild(this.tacticsEmptyEl);

    for (const meta of TACTIC_CATALOG) {
      const pill = document.createElement('span');
      pill.className = 'nl-tactic-pill';
      pill.dataset.tactic = meta.id;
      pill.dataset.tone = meta.tone;
      pill.textContent = meta.shortLabel;
      this.tacticPillEls.set(meta.id, pill);
      tacticsGrid.appendChild(pill);
    }

    // Live Evolution Controls Footer
    const evolveRow = document.createElement('div');
    evolveRow.className = 'nl-evolve-row';

    this.evolveBtnEl = document.createElement('button');
    this.evolveBtnEl.type = 'button';
    this.evolveBtnEl.className = 'nl-evolve-btn';
    this.evolveBtnEl.textContent = 'Evolve +1 Gen';
    this.evolveBtnEl.title = 'Run a live evolution step mutating the active model';
    this.bindClick(this.evolveBtnEl, () => this.callbacks.onEvolveGeneration());

    this.autoEvolveBtnEl = document.createElement('button');
    this.autoEvolveBtnEl.type = 'button';
    this.autoEvolveBtnEl.className = 'nl-auto-btn';
    this.autoEvolveBtnEl.title = 'Continuously evolve new candidate generations in the background';
    const autoLed = document.createElement('span');
    autoLed.className = 'nl-auto-led';
    this.autoEvolveTextEl = document.createElement('span');
    this.autoEvolveTextEl.textContent = 'Auto';
    this.autoEvolveBtnEl.append(autoLed, this.autoEvolveTextEl);
    this.bindClick(this.autoEvolveBtnEl, () => {
      this.autoEvolveOn = !this.autoEvolveOn;
      this.autoEvolveBtnEl.classList.toggle('is-on', this.autoEvolveOn);
      this.autoEvolveTextEl.textContent = this.autoEvolveOn ? 'Auto On' : 'Auto';
      this.callbacks.onToggleAutoEvolve();
    });

    const metaCounters = document.createElement('div');
    metaCounters.className = 'nl-meta-counters';

    this.genCounterEl = document.createElement('span');
    this.genCounterEl.className = 'nl-gen-counter';

    this.paramCounterEl = document.createElement('span');
    this.paramCounterEl.className = 'nl-param-counter';

    metaCounters.append(this.genCounterEl, this.paramCounterEl);
    evolveRow.append(this.evolveBtnEl, this.autoEvolveBtnEl, metaCounters);

    body.append(this.squadCamBarEl, brainBar, canvasFrame, this.tarmacBoxEl, thoughtBar, tacticsGrid, evolveRow);
    this.panelEl.append(header, body);

    // ------------------------------------------------------------------------
    // 3. Build Spacious, Ultra-Readable AI Training Lab Modal
    // ------------------------------------------------------------------------
    this.labModalEl = document.createElement('div');
    this.labModalEl.className = 'nl-lab-modal';
    this.labModalEl.setAttribute('role', 'dialog');
    this.labModalEl.setAttribute('aria-modal', 'true');
    this.labModalEl.setAttribute('aria-label', 'AI Training Lab');
    this.blockCanvasEvents(this.labModalEl);

    const onBackdropClick = (e: MouseEvent) => {
      if (e.target === this.labModalEl) {
        this.setLabOpen(false);
      }
    };
    this.labModalEl.addEventListener('click', onBackdropClick);
    this.cleanupFns.push(() => this.labModalEl.removeEventListener('click', onBackdropClick));

    this.labCardEl = document.createElement('div');
    this.labCardEl.className = 'nl-lab-card';

    // Lab Header
    const labHeader = document.createElement('div');
    labHeader.className = 'nl-lab-header';

    const labTitleGroup = document.createElement('div');
    labTitleGroup.className = 'nl-lab-title-group';

    const labTitle = document.createElement('h2');
    labTitle.className = 'nl-lab-title';
    labTitle.textContent = 'AI Training Lab';

    const labSubtitle = document.createElement('p');
    labSubtitle.className = 'nl-lab-subtitle';
    labSubtitle.textContent = 'v4 TarMAC 4-AI Squad Policy • Checkpoints & Training Telemetry';

    labTitleGroup.append(labTitle, labSubtitle);

    this.labCloseBtnEl = document.createElement('button');
    this.labCloseBtnEl.type = 'button';
    this.labCloseBtnEl.className = 'nl-lab-close';
    this.labCloseBtnEl.textContent = 'Close [Esc]';
    this.bindClick(this.labCloseBtnEl, () => this.setLabOpen(false));

    labHeader.append(labTitleGroup, this.labCloseBtnEl);

    // 5 Clean KPI Cards
    const kpiRow = document.createElement('div');
    kpiRow.className = 'nl-lab-kpis';
    const kpiGens = this.makeKpiBox('Generations');
    const kpiEpisodes = this.makeKpiBox('Episodes');
    const kpiParams = this.makeKpiBox('Parameters');
    const kpiPeakRound = this.makeKpiBox('Peak Round');
    const kpiPeakFitness = this.makeKpiBox('Peak Fitness');
    this.labKpiGensEl = kpiGens.valEl;
    this.labKpiEpisodesEl = kpiEpisodes.valEl;
    this.labKpiParamsEl = kpiParams.valEl;
    this.labKpiPeakRoundEl = kpiPeakRound.valEl;
    this.labKpiPeakFitnessEl = kpiPeakFitness.valEl;
    kpiRow.append(
      kpiGens.box,
      kpiEpisodes.box,
      kpiParams.box,
      kpiPeakRound.box,
      kpiPeakFitness.box
    );

    // Training Curve Section
    const chartSection = document.createElement('div');
    chartSection.className = 'nl-lab-section';

    const chartHead = document.createElement('div');
    chartHead.className = 'nl-lab-sec-head';

    const chartTitle = document.createElement('h3');
    chartTitle.className = 'nl-lab-sec-title';
    chartTitle.textContent = 'Training Progress';

    const chartTabs = document.createElement('div');
    chartTabs.className = 'nl-chart-tabs';

    this.labTabFitnessEl = document.createElement('button');
    this.labTabFitnessEl.type = 'button';
    this.labTabFitnessEl.className = 'nl-chart-tab is-active';
    this.labTabFitnessEl.textContent = 'Fitness';
    this.bindClick(this.labTabFitnessEl, () => this.setChartMode('fitness'));

    this.labTabCombatEl = document.createElement('button');
    this.labTabCombatEl.type = 'button';
    this.labTabCombatEl.className = 'nl-chart-tab';
    this.labTabCombatEl.textContent = 'Round & Kills';
    this.bindClick(this.labTabCombatEl, () => this.setChartMode('combat'));

    chartTabs.append(this.labTabFitnessEl, this.labTabCombatEl);
    chartHead.append(chartTitle, chartTabs);

    const chartWrap = document.createElement('div');
    chartWrap.className = 'nl-chart-wrap';

    this.labChartCanvas = document.createElement('canvas');
    this.labChartCanvas.className = 'nl-chart-canvas';
    this.labChartCtx = this.labChartCanvas.getContext('2d', { alpha: false });

    this.labTooltipEl = document.createElement('div');
    this.labTooltipEl.className = 'nl-chart-tooltip';

    const onChartMove = (e: MouseEvent) => this.handleChartHover(e);
    const onChartLeave = () => {
      if (this.chartHoverIdx !== -1) {
        this.chartHoverIdx = -1;
        this.labTooltipEl.classList.remove('is-visible');
        this.renderLabChart();
      }
    };
    this.labChartCanvas.addEventListener('mousemove', onChartMove);
    this.labChartCanvas.addEventListener('mouseleave', onChartLeave);
    this.cleanupFns.push(() => {
      this.labChartCanvas.removeEventListener('mousemove', onChartMove);
      this.labChartCanvas.removeEventListener('mouseleave', onChartLeave);
    });

    chartWrap.append(this.labChartCanvas, this.labTooltipEl);
    chartSection.append(chartHead, chartWrap);

    // Checkpoint Comparison Table Section
    const tableSection = document.createElement('div');
    tableSection.className = 'nl-lab-section';

    const tableHead = document.createElement('div');
    tableHead.className = 'nl-lab-sec-head';

    const tableTitle = document.createElement('h3');
    tableTitle.className = 'nl-lab-sec-title';
    tableTitle.textContent = 'Checkpoint Comparison';

    this.labTableCountEl = document.createElement('span');
    this.labTableCountEl.className = 'nl-sec-meta';
    tableHead.append(tableTitle, this.labTableCountEl);

    const tableWrap = document.createElement('div');
    tableWrap.className = 'nl-table-wrap';

    const table = document.createElement('table');
    table.className = 'nl-table';

    const thead = document.createElement('thead');
    const headRow = document.createElement('tr');
    const cols: Array<{ text: string; num?: boolean }> = [
      { text: 'Checkpoint' },
      { text: 'Round', num: true },
      { text: 'Kills', num: true },
      { text: 'Headshot', num: true },
      { text: 'Kiting', num: true },
      { text: 'Doors', num: true },
      { text: 'Perks', num: true },
      { text: 'Fitness', num: true },
      { text: 'Status', num: true },
    ];
    for (const col of cols) {
      const th = document.createElement('th');
      th.textContent = col.text;
      if (col.num) th.className = 'is-num';
      headRow.appendChild(th);
    }
    thead.appendChild(headRow);

    this.labTableBodyEl = document.createElement('tbody');
    table.append(thead, this.labTableBodyEl);
    tableWrap.appendChild(table);
    tableSection.append(tableHead, tableWrap);

    // Discovered Tactics Cards Section
    const techSection = document.createElement('div');
    techSection.className = 'nl-lab-section';

    const techHead = document.createElement('div');
    techHead.className = 'nl-lab-sec-head';

    const techTitle = document.createElement('h3');
    techTitle.className = 'nl-lab-sec-title';
    techTitle.textContent = 'Discovered Tactics';

    this.labTacticsCountEl = document.createElement('span');
    this.labTacticsCountEl.className = 'nl-sec-meta';
    techHead.append(techTitle, this.labTacticsCountEl);

    this.labTacticsGridEl = document.createElement('div');
    this.labTacticsGridEl.className = 'nl-timeline-grid';

    techSection.append(techHead, this.labTacticsGridEl);

    this.labCardEl.append(labHeader, kpiRow, chartSection, tableSection, techSection);
    this.labModalEl.appendChild(this.labCardEl);

    this.rootEl.append(this.panelEl, this.labModalEl);
    this.hostRoot.appendChild(this.rootEl);

    // ------------------------------------------------------------------------
    // 4. Global Keyboard & Resize Listeners
    // ------------------------------------------------------------------------
    this.onWindowKeyDown = (e: KeyboardEvent) => {
      if (!this.visible) return;
      if (e.code === 'Escape' && this.labOpen) {
        e.preventDefault();
        e.stopPropagation();
        this.setLabOpen(false);
        return;
      }
      if (
        e.code === 'KeyN' &&
        !e.repeat &&
        !e.ctrlKey &&
        !e.metaKey &&
        !e.altKey &&
        !this.isTypingTarget(e.target)
      ) {
        this.toggleCollapsed();
      }
    };
    window.addEventListener('keydown', this.onWindowKeyDown, true);

    this.onWindowResize = () => {
      if (!this.visible) return;
      this.syncNetCanvasResolution();
      this.renderNetworkCanvas(this.lastTelemetry, this.lastWeights);
      if (this.labOpen) {
        this.renderLabChart();
      }
    };
    window.addEventListener('resize', this.onWindowResize);

    if (typeof ResizeObserver !== 'undefined') {
      this.resizeObserver = new ResizeObserver(() => {
        if (this.visible && !this.collapsed) {
          this.syncNetCanvasResolution();
          this.renderNetworkCanvas(this.lastTelemetry, this.lastWeights);
        }
      });
      this.resizeObserver.observe(this.netCanvas);
    }

    // Initial hydration from bundle
    this.updateBundle(bundle);
    this.syncNetCanvasResolution();
    this.renderNetworkCanvas(null, undefined);
  }

  public setVisible(visible: boolean): void {
    this.visible = visible;
    this.rootEl.classList.toggle('is-hidden', !visible);
    if (!visible && this.labOpen) {
      this.setLabOpen(false);
    }
    if (visible && !this.collapsed) {
      this.syncNetCanvasResolution();
      this.renderNetworkCanvas(this.lastTelemetry, this.lastWeights);
    }
  }

  public toggleCollapsed(): void {
    this.collapsed = !this.collapsed;
    this.panelEl.classList.toggle('is-collapsed', this.collapsed);
    this.collapseBtnEl.textContent = this.collapsed ? 'Show [N]' : 'Hide [N]';
    if (!this.collapsed && this.visible) {
      this.syncNetCanvasResolution();
      this.renderNetworkCanvas(this.lastTelemetry, this.lastWeights);
    }
  }

  public setLabOpen(open: boolean): void {
    if (this.labOpen === open) return;
    this.labOpen = open;
    this.labModalEl.classList.toggle('is-open', open);
    this.rootEl.style.zIndex = open ? '65' : '';
    if (open) {
      if (typeof document !== 'undefined' && document.pointerLockElement) {
        document.exitPointerLock?.();
      }
      this.rebuildLabViews();
      this.syncActiveBrainHighlights();
      this.syncLabLiveTactics();
      this.renderLabChart();
      requestAnimationFrame(() => {
        if (this.labOpen) {
          this.renderLabChart();
        }
      });
    } else {
      this.chartHoverIdx = -1;
      this.labTooltipEl.classList.remove('is-visible');
    }
  }

  public updateBundle(bundle: TrainedBrainBundle): void {
    this.bundle = bundle;

    this.labCountEl.textContent = String(bundle.discoveredTactics.length);
    this.refreshMetaCounters();

    const discoveredSet = new Set<DiscoveredTacticId>();
    for (const rec of bundle.discoveredTactics) {
      discoveredSet.add(rec.id);
    }
    for (const meta of TACTIC_CATALOG) {
      const el = this.tacticPillEls.get(meta.id);
      if (el) {
        el.classList.toggle('is-discovered', discoveredSet.has(meta.id));
      }
    }

    this.rebuildBrainSelector();

    if (this.labOpen) {
      this.rebuildLabViews();
      this.syncActiveBrainHighlights();
      this.syncLabLiveTactics();
      this.renderLabChart();
    }
  }

  public update(telemetry: LiveAITelemetry, weights?: NeuralWeightViews): void {
    this.lastTelemetry = telemetry;
    this.lastWeights = weights;

    if (!this.visible) return;

    const now = performance.now();

    // 1. Pilot active / evolving / game-mode state (dirty-checked)
    const modeStr = telemetry.gameMode ?? 'solo_ai';
    if (
      this.cachedEnabled !== telemetry.enabled ||
      this.cachedEvolving !== telemetry.isLiveEvolving ||
      this.cachedGameMode !== modeStr
    ) {
      this.cachedEnabled = telemetry.enabled;
      this.cachedEvolving = telemetry.isLiveEvolving;
      this.cachedGameMode = modeStr;

      const isSquad = modeStr === 'squad_ai' || modeStr === 'coop_3ai';
      this.panelEl.classList.toggle('is-human', !telemetry.enabled);
      this.panelEl.classList.toggle('is-evolving', telemetry.isLiveEvolving);

      if (telemetry.isLiveEvolving) {
        this.statusPillEl.textContent = 'Evolving';
      } else if (modeStr === 'squad_ai') {
        this.statusPillEl.textContent = '4-AI TarMAC';
      } else if (modeStr === 'coop_3ai') {
        this.statusPillEl.textContent = '3-AI Co-Op';
      } else if (telemetry.enabled) {
        this.statusPillEl.textContent = 'Active';
      } else {
        this.statusPillEl.textContent = 'Human Control';
      }

      // Hide solo "Take Over [Tab]" button in squad_ai / coop_3ai so it never corrupts mode state
      this.pilotBtnEl.style.display = isSquad ? 'none' : '';
      this.pilotBtnEl.classList.toggle('is-hand-to-ai', !telemetry.enabled);
      this.pilotBtnTextEl.textContent = telemetry.enabled ? 'Take Over' : 'Enable AI';

      this.squadCamBarEl.classList.toggle('is-visible', modeStr === 'squad_ai');
      this.tarmacBoxEl.classList.toggle('is-visible', isSquad);

      this.evolveBtnEl.classList.toggle('is-busy', telemetry.isLiveEvolving);
      this.evolveBtnEl.textContent = telemetry.isLiveEvolving ? 'Evolving...' : 'Evolve +1 Gen';
    }

    // 1b. Active squad cam tab highlight
    const activeCam = telemetry.activeOpIndex ?? -1;
    if (activeCam !== this.cachedActiveCamIdx) {
      this.cachedActiveCamIdx = activeCam;
      for (let i = 0; i < this.squadCamBtnEls.length; i++) {
        this.squadCamBtnEls[i].classList.toggle('is-active', i === activeCam);
      }
    }

    // 2. Speed pills (dirty-checked)
    if (this.cachedSimSpeed !== telemetry.simSpeed) {
      this.cachedSimSpeed = telemetry.simSpeed;
      for (const [spd, btn] of this.speedBtnMap.entries()) {
        btn.classList.toggle('is-active', Math.abs(spd - telemetry.simSpeed) < 0.01);
      }
    }

    // 3. Active Brain highlight (dirty-checked)
    if (this.cachedBrainId !== telemetry.brainId) {
      this.cachedBrainId = telemetry.brainId;
      this.syncActiveBrainHighlights();
    }

    // 4. Generation & Param counters (dirty-checked)
    if (
      this.cachedLiveGenCount !== telemetry.liveGenCount ||
      this.cachedParamCount !== telemetry.paramCount
    ) {
      this.cachedLiveGenCount = telemetry.liveGenCount;
      this.cachedParamCount = telemetry.paramCount;
      this.refreshMetaCounters();
    }

    // 5. Current decision ticker (dirty-checked)
    const thought = telemetry.thoughtSummary || 'Scanning tactical perimeter...';
    if (this.cachedThought !== thought) {
      this.cachedThought = thought;
      this.thoughtTextEl.textContent = thought;
      this.thoughtTextEl.title = thought;
    }

    // 6. Active tactics bitmask with brief hold smoothing
    for (let i = 0; i < telemetry.activeTactics.length; i++) {
      const tid = telemetry.activeTactics[i];
      for (let j = 0; j < TACTIC_CATALOG.length; j++) {
        if (TACTIC_CATALOG[j].id === tid) {
          this.tacticHoldUntil[j] = now + TACTIC_HOLD_MS;
          break;
        }
      }
    }

    let mask = 0;
    for (let j = 0; j < TACTIC_CATALOG.length; j++) {
      if (this.tacticHoldUntil[j] > now) {
        mask |= 1 << j;
      }
    }

    if (mask !== this.cachedTacticMask) {
      this.cachedTacticMask = mask;
      this.tacticsEmptyEl.style.display = mask === 0 ? '' : 'none';
      for (let j = 0; j < TACTIC_CATALOG.length; j++) {
        const meta = TACTIC_CATALOG[j];
        const isOn = (mask & (1 << j)) !== 0;
        const pill = this.tacticPillEls.get(meta.id);
        if (pill) {
          pill.classList.toggle('is-active', isOn);
        }
        if (this.labOpen) {
          const card = this.labTechCardEls.get(meta.id);
          if (card) {
            card.classList.toggle('is-live-firing', isOn);
          }
        }
      }
    }

    // 7. Throttled Live Neural Network Graph & 4x4 TarMAC Attention Heatmap redraw (~25 Hz)
    if (!this.collapsed && now - this.lastNetDrawMs >= NET_REDRAW_INTERVAL_MS) {
      this.lastNetDrawMs = now;
      this.pulsePhase = (this.pulsePhase + 0.065) % 1;
      this.renderNetworkCanvas(telemetry, weights);
      if (telemetry.isSquadMode && telemetry.squadAttnMatrix) {
        this.updateTarMACHeatmap(telemetry);
      }
    }
  }

  public dispose(): void {
    window.removeEventListener('keydown', this.onWindowKeyDown, true);
    window.removeEventListener('resize', this.onWindowResize);
    if (this.resizeObserver) {
      this.resizeObserver.disconnect();
      this.resizeObserver = null;
    }
    for (const fn of this.cleanupFns) {
      fn();
    }
    this.cleanupFns.length = 0;
    if (this.rootEl.parentNode) {
      this.rootEl.parentNode.removeChild(this.rootEl);
    }
  }

  // ==========================================================================
  // Private UI Construction & State Sync Helpers
  // ==========================================================================

  private bindClick(el: HTMLElement, handler: () => void): void {
    const fn = (e: MouseEvent) => {
      e.preventDefault();
      e.stopPropagation();
      handler();
    };
    el.addEventListener('click', fn);
    this.cleanupFns.push(() => el.removeEventListener('click', fn));
  }

  private blockCanvasEvents(el: HTMLElement): void {
    const stop = (e: Event) => {
      e.stopPropagation();
    };
    const events: Array<keyof HTMLElementEventMap> = ['mousedown', 'pointerdown', 'mouseup', 'wheel'];
    for (const ev of events) {
      el.addEventListener(ev, stop);
      this.cleanupFns.push(() => el.removeEventListener(ev, stop));
    }
  }

  private isTypingTarget(target: EventTarget | null): boolean {
    if (!(target instanceof HTMLElement)) return false;
    const tag = target.tagName;
    return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || target.isContentEditable;
  }

  private makeLegendItem(swatchClass: string, label: string): HTMLSpanElement {
    const item = document.createElement('span');
    item.className = 'nl-legend-item';
    const sw = document.createElement('span');
    sw.className = `nl-swatch ${swatchClass}`;
    const txt = document.createElement('span');
    txt.textContent = label;
    item.append(sw, txt);
    return item;
  }

  private makeKpiBox(label: string): { box: HTMLDivElement; valEl: HTMLSpanElement } {
    const box = document.createElement('div');
    box.className = 'nl-kpi-box';
    const valEl = document.createElement('span');
    valEl.className = 'nl-kpi-val';
    valEl.textContent = '—';
    const lbl = document.createElement('span');
    lbl.className = 'nl-kpi-label';
    lbl.textContent = label;
    box.append(valEl, lbl);
    return { box, valEl };
  }

  private refreshMetaCounters(): void {
    const totalGens = this.bundle.totalGenerations;
    const liveCount = Math.max(0, this.cachedLiveGenCount);
    const paramCount = this.cachedParamCount > 0 ? this.cachedParamCount : this.bundle.paramCount;

    this.genCounterEl.textContent = '';
    this.genCounterEl.appendChild(document.createTextNode(`Gen ${totalGens}`));
    if (liveCount > 0) {
      const plus = document.createElement('span');
      plus.className = 'nl-live-plus';
      plus.textContent = ` +${liveCount}`;
      this.genCounterEl.appendChild(plus);
    }

    this.paramCounterEl.textContent = `${paramCount.toLocaleString()} params`;
  }

  private rebuildBrainSelector(): void {
    this.brainPillsEl.textContent = '';
    this.brainPillMap.clear();
    this.brainSelectEl.textContent = '';

    const milestones = this.bundle.milestones;
    const useDropdown = milestones.length > 5;
    this.brainSelectEl.classList.toggle('is-visible', useDropdown);

    const pillItems: NeuralNetJSON[] = useDropdown
      ? [...milestones.slice(0, 4), milestones[milestones.length - 1]]
      : milestones;

    const compact = pillItems.length >= 4;

    for (const brain of pillItems) {
      const btn = document.createElement('button');
      btn.type = 'button';
      const isLive =
        brain.id.toLowerCase().startsWith('live') ||
        brain.name.toLowerCase().includes('live');
      btn.className = 'nl-brain-pill' + (isLive ? ' is-live' : '');
      btn.textContent = formatShortBrainLabel(brain, compact);
      btn.title = `${brain.name} • Round ${brain.metrics.roundReached} • ${brain.metrics.kills} Kills • Fitness ${Math.round(brain.fitness).toLocaleString()}`;
      btn.addEventListener('click', (e) => {
        e.preventDefault();
        e.stopPropagation();
        this.callbacks.onSelectBrain(brain.id);
      });
      this.brainPillMap.set(brain.id, btn);
      this.brainPillsEl.appendChild(btn);
    }

    if (useDropdown) {
      for (const brain of milestones) {
        const opt = document.createElement('option');
        opt.value = brain.id;
        opt.textContent = `Gen ${brain.generation} · ${brain.name}`;
        this.brainSelectEl.appendChild(opt);
      }
    }

    this.syncActiveBrainHighlights();
  }

  private syncActiveBrainHighlights(): void {
    const activeId = this.cachedBrainId;
    for (const [id, btn] of this.brainPillMap.entries()) {
      btn.classList.toggle('is-active', id === activeId);
    }
    if (this.brainSelectEl.classList.contains('is-visible') && activeId) {
      this.brainSelectEl.value = activeId;
    }
    for (const [id, btn] of this.labLoadBtnMap.entries()) {
      const active = id === activeId;
      btn.classList.toggle('is-active-brain', active);
      btn.textContent = active ? 'Active' : 'Load';
    }
    for (const [id, row] of this.labRowMap.entries()) {
      row.classList.toggle('is-loaded', id === activeId);
    }
  }

  private syncLabLiveTactics(): void {
    if (!this.labOpen) return;
    const mask = this.cachedTacticMask < 0 ? 0 : this.cachedTacticMask;
    for (let j = 0; j < TACTIC_CATALOG.length; j++) {
      const card = this.labTechCardEls.get(TACTIC_CATALOG[j].id);
      if (card) {
        card.classList.toggle('is-live-firing', (mask & (1 << j)) !== 0);
      }
    }
  }

  // ==========================================================================
  // Sharper High-DPI Live Neural Network Canvas Visualizer (380x210 logical px)
  // ==========================================================================

  private syncNetCanvasResolution(): void {
    const rect = this.netCanvas.getBoundingClientRect();
    const w = Math.max(320, Math.round(rect.width || 380));
    const h = Math.max(180, Math.round(rect.height || 210));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    if (w !== this.netLogicalW || h !== this.netLogicalH || dpr !== this.netDpr) {
      this.netLogicalW = w;
      this.netLogicalH = h;
      this.netDpr = dpr;
      this.netCanvas.width = Math.round(w * dpr);
      this.netCanvas.height = Math.round(h * dpr);
      this.computeNodeLayout(w, h);
    } else if (this.layoutCachedW === 0) {
      this.netCanvas.width = Math.round(w * dpr);
      this.netCanvas.height = Math.round(h * dpr);
      this.computeNodeLayout(w, h);
    }
  }

  private updateTarMACHeatmap(telemetry: LiveAITelemetry): void {
    const mat = telemetry.squadAttnMatrix;
    if (!mat || mat.length < 4) return;
    const roles = telemetry.operatorRoles;
    const activeIdx = telemetry.activeOpIndex ?? -1;

    for (let r = 0; r < 4; r++) {
      const row = mat[r];
      const rowEl = this.tarmacRowEls[r];
      const roleInfo = roles?.[r];
      rowEl.classList.toggle('is-focus', r === activeIdx);
      rowEl.classList.toggle('is-downed', Boolean(roleInfo?.isDowned));
      if (roleInfo) {
        this.tarmacRowNameEls[r].textContent = roleInfo.isDowned
          ? `${roleInfo.callsign.slice(0, 5)}!`
          : roleInfo.isHuman
            ? 'YOU'
            : roleInfo.callsign;
      }
      for (let c = 0; c < 4; c++) {
        const w = row && c < row.length ? Math.max(0, Math.min(1, row[c])) : 0.25;
        const cell = this.tarmacCellEls[r][c];
        const pct = Math.round(w * 100);
        cell.textContent = `${pct}%`;
        const isPeer = c !== r;
        const alpha = (0.1 + w * 0.78).toFixed(2);
        cell.style.background = isPeer
          ? `rgba(56, 189, 248, ${alpha})`
          : `rgba(148, 163, 184, ${(0.08 + w * 0.42).toFixed(2)})`;
        cell.classList.toggle('is-hot', isPeer && w >= 0.34);
      }
    }
  }

  private computeNodeLayout(w: number, h: number): void {
    this.layoutCachedW = w;
    this.layoutCachedH = h;

    const topPad = 20;
    const botPad = 10;
    const usableH = Math.max(120, h - topPad - botPad);

    const xIn = Math.max(46, Math.round(w * 0.13));
    const xEnc = Math.round(w * 0.305);
    const xGru = Math.round(w * 0.465);
    const xHead = Math.round(w * 0.595);
    const xOut = Math.round(w * 0.705);

    // Col 0: 32 semantic pooled sensory nodes across 7 true v4 banks (4+6+5+4+4+5+4 = 32)
    const bankSizes = [4, 6, 5, 4, 4, 5, 4];
    const bankGap = 3;
    const netSensH = usableH - bankGap * (bankSizes.length - 1);
    let cursorY = topPad;
    let nodeIdx = 0;
    for (let b = 0; b < bankSizes.length; b++) {
      const sz = bankSizes[b];
      const bH = (sz / VIS_IN_COUNT) * netSensH;
      for (let i = 0; i < sz; i++) {
        this.posInX[nodeIdx] = xIn;
        this.posInY[nodeIdx] = cursorY + ((i + 0.5) / sz) * bH;
        nodeIdx++;
      }
      cursorY += bH + bankGap;
    }

    // Col 1: 24 Encoder nodes
    for (let i = 0; i < VIS_ENC_COUNT; i++) {
      this.posEncX[i] = xEnc;
      this.posEncY[i] = topPad + ((i + 0.5) / VIS_ENC_COUNT) * usableH;
    }

    // Col 2: 24 GRU Recurrent Memory nodes
    for (let i = 0; i < VIS_GRU_COUNT; i++) {
      this.posGruX[i] = xGru;
      this.posGruY[i] = topPad + ((i + 0.5) / VIS_GRU_COUNT) * usableH;
    }

    // Col 3: 16 Policy Head nodes
    for (let i = 0; i < VIS_HEAD_COUNT; i++) {
      this.posHeadX[i] = xHead;
      this.posHeadY[i] = topPad + ((i + 0.5) / VIS_HEAD_COUNT) * usableH;
    }

    // Col 4: 16 Output motor nodes (clean non-overlapping spacing)
    for (let i = 0; i < NN_OUTPUT_SIZE; i++) {
      this.posOutX[i] = xOut;
      this.posOutY[i] = topPad + ((i + 0.5) / NN_OUTPUT_SIZE) * usableH;
    }
  }

  private poolSemanticSensors(src: Float32Array, dst: Float32Array): void {
    // True v4 168-sensor semantic bank mapping -> 32 visualized nodes (4+6+5+4+4+5+4)
    const ranges: ReadonlyArray<[number, number, number, number]> = [
      [0, 20, 0, 4],     // SELF
      [20, 44, 4, 6],    // ZOM
      [44, 68, 10, 5],   // RADAR
      [68, 92, 15, 4],   // CMB
      [92, 112, 19, 4],  // GPS
      [112, 150, 23, 5], // SQD
      [150, 168, 28, 4], // OBJ
    ];
    for (let r = 0; r < ranges.length; r++) {
      const [sStart, sEnd, dStart, dCount] = ranges[r];
      const sLen = sEnd - sStart;
      for (let i = 0; i < dCount; i++) {
        const a = sStart + Math.floor((i * sLen) / dCount);
        const b = sStart + Math.max(Math.floor((i * sLen) / dCount) + 1, Math.floor(((i + 1) * sLen) / dCount));
        let best = 0;
        let bestAbs = -1;
        for (let k = a; k < b && k < src.length; k++) {
          const v = src[k];
          const av = Math.abs(v);
          if (av > bestAbs) {
            bestAbs = av;
            best = v;
          }
        }
        dst[dStart + i] = clamp(best, -1, 1);
      }
    }
  }

  private poolSignedPeak(src: Float32Array, dst: Float32Array): void {
    const srcLen = src.length;
    const dstLen = dst.length;
    for (let i = 0; i < dstLen; i++) {
      const start = Math.floor((i * srcLen) / dstLen);
      const end = Math.max(start + 1, Math.floor(((i + 1) * srcLen) / dstLen));
      let best = 0;
      let bestAbs = -1;
      for (let k = start; k < end && k < srcLen; k++) {
        const v = src[k];
        const a = Math.abs(v);
        if (a > bestAbs) {
          bestAbs = a;
          best = v;
        }
      }
      dst[i] = clamp(best, -1, 1);
    }
  }

  private renderNetworkCanvas(
    telemetry: LiveAITelemetry | null,
    weights?: NeuralWeightViews
  ): void {
    const ctx = this.netCtx;
    if (!ctx) return;

    if (this.layoutCachedW === 0) {
      this.syncNetCanvasResolution();
    }

    const w = this.netLogicalW;
    const h = this.netLogicalH;
    const dpr = this.netDpr;

    ctx.save();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // 1. Clean dark slate canvas + soft subtle grid
    ctx.fillStyle = '#090c10';
    ctx.fillRect(0, 0, w, h);

    ctx.strokeStyle = 'rgba(255, 255, 255, 0.035)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let gx = 40; gx < w; gx += 38) {
      ctx.moveTo(gx + 0.5, 22);
      ctx.lineTo(gx + 0.5, h);
    }
    for (let gy = 30; gy < h; gy += 30) {
      ctx.moveTo(0, gy + 0.5);
      ctx.lineTo(w, gy + 0.5);
    }
    ctx.stroke();

    // 2. Crisp 11.5px Layer Column Headers
    ctx.font = '600 11.5px "Inter", system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillStyle = '#94a3b8';
    ctx.fillText('Sensors', this.posInX[0], 5);
    ctx.fillText('Encoder', this.posEncX[0], 5);
    ctx.fillStyle = '#38bdf8';
    ctx.fillText('GRU', this.posGruX[0], 5);
    ctx.fillStyle = '#94a3b8';
    ctx.fillText('Head', this.posHeadX[0], 5);
    ctx.fillText('Actions', Math.min(w - 28, this.posOutX[0] + 44), 5);

    // True v4 semantic sensor bank labels on far left
    ctx.font = '600 9.5px "IBM Plex Mono", monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    const bankRanges: ReadonlyArray<[string, number, number]> = [
      ['SELF', 0, 3],
      ['ZOM', 4, 9],
      ['RDR', 10, 14],
      ['CMB', 15, 18],
      ['GPS', 19, 22],
      ['SQD', 23, 27],
      ['OBJ', 28, 31],
    ];
    ctx.fillStyle = '#94a3b8';
    for (let b = 0; b < bankRanges.length; b++) {
      const [label, sIdx, eIdx] = bankRanges[b];
      const midY = (this.posInY[sIdx] + this.posInY[eIdx]) * 0.5;
      ctx.fillText(label, 5, midY);
    }

    // 3. Clean highlight container around GRU Recurrent Memory Column + Self-Loop
    const gruTopY = this.posGruY[0] - 5;
    const gruBotY = this.posGruY[VIS_GRU_COUNT - 1] + 5;
    const xGru = this.posGruX[0];

    ctx.fillStyle = 'rgba(56, 189, 248, 0.06)';
    ctx.fillRect(xGru - 8, gruTopY, 16, gruBotY - gruTopY);
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.36)';
    ctx.lineWidth = 1;
    ctx.strokeRect(xGru - 8.5, gruTopY + 0.5, 17, gruBotY - gruTopY - 1);

    const arcY = gruBotY + 1;
    ctx.save();
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.45)';
    ctx.lineWidth = 1.2;
    ctx.setLineDash([3, 2]);
    ctx.beginPath();
    ctx.moveTo(xGru + 7, arcY);
    ctx.quadraticCurveTo(xGru, h - 1, xGru - 7, arcY);
    ctx.stroke();
    ctx.restore();

    const act: NeuralActivations | null = telemetry?.activations ?? null;
    if (act && telemetry?.enabled) {
      const t = this.pulsePhase;
      const omt = 1 - t;
      const px = omt * omt * (xGru + 7) + 2 * omt * t * xGru + t * t * (xGru - 7);
      const py = omt * omt * arcY + 2 * omt * t * (h - 1) + t * t * arcY;
      ctx.fillStyle = '#38bdf8';
      ctx.beginPath();
      ctx.arc(px, py, 2.2, 0, Math.PI * 2);
      ctx.fill();
    }

    // 4. Pool activations & draw Top Strongest Active Synapses
    if (act) {
      this.poolSemanticSensors(act.inputs, this.visInBuf);
      this.poolSignedPeak(act.encoder, this.visEncBuf);
      this.poolSignedPeak(act.gruHidden, this.visGruBuf);
      this.poolSignedPeak(act.headHidden, this.visHeadBuf);

      this.drawLayerSynapses(
        ctx,
        this.visInBuf,
        this.visEncBuf,
        VIS_IN_COUNT,
        VIS_ENC_COUNT,
        weights?.encW,
        NN_INPUT_SIZE,
        NN_ENCODER_SIZE,
        this.posInX,
        this.posInY,
        this.posEncX,
        this.posEncY,
        42,
        false
      );

      this.drawLayerSynapses(
        ctx,
        this.visEncBuf,
        this.visGruBuf,
        VIS_ENC_COUNT,
        VIS_GRU_COUNT,
        weights?.gruWih,
        NN_ENCODER_SIZE,
        NN_GRU_HIDDEN_SIZE * 3,
        this.posEncX,
        this.posEncY,
        this.posGruX,
        this.posGruY,
        40,
        true
      );

      this.drawLayerSynapses(
        ctx,
        this.visGruBuf,
        this.visHeadBuf,
        VIS_GRU_COUNT,
        VIS_HEAD_COUNT,
        weights?.head1W,
        NN_GRU_HIDDEN_SIZE,
        NN_HEAD_HIDDEN_SIZE,
        this.posGruX,
        this.posGruY,
        this.posHeadX,
        this.posHeadY,
        34,
        true
      );

      this.drawLayerSynapses(
        ctx,
        this.visHeadBuf,
        act.outputs,
        VIS_HEAD_COUNT,
        NN_OUTPUT_SIZE,
        weights?.head2W,
        NN_HEAD_HIDDEN_SIZE,
        NN_OUTPUT_SIZE,
        this.posHeadX,
        this.posHeadY,
        this.posOutX,
        this.posOutY,
        28,
        false
      );
    }

    // 5. Draw Neurons for all 5 columns
    this.drawNeuronColumn(
      ctx,
      this.posInX,
      this.posInY,
      VIS_IN_COUNT,
      act ? this.visInBuf : null,
      2.0,
      -1,
      -1
    );
    this.drawNeuronColumn(
      ctx,
      this.posEncX,
      this.posEncY,
      VIS_ENC_COUNT,
      act ? this.visEncBuf : null,
      2.15,
      -1,
      -1
    );
    this.drawNeuronColumn(
      ctx,
      this.posGruX,
      this.posGruY,
      VIS_GRU_COUNT,
      act ? this.visGruBuf : null,
      2.3,
      0,
      VIS_GRU_COUNT
    );
    this.drawNeuronColumn(
      ctx,
      this.posHeadX,
      this.posHeadY,
      VIS_HEAD_COUNT,
      act ? this.visHeadBuf : null,
      2.3,
      -1,
      -1
    );
    this.drawOutputNeuronsAndBars(ctx, act?.outputs ?? null, telemetry?.control ?? null, w);

    // 6. Standby message when awaiting telemetry
    if (!act) {
      const boxW = Math.min(220, w * 0.62);
      const boxH = 28;
      const bx = (w - boxW) * 0.5;
      const by = (h - boxH) * 0.5;
      ctx.fillStyle = 'rgba(14, 17, 22, 0.88)';
      ctx.fillRect(bx, by, boxW, boxH);
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.16)';
      ctx.strokeRect(bx + 0.5, by + 0.5, boxW - 1, boxH - 1);
      ctx.fillStyle = '#cbd5e1';
      ctx.font = '500 12px "Inter", system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('Awaiting live telemetry', w * 0.5, by + boxH * 0.5);
    }

    ctx.restore();
  }

  private drawLayerSynapses(
    ctx: CanvasRenderingContext2D,
    srcActs: Float32Array,
    dstActs: Float32Array,
    srcCount: number,
    dstCount: number,
    weights: Float32Array | undefined,
    fullSrcCount: number,
    fullDstCount: number,
    srcX: Float32Array,
    srcY: Float32Array,
    dstX: Float32Array,
    dstY: Float32Array,
    maxEdges: number,
    isMemoryLayer: boolean
  ): void {
    const k = Math.min(maxEdges, MAX_TOP_EDGES);
    const hasWeights = weights !== undefined && weights.length >= fullDstCount * fullSrcCount;

    let count = 0;
    let minIdx = 0;
    let minVal = Infinity;
    let maxAbs = 0.25;

    for (let d = 0; d < dstCount; d++) {
      const dstVal = d < dstActs.length ? dstActs[d] : 0;
      const dstBoost = 0.42 + 0.58 * Math.abs(dstVal);
      const fullD = Math.min(fullDstCount - 1, Math.floor((d * fullDstCount) / dstCount));
      const rowOff = fullD * fullSrcCount;

      for (let s = 0; s < srcCount; s++) {
        const srcVal = s < srcActs.length ? srcActs[s] : 0;
        if (Math.abs(srcVal) < 0.03) continue;

        const fullS = Math.min(fullSrcCount - 1, Math.floor((s * fullSrcCount) / srcCount));
        const raw = hasWeights ? weights[rowOff + fullS] * srcVal : srcVal * dstVal;
        const sig = raw * dstBoost;
        const absSig = Math.abs(sig);
        if (absSig < 0.02) continue;

        if (absSig > maxAbs) maxAbs = absSig;

        const isMem = isMemoryLayer ? 1 : 0;

        if (count < k) {
          this.edgeSrc[count] = s;
          this.edgeDst[count] = d;
          this.edgeSig[count] = sig;
          this.edgeAbs[count] = absSig;
          this.edgeIsMem[count] = isMem;
          if (absSig < minVal) {
            minVal = absSig;
            minIdx = count;
          }
          count++;
        } else if (absSig > minVal) {
          this.edgeSrc[minIdx] = s;
          this.edgeDst[minIdx] = d;
          this.edgeSig[minIdx] = sig;
          this.edgeAbs[minIdx] = absSig;
          this.edgeIsMem[minIdx] = isMem;

          let newMin = this.edgeAbs[0];
          let newIdx = 0;
          for (let m = 1; m < k; m++) {
            if (this.edgeAbs[m] < newMin) {
              newMin = this.edgeAbs[m];
              newIdx = m;
            }
          }
          minVal = newMin;
          minIdx = newIdx;
        }
      }
    }

    if (count === 0) return;

    const invMax = 1 / maxAbs;
    const tiers: ReadonlyArray<{ lo: number; hi: number; lw: number; alpha: number }> = [
      { lo: 0, hi: 0.42, lw: 0.7, alpha: 0.24 },
      { lo: 0.42, hi: 0.74, lw: 1.0, alpha: 0.52 },
      { lo: 0.74, hi: 1.01, lw: 1.4, alpha: 0.86 },
    ];

    for (let t = 0; t < tiers.length; t++) {
      const tier = tiers[t];
      ctx.lineWidth = tier.lw;

      for (let colorKind = 0; colorKind < 3; colorKind++) {
        let drawnAny = false;
        ctx.beginPath();

        for (let e = 0; e < count; e++) {
          const norm = this.edgeAbs[e] * invMax;
          if (norm < tier.lo || norm >= tier.hi) continue;

          const sig = this.edgeSig[e];
          const kind = sig < 0 ? 2 : this.edgeIsMem[e] === 1 ? 1 : 0;
          if (kind !== colorKind) continue;

          const s = this.edgeSrc[e];
          const d = this.edgeDst[e];
          ctx.moveTo(srcX[s], srcY[s]);
          ctx.lineTo(dstX[d], dstY[d]);
          drawnAny = true;
        }

        if (drawnAny) {
          if (colorKind === 0) {
            ctx.strokeStyle =
              t === 2
                ? `rgba(74, 222, 128, ${tier.alpha})`
                : `rgba(34, 197, 94, ${tier.alpha})`;
          } else if (colorKind === 1) {
            ctx.strokeStyle = `rgba(56, 189, 248, ${tier.alpha})`;
          } else {
            ctx.strokeStyle = `rgba(239, 68, 68, ${tier.alpha})`;
          }
          ctx.stroke();
        }
      }
    }
  }

  private drawNeuronColumn(
    ctx: CanvasRenderingContext2D,
    xs: Float32Array,
    ys: Float32Array,
    count: number,
    values: Float32Array | null,
    radius: number,
    memStartIdx: number,
    memEndIdx: number
  ): void {
    for (let i = 0; i < count; i++) {
      const x = xs[i];
      const y = ys[i];
      const isMem = i >= memStartIdx && i < memEndIdx;
      const v = values && i < values.length ? clamp(values[i], -1, 1) : 0;
      const absV = Math.abs(v);

      if (absV > 0.52) {
        ctx.fillStyle = isMem
          ? `rgba(56, 189, 248, ${(absV * 0.28).toFixed(2)})`
          : v >= 0
            ? `rgba(34, 197, 94, ${(absV * 0.26).toFixed(2)})`
            : `rgba(239, 68, 68, ${(absV * 0.26).toFixed(2)})`;
        ctx.beginPath();
        ctx.arc(x, y, radius + 2.2, 0, Math.PI * 2);
        ctx.fill();
      }

      if (absV < 0.08) {
        ctx.fillStyle = isMem ? '#142a3a' : '#1e2430';
      } else if (isMem) {
        ctx.fillStyle =
          v >= 0
            ? `rgba(56, 189, 248, ${(0.34 + absV * 0.66).toFixed(2)})`
            : `rgba(239, 68, 68, ${(0.32 + absV * 0.66).toFixed(2)})`;
      } else if (v >= 0) {
        ctx.fillStyle = `rgba(34, 197, 94, ${(0.3 + absV * 0.7).toFixed(2)})`;
      } else {
        ctx.fillStyle = `rgba(239, 68, 68, ${(0.3 + absV * 0.7).toFixed(2)})`;
      }

      ctx.beginPath();
      ctx.arc(x, y, radius, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = isMem
        ? 'rgba(125, 211, 252, 0.55)'
        : 'rgba(255, 255, 255, 0.2)';
      ctx.lineWidth = 0.7;
      ctx.stroke();
    }
  }

  private drawOutputNeuronsAndBars(
    ctx: CanvasRenderingContext2D,
    outputs: Float32Array | null,
    control: AIControlOutput | null,
    canvasW: number
  ): void {
    const labelX = this.posOutX[0] + 6;
    const barX = labelX + 30;
    const barW = Math.max(40, canvasW - barX - 6);
    const barH = 4.5;

    ctx.font = '600 9.5px "IBM Plex Mono", monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';

    for (let i = 0; i < NN_OUTPUT_SIZE; i++) {
      const meta = OUTPUT_MOTORS[i];
      const ox = this.posOutX[i];
      const oy = this.posOutY[i];
      const rawVal = outputs && i < outputs.length ? outputs[i] : 0;

      const isActive = this.isOutputMotorActive(i, rawVal, control);

      if (isActive) {
        ctx.fillStyle =
          meta.bipolar && rawVal < 0
            ? 'rgba(245, 158, 11, 0.32)'
            : 'rgba(56, 189, 248, 0.25)';
        ctx.beginPath();
        ctx.arc(ox, oy, 4.1, 0, Math.PI * 2);
        ctx.fill();
      }

      ctx.fillStyle = isActive
        ? meta.bipolar && rawVal < 0
          ? meta.negColor
          : meta.activeColor
        : '#1e2430';
      ctx.beginPath();
      ctx.arc(ox, oy, 2.5, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = isActive ? 'rgba(255, 255, 255, 0.78)' : 'rgba(255, 255, 255, 0.24)';
      ctx.lineWidth = 0.8;
      ctx.stroke();

      ctx.fillStyle = isActive ? '#f3f4f6' : '#94a3b8';
      ctx.fillText(meta.short, labelX, oy + 0.5);

      const by = Math.round(oy - barH * 0.5);
      ctx.fillStyle = 'rgba(255, 255, 255, 0.08)';
      ctx.fillRect(barX, by, barW, barH);

      if (meta.bipolar) {
        const v = clamp(rawVal, -1, 1);
        const midX = barX + barW * 0.5;
        const fillW = Math.abs(v) * (barW * 0.5);
        if (fillW > 0.5) {
          ctx.fillStyle = v >= 0 ? meta.activeColor : meta.negColor;
          if (v >= 0) {
            ctx.fillRect(midX, by, fillW, barH);
          } else {
            ctx.fillRect(midX - fillW, by, fillW, barH);
          }
        }
        ctx.fillStyle = 'rgba(255, 255, 255, 0.35)';
        ctx.fillRect(midX - 0.5, by - 1, 1, barH + 2);
      } else {
        const v = clamp(rawVal, 0, 1);
        const fillW = v * barW;
        if (fillW > 0.5) {
          ctx.fillStyle = isActive ? meta.activeColor : 'rgba(148, 163, 184, 0.45)';
          ctx.fillRect(barX, by, fillW, barH);
        }
      }
    }
  }

  private isOutputMotorActive(
    idx: number,
    rawVal: number,
    control: AIControlOutput | null
  ): boolean {
    if (control) {
      switch (idx) {
        case 0:
          return Math.abs(control.moveForward) > 0.18;
        case 1:
          return Math.abs(control.moveStrafe) > 0.18;
        case 2:
          return Math.abs(control.turnYawRate) > 0.35;
        case 3:
          return Math.abs(control.aimPitchRate) > 0.25;
        case 4:
          return control.sprint;
        case 5:
          return control.fire;
        case 6:
          return control.ads;
        case 7:
          return control.reload;
        case 8:
          return control.knife;
        case 9:
          return control.interact;
        case 10:
          return control.grenade;
        case 11:
          return control.switchWeapon;
        case 12:
          return control.jump;
        case 13:
          return control.crouchSlide;
        case 14:
          return control.monkeyBomb;
        case 15:
          return control.fieldUpgrade;
      }
    }
    return idx < 4 ? Math.abs(rawVal) > 0.22 : rawVal > 0.5;
  }

  // ==========================================================================
  // AI Training Lab Modal Views (5 KPIs, 290px Chart, Table, 2-Col Tactics)
  // ==========================================================================

  private setChartMode(mode: ChartMode): void {
    if (this.chartMode === mode) return;
    this.chartMode = mode;
    this.labTabFitnessEl.classList.toggle('is-active', mode === 'fitness');
    this.labTabCombatEl.classList.toggle('is-active', mode === 'combat');
    this.renderLabChart();
  }

  private rebuildLabViews(): void {
    const b = this.bundle;

    // Compute Peak Round & Peak Fitness across history and milestones
    let peakRound = 1;
    let peakFitness = 0;
    for (const h of b.history) {
      if (h.bestRound > peakRound) peakRound = h.bestRound;
      if (h.bestFitness > peakFitness) peakFitness = h.bestFitness;
    }
    for (const ms of b.milestones) {
      if (ms.metrics.roundReached > peakRound) peakRound = ms.metrics.roundReached;
      if (ms.fitness > peakFitness) peakFitness = ms.fitness;
    }

    // 1. 5 Clean KPI Cards
    this.labKpiGensEl.textContent = b.totalGenerations.toLocaleString();
    this.labKpiEpisodesEl.textContent = b.totalEpisodesSimulated.toLocaleString();
    this.labKpiParamsEl.textContent = b.paramCount.toLocaleString();
    this.labKpiPeakRoundEl.textContent = `R${peakRound}`;
    this.labKpiPeakFitnessEl.textContent = Math.round(peakFitness).toLocaleString();

    // 2. Spacious Checkpoint Comparison Table
    this.labTableCountEl.textContent = `${b.milestones.length} saved checkpoints`;
    this.labTableBodyEl.textContent = '';
    this.labLoadBtnMap.clear();
    this.labRowMap.clear();

    let bestMilestoneFitness = -Infinity;
    for (const m of b.milestones) {
      if (m.fitness > bestMilestoneFitness) bestMilestoneFitness = m.fitness;
    }

    for (const brain of b.milestones) {
      const m = brain.metrics;
      const tr = document.createElement('tr');
      if (brain.fitness >= bestMilestoneFitness && b.milestones.length > 1) {
        tr.classList.add('is-best');
      }

      // Col 1: Checkpoint Name & Summary
      const tdName = document.createElement('td');
      const cellWrap = document.createElement('div');
      cellWrap.className = 'nl-brain-cell';

      const topRow = document.createElement('div');
      topRow.className = 'nl-brain-cell-top';
      const genTag = document.createElement('span');
      genTag.className = 'nl-gen-tag';
      genTag.textContent = `Gen ${brain.generation}`;
      const nameSpan = document.createElement('span');
      nameSpan.className = 'nl-brain-cell-name';
      nameSpan.textContent = brain.name;
      topRow.append(genTag, nameSpan);

      const sumSpan = document.createElement('span');
      sumSpan.className = 'nl-brain-cell-summary';
      sumSpan.textContent = brain.summary;

      cellWrap.append(topRow, sumSpan);
      tdName.appendChild(cellWrap);

      // Col 2..7: Tabular Metrics
      const tdRound = this.makeNumCell(`R${m.roundReached}`);
      const tdKills = this.makeNumCell(m.kills.toLocaleString());
      const tdHs = this.makeNumCell(`${Math.round(clamp(m.headshotRate, 0, 1) * 100)}%`);

      // Kiting with clean bar
      const tdKite = document.createElement('td');
      tdKite.className = 'is-num';
      const kiteWrap = document.createElement('div');
      kiteWrap.className = 'nl-kite-cell';
      const kitePct = Math.round(clamp(m.kitingScore, 0, 1) * 100);
      const kiteText = document.createElement('span');
      kiteText.textContent = `${kitePct}%`;
      const miniBar = document.createElement('span');
      miniBar.className = 'nl-mini-bar';
      const miniFill = document.createElement('div');
      miniFill.className = 'nl-mini-bar-fill';
      miniFill.style.width = `${kitePct}%`;
      miniBar.appendChild(miniFill);
      kiteWrap.append(kiteText, miniBar);
      tdKite.appendChild(kiteWrap);

      const tdDoors = this.makeNumCell(String(m.doorsOpened));
      const tdPerks = this.makeNumCell(
        m.powerActivated ? `${m.perksBought} + Pwr` : String(m.perksBought)
      );

      // Col 8: Fitness
      const tdFit = document.createElement('td');
      tdFit.className = 'is-num nl-fit-val';
      tdFit.textContent = Math.round(brain.fitness).toLocaleString();

      // Col 9: Load / Active Pill Button
      const tdAct = document.createElement('td');
      tdAct.className = 'is-num';
      const loadBtn = document.createElement('button');
      loadBtn.type = 'button';
      loadBtn.className = 'nl-load-btn';
      loadBtn.textContent = 'Load';
      loadBtn.addEventListener('click', (e) => {
        e.preventDefault();
        e.stopPropagation();
        this.callbacks.onSelectBrain(brain.id);
      });
      this.labLoadBtnMap.set(brain.id, loadBtn);
      tdAct.appendChild(loadBtn);

      tr.append(tdName, tdRound, tdKills, tdHs, tdKite, tdDoors, tdPerks, tdFit, tdAct);
      this.labRowMap.set(brain.id, tr);
      this.labTableBodyEl.appendChild(tr);
    }

    // 3. Spacious 2-Column Discovered Tactics Cards
    this.labTacticsCountEl.textContent = `${b.discoveredTactics.length} of ${TACTIC_CATALOG.length} discovered`;
    this.labTacticsGridEl.textContent = '';
    this.labTechCardEls.clear();

    const sortedTactics = [...b.discoveredTactics].sort(
      (a, c) => a.discoveredAtGen - c.discoveredAtGen
    );

    if (sortedTactics.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'nl-empty-state';
      empty.textContent =
        'No emergent tactics recorded yet. Run evolution to discover survival behaviors.';
      this.labTacticsGridEl.appendChild(empty);
    } else {
      for (const rec of sortedTactics) {
        const card = document.createElement('article');
        card.className = 'nl-tech-card';

        const head = document.createElement('div');
        head.className = 'nl-tech-head';

        const left = document.createElement('div');
        left.className = 'nl-tech-left';

        const nameEl = document.createElement('h4');
        nameEl.className = 'nl-tech-name';
        nameEl.textContent = rec.name;

        const genBadge = document.createElement('span');
        genBadge.className = 'nl-tech-gen';
        genBadge.textContent = `Gen ${rec.discoveredAtGen}`;

        left.append(nameEl, genBadge);

        const metricEl = document.createElement('span');
        metricEl.className = 'nl-tech-metric';
        metricEl.textContent = rec.metricValue;

        head.append(left, metricEl);

        const descEl = document.createElement('p');
        descEl.className = 'nl-tech-desc';
        descEl.textContent = rec.description;

        const liveTag = document.createElement('span');
        liveTag.className = 'nl-tech-live-tag';
        liveTag.textContent = '● Active Now';

        card.append(head, descEl, liveTag);
        this.labTechCardEls.set(rec.id, card);
        this.labTacticsGridEl.appendChild(card);
      }
    }
  }

  private makeNumCell(text: string): HTMLTableCellElement {
    const td = document.createElement('td');
    td.className = 'is-num';
    td.textContent = text;
    return td;
  }

  // ==========================================================================
  // Sharper 290px Canvas2D Training Curve Chart
  // ==========================================================================

  private handleChartHover(e: MouseEvent): void {
    const history = this.bundle.history;
    if (history.length === 0) return;

    const rect = this.labChartCanvas.getBoundingClientRect();
    const relX = e.clientX - rect.left;
    const padL = 70;
    const padR = 58;
    const plotW = Math.max(10, rect.width - padL - padR);
    const norm = clamp((relX - padL) / plotW, 0, 1);
    const idx =
      history.length === 1 ? 0 : Math.round(norm * (history.length - 1));

    if (idx !== this.chartHoverIdx) {
      this.chartHoverIdx = idx;
      this.labTooltipEl.classList.toggle('is-left', norm > 0.56);
      this.renderLabChart();
      this.updateChartTooltip(history[idx]);
    }
  }

  private updateChartTooltip(entry: GenerationLogEntry): void {
    this.labTooltipEl.textContent = '';

    const discoveredHere = this.bundle.discoveredTactics.filter(
      (t) => t.discoveredAtGen === entry.generation
    );

    const head = document.createElement('div');
    head.className = 'nl-tt-head';
    head.textContent = `Generation ${entry.generation}`;
    this.labTooltipEl.appendChild(head);

    const rows: Array<[string, string]> = [
      ['Best Fitness', Math.round(entry.bestFitness).toLocaleString()],
      ['Avg Fitness', Math.round(entry.avgFitness).toLocaleString()],
      ['Best Round', `Round ${entry.bestRound}`],
      ['Best Kills', `${entry.bestKills} (avg ${entry.avgKills.toFixed(1)})`],
      ['Headshot Rate', `${Math.round(entry.bestHeadshotRate * 100)}%`],
      ['Kiting Score', `${Math.round(entry.bestKitingScore * 100)}%`],
      ['Doors & Perks', `${entry.bestDoorsOpened} doors · ${entry.bestPerksBought} perks`],
    ];

    for (const [k, v] of rows) {
      const row = document.createElement('div');
      row.className = 'nl-tt-row';
      const kSpan = document.createElement('span');
      kSpan.className = 'nl-tt-key';
      kSpan.textContent = k;
      const vSpan = document.createElement('span');
      vSpan.className = 'nl-tt-val';
      vSpan.textContent = v;
      row.append(kSpan, vSpan);
      this.labTooltipEl.appendChild(row);
    }

    if (discoveredHere.length > 0) {
      const disc = document.createElement('div');
      disc.className = 'nl-tt-disc';
      disc.textContent = `Unlocked: ${discoveredHere.map((d) => d.name).join(', ')}`;
      this.labTooltipEl.appendChild(disc);
    }

    this.labTooltipEl.classList.add('is-visible');
  }

  private renderLabChart(): void {
    const ctx = this.labChartCtx;
    if (!ctx) return;

    const rect = this.labChartCanvas.getBoundingClientRect();
    const w = Math.max(360, Math.round(rect.width || 920));
    const h = Math.max(240, Math.round(rect.height || 290));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    this.labChartCanvas.width = Math.round(w * dpr);
    this.labChartCanvas.height = Math.round(h * dpr);

    ctx.save();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Clean dark chart canvas
    ctx.fillStyle = '#0a0d12';
    ctx.fillRect(0, 0, w, h);

    const history = this.bundle.history;
    const padL = 70;
    const padR = 58;
    const padT = 36;
    const padB = 34;
    const plotW = Math.max(40, w - padL - padR);
    const plotH = Math.max(40, h - padT - padB);

    if (history.length === 0) {
      ctx.fillStyle = '#94a3b8';
      ctx.font = '500 13px "Inter", system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('No training history recorded yet', w * 0.5, h * 0.5);
      ctx.restore();
      return;
    }

    const n = history.length;
    const xForIndex = (i: number): number =>
      n === 1 ? padL + plotW * 0.5 : padL + (i / (n - 1)) * plotW;

    // Soft horizontal gridlines
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.065)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let g = 0; g <= 4; g++) {
      const gy = Math.round(padT + (g / 4) * plotH) + 0.5;
      ctx.moveTo(padL, gy);
      ctx.lineTo(padL + plotW, gy);
    }
    ctx.stroke();

    // Subtle axes
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.16)';
    ctx.beginPath();
    ctx.moveTo(padL + 0.5, padT);
    ctx.lineTo(padL + 0.5, padT + plotH + 0.5);
    ctx.lineTo(padL + plotW, padT + plotH + 0.5);
    ctx.stroke();

    // Tactic discovery subtle vertical pins
    const minGen = history[0].generation;
    const maxGen = history[n - 1].generation;
    const genSpan = Math.max(1, maxGen - minGen);

    ctx.save();
    ctx.setLineDash([3, 4]);
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.2)';
    ctx.lineWidth = 1;
    for (const tac of this.bundle.discoveredTactics) {
      const frac = clamp((tac.discoveredAtGen - minGen) / genSpan, 0, 1);
      const tx = padL + frac * plotW;
      ctx.beginPath();
      ctx.moveTo(tx, padT);
      ctx.lineTo(tx, padT + plotH);
      ctx.stroke();

      ctx.fillStyle = '#38bdf8';
      ctx.beginPath();
      ctx.arc(tx, padT, 3, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();

    if (this.chartMode === 'fitness') {
      let maxFit = 100;
      let minFit = 0;
      let maxRound = 2;
      for (let i = 0; i < n; i++) {
        if (history[i].bestFitness > maxFit) maxFit = history[i].bestFitness;
        if (history[i].avgFitness < minFit) minFit = history[i].avgFitness;
        if (history[i].bestRound > maxRound) maxRound = history[i].bestRound;
      }
      maxFit *= 1.08;
      const fitRange = Math.max(1, maxFit - minFit);
      const yFit = (v: number): number => padT + plotH - ((v - minFit) / fitRange) * plotH;
      const yRound = (r: number): number =>
        padT + plotH - (r / Math.max(1, maxRound + 0.5)) * plotH;

      // Best Fitness soft emerald fill
      const grad = ctx.createLinearGradient(0, padT, 0, padT + plotH);
      grad.addColorStop(0, 'rgba(34, 197, 94, 0.22)');
      grad.addColorStop(1, 'rgba(34, 197, 94, 0.01)');
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.moveTo(xForIndex(0), padT + plotH);
      for (let i = 0; i < n; i++) {
        ctx.lineTo(xForIndex(i), yFit(history[i].bestFitness));
      }
      ctx.lineTo(xForIndex(n - 1), padT + plotH);
      ctx.closePath();
      ctx.fill();

      // Best Round sky-blue curve (right axis)
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.78)';
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const px = xForIndex(i);
        const py = yRound(history[i].bestRound);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      // Avg Fitness amber dashed curve
      ctx.save();
      ctx.strokeStyle = '#f59e0b';
      ctx.lineWidth = 1.6;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const px = xForIndex(i);
        const py = yFit(history[i].avgFitness);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();

      // Best Fitness primary emerald curve
      ctx.strokeStyle = '#22c55e';
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const px = xForIndex(i);
        const py = yFit(history[i].bestFitness);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      // Y-axis Left Labels (Fitness) — crisp 12px IBM Plex Mono
      ctx.font = '500 12px "IBM Plex Mono", monospace';
      ctx.fillStyle = '#94a3b8';
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      for (let g = 0; g <= 4; g++) {
        const val = maxFit - (g / 4) * fitRange;
        const gy = padT + (g / 4) * plotH;
        ctx.fillText(Math.round(val).toLocaleString(), padL - 10, gy);
      }

      // Y-axis Right Labels (Round)
      ctx.fillStyle = '#38bdf8';
      ctx.textAlign = 'left';
      for (let g = 0; g <= 4; g++) {
        const rVal = ((4 - g) / 4) * (maxRound + 0.5);
        const gy = padT + (g / 4) * plotH;
        ctx.fillText(`R${Math.max(1, Math.round(rVal))}`, padL + plotW + 10, gy);
      }

      this.drawChartLegend(ctx, padL, 14, [
        { color: '#22c55e', label: 'Best Fitness' },
        { color: '#f59e0b', label: 'Avg Fitness' },
        { color: '#38bdf8', label: 'Best Round' },
      ]);

      if (this.chartHoverIdx >= 0 && this.chartHoverIdx < n) {
        const hx = xForIndex(this.chartHoverIdx);
        const entry = history[this.chartHoverIdx];
        this.drawHoverCrosshair(ctx, hx, padT, plotH, [
          { y: yFit(entry.bestFitness), color: '#22c55e' },
          { y: yFit(entry.avgFitness), color: '#f59e0b' },
          { y: yRound(entry.bestRound), color: '#38bdf8' },
        ]);
      }
    } else {
      // Round & Kills mode: Best Kills (left axis), Best Round & Kiting % (right axis)
      let maxKills = 5;
      let maxRound = 2;
      for (let i = 0; i < n; i++) {
        if (history[i].bestKills > maxKills) maxKills = history[i].bestKills;
        if (history[i].bestRound > maxRound) maxRound = history[i].bestRound;
      }
      maxKills = Math.ceil(maxKills * 1.12);
      const yKills = (k: number): number => padT + plotH - (k / maxKills) * plotH;
      const yRound = (r: number): number =>
        padT + plotH - (r / Math.max(1, maxRound + 0.5)) * plotH;

      // Best Kills subtle crimson area
      const grad = ctx.createLinearGradient(0, padT, 0, padT + plotH);
      grad.addColorStop(0, 'rgba(239, 68, 68, 0.22)');
      grad.addColorStop(1, 'rgba(239, 68, 68, 0.01)');
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.moveTo(xForIndex(0), padT + plotH);
      for (let i = 0; i < n; i++) {
        ctx.lineTo(xForIndex(i), yKills(history[i].bestKills));
      }
      ctx.lineTo(xForIndex(n - 1), padT + plotH);
      ctx.closePath();
      ctx.fill();

      // Best Round (sky blue)
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const px = xForIndex(i);
        const py = yRound(history[i].bestRound);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      // Avg Kills (amber dashed)
      ctx.save();
      ctx.strokeStyle = '#f59e0b';
      ctx.lineWidth = 1.6;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const px = xForIndex(i);
        const py = yKills(history[i].avgKills);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();

      // Best Kills (crimson)
      ctx.strokeStyle = '#ef4444';
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const px = xForIndex(i);
        const py = yKills(history[i].bestKills);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      // Left axis: Kills
      ctx.font = '500 12px "IBM Plex Mono", monospace';
      ctx.fillStyle = '#fca5a5';
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      for (let g = 0; g <= 4; g++) {
        const kv = Math.round(((4 - g) / 4) * maxKills);
        ctx.fillText(String(kv), padL - 10, padT + (g / 4) * plotH);
      }

      // Right axis: Round
      ctx.fillStyle = '#38bdf8';
      ctx.textAlign = 'left';
      for (let g = 0; g <= 4; g++) {
        const rv = ((4 - g) / 4) * (maxRound + 0.5);
        ctx.fillText(`R${Math.max(1, Math.round(rv))}`, padL + plotW + 10, padT + (g / 4) * plotH);
      }

      this.drawChartLegend(ctx, padL, 14, [
        { color: '#ef4444', label: 'Best Kills' },
        { color: '#f59e0b', label: 'Avg Kills' },
        { color: '#38bdf8', label: 'Best Round' },
      ]);

      if (this.chartHoverIdx >= 0 && this.chartHoverIdx < n) {
        const hx = xForIndex(this.chartHoverIdx);
        const entry = history[this.chartHoverIdx];
        this.drawHoverCrosshair(ctx, hx, padT, plotH, [
          { y: yKills(entry.bestKills), color: '#ef4444' },
          { y: yKills(entry.avgKills), color: '#f59e0b' },
          { y: yRound(entry.bestRound), color: '#38bdf8' },
        ]);
      }
    }

    // X-axis generation tick labels (crisp 12px IBM Plex Mono)
    ctx.font = '500 12px "IBM Plex Mono", monospace';
    ctx.fillStyle = '#94a3b8';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    const xTicks = Math.min(7, n);
    for (let t = 0; t < xTicks; t++) {
      const idx = xTicks === 1 ? 0 : Math.round((t / (xTicks - 1)) * (n - 1));
      ctx.fillText(`Gen ${history[idx].generation}`, xForIndex(idx), padT + plotH + 10);
    }

    // Milestone amber ticks along X-axis
    for (const ms of this.bundle.milestones) {
      const frac = clamp((ms.generation - minGen) / genSpan, 0, 1);
      const mx = padL + frac * plotW;
      ctx.fillStyle = '#fbbf24';
      ctx.fillRect(mx - 1.5, padT + plotH - 3, 3, 6);
    }

    ctx.restore();
  }

  private drawChartLegend(
    ctx: CanvasRenderingContext2D,
    startX: number,
    y: number,
    items: ReadonlyArray<{ color: string; label: string }>
  ): void {
    ctx.font = '500 12px "Inter", system-ui, sans-serif';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    let x = startX;
    for (const item of items) {
      ctx.fillStyle = item.color;
      ctx.beginPath();
      ctx.arc(x + 4, y, 4, 0, Math.PI * 2);
      ctx.fill();
      x += 14;
      ctx.fillStyle = '#cbd5e1';
      ctx.fillText(item.label, x, y);
      x += ctx.measureText(item.label).width + 20;
    }
  }

  private drawHoverCrosshair(
    ctx: CanvasRenderingContext2D,
    hx: number,
    padT: number,
    plotH: number,
    dots: ReadonlyArray<{ y: number; color: string }>
  ): void {
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.32)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(hx + 0.5, padT);
    ctx.lineTo(hx + 0.5, padT + plotH);
    ctx.stroke();

    for (const d of dots) {
      ctx.fillStyle = d.color;
      ctx.beginPath();
      ctx.arc(hx, d.y, 4.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = '#0a0d12';
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
  }
}
