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
}

interface TacticDisplayMeta {
  id: DiscoveredTacticId;
  shortLabel: string;
  tone: 'emerald' | 'cobalt' | 'crimson' | 'brass';
}

const TACTIC_CATALOG: readonly TacticDisplayMeta[] = [
  { id: 'horde_kiting', shortLabel: 'HORDE KITING', tone: 'emerald' },
  { id: 'headshot_precision', shortLabel: 'HEADSHOT LOCK', tone: 'crimson' },
  { id: 'knife_economy', shortLabel: 'KNIFE ECONOMY', tone: 'crimson' },
  { id: 'wall_avoidance', shortLabel: 'WALL AVOID', tone: 'cobalt' },
  { id: 'safe_reload', shortLabel: 'SAFE RELOAD', tone: 'brass' },
  { id: 'sector_expansion', shortLabel: 'DOOR RUSH', tone: 'brass' },
  { id: 'power_perk_rush', shortLabel: 'POWER/PERK', tone: 'cobalt' },
  { id: 'crowd_grenade', shortLabel: 'CROWD GRENADE', tone: 'crimson' },
  { id: 'powerup_intercept', shortLabel: 'DROP INTERCEPT', tone: 'emerald' },
  { id: 'weapon_upgrade', shortLabel: 'UPGRADE', tone: 'cobalt' },
];

interface OutputMotorMeta {
  short: string;
  bipolar: boolean;
  activeColor: string;
  negColor: string;
}

const OUTPUT_MOTORS: readonly OutputMotorMeta[] = [
  { short: 'FWD', bipolar: true, activeColor: '#22c55e', negColor: '#d9a441' },
  { short: 'STR', bipolar: true, activeColor: '#38bdf8', negColor: '#d9a441' },
  { short: 'YAW', bipolar: true, activeColor: '#38bdf8', negColor: '#f2c66d' },
  { short: 'PIT', bipolar: true, activeColor: '#38bdf8', negColor: '#f2c66d' },
  { short: 'SPR', bipolar: false, activeColor: '#22c55e', negColor: '#22c55e' },
  { short: 'FIRE', bipolar: false, activeColor: '#ef4444', negColor: '#ef4444' },
  { short: 'ADS', bipolar: false, activeColor: '#38bdf8', negColor: '#38bdf8' },
  { short: 'RLD', bipolar: false, activeColor: '#f2c66d', negColor: '#f2c66d' },
  { short: 'KNF', bipolar: false, activeColor: '#ef4444', negColor: '#ef4444' },
  { short: 'USE', bipolar: false, activeColor: '#f2c66d', negColor: '#f2c66d' },
  { short: 'GRN', bipolar: false, activeColor: '#f97316', negColor: '#f97316' },
  { short: 'SWP', bipolar: false, activeColor: '#38bdf8', negColor: '#38bdf8' },
];

const SIM_SPEEDS: readonly number[] = [1, 2, 4];
const NET_REDRAW_INTERVAL_MS = 40; // ~25 Hz canvas refresh (<0.3ms/frame average)
const TACTIC_HOLD_MS = 480; // Keeps fast transient tactics legible without flicker
const MAX_TOP_EDGES = 56;

// Downsampled visual column sizes for crisp 344x196 canvas readability (zero-GC)
const VIS_IN_COUNT = 32; // 64 sensors pooled 2:1 into 5 clear tactical banks
const VIS_ENC_COUNT = 24; // 128 encoder units pooled
const VIS_GRU_COUNT = 24; // 128 GRU recurrent state units pooled
const VIS_HEAD_COUNT = 16; // 64 head units pooled

type ChartMode = 'fitness' | 'combat';

function formatShortBrainLabel(brain: NeuralNetJSON, compact: boolean): string {
  const lowerId = brain.id.toLowerCase();
  const lowerName = brain.name.toLowerCase();
  if (lowerId === 'champion' || lowerName.includes('champion')) {
    return compact ? 'CHAMP' : 'Champion';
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
  private readonly statusTextEl: HTMLSpanElement;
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
  private netLogicalW = 344;
  private netLogicalH = 196;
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

  // Thought & Tactics Strip
  private readonly thoughtTextEl: HTMLSpanElement;
  private readonly tacticPillEls = new Map<DiscoveredTacticId, HTMLSpanElement>();
  private readonly tacticHoldUntil = new Float64Array(TACTIC_CATALOG.length);

  // Live Evolution Controls
  private readonly evolveBtnEl: HTMLButtonElement;
  private readonly autoEvolveBtnEl: HTMLButtonElement;
  private readonly autoEvolveTextEl: HTMLSpanElement;
  private readonly genCounterEl: HTMLSpanElement;
  private readonly paramCounterEl: HTMLSpanElement;

  // Evolution Lab Modal
  private readonly labModalEl: HTMLDivElement;
  private readonly labCardEl: HTMLDivElement;
  private readonly labCloseBtnEl: HTMLButtonElement;
  private readonly labKpiGensEl: HTMLSpanElement;
  private readonly labKpiPopEl: HTMLSpanElement;
  private readonly labKpiEpisodesEl: HTMLSpanElement;
  private readonly labKpiParamsEl: HTMLSpanElement;
  private readonly labKpiTacticsEl: HTMLSpanElement;
  private readonly labTabFitnessEl: HTMLButtonElement;
  private readonly labTabCombatEl: HTMLButtonElement;
  private readonly labChartCanvas: HTMLCanvasElement;
  private readonly labChartCtx: CanvasRenderingContext2D | null;
  private readonly labTooltipEl: HTMLDivElement;
  private readonly labTableBodyEl: HTMLTableSectionElement;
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
    // 1. Build Root Container & Top-Right Tactical Neural Panel
    // ------------------------------------------------------------------------
    this.rootEl = document.createElement('div');
    this.rootEl.className = 'nl-root';

    this.panelEl = document.createElement('section');
    this.panelEl.className = 'nl-panel';
    this.panelEl.setAttribute('aria-label', 'Project Lazarus Neural Pilot HUD');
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

    const brandTitles = document.createElement('div');
    brandTitles.className = 'nl-brand-titles';

    const badgeTitle = document.createElement('div');
    badgeTitle.className = 'nl-badge-title';
    badgeTitle.appendChild(document.createTextNode('PROJECT LAZARUS '));
    const slash = document.createElement('span');
    slash.className = 'nl-slash';
    slash.textContent = '//';
    badgeTitle.appendChild(slash);
    badgeTitle.appendChild(document.createTextNode(' NEURAL PILOT'));

    this.statusTextEl = document.createElement('span');
    this.statusTextEl.className = 'nl-status-text';
    this.statusTextEl.textContent = 'AI PILOT ACTIVE';

    brandTitles.append(badgeTitle, this.statusTextEl);
    brand.append(statusDot, brandTitles);

    const headerRight = document.createElement('div');
    headerRight.className = 'nl-header-right';

    this.collapseBtnEl = document.createElement('button');
    this.collapseBtnEl.type = 'button';
    this.collapseBtnEl.className = 'nl-collapse-btn';
    this.collapseBtnEl.title = 'Collapse / Expand Neural Telemetry [N]';
    this.collapseBtnEl.textContent = '▾ [N]';
    this.bindClick(this.collapseBtnEl, () => this.toggleCollapsed());

    headerRight.appendChild(this.collapseBtnEl);
    headerTop.append(brand, headerRight);

    // Quick Action Row: TAKE OVER [TAB] | 1x 2x 4x | EVOLUTION LAB
    const actionsRow = document.createElement('div');
    actionsRow.className = 'nl-actions-row';

    this.pilotBtnEl = document.createElement('button');
    this.pilotBtnEl.type = 'button';
    this.pilotBtnEl.className = 'nl-pilot-btn';
    this.pilotBtnTextEl = document.createElement('span');
    this.pilotBtnTextEl.textContent = 'TAKE OVER';
    const tabKbd = document.createElement('span');
    tabKbd.className = 'nl-kbd-mini';
    tabKbd.textContent = 'TAB';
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
      btn.textContent = `${spd}×`;
      btn.title = `Set Simulation Speed to ${spd}×`;
      this.bindClick(btn, () => this.callbacks.onSetSimSpeed(spd));
      this.speedBtnMap.set(spd, btn);
      speedGroup.appendChild(btn);
    }

    this.labBtnEl = document.createElement('button');
    this.labBtnEl.type = 'button';
    this.labBtnEl.className = 'nl-lab-btn';
    this.labBtnEl.title = 'Open Evolution Lab, Learning Curve & Discovered Techniques';
    const labLabel = document.createElement('span');
    labLabel.textContent = 'EVOLUTION LAB';
    this.labCountEl = document.createElement('span');
    this.labCountEl.className = 'nl-lab-count';
    this.labCountEl.textContent = String(bundle.discoveredTactics.length);
    this.labBtnEl.append(labLabel, this.labCountEl);
    this.bindClick(this.labBtnEl, () => this.setLabOpen(true));

    actionsRow.append(this.pilotBtnEl, speedGroup, this.labBtnEl);
    header.append(headerTop, actionsRow);

    // ------------------------------------------------------------------------
    // 2. Collapsible Body: Brain Selector, Live Neural Graph, Thought, Tactics, Evolve
    // ------------------------------------------------------------------------
    const body = document.createElement('div');
    body.className = 'nl-body';

    // Brain Checkpoint Selector Row
    const brainBar = document.createElement('div');
    brainBar.className = 'nl-brain-bar';

    const brainLabel = document.createElement('span');
    brainLabel.className = 'nl-brain-label';
    brainLabel.textContent = 'BRAIN';

    this.brainPillsEl = document.createElement('div');
    this.brainPillsEl.className = 'nl-brain-pills';

    this.brainSelectEl = document.createElement('select');
    this.brainSelectEl.className = 'nl-brain-select';
    this.brainSelectEl.setAttribute('aria-label', 'Select Brain Generation');
    const onSelectChange = () => {
      if (this.brainSelectEl.value) {
        this.callbacks.onSelectBrain(this.brainSelectEl.value);
      }
    };
    this.brainSelectEl.addEventListener('change', onSelectChange);
    this.cleanupFns.push(() => this.brainSelectEl.removeEventListener('change', onSelectChange));

    brainBar.append(brainLabel, this.brainPillsEl, this.brainSelectEl);

    // Live Neural Network Canvas Viewport
    const canvasFrame = document.createElement('div');
    canvasFrame.className = 'nl-canvas-frame';

    this.netCanvas = document.createElement('canvas');
    this.netCanvas.className = 'nl-net-canvas';
    this.netCanvas.setAttribute('aria-label', 'Live Recurrent Neural Network Firing Visualizer');
    this.netCtx = this.netCanvas.getContext('2d', { alpha: false });

    const canvasLegend = document.createElement('div');
    canvasLegend.className = 'nl-canvas-legend';

    const archSpan = document.createElement('span');
    archSpan.textContent = `${NN_INPUT_SIZE}→${NN_ENCODER_SIZE}→GRU(${NN_GRU_HIDDEN_SIZE})→${NN_HEAD_HIDDEN_SIZE}→${NN_OUTPUT_SIZE}`;

    const legendKeys = document.createElement('span');
    legendKeys.className = 'nl-legend-keys';
    legendKeys.append(
      this.makeLegendItem('nl-swatch-excite', 'EXCIT'),
      this.makeLegendItem('nl-swatch-mem', 'MEM'),
      this.makeLegendItem('nl-swatch-inhibit', 'INHIB')
    );

    canvasLegend.append(archSpan, legendKeys);
    canvasFrame.append(this.netCanvas, canvasLegend);

    // Live Thought Telemetry Ticker
    const thoughtBar = document.createElement('div');
    thoughtBar.className = 'nl-thought-bar';

    const caret = document.createElement('span');
    caret.className = 'nl-thought-caret';
    caret.textContent = '>';

    this.thoughtTextEl = document.createElement('span');
    this.thoughtTextEl.className = 'nl-thought-text';
    this.thoughtTextEl.textContent = 'Initializing egocentric sensorimotor cortex...';

    thoughtBar.append(caret, this.thoughtTextEl);

    // Active Discovered Tactics Strip (pre-created once, zero per-tick rebuilds)
    const tacticsGrid = document.createElement('div');
    tacticsGrid.className = 'nl-tactics-grid';

    for (const meta of TACTIC_CATALOG) {
      const pill = document.createElement('span');
      pill.className = 'nl-tactic-pill';
      pill.dataset.tactic = meta.id;
      pill.dataset.tone = meta.tone;
      pill.textContent = meta.shortLabel;
      this.tacticPillEls.set(meta.id, pill);
      tacticsGrid.appendChild(pill);
    }

    // Live Online Neuroevolution Footer Controls
    const evolveRow = document.createElement('div');
    evolveRow.className = 'nl-evolve-row';

    this.evolveBtnEl = document.createElement('button');
    this.evolveBtnEl.type = 'button';
    this.evolveBtnEl.className = 'nl-evolve-btn';
    this.evolveBtnEl.textContent = 'EVOLVE +1 GEN';
    this.evolveBtnEl.title = 'Run a fast live neuroevolution tournament mutating the active brain';
    this.bindClick(this.evolveBtnEl, () => this.callbacks.onEvolveGeneration());

    this.autoEvolveBtnEl = document.createElement('button');
    this.autoEvolveBtnEl.type = 'button';
    this.autoEvolveBtnEl.className = 'nl-auto-btn';
    this.autoEvolveBtnEl.title = 'Continuously evolve new candidate generations in the background';
    const autoLed = document.createElement('span');
    autoLed.className = 'nl-auto-led';
    this.autoEvolveTextEl = document.createElement('span');
    this.autoEvolveTextEl.textContent = 'AUTO-EVOLVE';
    this.autoEvolveBtnEl.append(autoLed, this.autoEvolveTextEl);
    this.bindClick(this.autoEvolveBtnEl, () => {
      this.autoEvolveOn = !this.autoEvolveOn;
      this.autoEvolveBtnEl.classList.toggle('is-on', this.autoEvolveOn);
      this.autoEvolveTextEl.textContent = this.autoEvolveOn ? 'AUTO: ON' : 'AUTO-EVOLVE';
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

    body.append(brainBar, canvasFrame, thoughtBar, tacticsGrid, evolveRow);
    this.panelEl.append(header, body);

    // ------------------------------------------------------------------------
    // 3. Build Collapsible EVOLUTION LAB & DISCOVERED TECHNIQUES Modal Drawer
    // ------------------------------------------------------------------------
    this.labModalEl = document.createElement('div');
    this.labModalEl.className = 'nl-lab-modal';
    this.labModalEl.setAttribute('role', 'dialog');
    this.labModalEl.setAttribute('aria-modal', 'true');
    this.labModalEl.setAttribute('aria-label', 'Evolution Lab and Discovered Techniques');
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

    const labKicker = document.createElement('span');
    labKicker.className = 'nl-lab-kicker';
    labKicker.textContent = 'PROJECT LAZARUS // NEUROEVOLUTION TELEMETRY ARCHIVE';

    const labTitle = document.createElement('h2');
    labTitle.className = 'nl-lab-title';
    labTitle.textContent = 'EVOLUTION LAB & DISCOVERED TECHNIQUES';

    labTitleGroup.append(labKicker, labTitle);

    this.labCloseBtnEl = document.createElement('button');
    this.labCloseBtnEl.type = 'button';
    this.labCloseBtnEl.className = 'nl-lab-close';
    this.labCloseBtnEl.textContent = 'CLOSE [ESC]';
    this.bindClick(this.labCloseBtnEl, () => this.setLabOpen(false));

    labHeader.append(labTitleGroup, this.labCloseBtnEl);

    // Lab KPI Strip
    const kpiRow = document.createElement('div');
    kpiRow.className = 'nl-lab-kpis';
    const kpiGens = this.makeKpiBox('GENERATIONS', 'is-emerald');
    const kpiPop = this.makeKpiBox('POPULATION', '');
    const kpiEpisodes = this.makeKpiBox('EPISODES SIMULATED', '');
    const kpiParams = this.makeKpiBox('NETWORK WEIGHTS', 'is-cobalt');
    const kpiTactics = this.makeKpiBox('EMERGENT TACTICS', 'is-emerald');
    this.labKpiGensEl = kpiGens.valEl;
    this.labKpiPopEl = kpiPop.valEl;
    this.labKpiEpisodesEl = kpiEpisodes.valEl;
    this.labKpiParamsEl = kpiParams.valEl;
    this.labKpiTacticsEl = kpiTactics.valEl;
    kpiRow.append(kpiGens.box, kpiPop.box, kpiEpisodes.box, kpiParams.box, kpiTactics.box);

    // Learning Curve Section
    const chartSection = document.createElement('div');
    chartSection.className = 'nl-lab-section';

    const chartHead = document.createElement('div');
    chartHead.className = 'nl-lab-sec-head';

    const chartTitle = document.createElement('h3');
    chartTitle.className = 'nl-lab-sec-title';
    chartTitle.textContent = 'NEUROEVOLUTION LEARNING CURVE';

    const chartTabs = document.createElement('div');
    chartTabs.className = 'nl-chart-tabs';

    this.labTabFitnessEl = document.createElement('button');
    this.labTabFitnessEl.type = 'button';
    this.labTabFitnessEl.className = 'nl-chart-tab is-active';
    this.labTabFitnessEl.textContent = 'FITNESS & ROUND';
    this.bindClick(this.labTabFitnessEl, () => this.setChartMode('fitness'));

    this.labTabCombatEl = document.createElement('button');
    this.labTabCombatEl.type = 'button';
    this.labTabCombatEl.className = 'nl-chart-tab';
    this.labTabCombatEl.textContent = 'KILLS / HS / KITING';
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

    // Milestone Brain Comparison Table Section
    const tableSection = document.createElement('div');
    tableSection.className = 'nl-lab-section';

    const tableHead = document.createElement('div');
    tableHead.className = 'nl-lab-sec-head';
    const tableTitle = document.createElement('h3');
    tableTitle.className = 'nl-lab-sec-title';
    tableTitle.textContent = 'MILESTONE BRAIN CHECKPOINTS — EVOLUTION COMPARISON';
    tableHead.appendChild(tableTitle);

    const tableWrap = document.createElement('div');
    tableWrap.className = 'nl-table-wrap';

    const table = document.createElement('table');
    table.className = 'nl-table';

    const thead = document.createElement('thead');
    const headRow = document.createElement('tr');
    const cols: Array<{ text: string; num?: boolean }> = [
      { text: 'BRAIN / GENERATION' },
      { text: 'ROUND', num: true },
      { text: 'KILLS', num: true },
      { text: 'HS %', num: true },
      { text: 'KITING', num: true },
      { text: 'DOORS', num: true },
      { text: 'PERKS', num: true },
      { text: 'FITNESS', num: true },
      { text: 'DEPLOY', num: true },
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

    // Discovered Techniques Timeline Section
    const techSection = document.createElement('div');
    techSection.className = 'nl-lab-section';

    const techHead = document.createElement('div');
    techHead.className = 'nl-lab-sec-head';
    const techTitle = document.createElement('h3');
    techTitle.className = 'nl-lab-sec-title';
    techTitle.textContent = 'DISCOVERED TECHNIQUES TIMELINE (EMERGENT FROM WEIGHTS)';
    techHead.appendChild(techTitle);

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
    this.collapseBtnEl.textContent = this.collapsed ? '▸ [N]' : '▾ [N]';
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
      // Draw chart immediately and again after layout settles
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

    // Update badge & counters
    this.labCountEl.textContent = String(bundle.discoveredTactics.length);
    this.refreshMetaCounters();

    // Update discovered states on the 10 main HUD tactic pills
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

    // Rebuild brain selector pills & optional overflow dropdown
    this.rebuildBrainSelector();

    // Refresh Evolution Lab if currently visible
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

    // 1. Pilot active / evolving state (dirty-checked)
    if (
      this.cachedEnabled !== telemetry.enabled ||
      this.cachedEvolving !== telemetry.isLiveEvolving
    ) {
      this.cachedEnabled = telemetry.enabled;
      this.cachedEvolving = telemetry.isLiveEvolving;

      this.panelEl.classList.toggle('is-human', !telemetry.enabled);
      this.panelEl.classList.toggle('is-evolving', telemetry.isLiveEvolving);

      if (telemetry.isLiveEvolving) {
        this.statusTextEl.textContent = 'LIVE NEUROEVOLUTION TOURNAMENT...';
      } else if (telemetry.enabled) {
        this.statusTextEl.textContent = 'AI PILOT ACTIVE';
      } else {
        this.statusTextEl.textContent = 'HUMAN CONTROL — [TAB] HAND TO AI';
      }

      this.pilotBtnEl.classList.toggle('is-hand-to-ai', !telemetry.enabled);
      this.pilotBtnTextEl.textContent = telemetry.enabled ? 'TAKE OVER' : 'AI PILOT';

      this.evolveBtnEl.classList.toggle('is-busy', telemetry.isLiveEvolving);
      this.evolveBtnEl.textContent = telemetry.isLiveEvolving ? 'EVOLVING...' : 'EVOLVE +1 GEN';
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

    // 5. Thought ticker (dirty-checked)
    const thought = telemetry.thoughtSummary || 'Scanning sector telemetry...';
    if (this.cachedThought !== thought) {
      this.cachedThought = thought;
      this.thoughtTextEl.textContent = thought;
      this.thoughtTextEl.title = thought;
    }

    // 6. Active tactics bitmask with brief hold smoothing (zero DOM writes unless changed)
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

    // 7. Throttled Live Neural Network Graph redraw (~25 Hz)
    if (!this.collapsed && now - this.lastNetDrawMs >= NET_REDRAW_INTERVAL_MS) {
      this.lastNetDrawMs = now;
      this.pulsePhase = (this.pulsePhase + 0.065) % 1;
      this.renderNetworkCanvas(telemetry, weights);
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

  private makeKpiBox(
    label: string,
    accentClass: string
  ): { box: HTMLDivElement; valEl: HTMLSpanElement } {
    const box = document.createElement('div');
    box.className = accentClass ? `nl-kpi-box ${accentClass}` : 'nl-kpi-box';
    const lbl = document.createElement('span');
    lbl.className = 'nl-kpi-label';
    lbl.textContent = label;
    const valEl = document.createElement('span');
    valEl.className = 'nl-kpi-val';
    valEl.textContent = '—';
    box.append(lbl, valEl);
    return { box, valEl };
  }

  private refreshMetaCounters(): void {
    const totalGens = this.bundle.totalGenerations;
    const liveCount = Math.max(0, this.cachedLiveGenCount);
    const paramCount = this.cachedParamCount > 0 ? this.cachedParamCount : this.bundle.paramCount;

    this.genCounterEl.textContent = '';
    this.genCounterEl.appendChild(document.createTextNode(`GEN ${totalGens}`));
    if (liveCount > 0) {
      const plus = document.createElement('span');
      plus.className = 'nl-live-plus';
      plus.textContent = ` +${liveCount}`;
      this.genCounterEl.appendChild(plus);
    }

    this.paramCounterEl.textContent = `${paramCount.toLocaleString()} f32`;
  }

  private rebuildBrainSelector(): void {
    this.brainPillsEl.textContent = '';
    this.brainPillMap.clear();
    this.brainSelectEl.textContent = '';

    const milestones = this.bundle.milestones;
    const useDropdown = milestones.length > 5;
    this.brainSelectEl.classList.toggle('is-visible', useDropdown);

    // Pick pills to show directly: if <= 5 show all; else show first 4 + latest live brain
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
      btn.title = `${brain.name} • Round ${brain.metrics.roundReached} • ${brain.metrics.kills} Kills • Fitness ${Math.round(brain.fitness)}`;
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
        opt.textContent = `G${brain.generation} · ${brain.name}`;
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
      btn.textContent = active ? 'ACTIVE' : 'LOAD BRAIN';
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
  // Live Neural Network Canvas Visualizer (60fps-safe, ~25Hz redraw, zero-GC)
  // ==========================================================================

  private syncNetCanvasResolution(): void {
    const rect = this.netCanvas.getBoundingClientRect();
    const w = Math.max(280, Math.round(rect.width || 344));
    const h = Math.max(160, Math.round(rect.height || 196));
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

  private computeNodeLayout(w: number, h: number): void {
    this.layoutCachedW = w;
    this.layoutCachedH = h;

    const topPad = 17;
    const botPad = 13;
    const usableH = Math.max(80, h - topPad - botPad);

    const xIn = 28;
    const xEnc = Math.round(w * 0.25);
    const xGru = Math.round(w * 0.42);
    const xHead = Math.round(w * 0.575);
    const xOut = Math.round(w * 0.71);

    // Col 0: 32 pooled sensory nodes arranged across 5 banks (VIT:6, Z1-3:12, HRD:4, LDR:6, OBJ:4)
    const bankSizes = [6, 12, 4, 6, 4];
    const bankGap = 3.5;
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

    // Col 4: 12 Output nodes (generous spacing for live motor bars on right)
    for (let i = 0; i < NN_OUTPUT_SIZE; i++) {
      this.posOutX[i] = xOut;
      this.posOutY[i] = topPad + ((i + 0.5) / NN_OUTPUT_SIZE) * usableH;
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

    // 1. Matte obsidian tactical background + faint oscilloscope grid
    ctx.fillStyle = '#07090c';
    ctx.fillRect(0, 0, w, h);

    ctx.strokeStyle = 'rgba(231, 223, 211, 0.04)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let gx = 28; gx < w; gx += 32) {
      ctx.moveTo(gx + 0.5, 14);
      ctx.lineTo(gx + 0.5, h);
    }
    for (let gy = 24; gy < h; gy += 28) {
      ctx.moveTo(0, gy + 0.5);
      ctx.lineTo(w, gy + 0.5);
    }
    ctx.stroke();

    // 2. Column Headers & Left Sensor Bank Stencils
    ctx.font = '700 8px "JetBrains Mono", Consolas, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillStyle = 'rgba(168, 159, 145, 0.68)';
    ctx.fillText('SENS', this.posInX[0], 4);
    ctx.fillText('ENC', this.posEncX[0], 4);
    ctx.fillStyle = 'rgba(56, 189, 248, 0.9)';
    ctx.fillText('GRU', this.posGruX[0], 4);
    ctx.fillStyle = 'rgba(168, 159, 145, 0.68)';
    ctx.fillText('HEAD', this.posHeadX[0], 4);
    ctx.fillText('MOTOR', this.posOutX[0] + 34, 4);

    // Sensor bank micro-labels on far left
    ctx.font = '700 6.5px "JetBrains Mono", Consolas, monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    const bankRanges: ReadonlyArray<[string, number, number]> = [
      ['VIT', 0, 5],
      ['Z1-3', 6, 17],
      ['HRD', 18, 21],
      ['LDR', 22, 27],
      ['OBJ', 28, 31],
    ];
    ctx.fillStyle = 'rgba(168, 159, 145, 0.58)';
    for (let b = 0; b < bankRanges.length; b++) {
      const [label, sIdx, eIdx] = bankRanges[b];
      const midY = (this.posInY[sIdx] + this.posInY[eIdx]) * 0.5;
      ctx.fillText(label, 3, midY);
    }

    // 3. Highlight Box around GRU Recurrent Memory Column + Self-Recurrent Feedback Arc
    const gruTopY = this.posGruY[0] - 5;
    const gruBotY = this.posGruY[VIS_GRU_COUNT - 1] + 5;
    const xGru = this.posGruX[0];

    ctx.fillStyle = 'rgba(56, 189, 248, 0.065)';
    ctx.fillRect(xGru - 7, gruTopY, 14, gruBotY - gruTopY);
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.42)';
    ctx.lineWidth = 1;
    ctx.strokeRect(xGru - 7.5, gruTopY + 0.5, 15, gruBotY - gruTopY - 1);

    // GRU self-recurrent temporal feedback loop along bottom rail
    const arcY = gruBotY + 1;
    ctx.save();
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.46)';
    ctx.lineWidth = 1.1;
    ctx.setLineDash([3, 2]);
    ctx.beginPath();
    ctx.moveTo(xGru + 6, arcY);
    ctx.quadraticCurveTo(xGru, h - 1, xGru - 6, arcY);
    ctx.stroke();
    ctx.restore();

    // Animated traveling cobalt pulse along GRU recurrent loop when live
    const act: NeuralActivations | null = telemetry?.activations ?? null;
    if (act && telemetry?.enabled) {
      const t = this.pulsePhase;
      const omt = 1 - t;
      const px = omt * omt * (xGru + 6) + 2 * omt * t * xGru + t * t * (xGru - 6);
      const py = omt * omt * arcY + 2 * omt * t * (h - 1) + t * t * arcY;
      ctx.fillStyle = '#38bdf8';
      ctx.beginPath();
      ctx.arc(px, py, 2.0, 0, Math.PI * 2);
      ctx.fill();
    }

    // 4. Pool activations & draw Top Strongest Active Synapses
    if (act) {
      this.poolSignedPeak(act.inputs, this.visInBuf);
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
        NN_GRU_HIDDEN_SIZE,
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
      1.85,
      -1,
      -1
    );
    this.drawNeuronColumn(
      ctx,
      this.posEncX,
      this.posEncY,
      VIS_ENC_COUNT,
      act ? this.visEncBuf : null,
      2.0,
      -1,
      -1
    );
    this.drawNeuronColumn(
      ctx,
      this.posGruX,
      this.posGruY,
      VIS_GRU_COUNT,
      act ? this.visGruBuf : null,
      2.2,
      0,
      VIS_GRU_COUNT
    );
    this.drawNeuronColumn(
      ctx,
      this.posHeadX,
      this.posHeadY,
      VIS_HEAD_COUNT,
      act ? this.visHeadBuf : null,
      2.2,
      -1,
      -1
    );
    this.drawOutputNeuronsAndBars(ctx, act?.outputs ?? null, telemetry?.control ?? null, w);

    // 6. Subtle standby watermark when no activations yet
    if (!act) {
      ctx.fillStyle = 'rgba(10, 12, 16, 0.72)';
      ctx.fillRect(w * 0.16, h * 0.42, w * 0.52, 22);
      ctx.strokeStyle = 'rgba(217, 164, 65, 0.35)';
      ctx.strokeRect(w * 0.16 + 0.5, h * 0.42 + 0.5, w * 0.52 - 1, 21);
      ctx.fillStyle = '#d9a441';
      ctx.font = '700 8.5px "JetBrains Mono", Consolas, monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('AWAITING LIVE TELEMETRY', w * 0.42, h * 0.42 + 11);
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
      { lo: 0, hi: 0.42, lw: 0.65, alpha: 0.22 },
      { lo: 0.42, hi: 0.74, lw: 0.95, alpha: 0.48 },
      { lo: 0.74, hi: 1.01, lw: 1.35, alpha: 0.84 },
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

      // Soft outer halo ring on strongly firing nodes (fast, no shadowBlur)
      if (absV > 0.52) {
        ctx.fillStyle = isMem
          ? `rgba(56, 189, 248, ${(absV * 0.28).toFixed(2)})`
          : v >= 0
            ? `rgba(34, 197, 94, ${(absV * 0.26).toFixed(2)})`
            : `rgba(239, 68, 68, ${(absV * 0.26).toFixed(2)})`;
        ctx.beginPath();
        ctx.arc(x, y, radius + 2.1, 0, Math.PI * 2);
        ctx.fill();
      }

      // Neuron core
      if (absV < 0.08) {
        ctx.fillStyle = isMem ? '#132838' : '#1b1f27';
      } else if (isMem) {
        ctx.fillStyle =
          v >= 0
            ? `rgba(56, 189, 248, ${(0.32 + absV * 0.68).toFixed(2)})`
            : `rgba(239, 68, 68, ${(0.3 + absV * 0.68).toFixed(2)})`;
      } else if (v >= 0) {
        ctx.fillStyle = `rgba(34, 197, 94, ${(0.28 + absV * 0.72).toFixed(2)})`;
      } else {
        ctx.fillStyle = `rgba(239, 68, 68, ${(0.28 + absV * 0.72).toFixed(2)})`;
      }

      ctx.beginPath();
      ctx.arc(x, y, radius, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = isMem
        ? 'rgba(125, 211, 252, 0.55)'
        : 'rgba(231, 223, 211, 0.22)';
      ctx.lineWidth = 0.65;
      ctx.stroke();
    }
  }

  private drawOutputNeuronsAndBars(
    ctx: CanvasRenderingContext2D,
    outputs: Float32Array | null,
    control: AIControlOutput | null,
    canvasW: number
  ): void {
    const labelX = this.posOutX[0] + 7;
    const barX = labelX + 27;
    const barW = Math.max(36, canvasW - barX - 6);
    const barH = 5;

    ctx.font = '700 8px "JetBrains Mono", Consolas, monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';

    for (let i = 0; i < NN_OUTPUT_SIZE; i++) {
      const meta = OUTPUT_MOTORS[i];
      const ox = this.posOutX[i];
      const oy = this.posOutY[i];
      const rawVal = outputs && i < outputs.length ? outputs[i] : 0;

      const isActive = this.isOutputMotorActive(i, rawVal, control);

      // Output neuron circle
      if (isActive) {
        ctx.fillStyle = meta.bipolar && rawVal < 0 ? 'rgba(217, 164, 65, 0.32)' : 'rgba(56, 189, 248, 0.25)';
        ctx.beginPath();
        ctx.arc(ox, oy, 5.2, 0, Math.PI * 2);
        ctx.fill();
      }

      ctx.fillStyle = isActive
        ? meta.bipolar && rawVal < 0
          ? meta.negColor
          : meta.activeColor
        : '#1d222b';
      ctx.beginPath();
      ctx.arc(ox, oy, 3.0, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = isActive ? 'rgba(255, 255, 255, 0.72)' : 'rgba(231, 223, 211, 0.25)';
      ctx.lineWidth = 0.75;
      ctx.stroke();

      // Motor short label (FWD, STR, YAW, PIT, SPR, FIRE, ADS, RLD, KNF, USE, GRN, SWP)
      ctx.fillStyle = isActive ? '#f4ede2' : 'rgba(168, 159, 145, 0.65)';
      ctx.fillText(meta.short, labelX, oy + 0.5);

      // Bar background track
      const by = Math.round(oy - barH * 0.5);
      ctx.fillStyle = 'rgba(231, 223, 211, 0.08)';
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
        // Center zero tick
        ctx.fillStyle = 'rgba(231, 223, 211, 0.35)';
        ctx.fillRect(midX - 0.5, by - 1, 1, barH + 2);
      } else {
        const v = clamp(rawVal, 0, 1);
        const fillW = v * barW;
        if (fillW > 0.5) {
          ctx.fillStyle = isActive ? meta.activeColor : 'rgba(168, 159, 145, 0.45)';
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
      }
    }
    return idx < 4 ? Math.abs(rawVal) > 0.22 : rawVal > 0.55;
  }

  // ==========================================================================
  // Evolution Lab Modal Views (KPIs, Canvas2D Chart, Comparison Table, Timeline)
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

    // 1. KPI Summary Strip
    this.labKpiGensEl.textContent = String(b.totalGenerations);
    this.labKpiPopEl.textContent = String(b.populationSize);
    this.labKpiEpisodesEl.textContent = b.totalEpisodesSimulated.toLocaleString();
    this.labKpiParamsEl.textContent = `${b.paramCount.toLocaleString()} f32`;
    this.labKpiTacticsEl.textContent = `${b.discoveredTactics.length} / ${TACTIC_CATALOG.length}`;

    // 2. Milestone Brain Comparison Table
    this.labTableBodyEl.textContent = '';
    this.labLoadBtnMap.clear();
    this.labRowMap.clear();

    let bestFitness = -Infinity;
    for (const m of b.milestones) {
      if (m.fitness > bestFitness) bestFitness = m.fitness;
    }

    for (const brain of b.milestones) {
      const m = brain.metrics;
      const tr = document.createElement('tr');
      if (brain.fitness >= bestFitness && b.milestones.length > 1) {
        tr.classList.add('is-best');
      }

      // Col 1: Brain / Generation + Summary
      const tdName = document.createElement('td');
      const cellWrap = document.createElement('div');
      cellWrap.className = 'nl-brain-cell';

      const topRow = document.createElement('div');
      topRow.className = 'nl-brain-cell-top';
      const genTag = document.createElement('span');
      genTag.className = 'nl-gen-tag';
      genTag.textContent = `G${brain.generation}`;
      const nameSpan = document.createElement('span');
      nameSpan.className = 'nl-brain-cell-name';
      nameSpan.textContent = brain.name;
      topRow.append(genTag, nameSpan);

      const sumSpan = document.createElement('span');
      sumSpan.className = 'nl-brain-cell-summary';
      sumSpan.textContent = brain.summary;

      cellWrap.append(topRow, sumSpan);
      tdName.appendChild(cellWrap);

      // Col 2: Round
      const tdRound = this.makeNumCell(`R${m.roundReached}`);
      // Col 3: Kills
      const tdKills = this.makeNumCell(String(m.kills));
      // Col 4: Headshot %
      const tdHs = this.makeNumCell(`${Math.round(clamp(m.headshotRate, 0, 1) * 100)}%`);

      // Col 5: Kiting Score with mini bar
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

      // Col 6: Doors
      const tdDoors = this.makeNumCell(String(m.doorsOpened));
      // Col 7: Perks (+ PWR cue)
      const tdPerks = this.makeNumCell(
        m.powerActivated ? `${m.perksBought} ⚡` : String(m.perksBought)
      );

      // Col 8: Fitness
      const tdFit = document.createElement('td');
      tdFit.className = 'is-num nl-fit-val';
      tdFit.textContent = Math.round(brain.fitness).toLocaleString();

      // Col 9: Load Brain Action
      const tdAct = document.createElement('td');
      tdAct.className = 'is-num';
      const loadBtn = document.createElement('button');
      loadBtn.type = 'button';
      loadBtn.className = 'nl-load-btn';
      loadBtn.textContent = 'LOAD BRAIN';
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

    // 3. Discovered Techniques Timeline Cards
    this.labTacticsGridEl.textContent = '';
    this.labTechCardEls.clear();

    const sortedTactics = [...b.discoveredTactics].sort(
      (a, c) => a.discoveredAtGen - c.discoveredAtGen
    );

    if (sortedTactics.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'nl-empty-state';
      empty.textContent =
        'No emergent tactics crystallized yet — run neuroevolution to discover survival behaviors.';
      this.labTacticsGridEl.appendChild(empty);
    } else {
      for (const rec of sortedTactics) {
        const card = document.createElement('article');
        card.className = 'nl-tech-card';

        const head = document.createElement('div');
        head.className = 'nl-tech-head';

        const left = document.createElement('div');
        left.className = 'nl-tech-left';

        const genBadge = document.createElement('span');
        genBadge.className = 'nl-tech-gen';
        genBadge.textContent = `GEN ${rec.discoveredAtGen}`;

        const nameEl = document.createElement('span');
        nameEl.className = 'nl-tech-name';
        nameEl.textContent = rec.name;

        left.append(genBadge, nameEl);

        const metricEl = document.createElement('span');
        metricEl.className = 'nl-tech-metric';
        metricEl.textContent = rec.metricValue;

        head.append(left, metricEl);

        const descEl = document.createElement('p');
        descEl.className = 'nl-tech-desc';
        descEl.textContent = rec.description;

        const liveTag = document.createElement('span');
        liveTag.className = 'nl-tech-live-tag';
        liveTag.textContent = '● EXECUTING LIVE NOW';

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
  // Evolution Lab Canvas2D Learning Curve Chart
  // ==========================================================================

  private handleChartHover(e: MouseEvent): void {
    const history = this.bundle.history;
    if (history.length === 0) return;

    const rect = this.labChartCanvas.getBoundingClientRect();
    const relX = e.clientX - rect.left;
    const padL = 52;
    const padR = 46;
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

    const lines: string[] = [
      `GEN ${entry.generation} // BEST FIT: ${Math.round(entry.bestFitness).toLocaleString()}`,
      `AVG FIT: ${Math.round(entry.avgFitness).toLocaleString()} · ROUND: R${entry.bestRound}`,
      `KILLS: ${entry.bestKills} (AVG ${entry.avgKills.toFixed(1)}) · HS: ${Math.round(entry.bestHeadshotRate * 100)}%`,
      `KITING: ${Math.round(entry.bestKitingScore * 100)}% · DOORS: ${entry.bestDoorsOpened} · PERKS: ${entry.bestPerksBought}`,
    ];

    if (discoveredHere.length > 0) {
      lines.push(`★ DISCOVERED: ${discoveredHere.map((d) => d.name).join(', ')}`);
    }

    for (let i = 0; i < lines.length; i++) {
      const div = document.createElement('div');
      div.textContent = lines[i];
      if (i === 0) {
        div.style.color = '#38bdf8';
        div.style.fontWeight = '800';
      } else if (i === 4) {
        div.style.color = '#4ade80';
        div.style.fontWeight = '700';
      }
      this.labTooltipEl.appendChild(div);
    }

    this.labTooltipEl.classList.add('is-visible');
  }

  private renderLabChart(): void {
    const ctx = this.labChartCtx;
    if (!ctx) return;

    const rect = this.labChartCanvas.getBoundingClientRect();
    const w = Math.max(320, Math.round(rect.width || 760));
    const h = Math.max(180, Math.round(rect.height || 215));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    this.labChartCanvas.width = Math.round(w * dpr);
    this.labChartCanvas.height = Math.round(h * dpr);

    ctx.save();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Background
    ctx.fillStyle = '#07080b';
    ctx.fillRect(0, 0, w, h);

    const history = this.bundle.history;
    const padL = 52;
    const padR = 46;
    const padT = 24;
    const padB = 28;
    const plotW = Math.max(40, w - padL - padR);
    const plotH = Math.max(40, h - padT - padB);

    if (history.length === 0) {
      ctx.fillStyle = '#a89f91';
      ctx.font = '700 11px "JetBrains Mono", Consolas, monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('NO GENERATION HISTORY RECORDED YET', w * 0.5, h * 0.5);
      ctx.restore();
      return;
    }

    const n = history.length;
    const xForIndex = (i: number): number =>
      n === 1 ? padL + plotW * 0.5 : padL + (i / (n - 1)) * plotW;

    // Subtle horizontal gridlines
    ctx.strokeStyle = 'rgba(231, 223, 211, 0.08)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let g = 0; g <= 4; g++) {
      const gy = Math.round(padT + (g / 4) * plotH) + 0.5;
      ctx.moveTo(padL, gy);
      ctx.lineTo(padL + plotW, gy);
    }
    ctx.stroke();

    // Axes border
    ctx.strokeStyle = 'rgba(231, 223, 211, 0.2)';
    ctx.beginPath();
    ctx.moveTo(padL + 0.5, padT);
    ctx.lineTo(padL + 0.5, padT + plotH + 0.5);
    ctx.lineTo(padL + plotW, padT + plotH + 0.5);
    ctx.stroke();

    // Tactic discovery vertical milestone markers
    const minGen = history[0].generation;
    const maxGen = history[n - 1].generation;
    const genSpan = Math.max(1, maxGen - minGen);

    ctx.save();
    ctx.setLineDash([2, 3]);
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.24)';
    ctx.lineWidth = 1;
    for (const tac of this.bundle.discoveredTactics) {
      const frac = clamp((tac.discoveredAtGen - minGen) / genSpan, 0, 1);
      const tx = padL + frac * plotW;
      ctx.beginPath();
      ctx.moveTo(tx, padT);
      ctx.lineTo(tx, padT + plotH);
      ctx.stroke();

      // Small cobalt diamond at top of discovery pin
      ctx.fillStyle = '#38bdf8';
      ctx.beginPath();
      ctx.moveTo(tx, padT - 4);
      ctx.lineTo(tx + 3, padT);
      ctx.lineTo(tx, padT + 4);
      ctx.lineTo(tx - 3, padT);
      ctx.closePath();
      ctx.fill();
    }
    ctx.restore();

    if (this.chartMode === 'fitness') {
      // Compute Fitness & Round scales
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
      const yRound = (r: number): number => padT + plotH - (r / Math.max(1, maxRound + 0.5)) * plotH;

      // Best Fitness translucent emerald area fill
      const grad = ctx.createLinearGradient(0, padT, 0, padT + plotH);
      grad.addColorStop(0, 'rgba(34, 197, 94, 0.24)');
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

      // Best Round cobalt step-line (right axis)
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.72)';
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const px = xForIndex(i);
        const py = yRound(history[i].bestRound);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      // Avg Fitness brass dashed curve
      ctx.save();
      ctx.strokeStyle = '#d9a441';
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 3]);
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
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const px = xForIndex(i);
        const py = yFit(history[i].bestFitness);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      // Y-axis Left Labels (Fitness)
      ctx.font = '700 9px "JetBrains Mono", Consolas, monospace';
      ctx.fillStyle = 'rgba(168, 159, 145, 0.78)';
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      for (let g = 0; g <= 4; g++) {
        const val = maxFit - (g / 4) * fitRange;
        const gy = padT + (g / 4) * plotH;
        ctx.fillText(Math.round(val).toLocaleString(), padL - 6, gy);
      }

      // Y-axis Right Labels (Best Round)
      ctx.fillStyle = 'rgba(56, 189, 248, 0.85)';
      ctx.textAlign = 'left';
      for (let g = 0; g <= 4; g++) {
        const rVal = ((4 - g) / 4) * (maxRound + 0.5);
        const gy = padT + (g / 4) * plotH;
        ctx.fillText(`R${Math.max(1, Math.round(rVal))}`, padL + plotW + 6, gy);
      }

      // Top Chart Legend
      this.drawChartLegend(ctx, padL + 4, 10, [
        { color: '#22c55e', label: 'BEST FITNESS' },
        { color: '#d9a441', label: 'AVG FITNESS' },
        { color: '#38bdf8', label: 'BEST ROUND' },
        { color: '#38bdf8', label: '◆ TACTIC DISCOVERED' },
      ]);

      // Hover markers
      if (this.chartHoverIdx >= 0 && this.chartHoverIdx < n) {
        const hx = xForIndex(this.chartHoverIdx);
        const entry = history[this.chartHoverIdx];
        this.drawHoverCrosshair(ctx, hx, padT, plotH, [
          { y: yFit(entry.bestFitness), color: '#22c55e' },
          { y: yFit(entry.avgFitness), color: '#d9a441' },
          { y: yRound(entry.bestRound), color: '#38bdf8' },
        ]);
      }
    } else {
      // Combat & Survival Mode: Best Kills (left axis), Headshot % & Kiting % (right 0..100% axis)
      let maxKills = 5;
      for (let i = 0; i < n; i++) {
        if (history[i].bestKills > maxKills) maxKills = history[i].bestKills;
      }
      maxKills = Math.ceil(maxKills * 1.12);
      const yKills = (k: number): number => padT + plotH - (k / maxKills) * plotH;
      const yPct = (p: number): number => padT + plotH - clamp(p, 0, 1) * plotH;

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

      // Kiting Score (emerald)
      ctx.strokeStyle = '#22c55e';
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const px = xForIndex(i);
        const py = yPct(history[i].bestKitingScore);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      // Headshot Rate (brass)
      ctx.strokeStyle = '#d9a441';
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const px = xForIndex(i);
        const py = yPct(history[i].bestHeadshotRate);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      // Best Kills (crimson)
      ctx.strokeStyle = '#ef4444';
      ctx.lineWidth = 2.1;
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const px = xForIndex(i);
        const py = yKills(history[i].bestKills);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      // Left axis: Kills
      ctx.font = '700 9px "JetBrains Mono", Consolas, monospace';
      ctx.fillStyle = 'rgba(239, 68, 68, 0.85)';
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      for (let g = 0; g <= 4; g++) {
        const kv = Math.round(((4 - g) / 4) * maxKills);
        ctx.fillText(String(kv), padL - 6, padT + (g / 4) * plotH);
      }

      // Right axis: 0..100%
      ctx.fillStyle = 'rgba(168, 159, 145, 0.78)';
      ctx.textAlign = 'left';
      for (let g = 0; g <= 4; g++) {
        const pv = Math.round(((4 - g) / 4) * 100);
        ctx.fillText(`${pv}%`, padL + plotW + 6, padT + (g / 4) * plotH);
      }

      this.drawChartLegend(ctx, padL + 4, 10, [
        { color: '#ef4444', label: 'BEST KILLS' },
        { color: '#22c55e', label: 'KITING SCORE %' },
        { color: '#d9a441', label: 'HEADSHOT %' },
      ]);

      if (this.chartHoverIdx >= 0 && this.chartHoverIdx < n) {
        const hx = xForIndex(this.chartHoverIdx);
        const entry = history[this.chartHoverIdx];
        this.drawHoverCrosshair(ctx, hx, padT, plotH, [
          { y: yKills(entry.bestKills), color: '#ef4444' },
          { y: yPct(entry.bestKitingScore), color: '#22c55e' },
          { y: yPct(entry.bestHeadshotRate), color: '#d9a441' },
        ]);
      }
    }

    // X-axis generation tick labels
    ctx.font = '700 9px "JetBrains Mono", Consolas, monospace';
    ctx.fillStyle = 'rgba(168, 159, 145, 0.72)';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    const xTicks = Math.min(6, n);
    for (let t = 0; t < xTicks; t++) {
      const idx = xTicks === 1 ? 0 : Math.round((t / (xTicks - 1)) * (n - 1));
      ctx.fillText(`G${history[idx].generation}`, xForIndex(idx), padT + plotH + 8);
    }

    // Milestone brass ticks along X-axis
    for (const ms of this.bundle.milestones) {
      const frac = clamp((ms.generation - minGen) / genSpan, 0, 1);
      const mx = padL + frac * plotW;
      ctx.fillStyle = '#f2c66d';
      ctx.fillRect(mx - 1.5, padT + plotH - 2, 3, 5);
    }

    ctx.restore();
  }

  private drawChartLegend(
    ctx: CanvasRenderingContext2D,
    startX: number,
    y: number,
    items: ReadonlyArray<{ color: string; label: string }>
  ): void {
    ctx.font = '700 8.5px "JetBrains Mono", Consolas, monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    let x = startX;
    for (const item of items) {
      ctx.fillStyle = item.color;
      ctx.fillRect(x, y - 3, 8, 5);
      x += 12;
      ctx.fillStyle = 'rgba(231, 223, 211, 0.8)';
      ctx.fillText(item.label, x, y);
      x += ctx.measureText(item.label).width + 14;
    }
  }

  private drawHoverCrosshair(
    ctx: CanvasRenderingContext2D,
    hx: number,
    padT: number,
    plotH: number,
    dots: ReadonlyArray<{ y: number; color: string }>
  ): void {
    ctx.strokeStyle = 'rgba(231, 223, 211, 0.35)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(hx + 0.5, padT);
    ctx.lineTo(hx + 0.5, padT + plotH);
    ctx.stroke();

    for (const d of dots) {
      ctx.fillStyle = d.color;
      ctx.beginPath();
      ctx.arc(hx, d.y, 3.6, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = '#07080b';
      ctx.lineWidth = 1.2;
      ctx.stroke();
    }
  }
}
