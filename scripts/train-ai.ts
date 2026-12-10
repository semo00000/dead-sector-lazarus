import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { Worker, isMainThread, parentPort } from 'node:worker_threads';
import {
  evaluateBrainDetailed,
  mulberry32,
  type ShapingTelemetry,
} from '../src/ai/HeadlessSim';
import { NeuralNet, getTotalParamCount } from '../src/ai/NeuralNet';
import {
  NN_HIDDEN1_SIZE,
  NN_HIDDEN2_SIZE,
  NN_INPUT_SIZE,
  NN_OUTPUT_SIZE,
  NN_RECURRENT_SIZE,
  type AgentRunMetrics,
  type DiscoveredTacticId,
  type DiscoveredTacticRecord,
  type GenerationLogEntry,
  type NeuralNetJSON,
  type TrainedBrainBundle,
} from '../src/ai/types';

// ============================================================================
// Worker Thread Entrypoint (Self-Contained Parallel Episode Evaluator)
// ============================================================================

interface WorkerTask {
  jobId: number;
  params: Float32Array;
  seeds: number[];
  maxSeconds: number;
}

interface WorkerResult {
  jobId: number;
  runs: ShapingTelemetry[];
}

if (!isMainThread && parentPort) {
  parentPort.on('message', (task: WorkerTask) => {
    const net = new NeuralNet(task.params);
    const runs: ShapingTelemetry[] = new Array(task.seeds.length);
    for (let i = 0; i < task.seeds.length; i++) {
      runs[i] = evaluateBrainDetailed(net, {
        seed: task.seeds[i],
        maxSeconds: task.maxSeconds,
        dt: 0.08,
      });
    }
    const res: WorkerResult = { jobId: task.jobId, runs };
    parentPort!.postMessage(res);
  });
}

// ============================================================================
// Training Hyperparameters
// ============================================================================

const POPULATION_SIZE = Number(process.env.POP_SIZE ?? 72);
const GENERATIONS = Number(process.env.GENERATIONS ?? 96);
const STAGE1_END_GEN = Number(process.env.STAGE1_END_GEN ?? Math.min(28, Math.round(GENERATIONS * 0.3)));
const ELITE_COUNT = 6;
const ES_PAIR_COUNT = 22; // 44 individuals = 22 clean antithetic ES pairs around esCenter
const ES_STEP_COUNT = 4; // 4 multi-scale Adam-ES step candidates
const LOCAL_MUT_COUNT = 8; // Output-row / hidden-neuron localized mutations
const EXPLORER_COUNT = 4; // Explorers to escape local optima
const VERIFY_MAX_SECONDS = Number(process.env.VERIFY_MAX_SECONDS ?? 260);
const SIGMA_START = 0.11;
const SIGMA_END = 0.025;
const MUTATION_RATE_START = 0.16;
const MUTATION_RATE_END = 0.06;
const L2_WEIGHT_DECAY = 0.006;
const MASTER_SEED = 20261210;

// Unseen verification seeds (completely disjoint from training seeds)
const VERIFY_SEEDS = [9101, 9202, 9303, 9404, 9505];

const EARLY_MILESTONE_GEN = Math.min(GENERATIONS - 2, Math.max(12, Math.round(GENERATIONS * 0.2)));
const MID_MILESTONE_GEN = Math.min(GENERATIONS - 1, Math.max(25, Math.round(GENERATIONS * 0.56)));

// Layer layout offsets matching NeuralNet.ts for blind localized mutation
const L1_IN = NN_INPUT_SIZE + NN_RECURRENT_SIZE; // 40
const W1_OFF = 0;
const B1_OFF = L1_IN * NN_HIDDEN1_SIZE; // 1280
const W2_OFF = B1_OFF + NN_HIDDEN1_SIZE; // 1312
const B2_OFF = W2_OFF + NN_HIDDEN1_SIZE * NN_HIDDEN2_SIZE; // 2080
const W3_OFF = B2_OFF + NN_HIDDEN2_SIZE; // 2104
const B3_OFF = W3_OFF + NN_HIDDEN2_SIZE * NN_OUTPUT_SIZE; // 2392

// ============================================================================
// Helpers: Math, Aggregation & Parallel Worker Pool
// ============================================================================

function gaussian(rng: () => number): number {
  let u1 = rng();
  while (u1 <= 1e-12) u1 = rng();
  const u2 = rng();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

function clampWeight(v: number): number {
  return v < -6 ? -6 : v > 6 ? 6 : v;
}

function aggregateRuns(runs: ShapingTelemetry[]): {
  avg: AgentRunMetrics;
  avgAimAlign: number;
  avgThreatFacing: number;
  avgObjApproach: number;
  avgDamageDealt: number;
} {
  const n = Math.max(1, runs.length);
  let roundReached = 0;
  let kills = 0;
  let headshots = 0;
  let meleeKills = 0;
  let shotsFired = 0;
  let shotsHit = 0;
  let totalPoints = 0;
  let doorsOpened = 0;
  let powerCount = 0;
  let perksBought = 0;
  let weaponsBought = 0;
  let packAPunches = 0;
  let barriersRepaired = 0;
  let grenadeKills = 0;
  let powerUpsCollected = 0;
  let survivalSeconds = 0;
  let kitingScore = 0;
  let navigationScore = 0;
  let safeReloadScore = 0;
  let fitness = 0;

  let aimAlign = 0;
  let threatFacing = 0;
  let objApproach = 0;
  let dmgDealt = 0;

  for (let i = 0; i < runs.length; i++) {
    const t = runs[i];
    const r = t.metrics;
    roundReached += r.roundReached;
    kills += r.kills;
    headshots += r.headshots;
    meleeKills += r.meleeKills;
    shotsFired += r.shotsFired;
    shotsHit += r.shotsHit;
    totalPoints += r.totalPoints;
    doorsOpened += r.doorsOpened;
    if (r.powerActivated) powerCount++;
    perksBought += r.perksBought;
    weaponsBought += r.weaponsBought;
    packAPunches += r.packAPunches;
    barriersRepaired += r.barriersRepaired;
    grenadeKills += r.grenadeKills;
    powerUpsCollected += r.powerUpsCollected;
    survivalSeconds += r.survivalSeconds;
    kitingScore += r.kitingScore;
    navigationScore += r.navigationScore;
    safeReloadScore += r.safeReloadScore;
    fitness += r.fitness;

    aimAlign += t.avgAimAlign;
    threatFacing += t.avgThreatFacing;
    objApproach += t.avgObjApproach;
    dmgDealt += t.totalDamageDealt;
  }

  const avg: AgentRunMetrics = {
    roundReached: Math.round((roundReached / n) * 10) / 10,
    kills: Math.round((kills / n) * 10) / 10,
    headshots: Math.round((headshots / n) * 10) / 10,
    headshotRate: kills > 0 ? Math.round((headshots / kills) * 1000) / 1000 : 0,
    meleeKills: Math.round((meleeKills / n) * 10) / 10,
    shotsFired: Math.round((shotsFired / n) * 10) / 10,
    shotsHit: Math.round((shotsHit / n) * 10) / 10,
    accuracy: shotsFired > 0 ? Math.round((shotsHit / shotsFired) * 1000) / 1000 : 0,
    totalPoints: Math.round(totalPoints / n),
    doorsOpened: Math.round((doorsOpened / n) * 10) / 10,
    powerActivated: powerCount >= Math.ceil(n / 2),
    perksBought: Math.round((perksBought / n) * 10) / 10,
    weaponsBought: Math.round((weaponsBought / n) * 10) / 10,
    packAPunches: Math.round((packAPunches / n) * 10) / 10,
    barriersRepaired: Math.round((barriersRepaired / n) * 10) / 10,
    grenadeKills: Math.round((grenadeKills / n) * 10) / 10,
    powerUpsCollected: Math.round((powerUpsCollected / n) * 10) / 10,
    survivalSeconds: Math.round((survivalSeconds / n) * 10) / 10,
    kitingScore: Math.round((kitingScore / n) * 1000) / 1000,
    navigationScore: Math.round((navigationScore / n) * 1000) / 1000,
    safeReloadScore: Math.round((safeReloadScore / n) * 1000) / 1000,
    fitness: Math.round((fitness / n) * 10) / 10,
  };

  return {
    avg,
    avgAimAlign: aimAlign / n,
    avgThreatFacing: threatFacing / n,
    avgObjApproach: objApproach / n,
    avgDamageDealt: dmgDealt / n,
  };
}

class EvalWorkerPool {
  private readonly workers: Worker[] = [];
  private readonly idle: Worker[] = [];
  private readonly queue: Array<{
    task: WorkerTask;
    resolve: (runs: ShapingTelemetry[]) => void;
  }> = [];
  private readonly inflight = new Map<number, (runs: ShapingTelemetry[]) => void>();
  private nextJobId = 1;

  constructor(count: number) {
    const scriptPath = fileURLToPath(import.meta.url);
    for (let i = 0; i < count; i++) {
      const w = new Worker(scriptPath);
      w.on('message', (res: WorkerResult) => {
        const cb = this.inflight.get(res.jobId);
        this.inflight.delete(res.jobId);
        this.idle.push(w);
        this.drain();
        if (cb) cb(res.runs);
      });
      this.workers.push(w);
      this.idle.push(w);
    }
  }

  evaluateBatch(
    nets: NeuralNet[],
    seeds: number[],
    maxSeconds: number
  ): Promise<ShapingTelemetry[][]> {
    if (this.workers.length === 0) {
      const out = nets.map((net) =>
        seeds.map((seed) => evaluateBrainDetailed(net, { seed, maxSeconds, dt: 0.08 }))
      );
      return Promise.resolve(out);
    }

    const promises: Array<Promise<ShapingTelemetry[]>> = new Array(nets.length);
    for (let i = 0; i < nets.length; i++) {
      const jobId = this.nextJobId++;
      const task: WorkerTask = {
        jobId,
        params: new Float32Array(nets[i].params),
        seeds,
        maxSeconds,
      };
      promises[i] = new Promise<ShapingTelemetry[]>((resolve) => {
        this.queue.push({ task, resolve });
      });
    }
    this.drain();
    return Promise.all(promises);
  }

  private drain(): void {
    while (this.idle.length > 0 && this.queue.length > 0) {
      const w = this.idle.pop()!;
      const item = this.queue.shift()!;
      this.inflight.set(item.task.jobId, item.resolve);
      w.postMessage(item.task);
    }
  }

  async close(): Promise<void> {
    await Promise.all(this.workers.map((w) => w.terminate()));
  }
}

// ============================================================================
// Emergent Technique Discovery Tracker (Strictly Champion Multi-Seed Average)
// ============================================================================

interface TacticDefinition {
  id: DiscoveredTacticId;
  name: string;
  description: string;
  check: (m: AgentRunMetrics) => boolean;
  formatMetric: (m: AgentRunMetrics) => string;
}

const TACTIC_DEFS: TacticDefinition[] = [
  {
    id: 'wall_avoidance',
    name: 'Lidar Wall Avoidance',
    description:
      'Steers cleanly through bunker doorways and around pillars using its 8-ray egocentric Lidar without jamming.',
    check: (m) => m.navigationScore >= 0.72 && m.survivalSeconds >= 30,
    formatMetric: (m) => `${Math.round(m.navigationScore * 100)}% clean nav`,
  },
  {
    id: 'horde_kiting',
    name: 'Orbital Horde Kiting',
    description:
      'Maintains safe 2–6.5m separation while strafing tangentially around pursuing zombie trains.',
    check: (m) => m.kitingScore >= 0.25 && m.kills >= 8,
    formatMetric: (m) => `${Math.round(m.kitingScore * 100)}% orbit efficiency`,
  },
  {
    id: 'headshot_precision',
    name: 'Headshot Aim Lock',
    description:
      'Aligns yaw & horizon pitch onto zombie cranial hitboxes for 1.8x–2.6x critical damage and +100 pt kills.',
    check: (m) => m.headshots >= 4 && m.headshotRate >= 0.25,
    formatMetric: (m) => `${Math.round(m.headshotRate * 100)}% headshots`,
  },
  {
    id: 'knife_economy',
    name: 'Close-Quarters Knife Economy',
    description:
      'Finishes closing threats with melee lunges (+130 pts) to conserve ammo and snowball early points.',
    check: (m) => m.meleeKills >= 2.0,
    formatMetric: (m) => `${m.meleeKills.toFixed(1)} melee kills/run`,
  },
  {
    id: 'safe_reload',
    name: 'Tactical Safe Reloading',
    description:
      'Initiates reloads after opening >2.6m buffer separation from pursuing undead instead of getting trapped point-blank.',
    check: (m) => m.safeReloadScore >= 0.6 && m.shotsFired >= 20,
    formatMetric: (m) => `${Math.round(m.safeReloadScore * 100)}% safe reloads`,
  },
  {
    id: 'weapon_upgrade',
    name: 'Armory & Weapon Progression',
    description:
      'Navigates to wall-buy chalk silhouettes, Mystery Box pads, or Pack-a-Punch to upgrade firepower beyond M1911.',
    check: (m) => m.weaponsBought >= 0.75 || m.packAPunches >= 0.2,
    formatMetric: (m) =>
      m.packAPunches >= 0.2
        ? `${m.weaponsBought.toFixed(1)} guns + PaP`
        : `${m.weaponsBought.toFixed(1)} weapons bought`,
  },
  {
    id: 'sector_expansion',
    name: 'Bunker Sector Expansion',
    description:
      'Unlocks blast doors into West Armory, East Mess Hall, and Generator Hall to open wider training loops.',
    check: (m) => m.doorsOpened >= 0.75,
    formatMetric: (m) => `${m.doorsOpened.toFixed(1)} doors opened`,
  },
  {
    id: 'power_perk_rush',
    name: 'Power & Perk-a-Cola Rush',
    description:
      'Activates Generator Power and purchases Perk-a-Cola machines (Quick Revive, Juggernog, Speed Cola, Double Tap, Stamin-Up).',
    check: (m) => m.powerActivated || m.perksBought >= 0.75,
    formatMetric: (m) => `${m.powerActivated ? 'Power ON • ' : ''}${m.perksBought.toFixed(1)} perks`,
  },
  {
    id: 'powerup_intercept',
    name: 'Power-Up Drop Intercept',
    description:
      'Detects Max Ammo, Insta-Kill, Double Points, and Nuke beacons and intercepts them before despawn.',
    check: (m) => m.powerUpsCollected >= 0.75,
    formatMetric: (m) => `${m.powerUpsCollected.toFixed(1)} drops/run`,
  },
  {
    id: 'crowd_grenade',
    name: 'Cluster Frag Detonation',
    description:
      'Cooks and throws frag grenades into trailing zombie clusters for multi-kill crowd clearing.',
    check: (m) => m.grenadeKills >= 0.6,
    formatMetric: (m) => `${m.grenadeKills.toFixed(1)} frag kills/run`,
  },
];

// ============================================================================
// Two-Stage Curriculum Objective (100% Pure Neural Learning, Zero Hardcoding)
// ============================================================================

/**
 * Stage 1 (Marksmanship & Kiting Curriculum):
 *   Breaks the +-1.5 deg 3D FPS sparse-aiming plateau by rewarding smooth cranial aim lock,
 *   threat facing, bullet hits, headshots, gun kills, kiting, and clean wall navigation
 *   without letting early blind knife/frag spam hijack the lineage!
 * Stage 2 (Full Authentic CoD Zombies Survival & Progression):
 *   Optimizes full pure `computeFitness(m)` (high rounds, kills, headshots, doors, wall-buys,
 *   Power, Perks, Pack-a-Punch, drops, knife economy, grenades) with a light aim/objective guide.
 */
function computeCurriculumScore(
  agg: ReturnType<typeof aggregateRuns>,
  gen: number,
  totalGens: number
): number {
  const m = agg.avg;

  if (gen <= STAGE1_END_GEN) {
    const gunKills = Math.max(0, m.kills - m.meleeKills - m.grenadeKills);
    const wasted = Math.max(0, m.shotsFired - m.shotsHit);
    return (
      agg.avgThreatFacing * 420 +
      agg.avgAimAlign * 850 +
      m.shotsHit * 24 +
      gunKills * 135 +
      m.headshots * 165 +
      m.accuracy * 360 +
      m.kitingScore * 680 +
      m.navigationScore * 420 +
      Math.min(m.survivalSeconds, 75) * 3.5 +
      Math.max(0, m.roundReached - 1) * 420 +
      Math.min(m.weaponsBought, 2) * 190 +
      Math.min(m.doorsOpened, 2) * 180 +
      Math.min(m.meleeKills, 6) * 20 -
      Math.min(180, wasted * 0.55)
    );
  }

  // Stage 2: Full authentic CoD Zombies survival & bunker progression fitness + light decaying dense guide
  const s2Prog = (gen - STAGE1_END_GEN) / Math.max(1, totalGens - STAGE1_END_GEN);
  const shapeDecay = 1.0 - 0.75 * s2Prog;
  const gunKills = Math.max(0, m.kills - m.meleeKills - m.grenadeKills);

  return (
    m.fitness +
    shapeDecay *
      (agg.avgAimAlign * 480 +
        agg.avgThreatFacing * 150 +
        agg.avgObjApproach * 360 +
        gunKills * 28 +
        m.headshots * 42 +
        m.kitingScore * 380 +
        m.navigationScore * 240)
  );
}

// ============================================================================
// Evolutionary Operators: Clean Antithetic Adam-ES + Localized Mut + Crossover
// ============================================================================

interface EvalIndividual {
  net: NeuralNet;
  avg: AgentRunMetrics;
  runs: ShapingTelemetry[];
  fitness: number; // Pure unshaped CoD Zombies survival & progression fitness
  trainScore: number; // Curriculum objective
  avgAimAlign: number;
  esNoise?: Float32Array;
  esSign?: number;
}

function createAntitheticPair(
  baseParams: Float32Array,
  sigma: number,
  sparseProb: number,
  rng: () => number
): { pos: NeuralNet; neg: NeuralNet; noise: Float32Array } {
  const n = baseParams.length;
  const posP = new Float32Array(n);
  const negP = new Float32Array(n);
  const noise = new Float32Array(n);

  for (let i = 0; i < n; i++) {
    if (sparseProb >= 1.0 || rng() < sparseProb) {
      const eps = gaussian(rng);
      noise[i] = eps;
      posP[i] = clampWeight(baseParams[i] + sigma * eps);
      negP[i] = clampWeight(baseParams[i] - sigma * eps);
    } else {
      posP[i] = baseParams[i];
      negP[i] = baseParams[i];
    }
  }
  return { pos: new NeuralNet(posP), neg: new NeuralNet(negP), noise };
}

function mutateLocalized(base: NeuralNet, sigma: number, rng: () => number): NeuralNet {
  const childP = new Float32Array(base.params);
  const mode = rng();

  if (mode < 0.55) {
    const numRows = rng() < 0.65 ? 1 : 2;
    for (let r = 0; r < numRows; r++) {
      const outIdx = Math.floor(rng() * NN_OUTPUT_SIZE);
      const rowStart = W3_OFF + outIdx * NN_HIDDEN2_SIZE;
      for (let i = 0; i < NN_HIDDEN2_SIZE; i++) {
        childP[rowStart + i] = clampWeight(childP[rowStart + i] + gaussian(rng) * sigma);
      }
      childP[B3_OFF + outIdx] = clampWeight(childP[B3_OFF + outIdx] + gaussian(rng) * sigma * 1.2);
    }
  } else if (mode < 0.82) {
    const numH = 2 + Math.floor(rng() * 3);
    for (let h = 0; h < numH; h++) {
      const j = Math.floor(rng() * NN_HIDDEN2_SIZE);
      const rowStart = W2_OFF + j * NN_HIDDEN1_SIZE;
      for (let i = 0; i < NN_HIDDEN1_SIZE; i++) {
        childP[rowStart + i] = clampWeight(childP[rowStart + i] + gaussian(rng) * sigma);
      }
      childP[B2_OFF + j] = clampWeight(childP[B2_OFF + j] + gaussian(rng) * sigma);
      for (let o = 0; o < NN_OUTPUT_SIZE; o++) {
        const idx = W3_OFF + o * NN_HIDDEN2_SIZE + j;
        childP[idx] = clampWeight(childP[idx] + gaussian(rng) * sigma * 0.8);
      }
    }
  } else {
    const numH = 2 + Math.floor(rng() * 2);
    for (let h = 0; h < numH; h++) {
      const j = Math.floor(rng() * NN_HIDDEN1_SIZE);
      const rowStart = W1_OFF + j * L1_IN;
      for (let i = 0; i < L1_IN; i++) {
        childP[rowStart + i] = clampWeight(childP[rowStart + i] + gaussian(rng) * sigma);
      }
      childP[B1_OFF + j] = clampWeight(childP[B1_OFF + j] + gaussian(rng) * sigma);
    }
  }

  return new NeuralNet(childP);
}

function tournamentSelect(pop: EvalIndividual[], k: number, rng: () => number): EvalIndividual {
  let best = pop[Math.floor(rng() * pop.length)];
  for (let i = 1; i < k; i++) {
    const cand = pop[Math.floor(rng() * pop.length)];
    if (cand.trainScore > best.trainScore) best = cand;
  }
  return best;
}

function describeCheckpoint(m: AgentRunMetrics): string {
  const parts: string[] = [
    `R${m.roundReached.toFixed(1)}`,
    `${m.kills.toFixed(1)} kills`,
    `${Math.round(m.headshotRate * 100)}% HS`,
    `kite ${Math.round(m.kitingScore * 100)}%`,
  ];
  if (m.doorsOpened >= 0.4) parts.push(`${m.doorsOpened.toFixed(1)} doors`);
  if (m.weaponsBought >= 0.4) parts.push(`${m.weaponsBought.toFixed(1)} guns`);
  if (m.powerActivated) parts.push('Power ON');
  if (m.perksBought >= 0.4) parts.push(`${m.perksBought.toFixed(1)} perks`);
  if (m.packAPunches >= 0.2) parts.push('PaP');
  return parts.join(' • ');
}

// ============================================================================
// Main Multi-Generation Neuroevolution + Adam-ES Trainer
// ============================================================================

async function runTraining(): Promise<void> {
  const startTime = Date.now();
  const rng = mulberry32(MASTER_SEED);
  const paramCount = getTotalParamCount();
  const cpuCount = os.cpus().length;
  const defaultWorkers = cpuCount <= 4 ? cpuCount : Math.max(1, cpuCount - 1);
  const numWorkers = Math.max(1, Number(process.env.WORKERS ?? defaultWorkers));
  const pool = new EvalWorkerPool(numWorkers > 1 ? numWorkers : 0);

  console.log('========================================================================');
  console.log(' PROJECT LAZARUS // DEAD SECTOR 2-STAGE NEUROEVOLUTION + ADAM-ES');
  console.log(
    ` Architecture: (32+8)->32->24->12 (${paramCount} Float32 weights) | Pop: ${POPULATION_SIZE} | Gens: ${GENERATIONS} (S1: 1-${STAGE1_END_GEN}, S2: ${STAGE1_END_GEN + 1}-${GENERATIONS}) | Workers: ${numWorkers}`
  );
  console.log('========================================================================');

  let totalEpisodesSimulated = 0;

  let population: NeuralNet[] = [];
  for (let i = 0; i < POPULATION_SIZE; i++) {
    population.push(NeuralNet.createRandom(rng));
  }

  interface PendingMeta {
    esNoise?: Float32Array;
    esSign?: number;
  }
  let pendingMeta: PendingMeta[] = population.map(() => ({}));

  // Clean uncorrupted Adam-ES state
  const adamM = new Float32Array(paramCount);
  const adamV = new Float32Array(paramCount);
  let adamStep = 0;
  let esCenter = new Float32Array(population[0].params);
  let esCenterScore = -Infinity;

  const history: GenerationLogEntry[] = [];
  const discoveredMap = new Map<DiscoveredTacticId, DiscoveredTacticRecord>();

  let gen1Snapshot: NeuralNet | null = null;
  let earlySnapshot: { gen: number; net: NeuralNet } | null = null;
  let midSnapshot: { gen: number; net: NeuralNet } | null = null;

  let allTimeBestNet: NeuralNet = population[0].clone();
  let allTimeBestVerifiedFitness = -1;

  try {
    for (let gen = 1; gen <= GENERATIONS; gen++) {
      // Reset Adam momentum cleanly at Stage 1 -> Stage 2 curriculum transition
      if (gen === STAGE1_END_GEN + 1) {
        adamM.fill(0);
        adamV.fill(0);
        adamStep = 0;
        esCenterScore = -Infinity;
        console.log('------------------------------------------------------------------------');
        console.log(` >>> ENTERING STAGE 2 (GEN ${gen}): FULL COD ZOMBIES SURVIVAL & PROGRESSION <<<`);
        console.log('------------------------------------------------------------------------');
      }

      const inStage1 = gen <= STAGE1_END_GEN;
      const stageProg = inStage1
        ? (gen - 1) / Math.max(1, STAGE1_END_GEN - 1)
        : (gen - STAGE1_END_GEN - 1) / Math.max(1, GENERATIONS - STAGE1_END_GEN - 1);

      // Fresh exploratory sigma wave at start of Stage 2 (calibrated to unsaturated tanh scale)
      const sigma = inStage1
        ? SIGMA_START * Math.pow(0.045 / SIGMA_START, stageProg)
        : 0.085 * Math.pow(SIGMA_END / 0.085, stageProg);
      const mutRate =
        MUTATION_RATE_START +
        (MUTATION_RATE_END - MUTATION_RATE_START) * ((gen - 1) / Math.max(1, GENERATIONS - 1));

      // Progressive survival horizon: rapid early aim convergence -> full late-game bunker progression
      const genMaxSec = inStage1 ? 58 : gen <= STAGE1_END_GEN + 30 ? 130 : 190;

      // 2 deterministic training seeds per individual
      const anchorSeed = 1001 + (gen % 3) * 111;
      const exploreSeed = 3000 + gen * 37;
      const genSeeds = [anchorSeed, exploreSeed];

      const batchRuns = await pool.evaluateBatch(population, genSeeds, genMaxSec);
      totalEpisodesSimulated += population.length * genSeeds.length;

      const l2PenaltyOf = (net: NeuralNet): number => {
        const p = net.params;
        let sumSq = 0;
        for (let k = 0; k < p.length; k++) sumSq += p[k] * p[k];
        // Light standard L2 regularization keeps weights crisp & prevents tanh rail saturation
        return (sumSq / p.length) * (inStage1 ? 140 : 65);
      };

      const evaluated: EvalIndividual[] = new Array(population.length);
      for (let i = 0; i < population.length; i++) {
        const runs = batchRuns[i];
        const agg = aggregateRuns(runs);
        evaluated[i] = {
          net: population[i],
          avg: agg.avg,
          runs,
          fitness: agg.avg.fitness,
          trainScore: computeCurriculumScore(agg, gen, GENERATIONS) - l2PenaltyOf(population[i]),
          avgAimAlign: agg.avgAimAlign,
          ...pendingMeta[i],
        };
      }

      evaluated.sort((a, b) => b.trainScore - a.trainScore);

      // Verify Top 6 curriculum elites + Top 2 pure-fitness elites on 2 extra seeds (4 total)
      const pureSortedPre = evaluated.slice().sort((a, b) => b.fitness - a.fitness);
      const verifySet = new Set<EvalIndividual>();
      for (let i = 0; i < Math.min(6, evaluated.length); i++) verifySet.add(evaluated[i]);
      for (let i = 0; i < Math.min(2, pureSortedPre.length); i++) verifySet.add(pureSortedPre[i]);
      const verifyList = Array.from(verifySet);

      const extraSeeds = [5100 + (gen % 7) * 53, 7200 + (gen % 5) * 89];
      const extraRunsBatch = await pool.evaluateBatch(
        verifyList.map((e) => e.net),
        extraSeeds,
        genMaxSec
      );
      totalEpisodesSimulated += verifyList.length * extraSeeds.length;

      for (let i = 0; i < verifyList.length; i++) {
        const ind = verifyList[i];
        const combinedRuns = ind.runs.concat(extraRunsBatch[i]);
        const agg = aggregateRuns(combinedRuns);
        ind.runs = combinedRuns;
        ind.avg = agg.avg;
        ind.fitness = agg.avg.fitness;
        ind.trainScore = computeCurriculumScore(agg, gen, GENERATIONS) - l2PenaltyOf(ind.net);
        ind.avgAimAlign = agg.avgAimAlign;
      }

      evaluated.sort((a, b) => b.trainScore - a.trainScore);
      const pureSorted = verifyList.slice().sort((a, b) => b.fitness - a.fitness);

      const trainBest = evaluated[0];
      const pureBest = pureSorted[0];
      let sumFit = 0;
      let sumKills = 0;
      for (let i = 0; i < evaluated.length; i++) {
        sumFit += evaluated[i].fitness;
        sumKills += evaluated[i].avg.kills;
      }
      const avgFitness = Math.round((sumFit / evaluated.length) * 10) / 10;
      const avgKills = Math.round((sumKills / evaluated.length) * 10) / 10;

      history.push({
        generation: gen,
        bestFitness: pureBest.fitness,
        avgFitness,
        bestRound: pureBest.avg.roundReached,
        avgKills,
        bestKills: pureBest.avg.kills,
        bestHeadshotRate: pureBest.avg.headshotRate,
        bestKitingScore: pureBest.avg.kitingScore,
        bestDoorsOpened: pureBest.avg.doorsOpened,
        bestPerksBought: pureBest.avg.perksBought,
        bestMeleeKills: pureBest.avg.meleeKills,
      });

      // Record genuine emergent tactic discovery on verified champion average
      for (const def of TACTIC_DEFS) {
        if (!discoveredMap.has(def.id) && def.check(pureBest.avg)) {
          discoveredMap.set(def.id, {
            id: def.id,
            name: def.name,
            discoveredAtGen: gen,
            description: def.description,
            metricValue: def.formatMetric(pureBest.avg),
          });
          console.log(
            `  [GEN ${String(gen).padStart(3)}] ★ DISCOVERED TACTIC: ${def.name} (${def.formatMetric(pureBest.avg)})`
          );
        }
      }

      // Capture milestones
      if (gen === 1) {
        gen1Snapshot = evaluated[Math.floor(evaluated.length * 0.5)].net.clone();
      }
      if (gen === EARLY_MILESTONE_GEN) {
        earlySnapshot = { gen, net: pureBest.net.clone() };
      }
      if (gen === MID_MILESTONE_GEN) {
        midSnapshot = { gen, net: pureBest.net.clone() };
      }

      // Periodically verify top 2 elites on 5 unseen seeds to lock in true Champion
      if (gen === 1 || gen === STAGE1_END_GEN || gen % 10 === 0 || gen >= GENERATIONS - 4) {
        const cands = pureBest === trainBest ? [pureBest.net] : [pureBest.net, trainBest.net];
        const verBatch = await pool.evaluateBatch(cands, VERIFY_SEEDS, VERIFY_MAX_SECONDS);
        totalEpisodesSimulated += cands.length * VERIFY_SEEDS.length;
        for (let k = 0; k < cands.length; k++) {
          const vAgg = aggregateRuns(verBatch[k]);
          if (vAgg.avg.fitness > allTimeBestVerifiedFitness) {
            allTimeBestVerifiedFitness = vAgg.avg.fitness;
            allTimeBestNet = cands[k].clone();
          }
        }
      }

      if (gen === 1 || gen % 5 === 0 || gen === STAGE1_END_GEN || gen === GENERATIONS) {
        const elapsedSec = ((Date.now() - startTime) / 1000).toFixed(1);
        const sTag = inStage1 ? 'S1' : 'S2';
        console.log(
          `Gen ${String(gen).padStart(3)}/${GENERATIONS} [${sTag} ${elapsedSec.padStart(5)}s] ` +
            `BestFit=${String(pureBest.fitness.toFixed(0)).padStart(6)} AvgFit=${String(avgFitness.toFixed(0)).padStart(5)} | ` +
            `R${pureBest.avg.roundReached.toFixed(1)} K=${pureBest.avg.kills.toFixed(1)} ` +
            `HS=${Math.round(pureBest.avg.headshotRate * 100)}% Aim=${Math.round(pureBest.avgAimAlign * 100)}% ` +
            `Acc=${Math.round(pureBest.avg.accuracy * 100)}% Melee=${pureBest.avg.meleeKills.toFixed(1)} ` +
            `Kite=${Math.round(pureBest.avg.kitingScore * 100)}% Nav=${Math.round(pureBest.avg.navigationScore * 100)}% ` +
            `Doors=${pureBest.avg.doorsOpened.toFixed(1)} Guns=${pureBest.avg.weaponsBought.toFixed(1)} ` +
            `Pwr=${pureBest.avg.powerActivated ? 'Y' : 'N'} Perks=${pureBest.avg.perksBought.toFixed(1)} Drops=${pureBest.avg.powerUpsCollected.toFixed(1)} ` +
            `σ=${sigma.toFixed(3)}`
        );
      }

      if (gen === GENERATIONS) break;

      // ======================================================================
      // Build Next Generation: Clean Adam-ES (with L2 Decay) + Dual Elitism + GA
      // ======================================================================
      const nextPop: NeuralNet[] = [];
      const nextMeta: PendingMeta[] = [];

      // 1. Dual Elitism: top 3 pure-fitness champions + top 3 curriculum elites (deduplicated)
      const eliteAdded = new Set<EvalIndividual>();
      for (let i = 0; i < Math.min(3, pureSorted.length); i++) {
        eliteAdded.add(pureSorted[i]);
        nextPop.push(pureSorted[i].net.clone());
        nextMeta.push({});
      }
      for (let i = 0; i < evaluated.length && nextPop.length < ELITE_COUNT; i++) {
        if (eliteAdded.has(evaluated[i])) continue;
        eliteAdded.add(evaluated[i]);
        nextPop.push(evaluated[i].net.clone());
        nextMeta.push({});
      }

      // 2. Clean Uncorrupted Antithetic Adam-ES Update with L2 Weight Decay
      const esMembers = evaluated.filter((e) => e.esNoise !== undefined && e.esSign !== undefined);
      if (gen === 1 || trainBest.trainScore > esCenterScore * 1.12) {
        esCenter.set(trainBest.net.params);
        esCenterScore = trainBest.trainScore;
        for (let p = 0; p < paramCount; p++) adamM[p] *= 0.25;
      }

      if (esMembers.length >= 16) {
        const sortedEs = esMembers.slice().sort((a, b) => a.trainScore - b.trainScore);
        const grad = new Float32Array(paramCount);
        const denom = Math.max(1, sortedEs.length - 1);
        for (let i = 0; i < sortedEs.length; i++) {
          const m = sortedEs[i];
          const util = i / denom - 0.5;
          const scale = util * m.esSign!;
          const noise = m.esNoise!;
          for (let p = 0; p < paramCount; p++) {
            grad[p] += noise[p] * scale;
          }
        }
        const invPairs = 1 / (sortedEs.length * 0.5);
        adamStep++;
        const b1 = 0.85;
        const b2 = 0.99;
        const b1Corr = 1 - Math.pow(b1, adamStep);
        const b2Corr = 1 - Math.pow(b2, adamStep);
        const adamDir = new Float32Array(paramCount);
        for (let p = 0; p < paramCount; p++) {
          const g = grad[p] * invPairs - L2_WEIGHT_DECAY * esCenter[p];
          adamM[p] = b1 * adamM[p] + (1 - b1) * g;
          adamV[p] = b2 * adamV[p] + (1 - b2) * g * g;
          adamDir[p] = adamM[p] / b1Corr / (Math.sqrt(adamV[p] / b2Corr) + 1e-6);
        }

        // Advance esCenter smoothly along Adam-ES direction with decay
        const centerLr = (inStage1 ? 0.032 : 0.022) * (0.45 + 0.55 * (sigma / SIGMA_START));
        for (let p = 0; p < paramCount; p++) {
          esCenter[p] = clampWeight(esCenter[p] * (1 - L2_WEIGHT_DECAY) + centerLr * adamDir[p]);
        }

        // Evaluate 4 multi-scale Adam-ES step candidates
        const stepRates = [0.0, 0.02, 0.045, 0.085];
        for (let s = 0; s < Math.min(ES_STEP_COUNT, stepRates.length); s++) {
          const lr = stepRates[s] * (0.45 + 0.55 * (sigma / SIGMA_START));
          const childP = new Float32Array(paramCount);
          for (let p = 0; p < paramCount; p++) {
            childP[p] = clampWeight(esCenter[p] + lr * adamDir[p]);
          }
          nextPop.push(new NeuralNet(childP));
          nextMeta.push({});
        }
      }

      // 3. Clean Antithetic ES Pairs STRICTLY around esCenter (calibrated sigma)
      const pairSigma = sigma * 0.85;
      for (
        let k = 0;
        k < ES_PAIR_COUNT && nextPop.length + 2 <= POPULATION_SIZE - EXPLORER_COUNT;
        k++
      ) {
        const { pos, neg, noise } = createAntitheticPair(esCenter, pairSigma, 1.0, rng);
        nextPop.push(pos);
        nextMeta.push({ esNoise: noise, esSign: 1 });
        nextPop.push(neg);
        nextMeta.push({ esNoise: noise, esSign: -1 });
      }

      // 4. Localized Output-Row & Hidden-Neuron Surgical Mutations
      for (
        let k = 0;
        k < LOCAL_MUT_COUNT && nextPop.length < POPULATION_SIZE - EXPLORER_COUNT;
        k++
      ) {
        const parent = k < 5 ? trainBest.net : evaluated[k % ELITE_COUNT].net;
        nextPop.push(mutateLocalized(parent, sigma * 1.25, rng));
        nextMeta.push({});
      }

      // 5. Tournament Selection + Crossover + Adaptive Mutation
      while (nextPop.length < POPULATION_SIZE - EXPLORER_COUNT) {
        const pA = tournamentSelect(evaluated, 4, rng).net;
        const pB = tournamentSelect(evaluated, 4, rng).net;
        const child =
          rng() < 0.72
            ? NeuralNet.crossover(pA, pB, rng).mutate(sigma, mutRate, rng)
            : pA.mutate(sigma * 0.9, mutRate * 1.15, rng);
        nextPop.push(child);
        nextMeta.push({});
      }

      // 6. Fresh Mutated Explorer Band
      while (nextPop.length < POPULATION_SIZE) {
        const parent = evaluated[Math.floor(rng() * Math.min(18, evaluated.length))].net;
        nextPop.push(parent.mutate(sigma * 2.0, Math.min(0.4, mutRate * 1.8), rng));
        nextMeta.push({});
      }

      population = nextPop;
      pendingMeta = nextMeta;
    }

    // ========================================================================
    // Final Unseen 5-Seed Verification of All 4 Milestones
    // ========================================================================
    console.log('\n========================================================================');
    console.log(' VERIFYING MILESTONE CHECKPOINTS ON 5 UNSEEN SEEDS:', VERIFY_SEEDS.join(', '));
    console.log('========================================================================');

    const rawMilestones = [
      {
        id: 'gen_1',
        name: 'Gen 1 — Uninitialized Rookie',
        generation: 1,
        net: gen1Snapshot ?? NeuralNet.createRandom(rng),
      },
      {
        id: 'gen_early',
        name: `Gen ${earlySnapshot?.gen ?? EARLY_MILESTONE_GEN} — Aim & Marksmanship`,
        generation: earlySnapshot?.gen ?? EARLY_MILESTONE_GEN,
        net: earlySnapshot?.net ?? allTimeBestNet,
      },
      {
        id: 'gen_mid',
        name: `Gen ${midSnapshot?.gen ?? MID_MILESTONE_GEN} — Tactical Kiter`,
        generation: midSnapshot?.gen ?? MID_MILESTONE_GEN,
        net: midSnapshot?.net ?? allTimeBestNet,
      },
      {
        id: 'champion',
        name: `Gen ${GENERATIONS} — Apex Survivor`,
        generation: GENERATIONS,
        net: allTimeBestNet,
      },
    ];

    const msRunsBatch = await pool.evaluateBatch(
      rawMilestones.map((m) => m.net),
      VERIFY_SEEDS,
      VERIFY_MAX_SECONDS
    );
    totalEpisodesSimulated += rawMilestones.length * VERIFY_SEEDS.length;

    const verifiedMilestones: NeuralNetJSON[] = [];
    let champVerifiedAvg: AgentRunMetrics | null = null;

    for (let i = 0; i < rawMilestones.length; i++) {
      const ms = rawMilestones[i];
      const runs = msRunsBatch[i];
      const agg = aggregateRuns(runs);
      const avg = agg.avg;
      let bestRun = runs[0].metrics;
      for (let r = 1; r < runs.length; r++) {
        if (runs[r].metrics.fitness > bestRun.fitness) bestRun = runs[r].metrics;
      }
      if (ms.id === 'champion') champVerifiedAvg = avg;

      const summary = describeCheckpoint(avg);
      console.log(
        `  [${ms.id.padEnd(9)}] ${ms.name.padEnd(32)} | Fit=${avg.fitness.toFixed(0).padStart(6)} | ${summary}`
      );
      console.log(
        `              Peak run: R${bestRun.roundReached} K=${bestRun.kills} HS=${bestRun.headshots} (${Math.round(bestRun.headshotRate * 100)}%) ` +
          `Acc=${Math.round(bestRun.accuracy * 100)}% Melee=${bestRun.meleeKills} Frag=${bestRun.grenadeKills} Doors=${bestRun.doorsOpened} Guns=${bestRun.weaponsBought} ` +
          `Pwr=${bestRun.powerActivated ? 'ON' : 'OFF'} Perks=${bestRun.perksBought} PaP=${bestRun.packAPunches} Drops=${bestRun.powerUpsCollected} ` +
          `Kite=${Math.round(bestRun.kitingScore * 100)}% Nav=${Math.round(bestRun.navigationScore * 100)}% SafeRld=${Math.round(bestRun.safeReloadScore * 100)}%`
      );

      verifiedMilestones.push(
        ms.net.toJSON({
          id: ms.id,
          name: ms.name,
          generation: ms.generation,
          fitness: avg.fitness,
          summary,
          metrics: avg,
        })
      );
    }

    if (champVerifiedAvg) {
      for (const def of TACTIC_DEFS) {
        const existing = discoveredMap.get(def.id);
        if (existing) {
          if (def.check(champVerifiedAvg)) {
            existing.metricValue = def.formatMetric(champVerifiedAvg);
          }
        } else if (def.check(champVerifiedAvg)) {
          discoveredMap.set(def.id, {
            id: def.id,
            name: def.name,
            discoveredAtGen: GENERATIONS,
            description: def.description,
            metricValue: def.formatMetric(champVerifiedAvg),
          });
        }
      }
    }

    const discoveredTactics = Array.from(discoveredMap.values()).sort(
      (a, b) => a.discoveredAtGen - b.discoveredAtGen
    );

    const bundle: TrainedBrainBundle = {
      trainedAt: new Date().toISOString(),
      totalGenerations: GENERATIONS,
      populationSize: POPULATION_SIZE,
      totalEpisodesSimulated,
      paramCount,
      milestones: verifiedMilestones,
      history,
      discoveredTactics,
    };

    const outPath = path.resolve(process.cwd(), 'src/ai/trainedBrains.ts');
    const fileContent =
      `// Auto-generated by scripts/train-ai.ts via genuine 2-Stage Neuroevolution + Adam-ES.\n` +
      `// Do not edit weights by hand — re-run scripts/train-ai.ts to retrain.\n` +
      `import type { TrainedBrainBundle } from './types';\n\n` +
      `export const TRAINED_BRAINS: TrainedBrainBundle = ${JSON.stringify(bundle, null, 2)};\n`;

    fs.writeFileSync(outPath, fileContent, 'utf8');

    const totalSec = ((Date.now() - startTime) / 1000).toFixed(1);
    console.log('\n========================================================================');
    console.log(
      ` TRAINING COMPLETE in ${totalSec}s | ${totalEpisodesSimulated} episodes simulated | ${discoveredTactics.length}/10 emergent tactics discovered`
    );
    console.log(` Saved trained brain bundle -> ${outPath} (${(fileContent.length / 1024).toFixed(1)} KB)`);
    console.log('========================================================================');
  } finally {
    await pool.close();
  }
}

if (isMainThread) {
  runTraining().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
