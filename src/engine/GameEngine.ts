import * as THREE from 'three';
import type {
  AnnouncementEvent,
  DifficultyMode,
  DoorRuntime,
  GamePhase,
  GameSettings,
  GameStats,
  HUDState,
  PowerUpType,
  WeaponId,
  ZoneId,
  ZombieDamageResult,
} from '../types';
import { MAP_DATA, getZoneAt, getZoneDisplayName } from '../config/mapData';
import {
  WEAPONS,
  createWeaponInstance,
  getWeaponDisplayName,
  getWeaponMagSize,
  getWeaponMaxReserve,
} from '../config/weapons';
import {
  applyLoadedAssets,
  buildMap,
  getActiveColliders,
  setDoorOpenVisual,
  syncBarrierPlanks,
  updateMapEnvironment,
  type BuiltMap,
} from './MapBuilder';
import { loadGameAssets, type LoadedAssets } from './AssetLoader';
import { NavGrid } from './Pathfinding';
import { PlayerController } from './PlayerController';
import { WeaponSystem } from './WeaponSystem';
import { ZombieManager, isHellhoundRoundNumber } from './ZombieManager';
import { VFXManager } from './VFXManager';
import { PowerUpManager } from './PowerUpManager';
import { InteractablesManager } from './Interactables';
import { PERKS } from '../config/perks';
import { AudioEngine } from '../audio/AudioEngine';
import { HUDManager } from '../ui/HUDManager';
import { NeuralNet, getTotalParamCount } from '../ai/NeuralNet';
import {
  decodeOutputsToControl,
  detectActiveTactics,
  extractSensors,
} from '../ai/Sensors';
import { TRAINED_BRAINS } from '../ai/trainedBrains';
import { evaluateBrain } from '../ai/HeadlessSim';
import { NeuralOverlay } from '../ai/NeuralOverlay';
import {
  AI_DECISION_DT,
  NN_INPUT_SIZE,
  type AIControlOutput,
  type DiscoveredTacticId,
  type NeuralNetJSON,
  type SensorWorldSnapshot,
  type TrainedBrainBundle,
} from '../ai/types';

export interface ZombiesDebugAPI {
  getState(): {
    phase: GamePhase;
    round: number;
    hp: number;
    maxHp: number;
    points: number;
    zone: ZoneId;
    position: { x: number; y: number; z: number };
    yaw: number;
    pitch: number;
    powerOn: boolean;
    zombiesAlive: number;
    zombiesRemaining: number;
    weapons: Array<{ id: WeaponId; upgraded: boolean; mag: number; reserve: number }>;
    perks: string[];
    unlockedZones: ZoneId[];
    promptLabel: string | null;
    fps: number;
    aiPilot: boolean;
    brainId: string;
    brainGen: number;
    activeTactics: DiscoveredTacticId[];
    aiThought: string;
    assetsLoaded: {
      ready: boolean;
      textures: number;
      perks: number;
      props: number;
      weapons: number;
    };
  };
  deploy(difficulty?: DifficultyMode): void;
  deployAI(brainId?: string, difficulty?: DifficultyMode): void;
  setBrain(brainId: string): void;
  setAIPilot(enabled: boolean): void;
  setSimSpeed(speed: number): void;
  evolveLive(): void;
  setLabOpen(open: boolean): void;
  grantPoints(amount: number): void;
  teleport(x: number, z: number, yaw?: number): void;
  setPower(on: boolean): void;
  giveWeapon(id: WeaponId, upgraded?: boolean): void;
  jumpToRound(round: number): void;
  spawnPowerUp(type: PowerUpType): void;
  triggerGameOver(): void;
  setPaused(paused: boolean): void;
  stepSim(seconds: number): void;
}

declare global {
  interface Window {
    __ZOMBIES__?: ZombiesDebugAPI;
  }
}

const DEFAULT_SETTINGS: GameSettings = {
  sensitivity: 1.0,
  fov: 78,
  masterVolume: 0.7,
  invertY: false,
  showMinimap: true,
  difficulty: 'classic',
};

const REVIVE_DURATION = 4.0;
const GRENADE_FUSE_MAX = 3.8;
const KNIFE_DAMAGE = 150;
const KNIFE_RANGE = 2.4;

export class GameEngine {
  private canvas: HTMLCanvasElement;
  private renderer: THREE.WebGLRenderer;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;

  private builtMap: BuiltMap;
  private navGrid: NavGrid;
  private playerController: PlayerController;
  private weaponSystem: WeaponSystem;
  private zombieManager: ZombieManager;
  private vfx: VFXManager;
  private powerUpManager: PowerUpManager;
  private interactables: InteractablesManager;
  private audio: AudioEngine;
  private hud: HUDManager;

  private phase: GamePhase = 'title';
  private settings: GameSettings = { ...DEFAULT_SETTINGS };
  private stats: GameStats = this.createEmptyStats();
  private powerOn = false;
  private unlockedZones: Set<ZoneId> = new Set(['courtyard']);

  private animFrameId: number | null = null;
  private lastTimestamp = 0;
  private elapsedTime = 0;
  private fps = 60;
  private fpsAccum = 0;
  private fpsFrames = 0;

  private hitmarkerType: 'none' | 'normal' | 'headshot' | 'kill' = 'none';
  private hitmarkerAlpha = 0;
  private roundTransitionFlash = 0;
  private nukeFlash = 0;
  private currentPrompt: HUDState['prompt'] = null;
  private wasPointerLocked = false;
  private loadedAssets: LoadedAssets | null = null;
  private disposed = false;
  private isSoftwareGl = false;
  private lastUpdateMs = 0;
  private lastRenderMs = 0;

  // Project Lazarus — Neural Network AI Pilot & Online Evolution
  private aiBundle: TrainedBrainBundle;
  private activeBrainMeta: NeuralNetJSON;
  private neuralNet: NeuralNet;
  private neuralOverlay: NeuralOverlay;
  private aiPilotEnabled = false;
  private aiSimSpeed = 1;
  private aiDecisionAccum = 0;
  private lastAiControl: AIControlOutput | null = null;
  private smoothedAiControl: AIControlOutput | null = null;
  private aiPrevPx = 0;
  private aiPrevPz = 12;
  private aiStuckLevel = 0;
  private aiZombieVelCache = new Map<number, { x: number; z: number; vx: number; vz: number }>();
  private lastAiTactics: DiscoveredTacticId[] = [];
  private lastAiThought = 'Neural Pilot Standby';
  private liveGenCount = 0;
  private isAutoEvolving = false;
  private autoEvolveTimer = 0;
  private sensorBuf = new Float32Array(NN_INPUT_SIZE);
  private liveSeedCounter = 4001;

  constructor(canvas: HTMLCanvasElement, hudRoot: HTMLElement) {
    this.canvas = canvas;

    // Detect CPU software WebGL before context creation so we don't pay 4x MSAA on SwiftShader
    try {
      const probe = document.createElement('canvas');
      const pgl = probe.getContext('webgl2') || probe.getContext('webgl');
      if (pgl) {
        const dbg = pgl.getExtension('WEBGL_debug_renderer_info');
        const rName = dbg ? String(pgl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) || '') : '';
        this.isSoftwareGl = /swiftshader|llvmpipe|software|mesa offscreen/i.test(rName);
        pgl.getExtension('WEBGL_lose_context')?.loseContext();
      }
    } catch {
      this.isSoftwareGl = false;
    }

    this.renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: !this.isSoftwareGl,
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(
      this.isSoftwareGl ? 0.65 : Math.min(window.devicePixelRatio || 1, 1.5)
    );
    this.renderer.setSize(window.innerWidth, window.innerHeight);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.18;
    this.renderer.autoClear = false;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x090d14);
    this.scene.fog = new THREE.FogExp2(0x0b1018, 0.032);

    this.camera = new THREE.PerspectiveCamera(
      this.settings.fov,
      window.innerWidth / Math.max(1, window.innerHeight),
      0.08,
      120
    );

    this.audio = new AudioEngine();
    this.audio.setVolume(this.settings.masterVolume);

    this.builtMap = buildMap(this.scene, MAP_DATA);
    this.navGrid = new NavGrid(MAP_DATA);
    this.navGrid.rebuildBlocked(getActiveColliders(this.builtMap));

    this.playerController = new PlayerController(
      canvas,
      MAP_DATA.playerSpawn,
      MAP_DATA.playerSpawnYaw
    );
    this.playerController.setSettings(this.settings);

    this.weaponSystem = new WeaponSystem(this.builtMap.textures.papCamo);
    this.weaponSystem.viewmodelCamera.aspect =
      window.innerWidth / Math.max(1, window.innerHeight);
    this.weaponSystem.viewmodelCamera.updateProjectionMatrix();

    this.zombieManager = new ZombieManager(this.scene, MAP_DATA, this.navGrid);
    this.vfx = new VFXManager(this.scene);
    this.powerUpManager = new PowerUpManager(this.scene);
    this.interactables = new InteractablesManager(this.builtMap);

    // Clone trained neural bundle so live online evolution can append generations
    this.aiBundle = {
      ...TRAINED_BRAINS,
      milestones: TRAINED_BRAINS.milestones.map((m) => ({
        ...m,
        metrics: { ...m.metrics },
      })),
      history: TRAINED_BRAINS.history.map((h) => ({ ...h })),
      discoveredTactics: TRAINED_BRAINS.discoveredTactics.map((t) => ({ ...t })),
    };
    this.activeBrainMeta =
      this.aiBundle.milestones.find((m) => m.id === 'champion') ??
      this.aiBundle.milestones[this.aiBundle.milestones.length - 1];
    this.neuralNet = NeuralNet.fromJSON(this.activeBrainMeta);

    this.hud = new HUDManager(hudRoot, {
      onDeploy: (difficulty) => this.startMatch(difficulty, false),
      onDeployAI: (difficulty) => this.startMatch(difficulty, true),
      onResume: () => this.resumeGame(),
      onRestart: () => this.startMatch(this.settings.difficulty, this.aiPilotEnabled),
      onReturnTitle: () => this.returnToTitle(),
      onSettingsChange: (partial) => this.updateSettings(partial),
    });

    this.neuralOverlay = new NeuralOverlay(hudRoot, this.aiBundle, {
      onSelectBrain: (brainId) => this.selectBrain(brainId),
      onSetSimSpeed: (speed) => {
        this.aiSimSpeed = Math.max(1, Math.min(4, Math.round(speed)));
      },
      onToggleAIPilot: () => this.toggleAIPilot(),
      onEvolveGeneration: () => this.runLiveEvolutionStep(),
      onToggleAutoEvolve: () => {
        this.isAutoEvolving = !this.isAutoEvolving;
        this.autoEvolveTimer = 0;
      },
    });
    this.neuralOverlay.setVisible(false);

    window.addEventListener('resize', this.handleResize);
    window.addEventListener('keydown', this.handleGlobalKeyDown);
    canvas.addEventListener('mousedown', this.handleCanvasClick);
    this.registerDebugAPI();

    // Sync initial weapon
    if (this.playerController.state.weapons.length > 0) {
      this.weaponSystem.syncActiveWeapon(this.playerController.state.weapons[0]);
    }

    // Asynchronously load Nano Banana PBR textures & Blender 4.0.2 GLB 3D models
    loadGameAssets().then((assets) => {
      if (this.disposed) return;
      if (this.isSoftwareGl) {
        const flatten = (t?: THREE.Texture) => {
          if (t) t.anisotropy = 1;
        };
        flatten(assets.textures.concrete);
        flatten(assets.textures.brick);
        flatten(assets.textures.floor);
        flatten(assets.textures.metal);
        flatten(assets.textures.wood);
        flatten(assets.textures.crate);
        flatten(assets.textures.sandbag);
        flatten(assets.textures.papCamo);
        flatten(assets.textures.mysteryBoxWood);
        flatten(assets.textures.zombieSkin);
        flatten(assets.textures.zombieCoat);
        flatten(assets.textures.papFaceplate);
        Object.values(assets.textures.perks).forEach(flatten);
      }
      this.loadedAssets = assets;
      applyLoadedAssets(this.builtMap, assets);
      this.weaponSystem.setAssets(assets);
      this.zombieManager.setAssets(assets);
      this.interactables.setAssets(assets);
    });
  }

  public start(): void {
    this.lastTimestamp = performance.now();
    const tick = (now: number) => {
      const rawDt = (now - this.lastTimestamp) / 1000;
      this.lastTimestamp = now;
      const dt = Math.min(Math.max(rawDt, 0.0001), 0.05);

      this.fpsAccum += rawDt;
      this.fpsFrames++;
      if (this.fpsAccum >= 0.4) {
        this.fps = Math.round(this.fpsFrames / this.fpsAccum);
        this.fpsAccum = 0;
        this.fpsFrames = 0;
      }

      const u0 = performance.now();
      const substeps = this.phase === 'playing' && this.aiPilotEnabled ? this.aiSimSpeed : 1;
      for (let s = 0; s < substeps; s++) {
        this.update(dt);
        if (this.phase !== 'playing') break;
      }
      this.lastUpdateMs = performance.now() - u0;
      const r0 = performance.now();
      this.render();
      this.lastRenderMs = performance.now() - r0;
      this.animFrameId = requestAnimationFrame(tick);
    };
    this.animFrameId = requestAnimationFrame(tick);
  }

  public dispose(): void {
    this.disposed = true;
    if (this.animFrameId !== null) {
      cancelAnimationFrame(this.animFrameId);
      this.animFrameId = null;
    }
    window.removeEventListener('resize', this.handleResize);
    window.removeEventListener('keydown', this.handleGlobalKeyDown);
    this.canvas.removeEventListener('mousedown', this.handleCanvasClick);
    this.playerController.dispose();
    this.neuralOverlay.dispose();
    this.hud.dispose();
    this.audio.setAmbientEnabled(false);
    this.renderer.dispose();
  }

  private createEmptyStats(): GameStats {
    return {
      round: 1,
      kills: 0,
      headshots: 0,
      meleeKills: 0,
      shotsFired: 0,
      shotsHit: 0,
      doorsOpened: 0,
      barriersRepaired: 0,
      mysteryBoxUses: 0,
      packAPunches: 0,
      downs: 0,
      timeSurvived: 0,
      totalPoints: 500,
    };
  }

  private startMatch(difficulty: DifficultyMode, withAI = false): void {
    this.audio.unlock();
    this.settings.difficulty = difficulty;
    this.playerController.setSettings(this.settings);

    // Reset map state (doors closed, barriers fully boarded, power off)
    this.powerOn = false;
    for (const door of this.builtMap.doors) {
      door.isOpen = false;
      door.openProgress = 0;
      setDoorOpenVisual(door, 1);
    }
    for (const barrier of this.builtMap.barriers) {
      barrier.planks = barrier.maxPlanks;
      barrier.repairProgress = 0;
      syncBarrierPlanks(barrier);
    }
    this.builtMap.powerSwitch.lever.rotation.x = -0.6;

    this.navGrid.rebuildBlocked(getActiveColliders(this.builtMap));
    this.unlockedZones = this.navGrid.getReachableZones(this.builtMap.doors);

    this.playerController.reset(MAP_DATA.playerSpawn, MAP_DATA.playerSpawnYaw, difficulty);
    this.weaponSystem.reset(this.scene);
    this.weaponSystem.syncActiveWeapon(this.playerController.state.weapons[0]);

    this.zombieManager.reset(difficulty);
    this.vfx.clear();
    this.powerUpManager.reset();
    this.interactables.reset();

    this.stats = this.createEmptyStats();
    this.hitmarkerAlpha = 0;
    this.hitmarkerType = 'none';
    this.nukeFlash = 0;
    this.currentPrompt = null;
    this.wasPointerLocked = false;

    this.aiPilotEnabled = withAI;
    this.aiDecisionAccum = 0;
    this.lastAiControl = null;
    this.smoothedAiControl = null;
    this.aiPrevPx = MAP_DATA.playerSpawn.x;
    this.aiPrevPz = MAP_DATA.playerSpawn.z;
    this.aiStuckLevel = 0;
    this.aiZombieVelCache.clear();
    this.lastAiTactics = [];
    this.lastAiThought = withAI
      ? `${this.activeBrainMeta.name} deployed — scanning perimeter`
      : 'Human Control — press [TAB] for Neural Pilot';
    this.neuralNet.resetMemory();
    this.neuralOverlay.setVisible(withAI);

    this.phase = 'playing';
    this.audio.setAmbientEnabled(true);
    this.beginRound(1);

    if (withAI) {
      this.playerController.exitPointerLock();
      this.pushAnnouncement({
        title: `NEURAL PILOT: ${this.activeBrainMeta.name.toUpperCase()}`,
        subtitle: `GEN ${this.activeBrainMeta.generation} // ${getTotalParamCount().toLocaleString()} WEIGHTS — [TAB] TO TAKE OVER`,
        accent: 'cyan',
        duration: 3.5,
      });
    } else {
      // Request pointer lock cleanly (browser may allow or gracefully stay in fallback look mode)
      this.playerController.requestPointerLock();
    }
    this.pushHUDState();
  }

  private selectBrain(brainId: string): void {
    const found = this.aiBundle.milestones.find((m) => m.id === brainId);
    if (!found) return;
    this.activeBrainMeta = found;
    this.neuralNet = NeuralNet.fromJSON(found);
    this.neuralNet.resetMemory();
    this.aiDecisionAccum = 0;
    this.lastAiThought = `Loaded ${found.name} (Gen ${found.generation})`;
    this.pushAnnouncement({
      title: `BRAIN LOADED: ${found.name.toUpperCase()}`,
      subtitle: `GEN ${found.generation} — FITNESS ${Math.round(found.fitness).toLocaleString()}`,
      accent: 'cyan',
      duration: 2.5,
    });
    this.pushHUDState();
  }

  private toggleAIPilot(): void {
    if (this.phase !== 'playing') return;
    this.aiPilotEnabled = !this.aiPilotEnabled;
    this.neuralOverlay.setVisible(true);
    if (this.aiPilotEnabled) {
      this.playerController.exitPointerLock();
      this.neuralNet.resetMemory();
      this.aiDecisionAccum = 0;
      this.lastAiControl = null;
      this.smoothedAiControl = null;
      this.aiPrevPx = this.playerController.state.position.x;
      this.aiPrevPz = this.playerController.state.position.z;
      this.aiStuckLevel = 0;
      this.aiZombieVelCache.clear();
      this.lastAiThought = `${this.activeBrainMeta.name} assuming control`;
      this.pushAnnouncement({
        title: 'NEURAL PILOT ENGAGED',
        subtitle: `${this.activeBrainMeta.name.toUpperCase()} IN CONTROL`,
        accent: 'cyan',
        duration: 2.2,
      });
    } else {
      this.aiSimSpeed = 1;
      this.lastAiControl = null;
      this.smoothedAiControl = null;
      this.lastAiTactics = [];
      this.lastAiThought = 'Human Takeover — press [TAB] to return to AI';
      this.pushAnnouncement({
        title: 'MANUAL CONTROL ENGAGED',
        subtitle: 'PRESS [TAB] TO HAND BACK TO NEURAL AI',
        accent: 'gold',
        duration: 2.2,
      });
    }
    this.pushHUDState();
  }

  private runLiveEvolutionStep(): void {
    const parent = this.neuralNet.clone();
    const candidates: NeuralNet[] = [parent];
    // Generate 7 diverse mutated/crossed offspring around the active brain
    const champMeta =
      this.aiBundle.milestones.find((m) => m.id === 'champion') ?? this.activeBrainMeta;
    const champNet = NeuralNet.fromJSON(champMeta);

    for (let i = 0; i < 7; i++) {
      const base = i < 4 ? parent : NeuralNet.crossover(parent, champNet);
      const sigma = i % 3 === 0 ? 0.08 : i % 3 === 1 ? 0.14 : 0.05;
      const rate = i % 2 === 0 ? 0.18 : 0.30;
      candidates.push(base.mutate(sigma, rate));
    }

    const seedA = this.liveSeedCounter++;
    const seedB = this.liveSeedCounter++;
    let bestNet = parent;
    let bestFit = -Infinity;
    let bestMetrics = this.activeBrainMeta.metrics;
    let sumFit = 0;
    let sumKills = 0;

    for (const net of candidates) {
      const m1 = evaluateBrain(net, { seed: seedA, maxSeconds: 110, maxRounds: 5 });
      const m2 = evaluateBrain(net, { seed: seedB, maxSeconds: 110, maxRounds: 5 });
      const avgFit = (m1.fitness + m2.fitness) * 0.5;
      sumFit += avgFit;
      sumKills += (m1.kills + m2.kills) * 0.5;
      if (avgFit > bestFit) {
        bestFit = avgFit;
        bestNet = net;
        bestMetrics = m1.fitness >= m2.fitness ? m1 : m2;
      }
    }

    this.liveGenCount++;
    const nextGen =
      (this.aiBundle.history[this.aiBundle.history.length - 1]?.generation ??
        this.aiBundle.totalGenerations) + 1;
    const avgFitAll = sumFit / candidates.length;
    const avgKillsAll = sumKills / candidates.length;

    this.aiBundle.totalGenerations = nextGen;
    this.aiBundle.totalEpisodesSimulated += candidates.length * 2;
    this.aiBundle.history.push({
      generation: nextGen,
      bestFitness: Math.round(bestFit),
      avgFitness: Math.round(avgFitAll),
      bestRound: bestMetrics.roundReached,
      avgKills: Number(avgKillsAll.toFixed(1)),
      bestKills: bestMetrics.kills,
      bestHeadshotRate: Number(bestMetrics.headshotRate.toFixed(3)),
      bestKitingScore: Number(bestMetrics.kitingScore.toFixed(3)),
      bestDoorsOpened: bestMetrics.doorsOpened,
      bestPerksBought: bestMetrics.perksBought,
      bestMeleeKills: bestMetrics.meleeKills,
    });

    const newId = `live_gen_${nextGen}`;
    const newJson = bestNet.toJSON({
      id: newId,
      name: `Live Gen ${nextGen}`,
      generation: nextGen,
      fitness: Math.round(bestFit),
      summary: `Online tournament winner (${candidates.length} candidates, R${bestMetrics.roundReached}, ${bestMetrics.kills} kills, ${Math.round(bestMetrics.headshotRate * 100)}% HS).`,
      metrics: bestMetrics,
    });

    // Keep base milestones + up to 4 most recent live evolved brains
    const baseMilestones = this.aiBundle.milestones.filter((m) => !m.id.startsWith('live_gen_'));
    const liveMilestones = this.aiBundle.milestones
      .filter((m) => m.id.startsWith('live_gen_'))
      .slice(-3);
    this.aiBundle.milestones = [...baseMilestones, ...liveMilestones, newJson];

    this.activeBrainMeta = newJson;
    this.neuralNet = NeuralNet.fromJSON(newJson);
    this.neuralNet.resetMemory();
    this.neuralOverlay.updateBundle(this.aiBundle);

    this.lastAiThought = `Live Gen ${nextGen} evolved — Fit ${Math.round(bestFit).toLocaleString()} (R${bestMetrics.roundReached}, ${bestMetrics.kills} kills)`;
    this.pushAnnouncement({
      title: `LIVE GEN ${nextGen} EVOLVED`,
      subtitle: `FIT ${Math.round(bestFit).toLocaleString()} • R${bestMetrics.roundReached} • ${bestMetrics.kills} KILLS • ${Math.round(bestMetrics.headshotRate * 100)}% HS`,
      accent: 'green',
      duration: 2.8,
    });
    this.pushHUDState();
  }

  private buildSensorSnapshot(): SensorWorldSnapshot {
    const p = this.playerController.state;
    const activeWeapon = p.weapons[p.activeWeaponIndex] ?? createWeaponInstance('m1911');
    const magSize = getWeaponMagSize(activeWeapon);
    const maxReserve = getWeaponMaxReserve(activeWeapon);

    const interactables: SensorWorldSnapshot['interactables'] = [];

    // Doors connecting an unlocked zone to a locked zone
    let doorMask = 0;
    for (let dIdx = 0; dIdx < this.builtMap.doors.length; dIdx++) {
      const door = this.builtMap.doors[dIdx];
      if (door.isOpen) {
        doorMask |= 1 << dIdx;
        continue;
      }
      const [zA, zB] = door.def.connects;
      const aOpen = this.unlockedZones.has(zA);
      const bOpen = this.unlockedZones.has(zB);
      if (aOpen !== bOpen) {
        interactables.push({
          x: door.def.x,
          z: door.def.z,
          cost: door.def.cost,
          priority: !this.powerOn ? 0.85 : 0.55,
          canUseNow: true,
          zone: aOpen ? zA : zB,
          doorIndex: dIdx,
        });
      }
    }

    // Power Switch
    if (!this.powerOn && this.unlockedZones.has(MAP_DATA.powerSwitch.zone)) {
      interactables.push({
        x: MAP_DATA.powerSwitch.x,
        z: MAP_DATA.powerSwitch.z,
        cost: 0,
        priority: 1.0,
        canUseNow: true,
        zone: MAP_DATA.powerSwitch.zone,
      });
    }

    // Perk-a-Cola Machines
    for (const pm of MAP_DATA.perkMachines) {
      if (!this.unlockedZones.has(pm.zone)) continue;
      if (p.perks.has(pm.id)) continue;
      const spec = PERKS[pm.id];
      if (spec.requiresPower && !this.powerOn) continue;
      if (pm.id === 'quick_revive' && p.quickReviveUses >= (spec.maxUsesSolo ?? 3)) continue;
      const prio = pm.id === 'juggernog' ? 0.96 : pm.id === 'speed_cola' ? 0.82 : pm.id === 'double_tap' ? 0.80 : 0.68;
      interactables.push({
        x: pm.x,
        z: pm.z,
        cost: spec.cost,
        priority: prio,
        canUseNow: true,
        zone: pm.zone,
      });
    }

    // Pack-a-Punch
    if (this.powerOn && this.unlockedZones.has(MAP_DATA.packAPunch.zone)) {
      const canPap =
        this.interactables.packAPunch.state === 'ready' ||
        (this.interactables.packAPunch.state === 'idle' && !activeWeapon.upgraded);
      if (canPap) {
        interactables.push({
          x: MAP_DATA.packAPunch.x,
          z: MAP_DATA.packAPunch.z,
          cost: this.interactables.packAPunch.state === 'ready' ? 0 : MAP_DATA.packAPunch.cost,
          priority: this.interactables.packAPunch.state === 'ready' ? 0.99 : 0.95,
          canUseNow: true,
          zone: MAP_DATA.packAPunch.zone,
        });
      }
    }

    // Wall-Buys
    for (const wb of MAP_DATA.wallBuys) {
      if (!this.unlockedZones.has(wb.zone)) continue;
      const owned = p.weapons.find((w) => w.id === wb.weaponId);
      const cost = owned ? (owned.upgraded ? 4500 : Math.floor(wb.cost / 2)) : wb.cost;
      const lowAmmo = owned ? owned.reserveAmmo < getWeaponMaxReserve(owned) * 0.45 : true;
      if (!owned || lowAmmo) {
        interactables.push({
          x: wb.x,
          z: wb.z,
          cost,
          priority: owned ? 0.55 : p.weapons.length < 2 ? 0.78 : 0.45,
          canUseNow: true,
          zone: wb.zone,
        });
      }
    }

    // Active Mystery Box
    const boxPos = this.interactables.getActiveMysteryBoxPosition();
    if (boxPos) {
      const boxZone = getZoneAt(boxPos.x, boxPos.z);
      if (this.unlockedZones.has(boxZone)) {
        const boxReady = this.interactables.mysteryBox.state === 'ready';
        const boxIdle = this.interactables.mysteryBox.state === 'idle';
        if (boxReady || boxIdle) {
          interactables.push({
            x: boxPos.x,
            z: boxPos.z,
            cost: boxReady ? 0 : this.powerUpManager.isActive('fire_sale') ? 10 : 950,
            priority: boxReady ? 0.99 : 0.72,
            canUseNow: true,
            zone: boxZone,
          });
        }
      }
    }

    // Damaged Barriers
    for (const b of this.builtMap.barriers) {
      if (!this.unlockedZones.has(b.def.zone)) continue;
      if (b.planks < b.maxPlanks) {
        interactables.push({
          x: b.def.insidePos.x,
          z: b.def.insidePos.z,
          cost: 0,
          priority: 0.2,
          canUseNow: true,
          zone: b.def.zone,
        });
      }
    }

    // Check if alternate weapon slot has usable ammo
    let altWeaponHasAmmo = false;
    for (let i = 0; i < p.weapons.length; i++) {
      if (i !== p.activeWeaponIndex && p.weapons[i].ammoInMag + p.weapons[i].reserveAmmo > 0) {
        altWeaponHasAmmo = true;
        break;
      }
    }

    // Compute per-zombie actual horizontal velocities over 20 Hz ticks
    const activeIds = new Set<number>();
    const zSnaps: SensorWorldSnapshot['zombies'] = [];
    for (const z of this.zombieManager.zombies) {
      const alive = z.state !== 'dying' && !z.countedDead;
      if (!alive) continue;
      activeIds.add(z.id);
      const prev = this.aiZombieVelCache.get(z.id);
      let zvx = 0;
      let zvz = 0;
      if (prev) {
        zvx = (z.position.x - prev.x) / AI_DECISION_DT;
        zvz = (z.position.z - prev.z) / AI_DECISION_DT;
        prev.x = z.position.x;
        prev.z = z.position.z;
        prev.vx = zvx;
        prev.vz = zvz;
      } else {
        this.aiZombieVelCache.set(z.id, { x: z.position.x, z: z.position.z, vx: 0, vz: 0 });
      }
      const headY =
        z.kind === 'hellhound'
          ? z.position.y + 0.72
          : z.kind === 'crawler'
            ? z.position.y + 0.44
            : z.kind === 'brute'
              ? z.position.y + 2.08
              : z.position.y + 1.64;
      zSnaps.push({
        x: z.position.x,
        y: z.position.y,
        z: z.position.z,
        vx: zvx,
        vz: zvz,
        speed: z.speed,
        headY,
        bodyRadius: z.bodyRadius,
        alive: true,
        isCrawler: z.kind === 'crawler',
        isHellhound: z.kind === 'hellhound',
      });
    }
    for (const id of this.aiZombieVelCache.keys()) {
      if (!activeIds.has(id)) this.aiZombieVelCache.delete(id);
    }

    return {
      playerX: p.position.x,
      playerY: p.position.y,
      playerZ: p.position.z,
      playerVx: p.velocity.x,
      playerVz: p.velocity.z,
      playerYaw: p.yaw,
      playerPitch: p.pitch,
      stuckLevel: this.aiStuckLevel,
      doorMask,
      hp: p.hp,
      maxHp: p.maxHp,
      stamina: p.stamina,
      maxStamina: p.maxStamina,
      points: p.points,
      magAmmo: activeWeapon.ammoInMag,
      magSize,
      reserveAmmo: activeWeapon.reserveAmmo,
      maxReserve,
      isReloading: this.weaponSystem.isReloading,
      grenades: p.grenades,
      maxGrenades: p.maxGrenades,
      hasJuggernog: p.perks.has('juggernog'),
      powerOn: this.powerOn,
      activeWeaponId: activeWeapon.id,
      activeWeaponUpgraded: activeWeapon.upgraded,
      altWeaponHasAmmo,
      unlockedZones: this.unlockedZones,
      ownedPerks: p.perks,
      weapons: p.weapons.map((w) => ({ id: w.id, upgraded: w.upgraded })),
      zombies: zSnaps,
      interactables,
      powerUps: this.powerUpManager.drops.map((d) => ({
        x: d.position.x,
        z: d.position.z,
        type: d.type,
      })),
      promptAffordable: Boolean(this.currentPrompt && this.currentPrompt.canAfford),
    };
  }

  private handleGlobalKeyDown = (e: KeyboardEvent): void => {
    if (e.code === 'Tab' && this.phase === 'playing') {
      e.preventDefault();
      this.toggleAIPilot();
    }
  };

  private beginRound(round: number): void {
    this.stats.round = round;
    const isDog = isHellhoundRoundNumber(round);
    this.playerController.state.barrierRepairPointsThisRound = 0;

    if (round > 1) {
      this.playerController.state.grenades = Math.min(
        this.playerController.state.maxGrenades,
        this.playerController.state.grenades + 2
      );
    }

    this.powerUpManager.onNewRound();
    this.zombieManager.startRound(round, this.unlockedZones, this.builtMap.barriers);
    this.roundTransitionFlash = 1.0;
    this.audio.playRoundChange(isDog);

    if (isDog) {
      this.pushAnnouncement({
        title: 'FETCH ME THEIR SOULS!',
        subtitle: `ROUND ${round} — HELLHOUND SWARM`,
        accent: 'blood',
        duration: 4.0,
      });
    } else {
      this.pushAnnouncement({
        title: `ROUND ${round}`,
        subtitle: round === 1 ? 'SURVIVE THE DEAD SECTOR' : 'THE HORDE GROWS STRONGER',
        accent: 'blood',
        duration: 3.0,
      });
    }
  }

  private pauseGame(): void {
    if (this.phase !== 'playing') return;
    this.phase = 'paused';
    this.playerController.exitPointerLock();
    this.pushHUDState();
  }

  private resumeGame(): void {
    if (this.phase !== 'paused') return;
    this.phase = 'playing';
    this.audio.unlock();
    if (!this.aiPilotEnabled) {
      this.playerController.requestPointerLock();
    }
    this.pushHUDState();
  }

  private returnToTitle(): void {
    this.phase = 'title';
    this.aiPilotEnabled = false;
    this.aiSimSpeed = 1;
    this.isAutoEvolving = false;
    this.neuralOverlay.setVisible(false);
    this.playerController.exitPointerLock();
    this.audio.setAmbientEnabled(false);
    this.pushHUDState();
  }

  private updateSettings(partial: Partial<GameSettings>): void {
    this.settings = { ...this.settings, ...partial };
    this.playerController.setSettings(this.settings);
    this.audio.setVolume(this.settings.masterVolume);
  }

  private pushAnnouncement(ev: AnnouncementEvent): void {
    this.hud.pushAnnouncement(ev);
  }

  private handleCanvasClick = (): void => {
    if (this.phase === 'playing' && !this.aiPilotEnabled) {
      this.audio.unlock();
      if (!this.playerController.pointerLocked) {
        this.playerController.requestPointerLock();
      }
    }
  };

  private handleResize = (): void => {
    const w = window.innerWidth;
    const h = Math.max(1, window.innerHeight);
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.weaponSystem.viewmodelCamera.aspect = w / h;
    this.weaponSystem.viewmodelCamera.updateProjectionMatrix();
  };

  private update(dt: number): void {
    this.elapsedTime += dt;

    // Smooth door opening animations regardless of title/playing
    for (const door of this.builtMap.doors) {
      setDoorOpenVisual(door, dt);
    }

    // Environment atmosphere & dynamic lights (top-3 pooled lights follow active camera)
    updateMapEnvironment(
      this.builtMap,
      this.powerOn,
      this.phase === 'playing' && this.zombieManager.isHellhoundRound,
      this.elapsedTime,
      dt,
      this.camera.position
    );

    // Fog tint shift during Hellhound rounds
    if (this.scene.fog instanceof THREE.FogExp2) {
      const targetFogColor =
        this.phase === 'playing' && this.zombieManager.isHellhoundRound
          ? new THREE.Color(0x220a0a)
          : this.powerOn
            ? new THREE.Color(0x0c141d)
            : new THREE.Color(0x090d14);
      this.scene.fog.color.lerp(targetFogColor, Math.min(1, dt * 2.5));
      const targetDensity =
        this.phase === 'playing' && this.zombieManager.isHellhoundRound
          ? 0.044
          : this.powerOn
            ? 0.022
            : 0.031;
      this.scene.fog.density += (targetDensity - this.scene.fog.density) * Math.min(1, dt * 2);
      if (this.scene.background instanceof THREE.Color) {
        this.scene.background.copy(this.scene.fog.color);
      }
    }

    if (this.phase === 'title') {
      // Atmospheric slow orbiting showcase camera through Courtyard
      const angle = this.elapsedTime * 0.16;
      const radius = 8.5;
      this.camera.position.set(
        Math.sin(angle) * radius,
        2.6 + Math.sin(this.elapsedTime * 0.35) * 0.25,
        12 + Math.cos(angle) * 6.5
      );
      this.camera.lookAt(0, 1.4, 8.5);
      this.vfx.update(dt);
      this.pushHUDState();
      return;
    }

    if (this.phase === 'paused' || this.phase === 'gameover') {
      this.vfx.update(dt);
      this.pushHUDState();
      return;
    }

    // === PLAYING PHASE ===
    this.stats.timeSurvived += dt;
    this.roundTransitionFlash = Math.max(0, this.roundTransitionFlash - dt * 0.7);
    this.nukeFlash = Math.max(0, this.nukeFlash - dt * 1.4);
    this.hitmarkerAlpha = Math.max(0, this.hitmarkerAlpha - dt * 4.5);
    if (this.hitmarkerAlpha <= 0) {
      this.hitmarkerType = 'none';
    }

    // Detect pointer-lock exit via browser ESC when user previously had pointer lock
    if (this.wasPointerLocked && !this.playerController.pointerLocked) {
      this.wasPointerLocked = false;
      this.pauseGame();
      this.pushHUDState();
      return;
    }
    this.wasPointerLocked = this.playerController.pointerLocked;

    const colliders = getActiveColliders(this.builtMap);

    // Live Neural Network Pilot inference locked at 20 Hz (dt = 0.05s matching env_cuda.py)
    // with smooth inter-tick continuous camera & movement interpolation
    let aiControl: AIControlOutput | undefined;
    if (this.aiPilotEnabled) {
      if (this.isAutoEvolving) {
        this.autoEvolveTimer += dt;
        if (this.autoEvolveTimer >= 6.0) {
          this.autoEvolveTimer = 0;
          this.runLiveEvolutionStep();
        }
      }

      this.aiDecisionAccum += dt;
      if (!this.lastAiControl || this.aiDecisionAccum >= AI_DECISION_DT) {
        const hadPrev = this.lastAiControl !== null;
        this.aiDecisionAccum =
          this.aiDecisionAccum >= AI_DECISION_DT
            ? Math.min(this.aiDecisionAccum - AI_DECISION_DT, AI_DECISION_DT)
            : 0;

        // Update exact 20 Hz stuck detector matching env_cuda.py & HeadlessSim.ts
        const ps = this.playerController.state;
        if (hadPrev && this.lastAiControl) {
          const disp = Math.hypot(ps.position.x - this.aiPrevPx, ps.position.z - this.aiPrevPz);
          const cmdMag = Math.hypot(this.lastAiControl.moveForward, this.lastAiControl.moveStrafe);
          if (cmdMag > 0.25 && disp / AI_DECISION_DT < 0.8) {
            this.aiStuckLevel = Math.min(1.0, this.aiStuckLevel + AI_DECISION_DT * 1.2);
          } else {
            this.aiStuckLevel = Math.max(0.0, this.aiStuckLevel - AI_DECISION_DT * 2.5);
          }
        }
        this.aiPrevPx = ps.position.x;
        this.aiPrevPz = ps.position.z;

        const snap = this.buildSensorSnapshot();
        extractSensors(snap, colliders, this.sensorBuf);
        const outputs = this.neuralNet.forward(this.sensorBuf);
        this.lastAiControl = decodeOutputsToControl(outputs);
        const detected = detectActiveTactics(snap, this.sensorBuf, this.lastAiControl);
        this.lastAiTactics = detected.tactics;
        this.lastAiThought = detected.thought;
      }

      // Smooth continuous camera/movement interpolation between 20 Hz ticks (crisp discrete triggers)
      if (this.lastAiControl) {
        if (!this.smoothedAiControl) {
          this.smoothedAiControl = { ...this.lastAiControl };
        } else {
          const blend = 1 - Math.exp(-34 * dt);
          this.smoothedAiControl.moveForward +=
            (this.lastAiControl.moveForward - this.smoothedAiControl.moveForward) * blend;
          this.smoothedAiControl.moveStrafe +=
            (this.lastAiControl.moveStrafe - this.smoothedAiControl.moveStrafe) * blend;
          this.smoothedAiControl.turnYawRate +=
            (this.lastAiControl.turnYawRate - this.smoothedAiControl.turnYawRate) * blend;
          this.smoothedAiControl.aimPitchRate +=
            (this.lastAiControl.aimPitchRate - this.smoothedAiControl.aimPitchRate) * blend;
          this.smoothedAiControl.sprint = this.lastAiControl.sprint;
          this.smoothedAiControl.fire = this.lastAiControl.fire;
          this.smoothedAiControl.ads = this.lastAiControl.ads;
          this.smoothedAiControl.reload = this.lastAiControl.reload;
          this.smoothedAiControl.knife = this.lastAiControl.knife;
          this.smoothedAiControl.interact = this.lastAiControl.interact;
          this.smoothedAiControl.grenade = this.lastAiControl.grenade;
          this.smoothedAiControl.switchWeapon = this.lastAiControl.switchWeapon;
        }
        aiControl = this.smoothedAiControl;
      }
    }

    const input = this.playerController.update(dt, colliders, true, aiControl);

    if (input.wantsPause) {
      this.pauseGame();
      this.pushHUDState();
      return;
    }
    if (input.wantsToggleMinimap) {
      this.settings.showMinimap = !this.settings.showMinimap;
    }

    const player = this.playerController.state;
    player.currentZone = getZoneAt(player.position.x, player.position.z);

    // Quick Revive solo self-revive countdown
    if (player.isDowned) {
      player.reviveTimer += dt;
      if (player.reviveTimer >= REVIVE_DURATION) {
        player.isDowned = false;
        player.reviveTimer = 0;
        player.hp = player.maxHp;
        player.hurtFlash = 0;
        this.zombieManager.knockbackNear(player.position, 7.5, 16);
        this.vfx.spawnExplosion(player.position.clone().add(new THREE.Vector3(0, 0.8, 0)), 5.0, 0x38bdf8);
        this.audio.playPowerUp('max_ammo');
        this.pushAnnouncement({
          title: 'REVIVED!',
          subtitle: 'QUICK REVIVE EXPENDED',
          accent: 'cyan',
          duration: 2.5,
        });
      }
    }

    // Active weapon & camera ADS FOV
    const activeWeapon = player.weapons[player.activeWeaponIndex];
    const activeSpec = activeWeapon ? WEAPONS[activeWeapon.id] : WEAPONS.m1911;
    this.playerController.applyCameraTransform(
      this.camera,
      this.settings.fov,
      activeSpec.adsFov,
      dt
    );

    // Weapon switching
    if (player.weapons.length > 1) {
      let desiredSlot: number | null = null;
      if (input.switchSlot !== null && input.switchSlot < player.weapons.length) {
        desiredSlot = input.switchSlot;
      } else if (input.scrollDir !== 0) {
        desiredSlot =
          (player.activeWeaponIndex + (input.scrollDir > 0 ? 1 : -1) + player.weapons.length) %
          player.weapons.length;
      }
      if (desiredSlot !== null && desiredSlot !== player.activeWeaponIndex) {
        player.activeWeaponIndex = desiredSlot;
        this.weaponSystem.cancelReload();
        this.weaponSystem.syncActiveWeapon(player.weapons[desiredSlot]);
      }
    }

    // Speed ratio for weapon bob & spread
    const horizSpeed = Math.hypot(player.velocity.x, player.velocity.z);
    const moveSpeedRatio = Math.min(1.5, horizSpeed / 5.5);

    // Reloading
    if (input.wantsReload && activeWeapon) {
      const started = this.weaponSystem.startReload(
        activeWeapon,
        player.perks.has('speed_cola')
      );
      if (started) {
        this.audio.playReload('start');
      }
    }

    // Melee Knife
    if (input.wantsKnife && !player.isDowned) {
      if (this.weaponSystem.tryKnife(player)) {
        this.audio.playKnifeSwing();
      }
    }

    // Frag Grenade cooking & throwing
    if (!player.isDowned) {
      if (input.wantsGrenadeHold && player.grenades > 0 && !player.cookingGrenade) {
        player.cookingGrenade = true;
        player.grenadeCookTime = 0;
      }
      if (player.cookingGrenade) {
        player.grenadeCookTime += dt;
        const eye = this.playerController.getEyePosition();
        const fwd = this.playerController.getForwardDirection();
        if (input.grenadeReleased || player.grenadeCookTime >= GRENADE_FUSE_MAX) {
          player.cookingGrenade = false;
          const remaining = Math.max(0.05, GRENADE_FUSE_MAX - player.grenadeCookTime);
          player.grenadeCookTime = 0;
          player.grenades = Math.max(0, player.grenades - 1);
          this.weaponSystem.throwGrenade(eye, fwd, remaining, this.scene);
        }
      }
    } else {
      player.cookingGrenade = false;
      player.grenadeCookTime = 0;
    }

    // Firing
    if (activeWeapon && (input.wantsFire || input.fireJustPressed)) {
      const fireAttempt = this.weaponSystem.tryFire(
        player,
        this.camera,
        input.wantsFire,
        input.fireJustPressed,
        player.perks.has('double_tap')
      );
      if (fireAttempt.dryFire) {
        this.audio.playDryFire();
        if (activeWeapon.reserveAmmo > 0 && !this.weaponSystem.isReloading) {
          if (this.weaponSystem.startReload(activeWeapon, player.perks.has('speed_cola'))) {
            this.audio.playReload('start');
          }
        }
      } else if (fireAttempt.fired && fireAttempt.event) {
        this.handleWeaponFire(fireAttempt.event, colliders);
        this.playerController.applyRecoil(fireAttempt.recoilPitch, fireAttempt.recoilYaw);
      }
    }

    // Update WeaponSystem (reload completion, grenade physics & detonations)
    const wsResult = this.weaponSystem.update(dt, player, moveSpeedRatio, this.scene, colliders);
    if (wsResult.reloadFinished) {
      this.audio.playReload('end');
    }

    // Knife impact check at slash apex
    if (this.weaponSystem.consumeKnifeImpact()) {
      const eye = this.playerController.getEyePosition();
      const fwd = this.playerController.getForwardDirection();
      const meleeRes = this.zombieManager.meleeCheck(
        eye,
        fwd,
        KNIFE_RANGE,
        KNIFE_DAMAGE,
        this.powerUpManager.isActive('insta_kill'),
        this.powerUpManager.isActive('double_points')
      );
      if (meleeRes && meleeRes.hit) {
        this.audio.playKnifeHit();
        this.processDamageResult(meleeRes, true, meleeRes.zombie.position.clone().add(new THREE.Vector3(0, 1.2, 0)));
      }
    }

    // Grenade detonations
    for (const det of wsResult.detonations) {
      this.audio.playExplosion();
      this.vfx.spawnExplosion(det.position, det.radius, 0xff7722);
      const results = this.zombieManager.damageZombiesInRadius(
        det.position,
        det.radius,
        det.damage,
        this.powerUpManager.isActive('insta_kill'),
        this.powerUpManager.isActive('double_points'),
        true,
        9.5
      );
      for (const r of results) {
        this.processDamageResult(r, false, r.zombie.position.clone().add(new THREE.Vector3(0, 1.0, 0)));
      }
      // Self-damage check if player stood right on grenade
      const distPlayer = det.position.distanceTo(player.position);
      if (distPlayer < det.radius * 0.7) {
        const selfDmg = Math.round((1 - distPlayer / (det.radius * 0.7)) * 45);
        if (selfDmg > 0) {
          this.applyPlayerHit(selfDmg, det.position);
        }
      }
    }

    // Update Interactables (Doors, Barriers, Wall-Buys, Perks, Mystery Box, Power, PaP)
    this.currentPrompt = this.interactables.update(
      dt,
      {
        player,
        builtMap: this.builtMap,
        mapDef: MAP_DATA,
        powerOn: this.powerOn,
        unlockedZones: this.unlockedZones,
        fireSaleActive: this.powerUpManager.isActive('fire_sale'),
        doublePointsActive: this.powerUpManager.isActive('double_points'),
        audio: this.audio,
        vfx: this.vfx,
        onDoorOpened: (door: DoorRuntime) => {
          this.navGrid.rebuildBlocked(getActiveColliders(this.builtMap));
          this.unlockedZones = this.navGrid.getReachableZones(this.builtMap.doors);
          this.pushAnnouncement({
            title: `${door.def.name.toUpperCase()} OPENED`,
            subtitle: 'NEW SECTOR UNLOCKED',
            accent: 'gold',
            duration: 2.5,
          });
        },
        onPowerActivated: () => {
          this.powerOn = true;
        },
        onWeaponChanged: () => {
          this.weaponSystem.cancelReload();
          const cur = player.weapons[player.activeWeaponIndex];
          if (cur) {
            this.weaponSystem.syncActiveWeapon(cur);
          }
        },
        onPointsPopup: (amount, label, negative) => {
          this.hud.pushPointEvent(amount, label, negative);
        },
        onAnnounce: (ev) => this.pushAnnouncement(ev),
        onStatIncrement: (stat) => {
          this.stats[stat]++;
        },
      },
      input.wantsInteract,
      input.interactHeld
    );

    // Update Zombies
    const zUpdate = this.zombieManager.update(
      dt,
      player.position,
      player.isDowned,
      this.unlockedZones,
      this.builtMap.barriers,
      colliders,
      this.audio
    );

    for (const hit of zUpdate.playerHits) {
      this.applyPlayerHit(hit.damage, hit.from);
    }

    if (zUpdate.barrierTornPositions.length > 0) {
      for (const b of this.builtMap.barriers) {
        syncBarrierPlanks(b);
      }
      for (const pos of zUpdate.barrierTornPositions) {
        this.vfx.spawnWoodSplinters(pos);
      }
    }

    for (const hPos of zUpdate.hellhoundSpawnPositions) {
      this.vfx.spawnHellhoundLightning(hPos);
    }

    if (zUpdate.lastHellhoundDeathPos) {
      this.powerUpManager.maybeDrop(zUpdate.lastHellhoundDeathPos, 'max_ammo', false);
    }

    if (zUpdate.roundCompleted) {
      this.pushAnnouncement({
        title: `ROUND ${this.zombieManager.round} SURVIVED`,
        subtitle: 'PREPARE FOR NEXT WAVE',
        accent: 'gold',
        duration: 3.0,
      });
    }

    if (zUpdate.nextRoundReady) {
      this.beginRound(this.zombieManager.round + 1);
    }

    // Update Power-Ups
    this.powerUpManager.update(
      dt,
      player.position,
      {
        onMaxAmmo: () => {
          for (const w of player.weapons) {
            w.ammoInMag = getWeaponMagSize(w);
            w.reserveAmmo = getWeaponMaxReserve(w);
          }
          player.grenades = player.maxGrenades;
          this.weaponSystem.cancelReload();
        },
        onNuke: () => {
          this.nukeFlash = 1.0;
          const res = this.zombieManager.killAllForNuke(
            this.powerUpManager.isActive('double_points')
          );
          this.stats.kills += res.count;
          for (const p of res.positions) {
            this.vfx.spawnExplosion(p.clone().add(new THREE.Vector3(0, 1, 0)), 2.2, 0xffaa44);
          }
        },
        onCarpenter: () => {
          for (const b of this.builtMap.barriers) {
            b.planks = b.maxPlanks;
            syncBarrierPlanks(b);
          }
        },
        onFireSaleStart: () => {
          this.interactables.setFireSale(true);
        },
        onFireSaleEnd: () => {
          this.interactables.setFireSale(false);
        },
        onAnnounce: (ev) => this.pushAnnouncement(ev),
        onAwardPoints: (pts, label) => {
          const gained = this.playerController.awardPoints(
            pts,
            this.powerUpManager.isActive('double_points')
          );
          this.stats.totalPoints = player.totalPointsEarned;
          this.hud.pushPointEvent(gained, label, false);
        },
      },
      this.audio
    );

    // Update VFX
    this.vfx.update(dt);

    // Sync total points stat & push HUD
    this.stats.totalPoints = player.totalPointsEarned;
    this.pushHUDState();
  }

  private handleWeaponFire(
    ev: NonNullable<ReturnType<WeaponSystem['tryFire']>['event']>,
    colliders: ReturnType<typeof getActiveColliders>
  ): void {
    const instaKill = this.powerUpManager.isActive('insta_kill');
    const doublePoints = this.powerUpManager.isActive('double_points');
    const player = this.playerController.state;

    this.audio.playGunshot(ev.spec.weaponClass, ev.weapon.upgraded);
    this.stats.shotsFired++;

    const flashColor = ev.isWonderRay
      ? ev.weapon.upgraded
        ? 0xff2266
        : 0x33ff66
      : ev.isThundergun
        ? 0x88eeff
        : ev.weapon.upgraded
          ? 0x38bdf8
          : 0xffb347;
    this.vfx.spawnMuzzleFlash(ev.muzzleWorldPos, flashColor);

    // 1. Thundergun Cone Blast
    if (ev.isThundergun) {
      const dir = ev.directions[0];
      this.vfx.spawnThundergunWave(ev.muzzleWorldPos, dir);
      const results = this.zombieManager.damageZombiesInCone(
        ev.origin,
        dir,
        ev.range,
        0.42,
        ev.damage,
        instaKill,
        doublePoints,
        ev.knockbackForce || 18
      );
      if (results.length > 0) {
        this.stats.shotsHit++;
      }
      for (const r of results) {
        this.processDamageResult(r, false, r.zombie.position.clone().add(new THREE.Vector3(0, 1.1, 0)));
      }
      return;
    }

    // 2. Ray Gun / Pack-a-Punched Explosive Plasma (Mustang & Sally)
    if (ev.splash && (ev.isWonderRay || ev.weapon.upgraded)) {
      let anyHit = false;
      for (const dir of ev.directions) {
        const rayRes = this.zombieManager.damageZombieByRay(
          ev.origin,
          dir,
          ev.range,
          ev.damage,
          ev.spec.headshotMultiplier,
          1,
          instaKill,
          doublePoints,
          colliders
        );
        const impact =
          rayRes.hitPoint ??
          ev.origin.clone().addScaledVector(dir, Math.min(ev.range, 40));

        this.vfx.spawnRayBolt(ev.muzzleWorldPos, impact, ev.weapon.upgraded);
        this.vfx.spawnExplosion(
          impact,
          ev.splash.radius,
          ev.weapon.upgraded ? 0xff2266 : 0x22ff66
        );
        this.audio.playExplosion();

        for (const r of rayRes.results) {
          anyHit = true;
          this.processDamageResult(r, false, impact);
        }

        const splashResults = this.zombieManager.damageZombiesInRadius(
          impact,
          ev.splash.radius,
          ev.splash.damage,
          instaKill,
          doublePoints,
          true,
          5.5
        );
        for (const sr of splashResults) {
          anyHit = true;
          this.processDamageResult(sr, false, sr.zombie.position.clone().add(new THREE.Vector3(0, 0.9, 0)));
        }

        // Mild point-blank self-splash risk (classic Ray Gun feel!)
        const selfDist = impact.distanceTo(player.position);
        if (selfDist < 2.2) {
          const selfDmg = Math.round((1 - selfDist / 2.2) * 24);
          if (selfDmg > 2) {
            this.applyPlayerHit(selfDmg, impact);
          }
        }
      }
      if (anyHit) this.stats.shotsHit++;
      return;
    }

    // 3. Ballistic Weapons (Bullets & Shotgun Pellets)
    let anyPelletHit = false;
    const tracerColor = ev.weapon.upgraded ? 0x38bdf8 : 0xffdf85;

    for (const dir of ev.directions) {
      const rayRes = this.zombieManager.damageZombieByRay(
        ev.origin,
        dir,
        ev.range,
        ev.damage,
        ev.spec.headshotMultiplier,
        ev.penetration,
        instaKill,
        doublePoints,
        colliders
      );

      const endPoint =
        rayRes.hitPoint ?? ev.origin.clone().addScaledVector(dir, Math.min(ev.range, 55));

      this.vfx.spawnTracer(ev.muzzleWorldPos, endPoint, tracerColor);

      if (rayRes.results.length > 0) {
        anyPelletHit = true;
        for (const r of rayRes.results) {
          const hitPos = r.zombie.position
            .clone()
            .add(new THREE.Vector3(0, r.isHeadshot ? r.zombie.bodyHeight * 0.88 : r.zombie.bodyHeight * 0.55, 0));
          this.processDamageResult(r, false, hitPos);
        }
      } else if (rayRes.hitWorld && rayRes.hitPoint) {
        this.vfx.spawnSparks(rayRes.hitPoint, 4);
      }
    }

    if (anyPelletHit) {
      this.stats.shotsHit++;
    }
  }

  private processDamageResult(
    res: ZombieDamageResult,
    isMelee: boolean,
    impactPos: THREE.Vector3
  ): void {
    if (!res.hit) return;

    const player = this.playerController.state;
    this.vfx.spawnBloodBurst(impactPos, res.isHeadshot, res.isHeadshot ? 14 : 6);
    this.audio.playHitmarker(res.isHeadshot, res.killed);

    // Hitmarker priority: headshot > kill > normal
    if (res.isHeadshot) {
      this.hitmarkerType = 'headshot';
      this.hitmarkerAlpha = 1.0;
    } else if (res.killed && this.hitmarkerType !== 'headshot') {
      this.hitmarkerType = 'kill';
      this.hitmarkerAlpha = 1.0;
    } else if (this.hitmarkerType === 'none') {
      this.hitmarkerType = 'normal';
      this.hitmarkerAlpha = 0.85;
    }

    // Credit points (pointsAwarded from ZombieManager ALREADY includes doublePoints multiplier!)
    if (res.pointsAwarded > 0) {
      player.points += res.pointsAwarded;
      player.totalPointsEarned += res.pointsAwarded;
      const label = res.killed
        ? isMelee
          ? 'MELEE'
          : res.isHeadshot
            ? 'HEADSHOT'
            : res.zombie.kind === 'brute'
              ? 'BRUTE KILL'
              : undefined
        : undefined;
      this.hud.pushPointEvent(res.pointsAwarded, label, false);
    }

    if (res.killed) {
      this.stats.kills++;
      if (res.isHeadshot) this.stats.headshots++;
      if (isMelee) this.stats.meleeKills++;

      const anyDamagedBarriers = this.builtMap.barriers.some((b) => b.planks < b.maxPlanks);
      const dropPos = res.zombie.position.clone();
      if (res.zombie.kind === 'brute') {
        // Armored Brutes guarantee a bonus power-up drop!
        this.powerUpManager.maybeDrop(dropPos, undefined, anyDamagedBarriers);
        this.powerUpManager.maybeDrop(dropPos, 'max_ammo', anyDamagedBarriers);
      } else {
        this.powerUpManager.maybeDrop(dropPos, undefined, anyDamagedBarriers);
      }
    }
  }

  private applyPlayerHit(amount: number, fromPos: THREE.Vector3): void {
    const res = this.playerController.takeDamage(
      amount,
      fromPos,
      this.settings.difficulty
    );
    if (!res.hitApplied) return;
    this.audio.playPlayerHurt();

    if (res.downed) {
      this.stats.downs++;
      if (res.gameOver) {
        this.phase = 'gameover';
        this.playerController.exitPointerLock();
        this.audio.setAmbientEnabled(false);
        this.audio.playGameOver();
        this.pushHUDState();
      } else {
        this.pushAnnouncement({
          title: 'DOWNED — QUICK REVIVE ACTIVE',
          subtitle: 'HOLD ON! REVIVING...',
          accent: 'cyan',
          duration: 3.5,
        });
      }
    }
  }

  private render(): void {
    this.renderer.clear();
    this.renderer.render(this.scene, this.camera);
    if (this.phase === 'playing' || this.phase === 'paused') {
      this.weaponSystem.renderViewmodel(this.renderer);
    }
  }

  private pushHUDState(): void {
    const player = this.playerController.state;
    const activeWeapon = player.weapons[player.activeWeaponIndex] ?? createWeaponInstance('m1911');
    const magSize = getWeaponMagSize(activeWeapon);

    const hudState: HUDState = {
      phase: this.phase,
      round: this.zombieManager.round,
      isHellhoundRound: this.zombieManager.isHellhoundRound,
      roundTransitionFlash: this.roundTransitionFlash,
      zombiesRemaining: this.zombieManager.getRemainingInRound(),
      hp: Math.max(0, Math.round(player.hp)),
      maxHp: player.maxHp,
      staminaRatio: player.maxStamina > 0 ? player.stamina / player.maxStamina : 1,
      hurtFlash: player.hurtFlash,
      damageDirection: player.damageDirection,
      isDowned: player.isDowned,
      reviveProgress: player.isDowned ? Math.min(1, player.reviveTimer / REVIVE_DURATION) : 0,
      points: player.points,
      perks: Array.from(player.perks),
      weaponName: getWeaponDisplayName(activeWeapon),
      weaponUpgraded: activeWeapon.upgraded,
      weaponId: activeWeapon.id,
      ammoInMag: activeWeapon.ammoInMag,
      magSize,
      reserveAmmo: activeWeapon.reserveAmmo,
      isReloading: this.weaponSystem.isReloading,
      reloadProgress: this.weaponSystem.reloadProgress,
      weaponSlots: player.weapons.map((w, idx) => ({
        name: getWeaponDisplayName(w),
        upgraded: w.upgraded,
        active: idx === player.activeWeaponIndex,
      })),
      grenades: player.grenades,
      cookingGrenade: player.cookingGrenade,
      grenadeCookRatio: player.cookingGrenade
        ? Math.min(1, player.grenadeCookTime / GRENADE_FUSE_MAX)
        : 0,
      crosshairSpread: this.weaponSystem.crosshairSpread,
      isAds: player.isAds,
      hitmarkerType: this.hitmarkerType,
      hitmarkerAlpha: this.hitmarkerAlpha,
      prompt: this.currentPrompt,
      activePowerUps: this.powerUpManager.getActiveList(),
      zoneName: getZoneDisplayName(player.currentZone),
      powerOn: this.powerOn,
      pointerLocked: this.playerController.pointerLocked || this.aiPilotEnabled,
      stats: { ...this.stats },
      settings: { ...this.settings },
      minimap: {
        playerX: player.position.x,
        playerZ: player.position.z,
        playerYaw: player.yaw,
        unlockedZones: Array.from(this.unlockedZones),
        zombies: this.zombieManager.zombies
          .filter((z) => z.state !== 'dying')
          .map((z) => ({ x: z.position.x, z: z.position.z, kind: z.kind })),
        mysteryBoxPos: this.interactables.getActiveMysteryBoxPosition(),
        powerPos: { x: MAP_DATA.powerSwitch.x, z: MAP_DATA.powerSwitch.z },
        powerOn: this.powerOn,
        papPos: { x: MAP_DATA.packAPunch.x, z: MAP_DATA.packAPunch.z },
        doors: this.builtMap.doors.map((d) => ({
          x: d.def.x,
          z: d.def.z,
          isOpen: d.isOpen,
        })),
      },
      nukeFlash: this.nukeFlash,
      fps: this.fps,
    };

    this.hud.update(hudState);

    if (this.phase === 'playing' || this.phase === 'paused' || this.phase === 'gameover') {
      this.neuralOverlay.update(
        {
          enabled: this.aiPilotEnabled,
          brainName: this.activeBrainMeta.name,
          brainId: this.activeBrainMeta.id,
          generation: this.activeBrainMeta.generation,
          paramCount: getTotalParamCount(),
          simSpeed: this.aiSimSpeed,
          liveGenCount: this.liveGenCount,
          isLiveEvolving: this.isAutoEvolving,
          activations: this.neuralNet.lastActivations,
          activeTactics: this.lastAiTactics,
          control: this.lastAiControl,
          thoughtSummary: this.lastAiThought,
        },
        this.neuralNet.getLayerWeights()
      );
    }
  }

  private registerDebugAPI(): void {
    window.__ZOMBIES__ = {
      getState: () => {
        const p = this.playerController.state;
        return {
          phase: this.phase,
          round: this.zombieManager.round,
          hp: Math.round(p.hp),
          maxHp: p.maxHp,
          points: p.points,
          zone: p.currentZone,
          position: {
            x: Number(p.position.x.toFixed(2)),
            y: Number(p.position.y.toFixed(2)),
            z: Number(p.position.z.toFixed(2)),
          },
          yaw: Number(p.yaw.toFixed(3)),
          pitch: Number(p.pitch.toFixed(3)),
          powerOn: this.powerOn,
          zombiesAlive: this.zombieManager.getAliveCount(),
          zombiesRemaining: this.zombieManager.getRemainingInRound(),
          weapons: p.weapons.map((w) => ({
            id: w.id,
            upgraded: w.upgraded,
            mag: w.ammoInMag,
            reserve: w.reserveAmmo,
          })),
          perks: Array.from(p.perks),
          unlockedZones: Array.from(this.unlockedZones),
          promptLabel: this.currentPrompt ? this.currentPrompt.label : null,
          fps: this.fps,
          aiPilot: this.aiPilotEnabled,
          brainId: this.activeBrainMeta.id,
          brainGen: this.activeBrainMeta.generation,
          activeTactics: [...this.lastAiTactics],
          aiThought: this.lastAiThought,
          assetsLoaded: {
            ready: Boolean(this.loadedAssets?.ready),
            textures: this.loadedAssets
              ? Object.entries(this.loadedAssets.textures).filter(
                  ([k, v]) => k !== 'perks' && Boolean(v)
                ).length
              : 0,
            perks: this.loadedAssets
              ? Object.values(this.loadedAssets.textures.perks).filter(Boolean).length
              : 0,
            props: this.loadedAssets
              ? Object.values(this.loadedAssets.props).filter(Boolean).length
              : 0,
            weapons: this.loadedAssets
              ? Object.values(this.loadedAssets.weapons).filter(Boolean).length
              : 0,
          },
        };
      },
      deploy: (difficulty = 'classic') => this.startMatch(difficulty, false),
      deployAI: (brainId?: string, difficulty = 'classic') => {
        if (brainId) this.selectBrain(brainId);
        this.startMatch(difficulty, true);
      },
      setBrain: (brainId: string) => this.selectBrain(brainId),
      setAIPilot: (enabled: boolean) => {
        if (this.aiPilotEnabled !== enabled) this.toggleAIPilot();
      },
      setSimSpeed: (speed: number) => {
        this.aiSimSpeed = Math.max(1, Math.min(4, Math.round(speed)));
      },
      evolveLive: () => this.runLiveEvolutionStep(),
      setLabOpen: (open: boolean) => this.neuralOverlay.setLabOpen(open),
      grantPoints: (amount: number) => {
        this.playerController.state.points += amount;
        this.playerController.state.totalPointsEarned += Math.max(0, amount);
        this.hud.pushPointEvent(amount, 'DEBUG', amount < 0);
      },
      teleport: (x: number, z: number, yaw?: number) => {
        this.playerController.state.position.set(x, 0, z);
        this.playerController.state.velocity.set(0, 0, 0);
        if (yaw !== undefined) {
          this.playerController.state.yaw = yaw;
        }
      },
      setPower: (on: boolean) => {
        this.powerOn = on;
        this.builtMap.powerSwitch.lever.rotation.x = on ? 0.65 : -0.6;
      },
      giveWeapon: (id: WeaponId, upgraded = false) => {
        const inst = createWeaponInstance(id, upgraded);
        const p = this.playerController.state;
        if (p.weapons.length < 2) {
          p.weapons.push(inst);
          p.activeWeaponIndex = p.weapons.length - 1;
        } else {
          p.weapons[p.activeWeaponIndex] = inst;
        }
        this.weaponSystem.cancelReload();
        this.weaponSystem.syncActiveWeapon(inst);
      },
      jumpToRound: (round: number) => {
        this.zombieManager.killAllForNuke(false);
        this.beginRound(round);
      },
      spawnPowerUp: (type: PowerUpType) => {
        const p = this.playerController.state;
        const fwd = this.playerController.getForwardDirection();
        const dropPos = p.position.clone().addScaledVector(fwd, 2.8);
        dropPos.y = 0;
        this.powerUpManager.maybeDrop(dropPos, type, true);
      },
      triggerGameOver: () => {
        this.playerController.state.perks.delete('quick_revive');
        this.playerController.state.hp = 1;
        this.applyPlayerHit(999, this.playerController.state.position.clone().add(new THREE.Vector3(0, 0, -2)));
      },
      setPaused: (paused: boolean) => {
        if (paused) this.pauseGame();
        else this.resumeGame();
      },
      stepSim: (seconds: number) => {
        const steps = Math.max(1, Math.ceil(seconds / 0.05));
        const dt = seconds / steps;
        for (let i = 0; i < steps; i++) {
          this.update(dt);
        }
        this.render();
      },
    };
  }
}
