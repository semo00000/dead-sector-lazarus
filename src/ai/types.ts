import type { PerkId, PowerUpType, WeaponId, ZoneId } from '../types';

export const AI_DECISION_DT = 0.05; // 20 Hz locked between browser & CUDA sim

export const NN_INPUT_SIZE = 64;
export const NN_ENCODER_SIZE = 128;
export const NN_GRU_HIDDEN_SIZE = 128;
export const NN_HEAD_HIDDEN_SIZE = 64;
export const NN_OUTPUT_SIZE = 12;

// Legacy alias kept for overlay/display ergonomics (number of GRU memory neurons)
export const NN_RECURRENT_SIZE = NN_GRU_HIDDEN_SIZE;

export const INPUT_LABELS: readonly string[] = [
  // Bank 0: Self vitals, resources & kinesthetics (0..11)
  'HP Ratio',
  'Has Jugg',
  'Stamina',
  'Mag Ratio',
  'Reserve',
  'Reloading',
  'Grenades',
  'Points Log',
  'Vel Right',
  'Vel Fwd',
  'Pitch',
  'Stuck',
  // Bank 1: Top-3 nearest zombies x 8 features (12..35)
  'Z1 Dist',
  'Z1 Right',
  'Z1 Fwd',
  'Z1 YawErr',
  'Z1 PitErr',
  'Z1 LOS',
  'Z1 Speed',
  'Z1 Closing',
  'Z2 Dist',
  'Z2 Right',
  'Z2 Fwd',
  'Z2 YawErr',
  'Z2 PitErr',
  'Z2 LOS',
  'Z2 Speed',
  'Z2 Closing',
  'Z3 Dist',
  'Z3 Right',
  'Z3 Fwd',
  'Z3 YawErr',
  'Z3 PitErr',
  'Z3 LOS',
  'Z3 Speed',
  'Z3 Closing',
  // Bank 2: Horde context & combat state (36..43)
  'Head Align',
  'Close Z (4m)',
  'Mid Z (9m)',
  'Threat Vec X',
  'Threat Vec Z',
  'Power On',
  'Wpn Quality',
  'Alt Wpn Rdy',
  // Bank 3: 12-ray egocentric Lidar every 30 deg (44..55)
  'Lidar 0°',
  'Lidar 30°',
  'Lidar 60°',
  'Lidar 90°',
  'Lidar 120°',
  'Lidar 150°',
  'Lidar 180°',
  'Lidar 210°',
  'Lidar 240°',
  'Lidar 270°',
  'Lidar 300°',
  'Lidar 330°',
  // Bank 4: Path-routed tactical objective & nearest drop (56..63)
  'Obj PathDist',
  'Obj WP Right',
  'Obj WP Fwd',
  'Can Afford',
  'Obj Priority',
  'Drop Dist',
  'Drop Right',
  'Drop Fwd',
];

export const OUTPUT_LABELS: readonly string[] = [
  'Forward',
  'Strafe',
  'Turn Yaw',
  'Aim Pitch',
  'Sprint',
  'Fire',
  'ADS',
  'Reload',
  'Knife',
  'Interact',
  'Grenade',
  'Switch Wpn',
];

export interface NeuralNetJSON {
  id: string;
  name: string;
  generation: number;
  architecture: 'gru_v2';
  inputSize: number;
  encoderSize: number;
  gruHiddenSize: number;
  headHiddenSize: number;
  outputSize: number;
  /** Compact IEEE-754 Float16 little-endian base64 buffer containing all weights + obs norm stats */
  weightsF16B64: string;
  fitness: number;
  summary: string;
  metrics: AgentRunMetrics;
}

export interface NeuralActivations {
  inputs: Float32Array;
  encoder: Float32Array;
  gruHidden: Float32Array;
  headHidden: Float32Array;
  outputs: Float32Array;
}

export interface AIControlOutput {
  moveForward: number; // -1..1
  moveStrafe: number; // -1..1
  turnYawRate: number; // rad/s
  aimPitchRate: number; // rad/s
  sprint: boolean;
  fire: boolean;
  ads: boolean;
  reload: boolean;
  knife: boolean;
  interact: boolean;
  grenade: boolean;
  switchWeapon: boolean;
}

export type DiscoveredTacticId =
  | 'horde_kiting'
  | 'headshot_precision'
  | 'knife_economy'
  | 'wall_avoidance'
  | 'safe_reload'
  | 'sector_expansion'
  | 'power_perk_rush'
  | 'crowd_grenade'
  | 'powerup_intercept'
  | 'weapon_upgrade';

export interface DiscoveredTacticRecord {
  id: DiscoveredTacticId;
  name: string;
  discoveredAtGen: number;
  description: string;
  metricValue: string;
}

export interface AgentRunMetrics {
  roundReached: number;
  kills: number;
  headshots: number;
  headshotRate: number;
  meleeKills: number;
  shotsFired: number;
  shotsHit: number;
  accuracy: number;
  totalPoints: number;
  doorsOpened: number;
  powerActivated: boolean;
  perksBought: number;
  weaponsBought: number;
  packAPunches: number;
  barriersRepaired: number;
  grenadeKills: number;
  powerUpsCollected: number;
  survivalSeconds: number;
  /** 0..1 score measuring orbital/kiting movement around zombie center of mass */
  kitingScore: number;
  /** 0..1 score measuring clean movement without wall-jamming */
  navigationScore: number;
  /** 0..1 score measuring reloading at safe distance vs point-blank */
  safeReloadScore: number;
  fitness: number;
}

export interface GenerationLogEntry {
  generation: number;
  bestFitness: number;
  avgFitness: number;
  bestRound: number;
  avgKills: number;
  bestKills: number;
  bestHeadshotRate: number;
  bestKitingScore: number;
  bestDoorsOpened: number;
  bestPerksBought: number;
  bestMeleeKills: number;
}

export interface TrainedBrainBundle {
  trainedAt: string;
  totalGenerations: number;
  populationSize: number;
  totalEpisodesSimulated: number;
  paramCount: number;
  milestones: NeuralNetJSON[];
  history: GenerationLogEntry[];
  discoveredTactics: DiscoveredTacticRecord[];
}

export interface SensorWorldSnapshot {
  playerX: number;
  playerY: number;
  playerZ: number;
  playerVx: number;
  playerVz: number;
  playerYaw: number;
  playerPitch: number;
  stuckLevel: number;
  doorMask: number;
  hp: number;
  maxHp: number;
  stamina: number;
  maxStamina: number;
  points: number;
  magAmmo: number;
  magSize: number;
  reserveAmmo: number;
  maxReserve: number;
  isReloading: boolean;
  grenades: number;
  maxGrenades: number;
  hasJuggernog: boolean;
  powerOn: boolean;
  activeWeaponId: WeaponId;
  activeWeaponUpgraded: boolean;
  altWeaponHasAmmo: boolean;
  unlockedZones: Set<ZoneId>;
  ownedPerks: Set<PerkId>;
  weapons: Array<{ id: WeaponId; upgraded: boolean }>;
  zombies: Array<{
    x: number;
    y: number;
    z: number;
    vx: number;
    vz: number;
    speed: number;
    headY: number;
    bodyRadius: number;
    alive: boolean;
    isCrawler: boolean;
    isHellhound: boolean;
  }>;
  interactables: Array<{
    x: number;
    z: number;
    cost: number;
    priority: number; // 0..1 tactical value
    canUseNow: boolean;
    zone?: ZoneId;
    doorIndex?: number; // 0..3 if this interactable is a blast door
  }>;
  powerUps: Array<{
    x: number;
    z: number;
    type: PowerUpType;
  }>;
  promptAffordable: boolean;
}

export interface LiveAITelemetry {
  enabled: boolean;
  brainName: string;
  brainId: string;
  generation: number;
  paramCount: number;
  simSpeed: number;
  liveGenCount: number;
  isLiveEvolving: boolean;
  activations: NeuralActivations | null;
  activeTactics: DiscoveredTacticId[];
  control: AIControlOutput | null;
  thoughtSummary: string;
}
