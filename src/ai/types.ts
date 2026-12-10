import type { PerkId, PowerUpType, WeaponId, ZoneId } from '../types';

export const NN_INPUT_SIZE = 32;
export const NN_RECURRENT_SIZE = 8;
export const NN_HIDDEN1_SIZE = 32;
export const NN_HIDDEN2_SIZE = 24;
export const NN_OUTPUT_SIZE = 12;

export const INPUT_LABELS: readonly string[] = [
  // Self vitals & weapon (0..7)
  'HP Ratio',
  'Has Jugg',
  'Stamina',
  'Mag Ratio',
  'Reserve',
  'Reloading',
  'Grenades',
  'Points Log',
  // Threat radar (8..15)
  'Near Z Dist',
  'Near Z Sin',
  'Near Z Cos',
  'Head Align',
  'Close Z (4m)',
  'Mid Z (9m)',
  'Threat Vec X',
  'Threat Vec Z',
  // 8-ray egocentric Lidar (16..23)
  'Lidar Fwd',
  'Lidar F-R',
  'Lidar Right',
  'Lidar B-R',
  'Lidar Back',
  'Lidar B-L',
  'Lidar Left',
  'Lidar F-L',
  // World tactical opportunities (24..31)
  'Obj Dist',
  'Obj Sin',
  'Obj Cos',
  'Can Afford',
  'Obj Priority',
  'Drop Dist',
  'Drop Sin',
  'Drop Cos',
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
  inputSize: number;
  recurrentSize: number;
  hidden1Size: number;
  hidden2Size: number;
  outputSize: number;
  /** Flattened weights & biases packed sequentially: W1, b1, W2, b2, W3, b3 */
  params: number[];
  fitness: number;
  summary: string;
  metrics: AgentRunMetrics;
}

export interface NeuralActivations {
  inputs: Float32Array;
  recurrent: Float32Array;
  hidden1: Float32Array;
  hidden2: Float32Array;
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
  playerYaw: number;
  playerPitch: number;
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
  unlockedZones: Set<ZoneId>;
  ownedPerks: Set<PerkId>;
  weapons: Array<{ id: WeaponId; upgraded: boolean }>;
  zombies: Array<{
    x: number;
    y: number;
    z: number;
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
