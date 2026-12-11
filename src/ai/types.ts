import type { PerkId, PowerUpType, SquadRoleId, WeaponId, ZoneId } from '../types';

export const AI_DECISION_DT = 0.05; // 20 Hz locked between browser & CUDA sim

export const NN_INPUT_SIZE = 168;
export const NN_ENCODER_SIZE = 256;
export const NN_GRU_HIDDEN_SIZE = 256;
export const NN_TARMAC_HEADS = 4;
export const NN_TARMAC_DIM = 16;
export const NN_TARMAC_TOTAL_DIM = NN_TARMAC_HEADS * NN_TARMAC_DIM; // 64
export const NN_HEAD_HIDDEN_SIZE = 128;
export const NN_OUTPUT_SIZE = 16;

// Legacy alias kept for overlay/display ergonomics (number of GRU memory neurons)
export const NN_RECURRENT_SIZE = NN_GRU_HIDDEN_SIZE;

export const INPUT_LABELS: readonly string[] = [
  // Bank 0: Self vitals, armor, stance, resources & kinesthetics (0..19)
  'HP Ratio',
  'Armor Ratio',
  'Hit Grace',
  'Stamina',
  'Mag Ratio',
  'Reserve',
  'Reloading',
  'Grenades',
  'Monkey Bombs',
  'Points Log',
  'Vel Right',
  'Vel Fwd',
  'Pitch',
  'Stuck',
  'Is Sliding',
  'Is Crouching',
  'Is Grounded',
  'Slide Ready',
  'Has Jugg',
  'Has PhD',
  // Bank 1: Top-3 nearest living zombies x 8 features (20..43)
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
  // Bank 2: 12-ray height-aware egocentric Wall Lidar every 30 deg (44..55)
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
  // Bank 3: 360-deg 12-sector Zombie-Gap / Threat-Density Radar every 30 deg (56..67)
  'ZGap 0°',
  'ZGap 30°',
  'ZGap 60°',
  'ZGap 90°',
  'ZGap 120°',
  'ZGap 150°',
  'ZGap 180°',
  'ZGap 210°',
  'ZGap 240°',
  'ZGap 270°',
  'ZGap 300°',
  'ZGap 330°',
  // Bank 4: Combat, loadout & world state (68..79)
  'Head Align',
  'Close Z (4m)',
  'Mid Z (9m)',
  'Power On',
  'Wpn Power',
  'PaP Tier',
  'Alt Wpn Pwr',
  'Perks Ratio',
  'Boss Active',
  'Monkey Live',
  'Round Norm',
  'Claim Ready',
  // Bank 5: Exact [F] Prompt-In-Front-Of-Me (80..91)
  'Has Prompt',
  'Prompt Afford',
  'Prompt Cost',
  'Prompt Door',
  'Prompt Pwr/Rel',
  'Prompt Perk',
  'Prompt PaP',
  'Prompt Armor',
  'Prompt Ammo',
  'Prompt Wall',
  'Prompt Rev/Trp',
  'Prompt Delta',
  // Bank 6: Unbiased Bunker GPS, door state & raw proximity beacons (92..111)
  'Map X',
  'Map Z',
  'Heading Sin',
  'Heading Cos',
  'Door 0 Open',
  'Door 1 Open',
  'Door 2 Open',
  'Door 3 Open',
  'Door 4 Open',
  'Door 5 Open',
  'Drop Dist',
  'Drop Right',
  'Drop Fwd',
  'Door Dist',
  'Door Right',
  'Door Fwd',
  'Stn Dist',
  'Stn Right',
  'Stn Fwd',
  'Height Y',
  // Bank 7: Self Squad Role/Status (112..119) + 3 Teammates x 10 Shared Tactical Sensors (120..149)
  'Role Alpha',
  'Role Bravo',
  'Role Charlie',
  'Role Delta',
  'Field Charge',
  'Field Active',
  'Is Downed',
  'Own Zone',
  'Mate1 Dist',
  'Mate1 Right',
  'Mate1 Fwd',
  'Mate1 HP/Dn',
  'Mate1 Pts',
  'Mate1 FldChg',
  'Mate1 FldAct',
  'Mate1 Reload',
  'Mate1 Threat',
  'Mate1 Bleed',
  'Mate2 Dist',
  'Mate2 Right',
  'Mate2 Fwd',
  'Mate2 HP/Dn',
  'Mate2 Pts',
  'Mate2 FldChg',
  'Mate2 FldAct',
  'Mate2 Reload',
  'Mate2 Threat',
  'Mate2 Bleed',
  'Mate3 Dist',
  'Mate3 Right',
  'Mate3 Fwd',
  'Mate3 HP/Dn',
  'Mate3 Pts',
  'Mate3 FldChg',
  'Mate3 FldAct',
  'Mate3 Reload',
  'Mate3 Threat',
  'Mate3 Bleed',
  // Bank 8: Mission Objective, All 3 Containment Relays, Boss Phase/HP & Hazards (150..167)
  'Mission Stage',
  'Obj Dist',
  'Obj Right',
  'Obj Fwd',
  'Relay1 State',
  'Relay1 Prog',
  'Relay1 Dist',
  'Relay2 State',
  'Relay2 Prog',
  'Relay2 Dist',
  'Relay3 State',
  'Relay3 Prog',
  'Relay3 Dist',
  'Boss Phase',
  'Boss HP',
  'In Hazard',
  'Shockwave',
  'Trap Ready',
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
  'Jump',
  'Crouch/Slide',
  'Monkey Bomb',
  'Field Upg',
];

export interface NeuralNetJSON {
  id: string;
  name: string;
  generation: number;
  architecture: 'gru_v3' | 'gru_v4';
  inputSize: number;
  encoderSize: number;
  gruHiddenSize: number;
  tarmacHeads?: number;
  tarmacDim?: number;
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
  /** Averaged 4-head TarMAC attention weights from this operator onto [Alpha, Bravo, Charlie, Delta] */
  squadAttn: Float32Array;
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
  jump: boolean;
  crouchSlide: boolean;
  monkeyBomb: boolean;
  fieldUpgrade: boolean;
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
  | 'weapon_upgrade'
  | 'tactical_slide'
  | 'vent_escape'
  | 'monkey_decoy'
  | 'armor_breakthrough'
  | 'squad_revive'
  | 'field_upgrade_clutch'
  | 'relay_override'
  | 'boss_hazard_dodge';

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

export type SensorPromptKind =
  | 'none'
  | 'door'
  | 'power'
  | 'perk'
  | 'pap'
  | 'armor_bench'
  | 'ammo_refill'
  | 'wallbuy_gun'
  | 'mysterybox'
  | 'relay'
  | 'corridor_trap'
  | 'revive';

export interface SensorActivePrompt {
  kind: SensorPromptKind;
  canAfford: boolean;
  cost: number;
  /** Weapon power delta (candidate - current) for wall-buys / ready mystery box claims, or +0.5 for empty slot */
  weaponDelta: number;
  label?: string;
}

export interface SquadTeammateSensor {
  x: number;
  z: number;
  hpRatio: number;
  isDowned: boolean;
  points?: number;
  fieldCharge?: number; // 0..1
  fieldActive?: boolean;
  isReloading?: boolean;
  threatPressure?: number; // 0..1 (zombies within 5m / 6)
  bleedoutRatio?: number; // 0..1 (bleedoutTimer / 30 when downed, else 0)
}

export interface RelaySensorState {
  /** 0=locked, 1=ready, 2=charging, 3=done */
  state: number;
  /** 0..1 charge progress */
  progress: number;
  x: number;
  z: number;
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
  armor: number;
  maxArmor: number;
  hitGraceActive: boolean;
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
  monkeyBombs: number;
  maxMonkeyBombs: number;
  isSliding: boolean;
  isCrouching: boolean;
  isGrounded: boolean;
  slideReady: boolean;
  hasJuggernog: boolean;
  hasPhdSlider: boolean;
  powerOn: boolean;
  round: number;
  bossActive: boolean;
  monkeyActive: boolean;
  claimReady: boolean;
  activeWeaponId: WeaponId;
  activeWeaponUpgraded: boolean;
  activeWeaponPapTier: number;
  altWeaponHasAmmo: boolean;
  altWeaponId?: WeaponId;
  altWeaponPapTier?: number;
  unlockedZones: Set<ZoneId>;
  ownedPerks: Set<PerkId>;
  weapons: Array<{ id: WeaponId; upgraded: boolean; papTier?: number }>;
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
    isBoss?: boolean;
  }>;
  /** Unbiased closed doors bordering an unlocked/current zone (pure geometry, no priority!) */
  borderDoors: Array<{
    x: number;
    z: number;
    cost: number;
    doorIndex: number;
  }>;
  /** Unbiased available upgrade stations in unlocked/current zones (pure geometry, no priority!) */
  availableStations: Array<{
    x: number;
    z: number;
    cost: number;
    kind: SensorPromptKind;
  }>;
  /** Exact [F] interactable currently in reach & facing (matches Interactables.ts 1:1) */
  activePrompt: SensorActivePrompt;
  powerUps: Array<{
    x: number;
    z: number;
    type: PowerUpType;
  }>;
  // Optional v4 4-AI Squad, Shared Relays & Raid Boss hazard fields (zero-defaulted cleanly in Solo mode!)
  squadRole?: SquadRoleId;
  fieldUpgradeCharge?: number; // 0..1
  fieldUpgradeActive?: boolean;
  isDowned?: boolean;
  ownZoneIndex?: number; // 0..5
  teammates?: SquadTeammateSensor[];
  missionStage?: number; // 0, 1/3, 2/3, 1.0
  missionTarget?: { x: number; z: number } | null;
  relays?: RelaySensorState[];
  bossPhaseNorm?: number; // 0..1
  bossHpRatio?: number; // 0..1
  inHazardZone?: number; // 0..1
  shockwaveIncoming?: number; // 0..1
  corridorTrapReady?: number; // 0..1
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
  gameMode?: 'solo' | 'solo_ai' | 'squad_ai' | 'coop_3ai';
  isSquadMode?: boolean;
  isTacCam?: boolean;
  activeOpIndex?: number;
  squadAttnMatrix?: Float32Array[];
  operatorRoles?: Array<{
    callsign: string;
    color: string;
    isDowned: boolean;
    fieldActive: boolean;
    isHuman: boolean;
  }>;
}
