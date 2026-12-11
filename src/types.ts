import type * as THREE from 'three';

// ============================================================================
// Core Enums & Identifiers
// ============================================================================

export type GamePhase = 'title' | 'playing' | 'paused' | 'gameover';
export type DifficultyMode = 'classic' | 'hardcore';
export type GameMode = 'solo' | 'solo_ai' | 'squad_ai' | 'coop_3ai';
export type SquadRoleId = 'alpha' | 'bravo' | 'charlie' | 'delta';
export type FieldUpgradeId = 'aether_shroud' | 'healing_aura' | 'frenzied_guard' | 'energy_mine';
export type ZoneId =
  | 'courtyard'
  | 'armory'
  | 'corridor'
  | 'generator'
  | 'reactor_yard'
  | 'containment_lab';

export type WeaponId =
  | 'm1911'
  | 'm14'
  | 'olympia'
  | 'mp40'
  | 'stakeout'
  | 'ak74u'
  | 'stg44'
  | 'rpk'
  | 'galil'
  | 'l96a1'
  | 'ppsh41'
  | 'mg42'
  | 'raygun'
  | 'raygun_mk2'
  | 'thundergun'
  | 'wunderwaffe';

export type WeaponClass =
  | 'pistol'
  | 'rifle'
  | 'smg'
  | 'shotgun'
  | 'lmg'
  | 'sniper'
  | 'wonder_ray'
  | 'wonder_ray_burst'
  | 'wonder_thunder'
  | 'wonder_waffle';

export type AmmoModId =
  | 'none'
  | 'dead_wire'
  | 'cryofreeze'
  | 'napalm_burst'
  | 'shatter_blast';

export type PerkId =
  | 'quick_revive'
  | 'juggernog'
  | 'speed_cola'
  | 'double_tap'
  | 'stamin_up'
  | 'phd_slider'
  | 'deadshot'
  | 'mule_kick';

export type PowerUpType =
  | 'max_ammo'
  | 'insta_kill'
  | 'double_points'
  | 'nuke'
  | 'carpenter'
  | 'fire_sale';

export type ZombieKind =
  | 'walker'
  | 'runner'
  | 'sprinter'
  | 'crawler'
  | 'hellhound'
  | 'brute'
  | 'panzer_soldat'
  | 'tesla_abomination'
  | 'lazarus_warden';

export type ZombieAIState =
  | 'spawning'
  | 'approaching_barrier'
  | 'tearing_barrier'
  | 'vaulting_barrier'
  | 'chasing'
  | 'attacking'
  | 'boss_special'
  | 'dying';

// ============================================================================
// Weapons, Ammo Mods & Perks
// ============================================================================

export interface WeaponSpec {
  id: WeaponId;
  name: string;
  papName: string;
  weaponClass: WeaponClass;
  fireMode: 'semi' | 'auto' | 'burst';
  burstCount?: number;
  damage: number;
  papDamage: number;
  headshotMultiplier: number;
  rpm: number; // rounds per minute
  papRpm: number;
  magSize: number;
  papMagSize: number;
  maxReserve: number;
  papMaxReserve: number;
  reloadTime: number; // seconds
  pellets: number; // >1 for shotguns
  penetration: number; // max zombies pierced per bullet
  papPenetration: number;
  hipSpread: number; // radians
  adsSpread: number; // radians
  adsFov: number; // degrees
  recoilPitch: number; // radians per shot
  recoilYaw: number; // max radians jitter
  moveSpeedMult: number;
  range: number; // meters
  splashRadius?: number; // meters (Ray Gun, Mustang & Sally)
  papSplashRadius?: number;
  splashDamage?: number;
  papSplashDamage?: number;
  knockbackForce?: number; // Thundergun / Shotguns
  chainTargets?: number; // Wunderwaffe DG-2 lightning chains
  papChainTargets?: number;
  inMysteryBox: boolean;
  boxWeight: number;
  wallCost?: number;
  colorAccent: number; // hex for viewmodel styling
}

export interface WeaponInstance {
  id: WeaponId;
  upgraded: boolean; // true whenever papTier >= 1
  papTier: 0 | 1 | 2 | 3;
  ammoMod: AmmoModId;
  ammoInMag: number;
  reserveAmmo: number;
}

export interface AmmoModSpec {
  id: Exclude<AmmoModId, 'none'>;
  name: string;
  shortLabel: string;
  description: string;
  cost: number;
  cooldown: number; // seconds between procs
  colorHex: string;
  colorNum: number;
}

export interface PerkSpec {
  id: PerkId;
  name: string;
  shortLabel: string;
  description: string;
  cost: number;
  requiresPower: boolean;
  colorHex: string;
  emissiveColor: number;
  maxUsesSolo?: number;
}

// ============================================================================
// Map Geometry, Collisions & Interactables
// ============================================================================

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

export interface AABB {
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
  minZ: number;
  maxZ: number;
  tag?: string;
  doorId?: string;
  blocksBullets?: boolean;
}

export interface WallDef {
  id: string;
  x: number;
  y: number;
  z: number;
  w: number;
  h: number;
  d: number;
  material:
    | 'concrete'
    | 'brick'
    | 'metal'
    | 'wood'
    | 'pillar'
    | 'trim'
    | 'crate'
    | 'sandbag'
    | 'lab_tile'
    | 'asphalt';
  zone: ZoneId;
  blocksBullets?: boolean;
}

export interface DoorDef {
  id: string;
  name: string;
  x: number;
  y: number;
  z: number;
  w: number;
  h: number;
  d: number;
  cost: number;
  connects: [ZoneId, ZoneId];
  orientation: 'x' | 'z'; // axis the door spans along
}

export interface BarrierWindowDef {
  id: string;
  zone: ZoneId;
  x: number;
  z: number;
  normalX: number; // points INTO playable room
  normalZ: number;
  spawnPos: Vec3; // outside spawn point in foggy bay
  approachPos: Vec3; // just outside window where zombie tears boards
  insidePos: Vec3; // just inside room after vaulting
}

export interface WallBuyDef {
  id: string;
  weaponId: WeaponId;
  cost: number;
  zone: ZoneId;
  x: number;
  y: number;
  z: number;
  normalX: number;
  normalZ: number;
}

export interface PerkMachineDef {
  id: PerkId;
  zone: ZoneId;
  x: number;
  z: number;
  rotationY: number;
}

export interface MysteryBoxPadDef {
  id: string;
  zone: ZoneId;
  x: number;
  z: number;
  rotationY: number;
}

export interface PowerSwitchDef {
  zone: ZoneId;
  x: number;
  y: number;
  z: number;
  rotationY: number;
}

export interface PackAPunchDef {
  zone: ZoneId;
  x: number;
  z: number;
  rotationY: number;
  cost: number;
}

export interface ArmorBenchDef {
  id: string;
  zone: ZoneId;
  x: number;
  z: number;
  rotationY: number;
}

export interface AmmoCacheDef {
  id: string;
  zone: ZoneId;
  x: number;
  z: number;
  rotationY: number;
}

export interface OverrideRelayDef {
  id: string;
  name: string;
  zone: ZoneId;
  x: number;
  z: number;
  chargeDuration: number;
}

export interface CorridorTrapDef {
  id: string;
  name: string;
  zone: ZoneId;
  switchX: number;
  switchZ: number;
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
  cost: number;
  duration: number;
  cooldown: number;
}

export interface LightDef {
  x: number;
  y: number;
  z: number;
  color: number;
  intensity: number;
  distance: number;
  zone: ZoneId;
  mode: 'always' | 'power_off' | 'power_on' | 'fire';
}

export interface ZoneBounds {
  id: ZoneId;
  displayName: string;
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
}

export interface MapDefinition {
  name: string;
  gridMinX: number;
  gridMaxX: number;
  gridMinZ: number;
  gridMaxZ: number;
  cellSize: number;
  playerSpawn: Vec3;
  playerSpawnYaw: number;
  zones: ZoneBounds[];
  walls: WallDef[];
  doors: DoorDef[];
  barriers: BarrierWindowDef[];
  wallBuys: WallBuyDef[];
  perkMachines: PerkMachineDef[];
  mysteryBoxPads: MysteryBoxPadDef[];
  powerSwitch: PowerSwitchDef;
  packAPunch: PackAPunchDef;
  armorBenches: ArmorBenchDef[];
  ammoCaches: AmmoCacheDef[];
  overrideRelays: OverrideRelayDef[];
  corridorTraps: CorridorTrapDef[];
  lights: LightDef[];
  hellhoundSpawns: Array<{ zone: ZoneId; x: number; z: number }>;
}

// ============================================================================
// Runtime Entities
// ============================================================================

export interface DoorRuntime {
  def: DoorDef;
  isOpen: boolean;
  openProgress: number; // 0 -> 1 animation
  mesh: THREE.Group;
  collider: AABB;
}

export interface BarrierWindowRuntime {
  def: BarrierWindowDef;
  planks: number; // 0..6
  maxPlanks: number;
  plankMeshes: THREE.Mesh[];
  group: THREE.Group;
  repairProgress: number; // 0..1 while player holds F
  lastTornAt: number;
}

export type MysteryBoxState = 'idle' | 'rolling' | 'ready' | 'teddy' | 'relocating';

export interface MysteryBoxRuntime {
  activePadIndex: number;
  state: MysteryBoxState;
  timer: number;
  rolledWeaponId: WeaponId | null;
  usesAtCurrentPad: number;
  fireSaleActive: boolean;
}

export type PackAPunchState = 'idle' | 'upgrading' | 'ready';

export interface PackAPunchRuntime {
  state: PackAPunchState;
  timer: number;
  weaponInstance: WeaponInstance | null;
}

export interface ZombieElementalStatus {
  kind: Exclude<AmmoModId, 'none'>;
  timer: number;
  dps?: number;
}

export interface ZombieEntity {
  id: number;
  kind: ZombieKind;
  state: ZombieAIState;
  zone: ZoneId;
  barrierId: string | null;
  position: THREE.Vector3;
  velocity: THREE.Vector3;
  rotationY: number;
  hp: number;
  maxHp: number;
  speed: number;
  attackDamage: number;
  attackRange: number;
  attackCooldown: number;
  attackTimer: number;
  tearTimer: number;
  vaultProgress: number;
  deathTimer: number;
  hitFlashTimer: number;
  stunTimer: number;
  armorHp: number; // Brute helmet/chest or Boss faceplate
  maxArmorHp?: number;
  isBoss?: boolean;
  bossName?: string;
  bossSubtitle?: string;
  bossPhase?: 1 | 2 | 3;
  weakpointBroken?: boolean;
  elementalStatus?: ZombieElementalStatus | null;
  hasHead: boolean;
  animPhase: number;
  path: Array<{ x: number; z: number }>;
  pathRepathTimer: number;
  mesh: THREE.Group;
  headMesh: THREE.Object3D | null;
  bodyRadius: number;
  bodyHeight: number;
  eyeMeshes: THREE.Mesh[];
  countedDead: boolean;
}

export interface ZombieDamageResult {
  zombie: ZombieEntity;
  hit: boolean;
  isHeadshot: boolean;
  killed: boolean;
  becameCrawler: boolean;
  pointsAwarded: number;
  damageDealt: number;
  armorBroken?: boolean;
  isBossKill?: boolean;
}

export interface BossHUDState {
  name: string;
  subtitle: string;
  kind: 'panzer_soldat' | 'tesla_abomination' | 'lazarus_warden';
  hp: number;
  maxHp: number;
  armorHp: number;
  maxArmorHp: number;
  phase: 1 | 2 | 3;
  weakpointExposed: boolean;
  telegraphLabel: string | null;
}

export interface BossHazardRing {
  id: number;
  kind: 'plasma_pillar' | 'shockwave_ring';
  x: number;
  z: number;
  radius: number;
  currentRadius: number;
  progress: number; // 0..1
  jumpable: boolean;
}

export interface SquadMemberHUDState {
  index: number;
  role: SquadRoleId;
  callsign: string;
  fieldUpgrade: FieldUpgradeId;
  fieldUpgradeLabel: string;
  fieldCharge: number; // 0..1
  fieldActive: boolean;
  isHuman: boolean;
  hp: number;
  maxHp: number;
  armor: number;
  maxArmor: number;
  isDowned: boolean;
  bleedoutFrac: number; // 0..1
  reviveProgress: number; // 0..1
  zone: ZoneId;
  points: number;
  kills: number;
  revives: number;
  weaponName: string;
  papTier: 0 | 1 | 2 | 3;
  activeCam: boolean;
}

export interface MissionHUDState {
  stage: 0 | 1 | 2 | 3; // 0=Power, 1=Relays (0..3), 2=Warden Boss, 3=Complete
  title: string;
  detail: string;
  relaysDone: number;
  relaysTotal: number;
  activeRelayProgress: number; // 0..1
  completed: boolean;
}

export interface PowerUpEntity {
  id: number;
  type: PowerUpType;
  position: THREE.Vector3;
  remainingTime: number;
  maxTime: number;
  mesh: THREE.Group;
}

export interface ActivePowerUp {
  type: PowerUpType;
  remaining: number;
  duration: number;
}

// ============================================================================
// Player, HUD, Audio & Engine Contracts
// ============================================================================

export interface PlayerState {
  position: THREE.Vector3;
  velocity: THREE.Vector3;
  yaw: number;
  pitch: number;
  hp: number;
  maxHp: number;
  armor: number;
  maxArmor: number;
  hitGraceTimer: number;
  stamina: number;
  maxStamina: number;
  points: number;
  totalPointsEarned: number;
  isGrounded: boolean;
  isSprinting: boolean;
  isCrouching: boolean;
  isSliding: boolean;
  slideTimer: number;
  slideCooldown: number;
  isAds: boolean;
  isDowned: boolean;
  reviveTimer: number;
  quickReviveUses: number;
  damageCooldown: number; // seconds since last hit
  hurtFlash: number; // 0..1
  armorFlash: number; // 0..1 cyan plate hit feedback
  damageDirection: number | null; // relative angle in radians
  grenades: number;
  maxGrenades: number;
  monkeyBombs: number;
  maxMonkeyBombs: number;
  cookingGrenade: boolean;
  grenadeCookTime: number;
  perks: Set<PerkId>;
  weapons: WeaponInstance[];
  activeWeaponIndex: number;
  currentZone: ZoneId;
  barrierRepairPointsThisRound: number;
}

export interface InteractPrompt {
  id: string;
  label: string;
  sublabel?: string;
  cost?: number;
  canAfford: boolean;
  requiresHold?: boolean;
  holdProgress?: number; // 0..1
  kind:
    | 'door'
    | 'barrier'
    | 'wallbuy'
    | 'perk'
    | 'mysterybox'
    | 'power'
    | 'pap'
    | 'armor_bench'
    | 'ammo_cache'
    | 'relay'
    | 'corridor_trap'
    | 'revive';
}

export interface GameSettings {
  sensitivity: number; // 0.2 .. 3.0
  fov: number; // 65 .. 105
  masterVolume: number; // 0 .. 1
  invertY: boolean;
  showMinimap: boolean;
  difficulty: DifficultyMode;
}

export interface GameStats {
  round: number;
  kills: number;
  headshots: number;
  meleeKills: number;
  bossKills: number;
  shotsFired: number;
  shotsHit: number;
  doorsOpened: number;
  barriersRepaired: number;
  mysteryBoxUses: number;
  packAPunches: number;
  downs: number;
  timeSurvived: number;
  totalPoints: number;
}

export interface FloatingPointEvent {
  id: number;
  amount: number;
  label?: string;
  isNegative?: boolean;
  createdAt: number;
}

export interface AnnouncementEvent {
  title: string;
  subtitle?: string;
  accent?: 'blood' | 'gold' | 'cyan' | 'green';
  duration: number;
}

export interface MinimapSnapshot {
  playerX: number;
  playerZ: number;
  playerYaw: number;
  unlockedZones: ZoneId[];
  zombies: Array<{ x: number; z: number; kind: ZombieKind }>;
  mysteryBoxPos: { x: number; z: number } | null;
  powerPos: { x: number; z: number };
  powerOn: boolean;
  papPos: { x: number; z: number };
  doors: Array<{ x: number; z: number; isOpen: boolean; orientation?: 'x' | 'z' }>;
  squadmates?: Array<{ x: number; z: number; yaw: number; role: SquadRoleId; isDowned: boolean; active: boolean }>;
  relays?: Array<{ x: number; z: number; state: 'locked' | 'ready' | 'charging' | 'done' }>;
  hazards?: Array<{ x: number; z: number; radius: number }>;
}

export interface HUDState {
  phase: GamePhase;
  round: number;
  isHellhoundRound: boolean;
  roundTransitionFlash: number; // 0..1
  zombiesRemaining: number;
  hp: number;
  maxHp: number;
  armor: number;
  maxArmor: number;
  armorFlash: number;
  staminaRatio: number;
  isCrouching: boolean;
  isSliding: boolean;
  hurtFlash: number;
  damageDirection: number | null;
  isDowned: boolean;
  reviveProgress: number;
  points: number;
  perks: PerkId[];
  weaponName: string;
  weaponUpgraded: boolean;
  weaponPapTier: 0 | 1 | 2 | 3;
  weaponAmmoMod: AmmoModId;
  weaponId: WeaponId;
  ammoInMag: number;
  magSize: number;
  reserveAmmo: number;
  isReloading: boolean;
  reloadProgress: number;
  weaponSlots: Array<{
    name: string;
    upgraded: boolean;
    papTier: 0 | 1 | 2 | 3;
    ammoMod: AmmoModId;
    active: boolean;
  }>;
  grenades: number;
  monkeyBombs: number;
  cookingGrenade: boolean;
  grenadeCookRatio: number;
  crosshairSpread: number; // pixels
  isAds: boolean;
  hitmarkerType: 'none' | 'normal' | 'headshot' | 'kill';
  hitmarkerAlpha: number;
  prompt: InteractPrompt | null;
  activePowerUps: ActivePowerUp[];
  activeBoss: BossHUDState | null;
  zoneName: string;
  powerOn: boolean;
  pointerLocked: boolean;
  stats: GameStats;
  settings: GameSettings;
  minimap: MinimapSnapshot;
  nukeFlash: number; // 0..1
  fps: number;
  aiSummaryLabel?: string;
  gameMode?: GameMode;
  squad?: SquadMemberHUDState[];
  mission?: MissionHUDState;
  cameraLabel?: string;
  isTacCam?: boolean;
  fieldUpgrade?: {
    id: FieldUpgradeId;
    label: string;
    charge: number; // 0..1
    active: boolean;
  };
}

export interface IAudioEngine {
  unlock(): void;
  setVolume(volume: number): void;
  getVolume(): number;
  playGunshot(weaponClass: WeaponClass, upgraded: boolean): void;
  playDryFire(): void;
  playReload(stage: 'start' | 'end'): void;
  playKnifeSwing(): void;
  playKnifeHit(): void;
  playHitmarker(headshot: boolean, killed: boolean): void;
  playExplosion(): void;
  playSlide(): void;
  playArmorHit(broken: boolean): void;
  playAmmoMod(mod: Exclude<AmmoModId, 'none'>): void;
  playMonkeyBomb(stage: 'throw' | 'jingle' | 'detonate'): void;
  playBossCue(kind: 'spawn' | 'flamethrower' | 'jetpack' | 'beam' | 'charge' | 'stagger' | 'defeated'): void;
  playZombieGroan(kind: ZombieKind): void;
  playZombieAttack(): void;
  playPlayerHurt(): void;
  playBarrierTear(): void;
  playBarrierRepair(): void;
  playPurchase(): void;
  playDenied(): void;
  playDoorOpen(): void;
  playPowerOn(): void;
  playPerkJingle(perk: PerkId): void;
  playMysteryBoxRoll(): void;
  playTeddyLaugh(): void;
  playPackAPunch(stage: 'start' | 'ready'): void;
  playPowerUp(type: PowerUpType): void;
  playRoundChange(isHellhound: boolean): void;
  playGameOver(): void;
  setAmbientEnabled(enabled: boolean): void;
}
