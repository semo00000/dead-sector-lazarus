# DEAD SECTOR — Architecture & Module Contracts

All modules import shared types from `../types` (or `./types`). Every module must compile cleanly under `tsconfig.json` (`strict: true`) with zero TypeScript errors.

## Coordinate Conventions
- Three.js right-handed Y-up: `+X` East, `-X` West, `+Z` South, `-Z` North.
- Floor at `Y = 0`, ceiling at `Y = 4.6`.
- Player eye height: `1.65` standing, `1.05` crouched, `0.55` downed; collision radius `0.38`.
- Interact key: `F` or `E`.

## Module Contracts

### 1. `src/config/weapons.ts` (Owner: `weapons-dev`)
```ts
export const WEAPONS: Record<WeaponId, WeaponSpec>;
export const MYSTERY_BOX_POOL: WeaponId[];
export function createWeaponInstance(id: WeaponId, upgraded?: boolean): WeaponInstance;
export function getWeaponDamage(inst: WeaponInstance): number;
export function getWeaponRpm(inst: WeaponInstance): number;
export function getWeaponMagSize(inst: WeaponInstance): number;
export function getWeaponMaxReserve(inst: WeaponInstance): number;
export function getWeaponPenetration(inst: WeaponInstance): number;
export function getWeaponDisplayName(inst: WeaponInstance): string;
export function getWeaponSplash(inst: WeaponInstance): { radius: number; damage: number } | null;
```

### 2. `src/config/perks.ts` (Owner: `weapons-dev`)
```ts
export const PERKS: Record<PerkId, PerkSpec>;
export const PERK_LIST: PerkSpec[];
```

### 3. `src/config/mapData.ts` (Owner: `map-dev`)
```ts
export const MAP_DATA: MapDefinition;
export function getZoneAt(x: number, z: number): ZoneId;
export function getZoneDisplayName(zone: ZoneId): string;
```
Map layout recommendation (spacious, loopable for zombie training, `56m x 56m` total):
- `courtyard` (Spawn): `X: [-12, 12], Z: [2, 22]` (player spawns at `x: 0, y: 0, z: 12`, yaw `0` facing North `-Z`).
  - Contains: Quick Revive, M14 wall-buy (500), Olympia wall-buy (500), 4 Barrier Windows (south & east/west flanks), burning barrel light.
  - West Door (`door_courtyard_armory`, 750 pts) -> `armory`.
  - East Door (`door_courtyard_corridor`, 750 pts) -> `corridor`.
- `armory` (West Wing): `X: [-26, -12], Z: [-10, 18]` (wide L-shaped/rectangular wing with concrete training pillars!).
  - Contains: Speed Cola (3000), MP40 wall-buy (1000), Stakeout wall-buy (1500), Mystery Box Pad #1 (default active!), 2 Barrier Windows.
  - North-East Door (`door_armory_generator`, 1000 pts) -> `generator`.
- `corridor` (East Wing / Mess Hall): `X: [12, 26], Z: [-10, 18]` (wide hall with sandbags & training columns!).
  - Contains: Double Tap II (2000), Stamin-Up (2000), STG-44 wall-buy (1200), AK-74u wall-buy (1200), Mystery Box Pad #2, 2 Barrier Windows.
  - North-West Door (`door_corridor_generator`, 1000 pts) -> `generator`.
- `generator` (North Hall & Pack-a-Punch Chamber): `X: [-12, 12], Z: [-24, 2]` (grand turbine hall completing the full 360-degree training loop!).
  - Contains: Power Switch (free, on north central console), Juggernog (2500), Pack-a-Punch (5000, northern alcove), Mystery Box Pad #3, 2 Barrier Windows, central Tesla generator core (pillar you can kite around!).
- CRITICAL GEOMETRY RULES:
  - Every doorway between zones MUST be at least `3.6m` wide and `3.4m` tall, with NO static wall blocking the doorway opening! Only the `DoorDef` blocks it until opened!
  - Every `BarrierWindowDef` MUST have an opening in the outer wall (or sit flush in a framed window cutout) with `spawnPos` outside the room (clear of solid wall AABBs), `approachPos` just outside the window planks, and `insidePos` clearly inside the walkable floor (at least 1.5m inside the wall).
  - Keep solid interior walls separated cleanly so players and zombies NEVER get stuck. All walls/pillars/crates have accurate AABBs.

### 4. `src/engine/textures.ts` (Owner: `map-dev`)
```ts
export interface TextureLibrary {
  concrete: THREE.CanvasTexture;
  brick: THREE.CanvasTexture;
  floor: THREE.CanvasTexture;
  ceiling: THREE.CanvasTexture;
  metal: THREE.CanvasTexture;
  wood: THREE.CanvasTexture;
  crate: THREE.CanvasTexture;
  sandbag: THREE.CanvasTexture;
  papCamo: THREE.CanvasTexture;
  bloodDecal: THREE.CanvasTexture;
}
export function createTextureLibrary(): TextureLibrary;
export function createWallChalkTexture(weaponName: string, cost: number): THREE.CanvasTexture;
export function createPerkSignTexture(title: string, subtitle: string, bgHex: string, accentHex: string): THREE.CanvasTexture;
export function createDoorSignTexture(title: string, cost: number): THREE.CanvasTexture;
export function createSignTexture(text: string, bgHex: string, fgHex: string): THREE.CanvasTexture;
```

### 5. `src/engine/MapBuilder.ts` (Owner: `map-dev`)
```ts
export interface BuiltMap {
  group: THREE.Group;
  staticColliders: AABB[];
  doors: DoorRuntime[];
  barriers: BarrierWindowRuntime[];
  perkMeshes: Map<PerkId, { group: THREE.Group; light: THREE.PointLight; screenMat: THREE.MeshStandardMaterial }>;
  mysteryBoxPads: Array<{
    def: MysteryBoxPadDef;
    group: THREE.Group;
    boxGroup: THREE.Group;
    lid: THREE.Object3D;
    beam: THREE.Mesh;
    light: THREE.PointLight;
    weaponMount: THREE.Group;
  }>;
  powerSwitch: {
    group: THREE.Group;
    lever: THREE.Object3D;
    light: THREE.PointLight;
  };
  packAPunch: {
    group: THREE.Group;
    light: THREE.PointLight;
    slotMount: THREE.Group;
    glowMat: THREE.MeshStandardMaterial;
  };
  wallBuyMeshes: Map<string, THREE.Group>;
  dynamicLights: Array<{
    light: THREE.PointLight;
    baseIntensity: number;
    mode: LightDef['mode'];
    phase: number;
  }>;
  textures: TextureLibrary;
  skyMoonLight: THREE.DirectionalLight;
  hemiLight: THREE.HemisphereLight;
}

export function buildMap(scene: THREE.Scene, mapDef: MapDefinition): BuiltMap;
export function updateMapEnvironment(
  built: BuiltMap,
  powerOn: boolean,
  isHellhoundRound: boolean,
  time: number,
  dt: number
): void;
export function getActiveColliders(built: BuiltMap): AABB[];
export function setDoorOpenVisual(door: DoorRuntime, dt: number): void;
export function syncBarrierPlanks(barrier: BarrierWindowRuntime): void;
```

### 6. `src/engine/Pathfinding.ts` (Owner: `zombies-dev`)
```ts
export class NavGrid {
  constructor(mapDef: MapDefinition);
  rebuildBlocked(colliders: AABB[]): void;
  isWalkable(x: number, z: number): boolean;
  nearestWalkable(x: number, z: number): { x: number; z: number };
  findPath(startX: number, startZ: number, goalX: number, goalZ: number): Array<{ x: number; z: number }>;
  getReachableZones(doors: DoorRuntime[]): Set<ZoneId>;
}
```

### 7. `src/engine/PlayerController.ts` (Owner: `weapons-dev`)
```ts
export interface PlayerInputFrame {
  wantsFire: boolean;
  fireJustPressed: boolean;
  wantsReload: boolean;
  wantsKnife: boolean;
  wantsInteract: boolean;
  interactHeld: boolean;
  wantsGrenadeHold: boolean;
  grenadeReleased: boolean;
  switchSlot: number | null;
  scrollDir: number;
  wantsPause: boolean;
  wantsToggleMinimap: boolean;
}

export class PlayerController {
  state: PlayerState;
  pointerLocked: boolean;
  constructor(canvas: HTMLCanvasElement, spawn: Vec3, spawnYaw: number);
  reset(spawn: Vec3, spawnYaw: number, difficulty: DifficultyMode): void;
  requestPointerLock(): void;
  exitPointerLock(): void;
  setSettings(settings: GameSettings): void;
  update(dt: number, colliders: AABB[], isPlaying: boolean): PlayerInputFrame;
  applyRecoil(pitch: number, yaw: number): void;
  takeDamage(
    amount: number,
    sourcePos: THREE.Vector3,
    difficulty: DifficultyMode
  ): { downed: boolean; gameOver: boolean; hitApplied: boolean };
  awardPoints(amount: number, doublePointsActive: boolean): number;
  spendPoints(amount: number): boolean;
  addPerk(perk: PerkId): void;
  getEyePosition(out?: THREE.Vector3): THREE.Vector3;
  getForwardDirection(out?: THREE.Vector3): THREE.Vector3;
  applyCameraTransform(
    camera: THREE.PerspectiveCamera,
    baseFov: number,
    adsFov: number,
    dt: number
  ): void;
  dispose(): void;
}
```

### 8. `src/engine/WeaponSystem.ts` (Owner: `weapons-dev`)
```ts
export interface WeaponFireEvent {
  origin: THREE.Vector3;
  directions: THREE.Vector3[];
  weapon: WeaponInstance;
  spec: WeaponSpec;
  damage: number;
  penetration: number;
  range: number;
  isWonderRay: boolean;
  isThundergun: boolean;
  splash: { radius: number; damage: number } | null;
  knockbackForce: number;
  muzzleWorldPos: THREE.Vector3;
}

export interface GrenadeDetonationEvent {
  position: THREE.Vector3;
  radius: number;
  damage: number;
}

export class WeaponSystem {
  viewmodelScene: THREE.Scene;
  viewmodelCamera: THREE.PerspectiveCamera;
  isReloading: boolean;
  reloadProgress: number;
  crosshairSpread: number;
  constructor(papCamoTex: THREE.CanvasTexture);
  syncActiveWeapon(weapon: WeaponInstance): void;
  startReload(weapon: WeaponInstance, hasSpeedCola: boolean): boolean;
  cancelReload(): void;
  tryFire(
    player: PlayerState,
    camera: THREE.PerspectiveCamera,
    fireHeld: boolean,
    fireJustPressed: boolean,
    hasDoubleTap: boolean
  ): { fired: boolean; dryFire: boolean; event?: WeaponFireEvent; recoilPitch: number; recoilYaw: number };
  tryKnife(player: PlayerState): boolean;
  consumeKnifeImpact(): boolean;
  throwGrenade(origin: THREE.Vector3, dir: THREE.Vector3, fuseRemaining: number, worldScene: THREE.Scene): void;
  update(
    dt: number,
    player: PlayerState,
    moveSpeedRatio: number,
    worldScene: THREE.Scene,
    colliders: AABB[]
  ): { reloadFinished: boolean; detonations: GrenadeDetonationEvent[] };
  renderViewmodel(renderer: THREE.WebGLRenderer): void;
  reset(worldScene: THREE.Scene): void;
}
```

### 9. `src/engine/ZombieManager.ts` (Owner: `zombies-dev`)
```ts
export function calculateZombieHealth(round: number, difficulty?: DifficultyMode): number;
export function calculateRoundZombieCount(round: number, isHellhound: boolean): number;
export function isHellhoundRoundNumber(round: number): boolean;

export class ZombieManager {
  zombies: ZombieEntity[];
  round: number;
  zombiesToSpawn: number;
  isHellhoundRound: boolean;
  roundActive: boolean;
  betweenRoundTimer: number;
  constructor(scene: THREE.Scene, mapDef: MapDefinition, navGrid: NavGrid);
  reset(difficulty: DifficultyMode): void;
  startRound(round: number, unlockedZones: Set<ZoneId>, barriers: BarrierWindowRuntime[]): void;
  update(
    dt: number,
    playerPos: THREE.Vector3,
    playerDowned: boolean,
    unlockedZones: Set<ZoneId>,
    barriers: BarrierWindowRuntime[],
    colliders: AABB[],
    audio: IAudioEngine
  ): {
    playerHits: Array<{ damage: number; from: THREE.Vector3 }>;
    barrierTornPositions: THREE.Vector3[];
    roundCompleted: boolean;
    nextRoundReady: boolean;
    hellhoundSpawnPositions: THREE.Vector3[];
    lastHellhoundDeathPos: THREE.Vector3 | null;
  };
  damageZombieByRay(
    origin: THREE.Vector3,
    direction: THREE.Vector3,
    range: number,
    damage: number,
    headshotMult: number,
    penetration: number,
    instaKill: boolean,
    doublePoints: boolean,
    colliders: AABB[]
  ): { results: ZombieDamageResult[]; hitPoint: THREE.Vector3 | null; hitWorld: boolean };
  damageZombiesInRadius(
    center: THREE.Vector3,
    radius: number,
    maxDamage: number,
    instaKill: boolean,
    doublePoints: boolean,
    makeCrawlers: boolean,
    knockback?: number
  ): ZombieDamageResult[];
  damageZombiesInCone(
    origin: THREE.Vector3,
    forward: THREE.Vector3,
    range: number,
    halfAngleRad: number,
    damage: number,
    instaKill: boolean,
    doublePoints: boolean,
    knockback: number
  ): ZombieDamageResult[];
  meleeCheck(
    origin: THREE.Vector3,
    forward: THREE.Vector3,
    range: number,
    damage: number,
    instaKill: boolean,
    doublePoints: boolean
  ): ZombieDamageResult | null;
  killAllForNuke(doublePoints: boolean): { count: number; positions: THREE.Vector3[] };
  knockbackNear(center: THREE.Vector3, radius: number, force: number): void;
  getAliveCount(): number;
  getRemainingInRound(): number;
}
```

### 10. `src/engine/VFXManager.ts` (Owner: `systems-dev`)
```ts
export class VFXManager {
  constructor(scene: THREE.Scene);
  spawnMuzzleFlash(pos: THREE.Vector3, color?: number): void;
  spawnTracer(start: THREE.Vector3, end: THREE.Vector3, color?: number): void;
  spawnRayBolt(start: THREE.Vector3, end: THREE.Vector3, upgraded: boolean): void;
  spawnThundergunWave(origin: THREE.Vector3, dir: THREE.Vector3): void;
  spawnBloodBurst(pos: THREE.Vector3, isHeadshot: boolean, count?: number): void;
  spawnSparks(pos: THREE.Vector3, count?: number): void;
  spawnExplosion(pos: THREE.Vector3, radius: number, color?: number): void;
  spawnWoodSplinters(pos: THREE.Vector3): void;
  spawnHellhoundLightning(pos: THREE.Vector3): void;
  update(dt: number): void;
  clear(): void;
}
```

### 11. `src/engine/PowerUpManager.ts` (Owner: `systems-dev`)
```ts
export interface PowerUpEffectCallbacks {
  onMaxAmmo(): void;
  onNuke(): void;
  onCarpenter(): void;
  onFireSaleStart(): void;
  onFireSaleEnd(): void;
  onAnnounce(ev: AnnouncementEvent): void;
  onAwardPoints(pts: number, label: string): void;
}

export class PowerUpManager {
  drops: PowerUpEntity[];
  activeTimers: Map<PowerUpType, ActivePowerUp>;
  constructor(scene: THREE.Scene);
  reset(): void;
  onNewRound(): void;
  maybeDrop(position: THREE.Vector3, forceType?: PowerUpType, barriersDamaged?: boolean): PowerUpEntity | null;
  update(dt: number, playerPos: THREE.Vector3, callbacks: PowerUpEffectCallbacks, audio: IAudioEngine): void;
  isActive(type: PowerUpType): boolean;
  getActiveList(): ActivePowerUp[];
}
```

### 12. `src/engine/Interactables.ts` (Owner: `systems-dev`)
```ts
export interface InteractContext {
  player: PlayerState;
  builtMap: BuiltMap;
  mapDef: MapDefinition;
  powerOn: boolean;
  unlockedZones: Set<ZoneId>;
  fireSaleActive: boolean;
  doublePointsActive: boolean;
  audio: IAudioEngine;
  vfx: VFXManager;
  onDoorOpened(door: DoorRuntime): void;
  onPowerActivated(): void;
  onWeaponChanged(): void;
  onPointsPopup(amount: number, label?: string, negative?: boolean): void;
  onAnnounce(ev: AnnouncementEvent): void;
  onStatIncrement(stat: 'doorsOpened' | 'barriersRepaired' | 'mysteryBoxUses' | 'packAPunches'): void;
}

export class InteractablesManager {
  mysteryBox: MysteryBoxRuntime;
  packAPunch: PackAPunchRuntime;
  constructor(builtMap: BuiltMap);
  reset(): void;
  setFireSale(active: boolean): void;
  getActiveMysteryBoxPosition(): { x: number; z: number } | null;
  update(
    dt: number,
    ctx: InteractContext,
    interactPressed: boolean,
    interactHeld: boolean
  ): InteractPrompt | null;
}
```

### 13. `src/audio/AudioEngine.ts` (Owner: `audio-ui-dev`)
```ts
export class AudioEngine implements IAudioEngine { ... }
```

### 14. `src/ui/HUDManager.ts` & `src/ui/styles.css` (Owner: `audio-ui-dev`)
```ts
export interface HUDCallbacks {
  onDeploy(difficulty: DifficultyMode): void;
  onResume(): void;
  onRestart(): void;
  onReturnTitle(): void;
  onSettingsChange(partial: Partial<GameSettings>): void;
}

export class HUDManager {
  constructor(root: HTMLElement, callbacks: HUDCallbacks);
  update(state: HUDState): void;
  pushPointEvent(amount: number, label?: string, isNegative?: boolean): void;
  pushAnnouncement(ev: AnnouncementEvent): void;
  dispose(): void;
}
```
