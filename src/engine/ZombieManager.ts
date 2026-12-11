import * as THREE from 'three';
import type {
  AABB,
  AmmoModId,
  BarrierWindowRuntime,
  BossHUDState,
  DifficultyMode,
  IAudioEngine,
  MapDefinition,
  ZombieDamageResult,
  ZombieEntity,
  ZombieKind,
  ZoneId,
} from '../types';
import type { NavGrid } from './Pathfinding';
import { cloneModelWithUniqueMaterials, type LoadedAssets } from './AssetLoader';

// ============================================================================
// Public Boss, Update & Elemental Contract Types
// ============================================================================

export type BossKind = 'panzer_soldat' | 'tesla_abomination' | 'lazarus_warden';

export interface SquadZombieTarget {
  index: number;
  pos: THREE.Vector3;
  eyeY: number;
  isDowned: boolean;
  isCloaked: boolean;
  aggroPriority: number; // >1 when Frenzied Guard taunt is active
}

export type BossEvent =
  | {
      type: 'flamethrower';
      from: THREE.Vector3;
      dir: THREE.Vector3;
      range: number;
    }
  | {
      type: 'leap_telegraph';
      pos: THREE.Vector3;
      radius: number;
      duration: number;
    }
  | {
      type: 'leap_impact';
      pos: THREE.Vector3;
      radius: number;
    }
  | {
      type: 'beam_charge';
      from: THREE.Vector3;
      to: THREE.Vector3;
      duration: number;
    }
  | {
      type: 'beam_fire';
      from: THREE.Vector3;
      to: THREE.Vector3;
    }
  | {
      type: 'warden_pillar_telegraph';
      pos: THREE.Vector3;
      radius: number;
      duration: number;
    }
  | {
      type: 'warden_pillar_strike';
      pos: THREE.Vector3;
      radius: number;
    }
  | {
      type: 'warden_shockwave_telegraph';
      pos: THREE.Vector3;
      maxRadius: number;
      duration: number;
    }
  | {
      type: 'warden_shockwave';
      pos: THREE.Vector3;
      maxRadius: number;
    }
  | {
      type: 'boss_stagger';
      pos: THREE.Vector3;
      kind: BossKind;
    }
  | {
      type: 'phase_enrage';
      pos: THREE.Vector3;
      kind: BossKind;
    };

export interface ZombieUpdateOptions {
  monkeyBombPos?: THREE.Vector3 | null;
  playerEyeY?: number;
  squadTargets?: SquadZombieTarget[];
  slowField?: { x: number; z: number; radius: number; factor: number } | null;
}

export interface ZombieUpdateResult {
  playerHits: Array<{ damage: number; from: THREE.Vector3; knockback?: number }>;
  squadHits: Array<{ targetIndex: number; damage: number; from: THREE.Vector3; knockback?: number }>;
  barrierTornPositions: THREE.Vector3[];
  roundCompleted: boolean;
  nextRoundReady: boolean;
  hellhoundSpawnPositions: THREE.Vector3[];
  lastHellhoundDeathPos: THREE.Vector3 | null;
  bossEvents: BossEvent[];
  bossKilledPositions: THREE.Vector3[];
  bossSpawnedKind: BossKind | null;
  elementalKillResults: ZombieDamageResult[];
}

export interface ChainLightningResult {
  results: ZombieDamageResult[];
  arcPoints: THREE.Vector3[];
}

export interface ElementalProcResult {
  extraResults: ZombieDamageResult[];
  arcPoints?: THREE.Vector3[];
  shockwavePos?: THREE.Vector3;
}

// ============================================================================
// Rebalanced Call of Duty Zombies Scaling Formulas & Boss Schedule
// ============================================================================

export function calculateZombieHealth(round: number, difficulty: DifficultyMode = 'classic'): number {
  const r = Math.max(1, Math.floor(round));
  let hp: number;
  if (r === 1) {
    hp = 150;
  } else if (r <= 9) {
    hp = 150 + (r - 1) * 100;
  } else if (r <= 25) {
    hp = Math.round(950 * Math.pow(1.085, r - 9));
  } else if (r <= 35) {
    hp = Math.min(5500, Math.round(3505 + (r - 25) * 199.5));
  } else {
    hp = 5500;
  }
  if (difficulty === 'hardcore') {
    return Math.round(hp * 1.25);
  }
  return hp;
}

export function calculateRoundZombieCount(round: number, isHellhound: boolean): number {
  const r = Math.max(1, Math.floor(round));
  if (isHellhound) {
    return Math.min(18, 6 + Math.floor(r / 5) * 3);
  }
  if (r === 1) return 6;
  if (r === 2) return 8;
  if (r === 3) return 13;
  if (r === 4) return 18;
  return Math.min(60, Math.round(24 + (r - 4) * 5));
}

export function isHellhoundRoundNumber(round: number): boolean {
  return round >= 5 && round % 5 === 0;
}

export function getBossKindForRound(round: number): BossKind | null {
  const r = Math.floor(round);
  if (r < 8 || r % 5 === 0) {
    return null;
  }
  if (r % 8 === 0) {
    return 'panzer_soldat';
  }
  if (r >= 12 && r % 8 === 4) {
    return 'tesla_abomination';
  }
  return null;
}

function isBossKind(kind: ZombieKind): kind is BossKind {
  return kind === 'panzer_soldat' || kind === 'tesla_abomination' || kind === 'lazarus_warden';
}

// ============================================================================
// Internal Rig, Geometry Cache & Combat State Types
// ============================================================================

const MAX_ACTIVE_ZOMBIES = 24;
const MAX_ACTIVE_ZOMBIES_SQUAD = 34;
const MAX_ACTIVE_HELLHOUNDS = 6;
const MAX_ACTIVE_HELLHOUNDS_SQUAD = 10;
const BETWEEN_ROUND_DURATION = 5.0;
const FLAMER_COS_HALF_ANGLE = Math.cos((32 * Math.PI) / 180);

interface SharedGeometries {
  box: THREE.BoxGeometry;
  sphere: THREE.SphereGeometry;
  cyl: THREE.CylinderGeometry;
  wardenCrown: THREE.TorusGeometry;
}

interface HumanoidRig {
  type: 'humanoid';
  isGlb: boolean;
  pelvis?: THREE.Object3D;
  torso: THREE.Object3D;
  baseTorsoY: number;
  head: THREE.Object3D;
  helmet?: THREE.Object3D;
  neckStump: THREE.Mesh;
  leftArm: THREE.Object3D;
  leftForearm?: THREE.Object3D;
  rightArm: THREE.Object3D;
  rightForearm?: THREE.Object3D;
  leftLeg: THREE.Object3D;
  leftShin?: THREE.Object3D;
  rightLeg: THREE.Object3D;
  rightShin?: THREE.Object3D;
  crawlerStump: THREE.Mesh;
  coreMesh?: THREE.Object3D;
  jetpackMeshes?: THREE.Object3D[];
  crystalMeshes?: THREE.Object3D[];
  flashMaterials: THREE.MeshStandardMaterial[];
  baseEmissives: number[];
  baseEmissiveIntensities: number[];
  disposableMaterials: THREE.Material[];
}

interface HellhoundRig {
  type: 'hellhound';
  isGlb: boolean;
  body: THREE.Object3D;
  baseBodyY: number;
  head: THREE.Object3D;
  jaw?: THREE.Object3D;
  flLeg: THREE.Object3D;
  frLeg: THREE.Object3D;
  blLeg: THREE.Object3D;
  brLeg: THREE.Object3D;
  tail: THREE.Object3D;
  coreMesh?: THREE.Object3D;
  emberMaterials: THREE.MeshStandardMaterial[];
  flashMaterials: THREE.MeshStandardMaterial[];
  baseEmissives: number[];
  baseEmissiveIntensities: number[];
  disposableMaterials: THREE.Material[];
}

type ZombieRig = HumanoidRig | HellhoundRig;

type BossSpecialKind =
  | 'none'
  | 'panzer_flamethrower'
  | 'panzer_leap'
  | 'tesla_beam'
  | 'tesla_charge'
  | 'warden_pillars'
  | 'warden_shockwave';

interface BossAIState {
  special: BossSpecialKind;
  phase: 'telegraph' | 'active';
  timer: number;
  duration: number;
  tickTimer: number;
  cooldown1: number;
  cooldown2: number;
  telegraphLabel: string | null;
  startPos: THREE.Vector3;
  targetPos: THREE.Vector3;
  dir: THREE.Vector3;
  hasHitPlayer: boolean;
  hitTargetMask: number;
  enragedTriggered: boolean;
  phase3Triggered: boolean;
}

interface ZombieExtraState {
  attackWindup: number;
  attackDuration: number;
  attackElapsed: number;
  attackHasStruck: boolean;
  spawnTimer: number;
  baseScale: number;
  fallPitchTarget: number;
  fallRollTarget: number;
  lastStuckCheckPos: THREE.Vector3;
  stuckTimer: number;
  downedOrbitAngle: number;
  dotTickTimer: number;
  napalmDoublePoints: boolean;
  lastElementalVisual: AmmoModId;
  boss?: BossAIState;
}

interface ZombieHitCandidate {
  zombie: ZombieEntity;
  t: number;
  isHeadshot: boolean;
}

const SKIN_COLORS = [0x5d6a58, 0x676b61, 0x747262, 0x525850, 0x615d55];
const COAT_COLORS = [0x3b4239, 0x363e2e, 0x2d3136, 0x4b4336, 0x2a333e];
const PANTS_COLORS = [0x26282a, 0x2e2b25, 0x232a26, 0x302c28];

// ============================================================================
// Pure Geometry & Raycast Helpers
// ============================================================================

function intersectRayAABB(
  ox: number,
  oy: number,
  oz: number,
  dx: number,
  dy: number,
  dz: number,
  maxT: number,
  box: AABB
): number {
  let tMin = 0;
  let tMax = maxT;

  if (Math.abs(dx) < 1e-8) {
    if (ox < box.minX || ox > box.maxX) return -1;
  } else {
    const inv = 1 / dx;
    let t1 = (box.minX - ox) * inv;
    let t2 = (box.maxX - ox) * inv;
    if (t1 > t2) {
      const tmp = t1;
      t1 = t2;
      t2 = tmp;
    }
    if (t1 > tMin) tMin = t1;
    if (t2 < tMax) tMax = t2;
    if (tMin > tMax) return -1;
  }

  if (Math.abs(dy) < 1e-8) {
    if (oy < box.minY || oy > box.maxY) return -1;
  } else {
    const inv = 1 / dy;
    let t1 = (box.minY - oy) * inv;
    let t2 = (box.maxY - oy) * inv;
    if (t1 > t2) {
      const tmp = t1;
      t1 = t2;
      t2 = tmp;
    }
    if (t1 > tMin) tMin = t1;
    if (t2 < tMax) tMax = t2;
    if (tMin > tMax) return -1;
  }

  if (Math.abs(dz) < 1e-8) {
    if (oz < box.minZ || oz > box.maxZ) return -1;
  } else {
    const inv = 1 / dz;
    let t1 = (box.minZ - oz) * inv;
    let t2 = (box.maxZ - oz) * inv;
    if (t1 > t2) {
      const tmp = t1;
      t1 = t2;
      t2 = tmp;
    }
    if (t1 > tMin) tMin = t1;
    if (t2 < tMax) tMax = t2;
    if (tMin > tMax) return -1;
  }

  return tMin >= 0 && tMin <= maxT ? tMin : -1;
}

function intersectRaySphere(
  ox: number,
  oy: number,
  oz: number,
  dx: number,
  dy: number,
  dz: number,
  cx: number,
  cy: number,
  cz: number,
  radius: number,
  maxT: number
): number {
  const mx = ox - cx;
  const my = oy - cy;
  const mz = oz - cz;
  const b = mx * dx + my * dy + mz * dz;
  const c = mx * mx + my * my + mz * mz - radius * radius;
  if (c <= 0) {
    return 0;
  }
  if (b > 0) {
    return -1;
  }
  const discr = b * b - c;
  if (discr < 0) {
    return -1;
  }
  const t = -b - Math.sqrt(discr);
  if (t < 0 || t > maxT) {
    return -1;
  }
  return t;
}

function intersectRayCapsule(
  ox: number,
  oy: number,
  oz: number,
  dx: number,
  dy: number,
  dz: number,
  ax: number,
  ay: number,
  az: number,
  bx: number,
  by: number,
  bz: number,
  radius: number,
  maxT: number
): number {
  const bax = bx - ax;
  const bay = by - ay;
  const baz = bz - az;
  const oax = ox - ax;
  const oay = oy - ay;
  const oaz = oz - az;

  const baba = bax * bax + bay * bay + baz * baz;
  if (baba < 1e-8) {
    return intersectRaySphere(ox, oy, oz, dx, dy, dz, ax, ay, az, radius, maxT);
  }

  const bard = bax * dx + bay * dy + baz * dz;
  const baoa = bax * oax + bay * oay + baz * oaz;
  const rdoa = dx * oax + dy * oay + dz * oaz;
  const oaoa = oax * oax + oay * oay + oaz * oaz;

  // Check if ray origin already starts inside the capsule
  const projClamped = Math.max(0, Math.min(1, baoa / baba));
  const cpx = ax + bax * projClamped;
  const cpy = ay + bay * projClamped;
  const cpz = az + baz * projClamped;
  const distSqOrigin = (ox - cpx) ** 2 + (oy - cpy) ** 2 + (oz - cpz) ** 2;
  if (distSqOrigin <= radius * radius) {
    return 0;
  }

  let bestT = Infinity;

  const aCoef = baba - bard * bard;
  const bCoef = baba * rdoa - baoa * bard;
  const cCoef = baba * oaoa - baoa * baoa - radius * radius * baba;
  const h = bCoef * bCoef - aCoef * cCoef;

  if (h >= 0 && aCoef > 1e-8) {
    const t = (-bCoef - Math.sqrt(h)) / aCoef;
    if (t >= 0 && t <= maxT) {
      const y = baoa + t * bard;
      if (y >= 0 && y <= baba) {
        bestT = t;
      }
    }
  }

  const tCapA = intersectRaySphere(ox, oy, oz, dx, dy, dz, ax, ay, az, radius, maxT);
  if (tCapA >= 0 && tCapA < bestT) {
    bestT = tCapA;
  }

  const tCapB = intersectRaySphere(ox, oy, oz, dx, dy, dz, bx, by, bz, radius, maxT);
  if (tCapB >= 0 && tCapB < bestT) {
    bestT = tCapB;
  }

  return bestT <= maxT ? bestT : -1;
}

function wrapAngleDelta(target: number, current: number): number {
  let diff = target - current;
  while (diff > Math.PI) diff -= Math.PI * 2;
  while (diff < -Math.PI) diff += Math.PI * 2;
  return diff;
}

// ============================================================================
// ZombieManager
// ============================================================================

export class ZombieManager {
  zombies: ZombieEntity[] = [];
  round = 0;
  zombiesToSpawn = 0;
  isHellhoundRound = false;
  roundActive = false;
  betweenRoundTimer = 0;

  private readonly scene: THREE.Scene;
  private readonly mapDef: MapDefinition;
  private readonly navGrid: NavGrid;
  private readonly geos: SharedGeometries;
  private assets: LoadedAssets | null = null;

  private difficulty: DifficultyMode = 'classic';
  private nextZombieId = 1;
  private spawnTimer = 0;
  private brutesRemainingToSpawn = 0;
  private pendingBossKind: BossKind | null = null;
  private bossSpawnDelay = 0;
  private groanTimer = 2.5;
  private pendingLastHellhoundDeathPos: THREE.Vector3 | null = null;
  private pendingBossEvents: BossEvent[] = [];
  private pendingBossKilledPositions: THREE.Vector3[] = [];
  private lastMonkeyBombActive = false;

  private readonly rigs = new Map<number, ZombieRig>();
  private readonly extras = new Map<number, ZombieExtraState>();
  private readonly barrierMapCache = new Map<string, BarrierWindowRuntime>();

  // Scratch vectors to minimize GC churn in update/raycast loops
  private readonly tmpVecA = new THREE.Vector3();
  private readonly tmpVecB = new THREE.Vector3();

  constructor(scene: THREE.Scene, mapDef: MapDefinition, navGrid: NavGrid) {
    this.scene = scene;
    this.mapDef = mapDef;
    this.navGrid = navGrid;
    this.geos = {
      box: new THREE.BoxGeometry(1, 1, 1),
      sphere: new THREE.SphereGeometry(0.5, 10, 8),
      cyl: new THREE.CylinderGeometry(0.5, 0.5, 1, 8),
      wardenCrown: new THREE.TorusGeometry(0.48, 0.08, 10, 24),
    };
  }

  public dispose(): void {
    this.reset('classic');
    this.geos.box.dispose();
    this.geos.sphere.dispose();
    this.geos.cyl.dispose();
    this.geos.wardenCrown.dispose();
  }

  public setAssets(assets: LoadedAssets): void {
    this.assets = assets;

    // Hot-swap any already-active procedural zombies/bosses to real Blender GLB models seamlessly
    for (let i = 0; i < this.zombies.length; i++) {
      const z = this.zombies[i];
      if (z.state === 'dying' || z.countedDead) {
        continue;
      }
      const existingRig = this.rigs.get(z.id);
      if (existingRig && existingRig.isGlb) {
        continue;
      }

      const built =
        z.kind === 'hellhound'
          ? this.buildHellhoundMesh()
          : isBossKind(z.kind)
            ? this.buildBossMesh(z.kind)
            : this.buildHumanoidMesh(z.kind);

      if (!built.rig.isGlb) {
        // Still procedural (asset missing for this kind) — discard new build
        for (let m = 0; m < built.rig.disposableMaterials.length; m++) {
          built.rig.disposableMaterials[m].dispose();
        }
        continue;
      }

      // Remove old procedural mesh & dispose its materials
      this.scene.remove(z.mesh);
      if (existingRig) {
        for (let m = 0; m < existingRig.disposableMaterials.length; m++) {
          existingRig.disposableMaterials[m].dispose();
        }
      }

      const extra = this.extras.get(z.id);
      const baseScale = built.baseScale;
      if (extra) {
        extra.baseScale = baseScale;
        extra.lastElementalVisual = 'none';
      }

      z.mesh = built.mesh;
      z.headMesh = built.headMesh;
      z.eyeMeshes = built.eyeMeshes;
      z.mesh.position.copy(z.position);
      z.mesh.rotation.y = z.rotationY;
      z.mesh.scale.setScalar(z.state === 'spawning' ? 0.25 * baseScale : baseScale);
      this.rigs.set(z.id, built.rig);
      this.scene.add(z.mesh);

      // Re-apply runtime visual damage states
      if (!z.hasHead) {
        this.popZombieHead(z);
      }
      if (z.kind === 'brute' && z.armorHp <= 0) {
        this.shatterBruteHelmet(z);
      }
      if (isBossKind(z.kind) && z.armorHp <= 0) {
        this.shatterBossFaceplate(z);
      }
      if (z.kind === 'crawler') {
        this.applyCrawlerRigPose(z, built.rig);
      }
    }
  }

  reset(difficulty: DifficultyMode): void {
    for (let i = 0; i < this.zombies.length; i++) {
      this.removeZombieResources(this.zombies[i]);
    }
    this.zombies = [];
    this.rigs.clear();
    this.extras.clear();

    this.difficulty = difficulty;
    this.round = 0;
    this.zombiesToSpawn = 0;
    this.brutesRemainingToSpawn = 0;
    this.pendingBossKind = null;
    this.bossSpawnDelay = 0;
    this.isHellhoundRound = false;
    this.roundActive = false;
    this.betweenRoundTimer = 0;
    this.spawnTimer = 0;
    this.groanTimer = 2.0;
    this.pendingLastHellhoundDeathPos = null;
    this.pendingBossEvents = [];
    this.pendingBossKilledPositions = [];
    this.lastMonkeyBombActive = false;
    this.nextZombieId = 1;
  }

  private squadModeEnabled = false;

  setSquadMode(enabled: boolean): void {
    this.squadModeEnabled = enabled;
  }

  spawnAmbushWave(
    zone: ZoneId,
    center: THREE.Vector3,
    count: number,
    includeBoss: BossKind | null = null
  ): void {
    const baseHp = Math.round(
      calculateZombieHealth(Math.max(2, this.round), this.difficulty) *
        (this.squadModeEnabled ? 1.08 : 1.0)
    );
    const speedBonus = this.difficulty === 'hardcore' ? 1.1 : 1.0;
    const cap = this.squadModeEnabled ? MAX_ACTIVE_ZOMBIES_SQUAD : MAX_ACTIVE_ZOMBIES;
    for (let i = 0; i < count; i++) {
      if (this.getAliveCount() >= cap) break;
      const ang = (i / Math.max(1, count)) * Math.PI * 2 + Math.random() * 0.5;
      const dist = 6.5 + Math.random() * 4.0;
      const snapped = this.navGrid.nearestWalkable(
        center.x + Math.cos(ang) * dist,
        center.z + Math.sin(ang) * dist
      );
      const kind: ZombieKind = i % 3 === 0 ? 'sprinter' : 'runner';
      this.createZombieEntity(
        kind,
        zone,
        null,
        new THREE.Vector3(snapped.x, 0, snapped.z),
        baseHp,
        speedBonus,
        'spawning'
      );
    }
    if (includeBoss) {
      const snapped = this.navGrid.nearestWalkable(center.x, center.z - 6.0);
      this.createZombieEntity(
        includeBoss,
        zone,
        null,
        new THREE.Vector3(snapped.x, 0, snapped.z),
        baseHp,
        speedBonus,
        'chasing'
      );
    }
  }

  fryZombiesInBox(
    minX: number,
    maxX: number,
    minZ: number,
    maxZ: number,
    dt: number,
    doublePoints: boolean
  ): ZombieDamageResult[] {
    const kills: ZombieDamageResult[] = [];
    for (let i = 0; i < this.zombies.length; i++) {
      const z = this.zombies[i];
      if (z.countedDead || z.state === 'dying') continue;
      if (z.position.x >= minX && z.position.x <= maxX && z.position.z >= minZ && z.position.z <= maxZ) {
        const dmg = z.isBoss ? Math.round(420 * dt) : Math.round(1800 * dt);
        if (dmg > 0) {
          const res = this.applyDamageToZombie(z, {
            rawDamage: dmg,
            isHeadshot: false,
            isMelee: false,
            instaKill: false,
            doublePoints,
            makeCrawlers: false,
            bypassArmorMitigation: true,
          });
          if (res.killed) kills.push(res);
        }
      }
    }
    return kills;
  }

  startRound(round: number, _unlockedZones: Set<ZoneId>, _barriers: BarrierWindowRuntime[]): void {
    this.round = Math.max(1, Math.floor(round));
    this.isHellhoundRound = isHellhoundRoundNumber(this.round);
    const rawCount = calculateRoundZombieCount(this.round, this.isHellhoundRound);
    this.zombiesToSpawn = this.squadModeEnabled ? Math.round(rawCount * 1.35) : rawCount;

    const bossKind = getBossKindForRound(this.round);
    this.pendingBossKind = bossKind;
    this.bossSpawnDelay = bossKind ? 1.8 : 0;

    // Regular Brutes spawn modestly on non-boss, non-hellhound rounds >= 10 (1-2 per round)
    if (!this.isHellhoundRound && !bossKind && this.round >= 10) {
      this.brutesRemainingToSpawn = this.round >= 16 ? 2 : 1;
    } else {
      this.brutesRemainingToSpawn = 0;
    }

    this.roundActive = true;
    this.betweenRoundTimer = 0;
    this.spawnTimer = this.isHellhoundRound ? 1.4 : 1.0;
    this.pendingLastHellhoundDeathPos = null;
    this.pendingBossEvents = [];
    this.pendingBossKilledPositions = [];
  }

  spawnBoss(
    kind: BossKind,
    playerPos: THREE.Vector3,
    unlockedZones: Set<ZoneId>,
    forcedSpawn?: { pos: THREE.Vector3; zone: ZoneId }
  ): ZombieEntity {
    if (this.pendingBossKind === kind) {
      this.pendingBossKind = null;
    }
    const baseHp = calculateZombieHealth(Math.max(1, this.round), this.difficulty);
    const speedBonus = this.difficulty === 'hardcore' ? 1.1 : 1.0;
    const spawn = forcedSpawn
      ? (() => {
          const snapped = this.navGrid.nearestWalkable(forcedSpawn.pos.x, forcedSpawn.pos.z);
          return {
            pos: new THREE.Vector3(snapped.x, 0, snapped.z),
            zone: forcedSpawn.zone,
          };
        })()
      : this.pickBossSpawn(playerPos, unlockedZones);
    const boss = this.createZombieEntity(
      kind,
      spawn.zone,
      null,
      spawn.pos,
      baseHp,
      speedBonus,
      'chasing'
    );
    this.faceTarget(boss, playerPos.x, playerPos.z, 1.0);
    boss.mesh.rotation.y = boss.rotationY;
    return boss;
  }

  getActiveBossState(): BossHUDState | null {
    for (let i = 0; i < this.zombies.length; i++) {
      const z = this.zombies[i];
      if (z.countedDead || z.state === 'dying' || !z.isBoss || !isBossKind(z.kind)) {
        continue;
      }
      const extra = this.extras.get(z.id);
      return {
        name:
          z.bossName ??
          (z.kind === 'lazarus_warden'
            ? 'THE LAZARUS WARDEN'
            : z.kind === 'panzer_soldat'
              ? 'KRIEG-09'
              : 'SUBJECT ZERO'),
        subtitle:
          z.bossSubtitle ??
          (z.kind === 'lazarus_warden'
            ? 'OVERDRIVE BIO-TITAN (RAID BOSS)'
            : z.kind === 'panzer_soldat'
              ? 'PANZER SOLDAT'
              : 'TESLA ABOMINATION'),
        kind: z.kind,
        hp: Math.max(0, Math.round(z.hp)),
        maxHp: z.maxHp,
        armorHp: Math.max(0, Math.round(z.armorHp)),
        maxArmorHp: z.maxArmorHp ?? 0,
        phase: z.bossPhase ?? 1,
        weakpointExposed: Boolean(z.weakpointBroken || z.armorHp <= 0 || z.stunTimer > 0),
        telegraphLabel: extra?.boss?.telegraphLabel ?? null,
      };
    }
    return null;
  }

  update(
    dt: number,
    playerPos: THREE.Vector3,
    playerDowned: boolean,
    unlockedZones: Set<ZoneId>,
    barriers: BarrierWindowRuntime[],
    colliders: AABB[],
    audio: IAudioEngine,
    options?: ZombieUpdateOptions
  ): ZombieUpdateResult {
    const safeDt = Math.min(Math.max(dt, 0), 0.1);
    const playerHits: Array<{ damage: number; from: THREE.Vector3; knockback?: number }> = [];
    const squadHits: Array<{ targetIndex: number; damage: number; from: THREE.Vector3; knockback?: number }> = [];
    const barrierTornPositions: THREE.Vector3[] = [];
    const hellhoundSpawnPositions: THREE.Vector3[] = [];
    const bossEvents: BossEvent[] = [];
    const elementalKillResults: ZombieDamageResult[] = [];
    let roundCompleted = false;
    let nextRoundReady = false;
    let bossSpawnedKind: BossKind | null = null;

    if (this.pendingBossEvents.length > 0) {
      for (let i = 0; i < this.pendingBossEvents.length; i++) {
        bossEvents.push(this.pendingBossEvents[i]);
      }
      this.pendingBossEvents = [];
    }

    const monkeyBombPos = options?.monkeyBombPos ?? null;
    const monkeyActive = monkeyBombPos !== null;
    if (monkeyActive !== this.lastMonkeyBombActive) {
      this.lastMonkeyBombActive = monkeyActive;
      for (let i = 0; i < this.zombies.length; i++) {
        const z = this.zombies[i];
        if (!z.isBoss && !z.countedDead && z.state !== 'dying') {
          z.pathRepathTimer = 0;
        }
      }
    }

    // 1. Spawn scheduled round boss once entry delay elapses
    if (this.roundActive && this.pendingBossKind !== null) {
      this.bossSpawnDelay -= safeDt;
      if (this.bossSpawnDelay <= 0) {
        const kind = this.pendingBossKind;
        this.pendingBossKind = null;
        this.spawnBoss(kind, playerPos, unlockedZones);
        bossSpawnedKind = kind;
        audio.playBossCue?.('spawn');
      }
    }

    // 1b. Spawn new zombies if round is active and below active cap
    if (this.roundActive && this.zombiesToSpawn > 0) {
      const cap = this.isHellhoundRound
        ? this.squadModeEnabled
          ? MAX_ACTIVE_HELLHOUNDS_SQUAD
          : MAX_ACTIVE_HELLHOUNDS
        : this.squadModeEnabled
          ? MAX_ACTIVE_ZOMBIES_SQUAD
          : MAX_ACTIVE_ZOMBIES;
      const aliveCount = this.getAliveCount();
      if (aliveCount < cap) {
        this.spawnTimer -= safeDt;
        if (this.spawnTimer <= 0) {
          const spawned = this.spawnNextZombie(playerPos, unlockedZones, barriers);
          if (spawned) {
            this.zombiesToSpawn--;
            if (spawned.kind === 'hellhound') {
              hellhoundSpawnPositions.push(spawned.position.clone());
              audio.playZombieGroan('hellhound');
            }
          }
          this.spawnTimer = this.computeSpawnInterval();
        }
      }
    }

    // Reuse cached lookup map for barriers by ID (zero per-frame Map allocation)
    const barrierMap = this.barrierMapCache;
    barrierMap.clear();
    for (let i = 0; i < barriers.length; i++) {
      barrierMap.set(barriers[i].def.id, barriers[i]);
    }

    // 2. Update every zombie entity
    for (let i = this.zombies.length - 1; i >= 0; i--) {
      const z = this.zombies[i];
      const rig = this.rigs.get(z.id);
      const extra = this.extras.get(z.id);
      if (!rig || !extra) {
        this.zombies.splice(i, 1);
        continue;
      }

      // Hit flash decay & elemental status visual overlay
      if (z.hitFlashTimer > 0) {
        z.hitFlashTimer = Math.max(0, z.hitFlashTimer - safeDt);
        this.applyHitFlashVisual(rig, z.hitFlashTimer);
        if (z.hitFlashTimer === 0) {
          extra.lastElementalVisual = 'none';
        }
      }

      // Dying animation and cleanup
      if (z.state === 'dying') {
        z.deathTimer -= safeDt;
        this.updateDyingZombie(z, rig, extra, safeDt, colliders);
        if (z.deathTimer <= 0) {
          this.removeZombieResources(z);
          this.zombies.splice(i, 1);
        }
        continue;
      }

      // Elemental status timers & Napalm Burst DoT ticks
      if (z.elementalStatus) {
        z.elementalStatus.timer -= safeDt;
        if (z.elementalStatus.kind === 'napalm_burst') {
          extra.dotTickTimer += safeDt;
          while (extra.dotTickTimer >= 0.4 && !z.countedDead) {
            extra.dotTickTimer -= 0.4;
            const rawDps = z.elementalStatus?.dps ?? Math.round(220 + Math.max(1, this.round) * 65);
            const effectiveDps = z.isBoss ? Math.min(rawDps, 420) : rawDps;
            const tickDmg = Math.max(1, Math.round(effectiveDps * 0.4));
            const dotRes = this.applyDamageToZombie(z, {
              rawDamage: tickDmg,
              isHeadshot: false,
              isMelee: false,
              instaKill: false,
              doublePoints: extra.napalmDoublePoints,
              makeCrawlers: false,
              bypassArmorMitigation: true,
            });
            if (dotRes.killed) {
              elementalKillResults.push(dotRes);
            }
          }
        }
        if (z.elementalStatus && z.elementalStatus.timer <= 0) {
          z.elementalStatus = null;
        }
      }

      if (z.countedDead) {
        continue;
      }

      if (z.hitFlashTimer <= 0) {
        const desiredElem: AmmoModId = z.elementalStatus?.kind ?? 'none';
        if (desiredElem !== extra.lastElementalVisual) {
          extra.lastElementalVisual = desiredElem;
          this.applyElementalVisual(rig, desiredElem);
        }
      }

      if (z.attackTimer > 0) {
        z.attackTimer = Math.max(0, z.attackTimer - safeDt);
      }
      if (z.stunTimer > 0) {
        z.stunTimer = Math.max(0, z.stunTimer - safeDt);
      }

      // Boss cooldowns, stagger window maintenance & Phase 2 Enrage triggers
      if (extra.boss) {
        const b = extra.boss;
        if (b.cooldown1 > 0) {
          b.cooldown1 = Math.max(0, b.cooldown1 - safeDt);
        }
        if (b.cooldown2 > 0) {
          b.cooldown2 = Math.max(0, b.cooldown2 - safeDt);
        }

        if (z.kind === 'tesla_abomination') {
          if (z.stunTimer <= 0 && z.armorHp > 0 && z.weakpointBroken) {
            z.weakpointBroken = false;
          }
          if (!b.enragedTriggered && z.hp < z.maxHp * 0.5) {
            z.bossPhase = 2;
            b.enragedTriggered = true;
            b.cooldown1 *= 0.8;
            b.cooldown2 *= 0.8;
            bossEvents.push({
              type: 'phase_enrage',
              pos: z.position.clone(),
              kind: 'tesla_abomination',
            });
            this.spawnEnrageCrawlers(z);
          }
        } else if (z.kind === 'panzer_soldat') {
          if (!b.enragedTriggered && (z.hp < z.maxHp * 0.5 || z.weakpointBroken)) {
            z.bossPhase = 2;
            b.enragedTriggered = true;
            b.cooldown1 *= 0.85;
            b.cooldown2 *= 0.85;
            bossEvents.push({
              type: 'phase_enrage',
              pos: z.position.clone(),
              kind: 'panzer_soldat',
            });
          }
        } else if (z.kind === 'lazarus_warden') {
          // 3-Phase Finale Raid Boss transitions (one-shot guarded per phase!)
          const curPhase = z.bossPhase ?? 1;
          if (curPhase === 1 && z.hp < z.maxHp * 0.66) {
            z.bossPhase = 2;
            z.armorHp = Math.round((z.maxArmorHp ?? 2000) * 0.65);
            z.weakpointBroken = false;
            bossEvents.push({
              type: 'phase_enrage',
              pos: z.position.clone(),
              kind: 'lazarus_warden',
            });
            this.spawnEnrageCrawlers(z);
          } else if (!b.phase3Triggered && curPhase <= 2 && z.hp < z.maxHp * 0.33) {
            z.bossPhase = 3;
            b.enragedTriggered = true;
            b.phase3Triggered = true;
            b.cooldown1 *= 0.72;
            b.cooldown2 *= 0.72;
            bossEvents.push({
              type: 'phase_enrage',
              pos: z.position.clone(),
              kind: 'lazarus_warden',
            });
            this.spawnEnrageCrawlers(z);
          }
        }
      }

      // Pick nearest valid squad target (supports Aether Shroud cloak & Frenzied Guard taunt!)
      let targetPos = playerPos;
      let targetDowned = playerDowned;
      let targetEyeY = options?.playerEyeY;
      let targetIndex = 0;
      const sqTargets = options?.squadTargets;
      if (sqTargets && sqTargets.length > 0) {
        let bestScore = Infinity;
        let chosen = sqTargets[0];
        for (let ti = 0; ti < sqTargets.length; ti++) {
          const st = sqTargets[ti];
          if (st.isDowned || st.isCloaked) continue;
          const d = Math.hypot(st.pos.x - z.position.x, st.pos.z - z.position.z);
          const score = d / Math.max(0.25, st.aggroPriority);
          if (score < bestScore) {
            bestScore = score;
            chosen = st;
          }
        }
        targetPos = chosen.pos;
        targetDowned = chosen.isDowned || chosen.isCloaked;
        targetEyeY = chosen.eyeY;
        targetIndex = chosen.index;
      }

      let dtForMove = safeDt;
      if (options?.slowField && !z.isBoss) {
        const sdx = z.position.x - options.slowField.x;
        const sdz = z.position.z - options.slowField.z;
        if (sdx * sdx + sdz * sdz <= options.slowField.radius * options.slowField.radius) {
          dtForMove = safeDt * options.slowField.factor;
        }
      }

      // Apply decaying knockback velocity when chasing/attacking
      if (
        (z.state === 'chasing' || z.state === 'attacking') &&
        (Math.abs(z.velocity.x) > 0.02 || Math.abs(z.velocity.z) > 0.02)
      ) {
        z.position.x += z.velocity.x * safeDt;
        z.position.z += z.velocity.z * safeDt;
        const drag = Math.exp(-6.5 * safeDt);
        z.velocity.x *= drag;
        z.velocity.z *= drag;
        this.resolveWallCollisions(z, colliders);
      }

      switch (z.state) {
        case 'spawning': {
          extra.spawnTimer -= safeDt;
          const progress = Math.max(0, Math.min(1, 1 - extra.spawnTimer / 0.55));
          const scale = (0.25 + 0.75 * progress) * extra.baseScale;
          z.mesh.scale.setScalar(scale);
          this.faceTarget(z, playerPos.x, playerPos.z, safeDt * 8);
          if (extra.spawnTimer <= 0) {
            z.mesh.scale.setScalar(extra.baseScale);
            z.state = 'chasing';
            z.pathRepathTimer = 0;
          }
          break;
        }

        case 'approaching_barrier': {
          const barrier = z.barrierId ? barrierMap.get(z.barrierId) : undefined;
          if (!barrier) {
            z.state = 'chasing';
            z.pathRepathTimer = 0;
            break;
          }
          const targetX = barrier.def.approachPos.x;
          const targetZ = barrier.def.approachPos.z;
          const dx = targetX - z.position.x;
          const dz = targetZ - z.position.z;
          const dist = Math.hypot(dx, dz);

          if (dist <= 0.32) {
            z.position.x = targetX;
            z.position.z = targetZ;
            z.rotationY = Math.atan2(barrier.def.normalX, barrier.def.normalZ);
            if (barrier.planks > 0) {
              z.state = 'tearing_barrier';
              z.tearTimer = 0.65;
            } else {
              z.state = 'vaulting_barrier';
              z.vaultProgress = 0;
            }
          } else {
            const cryoMult = z.elementalStatus?.kind === 'cryofreeze' ? 0.6 : 1.0;
            const moveStep = Math.min(dist, z.speed * cryoMult * safeDt);
            z.position.x += (dx / dist) * moveStep;
            z.position.z += (dz / dist) * moveStep;
            this.faceTarget(z, targetX, targetZ, safeDt * 7);
          }
          break;
        }

        case 'tearing_barrier': {
          const barrier = z.barrierId ? barrierMap.get(z.barrierId) : undefined;
          if (!barrier) {
            z.state = 'chasing';
            z.pathRepathTimer = 0;
            break;
          }
          const desiredYaw = Math.atan2(barrier.def.normalX, barrier.def.normalZ);
          z.rotationY += wrapAngleDelta(desiredYaw, z.rotationY) * Math.min(1, safeDt * 8);

          if (barrier.planks <= 0) {
            z.state = 'vaulting_barrier';
            z.vaultProgress = 0;
            break;
          }

          if (z.stunTimer <= 0) {
            z.tearTimer -= safeDt;
          }

          if (z.tearTimer <= 0) {
            if (barrier.planks > 0) {
              barrier.planks = Math.max(0, barrier.planks - 1);
              for (let p = 0; p < barrier.plankMeshes.length; p++) {
                barrier.plankMeshes[p].visible = p < barrier.planks;
              }
              barrier.lastTornAt = typeof performance !== 'undefined' ? performance.now() * 0.001 : Date.now() * 0.001;
              audio.playBarrierTear();
              barrierTornPositions.push(new THREE.Vector3(barrier.def.x, 1.35, barrier.def.z));
            }
            z.tearTimer = 1.3;
            if (barrier.planks <= 0) {
              z.state = 'vaulting_barrier';
              z.vaultProgress = 0;
            }
          }
          break;
        }

        case 'vaulting_barrier': {
          const barrier = z.barrierId ? barrierMap.get(z.barrierId) : undefined;
          if (!barrier) {
            z.position.y = 0;
            z.state = 'chasing';
            z.pathRepathTimer = 0;
            break;
          }
          // If the player boarded the window right as the zombie started vaulting, return to tearing
          if (z.vaultProgress < 0.12 && barrier.planks > 0) {
            z.position.y = 0;
            z.state = 'tearing_barrier';
            z.tearTimer = 0.85;
            break;
          }

          const vaultDuration = z.kind === 'brute' ? 1.25 : z.kind === 'crawler' ? 1.45 : 0.92;
          z.vaultProgress += safeDt / vaultDuration;
          const t = Math.min(1, z.vaultProgress);

          const startPos = barrier.def.approachPos;
          const endPos = barrier.def.insidePos;
          z.position.x = startPos.x + (endPos.x - startPos.x) * t;
          z.position.z = startPos.z + (endPos.z - startPos.z) * t;
          z.position.y = Math.sin(t * Math.PI) * (z.kind === 'crawler' ? 0.72 : 0.85);

          const desiredYaw = Math.atan2(barrier.def.normalX, barrier.def.normalZ);
          z.rotationY += wrapAngleDelta(desiredYaw, z.rotationY) * Math.min(1, safeDt * 9);

          if (t >= 1) {
            z.position.set(endPos.x, 0, endPos.z);
            z.zone = barrier.def.zone;
            z.state = 'chasing';
            z.pathRepathTimer = 0;
            extra.lastStuckCheckPos.copy(z.position);
            extra.stuckTimer = 0;
          }
          break;
        }

        case 'chasing': {
          this.updateChasingZombie(
            z,
            extra,
            dtForMove,
            targetPos,
            targetDowned,
            colliders,
            audio,
            monkeyBombPos,
            bossEvents,
            targetEyeY
          );
          break;
        }

        case 'attacking': {
          const preLen = playerHits.length;
          this.updateAttackingZombie(z, extra, safeDt, targetPos, targetDowned, colliders, playerHits);
          if (playerHits.length > preLen) {
            for (let hi = preLen; hi < playerHits.length; hi++) {
              squadHits.push({ targetIndex, ...playerHits[hi] });
            }
            if (targetIndex !== 0) {
              playerHits.length = preLen;
            }
          }
          break;
        }

        case 'boss_special': {
          this.updateBossSpecial(
            z,
            extra,
            safeDt,
            targetPos,
            targetDowned,
            colliders,
            audio,
            playerHits,
            squadHits,
            bossEvents,
            targetEyeY,
            sqTargets
          );
          break;
        }
      }

      // Sync 3D transform and animate articulated limbs
      z.mesh.position.copy(z.position);
      z.mesh.rotation.y = z.rotationY;
      this.animateRig(z, rig, extra, safeDt);
    }

    // 3. Ambient zombie groans (throttled globally)
    if (this.getAliveCount() > 0) {
      this.groanTimer -= safeDt;
      if (this.groanTimer <= 0) {
        this.groanTimer = this.isHellhoundRound ? 1.8 + Math.random() * 1.8 : 2.2 + Math.random() * 2.5;
        const candidate = this.pickGroaningZombie(playerPos);
        if (candidate) {
          audio.playZombieGroan(candidate.kind);
        }
      }
    }

    // 4. Round progression & between-round countdown
    if (
      this.roundActive &&
      this.zombiesToSpawn === 0 &&
      this.pendingBossKind === null &&
      this.getAliveCount() === 0
    ) {
      this.roundActive = false;
      this.betweenRoundTimer = BETWEEN_ROUND_DURATION;
      roundCompleted = true;
    } else if (!this.roundActive && this.betweenRoundTimer > 0) {
      this.betweenRoundTimer = Math.max(0, this.betweenRoundTimer - safeDt);
      if (this.betweenRoundTimer === 0) {
        nextRoundReady = true;
      }
    }

    const lastHellhoundDeathPos = this.pendingLastHellhoundDeathPos;
    this.pendingLastHellhoundDeathPos = null;

    const bossKilledPositions = this.pendingBossKilledPositions;
    this.pendingBossKilledPositions = [];
    if (bossKilledPositions.length > 0) {
      audio.playBossCue?.('defeated');
    }

    if (this.pendingBossEvents.length > 0) {
      for (let i = 0; i < this.pendingBossEvents.length; i++) {
        bossEvents.push(this.pendingBossEvents[i]);
      }
      this.pendingBossEvents = [];
    }

    return {
      playerHits,
      squadHits,
      barrierTornPositions,
      roundCompleted,
      nextRoundReady,
      hellhoundSpawnPositions,
      lastHellhoundDeathPos,
      bossEvents,
      bossKilledPositions,
      bossSpawnedKind,
      elementalKillResults,
    };
  }

  damageZombieByRay(
    origin: THREE.Vector3,
    direction: THREE.Vector3,
    range: number,
    damage: number,
    headshotMult: number,
    penetration: number,
    instaKill: boolean,
    doublePoints: boolean,
    colliders: AABB[],
    deadshotActive = false
  ): { results: ZombieDamageResult[]; hitPoint: THREE.Vector3 | null; hitWorld: boolean } {
    const dir = this.tmpVecA.copy(direction);
    const dirLenSq = dir.lengthSq();
    if (dirLenSq < 1e-10 || range <= 0) {
      return { results: [], hitPoint: null, hitWorld: false };
    }
    dir.multiplyScalar(1 / Math.sqrt(dirLenSq));

    const ox = origin.x;
    const oy = origin.y;
    const oz = origin.z;
    const dx = dir.x;
    const dy = dir.y;
    const dz = dir.z;

    // 1. Find closest world collider blocking bullets (plus ground plane y = 0)
    let wallDist: number | null = null;
    for (let i = 0; i < colliders.length; i++) {
      const col = colliders[i];
      if (col.blocksBullets === false) {
        continue;
      }
      const limit = wallDist !== null ? wallDist : range;
      const t = intersectRayAABB(ox, oy, oz, dx, dy, dz, limit, col);
      if (t >= 0 && (wallDist === null || t < wallDist)) {
        wallDist = t;
      }
    }

    if (dy < -1e-6 && oy > 0) {
      const tFloor = -oy / dy;
      if (tFloor >= 0 && tFloor <= range && (wallDist === null || tFloor < wallDist)) {
        wallDist = tFloor;
      }
    }

    const maxDist = wallDist !== null ? wallDist : range;

    // 2. Test all living zombies against BOTH head/weakpoint spheres and body capsule
    const candidates: ZombieHitCandidate[] = [];
    for (let i = 0; i < this.zombies.length; i++) {
      const z = this.zombies[i];
      if (z.state === 'dying' || z.countedDead) {
        continue;
      }

      const hit = this.raycastZombieHitbox(z, ox, oy, oz, dx, dy, dz, maxDist);
      if (hit) {
        candidates.push({
          zombie: z,
          t: hit.t,
          isHeadshot: hit.isHeadshot,
        });
      }
    }

    if (candidates.length === 0) {
      if (wallDist !== null) {
        return {
          results: [],
          hitPoint: new THREE.Vector3(ox + dx * wallDist, oy + dy * wallDist, oz + dz * wallDist),
          hitWorld: true,
        };
      }
      return { results: [], hitPoint: null, hitWorld: false };
    }

    // Sort front-to-back along the ray
    candidates.sort((a, b) => a.t - b.t);

    const maxTargets = Math.max(1, Math.floor(penetration));
    const hitsToProcess = Math.min(maxTargets, candidates.length);
    const results: ZombieDamageResult[] = [];
    let lastHitT = candidates[0].t;

    for (let i = 0; i < hitsToProcess; i++) {
      const cand = candidates[i];
      lastHitT = cand.t;
      const res = this.applyDamageToZombie(cand.zombie, {
        rawDamage: damage,
        headshotMult,
        deadshotActive,
        isHeadshot: cand.isHeadshot,
        isMelee: false,
        instaKill,
        doublePoints,
        makeCrawlers: false,
        knockbackDir: dir,
        knockbackForce: cand.isHeadshot ? 2.4 : 1.5,
      });
      results.push(res);
    }

    const stoppedInZombie = hitsToProcess >= maxTargets;
    const hitWorld = !stoppedInZombie && wallDist !== null;
    const finalT = hitWorld && wallDist !== null ? wallDist : lastHitT;
    const hitPoint = new THREE.Vector3(ox + dx * finalT, oy + dy * finalT, oz + dz * finalT);

    return { results, hitPoint, hitWorld };
  }

  damageZombiesInRadius(
    center: THREE.Vector3,
    radius: number,
    maxDamage: number,
    instaKill: boolean,
    doublePoints: boolean,
    makeCrawlers: boolean,
    knockback = 6.0
  ): ZombieDamageResult[] {
    const results: ZombieDamageResult[] = [];
    if (radius <= 0) {
      return results;
    }

    for (let i = 0; i < this.zombies.length; i++) {
      const z = this.zombies[i];
      if (z.state === 'dying' || z.countedDead) {
        continue;
      }

      const clampedY = Math.max(z.position.y, Math.min(center.y, z.position.y + z.bodyHeight));
      const dx = z.position.x - center.x;
      const dy = clampedY - center.y;
      const dz = z.position.z - center.z;
      const dist = Math.hypot(dx, dy, dz);
      const effectiveRange = radius + z.bodyRadius;

      if (dist > effectiveRange) {
        continue;
      }

      const falloff = Math.max(0.25, 1 - dist / effectiveRange);
      const dmg = maxDamage * falloff;

      const pushDir = this.tmpVecB.set(dx, 0, dz);
      if (pushDir.lengthSq() < 1e-6) {
        pushDir.set(Math.random() - 0.5, 0, Math.random() - 0.5);
      }
      pushDir.normalize();

      const res = this.applyDamageToZombie(z, {
        rawDamage: dmg,
        isHeadshot: false,
        isMelee: false,
        instaKill,
        doublePoints,
        makeCrawlers,
        knockbackDir: pushDir,
        knockbackForce: knockback * falloff,
      });
      results.push(res);
    }

    return results;
  }

  damageZombiesInCone(
    origin: THREE.Vector3,
    forward: THREE.Vector3,
    range: number,
    halfAngleRad: number,
    damage: number,
    instaKill: boolean,
    doublePoints: boolean,
    knockback: number
  ): ZombieDamageResult[] {
    const results: ZombieDamageResult[] = [];
    const fwd = this.tmpVecA.copy(forward);
    if (fwd.lengthSq() < 1e-10 || range <= 0) {
      return results;
    }
    fwd.normalize();
    const cosHalf = Math.cos(halfAngleRad);

    for (let i = 0; i < this.zombies.length; i++) {
      const z = this.zombies[i];
      if (z.state === 'dying' || z.countedDead) {
        continue;
      }

      const tx = z.position.x - origin.x;
      const ty = z.position.y + z.bodyHeight * 0.5 - origin.y;
      const tz = z.position.z - origin.z;
      const dist = Math.hypot(tx, ty, tz);

      if (dist > range + z.bodyRadius) {
        continue;
      }

      if (dist > 0.75) {
        const dot = (tx * fwd.x + ty * fwd.y + tz * fwd.z) / dist;
        if (dot < cosHalf) {
          continue;
        }
      }

      const falloff = Math.max(0.45, 1 - (dist / (range + z.bodyRadius)) * 0.45);
      const pushDir = this.tmpVecB.set(fwd.x, 0, fwd.z);
      if (pushDir.lengthSq() < 1e-6) {
        pushDir.set(tx, 0, tz);
      }
      if (pushDir.lengthSq() > 1e-6) {
        pushDir.normalize();
      }

      const res = this.applyDamageToZombie(z, {
        rawDamage: damage * falloff,
        isHeadshot: false,
        isMelee: false,
        instaKill,
        doublePoints,
        makeCrawlers: false,
        knockbackDir: pushDir,
        knockbackForce: knockback * (0.65 + 0.35 * falloff),
      });
      results.push(res);
    }

    return results;
  }

  meleeCheck(
    origin: THREE.Vector3,
    forward: THREE.Vector3,
    range: number,
    damage: number,
    instaKill: boolean,
    doublePoints: boolean
  ): ZombieDamageResult | null {
    const fwd = this.tmpVecA.copy(forward);
    if (fwd.lengthSq() < 1e-10 || range <= 0) {
      return null;
    }
    fwd.normalize();

    let bestZombie: ZombieEntity | null = null;
    let bestScore = Infinity;

    for (let i = 0; i < this.zombies.length; i++) {
      const z = this.zombies[i];
      if (z.state === 'dying' || z.countedDead) {
        continue;
      }

      const tx = z.position.x - origin.x;
      const ty = z.position.y + z.bodyHeight * 0.55 - origin.y;
      const tz = z.position.z - origin.z;
      const horizDist = Math.hypot(tx, tz);
      const dist = Math.hypot(tx, ty, tz);

      if (horizDist > range + z.bodyRadius || Math.abs(ty) > 1.85) {
        continue;
      }

      let dot = 1;
      if (dist > 0.45) {
        dot = (tx * fwd.x + ty * fwd.y + tz * fwd.z) / dist;
        if (dot < 0.45) {
          continue;
        }
      }

      // Prefer closest target closest to crosshair center
      const score = dist - dot * 0.35;
      if (score < bestScore) {
        bestScore = score;
        bestZombie = z;
      }
    }

    if (!bestZombie) {
      return null;
    }

    const pushDir = this.tmpVecB.set(fwd.x, 0, fwd.z);
    if (pushDir.lengthSq() > 1e-6) {
      pushDir.normalize();
    }

    return this.applyDamageToZombie(bestZombie, {
      rawDamage: damage,
      isHeadshot: false,
      isMelee: true,
      instaKill,
      doublePoints,
      makeCrawlers: false,
      knockbackDir: pushDir,
      knockbackForce: 3.8,
    });
  }

  applyChainLightning(
    startZombie: ZombieEntity,
    maxTargets: number,
    baseDamage: number,
    isWonder: boolean,
    doublePoints: boolean
  ): ChainLightningResult {
    const results: ZombieDamageResult[] = [];
    const arcPoints: THREE.Vector3[] = [
      new THREE.Vector3(
        startZombie.position.x,
        startZombie.position.y + startZombie.bodyHeight * 0.6,
        startZombie.position.z
      ),
    ];
    const visited = new Set<number>([startZombie.id]);
    const targetLimit = Math.max(1, Math.floor(maxTargets));
    const chainRadius = 6.5;
    let hitCount = 0;

    const shockTarget = (target: ZombieEntity): ZombieDamageResult => {
      const effectiveRaw = target.isBoss
        ? isWonder
          ? 2600
          : Math.min(baseDamage, 2600)
        : baseDamage;

      const res = this.applyDamageToZombie(target, {
        rawDamage: effectiveRaw,
        isHeadshot: false,
        isMelee: false,
        instaKill: false,
        doublePoints,
        makeCrawlers: false,
        bypassArmorMitigation: true,
      });

      if (!res.killed) {
        target.stunTimer = Math.max(target.stunTimer, target.isBoss ? 1.4 : 1.5);
        target.elementalStatus = { kind: 'dead_wire', timer: 1.5 };
      }
      return res;
    };

    // Shock the initial target if it is still alive
    if (!startZombie.countedDead && startZombie.state !== 'dying') {
      results.push(shockTarget(startZombie));
      hitCount++;
    }

    let current = startZombie;
    while (hitCount < targetLimit) {
      let nearest: ZombieEntity | null = null;
      let nearestDist = chainRadius;

      for (let i = 0; i < this.zombies.length; i++) {
        const cand = this.zombies[i];
        if (visited.has(cand.id) || cand.countedDead || cand.state === 'dying') {
          continue;
        }
        const d = Math.hypot(
          cand.position.x - current.position.x,
          cand.position.z - current.position.z
        );
        if (d <= nearestDist) {
          nearestDist = d;
          nearest = cand;
        }
      }

      if (!nearest) {
        break;
      }

      visited.add(nearest.id);
      arcPoints.push(
        new THREE.Vector3(
          nearest.position.x,
          nearest.position.y + nearest.bodyHeight * 0.6,
          nearest.position.z
        )
      );
      results.push(shockTarget(nearest));
      hitCount++;
      current = nearest;
    }

    return { results, arcPoints };
  }

  applyElementalStatus(
    z: ZombieEntity,
    mod: Exclude<AmmoModId, 'none'>,
    round: number,
    doublePoints: boolean
  ): ElementalProcResult {
    const r = Math.max(1, Math.floor(round));

    switch (mod) {
      case 'dead_wire': {
        const dmg = 650 + r * 140;
        const chain = this.applyChainLightning(z, 4, dmg, false, doublePoints);
        return {
          extraResults: chain.results,
          arcPoints: chain.arcPoints,
        };
      }

      case 'cryofreeze': {
        if (z.countedDead || z.state === 'dying') {
          return { extraResults: [] };
        }
        z.elementalStatus = { kind: 'cryofreeze', timer: 3.5 };
        // Extra frostbite vulnerability burst on Hellhounds & Panzer Soldat
        if (z.kind === 'hellhound' || z.kind === 'panzer_soldat') {
          const cryoBurst = Math.round(320 + r * 70);
          const res = this.applyDamageToZombie(z, {
            rawDamage: cryoBurst,
            isHeadshot: false,
            isMelee: false,
            instaKill: false,
            doublePoints,
            makeCrawlers: false,
            bypassArmorMitigation: true,
          });
          return { extraResults: [res] };
        }
        return { extraResults: [] };
      }

      case 'napalm_burst': {
        const dps = Math.round(220 + r * 65);
        if (!z.countedDead && z.state !== 'dying') {
          z.elementalStatus = { kind: 'napalm_burst', timer: 4.0, dps };
          const extra = this.extras.get(z.id);
          if (extra) {
            extra.dotTickTimer = 0;
            extra.napalmDoublePoints = doublePoints;
          }
        } else {
          this.spreadNapalm(z.position, z.id, dps, doublePoints);
        }
        return { extraResults: [] };
      }

      case 'shatter_blast': {
        const shockwavePos = new THREE.Vector3(z.position.x, z.position.y + 0.9, z.position.z);
        const blastRadius = 3.4;
        const blastDamage = 500 + r * 110;
        const armorBrokenIds = new Set<number>();

        // Strip up to 100% of Brute / Boss armor on primary target and targets in blast radius
        for (let i = 0; i < this.zombies.length; i++) {
          const cand = this.zombies[i];
          if (cand.countedDead || cand.state === 'dying' || cand.armorHp <= 0) {
            continue;
          }
          const d = Math.hypot(
            cand.position.x - shockwavePos.x,
            cand.position.z - shockwavePos.z
          );
          if (cand.id === z.id || d <= blastRadius + cand.bodyRadius) {
            cand.armorHp = 0;
            armorBrokenIds.add(cand.id);
            if (cand.kind === 'brute') {
              this.shatterBruteHelmet(cand);
            } else if (isBossKind(cand.kind)) {
              this.triggerBossArmorBreak(cand);
            }
          }
        }

        const extraResults = this.damageZombiesInRadius(
          shockwavePos,
          blastRadius,
          blastDamage,
          false,
          doublePoints,
          false,
          8.5
        );
        for (let i = 0; i < extraResults.length; i++) {
          if (armorBrokenIds.has(extraResults[i].zombie.id)) {
            extraResults[i].armorBroken = true;
          }
        }

        return { extraResults, shockwavePos };
      }
    }
  }

  killAllForNuke(_doublePoints: boolean): { count: number; positions: THREE.Vector3[] } {
    const positions: THREE.Vector3[] = [];
    let count = 0;

    for (let i = 0; i < this.zombies.length; i++) {
      const z = this.zombies[i];
      if (z.state === 'dying' || z.countedDead) {
        continue;
      }
      if (z.isBoss) {
        // Bosses resist Nuke instant-death: suffer capped non-lethal chunk damage + brief stagger
        const chunk = Math.min(Math.max(0, z.hp - 1), Math.round(z.maxHp * 0.12));
        if (chunk > 0) {
          z.hp -= chunk;
          z.hitFlashTimer = 0.2;
        }
        z.stunTimer = Math.max(z.stunTimer, 1.2);
        positions.push(z.position.clone());
        continue;
      }
      positions.push(z.position.clone());
      this.killZombie(z, undefined, 0);
      count++;
    }

    // Authentic brief breather after a Nuke before remaining wave spawns resume
    if (this.zombiesToSpawn > 0) {
      this.spawnTimer = Math.max(this.spawnTimer, 3.0);
    }

    return { count, positions };
  }

  knockbackNear(center: THREE.Vector3, radius: number, force: number): void {
    if (radius <= 0 || force <= 0) {
      return;
    }
    for (let i = 0; i < this.zombies.length; i++) {
      const z = this.zombies[i];
      if (z.state === 'dying' || z.countedDead) {
        continue;
      }
      const dx = z.position.x - center.x;
      const dz = z.position.z - center.z;
      const dist = Math.hypot(dx, dz);
      if (dist > radius + z.bodyRadius) {
        continue;
      }
      const scale = Math.max(0.2, 1 - dist / (radius + z.bodyRadius));
      const mult = z.isBoss ? 0.15 : z.kind === 'brute' ? 0.45 : 1.0;
      const nx = dist > 1e-4 ? dx / dist : Math.cos(z.id);
      const nz = dist > 1e-4 ? dz / dist : Math.sin(z.id);
      z.velocity.x += nx * force * scale * mult;
      z.velocity.z += nz * force * scale * mult;
      if (!z.isBoss) {
        z.stunTimer = Math.max(z.stunTimer, 0.28);
      }
    }
  }

  getAliveCount(): number {
    let alive = 0;
    for (let i = 0; i < this.zombies.length; i++) {
      const z = this.zombies[i];
      if (!z.countedDead && z.state !== 'dying') {
        alive++;
      }
    }
    return alive;
  }

  getRemainingInRound(): number {
    return this.zombiesToSpawn + this.getAliveCount() + (this.pendingBossKind ? 1 : 0);
  }

  // ==========================================================================
  // Spawning & Archetype Selection
  // ==========================================================================

  private computeSpawnInterval(): number {
    if (this.isHellhoundRound) {
      return Math.max(0.95, 1.85 - this.round * 0.04);
    }
    if (this.round <= 1) return 2.15;
    if (this.round === 2) return 1.75;
    if (this.round === 3) return 1.4;
    return Math.max(0.55, 1.5 - this.round * 0.08);
  }

  private pickStandardKind(): ZombieKind {
    const r = this.round;
    const roll = Math.random();
    const hcShift = this.difficulty === 'hardcore' ? 0.12 : 0;

    if (r <= 1) {
      return roll < hcShift ? 'runner' : 'walker';
    }
    if (r === 2) {
      return roll < 0.25 + hcShift ? 'runner' : 'walker';
    }
    if (r === 3) {
      if (roll < 0.08 + hcShift * 0.5) return 'sprinter';
      if (roll < 0.58 + hcShift) return 'runner';
      return 'walker';
    }
    if (r === 4) {
      if (roll < 0.22 + hcShift) return 'sprinter';
      if (roll < 0.78 + hcShift * 0.5) return 'runner';
      return 'walker';
    }
    if (r <= 6) {
      if (roll < 0.45 + hcShift) return 'sprinter';
      if (roll < 0.90) return 'runner';
      return 'walker';
    }
    if (roll < 0.65 + hcShift) return 'sprinter';
    if (roll < 0.95) return 'runner';
    return 'walker';
  }

  private spawnNextZombie(
    playerPos: THREE.Vector3,
    unlockedZones: Set<ZoneId>,
    barriers: BarrierWindowRuntime[]
  ): ZombieEntity | null {
    const baseHp = calculateZombieHealth(this.round, this.difficulty);
    const speedBonus = this.difficulty === 'hardcore' ? 1.1 : 1.0;

    let kind: ZombieKind;
    if (this.isHellhoundRound) {
      kind = 'hellhound';
    } else if (
      this.brutesRemainingToSpawn > 0 &&
      (this.zombiesToSpawn <= this.brutesRemainingToSpawn || Math.random() < 0.25)
    ) {
      kind = 'brute';
      this.brutesRemainingToSpawn--;
    } else {
      kind = this.pickStandardKind();
    }

    // Hellhounds materialize inside unlocked zones with lightning flash
    if (kind === 'hellhound') {
      const spawn = this.pickHellhoundSpawn(playerPos, unlockedZones);
      return this.createZombieEntity(kind, spawn.zone, null, spawn.pos, baseHp, speedBonus, 'spawning');
    }

    // Standard zombies & Brutes spawn at unlocked barriers (preferring near player)
    const barrier = this.pickBarrierForSpawn(playerPos, unlockedZones, barriers);
    if (barrier) {
      // Tiny perpendicular jitter so consecutive spawns at the same barrier look organic
      const jitter = (Math.random() - 0.5) * 0.45;
      const perpX = -barrier.def.normalZ;
      const perpZ = barrier.def.normalX;
      const pos = new THREE.Vector3(
        barrier.def.spawnPos.x + perpX * jitter,
        0,
        barrier.def.spawnPos.z + perpZ * jitter
      );
      return this.createZombieEntity(
        kind,
        barrier.def.zone,
        barrier.def.id,
        pos,
        baseHp,
        speedBonus,
        'approaching_barrier'
      );
    }

    // Fallback when no barriers exist (e.g., synthetic test scenes)
    const fallback = this.pickHellhoundSpawn(playerPos, unlockedZones);
    return this.createZombieEntity(kind, fallback.zone, null, fallback.pos, baseHp, speedBonus, 'chasing');
  }

  private pickBarrierForSpawn(
    playerPos: THREE.Vector3,
    unlockedZones: Set<ZoneId>,
    barriers: BarrierWindowRuntime[]
  ): BarrierWindowRuntime | null {
    if (barriers.length === 0) {
      return null;
    }

    const eligible = barriers.filter((b) => unlockedZones.has(b.def.zone));
    const pool = eligible.length > 0 ? eligible : barriers;

    // Weight closer barriers higher so combat pressure tracks the player's zone
    let totalWeight = 0;
    const weights: number[] = new Array(pool.length);
    for (let i = 0; i < pool.length; i++) {
      const b = pool[i];
      const d = Math.hypot(b.def.x - playerPos.x, b.def.z - playerPos.z);
      const w = 1 / (4.0 + d * 0.8);
      weights[i] = w;
      totalWeight += w;
    }

    let pick = Math.random() * totalWeight;
    for (let i = 0; i < pool.length; i++) {
      pick -= weights[i];
      if (pick <= 0) {
        return pool[i];
      }
    }
    return pool[pool.length - 1];
  }

  private pickHellhoundSpawn(
    playerPos: THREE.Vector3,
    unlockedZones: Set<ZoneId>
  ): { pos: THREE.Vector3; zone: ZoneId } {
    const eligible = this.mapDef.hellhoundSpawns.filter((sp) => unlockedZones.has(sp.zone));
    const pool = eligible.length > 0 ? eligible : this.mapDef.hellhoundSpawns;

    if (pool.length > 0) {
      // Prefer spawns at least 6m away from the player so hounds don't pop on top of them
      const safeSpawns = pool.filter((sp) => Math.hypot(sp.x - playerPos.x, sp.z - playerPos.z) >= 6.0);
      const candidates = safeSpawns.length > 0 ? safeSpawns : pool;

      let totalWeight = 0;
      const weights: number[] = new Array(candidates.length);
      for (let i = 0; i < candidates.length; i++) {
        const d = Math.hypot(candidates[i].x - playerPos.x, candidates[i].z - playerPos.z);
        const w = 1 / (5.0 + Math.abs(d - 12.0));
        weights[i] = w;
        totalWeight += w;
      }

      let pick = Math.random() * totalWeight;
      for (let i = 0; i < candidates.length; i++) {
        pick -= weights[i];
        if (pick <= 0) {
          const sp = candidates[i];
          const walkable = this.navGrid.nearestWalkable(sp.x, sp.z);
          return { pos: new THREE.Vector3(walkable.x, 0, walkable.z), zone: sp.zone };
        }
      }
      const last = candidates[candidates.length - 1];
      const walkable = this.navGrid.nearestWalkable(last.x, last.z);
      return { pos: new THREE.Vector3(walkable.x, 0, walkable.z), zone: last.zone };
    }

    // Last-resort fallback: walkable point inside first unlocked zone
    const zoneDef = this.mapDef.zones.find((z) => unlockedZones.has(z.id)) ?? this.mapDef.zones[0];
    if (zoneDef) {
      const cx = (zoneDef.minX + zoneDef.maxX) * 0.5;
      const cz = (zoneDef.minZ + zoneDef.maxZ) * 0.5;
      const walkable = this.navGrid.nearestWalkable(cx, cz);
      return { pos: new THREE.Vector3(walkable.x, 0, walkable.z), zone: zoneDef.id };
    }

    const fallback = this.navGrid.nearestWalkable(0, 12);
    return { pos: new THREE.Vector3(fallback.x, 0, fallback.z), zone: 'courtyard' };
  }

  private pickBossSpawn(
    playerPos: THREE.Vector3,
    unlockedZones: Set<ZoneId>
  ): { pos: THREE.Vector3; zone: ZoneId } {
    const eligible = this.mapDef.hellhoundSpawns.filter((sp) => unlockedZones.has(sp.zone));
    const pool = eligible.length > 0 ? eligible : this.mapDef.hellhoundSpawns;
    if (pool.length > 0) {
      const farSpawns = pool.filter((sp) => Math.hypot(sp.x - playerPos.x, sp.z - playerPos.z) >= 10.0);
      const midSpawns = pool.filter((sp) => Math.hypot(sp.x - playerPos.x, sp.z - playerPos.z) >= 6.0);
      const candidates = farSpawns.length > 0 ? farSpawns : midSpawns.length > 0 ? midSpawns : pool;
      const chosen = candidates[Math.floor(Math.random() * candidates.length)];
      const walkable = this.navGrid.nearestWalkable(chosen.x, chosen.z);
      return { pos: new THREE.Vector3(walkable.x, 0, walkable.z), zone: chosen.zone };
    }
    return this.pickHellhoundSpawn(playerPos, unlockedZones);
  }

  private spawnEnrageCrawlers(boss: ZombieEntity): void {
    const baseHp = calculateZombieHealth(Math.max(1, this.round), this.difficulty);
    const speedBonus = this.difficulty === 'hardcore' ? 1.1 : 1.0;
    const crawlerHp = Math.max(120, Math.round(baseHp * 0.45));

    for (let k = 0; k < 3; k++) {
      const angle = (k * Math.PI * 2) / 3 + boss.rotationY;
      const rawX = boss.position.x + Math.cos(angle) * 1.65;
      const rawZ = boss.position.z + Math.sin(angle) * 1.65;
      const walkable = this.navGrid.nearestWalkable(rawX, rawZ);
      const crawler = this.createZombieEntity(
        'crawler',
        boss.zone,
        null,
        new THREE.Vector3(walkable.x, 0, walkable.z),
        crawlerHp,
        speedBonus,
        'chasing'
      );
      // Fast enraged crawlers!
      crawler.speed = 2.35 * speedBonus;
    }
  }

  private createZombieEntity(
    kind: ZombieKind,
    zone: ZoneId,
    barrierId: string | null,
    spawnPos: THREE.Vector3,
    baseHp: number,
    speedBonus: number,
    initialState: ZombieEntity['state']
  ): ZombieEntity {
    const id = this.nextZombieId++;
    const isHardcore = this.difficulty === 'hardcore';

    let maxHp = baseHp;
    let armorHp = 0;
    let maxArmorHp: number | undefined;
    let speed = 1.85;
    let attackDamage = isHardcore ? 55 : 45;
    let attackRange = 1.45;
    let attackCooldown = 1.1;
    let bodyRadius = 0.36;
    let bodyHeight = 1.78;
    let attackWindup = 0.35;
    let isBoss = false;
    let bossName: string | undefined;
    let bossSubtitle: string | undefined;
    let bossPhase: 1 | 2 | undefined;
    let weakpointBroken: boolean | undefined;

    switch (kind) {
      case 'walker':
        speed = (1.65 + Math.random() * 0.4) * speedBonus;
        break;
      case 'runner':
        speed = (2.75 + Math.random() * 0.45) * speedBonus;
        break;
      case 'sprinter':
        speed = (3.65 + Math.random() * 0.48) * speedBonus;
        break;
      case 'crawler':
        speed = 1.1;
        attackRange = 1.35;
        bodyRadius = 0.38;
        bodyHeight = 0.55;
        break;
      case 'hellhound':
        maxHp = Math.max(120, Math.round(baseHp * 0.48));
        speed = (4.75 + Math.min(0.75, this.round * 0.03) + Math.random() * 0.35) * speedBonus;
        attackDamage = isHardcore ? 55 : 45;
        attackRange = 1.65;
        attackCooldown = 0.9;
        attackWindup = 0.30;
        bodyRadius = 0.44;
        bodyHeight = 0.98;
        break;
      case 'brute':
        maxHp = Math.round(baseHp * 2.1);
        armorHp = Math.round(baseHp * 0.55);
        maxArmorHp = armorHp;
        speed = (2.05 + Math.min(0.55, Math.max(0, this.round - 8) * 0.04)) * speedBonus;
        attackDamage = isHardcore ? 75 : 65;
        attackRange = 1.78;
        attackCooldown = 1.35;
        attackWindup = 0.46;
        bodyRadius = 0.56;
        bodyHeight = 2.4;
        break;
      case 'panzer_soldat': {
        const r = Math.max(0, this.round);
        const classicHp = Math.min(18000, Math.round(1600 + r * 320));
        const sqMult = this.squadModeEnabled ? 1.25 : 1.0;
        maxHp = Math.round((isHardcore ? classicHp * 1.2 : classicHp) * sqMult);
        armorHp = Math.round(maxHp * 0.25);
        maxArmorHp = armorHp;
        speed = 2.45 * speedBonus;
        attackDamage = isHardcore ? 65 : 55;
        attackRange = 2.1;
        attackCooldown = 1.35;
        attackWindup = 0.45;
        bodyRadius = 0.72;
        bodyHeight = 2.55;
        isBoss = true;
        bossName = 'KRIEG-09';
        bossSubtitle = 'PANZER SOLDAT';
        bossPhase = 1;
        weakpointBroken = false;
        break;
      }
      case 'tesla_abomination': {
        const r = Math.max(0, this.round);
        const classicHp = Math.min(20000, Math.round(1800 + r * 360));
        const sqMult = this.squadModeEnabled ? 1.25 : 1.0;
        maxHp = Math.round((isHardcore ? classicHp * 1.2 : classicHp) * sqMult);
        armorHp = Math.round(maxHp * 0.20);
        maxArmorHp = armorHp;
        speed = 2.65 * speedBonus;
        attackDamage = isHardcore ? 70 : 60;
        attackRange = 2.25;
        attackCooldown = 1.25;
        attackWindup = 0.42;
        bodyRadius = 0.78;
        bodyHeight = 2.70;
        isBoss = true;
        bossName = 'SUBJECT ZERO';
        bossSubtitle = 'TESLA ABOMINATION';
        bossPhase = 1;
        weakpointBroken = false;
        break;
      }
      case 'lazarus_warden': {
        const r = Math.max(1, this.round);
        const sqMult = this.squadModeEnabled ? 1.35 : 1.0;
        const classicHp = Math.min(28000, Math.round((6800 + r * 480) * sqMult));
        maxHp = isHardcore ? Math.round(classicHp * 1.2) : classicHp;
        armorHp = Math.round(maxHp * 0.28);
        maxArmorHp = armorHp;
        speed = 2.85 * speedBonus;
        attackDamage = isHardcore ? 78 : 65;
        attackRange = 2.55;
        attackCooldown = 1.15;
        attackWindup = 0.38;
        bodyRadius = 0.88;
        bodyHeight = 3.15;
        isBoss = true;
        bossName = 'THE LAZARUS WARDEN';
        bossSubtitle = 'OVERDRIVE BIO-TITAN (RAID BOSS)';
        bossPhase = 1;
        weakpointBroken = false;
        break;
      }
    }

    const built =
      kind === 'hellhound'
        ? this.buildHellhoundMesh()
        : isBossKind(kind)
          ? this.buildBossMesh(kind)
          : this.buildHumanoidMesh(kind);

    const mesh = built.mesh;
    mesh.position.copy(spawnPos);
    if (initialState === 'spawning') {
      mesh.scale.setScalar(0.25 * built.baseScale);
    } else {
      mesh.scale.setScalar(built.baseScale);
    }
    this.scene.add(mesh);

    const entity: ZombieEntity = {
      id,
      kind,
      state: initialState,
      zone,
      barrierId,
      position: spawnPos.clone(),
      velocity: new THREE.Vector3(),
      rotationY: 0,
      hp: maxHp,
      maxHp,
      speed,
      attackDamage,
      attackRange,
      attackCooldown,
      attackTimer: isBoss ? 0.6 : 0,
      tearTimer: 0.7,
      vaultProgress: 0,
      deathTimer: 0,
      hitFlashTimer: 0,
      stunTimer: 0,
      armorHp,
      ...(maxArmorHp !== undefined ? { maxArmorHp } : {}),
      ...(isBoss
        ? {
            isBoss: true,
            bossName,
            bossSubtitle,
            bossPhase,
            weakpointBroken,
          }
        : {}),
      elementalStatus: null,
      hasHead: true,
      animPhase: Math.random() * Math.PI * 2,
      path: [],
      pathRepathTimer: Math.random() * 0.35,
      mesh,
      headMesh: built.headMesh,
      bodyRadius,
      bodyHeight,
      eyeMeshes: built.eyeMeshes,
      countedDead: false,
    };

    const extra: ZombieExtraState = {
      attackWindup,
      attackDuration: attackWindup + 0.26,
      attackElapsed: 0,
      attackHasStruck: false,
      spawnTimer: initialState === 'spawning' ? 0.55 : 0,
      baseScale: built.baseScale,
      fallPitchTarget: -Math.PI * 0.48,
      fallRollTarget: (Math.random() - 0.5) * 0.55,
      lastStuckCheckPos: spawnPos.clone(),
      stuckTimer: 0,
      downedOrbitAngle: (id * 2.39996) % (Math.PI * 2),
      dotTickTimer: 0,
      napalmDoublePoints: false,
      lastElementalVisual: 'none',
      ...(isBoss
        ? {
            boss: {
              special: 'none',
              phase: 'telegraph',
              timer: 0,
              duration: 0,
              tickTimer: 0,
              cooldown1: 1.2,
              cooldown2: 1.8,
              telegraphLabel: null,
              startPos: spawnPos.clone(),
              targetPos: spawnPos.clone(),
              dir: new THREE.Vector3(0, 0, 1),
              hasHitPlayer: false,
              hitTargetMask: 0,
              enragedTriggered: false,
              phase3Triggered: false,
            },
          }
        : {}),
    };

    this.rigs.set(id, built.rig);
    this.extras.set(id, extra);
    this.zombies.push(entity);

    if (kind === 'crawler') {
      this.applyCrawlerRigPose(entity, built.rig);
    }

    return entity;
  }

  // ==========================================================================
  // Chasing, Separation, Collision, Boss Specials & Attacking AI
  // ==========================================================================

  private updateChasingZombie(
    z: ZombieEntity,
    extra: ZombieExtraState,
    dt: number,
    playerPos: THREE.Vector3,
    playerDowned: boolean,
    colliders: AABB[],
    audio: IAudioEngine,
    monkeyBombPos: THREE.Vector3 | null,
    bossEvents: BossEvent[],
    playerEyeY?: number
  ): void {
    const dxPlayer = playerPos.x - z.position.x;
    const dzPlayer = playerPos.z - z.position.z;
    const distToPlayer = Math.hypot(dxPlayer, dzPlayer);

    const luredByMonkey = !z.isBoss && monkeyBombPos !== null;

    // Boss special attack checks take precedence over basic chasing
    if (extra.boss && !playerDowned && z.stunTimer <= 0) {
      if (this.tryStartBossSpecial(z, extra.boss, playerPos, distToPlayer, audio, bossEvents, playerEyeY)) {
        return;
      }
    }

    // Check melee attack initiation when player is standing and zombie is not lured by Monkey Bomb
    if (
      !luredByMonkey &&
      !playerDowned &&
      z.stunTimer <= 0 &&
      z.attackTimer <= 0 &&
      distToPlayer <= z.attackRange &&
      Math.abs(playerPos.y - z.position.y) < 2.2
    ) {
      z.state = 'attacking';
      extra.attackElapsed = 0;
      extra.attackHasStruck = false;
      audio.playZombieAttack();
      return;
    }

    // Determine navigation goal (Monkey Bomb lure > downed orbit > chase player)
    let goalX = playerPos.x;
    let goalZ = playerPos.z;
    let speedMult = 1.0;

    if (luredByMonkey && monkeyBombPos) {
      const distToMonkey = Math.hypot(monkeyBombPos.x - z.position.x, monkeyBombPos.z - z.position.z);
      if (distToMonkey < 1.35) {
        const ringRadius = 0.72 + (z.id % 3) * 0.22;
        goalX = monkeyBombPos.x + Math.cos(extra.downedOrbitAngle) * ringRadius;
        goalZ = monkeyBombPos.z + Math.sin(extra.downedOrbitAngle) * ringRadius;
        speedMult = 0.75;
      } else {
        goalX = monkeyBombPos.x;
        goalZ = monkeyBombPos.z;
      }
    } else if (playerDowned) {
      const orbitDist = 3.6 + (z.id % 3) * 0.55;
      const rawX = playerPos.x + Math.cos(extra.downedOrbitAngle) * orbitDist;
      const rawZ = playerPos.z + Math.sin(extra.downedOrbitAngle) * orbitDist;
      const snapped = this.navGrid.nearestWalkable(rawX, rawZ);
      goalX = snapped.x;
      goalZ = snapped.z;
      speedMult = 0.55;
    }

    // Cryofreeze chill slows movement by 40%
    if (z.elementalStatus?.kind === 'cryofreeze') {
      speedMult *= 0.6;
    }

    // Staggered A* repathing (0.40s - 0.65s)
    z.pathRepathTimer -= dt;
    if (z.pathRepathTimer <= 0) {
      z.pathRepathTimer = 0.4 + Math.random() * 0.25;
      const newPath = this.navGrid.findPath(z.position.x, z.position.z, goalX, goalZ);
      if (newPath.length > 0) {
        z.path = newPath;
      } else {
        const nearest = this.navGrid.nearestWalkable(goalX, goalZ);
        z.path = [{ x: nearest.x, z: nearest.z }];
      }
    }

    // Advance waypoints when reached
    while (z.path.length > 1) {
      const wp = z.path[0];
      const dWp = Math.hypot(wp.x - z.position.x, wp.z - z.position.z);
      if (dWp < 0.55) {
        z.path.shift();
      } else {
        break;
      }
    }

    // Choose immediate steering target
    let steerX = goalX;
    let steerZ = goalZ;
    if (z.path.length > 0) {
      if (luredByMonkey && monkeyBombPos && z.path.length === 1) {
        steerX = goalX;
        steerZ = goalZ;
      } else if (!playerDowned && !luredByMonkey && distToPlayer < 2.2 && z.path.length === 1) {
        steerX = playerPos.x;
        steerZ = playerPos.z;
      } else {
        steerX = z.path[0].x;
        steerZ = z.path[0].z;
      }
    }

    let dirX = steerX - z.position.x;
    let dirZ = steerZ - z.position.z;
    const steerDist = Math.hypot(dirX, dirZ);

    if (steerDist > 0.08) {
      dirX /= steerDist;
      dirZ /= steerDist;
    } else {
      dirX = 0;
      dirZ = 0;
    }

    // Soft boid separation so swarms fan out organically instead of collapsing into 1 pixel
    let sepX = 0;
    let sepZ = 0;
    for (let j = 0; j < this.zombies.length; j++) {
      const other = this.zombies[j];
      if (other.id === z.id || other.countedDead || other.state === 'dying') {
        continue;
      }
      if (other.state !== 'chasing' && other.state !== 'attacking') {
        continue;
      }
      const ox = z.position.x - other.position.x;
      const oz = z.position.z - other.position.z;
      const minSep = z.bodyRadius + other.bodyRadius + 0.22;
      const dSq = ox * ox + oz * oz;
      if (dSq > 1e-6 && dSq < minSep * minSep) {
        const d = Math.sqrt(dSq);
        const push = (minSep - d) / minSep;
        sepX += (ox / d) * push;
        sepZ += (oz / d) * push;
      } else if (dSq <= 1e-6) {
        const angle = (z.id * 1.7) % (Math.PI * 2);
        sepX += Math.cos(angle) * 0.5;
        sepZ += Math.sin(angle) * 0.5;
      }
    }

    const sepMag = Math.hypot(sepX, sepZ);
    if (sepMag > 1.2) {
      sepX = (sepX / sepMag) * 1.2;
      sepZ = (sepZ / sepMag) * 1.2;
    }

    const stunFactor = z.isBoss ? 0.08 : 0.25;
    const moveFactor = z.stunTimer > 0 ? stunFactor : speedMult;
    const moveSpeed = z.speed * moveFactor;

    let moveX = dirX * moveSpeed + sepX * Math.min(2.2, z.speed * 0.7);
    let moveZ = dirZ * moveSpeed + sepZ * Math.min(2.2, z.speed * 0.7);
    const totalSpeed = Math.hypot(moveX, moveZ);
    const maxAllowedSpeed = moveSpeed * 1.15;
    if (totalSpeed > maxAllowedSpeed && totalSpeed > 1e-5) {
      moveX = (moveX / totalSpeed) * maxAllowedSpeed;
      moveZ = (moveZ / totalSpeed) * maxAllowedSpeed;
    }

    z.position.x += moveX * dt;
    z.position.z += moveZ * dt;
    z.position.y = 0;

    this.resolveWallCollisions(z, colliders);
    this.updateZombieZone(z);

    // Smoothly turn toward Monkey Bomb, movement direction, or player when close
    if (luredByMonkey && monkeyBombPos && Math.hypot(monkeyBombPos.x - z.position.x, monkeyBombPos.z - z.position.z) < 2.8) {
      this.faceTarget(z, monkeyBombPos.x, monkeyBombPos.z, dt * 9);
    } else if (!luredByMonkey && distToPlayer < 3.0 && !playerDowned) {
      this.faceTarget(z, playerPos.x, playerPos.z, dt * 8);
    } else if (Math.hypot(moveX, moveZ) > 0.15) {
      const desiredYaw = Math.atan2(moveX, moveZ);
      z.rotationY += wrapAngleDelta(desiredYaw, z.rotationY) * Math.min(1, dt * 8);
    }

    // Anti-stuck safeguard if wedged against an obstacle edge
    extra.stuckTimer += dt;
    if (extra.stuckTimer >= 1.5) {
      const moved = Math.hypot(
        z.position.x - extra.lastStuckCheckPos.x,
        z.position.z - extra.lastStuckCheckPos.z
      );
      extra.lastStuckCheckPos.copy(z.position);
      extra.stuckTimer = 0;
      if (moved < 0.25 && distToPlayer > z.attackRange + 0.5 && !playerDowned && z.stunTimer <= 0) {
        const safe = this.navGrid.nearestWalkable(z.position.x, z.position.z);
        z.position.x += (safe.x - z.position.x) * 0.35;
        z.position.z += (safe.z - z.position.z) * 0.35;
        z.pathRepathTimer = 0;
      }
    }
  }

  private tryStartBossSpecial(
    z: ZombieEntity,
    boss: BossAIState,
    playerPos: THREE.Vector3,
    distToPlayer: number,
    audio: IAudioEngine,
    bossEvents: BossEvent[],
    playerEyeY?: number
  ): boolean {
    if (z.kind === 'panzer_soldat') {
      // Special 1: Flamethrower Sweep (dist <= 6.8m, cooldown 6.5s)
      if (boss.cooldown1 <= 0 && distToPlayer <= 6.8) {
        z.state = 'boss_special';
        boss.special = 'panzer_flamethrower';
        boss.phase = 'telegraph';
        boss.timer = 0;
        boss.duration = 0.55;
        boss.tickTimer = 0;
        boss.telegraphLabel = 'FLAMETHROWER';
        boss.hasHitPlayer = false;
        boss.hitTargetMask = 0;
        audio.playBossCue?.('flamethrower');
        return true;
      }

      // Special 2: Jetpack Leap Slam (dist > 13m, cooldown 12.0s)
      if (boss.cooldown2 <= 0 && distToPlayer > 13.0) {
        let landX = playerPos.x;
        let landZ = playerPos.z;
        if (distToPlayer > 22.0) {
          const scale = 22.0 / distToPlayer;
          landX = z.position.x + (playerPos.x - z.position.x) * scale;
          landZ = z.position.z + (playerPos.z - z.position.z) * scale;
        }
        const snapped = this.navGrid.nearestWalkable(landX, landZ);
        z.state = 'boss_special';
        boss.special = 'panzer_leap';
        boss.phase = 'telegraph';
        boss.timer = 0;
        boss.duration = 0.75;
        boss.tickTimer = 0;
        boss.telegraphLabel = 'JETPACK SLAM';
        boss.startPos.copy(z.position);
        boss.targetPos.set(snapped.x, 0, snapped.z);
        boss.hasHitPlayer = false;
        boss.hitTargetMask = 0;
        bossEvents.push({
          type: 'leap_telegraph',
          pos: boss.targetPos.clone(),
          radius: 3.6,
          duration: 0.75,
        });
        audio.playBossCue?.('jetpack');
        return true;
      }
      return false;
    }

    if (z.kind === 'tesla_abomination') {
      // Special 1: Arc Lightning Beam (dist 4m..20m, cooldown 7.5s)
      if (boss.cooldown1 <= 0 && distToPlayer >= 4.0 && distToPlayer <= 20.0) {
        z.state = 'boss_special';
        boss.special = 'tesla_beam';
        boss.phase = 'telegraph';
        boss.timer = 0;
        boss.duration = 0.85;
        boss.tickTimer = 0;
        boss.telegraphLabel = 'ARC BEAM';
        boss.hasHitPlayer = false;
        boss.hitTargetMask = 0;
        const aimY = playerEyeY !== undefined ? Math.max(0.65, playerEyeY - 0.2) : playerPos.y + 1.3;
        boss.startPos.set(z.position.x, z.position.y + 1.45, z.position.z);
        boss.targetPos.set(playerPos.x, aimY, playerPos.z);
        bossEvents.push({
          type: 'beam_charge',
          from: boss.startPos.clone(),
          to: boss.targetPos.clone(),
          duration: 0.85,
        });
        audio.playBossCue?.('beam');
        return true;
      }

      // Special 2: Bull Charge (dist 6m..18m, cooldown 10.5s)
      if (boss.cooldown2 <= 0 && distToPlayer >= 6.0 && distToPlayer <= 18.0) {
        z.state = 'boss_special';
        boss.special = 'tesla_charge';
        boss.phase = 'telegraph';
        boss.timer = 0;
        boss.duration = 0.65;
        boss.tickTimer = 0;
        boss.telegraphLabel = 'BULL CHARGE';
        boss.hasHitPlayer = false;
        boss.hitTargetMask = 0;
        audio.playBossCue?.('charge');
        return true;
      }
    }

    if (z.kind === 'lazarus_warden') {
      if (boss.cooldown1 <= 0 && distToPlayer <= 24.0) {
        z.state = 'boss_special';
        boss.special = 'warden_pillars';
        boss.phase = 'telegraph';
        boss.timer = 0;
        boss.duration = 1.15;
        boss.tickTimer = 0;
        boss.telegraphLabel = 'PLASMA PILLAR — EVADE RING';
        boss.targetPos.set(playerPos.x, 0, playerPos.z);
        boss.hasHitPlayer = false;
        boss.hitTargetMask = 0;
        bossEvents.push({
          type: 'warden_pillar_telegraph',
          pos: boss.targetPos.clone(),
          radius: 3.4,
          duration: 1.15,
        });
        audio.playBossCue?.('beam');
        return true;
      }
      if (boss.cooldown2 <= 0 && (z.bossPhase ?? 1) >= 2 && distToPlayer <= 16.0) {
        z.state = 'boss_special';
        boss.special = 'warden_shockwave';
        boss.phase = 'telegraph';
        boss.timer = 0;
        boss.duration = 0.85;
        boss.tickTimer = 0;
        boss.telegraphLabel = 'SHOCKWAVE RING — JUMP!';
        boss.startPos.copy(z.position);
        boss.hasHitPlayer = false;
        boss.hitTargetMask = 0;
        bossEvents.push({
          type: 'warden_shockwave_telegraph',
          pos: z.position.clone(),
          maxRadius: 15.0,
          duration: 0.85,
        });
        audio.playBossCue?.('charge');
        return true;
      }
    }

    return false;
  }

  private updateBossSpecial(
    z: ZombieEntity,
    extra: ZombieExtraState,
    dt: number,
    playerPos: THREE.Vector3,
    playerDowned: boolean,
    colliders: AABB[],
    audio: IAudioEngine,
    playerHits: Array<{ damage: number; from: THREE.Vector3; knockback?: number }>,
    squadHits: Array<{ targetIndex: number; damage: number; from: THREE.Vector3; knockback?: number }>,
    bossEvents: BossEvent[],
    playerEyeY?: number,
    sqTargets?: SquadZombieTarget[]
  ): void {
    const boss = extra.boss;
    if (!boss || boss.special === 'none') {
      z.state = 'chasing';
      return;
    }

    const pushHit = (
      targetIdx: number,
      damage: number,
      from: THREE.Vector3,
      knockback?: number
    ): void => {
      if (sqTargets && sqTargets.length > 0) {
        squadHits.push({ targetIndex: targetIdx, damage, from, knockback });
        if (targetIdx === 0) {
          playerHits.push({ damage, from, knockback });
        }
      } else {
        playerHits.push({ damage, from, knockback });
      }
    };

    const cdMult =
      z.kind === 'lazarus_warden'
        ? (z.bossPhase ?? 1) >= 3
          ? 0.7
          : z.bossPhase === 2
            ? 0.85
            : 1.0
        : z.kind === 'tesla_abomination'
          ? z.bossPhase === 2
            ? 0.8
            : 1.0
          : z.bossPhase === 2
            ? 0.85
            : 1.0;

    // Stun interrupts ground-based specials cleanly (but never freezes Panzer mid-air)
    if (z.stunTimer > 0 && !(boss.special === 'panzer_leap' && boss.phase === 'active')) {
      z.position.y = 0;
      boss.special = 'none';
      boss.telegraphLabel = null;
      z.state = 'chasing';
      return;
    }

    boss.timer += dt;

    switch (boss.special) {
      case 'warden_pillars': {
        this.faceTarget(z, boss.targetPos.x, boss.targetPos.z, dt * 6);
        if (boss.phase === 'telegraph') {
          if (boss.timer >= boss.duration) {
            boss.phase = 'active';
            boss.timer = 0;
            boss.duration = 0.35;
            bossEvents.push({
              type: 'warden_pillar_strike',
              pos: boss.targetPos.clone(),
              radius: 3.4,
            });
            if (sqTargets && sqTargets.length > 0) {
              for (let ti = 0; ti < sqTargets.length; ti++) {
                const st = sqTargets[ti];
                if (st.isDowned) continue;
                const pd = Math.hypot(st.pos.x - boss.targetPos.x, st.pos.z - boss.targetPos.z);
                if (pd <= 3.4) {
                  pushHit(st.index, 52, boss.targetPos.clone(), 6.5);
                }
              }
            } else if (!playerDowned) {
              const pd = Math.hypot(playerPos.x - boss.targetPos.x, playerPos.z - boss.targetPos.z);
              if (pd <= 3.4) {
                pushHit(0, 52, boss.targetPos.clone(), 6.5);
              }
            }
          }
          return;
        }
        if (boss.timer >= boss.duration) {
          boss.special = 'none';
          boss.telegraphLabel = null;
          boss.cooldown1 = 6.0 * cdMult;
          z.state = 'chasing';
        }
        return;
      }

      case 'warden_shockwave': {
        if (boss.phase === 'telegraph') {
          if (boss.timer >= boss.duration) {
            boss.phase = 'active';
            boss.timer = 0;
            boss.duration = 0.9;
            bossEvents.push({
              type: 'warden_shockwave',
              pos: z.position.clone(),
              maxRadius: 15.0,
            });
          }
          return;
        }
        const ringR = (boss.timer / Math.max(0.05, boss.duration)) * 15.0;
        if (sqTargets && sqTargets.length > 0) {
          for (let ti = 0; ti < sqTargets.length; ti++) {
            const st = sqTargets[ti];
            const bit = 1 << st.index;
            if (st.isDowned || (boss.hitTargetMask & bit) !== 0) continue;
            const pd = Math.hypot(st.pos.x - z.position.x, st.pos.z - z.position.z);
            if (Math.abs(pd - ringR) <= 1.25 && st.pos.y < 0.45) {
              boss.hitTargetMask |= bit;
              pushHit(st.index, 44, z.position.clone(), 9.0);
            }
          }
        } else if (!boss.hasHitPlayer && !playerDowned) {
          const pd = Math.hypot(playerPos.x - z.position.x, playerPos.z - z.position.z);
          if (Math.abs(pd - ringR) <= 1.25 && playerPos.y < 0.45) {
            boss.hasHitPlayer = true;
            pushHit(0, 44, z.position.clone(), 9.0);
          }
        }
        if (boss.timer >= boss.duration) {
          boss.special = 'none';
          boss.telegraphLabel = null;
          boss.cooldown2 = 9.0 * cdMult;
          z.state = 'chasing';
        }
        return;
      }

      case 'panzer_flamethrower': {
        if (boss.phase === 'telegraph') {
          this.faceTarget(z, playerPos.x, playerPos.z, dt * 6);
          if (boss.timer >= boss.duration) {
            boss.phase = 'active';
            boss.timer = 0;
            boss.duration = 1.6;
            boss.tickTimer = 0;
          }
          return;
        }

        // Active sweep firing cone (1.6s, 14 dmg every 0.25s within 6.8m & 32 deg cone)
        this.faceTarget(z, playerPos.x, playerPos.z, dt * 2.2);
        boss.tickTimer -= dt;
        if (boss.tickTimer <= 0) {
          boss.tickTimer += 0.25;
          const fx = Math.sin(z.rotationY);
          const fz = Math.cos(z.rotationY);
          const muzzle = new THREE.Vector3(
            z.position.x + fx * 0.65,
            z.position.y + 1.5,
            z.position.z + fz * 0.65
          );
          const forwardDir = new THREE.Vector3(fx, 0, fz);
          bossEvents.push({
            type: 'flamethrower',
            from: muzzle,
            dir: forwardDir,
            range: 6.8,
          });

          const testFlame = (tPos: THREE.Vector3, tIdx: number): void => {
            const dx = tPos.x - z.position.x;
            const dz = tPos.z - z.position.z;
            const dist = Math.hypot(dx, dz);
            if (dist <= 6.8 && Math.abs(tPos.y - z.position.y) < 2.2) {
              const inCone = dist < 1.15 || (dx * fx + dz * fz) / dist >= FLAMER_COS_HALF_ANGLE;
              if (inCone) {
                const blocked = this.isLineOccludedByColliders(
                  muzzle.x,
                  muzzle.y,
                  muzzle.z,
                  tPos.x,
                  tPos.y + 1.05,
                  tPos.z,
                  colliders
                );
                if (!blocked) {
                  pushHit(tIdx, 14, z.position.clone());
                }
              }
            }
          };

          if (sqTargets && sqTargets.length > 0) {
            for (let ti = 0; ti < sqTargets.length; ti++) {
              const st = sqTargets[ti];
              if (!st.isDowned) testFlame(st.pos, st.index);
            }
          } else if (!playerDowned) {
            testFlame(playerPos, 0);
          }
        }

        if (boss.timer >= boss.duration) {
          boss.special = 'none';
          boss.telegraphLabel = null;
          boss.cooldown1 = 6.5 * cdMult;
          z.state = 'chasing';
        }
        return;
      }

      case 'panzer_leap': {
        if (boss.phase === 'telegraph') {
          this.faceTarget(z, boss.targetPos.x, boss.targetPos.z, dt * 9);
          if (boss.timer >= boss.duration) {
            boss.phase = 'active';
            boss.timer = 0;
            boss.duration = 0.85;
            boss.startPos.copy(z.position);
          }
          return;
        }

        // Smooth parabolic jetpack arc: y = sin(t * pi) * 4.5
        const t = Math.min(1, boss.timer / boss.duration);
        z.position.x = boss.startPos.x + (boss.targetPos.x - boss.startPos.x) * t;
        z.position.z = boss.startPos.z + (boss.targetPos.z - boss.startPos.z) * t;
        z.position.y = Math.sin(t * Math.PI) * 4.5;
        this.faceTarget(z, boss.targetPos.x, boss.targetPos.z, dt * 8);

        if (t >= 1) {
          z.position.set(boss.targetPos.x, 0, boss.targetPos.z);
          this.resolveWallCollisions(z, colliders);
          this.updateZombieZone(z);

          bossEvents.push({
            type: 'leap_impact',
            pos: z.position.clone(),
            radius: 3.6,
          });

          if (sqTargets && sqTargets.length > 0) {
            for (let ti = 0; ti < sqTargets.length; ti++) {
              const st = sqTargets[ti];
              if (st.isDowned) continue;
              const landDist = Math.hypot(st.pos.x - z.position.x, st.pos.z - z.position.z);
              if (landDist <= 3.6 && Math.abs(st.pos.y - z.position.y) < 2.5) {
                pushHit(st.index, 45, z.position.clone(), 9.5);
              }
            }
          } else if (!playerDowned) {
            const landDist = Math.hypot(playerPos.x - z.position.x, playerPos.z - z.position.z);
            if (landDist <= 3.6 && Math.abs(playerPos.y - z.position.y) < 2.5) {
              pushHit(0, 45, z.position.clone(), 9.5);
            }
          }

          boss.special = 'none';
          boss.telegraphLabel = null;
          boss.cooldown2 = 12.0 * cdMult;
          z.state = 'chasing';
          z.pathRepathTimer = 0;
        }
        return;
      }

      case 'tesla_beam': {
        if (boss.phase === 'telegraph') {
          // Track player during early charge, lock direction in final 0.25s so sideways slide dodges it
          if (boss.timer < boss.duration - 0.25) {
            this.faceTarget(z, playerPos.x, playerPos.z, dt * 7);
            const aimY = playerEyeY !== undefined ? Math.max(0.65, playerEyeY - 0.2) : playerPos.y + 1.3;
            boss.targetPos.set(playerPos.x, aimY, playerPos.z);
          }

          if (boss.timer >= boss.duration) {
            boss.phase = 'active';
            boss.timer = 0;
            boss.duration = 0.85;
            boss.tickTimer = 0;

            const dx = boss.targetPos.x - z.position.x;
            const dz = boss.targetPos.z - z.position.z;
            const len = Math.hypot(dx, dz);
            if (len > 1e-4) {
              boss.dir.set(dx / len, 0, dz / len);
            } else {
              boss.dir.set(Math.sin(z.rotationY), 0, Math.cos(z.rotationY));
            }
            z.rotationY = Math.atan2(boss.dir.x, boss.dir.z);
          }
          return;
        }

        // Active straight-line arc beam (0.85s, 20 dmg per 0.22s tick if within 0.95m & not occluded)
        boss.tickTimer -= dt;
        if (boss.tickTimer <= 0) {
          boss.tickTimer += 0.22;

          const from = new THREE.Vector3(
            z.position.x + boss.dir.x * 0.55,
            z.position.y + 1.45,
            z.position.z + boss.dir.z * 0.55
          );
          const maxBeamRange = 20.0;
          let beamLen = maxBeamRange;
          for (let c = 0; c < colliders.length; c++) {
            const col = colliders[c];
            if (col.blocksBullets === false) continue;
            const hitT = intersectRayAABB(
              from.x,
              from.y,
              from.z,
              boss.dir.x,
              0,
              boss.dir.z,
              beamLen,
              col
            );
            if (hitT >= 0 && hitT < beamLen) {
              beamLen = hitT;
            }
          }

          const to = new THREE.Vector3(
            from.x + boss.dir.x * beamLen,
            from.y,
            from.z + boss.dir.z * beamLen
          );

          bossEvents.push({ type: 'beam_fire', from, to });

          const testBeam = (tPos: THREE.Vector3, tEyeY: number | undefined, tIdx: number): void => {
            const relX = tPos.x - from.x;
            const relZ = tPos.z - from.z;
            const proj = relX * boss.dir.x + relZ * boss.dir.z;
            if (proj >= -0.3 && proj <= beamLen + 0.45 && Math.abs(tPos.y - z.position.y) < 2.2) {
              const clampedProj = Math.max(0, Math.min(beamLen, proj));
              const closestX = from.x + boss.dir.x * clampedProj;
              const closestZ = from.z + boss.dir.z * clampedProj;
              const perpDist = Math.hypot(tPos.x - closestX, tPos.z - closestZ);
              if (perpDist <= 0.95) {
                const isCrouching = tEyeY !== undefined && tEyeY <= 1.25;
                const rayStartY = isCrouching ? z.position.y + 0.78 : z.position.y + 1.38;
                const rayEndY = isCrouching ? tPos.y + 0.62 : tPos.y + 1.3;
                const occluded = this.isLineOccludedByColliders(
                  z.position.x,
                  rayStartY,
                  z.position.z,
                  tPos.x,
                  rayEndY,
                  tPos.z,
                  colliders
                );
                if (!occluded) {
                  pushHit(tIdx, 20, z.position.clone());
                }
              }
            }
          };

          if (sqTargets && sqTargets.length > 0) {
            for (let ti = 0; ti < sqTargets.length; ti++) {
              const st = sqTargets[ti];
              if (!st.isDowned) testBeam(st.pos, st.eyeY, st.index);
            }
          } else if (!playerDowned) {
            testBeam(playerPos, playerEyeY, 0);
          }
        }

        if (boss.timer >= boss.duration) {
          boss.special = 'none';
          boss.telegraphLabel = null;
          boss.cooldown1 = 7.5 * cdMult;
          z.state = 'chasing';
        }
        return;
      }

      case 'tesla_charge': {
        if (boss.phase === 'telegraph') {
          this.faceTarget(z, playerPos.x, playerPos.z, dt * 9);
          if (boss.timer >= boss.duration) {
            boss.phase = 'active';
            boss.timer = 0;
            boss.duration = 1.2;
            const dx = playerPos.x - z.position.x;
            const dz = playerPos.z - z.position.z;
            const len = Math.hypot(dx, dz);
            if (len > 1e-4) {
              boss.dir.set(dx / len, 0, dz / len);
            } else {
              boss.dir.set(Math.sin(z.rotationY), 0, Math.cos(z.rotationY));
            }
            z.rotationY = Math.atan2(boss.dir.x, boss.dir.z);
          }
          return;
        }

        // Active Bull Charge at 9.4 m/s for 1.2s
        const stepDist = 9.4 * dt;
        const intendedX = z.position.x + boss.dir.x * stepDist;
        const intendedZ = z.position.z + boss.dir.z * stepDist;
        z.position.x = intendedX;
        z.position.z = intendedZ;
        z.position.y = 0;

        this.resolveWallCollisions(z, colliders);
        this.updateZombieZone(z);

        const pushX = z.position.x - intendedX;
        const pushZ = z.position.z - intendedZ;
        const pushMag = Math.hypot(pushX, pushZ);
        const headOnPush = -(pushX * boss.dir.x + pushZ * boss.dir.z);

        // Wall / pillar slam -> stuns Tesla Abomination for 2.5s & exposes weakpoint!
        if (headOnPush > 0.04 || pushMag > Math.max(0.05, stepDist * 0.35)) {
          z.stunTimer = Math.max(z.stunTimer, 2.5);
          z.weakpointBroken = true;
          boss.special = 'none';
          boss.telegraphLabel = null;
          boss.cooldown2 = 10.5 * cdMult;
          z.state = 'chasing';
          z.pathRepathTimer = 0;
          bossEvents.push({
            type: 'boss_stagger',
            pos: z.position.clone(),
            kind: 'tesla_abomination',
          });
          audio.playBossCue?.('stagger');
          return;
        }

        // Player/Squad collision -> 55 dmg + heavy knockback
        if (sqTargets && sqTargets.length > 0) {
          for (let ti = 0; ti < sqTargets.length; ti++) {
            const st = sqTargets[ti];
            const bit = 1 << st.index;
            if (st.isDowned || (boss.hitTargetMask & bit) !== 0) continue;
            const dPlayer = Math.hypot(st.pos.x - z.position.x, st.pos.z - z.position.z);
            if (dPlayer <= z.bodyRadius + 0.65 && Math.abs(st.pos.y - z.position.y) < 2.2) {
              boss.hitTargetMask |= bit;
              pushHit(st.index, 55, z.position.clone(), 14.0);
            }
          }
        } else if (!boss.hasHitPlayer && !playerDowned) {
          const dPlayer = Math.hypot(playerPos.x - z.position.x, playerPos.z - z.position.z);
          if (dPlayer <= z.bodyRadius + 0.65 && Math.abs(playerPos.y - z.position.y) < 2.2) {
            boss.hasHitPlayer = true;
            pushHit(0, 55, z.position.clone(), 14.0);
          }
        }

        if (boss.timer >= boss.duration) {
          boss.special = 'none';
          boss.telegraphLabel = null;
          boss.cooldown2 = 10.5 * cdMult;
          z.state = 'chasing';
          z.pathRepathTimer = 0;
        }
        return;
      }
    }
  }

  private isLineOccludedByColliders(
    x0: number,
    y0: number,
    z0: number,
    x1: number,
    y1: number,
    z1: number,
    colliders: AABB[]
  ): boolean {
    const dx = x1 - x0;
    const dy = y1 - y0;
    const dz = z1 - z0;
    const len = Math.hypot(dx, dy, dz);
    if (len < 1e-4) {
      return false;
    }
    const inv = 1 / len;
    const nx = dx * inv;
    const ny = dy * inv;
    const nz = dz * inv;
    const maxT = Math.max(0.01, len - 0.05);

    for (let i = 0; i < colliders.length; i++) {
      const col = colliders[i];
      if (col.blocksBullets === false) {
        continue;
      }
      const t = intersectRayAABB(x0, y0, z0, nx, ny, nz, maxT, col);
      if (t >= 0) {
        return true;
      }
    }
    return false;
  }

  private updateAttackingZombie(
    z: ZombieEntity,
    extra: ZombieExtraState,
    dt: number,
    playerPos: THREE.Vector3,
    playerDowned: boolean,
    colliders: AABB[],
    playerHits: Array<{ damage: number; from: THREE.Vector3; knockback?: number }>
  ): void {
    if (playerDowned) {
      z.state = 'chasing';
      return;
    }

    this.faceTarget(z, playerPos.x, playerPos.z, dt * 11);

    const dx = playerPos.x - z.position.x;
    const dz = playerPos.z - z.position.z;
    const dist = Math.hypot(dx, dz);

    // Slight forward lunge during windup (rebalanced Hellhound lunge: 0.50 * speed)
    if (!extra.attackHasStruck && dist > 0.85) {
      const cryoMult = z.elementalStatus?.kind === 'cryofreeze' ? 0.6 : 1.0;
      const lungeSpeed =
        (z.kind === 'hellhound' ? z.speed * 0.50 : z.speed * 0.32) * cryoMult;
      z.position.x += (dx / dist) * lungeSpeed * dt;
      z.position.z += (dz / dist) * lungeSpeed * dt;
      this.resolveWallCollisions(z, colliders);
    }

    extra.attackElapsed += dt;

    // Deal damage after windup if player is still within dodgeable swipe reach
    if (!extra.attackHasStruck && extra.attackElapsed >= extra.attackWindup) {
      extra.attackHasStruck = true;
      const strikeDist = Math.hypot(playerPos.x - z.position.x, playerPos.z - z.position.z);
      if (strikeDist <= z.attackRange + 0.55 && Math.abs(playerPos.y - z.position.y) < 2.2) {
        playerHits.push({
          damage: z.attackDamage,
          from: z.position.clone(),
        });
      }
    }

    if (extra.attackElapsed >= extra.attackDuration) {
      z.attackTimer = z.attackCooldown;
      z.state = 'chasing';
    }
  }

  private updateDyingZombie(
    z: ZombieEntity,
    _rig: ZombieRig,
    extra: ZombieExtraState,
    dt: number,
    colliders: AABB[]
  ): void {
    const totalDeathDuration = z.isBoss ? 2.8 : 2.2;
    const elapsed = Math.max(0, totalDeathDuration - z.deathTimer);
    const fallT = Math.min(1, elapsed / 0.42);
    const eased = 1 - Math.pow(1 - fallT, 2);

    z.mesh.rotation.x = extra.fallPitchTarget * eased;
    z.mesh.rotation.z = extra.fallRollTarget * eased;

    if (Math.abs(z.velocity.x) > 0.02 || Math.abs(z.velocity.z) > 0.02) {
      z.position.x += z.velocity.x * dt;
      z.position.z += z.velocity.z * dt;
      const drag = Math.exp(-4.5 * dt);
      z.velocity.x *= drag;
      z.velocity.z *= drag;
      this.resolveWallCollisions(z, colliders);
    }

    // Settle onto ground if killed mid-vault / mid-leap, then gently sink during final 0.7s
    if (z.deathTimer > 0.7) {
      if (z.position.y > 0) {
        z.position.y = Math.max(0, z.position.y - dt * 4.5);
      }
    } else {
      z.position.y -= dt * 0.75;
    }

    z.mesh.position.copy(z.position);
  }

  private resolveWallCollisions(z: ZombieEntity, colliders: AABB[]): void {
    const r = z.bodyRadius;
    const rSq = r * r;
    const zMinY = z.position.y + 0.12;
    const zMaxY = z.position.y + z.bodyHeight;

    for (let iter = 0; iter < 2; iter++) {
      for (let i = 0; i < colliders.length; i++) {
        const c = colliders[i];
        if (c.maxY <= zMinY || c.minY >= zMaxY) {
          continue;
        }

        const closestX = Math.max(c.minX, Math.min(z.position.x, c.maxX));
        const closestZ = Math.max(c.minZ, Math.min(z.position.z, c.maxZ));
        const dx = z.position.x - closestX;
        const dz = z.position.z - closestZ;
        const dSq = dx * dx + dz * dz;

        if (dSq >= rSq) {
          continue;
        }

        if (dSq > 1e-8) {
          const d = Math.sqrt(dSq);
          const push = r - d;
          z.position.x += (dx / d) * push;
          z.position.z += (dz / d) * push;
        } else {
          // Center embedded inside AABB: push out along shallowest axis
          const penLeft = Math.abs(z.position.x - c.minX);
          const penRight = Math.abs(c.maxX - z.position.x);
          const penTop = Math.abs(z.position.z - c.minZ);
          const penBottom = Math.abs(c.maxZ - z.position.z);
          const minPen = Math.min(penLeft, penRight, penTop, penBottom);

          if (minPen === penLeft) z.position.x = c.minX - r;
          else if (minPen === penRight) z.position.x = c.maxX + r;
          else if (minPen === penTop) z.position.z = c.minZ - r;
          else z.position.z = c.maxZ + r;
        }
      }
    }
  }

  private updateZombieZone(z: ZombieEntity): void {
    const zones = this.mapDef.zones;
    for (let i = 0; i < zones.length; i++) {
      const zb = zones[i];
      if (
        z.position.x >= zb.minX &&
        z.position.x <= zb.maxX &&
        z.position.z >= zb.minZ &&
        z.position.z <= zb.maxZ
      ) {
        z.zone = zb.id;
        return;
      }
    }
  }

  private faceTarget(z: ZombieEntity, tx: number, tz: number, lerpFactor: number): void {
    const dx = tx - z.position.x;
    const dz = tz - z.position.z;
    if (dx * dx + dz * dz < 1e-6) return;
    const desired = Math.atan2(dx, dz);
    z.rotationY += wrapAngleDelta(desired, z.rotationY) * Math.min(1, lerpFactor);
  }

  private pickGroaningZombie(playerPos: THREE.Vector3): ZombieEntity | null {
    const nearby: ZombieEntity[] = [];
    for (let i = 0; i < this.zombies.length; i++) {
      const z = this.zombies[i];
      if (z.countedDead || z.state === 'dying') continue;
      const d = Math.hypot(z.position.x - playerPos.x, z.position.z - playerPos.z);
      if (d < 26) {
        nearby.push(z);
      }
    }
    if (nearby.length === 0) return null;
    return nearby[Math.floor(Math.random() * nearby.length)];
  }

  // ==========================================================================
  // Hitbox Raycasting, Damage, Armor, Boss Weakpoints, Crawlers & Scoring
  // ==========================================================================

  private raycastZombieHitbox(
    z: ZombieEntity,
    ox: number,
    oy: number,
    oz: number,
    dx: number,
    dy: number,
    dz: number,
    maxDist: number
  ): { t: number; isHeadshot: boolean } | null {
    const fx = Math.sin(z.rotationY);
    const fz = Math.cos(z.rotationY);
    const px = z.position.x;
    const py = z.position.y;
    const pz = z.position.z;

    let tHead = -1;
    let tBody = -1;
    let weakpointBias = 0.25;

    if (z.kind === 'hellhound') {
      if (z.hasHead) {
        tHead = intersectRaySphere(
          ox,
          oy,
          oz,
          dx,
          dy,
          dz,
          px + fx * 0.54,
          py + 0.72,
          pz + fz * 0.54,
          0.26,
          maxDist
        );
      }
      tBody = intersectRayCapsule(
        ox,
        oy,
        oz,
        dx,
        dy,
        dz,
        px - fx * 0.4,
        py + 0.56,
        pz - fz * 0.4,
        px + fx * 0.38,
        py + 0.58,
        pz + fz * 0.38,
        0.36,
        maxDist
      );
    } else if (z.kind === 'crawler') {
      if (z.hasHead) {
        tHead = intersectRaySphere(
          ox,
          oy,
          oz,
          dx,
          dy,
          dz,
          px + fx * 0.42,
          py + 0.44,
          pz + fz * 0.42,
          0.25,
          maxDist
        );
      }
      tBody = intersectRayCapsule(
        ox,
        oy,
        oz,
        dx,
        dy,
        dz,
        px - fx * 0.16,
        py + 0.26,
        pz - fz * 0.16,
        px + fx * 0.3,
        py + 0.3,
        pz + fz * 0.3,
        0.36,
        maxDist
      );
    } else if (z.kind === 'brute') {
      if (z.hasHead) {
        tHead = intersectRaySphere(
          ox,
          oy,
          oz,
          dx,
          dy,
          dz,
          px + fx * 0.08,
          py + 2.08,
          pz + fz * 0.08,
          0.34,
          maxDist
        );
      }
      tBody = intersectRayCapsule(
        ox,
        oy,
        oz,
        dx,
        dy,
        dz,
        px,
        py + 0.25,
        pz,
        px,
        py + 1.82,
        pz,
        z.bodyRadius,
        maxDist
      );
    } else if (z.kind === 'panzer_soldat') {
      // Weakpoints: Head Visor AND Front Glowing Chest Core
      const tVisor = intersectRaySphere(
        ox,
        oy,
        oz,
        dx,
        dy,
        dz,
        px + fx * 0.14,
        py + 2.22,
        pz + fz * 0.14,
        0.42,
        maxDist
      );
      const tCore = intersectRaySphere(
        ox,
        oy,
        oz,
        dx,
        dy,
        dz,
        px + fx * 0.42,
        py + 1.50,
        pz + fz * 0.42,
        0.34,
        maxDist
      );
      if (tVisor >= 0 && tCore >= 0) {
        tHead = Math.min(tVisor, tCore);
      } else {
        tHead = tVisor >= 0 ? tVisor : tCore;
      }
      weakpointBias = 0.35;
      tBody = intersectRayCapsule(
        ox,
        oy,
        oz,
        dx,
        dy,
        dz,
        px,
        py + 0.45,
        pz,
        px,
        py + 1.65,
        pz,
        0.68,
        maxDist
      );
    } else if (z.kind === 'tesla_abomination' || z.kind === 'lazarus_warden') {
      // Weakpoints: Head Element-115 Crystal Cluster / Warden Reactor Crown
      const wOff = z.kind === 'lazarus_warden' ? 2.75 : 2.34;
      const wRad = z.kind === 'lazarus_warden' ? 0.56 : 0.46;
      const tHeadCrystal = intersectRaySphere(
        ox,
        oy,
        oz,
        dx,
        dy,
        dz,
        px + fx * 0.20,
        py + wOff,
        pz + fz * 0.20,
        wRad,
        maxDist
      );
      const tDorsalCrystal = intersectRaySphere(
        ox,
        oy,
        oz,
        dx,
        dy,
        dz,
        px - fx * 0.22,
        py + (wOff - 0.12),
        pz - fz * 0.22,
        wRad - 0.02,
        maxDist
      );
      if (tHeadCrystal >= 0 && tDorsalCrystal >= 0) {
        tHead = Math.min(tHeadCrystal, tDorsalCrystal);
      } else {
        tHead = tHeadCrystal >= 0 ? tHeadCrystal : tDorsalCrystal;
      }
      weakpointBias = 0.38;
      tBody = intersectRayCapsule(
        ox,
        oy,
        oz,
        dx,
        dy,
        dz,
        px,
        py + 0.45,
        pz,
        px,
        py + 1.72,
        pz,
        0.72,
        maxDist
      );
    } else {
      // Standard walker / runner / sprinter
      if (z.hasHead) {
        tHead = intersectRaySphere(
          ox,
          oy,
          oz,
          dx,
          dy,
          dz,
          px + fx * 0.06,
          py + 1.64,
          pz + fz * 0.06,
          0.25,
          maxDist
        );
      }
      tBody = intersectRayCapsule(
        ox,
        oy,
        oz,
        dx,
        dy,
        dz,
        px,
        py + 0.2,
        pz,
        px,
        py + 1.38,
        pz,
        z.bodyRadius,
        maxDist
      );
    }

    // Prioritize crisp headshots / boss weakpoints whenever the ray hits them cleanly
    if (tHead >= 0 && (tBody < 0 || tHead <= tBody + weakpointBias)) {
      return { t: tHead, isHeadshot: true };
    }
    if (tBody >= 0) {
      return { t: tBody, isHeadshot: false };
    }
    return null;
  }

  private applyDamageToZombie(
    z: ZombieEntity,
    opts: {
      rawDamage: number;
      headshotMult?: number;
      deadshotActive?: boolean;
      isHeadshot: boolean;
      isMelee: boolean;
      instaKill: boolean;
      doublePoints: boolean;
      makeCrawlers: boolean;
      knockbackDir?: THREE.Vector3;
      knockbackForce?: number;
      bypassArmorMitigation?: boolean;
    }
  ): ZombieDamageResult {
    const ptMult = opts.doublePoints ? 2 : 1;
    const baseRaw = Math.max(1, opts.rawDamage);
    const wasFullHp = z.hp >= z.maxHp * 0.98;
    let effectiveDamage = baseRaw;
    let armorBroken = false;

    // 1. Apply headshot / boss weakpoint multipliers & Deadshot Daiquiri bonuses
    if (opts.isHeadshot) {
      let critMult: number;
      if (z.kind === 'panzer_soldat') {
        critMult = z.weakpointBroken ? 3.0 : 2.4;
      } else if (z.kind === 'tesla_abomination' || z.kind === 'lazarus_warden') {
        critMult = z.stunTimer > 0 || z.weakpointBroken ? 3.0 : 2.5;
      } else {
        critMult = opts.headshotMult ?? 1.0;
      }

      if (opts.deadshotActive) {
        critMult *= 1.35;
        if (wasFullHp) {
          critMult *= 1.5;
        }
      }
      effectiveDamage = baseRaw * critMult;
    }

    // 2. Cap infinite-damage Wonder Weapons (Thundergun / Wunderwaffe 99999) against Bosses
    if (z.isBoss && baseRaw >= 50000) {
      effectiveDamage = 2600;
      z.stunTimer = Math.max(z.stunTimer, 1.4);
    }

    // 3. Insta-Kill vs Boss/Brute armor handling
    if (opts.instaKill) {
      if (isBossKind(z.kind)) {
        if (z.armorHp > 0) {
          z.armorHp = 0;
          armorBroken = true;
          this.triggerBossArmorBreak(z);
        }
        effectiveDamage = Math.max(effectiveDamage * 2.0, Math.ceil(z.maxHp * 0.18));
      } else if (z.kind === 'brute') {
        // Insta-Kill deals massive damage to Brutes & shatters remaining helmet armor
        if (z.armorHp > 0) {
          z.armorHp = 0;
          armorBroken = true;
          this.shatterBruteHelmet(z);
        }
        effectiveDamage = Math.max(effectiveDamage * 4, Math.ceil(z.maxHp * 0.55));
      } else {
        effectiveDamage = Math.max(effectiveDamage, z.hp + 999);
      }
    } else if (z.kind === 'panzer_soldat') {
      if (!opts.isHeadshot && !opts.bypassArmorMitigation) {
        // Armored Panzer body takes 0.50x dmg
        effectiveDamage *= 0.5;
      }
      if (z.armorHp > 0) {
        const armorDrain = opts.isHeadshot ? baseRaw * 1.15 : baseRaw * 0.45;
        z.armorHp -= armorDrain;
        if (z.armorHp <= 0) {
          z.armorHp = 0;
          armorBroken = true;
          this.triggerBossArmorBreak(z);
        }
      }
    } else if (z.kind === 'tesla_abomination' || z.kind === 'lazarus_warden') {
      if (z.armorHp > 0) {
        if (!opts.isHeadshot && !opts.bypassArmorMitigation) {
          effectiveDamage *= 0.65;
        }
        const armorDrain = opts.isHeadshot ? baseRaw * 1.15 : baseRaw * 0.5;
        z.armorHp -= armorDrain;
        if (z.armorHp <= 0) {
          z.armorHp = 0;
          armorBroken = true;
          this.triggerBossArmorBreak(z);
        }
      }
    } else if (z.kind === 'brute' && z.armorHp > 0 && !opts.bypassArmorMitigation) {
      // Brute armor absorbs initial hits before shattering on headshots / heavy fire
      if (opts.isHeadshot) {
        const armorDrain = effectiveDamage * 1.15;
        z.armorHp -= armorDrain;
        effectiveDamage *= 0.3;
      } else {
        const armorDrain = effectiveDamage * 0.55;
        z.armorHp -= armorDrain;
        effectiveDamage *= 0.5;
      }
      if (z.armorHp <= 0) {
        z.armorHp = 0;
        armorBroken = true;
        this.shatterBruteHelmet(z);
      }
    }

    // 4. Cryofreeze chilled vulnerability (+25% incoming dmg, +45% on Hellhounds & Panzer!)
    if (!opts.instaKill && z.elementalStatus?.kind === 'cryofreeze' && z.elementalStatus.timer > 0) {
      const cryoAmp = z.kind === 'hellhound' || z.kind === 'panzer_soldat' ? 1.45 : 1.25;
      effectiveDamage *= cryoAmp;
    }

    const damageDealt = Math.round(effectiveDamage);
    z.hp -= damageDealt;
    z.hitFlashTimer = 0.12;

    // Immediate Phase 2 flag update when 2-phase bosses drop below 50% HP (never revert Warden Phase 3!)
    if (z.hp > 0 && z.isBoss && z.kind !== 'lazarus_warden' && (z.bossPhase ?? 1) < 2 && z.hp < z.maxHp * 0.5) {
      z.bossPhase = 2;
    }

    const rig = this.rigs.get(z.id);
    if (rig) {
      this.applyHitFlashVisual(rig, z.hitFlashTimer);
    }

    // Apply hit knockback & stagger
    if (opts.knockbackDir && opts.knockbackForce && opts.knockbackForce > 0) {
      const resist = z.isBoss ? 0.12 : z.kind === 'brute' ? 0.4 : 1.0;
      z.velocity.x += opts.knockbackDir.x * opts.knockbackForce * resist;
      z.velocity.z += opts.knockbackDir.z * opts.knockbackForce * resist;
      if (!z.isBoss && opts.knockbackForce >= 3.2) {
        z.stunTimer = Math.max(z.stunTimer, z.kind === 'brute' ? 0.12 : 0.28);
      }
    }

    // Check kill
    if (z.hp <= 0) {
      if (opts.isHeadshot && z.hasHead && !z.isBoss) {
        this.popZombieHead(z);
      }

      let basePoints: number;
      if (opts.isMelee) {
        basePoints = 130;
      } else if (opts.isHeadshot) {
        basePoints = 100;
      } else {
        basePoints = 60;
      }

      if (z.isBoss) {
        basePoints += 1500;
      } else if (z.kind === 'brute') {
        basePoints += 500;
      }

      this.killZombie(z, opts.knockbackDir, opts.knockbackForce ?? 2.0);

      return {
        zombie: z,
        hit: true,
        isHeadshot: opts.isHeadshot,
        killed: true,
        becameCrawler: false,
        pointsAwarded: basePoints * ptMult,
        damageDealt,
        ...(armorBroken ? { armorBroken: true } : {}),
        ...(z.isBoss ? { isBossKill: true } : {}),
      };
    }

    // Dynamic Crawler conversion when explosive splash drops a standard zombie below 35% HP
    let becameCrawler = false;
    if (
      opts.makeCrawlers &&
      !z.isBoss &&
      z.kind !== 'crawler' &&
      z.kind !== 'hellhound' &&
      z.kind !== 'brute' &&
      z.hp <= z.maxHp * 0.35
    ) {
      this.convertToCrawler(z);
      becameCrawler = true;
    }

    return {
      zombie: z,
      hit: true,
      isHeadshot: opts.isHeadshot,
      killed: false,
      becameCrawler,
      pointsAwarded: 10 * ptMult,
      damageDealt,
      ...(armorBroken ? { armorBroken: true } : {}),
    };
  }

  private triggerBossArmorBreak(z: ZombieEntity): void {
    if (!isBossKind(z.kind)) return;
    z.weakpointBroken = true;
    z.stunTimer = Math.max(z.stunTimer, 1.5);
    this.shatterBossFaceplate(z);
    if (z.kind === 'panzer_soldat') {
      z.bossPhase = 2;
    }
    this.pendingBossEvents.push({
      type: 'boss_stagger',
      pos: z.position.clone(),
      kind: z.kind,
    });
  }

  private spreadNapalm(
    origin: THREE.Vector3,
    excludeId: number,
    dps: number,
    doublePoints: boolean
  ): void {
    const candidates: Array<{ z: ZombieEntity; dist: number }> = [];
    for (let i = 0; i < this.zombies.length; i++) {
      const other = this.zombies[i];
      if (other.id === excludeId || other.countedDead || other.state === 'dying') {
        continue;
      }
      if (other.elementalStatus?.kind === 'napalm_burst') {
        continue;
      }
      const d = Math.hypot(other.position.x - origin.x, other.position.z - origin.z);
      if (d <= 4.8) {
        candidates.push({ z: other, dist: d });
      }
    }
    candidates.sort((a, b) => a.dist - b.dist);
    const spreadCount = Math.min(2, candidates.length);
    for (let i = 0; i < spreadCount; i++) {
      const target = candidates[i].z;
      target.elementalStatus = { kind: 'napalm_burst', timer: 3.5, dps };
      const ex = this.extras.get(target.id);
      if (ex) {
        ex.dotTickTimer = 0;
        ex.napalmDoublePoints = doublePoints;
      }
    }
  }

  private killZombie(z: ZombieEntity, knockbackDir?: THREE.Vector3, knockbackForce = 2.0): void {
    const extra = this.extras.get(z.id);

    // Spread Napalm Burst fire to up to 2 nearby zombies on death!
    const burningDps =
      z.elementalStatus?.kind === 'napalm_burst'
        ? (z.elementalStatus.dps ?? Math.round(220 + Math.max(1, this.round) * 65))
        : null;

    z.hp = 0;
    z.state = 'dying';
    z.countedDead = true;
    z.deathTimer = z.isBoss ? 2.8 : 2.2;
    z.elementalStatus = null;

    if (extra?.boss) {
      extra.boss.special = 'none';
      extra.boss.telegraphLabel = null;
    }

    z.mesh.scale.setScalar(extra ? extra.baseScale : 1);

    // Extinguish glowing eyes on death
    for (let i = 0; i < z.eyeMeshes.length; i++) {
      z.eyeMeshes[i].visible = false;
    }

    if (extra) {
      extra.fallPitchTarget = z.kind === 'crawler' ? 0.35 : -Math.PI * 0.48;
      extra.fallRollTarget = (Math.random() - 0.5) * 0.65;
    }

    if (knockbackDir && knockbackForce > 0) {
      const slide = Math.min(12, knockbackForce * (z.isBoss ? 0.25 : z.kind === 'brute' ? 0.5 : 1.0));
      z.velocity.x = knockbackDir.x * slide;
      z.velocity.z = knockbackDir.z * slide;
    }

    if (burningDps !== null) {
      this.spreadNapalm(z.position, z.id, burningDps, extra?.napalmDoublePoints ?? false);
    }

    if (z.isBoss) {
      this.pendingBossKilledPositions.push(z.position.clone());
    }

    // Track final Hellhound death location for guaranteed Max Ammo drop
    if (this.isHellhoundRound && this.zombiesToSpawn === 0 && this.getAliveCount() === 0) {
      this.pendingLastHellhoundDeathPos = z.position.clone();
    }
  }

  private popZombieHead(z: ZombieEntity): void {
    z.hasHead = false;
    if (z.headMesh) {
      z.headMesh.visible = false;
    }
    const rig = this.rigs.get(z.id);
    if (rig && rig.type === 'humanoid') {
      rig.neckStump.visible = true;
    }
  }

  private shatterBruteHelmet(z: ZombieEntity): void {
    const rig = this.rigs.get(z.id);
    if (rig && rig.type === 'humanoid' && rig.helmet) {
      rig.helmet.visible = false;
    }
  }

  private shatterBossFaceplate(z: ZombieEntity): void {
    const rig = this.rigs.get(z.id);
    if (rig && rig.type === 'humanoid' && rig.helmet) {
      rig.helmet.visible = false;
    }
  }

  private convertToCrawler(z: ZombieEntity): void {
    z.kind = 'crawler';
    z.speed = 1.1;
    z.bodyHeight = 0.55;
    z.bodyRadius = 0.38;
    z.attackRange = 1.35;

    const rig = this.rigs.get(z.id);
    if (rig) {
      this.applyCrawlerRigPose(z, rig);
    }
  }

  private applyCrawlerRigPose(z: ZombieEntity, rig: ZombieRig): void {
    if (rig.type === 'humanoid') {
      rig.leftLeg.visible = false;
      rig.rightLeg.visible = false;
      rig.crawlerStump.visible = true;
      if (rig.pelvis) {
        rig.pelvis.position.y = 0.24;
      } else {
        rig.torso.position.y = 0.24;
      }
      rig.torso.rotation.x = 1.28;
      rig.head.rotation.x = -0.95;
    }

    // Shift eyes to orange-amber crawler glow (works on both GLB Standard and procedural Basic mats)
    for (let i = 0; i < z.eyeMeshes.length; i++) {
      const rawMat = z.eyeMeshes[i].material;
      const mats: THREE.Material[] = Array.isArray(rawMat) ? rawMat : [rawMat];
      for (let m = 0; m < mats.length; m++) {
        const mat = mats[m];
        if (mat instanceof THREE.MeshBasicMaterial) {
          mat.color.setHex(0xff7b00);
        } else if (mat instanceof THREE.MeshStandardMaterial) {
          mat.color.setHex(0xff7b00);
          mat.emissive.setHex(0xff6a00);
        }
      }
    }
  }

  // ==========================================================================
  // Blender GLB & Procedural Articulated 3D Meshes (Zombies, Hounds & Bosses)
  // ==========================================================================

  private buildBossMesh(kind: BossKind): {
    mesh: THREE.Group;
    headMesh: THREE.Object3D;
    eyeMeshes: THREE.Mesh[];
    rig: HumanoidRig;
    baseScale: number;
  } {
    const propsMap = this.assets?.props as Record<string, THREE.Group | undefined> | undefined;
    const glbTemplate = propsMap?.[kind];
    if (glbTemplate) {
      const glbBuilt = this.buildGlbBossMesh(kind, glbTemplate);
      if (glbBuilt) {
        return glbBuilt;
      }
    }

    if (kind === 'panzer_soldat') {
      return this.buildProceduralPanzerMesh();
    }
    if (kind === 'lazarus_warden') {
      const built = this.buildProceduralTeslaMesh();
      built.baseScale *= 1.32;
      const crownMat = new THREE.MeshStandardMaterial({
        color: 0xff2244,
        emissive: 0xff1144,
        emissiveIntensity: 3.4,
        roughness: 0.2,
        metalness: 0.6,
      });
      const crownRing = new THREE.Mesh(this.geos.wardenCrown, crownMat);
      crownRing.position.set(0, 2.55, 0);
      crownRing.rotation.x = Math.PI / 2;
      built.mesh.add(crownRing);
      built.rig.disposableMaterials.push(crownMat);
      return built;
    }
    return this.buildProceduralTeslaMesh();
  }

  private buildGlbBossMesh(
    kind: BossKind,
    template: THREE.Group
  ): {
    mesh: THREE.Group;
    headMesh: THREE.Object3D;
    eyeMeshes: THREE.Mesh[];
    rig: HumanoidRig;
    baseScale: number;
  } | null {
    const cloned = cloneModelWithUniqueMaterials(template);

    const foundTorso = cloned.getObjectByName('Torso');
    const foundHead = cloned.getObjectByName('Head');
    const foundLeftArm = cloned.getObjectByName('ArmL');
    const foundRightArm = cloned.getObjectByName('ArmR');
    const foundLeftLeg = cloned.getObjectByName('LegL');
    const foundRightLeg = cloned.getObjectByName('LegR');

    const root = new THREE.Group();
    let torso: THREE.Object3D;
    let head: THREE.Object3D;
    let leftArm: THREE.Object3D;
    let rightArm: THREE.Object3D;
    let leftLeg: THREE.Object3D;
    let rightLeg: THREE.Object3D;

    if (foundTorso && foundHead && foundLeftArm && foundRightArm && foundLeftLeg && foundRightLeg) {
      root.add(cloned);
      torso = foundTorso;
      head = foundHead;
      leftArm = foundLeftArm;
      rightArm = foundRightArm;
      leftLeg = foundLeftLeg;
      rightLeg = foundRightLeg;
    } else {
      // Graceful articulated wrapper if boss GLB uses a unified hierarchy
      const pivot = new THREE.Group();
      pivot.add(cloned);
      root.add(pivot);
      torso = pivot;
      head = foundHead ?? new THREE.Group();
      if (!foundHead) {
        head.position.set(0, kind === 'panzer_soldat' ? 2.2 : 2.34, 0.14);
        pivot.add(head);
      }
      leftArm = foundLeftArm ?? new THREE.Group();
      rightArm = foundRightArm ?? new THREE.Group();
      leftLeg = foundLeftLeg ?? new THREE.Group();
      rightLeg = foundRightLeg ?? new THREE.Group();
    }

    const helmet =
      cloned.getObjectByName('Helmet') ??
      cloned.getObjectByName('Faceplate') ??
      cloned.getObjectByName('Collar') ??
      (kind === 'panzer_soldat' ? cloned.getObjectByName('Visor') : null) ??
      undefined;
    const coreMesh =
      cloned.getObjectByName('ChestCore') ??
      cloned.getObjectByName('Core') ??
      undefined;
    const dorsalCrystals = cloned.getObjectByName('DorsalCrystals');
    const crystalMeshes = dorsalCrystals ? [dorsalCrystals] : undefined;

    const eyeMeshSet = new Set<THREE.Mesh>();
    const collectMeshesFrom = (node: THREE.Object3D | undefined | null) => {
      if (!node) return;
      if ((node as THREE.Mesh).isMesh) {
        eyeMeshSet.add(node as THREE.Mesh);
      } else {
        node.traverse((child) => {
          if ((child as THREE.Mesh).isMesh) {
            eyeMeshSet.add(child as THREE.Mesh);
          }
        });
      }
    };

    collectMeshesFrom(cloned.getObjectByName('EyeL'));
    collectMeshesFrom(cloned.getObjectByName('EyeR'));
    collectMeshesFrom(cloned.getObjectByName('Visor'));

    const flashMaterials: THREE.MeshStandardMaterial[] = [];
    const baseEmissives: number[] = [];
    const baseEmissiveIntensities: number[] = [];
    const disposableSet = new Set<THREE.Material>();

    cloned.traverse((obj) => {
      if (!(obj as THREE.Mesh).isMesh) return;
      const mesh = obj as THREE.Mesh;
      const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      for (let i = 0; i < mats.length; i++) {
        const mat = mats[i];
        if (!mat) continue;
        disposableSet.add(mat);

        const name = mat.name || '';
        const isGlowingFeature = /eye|visor|core|ember|crystal|flame|plasma|coil|maw/i.test(name);
        if (/eye|visor/i.test(name)) {
          eyeMeshSet.add(mesh);
        }

        if (mat instanceof THREE.MeshStandardMaterial) {
          const hasNativeEmissive = mat.emissive.r + mat.emissive.g + mat.emissive.b > 0.15;
          if (!isGlowingFeature && !hasNativeEmissive) {
            flashMaterials.push(mat);
            baseEmissives.push(mat.emissive.getHex());
            baseEmissiveIntensities.push(mat.emissiveIntensity);
          }
        }
      }
    });

    const dummyMat = new THREE.MeshBasicMaterial({ visible: false });
    disposableSet.add(dummyMat);
    const neckStump = new THREE.Mesh(this.geos.cyl, dummyMat);
    neckStump.visible = false;
    const crawlerStump = new THREE.Mesh(this.geos.cyl, dummyMat);
    crawlerStump.visible = false;

    const rig: HumanoidRig = {
      type: 'humanoid',
      isGlb: true,
      torso,
      baseTorsoY: torso.position.y,
      head,
      helmet,
      neckStump,
      leftArm,
      rightArm,
      leftLeg,
      rightLeg,
      crawlerStump,
      coreMesh,
      crystalMeshes,
      flashMaterials,
      baseEmissives,
      baseEmissiveIntensities,
      disposableMaterials: Array.from(disposableSet),
    };

    return {
      mesh: root,
      headMesh: head,
      eyeMeshes: Array.from(eyeMeshSet),
      rig,
      baseScale: 1.0,
    };
  }

  private buildProceduralPanzerMesh(): {
    mesh: THREE.Group;
    headMesh: THREE.Object3D;
    eyeMeshes: THREE.Mesh[];
    rig: HumanoidRig;
    baseScale: number;
  } {
    const scale = 1.42;
    const root = new THREE.Group();
    const flashMaterials: THREE.MeshStandardMaterial[] = [];
    const baseEmissives: number[] = [];
    const baseEmissiveIntensities: number[] = [];
    const disposableMaterials: THREE.Material[] = [];

    const trackStdMat = (params: THREE.MeshStandardMaterialParameters, flash = true): THREE.MeshStandardMaterial => {
      const mat = new THREE.MeshStandardMaterial(params);
      disposableMaterials.push(mat);
      if (flash) {
        flashMaterials.push(mat);
        baseEmissives.push(mat.emissive.getHex());
        baseEmissiveIntensities.push(mat.emissiveIntensity);
      }
      return mat;
    };

    const armorMat = trackStdMat({ color: 0x262b32, roughness: 0.36, metalness: 0.84 });
    const darkSteelMat = trackStdMat({ color: 0x181c22, roughness: 0.44, metalness: 0.8 });
    const brassMat = trackStdMat({ color: 0x9a5b1e, roughness: 0.35, metalness: 0.78 });
    const skullMat = trackStdMat({ color: 0x857f74, roughness: 0.82, metalness: 0.08 });
    const coreMat = trackStdMat(
      {
        color: 0xffa500,
        emissive: 0xff6a00,
        emissiveIntensity: 3.4,
        roughness: 0.2,
      },
      false
    );
    const jetMat = trackStdMat(
      {
        color: 0x38bdf8,
        emissive: 0xff7b00,
        emissiveIntensity: 2.4,
        roughness: 0.2,
      },
      false
    );
    const visorMat = new THREE.MeshBasicMaterial({ color: 0xff3b00 });
    const eyeMat = new THREE.MeshBasicMaterial({ color: 0xffaa00 });
    const dummyMat = new THREE.MeshBasicMaterial({ visible: false });
    disposableMaterials.push(visorMat, eyeMat, dummyMat);

    const pelvis = new THREE.Group();
    pelvis.position.set(0, 0.9 * scale, 0);
    root.add(pelvis);

    const hips = new THREE.Mesh(this.geos.box, darkSteelMat);
    hips.scale.set(0.52 * scale, 0.24 * scale, 0.36 * scale);
    pelvis.add(hips);

    const torso = new THREE.Group();
    torso.position.set(0, 0.08 * scale, 0);
    pelvis.add(torso);

    // Massive armored Panzer hull
    const chest = new THREE.Mesh(this.geos.box, armorMat);
    chest.scale.set(0.70 * scale, 0.64 * scale, 0.46 * scale);
    chest.position.set(0, 0.34 * scale, 0);
    torso.add(chest);

    // Glowing Chest Reactor Core weakpoint!
    const coreMesh = new THREE.Mesh(this.geos.sphere, coreMat);
    coreMesh.scale.set(0.24 * scale, 0.24 * scale, 0.16 * scale);
    coreMesh.position.set(0, 0.35 * scale, 0.24 * scale);
    torso.add(coreMesh);

    // Protective brass bezel & cage bars around chest core
    const bezel = new THREE.Mesh(this.geos.cyl, brassMat);
    bezel.rotation.x = Math.PI / 2;
    bezel.scale.set(0.28 * scale, 0.06 * scale, 0.28 * scale);
    bezel.position.set(0, 0.35 * scale, 0.22 * scale);
    torso.add(bezel);

    // Massive sloped shoulder pauldrons
    for (const side of [-1, 1] as const) {
      const pauldron = new THREE.Mesh(this.geos.box, armorMat);
      pauldron.scale.set(0.32 * scale, 0.28 * scale, 0.42 * scale);
      pauldron.position.set(0.49 * scale * side, 0.56 * scale, 0);
      pauldron.rotation.z = -0.24 * side;
      torso.add(pauldron);

      const stripe = new THREE.Mesh(this.geos.box, brassMat);
      stripe.scale.set(0.34 * scale, 0.06 * scale, 0.44 * scale);
      stripe.position.set(0.49 * scale * side, 0.62 * scale, 0);
      stripe.rotation.z = -0.24 * side;
      torso.add(stripe);
    }

    // Twin dorsal Jetpack Thrusters
    const jetpackMeshes: THREE.Object3D[] = [];
    for (const side of [-1, 1] as const) {
      const pack = new THREE.Mesh(this.geos.cyl, darkSteelMat);
      pack.scale.set(0.20 * scale, 0.54 * scale, 0.20 * scale);
      pack.position.set(0.20 * scale * side, 0.40 * scale, -0.32 * scale);
      torso.add(pack);

      const nozzle = new THREE.Mesh(this.geos.cyl, jetMat);
      nozzle.scale.set(0.14 * scale, 0.18 * scale, 0.14 * scale);
      nozzle.position.set(0.20 * scale * side, 0.06 * scale, -0.32 * scale);
      torso.add(nozzle);
      jetpackMeshes.push(nozzle);
    }

    // Head (exposed undead skull underneath detachable armored faceplate!)
    const head = new THREE.Group();
    head.position.set(0, 0.78 * scale, 0.05 * scale);
    torso.add(head);

    const skull = new THREE.Mesh(this.geos.box, skullMat);
    skull.scale.set(0.26 * scale, 0.28 * scale, 0.27 * scale);
    head.add(skull);

    const eyeMeshes: THREE.Mesh[] = [];
    for (const side of [-1, 1] as const) {
      const eye = new THREE.Mesh(this.geos.sphere, eyeMat);
      eye.scale.setScalar(0.062 * scale);
      eye.position.set(0.065 * scale * side, 0.03 * scale, 0.135 * scale);
      head.add(eye);
      eyeMeshes.push(eye);
    }

    // Detachable heavy diving-bell armored faceplate with blazing orange-red visor!
    const helmet = new THREE.Group();
    const dome = new THREE.Mesh(this.geos.cyl, armorMat);
    dome.scale.set(0.38 * scale, 0.36 * scale, 0.38 * scale);
    dome.position.set(0, 0.03 * scale, 0.01 * scale);
    helmet.add(dome);

    const visor = new THREE.Mesh(this.geos.box, visorMat);
    visor.scale.set(0.30 * scale, 0.09 * scale, 0.06 * scale);
    visor.position.set(0, 0.04 * scale, 0.19 * scale);
    helmet.add(visor);
    eyeMeshes.push(visor);

    const collar = new THREE.Mesh(this.geos.cyl, brassMat);
    collar.scale.set(0.42 * scale, 0.08 * scale, 0.42 * scale);
    collar.position.set(0, -0.14 * scale, 0);
    helmet.add(collar);
    head.add(helmet);

    // Left Arm: Industrial Flamethrower Cannon
    const leftArm = new THREE.Group();
    leftArm.position.set(-0.46 * scale, 0.52 * scale, 0);
    torso.add(leftArm);
    const lUpper = new THREE.Mesh(this.geos.box, armorMat);
    lUpper.scale.set(0.20 * scale, 0.38 * scale, 0.20 * scale);
    lUpper.position.set(0, -0.18 * scale, 0);
    leftArm.add(lUpper);

    const leftForearm = new THREE.Group();
    leftForearm.position.set(0, -0.36 * scale, 0);
    leftArm.add(leftForearm);
    const flamerBarrel = new THREE.Mesh(this.geos.cyl, darkSteelMat);
    flamerBarrel.scale.set(0.14 * scale, 0.56 * scale, 0.14 * scale);
    flamerBarrel.position.set(0, -0.24 * scale, 0.04 * scale);
    leftForearm.add(flamerBarrel);
    const fuelTank = new THREE.Mesh(this.geos.cyl, brassMat);
    fuelTank.scale.set(0.16 * scale, 0.34 * scale, 0.16 * scale);
    fuelTank.position.set(-0.10 * scale, -0.16 * scale, -0.02 * scale);
    leftForearm.add(fuelTank);
    const pilotFlame = new THREE.Mesh(this.geos.sphere, coreMat);
    pilotFlame.scale.setScalar(0.08 * scale);
    pilotFlame.position.set(0, -0.54 * scale, 0.06 * scale);
    leftForearm.add(pilotFlame);
    leftArm.rotation.x = -1.15;

    // Right Arm: Heavy Hydraulic Claw Gauntlet
    const rightArm = new THREE.Group();
    rightArm.position.set(0.46 * scale, 0.52 * scale, 0);
    torso.add(rightArm);
    const rUpper = new THREE.Mesh(this.geos.box, armorMat);
    rUpper.scale.set(0.20 * scale, 0.38 * scale, 0.20 * scale);
    rUpper.position.set(0, -0.18 * scale, 0);
    rightArm.add(rUpper);

    const rightForearm = new THREE.Group();
    rightForearm.position.set(0, -0.36 * scale, 0);
    rightArm.add(rightForearm);
    const gauntlet = new THREE.Mesh(this.geos.box, darkSteelMat);
    gauntlet.scale.set(0.24 * scale, 0.40 * scale, 0.24 * scale);
    gauntlet.position.set(0, -0.20 * scale, 0);
    rightForearm.add(gauntlet);
    rightArm.rotation.x = -1.05;

    // Heavy Hydraulic Mech Legs
    const buildMechLeg = (side: -1 | 1) => {
      const legPivot = new THREE.Group();
      legPivot.position.set(0.21 * scale * side, -0.06 * scale, 0);
      pelvis.add(legPivot);

      const thigh = new THREE.Mesh(this.geos.box, armorMat);
      thigh.scale.set(0.24 * scale, 0.44 * scale, 0.26 * scale);
      thigh.position.set(0, -0.21 * scale, 0);
      legPivot.add(thigh);

      const shinPivot = new THREE.Group();
      shinPivot.position.set(0, -0.43 * scale, 0);
      legPivot.add(shinPivot);

      const shin = new THREE.Mesh(this.geos.box, darkSteelMat);
      shin.scale.set(0.22 * scale, 0.42 * scale, 0.26 * scale);
      shin.position.set(0, -0.20 * scale, 0);
      shinPivot.add(shin);

      const boot = new THREE.Mesh(this.geos.box, armorMat);
      boot.scale.set(0.26 * scale, 0.14 * scale, 0.38 * scale);
      boot.position.set(0, -0.40 * scale, 0.05 * scale);
      shinPivot.add(boot);

      return { legPivot, shinPivot };
    };

    const leftLegParts = buildMechLeg(-1);
    const rightLegParts = buildMechLeg(1);

    const neckStump = new THREE.Mesh(this.geos.cyl, dummyMat);
    neckStump.visible = false;
    const crawlerStump = new THREE.Mesh(this.geos.cyl, dummyMat);
    crawlerStump.visible = false;

    const rig: HumanoidRig = {
      type: 'humanoid',
      isGlb: false,
      pelvis,
      torso,
      baseTorsoY: 0.08 * scale,
      head,
      helmet,
      neckStump,
      leftArm,
      leftForearm,
      rightArm,
      rightForearm,
      leftLeg: leftLegParts.legPivot,
      leftShin: leftLegParts.shinPivot,
      rightLeg: rightLegParts.legPivot,
      rightShin: rightLegParts.shinPivot,
      crawlerStump,
      coreMesh,
      jetpackMeshes,
      flashMaterials,
      baseEmissives,
      baseEmissiveIntensities,
      disposableMaterials,
    };

    return { mesh: root, headMesh: head, eyeMeshes, rig, baseScale: 1.0 };
  }

  private buildProceduralTeslaMesh(): {
    mesh: THREE.Group;
    headMesh: THREE.Object3D;
    eyeMeshes: THREE.Mesh[];
    rig: HumanoidRig;
    baseScale: number;
  } {
    const scale = 1.50;
    const root = new THREE.Group();
    const flashMaterials: THREE.MeshStandardMaterial[] = [];
    const baseEmissives: number[] = [];
    const baseEmissiveIntensities: number[] = [];
    const disposableMaterials: THREE.Material[] = [];

    const trackStdMat = (params: THREE.MeshStandardMaterialParameters, flash = true): THREE.MeshStandardMaterial => {
      const mat = new THREE.MeshStandardMaterial(params);
      disposableMaterials.push(mat);
      if (flash) {
        flashMaterials.push(mat);
        baseEmissives.push(mat.emissive.getHex());
        baseEmissiveIntensities.push(mat.emissiveIntensity);
      }
      return mat;
    };

    const fleshMat = trackStdMat({ color: 0x2a2433, roughness: 0.84, metalness: 0.12 });
    const shackleMat = trackStdMat({ color: 0x334155, roughness: 0.42, metalness: 0.8 });
    const copperMat = trackStdMat({ color: 0xb87333, roughness: 0.3, metalness: 0.86 });
    const crystalMat = trackStdMat(
      {
        color: 0x67e8f9,
        emissive: 0x00f5ff,
        emissiveIntensity: 3.8,
        roughness: 0.15,
        metalness: 0.25,
      },
      false
    );
    const coreMat = trackStdMat(
      {
        color: 0x38bdf8,
        emissive: 0x0ea5e9,
        emissiveIntensity: 3.5,
        roughness: 0.18,
      },
      false
    );
    const eyeMat = new THREE.MeshBasicMaterial({ color: 0x00ffff });
    const dummyMat = new THREE.MeshBasicMaterial({ visible: false });
    disposableMaterials.push(eyeMat, dummyMat);

    const pelvis = new THREE.Group();
    pelvis.position.set(0, 0.9 * scale, 0);
    root.add(pelvis);

    const hips = new THREE.Mesh(this.geos.box, fleshMat);
    hips.scale.set(0.48 * scale, 0.24 * scale, 0.34 * scale);
    pelvis.add(hips);

    const torso = new THREE.Group();
    torso.position.set(0, 0.08 * scale, 0);
    pelvis.add(torso);

    // Towering hunched biomechanical chest
    const chest = new THREE.Mesh(this.geos.box, fleshMat);
    chest.scale.set(0.74 * scale, 0.68 * scale, 0.48 * scale);
    chest.position.set(0, 0.36 * scale, 0);
    torso.add(chest);

    // Chest Element-115 Arc Emitter Core
    const coreMesh = new THREE.Mesh(this.geos.sphere, coreMat);
    coreMesh.scale.set(0.28 * scale, 0.28 * scale, 0.20 * scale);
    coreMesh.position.set(0, 0.34 * scale, 0.24 * scale);
    torso.add(coreMesh);

    // Shoulder-mounted Copper Tesla Induction Coils
    for (const side of [-1, 1] as const) {
      const coil = new THREE.Mesh(this.geos.cyl, copperMat);
      coil.scale.set(0.18 * scale, 0.44 * scale, 0.18 * scale);
      coil.position.set(0.44 * scale * side, 0.64 * scale, -0.06 * scale);
      coil.rotation.z = -0.32 * side;
      torso.add(coil);

      const cap = new THREE.Mesh(this.geos.sphere, crystalMat);
      cap.scale.setScalar(0.16 * scale);
      cap.position.set(0.51 * scale * side, 0.84 * scale, -0.06 * scale);
      torso.add(cap);
    }

    // Glowing Dorsal Element-115 Crystal Weakpoint Cluster!
    const crystalMeshes: THREE.Object3D[] = [];
    const dorsalSpecs: Array<[number, number, number, number, number, number]> = [
      [0, 0.72, -0.22, 0.18, 0.48, -0.35],
      [-0.18, 0.64, -0.20, 0.14, 0.38, -0.45],
      [0.18, 0.64, -0.20, 0.14, 0.38, -0.45],
    ];
    for (let i = 0; i < dorsalSpecs.length; i++) {
      const [cx, cy, cz, w, h, rx] = dorsalSpecs[i];
      const shard = new THREE.Mesh(this.geos.box, crystalMat);
      shard.scale.set(w * scale, h * scale, w * scale);
      shard.position.set(cx * scale, cy * scale, cz * scale);
      shard.rotation.set(rx, 0.4 * i, (cx < 0 ? 0.25 : cx > 0 ? -0.25 : 0));
      torso.add(shard);
      crystalMeshes.push(shard);
    }

    // Head with glowing Element-115 Crown Crystals
    const head = new THREE.Group();
    head.position.set(0, 0.78 * scale, 0.10 * scale);
    torso.add(head);

    const skull = new THREE.Mesh(this.geos.box, fleshMat);
    skull.scale.set(0.32 * scale, 0.30 * scale, 0.32 * scale);
    head.add(skull);

    const crownCrystal = new THREE.Mesh(this.geos.box, crystalMat);
    crownCrystal.scale.set(0.18 * scale, 0.34 * scale, 0.18 * scale);
    crownCrystal.position.set(0, 0.24 * scale, -0.02 * scale);
    crownCrystal.rotation.set(-0.2, 0.78, 0);
    head.add(crownCrystal);
    crystalMeshes.push(crownCrystal);

    const eyeMeshes: THREE.Mesh[] = [];
    for (const side of [-1, 1] as const) {
      const eye = new THREE.Mesh(this.geos.sphere, eyeMat);
      eye.scale.setScalar(0.068 * scale);
      eye.position.set(0.08 * scale * side, 0.04 * scale, 0.165 * scale);
      head.add(eye);
      eyeMeshes.push(eye);
    }

    // Detachable Containment Collar / Armor Mask (shatters when armorHp breaks)
    const helmet = new THREE.Group();
    const mask = new THREE.Mesh(this.geos.box, shackleMat);
    mask.scale.set(0.38 * scale, 0.20 * scale, 0.36 * scale);
    mask.position.set(0, -0.06 * scale, 0.02 * scale);
    helmet.add(mask);
    head.add(helmet);

    // Massive Clawed Electrode Arms
    const buildTeslaArm = (side: -1 | 1) => {
      const armPivot = new THREE.Group();
      armPivot.position.set(0.48 * scale * side, 0.54 * scale, 0);
      torso.add(armPivot);

      const upper = new THREE.Mesh(this.geos.box, fleshMat);
      upper.scale.set(0.21 * scale, 0.42 * scale, 0.21 * scale);
      upper.position.set(0, -0.20 * scale, 0);
      armPivot.add(upper);

      const forearmPivot = new THREE.Group();
      forearmPivot.position.set(0, -0.40 * scale, 0);
      armPivot.add(forearmPivot);

      const lower = new THREE.Mesh(this.geos.box, shackleMat);
      lower.scale.set(0.22 * scale, 0.40 * scale, 0.22 * scale);
      lower.position.set(0, -0.19 * scale, 0);
      forearmPivot.add(lower);

      const electrode = new THREE.Mesh(this.geos.box, crystalMat);
      electrode.scale.set(0.10 * scale, 0.22 * scale, 0.10 * scale);
      electrode.position.set(0, -0.42 * scale, 0.05 * scale);
      forearmPivot.add(electrode);
      crystalMeshes.push(electrode);

      armPivot.rotation.x = -1.1;
      return { armPivot, forearmPivot };
    };

    const leftArmParts = buildTeslaArm(-1);
    const rightArmParts = buildTeslaArm(1);

    const buildTeslaLeg = (side: -1 | 1) => {
      const legPivot = new THREE.Group();
      legPivot.position.set(0.22 * scale * side, -0.06 * scale, 0);
      pelvis.add(legPivot);

      const thigh = new THREE.Mesh(this.geos.box, fleshMat);
      thigh.scale.set(0.24 * scale, 0.44 * scale, 0.25 * scale);
      thigh.position.set(0, -0.21 * scale, 0);
      legPivot.add(thigh);

      const shinPivot = new THREE.Group();
      shinPivot.position.set(0, -0.43 * scale, 0);
      legPivot.add(shinPivot);

      const shin = new THREE.Mesh(this.geos.box, shackleMat);
      shin.scale.set(0.21 * scale, 0.42 * scale, 0.23 * scale);
      shin.position.set(0, -0.20 * scale, 0);
      shinPivot.add(shin);

      return { legPivot, shinPivot };
    };

    const leftLegParts = buildTeslaLeg(-1);
    const rightLegParts = buildTeslaLeg(1);

    const neckStump = new THREE.Mesh(this.geos.cyl, dummyMat);
    neckStump.visible = false;
    const crawlerStump = new THREE.Mesh(this.geos.cyl, dummyMat);
    crawlerStump.visible = false;

    const rig: HumanoidRig = {
      type: 'humanoid',
      isGlb: false,
      pelvis,
      torso,
      baseTorsoY: 0.08 * scale,
      head,
      helmet,
      neckStump,
      leftArm: leftArmParts.armPivot,
      leftForearm: leftArmParts.forearmPivot,
      rightArm: rightArmParts.armPivot,
      rightForearm: rightArmParts.forearmPivot,
      leftLeg: leftLegParts.legPivot,
      leftShin: leftLegParts.shinPivot,
      rightLeg: rightLegParts.legPivot,
      rightShin: rightLegParts.shinPivot,
      crawlerStump,
      coreMesh,
      crystalMeshes,
      flashMaterials,
      baseEmissives,
      baseEmissiveIntensities,
      disposableMaterials,
    };

    return { mesh: root, headMesh: head, eyeMeshes, rig, baseScale: 1.0 };
  }

  private buildHumanoidMesh(kind: ZombieKind): {
    mesh: THREE.Group;
    headMesh: THREE.Object3D;
    eyeMeshes: THREE.Mesh[];
    rig: HumanoidRig;
    baseScale: number;
  } {
    const isBrute = kind === 'brute';
    const glbTemplate = isBrute ? this.assets?.props.brute : this.assets?.props.zombie;
    if (glbTemplate) {
      const glbBuilt = this.buildGlbHumanoidMesh(kind, glbTemplate);
      if (glbBuilt) {
        return glbBuilt;
      }
    }

    const scale = isBrute ? 1.35 : 1.0;

    const root = new THREE.Group();
    const flashMaterials: THREE.MeshStandardMaterial[] = [];
    const baseEmissives: number[] = [];
    const baseEmissiveIntensities: number[] = [];
    const disposableMaterials: THREE.Material[] = [];

    const trackStdMat = (params: THREE.MeshStandardMaterialParameters): THREE.MeshStandardMaterial => {
      const mat = new THREE.MeshStandardMaterial(params);
      flashMaterials.push(mat);
      baseEmissives.push(mat.emissive.getHex());
      baseEmissiveIntensities.push(mat.emissiveIntensity);
      disposableMaterials.push(mat);
      return mat;
    };

    const skinHex = SKIN_COLORS[Math.floor(Math.random() * SKIN_COLORS.length)];
    const coatHex = isBrute ? 0x24282f : COAT_COLORS[Math.floor(Math.random() * COAT_COLORS.length)];
    const pantsHex = isBrute ? 0x1b1e23 : PANTS_COLORS[Math.floor(Math.random() * PANTS_COLORS.length)];

    const skinMat = trackStdMat({ color: skinHex, roughness: 0.9, metalness: 0.05 });
    const coatMat = trackStdMat({ color: coatHex, roughness: 0.92, metalness: isBrute ? 0.35 : 0.08 });
    const pantsMat = trackStdMat({ color: pantsHex, roughness: 0.94, metalness: 0.05 });
    const bootMat = trackStdMat({ color: 0x171717, roughness: 0.85, metalness: 0.15 });
    const bloodMat = trackStdMat({ color: 0x6b0f12, roughness: 0.55, metalness: 0.1 });
    const steelMat = isBrute
      ? trackStdMat({ color: 0x323942, roughness: 0.42, metalness: 0.78 })
      : coatMat;

    const eyeColor =
      kind === 'sprinter' ? 0xff2211 : isBrute ? 0xffd166 : kind === 'crawler' ? 0xff7b00 : 0xffaa11;
    const eyeMat = new THREE.MeshBasicMaterial({ color: eyeColor });
    disposableMaterials.push(eyeMat);

    // Pelvis anchor (local height 0.90 standing; scaled by 1.35 for Brute)
    const pelvis = new THREE.Group();
    pelvis.position.set(0, 0.9 * scale, 0);
    root.add(pelvis);

    const hips = new THREE.Mesh(this.geos.box, pantsMat);
    hips.scale.set(0.38 * scale, 0.18 * scale, 0.24 * scale);
    pelvis.add(hips);

    // Tattered coat hem hanging around hips
    const coatHem = new THREE.Mesh(this.geos.box, coatMat);
    coatHem.scale.set(0.43 * scale, 0.24 * scale, 0.27 * scale);
    coatHem.position.set(0, -0.06 * scale, -0.01 * scale);
    pelvis.add(coatHem);

    // Bloodied stump visible only when converted into a Crawler
    const crawlerStump = new THREE.Mesh(this.geos.cyl, bloodMat);
    crawlerStump.scale.set(0.32 * scale, 0.14 * scale, 0.22 * scale);
    crawlerStump.position.set(0, -0.09 * scale, -0.02 * scale);
    crawlerStump.visible = false;
    pelvis.add(crawlerStump);

    // Torso pivot
    const torso = new THREE.Group();
    torso.position.set(0, 0.06 * scale, 0);
    pelvis.add(torso);

    const chest = new THREE.Mesh(this.geos.box, coatMat);
    chest.scale.set((isBrute ? 0.56 : 0.46) * scale, 0.56 * scale, (isBrute ? 0.34 : 0.26) * scale);
    chest.position.set(0, 0.30 * scale, 0);
    torso.add(chest);

    // Bloodied chest tear & grime detail
    const bloodPatch = new THREE.Mesh(this.geos.box, bloodMat);
    bloodPatch.scale.set(0.28 * scale, 0.26 * scale, 0.04 * scale);
    bloodPatch.position.set(0.02 * scale, 0.30 * scale, (isBrute ? 0.175 : 0.135) * scale);
    torso.add(bloodPatch);

    // Exposed dark sternum ribs on standard zombies
    if (!isBrute) {
      const rib = new THREE.Mesh(this.geos.box, skinMat);
      rib.scale.set(0.16, 0.12, 0.03);
      rib.position.set(-0.02, 0.34, 0.145);
      torso.add(rib);
    } else {
      // Heavy riveted steel chestplate & massive shoulder pauldrons for Armored Brute
      const armorPlate = new THREE.Mesh(this.geos.box, steelMat);
      armorPlate.scale.set(0.62 * scale, 0.46 * scale, 0.39 * scale);
      armorPlate.position.set(0, 0.33 * scale, 0.01 * scale);
      torso.add(armorPlate);

      const leftPauldron = new THREE.Mesh(this.geos.box, steelMat);
      leftPauldron.scale.set(0.26 * scale, 0.24 * scale, 0.34 * scale);
      leftPauldron.position.set(-0.42 * scale, 0.52 * scale, 0);
      leftPauldron.rotation.z = 0.22;
      torso.add(leftPauldron);

      const rightPauldron = new THREE.Mesh(this.geos.box, steelMat);
      rightPauldron.scale.set(0.26 * scale, 0.24 * scale, 0.34 * scale);
      rightPauldron.position.set(0.42 * scale, 0.52 * scale, 0);
      rightPauldron.rotation.z = -0.22;
      torso.add(rightPauldron);
    }

    // Neck & bloody popped-head stump
    const neck = new THREE.Mesh(this.geos.cyl, skinMat);
    neck.scale.set(0.11 * scale, 0.12 * scale, 0.11 * scale);
    neck.position.set(0, 0.61 * scale, 0.01 * scale);
    torso.add(neck);

    const neckStump = new THREE.Mesh(this.geos.cyl, bloodMat);
    neckStump.scale.set(0.13 * scale, 0.09 * scale, 0.13 * scale);
    neckStump.position.set(0, 0.62 * scale, 0.01 * scale);
    neckStump.visible = false;
    torso.add(neckStump);

    // Head group (detachable on headshot!)
    const head = new THREE.Group();
    head.position.set(0, 0.72 * scale, 0.02 * scale);
    torso.add(head);

    const cranium = new THREE.Mesh(this.geos.box, skinMat);
    cranium.scale.set(0.26 * scale, 0.27 * scale, 0.27 * scale);
    cranium.position.set(0, 0.04 * scale, 0);
    head.add(cranium);

    // Gaunt jaw
    const jaw = new THREE.Mesh(this.geos.box, skinMat);
    jaw.scale.set(0.19 * scale, 0.10 * scale, 0.21 * scale);
    jaw.position.set(0, -0.09 * scale, 0.02 * scale);
    head.add(jaw);

    // Dark mouth cavity
    const mouth = new THREE.Mesh(this.geos.box, bloodMat);
    mouth.scale.set(0.12 * scale, 0.05 * scale, 0.04 * scale);
    mouth.position.set(0, -0.07 * scale, 0.12 * scale);
    head.add(mouth);

    // Glowing eerie eyes
    const eyeMeshes: THREE.Mesh[] = [];
    const leftEye = new THREE.Mesh(this.geos.sphere, eyeMat);
    leftEye.scale.setScalar(0.052 * scale);
    leftEye.position.set(-0.062 * scale, 0.045 * scale, 0.132 * scale);
    head.add(leftEye);
    eyeMeshes.push(leftEye);

    const rightEye = new THREE.Mesh(this.geos.sphere, eyeMat);
    rightEye.scale.setScalar(0.052 * scale);
    rightEye.position.set(0.062 * scale, 0.045 * scale, 0.132 * scale);
    head.add(rightEye);
    eyeMeshes.push(rightEye);

    // Armored Brute detachable steel helmet with glowing cyan visor!
    let helmet: THREE.Group | undefined;
    if (isBrute) {
      helmet = new THREE.Group();
      const dome = new THREE.Mesh(this.geos.box, steelMat);
      dome.scale.set(0.34 * scale, 0.34 * scale, 0.35 * scale);
      dome.position.set(0, 0.03 * scale, 0.01 * scale);
      helmet.add(dome);

      const visorMat = new THREE.MeshBasicMaterial({ color: 0x00e5ff });
      disposableMaterials.push(visorMat);
      const visor = new THREE.Mesh(this.geos.box, visorMat);
      visor.scale.set(0.27 * scale, 0.068 * scale, 0.04 * scale);
      visor.position.set(0, 0.045 * scale, 0.18 * scale);
      helmet.add(visor);
      eyeMeshes.push(visor);

      head.add(helmet);
    }

    // Articulated arms (upper arm + forearm + bloody hand)
    const buildArm = (side: -1 | 1) => {
      const shoulderX = (isBrute ? 0.38 : 0.30) * scale * side;
      const armPivot = new THREE.Group();
      armPivot.position.set(shoulderX, 0.50 * scale, 0);
      torso.add(armPivot);

      const upper = new THREE.Mesh(this.geos.box, coatMat);
      upper.scale.set((isBrute ? 0.17 : 0.13) * scale, 0.36 * scale, (isBrute ? 0.17 : 0.13) * scale);
      upper.position.set(0, -0.16 * scale, 0);
      armPivot.add(upper);

      const forearmPivot = new THREE.Group();
      forearmPivot.position.set(0, -0.34 * scale, 0);
      armPivot.add(forearmPivot);

      const lower = new THREE.Mesh(this.geos.box, isBrute ? steelMat : skinMat);
      lower.scale.set((isBrute ? 0.16 : 0.11) * scale, 0.32 * scale, (isBrute ? 0.16 : 0.11) * scale);
      lower.position.set(0, -0.15 * scale, 0);
      forearmPivot.add(lower);

      const hand = new THREE.Mesh(this.geos.box, bloodMat);
      hand.scale.set(0.11 * scale, 0.11 * scale, 0.13 * scale);
      hand.position.set(0, -0.33 * scale, 0.02 * scale);
      forearmPivot.add(hand);

      // Default zombie reaching pose forward (+Z)
      armPivot.rotation.x = -1.25;
      forearmPivot.rotation.x = -0.25;

      return { armPivot, forearmPivot };
    };

    const leftArmParts = buildArm(-1);
    const rightArmParts = buildArm(1);

    // Articulated legs (thigh + shin + boot)
    const buildLeg = (side: -1 | 1) => {
      const legPivot = new THREE.Group();
      legPivot.position.set((isBrute ? 0.18 : 0.14) * scale * side, -0.04 * scale, 0);
      pelvis.add(legPivot);

      const thigh = new THREE.Mesh(this.geos.box, pantsMat);
      thigh.scale.set((isBrute ? 0.19 : 0.15) * scale, 0.44 * scale, (isBrute ? 0.20 : 0.16) * scale);
      thigh.position.set(0, -0.21 * scale, 0);
      legPivot.add(thigh);

      const shinPivot = new THREE.Group();
      shinPivot.position.set(0, -0.43 * scale, 0);
      legPivot.add(shinPivot);

      const shin = new THREE.Mesh(this.geos.box, pantsMat);
      shin.scale.set((isBrute ? 0.16 : 0.13) * scale, 0.41 * scale, (isBrute ? 0.17 : 0.14) * scale);
      shin.position.set(0, -0.20 * scale, 0);
      shinPivot.add(shin);

      const boot = new THREE.Mesh(this.geos.box, bootMat);
      boot.scale.set((isBrute ? 0.18 : 0.14) * scale, 0.11 * scale, (isBrute ? 0.29 : 0.24) * scale);
      boot.position.set(0, -0.40 * scale, 0.04 * scale);
      shinPivot.add(boot);

      return { legPivot, shinPivot };
    };

    const leftLegParts = buildLeg(-1);
    const rightLegParts = buildLeg(1);

    const rig: HumanoidRig = {
      type: 'humanoid',
      isGlb: false,
      pelvis,
      torso,
      baseTorsoY: 0.06 * scale,
      head,
      helmet,
      neckStump,
      leftArm: leftArmParts.armPivot,
      leftForearm: leftArmParts.forearmPivot,
      rightArm: rightArmParts.armPivot,
      rightForearm: rightArmParts.forearmPivot,
      leftLeg: leftLegParts.legPivot,
      leftShin: leftLegParts.shinPivot,
      rightLeg: rightLegParts.legPivot,
      rightShin: rightLegParts.shinPivot,
      crawlerStump,
      flashMaterials,
      baseEmissives,
      baseEmissiveIntensities,
      disposableMaterials,
    };

    return { mesh: root, headMesh: head, eyeMeshes, rig, baseScale: 1.0 };
  }

  private buildGlbHumanoidMesh(
    kind: ZombieKind,
    template: THREE.Group
  ): {
    mesh: THREE.Group;
    headMesh: THREE.Object3D;
    eyeMeshes: THREE.Mesh[];
    rig: HumanoidRig;
    baseScale: number;
  } | null {
    const isBrute = kind === 'brute';
    const cloned = cloneModelWithUniqueMaterials(template);

    const torso = cloned.getObjectByName('Torso');
    const head = cloned.getObjectByName('Head');
    const leftArm = cloned.getObjectByName('ArmL');
    const rightArm = cloned.getObjectByName('ArmR');
    const leftLeg = cloned.getObjectByName('LegL');
    const rightLeg = cloned.getObjectByName('LegR');

    if (!torso || !head || !leftArm || !rightArm || !leftLeg || !rightLeg) {
      this.disposeModelMaterials(cloned);
      return null;
    }

    const helmet = isBrute ? cloned.getObjectByName('Helmet') ?? undefined : undefined;
    const eyeMeshSet = new Set<THREE.Mesh>();

    const collectMeshesFrom = (node: THREE.Object3D | undefined | null) => {
      if (!node) return;
      if ((node as THREE.Mesh).isMesh) {
        eyeMeshSet.add(node as THREE.Mesh);
      } else {
        node.traverse((child) => {
          if ((child as THREE.Mesh).isMesh) {
            eyeMeshSet.add(child as THREE.Mesh);
          }
        });
      }
    };

    collectMeshesFrom(cloned.getObjectByName('EyeL'));
    collectMeshesFrom(cloned.getObjectByName('EyeR'));
    collectMeshesFrom(cloned.getObjectByName('Visor'));

    const flashMaterials: THREE.MeshStandardMaterial[] = [];
    const baseEmissives: number[] = [];
    const baseEmissiveIntensities: number[] = [];
    const disposableSet = new Set<THREE.Material>();

    // Per-zombie subtle tint variations so hordes look varied and authentic
    const coatTintR = 0.84 + Math.random() * 0.28;
    const coatTintG = 0.84 + Math.random() * 0.26;
    const coatTintB = 0.80 + Math.random() * 0.26;
    const skinTint = 0.88 + Math.random() * 0.22;

    cloned.traverse((obj) => {
      if (!(obj as THREE.Mesh).isMesh) return;
      const mesh = obj as THREE.Mesh;
      const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];

      for (let i = 0; i < mats.length; i++) {
        const mat = mats[i];
        if (!mat) continue;
        disposableSet.add(mat);

        const name = mat.name || '';
        const isEyeMat = /eye/i.test(name);
        const isVisorMat = /visor/i.test(name);
        const isCoreMat = /core|ember/i.test(name);

        if (isEyeMat || isVisorMat) {
          eyeMeshSet.add(mesh);
        }

        if (mat instanceof THREE.MeshStandardMaterial) {
          const hasNativeEmissive =
            mat.emissive.r + mat.emissive.g + mat.emissive.b > 0.15;

          // Customize zombie eye emissive glow per archetype (red for sprinters, amber-yellow for walkers/runners)
          if (!isBrute && (eyeMeshSet.has(mesh) || isEyeMat)) {
            if (kind === 'sprinter') {
              mat.color.setHex(0xff2211);
              mat.emissive.setHex(0xff1a05);
              mat.emissiveIntensity = 4.2;
            } else if (kind === 'crawler') {
              mat.color.setHex(0xff7b00);
              mat.emissive.setHex(0xff6a00);
              mat.emissiveIntensity = 3.6;
            } else {
              mat.color.setHex(0xffb703);
              mat.emissive.setHex(0xff8c08);
              mat.emissiveIntensity = 3.6;
            }
          }

          // Never override emissive eye/visor/core materials during hit-flash!
          if (!eyeMeshSet.has(mesh) && !isEyeMat && !isVisorMat && !isCoreMat && !hasNativeEmissive) {
            if (!isBrute && /coat/i.test(name)) {
              mat.color.setRGB(
                Math.min(1, mat.color.r * coatTintR),
                Math.min(1, mat.color.g * coatTintG),
                Math.min(1, mat.color.b * coatTintB)
              );
            } else if (!isBrute && /skin/i.test(name)) {
              mat.color.multiplyScalar(skinTint);
            }

            flashMaterials.push(mat);
            baseEmissives.push(mat.emissive.getHex());
            baseEmissiveIntensities.push(mat.emissiveIntensity);
          }
        }
      }
    });

    // Attach hidden bloodied neck stump (shown on headshot pop) & crawler waist stump
    const stumpScale = isBrute ? 1.35 : 1.0;
    const stumpMat = new THREE.MeshStandardMaterial({
      color: 0x6b0f12,
      roughness: 0.55,
      metalness: 0.1,
    });
    disposableSet.add(stumpMat);
    flashMaterials.push(stumpMat);
    baseEmissives.push(0);
    baseEmissiveIntensities.push(1.0);

    const neckStump = new THREE.Mesh(this.geos.cyl, stumpMat);
    neckStump.scale.set(0.13 * stumpScale, 0.09 * stumpScale, 0.13 * stumpScale);
    neckStump.position.copy(head.position);
    neckStump.position.y += 0.02 * stumpScale;
    neckStump.visible = false;
    torso.add(neckStump);

    const crawlerStump = new THREE.Mesh(this.geos.cyl, stumpMat);
    crawlerStump.scale.set(0.32 * stumpScale, 0.14 * stumpScale, 0.22 * stumpScale);
    crawlerStump.position.set(0, -0.22 * stumpScale, 0);
    crawlerStump.visible = false;
    torso.add(crawlerStump);

    // Default zombie reaching pose forward (+Z)
    leftArm.rotation.x = -1.25;
    rightArm.rotation.x = -1.25;
    leftArm.rotation.z = isBrute ? 0.12 : 0.07;
    rightArm.rotation.z = isBrute ? -0.12 : -0.07;

    const root = new THREE.Group();
    root.add(cloned);

    const baseScale = isBrute ? 1.0 : 0.94 + Math.random() * 0.12;

    const rig: HumanoidRig = {
      type: 'humanoid',
      isGlb: true,
      torso,
      baseTorsoY: torso.position.y,
      head,
      helmet,
      neckStump,
      leftArm,
      rightArm,
      leftLeg,
      rightLeg,
      crawlerStump,
      flashMaterials,
      baseEmissives,
      baseEmissiveIntensities,
      disposableMaterials: Array.from(disposableSet),
    };

    return {
      mesh: root,
      headMesh: head,
      eyeMeshes: Array.from(eyeMeshSet),
      rig,
      baseScale,
    };
  }

  private buildHellhoundMesh(): {
    mesh: THREE.Group;
    headMesh: THREE.Object3D;
    eyeMeshes: THREE.Mesh[];
    rig: HellhoundRig;
    baseScale: number;
  } {
    const glbTemplate = this.assets?.props.hellhound;
    if (glbTemplate) {
      const glbBuilt = this.buildGlbHellhoundMesh(glbTemplate);
      if (glbBuilt) {
        return glbBuilt;
      }
    }

    const root = new THREE.Group();
    const flashMaterials: THREE.MeshStandardMaterial[] = [];
    const baseEmissives: number[] = [];
    const baseEmissiveIntensities: number[] = [];
    const emberMaterials: THREE.MeshStandardMaterial[] = [];
    const disposableMaterials: THREE.Material[] = [];

    const trackStdMat = (params: THREE.MeshStandardMaterialParameters, isEmber = false): THREE.MeshStandardMaterial => {
      const mat = new THREE.MeshStandardMaterial(params);
      disposableMaterials.push(mat);
      if (isEmber) {
        emberMaterials.push(mat);
      } else {
        flashMaterials.push(mat);
        baseEmissives.push(mat.emissive.getHex());
        baseEmissiveIntensities.push(mat.emissiveIntensity);
      }
      return mat;
    };

    const hideMat = trackStdMat({ color: 0x1b1615, roughness: 0.85, metalness: 0.18 });
    const boneMat = trackStdMat({ color: 0x3b2c26, roughness: 0.78, metalness: 0.1 });
    const emberMat = trackStdMat(
      {
        color: 0xff4500,
        emissive: 0xff3b00,
        emissiveIntensity: 1.8,
        roughness: 0.3,
      },
      true
    );
    const eyeMat = new THREE.MeshBasicMaterial({ color: 0xff2a00 });
    const fangMat = new THREE.MeshBasicMaterial({ color: 0xe6dcc8 });
    disposableMaterials.push(eyeMat, fangMat);

    const body = new THREE.Group();
    body.position.set(0, 0.56, 0);
    root.add(body);

    // Muscular demonic forechest
    const chest = new THREE.Mesh(this.geos.box, hideMat);
    chest.scale.set(0.42, 0.36, 0.50);
    chest.position.set(0, 0.04, 0.22);
    body.add(chest);

    // Fiery glowing inner core visible through ribcage!
    const coreMesh = new THREE.Mesh(this.geos.sphere, emberMat);
    coreMesh.scale.set(0.28, 0.24, 0.44);
    coreMesh.position.set(0, 0.02, 0.04);
    body.add(coreMesh);

    // Ribcage slats arching over glowing core
    for (let r = 0; r < 4; r++) {
      const zOff = 0.24 - r * 0.15;
      const rib = new THREE.Mesh(this.geos.box, boneMat);
      rib.scale.set(0.45, 0.05, 0.055);
      rib.position.set(0, 0.08, zOff);
      body.add(rib);

      const spineSpike = new THREE.Mesh(this.geos.box, boneMat);
      spineSpike.scale.set(0.06, 0.14, 0.08);
      spineSpike.position.set(0, 0.24, zOff);
      spineSpike.rotation.x = -0.35;
      body.add(spineSpike);
    }

    // Gaunt hindquarters
    const hind = new THREE.Mesh(this.geos.box, hideMat);
    hind.scale.set(0.32, 0.28, 0.42);
    hind.position.set(0, 0.02, -0.30);
    body.add(hind);

    // Head & snarling jaws
    const head = new THREE.Group();
    head.position.set(0, 0.16, 0.52);
    body.add(head);

    const skull = new THREE.Mesh(this.geos.box, hideMat);
    skull.scale.set(0.28, 0.24, 0.30);
    head.add(skull);

    const snout = new THREE.Mesh(this.geos.box, hideMat);
    snout.scale.set(0.18, 0.13, 0.24);
    snout.position.set(0, -0.02, 0.22);
    head.add(snout);

    const jaw = new THREE.Group();
    jaw.position.set(0, -0.09, 0.06);
    head.add(jaw);

    const lowerJaw = new THREE.Mesh(this.geos.box, hideMat);
    lowerJaw.scale.set(0.16, 0.07, 0.26);
    lowerJaw.position.set(0, 0, 0.13);
    jaw.add(lowerJaw);

    const fangL = new THREE.Mesh(this.geos.box, fangMat);
    fangL.scale.set(0.025, 0.06, 0.025);
    fangL.position.set(-0.055, 0.04, 0.22);
    jaw.add(fangL);

    const fangR = new THREE.Mesh(this.geos.box, fangMat);
    fangR.scale.set(0.025, 0.06, 0.025);
    fangR.position.set(0.055, 0.04, 0.22);
    jaw.add(fangR);

    // Pointed demonic ears
    const earL = new THREE.Mesh(this.geos.box, hideMat);
    earL.scale.set(0.06, 0.16, 0.07);
    earL.position.set(-0.10, 0.17, -0.04);
    earL.rotation.z = 0.2;
    head.add(earL);

    const earR = new THREE.Mesh(this.geos.box, hideMat);
    earR.scale.set(0.06, 0.16, 0.07);
    earR.position.set(0.10, 0.17, -0.04);
    earR.rotation.z = -0.2;
    head.add(earR);

    // Blazing ember-red eyes
    const eyeMeshes: THREE.Mesh[] = [];
    const eyeL = new THREE.Mesh(this.geos.sphere, eyeMat);
    eyeL.scale.setScalar(0.065);
    eyeL.position.set(-0.085, 0.045, 0.145);
    head.add(eyeL);
    eyeMeshes.push(eyeL);

    const eyeR = new THREE.Mesh(this.geos.sphere, eyeMat);
    eyeR.scale.setScalar(0.065);
    eyeR.position.set(0.085, 0.045, 0.145);
    head.add(eyeR);
    eyeMeshes.push(eyeR);

    // Quadrupedal articulated legs
    const buildHoundLeg = (x: number, z: number) => {
      const leg = new THREE.Group();
      leg.position.set(x, -0.06, z);
      body.add(leg);

      const upper = new THREE.Mesh(this.geos.box, hideMat);
      upper.scale.set(0.11, 0.30, 0.13);
      upper.position.set(0, -0.14, 0);
      leg.add(upper);

      const lower = new THREE.Mesh(this.geos.box, boneMat);
      lower.scale.set(0.085, 0.26, 0.095);
      lower.position.set(0, -0.37, -0.02);
      leg.add(lower);

      const paw = new THREE.Mesh(this.geos.box, emberMat);
      paw.scale.set(0.10, 0.05, 0.14);
      paw.position.set(0, -0.49, 0.02);
      leg.add(paw);

      return leg;
    };

    const flLeg = buildHoundLeg(-0.19, 0.34);
    const frLeg = buildHoundLeg(0.19, 0.34);
    const blLeg = buildHoundLeg(-0.16, -0.36);
    const brLeg = buildHoundLeg(0.16, -0.36);

    // Whipping tail
    const tail = new THREE.Group();
    tail.position.set(0, 0.08, -0.50);
    body.add(tail);
    const tailMesh = new THREE.Mesh(this.geos.box, hideMat);
    tailMesh.scale.set(0.065, 0.065, 0.38);
    tailMesh.position.set(0, 0.05, -0.18);
    tailMesh.rotation.x = 0.35;
    tail.add(tailMesh);

    const rig: HellhoundRig = {
      type: 'hellhound',
      isGlb: false,
      body,
      baseBodyY: 0.56,
      head,
      jaw,
      flLeg,
      frLeg,
      blLeg,
      brLeg,
      tail,
      coreMesh,
      emberMaterials,
      flashMaterials,
      baseEmissives,
      baseEmissiveIntensities,
      disposableMaterials,
    };

    return { mesh: root, headMesh: head, eyeMeshes, rig, baseScale: 1.0 };
  }

  private buildGlbHellhoundMesh(template: THREE.Group): {
    mesh: THREE.Group;
    headMesh: THREE.Object3D;
    eyeMeshes: THREE.Mesh[];
    rig: HellhoundRig;
    baseScale: number;
  } | null {
    const cloned = cloneModelWithUniqueMaterials(template);

    const body = cloned.getObjectByName('Body');
    const head = cloned.getObjectByName('Head');
    const flLeg = cloned.getObjectByName('LegFL');
    const frLeg = cloned.getObjectByName('LegFR');
    const blLeg = cloned.getObjectByName('LegBL');
    const brLeg = cloned.getObjectByName('LegBR');
    const tail = cloned.getObjectByName('Tail');

    if (!body || !head || !flLeg || !frLeg || !blLeg || !brLeg || !tail) {
      this.disposeModelMaterials(cloned);
      return null;
    }

    const eyeMeshSet = new Set<THREE.Mesh>();
    const collectMeshesFrom = (node: THREE.Object3D | undefined | null) => {
      if (!node) return;
      if ((node as THREE.Mesh).isMesh) {
        eyeMeshSet.add(node as THREE.Mesh);
      } else {
        node.traverse((child) => {
          if ((child as THREE.Mesh).isMesh) {
            eyeMeshSet.add(child as THREE.Mesh);
          }
        });
      }
    };
    collectMeshesFrom(cloned.getObjectByName('EyeL'));
    collectMeshesFrom(cloned.getObjectByName('EyeR'));

    const flashMaterials: THREE.MeshStandardMaterial[] = [];
    const baseEmissives: number[] = [];
    const baseEmissiveIntensities: number[] = [];
    const emberMaterials: THREE.MeshStandardMaterial[] = [];
    const disposableSet = new Set<THREE.Material>();

    cloned.traverse((obj) => {
      if (!(obj as THREE.Mesh).isMesh) return;
      const mesh = obj as THREE.Mesh;
      const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];

      for (let i = 0; i < mats.length; i++) {
        const mat = mats[i];
        if (!mat) continue;
        disposableSet.add(mat);

        const name = mat.name || '';
        const isEyeMat = /eye/i.test(name);
        const isEmberMat = /ember|core/i.test(name);

        if (isEyeMat) {
          eyeMeshSet.add(mesh);
        }

        if (mat instanceof THREE.MeshStandardMaterial) {
          const hasNativeEmissive =
            mat.emissive.r + mat.emissive.g + mat.emissive.b > 0.15;

          if (isEmberMat) {
            emberMaterials.push(mat);
          } else if (!eyeMeshSet.has(mesh) && !isEyeMat && !hasNativeEmissive) {
            flashMaterials.push(mat);
            baseEmissives.push(mat.emissive.getHex());
            baseEmissiveIntensities.push(mat.emissiveIntensity);
          }
        }
      }
    });

    const root = new THREE.Group();
    root.add(cloned);

    const baseScale = 0.96 + Math.random() * 0.08;

    const rig: HellhoundRig = {
      type: 'hellhound',
      isGlb: true,
      body,
      baseBodyY: body.position.y,
      head,
      flLeg,
      frLeg,
      blLeg,
      brLeg,
      tail,
      emberMaterials,
      flashMaterials,
      baseEmissives,
      baseEmissiveIntensities,
      disposableMaterials: Array.from(disposableSet),
    };

    return {
      mesh: root,
      headMesh: head,
      eyeMeshes: Array.from(eyeMeshSet),
      rig,
      baseScale,
    };
  }

  private disposeModelMaterials(model: THREE.Object3D): void {
    const seen = new Set<THREE.Material>();
    model.traverse((obj) => {
      if (!(obj as THREE.Mesh).isMesh) return;
      const mesh = obj as THREE.Mesh;
      const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      for (let i = 0; i < mats.length; i++) {
        const mat = mats[i];
        if (mat && !seen.has(mat)) {
          seen.add(mat);
          mat.dispose();
        }
      }
    });
  }

  // ==========================================================================
  // Procedural & GLB Limb Animation + Visual Feedback
  // ==========================================================================

  private animateRig(z: ZombieEntity, rig: ZombieRig, extra: ZombieExtraState, dt: number): void {
    if (rig.type === 'hellhound') {
      this.animateHellhound(z, rig, extra, dt);
      return;
    }

    const scale =
      z.kind === 'tesla_abomination'
        ? 1.5
        : z.kind === 'panzer_soldat'
          ? 1.42
          : z.kind === 'brute'
            ? 1.35
            : 1.0;

    if (z.kind === 'crawler') {
      const rate = z.state === 'tearing_barrier' || z.state === 'attacking' ? 7.5 : 4.2;
      z.animPhase += dt * rate;
      const p = z.animPhase;

      if (rig.pelvis) {
        rig.pelvis.position.y = 0.24 + Math.abs(Math.sin(p)) * 0.03;
        rig.pelvis.rotation.z = Math.sin(p) * 0.14;
      } else {
        rig.torso.position.y = 0.24 + Math.abs(Math.sin(p)) * 0.03;
        rig.torso.rotation.z = Math.sin(p) * 0.14;
      }
      rig.torso.rotation.x = 1.28;
      rig.head.rotation.x = -0.95 + Math.sin(p * 2) * 0.06;

      if (z.state === 'attacking') {
        const atk = Math.sin(Math.min(1, extra.attackElapsed / extra.attackDuration) * Math.PI);
        rig.leftArm.rotation.x = -2.2 + atk * 1.4;
        rig.rightArm.rotation.x = -2.2 + atk * 1.4;
      } else {
        // Alternating arm-pull crawling motion
        rig.leftArm.rotation.x = -2.35 + Math.sin(p) * 0.7;
        rig.rightArm.rotation.x = -2.35 - Math.sin(p) * 0.7;
        if (rig.leftForearm && rig.rightForearm) {
          rig.leftForearm.rotation.x = -0.35 - Math.cos(p) * 0.3;
          rig.rightForearm.rotation.x = -0.35 + Math.cos(p) * 0.3;
        }
      }
      return;
    }

    // Standard zombies, Armored Brutes & Bosses animation cycles
    const speedFactor =
      z.kind === 'sprinter'
        ? 2.6
        : z.kind === 'runner'
          ? 2.1
          : z.kind === 'brute' || z.isBoss
            ? 1.35
            : 1.55;
    z.animPhase += dt * z.speed * speedFactor;
    const p = z.animPhase;

    // Boss core / jetpack / crystal pulsing feedback
    if (z.isBoss) {
      const pulse = 1.0 + Math.sin(p * 2.2) * (z.bossPhase === 2 ? 0.16 : 0.08);
      if (rig.coreMesh) {
        if (rig.isGlb) {
          rig.coreMesh.scale.setScalar(pulse);
        } else {
          rig.coreMesh.scale.setScalar(
            (z.kind === 'panzer_soldat' ? 0.24 * scale : 0.28 * scale) * pulse
          );
        }
      }
      if (rig.jetpackMeshes && !rig.isGlb) {
        const flaring = extra.boss?.special === 'panzer_leap';
        for (let j = 0; j < rig.jetpackMeshes.length; j++) {
          rig.jetpackMeshes[j].scale.y = (flaring ? 0.42 : 0.18) * scale;
        }
      }

      // Boss staggered pose (exposes weakpoint dramatically!)
      if (z.stunTimer > 0 && z.state !== 'boss_special') {
        if (rig.pelvis) {
          rig.pelvis.position.y = 0.84 * scale;
        } else {
          rig.torso.position.y = rig.baseTorsoY - 0.08;
        }
        rig.torso.rotation.x = 0.46 + Math.sin(p * 4) * 0.05;
        rig.torso.rotation.z = Math.sin(p * 3) * 0.1;
        rig.head.rotation.x = 0.35;
        rig.leftArm.rotation.x = -0.35;
        rig.rightArm.rotation.x = -0.35;
        rig.leftLeg.rotation.x = 0.15;
        rig.rightLeg.rotation.x = -0.15;
        return;
      }

      // Boss special attack poses
      if (z.state === 'boss_special' && extra.boss) {
        const b = extra.boss;
        if (rig.pelvis) {
          rig.pelvis.position.y = 0.9 * scale;
        } else {
          rig.torso.position.y = rig.baseTorsoY;
        }
        if (b.special === 'panzer_flamethrower') {
          const jitter = b.phase === 'active' ? Math.sin(p * 12) * 0.06 : 0;
          rig.torso.rotation.x = 0.14;
          rig.torso.rotation.z = -0.08 + jitter * 0.5;
          if (rig.isGlb) {
            // In panzer_soldat.glb ArmR holds the flamethrower barrel
            rig.rightArm.rotation.x = -1.58 + jitter;
            rig.leftArm.rotation.x = -0.75;
          } else {
            rig.leftArm.rotation.x = -1.58 + jitter;
            rig.rightArm.rotation.x = -0.75;
          }
          rig.leftLeg.rotation.x = 0.18;
          rig.rightLeg.rotation.x = -0.18;
          return;
        }
        if (b.special === 'panzer_leap') {
          if (b.phase === 'telegraph') {
            if (rig.pelvis) rig.pelvis.position.y = 0.76 * scale;
            rig.torso.rotation.x = 0.36;
            rig.leftArm.rotation.x = -0.6;
            rig.rightArm.rotation.x = -0.6;
          } else {
            rig.torso.rotation.x = 0.45;
            rig.leftArm.rotation.x = -2.1;
            rig.rightArm.rotation.x = -2.1;
            rig.leftLeg.rotation.x = 0.4;
            rig.rightLeg.rotation.x = -0.4;
          }
          return;
        }
        if (b.special === 'tesla_beam') {
          const vibrate = Math.sin(p * 16) * 0.08;
          rig.torso.rotation.x = b.phase === 'telegraph' ? -0.18 : 0.08;
          rig.torso.rotation.z = vibrate * 0.5;
          rig.leftArm.rotation.x = -1.55 + vibrate;
          rig.rightArm.rotation.x = -1.55 - vibrate;
          rig.leftLeg.rotation.x = 0.16;
          rig.rightLeg.rotation.x = -0.16;
          return;
        }
        if (b.special === 'tesla_charge') {
          if (b.phase === 'telegraph') {
            rig.torso.rotation.x = -0.28;
            rig.leftArm.rotation.x = -2.35;
            rig.rightArm.rotation.x = -2.35;
          } else {
            const chargeStride = Math.sin(p * 3.2) * 1.05;
            rig.torso.rotation.x = 0.52;
            rig.head.rotation.x = -0.35;
            rig.leftArm.rotation.x = -0.8;
            rig.rightArm.rotation.x = -0.8;
            rig.leftLeg.rotation.x = chargeStride;
            rig.rightLeg.rotation.x = -chargeStride;
          }
          return;
        }
      }
    }

    if (z.state === 'tearing_barrier') {
      // Aggressive plank-ripping arm swipe cycle
      const tearPhase = z.animPhase * 1.5;
      if (rig.pelvis) {
        rig.pelvis.position.y = 0.9 * scale;
      } else {
        rig.torso.position.y = rig.baseTorsoY;
      }
      rig.torso.rotation.x = 0.2 + Math.sin(tearPhase) * 0.12;
      rig.torso.rotation.z = Math.sin(tearPhase * 0.5) * 0.08;
      rig.leftArm.rotation.x = -1.65 + Math.sin(tearPhase) * 0.65;
      rig.rightArm.rotation.x = -1.65 - Math.sin(tearPhase) * 0.65;
      if (rig.leftForearm && rig.rightForearm) {
        rig.leftForearm.rotation.x = -0.5;
        rig.rightForearm.rotation.x = -0.5;
      }
      rig.leftLeg.rotation.x = 0.12;
      rig.rightLeg.rotation.x = -0.12;
      return;
    }

    if (z.state === 'vaulting_barrier') {
      const vt = Math.min(1, z.vaultProgress);
      if (!rig.pelvis) {
        rig.torso.position.y = rig.baseTorsoY;
      }
      rig.torso.rotation.x = 0.55 * Math.sin(vt * Math.PI);
      rig.leftArm.rotation.x = -1.9 + vt * 0.7;
      rig.rightArm.rotation.x = -1.9 + vt * 0.7;
      rig.leftLeg.rotation.x = -0.85 * Math.sin(vt * Math.PI);
      rig.rightLeg.rotation.x = 0.65 * Math.sin(vt * Math.PI);
      if (rig.leftShin && rig.rightShin) {
        rig.leftShin.rotation.x = 0.95 * Math.sin(vt * Math.PI);
        rig.rightShin.rotation.x = 0.65 * Math.sin(vt * Math.PI);
      }
      return;
    }

    const strideAmp =
      z.kind === 'sprinter' ? 0.88 : z.kind === 'runner' ? 0.68 : z.kind === 'brute' || z.isBoss ? 0.48 : 0.46;
    const legSwing = Math.sin(p) * strideAmp;
    rig.leftLeg.rotation.x = legSwing;
    rig.rightLeg.rotation.x = -legSwing;
    if (rig.leftShin && rig.rightShin) {
      rig.leftShin.rotation.x = Math.max(0, -Math.cos(p) * strideAmp * 0.9);
      rig.rightShin.rotation.x = Math.max(0, Math.cos(p) * strideAmp * 0.9);
    }

    const bob =
      Math.abs(Math.sin(p)) * (z.kind === 'brute' || z.isBoss ? 0.075 : 0.055) * (rig.isGlb ? 1.0 : scale);
    if (rig.pelvis) {
      rig.pelvis.position.y = 0.9 * scale + bob;
    } else {
      rig.torso.position.y = rig.baseTorsoY + bob;
    }

    // Distinct posture: shambling sway for walkers vs aggressive forward hunch for sprinters/bosses
    const forwardLean =
      z.kind === 'sprinter'
        ? 0.34
        : z.kind === 'runner'
          ? 0.22
          : z.kind === 'tesla_abomination'
            ? 0.2
            : z.kind === 'brute' || z.kind === 'panzer_soldat'
              ? 0.12
              : 0.14;
    rig.torso.rotation.x = forwardLean + Math.sin(p * 2) * 0.04;
    rig.torso.rotation.z =
      Math.sin(p) * (z.kind === 'walker' ? 0.11 : z.kind === 'brute' || z.isBoss ? 0.08 : 0.06);
    rig.head.rotation.z = -Math.sin(p) * 0.12;
    rig.head.rotation.x = -forwardLean * 0.6;

    if (z.state === 'attacking') {
      const atkT = Math.min(1, extra.attackElapsed / extra.attackDuration);
      if (atkT < 0.48) {
        // Windup: raise arms high
        const w = atkT / 0.48;
        rig.leftArm.rotation.x = -1.3 - w * 1.35;
        rig.rightArm.rotation.x = -1.3 - w * 1.35;
        rig.torso.rotation.x = -0.12 * w;
      } else {
        // Slash downward
        const s = (atkT - 0.48) / 0.52;
        rig.leftArm.rotation.x = -2.65 + s * 2.15;
        rig.rightArm.rotation.x = -2.65 + s * 2.15;
        rig.torso.rotation.x = 0.35 * Math.sin(s * Math.PI);
      }
      if (rig.leftForearm && rig.rightForearm) {
        rig.leftForearm.rotation.x = -0.35;
        rig.rightForearm.rotation.x = -0.35;
      }
    } else {
      // Menacing outstretched zombie arms
      const armReach = z.kind === 'sprinter' ? -1.52 : z.kind === 'brute' || z.isBoss ? -1.05 : -1.32;
      const armSway = Math.sin(p) * (z.kind === 'sprinter' ? 0.28 : 0.16);
      rig.leftArm.rotation.x = armReach - armSway;
      rig.rightArm.rotation.x = armReach + armSway;
      if (rig.leftForearm && rig.rightForearm) {
        rig.leftForearm.rotation.x = -0.28 - Math.abs(armSway) * 0.3;
        rig.rightForearm.rotation.x = -0.28 - Math.abs(armSway) * 0.3;
      }
    }
  }

  private animateHellhound(z: ZombieEntity, rig: HellhoundRig, extra: ZombieExtraState, dt: number): void {
    z.animPhase += dt * (z.speed * 2.4);
    const p = z.animPhase;

    // Bounding gallop cycle: front pair and rear pair alternate in pitch
    const gallopFront = Math.sin(p) * 0.92;
    const gallopRear = Math.sin(p + Math.PI * 0.85) * 0.92;

    rig.flLeg.rotation.x = gallopFront;
    rig.frLeg.rotation.x = gallopFront * 0.9 + 0.1;
    rig.blLeg.rotation.x = gallopRear;
    rig.brLeg.rotation.x = gallopRear * 0.9 - 0.1;

    rig.body.position.y = rig.baseBodyY + Math.abs(Math.sin(p)) * 0.14;
    rig.body.rotation.x = Math.cos(p) * 0.18;
    rig.tail.rotation.y = Math.sin(p * 1.4) * 0.45;

    // Glowing fiery core / magma pulse
    const pulse = 1.0 + Math.sin(p * 1.8) * 0.12;
    if (rig.coreMesh) {
      rig.coreMesh.scale.set(0.28 * pulse, 0.24 * pulse, 0.44 * pulse);
    }
    for (let i = 0; i < rig.emberMaterials.length; i++) {
      rig.emberMaterials[i].emissiveIntensity = (rig.isGlb ? 3.4 : 1.8) + Math.sin(p * 1.8) * 0.6;
    }

    if (z.state === 'attacking') {
      const atkT = Math.min(1, extra.attackElapsed / extra.attackDuration);
      const lungeSin = Math.sin(atkT * Math.PI);
      if (rig.jaw) {
        rig.jaw.rotation.x = 0.55 * lungeSin;
      }
      rig.head.rotation.x = 0.34 * lungeSin;
      rig.body.rotation.x = -0.28 * lungeSin;
    } else {
      if (rig.jaw) {
        rig.jaw.rotation.x = 0.16 + Math.abs(Math.sin(p * 0.5)) * 0.14;
      }
      rig.head.rotation.x = -Math.cos(p) * 0.12;
    }
  }

  private applyHitFlashVisual(rig: ZombieRig, timer: number): void {
    const intensity = timer > 0 ? Math.min(1, timer / 0.12) : 0;
    for (let i = 0; i < rig.flashMaterials.length; i++) {
      const mat = rig.flashMaterials[i];
      if (intensity > 0) {
        mat.emissive.setRGB(0.85 * intensity, 0.22 * intensity, 0.18 * intensity);
        mat.emissiveIntensity = 0.9;
      } else {
        mat.emissive.setHex(rig.baseEmissives[i]);
        mat.emissiveIntensity = rig.baseEmissiveIntensities[i];
      }
    }
  }

  private applyElementalVisual(rig: ZombieRig, mod: AmmoModId): void {
    for (let i = 0; i < rig.flashMaterials.length; i++) {
      const mat = rig.flashMaterials[i];
      if (mod === 'cryofreeze') {
        mat.emissive.setHex(0x22d3ee);
        mat.emissiveIntensity = 0.55;
      } else if (mod === 'napalm_burst') {
        mat.emissive.setHex(0xff5500);
        mat.emissiveIntensity = 0.72;
      } else if (mod === 'dead_wire') {
        mat.emissive.setHex(0x38bdf8);
        mat.emissiveIntensity = 0.75;
      } else {
        mat.emissive.setHex(rig.baseEmissives[i]);
        mat.emissiveIntensity = rig.baseEmissiveIntensities[i];
      }
    }
  }

  private removeZombieResources(z: ZombieEntity): void {
    this.scene.remove(z.mesh);
    const rig = this.rigs.get(z.id);
    if (rig) {
      for (let i = 0; i < rig.disposableMaterials.length; i++) {
        rig.disposableMaterials[i].dispose();
      }
    }
    this.rigs.delete(z.id);
    this.extras.delete(z.id);
  }
}
