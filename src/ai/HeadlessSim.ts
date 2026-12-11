import { MAP_DATA, getZoneAt } from '../config/mapData';
import { PERKS } from '../config/perks';
import {
  MYSTERY_BOX_POOL,
  WEAPONS,
  createWeaponInstance,
  getAmmoCacheCost,
  getPapNextCost,
  getWeaponDamage,
  getWeaponMagSize,
  getWeaponMaxReserve,
  getWeaponPapTier,
  getWeaponPenetration,
  getWeaponRpm,
  getWeaponSplash,
} from '../config/weapons';
import { NavGrid } from '../engine/Pathfinding';
import type {
  AABB,
  BarrierWindowDef,
  DoorDef,
  DoorRuntime,
  PerkId,
  PowerUpType,
  WeaponId,
  WeaponInstance,
  ZombieAIState,
  ZombieKind,
  ZoneId,
} from '../types';
import type { NeuralNet } from './NeuralNet';
import {
  AI_PITCH_DAMPING,
  decodeOutputsToControl,
  extractSensors,
  getWeaponPower,
} from './Sensors';
import {
  AI_DECISION_DT,
  NN_INPUT_SIZE,
  type AgentRunMetrics,
  type SensorActivePrompt,
  type SensorPromptKind,
  type SensorWorldSnapshot,
} from './types';

export interface SimConfig {
  maxSeconds?: number;
  maxRounds?: number;
  seed?: number;
  dt?: number;
}

export interface ShapingTelemetry {
  metrics: AgentRunMetrics;
  /** Mean 0..1 cranial aim alignment toward visible zombies */
  avgAimAlign: number;
  /** Mean 0..1 horizontal facing toward nearest zombie */
  avgThreatFacing: number;
  /** Mean 0..1 steering alignment toward affordable tactical objectives */
  avgObjApproach: number;
  /** Cumulative bullet/melee/explosive damage dealt to zombies */
  totalDamageDealt: number;
}

// ============================================================================
// Deterministic Seeded PRNG (mulberry32)
// ============================================================================

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ============================================================================
// Exact CoD Zombies Constants (matching PlayerController / ZombieManager / Interactables)
// ============================================================================

const PLAYER_RADIUS = 0.38;
const STANDING_HEIGHT = 1.85;
const STANDING_EYE = 1.65;
const BASE_WALK_SPEED = 5.15;
const SPRINT_SPEED_MULT = 1.52;
const ADS_SPEED_MULT = 0.62;
const DOWNED_SPEED = 1.35;
const HEALTH_REGEN_DELAY = 3.0;
const MAX_PITCH = 1.46;
const REVIVE_DURATION = 4.0;

const KNIFE_DURATION = 0.42;
const KNIFE_IMPACT_TIME = 0.13;
const KNIFE_COOLDOWN = 0.52;
const KNIFE_DAMAGE = 150;
const KNIFE_RANGE = 2.4;
const EQUIP_DURATION = 0.24;

const GRENADE_FUSE_MAX = 3.8;
const GRENADE_RADIUS = 0.12;
const GRENADE_EXPLOSION_RADIUS = 5.5;
const GRENADE_EXPLOSION_DAMAGE = 1150;

const INTERACT_REACH = 2.85;
const DOOR_REACH = 3.15;
const BARRIER_REPAIR_TIME_BASE = 0.85;
const BARRIER_REPAIR_TIME_SPEED_COLA = 0.45;
const BARRIER_REPAIR_POINTS_CAP = 80;
const MYSTERY_BOX_COST = 950;
const FIRE_SALE_BOX_COST = 10;
const MYSTERY_BOX_ROLL_DURATION = 3.2;
const MYSTERY_BOX_CLAIM_DURATION = 10.0;
const MYSTERY_BOX_TEDDY_DURATION = 2.6;
const MYSTERY_BOX_RELOCATE_DURATION = 1.4;
const PAP_UPGRADE_DURATION = 3.2;
const PAP_CLAIM_DURATION = 14.0;

const MAX_ACTIVE_ZOMBIES = 24;
const MAX_ACTIVE_HELLHOUNDS = 6;
const BETWEEN_ROUND_DURATION = 5.0;

const MAX_DROPS_PER_ROUND = 4;
const BASE_DROP_CHANCE = 0.09;
const MIN_DROP_INTERVAL = 4.0;
const DROP_LIFETIME = 25.0;
const TIMED_POWERUP_DURATION = 30.0;
const PICKUP_RADIUS = 1.85;

const DROP_CANDIDATES_BASE: PowerUpType[] = [
  'max_ammo',
  'insta_kill',
  'double_points',
  'nuke',
  'fire_sale',
];
const DROP_CANDIDATES_WITH_CARP: PowerUpType[] = [
  'max_ammo',
  'insta_kill',
  'double_points',
  'nuke',
  'fire_sale',
  'carpenter',
];

const DROP_WEIGHTS: Record<PowerUpType, number> = {
  max_ammo: 1.0,
  insta_kill: 1.0,
  double_points: 1.0,
  nuke: 0.9,
  carpenter: 0.85,
  fire_sale: 0.7,
};

const WEAPON_TIER: Record<WeaponId, number> = {
  m1911: 0,
  olympia: 1,
  m14: 1.5,
  stakeout: 2.2,
  mp40: 2.8,
  ak74u: 3.0,
  stg44: 3.2,
  l96a1: 3.4,
  ppsh41: 3.8,
  galil: 4.0,
  rpk: 4.2,
  mg42: 4.4,
  raygun: 4.8,
  raygun_mk2: 4.9,
  thundergun: 5.0,
  wunderwaffe: 5.2,
};

// Interactable candidate kinds (numeric enum for zero-alloc best tracking)
const CAND_NONE = 0;
const CAND_BARRIER = 1;
const CAND_DOOR = 2;
const CAND_WALLBUY = 3;
const CAND_PERK = 4;
const CAND_POWER = 5;
const CAND_MYSTERY_ROLL = 6;
const CAND_MYSTERY_CLAIM = 7;
const CAND_PAP_UPGRADE = 8;
const CAND_PAP_CLAIM = 9;
const CAND_ARMOR_BENCH = 10;
const CAND_AMMO_CACHE = 11;

const CROUCH_HEIGHT = 1.2;
const SLIDE_HEIGHT = 1.05;
const GRAVITY = -17.0;
const JUMP_VELOCITY = 5.85;
const SLIDE_INITIAL_SPEED = 10.6;
const SLIDE_INITIAL_SPEED_STAMINUP = 11.8;
const SLIDE_DURATION = 0.68;
const SLIDE_COOLDOWN = 0.85;
const SLIDE_STAMINA_COST = 18;
const CROUCH_SPEED_MULT = 0.6;

// ============================================================================
// Pure Map Geometry & Packed Flat-Array Door-State Cache (16 states max)
// ============================================================================

interface PackedColliders {
  count: number;
  minX: Float64Array;
  maxX: Float64Array;
  minY: Float64Array;
  maxY: Float64Array;
  minZ: Float64Array;
  maxZ: Float64Array;
}

function packColliders(list: AABB[]): PackedColliders {
  const n = list.length;
  const minX = new Float64Array(n);
  const maxX = new Float64Array(n);
  const minY = new Float64Array(n);
  const maxY = new Float64Array(n);
  const minZ = new Float64Array(n);
  const maxZ = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const c = list[i];
    minX[i] = c.minX;
    maxX[i] = c.maxX;
    minY[i] = c.minY;
    maxY[i] = c.maxY;
    minZ[i] = c.minZ;
    maxZ[i] = c.maxZ;
  }
  return { count: n, minX, maxX, minY, maxY, minZ, maxZ };
}

function makeRotatedAABB(
  cx: number,
  cz: number,
  w: number,
  h: number,
  d: number,
  rotationY: number,
  tag: string,
  blocksBullets = true
): AABB {
  const cos = Math.abs(Math.cos(rotationY));
  const sin = Math.abs(Math.sin(rotationY));
  const halfW = (w * cos + d * sin) * 0.5;
  const halfD = (w * sin + d * cos) * 0.5;
  return {
    minX: cx - halfW,
    maxX: cx + halfW,
    minY: 0,
    maxY: h,
    minZ: cz - halfD,
    maxZ: cz + halfD,
    tag,
    blocksBullets,
  };
}

function buildStaticColliders(): AABB[] {
  const out: AABB[] = [];
  for (let i = 0; i < MAP_DATA.walls.length; i++) {
    const w = MAP_DATA.walls[i];
    out.push({
      minX: w.x - w.w / 2,
      maxX: w.x + w.w / 2,
      minY: w.y - w.h / 2,
      maxY: w.y + w.h / 2,
      minZ: w.z - w.d / 2,
      maxZ: w.z + w.d / 2,
      tag: w.id,
      blocksBullets: w.blocksBullets !== false,
    });
  }
  for (let i = 0; i < MAP_DATA.barriers.length; i++) {
    const b = MAP_DATA.barriers[i];
    const isZNormal = Math.abs(b.normalZ) > 0.5;
    const bw = isZNormal ? 2.2 : 0.6;
    const bd = isZNormal ? 0.6 : 2.2;
    out.push({
      minX: b.x - bw / 2,
      maxX: b.x + bw / 2,
      minY: 0.8,
      maxY: 2.6,
      minZ: b.z - bd / 2,
      maxZ: b.z + bd / 2,
      tag: 'barrier_window_blocker',
      blocksBullets: false,
    });
  }
  for (let i = 0; i < MAP_DATA.perkMachines.length; i++) {
    const pm = MAP_DATA.perkMachines[i];
    out.push(makeRotatedAABB(pm.x, pm.z, 1.18, 2.35, 0.92, pm.rotationY, `perk_${pm.id}`));
  }
  for (let i = 0; i < MAP_DATA.mysteryBoxPads.length; i++) {
    const pad = MAP_DATA.mysteryBoxPads[i];
    out.push(
      makeRotatedAABB(pad.x, pad.z, 2.35, 0.95, 1.05, pad.rotationY, `mystery_box_${pad.id}`)
    );
  }
  const ps = MAP_DATA.powerSwitch;
  out.push(makeRotatedAABB(ps.x, ps.z, 1.0, 2.2, 0.65, ps.rotationY, 'power_switch'));
  const pap = MAP_DATA.packAPunch;
  out.push(makeRotatedAABB(pap.x, pap.z, 2.24, 2.8, 1.24, pap.rotationY, 'pack_a_punch'));
  for (let i = 0; i < MAP_DATA.armorBenches.length; i++) {
    const ab = MAP_DATA.armorBenches[i];
    out.push(makeRotatedAABB(ab.x, ab.z, 1.45, 1.55, 0.95, ab.rotationY, `armor_bench_${ab.id}`));
  }
  for (let i = 0; i < MAP_DATA.ammoCaches.length; i++) {
    const ac = MAP_DATA.ammoCaches[i];
    out.push(makeRotatedAABB(ac.x, ac.z, 1.35, 0.9, 0.85, ac.rotationY, `ammo_cache_${ac.id}`));
  }
  for (let i = 0; i < MAP_DATA.lights.length; i++) {
    const ld = MAP_DATA.lights[i];
    if (ld.mode === 'fire' && ld.zone === 'courtyard') {
      out.push({
        minX: ld.x - 0.38,
        maxX: ld.x + 0.38,
        minY: 0,
        maxY: 1.05,
        minZ: ld.z - 0.38,
        maxZ: ld.z + 0.38,
        tag: `fire_barrel_${i}`,
        blocksBullets: true,
      });
    }
  }
  return out;
}

const STATIC_COLLIDERS: AABB[] = buildStaticColliders();
const DOOR_COLLIDERS: AABB[] = MAP_DATA.doors.map((d) => ({
  minX: d.x - d.w / 2,
  maxX: d.x + d.w / 2,
  minY: d.y - d.h / 2,
  maxY: d.y + d.h / 2,
  minZ: d.z - d.d / 2,
  maxZ: d.z + d.d / 2,
  tag: 'door',
  doorId: d.id,
  blocksBullets: true,
}));

interface DoorMaskCacheEntry {
  walkColliders: AABB[];
  walkPacked: PackedColliders;
  bulletPacked: PackedColliders;
  navGrid: NavGrid;
  unlockedZones: Set<ZoneId>;
  eligibleBarrierIndices: number[];
  eligibleHellhoundIndices: number[];
}

const DOOR_STATE_CACHE: Array<DoorMaskCacheEntry | null> = new Array(
  1 << MAP_DATA.doors.length
).fill(null);

function getDoorStateEntry(doorMask: number): DoorMaskCacheEntry {
  const cached = DOOR_STATE_CACHE[doorMask];
  if (cached) return cached;

  const allColliders: AABB[] = STATIC_COLLIDERS.slice();
  const pseudoDoors: DoorRuntime[] = [];

  for (let i = 0; i < MAP_DATA.doors.length; i++) {
    const isOpen = (doorMask & (1 << i)) !== 0;
    const col = DOOR_COLLIDERS[i];
    if (!isOpen) allColliders.push(col);
    pseudoDoors.push({
      def: MAP_DATA.doors[i],
      isOpen,
      openProgress: isOpen ? 1 : 0,
      mesh: null as unknown as DoorRuntime['mesh'],
      collider: col,
    });
  }

  const walkColliders = allColliders.filter((c) => c.maxY > 0.12 && c.minY < 2.0);
  const bulletColliders = allColliders.filter((c) => c.blocksBullets !== false);

  const navGrid = new NavGrid(MAP_DATA);
  navGrid.rebuildBlocked(allColliders);
  const unlockedZones = navGrid.getReachableZones(pseudoDoors);

  const eligibleBarrierIndices: number[] = [];
  for (let i = 0; i < MAP_DATA.barriers.length; i++) {
    if (unlockedZones.has(MAP_DATA.barriers[i].zone)) {
      eligibleBarrierIndices.push(i);
    }
  }
  const eligibleHellhoundIndices: number[] = [];
  for (let i = 0; i < MAP_DATA.hellhoundSpawns.length; i++) {
    if (unlockedZones.has(MAP_DATA.hellhoundSpawns[i].zone)) {
      eligibleHellhoundIndices.push(i);
    }
  }

  const entry: DoorMaskCacheEntry = {
    walkColliders,
    walkPacked: packColliders(walkColliders),
    bulletPacked: packColliders(bulletColliders),
    navGrid,
    unlockedZones,
    eligibleBarrierIndices,
    eligibleHellhoundIndices,
  };
  DOOR_STATE_CACHE[doorMask] = entry;
  return entry;
}

// ============================================================================
// Pure Math Helpers (Static Top-Level Functions for V8 Inlining)
// ============================================================================

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function wrapAngle(a: number): number {
  let r = a;
  while (r > Math.PI) r -= Math.PI * 2;
  while (r < -Math.PI) r += Math.PI * 2;
  return r;
}

function wrapAngleDelta(target: number, current: number): number {
  let diff = target - current;
  while (diff > Math.PI) diff -= Math.PI * 2;
  while (diff < -Math.PI) diff += Math.PI * 2;
  return diff;
}

function intersectRayPackedAABB(
  ox: number,
  oy: number,
  oz: number,
  dx: number,
  dy: number,
  dz: number,
  invDx: number,
  invDy: number,
  invDz: number,
  hasDx: boolean,
  hasDy: boolean,
  hasDz: boolean,
  maxT: number,
  packed: PackedColliders
): number {
  const count = packed.count;
  const minX = packed.minX;
  const maxX = packed.maxX;
  const minY = packed.minY;
  const maxY = packed.maxY;
  const minZ = packed.minZ;
  const maxZ = packed.maxZ;

  let bestT = maxT;
  let hit = false;

  for (let i = 0; i < count; i++) {
    let tMin = 0;
    let tMax = bestT;

    if (!hasDx) {
      if (ox < minX[i] || ox > maxX[i]) continue;
    } else {
      let t1 = (minX[i] - ox) * invDx;
      let t2 = (maxX[i] - ox) * invDx;
      if (t1 > t2) {
        const tmp = t1;
        t1 = t2;
        t2 = tmp;
      }
      if (t1 > tMin) tMin = t1;
      if (t2 < tMax) tMax = t2;
      if (tMin > tMax) continue;
    }

    if (!hasDy) {
      if (oy < minY[i] || oy > maxY[i]) continue;
    } else {
      let t1 = (minY[i] - oy) * invDy;
      let t2 = (maxY[i] - oy) * invDy;
      if (t1 > t2) {
        const tmp = t1;
        t1 = t2;
        t2 = tmp;
      }
      if (t1 > tMin) tMin = t1;
      if (t2 < tMax) tMax = t2;
      if (tMin > tMax) continue;
    }

    if (!hasDz) {
      if (oz < minZ[i] || oz > maxZ[i]) continue;
    } else {
      let t1 = (minZ[i] - oz) * invDz;
      let t2 = (maxZ[i] - oz) * invDz;
      if (t1 > t2) {
        const tmp = t1;
        t1 = t2;
        t2 = tmp;
      }
      if (t1 > tMin) tMin = t1;
      if (t2 < tMax) tMax = t2;
      if (tMin > tMax) continue;
    }

    if (tMin >= 0 && tMin < bestT) {
      bestT = tMin;
      hit = true;
    }
  }

  return hit ? bestT : -1;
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
  if (c <= 0) return 0;
  if (b > 0) return -1;
  const discr = b * b - c;
  if (discr < 0) return -1;
  const t = -b - Math.sqrt(discr);
  return t >= 0 && t <= maxT ? t : -1;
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

  const projClamped = clamp(baoa / baba, 0, 1);
  const cpx = ax + bax * projClamped;
  const cpy = ay + bay * projClamped;
  const cpz = az + baz * projClamped;
  const d0x = ox - cpx;
  const d0y = oy - cpy;
  const d0z = oz - cpz;
  if (d0x * d0x + d0y * d0y + d0z * d0z <= radius * radius) return 0;

  let bestT = Infinity;
  const aCoef = baba - bard * bard;
  const bCoef = baba * rdoa - baoa * bard;
  const cCoef = baba * oaoa - baoa * baoa - radius * radius * baba;
  const h = bCoef * bCoef - aCoef * cCoef;

  if (h >= 0 && aCoef > 1e-8) {
    const t = (-bCoef - Math.sqrt(h)) / aCoef;
    if (t >= 0 && t <= maxT) {
      const y = baoa + t * bard;
      if (y >= 0 && y <= baba) bestT = t;
    }
  }

  const tCapA = intersectRaySphere(ox, oy, oz, dx, dy, dz, ax, ay, az, radius, maxT);
  if (tCapA >= 0 && tCapA < bestT) bestT = tCapA;
  const tCapB = intersectRaySphere(ox, oy, oz, dx, dy, dz, bx, by, bz, radius, maxT);
  if (tCapB >= 0 && tCapB < bestT) bestT = tCapB;

  return bestT <= maxT ? bestT : -1;
}

function calcZombieHealth(round: number): number {
  const r = Math.max(1, Math.floor(round));
  if (r === 1) return 150;
  if (r <= 9) return 150 + (r - 1) * 100;
  if (r <= 25) return Math.round(950 * Math.pow(1.085, r - 9));
  if (r <= 35) return Math.min(5500, Math.round(3505 + (r - 25) * 199.5));
  return 5500;
}

function calcRoundZombieCount(round: number, isHellhound: boolean): number {
  const r = Math.max(1, Math.floor(round));
  if (isHellhound) return Math.min(18, 6 + Math.floor(r / 5) * 3);
  if (r === 1) return 6;
  if (r === 2) return 8;
  if (r === 3) return 13;
  if (r === 4) return 18;
  return Math.min(60, Math.round(24 + (r - 4) * 5));
}

function isHellhoundRoundNum(round: number): boolean {
  return round >= 5 && round % 5 === 0;
}

// ============================================================================
// Pure High-Level Survival & Progression Fitness Function
// ============================================================================

/**
 * Authentic CoD Zombies fitness function — pure high-level survival, combat,
 * economy, and bunker progression rewards (ZERO scripted behavior rules).
 */
export function computeFitness(m: AgentRunMetrics): number {
  const wastedShots = Math.max(0, m.shotsFired - m.shotsHit);
  const wastedShotPenalty = Math.min(180, wastedShots * 0.48);
  const wallJamPenalty = (1 - clamp(m.navigationScore, 0, 1)) * 160;

  const survivalPts = Math.min(m.survivalSeconds, 320) * 1.45;
  const roundPts = Math.max(0, m.roundReached - 1) * 340;
  const killPts = m.kills * 56;
  const hitPts = Math.min(m.shotsHit, 800) * 6.5;
  const headshotPts = m.headshots * 58;
  const meleePts = Math.min(m.meleeKills, 25) * 24;
  const grenadePts = m.grenadeKills * 48;
  const economyPts = Math.max(0, m.totalPoints - 500) * 0.06;

  const doorPts = Math.min(m.doorsOpened, 4) * 320;
  const weaponPts = Math.min(m.weaponsBought, 4) * 210;
  const powerPts = m.powerActivated ? 620 : 0;
  const perkPts = Math.min(m.perksBought, 5) * 380;
  const papPts = Math.min(m.packAPunches, 2) * 800;
  const dropPts = Math.min(m.powerUpsCollected, 12) * 130;
  const repairPts = Math.min(m.barriersRepaired, 12) * 14;

  const total =
    survivalPts +
    roundPts +
    killPts +
    hitPts +
    headshotPts +
    meleePts +
    grenadePts +
    economyPts +
    doorPts +
    weaponPts +
    powerPts +
    perkPts +
    papPts +
    dropPts +
    repairPts -
    wastedShotPenalty -
    wallJamPenalty;

  return Math.max(0, Math.round(total * 10) / 10);
}

// ============================================================================
// Zero-GC Monomorphic Headless Simulation Runner
// ============================================================================

interface SimZombie {
  id: number;
  kind: ZombieKind;
  state: ZombieAIState;
  zone: ZoneId;
  barrierIdx: number;
  x: number;
  y: number;
  z: number;
  vx: number;
  vz: number;
  rotationY: number;
  hp: number;
  maxHp: number;
  armorHp: number;
  speed: number;
  attackDamage: number;
  attackRange: number;
  attackCooldown: number;
  attackWindup: number;
  attackDuration: number;
  attackTimer: number;
  attackElapsed: number;
  attackHasStruck: boolean;
  spawnTimer: number;
  tearTimer: number;
  vaultProgress: number;
  stunTimer: number;
  hasHead: boolean;
  bodyRadius: number;
  bodyHeight: number;
  path: Array<{ x: number; z: number }>;
  pathRepathTimer: number;
  lastStuckX: number;
  lastStuckZ: number;
  stuckTimer: number;
  downedOrbitAngle: number;
  alive: boolean;
}

interface SimBarrier {
  def: BarrierWindowDef;
  planks: number;
  maxPlanks: number;
  repairProgress: number;
}

interface SimGrenade {
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  fuse: number;
}

interface SimPowerUp {
  type: PowerUpType;
  x: number;
  z: number;
  remainingTime: number;
}

interface RayHitEntry {
  z: SimZombie;
  t: number;
  isHead: boolean;
}

class HeadlessSimRunner {
  // Deterministic PRNG state (inlined mulberry32 to avoid closure overhead)
  private rngState = 1337;

  // Player state
  private px = 0;
  private py = 0;
  private pz = 12;
  private pvx = 0;
  private pvy = 0;
  private pvz = 0;
  private prevTickPx = 0;
  private prevTickPz = 12;
  private stuckLevel = 0;
  private prevCmdMag = 0;
  private yaw = 0;
  private pitch = 0;
  private recoilPitch = 0;
  private recoilYaw = 0;

  private hp = 100;
  private maxHp = 100;
  private armor = 0;
  private readonly maxArmor = 150;
  private hitGraceTimer = 0;
  private stamina = 100;
  private maxStamina = 100;
  private sprintExhausted = false;
  private sprintRegenDelay = 0;
  private isSprinting = false;
  private isCrouching = false;
  private isSliding = false;
  private isGrounded = true;
  private slideTimer = 0;
  private slideCooldown = 0;
  private slideDirX = 0;
  private slideDirZ = -1;
  private phdBlastTriggered = false;
  private isAds = false;
  private isDowned = false;
  private reviveTimer = 0;
  private quickReviveUses = 0;
  private damageCooldown = 99;
  private gameOver = false;

  private points = 500;
  private totalPointsEarned = 500;
  private grenades = 2;
  private readonly maxGrenades = 4;
  private monkeyBombs = 0;
  private readonly maxMonkeyBombs = 2;
  private monkeyActiveTimer = 0;
  private monkeyX = 0;
  private monkeyZ = 0;
  private cookingGrenade = false;
  private grenadeCookTime = 0;
  private grenadeCooldown = 0;
  private prevJump = false;
  private prevCrouchSlide = false;
  private prevSprint = false;
  private prevMonkey = false;

  private readonly ownedPerks = new Set<PerkId>();
  private readonly uniquePerksAcquired = new Set<PerkId>();
  private readonly acquiredWeaponIds = new Set<WeaponId>();
  private readonly weapons: WeaponInstance[] = [];
  private activeWeaponIndex = 0;
  private currentZone: ZoneId = 'courtyard';
  private barrierRepairPointsThisRound = 0;

  // Weapon timers
  private isReloading = false;
  private reloadTimer = 0;
  private reloadDuration = 1.5;
  private fireCooldown = 0;
  private equipTimer = 0;
  private knifeTimer = 0;
  private knifeCooldown = 0;
  private knifeImpactTriggered = false;
  private adsLerp = 0;
  private fireSpreadKick = 0;
  private switchCooldown = 0;
  private interactPulseTimer = 0;
  private prevInteract = false;
  private prevSwitch = false;
  private prevGrenade = false;
  private prevKnife = false;

  // Map & machines
  private doorMask = 0;
  private doorCache: DoorMaskCacheEntry = getDoorStateEntry(0);
  private powerOn = false;
  private readonly barriers: SimBarrier[] = MAP_DATA.barriers.map((def) => ({
    def,
    planks: 6,
    maxPlanks: 6,
    repairProgress: 0,
  }));

  private boxActivePad = 0;
  private boxRollingPad = 0;
  private boxState: 'idle' | 'rolling' | 'ready' | 'teddy' | 'relocating' = 'idle';
  private boxTimer = 0;
  private boxRolledWeapon: WeaponId | null = null;
  private boxUsesAtPad = 0;
  private boxWillBeTeddy = false;

  private papState: 'idle' | 'upgrading' | 'ready' = 'idle';
  private papTimer = 0;
  private papWeapon: WeaponInstance | null = null;

  // Round & zombies
  private round = 1;
  private isHellhoundRound = false;
  private zombiesToSpawn = 6;
  private brutesToSpawn = 0;
  private roundActive = true;
  private betweenRoundTimer = 0;
  private spawnTimer = 1.0;
  private nextZombieId = 1;
  private readonly zombies: SimZombie[] = [];
  private readonly activeGrenades: SimGrenade[] = [];

  // Power-ups
  private readonly powerUps: SimPowerUp[] = [];
  private instaKillTimer = 0;
  private doublePointsTimer = 0;
  private fireSaleTimer = 0;
  private dropsThisRound = 0;
  private timeSinceLastDrop = MIN_DROP_INTERVAL;
  private lastRandomDrop: PowerUpType | null = null;

  // Best interact candidate fields (zero-alloc)
  private bestCandKind = CAND_NONE;
  private bestCandIdx = -1;
  private bestCandAfford = false;
  private bestCandScore = Infinity;

  // Telemetry
  private kills = 0;
  private headshots = 0;
  private meleeKills = 0;
  private shotsFired = 0;
  private shotsHit = 0;
  private doorsOpened = 0;
  private weaponsBought = 0;
  private packAPunches = 0;
  private barriersRepaired = 0;
  private grenadeKills = 0;
  private powerUpsCollected = 0;
  private survivalSeconds = 0;

  private kiteOpportunityTicks = 0;
  private kiteGoodTicks = 0;
  private navMoveTicks = 0;
  private navCleanTicks = 0;
  private totalReloads = 0;
  private safeReloads = 0;

  // Dense shaping telemetry accumulators (for training-time reward shaping)
  private totalDamageDealt = 0;
  private threatTicks = 0;
  private aimAlignSum = 0;
  private threatFacingSum = 0;
  private objApproachTicks = 0;
  private objApproachSum = 0;

  // Pre-allocated scratch buffers (ZERO per-tick allocations!)
  private readonly sensorBuf = new Float32Array(NN_INPUT_SIZE);
  private readonly snapZombiePool: SensorWorldSnapshot['zombies'] = [];
  private readonly snapDoorPool: SensorWorldSnapshot['borderDoors'] = [];
  private readonly snapStationPool: SensorWorldSnapshot['availableStations'] = [];
  private readonly snapPowerUpPool: SensorWorldSnapshot['powerUps'] = [];
  private readonly snapZombies: SensorWorldSnapshot['zombies'] = [];
  private readonly snapBorderDoors: SensorWorldSnapshot['borderDoors'] = [];
  private readonly snapAvailableStations: SensorWorldSnapshot['availableStations'] = [];
  private readonly snapPowerUps: SensorWorldSnapshot['powerUps'] = [];
  private readonly activePromptScratch: SensorActivePrompt = {
    kind: 'none',
    canAfford: false,
    cost: 0,
    weaponDelta: 0,
  };
  private readonly rayHitScratch: RayHitEntry[] = [];
  private lastRayHitX = 0;
  private lastRayHitY = 0;
  private lastRayHitZ = 0;
  private readonly snap: SensorWorldSnapshot;

  constructor() {
    for (let i = 0; i < 40; i++) {
      this.snapZombiePool.push({
        x: 0,
        y: 0,
        z: 0,
        vx: 0,
        vz: 0,
        speed: 1.8,
        headY: 1.64,
        bodyRadius: 0.36,
        alive: true,
        isCrawler: false,
        isHellhound: false,
        isBoss: false,
      });
    }
    for (let i = 0; i < 8; i++) {
      this.snapDoorPool.push({ x: 0, z: 0, cost: 0, doorIndex: 0 });
    }
    for (let i = 0; i < 32; i++) {
      this.snapStationPool.push({ x: 0, z: 0, cost: 0, kind: 'perk' });
    }
    for (let i = 0; i < 16; i++) {
      this.snapPowerUpPool.push({
        x: 0,
        z: 0,
        type: 'max_ammo',
      });
    }
    this.snap = {
      playerX: 0,
      playerY: 0,
      playerZ: 12,
      playerVx: 0,
      playerVz: 0,
      playerYaw: 0,
      playerPitch: 0,
      stuckLevel: 0,
      doorMask: 0,
      hp: 100,
      maxHp: 100,
      armor: 0,
      maxArmor: 150,
      hitGraceActive: false,
      stamina: 100,
      maxStamina: 100,
      points: 500,
      magAmmo: 8,
      magSize: 8,
      reserveAmmo: 80,
      maxReserve: 80,
      isReloading: false,
      grenades: 2,
      maxGrenades: 4,
      monkeyBombs: 0,
      maxMonkeyBombs: 2,
      isSliding: false,
      isCrouching: false,
      isGrounded: true,
      slideReady: true,
      hasJuggernog: false,
      hasPhdSlider: false,
      powerOn: false,
      round: 1,
      bossActive: false,
      monkeyActive: false,
      claimReady: false,
      activeWeaponId: 'm1911',
      activeWeaponUpgraded: false,
      activeWeaponPapTier: 0,
      altWeaponHasAmmo: false,
      unlockedZones: this.doorCache.unlockedZones,
      ownedPerks: this.ownedPerks,
      weapons: this.weapons,
      zombies: this.snapZombies,
      borderDoors: this.snapBorderDoors,
      availableStations: this.snapAvailableStations,
      activePrompt: this.activePromptScratch,
      powerUps: this.snapPowerUps,
    };
  }

  private rand(): number {
    let a = (this.rngState + 0x6d2b79f5) >>> 0;
    this.rngState = a;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  private reset(seed: number): void {
    this.rngState = seed >>> 0;
    this.px = MAP_DATA.playerSpawn.x;
    this.py = MAP_DATA.playerSpawn.y;
    this.pz = MAP_DATA.playerSpawn.z;
    this.pvx = 0;
    this.pvy = 0;
    this.pvz = 0;
    this.prevTickPx = this.px;
    this.prevTickPz = this.pz;
    this.stuckLevel = 0;
    this.prevCmdMag = 0;
    this.yaw = MAP_DATA.playerSpawnYaw;
    this.pitch = 0;
    this.recoilPitch = 0;
    this.recoilYaw = 0;

    this.hp = 100;
    this.maxHp = 100;
    this.armor = 0;
    this.hitGraceTimer = 0;
    this.stamina = 100;
    this.maxStamina = 100;
    this.sprintExhausted = false;
    this.sprintRegenDelay = 0;
    this.isSprinting = false;
    this.isCrouching = false;
    this.isSliding = false;
    this.isGrounded = true;
    this.slideTimer = 0;
    this.slideCooldown = 0;
    this.slideDirX = -Math.sin(this.yaw);
    this.slideDirZ = -Math.cos(this.yaw);
    this.phdBlastTriggered = false;
    this.isAds = false;
    this.isDowned = false;
    this.reviveTimer = 0;
    this.quickReviveUses = 0;
    this.damageCooldown = 99;
    this.gameOver = false;

    this.points = 500;
    this.totalPointsEarned = 500;
    this.grenades = 2;
    this.monkeyBombs = 0;
    this.monkeyActiveTimer = 0;
    this.cookingGrenade = false;
    this.grenadeCookTime = 0;
    this.grenadeCooldown = 0;
    this.prevJump = false;
    this.prevCrouchSlide = false;
    this.prevSprint = false;
    this.prevMonkey = false;

    this.ownedPerks.clear();
    this.uniquePerksAcquired.clear();
    this.acquiredWeaponIds.clear();
    this.acquiredWeaponIds.add('m1911');
    this.weapons.length = 0;
    this.weapons.push(createWeaponInstance('m1911', false));
    this.activeWeaponIndex = 0;
    this.currentZone = getZoneAt(this.px, this.pz);
    this.barrierRepairPointsThisRound = 0;

    this.isReloading = false;
    this.reloadTimer = 0;
    this.reloadDuration = 1.5;
    this.fireCooldown = 0;
    this.equipTimer = 0;
    this.knifeTimer = 0;
    this.knifeCooldown = 0;
    this.knifeImpactTriggered = false;
    this.adsLerp = 0;
    this.fireSpreadKick = 0;
    this.switchCooldown = 0;
    this.interactPulseTimer = 0;
    this.prevInteract = false;
    this.prevSwitch = false;
    this.prevGrenade = false;
    this.prevKnife = false;

    this.doorMask = 0;
    this.doorCache = getDoorStateEntry(0);
    this.powerOn = false;
    for (let i = 0; i < this.barriers.length; i++) {
      this.barriers[i].planks = 6;
      this.barriers[i].repairProgress = 0;
    }

    this.boxActivePad = 0;
    this.boxRollingPad = 0;
    this.boxState = 'idle';
    this.boxTimer = 0;
    this.boxRolledWeapon = null;
    this.boxUsesAtPad = 0;
    this.boxWillBeTeddy = false;

    this.papState = 'idle';
    this.papTimer = 0;
    this.papWeapon = null;

    this.round = 1;
    this.isHellhoundRound = false;
    this.zombiesToSpawn = calcRoundZombieCount(1, false);
    this.brutesToSpawn = 0;
    this.roundActive = true;
    this.betweenRoundTimer = 0;
    this.spawnTimer = 1.0;
    this.nextZombieId = 1;
    this.zombies.length = 0;
    this.activeGrenades.length = 0;

    this.powerUps.length = 0;
    this.instaKillTimer = 0;
    this.doublePointsTimer = 0;
    this.fireSaleTimer = 0;
    this.dropsThisRound = 0;
    this.timeSinceLastDrop = MIN_DROP_INTERVAL;
    this.lastRandomDrop = null;

    this.kills = 0;
    this.headshots = 0;
    this.meleeKills = 0;
    this.shotsFired = 0;
    this.shotsHit = 0;
    this.doorsOpened = 0;
    this.weaponsBought = 0;
    this.packAPunches = 0;
    this.barriersRepaired = 0;
    this.grenadeKills = 0;
    this.powerUpsCollected = 0;
    this.survivalSeconds = 0;

    this.kiteOpportunityTicks = 0;
    this.kiteGoodTicks = 0;
    this.navMoveTicks = 0;
    this.navCleanTicks = 0;
    this.totalReloads = 0;
    this.safeReloads = 0;
    this.totalDamageDealt = 0;
    this.threatTicks = 0;
    this.aimAlignSum = 0;
    this.threatFacingSum = 0;
    this.objApproachTicks = 0;
    this.objApproachSum = 0;
  }

  private findOwnedWeapon(id: WeaponId): WeaponInstance | null {
    for (let i = 0; i < this.weapons.length; i++) {
      if (this.weapons[i].id === id) return this.weapons[i];
    }
    return null;
  }

  private awardPoints(baseAmt: number): void {
    const gained = this.doublePointsTimer > 0 ? baseAmt * 2 : baseAmt;
    this.points += gained;
    this.totalPointsEarned += gained;
  }

  private getNearestAliveZombieDist(): number {
    let bestSq = Infinity;
    const px = this.px;
    const pz = this.pz;
    const zs = this.zombies;
    for (let i = 0; i < zs.length; i++) {
      const z = zs[i];
      if (!z.alive) continue;
      const dx = z.x - px;
      const dz = z.z - pz;
      const dSq = dx * dx + dz * dz;
      if (dSq < bestSq) bestSq = dSq;
    }
    return bestSq === Infinity ? 999 : Math.sqrt(bestSq);
  }

  private startReload(w: WeaponInstance): boolean {
    if (this.isReloading || this.knifeTimer > 0) return false;
    const magSize = getWeaponMagSize(w);
    if (w.ammoInMag >= magSize || w.reserveAmmo <= 0) return false;
    const spec = WEAPONS[w.id];
    this.isReloading = true;
    this.reloadTimer = 0;
    this.reloadDuration = Math.max(
      0.35,
      spec.reloadTime * (this.ownedPerks.has('speed_cola') ? 0.5 : 1.0)
    );
    this.totalReloads++;
    if (this.getNearestAliveZombieDist() > 2.6) {
      this.safeReloads++;
    }
    return true;
  }

  private cancelReload(): void {
    this.isReloading = false;
    this.reloadTimer = 0;
  }

  private giveWeapon(inst: WeaponInstance): void {
    if (this.weapons.length < 2) {
      this.weapons.push(inst);
      this.activeWeaponIndex = this.weapons.length - 1;
    } else {
      this.weapons[this.activeWeaponIndex] = inst;
    }
    if (!this.acquiredWeaponIds.has(inst.id)) {
      this.acquiredWeaponIds.add(inst.id);
      this.weaponsBought++;
    }
    this.cancelReload();
    this.equipTimer = EQUIP_DURATION;
    this.fireCooldown = 0;
  }

  private maybeDropPowerUp(x: number, z: number, forceType?: PowerUpType): void {
    let type: PowerUpType;
    if (forceType) {
      type = forceType;
    } else {
      if (this.dropsThisRound >= MAX_DROPS_PER_ROUND) return;
      if (this.timeSinceLastDrop < MIN_DROP_INTERVAL) return;
      if (this.rand() >= BASE_DROP_CHANCE) return;

      let anyDamaged = false;
      for (let i = 0; i < this.barriers.length; i++) {
        if (this.barriers[i].planks < this.barriers[i].maxPlanks) {
          anyDamaged = true;
          break;
        }
      }
      const candidates = anyDamaged ? DROP_CANDIDATES_WITH_CARP : DROP_CANDIDATES_BASE;
      let totalW = 0;
      for (let i = 0; i < candidates.length; i++) {
        const t = candidates[i];
        const base = DROP_WEIGHTS[t];
        totalW += t === this.lastRandomDrop ? base * 0.2 : base;
      }
      let roll = this.rand() * totalW;
      type = candidates[0];
      for (let i = 0; i < candidates.length; i++) {
        const t = candidates[i];
        const base = DROP_WEIGHTS[t];
        roll -= t === this.lastRandomDrop ? base * 0.2 : base;
        if (roll <= 0) {
          type = t;
          break;
        }
      }
      this.dropsThisRound++;
      this.timeSinceLastDrop = 0;
      this.lastRandomDrop = type;
    }

    let sx = x;
    let sz = z;
    for (let i = 0; i < this.powerUps.length; i++) {
      const dx = sx - this.powerUps[i].x;
      const dz = sz - this.powerUps[i].z;
      if (dx * dx + dz * dz < 1.0) {
        const ang = this.rand() * Math.PI * 2;
        sx += Math.cos(ang) * 1.1;
        sz += Math.sin(ang) * 1.1;
      }
    }
    this.powerUps.push({ type, x: sx, z: sz, remainingTime: DROP_LIFETIME });
  }

  private applyPlayerHit(amount: number): void {
    if (amount <= 0 || this.isDowned || this.hitGraceTimer > 0) return;
    this.hitGraceTimer = 0.28;
    let hpDmg = amount;
    if (this.armor > 0) {
      const absorb = Math.min(this.armor, amount * 0.6);
      this.armor = Math.max(0, this.armor - absorb);
      hpDmg = Math.max(0, amount - absorb);
    }
    this.hp = Math.max(0, this.hp - hpDmg);
    this.damageCooldown = 0;
    if (this.hp <= 0) {
      if (this.ownedPerks.has('quick_revive') && this.quickReviveUses < 3) {
        this.ownedPerks.delete('quick_revive');
        this.quickReviveUses++;
        this.isDowned = true;
        this.reviveTimer = 0;
        this.isSprinting = false;
        this.isSliding = false;
        this.isCrouching = false;
        this.isAds = false;
        this.cookingGrenade = false;
        this.grenadeCookTime = 0;
        return;
      }
      this.isDowned = true;
      this.gameOver = true;
    }
  }

  private getAliveZombieCount(): number {
    let c = 0;
    const zs = this.zombies;
    for (let i = 0; i < zs.length; i++) {
      if (zs[i].alive) c++;
    }
    return c;
  }

  private applyDamageToZombie(
    z: SimZombie,
    rawDamage: number,
    isHeadshot: boolean,
    isMelee: boolean,
    isGrenade: boolean,
    makeCrawlers: boolean,
    kbDirX: number,
    kbDirZ: number,
    kbForce: number
  ): void {
    if (!z.alive) return;
    let eff = rawDamage < 1 ? 1 : rawDamage;

    if (this.instaKillTimer > 0) {
      if (z.kind === 'brute') {
        z.armorHp = 0;
        eff = Math.max(eff * 4, Math.ceil(z.maxHp * 0.55));
      } else {
        eff = Math.max(eff, z.hp + 999);
      }
    } else if (z.kind === 'brute' && z.armorHp > 0) {
      if (isHeadshot) {
        z.armorHp -= eff * 1.15;
        eff *= 0.3;
      } else {
        z.armorHp -= eff * 0.55;
        eff *= 0.5;
      }
      if (z.armorHp < 0) z.armorHp = 0;
    }

    const applied = Math.min(z.hp, Math.round(eff));
    z.hp -= Math.round(eff);
    this.totalDamageDealt += applied;

    if (kbForce > 0) {
      const resist = z.kind === 'brute' ? 0.4 : 1.0;
      z.vx += kbDirX * kbForce * resist;
      z.vz += kbDirZ * kbForce * resist;
      if (kbForce >= 3.2) {
        const stun = z.kind === 'brute' ? 0.12 : 0.28;
        if (stun > z.stunTimer) z.stunTimer = stun;
      }
    }

    if (z.hp <= 0) {
      z.hp = 0;
      z.alive = false;
      z.state = 'dying';
      if (isHeadshot) z.hasHead = false;

      let basePts = isMelee ? 130 : isHeadshot ? 100 : 60;
      if (z.kind === 'brute') basePts += 500;
      this.awardPoints(basePts);

      this.kills++;
      if (isHeadshot) this.headshots++;
      if (isMelee) this.meleeKills++;
      if (isGrenade) this.grenadeKills++;

      if (
        z.kind === 'hellhound' &&
        this.isHellhoundRound &&
        this.zombiesToSpawn === 0 &&
        this.getAliveZombieCount() === 0
      ) {
        this.maybeDropPowerUp(z.x, z.z, 'max_ammo');
      } else if (z.kind === 'brute') {
        this.maybeDropPowerUp(z.x, z.z);
        this.maybeDropPowerUp(z.x, z.z, 'max_ammo');
      } else {
        this.maybeDropPowerUp(z.x, z.z);
      }
      return;
    }

    this.awardPoints(10);

    if (
      makeCrawlers &&
      z.kind !== 'crawler' &&
      z.kind !== 'hellhound' &&
      z.kind !== 'brute' &&
      z.hp <= z.maxHp * 0.35
    ) {
      z.kind = 'crawler';
      z.speed = 1.1;
      z.attackRange = 1.35;
      z.bodyRadius = 0.38;
      z.bodyHeight = 0.55;
    }
  }

  private resolveZombieWalls(z: SimZombie, p: PackedColliders): void {
    const r = z.bodyRadius;
    const rSq = r * r;
    const zMinY = z.y + 0.12;
    const zMaxY = z.y + z.bodyHeight;
    const count = p.count;
    const minX = p.minX;
    const maxX = p.maxX;
    const minY = p.minY;
    const maxY = p.maxY;
    const minZ = p.minZ;
    const maxZ = p.maxZ;

    let zx = z.x;
    let zz = z.z;

    for (let iter = 0; iter < 2; iter++) {
      for (let i = 0; i < count; i++) {
        if (
          zx + r <= minX[i] ||
          zx - r >= maxX[i] ||
          zz + r <= minZ[i] ||
          zz - r >= maxZ[i] ||
          maxY[i] <= zMinY ||
          minY[i] >= zMaxY
        ) {
          continue;
        }
        const cx = zx < minX[i] ? minX[i] : zx > maxX[i] ? maxX[i] : zx;
        const cz = zz < minZ[i] ? minZ[i] : zz > maxZ[i] ? maxZ[i] : zz;
        const dx = zx - cx;
        const dz = zz - cz;
        const dSq = dx * dx + dz * dz;
        if (dSq >= rSq) continue;

        if (dSq > 1e-8) {
          const d = Math.sqrt(dSq);
          const push = (r - d) / d;
          zx += dx * push;
          zz += dz * push;
        } else {
          const penL = Math.abs(zx - minX[i]);
          const penR = Math.abs(maxX[i] - zx);
          const penT = Math.abs(zz - minZ[i]);
          const penB = Math.abs(maxZ[i] - zz);
          const m = Math.min(penL, penR, penT, penB);
          if (m === penL) zx = minX[i] - r;
          else if (m === penR) zx = maxX[i] + r;
          else if (m === penT) zz = minZ[i] - r;
          else zz = maxZ[i] + r;
        }
      }
    }

    z.x = zx;
    z.z = zz;
  }

  private spawnNextZombie(): void {
    const baseHp = calcZombieHealth(this.round);
    let kind: ZombieKind;
    if (this.isHellhoundRound) {
      kind = 'hellhound';
    } else if (
      this.brutesToSpawn > 0 &&
      (this.zombiesToSpawn <= this.brutesToSpawn || this.rand() < 0.25)
    ) {
      kind = 'brute';
      this.brutesToSpawn--;
    } else {
      const roll = this.rand();
      const r = this.round;
      if (r <= 1) kind = 'walker';
      else if (r === 2) kind = roll < 0.25 ? 'runner' : 'walker';
      else if (r === 3) kind = roll < 0.08 ? 'sprinter' : roll < 0.58 ? 'runner' : 'walker';
      else if (r === 4) kind = roll < 0.22 ? 'sprinter' : roll < 0.78 ? 'runner' : 'walker';
      else if (r <= 6) kind = roll < 0.45 ? 'sprinter' : roll < 0.9 ? 'runner' : 'walker';
      else kind = roll < 0.65 ? 'sprinter' : roll < 0.95 ? 'runner' : 'walker';
    }

    let zMaxHp = baseHp;
    let armorHp = 0;
    let speed = 1.85;
    let attackDamage = 45;
    let attackRange = 1.45;
    let attackCooldown = 1.1;
    let bodyRadius = 0.36;
    let bodyHeight = 1.78;
    let attackWindup = 0.35;

    switch (kind) {
      case 'walker':
        speed = 1.65 + this.rand() * 0.4;
        break;
      case 'runner':
        speed = 2.75 + this.rand() * 0.45;
        break;
      case 'sprinter':
        speed = 3.95 + this.rand() * 0.55;
        break;
      case 'hellhound':
        zMaxHp = Math.max(120, Math.round(baseHp * 0.48));
        speed = 5.3 + Math.min(1.0, this.round * 0.04) + this.rand() * 0.45;
        attackRange = 1.65;
        attackCooldown = 0.9;
        attackWindup = 0.22;
        bodyRadius = 0.44;
        bodyHeight = 0.98;
        break;
      case 'brute':
        zMaxHp = Math.round(baseHp * 2.5);
        armorHp = Math.round(baseHp * 0.8);
        speed = 2.05 + Math.min(0.55, Math.max(0, this.round - 8) * 0.04);
        attackDamage = 65;
        attackRange = 1.78;
        attackCooldown = 1.35;
        attackWindup = 0.46;
        bodyRadius = 0.56;
        bodyHeight = 2.4;
        break;
      default:
        break;
    }

    const id = this.nextZombieId++;
    let sx = 0;
    let sz = 12;
    let zZone: ZoneId = 'courtyard';
    let barrierIdx = -1;
    let initialState: ZombieAIState = 'chasing';

    if (kind === 'hellhound') {
      const idxs = this.doorCache.eligibleHellhoundIndices;
      const spawns = MAP_DATA.hellhoundSpawns;
      let totalW = 0;
      let anySafe = false;
      for (let i = 0; i < idxs.length; i++) {
        const sp = spawns[idxs[i]];
        if (Math.hypot(sp.x - this.px, sp.z - this.pz) >= 6.0) {
          anySafe = true;
          break;
        }
      }
      for (let i = 0; i < idxs.length; i++) {
        const sp = spawns[idxs[i]];
        const d = Math.hypot(sp.x - this.px, sp.z - this.pz);
        if (anySafe && d < 6.0) continue;
        totalW += 1 / (5.0 + Math.abs(d - 12.0));
      }
      let pick = this.rand() * totalW;
      let chosen = spawns[idxs[idxs.length - 1] ?? 0];
      for (let i = 0; i < idxs.length; i++) {
        const sp = spawns[idxs[i]];
        const d = Math.hypot(sp.x - this.px, sp.z - this.pz);
        if (anySafe && d < 6.0) continue;
        pick -= 1 / (5.0 + Math.abs(d - 12.0));
        if (pick <= 0) {
          chosen = sp;
          break;
        }
      }
      const wPt = this.doorCache.navGrid.nearestWalkable(chosen.x, chosen.z);
      sx = wPt.x;
      sz = wPt.z;
      zZone = chosen.zone;
      initialState = 'spawning';
    } else {
      const idxs = this.doorCache.eligibleBarrierIndices;
      let totalW = 0;
      for (let i = 0; i < idxs.length; i++) {
        const b = this.barriers[idxs[i]].def;
        totalW += 1 / (4.0 + Math.hypot(b.x - this.px, b.z - this.pz) * 0.8);
      }
      let pick = this.rand() * totalW;
      barrierIdx = idxs[idxs.length - 1] ?? 0;
      for (let i = 0; i < idxs.length; i++) {
        const bi = idxs[i];
        const b = this.barriers[bi].def;
        pick -= 1 / (4.0 + Math.hypot(b.x - this.px, b.z - this.pz) * 0.8);
        if (pick <= 0) {
          barrierIdx = bi;
          break;
        }
      }
      const bDef = this.barriers[barrierIdx].def;
      const jitter = (this.rand() - 0.5) * 0.45;
      sx = bDef.spawnPos.x + -bDef.normalZ * jitter;
      sz = bDef.spawnPos.z + bDef.normalX * jitter;
      zZone = bDef.zone;
      initialState = 'approaching_barrier';
    }

    this.zombies.push({
      id,
      kind,
      state: initialState,
      zone: zZone,
      barrierIdx,
      x: sx,
      y: 0,
      z: sz,
      vx: 0,
      vz: 0,
      rotationY: 0,
      hp: zMaxHp,
      maxHp: zMaxHp,
      armorHp,
      speed,
      attackDamage,
      attackRange,
      attackCooldown,
      attackWindup,
      attackDuration: attackWindup + 0.26,
      attackTimer: 0,
      attackElapsed: 0,
      attackHasStruck: false,
      spawnTimer: initialState === 'spawning' ? 0.55 : 0,
      tearTimer: 0.7,
      vaultProgress: 0,
      stunTimer: 0,
      hasHead: true,
      bodyRadius,
      bodyHeight,
      path: [],
      pathRepathTimer: this.rand() * 0.35,
      lastStuckX: sx,
      lastStuckZ: sz,
      stuckTimer: 0,
      downedOrbitAngle: (id * 2.39996) % (Math.PI * 2),
      alive: true,
    });
  }

  private computeSpawnInterval(): number {
    if (this.isHellhoundRound) return Math.max(0.95, 1.85 - this.round * 0.04);
    if (this.round <= 1) return 2.15;
    if (this.round === 2) return 1.75;
    if (this.round === 3) return 1.4;
    return Math.max(0.55, 1.5 - this.round * 0.08);
  }

  private beginRound(nextRound: number): void {
    this.round = nextRound;
    this.isHellhoundRound = isHellhoundRoundNum(nextRound);
    this.zombiesToSpawn = calcRoundZombieCount(nextRound, this.isHellhoundRound);
    this.brutesToSpawn =
      !this.isHellhoundRound && nextRound >= 8 && nextRound % 4 === 0
        ? nextRound >= 12
          ? 2
          : 1
        : 0;
    this.roundActive = true;
    this.betweenRoundTimer = 0;
    this.spawnTimer = this.isHellhoundRound ? 1.4 : 1.0;
    this.barrierRepairPointsThisRound = 0;
    this.dropsThisRound = 0;
    if (nextRound > 1) {
      this.grenades = Math.min(this.maxGrenades, this.grenades + 2);
    }
  }

  private testInteractCand(
    px: number,
    eyeY: number,
    pz: number,
    fwdX: number,
    fwdY: number,
    fwdZ: number,
    tx: number,
    ty: number,
    tz: number,
    maxDist: number,
    prioBonus: number,
    kind: number,
    index: number,
    canAfford: boolean
  ): void {
    const dx = tx - px;
    const dz = tz - pz;
    const horizDistSq = dx * dx + dz * dz;
    if (horizDistSq > maxDist * maxDist) return;
    const horizDist = Math.sqrt(horizDistSq);
    const dy = ty - eyeY;
    const dist3D = Math.sqrt(horizDistSq + dy * dy);
    let score: number;
    if (dist3D < 0.001) {
      score = -2 + prioBonus;
    } else {
      const dot = (dx * fwdX + dy * fwdY + dz * fwdZ) / dist3D;
      if (horizDist > 1.35 && dot < 0.1) return;
      score = horizDist - dot * 1.45 - prioBonus;
    }
    if (score < this.bestCandScore) {
      this.bestCandScore = score;
      this.bestCandKind = kind;
      this.bestCandIdx = index;
      this.bestCandAfford = canAfford;
    }
  }

  private updateBestInteractable(): void {
    this.bestCandKind = CAND_NONE;
    this.bestCandIdx = -1;
    this.bestCandAfford = false;
    this.bestCandScore = Infinity;

    if (this.isDowned) return;

    const px = this.px;
    const eyeY = this.py + STANDING_EYE;
    const pz = this.pz;
    const cosP = Math.cos(this.pitch);
    const fwdX = -Math.sin(this.yaw) * cosP;
    const fwdY = Math.sin(this.pitch);
    const fwdZ = -Math.cos(this.yaw) * cosP;
    const curZone = this.currentZone;
    const pts = this.points;

    // 1. Barriers
    for (let i = 0; i < this.barriers.length; i++) {
      const b = this.barriers[i];
      if (b.planks >= b.maxPlanks || b.def.zone !== curZone) continue;
      this.testInteractCand(
        px, eyeY, pz, fwdX, fwdY, fwdZ,
        b.def.x, 1.35, b.def.z, INTERACT_REACH + 0.15, 0, CAND_BARRIER, i, true
      );
    }

    // 2. Doors
    const doors = MAP_DATA.doors;
    for (let i = 0; i < doors.length; i++) {
      if ((this.doorMask & (1 << i)) !== 0) continue;
      const d = doors[i];
      this.testInteractCand(
        px, eyeY, pz, fwdX, fwdY, fwdZ,
        d.x, 1.6, d.z, DOOR_REACH, 0, CAND_DOOR, i, pts >= d.cost
      );
    }

    // 3. Wall-buys
    const wbs = MAP_DATA.wallBuys;
    for (let i = 0; i < wbs.length; i++) {
      const wb = wbs[i];
      if (wb.zone !== curZone) continue;
      const owned = this.findOwnedWeapon(wb.weaponId);
      let afford: boolean;
      if (!owned) {
        afford = pts >= wb.cost;
      } else {
        const isFull =
          owned.reserveAmmo >= getWeaponMaxReserve(owned) &&
          owned.ammoInMag >= getWeaponMagSize(owned);
        const ammoCost = owned.upgraded ? 4500 : Math.floor(wb.cost / 2);
        afford = !isFull && pts >= ammoCost;
      }
      this.testInteractCand(
        px, eyeY, pz, fwdX, fwdY, fwdZ,
        wb.x, wb.y, wb.z, INTERACT_REACH, 0, CAND_WALLBUY, i, afford
      );
    }

    // 4. Perk machines
    const pms = MAP_DATA.perkMachines;
    for (let i = 0; i < pms.length; i++) {
      const pm = pms[i];
      if (pm.zone !== curZone) continue;
      const perk = PERKS[pm.id];
      const afford =
        !this.ownedPerks.has(pm.id) &&
        !(pm.id === 'quick_revive' && this.quickReviveUses >= (perk.maxUsesSolo ?? 3)) &&
        !(perk.requiresPower && !this.powerOn) &&
        pts >= perk.cost;
      this.testInteractCand(
        px, eyeY, pz, fwdX, fwdY, fwdZ,
        pm.x, 1.35, pm.z, INTERACT_REACH, 0, CAND_PERK, i, afford
      );
    }

    // 5. Power switch
    if (!this.powerOn && MAP_DATA.powerSwitch.zone === curZone) {
      const ps = MAP_DATA.powerSwitch;
      this.testInteractCand(
        px, eyeY, pz, fwdX, fwdY, fwdZ,
        ps.x, ps.y, ps.z, INTERACT_REACH, 0.25, CAND_POWER, 0, true
      );
    }

    // 6. Mystery Box
    const pads = MAP_DATA.mysteryBoxPads;
    for (let i = 0; i < pads.length; i++) {
      const pad = pads[i];
      if (pad.zone !== curZone) continue;
      const visible =
        this.fireSaleTimer > 0 || (this.boxState !== 'relocating' && i === this.boxActivePad);
      if (!visible) continue;
      if (this.boxState === 'idle') {
        const cost = this.fireSaleTimer > 0 ? FIRE_SALE_BOX_COST : MYSTERY_BOX_COST;
        this.testInteractCand(
          px, eyeY, pz, fwdX, fwdY, fwdZ,
          pad.x, 1.0, pad.z, INTERACT_REACH + 0.2, 0.1, CAND_MYSTERY_ROLL, i, pts >= cost
        );
      } else if (this.boxState === 'ready' && i === this.boxRollingPad && this.boxRolledWeapon) {
        this.testInteractCand(
          px, eyeY, pz, fwdX, fwdY, fwdZ,
          pad.x, 1.0, pad.z, INTERACT_REACH + 0.2, 0.35, CAND_MYSTERY_CLAIM, i, true
        );
      }
    }

    // 7. Pack-a-Punch
    if (MAP_DATA.packAPunch.zone === curZone) {
      const pap = MAP_DATA.packAPunch;
      if (this.powerOn && this.papState === 'ready' && this.papWeapon) {
        this.testInteractCand(
          px, eyeY, pz, fwdX, fwdY, fwdZ,
          pap.x, 1.3, pap.z, INTERACT_REACH + 0.25, 0.4, CAND_PAP_CLAIM, 0, true
        );
      } else if (this.powerOn && this.papState === 'idle') {
        const aw = this.weapons[this.activeWeaponIndex];
        const nextCost = aw ? getPapNextCost(aw) : null;
        const afford = !!aw && nextCost !== null && pts >= nextCost;
        this.testInteractCand(
          px, eyeY, pz, fwdX, fwdY, fwdZ,
          pap.x, 1.3, pap.z, INTERACT_REACH + 0.25, 0.1, CAND_PAP_UPGRADE, 0, afford
        );
      }
    }

    // 8. Armor & Tactical Benches
    const benches = MAP_DATA.armorBenches ?? [];
    for (let i = 0; i < benches.length; i++) {
      const b = benches[i];
      if (b.zone !== curZone) continue;
      if (this.armor < this.maxArmor || this.monkeyBombs < this.maxMonkeyBombs) {
        this.testInteractCand(
          px, eyeY, pz, fwdX, fwdY, fwdZ,
          b.x, 1.15, b.z, INTERACT_REACH, 0, CAND_ARMOR_BENCH, i, pts >= 1000
        );
      }
    }

    // 9. Ammo Cache Crates
    const caches = MAP_DATA.ammoCaches ?? [];
    const awNow = this.weapons[this.activeWeaponIndex];
    for (let i = 0; i < caches.length; i++) {
      const c = caches[i];
      if (c.zone !== curZone || !awNow) continue;
      const maxRes = getWeaponMaxReserve(awNow);
      if (awNow.reserveAmmo < maxRes) {
        const cost = getAmmoCacheCost(awNow);
        this.testInteractCand(
          px, eyeY, pz, fwdX, fwdY, fwdZ,
          c.x, 0.85, c.z, INTERACT_REACH, 0, CAND_AMMO_CACHE, i, pts >= cost
        );
      }
    }
  }

  private populateUnbiasedWorldSensors(): void {
    const unlocked = this.doorCache.unlockedZones;
    const activeW = this.weapons[this.activeWeaponIndex] ?? this.weapons[0];
    const activePapTier = getWeaponPapTier(activeW);
    const activePower = getWeaponPower(activeW.id, activePapTier);
    const maxSlots = this.ownedPerks.has('mule_kick') ? 3 : 2;
    const hasEmptySlot = this.weapons.length < maxSlots;

    // 1. Unbiased border doors
    let dCount = 0;
    const doors = MAP_DATA.doors;
    for (let i = 0; i < doors.length; i++) {
      if ((this.doorMask & (1 << i)) !== 0) continue;
      const d = doors[i];
      if (
        unlocked.has(d.connects[0]) ||
        unlocked.has(d.connects[1]) ||
        this.currentZone === d.connects[0] ||
        this.currentZone === d.connects[1]
      ) {
        if (dCount < this.snapDoorPool.length) {
          const item = this.snapDoorPool[dCount];
          item.x = d.x;
          item.z = d.z;
          item.cost = d.cost;
          item.doorIndex = i;
          this.snapBorderDoors[dCount] = item;
          dCount++;
        }
      }
    }
    this.snapBorderDoors.length = dCount;

    // 2. Unbiased available stations (purely geometric, zero priority weights!)
    let sCount = 0;
    const pushStation = (x: number, z: number, cost: number, kind: SensorPromptKind) => {
      if (sCount >= this.snapStationPool.length) return;
      const item = this.snapStationPool[sCount];
      item.x = x;
      item.z = z;
      item.cost = cost;
      item.kind = kind;
      this.snapAvailableStations[sCount] = item;
      sCount++;
    };
    const isReachable = (z: ZoneId) => unlocked.has(z) || this.currentZone === z;

    if (!this.powerOn && isReachable(MAP_DATA.powerSwitch.zone)) {
      pushStation(MAP_DATA.powerSwitch.x, MAP_DATA.powerSwitch.z, 0, 'power');
    }
    if (this.powerOn && isReachable(MAP_DATA.packAPunch.zone)) {
      const nextCost = getPapNextCost(activeW);
      if (this.papState === 'ready' && this.papWeapon) {
        pushStation(MAP_DATA.packAPunch.x, MAP_DATA.packAPunch.z, 0, 'pap');
      } else if (this.papState === 'idle' && nextCost !== null) {
        pushStation(MAP_DATA.packAPunch.x, MAP_DATA.packAPunch.z, nextCost, 'pap');
      }
    }
    for (let i = 0; i < MAP_DATA.perkMachines.length; i++) {
      const pm = MAP_DATA.perkMachines[i];
      if (!isReachable(pm.zone) || this.ownedPerks.has(pm.id)) continue;
      const perk = PERKS[pm.id];
      if (perk.requiresPower && !this.powerOn) continue;
      if (pm.id === 'quick_revive' && this.quickReviveUses >= (perk.maxUsesSolo ?? 3)) continue;
      pushStation(pm.x, pm.z, perk.cost, 'perk');
    }
    for (let i = 0; i < (MAP_DATA.armorBenches ?? []).length; i++) {
      const b = MAP_DATA.armorBenches[i];
      if (!isReachable(b.zone)) continue;
      if (this.armor < this.maxArmor * 0.7 || this.monkeyBombs < this.maxMonkeyBombs) {
        pushStation(b.x, b.z, 1000, 'armor_bench');
      }
    }
    const maxRes = getWeaponMaxReserve(activeW);
    if (activeW.reserveAmmo < maxRes * 0.45) {
      for (let i = 0; i < (MAP_DATA.ammoCaches ?? []).length; i++) {
        const c = MAP_DATA.ammoCaches[i];
        if (!isReachable(c.zone)) continue;
        pushStation(c.x, c.z, getAmmoCacheCost(activeW), 'ammo_refill');
      }
    }
    for (let i = 0; i < MAP_DATA.wallBuys.length; i++) {
      const wb = MAP_DATA.wallBuys[i];
      if (!isReachable(wb.zone)) continue;
      const owned = this.findOwnedWeapon(wb.weaponId);
      if (owned) {
        if (owned.reserveAmmo < getWeaponMaxReserve(owned) * 0.45) {
          pushStation(wb.x, wb.z, owned.upgraded ? 4500 : Math.floor(wb.cost / 2), 'ammo_refill');
        }
      } else if (hasEmptySlot) {
        pushStation(wb.x, wb.z, wb.cost, 'wallbuy_gun');
      }
    }
    const pads = MAP_DATA.mysteryBoxPads;
    for (let i = 0; i < pads.length; i++) {
      const pad = pads[i];
      if (!isReachable(pad.zone)) continue;
      const visible =
        this.fireSaleTimer > 0 || (this.boxState !== 'relocating' && i === this.boxActivePad);
      if (!visible) continue;
      if (this.boxState === 'ready' && i === this.boxRollingPad && this.boxRolledWeapon) {
        pushStation(pad.x, pad.z, 0, 'mysterybox');
      } else if (this.boxState === 'idle' && hasEmptySlot) {
        pushStation(pad.x, pad.z, this.fireSaleTimer > 0 ? FIRE_SALE_BOX_COST : MYSTERY_BOX_COST, 'mysterybox');
      }
    }
    this.snapAvailableStations.length = sCount;

    // 3. Exact [F] Active Prompt metadata matching Bank 5
    const pr = this.activePromptScratch;
    pr.kind = 'none';
    pr.canAfford = false;
    pr.cost = 0;
    pr.weaponDelta = 0;
    switch (this.bestCandKind) {
      case CAND_DOOR: {
        const d = MAP_DATA.doors[this.bestCandIdx];
        pr.kind = 'door';
        pr.canAfford = this.bestCandAfford;
        pr.cost = d.cost;
        break;
      }
      case CAND_POWER: {
        pr.kind = 'power';
        pr.canAfford = true;
        pr.cost = 0;
        break;
      }
      case CAND_PERK: {
        const pm = MAP_DATA.perkMachines[this.bestCandIdx];
        pr.kind = 'perk';
        pr.canAfford = this.bestCandAfford;
        pr.cost = PERKS[pm.id].cost;
        break;
      }
      case CAND_PAP_CLAIM:
      case CAND_PAP_UPGRADE: {
        pr.kind = 'pap';
        pr.canAfford = this.bestCandAfford;
        pr.cost = this.bestCandKind === CAND_PAP_CLAIM ? 0 : getPapNextCost(activeW) ?? 5000;
        pr.weaponDelta = 0.15;
        break;
      }
      case CAND_ARMOR_BENCH: {
        pr.kind = 'armor_bench';
        pr.canAfford = this.bestCandAfford;
        pr.cost = 1000;
        break;
      }
      case CAND_AMMO_CACHE: {
        pr.kind = 'ammo_refill';
        pr.canAfford = this.bestCandAfford;
        pr.cost = getAmmoCacheCost(activeW);
        break;
      }
      case CAND_WALLBUY: {
        const wb = MAP_DATA.wallBuys[this.bestCandIdx];
        const owned = this.findOwnedWeapon(wb.weaponId);
        if (owned) {
          pr.kind = 'ammo_refill';
          pr.canAfford = this.bestCandAfford;
          pr.cost = owned.upgraded ? 4500 : Math.floor(wb.cost / 2);
        } else {
          const wp = getWeaponPower(wb.weaponId, 0);
          pr.kind = 'wallbuy_gun';
          pr.canAfford = this.bestCandAfford;
          pr.cost = wb.cost;
          pr.weaponDelta = hasEmptySlot ? Math.max(0.35, wp) : clamp(wp - activePower, -1, 1);
        }
        break;
      }
      case CAND_MYSTERY_ROLL:
      case CAND_MYSTERY_CLAIM: {
        pr.kind = 'mysterybox';
        pr.canAfford = this.bestCandAfford;
        pr.cost =
          this.bestCandKind === CAND_MYSTERY_CLAIM
            ? 0
            : this.fireSaleTimer > 0
              ? FIRE_SALE_BOX_COST
              : MYSTERY_BOX_COST;
        if (this.bestCandKind === CAND_MYSTERY_CLAIM && this.boxRolledWeapon) {
          const wp = getWeaponPower(this.boxRolledWeapon, 0);
          pr.weaponDelta = hasEmptySlot ? Math.max(0.4, wp) : clamp(wp - activePower, -1, 1);
        } else {
          pr.weaponDelta = hasEmptySlot ? 0.45 : clamp(0.55 - activePower, -1, 1);
        }
        break;
      }
      default:
        break;
    }
  }

  private raycastBullet(
    ox: number,
    oy: number,
    oz: number,
    dx: number,
    dy: number,
    dz: number,
    range: number,
    damage: number,
    headshotMult: number,
    penetration: number
  ): boolean {
    const hasDx = Math.abs(dx) > 1e-8;
    const hasDy = Math.abs(dy) > 1e-8;
    const hasDz = Math.abs(dz) > 1e-8;
    const invDx = hasDx ? 1 / dx : 0;
    const invDy = hasDy ? 1 / dy : 0;
    const invDz = hasDz ? 1 / dz : 0;

    let wallDist = range;
    let hitWall = false;
    const tWall = intersectRayPackedAABB(
      ox,
      oy,
      oz,
      dx,
      dy,
      dz,
      invDx,
      invDy,
      invDz,
      hasDx,
      hasDy,
      hasDz,
      range,
      this.doorCache.bulletPacked
    );
    if (tWall >= 0) {
      wallDist = tWall;
      hitWall = true;
    }
    if (dy < -1e-6 && oy > 0) {
      const tFloor = -oy / dy;
      if (tFloor >= 0 && tFloor < wallDist) {
        wallDist = tFloor;
        hitWall = true;
      }
    }

    const hits = this.rayHitScratch;
    hits.length = 0;
    const zs = this.zombies;
    for (let i = 0; i < zs.length; i++) {
      const z = zs[i];
      if (!z.alive) continue;

      // Fast broadphase bounding sphere cull before exact head/capsule math
      const cx = z.x - ox;
      const cz = z.z - oz;
      const proj = cx * dx + cz * dz;
      if (proj < -1.0 || proj > wallDist + 1.0) continue;

      const zfx = Math.sin(z.rotationY);
      const zfz = Math.cos(z.rotationY);
      let tHead = -1;
      let tBody = -1;

      if (z.kind === 'hellhound') {
        if (z.hasHead) {
          tHead = intersectRaySphere(
            ox, oy, oz, dx, dy, dz,
            z.x + zfx * 0.54, z.y + 0.72, z.z + zfz * 0.54,
            0.26, wallDist
          );
        }
        tBody = intersectRayCapsule(
          ox, oy, oz, dx, dy, dz,
          z.x - zfx * 0.4, z.y + 0.56, z.z - zfz * 0.4,
          z.x + zfx * 0.38, z.y + 0.58, z.z + zfz * 0.38,
          0.36, wallDist
        );
      } else if (z.kind === 'crawler') {
        if (z.hasHead) {
          tHead = intersectRaySphere(
            ox, oy, oz, dx, dy, dz,
            z.x + zfx * 0.42, z.y + 0.44, z.z + zfz * 0.42,
            0.25, wallDist
          );
        }
        tBody = intersectRayCapsule(
          ox, oy, oz, dx, dy, dz,
          z.x - zfx * 0.16, z.y + 0.26, z.z - zfz * 0.16,
          z.x + zfx * 0.3, z.y + 0.3, z.z + zfz * 0.3,
          0.36, wallDist
        );
      } else if (z.kind === 'brute') {
        if (z.hasHead) {
          tHead = intersectRaySphere(
            ox, oy, oz, dx, dy, dz,
            z.x + zfx * 0.08, z.y + 2.08, z.z + zfz * 0.08,
            0.34, wallDist
          );
        }
        tBody = intersectRayCapsule(
          ox, oy, oz, dx, dy, dz,
          z.x, z.y + 0.25, z.z,
          z.x, z.y + 1.82, z.z,
          z.bodyRadius, wallDist
        );
      } else {
        if (z.hasHead) {
          tHead = intersectRaySphere(
            ox, oy, oz, dx, dy, dz,
            z.x + zfx * 0.06, z.y + 1.64, z.z + zfz * 0.06,
            0.25, wallDist
          );
        }
        tBody = intersectRayCapsule(
          ox, oy, oz, dx, dy, dz,
          z.x, z.y + 0.2, z.z,
          z.x, z.y + 1.38, z.z,
          z.bodyRadius, wallDist
        );
      }

      if (tHead >= 0 && (tBody < 0 || tHead <= tBody + 0.25)) {
        hits.push({ z, t: tHead, isHead: true });
      } else if (tBody >= 0) {
        hits.push({ z, t: tBody, isHead: false });
      }
    }

    if (hits.length === 0) {
      this.lastRayHitX = ox + dx * wallDist;
      this.lastRayHitY = oy + dy * wallDist;
      this.lastRayHitZ = oz + dz * wallDist;
      return false;
    }

    if (hits.length > 1) {
      hits.sort((a, b) => a.t - b.t);
    }

    const maxTargets = penetration < 1 ? 1 : penetration | 0;
    const count = hits.length < maxTargets ? hits.length : maxTargets;
    let lastT = hits[0].t;
    for (let i = 0; i < count; i++) {
      const h = hits[i];
      lastT = h.t;
      this.applyDamageToZombie(
        h.z,
        h.isHead ? damage * headshotMult : damage,
        h.isHead,
        false,
        false,
        false,
        dx,
        dz,
        h.isHead ? 2.4 : 1.5
      );
    }

    const finalT = count < maxTargets && hitWall ? wallDist : lastT;
    this.lastRayHitX = ox + dx * finalT;
    this.lastRayHitY = oy + dy * finalT;
    this.lastRayHitZ = oz + dz * finalT;
    return true;
  }

  private damageZombiesInRadius(
    cx: number,
    cy: number,
    cz: number,
    radius: number,
    maxDamage: number,
    isGrenade: boolean,
    makeCrawlers: boolean,
    knockback: number
  ): boolean {
    let anyHit = false;
    const zs = this.zombies;
    for (let i = 0; i < zs.length; i++) {
      const z = zs[i];
      if (!z.alive) continue;
      const clampedY = clamp(cy, z.y, z.y + z.bodyHeight);
      const dx = z.x - cx;
      const dy = clampedY - cy;
      const dz = z.z - cz;
      const effRange = radius + z.bodyRadius;
      const dSq = dx * dx + dy * dy + dz * dz;
      if (dSq > effRange * effRange) continue;
      const dist = Math.sqrt(dSq);
      const falloff = Math.max(0.25, 1 - dist / effRange);
      const hLen = Math.hypot(dx, dz);
      const nx = hLen > 1e-4 ? dx / hLen : 1;
      const nz = hLen > 1e-4 ? dz / hLen : 0;
      this.applyDamageToZombie(
        z,
        maxDamage * falloff,
        false,
        false,
        isGrenade,
        makeCrawlers,
        nx,
        nz,
        knockback * falloff
      );
      anyHit = true;
    }
    return anyHit;
  }

  private stepPlayerMovement(
    moveFwd: number,
    moveStrafe: number,
    wantsSprint: boolean,
    wantsAds: boolean,
    wantsJump: boolean,
    wantsCrouchSlide: boolean,
    dt: number
  ): void {
    const hasStaminUp = this.ownedPerks.has('stamin_up');
    this.hitGraceTimer = Math.max(0, this.hitGraceTimer - dt);
    this.slideCooldown = Math.max(0, this.slideCooldown - dt);

    const crouchPress = wantsCrouchSlide && !this.prevCrouchSlide;
    const jumpPress = wantsJump && !this.prevJump;
    const sprintPress = wantsSprint && !this.prevSprint;
    this.prevCrouchSlide = wantsCrouchSlide;
    this.prevJump = wantsJump;
    this.prevSprint = wantsSprint;

    const sinY = Math.sin(this.yaw);
    const cosY = Math.cos(this.yaw);
    const fwdX = -sinY;
    const fwdZ = -cosY;
    const rightX = cosY;
    const rightZ = -sinY;

    let slideJustStarted = false;
    let slideCanceledIntoSprint = false;

    // Tactical Sprint-Slide initiation
    if (
      crouchPress &&
      !this.isSliding &&
      this.isSprinting &&
      this.isGrounded &&
      !this.isDowned &&
      this.slideCooldown <= 0 &&
      this.stamina >= SLIDE_STAMINA_COST
    ) {
      const vLen = Math.hypot(this.pvx, this.pvz);
      if (vLen > 0.25) {
        this.slideDirX = this.pvx / vLen;
        this.slideDirZ = this.pvz / vLen;
      } else {
        this.slideDirX = fwdX;
        this.slideDirZ = fwdZ;
      }
      this.isSliding = true;
      this.isCrouching = true;
      this.isSprinting = false;
      this.isAds = false;
      this.slideTimer = SLIDE_DURATION;
      this.phdBlastTriggered = false;
      this.stamina = Math.max(0, this.stamina - SLIDE_STAMINA_COST);
      this.sprintRegenDelay = 0.55;
      if (this.stamina <= 0.01) this.sprintExhausted = true;
      const initSpeed = hasStaminUp ? SLIDE_INITIAL_SPEED_STAMINUP : SLIDE_INITIAL_SPEED;
      this.pvx = this.slideDirX * initSpeed;
      this.pvz = this.slideDirZ * initSpeed;
      slideJustStarted = true;
    }

    if (this.isSliding && !slideJustStarted) {
      const elapsed = SLIDE_DURATION - this.slideTimer;
      if (jumpPress && this.isGrounded && !this.isDowned) {
        this.isSliding = false;
        this.slideTimer = 0;
        this.slideCooldown = SLIDE_COOLDOWN;
        this.isCrouching = false;
        this.pvy = JUMP_VELOCITY;
        this.isGrounded = false;
      } else if (sprintPress && elapsed >= 0.22 && !this.isDowned && !this.sprintExhausted && this.stamina > 0) {
        this.isSliding = false;
        this.slideTimer = 0;
        this.slideCooldown = SLIDE_COOLDOWN;
        this.isCrouching = false;
        this.isSprinting = true;
        slideCanceledIntoSprint = true;
      } else {
        this.slideTimer = Math.max(0, this.slideTimer - dt);
        if (this.slideTimer <= 0 || this.isDowned) {
          this.isSliding = false;
          this.slideTimer = 0;
          this.slideCooldown = SLIDE_COOLDOWN;
          this.isCrouching = wantsCrouchSlide;
        }
      }
    }

    // PhD Slider explosive shockwave on slide impact
    if (this.isSliding && this.ownedPerks.has('phd_slider') && !this.phdBlastTriggered) {
      let hitNear = false;
      for (let i = 0; i < this.zombies.length; i++) {
        const z = this.zombies[i];
        if (!z.alive) continue;
        if (Math.hypot(z.x - this.px, z.z - this.pz) <= 1.65) {
          hitNear = true;
          break;
        }
      }
      if (hitNear) {
        this.phdBlastTriggered = true;
        const dmg = 450 + this.round * 95;
        for (let i = 0; i < this.zombies.length; i++) {
          const z = this.zombies[i];
          if (!z.alive) continue;
          const dx = z.x - this.px;
          const dz = z.z - this.pz;
          const d = Math.hypot(dx, dz);
          if (d <= 4.0) {
            const nx = d > 1e-4 ? dx / d : 1;
            const nz = d > 1e-4 ? dz / d : 0;
            this.applyDamageToZombie(z, dmg, false, false, true, false, nx, nz, 14.5);
          }
        }
      }
    }

    const adsReq = !this.isDowned && wantsAds;
    if (!this.isSliding) {
      this.isCrouching = !this.isDowned && wantsCrouchSlide;
      const canSprint =
        !this.isDowned &&
        !adsReq &&
        (wantsSprint || slideCanceledIntoSprint) &&
        (moveFwd > 0.15 || slideCanceledIntoSprint) &&
        !this.sprintExhausted &&
        this.stamina > 0;
      if (canSprint) {
        this.isCrouching = false;
        this.isSprinting = true;
      } else {
        this.isSprinting = false;
      }
      if (this.isSprinting) {
        this.isAds = false;
        this.stamina = Math.max(0, this.stamina - 24 * dt);
        this.sprintRegenDelay = 0.55;
        if (this.stamina <= 0.01) {
          this.sprintExhausted = true;
          this.isSprinting = false;
        }
      } else {
        this.isAds = adsReq;
        if (this.sprintRegenDelay > 0) {
          this.sprintRegenDelay = Math.max(0, this.sprintRegenDelay - dt);
        } else {
          this.stamina = Math.min(this.maxStamina, this.stamina + (hasStaminUp ? 36 : 26) * dt);
          if (this.sprintExhausted && this.stamina >= 20) this.sprintExhausted = false;
        }
      }
    } else {
      this.isCrouching = true;
      this.isSprinting = false;
      this.isAds = adsReq;
      if (this.sprintRegenDelay > 0) this.sprintRegenDelay = Math.max(0, this.sprintRegenDelay - dt);
    }

    this.adsLerp += ((this.isAds ? 1 : 0) - this.adsLerp) * Math.min(1, dt * 14);

    const curW = this.weapons[this.activeWeaponIndex] ?? this.weapons[0];
    const wMult = WEAPONS[curW.id].moveSpeedMult;
    let wishX = 0;
    let wishZ = 0;

    if (this.isSliding) {
      const initSpeed = hasStaminUp ? SLIDE_INITIAL_SPEED_STAMINUP : SLIDE_INITIAL_SPEED;
      const endSpeed = BASE_WALK_SPEED * CROUCH_SPEED_MULT * wMult * (hasStaminUp ? 1.18 : 1.0);
      const progress = clamp(1 - this.slideTimer / SLIDE_DURATION, 0, 1);
      const expFloor = Math.exp(-2.8);
      const decayRatio = (Math.exp(-2.8 * progress) - expFloor) / (1 - expFloor);
      const slideSpeed = endSpeed + (initSpeed - endSpeed) * decayRatio;
      const steerX = this.slideDirX - this.slideDirZ * moveStrafe * 0.25;
      const steerZ = this.slideDirZ + this.slideDirX * moveStrafe * 0.25;
      const sLen = Math.hypot(steerX, steerZ) || 1;
      this.pvx = (steerX / sLen) * slideSpeed;
      this.pvz = (steerZ / sLen) * slideSpeed;
      wishX = this.pvx;
      wishZ = this.pvz;
    } else {
      let maxSpeed = BASE_WALK_SPEED * wMult;
      if (hasStaminUp) maxSpeed *= 1.18;
      if (this.isDowned) maxSpeed = DOWNED_SPEED;
      else if (this.isSprinting) maxSpeed *= SPRINT_SPEED_MULT;
      else if (this.isCrouching) maxSpeed *= CROUCH_SPEED_MULT;
      else if (this.isAds) maxSpeed *= ADS_SPEED_MULT;

      wishX = fwdX * moveFwd + rightX * moveStrafe;
      wishZ = fwdZ * moveFwd + rightZ * moveStrafe;
      const wishLenSq = wishX * wishX + wishZ * wishZ;
      const wishLen = wishLenSq > 0 ? Math.sqrt(wishLenSq) : 0;
      const wishMag = wishLen < 1 ? wishLen : 1;
      if (wishLen > 0.0001) {
        const scale = (maxSpeed * wishMag) / wishLen;
        wishX *= scale;
        wishZ *= scale;
      }

      const hasMove = wishLen > 0.05;
      const resp = this.isGrounded ? (hasMove ? 18 : 15) : 5.5;
      const blend = 1 - Math.exp(-resp * dt);
      this.pvx += (wishX - this.pvx) * blend;
      this.pvz += (wishZ - this.pvz) * blend;
      if (!hasMove && this.pvx * this.pvx + this.pvz * this.pvz < 0.0004) {
        this.pvx = 0;
        this.pvz = 0;
      }

      if (jumpPress && this.isGrounded && !this.isDowned) {
        this.isCrouching = false;
        this.pvy = JUMP_VELOCITY;
        this.isGrounded = false;
      }
    }

    this.pvy += GRAVITY * dt;

    const prevPx = this.px;
    const prevPz = this.pz;
    const wp = this.doorCache.walkPacked;
    const count = wp.count;
    const minX = wp.minX;
    const maxX = wp.maxX;
    const minY = wp.minY;
    const maxY = wp.maxY;
    const minZ = wp.minZ;
    const maxZ = wp.maxZ;
    const r = PLAYER_RADIUS;
    const eps = 0.001;
    const playerHeight = this.isSliding ? SLIDE_HEIGHT : this.isCrouching ? CROUCH_HEIGHT : STANDING_HEIGHT;
    const vMinY = this.py + 0.08;
    const vMaxY = this.py + playerHeight - 0.04;

    let px = this.px;
    let pz = this.pz;

    const dxMove = this.pvx * dt;
    if (dxMove !== 0) {
      px += dxMove;
      for (let i = 0; i < count; i++) {
        if (px + r <= minX[i] || px - r >= maxX[i] || pz + r <= minZ[i] || pz - r >= maxZ[i]) {
          continue;
        }
        if (vMaxY <= minY[i] || vMinY >= maxY[i]) continue;
        px = dxMove > 0 ? minX[i] - r - eps : maxX[i] + r + eps;
        this.pvx = 0;
      }
    }

    const dzMove = this.pvz * dt;
    if (dzMove !== 0) {
      pz += dzMove;
      for (let i = 0; i < count; i++) {
        if (pz + r <= minZ[i] || pz - r >= maxZ[i] || px + r <= minX[i] || px - r >= maxX[i]) {
          continue;
        }
        if (vMaxY <= minY[i] || vMinY >= maxY[i]) continue;
        pz = dzMove > 0 ? minZ[i] - r - eps : maxZ[i] + r + eps;
        this.pvz = 0;
      }
    }

    const prevPy = this.py;
    this.py += this.pvy * dt;
    this.isGrounded = false;
    if (this.py <= 0) {
      this.py = 0;
      this.pvy = 0;
      this.isGrounded = true;
    }
    for (let i = 0; i < count; i++) {
      if (px + r <= minX[i] + 0.01 || px - r >= maxX[i] - 0.01) continue;
      if (pz + r <= minZ[i] + 0.01 || pz - r >= maxZ[i] - 0.01) continue;
      if (this.py + playerHeight > minY[i] && this.py < maxY[i]) {
        if (this.pvy <= 0 && prevPy >= maxY[i] - 0.15) {
          this.py = maxY[i];
          this.pvy = 0;
          this.isGrounded = true;
        } else if (this.pvy > 0 && prevPy + playerHeight <= minY[i] + 0.15) {
          this.py = minY[i] - playerHeight;
          this.pvy = 0;
        }
      }
    }

    for (let iter = 0; iter < 2; iter++) {
      for (let i = 0; i < count; i++) {
        if (px + r <= minX[i] || px - r >= maxX[i] || pz + r <= minZ[i] || pz - r >= maxZ[i]) {
          continue;
        }
        if (vMaxY <= minY[i] || vMinY >= maxY[i]) continue;
        const oL = px + r - minX[i];
        const oR = maxX[i] - (px - r);
        const oF = pz + r - minZ[i];
        const oB = maxZ[i] - (pz - r);
        const pushX = oL < oR ? -oL : oR;
        const pushZ = oF < oB ? -oF : oB;
        if (Math.abs(pushX) < Math.abs(pushZ)) {
          px += pushX + (pushX < 0 ? -eps : eps);
        } else {
          pz += pushZ + (pushZ < 0 ? -eps : eps);
        }
      }
    }

    this.px = px;
    this.pz = pz;
    this.currentZone = getZoneAt(px, pz);

    // Navigation & Kiting telemetry
    if (!this.isDowned) {
      const mdx = px - prevPx;
      const mdz = pz - prevPz;
      const movedDist = Math.sqrt(mdx * mdx + mdz * mdz);
      const wishSpeed = Math.sqrt(wishX * wishX + wishZ * wishZ);
      if (wishSpeed > 1.0) {
        this.navMoveTicks++;
        if (movedDist >= wishSpeed * dt * 0.45) {
          this.navCleanTicks++;
        }
      }

      let nearCount = 0;
      let nearestDistSq = Infinity;
      let threatX = 0;
      let threatZ = 0;
      const zs = this.zombies;
      for (let i = 0; i < zs.length; i++) {
        const z = zs[i];
        if (!z.alive) continue;
        const dx = z.x - px;
        const dz = z.z - pz;
        const dSq = dx * dx + dz * dz;
        if (dSq < 64.0) {
          nearCount++;
          if (dSq < nearestDistSq) nearestDistSq = dSq;
          const d = Math.sqrt(dSq);
          const w = 1 / (dSq > 0.5 ? dSq : 0.5);
          const invD = d > 0.01 ? 1 / d : 0;
          threatX += dx * invD * w;
          threatZ += dz * invD * w;
        }
      }
      if (nearCount > 0) {
        this.kiteOpportunityTicks++;
        const actualSpeed = movedDist / dt;
        const tLenSq = threatX * threatX + threatZ * threatZ;
        if (
          nearestDistSq >= 1.95 * 1.95 &&
          nearestDistSq <= 6.8 * 6.8 &&
          actualSpeed >= 2.0 &&
          tLenSq > 1e-8
        ) {
          const tLen = Math.sqrt(tLenSq);
          const invM = 1 / (movedDist > 1e-5 ? movedDist : 1e-5);
          const dotIntoThreat = (mdx * invM * threatX + mdz * invM * threatZ) / tLen;
          if (dotIntoThreat <= 0.42) {
            this.kiteGoodTicks++;
          }
        }
      }
    }
  }

  private stepWeaponsAndGrenades(
    wantsFire: boolean,
    wantsReload: boolean,
    wantsKnife: boolean,
    wantsGrenade: boolean,
    wantsSwitch: boolean,
    dt: number
  ): void {
    this.fireCooldown = Math.max(0, this.fireCooldown - dt);
    this.equipTimer = Math.max(0, this.equipTimer - dt);
    this.knifeCooldown = Math.max(0, this.knifeCooldown - dt);
    this.switchCooldown = Math.max(0, this.switchCooldown - dt);
    this.grenadeCooldown = Math.max(0, this.grenadeCooldown - dt);
    this.fireSpreadKick = Math.max(0, this.fireSpreadKick - dt * 3.8);

    if (wantsSwitch && !this.prevSwitch && this.switchCooldown <= 0 && this.weapons.length > 1) {
      this.activeWeaponIndex = (this.activeWeaponIndex + 1) % this.weapons.length;
      this.cancelReload();
      this.equipTimer = EQUIP_DURATION;
      this.switchCooldown = 0.65;
    }
    this.prevSwitch = wantsSwitch;

    const activeWeapon = this.weapons[this.activeWeaponIndex] ?? this.weapons[0];

    if (wantsReload && !this.isDowned) {
      this.startReload(activeWeapon);
    }

    if (
      wantsKnife &&
      !this.prevKnife &&
      !this.isDowned &&
      this.knifeCooldown <= 0 &&
      !this.cookingGrenade
    ) {
      this.cancelReload();
      this.knifeTimer = KNIFE_DURATION;
      this.knifeCooldown = KNIFE_COOLDOWN;
      this.knifeImpactTriggered = false;
    }
    this.prevKnife = wantsKnife;

    if (!this.isDowned) {
      if (
        wantsGrenade &&
        !this.prevGrenade &&
        this.grenades > 0 &&
        !this.cookingGrenade &&
        this.grenadeCooldown <= 0
      ) {
        this.cookingGrenade = true;
        this.grenadeCookTime = 0;
      }
      if (this.cookingGrenade) {
        this.grenadeCookTime += dt;
        const released = !wantsGrenade && this.grenadeCookTime >= dt;
        if (released || this.grenadeCookTime >= GRENADE_FUSE_MAX) {
          this.cookingGrenade = false;
          const remFuse = clamp(GRENADE_FUSE_MAX - this.grenadeCookTime, 0.08, 2.25);
          this.grenadeCookTime = 0;
          this.grenades = Math.max(0, this.grenades - 1);
          this.grenadeCooldown = 0.8;

          const cosP = Math.cos(this.pitch);
          const dirX = -Math.sin(this.yaw) * cosP;
          const dirY = Math.sin(this.pitch);
          const dirZ = -Math.cos(this.yaw) * cosP;
          this.activeGrenades.push({
            x: this.px + dirX * 0.45,
            y: Math.max(0.25, this.py + STANDING_EYE + dirY * 0.45 - 0.1),
            z: this.pz + dirZ * 0.45,
            vx: dirX * 14.5,
            vy: dirY * 14.5 + 2.65,
            vz: dirZ * 14.5,
            fuse: remFuse,
          });
        }
      }
    } else {
      this.cookingGrenade = false;
      this.grenadeCookTime = 0;
    }
    this.prevGrenade = wantsGrenade;

    // Firing
    if (
      wantsFire &&
      !this.isReloading &&
      this.knifeTimer <= 0 &&
      this.equipTimer <= 0.14 &&
      !this.cookingGrenade
    ) {
      const hasDoubleTap = this.ownedPerks.has('double_tap');
      const spec = WEAPONS[activeWeapon.id];
      const effectiveRpm = getWeaponRpm(activeWeapon) * (hasDoubleTap ? 1.33 : 1.0);
      const shotInterval = 60 / effectiveRpm;

      let shotsThisTick = 0;
      while (this.fireCooldown <= 0 && shotsThisTick < 2) {
        if (activeWeapon.ammoInMag <= 0) {
          if (activeWeapon.reserveAmmo > 0) this.startReload(activeWeapon);
          break;
        }

        activeWeapon.ammoInMag -= 1;
        this.fireCooldown += shotInterval;
        shotsThisTick++;
        this.shotsFired++;

        const effPitch = clamp(this.pitch + this.recoilPitch, -MAX_PITCH, MAX_PITCH);
        const effYaw = this.yaw + this.recoilYaw;
        const cosP = Math.cos(effPitch);
        const sinP = Math.sin(effPitch);
        const sY = Math.sin(effYaw);
        const cY = Math.cos(effYaw);

        const lookX = -sY * cosP;
        const lookY = sinP;
        const lookZ = -cY * cosP;
        const rX = cY;
        const rZ = -sY;
        const uX = sY * sinP;
        const uY = cosP;
        const uZ = cY * sinP;

        const eyeX = this.px;
        const eyeY = this.py + STANDING_EYE;
        const eyeZ = this.pz;

        const isWonderRay = spec.weaponClass === 'wonder_ray';
        const isThundergun = spec.weaponClass === 'wonder_thunder';
        const dmg = getWeaponDamage(activeWeapon);
        const pen = getWeaponPenetration(activeWeapon);
        const splash = getWeaponSplash(activeWeapon);

        if (isThundergun) {
          const cosHalf = Math.cos(0.42);
          let coneHit = false;
          const zs = this.zombies;
          for (let i = 0; i < zs.length; i++) {
            const z = zs[i];
            if (!z.alive) continue;
            const tx = z.x - eyeX;
            const ty = z.y + z.bodyHeight * 0.5 - eyeY;
            const tz = z.z - eyeZ;
            const d = Math.hypot(tx, ty, tz);
            if (d > spec.range + z.bodyRadius) continue;
            if (d > 0.75 && (tx * lookX + ty * lookY + tz * lookZ) / d < cosHalf) continue;
            const falloff = Math.max(0.45, 1 - (d / (spec.range + z.bodyRadius)) * 0.45);
            const hLen = Math.hypot(lookX, lookZ);
            this.applyDamageToZombie(
              z,
              dmg * falloff,
              false,
              false,
              false,
              false,
              hLen > 1e-4 ? lookX / hLen : 0,
              hLen > 1e-4 ? lookZ / hLen : -1,
              (spec.knockbackForce ?? 18) * (0.65 + 0.35 * falloff)
            );
            coneHit = true;
          }
          if (coneHit) this.shotsHit++;
        } else {
          let spread = spec.hipSpread + (spec.adsSpread - spec.hipSpread) * this.adsLerp;
          spread += this.fireSpreadKick * (this.adsLerp > 0.5 ? 0.004 : 0.012);
          const projCount = hasDoubleTap ? spec.pellets * 2 : spec.pellets;
          let anyHit = false;

          for (let p = 0; p < projCount; p++) {
            const shotSpread = spec.pellets === 1 && p === 1 ? spread * 0.55 + 0.003 : spread;
            const ang = this.rand() * Math.PI * 2;
            const rad = Math.sqrt(this.rand()) * shotSpread;
            const sx = Math.cos(ang) * rad;
            const sy = Math.sin(ang) * rad;
            let dx = lookX + rX * sx + uX * sy;
            let dy = lookY + uY * sy;
            let dz = lookZ + rZ * sx + uZ * sy;
            const invLen = 1 / Math.hypot(dx, dy, dz);
            dx *= invLen;
            dy *= invLen;
            dz *= invLen;

            const rayHit = this.raycastBullet(
              eyeX,
              eyeY,
              eyeZ,
              dx,
              dy,
              dz,
              spec.range,
              dmg,
              spec.headshotMultiplier,
              splash && (isWonderRay || activeWeapon.upgraded) ? 1 : pen
            );
            if (rayHit) anyHit = true;

            if (splash && (isWonderRay || activeWeapon.upgraded)) {
              const sHit = this.damageZombiesInRadius(
                this.lastRayHitX,
                this.lastRayHitY,
                this.lastRayHitZ,
                splash.radius,
                splash.damage,
                false,
                true,
                5.5
              );
              if (sHit) anyHit = true;
              const selfDist = Math.hypot(
                this.lastRayHitX - this.px,
                this.lastRayHitY - this.py,
                this.lastRayHitZ - this.pz
              );
              if (selfDist < 2.2) {
                const selfDmg = Math.round((1 - selfDist / 2.2) * 24);
                if (selfDmg > 2) this.applyPlayerHit(selfDmg);
              }
            }
          }
          if (anyHit) this.shotsHit++;
        }

        const adsRecoilMult = 1 - 0.28 * this.adsLerp;
        const rP = spec.recoilPitch * adsRecoilMult;
        const rY = (this.rand() * 2 - 1) * spec.recoilYaw * adsRecoilMult;
        this.recoilPitch = clamp(this.recoilPitch + rP, -0.15, 0.28);
        this.recoilYaw = clamp(this.recoilYaw + rY, -0.14, 0.14);
        this.pitch = clamp(this.pitch + rP * 0.18, -MAX_PITCH, MAX_PITCH);
        this.fireSpreadKick = Math.min(
          1.6,
          this.fireSpreadKick + (spec.weaponClass === 'shotgun' ? 0.85 : 0.35)
        );

        if (spec.fireMode === 'semi' && shotInterval >= dt) break;
      }
    }

    // Reload progress
    if (this.isReloading) {
      this.reloadTimer += dt;
      if (this.reloadTimer >= this.reloadDuration) {
        const magSize = getWeaponMagSize(activeWeapon);
        const needed = Math.max(0, magSize - activeWeapon.ammoInMag);
        const transfer = Math.min(needed, activeWeapon.reserveAmmo);
        activeWeapon.ammoInMag += transfer;
        activeWeapon.reserveAmmo -= transfer;
        this.cancelReload();
      }
    }

    // Knife impact apex
    if (this.knifeTimer > 0) {
      this.knifeTimer = Math.max(0, this.knifeTimer - dt);
      if (!this.knifeImpactTriggered && KNIFE_DURATION - this.knifeTimer >= KNIFE_IMPACT_TIME) {
        this.knifeImpactTriggered = true;
        const cosP = Math.cos(this.pitch);
        const fwdKX = -Math.sin(this.yaw) * cosP;
        const fwdKY = Math.sin(this.pitch);
        const fwdKZ = -Math.cos(this.yaw) * cosP;
        const eyeY = this.py + STANDING_EYE;

        let bestZ: SimZombie | null = null;
        let bestScore = Infinity;
        const zs = this.zombies;
        for (let i = 0; i < zs.length; i++) {
          const z = zs[i];
          if (!z.alive) continue;
          const tx = z.x - this.px;
          const ty = z.y + z.bodyHeight * 0.55 - eyeY;
          const tz = z.z - this.pz;
          const hDist = Math.hypot(tx, tz);
          if (hDist > KNIFE_RANGE + z.bodyRadius || Math.abs(ty) > 1.85) continue;
          const dist = Math.hypot(hDist, ty);
          let dot = 1;
          if (dist > 0.45) {
            dot = (tx * fwdKX + ty * fwdKY + tz * fwdKZ) / dist;
            if (dot < 0.45) continue;
          }
          const score = dist - dot * 0.35;
          if (score < bestScore) {
            bestScore = score;
            bestZ = z;
          }
        }
        if (bestZ) {
          const hLen = Math.hypot(fwdKX, fwdKZ);
          this.applyDamageToZombie(
            bestZ,
            KNIFE_DAMAGE,
            false,
            true,
            false,
            false,
            hLen > 1e-4 ? fwdKX / hLen : 0,
            hLen > 1e-4 ? fwdKZ / hLen : -1,
            3.8
          );
        }
      }
    }

    // Active grenades
    const wp = this.doorCache.walkPacked;
    for (let i = this.activeGrenades.length - 1; i >= 0; i--) {
      const g = this.activeGrenades[i];
      g.fuse -= dt;
      g.vy -= 15.5 * dt;
      const drag = 1 - 0.12 * dt;
      g.vx *= drag;
      g.vy *= drag;
      g.vz *= drag;

      const gr = GRENADE_RADIUS;
      const nx = g.x + g.vx * dt;
      let hitX = false;
      for (let c = 0; c < wp.count; c++) {
        if (g.y + gr <= wp.minY[c] || g.y - gr >= wp.maxY[c]) continue;
        if (g.z + gr <= wp.minZ[c] || g.z - gr >= wp.maxZ[c]) continue;
        if (nx + gr > wp.minX[c] && nx - gr < wp.maxX[c]) {
          g.x = g.vx > 0 ? wp.minX[c] - gr - 0.002 : wp.maxX[c] + gr + 0.002;
          g.vx = -g.vx * 0.46;
          g.vz *= 0.78;
          hitX = true;
          break;
        }
      }
      if (!hitX) g.x = nx;

      const nz = g.z + g.vz * dt;
      let hitZ = false;
      for (let c = 0; c < wp.count; c++) {
        if (g.y + gr <= wp.minY[c] || g.y - gr >= wp.maxY[c]) continue;
        if (g.x + gr <= wp.minX[c] || g.x - gr >= wp.maxX[c]) continue;
        if (nz + gr > wp.minZ[c] && nz - gr < wp.maxZ[c]) {
          g.z = g.vz > 0 ? wp.minZ[c] - gr - 0.002 : wp.maxZ[c] + gr + 0.002;
          g.vz = -g.vz * 0.46;
          g.vx *= 0.78;
          hitZ = true;
          break;
        }
      }
      if (!hitZ) g.z = nz;

      const ny = g.y + g.vy * dt;
      if (ny <= gr) {
        g.y = gr;
        if (Math.abs(g.vy) < 0.9) {
          g.vy = 0;
          const floorDrag = Math.exp(-5.5 * dt);
          g.vx *= floorDrag;
          g.vz *= floorDrag;
        } else {
          g.vy = -g.vy * 0.4;
          g.vx *= 0.72;
          g.vz *= 0.72;
        }
      } else {
        g.y = ny;
      }

      if (g.fuse <= 0) {
        this.activeGrenades[i] = this.activeGrenades[this.activeGrenades.length - 1];
        this.activeGrenades.pop();
        this.damageZombiesInRadius(
          g.x,
          g.y,
          g.z,
          GRENADE_EXPLOSION_RADIUS,
          GRENADE_EXPLOSION_DAMAGE,
          true,
          true,
          9.5
        );
        const distP = Math.hypot(g.x - this.px, g.y - this.py, g.z - this.pz);
        if (distP < GRENADE_EXPLOSION_RADIUS * 0.7) {
          const selfDmg = Math.round((1 - distP / (GRENADE_EXPLOSION_RADIUS * 0.7)) * 45);
          if (selfDmg > 0) this.applyPlayerHit(selfDmg);
        }
      }
    }
  }

  private stepInteractablesAndMachines(wantsInteract: boolean, dt: number): void {
    // Mystery Box state machine
    if (this.boxState === 'rolling') {
      this.boxTimer -= dt;
      if (this.boxTimer <= 0) {
        if (this.boxWillBeTeddy) {
          this.boxState = 'teddy';
          this.boxTimer = MYSTERY_BOX_TEDDY_DURATION;
          this.points += MYSTERY_BOX_COST;
        } else {
          this.boxState = 'ready';
          this.boxTimer = MYSTERY_BOX_CLAIM_DURATION;
        }
      }
    } else if (this.boxState === 'ready') {
      this.boxTimer -= dt;
      if (this.boxTimer <= 0) {
        this.boxState = 'idle';
        this.boxTimer = 0;
        this.boxRolledWeapon = null;
      }
    } else if (this.boxState === 'teddy') {
      this.boxTimer -= dt;
      if (this.boxTimer <= 0) {
        this.boxState = 'relocating';
        this.boxTimer = MYSTERY_BOX_RELOCATE_DURATION;
      }
    } else if (this.boxState === 'relocating') {
      this.boxTimer -= dt;
      if (this.boxTimer <= 0) {
        const pads = MAP_DATA.mysteryBoxPads;
        let pick = 0;
        let unlockedCount = 0;
        for (let i = 0; i < pads.length; i++) {
          if (i !== this.boxActivePad && this.doorCache.unlockedZones.has(pads[i].zone)) {
            unlockedCount++;
          }
        }
        let target = Math.floor(this.rand() * Math.max(1, unlockedCount > 0 ? unlockedCount : pads.length - 1));
        for (let i = 0; i < pads.length; i++) {
          if (i === this.boxActivePad) continue;
          if (unlockedCount > 0 && !this.doorCache.unlockedZones.has(pads[i].zone)) continue;
          if (target === 0) {
            pick = i;
            break;
          }
          target--;
        }
        this.boxActivePad = pick;
        this.boxRollingPad = pick;
        this.boxUsesAtPad = 0;
        this.boxState = 'idle';
        this.boxTimer = 0;
        this.boxWillBeTeddy = false;
      }
    }

    // Pack-a-Punch state machine
    if (this.papState === 'upgrading') {
      this.papTimer -= dt;
      if (this.papTimer <= 0) {
        this.papState = 'ready';
        this.papTimer = PAP_CLAIM_DURATION;
      }
    } else if (this.papState === 'ready') {
      this.papTimer -= dt;
      if (this.papTimer <= 0) {
        this.papState = 'idle';
        this.papTimer = 0;
        this.papWeapon = null;
      }
    }

    this.interactPulseTimer = Math.max(0, this.interactPulseTimer - dt);
    const interactPressed =
      (wantsInteract && !this.prevInteract) || (wantsInteract && this.interactPulseTimer <= 0);
    this.prevInteract = wantsInteract;

    for (let i = 0; i < this.barriers.length; i++) {
      if (
        this.bestCandKind !== CAND_BARRIER ||
        this.bestCandIdx !== i ||
        !wantsInteract
      ) {
        if (this.barriers[i].repairProgress > 0) {
          this.barriers[i].repairProgress = Math.max(0, this.barriers[i].repairProgress - dt * 3.5);
        }
      }
    }

    if (this.bestCandKind === CAND_NONE || this.isDowned) return;

    if (this.bestCandKind === CAND_BARRIER) {
      if (wantsInteract) {
        const b = this.barriers[this.bestCandIdx];
        if (b.planks < b.maxPlanks) {
          const dur = this.ownedPerks.has('speed_cola')
            ? BARRIER_REPAIR_TIME_SPEED_COLA
            : BARRIER_REPAIR_TIME_BASE;
          b.repairProgress += dt / dur;
          if (b.repairProgress >= 1.0) {
            b.repairProgress = 0;
            b.planks = Math.min(b.maxPlanks, b.planks + 1);
            this.barriersRepaired++;
            if (this.barrierRepairPointsThisRound < BARRIER_REPAIR_POINTS_CAP) {
              this.barrierRepairPointsThisRound += 10;
              this.awardPoints(10);
            }
          }
        }
      }
      return;
    }

    if (!interactPressed || !this.bestCandAfford) return;
    this.interactPulseTimer = 0.5;

    switch (this.bestCandKind) {
      case CAND_DOOR: {
        const d: DoorDef = MAP_DATA.doors[this.bestCandIdx];
        if ((this.doorMask & (1 << this.bestCandIdx)) === 0 && this.points >= d.cost) {
          this.points -= d.cost;
          this.doorMask |= 1 << this.bestCandIdx;
          this.doorCache = getDoorStateEntry(this.doorMask);
          this.doorsOpened++;
        }
        break;
      }
      case CAND_WALLBUY: {
        const wb = MAP_DATA.wallBuys[this.bestCandIdx];
        const owned = this.findOwnedWeapon(wb.weaponId);
        if (!owned) {
          if (this.points >= wb.cost) {
            this.points -= wb.cost;
            this.giveWeapon(createWeaponInstance(wb.weaponId, false));
          }
        } else {
          const ammoCost = owned.upgraded ? 4500 : Math.floor(wb.cost / 2);
          if (this.points >= ammoCost) {
            this.points -= ammoCost;
            owned.reserveAmmo = getWeaponMaxReserve(owned);
            owned.ammoInMag = getWeaponMagSize(owned);
          }
        }
        break;
      }
      case CAND_PERK: {
        const pm = MAP_DATA.perkMachines[this.bestCandIdx];
        const perk = PERKS[pm.id];
        if (
          !this.ownedPerks.has(pm.id) &&
          (!perk.requiresPower || this.powerOn) &&
          this.points >= perk.cost
        ) {
          this.points -= perk.cost;
          this.ownedPerks.add(pm.id);
          this.uniquePerksAcquired.add(pm.id);
          if (pm.id === 'juggernog') {
            this.maxHp = 250;
            this.hp = Math.min(250, this.hp + 150);
          } else if (pm.id === 'stamin_up') {
            this.maxStamina = 200;
            this.stamina = 200;
          }
        }
        break;
      }
      case CAND_POWER: {
        this.powerOn = true;
        break;
      }
      case CAND_ARMOR_BENCH: {
        if (this.points >= 1000) {
          if (this.armor < this.maxArmor) {
            this.points -= 1000;
            this.armor = this.maxArmor;
          } else if (this.monkeyBombs < this.maxMonkeyBombs) {
            this.points -= 1000;
            this.monkeyBombs = this.maxMonkeyBombs;
          }
        }
        break;
      }
      case CAND_AMMO_CACHE: {
        const aw = this.weapons[this.activeWeaponIndex];
        if (aw) {
          const cost = getAmmoCacheCost(aw);
          if (this.points >= cost) {
            this.points -= cost;
            aw.reserveAmmo = getWeaponMaxReserve(aw);
            aw.ammoInMag = getWeaponMagSize(aw);
          }
        }
        break;
      }
      case CAND_MYSTERY_ROLL: {
        if (this.boxState === 'idle') {
          const isFS = this.fireSaleTimer > 0;
          const cost = isFS ? FIRE_SALE_BOX_COST : MYSTERY_BOX_COST;
          if (this.points >= cost) {
            this.points -= cost;
            this.boxRollingPad = this.bestCandIdx;
            this.boxState = 'rolling';
            this.boxTimer = MYSTERY_BOX_ROLL_DURATION;
            this.boxRolledWeapon = null;
            const canReloc =
              !isFS &&
              this.bestCandIdx === this.boxActivePad &&
              MAP_DATA.mysteryBoxPads.length > 1;
            let teddy = false;
            if (canReloc && this.boxUsesAtPad >= 4) {
              const chances = [0.25, 0.45, 0.75, 1.0];
              teddy = this.rand() < chances[Math.min(3, this.boxUsesAtPad - 4)];
            }
            this.boxWillBeTeddy = teddy;
            if (!teddy) {
              let totalW = 0;
              let availCount = 0;
              for (let k = 0; k < MYSTERY_BOX_POOL.length; k++) {
                const wid = MYSTERY_BOX_POOL[k];
                if (!this.findOwnedWeapon(wid)) {
                  totalW += Math.max(1, WEAPONS[wid].boxWeight);
                  availCount++;
                }
              }
              const useAll = availCount === 0;
              if (useAll) {
                for (let k = 0; k < MYSTERY_BOX_POOL.length; k++) {
                  totalW += Math.max(1, WEAPONS[MYSTERY_BOX_POOL[k]].boxWeight);
                }
              }
              let roll = this.rand() * totalW;
              let picked = MYSTERY_BOX_POOL[0];
              for (let k = 0; k < MYSTERY_BOX_POOL.length; k++) {
                const wid = MYSTERY_BOX_POOL[k];
                if (!useAll && this.findOwnedWeapon(wid)) continue;
                roll -= Math.max(1, WEAPONS[wid].boxWeight);
                if (roll <= 0) {
                  picked = wid;
                  break;
                }
              }
              this.boxRolledWeapon = picked;
              if (!isFS && this.bestCandIdx === this.boxActivePad) {
                this.boxUsesAtPad++;
              }
            }
          }
        }
        break;
      }
      case CAND_MYSTERY_CLAIM: {
        if (this.boxState === 'ready' && this.boxRolledWeapon) {
          this.giveWeapon(createWeaponInstance(this.boxRolledWeapon, false));
          this.boxState = 'idle';
          this.boxTimer = 0;
          this.boxRolledWeapon = null;
        }
        break;
      }
      case CAND_PAP_UPGRADE: {
        if (this.powerOn && this.papState === 'idle') {
          const aw = this.weapons[this.activeWeaponIndex];
          if (aw && !aw.upgraded && this.points >= MAP_DATA.packAPunch.cost) {
            this.points -= MAP_DATA.packAPunch.cost;
            this.papWeapon = createWeaponInstance(aw.id, true);
            this.papState = 'upgrading';
            this.papTimer = PAP_UPGRADE_DURATION;
            this.weapons.splice(this.activeWeaponIndex, 1);
            if (this.weapons.length === 0) {
              this.weapons.push(createWeaponInstance('m1911', false));
            }
            this.activeWeaponIndex = Math.min(this.activeWeaponIndex, this.weapons.length - 1);
            this.cancelReload();
          }
        }
        break;
      }
      case CAND_PAP_CLAIM: {
        if (this.papState === 'ready' && this.papWeapon) {
          this.giveWeapon(this.papWeapon);
          this.packAPunches++;
          this.papState = 'idle';
          this.papTimer = 0;
          this.papWeapon = null;
        }
        break;
      }
    }
  }

  private stepZombiesAndPowerUps(dt: number): void {
    if (this.roundActive && this.zombiesToSpawn > 0) {
      const cap = this.isHellhoundRound ? MAX_ACTIVE_HELLHOUNDS : MAX_ACTIVE_ZOMBIES;
      if (this.getAliveZombieCount() < cap) {
        this.spawnTimer -= dt;
        if (this.spawnTimer <= 0) {
          this.spawnNextZombie();
          this.zombiesToSpawn--;
          this.spawnTimer = this.computeSpawnInterval();
        }
      }
    }

    const navGrid = this.doorCache.navGrid;
    const wp = this.doorCache.walkPacked;
    const zs = this.zombies;
    const px = this.px;
    const pz = this.pz;
    const downed = this.isDowned;

    for (let i = zs.length - 1; i >= 0; i--) {
      const z = zs[i];
      if (!z.alive) {
        zs[i] = zs[zs.length - 1];
        zs.pop();
        continue;
      }

      if (z.attackTimer > 0) z.attackTimer = Math.max(0, z.attackTimer - dt);
      if (z.stunTimer > 0) z.stunTimer = Math.max(0, z.stunTimer - dt);

      if (
        (z.state === 'chasing' || z.state === 'attacking') &&
        (Math.abs(z.vx) > 0.02 || Math.abs(z.vz) > 0.02)
      ) {
        z.x += z.vx * dt;
        z.z += z.vz * dt;
        const drag = Math.exp(-6.5 * dt);
        z.vx *= drag;
        z.vz *= drag;
        this.resolveZombieWalls(z, wp);
      }

      switch (z.state) {
        case 'spawning': {
          z.spawnTimer -= dt;
          if (z.spawnTimer <= 0) {
            z.state = 'chasing';
            z.pathRepathTimer = 0;
          }
          break;
        }

        case 'approaching_barrier': {
          const b = this.barriers[z.barrierIdx];
          if (!b) {
            z.state = 'chasing';
            z.pathRepathTimer = 0;
            break;
          }
          const tx = b.def.approachPos.x;
          const tz = b.def.approachPos.z;
          const dx = tx - z.x;
          const dz = tz - z.z;
          const d = Math.hypot(dx, dz);
          if (d <= 0.32) {
            z.x = tx;
            z.z = tz;
            z.rotationY = Math.atan2(b.def.normalX, b.def.normalZ);
            if (b.planks > 0) {
              z.state = 'tearing_barrier';
              z.tearTimer = 0.65;
            } else {
              z.state = 'vaulting_barrier';
              z.vaultProgress = 0;
            }
          } else {
            const step = Math.min(d, z.speed * dt);
            z.x += (dx / d) * step;
            z.z += (dz / d) * step;
            z.rotationY = Math.atan2(dx, dz);
          }
          break;
        }

        case 'tearing_barrier': {
          const b = this.barriers[z.barrierIdx];
          if (!b) {
            z.state = 'chasing';
            break;
          }
          if (b.planks <= 0) {
            z.state = 'vaulting_barrier';
            z.vaultProgress = 0;
            break;
          }
          if (z.stunTimer <= 0) z.tearTimer -= dt;
          if (z.tearTimer <= 0) {
            b.planks = Math.max(0, b.planks - 1);
            z.tearTimer = 1.3;
            if (b.planks <= 0) {
              z.state = 'vaulting_barrier';
              z.vaultProgress = 0;
            }
          }
          break;
        }

        case 'vaulting_barrier': {
          const b = this.barriers[z.barrierIdx];
          if (!b) {
            z.y = 0;
            z.state = 'chasing';
            break;
          }
          if (z.vaultProgress < 0.12 && b.planks > 0) {
            z.y = 0;
            z.state = 'tearing_barrier';
            z.tearTimer = 0.85;
            break;
          }
          const dur = z.kind === 'brute' ? 1.25 : z.kind === 'crawler' ? 1.45 : 0.92;
          z.vaultProgress += dt / dur;
          const t = z.vaultProgress > 1 ? 1 : z.vaultProgress;
          z.x = b.def.approachPos.x + (b.def.insidePos.x - b.def.approachPos.x) * t;
          z.z = b.def.approachPos.z + (b.def.insidePos.z - b.def.approachPos.z) * t;
          z.y = Math.sin(t * Math.PI) * (z.kind === 'crawler' ? 0.72 : 0.85);
          if (t >= 1) {
            z.x = b.def.insidePos.x;
            z.y = 0;
            z.z = b.def.insidePos.z;
            z.zone = b.def.zone;
            z.state = 'chasing';
            z.pathRepathTimer = 0;
            z.lastStuckX = z.x;
            z.lastStuckZ = z.z;
            z.stuckTimer = 0;
          }
          break;
        }

        case 'chasing': {
          const dxP = px - z.x;
          const dzP = pz - z.z;
          const distPSq = dxP * dxP + dzP * dzP;
          const distP = Math.sqrt(distPSq);

          if (!downed && z.stunTimer <= 0 && z.attackTimer <= 0 && distP <= z.attackRange) {
            z.state = 'attacking';
            z.attackElapsed = 0;
            z.attackHasStruck = false;
            break;
          }

          let goalX = px;
          let goalZ = pz;
          let speedMult = 1.0;
          if (downed) {
            const orbitDist = 3.6 + (z.id % 3) * 0.55;
            const snapped = navGrid.nearestWalkable(
              px + Math.cos(z.downedOrbitAngle) * orbitDist,
              pz + Math.sin(z.downedOrbitAngle) * orbitDist
            );
            goalX = snapped.x;
            goalZ = snapped.z;
            speedMult = 0.55;
          }

          z.pathRepathTimer -= dt;
          if (z.pathRepathTimer <= 0) {
            z.pathRepathTimer = 0.5 + this.rand() * 0.25;
            const newPath = navGrid.findPath(z.x, z.z, goalX, goalZ);
            if (newPath.length > 0) {
              z.path = newPath;
            } else {
              const nearest = navGrid.nearestWalkable(goalX, goalZ);
              z.path = [{ x: nearest.x, z: nearest.z }];
            }
          }

          while (z.path.length > 1) {
            const wpt = z.path[0];
            const wx = wpt.x - z.x;
            const wz = wpt.z - z.z;
            if (wx * wx + wz * wz < 0.3025) {
              z.path.shift();
            } else {
              break;
            }
          }

          let steerX = goalX;
          let steerZ = goalZ;
          if (z.path.length > 0) {
            if (!downed && distP < 2.2 && z.path.length === 1) {
              steerX = px;
              steerZ = pz;
            } else {
              steerX = z.path[0].x;
              steerZ = z.path[0].z;
            }
          }

          let dirX = steerX - z.x;
          let dirZ = steerZ - z.z;
          const steerDSq = dirX * dirX + dirZ * dirZ;
          if (steerDSq > 0.0064) {
            const invSD = 1 / Math.sqrt(steerDSq);
            dirX *= invSD;
            dirZ *= invSD;
          } else {
            dirX = 0;
            dirZ = 0;
          }

          let sepX = 0;
          let sepZ = 0;
          for (let j = 0; j < zs.length; j++) {
            const o = zs[j];
            if (o === z || !o.alive) continue;
            if (o.state !== 'chasing' && o.state !== 'attacking') continue;
            const ox = z.x - o.x;
            const oz = z.z - o.z;
            const minSep = z.bodyRadius + o.bodyRadius + 0.22;
            const dSq = ox * ox + oz * oz;
            if (dSq > 1e-6 && dSq < minSep * minSep) {
              const d = Math.sqrt(dSq);
              const push = (minSep - d) / (minSep * d);
              sepX += ox * push;
              sepZ += oz * push;
            }
          }
          const sepMagSq = sepX * sepX + sepZ * sepZ;
          if (sepMagSq > 1.44) {
            const invSep = 1.2 / Math.sqrt(sepMagSq);
            sepX *= invSep;
            sepZ *= invSep;
          }

          const moveSpeed = z.speed * (z.stunTimer > 0 ? 0.25 : speedMult);
          const sepScale = Math.min(2.2, z.speed * 0.7);
          let moveX = dirX * moveSpeed + sepX * sepScale;
          let moveZ = dirZ * moveSpeed + sepZ * sepScale;
          const totSpdSq = moveX * moveX + moveZ * moveZ;
          const maxAllow = moveSpeed * 1.15;
          if (totSpdSq > maxAllow * maxAllow) {
            const inv = maxAllow / Math.sqrt(totSpdSq);
            moveX *= inv;
            moveZ *= inv;
          }

          z.x += moveX * dt;
          z.z += moveZ * dt;
          z.y = 0;
          this.resolveZombieWalls(z, wp);

          if (distP < 3.0 && !downed) {
            z.rotationY += wrapAngleDelta(Math.atan2(dxP, dzP), z.rotationY) * Math.min(1, dt * 8);
          } else if (totSpdSq > 0.0225) {
            z.rotationY +=
              wrapAngleDelta(Math.atan2(moveX, moveZ), z.rotationY) * Math.min(1, dt * 8);
          }

          z.stuckTimer += dt;
          if (z.stuckTimer >= 1.5) {
            const smx = z.x - z.lastStuckX;
            const smz = z.z - z.lastStuckZ;
            z.lastStuckX = z.x;
            z.lastStuckZ = z.z;
            z.stuckTimer = 0;
            if (smx * smx + smz * smz < 0.0625 && distP > z.attackRange + 0.5 && !downed) {
              const safe = navGrid.nearestWalkable(z.x, z.z);
              z.x += (safe.x - z.x) * 0.35;
              z.z += (safe.z - z.z) * 0.35;
              z.pathRepathTimer = 0;
            }
          }
          break;
        }

        case 'attacking': {
          if (downed) {
            z.state = 'chasing';
            break;
          }
          const dx = px - z.x;
          const dz = pz - z.z;
          const distSq = dx * dx + dz * dz;
          const dist = Math.sqrt(distSq);
          if (dist > 1e-4) {
            z.rotationY += wrapAngleDelta(Math.atan2(dx, dz), z.rotationY) * Math.min(1, dt * 11);
          }
          if (!z.attackHasStruck && dist > 0.85) {
            const lunge = z.kind === 'hellhound' ? z.speed * 0.72 : z.speed * 0.32;
            z.x += (dx / dist) * lunge * dt;
            z.z += (dz / dist) * lunge * dt;
            this.resolveZombieWalls(z, wp);
          }
          z.attackElapsed += dt;
          if (!z.attackHasStruck && z.attackElapsed >= z.attackWindup) {
            z.attackHasStruck = true;
            const sdx = px - z.x;
            const sdz = pz - z.z;
            const reach = z.attackRange + 0.55;
            if (sdx * sdx + sdz * sdz <= reach * reach) {
              this.applyPlayerHit(z.attackDamage);
            }
          }
          if (z.attackElapsed >= z.attackDuration) {
            z.attackTimer = z.attackCooldown;
            z.state = 'chasing';
          }
          break;
        }

        default:
          break;
      }
    }

    // Round progression
    if (this.roundActive && this.zombiesToSpawn === 0 && this.getAliveZombieCount() === 0) {
      this.roundActive = false;
      this.betweenRoundTimer = BETWEEN_ROUND_DURATION;
    } else if (!this.roundActive && this.betweenRoundTimer > 0) {
      this.betweenRoundTimer = Math.max(0, this.betweenRoundTimer - dt);
      if (this.betweenRoundTimer === 0) {
        this.beginRound(this.round + 1);
      }
    }

    // Power-ups
    this.timeSinceLastDrop += dt;
    if (this.instaKillTimer > 0) this.instaKillTimer = Math.max(0, this.instaKillTimer - dt);
    if (this.doublePointsTimer > 0) this.doublePointsTimer = Math.max(0, this.doublePointsTimer - dt);
    if (this.fireSaleTimer > 0) this.fireSaleTimer = Math.max(0, this.fireSaleTimer - dt);

    for (let i = this.powerUps.length - 1; i >= 0; i--) {
      const drop = this.powerUps[i];
      drop.remainingTime -= dt;
      if (drop.remainingTime <= 0) {
        this.powerUps[i] = this.powerUps[this.powerUps.length - 1];
        this.powerUps.pop();
        continue;
      }
      const dx = px - drop.x;
      const dz = pz - drop.z;
      if (dx * dx + dz * dz <= PICKUP_RADIUS * PICKUP_RADIUS) {
        const type = drop.type;
        this.powerUps[i] = this.powerUps[this.powerUps.length - 1];
        this.powerUps.pop();
        this.powerUpsCollected++;

        switch (type) {
          case 'max_ammo':
            for (let w = 0; w < this.weapons.length; w++) {
              this.weapons[w].ammoInMag = getWeaponMagSize(this.weapons[w]);
              this.weapons[w].reserveAmmo = getWeaponMaxReserve(this.weapons[w]);
            }
            this.grenades = this.maxGrenades;
            this.cancelReload();
            break;
          case 'insta_kill':
            this.instaKillTimer = TIMED_POWERUP_DURATION;
            break;
          case 'double_points':
            this.doublePointsTimer = TIMED_POWERUP_DURATION;
            break;
          case 'nuke': {
            let nukeKills = 0;
            for (let k = 0; k < zs.length; k++) {
              if (zs[k].alive) {
                zs[k].alive = false;
                zs[k].hp = 0;
                zs[k].state = 'dying';
                nukeKills++;
              }
            }
            this.kills += nukeKills;
            if (this.zombiesToSpawn > 0 && this.spawnTimer < 3.0) this.spawnTimer = 3.0;
            this.awardPoints(400);
            break;
          }
          case 'carpenter':
            for (let b = 0; b < this.barriers.length; b++) {
              this.barriers[b].planks = this.barriers[b].maxPlanks;
            }
            this.awardPoints(200);
            break;
          case 'fire_sale':
            this.fireSaleTimer = TIMED_POWERUP_DURATION;
            break;
        }
      }
    }
  }

  run(net: NeuralNet, config?: SimConfig): ShapingTelemetry {
    const maxSeconds = config?.maxSeconds ?? 220;
    const maxRounds = config?.maxRounds ?? 20;
    const seed = config?.seed ?? 1337;
    const dt = config?.dt ?? AI_DECISION_DT;

    this.reset(seed);
    net.resetMemory();

    const maxTicks = Math.ceil(maxSeconds / dt);
    const snap = this.snap;
    const zPool = this.snapZombiePool;
    const pPool = this.snapPowerUpPool;

    for (let tick = 0; tick < maxTicks; tick++) {
      if (this.gameOver || this.round > maxRounds) break;

      this.survivalSeconds += dt;
      this.currentZone = getZoneAt(this.px, this.pz);

      // Update exact stuck detector matching GameEngine.ts & env_cuda.py
      if (tick > 0) {
        const disp = Math.hypot(this.px - this.prevTickPx, this.pz - this.prevTickPz);
        if (this.prevCmdMag > 0.25 && disp / dt < 0.8) {
          this.stuckLevel = Math.min(1.0, this.stuckLevel + dt * 1.2);
        } else {
          this.stuckLevel = Math.max(0.0, this.stuckLevel - dt * 2.5);
        }
      }
      this.prevTickPx = this.px;
      this.prevTickPz = this.pz;

      // 1. Update prompt & fill zero-GC SensorWorldSnapshot
      this.updateBestInteractable();
      this.populateUnbiasedWorldSensors();

      let zCount = 0;
      const zs = this.zombies;
      for (let i = 0; i < zs.length; i++) {
        const z = zs[i];
        if (!z.alive || zCount >= zPool.length) continue;
        const dst = zPool[zCount];
        dst.x = z.x;
        dst.y = z.y;
        dst.z = z.z;
        // Approximate zombie horizontal chasing velocity toward player + knockback
        const zdx = this.px - z.x;
        const zdz = this.pz - z.z;
        const zd = Math.hypot(zdx, zdz);
        if (z.state === 'chasing' && zd > 0.1) {
          dst.vx = (zdx / zd) * z.speed + z.vx;
          dst.vz = (zdz / zd) * z.speed + z.vz;
        } else {
          dst.vx = z.vx;
          dst.vz = z.vz;
        }
        dst.speed = z.speed;
        dst.headY =
          z.kind === 'hellhound'
            ? z.y + 0.72
            : z.kind === 'crawler'
              ? z.y + 0.44
              : z.kind === 'brute'
                ? z.y + 2.08
                : z.y + 1.64;
        dst.bodyRadius = z.bodyRadius;
        dst.alive = true;
        dst.isCrawler = z.kind === 'crawler';
        dst.isHellhound = z.kind === 'hellhound';
        this.snapZombies[zCount] = dst;
        zCount++;
      }
      this.snapZombies.length = zCount;

      let pCount = 0;
      for (let i = 0; i < this.powerUps.length && pCount < pPool.length; i++) {
        const dst = pPool[pCount];
        dst.x = this.powerUps[i].x;
        dst.z = this.powerUps[i].z;
        dst.type = this.powerUps[i].type;
        this.snapPowerUps[pCount] = dst;
        pCount++;
      }
      this.snapPowerUps.length = pCount;

      const curW = this.weapons[this.activeWeaponIndex] ?? this.weapons[0];
      const curPapTier = getWeaponPapTier(curW);
      let altHasAmmo = false;
      let altId: WeaponId | undefined;
      let altPap = 0;
      let bestAltPwr = -1;
      for (let i = 0; i < this.weapons.length; i++) {
        const w = this.weapons[i];
        if (i !== this.activeWeaponIndex && w.ammoInMag + w.reserveAmmo > 0) {
          altHasAmmo = true;
          const t = getWeaponPapTier(w);
          const pwr = getWeaponPower(w.id, t);
          if (pwr > bestAltPwr) {
            bestAltPwr = pwr;
            altId = w.id;
            altPap = t;
          }
        }
      }
      snap.playerX = this.px;
      snap.playerY = this.py;
      snap.playerZ = this.pz;
      snap.playerVx = this.pvx;
      snap.playerVz = this.pvz;
      snap.playerYaw = this.yaw;
      snap.playerPitch = this.pitch;
      snap.stuckLevel = this.stuckLevel;
      snap.doorMask = this.doorMask;
      snap.hp = this.hp;
      snap.maxHp = this.maxHp;
      snap.armor = this.armor;
      snap.maxArmor = this.maxArmor;
      snap.hitGraceActive = this.hitGraceTimer > 0;
      snap.stamina = this.stamina;
      snap.maxStamina = this.maxStamina;
      snap.points = this.points;
      snap.magAmmo = curW.ammoInMag;
      snap.magSize = getWeaponMagSize(curW);
      snap.reserveAmmo = curW.reserveAmmo;
      snap.maxReserve = getWeaponMaxReserve(curW);
      snap.isReloading = this.isReloading;
      snap.grenades = this.grenades;
      snap.maxGrenades = this.maxGrenades;
      snap.monkeyBombs = this.monkeyBombs;
      snap.maxMonkeyBombs = this.maxMonkeyBombs;
      snap.isSliding = this.isSliding;
      snap.isCrouching = this.isCrouching;
      snap.isGrounded = this.isGrounded;
      snap.slideReady = this.slideCooldown <= 0 && this.stamina >= SLIDE_STAMINA_COST;
      snap.hasJuggernog = this.ownedPerks.has('juggernog');
      snap.hasPhdSlider = this.ownedPerks.has('phd_slider');
      snap.powerOn = this.powerOn;
      snap.round = this.round;
      snap.bossActive = false;
      snap.monkeyActive = this.monkeyActiveTimer > 0;
      snap.claimReady = this.papState === 'ready' || this.boxState === 'ready';
      snap.activeWeaponId = curW.id;
      snap.activeWeaponUpgraded = curW.upgraded;
      snap.activeWeaponPapTier = curPapTier;
      snap.altWeaponHasAmmo = altHasAmmo;
      snap.altWeaponId = altId;
      snap.altWeaponPapTier = altPap;
      snap.unlockedZones = this.doorCache.unlockedZones;

      // 2. PURE NEURAL DECISION (neutralize absent Bank 7-8 squad sensors in solo sim)
      extractSensors(snap, this.doorCache.walkColliders, this.sensorBuf);
      net.neutralizeSquadSensors(this.sensorBuf);
      const nnOut = net.forward(this.sensorBuf);
      const control = decodeOutputsToControl(nnOut);
      this.prevCmdMag = Math.hypot(control.moveForward, control.moveStrafe);

      // Accumulate telemetry directly from extracted sensors
      if (!this.isDowned) {
        if (this.snapZombies.length > 0) {
          this.threatTicks++;
          this.aimAlignSum += this.sensorBuf[68]; // HeadAlign (0..1)
          const cosToZ = this.sensorBuf[22]; // Near Z Fwd (-1..1)
          if (cosToZ > 0) this.threatFacingSum += cosToZ;
        }
      }

      // 3. Apply camera turn & vestibular horizon-stabilized pitch + recoil decay
      this.yaw = wrapAngle(this.yaw + control.turnYawRate * dt);
      this.pitch = clamp(
        this.pitch + (control.aimPitchRate - this.pitch * AI_PITCH_DAMPING) * dt,
        -0.85,
        0.65
      );
      const recoilDecay = Math.exp(-13.0 * dt);
      this.recoilPitch *= recoilDecay;
      this.recoilYaw *= recoilDecay;

      // 4. Health regen & Quick Revive self-revive
      this.damageCooldown += dt;
      if (this.isDowned) {
        this.reviveTimer += dt;
        if (this.reviveTimer >= REVIVE_DURATION) {
          this.isDowned = false;
          this.reviveTimer = 0;
          this.hp = this.maxHp;
          this.damageCooldown = 99;
          for (let i = 0; i < zs.length; i++) {
            const z = zs[i];
            if (!z.alive) continue;
            const dx = z.x - this.px;
            const dz = z.z - this.pz;
            const d = Math.hypot(dx, dz);
            if (d <= 7.5 + z.bodyRadius) {
              const sc = Math.max(0.2, 1 - d / (7.5 + z.bodyRadius));
              const mult = z.kind === 'brute' ? 0.45 : 1.0;
              const nx = d > 1e-4 ? dx / d : 1;
              const nz = d > 1e-4 ? dz / d : 0;
              z.vx += nx * 16 * sc * mult;
              z.vz += nz * 16 * sc * mult;
              if (z.stunTimer < 0.28) z.stunTimer = 0.28;
            }
          }
        }
      } else if (this.hp > 0 && this.hp < this.maxHp && this.damageCooldown >= HEALTH_REGEN_DELAY) {
        this.hp = Math.min(this.maxHp, this.hp + this.maxHp * 0.48 * dt);
      }

      // 5. Step physics, weapons, monkey bombs, interactables, zombies & power-ups
      if (control.monkeyBomb && !this.prevMonkey && !this.isDowned && this.monkeyBombs > 0 && this.monkeyActiveTimer <= 0) {
        this.monkeyBombs--;
        this.monkeyActiveTimer = 5.5;
        this.monkeyX = this.px - Math.sin(this.yaw) * 4.5;
        this.monkeyZ = this.pz - Math.cos(this.yaw) * 4.5;
      }
      this.prevMonkey = control.monkeyBomb;
      if (this.monkeyActiveTimer > 0) {
        this.monkeyActiveTimer -= dt;
        if (this.monkeyActiveTimer <= 0) {
          this.monkeyActiveTimer = 0;
          for (let i = 0; i < zs.length; i++) {
            const z = zs[i];
            if (!z.alive) continue;
            const dx = z.x - this.monkeyX;
            const dz = z.z - this.monkeyZ;
            const d = Math.hypot(dx, dz);
            if (d <= 7.0) {
              const nx = d > 1e-4 ? dx / d : 1;
              const nz = d > 1e-4 ? dz / d : 0;
              this.applyDamageToZombie(z, 3500, false, false, true, true, nx, nz, 14.0);
            }
          }
        }
      }
      this.stepPlayerMovement(
        clamp(control.moveForward, -1, 1),
        clamp(control.moveStrafe, -1, 1),
        control.sprint,
        control.ads,
        control.jump,
        control.crouchSlide,
        dt
      );
      this.stepWeaponsAndGrenades(
        control.fire,
        control.reload,
        control.knife,
        control.grenade,
        control.switchWeapon,
        dt
      );
      this.stepInteractablesAndMachines(control.interact, dt);
      this.stepZombiesAndPowerUps(dt);
    }

    const metrics: AgentRunMetrics = {
      roundReached: this.round,
      kills: this.kills,
      headshots: this.headshots,
      headshotRate: this.kills > 0 ? this.headshots / this.kills : 0,
      meleeKills: this.meleeKills,
      shotsFired: this.shotsFired,
      shotsHit: this.shotsHit,
      accuracy: this.shotsFired > 0 ? this.shotsHit / this.shotsFired : 0,
      totalPoints: this.totalPointsEarned,
      doorsOpened: this.doorsOpened,
      powerActivated: this.powerOn,
      perksBought: this.uniquePerksAcquired.size,
      weaponsBought: this.weaponsBought,
      packAPunches: this.packAPunches,
      barriersRepaired: this.barriersRepaired,
      grenadeKills: this.grenadeKills,
      powerUpsCollected: this.powerUpsCollected,
      survivalSeconds: this.survivalSeconds,
      kitingScore:
        this.kiteOpportunityTicks > 0 ? this.kiteGoodTicks / this.kiteOpportunityTicks : 0,
      navigationScore: this.navMoveTicks > 0 ? this.navCleanTicks / this.navMoveTicks : 0,
      safeReloadScore: this.totalReloads > 0 ? this.safeReloads / this.totalReloads : 0,
      fitness: 0,
    };
    metrics.fitness = computeFitness(metrics);

    return {
      metrics,
      avgAimAlign: this.threatTicks > 0 ? this.aimAlignSum / this.threatTicks : 0,
      avgThreatFacing: this.threatTicks > 0 ? this.threatFacingSum / this.threatTicks : 0,
      avgObjApproach: this.objApproachTicks > 0 ? this.objApproachSum / this.objApproachTicks : 0,
      totalDamageDealt: this.totalDamageDealt,
    };
  }
}

const SHARED_RUNNER = new HeadlessSimRunner();

export function evaluateBrainDetailed(net: NeuralNet, config?: SimConfig): ShapingTelemetry {
  return SHARED_RUNNER.run(net, config);
}

export function evaluateBrain(net: NeuralNet, config?: SimConfig): AgentRunMetrics {
  return SHARED_RUNNER.run(net, config).metrics;
}
