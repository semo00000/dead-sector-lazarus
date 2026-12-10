import type { AABB, PowerUpType, WeaponId } from '../types';
import { routeToTarget, type RoutedWaypointResult } from './bunkerNavGraph';
import {
  NN_INPUT_SIZE,
  type AIControlOutput,
  type DiscoveredTacticId,
  type SensorWorldSnapshot,
} from './types';

// Player eye offset matching PlayerController.ts STANDING_EYE (1.65m above feet Y)
export const PLAYER_EYE_OFFSET = 1.65;

// Sensor normalization ranges (meters / counts / m/s)
const LIDAR_MAX_RANGE = 14.0;
const NEAR_ZOMBIE_MAX_RANGE = 24.0;
const HEAD_ALIGN_MAX_RANGE = 22.0;
const THREAT_REPULSION_MAX_RANGE = 14.0;
const CLOSE_ZOMBIE_RADIUS_SQ = 4.0 * 4.0;
const MID_ZOMBIE_RADIUS_SQ = 9.0 * 9.0;
const OBJ_MAX_RANGE = 32.0;
const DROP_MAX_RANGE = 24.0;
const POINTS_LOG_DENOM = Math.log1p(10000 / 250); // ln(41)
const MAX_PLAYER_VEL_NORM = 8.0;
const MAX_PITCH_NORM = 0.85;
const MAX_ZOMBIE_SPEED_NORM = 6.0;
const MAX_CLOSING_VEL_NORM = 8.0;

// Output decoding rates (matching PlayerController / HeadlessSim / env_cuda 1:1)
export const MAX_TURN_YAW_RATE = 4.6; // rad/s
export const MAX_AIM_PITCH_RATE = 2.6; // rad/s
export const AI_PITCH_DAMPING = 2.8; // steady-state pitch in [-0.93, +0.93] clamped to [-0.85, 0.65]

// Precomputed 12 Lidar ray unit directions in local (right, fwd) frame: 0°, 30°, ..., 330°
const LIDAR_RAY_COUNT = 12;
const LIDAR_COS = new Float32Array(LIDAR_RAY_COUNT);
const LIDAR_SIN = new Float32Array(LIDAR_RAY_COUNT);
for (let k = 0; k < LIDAR_RAY_COUNT; k++) {
  const ang = (k * Math.PI) / 6.0; // 30 degrees per step
  LIDAR_COS[k] = Math.cos(ang);
  LIDAR_SIN[k] = Math.sin(ang);
}

// Weapon power quality scale [0..1] (base; +0.25 if Pack-a-Punched, clamped to 1.0)
export const WEAPON_QUALITY_BASE: Record<WeaponId, number> = {
  m1911: 0.05,
  olympia: 0.25,
  m14: 0.32,
  stakeout: 0.48,
  mp40: 0.56,
  ak74u: 0.60,
  stg44: 0.64,
  l96a1: 0.68,
  ppsh41: 0.73,
  galil: 0.76,
  rpk: 0.78,
  mg42: 0.81,
  raygun: 0.90,
  raygun_mk2: 0.93,
  thundergun: 0.94,
  wunderwaffe: 0.96,
};

// Zero-GC scratch buffers for Top-3 zombie selection & objective routing
const TOP3_IDX = new Int32Array(3);
const TOP3_D2 = new Float64Array(3);
const ROUTE_SCRATCH: RoutedWaypointResult = { wpX: 0, wpZ: 0, routedDist: 0 };

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function clamp01(v: number): number {
  return v <= 0 ? 0 : v >= 1 ? 1 : v;
}

/**
 * Fast 2D XZ slab raycast assuming (ndx, ndz) is already a unit direction vector.
 * Skips floor/low-trim (maxY < 0.4) and high headers/lintels (minY > 2.0).
 */
function raycastColliders2DUnit(
  ox: number,
  oz: number,
  ndx: number,
  ndz: number,
  maxDist: number,
  colliders: AABB[]
): number {
  const hasDx = Math.abs(ndx) > 1e-8;
  const hasDz = Math.abs(ndz) > 1e-8;
  const invDx = hasDx ? 1.0 / ndx : 0.0;
  const invDz = hasDz ? 1.0 / ndz : 0.0;

  let closestT = maxDist;

  for (let i = 0; i < colliders.length; i++) {
    const c = colliders[i];
    if (c.maxY < 0.4 || c.minY > 2.0) continue;

    let tmin = 0.0;
    let tmax = closestT;

    if (hasDx) {
      let tx1 = (c.minX - ox) * invDx;
      let tx2 = (c.maxX - ox) * invDx;
      if (tx1 > tx2) {
        const tmp = tx1;
        tx1 = tx2;
        tx2 = tmp;
      }
      if (tx1 > tmin) tmin = tx1;
      if (tx2 < tmax) tmax = tx2;
      if (tmin > tmax) continue;
    } else if (ox < c.minX || ox > c.maxX) {
      continue;
    }

    if (hasDz) {
      let tz1 = (c.minZ - oz) * invDz;
      let tz2 = (c.maxZ - oz) * invDz;
      if (tz1 > tz2) {
        const tmp = tz1;
        tz1 = tz2;
        tz2 = tmp;
      }
      if (tz1 > tmin) tmin = tz1;
      if (tz2 < tmax) tmax = tz2;
      if (tmin > tmax) continue;
    } else if (oz < c.minZ || oz > c.maxZ) {
      continue;
    }

    if (tmin >= 0.0 && tmin < closestT) {
      closestT = tmin;
    }
  }

  return closestT / maxDist;
}

/**
 * Full 3D eye-to-head line-of-sight check against bullet-blocking colliders.
 * Matches `gpu_trainer/env_cuda.py` `_has_head_los_3d()` 1:1.
 * Allows shooting over 0.8m window sills and 1.0m sandbags while rejecting solid walls,
 * pillars, machines, and closed blast doors.
 */
export function hasHeadLineOfSight3D(
  ox: number,
  oy: number,
  oz: number,
  tx: number,
  ty: number,
  tz: number,
  colliders: AABB[]
): boolean {
  const dx = tx - ox;
  const dy = ty - oy;
  const dz = tz - oz;
  const dist3D = Math.sqrt(dx * dx + dy * dy + dz * dz);
  const checkDist = dist3D - 0.18;
  if (checkDist <= 0.15) return true;

  const invDist = 1.0 / dist3D;
  const ndx = dx * invDist;
  const ndy = dy * invDist;
  const ndz = dz * invDist;

  const hasDx = Math.abs(ndx) > 1e-8;
  const hasDy = Math.abs(ndy) > 1e-8;
  const hasDz = Math.abs(ndz) > 1e-8;
  const invDx = hasDx ? 1.0 / ndx : 0.0;
  const invDy = hasDy ? 1.0 / ndy : 0.0;
  const invDz = hasDz ? 1.0 / ndz : 0.0;

  for (let i = 0; i < colliders.length; i++) {
    const c = colliders[i];
    if (c.blocksBullets === false || c.maxY < 0.4) continue;

    let tmin = 0.0;
    let tmax = checkDist;

    if (hasDx) {
      let t1 = (c.minX - ox) * invDx;
      let t2 = (c.maxX - ox) * invDx;
      if (t1 > t2) {
        const tmp = t1;
        t1 = t2;
        t2 = tmp;
      }
      if (t1 > tmin) tmin = t1;
      if (t2 < tmax) tmax = t2;
      if (tmin > tmax) continue;
    } else if (ox < c.minX || ox > c.maxX) {
      continue;
    }

    if (hasDy) {
      let t1 = (c.minY - oy) * invDy;
      let t2 = (c.maxY - oy) * invDy;
      if (t1 > t2) {
        const tmp = t1;
        t1 = t2;
        t2 = tmp;
      }
      if (t1 > tmin) tmin = t1;
      if (t2 < tmax) tmax = t2;
      if (tmin > tmax) continue;
    } else if (oy < c.minY || oy > c.maxY) {
      continue;
    }

    if (hasDz) {
      let t1 = (c.minZ - oz) * invDz;
      let t2 = (c.maxZ - oz) * invDz;
      if (t1 > t2) {
        const tmp = t1;
        t1 = t2;
        t2 = tmp;
      }
      if (t1 > tmin) tmin = t1;
      if (t2 < tmax) tmax = t2;
      if (tmin > tmax) continue;
    } else if (oz < c.minZ || oz > c.maxZ) {
      continue;
    }

    if (tmin >= 0.0 && tmin < checkDist) {
      return false;
    }
  }

  return true;
}

/**
 * Single-pass 12-ray egocentric Lidar sweep (every 30°, 6 antipodal ray pairs).
 * Zero heap allocations; bit-identical to `env_cuda.py` `_cast_lidar_12()`.
 */
function castLidar12(
  ox: number,
  oz: number,
  fwdX: number,
  fwdZ: number,
  rightX: number,
  rightZ: number,
  maxDist: number,
  colliders: AABB[],
  out: Float32Array,
  outOffset: number
): void {
  // 6 antipodal pairs: k in 0..5 represents +dir (ray k) and -dir (ray k+6)
  const dx0 = fwdX * LIDAR_COS[0] + rightX * LIDAR_SIN[0];
  const dz0 = fwdZ * LIDAR_COS[0] + rightZ * LIDAR_SIN[0];
  const dx1 = fwdX * LIDAR_COS[1] + rightX * LIDAR_SIN[1];
  const dz1 = fwdZ * LIDAR_COS[1] + rightZ * LIDAR_SIN[1];
  const dx2 = fwdX * LIDAR_COS[2] + rightX * LIDAR_SIN[2];
  const dz2 = fwdZ * LIDAR_COS[2] + rightZ * LIDAR_SIN[2];
  const dx3 = fwdX * LIDAR_COS[3] + rightX * LIDAR_SIN[3];
  const dz3 = fwdZ * LIDAR_COS[3] + rightZ * LIDAR_SIN[3];
  const dx4 = fwdX * LIDAR_COS[4] + rightX * LIDAR_SIN[4];
  const dz4 = fwdZ * LIDAR_COS[4] + rightZ * LIDAR_SIN[4];
  const dx5 = fwdX * LIDAR_COS[5] + rightX * LIDAR_SIN[5];
  const dz5 = fwdZ * LIDAR_COS[5] + rightZ * LIDAR_SIN[5];

  const invX0 = Math.abs(dx0) > 1e-8 ? 1.0 / dx0 : 0.0;
  const invZ0 = Math.abs(dz0) > 1e-8 ? 1.0 / dz0 : 0.0;
  const invX1 = Math.abs(dx1) > 1e-8 ? 1.0 / dx1 : 0.0;
  const invZ1 = Math.abs(dz1) > 1e-8 ? 1.0 / dz1 : 0.0;
  const invX2 = Math.abs(dx2) > 1e-8 ? 1.0 / dx2 : 0.0;
  const invZ2 = Math.abs(dz2) > 1e-8 ? 1.0 / dz2 : 0.0;
  const invX3 = Math.abs(dx3) > 1e-8 ? 1.0 / dx3 : 0.0;
  const invZ3 = Math.abs(dz3) > 1e-8 ? 1.0 / dz3 : 0.0;
  const invX4 = Math.abs(dx4) > 1e-8 ? 1.0 / dx4 : 0.0;
  const invZ4 = Math.abs(dz4) > 1e-8 ? 1.0 / dz4 : 0.0;
  const invX5 = Math.abs(dx5) > 1e-8 ? 1.0 / dx5 : 0.0;
  const invZ5 = Math.abs(dz5) > 1e-8 ? 1.0 / dz5 : 0.0;

  let d0 = maxDist,
    d1 = maxDist,
    d2 = maxDist,
    d3 = maxDist,
    d4 = maxDist,
    d5 = maxDist;
  let d6 = maxDist,
    d7 = maxDist,
    d8 = maxDist,
    d9 = maxDist,
    d10 = maxDist,
    d11 = maxDist;

  const boundMinX = ox - maxDist;
  const boundMaxX = ox + maxDist;
  const boundMinZ = oz - maxDist;
  const boundMaxZ = oz + maxDist;

  for (let i = 0; i < colliders.length; i++) {
    const c = colliders[i];
    if (c.maxY < 0.4 || c.minY > 2.0) continue;
    const minX = c.minX;
    const maxX = c.maxX;
    if (maxX < boundMinX || minX > boundMaxX) continue;
    const minZ = c.minZ;
    const maxZ = c.maxZ;
    if (maxZ < boundMinZ || minZ > boundMaxZ) continue;

    const dxMin = minX - ox;
    const dxMax = maxX - ox;
    const dzMin = minZ - oz;
    const dzMax = maxZ - oz;
    const inX = ox >= minX && ox <= maxX;
    const inZ = oz >= minZ && oz <= maxZ;

    // Pair 0 (0° / 180°)
    if ((invX0 !== 0 || inX) && (invZ0 !== 0 || inZ)) {
      let txMin = -Infinity,
        txMax = Infinity,
        tzMin = -Infinity,
        tzMax = Infinity;
      if (invX0 !== 0) {
        const a = dxMin * invX0,
          b = dxMax * invX0;
        if (a <= b) {
          txMin = a;
          txMax = b;
        } else {
          txMin = b;
          txMax = a;
        }
      }
      if (invZ0 !== 0) {
        const a = dzMin * invZ0,
          b = dzMax * invZ0;
        if (a <= b) {
          tzMin = a;
          tzMax = b;
        } else {
          tzMin = b;
          tzMax = a;
        }
      }
      const enter = txMin > tzMin ? txMin : tzMin;
      const exit = txMax < tzMax ? txMax : tzMax;
      if (enter <= exit) {
        if (exit >= 0 && enter < d0) {
          const hit = enter > 0 ? enter : 0;
          if (hit < d0) d0 = hit;
        }
        if (enter <= 0 && -exit < d6) {
          const hit = -exit > 0 ? -exit : 0;
          if (hit < d6) d6 = hit;
        }
      }
    }

    // Pair 1 (30° / 210°)
    if ((invX1 !== 0 || inX) && (invZ1 !== 0 || inZ)) {
      let txMin = -Infinity,
        txMax = Infinity,
        tzMin = -Infinity,
        tzMax = Infinity;
      if (invX1 !== 0) {
        const a = dxMin * invX1,
          b = dxMax * invX1;
        if (a <= b) {
          txMin = a;
          txMax = b;
        } else {
          txMin = b;
          txMax = a;
        }
      }
      if (invZ1 !== 0) {
        const a = dzMin * invZ1,
          b = dzMax * invZ1;
        if (a <= b) {
          tzMin = a;
          tzMax = b;
        } else {
          tzMin = b;
          tzMax = a;
        }
      }
      const enter = txMin > tzMin ? txMin : tzMin;
      const exit = txMax < tzMax ? txMax : tzMax;
      if (enter <= exit) {
        if (exit >= 0 && enter < d1) {
          const hit = enter > 0 ? enter : 0;
          if (hit < d1) d1 = hit;
        }
        if (enter <= 0 && -exit < d7) {
          const hit = -exit > 0 ? -exit : 0;
          if (hit < d7) d7 = hit;
        }
      }
    }

    // Pair 2 (60° / 240°)
    if ((invX2 !== 0 || inX) && (invZ2 !== 0 || inZ)) {
      let txMin = -Infinity,
        txMax = Infinity,
        tzMin = -Infinity,
        tzMax = Infinity;
      if (invX2 !== 0) {
        const a = dxMin * invX2,
          b = dxMax * invX2;
        if (a <= b) {
          txMin = a;
          txMax = b;
        } else {
          txMin = b;
          txMax = a;
        }
      }
      if (invZ2 !== 0) {
        const a = dzMin * invZ2,
          b = dzMax * invZ2;
        if (a <= b) {
          tzMin = a;
          tzMax = b;
        } else {
          tzMin = b;
          tzMax = a;
        }
      }
      const enter = txMin > tzMin ? txMin : tzMin;
      const exit = txMax < tzMax ? txMax : tzMax;
      if (enter <= exit) {
        if (exit >= 0 && enter < d2) {
          const hit = enter > 0 ? enter : 0;
          if (hit < d2) d2 = hit;
        }
        if (enter <= 0 && -exit < d8) {
          const hit = -exit > 0 ? -exit : 0;
          if (hit < d8) d8 = hit;
        }
      }
    }

    // Pair 3 (90° / 270°)
    if ((invX3 !== 0 || inX) && (invZ3 !== 0 || inZ)) {
      let txMin = -Infinity,
        txMax = Infinity,
        tzMin = -Infinity,
        tzMax = Infinity;
      if (invX3 !== 0) {
        const a = dxMin * invX3,
          b = dxMax * invX3;
        if (a <= b) {
          txMin = a;
          txMax = b;
        } else {
          txMin = b;
          txMax = a;
        }
      }
      if (invZ3 !== 0) {
        const a = dzMin * invZ3,
          b = dzMax * invZ3;
        if (a <= b) {
          tzMin = a;
          tzMax = b;
        } else {
          tzMin = b;
          tzMax = a;
        }
      }
      const enter = txMin > tzMin ? txMin : tzMin;
      const exit = txMax < tzMax ? txMax : tzMax;
      if (enter <= exit) {
        if (exit >= 0 && enter < d3) {
          const hit = enter > 0 ? enter : 0;
          if (hit < d3) d3 = hit;
        }
        if (enter <= 0 && -exit < d9) {
          const hit = -exit > 0 ? -exit : 0;
          if (hit < d9) d9 = hit;
        }
      }
    }

    // Pair 4 (120° / 300°)
    if ((invX4 !== 0 || inX) && (invZ4 !== 0 || inZ)) {
      let txMin = -Infinity,
        txMax = Infinity,
        tzMin = -Infinity,
        tzMax = Infinity;
      if (invX4 !== 0) {
        const a = dxMin * invX4,
          b = dxMax * invX4;
        if (a <= b) {
          txMin = a;
          txMax = b;
        } else {
          txMin = b;
          txMax = a;
        }
      }
      if (invZ4 !== 0) {
        const a = dzMin * invZ4,
          b = dzMax * invZ4;
        if (a <= b) {
          tzMin = a;
          tzMax = b;
        } else {
          tzMin = b;
          tzMax = a;
        }
      }
      const enter = txMin > tzMin ? txMin : tzMin;
      const exit = txMax < tzMax ? txMax : tzMax;
      if (enter <= exit) {
        if (exit >= 0 && enter < d4) {
          const hit = enter > 0 ? enter : 0;
          if (hit < d4) d4 = hit;
        }
        if (enter <= 0 && -exit < d10) {
          const hit = -exit > 0 ? -exit : 0;
          if (hit < d10) d10 = hit;
        }
      }
    }

    // Pair 5 (150° / 330°)
    if ((invX5 !== 0 || inX) && (invZ5 !== 0 || inZ)) {
      let txMin = -Infinity,
        txMax = Infinity,
        tzMin = -Infinity,
        tzMax = Infinity;
      if (invX5 !== 0) {
        const a = dxMin * invX5,
          b = dxMax * invX5;
        if (a <= b) {
          txMin = a;
          txMax = b;
        } else {
          txMin = b;
          txMax = a;
        }
      }
      if (invZ5 !== 0) {
        const a = dzMin * invZ5,
          b = dzMax * invZ5;
        if (a <= b) {
          tzMin = a;
          tzMax = b;
        } else {
          tzMin = b;
          tzMax = a;
        }
      }
      const enter = txMin > tzMin ? txMin : tzMin;
      const exit = txMax < tzMax ? txMax : tzMax;
      if (enter <= exit) {
        if (exit >= 0 && enter < d5) {
          const hit = enter > 0 ? enter : 0;
          if (hit < d5) d5 = hit;
        }
        if (enter <= 0 && -exit < d11) {
          const hit = -exit > 0 ? -exit : 0;
          if (hit < d11) d11 = hit;
        }
      }
    }
  }

  const invMax = 1.0 / maxDist;
  out[outOffset] = d0 * invMax;
  out[outOffset + 1] = d1 * invMax;
  out[outOffset + 2] = d2 * invMax;
  out[outOffset + 3] = d3 * invMax;
  out[outOffset + 4] = d4 * invMax;
  out[outOffset + 5] = d5 * invMax;
  out[outOffset + 6] = d6 * invMax;
  out[outOffset + 7] = d7 * invMax;
  out[outOffset + 8] = d8 * invMax;
  out[outOffset + 9] = d9 * invMax;
  out[outOffset + 10] = d10 * invMax;
  out[outOffset + 11] = d11 * invMax;
}

/**
 * Fast 2D XZ slab raycast against world AABB colliders.
 * Returns normalized hit distance `dist / maxDist` in [0, 1].
 */
export function raycastColliders2D(
  ox: number,
  oz: number,
  dx: number,
  dz: number,
  maxDist: number,
  colliders: AABB[]
): number {
  if (maxDist <= 0) return 1.0;
  const len = Math.sqrt(dx * dx + dz * dz);
  if (len < 1e-8) return 1.0;

  const ndx = Math.abs(len - 1.0) > 1e-4 ? dx / len : dx;
  const ndz = Math.abs(len - 1.0) > 1e-4 ? dz / len : dz;
  return raycastColliders2DUnit(ox, oz, ndx, ndz, maxDist, colliders);
}

/**
 * Selects the highest-value tactical interactable from a SensorWorldSnapshot.
 * Matched 1:1 with `gpu_trainer/env_cuda.py`.
 */
function findBestInteractableIndex(snap: SensorWorldSnapshot): number {
  const interactables = snap.interactables;
  const len = interactables.length;
  if (len === 0) return -1;

  const px = snap.playerX;
  const pz = snap.playerZ;
  const pts = snap.points;

  let bestIdx = -1;
  let bestScore = 0;

  for (let i = 0; i < len; i++) {
    const obj = interactables[i];
    if (obj.priority <= 0) continue;

    const dx = obj.x - px;
    const dz = obj.z - pz;
    const dist = Math.sqrt(dx * dx + dz * dz);
    const affordable = pts >= obj.cost;

    let score = obj.priority / (1.0 + dist * 0.08);
    if (affordable) score *= 1.65;
    if (obj.canUseNow) {
      score *= 1.35;
      if (affordable && dist <= 3.15) {
        score *= 2.0;
      }
    }

    if (score > bestScore) {
      bestScore = score;
      bestIdx = i;
    }
  }

  return bestIdx;
}

/**
 * Extracts the 64-element egocentric sensory feature vector shared 1:1 between
 * `GameEngine.ts`, `HeadlessSim.ts`, and `gpu_trainer/env_cuda.py`.
 */
export function extractSensors(
  snap: SensorWorldSnapshot,
  colliders: AABB[],
  out?: Float32Array
): Float32Array {
  const s = out && out.length >= NN_INPUT_SIZE ? out : new Float32Array(NN_INPUT_SIZE);

  // Egocentric player basis (PlayerController.ts convention)
  const px = snap.playerX;
  const pz = snap.playerZ;
  const eyeY = snap.playerY + PLAYER_EYE_OFFSET;

  const sinY = Math.sin(snap.playerYaw);
  const cosY = Math.cos(snap.playerYaw);
  const fwdX = -sinY;
  const fwdZ = -cosY;
  const rightX = cosY;
  const rightZ = -sinY;

  const cosP = Math.cos(snap.playerPitch);
  const lookX = fwdX * cosP;
  const lookY = Math.sin(snap.playerPitch);
  const lookZ = fwdZ * cosP;

  // -------------------------------------------------------------------------
  // Bank 0 (0..11): Self vitals, weapon resources & kinesthetics
  // -------------------------------------------------------------------------
  s[0] = snap.maxHp > 0 ? clamp01(snap.hp / snap.maxHp) : 0;
  s[1] = snap.hasJuggernog ? 1 : 0;
  s[2] = snap.maxStamina > 0 ? clamp01(snap.stamina / snap.maxStamina) : 0;
  s[3] = snap.magSize > 0 ? clamp01(snap.magAmmo / snap.magSize) : 0;
  s[4] = snap.maxReserve > 0 ? clamp01(snap.reserveAmmo / snap.maxReserve) : 0;
  s[5] = snap.isReloading ? 1 : 0;
  s[6] = snap.maxGrenades > 0 ? clamp01(snap.grenades / snap.maxGrenades) : 0;
  s[7] = clamp01(Math.log1p(Math.max(0, snap.points) / 250) / POINTS_LOG_DENOM);

  const velRight = snap.playerVx * rightX + snap.playerVz * rightZ;
  const velFwd = snap.playerVx * fwdX + snap.playerVz * fwdZ;
  s[8] = clamp(velRight / MAX_PLAYER_VEL_NORM, -1, 1);
  s[9] = clamp(velFwd / MAX_PLAYER_VEL_NORM, -1, 1);
  s[10] = clamp(snap.playerPitch / MAX_PITCH_NORM, -1, 1);
  s[11] = clamp01(snap.stuckLevel);

  // -------------------------------------------------------------------------
  // Bank 1 (12..35): Top-3 nearest living zombies x 8 features
  // + Bank 2 (36..43): Horde context & combat state
  // -------------------------------------------------------------------------
  const zombies = snap.zombies;
  TOP3_IDX[0] = -1;
  TOP3_IDX[1] = -1;
  TOP3_IDX[2] = -1;
  TOP3_D2[0] = Infinity;
  TOP3_D2[1] = Infinity;
  TOP3_D2[2] = Infinity;

  let closeCount = 0;
  let midCount = 0;
  let repulseRight = 0;
  let repulseFwd = 0;
  let bestHeadAlign = 0;

  const repulsionMaxSq = THREAT_REPULSION_MAX_RANGE * THREAT_REPULSION_MAX_RANGE;

  for (let i = 0; i < zombies.length; i++) {
    const z = zombies[i];
    if (!z.alive) continue;

    const dx = z.x - px;
    const dz = z.z - pz;
    const distSq = dx * dx + dz * dz;

    // Maintain sorted Top-3 nearest zombies (zero allocation)
    if (distSq < TOP3_D2[0]) {
      TOP3_D2[2] = TOP3_D2[1];
      TOP3_IDX[2] = TOP3_IDX[1];
      TOP3_D2[1] = TOP3_D2[0];
      TOP3_IDX[1] = TOP3_IDX[0];
      TOP3_D2[0] = distSq;
      TOP3_IDX[0] = i;
    } else if (distSq < TOP3_D2[1]) {
      TOP3_D2[2] = TOP3_D2[1];
      TOP3_IDX[2] = TOP3_IDX[1];
      TOP3_D2[1] = distSq;
      TOP3_IDX[1] = i;
    } else if (distSq < TOP3_D2[2]) {
      TOP3_D2[2] = distSq;
      TOP3_IDX[2] = i;
    }

    if (distSq <= CLOSE_ZOMBIE_RADIUS_SQ) closeCount++;
    if (distSq <= MID_ZOMBIE_RADIUS_SQ) midCount++;

    const horizDist = Math.sqrt(distSq);

    if (distSq <= repulsionMaxSq) {
      const invDist = horizDist > 1e-4 ? 1.0 / horizDist : 0.0;
      const localRight = (dx * rightX + dz * rightZ) * invDist;
      const localFwd = (dx * fwdX + dz * fwdZ) * invDist;
      const weight = 1.0 / (distSq + 0.6);
      repulseRight -= localRight * weight;
      repulseFwd -= localFwd * weight;
    }

    // 3D camera ray alignment against zombie head (strict 3D wall-occluded LOS!)
    if (horizDist <= HEAD_ALIGN_MAX_RANGE) {
      const dy = z.headY - eyeY;
      const dist3DSq = distSq + dy * dy;
      const dist3D = Math.sqrt(dist3DSq);
      if (dist3D > 1e-4) {
        const proj = dx * lookX + dy * lookY + dz * lookZ;
        if (proj > 0 && proj / dist3D > 0.25) {
          const perpSq = Math.max(0.0, dist3DSq - proj * proj);
          const sigma = 0.34 + z.bodyRadius * 0.22;
          const align = Math.exp(-perpSq / (sigma * sigma));
          if (align > bestHeadAlign) {
            if (hasHeadLineOfSight3D(px, eyeY, pz, z.x, z.headY, z.z, colliders)) {
              bestHeadAlign = align;
            }
          }
        }
      }
    }
  }

  // Populate Top-3 zombie slots (12..35)
  for (let k = 0; k < 3; k++) {
    const base = 12 + k * 8;
    const zIdx = TOP3_IDX[k];
    if (zIdx >= 0) {
      const z = zombies[zIdx];
      const dx = z.x - px;
      const dz = z.z - pz;
      const horizDist = Math.sqrt(TOP3_D2[k]);
      const invDist = horizDist > 1e-4 ? 1.0 / horizDist : 0.0;
      const localRight = clamp((dx * rightX + dz * rightZ) * invDist, -1, 1);
      const localFwd = clamp((dx * fwdX + dz * fwdZ) * invDist, -1, 1);

      // Signed yaw error matching PlayerController turnYawRate sign (+ = turn left, - = turn right)
      const yawErr = Math.atan2(-localRight, localFwd) / Math.PI;

      // Signed head pitch error matching aimPitchRate sign (+ = look up, - = look down)
      const targetPitch = Math.atan2(z.headY - eyeY, Math.max(horizDist, 0.25));
      const pitchErr = clamp(targetPitch - snap.playerPitch, -1, 1);

      const los = hasHeadLineOfSight3D(px, eyeY, pz, z.x, z.headY, z.z, colliders) ? 1.0 : 0.0;
      const spdNorm = clamp01(z.speed / MAX_ZOMBIE_SPEED_NORM);

      // Positive closing velocity = distance shrinking rapidly (danger)
      const relVx = z.vx - snap.playerVx;
      const relVz = z.vz - snap.playerVz;
      const closing =
        horizDist > 0.1
          ? clamp(-((relVx * dx + relVz * dz) / horizDist) / MAX_CLOSING_VEL_NORM, -1, 1)
          : 0.0;

      s[base] = clamp01(horizDist / NEAR_ZOMBIE_MAX_RANGE);
      s[base + 1] = localRight;
      s[base + 2] = localFwd;
      s[base + 3] = clamp(yawErr, -1, 1);
      s[base + 4] = pitchErr;
      s[base + 5] = los;
      s[base + 6] = spdNorm;
      s[base + 7] = closing;
    } else {
      s[base] = 1.0;
      s[base + 1] = 0.0;
      s[base + 2] = 0.0;
      s[base + 3] = 0.0;
      s[base + 4] = 0.0;
      s[base + 5] = 0.0;
      s[base + 6] = 0.0;
      s[base + 7] = 0.0;
    }
  }

  // Bank 2 (36..43): Horde context & progression state
  s[36] = clamp01(bestHeadAlign);
  s[37] = clamp01(closeCount / 5.0);
  s[38] = clamp01(midCount / 10.0);

  const repulseMag = Math.sqrt(repulseRight * repulseRight + repulseFwd * repulseFwd);
  if (repulseMag > 1e-6) {
    const repulseScale = Math.tanh(repulseMag * 1.4) / repulseMag;
    s[39] = clamp(repulseRight * repulseScale, -1, 1);
    s[40] = clamp(repulseFwd * repulseScale, -1, 1);
  } else {
    s[39] = 0.0;
    s[40] = 0.0;
  }

  s[41] = snap.powerOn ? 1.0 : 0.0;
  const wBase = WEAPON_QUALITY_BASE[snap.activeWeaponId] ?? 0.3;
  s[42] = clamp01(wBase + (snap.activeWeaponUpgraded ? 0.25 : 0.0));
  s[43] = snap.altWeaponHasAmmo ? 1.0 : 0.0;

  // -------------------------------------------------------------------------
  // Bank 3 (44..55): 12-ray egocentric Lidar (every 30° clockwise from Forward)
  // -------------------------------------------------------------------------
  castLidar12(px, pz, fwdX, fwdZ, rightX, rightZ, LIDAR_MAX_RANGE, colliders, s, 44);

  // -------------------------------------------------------------------------
  // Bank 4 (56..60): Path-routed objective bearing via Bunker Nav Graph
  // -------------------------------------------------------------------------
  const bestObjIdx = findBestInteractableIndex(snap);
  if (bestObjIdx >= 0) {
    const obj = snap.interactables[bestObjIdx];
    const routed = routeToTarget(
      px,
      pz,
      obj.x,
      obj.z,
      snap.doorMask,
      obj.zone,
      obj.doorIndex,
      ROUTE_SCRATCH
    );
    const wdx = routed.wpX - px;
    const wdz = routed.wpZ - pz;
    const wpDist = Math.sqrt(wdx * wdx + wdz * wdz);
    const invWp = wpDist > 1e-4 ? 1.0 / wpDist : 0.0;

    const directDist = Math.hypot(obj.x - px, obj.z - pz);

    s[56] = clamp01(routed.routedDist / OBJ_MAX_RANGE);
    s[57] = clamp((wdx * rightX + wdz * rightZ) * invWp, -1, 1);
    s[58] = clamp((wdx * fwdX + wdz * fwdZ) * invWp, -1, 1);

    const affordable = snap.points >= obj.cost;
    const reach = obj.doorIndex !== undefined ? 3.15 : 2.85;
    if (snap.promptAffordable || (obj.canUseNow && affordable && directDist <= reach)) {
      s[59] = 1.0;
    } else if (affordable) {
      s[59] = 0.5;
    } else {
      s[59] = 0.0;
    }
    s[60] = clamp01(obj.priority);
  } else {
    s[56] = 1.0;
    s[57] = 0.0;
    s[58] = 0.0;
    s[59] = snap.promptAffordable ? 1.0 : 0.0;
    s[60] = 0.0;
  }

  // -------------------------------------------------------------------------
  // Bank 4 (61..63): Nearest Power-Up drop
  // -------------------------------------------------------------------------
  const powerUps = snap.powerUps;
  let nearDropDistSq = Infinity;
  let nearDropDx = 0;
  let nearDropDz = 0;

  for (let i = 0; i < powerUps.length; i++) {
    const p = powerUps[i];
    const ddx = p.x - px;
    const ddz = p.z - pz;
    const dSq = ddx * ddx + ddz * ddz;
    if (dSq < nearDropDistSq) {
      nearDropDistSq = dSq;
      nearDropDx = ddx;
      nearDropDz = ddz;
    }
  }

  if (nearDropDistSq < Infinity) {
    const dropDist = Math.sqrt(nearDropDistSq);
    const invDrop = dropDist > 1e-4 ? 1.0 / dropDist : 0.0;
    s[61] = clamp01(dropDist / DROP_MAX_RANGE);
    s[62] = clamp((nearDropDx * rightX + nearDropDz * rightZ) * invDrop, -1, 1);
    s[63] = clamp((nearDropDx * fwdX + nearDropDz * fwdZ) * invDrop, -1, 1);
  } else {
    s[61] = 1.0;
    s[62] = 0.0;
    s[63] = 0.0;
  }

  return s;
}

/**
 * Decodes the 12 raw neural network output activations into continuous movement/aim rates
 * and discrete combat/interaction commands.
 * Clean 0.5 threshold on all 8 Bernoulli discrete heads matches PPO logits > 0 exactly.
 */
export function decodeOutputsToControl(outputs: Float32Array): AIControlOutput {
  const moveForward = clamp(Number.isFinite(outputs[0]) ? outputs[0] : 0, -1, 1);
  const moveStrafe = clamp(Number.isFinite(outputs[1]) ? outputs[1] : 0, -1, 1);
  const turnYaw = clamp(Number.isFinite(outputs[2]) ? outputs[2] : 0, -1, 1);
  const aimPitch = clamp(Number.isFinite(outputs[3]) ? outputs[3] : 0, -1, 1);

  return {
    moveForward,
    moveStrafe,
    turnYawRate: turnYaw * MAX_TURN_YAW_RATE,
    aimPitchRate: aimPitch * MAX_AIM_PITCH_RATE,
    sprint: outputs[4] > 0.5,
    fire: outputs[5] > 0.5,
    ads: outputs[6] > 0.5,
    reload: outputs[7] > 0.5,
    knife: outputs[8] > 0.5,
    interact: outputs[9] > 0.5,
    grenade: outputs[10] > 0.5,
    switchWeapon: outputs[11] > 0.5,
  };
}

function formatPowerUpLabel(type: PowerUpType): string {
  switch (type) {
    case 'max_ammo':
      return 'Max Ammo';
    case 'insta_kill':
      return 'Insta-Kill';
    case 'double_points':
      return 'Double Points';
    case 'nuke':
      return 'Nuke';
    case 'carpenter':
      return 'Carpenter';
    case 'fire_sale':
      return 'Fire Sale';
  }
}

function classifyInteractableTactic(
  snap: SensorWorldSnapshot,
  obj: { x: number; z: number; cost: number; priority: number; canUseNow: boolean; doorIndex?: number }
): { tactic: DiscoveredTacticId; label: string } {
  if (obj.doorIndex !== undefined && obj.doorIndex >= 0) {
    return { tactic: 'sector_expansion', label: 'Sector Door' };
  }

  if (obj.cost === 0 && !snap.powerOn && obj.z < -10) {
    return { tactic: 'power_perk_rush', label: 'Power Switch' };
  }

  if (obj.cost >= 4500) {
    return { tactic: 'weapon_upgrade', label: 'Pack-a-Punch' };
  }

  if (
    (obj.cost >= 2000 && obj.cost <= 3000) ||
    (Math.hypot(obj.x + 11.15, obj.z - 5.0) < 2.2 && !snap.ownedPerks.has('quick_revive'))
  ) {
    const label = obj.cost === 2500 ? 'Juggernog' : obj.cost === 3000 ? 'Speed Cola' : 'Perk Machine';
    return { tactic: 'power_perk_rush', label };
  }

  const onDoorSpine =
    Math.abs(Math.abs(obj.x) - 12.0) < 1.5 &&
    (Math.abs(obj.z - 10.0) < 2.5 || Math.abs(obj.z + 6.0) < 2.5);
  if (onDoorSpine || (obj.cost === 750 && snap.unlockedZones.size < 4)) {
    return { tactic: 'sector_expansion', label: 'Sector Door' };
  }

  if (obj.cost >= 500 || obj.cost === 10) {
    const label = obj.cost === 950 || obj.cost === 10 ? 'Mystery Box' : 'Wall Weapon';
    return { tactic: 'weapon_upgrade', label };
  }

  return !snap.powerOn
    ? { tactic: 'power_perk_rush', label: 'Objective' }
    : { tactic: 'sector_expansion', label: 'Sector Objective' };
}

/**
 * Interprets the 64-dim sensory vector + neural motor command to identify which emergent
 * survival tactics the GRU policy is actively executing.
 */
export function detectActiveTactics(
  snap: SensorWorldSnapshot,
  inputs: Float32Array,
  control: AIControlOutput
): { tactics: DiscoveredTacticId[]; thought: string } {
  const tactics: DiscoveredTacticId[] = [];
  const clauses: string[] = [];

  const nearZDist = inputs[12] * NEAR_ZOMBIE_MAX_RANGE;
  const nearZRight = inputs[13];
  const nearZFwd = inputs[14];
  const headAlign = inputs[36];

  const lidarFwd = inputs[44];
  const lidarFR = inputs[45];
  const lidarRight = inputs[47];
  const lidarLeft = inputs[53];
  const lidarFL = inputs[55];

  const objDist = inputs[56] * OBJ_MAX_RANGE;
  const objRight = inputs[57];
  const objFwd = inputs[58];
  const canAffordSig = inputs[59];
  const objPriority = inputs[60];

  const dropDist = inputs[61] * DROP_MAX_RANGE;
  const dropRight = inputs[62];
  const dropFwd = inputs[63];

  let aliveCount = 0;
  let closeCount = 0;
  let midCount = 0;
  const px = snap.playerX;
  const pz = snap.playerZ;
  for (let i = 0; i < snap.zombies.length; i++) {
    const z = snap.zombies[i];
    if (!z.alive) continue;
    aliveCount++;
    const dx = z.x - px;
    const dz = z.z - pz;
    const dSq = dx * dx + dz * dz;
    if (dSq <= CLOSE_ZOMBIE_RADIUS_SQ) closeCount++;
    if (dSq <= MID_ZOMBIE_RADIUS_SQ) midCount++;
  }

  const moveMag = Math.hypot(control.moveForward, control.moveStrafe);
  const moveTowardZ =
    moveMag > 0.05 ? (control.moveStrafe * nearZRight + control.moveForward * nearZFwd) / moveMag : 0;

  // 1. Horde Kiting
  if (
    aliveCount > 0 &&
    nearZDist < 8.5 &&
    moveMag > 0.35 &&
    moveTowardZ < 0.38 &&
    (Math.abs(control.moveStrafe) > 0.25 || control.moveForward < -0.2 || control.sprint)
  ) {
    tactics.push('horde_kiting');
    const dir =
      control.moveForward < -0.45 && Math.abs(control.moveStrafe) < 0.35
        ? 'backpedaling'
        : control.moveStrafe >= 0
          ? 'clockwise'
          : 'counter-clockwise';
    const hostiles = Math.max(1, midCount);
    clauses.push(`Kiting ${hostiles} hostile${hostiles > 1 ? 's' : ''} ${dir}`);
  }

  // 2. Headshot Precision
  if (
    control.fire &&
    !snap.isReloading &&
    snap.magAmmo > 0 &&
    aliveCount > 0 &&
    headAlign >= 0.62 &&
    nearZDist < HEAD_ALIGN_MAX_RANGE
  ) {
    tactics.push('headshot_precision');
    clauses.push(`Headshot lock (${Math.round(headAlign * 100)}%)`);
  }

  // 3. Knife Economy
  if (control.knife && aliveCount > 0 && nearZDist <= 3.2) {
    tactics.push('knife_economy');
    clauses.push(`Knifing close threat (${nearZDist.toFixed(1)}m)`);
  }

  // 4. Crowd Grenade
  if (control.grenade && snap.grenades > 0 && (midCount >= 2 || closeCount >= 2)) {
    tactics.push('crowd_grenade');
    clauses.push(`Fragging cluster of ${Math.max(closeCount, midCount)}`);
  }

  // 5. Safe Reload
  if (
    (control.reload || snap.isReloading) &&
    snap.magAmmo < snap.magSize &&
    snap.reserveAmmo > 0 &&
    (aliveCount === 0 || nearZDist >= 2.6) &&
    (aliveCount === 0 || moveMag < 0.2 || moveTowardZ < 0.4)
  ) {
    tactics.push('safe_reload');
    const gapText = aliveCount > 0 ? ` (${nearZDist.toFixed(1)}m gap)` : '';
    clauses.push(`Safe reload${gapText}`);
  }

  // 6. Power-Up Intercept
  if (snap.powerUps.length > 0 && dropDist < 18.0) {
    const moveTowardDrop =
      moveMag > 0.2 ? (control.moveStrafe * dropRight + control.moveForward * dropFwd) / moveMag : 0;
    if (dropDist < 2.2 || (moveMag > 0.25 && moveTowardDrop > 0.45)) {
      tactics.push('powerup_intercept');
      let nearType: PowerUpType = snap.powerUps[0].type;
      let bestSq = Infinity;
      for (let i = 0; i < snap.powerUps.length; i++) {
        const p = snap.powerUps[i];
        const dSq = (p.x - px) * (p.x - px) + (p.z - pz) * (p.z - pz);
        if (dSq < bestSq) {
          bestSq = dSq;
          nearType = p.type;
        }
      }
      clauses.push(`Intercepting ${formatPowerUpLabel(nearType)} (${dropDist.toFixed(1)}m)`);
    }
  }

  // 7. Objective progression (nav-graph routed)
  const bestObjIdx = findBestInteractableIndex(snap);
  if (bestObjIdx >= 0 && objPriority > 0.1 && canAffordSig >= 0.5) {
    const moveTowardObj =
      moveMag > 0.2 ? (control.moveStrafe * objRight + control.moveForward * objFwd) / moveMag : 0;
    const activating = control.interact && (canAffordSig >= 0.99 || objDist <= 3.5);
    const approaching = moveMag > 0.25 && moveTowardObj > 0.45 && objDist < 24.0;

    if (activating || approaching) {
      const { tactic, label } = classifyInteractableTactic(snap, snap.interactables[bestObjIdx]);
      if (!tactics.includes(tactic)) {
        tactics.push(tactic);
      }
      clauses.push(
        activating ? `Activating ${label}` : `Routing to ${label} (${objDist.toFixed(1)}m)`
      );
    }
  }

  // 8. Wall Avoidance
  const frontBlocked = Math.min(lidarFwd, lidarFR, lidarFL) < 0.22;
  const leftTight = lidarLeft < 0.16 && control.moveStrafe > 0.2;
  const rightTight = lidarRight < 0.16 && control.moveStrafe < -0.2;
  const steeringAwayFront =
    frontBlocked &&
    (control.moveForward < 0.3 ||
      Math.abs(control.turnYawRate) > 0.6 ||
      Math.abs(control.moveStrafe) > 0.3);

  if (steeringAwayFront || leftTight || rightTight) {
    tactics.push('wall_avoidance');
    if (clauses.length < 2) {
      clauses.push('Clearing wall corridor');
    }
  }

  let thought: string;
  if (clauses.length > 0) {
    thought = clauses.slice(0, 3).join(' • ');
  } else if (aliveCount === 0) {
    thought = snap.isReloading
      ? 'Sector clear • Reloading weapon'
      : 'Sector clear • Repositioning for next wave';
  } else if (control.fire && snap.magAmmo > 0 && !snap.isReloading) {
    thought = `Engaging target at ${nearZDist.toFixed(1)}m`;
  } else if (Math.abs(control.turnYawRate) > 0.8) {
    thought = `Acquiring threat bearing (${nearZDist.toFixed(1)}m)`;
  } else {
    thought = `Tracking ${aliveCount} hostile${aliveCount > 1 ? 's' : ''} • Nearest ${nearZDist.toFixed(1)}m`;
  }

  return { tactics, thought };
}
