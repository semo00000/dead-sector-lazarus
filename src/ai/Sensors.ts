import type { AABB, PowerUpType, WeaponId } from '../types';
import {
  NN_INPUT_SIZE,
  type AIControlOutput,
  type DiscoveredTacticId,
  type SensorPromptKind,
  type SensorWorldSnapshot,
} from './types';

// Player eye offsets matching PlayerController.ts & env_cuda_squad.py 1:1
export const PLAYER_EYE_OFFSET = 1.65;
export const PLAYER_CROUCH_EYE_OFFSET = 1.05;
export const PLAYER_SLIDE_EYE_OFFSET = 0.82;
export const PLAYER_DOWNED_EYE_OFFSET = 0.55;

// Sensor normalization ranges (meters / counts / m/s)
const LIDAR_MAX_RANGE = 14.0;
const ZGAP_MAX_RANGE = 10.0;
const NEAR_ZOMBIE_MAX_RANGE = 24.0;
const HEAD_ALIGN_MAX_RANGE = 22.0;
const CLOSE_ZOMBIE_RADIUS_SQ = 4.0 * 4.0;
const MID_ZOMBIE_RADIUS_SQ = 9.0 * 9.0;
const BEACON_MAX_RANGE = 28.0;
const DROP_MAX_RANGE = 24.0;
const POINTS_LOG_DENOM = Math.log1p(25000 / 250); // ln(101) covers PaP Tier III (25,000 pts)
const MAX_PLAYER_VEL_NORM = 12.0; // covers 11.8 m/s Stamin-Up tactical slides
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

// Base weapon quality scale [0..1] (combined with PaP Tier via getWeaponPower)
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

/**
 * Monotonic, non-saturating weapon power score in [0..1] covering Tier 0..III & Wonder Weapons.
 * Matched 1:1 with `gpu_trainer/env_cuda.py`.
 */
export function getWeaponPower(id: WeaponId, papTier: number): number {
  const base = WEAPON_QUALITY_BASE[id] ?? 0.3;
  const tier = papTier < 0 ? 0 : papTier > 3 ? 3 : papTier;
  return clamp01(base * 0.7 + tier * 0.1);
}

// Zero-GC scratch buffers for Top-3 zombie selection & 12-sector gap radar
const TOP3_IDX = new Int32Array(3);
const TOP3_D2 = new Float64Array(3);
const ZGAP_SCRATCH = new Float32Array(12);

const TWO_PI = Math.PI * 2.0;
const SECTOR_HALF = Math.PI / 12.0;
const INV_SECTOR_STEP = 6.0 / Math.PI;

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function clamp01(v: number): number {
  return v <= 0 ? 0 : v >= 1 ? 1 : v;
}

/**
 * Fast 2D XZ slab raycast assuming (ndx, ndz) is already a unit direction vector.
 * Height-aware: skips floor/low obstacles below `minY` and high headers above `maxY`.
 */
function raycastColliders2DUnit(
  ox: number,
  oz: number,
  ndx: number,
  ndz: number,
  maxDist: number,
  colliders: AABB[],
  minY = 0.4,
  maxY = 1.9
): number {
  const hasDx = Math.abs(ndx) > 1e-8;
  const hasDz = Math.abs(ndz) > 1e-8;
  const invDx = hasDx ? 1.0 / ndx : 0.0;
  const invDz = hasDz ? 1.0 / ndz : 0.0;

  let closestT = maxDist;

  for (let i = 0; i < colliders.length; i++) {
    const c = colliders[i];
    if (c.maxY <= minY || c.minY >= maxY) continue;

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

  const segMinX = ox < tx ? ox : tx;
  const segMaxX = ox > tx ? ox : tx;
  const segMinZ = oz < tz ? oz : tz;
  const segMaxZ = oz > tz ? oz : tz;

  for (let i = 0; i < colliders.length; i++) {
    const c = colliders[i];
    if (
      c.blocksBullets === false ||
      c.maxY < 0.4 ||
      c.maxX < segMinX ||
      c.minX > segMaxX ||
      c.maxZ < segMinZ ||
      c.minZ > segMaxZ
    ) {
      continue;
    }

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
 * Single-pass height-aware 12-ray egocentric Lidar sweep (every 30°, 6 antipodal ray pairs).
 * Automatically sees through 1.45m crouch/slide maintenance vents when crouched/sliding,
 * and over 0.96m sandbags while airborne! Bit-identical to `env_cuda.py` `_cast_lidar_12()`.
 */
function castLidar12(
  ox: number,
  oz: number,
  fwdX: number,
  fwdZ: number,
  rightX: number,
  rightZ: number,
  maxDist: number,
  lidarMinY: number,
  lidarMaxY: number,
  colliders: AABB[],
  out: Float32Array,
  outOffset: number
): void {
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
    if (c.maxY <= lidarMinY || c.minY >= lidarMaxY) continue;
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
 * Extracts the 168-element egocentric sensory feature vector shared 1:1 between
 * `GameEngine.ts`, `SquadManager.ts`, `HeadlessSim.ts`, and `gpu_trainer/env_cuda_squad.py`.
 * Zero heuristic objective router: the neural network sees raw space, exact [F] prompt,
 * 360-deg zombie gaps, height-aware Lidar, bunker GPS, shared squad telemetry, and raid objectives.
 */
export function extractSensors(
  snap: SensorWorldSnapshot,
  colliders: AABB[],
  out?: Float32Array
): Float32Array {
  const s = out && out.length >= NN_INPUT_SIZE ? out : new Float32Array(NN_INPUT_SIZE);

  const px = snap.playerX;
  const pz = snap.playerZ;
  const eyeOffset = snap.isDowned
    ? PLAYER_DOWNED_EYE_OFFSET
    : snap.isSliding
      ? PLAYER_SLIDE_EYE_OFFSET
      : snap.isCrouching
        ? PLAYER_CROUCH_EYE_OFFSET
        : PLAYER_EYE_OFFSET;
  const eyeY = snap.playerY + eyeOffset;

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
  // Bank 0 (0..19): Self vitals, armor, stance, resources & kinesthetics
  // -------------------------------------------------------------------------
  s[0] = snap.maxHp > 0 ? clamp01(snap.hp / snap.maxHp) : 0;
  s[1] = snap.maxArmor > 0 ? clamp01(snap.armor / snap.maxArmor) : 0;
  s[2] = snap.hitGraceActive ? 1.0 : 0.0;
  s[3] = snap.maxStamina > 0 ? clamp01(snap.stamina / snap.maxStamina) : 0;
  s[4] = snap.magSize > 0 ? clamp01(snap.magAmmo / snap.magSize) : 0;
  s[5] = snap.maxReserve > 0 ? clamp01(snap.reserveAmmo / snap.maxReserve) : 0;
  s[6] = snap.isReloading ? 1.0 : 0.0;
  s[7] = snap.maxGrenades > 0 ? clamp01(snap.grenades / snap.maxGrenades) : 0;
  s[8] = snap.maxMonkeyBombs > 0 ? clamp01(snap.monkeyBombs / snap.maxMonkeyBombs) : 0;
  s[9] = clamp01(Math.log1p(Math.max(0, snap.points) / 250) / POINTS_LOG_DENOM);

  const velRight = snap.playerVx * rightX + snap.playerVz * rightZ;
  const velFwd = snap.playerVx * fwdX + snap.playerVz * fwdZ;
  s[10] = clamp(velRight / MAX_PLAYER_VEL_NORM, -1, 1);
  s[11] = clamp(velFwd / MAX_PLAYER_VEL_NORM, -1, 1);
  s[12] = clamp(snap.playerPitch / MAX_PITCH_NORM, -1, 1);
  s[13] = clamp01(snap.stuckLevel);
  s[14] = snap.isSliding ? 1.0 : 0.0;
  s[15] = snap.isCrouching ? 1.0 : 0.0;
  s[16] = snap.isGrounded ? 1.0 : 0.0;
  s[17] = snap.slideReady ? 1.0 : 0.0;
  s[18] = snap.hasJuggernog ? 1.0 : 0.0;
  s[19] = snap.hasPhdSlider ? 1.0 : 0.0;

  // -------------------------------------------------------------------------
  // Bank 1 (20..43): Top-3 nearest living zombies x 8 features
  // + Bank 3 (56..67): 360-deg 12-sector Zombie-Gap / Threat-Density Radar
  // + Bank 4 (68..70): Head Align, Close Z, Mid Z
  // -------------------------------------------------------------------------
  const zombies = snap.zombies;
  TOP3_IDX[0] = -1;
  TOP3_IDX[1] = -1;
  TOP3_IDX[2] = -1;
  TOP3_D2[0] = Infinity;
  TOP3_D2[1] = Infinity;
  TOP3_D2[2] = Infinity;
  ZGAP_SCRATCH.fill(0);

  let closeCount = 0;
  let midCount = 0;
  let bestHeadAlign = 0;
  const zgapMaxSq = ZGAP_MAX_RANGE * ZGAP_MAX_RANGE;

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

    // 360-deg 12-sector Zombie-Gap Radar (aligned 1:1 with 12 Lidar rays!)
    if (distSq <= zgapMaxSq) {
      const horizDist = Math.sqrt(distSq);
      const localRight = dx * rightX + dz * rightZ;
      const localFwd = dx * fwdX + dz * fwdZ;
      let ang = Math.atan2(localRight, localFwd);
      if (ang < 0) ang += TWO_PI;
      const sector = Math.floor((ang + SECTOR_HALF) * INV_SECTOR_STEP) % 12;
      const proximity = 1.0 - horizDist / ZGAP_MAX_RANGE;
      ZGAP_SCRATCH[sector] += proximity * Math.sqrt(proximity);
    }

    // 3D camera ray alignment against zombie head (strict 3D wall-occluded LOS!)
    if (distSq <= HEAD_ALIGN_MAX_RANGE * HEAD_ALIGN_MAX_RANGE) {
      const dy = z.headY - eyeY;
      const dist3DSq = distSq + dy * dy;
      if (dist3DSq > 1e-8) {
        const proj = dx * lookX + dy * lookY + dz * lookZ;
        if (proj > 0 && proj * proj > 0.0625 * dist3DSq) {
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

  // Populate Bank 1: Top-3 zombie slots (20..43)
  for (let k = 0; k < 3; k++) {
    const base = 20 + k * 8;
    const zIdx = TOP3_IDX[k];
    if (zIdx >= 0) {
      const z = zombies[zIdx];
      const dx = z.x - px;
      const dz = z.z - pz;
      const horizDist = Math.sqrt(TOP3_D2[k]);
      const invDist = horizDist > 1e-4 ? 1.0 / horizDist : 0.0;
      const localRight = clamp((dx * rightX + dz * rightZ) * invDist, -1, 1);
      const localFwd = clamp((dx * fwdX + dz * fwdZ) * invDist, -1, 1);

      const yawErr = Math.atan2(-localRight, localFwd) / Math.PI;
      const targetPitch = Math.atan2(z.headY - eyeY, Math.max(horizDist, 0.25));
      const pitchErr = clamp(targetPitch - snap.playerPitch, -1, 1);
      const los = hasHeadLineOfSight3D(px, eyeY, pz, z.x, z.headY, z.z, colliders) ? 1.0 : 0.0;
      const spdNorm = clamp01(z.speed / MAX_ZOMBIE_SPEED_NORM);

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

  // -------------------------------------------------------------------------
  // Bank 2 (44..55): Height-aware 12-ray egocentric Wall Lidar (every 30°)
  // -------------------------------------------------------------------------
  const lidarMinY = snap.playerY + 0.4;
  const lidarMaxY = snap.playerY + (snap.isSliding ? 1.08 : snap.isCrouching ? 1.25 : 1.9);
  castLidar12(
    px,
    pz,
    fwdX,
    fwdZ,
    rightX,
    rightZ,
    LIDAR_MAX_RANGE,
    lidarMinY,
    lidarMaxY,
    colliders,
    s,
    44
  );

  // -------------------------------------------------------------------------
  // Bank 3 (56..67): 360-deg 12-sector Zombie-Gap / Threat-Density Radar
  // -------------------------------------------------------------------------
  for (let k = 0; k < 12; k++) {
    s[56 + k] = clamp01(ZGAP_SCRATCH[k]);
  }

  // -------------------------------------------------------------------------
  // Bank 4 (68..79): Combat, loadout & world state
  // -------------------------------------------------------------------------
  s[68] = clamp01(bestHeadAlign);
  s[69] = clamp01(closeCount / 6.0);
  s[70] = clamp01(midCount / 12.0);
  s[71] = snap.powerOn ? 1.0 : 0.0;
  s[72] = getWeaponPower(snap.activeWeaponId, snap.activeWeaponPapTier);
  s[73] = clamp01(snap.activeWeaponPapTier / 3.0);
  s[74] =
    snap.altWeaponHasAmmo && snap.altWeaponId
      ? getWeaponPower(snap.altWeaponId, snap.altWeaponPapTier ?? 0)
      : snap.altWeaponHasAmmo
        ? 0.3
        : 0.0;
  s[75] = clamp01(snap.ownedPerks.size / 8.0);
  s[76] = snap.bossActive ? 1.0 : 0.0;
  s[77] = snap.monkeyActive ? 1.0 : 0.0;
  s[78] = clamp01(snap.round / 25.0);
  s[79] = snap.claimReady ? 1.0 : 0.0;

  // -------------------------------------------------------------------------
  // Bank 5 (80..91): Exact [F] Prompt-In-Front-Of-Me
  // -------------------------------------------------------------------------
  const pr = snap.activePrompt;
  const hasPr = pr.kind !== 'none';
  s[80] = hasPr ? 1.0 : 0.0;
  s[81] = hasPr && pr.canAfford ? 1.0 : 0.0;
  s[82] = hasPr ? clamp01(Math.log1p(Math.max(0, pr.cost) / 250) / POINTS_LOG_DENOM) : 0.0;
  s[83] = pr.kind === 'door' ? 1.0 : 0.0;
  s[84] = pr.kind === 'power' || pr.kind === 'relay' ? 1.0 : 0.0;
  s[85] = pr.kind === 'perk' ? 1.0 : 0.0;
  s[86] = pr.kind === 'pap' ? 1.0 : 0.0;
  s[87] = pr.kind === 'armor_bench' ? 1.0 : 0.0;
  s[88] = pr.kind === 'ammo_refill' ? 1.0 : 0.0;
  s[89] = pr.kind === 'wallbuy_gun' ? 1.0 : 0.0;
  s[90] = pr.kind === 'mysterybox' || pr.kind === 'revive' || pr.kind === 'corridor_trap' ? 1.0 : 0.0;
  s[91] = hasPr ? clamp(pr.weaponDelta, -1, 1) : 0.0;

  // -------------------------------------------------------------------------
  // Bank 6 (92..111): Unbiased Bunker GPS, door state & raw proximity beacons
  // -------------------------------------------------------------------------
  s[92] = clamp(px / 40.0, -1, 1);
  s[93] = clamp((pz + 12.0) / 36.0, -1, 1);
  s[94] = sinY;
  s[95] = cosY;

  for (let d = 0; d < 6; d++) {
    s[96 + d] = (snap.doorMask & (1 << d)) !== 0 ? 1.0 : 0.0;
  }

  // Nearest Power-Up Drop (102..104)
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
    s[102] = clamp01(dropDist / DROP_MAX_RANGE);
    s[103] = clamp((nearDropDx * rightX + nearDropDz * rightZ) * invDrop, -1, 1);
    s[104] = clamp((nearDropDx * fwdX + nearDropDz * fwdZ) * invDrop, -1, 1);
  } else {
    s[102] = 1.0;
    s[103] = 0.0;
    s[104] = 0.0;
  }

  // Nearest Closed Border Door (105..107) — purely closest Euclidean geometry!
  const doors = snap.borderDoors;
  let nearDoorDistSq = Infinity;
  let nearDoorDx = 0;
  let nearDoorDz = 0;
  for (let i = 0; i < doors.length; i++) {
    const d = doors[i];
    const ddx = d.x - px;
    const ddz = d.z - pz;
    const dSq = ddx * ddx + ddz * ddz;
    if (dSq < nearDoorDistSq) {
      nearDoorDistSq = dSq;
      nearDoorDx = ddx;
      nearDoorDz = ddz;
    }
  }
  if (nearDoorDistSq < Infinity) {
    const doorDist = Math.sqrt(nearDoorDistSq);
    const invD = doorDist > 1e-4 ? 1.0 / doorDist : 0.0;
    s[105] = clamp01(doorDist / BEACON_MAX_RANGE);
    s[106] = clamp((nearDoorDx * rightX + nearDoorDz * rightZ) * invD, -1, 1);
    s[107] = clamp((nearDoorDx * fwdX + nearDoorDz * fwdZ) * invD, -1, 1);
  } else {
    s[105] = 1.0;
    s[106] = 0.0;
    s[107] = 0.0;
  }

  // Nearest Available Upgrade Station (108..110) — purely closest Euclidean geometry!
  const stations = snap.availableStations;
  let nearStnDistSq = Infinity;
  let nearStnDx = 0;
  let nearStnDz = 0;
  for (let i = 0; i < stations.length; i++) {
    const st = stations[i];
    const ddx = st.x - px;
    const ddz = st.z - pz;
    const dSq = ddx * ddx + ddz * ddz;
    if (dSq < nearStnDistSq) {
      nearStnDistSq = dSq;
      nearStnDx = ddx;
      nearStnDz = ddz;
    }
  }
  if (nearStnDistSq < Infinity) {
    const stnDist = Math.sqrt(nearStnDistSq);
    const invS = stnDist > 1e-4 ? 1.0 / stnDist : 0.0;
    s[108] = clamp01(stnDist / BEACON_MAX_RANGE);
    s[109] = clamp((nearStnDx * rightX + nearStnDz * rightZ) * invS, -1, 1);
    s[110] = clamp((nearStnDx * fwdX + nearStnDz * fwdZ) * invS, -1, 1);
  } else {
    s[108] = 1.0;
    s[109] = 0.0;
    s[110] = 0.0;
  }

  // Vertical elevation Y (111) — tracks jumps and crate vaulting
  s[111] = clamp01(snap.playerY / 1.5);

  // -------------------------------------------------------------------------
  // Bank 7 (112..149): Squad Role, Self Status & 3 Teammates x 10 Shared Tactical Sensors
  // -------------------------------------------------------------------------
  const role = snap.squadRole ?? 'alpha';
  s[112] = role === 'alpha' ? 1.0 : 0.0;
  s[113] = role === 'bravo' ? 1.0 : 0.0;
  s[114] = role === 'charlie' ? 1.0 : 0.0;
  s[115] = role === 'delta' ? 1.0 : 0.0;
  s[116] = clamp01(snap.fieldUpgradeCharge ?? 0.0);
  s[117] = snap.fieldUpgradeActive ? 1.0 : 0.0;
  s[118] = snap.isDowned ? 1.0 : 0.0;
  s[119] = clamp01((snap.ownZoneIndex ?? 0) / 5.0);

  const mates = snap.teammates ?? [];
  for (let m = 0; m < 3; m++) {
    const base = 120 + m * 10;
    if (m < mates.length) {
      const tm = mates[m];
      const mdx = tm.x - px;
      const mdz = tm.z - pz;
      const mDist = Math.sqrt(mdx * mdx + mdz * mdz);
      const invM = mDist > 1e-4 ? 1.0 / mDist : 0.0;
      s[base] = clamp01(mDist / 45.0);
      s[base + 1] = clamp((mdx * rightX + mdz * rightZ) * invM, -1, 1);
      s[base + 2] = clamp((mdx * fwdX + mdz * fwdZ) * invM, -1, 1);
      s[base + 3] = tm.isDowned ? -1.0 : clamp(tm.hpRatio, 0.0, 1.0);
      s[base + 4] = clamp01(Math.log1p(Math.max(0, tm.points ?? 0) / 250) / POINTS_LOG_DENOM);
      s[base + 5] = clamp01(tm.fieldCharge ?? 0.0);
      s[base + 6] = tm.fieldActive ? 1.0 : 0.0;
      s[base + 7] = tm.isReloading ? 1.0 : 0.0;
      s[base + 8] = clamp01(tm.threatPressure ?? 0.0);
      s[base + 9] = tm.isDowned ? clamp01(tm.bleedoutRatio ?? 0.0) : 0.0;
    } else {
      s[base] = 1.0;
      s[base + 1] = 0.0;
      s[base + 2] = 0.0;
      s[base + 3] = 0.0;
      s[base + 4] = 0.0;
      s[base + 5] = 0.0;
      s[base + 6] = 0.0;
      s[base + 7] = 0.0;
      s[base + 8] = 0.0;
      s[base + 9] = 0.0;
    }
  }

  // -------------------------------------------------------------------------
  // Bank 8 (150..167): 3-Step Mission, All 3 Containment Relays, Boss HP/Phase & Hazards
  // -------------------------------------------------------------------------
  s[150] = clamp01(snap.missionStage ?? 0.0);
  if (snap.missionTarget) {
    const odx = snap.missionTarget.x - px;
    const odz = snap.missionTarget.z - pz;
    const oDist = Math.sqrt(odx * odx + odz * odz);
    const invO = oDist > 1e-4 ? 1.0 / oDist : 0.0;
    s[151] = clamp01(oDist / 45.0);
    s[152] = clamp((odx * rightX + odz * rightZ) * invO, -1, 1);
    s[153] = clamp((odx * fwdX + odz * fwdZ) * invO, -1, 1);
  } else {
    s[151] = 1.0;
    s[152] = 0.0;
    s[153] = 0.0;
  }

  const relays = snap.relays ?? [];
  for (let r = 0; r < 3; r++) {
    const base = 154 + r * 3;
    if (r < relays.length) {
      const rel = relays[r];
      const rDist = Math.hypot(rel.x - px, rel.z - pz);
      s[base] = clamp01(rel.state / 3.0);
      s[base + 1] = clamp01(rel.progress);
      s[base + 2] = clamp01(rDist / 45.0);
    } else {
      s[base] = 0.0;
      s[base + 1] = 0.0;
      s[base + 2] = 1.0;
    }
  }

  s[163] = clamp01(snap.bossPhaseNorm ?? 0.0);
  s[164] = clamp01(snap.bossHpRatio ?? 0.0);
  s[165] = clamp01(snap.inHazardZone ?? 0.0);
  s[166] = clamp01(snap.shockwaveIncoming ?? 0.0);
  s[167] = clamp01(snap.corridorTrapReady ?? 0.0);

  return s;
}

/**
 * Zero-allocation variant of decodeOutputsToControl() that writes directly into `target`.
 */
export function decodeOutputsToControlInto(
  outputs: Float32Array,
  target: AIControlOutput
): AIControlOutput {
  target.moveForward = clamp(Number.isFinite(outputs[0]) ? outputs[0] : 0, -1, 1);
  target.moveStrafe = clamp(Number.isFinite(outputs[1]) ? outputs[1] : 0, -1, 1);
  target.turnYawRate = clamp(Number.isFinite(outputs[2]) ? outputs[2] : 0, -1, 1) * MAX_TURN_YAW_RATE;
  target.aimPitchRate = clamp(Number.isFinite(outputs[3]) ? outputs[3] : 0, -1, 1) * MAX_AIM_PITCH_RATE;
  target.sprint = outputs[4] > 0.5;
  target.fire = outputs[5] > 0.5;
  target.ads = outputs[6] > 0.5;
  target.reload = outputs[7] > 0.5;
  target.knife = outputs[8] > 0.5;
  target.interact = outputs[9] > 0.5;
  target.grenade = outputs[10] > 0.5;
  target.switchWeapon = outputs[11] > 0.5;
  target.jump = outputs[12] > 0.5;
  target.crouchSlide = outputs[13] > 0.5;
  target.monkeyBomb = outputs[14] > 0.5;
  target.fieldUpgrade = outputs[15] > 0.5;
  return target;
}

/**
 * Decodes the 16 raw neural network output activations into full human + squad controller commands.
 */
export function decodeOutputsToControl(outputs: Float32Array): AIControlOutput {
  return decodeOutputsToControlInto(outputs, {
    moveForward: 0,
    moveStrafe: 0,
    turnYawRate: 0,
    aimPitchRate: 0,
    sprint: false,
    fire: false,
    ads: false,
    reload: false,
    knife: false,
    interact: false,
    grenade: false,
    switchWeapon: false,
    jump: false,
    crouchSlide: false,
    monkeyBomb: false,
    fieldUpgrade: false,
  });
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

function classifyPromptTactic(kind: SensorPromptKind): {
  tactic: DiscoveredTacticId;
  label: string;
} {
  switch (kind) {
    case 'door':
      return { tactic: 'sector_expansion', label: 'Sector Door' };
    case 'power':
      return { tactic: 'power_perk_rush', label: 'Power Switch' };
    case 'perk':
      return { tactic: 'power_perk_rush', label: 'Perk Machine' };
    case 'pap':
      return { tactic: 'weapon_upgrade', label: 'Pack-a-Punch' };
    case 'armor_bench':
      return { tactic: 'armor_breakthrough', label: 'Armor / Tactical Bench' };
    case 'ammo_refill':
      return { tactic: 'weapon_upgrade', label: 'Ammo Cache' };
    case 'wallbuy_gun':
      return { tactic: 'weapon_upgrade', label: 'Wall Weapon' };
    case 'mysterybox':
      return { tactic: 'weapon_upgrade', label: 'Mystery Box' };
    case 'relay':
      return { tactic: 'relay_override', label: 'Containment Relay' };
    case 'corridor_trap':
      return { tactic: 'crowd_grenade', label: 'Corridor Arc-Trap' };
    case 'revive':
      return { tactic: 'squad_revive', label: 'Revive Squadmate' };
    default:
      return { tactic: 'sector_expansion', label: 'Interactable' };
  }
}

/**
 * Interprets the 112-dim sensory vector + 15-action neural motor command to identify which
 * emergent survival tactics the GRU-256 policy is actively executing.
 */
export function detectActiveTactics(
  snap: SensorWorldSnapshot,
  inputs: Float32Array,
  control: AIControlOutput
): { tactics: DiscoveredTacticId[]; thought: string } {
  const tactics: DiscoveredTacticId[] = [];
  const clauses: string[] = [];

  const nearZDist = inputs[20] * NEAR_ZOMBIE_MAX_RANGE;
  const nearZRight = inputs[21];
  const nearZFwd = inputs[22];
  const headAlign = inputs[68];

  const lidarFwd = inputs[44];
  const lidarFR = inputs[45];
  const lidarRight = inputs[47];
  const lidarLeft = inputs[53];
  const lidarFL = inputs[55];

  const dropDist = inputs[102] * DROP_MAX_RANGE;
  const dropRight = inputs[103];
  const dropFwd = inputs[104];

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

  // 1. Tactical Slide / PhD Slider Shockwave
  if (snap.isSliding || (control.crouchSlide && control.sprint && snap.slideReady)) {
    tactics.push('tactical_slide');
    clauses.push(
      snap.hasPhdSlider && nearZDist < 4.5 ? 'PhD Slider shockwave breach' : 'Tactical sprint-slide'
    );
  }

  // 2. Crouch Vent Escape
  if (snap.isCrouching && !snap.isSliding && moveMag > 0.25) {
    tactics.push('vent_escape');
    clauses.push('Crouch-vent maneuver');
  }

  // 3. Monkey Bomb Decoy
  if ((control.monkeyBomb && snap.monkeyBombs > 0) || snap.monkeyActive) {
    tactics.push('monkey_decoy');
    clauses.push(snap.monkeyActive ? 'Exploiting Monkey Bomb lure' : 'Deploying Monkey Bomb decoy');
  }

  // 3b. Squad Field Upgrade / Raid Boss Hazard Dodge / Revive
  if (control.fieldUpgrade && (snap.fieldUpgradeCharge ?? 0) >= 0.99) {
    tactics.push('field_upgrade_clutch');
    clauses.push('Deploying Squad Field Upgrade');
  }
  if ((snap.inHazardZone ?? 0) > 0.2 || (snap.shockwaveIncoming ?? 0) > 0.2) {
    if (control.jump || snap.isSliding || moveMag > 0.45) {
      tactics.push('boss_hazard_dodge');
      clauses.push(
        (snap.shockwaveIncoming ?? 0) > 0.2 ? 'Jumping Warden shockwave' : 'Evading Boss Plasma Pillar'
      );
    }
  }

  // 4. Armor / I-Frame Breakthrough
  if (
    (snap.hitGraceActive || (snap.armor > 0 && closeCount >= 2)) &&
    moveMag > 0.45 &&
    (control.sprint || snap.isSliding || control.jump)
  ) {
    tactics.push('armor_breakthrough');
    clauses.push('Armor-tank gap breakthrough');
  }

  // 5. Horde Kiting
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

  // 6. Headshot Precision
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

  // 7. Knife Economy
  if (control.knife && aliveCount > 0 && nearZDist <= 3.2) {
    tactics.push('knife_economy');
    clauses.push(`Knifing close threat (${nearZDist.toFixed(1)}m)`);
  }

  // 8. Crowd Grenade
  if (control.grenade && snap.grenades > 0 && (midCount >= 2 || closeCount >= 2)) {
    tactics.push('crowd_grenade');
    clauses.push(`Fragging cluster of ${Math.max(closeCount, midCount)}`);
  }

  // 9. Safe Reload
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

  // 10. Power-Up Intercept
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

  // 11. Active Prompt Activation (100% net-decided!)
  if (control.interact && snap.activePrompt.kind !== 'none' && snap.activePrompt.canAfford) {
    const { tactic, label } = classifyPromptTactic(snap.activePrompt.kind);
    if (!tactics.includes(tactic)) tactics.push(tactic);
    clauses.push(`Activating ${snap.activePrompt.label ?? label}`);
  }

  // 12. Wall Avoidance
  const frontBlocked = Math.min(lidarFwd, lidarFR, lidarFL) < 0.22;
  const leftTight = lidarLeft < 0.16 && control.moveStrafe > 0.2;
  const rightTight = lidarRight < 0.16 && control.moveStrafe < -0.2;
  if (
    (frontBlocked &&
      (control.moveForward < 0.3 ||
        Math.abs(control.turnYawRate) > 0.6 ||
        Math.abs(control.moveStrafe) > 0.3 ||
        control.jump ||
        control.crouchSlide)) ||
    leftTight ||
    rightTight
  ) {
    tactics.push('wall_avoidance');
    if (clauses.length < 2) {
      clauses.push('Navigating tight corridor');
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
    thought = `Scanning 360° gap radar (${nearZDist.toFixed(1)}m)`;
  } else {
    thought = `Tracking ${aliveCount} hostile${aliveCount > 1 ? 's' : ''} • Nearest ${nearZDist.toFixed(1)}m`;
  }

  return { tactics, thought };
}
