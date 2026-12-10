import type { AABB, PowerUpType } from '../types';
import {
  NN_INPUT_SIZE,
  type AIControlOutput,
  type DiscoveredTacticId,
  type SensorWorldSnapshot,
} from './types';

// Player eye offset matching PlayerController.ts STANDING_EYE (1.65m above feet Y)
const PLAYER_EYE_OFFSET = 1.65;

// Sensor normalization ranges (meters / counts)
const LIDAR_MAX_RANGE = 14.0;
const NEAR_ZOMBIE_MAX_RANGE = 24.0;
const HEAD_ALIGN_MAX_RANGE = 22.0;
const THREAT_REPULSION_MAX_RANGE = 14.0;
const CLOSE_ZOMBIE_RADIUS_SQ = 4.0 * 4.0;
const MID_ZOMBIE_RADIUS_SQ = 9.0 * 9.0;
const OBJ_MAX_RANGE = 28.0;
const DROP_MAX_RANGE = 24.0;
const POINTS_LOG_DENOM = Math.log1p(10000 / 250); // ln(41): 500pts ~0.30, 2500pts ~0.65, 5000pts ~0.82, 10000pts = 1.0

const SQRT1_2 = Math.SQRT1_2;

// Output decoding rates (matching PlayerController yaw/pitch conventions)
const MAX_TURN_YAW_RATE = 4.4; // rad/s
const MAX_AIM_PITCH_RATE = 2.4; // rad/s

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
 * Checks whether eye-level bullet line-of-sight between player and a zombie head is clear.
 * Allows shooting over 0.8m window sills and low 1.0m sandbags while rejecting solid walls & closed doors.
 */
function hasHeadLineOfSight(
  ox: number,
  oz: number,
  ndx: number,
  ndz: number,
  targetDist: number,
  colliders: AABB[]
): boolean {
  const checkDist = targetDist - 0.15;
  if (checkDist <= 0.1) return true;

  const hasDx = Math.abs(ndx) > 1e-8;
  const hasDz = Math.abs(ndz) > 1e-8;
  const invDx = hasDx ? 1.0 / ndx : 0.0;
  const invDz = hasDz ? 1.0 / ndz : 0.0;

  for (let i = 0; i < colliders.length; i++) {
    const c = colliders[i];
    // Only full walls, pillars, and closed doors block eye-height shots
    if (c.blocksBullets === false || c.maxY < 1.45 || c.minY > 1.8) continue;

    let tmin = 0.0;
    let tmax = checkDist;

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

    if (tmin >= 0.0 && tmin < checkDist) {
      return false;
    }
  }

  return true;
}

/**
 * Selects the highest-value tactical interactable from a SensorWorldSnapshot.
 * Returns the array index (or -1 if none have positive priority).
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
      if (affordable && dist <= 3.2) {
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
 * Single-pass 8-ray Lidar sweep over colliders with range AABB culling.
 * Produces bit-identical results to calling raycastColliders2DUnit 8 times,
 * while reading each collider's bounds once and skipping out-of-range boxes immediately.
 */
function castLidar8(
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
  const frX = (fwdX + rightX) * SQRT1_2;
  const frZ = (fwdZ + rightZ) * SQRT1_2;
  const flX = (fwdX - rightX) * SQRT1_2;
  const flZ = (fwdZ - rightZ) * SQRT1_2;

  // Opposite ray pairs share invDx/invDz magnitudes (just negated):
  // Pair 0: ray 0 (+fwd) & ray 4 (-fwd)
  // Pair 1: ray 1 (+fr)  & ray 5 (-fr)
  // Pair 2: ray 2 (+rgt) & ray 6 (-rgt)
  // Pair 3: ray 7 (+fl)  & ray 3 (-fl)
  const has0X = Math.abs(fwdX) > 1e-8;
  const has0Z = Math.abs(fwdZ) > 1e-8;
  const inv0X = has0X ? 1.0 / fwdX : 0.0;
  const inv0Z = has0Z ? 1.0 / fwdZ : 0.0;

  const has1X = Math.abs(frX) > 1e-8;
  const has1Z = Math.abs(frZ) > 1e-8;
  const inv1X = has1X ? 1.0 / frX : 0.0;
  const inv1Z = has1Z ? 1.0 / frZ : 0.0;

  const has2X = Math.abs(rightX) > 1e-8;
  const has2Z = Math.abs(rightZ) > 1e-8;
  const inv2X = has2X ? 1.0 / rightX : 0.0;
  const inv2Z = has2Z ? 1.0 / rightZ : 0.0;

  const has3X = Math.abs(flX) > 1e-8;
  const has3Z = Math.abs(flZ) > 1e-8;
  const inv3X = has3X ? 1.0 / flX : 0.0;
  const inv3Z = has3Z ? 1.0 / flZ : 0.0;

  let d0 = maxDist; // Fwd
  let d1 = maxDist; // F-R
  let d2 = maxDist; // Right
  let d3 = maxDist; // B-R (-fl)
  let d4 = maxDist; // Back (-fwd)
  let d5 = maxDist; // B-L (-fr)
  let d6 = maxDist; // Left (-right)
  let d7 = maxDist; // F-L (+fl)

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

    // Pair 0: Fwd (+fwd) & Back (-fwd)
    if ((has0X || inX) && (has0Z || inZ)) {
      let txMin = -Infinity;
      let txMax = Infinity;
      if (has0X) {
        const a = dxMin * inv0X;
        const b = dxMax * inv0X;
        if (a <= b) {
          txMin = a;
          txMax = b;
        } else {
          txMin = b;
          txMax = a;
        }
      }
      let tzMin = -Infinity;
      let tzMax = Infinity;
      if (has0Z) {
        const a = dzMin * inv0Z;
        const b = dzMax * inv0Z;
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
        // Opposite ray (-fwd) has interval [-exit, -enter]
        if (enter <= 0 && -exit < d4) {
          const hit = -exit > 0 ? -exit : 0;
          if (hit < d4) d4 = hit;
        }
      }
    }

    // Pair 1: F-R (+fr) & B-L (-fr)
    if ((has1X || inX) && (has1Z || inZ)) {
      let txMin = -Infinity;
      let txMax = Infinity;
      if (has1X) {
        const a = dxMin * inv1X;
        const b = dxMax * inv1X;
        if (a <= b) {
          txMin = a;
          txMax = b;
        } else {
          txMin = b;
          txMax = a;
        }
      }
      let tzMin = -Infinity;
      let tzMax = Infinity;
      if (has1Z) {
        const a = dzMin * inv1Z;
        const b = dzMax * inv1Z;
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
        if (enter <= 0 && -exit < d5) {
          const hit = -exit > 0 ? -exit : 0;
          if (hit < d5) d5 = hit;
        }
      }
    }

    // Pair 2: Right (+right) & Left (-right)
    if ((has2X || inX) && (has2Z || inZ)) {
      let txMin = -Infinity;
      let txMax = Infinity;
      if (has2X) {
        const a = dxMin * inv2X;
        const b = dxMax * inv2X;
        if (a <= b) {
          txMin = a;
          txMax = b;
        } else {
          txMin = b;
          txMax = a;
        }
      }
      let tzMin = -Infinity;
      let tzMax = Infinity;
      if (has2Z) {
        const a = dzMin * inv2Z;
        const b = dzMax * inv2Z;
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
        if (enter <= 0 && -exit < d6) {
          const hit = -exit > 0 ? -exit : 0;
          if (hit < d6) d6 = hit;
        }
      }
    }

    // Pair 3: F-L (+fl) & B-R (-fl)
    if ((has3X || inX) && (has3Z || inZ)) {
      let txMin = -Infinity;
      let txMax = Infinity;
      if (has3X) {
        const a = dxMin * inv3X;
        const b = dxMax * inv3X;
        if (a <= b) {
          txMin = a;
          txMax = b;
        } else {
          txMin = b;
          txMax = a;
        }
      }
      let tzMin = -Infinity;
      let tzMax = Infinity;
      if (has3Z) {
        const a = dzMin * inv3Z;
        const b = dzMax * inv3Z;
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
        if (exit >= 0 && enter < d7) {
          const hit = enter > 0 ? enter : 0;
          if (hit < d7) d7 = hit;
        }
        if (enter <= 0 && -exit < d3) {
          const hit = -exit > 0 ? -exit : 0;
          if (hit < d3) d3 = hit;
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
}

/**
 * Fast 2D XZ slab raycast against world AABB colliders.
 * Ignores floor slabs (maxY < 0.4) and high door lintels/headers (minY > 2.0).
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
 * Extracts the 32-element egocentric sensory feature vector shared identically between
 * HeadlessSim and the live 3D GameEngine.
 *
 * Conventions (verified against PlayerController.ts):
 * - `snap.playerY` is player feet Y (0 on bunker floor); eye height is `playerY + 1.65`.
 * - Forward unit vector in XZ: `(-sin(yaw), -cos(yaw))`.
 * - Right unit vector in XZ: `(cos(yaw), -sin(yaw))`.
 * - Relative bearing: `sin(relAngle) = dotRight / dist` (+1 right, -1 left),
 *                     `cos(relAngle) = dotFwd / dist` (+1 ahead, -1 behind).
 * - Threat Vec X/Z: inverse-distance-squared repulsion away from nearby threats in local (right, fwd) axes.
 *
 * Pass a reusable `out` Float32Array(32) for zero heap allocations during training/runtime.
 */
export function extractSensors(
  snap: SensorWorldSnapshot,
  colliders: AABB[],
  out?: Float32Array
): Float32Array {
  const s = out && out.length >= NN_INPUT_SIZE ? out : new Float32Array(NN_INPUT_SIZE);

  // -------------------------------------------------------------------------
  // 0..7: Self vitals & weapon state
  // -------------------------------------------------------------------------
  s[0] = snap.maxHp > 0 ? clamp01(snap.hp / snap.maxHp) : 0;
  s[1] = snap.hasJuggernog ? 1 : 0;
  s[2] = snap.maxStamina > 0 ? clamp01(snap.stamina / snap.maxStamina) : 0;
  s[3] = snap.magSize > 0 ? clamp01(snap.magAmmo / snap.magSize) : 0;
  s[4] = snap.maxReserve > 0 ? clamp01(snap.reserveAmmo / snap.maxReserve) : 0;
  s[5] = snap.isReloading ? 1 : 0;
  s[6] = snap.maxGrenades > 0 ? clamp01(snap.grenades / snap.maxGrenades) : 0;
  s[7] = clamp01(Math.log1p(Math.max(0, snap.points) / 250) / POINTS_LOG_DENOM);

  // Egocentric player frame (PlayerController.ts convention)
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
  // 8..15: Threat radar & 3D head-alignment lock
  // -------------------------------------------------------------------------
  const zombies = snap.zombies;
  let nearestDistSq = Infinity;
  let nearestDx = 0;
  let nearestDz = 0;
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

    if (distSq < nearestDistSq) {
      nearestDistSq = distSq;
      nearestDx = dx;
      nearestDz = dz;
    }

    if (distSq <= CLOSE_ZOMBIE_RADIUS_SQ) closeCount++;
    if (distSq <= MID_ZOMBIE_RADIUS_SQ) midCount++;

    const horizDist = Math.sqrt(distSq);

    // Inverse-distance-squared repulsion away from nearby threats in player-local space
    if (distSq <= repulsionMaxSq) {
      const invDist = horizDist > 1e-4 ? 1.0 / horizDist : 0.0;
      const localRight = (dx * rightX + dz * rightZ) * invDist;
      const localFwd = (dx * fwdX + dz * fwdZ) * invDist;
      const weight = 1.0 / (distSq + 0.6);
      repulseRight -= localRight * weight;
      repulseFwd -= localFwd * weight;
    }

    // 3D camera ray alignment against zombie head (lazy eye-height LOS check)
    if (horizDist <= HEAD_ALIGN_MAX_RANGE) {
      const dy = z.headY - eyeY;
      const dist3DSq = distSq + dy * dy;
      const dist3D = Math.sqrt(dist3DSq);
      if (dist3D > 1e-4) {
        const proj = dx * lookX + dy * lookY + dz * lookZ;
        if (proj > 0 && proj / dist3D > 0.25) {
          const perpSq = Math.max(0.0, dist3DSq - proj * proj);
          const sigma = 0.38 + z.bodyRadius * 0.22;
          const align = Math.exp(-perpSq / (sigma * sigma));
          if (align > bestHeadAlign) {
            const invHoriz = horizDist > 1e-4 ? 1.0 / horizDist : 0.0;
            if (
              horizDist <= 0.5 ||
              hasHeadLineOfSight(px, pz, dx * invHoriz, dz * invHoriz, horizDist, colliders)
            ) {
              bestHeadAlign = align;
            }
          }
        }
      }
    }
  }

  if (nearestDistSq < Infinity) {
    const nearestDist = Math.sqrt(nearestDistSq);
    const invNearest = nearestDist > 1e-4 ? 1.0 / nearestDist : 0.0;
    s[8] = clamp01(nearestDist / NEAR_ZOMBIE_MAX_RANGE);
    s[9] = clamp((nearestDx * rightX + nearestDz * rightZ) * invNearest, -1, 1);
    s[10] = clamp((nearestDx * fwdX + nearestDz * fwdZ) * invNearest, -1, 1);
    s[11] = clamp01(bestHeadAlign);
  } else {
    s[8] = 1.0;
    s[9] = 0.0;
    s[10] = 0.0;
    s[11] = 0.0;
  }

  s[12] = clamp01(closeCount / 5.0);
  s[13] = clamp01(midCount / 10.0);

  const repulseMag = Math.sqrt(repulseRight * repulseRight + repulseFwd * repulseFwd);
  if (repulseMag > 1e-6) {
    const repulseScale = Math.tanh(repulseMag * 1.4) / repulseMag;
    s[14] = clamp(repulseRight * repulseScale, -1, 1);
    s[15] = clamp(repulseFwd * repulseScale, -1, 1);
  } else {
    s[14] = 0.0;
    s[15] = 0.0;
  }

  // -------------------------------------------------------------------------
  // 16..23: 8-ray egocentric Lidar (Fwd, F-R, Right, B-R, Back, B-L, Left, F-L)
  // -------------------------------------------------------------------------
  castLidar8(px, pz, fwdX, fwdZ, rightX, rightZ, LIDAR_MAX_RANGE, colliders, s, 16);

  // -------------------------------------------------------------------------
  // 24..28: Highest-priority / usable tactical objective (door, power, perk, weapon, PaP)
  // -------------------------------------------------------------------------
  const bestObjIdx = findBestInteractableIndex(snap);
  if (bestObjIdx >= 0) {
    const obj = snap.interactables[bestObjIdx];
    const odx = obj.x - px;
    const odz = obj.z - pz;
    const odist = Math.sqrt(odx * odx + odz * odz);
    const invOdist = odist > 1e-4 ? 1.0 / odist : 0.0;

    s[24] = clamp01(odist / OBJ_MAX_RANGE);
    s[25] = clamp((odx * rightX + odz * rightZ) * invOdist, -1, 1);
    s[26] = clamp((odx * fwdX + odz * fwdZ) * invOdist, -1, 1);

    const affordable = snap.points >= obj.cost;
    if (snap.promptAffordable || (obj.canUseNow && affordable && odist <= 3.2)) {
      s[27] = 1.0;
    } else if (affordable) {
      s[27] = 0.5;
    } else {
      s[27] = 0.0;
    }
    s[28] = clamp01(obj.priority);
  } else {
    s[24] = 1.0;
    s[25] = 0.0;
    s[26] = 0.0;
    s[27] = snap.promptAffordable ? 1.0 : 0.0;
    s[28] = 0.0;
  }

  // -------------------------------------------------------------------------
  // 29..31: Nearest Power-Up drop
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
    s[29] = clamp01(dropDist / DROP_MAX_RANGE);
    s[30] = clamp((nearDropDx * rightX + nearDropDz * rightZ) * invDrop, -1, 1);
    s[31] = clamp((nearDropDx * fwdX + nearDropDz * fwdZ) * invDrop, -1, 1);
  } else {
    s[29] = 1.0;
    s[30] = 0.0;
    s[31] = 0.0;
  }

  return s;
}

/**
 * Decodes the 12 raw neural network output activations into continuous movement/aim rates
 * and discrete combat/interaction commands.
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
    sprint: outputs[4] > 0.55,
    fire: outputs[5] > 0.5,
    ads: outputs[6] > 0.58,
    reload: outputs[7] > 0.6,
    knife: outputs[8] > 0.58,
    interact: outputs[9] > 0.55,
    grenade: outputs[10] > 0.68,
    switchWeapon: outputs[11] > 0.72,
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
  obj: { x: number; z: number; cost: number; priority: number; canUseNow: boolean }
): { tactic: DiscoveredTacticId; label: string } {
  // Power Switch in Generator Hall (6.5, -23.4, free when power is off)
  if (obj.cost === 0 && !snap.powerOn && obj.z < -10) {
    return { tactic: 'power_perk_rush', label: 'Power Switch' };
  }

  // Pack-a-Punch machine (0, -22.85, 5000 pts)
  if (obj.cost >= 4500) {
    return { tactic: 'weapon_upgrade', label: 'Pack-a-Punch' };
  }

  // Perk machines (2000..3000 pts, or Quick Revive at (-11.15, 5.0) for 500 pts)
  if (
    (obj.cost >= 2000 && obj.cost <= 3000) ||
    (Math.hypot(obj.x + 11.15, obj.z - 5.0) < 2.2 && !snap.ownedPerks.has('quick_revive'))
  ) {
    const label = obj.cost === 2500 ? 'Juggernog' : obj.cost === 3000 ? 'Speed Cola' : 'Perk Machine';
    return { tactic: 'power_perk_rush', label };
  }

  // Sector blast doors along x = ±12 at z = 10 (750 pts) or z = -6 (1000 pts)
  const onDoorSpine =
    Math.abs(Math.abs(obj.x) - 12.0) < 1.5 &&
    (Math.abs(obj.z - 10.0) < 2.5 || Math.abs(obj.z + 6.0) < 2.5);
  if (onDoorSpine || (obj.cost === 750 && snap.unlockedZones.size < 4)) {
    return { tactic: 'sector_expansion', label: 'Sector Door' };
  }

  // Wall weapons & Mystery Box
  if (obj.cost >= 500 || obj.cost === 10) {
    const label = obj.cost === 950 || obj.cost === 10 ? 'Mystery Box' : 'Wall Weapon';
    return { tactic: 'weapon_upgrade', label };
  }

  return !snap.powerOn
    ? { tactic: 'power_perk_rush', label: 'Objective' }
    : { tactic: 'sector_expansion', label: 'Sector Objective' };
}

/**
 * Interprets the live sensory vector + neural motor command to identify which emergent
 * survival tactics the network is actively executing and produces a concise 1-line HUD ticker.
 */
export function detectActiveTactics(
  snap: SensorWorldSnapshot,
  inputs: Float32Array,
  control: AIControlOutput
): { tactics: DiscoveredTacticId[]; thought: string } {
  const tactics: DiscoveredTacticId[] = [];
  const clauses: string[] = [];

  const nearZDist = inputs[8] * NEAR_ZOMBIE_MAX_RANGE;
  const nearZSin = inputs[9];
  const nearZCos = inputs[10];
  const headAlign = inputs[11];

  const lidarFwd = inputs[16];
  const lidarFR = inputs[17];
  const lidarRight = inputs[18];
  const lidarLeft = inputs[22];
  const lidarFL = inputs[23];

  const objDist = inputs[24] * OBJ_MAX_RANGE;
  const objSin = inputs[25];
  const objCos = inputs[26];
  const canAffordSig = inputs[27];
  const objPriority = inputs[28];

  const dropDist = inputs[29] * DROP_MAX_RANGE;
  const dropSin = inputs[30];
  const dropCos = inputs[31];

  // Exact alive / nearby zombie counts for crisp telemetry phrasing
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
    moveMag > 0.05 ? (control.moveStrafe * nearZSin + control.moveForward * nearZCos) / moveMag : 0;

  // 1. Horde Kiting: moving tangentially/retreating to hold safe orbit around nearby zombies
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

  // 2. Headshot Precision: firing while 3D camera ray locks onto a zombie head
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

  // 3. Knife Economy: melee finisher within lunge range for bonus points
  if (control.knife && aliveCount > 0 && nearZDist <= 3.2) {
    tactics.push('knife_economy');
    clauses.push(`Knifing close threat (${nearZDist.toFixed(1)}m)`);
  }

  // 4. Crowd Grenade: fragging a multi-zombie cluster
  if (control.grenade && snap.grenades > 0 && (midCount >= 2 || closeCount >= 2)) {
    tactics.push('crowd_grenade');
    clauses.push(`Fragging cluster of ${Math.max(closeCount, midCount)}`);
  }

  // 5. Safe Reload: reloading with a safe buffer from zombies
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

  // 6. Power-Up Intercept: steering toward an active dropped power-up
  if (snap.powerUps.length > 0 && dropDist < 18.0) {
    const moveTowardDrop =
      moveMag > 0.2 ? (control.moveStrafe * dropSin + control.moveForward * dropCos) / moveMag : 0;
    if (dropDist < 2.2 || (moveMag > 0.25 && moveTowardDrop > 0.45)) {
      tactics.push('powerup_intercept');
      // Find nearest power-up type for crisp label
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

  // 7. Objective progression: Sector Expansion / Power & Perk Rush / Weapon Upgrade
  const bestObjIdx = findBestInteractableIndex(snap);
  if (bestObjIdx >= 0 && objPriority > 0.1 && canAffordSig >= 0.5) {
    const moveTowardObj =
      moveMag > 0.2 ? (control.moveStrafe * objSin + control.moveForward * objCos) / moveMag : 0;
    const activating = control.interact && (canAffordSig >= 0.99 || objDist <= 3.5);
    const approaching = moveMag > 0.25 && moveTowardObj > 0.45 && objDist < 16.0;

    if (activating || approaching) {
      const { tactic, label } = classifyInteractableTactic(snap, snap.interactables[bestObjIdx]);
      if (!tactics.includes(tactic)) {
        tactics.push(tactic);
      }
      clauses.push(
        activating ? `Activating ${label}` : `Pushing to ${label} (${objDist.toFixed(1)}m)`
      );
    }
  }

  // 8. Wall Avoidance: steering cleanly around a close Lidar obstacle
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

  // Build concise 1-line thought summary (max 3 clauses)
  let thought: string;
  if (clauses.length > 0) {
    thought = clauses.slice(0, 3).join(' • ');
  } else if (aliveCount === 0) {
    thought = snap.isReloading
      ? 'Sector clear • Reloading weapon'
      : 'Sector clear • Repositioning for next wave';
  } else if (control.fire && snap.magAmmo > 0 && !snap.isReloading) {
    thought = `Suppressing target at ${nearZDist.toFixed(1)}m`;
  } else if (Math.abs(control.turnYawRate) > 0.8) {
    thought = `Acquiring threat bearing (${nearZDist.toFixed(1)}m)`;
  } else {
    thought = `Tracking ${aliveCount} hostile${aliveCount > 1 ? 's' : ''} • Nearest ${nearZDist.toFixed(1)}m`;
  }

  return { tactics, thought };
}
