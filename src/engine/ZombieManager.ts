import * as THREE from 'three';
import type {
  AABB,
  BarrierWindowRuntime,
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
// Classic Call of Duty Zombies Scaling Formulas
// ============================================================================

export function calculateZombieHealth(round: number, difficulty: DifficultyMode = 'classic'): number {
  const r = Math.max(1, Math.floor(round));
  let hp: number;
  if (r === 1) {
    hp = 150;
  } else if (r <= 9) {
    hp = 150 + (r - 1) * 100;
  } else {
    hp = Math.round(950 * Math.pow(1.1, r - 9));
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

// ============================================================================
// Internal Rig, Geometry Cache & Combat State Types
// ============================================================================

const MAX_ACTIVE_ZOMBIES = 24;
const MAX_ACTIVE_HELLHOUNDS = 8;
const BETWEEN_ROUND_DURATION = 5.0;

interface SharedGeometries {
  box: THREE.BoxGeometry;
  sphere: THREE.SphereGeometry;
  cyl: THREE.CylinderGeometry;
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
  private groanTimer = 2.5;
  private pendingLastHellhoundDeathPos: THREE.Vector3 | null = null;

  private readonly rigs = new Map<number, ZombieRig>();
  private readonly extras = new Map<number, ZombieExtraState>();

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
    };
  }

  public setAssets(assets: LoadedAssets): void {
    this.assets = assets;

    // Hot-swap any already-active procedural zombies to real Blender GLB models seamlessly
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
    this.isHellhoundRound = false;
    this.roundActive = false;
    this.betweenRoundTimer = 0;
    this.spawnTimer = 0;
    this.groanTimer = 2.0;
    this.pendingLastHellhoundDeathPos = null;
    this.nextZombieId = 1;
  }

  startRound(round: number, _unlockedZones: Set<ZoneId>, _barriers: BarrierWindowRuntime[]): void {
    this.round = Math.max(1, Math.floor(round));
    this.isHellhoundRound = isHellhoundRoundNumber(this.round);
    this.zombiesToSpawn = calculateRoundZombieCount(this.round, this.isHellhoundRound);

    if (!this.isHellhoundRound && this.round >= 8 && this.round % 4 === 0) {
      this.brutesRemainingToSpawn = this.round >= 12 ? 2 : 1;
    } else {
      this.brutesRemainingToSpawn = 0;
    }

    this.roundActive = true;
    this.betweenRoundTimer = 0;
    this.spawnTimer = this.isHellhoundRound ? 1.4 : 1.0;
    this.pendingLastHellhoundDeathPos = null;
  }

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
  } {
    const safeDt = Math.min(Math.max(dt, 0), 0.1);
    const playerHits: Array<{ damage: number; from: THREE.Vector3 }> = [];
    const barrierTornPositions: THREE.Vector3[] = [];
    const hellhoundSpawnPositions: THREE.Vector3[] = [];
    let roundCompleted = false;
    let nextRoundReady = false;

    // 1. Spawn new zombies if round is active and below active cap
    if (this.roundActive && this.zombiesToSpawn > 0) {
      const cap = this.isHellhoundRound ? MAX_ACTIVE_HELLHOUNDS : MAX_ACTIVE_ZOMBIES;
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

    // Build quick lookup map for barriers by ID
    const barrierMap = new Map<string, BarrierWindowRuntime>();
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

      // Hit flash decay
      if (z.hitFlashTimer > 0) {
        z.hitFlashTimer = Math.max(0, z.hitFlashTimer - safeDt);
        this.applyHitFlashVisual(rig, z.hitFlashTimer);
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

      if (z.attackTimer > 0) {
        z.attackTimer = Math.max(0, z.attackTimer - safeDt);
      }
      if (z.stunTimer > 0) {
        z.stunTimer = Math.max(0, z.stunTimer - safeDt);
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
            const moveStep = Math.min(dist, z.speed * safeDt);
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
          this.updateChasingZombie(z, extra, safeDt, playerPos, playerDowned, colliders, audio);
          break;
        }

        case 'attacking': {
          this.updateAttackingZombie(z, extra, safeDt, playerPos, playerDowned, colliders, playerHits);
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
    if (this.roundActive && this.zombiesToSpawn === 0 && this.getAliveCount() === 0) {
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

    return {
      playerHits,
      barrierTornPositions,
      roundCompleted,
      nextRoundReady,
      hellhoundSpawnPositions,
      lastHellhoundDeathPos,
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
    colliders: AABB[]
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

    // 2. Test all living zombies against BOTH head sphere and body capsule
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
        rawDamage: cand.isHeadshot ? damage * headshotMult : damage,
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

  killAllForNuke(_doublePoints: boolean): { count: number; positions: THREE.Vector3[] } {
    const positions: THREE.Vector3[] = [];
    let count = 0;

    for (let i = 0; i < this.zombies.length; i++) {
      const z = this.zombies[i];
      if (z.state === 'dying' || z.countedDead) {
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
      const mult = z.kind === 'brute' ? 0.45 : 1.0;
      const nx = dist > 1e-4 ? dx / dist : Math.cos(z.id);
      const nz = dist > 1e-4 ? dz / dist : Math.sin(z.id);
      z.velocity.x += nx * force * scale * mult;
      z.velocity.z += nz * force * scale * mult;
      z.stunTimer = Math.max(z.stunTimer, 0.28);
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
    return this.zombiesToSpawn + this.getAliveCount();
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
    let speed = 1.85;
    let attackDamage = isHardcore ? 55 : 45;
    let attackRange = 1.45;
    let attackCooldown = 1.1;
    let bodyRadius = 0.36;
    let bodyHeight = 1.78;
    let attackWindup = 0.35;

    switch (kind) {
      case 'walker':
        speed = (1.65 + Math.random() * 0.4) * speedBonus;
        break;
      case 'runner':
        speed = (2.75 + Math.random() * 0.45) * speedBonus;
        break;
      case 'sprinter':
        speed = (3.95 + Math.random() * 0.55) * speedBonus;
        break;
      case 'crawler':
        speed = 1.1;
        attackRange = 1.35;
        bodyRadius = 0.38;
        bodyHeight = 0.55;
        break;
      case 'hellhound':
        maxHp = Math.max(120, Math.round(baseHp * 0.48));
        speed = (5.3 + Math.min(1.0, this.round * 0.04) + Math.random() * 0.45) * speedBonus;
        attackDamage = isHardcore ? 55 : 45;
        attackRange = 1.65;
        attackCooldown = 0.9;
        attackWindup = 0.22;
        bodyRadius = 0.44;
        bodyHeight = 0.98;
        break;
      case 'brute':
        maxHp = Math.round(baseHp * 2.5);
        armorHp = Math.round(baseHp * 0.8);
        speed = (2.05 + Math.min(0.55, Math.max(0, this.round - 8) * 0.04)) * speedBonus;
        attackDamage = isHardcore ? 75 : 65;
        attackRange = 1.78;
        attackCooldown = 1.35;
        attackWindup = 0.46;
        bodyRadius = 0.56;
        bodyHeight = 2.4;
        break;
    }

    const built =
      kind === 'hellhound'
        ? this.buildHellhoundMesh()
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
      attackTimer: 0,
      tearTimer: 0.7,
      vaultProgress: 0,
      deathTimer: 0,
      hitFlashTimer: 0,
      stunTimer: 0,
      armorHp,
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
      downedOrbitAngle: ((id * 2.39996) % (Math.PI * 2)),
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
  // Chasing, Separation, Collision & Attacking AI
  // ==========================================================================

  private updateChasingZombie(
    z: ZombieEntity,
    extra: ZombieExtraState,
    dt: number,
    playerPos: THREE.Vector3,
    playerDowned: boolean,
    colliders: AABB[],
    audio: IAudioEngine
  ): void {
    const dxPlayer = playerPos.x - z.position.x;
    const dzPlayer = playerPos.z - z.position.z;
    const distToPlayer = Math.hypot(dxPlayer, dzPlayer);

    // Check attack initiation when player is standing
    if (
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

    // Determine navigation goal (hesitate/scatter slightly when player is downed during Quick Revive)
    let goalX = playerPos.x;
    let goalZ = playerPos.z;
    let speedMult = 1.0;

    if (playerDowned) {
      const orbitDist = 3.6 + (z.id % 3) * 0.55;
      const rawX = playerPos.x + Math.cos(extra.downedOrbitAngle) * orbitDist;
      const rawZ = playerPos.z + Math.sin(extra.downedOrbitAngle) * orbitDist;
      const snapped = this.navGrid.nearestWalkable(rawX, rawZ);
      goalX = snapped.x;
      goalZ = snapped.z;
      speedMult = 0.55;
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
      if (!playerDowned && distToPlayer < 2.2 && z.path.length === 1) {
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

    const moveFactor = z.stunTimer > 0 ? 0.25 : speedMult;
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

    // Smoothly turn toward movement direction (or player when close)
    if (distToPlayer < 3.0 && !playerDowned) {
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
      if (moved < 0.25 && distToPlayer > z.attackRange + 0.5 && !playerDowned) {
        const safe = this.navGrid.nearestWalkable(z.position.x, z.position.z);
        z.position.x += (safe.x - z.position.x) * 0.35;
        z.position.z += (safe.z - z.position.z) * 0.35;
        z.pathRepathTimer = 0;
      }
    }
  }

  private updateAttackingZombie(
    z: ZombieEntity,
    extra: ZombieExtraState,
    dt: number,
    playerPos: THREE.Vector3,
    playerDowned: boolean,
    colliders: AABB[],
    playerHits: Array<{ damage: number; from: THREE.Vector3 }>
  ): void {
    if (playerDowned) {
      z.state = 'chasing';
      return;
    }

    this.faceTarget(z, playerPos.x, playerPos.z, dt * 11);

    const dx = playerPos.x - z.position.x;
    const dz = playerPos.z - z.position.z;
    const dist = Math.hypot(dx, dz);

    // Slight forward lunge during windup (faster for Hellhounds)
    if (!extra.attackHasStruck && dist > 0.85) {
      const lungeSpeed = z.kind === 'hellhound' ? z.speed * 0.72 : z.speed * 0.32;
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
    const elapsed = 2.2 - z.deathTimer;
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

    // Settle onto ground if killed mid-vault, then gently sink during final 0.7s
    if (z.deathTimer > 0.7) {
      if (z.position.y > 0) {
        z.position.y = Math.max(0, z.position.y - dt * 3.2);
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
  // Hitbox Raycasting, Damage, Armor, Crawlers & Classic CoD Scoring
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

    // Prioritize crisp headshots whenever the ray hits the head sphere
    if (tHead >= 0 && (tBody < 0 || tHead <= tBody + 0.25)) {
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
      isHeadshot: boolean;
      isMelee: boolean;
      instaKill: boolean;
      doublePoints: boolean;
      makeCrawlers: boolean;
      knockbackDir?: THREE.Vector3;
      knockbackForce?: number;
    }
  ): ZombieDamageResult {
    const ptMult = opts.doublePoints ? 2 : 1;
    let effectiveDamage = Math.max(1, opts.rawDamage);
    let armorBroken = false;

    if (opts.instaKill) {
      if (z.kind === 'brute') {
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
    } else if (z.kind === 'brute' && z.armorHp > 0) {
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

    const damageDealt = Math.round(effectiveDamage);
    z.hp -= damageDealt;
    z.hitFlashTimer = 0.12;

    const rig = this.rigs.get(z.id);
    if (rig) {
      this.applyHitFlashVisual(rig, z.hitFlashTimer);
    }

    // Apply hit knockback & stagger
    if (opts.knockbackDir && opts.knockbackForce && opts.knockbackForce > 0) {
      const resist = z.kind === 'brute' ? 0.4 : 1.0;
      z.velocity.x += opts.knockbackDir.x * opts.knockbackForce * resist;
      z.velocity.z += opts.knockbackDir.z * opts.knockbackForce * resist;
      if (opts.knockbackForce >= 3.2) {
        z.stunTimer = Math.max(z.stunTimer, z.kind === 'brute' ? 0.12 : 0.28);
      }
    }

    // Check kill
    if (z.hp <= 0) {
      if (opts.isHeadshot && z.hasHead) {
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

      if (z.kind === 'brute') {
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
      };
    }

    // Dynamic Crawler conversion when explosive splash drops a standard zombie below 35% HP
    let becameCrawler = false;
    if (
      opts.makeCrawlers &&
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

  private killZombie(z: ZombieEntity, knockbackDir?: THREE.Vector3, knockbackForce = 2.0): void {
    z.hp = 0;
    z.state = 'dying';
    z.countedDead = true;
    z.deathTimer = 2.2;

    const extra = this.extras.get(z.id);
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
      const slide = Math.min(12, knockbackForce * (z.kind === 'brute' ? 0.5 : 1.0));
      z.velocity.x = knockbackDir.x * slide;
      z.velocity.z = knockbackDir.z * slide;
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
  // Blender GLB & Procedural Articulated 3D Meshes
  // ==========================================================================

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

    const scale = z.kind === 'brute' ? 1.35 : 1.0;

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

    // Standard zombies & Armored Brute animation cycles
    const speedFactor = z.kind === 'sprinter' ? 2.6 : z.kind === 'runner' ? 2.1 : z.kind === 'brute' ? 1.4 : 1.55;
    z.animPhase += dt * z.speed * speedFactor;
    const p = z.animPhase;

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

    const strideAmp = z.kind === 'sprinter' ? 0.88 : z.kind === 'runner' ? 0.68 : z.kind === 'brute' ? 0.48 : 0.46;
    const legSwing = Math.sin(p) * strideAmp;
    rig.leftLeg.rotation.x = legSwing;
    rig.rightLeg.rotation.x = -legSwing;
    if (rig.leftShin && rig.rightShin) {
      rig.leftShin.rotation.x = Math.max(0, -Math.cos(p) * strideAmp * 0.9);
      rig.rightShin.rotation.x = Math.max(0, Math.cos(p) * strideAmp * 0.9);
    }

    const bob = Math.abs(Math.sin(p)) * (z.kind === 'brute' ? 0.075 : 0.055) * (rig.isGlb ? 1.0 : scale);
    if (rig.pelvis) {
      rig.pelvis.position.y = 0.9 * scale + bob;
    } else {
      rig.torso.position.y = rig.baseTorsoY + bob;
    }

    // Distinct posture: shambling sway for walkers vs aggressive forward hunch for sprinters
    const forwardLean = z.kind === 'sprinter' ? 0.34 : z.kind === 'runner' ? 0.22 : z.kind === 'brute' ? 0.12 : 0.14;
    rig.torso.rotation.x = forwardLean + Math.sin(p * 2) * 0.04;
    rig.torso.rotation.z = Math.sin(p) * (z.kind === 'walker' ? 0.11 : z.kind === 'brute' ? 0.09 : 0.06);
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
      const armReach = z.kind === 'sprinter' ? -1.52 : z.kind === 'brute' ? -1.05 : -1.32;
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
