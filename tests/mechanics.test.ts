import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest';
import * as THREE from 'three';

import { MAP_DATA, getZoneAt, getZoneDisplayName } from '../src/config/mapData';
import { PERKS, PERK_LIST } from '../src/config/perks';
import {
  AMMO_MODS,
  MYSTERY_BOX_POOL,
  WEAPONS,
  createWeaponInstance,
  getAmmoCacheCost,
  getPapNextCost,
  getWeaponDamage,
  getWeaponDisplayName,
  getWeaponMagSize,
  getWeaponMaxReserve,
  getWeaponPapTier,
  getWeaponPenetration,
  getWeaponRpm,
  getWeaponSplash,
} from '../src/config/weapons';
import { InteractablesManager, type InteractContext } from '../src/engine/Interactables';
import { buildMap, getActiveColliders, type BuiltMap } from '../src/engine/MapBuilder';
import { NavGrid } from '../src/engine/Pathfinding';
import { PlayerController } from '../src/engine/PlayerController';
import { PowerUpManager, type PowerUpEffectCallbacks } from '../src/engine/PowerUpManager';
import { VFXManager } from '../src/engine/VFXManager';
import { WeaponSystem } from '../src/engine/WeaponSystem';
import {
  ZombieManager,
  calculateRoundZombieCount,
  calculateZombieHealth,
  getBossKindForRound,
  isHellhoundRoundNumber,
} from '../src/engine/ZombieManager';
import type {
  AnnouncementEvent,
  BarrierWindowRuntime,
  DoorRuntime,
  IAudioEngine,
  PlayerState,
  PowerUpType,
  WeaponId,
  ZombieEntity,
  ZoneId,
} from '../src/types';

// ============================================================================
// Headless Canvas Shim & Deterministic Test Helpers
// ============================================================================

function installHeadlessCanvasStub(): void {
  if (typeof globalThis.document === 'undefined') {
    const fakeDocument = {
      createElement: (_tag: string) => ({
        width: 0,
        height: 0,
        getContext: () => null,
        addEventListener: () => {},
        removeEventListener: () => {},
      }),
      addEventListener: () => {},
      removeEventListener: () => {},
      pointerLockElement: null,
    };
    Object.defineProperty(globalThis, 'document', {
      value: fakeDocument,
      configurable: true,
      writable: true,
    });
  }
}

function createFakeCanvas(): HTMLCanvasElement {
  return {
    width: 1280,
    height: 720,
    getContext: () => null,
    addEventListener: () => {},
    removeEventListener: () => {},
    requestPointerLock: () => {},
  } as unknown as HTMLCanvasElement;
}

interface AudioSpy extends IAudioEngine {
  calls: Array<{ method: string; args: unknown[] }>;
  count(method: string): number;
}

function createAudioSpy(): AudioSpy {
  const calls: Array<{ method: string; args: unknown[] }> = [];
  const rec =
    (method: string) =>
    (...args: unknown[]) => {
      calls.push({ method, args });
    };

  return {
    calls,
    count(method: string): number {
      return calls.filter((c) => c.method === method).length;
    },
    unlock: rec('unlock'),
    setVolume: rec('setVolume'),
    getVolume: () => 0.7,
    playGunshot: rec('playGunshot'),
    playDryFire: rec('playDryFire'),
    playReload: rec('playReload'),
    playKnifeSwing: rec('playKnifeSwing'),
    playKnifeHit: rec('playKnifeHit'),
    playHitmarker: rec('playHitmarker'),
    playExplosion: rec('playExplosion'),
    playSlide: rec('playSlide'),
    playArmorHit: rec('playArmorHit'),
    playAmmoMod: rec('playAmmoMod'),
    playMonkeyBomb: rec('playMonkeyBomb'),
    playBossCue: rec('playBossCue'),
    playZombieGroan: rec('playZombieGroan'),
    playZombieAttack: rec('playZombieAttack'),
    playPlayerHurt: rec('playPlayerHurt'),
    playBarrierTear: rec('playBarrierTear'),
    playBarrierRepair: rec('playBarrierRepair'),
    playPurchase: rec('playPurchase'),
    playDenied: rec('playDenied'),
    playDoorOpen: rec('playDoorOpen'),
    playPowerOn: rec('playPowerOn'),
    playPerkJingle: rec('playPerkJingle'),
    playMysteryBoxRoll: rec('playMysteryBoxRoll'),
    playTeddyLaugh: rec('playTeddyLaugh'),
    playPackAPunch: rec('playPackAPunch'),
    playPowerUp: rec('playPowerUp'),
    playRoundChange: rec('playRoundChange'),
    playGameOver: rec('playGameOver'),
    setAmbientEnabled: rec('setAmbientEnabled'),
  };
}

function createMockPlayerState(overrides: Partial<PlayerState> = {}): PlayerState {
  return {
    position: new THREE.Vector3(MAP_DATA.playerSpawn.x, 0, MAP_DATA.playerSpawn.z),
    velocity: new THREE.Vector3(),
    yaw: 0,
    pitch: 0,
    hp: 100,
    maxHp: 100,
    armor: 0,
    maxArmor: 150,
    hitGraceTimer: 0,
    stamina: 100,
    maxStamina: 100,
    points: 500,
    totalPointsEarned: 500,
    isGrounded: true,
    isSprinting: false,
    isCrouching: false,
    isSliding: false,
    slideTimer: 0,
    slideCooldown: 0,
    isAds: false,
    isDowned: false,
    reviveTimer: 0,
    quickReviveUses: 0,
    damageCooldown: 99,
    hurtFlash: 0,
    armorFlash: 0,
    damageDirection: null,
    grenades: 2,
    maxGrenades: 4,
    monkeyBombs: 0,
    maxMonkeyBombs: 2,
    cookingGrenade: false,
    grenadeCookTime: 0,
    perks: new Set(),
    weapons: [createWeaponInstance('m1911', false)],
    activeWeaponIndex: 0,
    currentZone: 'courtyard',
    barrierRepairPointsThisRound: 0,
    ...overrides,
  };
}

/** Computes yaw that makes PlayerController/Interactables forward (-sin(yaw), -cos(yaw)) face (tx, tz). */
function yawFacing(fromX: number, fromZ: number, targetX: number, targetZ: number): number {
  return Math.atan2(-(targetX - fromX), -(targetZ - fromZ));
}

function stepTime(totalSeconds: number, stepDt: number, fn: (dt: number) => void): void {
  let remaining = totalSeconds;
  while (remaining > 1e-6) {
    const dt = Math.min(stepDt, remaining);
    fn(dt);
    remaining -= dt;
  }
}

function buildTestMapAndNav(): { scene: THREE.Scene; builtMap: BuiltMap; navGrid: NavGrid } {
  const scene = new THREE.Scene();
  const builtMap = buildMap(scene, MAP_DATA);
  const navGrid = new NavGrid(MAP_DATA);
  navGrid.rebuildBlocked(getActiveColliders(builtMap));
  return { scene, builtMap, navGrid };
}

function openDoorsById(builtMap: BuiltMap, navGrid: NavGrid, doorIds: string[]): void {
  const idSet = new Set(doorIds);
  for (const door of builtMap.doors) {
    door.isOpen = idSet.has(door.def.id);
  }
  navGrid.rebuildBlocked(getActiveColliders(builtMap));
}

function spawnZombieForCombat(
  zm: ZombieManager,
  round: number,
  barriers: BarrierWindowRuntime[],
  audio: IAudioEngine,
  predicate: (z: ZombieEntity) => boolean = () => true
): ZombieEntity {
  zm.reset('classic');
  const unlocked = new Set<ZoneId>(['courtyard']);
  zm.startRound(round, unlocked, barriers);
  const playerPos = new THREE.Vector3(0, 0, 12);

  for (let i = 0; i < 400; i++) {
    zm.update(0.1, playerPos, false, unlocked, barriers, [], audio);
    const match = zm.zombies.find((z) => !z.countedDead && z.state !== 'dying' && predicate(z));
    if (match) {
      // Position zombie cleanly in open floor facing +Z (yaw = 0) for exact hitbox geometry
      match.position.set(0, 0, 8);
      match.velocity.set(0, 0, 0);
      match.rotationY = 0;
      match.state = 'chasing';
      match.mesh.position.copy(match.position);
      match.mesh.rotation.y = 0;
      return match;
    }
  }
  throw new Error(`Failed to spawn matching zombie on round ${round}`);
}

beforeAll(() => {
  installHeadlessCanvasStub();
});

afterEach(() => {
  vi.restoreAllMocks();
});

// ============================================================================
// 1. MAP & GEOMETRY INTEGRITY (MAP_DATA, NavGrid, MapBuilder)
// ============================================================================

describe('1. Map & Geometry Integrity (MAP_DATA, NavGrid)', () => {
  it('progressively unlocks all 4 zones via getReachableZones as doors open', () => {
    const { builtMap, navGrid } = buildTestMapAndNav();

    // Initially all doors closed -> ONLY courtyard
    const initial = navGrid.getReachableZones(builtMap.doors);
    expect(Array.from(initial).sort()).toEqual(['courtyard']);

    // Opening door_armory_generator while door_courtyard_armory is still closed must NOT unlock armory or generator
    openDoorsById(builtMap, navGrid, ['door_armory_generator']);
    expect(Array.from(navGrid.getReachableZones(builtMap.doors)).sort()).toEqual(['courtyard']);

    // West progression: courtyard -> armory -> generator -> corridor
    openDoorsById(builtMap, navGrid, ['door_courtyard_armory']);
    expect(Array.from(navGrid.getReachableZones(builtMap.doors)).sort()).toEqual([
      'armory',
      'courtyard',
    ]);

    openDoorsById(builtMap, navGrid, ['door_courtyard_armory', 'door_armory_generator']);
    expect(Array.from(navGrid.getReachableZones(builtMap.doors)).sort()).toEqual([
      'armory',
      'courtyard',
      'generator',
    ]);

    openDoorsById(builtMap, navGrid, [
      'door_courtyard_armory',
      'door_armory_generator',
      'door_courtyard_corridor',
    ]);
    expect(Array.from(navGrid.getReachableZones(builtMap.doors)).sort()).toEqual([
      'armory',
      'corridor',
      'courtyard',
      'generator',
    ]);

    // Symmetric East progression: courtyard -> corridor -> generator
    openDoorsById(builtMap, navGrid, ['door_courtyard_corridor']);
    expect(Array.from(navGrid.getReachableZones(builtMap.doors)).sort()).toEqual([
      'corridor',
      'courtyard',
    ]);

    openDoorsById(builtMap, navGrid, ['door_courtyard_corridor', 'door_corridor_generator']);
    expect(Array.from(navGrid.getReachableZones(builtMap.doors)).sort()).toEqual([
      'corridor',
      'courtyard',
      'generator',
    ]);
  });

  it('blocks A* paths across closed doors and succeeds across opened doors between all 4 zones', () => {
    const { builtMap, navGrid } = buildTestMapAndNav();
    const spawn = MAP_DATA.playerSpawn;
    const armoryPt = { x: -19, z: 4 };
    const corridorPt = { x: 15.5, z: 4 }; // open floor clear of cor_sandbag_mid at (19, 4)
    const generatorPt = { x: 0, z: -15 };

    expect(navGrid.isWalkable(spawn.x, spawn.z)).toBe(true);
    expect(getZoneAt(spawn.x, spawn.z)).toBe('courtyard');
    expect(navGrid.isWalkable(armoryPt.x, armoryPt.z)).toBe(true);
    expect(navGrid.isWalkable(corridorPt.x, corridorPt.z)).toBe(true);
    expect(navGrid.isWalkable(generatorPt.x, generatorPt.z)).toBe(true);

    // Closed doors: NO path out of courtyard
    expect(navGrid.findPath(spawn.x, spawn.z, armoryPt.x, armoryPt.z)).toEqual([]);
    expect(navGrid.findPath(spawn.x, spawn.z, corridorPt.x, corridorPt.z)).toEqual([]);
    expect(navGrid.findPath(spawn.x, spawn.z, generatorPt.x, generatorPt.z)).toEqual([]);

    // Open door_courtyard_armory -> armory reachable, corridor & generator still sealed
    openDoorsById(builtMap, navGrid, ['door_courtyard_armory']);
    expect(navGrid.findPath(spawn.x, spawn.z, armoryPt.x, armoryPt.z).length).toBeGreaterThan(0);
    expect(navGrid.findPath(spawn.x, spawn.z, corridorPt.x, corridorPt.z)).toEqual([]);
    expect(navGrid.findPath(spawn.x, spawn.z, generatorPt.x, generatorPt.z)).toEqual([]);

    // Open door_armory_generator -> generator also reachable via armory
    openDoorsById(builtMap, navGrid, ['door_courtyard_armory', 'door_armory_generator']);
    expect(navGrid.findPath(spawn.x, spawn.z, generatorPt.x, generatorPt.z).length).toBeGreaterThan(
      0
    );
    expect(navGrid.findPath(spawn.x, spawn.z, corridorPt.x, corridorPt.z)).toEqual([]);

    // Open door_courtyard_corridor -> corridor reachable too
    openDoorsById(builtMap, navGrid, [
      'door_courtyard_armory',
      'door_armory_generator',
      'door_courtyard_corridor',
    ]);
    expect(navGrid.findPath(spawn.x, spawn.z, corridorPt.x, corridorPt.z).length).toBeGreaterThan(
      0
    );

    // Open all 4 doors -> full loop connectivity between every pair of zones
    openDoorsById(
      builtMap,
      navGrid,
      MAP_DATA.doors.map((d) => d.id)
    );
    const hubs = [spawn, armoryPt, corridorPt, generatorPt];
    for (const a of hubs) {
      for (const b of hubs) {
        const path = navGrid.findPath(a.x, a.z, b.x, b.z);
        expect(path.length).toBeGreaterThan(0);
        for (const wp of path) {
          expect(navGrid.isWalkable(wp.x, wp.z)).toBe(true);
        }
      }
    }
  });

  it('paths cleanly from player spawn to all Perk machines, Power Switch, Pack-a-Punch, Mystery Box pads, and Wall-Buys', () => {
    const { builtMap, navGrid } = buildTestMapAndNav();
    const spawn = MAP_DATA.playerSpawn;

    // 1. All doors closed: courtyard interactables reachable, out-of-zone interactables unreachable
    for (const pm of MAP_DATA.perkMachines) {
      const stand = navGrid.nearestWalkable(pm.x, pm.z);
      expect(getZoneAt(stand.x, stand.z)).toBe(pm.zone);
      expect(Math.hypot(stand.x - pm.x, stand.z - pm.z)).toBeLessThan(2.5);

      const path = navGrid.findPath(spawn.x, spawn.z, stand.x, stand.z);
      if (pm.zone === 'courtyard') {
        expect(path.length).toBeGreaterThan(0);
      } else {
        expect(path).toEqual([]);
      }
    }

    const powerStand = navGrid.nearestWalkable(MAP_DATA.powerSwitch.x, MAP_DATA.powerSwitch.z);
    expect(getZoneAt(powerStand.x, powerStand.z)).toBe('generator');
    expect(navGrid.findPath(spawn.x, spawn.z, powerStand.x, powerStand.z)).toEqual([]);

    const papStand = navGrid.nearestWalkable(MAP_DATA.packAPunch.x, MAP_DATA.packAPunch.z);
    expect(getZoneAt(papStand.x, papStand.z)).toBe('generator');
    expect(navGrid.findPath(spawn.x, spawn.z, papStand.x, papStand.z)).toEqual([]);

    for (const pad of MAP_DATA.mysteryBoxPads) {
      const padStand = navGrid.nearestWalkable(pad.x, pad.z);
      expect(getZoneAt(padStand.x, padStand.z)).toBe(pad.zone);
      expect(navGrid.findPath(spawn.x, spawn.z, padStand.x, padStand.z)).toEqual([]);
    }

    // 2. Open all doors: EVERY machine, Power Switch, PaP, Mystery Box pad, and Wall-Buy is reachable via A*
    openDoorsById(
      builtMap,
      navGrid,
      MAP_DATA.doors.map((d) => d.id)
    );

    for (const pm of MAP_DATA.perkMachines) {
      const stand = navGrid.nearestWalkable(pm.x, pm.z);
      expect(getZoneAt(stand.x, stand.z)).toBe(pm.zone);
      const path = navGrid.findPath(spawn.x, spawn.z, stand.x, stand.z);
      expect(path.length).toBeGreaterThan(0);
    }

    const powerStandOpen = navGrid.nearestWalkable(MAP_DATA.powerSwitch.x, MAP_DATA.powerSwitch.z);
    expect(getZoneAt(powerStandOpen.x, powerStandOpen.z)).toBe('generator');
    expect(
      Math.hypot(powerStandOpen.x - MAP_DATA.powerSwitch.x, powerStandOpen.z - MAP_DATA.powerSwitch.z)
    ).toBeLessThan(2.5);
    expect(
      navGrid.findPath(spawn.x, spawn.z, powerStandOpen.x, powerStandOpen.z).length
    ).toBeGreaterThan(0);

    const papStandOpen = navGrid.nearestWalkable(MAP_DATA.packAPunch.x, MAP_DATA.packAPunch.z);
    expect(getZoneAt(papStandOpen.x, papStandOpen.z)).toBe('generator');
    expect(
      Math.hypot(papStandOpen.x - MAP_DATA.packAPunch.x, papStandOpen.z - MAP_DATA.packAPunch.z)
    ).toBeLessThan(2.5);
    expect(
      navGrid.findPath(spawn.x, spawn.z, papStandOpen.x, papStandOpen.z).length
    ).toBeGreaterThan(0);

    for (const pad of MAP_DATA.mysteryBoxPads) {
      const padStand = navGrid.nearestWalkable(pad.x, pad.z);
      expect(getZoneAt(padStand.x, padStand.z)).toBe(pad.zone);
      expect(Math.hypot(padStand.x - pad.x, padStand.z - pad.z)).toBeLessThan(2.5);
      expect(navGrid.findPath(spawn.x, spawn.z, padStand.x, padStand.z).length).toBeGreaterThan(0);
    }

    for (const wb of MAP_DATA.wallBuys) {
      const standX = wb.x + wb.normalX * 1.1;
      const standZ = wb.z + wb.normalZ * 1.1;
      expect(navGrid.isWalkable(standX, standZ)).toBe(true);
      expect(getZoneAt(standX, standZ)).toBe(wb.zone);
      expect(navGrid.findPath(spawn.x, spawn.z, standX, standZ).length).toBeGreaterThan(0);
    }
  });

  it('has walkable barrier insidePos, valid exterior spawn/approach coords, unobstructed doorways, and walkable hellhound spawns in declared zones', () => {
    const { builtMap, navGrid } = buildTestMapAndNav();
    openDoorsById(
      builtMap,
      navGrid,
      MAP_DATA.doors.map((d) => d.id)
    );

    const spawn = MAP_DATA.playerSpawn;

    // Barriers (14 across 6 sectors)
    expect(MAP_DATA.barriers.length).toBe(14);
    for (const b of MAP_DATA.barriers) {
      expect(navGrid.isWalkable(b.insidePos.x, b.insidePos.z)).toBe(true);
      expect(getZoneAt(b.insidePos.x, b.insidePos.z)).toBe(b.zone);
      expect(
        navGrid.findPath(b.insidePos.x, b.insidePos.z, spawn.x, spawn.z).length
      ).toBeGreaterThan(0);

      // spawnPos and approachPos must not be trapped inside any solid wall AABB
      for (const col of builtMap.staticColliders) {
        if (col.minY >= 2.0 || col.maxY <= 0.15) continue;
        const insideSpawn =
          b.spawnPos.x > col.minX &&
          b.spawnPos.x < col.maxX &&
          b.spawnPos.z > col.minZ &&
          b.spawnPos.z < col.maxZ;
        const insideApproach =
          b.approachPos.x > col.minX &&
          b.approachPos.x < col.maxX &&
          b.approachPos.z > col.minZ &&
          b.approachPos.z < col.maxZ;
        expect(insideSpawn).toBe(false);
        expect(insideApproach).toBe(false);
      }
    }

    // Hellhound spawns across all 6 zones
    expect(MAP_DATA.hellhoundSpawns.length).toBeGreaterThanOrEqual(24);
    const countsByZone: Record<ZoneId, number> = {
      courtyard: 0,
      armory: 0,
      corridor: 0,
      generator: 0,
      reactor_yard: 0,
      containment_lab: 0,
    };
    for (const sp of MAP_DATA.hellhoundSpawns) {
      expect(navGrid.isWalkable(sp.x, sp.z)).toBe(true);
      expect(getZoneAt(sp.x, sp.z)).toBe(sp.zone);
      expect(navGrid.findPath(sp.x, sp.z, spawn.x, spawn.z).length).toBeGreaterThan(0);
      countsByZone[sp.zone]++;
    }
    expect(countsByZone.courtyard).toBeGreaterThanOrEqual(4);
    expect(countsByZone.armory).toBeGreaterThanOrEqual(4);
    expect(countsByZone.corridor).toBeGreaterThanOrEqual(4);
    expect(countsByZone.generator).toBeGreaterThanOrEqual(4);
    expect(countsByZone.reactor_yard).toBeGreaterThanOrEqual(4);
    expect(countsByZone.containment_lab).toBeGreaterThanOrEqual(4);

    // Door clearance: each doorway >= 3.6m wide, >= 3.4m tall, with NO static wall blocking below y=3.4
    for (const door of builtMap.doors) {
      const span = door.def.orientation === 'x' ? door.def.w : door.def.d;
      expect(span).toBeGreaterThanOrEqual(3.6);
      expect(door.def.h).toBeGreaterThanOrEqual(3.4);
      const c = door.collider;
      for (const col of builtMap.staticColliders) {
        if (col.minY >= 3.4 || col.maxY <= 0.1) continue;
        const overlaps =
          col.minX < c.maxX - 0.05 &&
          col.maxX > c.minX + 0.05 &&
          col.minZ < c.maxZ - 0.05 &&
          col.maxZ > c.minZ + 0.05;
        expect(overlaps).toBe(false);
      }
    }
    for (const z of MAP_DATA.zones) {
      expect(getZoneDisplayName(z.id)).toBe(z.displayName);
    }
  });
});

// ============================================================================
// 2. WEAPONS & PACK-A-PUNCH (WEAPONS, weapons.ts)
// ============================================================================

describe('2. Weapons & Pack-a-Punch (WEAPONS, weapons.ts)', () => {
  const EXPECTED_IDS: WeaponId[] = [
    'm1911',
    'm14',
    'olympia',
    'mp40',
    'stakeout',
    'ak74u',
    'stg44',
    'ppsh41',
    'rpk',
    'mg42',
    'galil',
    'l96a1',
    'raygun',
    'raygun_mk2',
    'thundergun',
    'wunderwaffe',
  ];

  it('defines all 16 weapons with distinct PaP names, stronger PaP stats, and valid ballistics', () => {
    const weaponIds = Object.keys(WEAPONS) as WeaponId[];
    expect(weaponIds).toHaveLength(16);
    expect(weaponIds.sort()).toEqual([...EXPECTED_IDS].sort());

    const papNames = new Set<string>();
    for (const id of EXPECTED_IDS) {
      const spec = WEAPONS[id];
      expect(spec.id).toBe(id);
      expect(spec.name.length).toBeGreaterThan(0);
      expect(spec.papName.length).toBeGreaterThan(0);
      expect(spec.papName).not.toBe(spec.name);
      papNames.add(spec.papName);

      // PaP upgrades damage & RPM & maintains or expands mag
      expect(spec.papDamage).toBeGreaterThan(spec.damage);
      expect(spec.papRpm).toBeGreaterThan(spec.rpm);
      expect(spec.papMagSize).toBeGreaterThanOrEqual(spec.magSize);
      expect(spec.papPenetration).toBeGreaterThanOrEqual(spec.penetration);

      // Reserve ammo increases on PaP for all conventional/wonder weapons;
      // M1911 converts from pistol bullets (80) into 64 high-explosive Mustang & Sally grenades
      if (id === 'm1911') {
        expect(spec.papMaxReserve).toBe(64);
        expect(spec.papMagSize).toBeGreaterThan(spec.magSize);
      } else {
        expect(spec.papMaxReserve).toBeGreaterThan(spec.maxReserve);
      }

      // Valid core handling parameters
      expect(spec.rpm).toBeGreaterThan(0);
      expect(spec.magSize).toBeGreaterThanOrEqual(2);
      expect(spec.maxReserve).toBeGreaterThan(0);
      expect(spec.reloadTime).toBeGreaterThan(0);
      expect(spec.pellets).toBeGreaterThanOrEqual(1);
      expect(spec.range).toBeGreaterThan(0);
      expect(spec.adsSpread).toBeGreaterThan(0);
      expect(spec.hipSpread).toBeGreaterThan(spec.adsSpread);
      expect(spec.headshotMultiplier).toBeGreaterThanOrEqual(1.0);

      // Verify helper getters switch cleanly between standard and PaP instances
      const std = createWeaponInstance(id, false);
      const pap = createWeaponInstance(id, true);
      expect(std.ammoInMag).toBe(spec.magSize);
      expect(std.reserveAmmo).toBe(spec.maxReserve);
      expect(pap.ammoInMag).toBe(spec.papMagSize);
      expect(pap.reserveAmmo).toBe(spec.papMaxReserve);
      expect(getWeaponDamage(pap)).toBe(spec.papDamage);
      expect(getWeaponRpm(pap)).toBe(spec.papRpm);
      expect(getWeaponMagSize(pap)).toBe(spec.papMagSize);
      expect(getWeaponMaxReserve(pap)).toBe(spec.papMaxReserve);
      expect(getWeaponPenetration(pap)).toBe(spec.papPenetration);
      expect(getWeaponDisplayName(std)).toBe(spec.name);
      expect(getWeaponDisplayName(pap)).toBe(spec.papName);
    }
    expect(papNames.size).toBe(16);
  });

  it('upgrades M1911 into explosive Mustang & Sally where getWeaponSplash is non-null ONLY when upgraded', () => {
    const std = createWeaponInstance('m1911', false);
    const pap = createWeaponInstance('m1911', true);

    expect(getWeaponDisplayName(std)).toBe('M1911');
    expect(getWeaponDisplayName(pap)).toBe('Mustang & Sally');
    expect(getWeaponSplash(std)).toBeNull();

    const papSplash = getWeaponSplash(pap);
    expect(papSplash).not.toBeNull();
    expect(papSplash!.radius).toBeGreaterThan(0);
    expect(papSplash!.damage).toBeGreaterThanOrEqual(900);

    // Ray Gun has splash in both modes and upgrades radius & damage
    const rayStd = getWeaponSplash(createWeaponInstance('raygun', false));
    const rayPap = getWeaponSplash(createWeaponInstance('raygun', true));
    expect(rayStd).not.toBeNull();
    expect(rayPap).not.toBeNull();
    expect(rayPap!.radius).toBeGreaterThan(rayStd!.radius);
    expect(rayPap!.damage).toBeGreaterThan(rayStd!.damage);
  });

  it('includes Ray Gun, Ray Gun Mk II, Thundergun, and Wunderwaffe in MYSTERY_BOX_POOL and excludes them from wall-buys', () => {
    expect(MYSTERY_BOX_POOL).toContain('raygun');
    expect(MYSTERY_BOX_POOL).toContain('raygun_mk2');
    expect(MYSTERY_BOX_POOL).toContain('thundergun');
    expect(MYSTERY_BOX_POOL).toContain('wunderwaffe');
    expect(WEAPONS.raygun.inMysteryBox).toBe(true);
    expect(WEAPONS.thundergun.inMysteryBox).toBe(true);
    expect(WEAPONS.wunderwaffe.inMysteryBox).toBe(true);
    expect(WEAPONS.raygun.wallCost).toBeUndefined();
    expect(WEAPONS.thundergun.wallCost).toBeUndefined();
    expect(WEAPONS.wunderwaffe.wallCost).toBeUndefined();

    const wallBuyIds = MAP_DATA.wallBuys.map((wb) => wb.weaponId);
    expect(wallBuyIds).not.toContain('raygun');
    expect(wallBuyIds).not.toContain('thundergun');
    expect(wallBuyIds).not.toContain('wunderwaffe');

    // Every wall-buy in MAP_DATA maps to a real weapon with matching wallCost
    for (const wb of MAP_DATA.wallBuys) {
      expect(WEAPONS[wb.weaponId]).toBeDefined();
      expect(WEAPONS[wb.weaponId].wallCost).toBe(wb.cost);
    }
  });

  it('applies Double Tap II twin projectiles, Speed Cola 2x reload speed, and frag grenade detonation in WeaponSystem', () => {
    const { scene, builtMap } = buildTestMapAndNav();
    const ws = new WeaponSystem(builtMap.textures.papCamo);
    const camera = new THREE.PerspectiveCamera(75, 16 / 9, 0.1, 100);
    camera.position.set(0, 1.65, 12);
    camera.updateMatrixWorld();

    const player = createMockPlayerState({
      weapons: [createWeaponInstance('m14', false)],
      activeWeaponIndex: 0,
    });
    ws.syncActiveWeapon(player.weapons[0]);
    // Finish equip animation (0.24s)
    stepTime(0.3, 0.1, (dt) => {
      ws.update(dt, player, 0, scene, []);
    });

    // Normal fire: 1 projectile, consumes 1 ammo
    const normalShot = ws.tryFire(player, camera, true, true, false);
    expect(normalShot.fired).toBe(true);
    expect(normalShot.event!.directions).toHaveLength(1);
    expect(player.weapons[0].ammoInMag).toBe(WEAPONS.m14.magSize - 1);

    // Clear fire cooldown
    stepTime(0.3, 0.1, (dt) => {
      ws.update(dt, player, 0, scene, []);
    });

    // Double Tap II: fires 2 projectiles while still consuming ONLY 1 ammo!
    const dtShot = ws.tryFire(player, camera, true, true, true);
    expect(dtShot.fired).toBe(true);
    expect(dtShot.event!.directions).toHaveLength(2);
    expect(player.weapons[0].ammoInMag).toBe(WEAPONS.m14.magSize - 2);

    // Speed Cola halves M14 reload time
    expect(ws.startReload(player.weapons[0], true)).toBe(true);
    let finished = false;
    stepTime(1.15, 0.05, (dt) => {
      const r = ws.update(dt, player, 0, scene, []);
      if (r.reloadFinished) finished = true;
    });
    expect(finished).toBe(true);
    expect(player.weapons[0].ammoInMag).toBe(WEAPONS.m14.magSize);
    expect(player.weapons[0].reserveAmmo).toBe(WEAPONS.m14.maxReserve - 2);

    // Thrown frag grenade detonates when fuse expires
    ws.throwGrenade(new THREE.Vector3(0, 1.5, 12), new THREE.Vector3(0, 0, -1), 0.5, scene);
    let detonations = 0;
    stepTime(0.7, 0.05, (dt) => {
      const r = ws.update(dt, player, 0, scene, []);
      detonations += r.detonations.length;
    });
    expect(detonations).toBe(1);
  });
});

// ============================================================================
// 3. CLASSIC WAVE & HEALTH SCALING (ZombieManager.ts)
// ============================================================================

describe('3. Classic Wave & Health Scaling (ZombieManager.ts)', () => {
  it('follows the rebalanced v2.0 health curve with Round-35 cap (5,500 HP) and Hardcore 1.25x scaling', () => {
    // Classic linear rounds 1..9
    expect(calculateZombieHealth(1, 'classic')).toBe(150);
    expect(calculateZombieHealth(2, 'classic')).toBe(250);
    expect(calculateZombieHealth(5, 'classic')).toBe(550);
    expect(calculateZombieHealth(9, 'classic')).toBe(950);

    // Smooth mid-game curve (10..25): round(950 * 1.085^(r-9))
    expect(calculateZombieHealth(10, 'classic')).toBe(Math.round(950 * Math.pow(1.085, 1)));
    expect(calculateZombieHealth(15, 'classic')).toBe(Math.round(950 * Math.pow(1.085, 6)));
    expect(calculateZombieHealth(20, 'classic')).toBe(Math.round(950 * Math.pow(1.085, 11)));

    // High-round cap at Round 35 = 5,500 HP (Classic) / 6,875 HP (Hardcore)
    expect(calculateZombieHealth(35, 'classic')).toBe(5500);
    expect(calculateZombieHealth(50, 'classic')).toBe(5500);
    expect(calculateZombieHealth(50, 'hardcore')).toBe(6875);

    // Hardcore 1.25x scaling across linear, mid, and capped rounds
    for (const r of [1, 2, 5, 9, 10, 15, 20, 35, 50]) {
      const classicHp = calculateZombieHealth(r, 'classic');
      expect(calculateZombieHealth(r, 'hardcore')).toBe(Math.round(classicHp * 1.25));
    }
  });

  it('triggers Hellhound rounds on Rounds 5, 10, 15 and NOT on 1–4 or 6–9', () => {
    for (const r of [5, 10, 15, 20]) {
      expect(isHellhoundRoundNumber(r)).toBe(true);
    }
    for (const r of [1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14]) {
      expect(isHellhoundRoundNumber(r)).toBe(false);
    }

    // Verify ZombieManager spawns hellhounds on Round 5
    const { scene, builtMap, navGrid } = buildTestMapAndNav();
    const zm = new ZombieManager(scene, MAP_DATA, navGrid);
    const audio = createAudioSpy();
    const unlocked = new Set<ZoneId>(['courtyard']);

    zm.startRound(5, unlocked, builtMap.barriers);
    expect(zm.isHellhoundRound).toBe(true);
    stepTime(3.5, 0.1, (dt) => {
      zm.update(dt, new THREE.Vector3(0, 0, 12), false, unlocked, builtMap.barriers, [], audio);
    });
    expect(zm.zombies.length).toBeGreaterThan(0);
    expect(zm.zombies.every((z) => z.kind === 'hellhound')).toBe(true);
  });

  it('escalates round counts cleanly and enforces the 24 max simultaneous active cap', () => {
    const r1 = calculateRoundZombieCount(1, false);
    const r2 = calculateRoundZombieCount(2, false);
    const r3 = calculateRoundZombieCount(3, false);
    const r4 = calculateRoundZombieCount(4, false);
    const r6 = calculateRoundZombieCount(6, false);
    const r11 = calculateRoundZombieCount(11, false);
    const r30 = calculateRoundZombieCount(30, false);

    expect(r1).toBe(6);
    expect(r2).toBeGreaterThan(r1);
    expect(r3).toBeGreaterThan(r2);
    expect(r4).toBeGreaterThan(r3);
    expect(r6).toBeGreaterThan(r4);
    expect(r11).toBeGreaterThan(r6);
    expect(r30).toBe(60);

    // Hellhound counts also escalate and cap
    expect(calculateRoundZombieCount(5, true)).toBeLessThan(calculateRoundZombieCount(10, true));
    expect(calculateRoundZombieCount(10, true)).toBeLessThan(calculateRoundZombieCount(15, true));
    expect(calculateRoundZombieCount(30, true)).toBeLessThanOrEqual(18);

    // Live simulation of Round 11 (59 zombies total): simultaneous alive must cap at exactly 24
    const { scene, builtMap, navGrid } = buildTestMapAndNav();
    const zm = new ZombieManager(scene, MAP_DATA, navGrid);
    const audio = createAudioSpy();
    const unlocked = new Set<ZoneId>(['courtyard']);

    zm.startRound(11, unlocked, builtMap.barriers);
    const initialTotal = zm.zombiesToSpawn;
    expect(initialTotal).toBeGreaterThan(24);

    let peakAlive = 0;
    stepTime(45, 0.1, (dt) => {
      zm.update(dt, new THREE.Vector3(0, 0, 12), false, unlocked, builtMap.barriers, [], audio);
      peakAlive = Math.max(peakAlive, zm.getAliveCount());
    });

    expect(peakAlive).toBe(24);
    expect(zm.getAliveCount()).toBe(24);
    expect(zm.zombiesToSpawn).toBe(initialTotal - 24);
    expect(zm.getRemainingInRound()).toBe(initialTotal);
  });
});

// ============================================================================
// 4. ZOMBIE COMBAT, HITBOXES, CRAWLERS, & SCORING (ZombieManager.ts)
// ============================================================================

describe('4. Zombie Combat, Hitboxes, Crawlers, & Scoring (ZombieManager.ts)', () => {
  it('awards authentic CoD points for non-fatal hit (+10/+20), body kill (+60/+120), headshot kill (+100/+200 + decapitation), and melee kill (+130/+260)', () => {
    const { scene, builtMap, navGrid } = buildTestMapAndNav();
    const zm = new ZombieManager(scene, MAP_DATA, navGrid);
    const audio = createAudioSpy();

    // 1. Non-fatal body hit (+10 normal, +20 double points)
    const zBody = spawnZombieForCombat(zm, 1, builtMap.barriers, audio);
    const bodyOrigin = new THREE.Vector3(0, 0.9, 12);
    const bodyDir = new THREE.Vector3(0, 0, -1);

    const hit1 = zm.damageZombieByRay(bodyOrigin, bodyDir, 30, 30, 2.0, 1, false, false, []);
    expect(hit1.results).toHaveLength(1);
    expect(hit1.results[0].killed).toBe(false);
    expect(hit1.results[0].isHeadshot).toBe(false);
    expect(hit1.results[0].pointsAwarded).toBe(10);

    const hit2 = zm.damageZombieByRay(bodyOrigin, bodyDir, 30, 30, 2.0, 1, false, true, []);
    expect(hit2.results).toHaveLength(1);
    expect(hit2.results[0].killed).toBe(false);
    expect(hit2.results[0].pointsAwarded).toBe(20);

    // 2. Body kill (+60 normal, +120 double points)
    const bodyKillNormal = zm.damageZombieByRay(
      bodyOrigin,
      bodyDir,
      30,
      200,
      2.0,
      1,
      false,
      false,
      []
    );
    expect(bodyKillNormal.results[0].killed).toBe(true);
    expect(bodyKillNormal.results[0].isHeadshot).toBe(false);
    expect(bodyKillNormal.results[0].pointsAwarded).toBe(60);
    expect(zBody.hasHead).toBe(true);

    spawnZombieForCombat(zm, 1, builtMap.barriers, audio);
    const bodyKill2x = zm.damageZombieByRay(bodyOrigin, bodyDir, 30, 200, 2.0, 1, false, true, []);
    expect(bodyKill2x.results[0].killed).toBe(true);
    expect(bodyKill2x.results[0].pointsAwarded).toBe(120);

    // 3. Headshot kill (+100 normal, +200 double points) and pops head (hasHead === false)
    const zHead = spawnZombieForCombat(zm, 1, builtMap.barriers, audio);
    const headOrigin = new THREE.Vector3(0, 1.6, 12);
    const headDir = new THREE.Vector3(0, 0, -1);

    // 75 * 2.0 headshot multiplier = 150 -> exact 1-shot headshot kill on Round 1
    const hsNormal = zm.damageZombieByRay(headOrigin, headDir, 30, 75, 2.0, 1, false, false, []);
    expect(hsNormal.results).toHaveLength(1);
    expect(hsNormal.results[0].isHeadshot).toBe(true);
    expect(hsNormal.results[0].killed).toBe(true);
    expect(hsNormal.results[0].pointsAwarded).toBe(100);
    expect(zHead.hasHead).toBe(false);
    expect(zHead.headMesh?.visible).toBe(false);

    const zHead2 = spawnZombieForCombat(zm, 1, builtMap.barriers, audio);
    const hs2x = zm.damageZombieByRay(headOrigin, headDir, 30, 100, 2.0, 1, false, true, []);
    expect(hs2x.results[0].isHeadshot).toBe(true);
    expect(hs2x.results[0].killed).toBe(true);
    expect(hs2x.results[0].pointsAwarded).toBe(200);
    expect(zHead2.hasHead).toBe(false);

    // 4. Melee kill (+130 normal, +260 double points)
    spawnZombieForCombat(zm, 1, builtMap.barriers, audio);
    const meleeNormal = zm.meleeCheck(
      new THREE.Vector3(0, 1.4, 9.4),
      new THREE.Vector3(0, 0, -1),
      2.4,
      150,
      false,
      false
    );
    expect(meleeNormal).not.toBeNull();
    expect(meleeNormal!.killed).toBe(true);
    expect(meleeNormal!.pointsAwarded).toBe(130);

    spawnZombieForCombat(zm, 1, builtMap.barriers, audio);
    const melee2x = zm.meleeCheck(
      new THREE.Vector3(0, 1.4, 9.4),
      new THREE.Vector3(0, 0, -1),
      2.4,
      150,
      false,
      true
    );
    expect(melee2x).not.toBeNull();
    expect(melee2x!.killed).toBe(true);
    expect(melee2x!.pointsAwarded).toBe(260);
  });

  it('kills high-round zombies in 1 shot when Insta-Kill is active', () => {
    const { scene, builtMap, navGrid } = buildTestMapAndNav();
    const zm = new ZombieManager(scene, MAP_DATA, navGrid);
    const audio = createAudioSpy();

    // Round 31 (non-Hellhound, non-Boss) standard zombie has 4702 HP on v2.0 curve
    const zHigh = spawnZombieForCombat(
      zm,
      31,
      builtMap.barriers,
      audio,
      (z) => z.kind !== 'brute' && !z.isBoss
    );
    expect(zHigh.hp).toBe(calculateZombieHealth(31, 'classic'));
    expect(zHigh.hp).toBeGreaterThan(4000);

    const res = zm.damageZombieByRay(
      new THREE.Vector3(0, 0.9, 12),
      new THREE.Vector3(0, 0, -1),
      30,
      10, // tiny bullet damage
      1.0,
      1,
      true, // instaKill = true
      false,
      []
    );
    expect(res.results).toHaveLength(1);
    expect(res.results[0].killed).toBe(true);
    expect(zHigh.hp).toBe(0);
    expect(zHigh.state).toBe('dying');

    // High-round Hellhound (Round 30, 2161 HP > 2000) is also 1-shot killed by Insta-Kill
    const hound = spawnZombieForCombat(zm, 30, builtMap.barriers, audio);
    expect(hound.kind).toBe('hellhound');
    expect(hound.hp).toBeGreaterThan(2000);
    const houndRes = zm.damageZombieByRay(
      new THREE.Vector3(0, 0.6, 12),
      new THREE.Vector3(0, 0, -1),
      30,
      10,
      1.0,
      1,
      true,
      false,
      []
    );
    expect(houndRes.results).toHaveLength(1);
    expect(houndRes.results[0].killed).toBe(true);
  });

  it('converts surviving damaged zombies into crawlers on explosive splash when makeCrawlers=true', () => {
    const { scene, builtMap, navGrid } = buildTestMapAndNav();
    const zm = new ZombieManager(scene, MAP_DATA, navGrid);
    const audio = createAudioSpy();

    // Round 4 zombie has 450 HP; dealing ~340 splash leaves 110 HP (24.4% <= 35% threshold)
    const z = spawnZombieForCombat(zm, 4, builtMap.barriers, audio);
    expect(z.maxHp).toBe(450);
    expect(z.kind).not.toBe('crawler');

    const results = zm.damageZombiesInRadius(
      new THREE.Vector3(0, 0.5, 8),
      4.0,
      340,
      false,
      false,
      true
    );
    expect(results).toHaveLength(1);
    expect(results[0].killed).toBe(false);
    expect(results[0].becameCrawler).toBe(true);
    expect(z.kind).toBe('crawler');
    expect(z.bodyHeight).toBe(0.55);
    expect(z.speed).toBe(1.1);

    // Verify makeCrawlers=false does NOT convert to crawler
    const zNoCrawl = spawnZombieForCombat(zm, 4, builtMap.barriers, audio);
    const resNoCrawl = zm.damageZombiesInRadius(
      new THREE.Vector3(0, 0.5, 8),
      4.0,
      340,
      false,
      false,
      false
    );
    expect(resNoCrawl[0].killed).toBe(false);
    expect(resNoCrawl[0].becameCrawler).toBe(false);
    expect(zNoCrawl.kind).not.toBe('crawler');
  });

  it('kills all active zombies cleanly via killAllForNuke', () => {
    const { scene, builtMap, navGrid } = buildTestMapAndNav();
    const zm = new ZombieManager(scene, MAP_DATA, navGrid);
    const audio = createAudioSpy();
    const unlocked = new Set<ZoneId>(['courtyard']);

    zm.startRound(3, unlocked, builtMap.barriers);
    stepTime(9.0, 0.1, (dt) => {
      zm.update(dt, new THREE.Vector3(0, 0, 12), false, unlocked, builtMap.barriers, [], audio);
    });

    const beforeCount = zm.getAliveCount();
    expect(beforeCount).toBeGreaterThanOrEqual(4);

    const nukeRes = zm.killAllForNuke(false);
    expect(nukeRes.count).toBe(beforeCount);
    expect(nukeRes.positions).toHaveLength(beforeCount);
    expect(zm.getAliveCount()).toBe(0);
    expect(zm.zombies.every((z) => z.state === 'dying' && z.countedDead)).toBe(true);
  });

  it('absorbs damage with Brute helmet armor and shatters the helmet on headshots', () => {
    const { scene, builtMap, navGrid } = buildTestMapAndNav();
    const zm = new ZombieManager(scene, MAP_DATA, navGrid);
    const audio = createAudioSpy();

    // Round 11 (non-boss, non-hellhound >= 10) guarantees 1 Armored Brute
    const brute = spawnZombieForCombat(zm, 11, builtMap.barriers, audio, (z) => z.kind === 'brute');
    const baseHp = calculateZombieHealth(11, 'classic'); // 1118
    const expectedArmor = Math.round(baseHp * 0.55); // 615
    expect(brute.maxHp).toBe(Math.round(baseHp * 2.1));
    expect(brute.armorHp).toBe(expectedArmor);

    const headOrigin = new THREE.Vector3(0, 2.15, 12);
    const headDir = new THREE.Vector3(0, 0, -1);

    // First headshot (damage 100 * 2.0 = 200 raw): armor absorbs 70% of HP dmg (deals 60), drains 230 armor
    const shot1 = zm.damageZombieByRay(headOrigin, headDir, 30, 100, 2.0, 1, false, false, []);
    expect(shot1.results).toHaveLength(1);
    expect(shot1.results[0].isHeadshot).toBe(true);
    expect(shot1.results[0].damageDealt).toBe(60);
    expect(shot1.results[0].armorBroken).toBeUndefined();
    expect(brute.armorHp).toBeCloseTo(expectedArmor - 230, 3);

    // Heavy headshot (damage 250 * 2.0 = 500 raw -> drains 575 armor >= remaining 385) shatters helmet!
    const shot2 = zm.damageZombieByRay(headOrigin, headDir, 30, 250, 2.0, 1, false, false, []);
    expect(shot2.results[0].isHeadshot).toBe(true);
    expect(shot2.results[0].armorBroken).toBe(true);
    expect(brute.armorHp).toBe(0);

    // After helmet shatters, headshots deal FULL unmitigated damage (100 * 2.0 = 200)
    const hpBeforeUnarmored = brute.hp;
    const shot3 = zm.damageZombieByRay(headOrigin, headDir, 30, 100, 2.0, 1, false, false, []);
    expect(shot3.results[0].isHeadshot).toBe(true);
    expect(shot3.results[0].damageDealt).toBe(200);
    expect(brute.hp).toBe(hpBeforeUnarmored - 200);
  });

  it('supports bullet penetration, wall occlusion vs barrier window shooting, Thundergun cone, and round/hellhound completion', () => {
    const { scene, builtMap, navGrid } = buildTestMapAndNav();
    const zm = new ZombieManager(scene, MAP_DATA, navGrid);
    const audio = createAudioSpy();
    const unlocked = new Set<ZoneId>(['courtyard']);

    // Spawn 4 zombies and line them up in a column along -Z
    zm.startRound(1, unlocked, builtMap.barriers);
    stepTime(12.0, 0.1, (dt) => {
      zm.update(dt, new THREE.Vector3(0, 0, 12), false, unlocked, builtMap.barriers, [], audio);
    });
    expect(zm.zombies.length).toBeGreaterThanOrEqual(4);
    const line = zm.zombies.slice(0, 4);
    line.forEach((z, idx) => {
      z.position.set(0, 0, 10 - idx * 2);
      z.state = 'chasing';
      z.rotationY = 0;
    });

    // Penetration = 2 hits only the 2 closest zombies front-to-back
    const penRes = zm.damageZombieByRay(
      new THREE.Vector3(0, 0.9, 13),
      new THREE.Vector3(0, 0, -1),
      40,
      40,
      1.0,
      2,
      false,
      false,
      []
    );
    expect(penRes.results.map((r) => r.zombie.id)).toEqual([line[0].id, line[1].id]);

    // Solid wall blocks bullets, whereas barrier_window_blocker (blocksBullets: false) lets bullets pass through
    const solidWall = {
      minX: -2,
      maxX: 2,
      minY: 0,
      maxY: 3,
      minZ: 11,
      maxZ: 11.6,
      blocksBullets: true,
    };
    const blocked = zm.damageZombieByRay(
      new THREE.Vector3(0, 0.9, 13),
      new THREE.Vector3(0, 0, -1),
      40,
      40,
      1.0,
      1,
      false,
      false,
      [solidWall]
    );
    expect(blocked.results).toHaveLength(0);
    expect(blocked.hitWorld).toBe(true);

    const windowBlocker = { ...solidWall, blocksBullets: false };
    const throughWindow = zm.damageZombieByRay(
      new THREE.Vector3(0, 0.9, 13),
      new THREE.Vector3(0, 0, -1),
      40,
      40,
      1.0,
      1,
      false,
      false,
      [windowBlocker]
    );
    expect(throughWindow.results).toHaveLength(1);

    // Thundergun cone blasts all zombies ahead while ignoring zombies behind
    const coneHits = zm.damageZombiesInCone(
      new THREE.Vector3(0, 1.4, 13),
      new THREE.Vector3(0, 0, -1),
      16,
      0.42,
      99999,
      false,
      false,
      18
    );
    expect(coneHits.length).toBeGreaterThanOrEqual(4);
    expect(coneHits.every((r) => r.killed)).toBe(true);

    // Round completion & 5s between-round countdown -> nextRoundReady
    zm.reset('classic');
    zm.startRound(5, unlocked, builtMap.barriers); // Round 5 Hellhound round (9 total, active cap 6)
    stepTime(25.0, 0.1, (dt) => {
      zm.update(dt, new THREE.Vector3(0, 0, 12), false, unlocked, builtMap.barriers, [], audio);
      // Clear once when we hit the 6-hellhound simultaneous cap so remaining hounds spawn cleanly
      if (zm.getAliveCount() >= 6 && zm.zombiesToSpawn > 0) {
        zm.killAllForNuke(false);
      }
    });
    expect(zm.zombiesToSpawn).toBe(0);
    expect(zm.getAliveCount()).toBeGreaterThan(0);
    zm.killAllForNuke(false);

    const doneTick = zm.update(
      0.1,
      new THREE.Vector3(0, 0, 12),
      false,
      unlocked,
      builtMap.barriers,
      [],
      audio
    );
    expect(doneTick.roundCompleted).toBe(true);
    expect(doneTick.lastHellhoundDeathPos).not.toBeNull();
    expect(zm.betweenRoundTimer).toBe(5.0);

    let nextReady = false;
    stepTime(5.1, 0.1, (dt) => {
      const u = zm.update(
        dt,
        new THREE.Vector3(0, 0, 12),
        false,
        unlocked,
        builtMap.barriers,
        [],
        audio
      );
      if (u.nextRoundReady) nextReady = true;
    });
    expect(nextReady).toBe(true);
  });
});

// ============================================================================
// 5. PLAYER ECONOMY, PERKS, & LAST STAND (PlayerController.ts, perks.ts)
// ============================================================================

describe('5. Player Economy, Perks, & Last Stand (PlayerController.ts, perks.ts)', () => {
  it('defines all 8 Perk-a-Colas accurately and applies Juggernog (250 HP) & Stamin-Up (2x stamina)', () => {
    expect(PERK_LIST).toHaveLength(8);
    expect(PERKS.quick_revive.requiresPower).toBe(false);
    expect(PERKS.quick_revive.maxUsesSolo).toBe(3);
    expect(PERKS.juggernog.requiresPower).toBe(true);
    expect(PERKS.speed_cola.requiresPower).toBe(true);
    expect(PERKS.double_tap.requiresPower).toBe(true);
    expect(PERKS.stamin_up.requiresPower).toBe(true);
    expect(PERKS.phd_slider.requiresPower).toBe(true);
    expect(PERKS.deadshot.requiresPower).toBe(true);
    expect(PERKS.mule_kick.requiresPower).toBe(true);

    const pc = new PlayerController(createFakeCanvas(), MAP_DATA.playerSpawn, 0);
    expect(pc.state.hp).toBe(100);
    expect(pc.state.maxHp).toBe(100);
    expect(pc.state.stamina).toBe(100);
    expect(pc.state.maxStamina).toBe(100);
    expect(pc.state.points).toBe(500);

    // Economy: awardPoints (1x & 2x) and spendPoints
    expect(pc.awardPoints(100, false)).toBe(100);
    expect(pc.state.points).toBe(600);
    expect(pc.awardPoints(100, true)).toBe(200);
    expect(pc.state.points).toBe(800);
    expect(pc.spendPoints(900)).toBe(false);
    expect(pc.state.points).toBe(800);
    expect(pc.spendPoints(300)).toBe(true);
    expect(pc.state.points).toBe(500);

    // Juggernog boosts maxHp 100 -> 250
    pc.addPerk('juggernog');
    expect(pc.state.perks.has('juggernog')).toBe(true);
    expect(pc.state.maxHp).toBe(250);
    expect(pc.state.hp).toBe(250);

    // Stamin-Up doubles maxStamina 100 -> 200
    pc.addPerk('stamin_up');
    expect(pc.state.perks.has('stamin_up')).toBe(true);
    expect(pc.state.maxStamina).toBe(200);
    expect(pc.state.stamina).toBe(200);

    // Hardcore Juggernog scales 80 -> 200
    pc.reset(MAP_DATA.playerSpawn, 0, 'hardcore');
    expect(pc.state.maxHp).toBe(80);
    pc.addPerk('juggernog');
    expect(pc.state.maxHp).toBe(200);
    expect(pc.state.hp).toBe(200);
  });

  it('saves solo player via Quick Revive up to 3 uses and triggers gameOver without it', () => {
    const pc = new PlayerController(createFakeCanvas(), MAP_DATA.playerSpawn, 0);
    const threatPos = new THREE.Vector3(0, 0, 10);

    // 3 solo self-revive cycles
    for (let use = 1; use <= 3; use++) {
      pc.addPerk('quick_revive');
      const res = pc.takeDamage(999, threatPos, 'classic');
      expect(res).toMatchObject({ downed: true, gameOver: false, hitApplied: true });
      expect(pc.state.isDowned).toBe(true);
      expect(pc.state.perks.has('quick_revive')).toBe(false);
      expect(pc.state.quickReviveUses).toBe(use);

      // Additional damage while downed is ignored
      const ignored = pc.takeDamage(50, threatPos, 'classic');
      expect(ignored).toMatchObject({ downed: false, gameOver: false, hitApplied: false });

      // Complete self-revive
      pc.completeRevive();
      expect(pc.state.isDowned).toBe(false);
      expect(pc.state.hp).toBe(pc.state.maxHp);
    }

    // Even if quick_revive were somehow added a 4th time, max 3 uses is strictly enforced
    pc.addPerk('quick_revive');
    const fourthDown = pc.takeDamage(999, threatPos, 'classic');
    expect(fourthDown).toMatchObject({ downed: true, gameOver: true, hitApplied: true });

    // Fresh player without Quick Revive hits gameOver immediately on lethal hit
    pc.reset(MAP_DATA.playerSpawn, 0, 'classic');
    const noQrDown = pc.takeDamage(100, threatPos, 'classic');
    expect(noQrDown).toMatchObject({ downed: true, gameOver: true, hitApplied: true });
  });

  it('regenerates health after 3.0s without taking damage (2.1s with Quick Revive)', () => {
    const pc = new PlayerController(createFakeCanvas(), MAP_DATA.playerSpawn, 0);
    const threatPos = new THREE.Vector3(0, 0, 10);

    const hit = pc.takeDamage(60, threatPos, 'classic');
    expect(hit).toMatchObject({ downed: false, gameOver: false, hitApplied: true });
    expect(pc.state.hp).toBe(40);
    expect(pc.state.damageCooldown).toBe(0);

    // Advance 2.8s: must NOT have started regenerating yet
    stepTime(2.8, 0.1, (dt) => {
      pc.update(dt, [], true);
    });
    expect(pc.state.hp).toBe(40);

    // Advance 0.6s more (now at 3.4s > 3.0s): HP must be actively recovering
    stepTime(0.6, 0.1, (dt) => {
      pc.update(dt, [], true);
    });
    expect(pc.state.hp).toBeGreaterThan(40);
    expect(pc.state.hp).toBeLessThan(100);

    // Taking damage mid-regen resets cooldown and pauses regen again
    pc.takeDamage(10, threatPos, 'classic');
    const hpAfterInterrupt = pc.state.hp;
    stepTime(2.0, 0.1, (dt) => {
      pc.update(dt, [], true);
    });
    expect(pc.state.hp).toBe(hpAfterInterrupt);

    // Wait past 3.0s + full regen window -> restored to exact maxHp (100)
    stepTime(4.2, 0.1, (dt) => {
      pc.update(dt, [], true);
    });
    expect(pc.state.hp).toBe(100);
  });
});

// ============================================================================
// 6. POWER-UPS & DROP RULES (PowerUpManager.ts)
// ============================================================================

describe('6. Power-Ups & Drop Rules (PowerUpManager.ts)', () => {
  function createPowerUpCallbacks() {
    const events = {
      maxAmmo: 0,
      nuke: 0,
      carpenter: 0,
      fireSaleStart: 0,
      fireSaleEnd: 0,
      announcements: [] as AnnouncementEvent[],
      points: [] as Array<{ pts: number; label: string }>,
    };
    const callbacks: PowerUpEffectCallbacks = {
      onMaxAmmo: () => {
        events.maxAmmo++;
      },
      onNuke: () => {
        events.nuke++;
      },
      onCarpenter: () => {
        events.carpenter++;
      },
      onFireSaleStart: () => {
        events.fireSaleStart++;
      },
      onFireSaleEnd: () => {
        events.fireSaleEnd++;
      },
      onAnnounce: (ev) => {
        events.announcements.push(ev);
      },
      onAwardPoints: (pts, label) => {
        events.points.push({ pts, label });
      },
    };
    return { events, callbacks };
  }

  it('triggers callbacks and exact 30s timers for all 6 power-up types', () => {
    const scene = new THREE.Scene();
    const pm = new PowerUpManager(scene);
    const audio = createAudioSpy();
    const { events, callbacks } = createPowerUpCallbacks();
    const pos = new THREE.Vector3(0, 0, 12);

    const pickup = (type: PowerUpType) => {
      const ent = pm.maybeDrop(pos, type, true);
      expect(ent).not.toBeNull();
      expect(ent!.type).toBe(type);
      pm.update(0.05, pos, callbacks, audio);
    };

    // 1. Max Ammo
    pickup('max_ammo');
    expect(events.maxAmmo).toBe(1);

    // 2. Nuke (+400)
    pickup('nuke');
    expect(events.nuke).toBe(1);
    expect(events.points).toContainEqual({ pts: 400, label: 'KABOOM' });

    // 3. Carpenter (+200)
    pickup('carpenter');
    expect(events.carpenter).toBe(1);
    expect(events.points).toContainEqual({ pts: 200, label: 'CARPENTER' });

    // 4-6. Timed 30s power-ups: Insta-Kill, Double Points, Fire Sale
    pickup('insta_kill');
    pickup('double_points');
    pickup('fire_sale');

    expect(pm.isActive('insta_kill')).toBe(true);
    expect(pm.isActive('double_points')).toBe(true);
    expect(pm.isActive('fire_sale')).toBe(true);
    expect(events.fireSaleStart).toBe(1);
    expect(events.fireSaleEnd).toBe(0);

    // Still active at 29.5s
    const away = new THREE.Vector3(20, 0, 20);
    stepTime(29.5, 0.1, (dt) => {
      pm.update(dt, away, callbacks, audio);
    });
    expect(pm.isActive('insta_kill')).toBe(true);
    expect(pm.isActive('double_points')).toBe(true);
    expect(pm.isActive('fire_sale')).toBe(true);
    expect(events.fireSaleEnd).toBe(0);

    // Expires right after 30.0s total and invokes onFireSaleEnd
    stepTime(0.6, 0.1, (dt) => {
      pm.update(dt, away, callbacks, audio);
    });
    expect(pm.isActive('insta_kill')).toBe(false);
    expect(pm.isActive('double_points')).toBe(false);
    expect(pm.isActive('fire_sale')).toBe(false);
    expect(events.fireSaleEnd).toBe(1);
    expect(pm.getActiveList()).toHaveLength(0);
  });

  it('enforces max 4 random drops per round, 4s spacing, and allows forceType to bypass the cap', () => {
    const scene = new THREE.Scene();
    const pm = new PowerUpManager(scene);
    const audio = createAudioSpy();
    const { callbacks } = createPowerUpCallbacks();
    const away = new THREE.Vector3(30, 0, 30);

    // Deterministic RNG always below BASE_DROP_CHANCE (0.09)
    vi.spyOn(Math, 'random').mockReturnValue(0.01);

    // Spawn 4 random drops spaced >4s apart
    for (let i = 0; i < 4; i++) {
      const drop = pm.maybeDrop(new THREE.Vector3(i * 3, 0, 0), undefined, false);
      expect(drop).not.toBeNull();
      expect(drop!.type).not.toBe('carpenter'); // barriersDamaged=false excludes carpenter

      // Immediate second drop violates 4s spacing rule
      const tooSoon = pm.maybeDrop(new THREE.Vector3(i * 3 + 1, 0, 2), undefined, false);
      expect(tooSoon).toBeNull();

      stepTime(4.1, 0.1, (dt) => {
        pm.update(dt, away, callbacks, audio);
      });
    }

    // 5th random drop in the same round MUST be rejected (cap = 4)
    const fifthRandom = pm.maybeDrop(new THREE.Vector3(0, 0, 5), undefined, true);
    expect(fifthRandom).toBeNull();

    // Forced drop (e.g., final Hellhound Max Ammo) bypasses both cap and spacing!
    const forcedMaxAmmo = pm.maybeDrop(new THREE.Vector3(2, 0, 5), 'max_ammo', false);
    expect(forcedMaxAmmo).not.toBeNull();
    expect(forcedMaxAmmo!.type).toBe('max_ammo');

    // Starting a new round resets the per-round random drop cap
    pm.onNewRound();
    const nextRoundDrop = pm.maybeDrop(new THREE.Vector3(5, 0, 5), undefined, true);
    expect(nextRoundDrop).not.toBeNull();
  });

  it('despawns untouched drops after 25s and reflects Double Points in Nuke/Carpenter banners', () => {
    const scene = new THREE.Scene();
    const pm = new PowerUpManager(scene);
    const audio = createAudioSpy();
    const { events, callbacks } = createPowerUpCallbacks();
    const away = new THREE.Vector3(30, 0, 30);

    const drop = pm.maybeDrop(new THREE.Vector3(0, 0, 0), 'max_ammo');
    expect(drop).not.toBeNull();
    expect(pm.drops).toHaveLength(1);

    // After 24.5s still present
    stepTime(24.5, 0.1, (dt) => {
      pm.update(dt, away, callbacks, audio);
    });
    expect(pm.drops).toHaveLength(1);

    // After 25.1s total, despawned cleanly
    stepTime(0.6, 0.1, (dt) => {
      pm.update(dt, away, callbacks, audio);
    });
    expect(pm.drops).toHaveLength(0);

    // Double Points active -> Nuke & Carpenter banners show 800 / 400 pts
    const origin = new THREE.Vector3(0, 0, 12);
    pm.maybeDrop(origin, 'double_points');
    pm.update(0.05, origin, callbacks, audio);
    pm.maybeDrop(origin, 'nuke');
    pm.update(0.05, origin, callbacks, audio);
    pm.maybeDrop(origin, 'carpenter');
    pm.update(0.05, origin, callbacks, audio);

    const nukeAnn = events.announcements.find((a) => a.title === 'KABOOM!');
    const carpAnn = events.announcements.find((a) => a.title === 'CARPENTER!');
    expect(nukeAnn?.subtitle).toContain('+800 PTS');
    expect(carpAnn?.subtitle).toContain('+400 PTS');
  });
});

// ============================================================================
// 7. INTERACTABLES (Interactables.ts)
// ============================================================================

describe('7. Interactables (Interactables.ts)', () => {
  function createInteractHarness(initialPlayerOverrides: Partial<PlayerState> = {}) {
    const { scene, builtMap, navGrid } = buildTestMapAndNav();
    const vfx = new VFXManager(scene);
    const audio = createAudioSpy();
    const manager = new InteractablesManager(builtMap);
    const player = createMockPlayerState(initialPlayerOverrides);

    const log = {
      doorsOpened: [] as DoorRuntime[],
      powerActivatedCount: 0,
      weaponChangedCount: 0,
      popups: [] as Array<{ amount: number; label?: string; negative?: boolean }>,
      announcements: [] as AnnouncementEvent[],
      stats: {
        doorsOpened: 0,
        barriersRepaired: 0,
        mysteryBoxUses: 0,
        packAPunches: 0,
      },
    };

    const ctx: InteractContext = {
      player,
      builtMap,
      mapDef: MAP_DATA,
      powerOn: false,
      unlockedZones: new Set<ZoneId>(['courtyard']),
      fireSaleActive: false,
      doublePointsActive: false,
      audio,
      vfx,
      onDoorOpened: (door) => {
        log.doorsOpened.push(door);
        navGrid.rebuildBlocked(getActiveColliders(builtMap));
        ctx.unlockedZones = navGrid.getReachableZones(builtMap.doors);
      },
      onPowerActivated: () => {
        ctx.powerOn = true;
        log.powerActivatedCount++;
      },
      onWeaponChanged: () => {
        log.weaponChangedCount++;
      },
      onPointsPopup: (amount, label, negative) => {
        log.popups.push({ amount, label, negative });
      },
      onAnnounce: (ev) => {
        log.announcements.push(ev);
      },
      onStatIncrement: (stat) => {
        log.stats[stat]++;
      },
    };

    const placePlayerFacing = (
      px: number,
      pz: number,
      targetX: number,
      targetZ: number,
      zone: ZoneId
    ) => {
      player.position.set(px, 0, pz);
      player.yaw = yawFacing(px, pz, targetX, targetZ);
      player.pitch = 0;
      player.currentZone = zone;
    };

    return { scene, builtMap, navGrid, vfx, audio, manager, player, ctx, log, placePlayerFacing };
  }

  it('handles buyable door purchases, point deduction, and rejection when funds are insufficient', () => {
    const { builtMap, audio, manager, player, ctx, log, placePlayerFacing } = createInteractHarness({
      points: 500,
    });
    const door = builtMap.doors.find((d) => d.def.id === 'door_courtyard_armory')!;
    placePlayerFacing(-10.4, 10, door.def.x, door.def.z, 'courtyard');

    // Insufficient points (500 < 750)
    const promptPoor = manager.update(0.05, ctx, true, false);
    expect(promptPoor?.kind).toBe('door');
    expect(promptPoor?.cost).toBe(750);
    expect(promptPoor?.canAfford).toBe(false);
    expect(door.isOpen).toBe(false);
    expect(player.points).toBe(500);
    expect(audio.count('playDenied')).toBe(1);

    // Sufficient points (1000 >= 750)
    player.points = 1000;
    const promptRich = manager.update(0.05, ctx, true, false);
    expect(promptRich?.kind).toBe('door');
    expect(promptRich?.canAfford).toBe(true);
    expect(door.isOpen).toBe(true);
    expect(player.points).toBe(250);
    expect(log.doorsOpened).toHaveLength(1);
    expect(log.stats.doorsOpened).toBe(1);
    expect(ctx.unlockedZones.has('armory')).toBe(true);
    expect(audio.count('playDoorOpen')).toBe(1);
  });

  it('handles barrier hold repair (+10 pts), Speed Cola speed boost, and round repair point cap', () => {
    const { builtMap, manager, player, ctx, log, placePlayerFacing } = createInteractHarness({
      points: 0,
    });
    const barrier = builtMap.barriers.find((b) => b.def.id === 'barrier_courtyard_sw')!;
    barrier.planks = 0;

    placePlayerFacing(
      barrier.def.insidePos.x,
      barrier.def.insidePos.z,
      barrier.def.x,
      barrier.def.z,
      'courtyard'
    );

    // Base repair takes 0.85s: at 0.5s still repairing, by 0.9s repaired +10 pts
    stepTime(0.5, 0.05, (dt) => {
      manager.update(dt, ctx, false, true);
    });
    expect(barrier.planks).toBe(0);
    expect(barrier.repairProgress).toBeGreaterThan(0.5);

    stepTime(0.4, 0.05, (dt) => {
      manager.update(dt, ctx, false, true);
    });
    expect(barrier.planks).toBe(1);
    expect(player.points).toBe(10);
    expect(player.barrierRepairPointsThisRound).toBe(10);
    expect(log.stats.barriersRepaired).toBe(1);

    // Speed Cola roughly halves repair time (0.45s vs 0.85s) -> 0.5s hold completes a plank!
    player.perks.add('speed_cola');
    barrier.repairProgress = 0;
    stepTime(0.5, 0.05, (dt) => {
      manager.update(dt, ctx, false, true);
    });
    expect(barrier.planks).toBe(2);
    expect(player.points).toBe(20);
    expect(player.barrierRepairPointsThisRound).toBe(20);

    // Repair 6 more planks to reach the 80-pt round cap, then 1 more beyond the cap
    for (let i = 0; i < 6; i++) {
      barrier.planks = 0;
      barrier.repairProgress = 0;
      stepTime(0.5, 0.05, (dt) => {
        manager.update(dt, ctx, false, true);
      });
    }
    expect(player.barrierRepairPointsThisRound).toBe(80);
    expect(player.points).toBe(80);

    // 9th plank in the same round: plank still repairs, but NO additional points awarded
    barrier.planks = 0;
    barrier.repairProgress = 0;
    stepTime(0.5, 0.05, (dt) => {
      manager.update(dt, ctx, false, true);
    });
    expect(barrier.planks).toBe(1);
    expect(player.points).toBe(80);
    expect(player.barrierRepairPointsThisRound).toBe(80);
  });

  it('handles wall-buy purchase, half-price standard ammo rebuy, and 4500-pt PaP ammo rebuy', () => {
    const { audio, manager, player, ctx, placePlayerFacing } = createInteractHarness({
      points: 1000,
    });
    const wbM14 = MAP_DATA.wallBuys.find((w) => w.weaponId === 'm14')!;
    placePlayerFacing(wbM14.x, wbM14.z + 1.2, wbM14.x, wbM14.z, 'courtyard');

    // 1. Purchase M14 (500 pts)
    const buyPrompt = manager.update(0.05, ctx, true, false);
    expect(buyPrompt?.kind).toBe('wallbuy');
    expect(buyPrompt?.cost).toBe(500);
    expect(player.points).toBe(500);
    const m14 = player.weapons.find((w) => w.id === 'm14')!;
    expect(m14).toBeDefined();
    expect(m14.upgraded).toBe(false);

    // Full ammo rejects purchase
    const fullPrompt = manager.update(0.05, ctx, true, false);
    expect(fullPrompt?.canAfford).toBe(false);
    expect(player.points).toBe(500);
    expect(audio.count('playDenied')).toBe(1);

    // 2. Deplete ammo -> half-price rebuy (250 pts)
    m14.ammoInMag = 2;
    m14.reserveAmmo = 10;
    const ammoPrompt = manager.update(0.05, ctx, true, false);
    expect(ammoPrompt?.cost).toBe(250);
    expect(ammoPrompt?.canAfford).toBe(true);
    expect(player.points).toBe(250);
    expect(m14.ammoInMag).toBe(WEAPONS.m14.magSize);
    expect(m14.reserveAmmo).toBe(WEAPONS.m14.maxReserve);

    // 3. Upgraded M14 (Mnesia) -> 4500-pt PaP ammo rebuy
    m14.upgraded = true;
    m14.ammoInMag = 4;
    m14.reserveAmmo = 20;
    player.points = 5000;
    const papAmmoPrompt = manager.update(0.05, ctx, true, false);
    expect(papAmmoPrompt?.cost).toBe(4500);
    expect(papAmmoPrompt?.canAfford).toBe(true);
    expect(player.points).toBe(500);
    expect(m14.ammoInMag).toBe(WEAPONS.m14.papMagSize);
    expect(m14.reserveAmmo).toBe(WEAPONS.m14.papMaxReserve);
  });

  it('allows Quick Revive before Power, gates other Perks & PaP on Power Switch, and unlocks them once Power is activated', () => {
    const { audio, manager, player, ctx, log, placePlayerFacing } = createInteractHarness({
      points: 10000,
    });
    const qrDef = MAP_DATA.perkMachines.find((p) => p.id === 'quick_revive')!;
    const jugDef = MAP_DATA.perkMachines.find((p) => p.id === 'juggernog')!;
    const psDef = MAP_DATA.powerSwitch;
    const papDef = MAP_DATA.packAPunch;

    // 1. Quick Revive works BEFORE power!
    placePlayerFacing(qrDef.x + 1.2, qrDef.z, qrDef.x, qrDef.z, 'courtyard');
    const qrPrompt = manager.update(0.05, ctx, true, false);
    expect(qrPrompt?.kind).toBe('perk');
    expect(qrPrompt?.cost).toBe(500);
    expect(player.perks.has('quick_revive')).toBe(true);
    expect(player.points).toBe(9500);

    // 2. Juggernog denied BEFORE power
    placePlayerFacing(jugDef.x, jugDef.z + 1.3, jugDef.x, jugDef.z, 'generator');
    const jugOff = manager.update(0.05, ctx, true, false);
    expect(jugOff?.kind).toBe('perk');
    expect(jugOff?.canAfford).toBe(false);
    expect(player.perks.has('juggernog')).toBe(false);
    expect(player.points).toBe(9500);

    // 3. Pack-a-Punch denied BEFORE power
    placePlayerFacing(papDef.x, papDef.z + 1.4, papDef.x, papDef.z, 'generator');
    const papOff = manager.update(0.05, ctx, true, false);
    expect(papOff?.kind).toBe('pap');
    expect(papOff?.canAfford).toBe(false);
    expect(manager.packAPunch.state).toBe('idle');
    expect(player.points).toBe(9500);

    // 4. Activate Power Switch in Generator Hall
    placePlayerFacing(psDef.x, psDef.z + 1.3, psDef.x, psDef.z, 'generator');
    const psPrompt = manager.update(0.05, ctx, true, false);
    expect(psPrompt?.kind).toBe('power');
    expect(ctx.powerOn).toBe(true);
    expect(log.powerActivatedCount).toBe(1);
    expect(audio.count('playPowerOn')).toBe(1);

    // 5. Juggernog now succeeds & raises maxHp to 250!
    placePlayerFacing(jugDef.x, jugDef.z + 1.3, jugDef.x, jugDef.z, 'generator');
    const jugOn = manager.update(0.05, ctx, true, false);
    expect(jugOn?.kind).toBe('perk');
    expect(jugOn?.canAfford).toBe(true);
    expect(player.perks.has('juggernog')).toBe(true);
    expect(player.maxHp).toBe(250);
    expect(player.points).toBe(7000);

    // 6. Pack-a-Punch prompt is now unlocked and affordable!
    placePlayerFacing(papDef.x, papDef.z + 1.4, papDef.x, papDef.z, 'generator');
    const papOn = manager.update(0.05, ctx, false, false);
    expect(papOn?.kind).toBe('pap');
    expect(papOn?.cost).toBe(5000);
    expect(papOn?.canAfford).toBe(true);
  });

  it('handles Mystery Box roll, weapon claim, and Fire Sale 10-pt pricing across pads', () => {
    const { builtMap, audio, manager, player, ctx, log, placePlayerFacing } = createInteractHarness({
      points: 3000,
    });
    ctx.unlockedZones = new Set<ZoneId>(['courtyard', 'armory', 'corridor', 'generator']);

    // Pad 0 (Armory) is active by default
    const armoryPad = builtMap.mysteryBoxPads[0];
    const corridorPad = builtMap.mysteryBoxPads[1];
    expect(armoryPad.boxGroup.visible).toBe(true);
    expect(corridorPad.boxGroup.visible).toBe(false);

    // Roll at active pad #0 (950 pts)
    placePlayerFacing(
      armoryPad.def.x,
      armoryPad.def.z - 1.4,
      armoryPad.def.x,
      armoryPad.def.z,
      'armory'
    );
    const rollPrompt = manager.update(0.05, ctx, true, false);
    expect(rollPrompt?.kind).toBe('mysterybox');
    expect(rollPrompt?.cost).toBe(950);
    expect(player.points).toBe(2050);
    expect(manager.mysteryBox.state).toBe('rolling');
    expect(audio.count('playMysteryBoxRoll')).toBe(1);
    expect(log.stats.mysteryBoxUses).toBe(1);

    // Advance 3.3s -> box becomes ready with a rolled weapon from MYSTERY_BOX_POOL
    stepTime(3.3, 0.1, (dt) => {
      manager.update(dt, ctx, false, false);
    });
    expect(manager.mysteryBox.state).toBe('ready');
    const rolledId = manager.mysteryBox.rolledWeaponId!;
    expect(MYSTERY_BOX_POOL).toContain(rolledId);

    // Claim weapon
    const claimPrompt = manager.update(0.05, ctx, true, false);
    expect(claimPrompt?.label).toContain(WEAPONS[rolledId].name);
    expect(manager.mysteryBox.state).toBe('idle');
    expect(player.weapons.some((w) => w.id === rolledId)).toBe(true);

    // Activate Fire Sale -> ALL pads become visible and cost 10 pts!
    ctx.fireSaleActive = true;
    placePlayerFacing(
      corridorPad.def.x,
      corridorPad.def.z - 1.4,
      corridorPad.def.x,
      corridorPad.def.z,
      'corridor'
    );

    const fsPrompt = manager.update(0.05, ctx, true, false);
    expect(builtMap.mysteryBoxPads.every((p) => p.boxGroup.visible)).toBe(true);
    expect(fsPrompt?.kind).toBe('mysterybox');
    expect(fsPrompt?.cost).toBe(10);
    expect(player.points).toBe(2040);
    expect(manager.mysteryBox.state).toBe('rolling');

    // Advance and claim weapon at Corridor Fire Sale pad
    stepTime(3.3, 0.1, (dt) => {
      manager.update(dt, ctx, false, false);
    });
    expect(manager.mysteryBox.state).toBe('ready');
    const fsRolled = manager.mysteryBox.rolledWeaponId!;
    expect(MYSTERY_BOX_POOL).toContain(fsRolled);
    manager.update(0.05, ctx, true, false);
    expect(manager.mysteryBox.state).toBe('idle');
    expect(player.weapons.some((w) => w.id === fsRolled)).toBe(true);
  });

  it('completes the full Pack-a-Punch 5000-pt lifecycle (idle -> upgrading -> ready -> upgraded weapon)', () => {
    const { audio, manager, player, ctx, log, placePlayerFacing } = createInteractHarness({
      points: 6000,
    });
    ctx.powerOn = true;
    const papDef = MAP_DATA.packAPunch;
    placePlayerFacing(papDef.x, papDef.z + 1.4, papDef.x, papDef.z, 'generator');

    expect(manager.packAPunch.state).toBe('idle');
    expect(player.weapons[0].id).toBe('m1911');
    expect(player.weapons[0].upgraded).toBe(false);

    // 1. Insert M1911 for 5000 pts -> idle -> upgrading
    const startPrompt = manager.update(0.05, ctx, true, false);
    expect(startPrompt?.kind).toBe('pap');
    expect(startPrompt?.cost).toBe(5000);
    expect(player.points).toBe(1000);
    expect(manager.packAPunch.state).toBe('upgrading');
    expect(player.weapons).toHaveLength(0); // weapon currently inside machine
    expect(log.stats.packAPunches).toBe(1);
    expect(audio.count('playPackAPunch')).toBe(1);

    // Mid-upgrade prompt shows busy
    const busyPrompt = manager.update(0.1, ctx, false, false);
    expect(busyPrompt?.canAfford).toBe(false);
    expect(manager.packAPunch.state).toBe('upgrading');

    // 2. Advance remaining ~3.2s -> upgrading -> ready
    stepTime(3.2, 0.1, (dt) => {
      manager.update(dt, ctx, false, false);
    });
    expect(manager.packAPunch.state).toBe('ready');
    expect(manager.packAPunch.weaponInstance?.id).toBe('m1911');
    expect(manager.packAPunch.weaponInstance?.upgraded).toBe(true);
    expect(audio.count('playPackAPunch')).toBe(2);

    // 3. Claim upgraded Mustang & Sally -> ready -> idle
    const claimPrompt = manager.update(0.05, ctx, true, false);
    expect(claimPrompt?.label).toContain('Mustang & Sally');
    expect(manager.packAPunch.state).toBe('idle');
    expect(manager.packAPunch.weaponInstance).toBeNull();
    expect(player.weapons).toHaveLength(1);
    expect(player.weapons[0].id).toBe('m1911');
    expect(player.weapons[0].upgraded).toBe(true);
    expect(player.weapons[0].ammoInMag).toBe(WEAPONS.m1911.papMagSize);
    expect(player.weapons[0].reserveAmmo).toBe(WEAPONS.m1911.papMaxReserve);

    // 4. Attempting to re-upgrade an already Pack-a-Punched weapon is rejected
    player.points = 10000;
    const alreadyPapPrompt = manager.update(0.05, ctx, true, false);
    expect(alreadyPapPrompt?.canAfford).toBe(false);
    expect(manager.packAPunch.state).toBe('idle');
    expect(player.points).toBe(10000);
    expect(audio.count('playDenied')).toBe(1);
  });

  it('handles Mystery Box Teddy Bear refund & pad relocation, PaP solo auto-return, Quick Revive cap, and downed/zone gating', () => {
    const { builtMap, audio, manager, player, ctx, placePlayerFacing } = createInteractHarness({
      points: 15000,
    });
    ctx.powerOn = true;
    ctx.unlockedZones = new Set<ZoneId>(['courtyard', 'armory', 'corridor', 'generator']);

    // 1. Teddy Bear triggers after 4 uses at current pad -> refunds 950 pts & relocates pad!
    vi.spyOn(Math, 'random').mockReturnValue(0.01);
    const pad0 = builtMap.mysteryBoxPads[0];
    manager.mysteryBox.usesAtCurrentPad = 4;
    placePlayerFacing(pad0.def.x, pad0.def.z - 1.4, pad0.def.x, pad0.def.z, 'armory');

    const ptsBeforeBox = player.points;
    manager.update(0.05, ctx, true, false);
    expect(player.points).toBe(ptsBeforeBox - 950);
    expect(manager.mysteryBox.state).toBe('rolling');

    // Finish roll -> teddy state + 950 refund + laugh audio
    stepTime(3.3, 0.1, (dt) => {
      manager.update(dt, ctx, false, false);
    });
    expect(manager.mysteryBox.state).toBe('teddy');
    expect(player.points).toBe(ptsBeforeBox);
    expect(audio.count('playTeddyLaugh')).toBe(1);

    // Finish teddy + relocation -> returns to idle at a DIFFERENT pad with uses reset to 0
    stepTime(4.2, 0.1, (dt) => {
      manager.update(dt, ctx, false, false);
    });
    expect(manager.mysteryBox.state).toBe('idle');
    expect(manager.mysteryBox.activePadIndex).not.toBe(0);
    expect(manager.mysteryBox.usesAtCurrentPad).toBe(0);

    // 2. Pack-a-Punch 14s timeout auto-returns upgraded weapon cleanly so solo players never lose it
    const papDef = MAP_DATA.packAPunch;
    placePlayerFacing(papDef.x, papDef.z + 1.4, papDef.x, papDef.z, 'generator');
    manager.update(0.05, ctx, true, false);
    expect(manager.packAPunch.state).toBe('upgrading');
    expect(player.weapons).toHaveLength(0);

    stepTime(3.3, 0.1, (dt) => {
      manager.update(dt, ctx, false, false);
    });
    expect(manager.packAPunch.state).toBe('ready');

    stepTime(14.2, 0.1, (dt) => {
      manager.update(dt, ctx, false, false);
    });
    expect(manager.packAPunch.state).toBe('idle');
    expect(player.weapons).toHaveLength(1);
    expect(player.weapons[0].upgraded).toBe(true);

    // 3. Quick Revive machine refuses purchase once quickReviveUses >= 3
    const qrDef = MAP_DATA.perkMachines.find((p) => p.id === 'quick_revive')!;
    player.quickReviveUses = 3;
    placePlayerFacing(qrDef.x + 1.2, qrDef.z, qrDef.x, qrDef.z, 'courtyard');
    const emptyQr = manager.update(0.05, ctx, true, false);
    expect(emptyQr?.kind).toBe('perk');
    expect(emptyQr?.canAfford).toBe(false);
    expect(player.perks.has('quick_revive')).toBe(false);

    // 4. Zone gating: standing in courtyard right next to armory's MP40 wall-buy cannot interact through wall
    const wbMp40 = MAP_DATA.wallBuys.find((w) => w.weaponId === 'mp40')!;
    placePlayerFacing(-11.4, wbMp40.z, wbMp40.x, wbMp40.z, 'courtyard');
    const throughWall = manager.update(0.05, ctx, false, false);
    expect(throughWall?.id).not.toBe(`wallbuy_${wbMp40.id}`);

    // 5. Downed player receives null prompt and cannot interact
    const wbM14 = MAP_DATA.wallBuys.find((w) => w.weaponId === 'm14')!;
    placePlayerFacing(wbM14.x, wbM14.z + 1.2, wbM14.x, wbM14.z, 'courtyard');
    player.isDowned = true;
    const downedPrompt = manager.update(0.05, ctx, true, false);
    expect(downedPrompt).toBeNull();
  });
});

// ============================================================================
// 8. OPERATION OVERDRIVE v2.0 (Balance, Armor, Slide/Vents, 3-Tier PaP, Bosses)
// ============================================================================

describe('8. Operation Overdrive v2.0 (Armor, Slide, 3-Tier PaP, Ammo Mods & Bosses)', () => {
  it('enforces Armor 60% absorption, 0.28s anti-windmill hit-grace, and PhD Slider explosive immunity', () => {
    const pc = new PlayerController(createFakeCanvas(), MAP_DATA.playerSpawn, 0);
    const threatPos = new THREE.Vector3(0, 0, 10);

    // Refill 150 Armor and take 50 melee dmg -> 30 absorbed by armor, 20 to HP
    expect(pc.refillArmor(150)).toBe(true);
    expect(pc.state.armor).toBe(150);
    const hit1 = pc.takeDamage(50, threatPos, 'classic', false);
    expect(hit1.hitApplied).toBe(true);
    expect(hit1.armorHit).toBe(true);
    expect(pc.state.armor).toBe(120);
    expect(pc.state.hp).toBe(80);

    // Immediate duplicate melee hit within 0.28s hit-grace is ignored (anti-windmill!)
    const windmill = pc.takeDamage(50, threatPos, 'classic', false);
    expect(windmill.hitApplied).toBe(false);
    expect(pc.state.hp).toBe(80);

    // After 0.30s elapses, next hit applies normally
    stepTime(0.3, 0.05, (dt) => pc.update(dt, [], true));
    const hit2 = pc.takeDamage(50, threatPos, 'classic', false);
    expect(hit2.hitApplied).toBe(true);

    // PhD Slider grants 100% self-explosive immunity
    pc.addPerk('phd_slider');
    const hpBefore = pc.state.hp;
    const expRes = pc.takeDamage(80, threatPos, 'classic', true);
    expect(expRes.hitApplied).toBe(false);
    expect(pc.state.hp).toBe(hpBefore);
  });

  it('scales 3-Tier Pack-a-Punch, Ammo Caches, and all 4 Elemental Ammo Mods accurately', () => {
    const t0 = createWeaponInstance('ppsh41', false, 0);
    const t1 = createWeaponInstance('ppsh41', true, 1);
    const t2 = createWeaponInstance('ppsh41', true, 2);
    const t3 = createWeaponInstance('ppsh41', true, 3, 'dead_wire');

    expect(getWeaponPapTier(t0)).toBe(0);
    expect(getWeaponPapTier(t3)).toBe(3);
    expect(getPapNextCost(t0)).toBe(5000);
    expect(getPapNextCost(t1)).toBe(12000);
    expect(getPapNextCost(t2)).toBe(25000);
    expect(getPapNextCost(t3)).toBeNull();

    expect(getWeaponDamage(t1)).toBeGreaterThan(getWeaponDamage(t0));
    expect(getWeaponDamage(t2)).toBeGreaterThan(getWeaponDamage(t1));
    expect(getWeaponDamage(t3)).toBeGreaterThan(getWeaponDamage(t2));
    expect(getWeaponDisplayName(t1)).toBe('The Reaper');
    expect(getWeaponDisplayName(t2)).toBe('The Reaper II');
    expect(getWeaponDisplayName(t3)).toBe('The Reaper III');

    expect(getAmmoCacheCost(t0)).toBe(1000);
    expect(getAmmoCacheCost(t3)).toBe(4500);
    expect(Object.keys(AMMO_MODS).sort()).toEqual([
      'cryofreeze',
      'dead_wire',
      'napalm_burst',
      'shatter_blast',
    ]);
  });

  it('schedules and spawns Panzer Soldat (R8/16) & Tesla Abomination (R12/28) with weakpoint crits and Boss HUD state', () => {
    expect(getBossKindForRound(1)).toBeNull();
    expect(getBossKindForRound(8)).toBe('panzer_soldat');
    expect(getBossKindForRound(12)).toBe('tesla_abomination');
    expect(getBossKindForRound(16)).toBe('panzer_soldat');
    expect(getBossKindForRound(20)).toBeNull(); // Hellhound round precedence on multiples of 5
    expect(getBossKindForRound(24)).toBe('panzer_soldat');
    expect(getBossKindForRound(28)).toBe('tesla_abomination');

    const { scene, navGrid } = buildTestMapAndNav();
    const zm = new ZombieManager(scene, MAP_DATA, navGrid);
    zm.reset('classic');
    zm.round = 8;
    const unlocked = new Set<ZoneId>(['courtyard', 'armory', 'generator', 'reactor_yard']);
    const boss = zm.spawnBoss('panzer_soldat', new THREE.Vector3(0, 0, 12), unlocked);
    expect(boss.isBoss).toBe(true);
    expect(boss.kind).toBe('panzer_soldat');
    expect(boss.armorHp).toBeGreaterThan(0);

    const hud = zm.getActiveBossState();
    expect(hud).not.toBeNull();
    expect(hud!.kind).toBe('panzer_soldat');
    expect(hud!.hp).toBe(boss.maxHp);

    // Wunderwaffe chain lightning caps boss burst damage instead of 1-shotting bosses
    const chain = zm.applyChainLightning(boss, 10, 99999, true, false);
    expect(chain.results.length).toBeGreaterThanOrEqual(1);
    expect(boss.hp).toBeGreaterThan(0);
    expect(boss.stunTimer).toBeGreaterThan(0);
  });

  it('unlocks all 6 sectors (including Reactor Yard & Containment Lab) and seals crouch vents until sector doors open', () => {
    const { builtMap, navGrid } = buildTestMapAndNav();
    expect(MAP_DATA.zones).toHaveLength(6);
    expect(builtMap.ventGrates).toHaveLength(2);
    expect(builtMap.armorBenches).toHaveLength(2);
    expect(builtMap.ammoCaches).toHaveLength(2);

    // While all doors closed, both vent grates are active colliders
    const closedCols = getActiveColliders(builtMap);
    expect(closedCols.some((c) => c.doorId === 'door_armory_lab')).toBe(true);
    expect(closedCols.some((c) => c.doorId === 'door_generator_reactor')).toBe(true);

    // Open all 6 doors -> all 6 zones reachable and crouch vent grates drop cleanly
    openDoorsById(
      builtMap,
      navGrid,
      MAP_DATA.doors.map((d) => d.id)
    );
    expect(Array.from(navGrid.getReachableZones(builtMap.doors)).sort()).toEqual([
      'armory',
      'containment_lab',
      'corridor',
      'courtyard',
      'generator',
      'reactor_yard',
    ]);
    const openCols = getActiveColliders(builtMap);
    expect(openCols.some((c) => c.doorId === 'door_armory_lab')).toBe(false);
    expect(openCols.some((c) => c.doorId === 'door_generator_reactor')).toBe(false);
  });
});


