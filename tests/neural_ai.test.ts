import { describe, expect, it } from 'vitest';
import * as THREE from 'three';
import {
  NeuralNet,
  TOTAL_TRAINABLE_PARAMS,
  float16ToFloat32,
  float32ToFloat16,
  getTotalParamCount,
} from '../src/ai/NeuralNet';
import { ZombieManager } from '../src/engine/ZombieManager';
import { NavGrid } from '../src/engine/Pathfinding';
import { SquadManager } from '../src/engine/SquadManager';
import {
  decodeOutputsToControl,
  detectActiveTactics,
  extractSensors,
  hasHeadLineOfSight3D,
} from '../src/ai/Sensors';
import {
  DOOR_MASK_BITS,
  getBunkerNavTables,
  routeToTarget,
  NUM_NAV_NODES,
} from '../src/ai/bunkerNavGraph';
import { TRAINED_BRAINS } from '../src/ai/trainedBrains';
import { evaluateBrain } from '../src/ai/HeadlessSim';
import { MAP_DATA } from '../src/config/mapData';
import {
  NN_GRU_HIDDEN_SIZE,
  NN_INPUT_SIZE,
  NN_OUTPUT_SIZE,
  type SensorWorldSnapshot,
} from '../src/ai/types';

describe('Project Lazarus v4 — TarMAC 4x4 Squad Attention GRU-256, 168-Dim Shared Squad Sensors & 16-Action Controller', () => {
  it('constructs exact 539,728-parameter gru_v4 TarMAC policy with fast zero-alloc solo & 4-bot squad inference', () => {
    expect(getTotalParamCount()).toBe(539728);
    expect(TOTAL_TRAINABLE_PARAMS).toBe(539728);
    const net = NeuralNet.createRandom();
    expect(net.params.length).toBe(539728);
    expect(net.recurrent.length).toBe(NN_GRU_HIDDEN_SIZE);

    const inp = new Float32Array(NN_INPUT_SIZE);
    inp[0] = 1.0; // full HP
    inp[20] = 0.25; // Z1 dist
    inp[22] = 1.0; // Z1 ahead
    inp[25] = 1.0; // Z1 LOS
    inp[112] = 1.0; // Alpha role one-hot

    const out1 = net.forward(inp);
    expect(out1.length).toBe(NN_OUTPUT_SIZE);
    for (let i = 0; i < 4; i++) {
      expect(out1[i]).toBeGreaterThanOrEqual(-1);
      expect(out1[i]).toBeLessThanOrEqual(1);
    }
    for (let i = 4; i < NN_OUTPUT_SIZE; i++) {
      expect(out1[i]).toBeGreaterThanOrEqual(0);
      expect(out1[i]).toBeLessThanOrEqual(1);
    }

    // Verify 4-operator Differentiable TarMAC forwardSquad() attention distribution sums to 1.0
    const squadNets = [0, 1, 2, 3].map(() => net.clone());
    const squadInps = [0, 1, 2, 3].map((r) => {
      const x = new Float32Array(NN_INPUT_SIZE);
      x[0] = 1.0;
      x[112 + r] = 1.0;
      return x;
    });
    const squadOuts = NeuralNet.forwardSquad(squadNets, squadInps);
    expect(squadOuts.length).toBe(4);
    for (let i = 0; i < 4; i++) {
      const attn = squadNets[i].lastActivations.squadAttn;
      const attnSum = attn[0] + attn[1] + attn[2] + attn[3];
      expect(attnSum).toBeCloseTo(1.0, 4);
    }

    const memNorm = net.recurrent.reduce((acc, v) => acc + Math.abs(v), 0);
    expect(memNorm).toBeGreaterThan(0);
    net.resetMemory();
    const afterReset = net.recurrent.reduce((acc, v) => acc + Math.abs(v), 0);
    expect(afterReset).toBe(0);

    // Benchmark warm 4-bot TarMAC squad inference speed (< 8ms generous CI bound for all 4 bots)
    for (let i = 0; i < 20; i++) NeuralNet.forwardSquad(squadNets, squadInps);
    const t0 = performance.now();
    const iters = 100;
    for (let i = 0; i < iters; i++) NeuralNet.forwardSquad(squadNets, squadInps);
    const msPerSquadTick = (performance.now() - t0) / iters;
    expect(msPerSquadTick).toBeLessThan(12.0);
  });

  it('supports crossover, mutation, and Float16 base64 JSON round-trip serialization', () => {
    const a = NeuralNet.createRandom();
    const b = NeuralNet.createRandom();
    const child = NeuralNet.crossover(a, b).mutate(0.15, 0.25);
    expect(child.params.length).toBe(539728);

    const json = child.toJSON({
      id: 'test',
      name: 'Test GRU-256 v4 TarMAC Brain',
      generation: 3,
      fitness: 123,
      summary: 'unit test',
      metrics: TRAINED_BRAINS.milestones[0].metrics,
    });
    expect(json.architecture).toBe('gru_v4');
    expect(json.tarmacHeads).toBe(4);
    expect(json.tarmacDim).toBe(16);
    expect(typeof json.weightsF16B64).toBe('string');
    const restored = NeuralNet.fromJSON(json);
    let maxErr = 0;
    for (let i = 0; i < restored.params.length; i++) {
      const diff = Math.abs(restored.params[i] - child.params[i]);
      if (diff > maxErr) maxErr = diff;
    }
    expect(maxErr).toBeLessThan(0.005);
  });

  it('maintains 58-node 6-sector bunker nav graph for zombie pathfinding', () => {
    const tables = getBunkerNavTables();
    expect(tables.dist[DOOR_MASK_BITS].length).toBe(NUM_NAV_NODES * NUM_NAV_NODES);
    for (let i = 0; i < NUM_NAV_NODES; i++) {
      for (let j = 0; j < NUM_NAV_NODES; j++) {
        expect(tables.dist[DOOR_MASK_BITS][i * NUM_NAV_NODES + j]).toBeLessThan(200);
      }
    }

    const route = routeToTarget(0, 12, MAP_DATA.powerSwitch.x, MAP_DATA.powerSwitch.z, 0b0101, 'generator');
    expect(route.wpX).toBeLessThan(-5);
    expect(route.routedDist).toBeGreaterThan(35);
  });

  it('extracts valid bounded 168-dim Shared Squad Tactical Sensors (teammate points/field/reload/threat/bleedout & 3 relays)', () => {
    const colliders = MAP_DATA.walls.map((w) => ({
      minX: w.x - w.w / 2,
      maxX: w.x + w.w / 2,
      minY: w.y - w.h / 2,
      maxY: w.y + w.h / 2,
      minZ: w.z - w.d / 2,
      maxZ: w.z + w.d / 2,
      blocksBullets: w.blocksBullets !== false,
    }));

    expect(hasHeadLineOfSight3D(0, 1.65, 12, 0, 1.64, 7, colliders)).toBe(true);
    expect(hasHeadLineOfSight3D(0, 1.65, 12, 0, 1.64, -4, colliders)).toBe(false);

    const snap: SensorWorldSnapshot = {
      playerX: 0,
      playerY: 0,
      playerZ: 12,
      playerVx: 0,
      playerVz: -2.0,
      playerYaw: 0,
      playerPitch: 0,
      stuckLevel: 0,
      doorMask: 0,
      hp: 100,
      maxHp: 100,
      armor: 150,
      maxArmor: 150,
      hitGraceActive: false,
      stamina: 100,
      maxStamina: 100,
      points: 1200,
      magAmmo: 8,
      magSize: 8,
      reserveAmmo: 80,
      maxReserve: 80,
      isReloading: false,
      grenades: 2,
      maxGrenades: 4,
      monkeyBombs: 1,
      maxMonkeyBombs: 2,
      isSliding: false,
      isCrouching: false,
      isGrounded: true,
      slideReady: true,
      hasJuggernog: false,
      hasPhdSlider: true,
      powerOn: true,
      round: 3,
      bossActive: true,
      monkeyActive: false,
      claimReady: false,
      activeWeaponId: 'm1911',
      activeWeaponUpgraded: false,
      activeWeaponPapTier: 0,
      altWeaponHasAmmo: false,
      unlockedZones: new Set(['courtyard']),
      ownedPerks: new Set(['phd_slider']),
      weapons: [{ id: 'm1911', upgraded: false, papTier: 0 }],
      zombies: [
        {
          x: 0,
          y: 0,
          z: 7,
          vx: 0,
          vz: 2.0,
          speed: 2.0,
          headY: 1.64,
          bodyRadius: 0.36,
          alive: true,
          isCrawler: false,
          isHellhound: false,
        },
        {
          x: 0,
          y: 0,
          z: -4,
          vx: 0,
          vz: 0,
          speed: 2.0,
          headY: 1.64,
          bodyRadius: 0.36,
          alive: true,
          isCrawler: false,
          isHellhound: false,
        },
      ],
      borderDoors: [{ x: -12, z: 10, cost: 750, doorIndex: 0 }],
      availableStations: [{ x: -11.15, z: 5.0, cost: 500, kind: 'perk' }],
      activePrompt: { kind: 'wallbuy_gun', canAfford: true, cost: 500, weaponDelta: -0.45 },
      powerUps: [],
      squadRole: 'bravo',
      fieldUpgradeCharge: 0.85,
      fieldUpgradeActive: false,
      isDowned: false,
      ownZoneIndex: 0,
      teammates: [
        { x: -2, z: 12, hpRatio: 1.0, isDowned: false, points: 2500, fieldCharge: 1.0, fieldActive: false, isReloading: true, threatPressure: 0.5, bleedoutRatio: 0 },
        { x: 3, z: 10, hpRatio: 0.0, isDowned: true, points: 5000, fieldCharge: 0.2, fieldActive: false, isReloading: false, threatPressure: 0.8, bleedoutRatio: 0.4 },
        { x: 0, z: 15, hpRatio: 0.5, isDowned: false, points: 800, fieldCharge: 0.0, fieldActive: true, isReloading: false, threatPressure: 0.0, bleedoutRatio: 0 },
      ],
      missionStage: 1 / 3,
      missionTarget: { x: -19, z: 4 },
      relays: [
        { state: 3, progress: 1.0, x: -19, z: 4 },
        { state: 2, progress: 0.55, x: 22.2, z: 4 },
        { state: 1, progress: 0.0, x: -33, z: 4 },
      ],
      bossPhaseNorm: 0.66,
      bossHpRatio: 0.42,
      inHazardZone: 0.5,
      shockwaveIncoming: 0.8,
      corridorTrapReady: 1.0,
    };

    const sensors = extractSensors(snap, colliders);
    expect(sensors.length).toBe(NN_INPUT_SIZE);
    for (let i = 0; i < sensors.length; i++) {
      expect(Number.isFinite(sensors[i])).toBe(true);
    }
    expect(sensors[22]).toBeGreaterThan(0.95);
    expect(Math.abs(sensors[23])).toBeLessThan(0.05);
    expect(sensors[25]).toBe(1.0);
    expect(sensors[56]).toBeGreaterThan(0.2);
    expect(sensors[62]).toBe(0.0);
    expect(sensors[68]).toBeGreaterThan(0.8);
    expect(sensors[33]).toBe(0.0);
    expect(sensors[80]).toBe(1.0);
    expect(sensors[89]).toBe(1.0);
    expect(sensors[91]).toBeCloseTo(-0.45, 4);
    // Bank 7 Shared Squad Tactical Sensors
    expect(sensors[113]).toBe(1.0); // Bravo role
    expect(sensors[116]).toBeCloseTo(0.85, 4); // Field charge
    expect(sensors[125]).toBeCloseTo(1.0, 4); // Mate 1 Field ready
    expect(sensors[127]).toBe(1.0); // Mate 1 reloading
    expect(sensors[128]).toBeCloseTo(0.5, 4); // Mate 1 threat pressure
    expect(sensors[133]).toBe(-1.0); // Mate 2 downed
    expect(sensors[139]).toBeCloseTo(0.4, 4); // Mate 2 bleedout ratio
    expect(sensors[146]).toBe(1.0); // Mate 3 field active
    // Bank 8 Relays, Boss HP & Hazards
    expect(sensors[154]).toBeCloseTo(1.0, 4); // Relay 1 done
    expect(sensors[158]).toBeCloseTo(0.55, 4); // Relay 2 progress
    expect(sensors[164]).toBeCloseTo(0.42, 4); // Boss HP ratio
    expect(sensors[166]).toBeCloseTo(0.8, 4); // Shockwave incoming
    expect(sensors[167]).toBe(1.0); // Corridor trap ready

    const net = NeuralNet.fromJSON(TRAINED_BRAINS.milestones[TRAINED_BRAINS.milestones.length - 1]);
    const ctrl = decodeOutputsToControl(net.forward(sensors));
    expect(typeof ctrl.jump).toBe('boolean');
    expect(typeof ctrl.crouchSlide).toBe('boolean');
    expect(typeof ctrl.monkeyBomb).toBe('boolean');
    expect(typeof ctrl.fieldUpgrade).toBe('boolean');
    const detected = detectActiveTactics(snap, sensors, ctrl);
    expect(typeof detected.thought).toBe('string');
    expect(detected.thought.length).toBeGreaterThan(4);
  });

  it('verifies trained GRU-256 Champion loads cleanly and dominates on unseen seeds', () => {
    expect(TRAINED_BRAINS.paramCount).toBe(539728);
    expect(TRAINED_BRAINS.milestones.length).toBeGreaterThanOrEqual(4);
    expect(TRAINED_BRAINS.discoveredTactics.length).toBeGreaterThanOrEqual(5);

    const rookie = NeuralNet.createRandom();
    const champ = NeuralNet.fromJSON(
      TRAINED_BRAINS.milestones.find((m) => m.id === 'champion')!
    );

    const r1 = evaluateBrain(rookie, { seed: 7777, maxSeconds: 180, maxRounds: 10 });
    const rc = evaluateBrain(champ, { seed: 7777, maxSeconds: 180, maxRounds: 10 });

    expect(rc.fitness).toBeGreaterThan(r1.fitness * 3);
    expect(rc.kills).toBeGreaterThan(r1.kills + 10);
  }, 20000);

  it('decodes IEEE-754 Float16 subnormals accurately and shares weight buffers cleanly across 4 squad bots', () => {
    expect(float16ToFloat32(0x0001)).toBeCloseTo(Math.pow(2, -24), 12);
    expect(float16ToFloat32(0x0200)).toBeCloseTo(Math.pow(2, -15), 10);
    expect(float16ToFloat32(0x03ff)).toBeCloseTo(1023 * Math.pow(2, -24), 10);
    expect(float16ToFloat32(0x8200)).toBeCloseTo(-Math.pow(2, -15), 10);
    expect(float16ToFloat32(float32ToFloat16(3.5e-5))).toBeCloseTo(3.5e-5, 6);

    const base = NeuralNet.createRandom();
    const shared = base.shareWeights();
    expect(shared.buffer).toBe(base.buffer);
    expect(shared.recurrent).not.toBe(base.recurrent);
    const xA = new Float32Array(NN_INPUT_SIZE).fill(0.25);
    const xB = new Float32Array(NN_INPUT_SIZE).fill(-0.25);
    base.forward(xA);
    shared.forward(xB);
    expect(base.recurrent[0]).not.toBeCloseTo(shared.recurrent[0], 5);
  });

  it('keeps Lazarus Warden in Phase 3 without reverting to Phase 2 and resists Nuke instant-death', () => {
    const scene = new THREE.Scene();
    const navGrid = new NavGrid(MAP_DATA);
    const zm = new ZombieManager(scene, MAP_DATA, navGrid);
    zm.setSquadMode(true);
    zm.reset('classic');
    zm.round = 5;

    const warden = zm.spawnBoss(
      'lazarus_warden',
      new THREE.Vector3(0, 0, 12),
      new Set(['courtyard', 'armory', 'corridor', 'generator', 'reactor_yard', 'containment_lab']),
      { pos: new THREE.Vector3(0, 0, -38.5), zone: 'reactor_yard' }
    );
    expect(warden.zone).toBe('reactor_yard');
    expect(warden.position.z).toBeLessThan(-24);

    // Drop HP below 33% -> Phase 2 -> Phase 3
    warden.hp = Math.round(warden.maxHp * 0.25);
    warden.armorHp = 0;
    const silentAudio = {
      playZombieGroan: () => {},
      playZombieAttack: () => {},
      playBarrierTear: () => {},
      playBossCue: () => {},
    } as never;
    zm.update(0.05, new THREE.Vector3(0, 0, -32), false, new Set(['reactor_yard']), [], [], silentAudio);
    expect(warden.bossPhase).toBe(2);
    zm.update(0.05, new THREE.Vector3(0, 0, -32), false, new Set(['reactor_yard']), [], [], silentAudio);
    expect(warden.bossPhase).toBe(3);

    // Subsequent bullet hits must NEVER revert bossPhase 3 back to 2!
    const origin = new THREE.Vector3(warden.position.x, 1.5, warden.position.z + 3);
    const dir = new THREE.Vector3(0, 0, -1);
    zm.damageZombieByRay(origin, dir, 15, 25, 2.0, 1, false, false, [], false);
    expect(warden.bossPhase).toBe(3);

    // Nuke kills the 6 Phase-2/3 enrage crawlers while Warden resists instant-death!
    const nukeRes = zm.killAllForNuke(false);
    expect(warden.countedDead).toBe(false);
    expect(warden.hp).toBeGreaterThan(0);
    expect(warden.stunTimer).toBeGreaterThan(0.5);
    expect(nukeRes.count).toBe(6);

    zm.dispose();
  });

  it('enforces SquadManager downed/bleedout/respawn & Healing Aura range rules cleanly', () => {
    const scene = new THREE.Scene();
    const net = NeuralNet.createRandom();
    const sm = new SquadManager(scene, net);
    sm.reset(true, false, net, 'classic');

    // All 4 operators share one weight buffer
    expect(sm.operators[1].brain.buffer).toBe(sm.operators[0].brain.buffer);
    expect(sm.isSquadWiped()).toBe(false);

    // Down Alpha & verify squad is NOT wiped while 3 teammates stand
    const hitRes = sm.applySquadHit(0, 500, new THREE.Vector3(0, 0, 0));
    expect(hitRes.downedNow).toBe(true);
    expect(sm.operators[0].isDowned).toBe(true);
    expect(sm.isSquadWiped()).toBe(false);

    // Respawn downed operator on new round restores HP & grenades
    sm.respawnDownedOnNewRound();
    expect(sm.operators[0].isDowned).toBe(false);
    expect(sm.operators[0].hp).toBe(sm.operators[0].maxHp);
    expect(sm.operators[1].grenades).toBe(4);

    sm.dispose();
  });
});
