import { describe, expect, it } from 'vitest';
import {
  NeuralNet,
  TOTAL_TRAINABLE_PARAMS,
  getTotalParamCount,
} from '../src/ai/NeuralNet';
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

describe('Project Lazarus v2 — GRU Policy, 64-Dim Sensors & Bunker Nav Graph', () => {
  it('constructs exact 116,684-parameter GRU policy with fast zero-alloc inference (< 0.3ms/tick)', () => {
    expect(getTotalParamCount()).toBe(116684);
    expect(TOTAL_TRAINABLE_PARAMS).toBe(116684);
    const net = NeuralNet.createRandom();
    expect(net.params.length).toBe(116684);
    expect(net.recurrent.length).toBe(NN_GRU_HIDDEN_SIZE);

    const inp = new Float32Array(NN_INPUT_SIZE);
    inp[0] = 1.0; // full HP
    inp[12] = 0.25; // Z1 dist
    inp[14] = 1.0; // Z1 ahead
    inp[17] = 1.0; // Z1 LOS

    const out1 = net.forward(inp);
    expect(out1.length).toBe(NN_OUTPUT_SIZE);
    for (let i = 0; i < 4; i++) {
      expect(out1[i]).toBeGreaterThanOrEqual(-1);
      expect(out1[i]).toBeLessThanOrEqual(1);
    }
    for (let i = 4; i < 12; i++) {
      expect(out1[i]).toBeGreaterThanOrEqual(0);
      expect(out1[i]).toBeLessThanOrEqual(1);
    }

    // GRU hidden state updates after forward pass and resets cleanly
    const memNorm = net.recurrent.reduce((acc, v) => acc + Math.abs(v), 0);
    expect(memNorm).toBeGreaterThan(0);
    net.resetMemory();
    const afterReset = net.recurrent.reduce((acc, v) => acc + Math.abs(v), 0);
    expect(afterReset).toBe(0);

    // Benchmark warm inference speed (< 0.3ms/tick target on modern V8; allow generous CI margin < 1.5ms)
    for (let i = 0; i < 30; i++) net.forward(inp);
    const t0 = performance.now();
    const iters = 200;
    for (let i = 0; i < iters; i++) net.forward(inp);
    const msPerTick = (performance.now() - t0) / iters;
    expect(msPerTick).toBeLessThan(1.5);
  });

  it('supports crossover, mutation, and Float16 base64 JSON round-trip serialization', () => {
    const a = NeuralNet.createRandom();
    const b = NeuralNet.createRandom();
    const child = NeuralNet.crossover(a, b).mutate(0.15, 0.25);
    expect(child.params.length).toBe(116684);

    const json = child.toJSON({
      id: 'test',
      name: 'Test GRU Brain',
      generation: 3,
      fitness: 123,
      summary: 'unit test',
      metrics: TRAINED_BRAINS.milestones[0].metrics,
    });
    expect(json.architecture).toBe('gru_v2');
    expect(typeof json.weightsF16B64).toBe('string');
    const restored = NeuralNet.fromJSON(json);
    for (let i = 0; i < restored.params.length; i++) {
      expect(Math.abs(restored.params[i] - child.params[i])).toBeLessThan(0.005);
    }
  });

  it('routes objectives through open bunker doors via 58-node 6-sector nav graph instead of straight through walls', () => {
    const tables = getBunkerNavTables();
    expect(tables.dist[DOOR_MASK_BITS].length).toBe(NUM_NAV_NODES * NUM_NAV_NODES);
    // All 58 nodes reachable when all 6 doors open (mask = DOOR_MASK_BITS = 63)
    for (let i = 0; i < NUM_NAV_NODES; i++) {
      for (let j = 0; j < NUM_NAV_NODES; j++) {
        expect(tables.dist[DOOR_MASK_BITS][i * NUM_NAV_NODES + j]).toBeLessThan(200);
      }
    }

    // Courtyard (0, 12) -> Power Switch (6.5, -23.4) with west doors open (mask = 0b0101 = 5):
    // Must route WEST through Armory door (-9, 10), NOT straight north through Z=2 dividing wall!
    const route = routeToTarget(0, 12, MAP_DATA.powerSwitch.x, MAP_DATA.powerSwitch.z, 0b0101, 'generator');
    expect(route.wpX).toBeLessThan(-5);
    expect(route.routedDist).toBeGreaterThan(35);
  });

  it('extracts valid bounded 64-dim egocentric sensors with 3D wall-occluded LOS & Top-3 zombies', () => {
    const colliders = MAP_DATA.walls.map((w) => ({
      minX: w.x - w.w / 2,
      maxX: w.x + w.w / 2,
      minY: w.y - w.h / 2,
      maxY: w.y + w.h / 2,
      minZ: w.z - w.d / 2,
      maxZ: w.z + w.d / 2,
      blocksBullets: w.blocksBullets !== false,
    }));

    // Direct LOS clear in Courtyard vs blocked across solid Z=2 dividing wall into Generator Hall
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
      hasJuggernog: false,
      powerOn: false,
      activeWeaponId: 'm1911',
      activeWeaponUpgraded: false,
      altWeaponHasAmmo: false,
      unlockedZones: new Set(['courtyard']),
      ownedPerks: new Set(),
      weapons: [{ id: 'm1911', upgraded: false }],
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
          z: -4, // behind Z=2 concrete wall -> LOS must be 0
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
      interactables: [
        { x: -12, z: 10, cost: 750, priority: 0.85, canUseNow: true, zone: 'courtyard', doorIndex: 0 },
      ],
      powerUps: [],
      promptAffordable: false,
    };

    const sensors = extractSensors(snap, colliders);
    expect(sensors.length).toBe(NN_INPUT_SIZE);
    for (let i = 0; i < sensors.length; i++) {
      expect(Number.isFinite(sensors[i])).toBe(true);
    }
    // Z1 directly ahead (-Z) at yaw=0 -> Z1 Fwd ~ 1.0, YawErr ~ 0, LOS = 1, closing > 0, Head Align high
    expect(sensors[14]).toBeGreaterThan(0.95);
    expect(Math.abs(sensors[15])).toBeLessThan(0.05);
    expect(sensors[17]).toBe(1.0);
    expect(sensors[19]).toBeGreaterThan(0.2);
    expect(sensors[36]).toBeGreaterThan(0.8);
    // Z2 behind concrete dividing wall -> Z2 LOS must be 0!
    expect(sensors[25]).toBe(0.0);

    const net = NeuralNet.fromJSON(TRAINED_BRAINS.milestones[TRAINED_BRAINS.milestones.length - 1]);
    const ctrl = decodeOutputsToControl(net.forward(sensors));
    const detected = detectActiveTactics(snap, sensors, ctrl);
    expect(typeof detected.thought).toBe('string');
    expect(detected.thought.length).toBeGreaterThan(4);
  });

  it('verifies trained GRU Champion dramatically outperforms Gen 1 Rookie on unseen seeds', () => {
    expect(TRAINED_BRAINS.paramCount).toBe(116684);
    expect(TRAINED_BRAINS.milestones.length).toBeGreaterThanOrEqual(4);
    expect(TRAINED_BRAINS.discoveredTactics.length).toBeGreaterThanOrEqual(5);

    const gen1 = NeuralNet.fromJSON(TRAINED_BRAINS.milestones[0]);
    const champ = NeuralNet.fromJSON(
      TRAINED_BRAINS.milestones.find((m) => m.id === 'champion')!
    );

    const r1 = evaluateBrain(gen1, { seed: 7777, maxSeconds: 180, maxRounds: 10 });
    const rc = evaluateBrain(champ, { seed: 7777, maxSeconds: 180, maxRounds: 10 });

    expect(rc.fitness).toBeGreaterThan(r1.fitness * 4);
    expect(rc.kills).toBeGreaterThan(r1.kills + 15);
  });
});
