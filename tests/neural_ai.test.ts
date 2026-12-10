import { describe, expect, it } from 'vitest';
import { NeuralNet, getTotalParamCount } from '../src/ai/NeuralNet';
import {
  decodeOutputsToControl,
  detectActiveTactics,
  extractSensors,
} from '../src/ai/Sensors';
import { TRAINED_BRAINS } from '../src/ai/trainedBrains';
import { evaluateBrain } from '../src/ai/HeadlessSim';
import { MAP_DATA } from '../src/config/mapData';
import { NN_INPUT_SIZE, NN_OUTPUT_SIZE, type SensorWorldSnapshot } from '../src/ai/types';

describe('Project Lazarus — Recurrent Neural Network & Neuroevolution AI', () => {
  it('constructs exact 2,404-parameter Elman RNN with bounded activations & recurrent memory', () => {
    expect(getTotalParamCount()).toBe(2404);
    const net = NeuralNet.createRandom();
    expect(net.params.length).toBe(2404);

    const inp = new Float32Array(NN_INPUT_SIZE);
    inp[0] = 1.0; // full HP
    inp[8] = 0.8; // zombie near
    inp[10] = 1.0; // zombie dead ahead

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

    // Recurrent memory updates after forward pass and resets cleanly
    const memNorm = net.recurrent.reduce((acc, v) => acc + Math.abs(v), 0);
    expect(memNorm).toBeGreaterThan(0);
    net.resetMemory();
    const afterReset = net.recurrent.reduce((acc, v) => acc + Math.abs(v), 0);
    expect(afterReset).toBe(0);
  });

  it('supports crossover, mutation, and exact JSON round-trip serialization', () => {
    const a = NeuralNet.createRandom();
    const b = NeuralNet.createRandom();
    const child = NeuralNet.crossover(a, b).mutate(0.15, 0.25);
    expect(child.params.length).toBe(2404);

    const json = child.toJSON({
      id: 'test',
      name: 'Test Brain',
      generation: 3,
      fitness: 123,
      summary: 'unit test',
      metrics: TRAINED_BRAINS.milestones[0].metrics,
    });
    const restored = NeuralNet.fromJSON(json);
    for (let i = 0; i < restored.params.length; i++) {
      expect(Math.abs(restored.params[i] - child.params[i])).toBeLessThan(0.001);
    }
  });

  it('extracts valid bounded 32-dim egocentric sensors & active tactic telemetry', () => {
    const snap: SensorWorldSnapshot = {
      playerX: 0,
      playerY: 0,
      playerZ: 12,
      playerYaw: 0,
      playerPitch: 0,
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
      unlockedZones: new Set(['courtyard']),
      ownedPerks: new Set(),
      weapons: [{ id: 'm1911', upgraded: false }],
      zombies: [
        { x: 0, y: 0, z: 7, headY: 1.55, bodyRadius: 0.38, alive: true, isCrawler: false, isHellhound: false },
      ],
      interactables: [{ x: -12, z: 10, cost: 750, priority: 0.85, canUseNow: true }],
      powerUps: [],
      promptAffordable: false,
    };
    const colliders = MAP_DATA.walls.map((w) => ({
      minX: w.x - w.w / 2,
      maxX: w.x + w.w / 2,
      minY: w.y - w.h / 2,
      maxY: w.y + w.h / 2,
      minZ: w.z - w.d / 2,
      maxZ: w.z + w.d / 2,
    }));

    const sensors = extractSensors(snap, colliders);
    expect(sensors.length).toBe(NN_INPUT_SIZE);
    for (let i = 0; i < sensors.length; i++) {
      expect(Number.isFinite(sensors[i])).toBe(true);
    }
    // Zombie directly ahead (-Z) at yaw=0 -> Near Z Cos ~ 1.0, Head Align high
    expect(sensors[10]).toBeGreaterThan(0.95);
    expect(sensors[11]).toBeGreaterThan(0.8);

    const net = NeuralNet.fromJSON(TRAINED_BRAINS.milestones[TRAINED_BRAINS.milestones.length - 1]);
    const ctrl = decodeOutputsToControl(net.forward(sensors));
    const detected = detectActiveTactics(snap, sensors, ctrl);
    expect(typeof detected.thought).toBe('string');
    expect(detected.thought.length).toBeGreaterThan(4);
  });

  it('verifies trained Champion neural network dramatically outperforms Gen 1 Rookie on unseen seeds', () => {
    expect(TRAINED_BRAINS.totalGenerations).toBeGreaterThanOrEqual(80);
    expect(TRAINED_BRAINS.milestones.length).toBeGreaterThanOrEqual(4);
    expect(TRAINED_BRAINS.discoveredTactics.length).toBeGreaterThanOrEqual(5);

    const gen1 = NeuralNet.fromJSON(TRAINED_BRAINS.milestones[0]);
    const champ = NeuralNet.fromJSON(
      TRAINED_BRAINS.milestones.find((m) => m.id === 'champion')!
    );

    const r1 = evaluateBrain(gen1, { seed: 7777, maxSeconds: 140, maxRounds: 5 });
    const rc = evaluateBrain(champ, { seed: 7777, maxSeconds: 140, maxRounds: 5 });

    expect(rc.fitness).toBeGreaterThan(r1.fitness * 5);
    expect(rc.kills).toBeGreaterThan(r1.kills + 5);
  });
});
