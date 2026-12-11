#!/usr/bin/env node
/**
 * Exports exact MAP_DATA, static prop colliders, WEAPONS, PERKS, and precomputed
 * 38-node Bunker Nav Graph tables from TypeScript into gpu_trainer/map_export.json
 * so the PyTorch CUDA vectorized simulator stays 100% 1:1 synced with the live 3D game.
 */
import { execSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const ROOT = path.resolve(import.meta.dirname, '..');
const OUT = path.join(import.meta.dirname, 'map_export.json');
const TMP_DIR = os.tmpdir();
const tmpEntry = path.join(TMP_DIR, 'dead_sector_export_map_entry.ts');
const tmpRunner = path.join(TMP_DIR, 'dead_sector_export_map_bundle.mjs');

const toImportPath = (p) => p.replace(/\\/g, '/');

const entryCode = `
import { MAP_DATA } from '${toImportPath(path.join(ROOT, 'src/config/mapData.ts'))}';
import { WEAPONS, MYSTERY_BOX_POOL } from '${toImportPath(path.join(ROOT, 'src/config/weapons.ts'))}';
import { PERKS } from '${toImportPath(path.join(ROOT, 'src/config/perks.ts'))}';
import { serializeNavGraphForExport } from '${toImportPath(path.join(ROOT, 'src/ai/bunkerNavGraph.ts'))}';
import fs from 'node:fs';

function makeRotatedAABB(cx: number, cz: number, w: number, h: number, d: number, rotationY: number, id: string, zone: string, blocksBullets = true) {
  const cos = Math.abs(Math.cos(rotationY));
  const sin = Math.abs(Math.sin(rotationY));
  const halfW = (w * cos + d * sin) * 0.5;
  const halfD = (w * sin + d * cos) * 0.5;
  return {
    id,
    minX: cx - halfW,
    maxX: cx + halfW,
    minY: 0,
    maxY: h,
    minZ: cz - halfD,
    maxZ: cz + halfD,
    zone,
    blocksBullets,
  };
}

const walls = MAP_DATA.walls.map((w) => ({
  id: w.id,
  minX: w.x - w.w / 2,
  maxX: w.x + w.w / 2,
  minY: w.y - w.h / 2,
  maxY: w.y + w.h / 2,
  minZ: w.z - w.d / 2,
  maxZ: w.z + w.d / 2,
  zone: w.zone,
  blocksBullets: w.blocksBullets !== false,
}));

// Include machine & prop colliders matching MapBuilder.ts / HeadlessSim.ts 1:1
for (const pm of MAP_DATA.perkMachines) {
  walls.push(makeRotatedAABB(pm.x, pm.z, 1.18, 2.35, 0.92, pm.rotationY, 'perk_' + pm.id, pm.zone, true));
}
for (const pad of MAP_DATA.mysteryBoxPads) {
  walls.push(makeRotatedAABB(pad.x, pad.z, 2.35, 0.95, 1.05, pad.rotationY, 'mystery_box_' + pad.id, pad.zone, true));
}
for (const bench of MAP_DATA.armorBenches) {
  walls.push(makeRotatedAABB(bench.x, bench.z, 1.45, 1.55, 0.95, bench.rotationY, 'armor_bench_' + bench.id, bench.zone, true));
}
for (const cache of MAP_DATA.ammoCaches) {
  walls.push(makeRotatedAABB(cache.x, cache.z, 1.35, 0.9, 0.85, cache.rotationY, 'ammo_cache_' + cache.id, cache.zone, true));
}
walls.push(makeRotatedAABB(MAP_DATA.powerSwitch.x, MAP_DATA.powerSwitch.z, 1.0, 2.2, 0.65, MAP_DATA.powerSwitch.rotationY, 'power_switch', MAP_DATA.powerSwitch.zone, true));
walls.push(makeRotatedAABB(MAP_DATA.packAPunch.x, MAP_DATA.packAPunch.z, 2.24, 2.8, 1.24, MAP_DATA.packAPunch.rotationY, 'pack_a_punch', MAP_DATA.packAPunch.zone, true));
for (let i = 0; i < MAP_DATA.lights.length; i++) {
  const ld = MAP_DATA.lights[i];
  if (ld.mode === 'fire' && ld.zone === 'courtyard') {
    walls.push({
      id: 'fire_barrel_' + i,
      minX: ld.x - 0.38,
      maxX: ld.x + 0.38,
      minY: 0,
      maxY: 1.05,
      minZ: ld.z - 0.38,
      maxZ: ld.z + 0.38,
      zone: ld.zone,
      blocksBullets: true,
    });
  }
}

const doors = MAP_DATA.doors.map((d) => ({
  id: d.id,
  name: d.name,
  x: d.x,
  z: d.z,
  minX: d.x - d.w / 2,
  maxX: d.x + d.w / 2,
  minY: d.y - d.h / 2,
  maxY: d.y + d.h / 2,
  minZ: d.z - d.d / 2,
  maxZ: d.z + d.d / 2,
  cost: d.cost,
  connects: d.connects,
}));

// Door-linked crouch maintenance vent grates (exact 1:1 parity with MapBuilder.ts)
const doorIdxById = Object.fromEntries(doors.map((d, i) => [d.id, i]));
const ventGrates = [
  {
    id: 'vent_armory_lab',
    linkedDoorId: 'door_armory_lab',
    linkedDoorIdx: doorIdxById['door_armory_lab'],
    minX: -26.0 - 0.3,
    maxX: -26.0 + 0.3,
    minY: 0,
    maxY: 1.45,
    minZ: 14.4 - 0.9,
    maxZ: 14.4 + 0.9,
    blocksBullets: true,
  },
  {
    id: 'vent_generator_reactor',
    linkedDoorId: 'door_generator_reactor',
    linkedDoorIdx: doorIdxById['door_generator_reactor'],
    minX: -10.1 - 0.9,
    maxX: -10.1 + 0.9,
    minY: 0,
    maxY: 1.45,
    minZ: -24.0 - 0.3,
    maxZ: -24.0 + 0.3,
    blocksBullets: true,
  },
];

const navGraph = serializeNavGraphForExport();
const allOpenMask = (1 << doors.length) - 1;

// Sanity check full connectivity when all doors are open
let unreachablePairs = 0;
for (let i = 0; i < navGraph.nodes.length; i++) {
  for (let j = 0; j < navGraph.nodes.length; j++) {
    if (navGraph.dist[allOpenMask][i][j] >= 1e5) unreachablePairs++;
  }
}
if (unreachablePairs > 0) {
  throw new Error('NavGraph mask=' + allOpenMask + ' has ' + unreachablePairs + ' unreachable node pairs!');
}

const payload = {
  mapName: MAP_DATA.name,
  playerSpawn: MAP_DATA.playerSpawn,
  playerSpawnYaw: MAP_DATA.playerSpawnYaw,
  zones: MAP_DATA.zones,
  walls,
  doors,
  ventGrates,
  barriers: MAP_DATA.barriers,
  wallBuys: MAP_DATA.wallBuys,
  perkMachines: MAP_DATA.perkMachines,
  mysteryBoxPads: MAP_DATA.mysteryBoxPads,
  armorBenches: MAP_DATA.armorBenches,
  ammoCaches: MAP_DATA.ammoCaches,
  overrideRelays: MAP_DATA.overrideRelays,
  corridorTraps: MAP_DATA.corridorTraps,
  powerSwitch: MAP_DATA.powerSwitch,
  packAPunch: MAP_DATA.packAPunch,
  hellhoundSpawns: MAP_DATA.hellhoundSpawns,
  weapons: WEAPONS,
  mysteryBoxPool: MYSTERY_BOX_POOL,
  perks: PERKS,
  navGraph,
};

fs.writeFileSync(${JSON.stringify(OUT)}, JSON.stringify(payload));
console.log(
  'Exported map_export.json:',
  walls.length, 'static colliders,',
  doors.length, 'doors,',
  MAP_DATA.barriers.length, 'barriers,',
  Object.keys(WEAPONS).length, 'weapons,',
  navGraph.nodes.length, 'nav nodes (100% connected on mask=' + allOpenMask + ')'
);
`;

fs.writeFileSync(tmpEntry, entryCode, 'utf8');
execSync(
  `npx esbuild "${tmpEntry}" --bundle --platform=node --format=esm --outfile="${tmpRunner}"`,
  { cwd: ROOT, stdio: 'inherit' }
);
execSync(`node "${tmpRunner}"`, { cwd: ROOT, stdio: 'inherit' });
