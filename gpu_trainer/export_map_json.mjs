#!/usr/bin/env node
/**
 * Exports exact MAP_DATA, WEAPONS, and PERKS from TypeScript into gpu_trainer/map_export.json
 * so the PyTorch CUDA vectorized simulator stays 1:1 synced with the live 3D game.
 */
import { execSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';

const ROOT = path.resolve(import.meta.dirname, '..');
const OUT = path.join(import.meta.dirname, 'map_export.json');

const tmpRunner = `/tmp/export_map_bundle.mjs`;
const entryCode = `
import { MAP_DATA } from '${ROOT}/src/config/mapData.ts';
import { WEAPONS, MYSTERY_BOX_POOL } from '${ROOT}/src/config/weapons.ts';
import { PERKS } from '${ROOT}/src/config/perks.ts';
import fs from 'node:fs';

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

const payload = {
  mapName: MAP_DATA.name,
  playerSpawn: MAP_DATA.playerSpawn,
  playerSpawnYaw: MAP_DATA.playerSpawnYaw,
  zones: MAP_DATA.zones,
  walls,
  doors,
  barriers: MAP_DATA.barriers,
  wallBuys: MAP_DATA.wallBuys,
  perkMachines: MAP_DATA.perkMachines,
  mysteryBoxPads: MAP_DATA.mysteryBoxPads,
  powerSwitch: MAP_DATA.powerSwitch,
  packAPunch: MAP_DATA.packAPunch,
  hellhoundSpawns: MAP_DATA.hellhoundSpawns,
  weapons: WEAPONS,
  mysteryBoxPool: MYSTERY_BOX_POOL,
  perks: PERKS,
};

fs.writeFileSync(${JSON.stringify(OUT)}, JSON.stringify(payload, null, 2));
console.log('Exported map_export.json:', walls.length, 'walls,', doors.length, 'doors,', MAP_DATA.barriers.length, 'barriers,', Object.keys(WEAPONS).length, 'weapons');
`;

const tmpEntry = '/tmp/export_map_entry.ts';
fs.writeFileSync(tmpEntry, entryCode, 'utf8');
execSync(
  `npx esbuild "${tmpEntry}" --bundle --platform=node --format=esm --outfile="${tmpRunner}" && node "${tmpRunner}"`,
  { cwd: ROOT, stdio: 'inherit' }
);
