import { MAP_DATA, getZoneAt } from '../config/mapData';
import type { AABB, ZoneId } from '../types';

export interface BunkerNavNode {
  id: number;
  x: number;
  z: number;
  zone: ZoneId | 'door';
  doorIndex?: number; // 0..5 for doorway pass-through nodes
}

export const ZONE_TO_INDEX: Record<ZoneId, number> = {
  courtyard: 0,
  armory: 1,
  corridor: 2,
  generator: 3,
  reactor_yard: 4,
  containment_lab: 5,
};

/**
 * 58 collision-verified strategic walkable waypoints covering all 6 bunker sectors,
 * pillar/chopper training loops, station approaches, and 6 blast doors in BUNKER 04.
 * Shared 1:1 with `gpu_trainer/env_cuda.py` via `gpu_trainer/export_map_json.mjs`.
 */
export const BUNKER_NAV_NODES: readonly BunkerNavNode[] = [
  // Courtyard (0..7)
  { id: 0, x: 0.0, z: 12.0, zone: 'courtyard' }, // Center spawn
  { id: 1, x: 0.0, z: 4.5, zone: 'courtyard' }, // North (M14 / Olympia)
  { id: 2, x: -9.0, z: 10.0, zone: 'courtyard' }, // West door approach
  { id: 3, x: 9.0, z: 10.0, zone: 'courtyard' }, // East door approach
  { id: 4, x: -9.0, z: 5.0, zone: 'courtyard' }, // NW (Quick Revive)
  { id: 5, x: 0.0, z: 19.5, zone: 'courtyard' }, // South mid
  { id: 6, x: -9.0, z: 18.5, zone: 'courtyard' }, // SW corner loop
  { id: 7, x: 8.5, z: 16.5, zone: 'courtyard' }, // SE loop & Armor Bench approach

  // West Armory (8..15)
  { id: 8, x: -15.0, z: 10.0, zone: 'armory' }, // SE door landing (Door 0)
  { id: 9, x: -15.0, z: 4.0, zone: 'armory' }, // East mid (MP40)
  { id: 10, x: -15.0, z: -6.0, zone: 'armory' }, // NE door approach (Door 2)
  { id: 11, x: -23.0, z: 3.0, zone: 'armory' }, // West door approach (Door 5 -> Lab)
  { id: 12, x: -23.0, z: -5.0, zone: 'armory' }, // NW loop (Stakeout)
  { id: 13, x: -19.5, z: -6.8, zone: 'armory' }, // North (Speed Cola)
  { id: 14, x: -17.0, z: 14.5, zone: 'armory' }, // South (Mystery Box)
  { id: 15, x: -23.0, z: 13.0, zone: 'armory' }, // SW loop & Vent A approach

  // East Mess Hall / Corridor (16..23)
  { id: 16, x: 15.0, z: 10.0, zone: 'corridor' }, // SW door landing (Door 1)
  { id: 17, x: 15.0, z: 4.0, zone: 'corridor' }, // West mid (Stamin-Up / STG44)
  { id: 18, x: 15.0, z: -6.0, zone: 'corridor' }, // NW door approach (Door 3)
  { id: 19, x: 23.0, z: 4.0, zone: 'corridor' }, // East mid (AK74u)
  { id: 20, x: 23.0, z: -5.0, zone: 'corridor' }, // NE loop
  { id: 21, x: 19.0, z: -6.8, zone: 'corridor' }, // North (Double Tap)
  { id: 22, x: 18.5, z: 14.5, zone: 'corridor' }, // South (Mystery Box)
  { id: 23, x: 23.0, z: 12.5, zone: 'corridor' }, // SE loop

  // Generator Hall (24..33)
  { id: 24, x: -9.0, z: -6.0, zone: 'generator' }, // West door landing (Door 2)
  { id: 25, x: 9.0, z: -6.0, zone: 'generator' }, // East door landing (Door 3)
  { id: 26, x: -6.0, z: -10.0, zone: 'generator' }, // West Tesla loop
  { id: 27, x: 6.0, z: -12.0, zone: 'generator' }, // East Tesla loop & Power Switch
  { id: 28, x: 0.0, z: -4.5, zone: 'generator' }, // South center
  { id: 29, x: 0.0, z: -16.5, zone: 'generator' }, // North center
  { id: 30, x: -6.4, z: -20.5, zone: 'generator' }, // NW (Juggernog / Vent B)
  { id: 31, x: 7.5, z: -20.5, zone: 'generator' }, // NE door approach (Door 4 -> Reactor)
  { id: 32, x: 0.0, z: -20.5, zone: 'generator' }, // North PaP approach
  { id: 33, x: 0.0, z: -1.2, zone: 'generator' }, // South Box approach

  // North Reactor Yard (34..43)
  { id: 34, x: 7.5, z: -26.8, zone: 'reactor_yard' }, // South door landing (Door 4)
  { id: 35, x: 13.5, z: -28.0, zone: 'reactor_yard' }, // SE (Ammo Cache #2)
  { id: 36, x: 14.5, z: -35.0, zone: 'reactor_yard' }, // East (PPSh-41 Wall-Buy)
  { id: 37, x: 14.0, z: -42.5, zone: 'reactor_yard' }, // NE loop
  { id: 38, x: 0.0, z: -42.0, zone: 'reactor_yard' }, // North (Mystery Box #4)
  { id: 39, x: -13.0, z: -42.0, zone: 'reactor_yard' }, // NW loop
  { id: 40, x: -14.2, z: -35.0, zone: 'reactor_yard' }, // West (PhD Slider)
  { id: 41, x: -13.5, z: -27.5, zone: 'reactor_yard' }, // SW loop & Vent B landing
  { id: 42, x: -6.0, z: -28.5, zone: 'reactor_yard' }, // South-West runway
  { id: 43, x: 5.5, z: -35.5, zone: 'reactor_yard' }, // East chopper flank

  // Containment Lab (44..51)
  { id: 44, x: -29.0, z: 3.0, zone: 'containment_lab' }, // East airlock landing (Door 5)
  { id: 45, x: -29.5, z: -6.5, zone: 'containment_lab' }, // NE (Ammo Cache #1)
  { id: 46, x: -33.0, z: -6.5, zone: 'containment_lab' }, // North (Deadshot Daiquiri)
  { id: 47, x: -37.0, z: -5.5, zone: 'containment_lab' }, // NW loop
  { id: 48, x: -36.5, z: 4.0, zone: 'containment_lab' }, // West (Armor Bench #1)
  { id: 49, x: -36.8, z: 13.5, zone: 'containment_lab' }, // SW loop
  { id: 50, x: -33.0, z: 14.2, zone: 'containment_lab' }, // South (Mule Kick)
  { id: 51, x: -29.0, z: 14.0, zone: 'containment_lab' }, // SE loop & Vent A landing

  // Doorway Pass-Through Nodes (52..57)
  { id: 52, x: -12.0, z: 10.0, zone: 'door', doorIndex: 0 }, // door_courtyard_armory
  { id: 53, x: 12.0, z: 10.0, zone: 'door', doorIndex: 1 }, // door_courtyard_corridor
  { id: 54, x: -12.0, z: -6.0, zone: 'door', doorIndex: 2 }, // door_armory_generator
  { id: 55, x: 12.0, z: -6.0, zone: 'door', doorIndex: 3 }, // door_corridor_generator
  { id: 56, x: 7.5, z: -24.0, zone: 'door', doorIndex: 4 }, // door_generator_reactor
  { id: 57, x: -26.0, z: 3.0, zone: 'door', doorIndex: 5 }, // door_armory_lab
];

export const NUM_NAV_NODES = BUNKER_NAV_NODES.length; // 58
export const NUM_DOORS = MAP_DATA.doors.length; // 6
export const DOOR_NODE_BASE = 52;
export const DOOR_MASK_COUNT = 1 << NUM_DOORS; // 64
export const DOOR_MASK_BITS = DOOR_MASK_COUNT - 1; // 0x3f

/** Approach nodes on each side [sideA, sideB] of doors 0..5 matching MAP_DATA.doors order */
export const DOOR_APPROACH_NODES: ReadonlyArray<readonly [number, number]> = [
  [2, 8], // Door 0: courtyard <-> armory
  [3, 16], // Door 1: courtyard <-> corridor
  [10, 24], // Door 2: armory <-> generator
  [18, 25], // Door 3: corridor <-> generator
  [31, 34], // Door 4: generator <-> reactor_yard
  [11, 44], // Door 5: armory <-> containment_lab
];

export const ZONE_NODE_INDICES: Record<ZoneId, readonly number[]> = {
  courtyard: [0, 1, 2, 3, 4, 5, 6, 7],
  armory: [8, 9, 10, 11, 12, 13, 14, 15],
  corridor: [16, 17, 18, 19, 20, 21, 22, 23],
  generator: [24, 25, 26, 27, 28, 29, 30, 31, 32, 33],
  reactor_yard: [34, 35, 36, 37, 38, 39, 40, 41, 42, 43],
  containment_lab: [44, 45, 46, 47, 48, 49, 50, 51],
};

function makeRotatedAABB2D(
  cx: number,
  cz: number,
  w: number,
  h: number,
  d: number,
  rotationY: number
): AABB {
  const cos = Math.abs(Math.cos(rotationY));
  const sin = Math.abs(Math.sin(rotationY));
  const halfW = (w * cos + d * sin) * 0.5;
  const halfD = (w * sin + d * cos) * 0.5;
  return {
    minX: cx - halfW,
    maxX: cx + halfW,
    minY: 0,
    maxY: h,
    minZ: cz - halfD,
    maxZ: cz + halfD,
  };
}

function buildStaticWalkBoxes(): AABB[] {
  const boxes: AABB[] = [];
  for (const w of MAP_DATA.walls) {
    const minY = w.y - w.h / 2;
    const maxY = w.y + w.h / 2;
    if (maxY < 0.4 || minY > 2.0) continue;
    boxes.push({
      minX: w.x - w.w / 2,
      maxX: w.x + w.w / 2,
      minY,
      maxY,
      minZ: w.z - w.d / 2,
      maxZ: w.z + w.d / 2,
    });
  }
  for (const pm of MAP_DATA.perkMachines) {
    boxes.push(makeRotatedAABB2D(pm.x, pm.z, 1.18, 2.35, 0.92, pm.rotationY));
  }
  for (const pad of MAP_DATA.mysteryBoxPads) {
    boxes.push(makeRotatedAABB2D(pad.x, pad.z, 2.35, 0.95, 1.05, pad.rotationY));
  }
  for (const bench of MAP_DATA.armorBenches) {
    boxes.push(makeRotatedAABB2D(bench.x, bench.z, 1.45, 1.55, 0.95, bench.rotationY));
  }
  for (const cache of MAP_DATA.ammoCaches) {
    boxes.push(makeRotatedAABB2D(cache.x, cache.z, 1.35, 0.9, 0.85, cache.rotationY));
  }
  boxes.push(
    makeRotatedAABB2D(
      MAP_DATA.powerSwitch.x,
      MAP_DATA.powerSwitch.z,
      1.0,
      2.2,
      0.65,
      MAP_DATA.powerSwitch.rotationY
    )
  );
  boxes.push(
    makeRotatedAABB2D(
      MAP_DATA.packAPunch.x,
      MAP_DATA.packAPunch.z,
      2.24,
      2.8,
      1.24,
      MAP_DATA.packAPunch.rotationY
    )
  );
  for (const ld of MAP_DATA.lights) {
    if (ld.mode === 'fire' && ld.zone === 'courtyard') {
      boxes.push({
        minX: ld.x - 0.38,
        maxX: ld.x + 0.38,
        minY: 0,
        maxY: 1.05,
        minZ: ld.z - 0.38,
        maxZ: ld.z + 0.38,
      });
    }
  }
  return boxes;
}

/**
 * Checks whether the 2D XZ segment from (x0,z0) to (x1,z1) is clear of all boxes
 * expanded by `pad` meters.
 */
export function hasWalkSegmentClear(
  x0: number,
  z0: number,
  x1: number,
  z1: number,
  boxes: readonly AABB[],
  pad = 0.36
): boolean {
  const dx = x1 - x0;
  const dz = z1 - z0;
  const segLenSq = dx * dx + dz * dz;
  if (segLenSq < 1e-6) return true;

  const hasDx = Math.abs(dx) > 1e-8;
  const hasDz = Math.abs(dz) > 1e-8;
  const invDx = hasDx ? 1.0 / dx : 0.0;
  const invDz = hasDz ? 1.0 / dz : 0.0;

  for (let i = 0; i < boxes.length; i++) {
    const c = boxes[i];
    if (c.maxY < 0.4 || c.minY > 2.0) continue;

    const minX = c.minX - pad;
    const maxX = c.maxX + pad;
    const minZ = c.minZ - pad;
    const maxZ = c.maxZ + pad;

    let tmin = 0.0;
    let tmax = 1.0;

    if (hasDx) {
      let tx1 = (minX - x0) * invDx;
      let tx2 = (maxX - x0) * invDx;
      if (tx1 > tx2) {
        const tmp = tx1;
        tx1 = tx2;
        tx2 = tmp;
      }
      if (tx1 > tmin) tmin = tx1;
      if (tx2 < tmax) tmax = tx2;
      if (tmin > tmax) continue;
    } else if (x0 < minX || x0 > maxX) {
      continue;
    }

    if (hasDz) {
      let tz1 = (minZ - z0) * invDz;
      let tz2 = (maxZ - z0) * invDz;
      if (tz1 > tz2) {
        const tmp = tz1;
        tz1 = tz2;
        tz2 = tmp;
      }
      if (tz1 > tmin) tmin = tz1;
      if (tz2 < tmax) tmax = tz2;
      if (tmin > tmax) continue;
    } else if (z0 < minZ || z0 > maxZ) {
      continue;
    }

    if (tmin <= tmax && tmax >= 0.0 && tmin <= 1.0) {
      return false;
    }
  }
  return true;
}

export interface BunkerNavTables {
  /** nextHop[doorMask][src * N + dst] = immediate next node index along shortest path */
  nextHop: Int16Array[];
  /** dist[doorMask][src * N + dst] = shortest path distance in meters (1e6 if unreachable) */
  dist: Float32Array[];
}

const INF_DIST = 1e6;
let CACHED_TABLES: BunkerNavTables | null = null;

/**
 * Computes (once) exact Floyd-Warshall shortest paths across all 64 door-mask combinations.
 * Identical graph is exported into `gpu_trainer/map_export.json` for 1:1 GPU parity.
 */
export function getBunkerNavTables(): BunkerNavTables {
  if (CACHED_TABLES) return CACHED_TABLES;

  const N = NUM_NAV_NODES;
  const staticBoxes = buildStaticWalkBoxes();

  // Precompute static intra-room undirected edges (same zone, <= 14.5m, padded LOS clear)
  const staticEdges: Array<[number, number, number]> = [];
  for (let i = 0; i < N; i++) {
    const a = BUNKER_NAV_NODES[i];
    if (a.zone === 'door') continue;
    for (let j = i + 1; j < N; j++) {
      const b = BUNKER_NAV_NODES[j];
      if (b.zone !== a.zone) continue;
      const d = Math.hypot(b.x - a.x, b.z - a.z);
      if (d <= 14.5 && hasWalkSegmentClear(a.x, a.z, b.x, b.z, staticBoxes, 0.36)) {
        staticEdges.push([i, j, d]);
      }
    }
  }

  const nextHopAll: Int16Array[] = new Array(DOOR_MASK_COUNT);
  const distAll: Float32Array[] = new Array(DOOR_MASK_COUNT);

  for (let mask = 0; mask < DOOR_MASK_COUNT; mask++) {
    const dist = new Float32Array(N * N);
    const next = new Int16Array(N * N);
    dist.fill(INF_DIST);
    next.fill(-1);

    for (let i = 0; i < N; i++) {
      dist[i * N + i] = 0;
      next[i * N + i] = i;
    }

    const addUndirected = (u: number, v: number, w: number) => {
      if (w < dist[u * N + v]) {
        dist[u * N + v] = w;
        next[u * N + v] = v;
      }
      if (w < dist[v * N + u]) {
        dist[v * N + u] = w;
        next[v * N + u] = u;
      }
    };

    for (let e = 0; e < staticEdges.length; e++) {
      const [u, v, w] = staticEdges[e];
      addUndirected(u, v, w);
    }

    // Add doorway links for currently OPEN doors in this mask
    for (let dIdx = 0; dIdx < NUM_DOORS; dIdx++) {
      if ((mask & (1 << dIdx)) === 0) continue;
      const doorNodeId = DOOR_NODE_BASE + dIdx;
      const [sideA, sideB] = DOOR_APPROACH_NODES[dIdx];
      const dn = BUNKER_NAV_NODES[doorNodeId];
      const na = BUNKER_NAV_NODES[sideA];
      const nb = BUNKER_NAV_NODES[sideB];
      addUndirected(sideA, doorNodeId, Math.hypot(dn.x - na.x, dn.z - na.z));
      addUndirected(doorNodeId, sideB, Math.hypot(dn.x - nb.x, dn.z - nb.z));
    }

    // Floyd-Warshall
    for (let k = 0; k < N; k++) {
      const kRow = k * N;
      for (let i = 0; i < N; i++) {
        const dik = dist[i * N + k];
        if (dik >= INF_DIST * 0.5) continue;
        const iRow = i * N;
        for (let j = 0; j < N; j++) {
          const alt = dik + dist[kRow + j];
          if (alt < dist[iRow + j]) {
            dist[iRow + j] = alt;
            next[iRow + j] = next[iRow + k];
          }
        }
      }
    }

    distAll[mask] = dist;
    nextHopAll[mask] = next;
  }

  CACHED_TABLES = { nextHop: nextHopAll, dist: distAll };
  return CACHED_TABLES;
}

/**
 * Finds the nearest nav graph node inside `zone` (guaranteeing we never snap across a solid wall).
 */
export function nearestNodeInZone(x: number, z: number, zone: ZoneId): number {
  const candidates = ZONE_NODE_INDICES[zone];
  let bestId = candidates[0];
  let bestD2 = Infinity;
  for (let i = 0; i < candidates.length; i++) {
    const id = candidates[i];
    const n = BUNKER_NAV_NODES[id];
    const dx = n.x - x;
    const dz = n.z - z;
    const d2 = dx * dx + dz * dz;
    if (d2 < bestD2) {
      bestD2 = d2;
      bestId = id;
    }
  }
  return bestId;
}

export interface RoutedWaypointResult {
  wpX: number;
  wpZ: number;
  routedDist: number;
}

/**
 * Computes the immediate next walkable waypoint `(wpX, wpZ)` and total nav-graph path distance
 * from `(px, pz)` to target `(tx, tz)` given open `doorMask` (6-bit mask matching MAP_DATA.doors).
 */
export function routeToTarget(
  px: number,
  pz: number,
  tx: number,
  tz: number,
  doorMask: number,
  targetZoneHint?: ZoneId,
  targetDoorIndex?: number,
  out?: RoutedWaypointResult
): RoutedWaypointResult {
  const res = out ?? { wpX: tx, wpZ: tz, routedDist: 0 };
  const pZone = getZoneAt(px, pz);
  const directDist = Math.hypot(tx - px, tz - pz);

  const tables = getBunkerNavTables();
  const mask = doorMask & DOOR_MASK_BITS;
  const distTbl = tables.dist[mask];
  const nextTbl = tables.nextHop[mask];
  const N = NUM_NAV_NODES;

  const startNode = nearestNodeInZone(px, pz, pZone);

  let goalNode: number;
  let sameZone = false;

  if (targetDoorIndex !== undefined && targetDoorIndex >= 0 && targetDoorIndex < NUM_DOORS) {
    const [sideA, sideB] = DOOR_APPROACH_NODES[targetDoorIndex];
    const dA = distTbl[startNode * N + sideA];
    const dB = distTbl[startNode * N + sideB];
    goalNode = dA <= dB ? sideA : sideB;
    const goalZone = BUNKER_NAV_NODES[goalNode].zone;
    sameZone = goalZone === pZone;
  } else {
    const tZone = targetZoneHint ?? getZoneAt(tx, tz);
    sameZone = tZone === pZone;
    goalNode = nearestNodeInZone(tx, tz, tZone);
  }

  if (sameZone && (directDist <= 6.5 || startNode === goalNode)) {
    res.wpX = tx;
    res.wpZ = tz;
    res.routedDist = directDist;
    return res;
  }

  const graphDist = distTbl[startNode * N + goalNode];
  if (graphDist >= INF_DIST * 0.5) {
    res.wpX = tx;
    res.wpZ = tz;
    res.routedDist = directDist;
    return res;
  }

  const hop1 = nextTbl[startNode * N + goalNode];
  const sNode = BUNKER_NAV_NODES[startNode];
  const dToStart = Math.hypot(sNode.x - px, sNode.z - pz);

  let chosenId = startNode;
  if (hop1 >= 0 && hop1 !== startNode) {
    const hNode = BUNKER_NAV_NODES[hop1];
    const dToHop = Math.hypot(hNode.x - px, hNode.z - pz);
    const segLen = Math.hypot(hNode.x - sNode.x, hNode.z - sNode.z);
    if (dToStart <= 2.2 || dToHop <= segLen + 0.5) {
      chosenId = hop1;
    }
  } else if (sameZone) {
    res.wpX = tx;
    res.wpZ = tz;
    res.routedDist = directDist;
    return res;
  }

  const wp = BUNKER_NAV_NODES[chosenId];
  const gNode = BUNKER_NAV_NODES[goalNode];
  const tailDist = Math.hypot(tx - gNode.x, tz - gNode.z);
  const wpDist = Math.hypot(wp.x - px, wp.z - pz);
  const remGraphDist = distTbl[chosenId * N + goalNode];

  res.wpX = wp.x;
  res.wpZ = wp.z;
  res.routedDist = wpDist + (remGraphDist < INF_DIST * 0.5 ? remGraphDist : 0) + tailDist;
  return res;
}

/**
 * Exports plain JSON-serializable nav graph tables for `gpu_trainer/map_export.json`.
 */
export function serializeNavGraphForExport(): {
  nodes: Array<{ id: number; x: number; z: number; zone: string; zoneIdx: number; doorIndex: number }>;
  doorApproachNodes: number[][];
  zoneNodeIndices: number[][];
  nextHop: number[][][];
  dist: number[][][];
} {
  const tables = getBunkerNavTables();
  const N = NUM_NAV_NODES;
  const nextHop: number[][][] = [];
  const dist: number[][][] = [];

  for (let mask = 0; mask < DOOR_MASK_COUNT; mask++) {
    const nh2d: number[][] = [];
    const d2d: number[][] = [];
    for (let i = 0; i < N; i++) {
      const nhRow: number[] = [];
      const dRow: number[] = [];
      for (let j = 0; j < N; j++) {
        nhRow.push(tables.nextHop[mask][i * N + j]);
        const dv = tables.dist[mask][i * N + j];
        dRow.push(dv >= INF_DIST * 0.5 ? 1e6 : Math.round(dv * 1000) / 1000);
      }
      nh2d.push(nhRow);
      d2d.push(dRow);
    }
    nextHop.push(nh2d);
    dist.push(d2d);
  }

  return {
    nodes: BUNKER_NAV_NODES.map((n) => ({
      id: n.id,
      x: n.x,
      z: n.z,
      zone: n.zone,
      zoneIdx: n.zone === 'door' ? -1 : ZONE_TO_INDEX[n.zone],
      doorIndex: n.doorIndex ?? -1,
    })),
    doorApproachNodes: DOOR_APPROACH_NODES.map(([a, b]) => [a, b]),
    zoneNodeIndices: [
      [...ZONE_NODE_INDICES.courtyard],
      [...ZONE_NODE_INDICES.armory],
      [...ZONE_NODE_INDICES.corridor],
      [...ZONE_NODE_INDICES.generator],
      [...ZONE_NODE_INDICES.reactor_yard],
      [...ZONE_NODE_INDICES.containment_lab],
    ],
    nextHop,
    dist,
  };
}
