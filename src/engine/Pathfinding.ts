import type { AABB, DoorRuntime, MapDefinition, ZoneId } from '../types';

const AGENT_PADDING = 0.35;
const SQRT2 = Math.SQRT2;

const DIR_C = [1, -1, 0, 0, 1, 1, -1, -1];
const DIR_R = [0, 0, 1, -1, 1, -1, 1, -1];
const DIR_COST = [1, 1, 1, 1, SQRT2, SQRT2, SQRT2, SQRT2];

export class NavGrid {
  private readonly minX: number;
  private readonly maxX: number;
  private readonly minZ: number;
  private readonly maxZ: number;
  private readonly cellSize: number;
  private readonly invCellSize: number;
  private readonly cols: number;
  private readonly rows: number;

  private readonly blocked: Uint8Array;

  // Pre-allocated A* scratch buffers for low-allocation pathfinding at 60 FPS
  private readonly gScore: Float32Array;
  private readonly fScore: Float32Array;
  private readonly cameFrom: Int32Array;
  private readonly openStamp: Uint32Array;
  private readonly closedStamp: Uint32Array;
  private readonly heapNodes: Int32Array;
  private readonly heapPos: Int32Array;
  private heapSize = 0;
  private searchId = 1;

  constructor(mapDef: MapDefinition) {
    this.minX = mapDef.gridMinX;
    this.maxX = mapDef.gridMaxX;
    this.minZ = mapDef.gridMinZ;
    this.maxZ = mapDef.gridMaxZ;
    this.cellSize = Math.max(0.25, mapDef.cellSize || 1.0);
    this.invCellSize = 1 / this.cellSize;

    this.cols = Math.max(1, Math.ceil((this.maxX - this.minX) * this.invCellSize));
    this.rows = Math.max(1, Math.ceil((this.maxZ - this.minZ) * this.invCellSize));

    const total = this.cols * this.rows;
    this.blocked = new Uint8Array(total);
    this.gScore = new Float32Array(total);
    this.fScore = new Float32Array(total);
    this.cameFrom = new Int32Array(total);
    this.openStamp = new Uint32Array(total);
    this.closedStamp = new Uint32Array(total);
    this.heapNodes = new Int32Array(total);
    this.heapPos = new Int32Array(total);
    this.heapPos.fill(-1);
  }

  rebuildBlocked(colliders: AABB[]): void {
    this.blocked.fill(0);

    const pad = AGENT_PADDING;
    const minX = this.minX;
    const minZ = this.minZ;
    const inv = this.invCellSize;
    const cols = this.cols;
    const rows = this.rows;

    for (let i = 0; i < colliders.length; i++) {
      const col = colliders[i];

      // Ignore floor slabs and high overhead lintels/ceilings above walking height
      if (col.maxY <= 0.15 || col.minY >= 2.0) {
        continue;
      }

      // Mark cells whose centers fall inside the collider expanded by agent radius
      let cMin = Math.ceil((col.minX - pad - minX) * inv - 0.5);
      let cMax = Math.floor((col.maxX + pad - minX) * inv - 0.5);
      let rMin = Math.ceil((col.minZ - pad - minZ) * inv - 0.5);
      let rMax = Math.floor((col.maxZ + pad - minZ) * inv - 0.5);

      // Ensure ultra-thin walls/doors centered on a grid line still block at least one cell layer
      if (cMin > cMax) {
        const midC = Math.floor(((col.minX + col.maxX) * 0.5 - minX) * inv);
        cMin = midC;
        cMax = midC;
      }
      if (rMin > rMax) {
        const midR = Math.floor(((col.minZ + col.maxZ) * 0.5 - minZ) * inv);
        rMin = midR;
        rMax = midR;
      }

      if (cMax < 0 || cMin >= cols || rMax < 0 || rMin >= rows) {
        continue;
      }

      const startC = cMin < 0 ? 0 : cMin;
      const endC = cMax >= cols ? cols - 1 : cMax;
      const startR = rMin < 0 ? 0 : rMin;
      const endR = rMax >= rows ? rows - 1 : rMax;

      for (let r = startR; r <= endR; r++) {
        const rowOffset = r * cols;
        for (let c = startC; c <= endC; c++) {
          this.blocked[rowOffset + c] = 1;
        }
      }
    }
  }

  isWalkable(x: number, z: number): boolean {
    const c = Math.floor((x - this.minX) * this.invCellSize);
    const r = Math.floor((z - this.minZ) * this.invCellSize);
    if (c < 0 || c >= this.cols || r < 0 || r >= this.rows) {
      return false;
    }
    return this.blocked[r * this.cols + c] === 0;
  }

  nearestWalkable(x: number, z: number): { x: number; z: number } {
    const rawC = Math.floor((x - this.minX) * this.invCellSize);
    const rawR = Math.floor((z - this.minZ) * this.invCellSize);

    if (
      rawC >= 0 &&
      rawC < this.cols &&
      rawR >= 0 &&
      rawR < this.rows &&
      this.blocked[rawR * this.cols + rawC] === 0
    ) {
      return { x, z };
    }

    const baseC = Math.max(0, Math.min(this.cols - 1, rawC));
    const baseR = Math.max(0, Math.min(this.rows - 1, rawR));

    if (this.blocked[baseR * this.cols + baseC] === 0) {
      return {
        x: this.colToWorld(baseC),
        z: this.rowToWorld(baseR),
      };
    }

    let bestDistSq = Infinity;
    let bestC = -1;
    let bestR = -1;
    let maxRadius = Math.max(this.cols, this.rows);

    for (let radius = 1; radius <= maxRadius; radius++) {
      const cStart = Math.max(0, baseC - radius);
      const cEnd = Math.min(this.cols - 1, baseC + radius);
      const rStart = Math.max(0, baseR - radius);
      const rEnd = Math.min(this.rows - 1, baseR + radius);

      for (let r = rStart; r <= rEnd; r++) {
        for (let c = cStart; c <= cEnd; c++) {
          // Only inspect the perimeter ring for this radius
          if (r !== baseR - radius && r !== baseR + radius && c !== baseC - radius && c !== baseC + radius) {
            continue;
          }
          if (this.blocked[r * this.cols + c] !== 0) {
            continue;
          }

          const wx = this.colToWorld(c);
          const wz = this.rowToWorld(r);
          const dx = wx - x;
          const dz = wz - z;
          const dSq = dx * dx + dz * dz;
          if (dSq < bestDistSq) {
            bestDistSq = dSq;
            bestC = c;
            bestR = r;
          }
        }
      }

      if (bestC !== -1) {
        // Bound remaining rings to guarantee the true Euclidean nearest cell
        const neededRadius = Math.ceil(Math.sqrt(bestDistSq) * this.invCellSize) + 1;
        if (neededRadius < maxRadius) {
          maxRadius = neededRadius;
        }
      }
    }

    if (bestC !== -1) {
      return {
        x: this.colToWorld(bestC),
        z: this.rowToWorld(bestR),
      };
    }

    return { x, z };
  }

  findPath(startX: number, startZ: number, goalX: number, goalZ: number): Array<{ x: number; z: number }> {
    const startWasWalkable = this.isWalkable(startX, startZ);
    const goalWasWalkable = this.isWalkable(goalX, goalZ);

    const startPt = startWasWalkable ? { x: startX, z: startZ } : this.nearestWalkable(startX, startZ);
    const goalPt = goalWasWalkable ? { x: goalX, z: goalZ } : this.nearestWalkable(goalX, goalZ);

    const startC = Math.floor((startPt.x - this.minX) * this.invCellSize);
    const startR = Math.floor((startPt.z - this.minZ) * this.invCellSize);
    const goalC = Math.floor((goalPt.x - this.minX) * this.invCellSize);
    const goalR = Math.floor((goalPt.z - this.minZ) * this.invCellSize);

    if (!this.isCellWalkable(startC, startR) || !this.isCellWalkable(goalC, goalR)) {
      return [];
    }

    if (startC === goalC && startR === goalR) {
      return [{ x: goalPt.x, z: goalPt.z }];
    }

    // Fast path: direct clear line of sight skips A* entirely
    if (this.hasGridLineOfSight(startPt.x, startPt.z, goalPt.x, goalPt.z)) {
      const direct: Array<{ x: number; z: number }> = [];
      if (!startWasWalkable) {
        const dx = startPt.x - startX;
        const dz = startPt.z - startZ;
        if (dx * dx + dz * dz > 0.04) {
          direct.push({ x: startPt.x, z: startPt.z });
        }
      }
      direct.push({ x: goalPt.x, z: goalPt.z });
      return direct;
    }

    // Advance search stamp (reset only on 32-bit wrap)
    this.searchId++;
    if (this.searchId >= 0xfffffffe) {
      this.openStamp.fill(0);
      this.closedStamp.fill(0);
      this.searchId = 1;
    }
    const sid = this.searchId;
    this.heapSize = 0;

    const cols = this.cols;
    const rows = this.rows;
    const startIdx = startR * cols + startC;
    const goalIdx = goalR * cols + goalC;

    this.gScore[startIdx] = 0;
    this.fScore[startIdx] = this.octileHeuristic(startC, startR, goalC, goalR);
    this.cameFrom[startIdx] = -1;
    this.openStamp[startIdx] = sid;
    this.heapPush(startIdx);

    let found = false;

    while (this.heapSize > 0) {
      const current = this.heapPop();
      if (current === goalIdx) {
        found = true;
        break;
      }

      this.closedStamp[current] = sid;
      const curR = (current / cols) | 0;
      const curC = current - curR * cols;
      const curG = this.gScore[current];

      for (let d = 0; d < 8; d++) {
        const dc = DIR_C[d];
        const dr = DIR_R[d];
        const nc = curC + dc;
        const nr = curR + dr;

        if (nc < 0 || nc >= cols || nr < 0 || nr >= rows) {
          continue;
        }

        const nIdx = nr * cols + nc;
        if (this.blocked[nIdx] !== 0 || this.closedStamp[nIdx] === sid) {
          continue;
        }

        // Prevent diagonal corner-cutting through adjacent blocked cells
        if (dc !== 0 && dr !== 0) {
          if (this.blocked[curR * cols + nc] !== 0 || this.blocked[nr * cols + curC] !== 0) {
            continue;
          }
        }

        const tentativeG = curG + DIR_COST[d];
        const alreadyOpen = this.openStamp[nIdx] === sid;

        if (!alreadyOpen || tentativeG < this.gScore[nIdx]) {
          this.cameFrom[nIdx] = current;
          this.gScore[nIdx] = tentativeG;
          this.fScore[nIdx] = tentativeG + this.octileHeuristic(nc, nr, goalC, goalR) * 1.001;

          if (!alreadyOpen) {
            this.openStamp[nIdx] = sid;
            this.heapPush(nIdx);
          } else {
            this.heapDecreaseKey(nIdx);
          }
        }
      }
    }

    if (!found) {
      return [];
    }

    // Reconstruct cell-center path from start to goal
    const rawPath: Array<{ x: number; z: number }> = [];
    let trace = goalIdx;
    while (trace !== -1) {
      const tr = (trace / cols) | 0;
      const tc = trace - tr * cols;
      rawPath.push({
        x: this.colToWorld(tc),
        z: this.rowToWorld(tr),
      });
      trace = this.cameFrom[trace];
    }
    rawPath.reverse();

    // Anchor start and exact goal coordinates
    rawPath[0] = { x: startPt.x, z: startPt.z };
    rawPath[rawPath.length - 1] = { x: goalPt.x, z: goalPt.z };

    // Line-of-sight string-pulling to eliminate robotic grid zig-zags
    const smoothed = this.smoothPath(rawPath);

    // Drop the start point if the caller is already on a walkable cell so agents steer immediately forward
    if (startWasWalkable && smoothed.length > 1) {
      smoothed.shift();
    }

    return smoothed;
  }

  getReachableZones(doors: DoorRuntime[]): Set<ZoneId> {
    const visited = new Set<ZoneId>(['courtyard']);
    const queue: ZoneId[] = ['courtyard'];
    let head = 0;

    while (head < queue.length) {
      const current = queue[head++];
      for (let i = 0; i < doors.length; i++) {
        const door = doors[i];
        if (!door.isOpen) {
          continue;
        }
        const [zoneA, zoneB] = door.def.connects;
        if (zoneA === current && !visited.has(zoneB)) {
          visited.add(zoneB);
          queue.push(zoneB);
        } else if (zoneB === current && !visited.has(zoneA)) {
          visited.add(zoneA);
          queue.push(zoneA);
        }
      }
    }

    return visited;
  }

  private smoothPath(points: Array<{ x: number; z: number }>): Array<{ x: number; z: number }> {
    if (points.length <= 2) {
      return points;
    }

    const result: Array<{ x: number; z: number }> = [points[0]];
    let anchor = 0;

    while (anchor < points.length - 1) {
      let furthest = anchor + 1;
      for (let j = points.length - 1; j > anchor + 1; j--) {
        if (this.hasGridLineOfSight(points[anchor].x, points[anchor].z, points[j].x, points[j].z)) {
          furthest = j;
          break;
        }
      }
      result.push(points[furthest]);
      anchor = furthest;
    }

    return result;
  }

  private hasGridLineOfSight(x0: number, z0: number, x1: number, z1: number): boolean {
    const fx0 = (x0 - this.minX) * this.invCellSize;
    const fz0 = (z0 - this.minZ) * this.invCellSize;
    const fx1 = (x1 - this.minX) * this.invCellSize;
    const fz1 = (z1 - this.minZ) * this.invCellSize;

    let c = Math.floor(fx0);
    let r = Math.floor(fz0);
    const gc = Math.floor(fx1);
    const gr = Math.floor(fz1);

    if (!this.isCellWalkable(c, r) || !this.isCellWalkable(gc, gr)) {
      return false;
    }

    const dx = fx1 - fx0;
    const dz = fz1 - fz0;
    const stepC = dx >= 0 ? 1 : -1;
    const stepR = dz >= 0 ? 1 : -1;

    const tDeltaC = dx === 0 ? Infinity : Math.abs(1 / dx);
    const tDeltaR = dz === 0 ? Infinity : Math.abs(1 / dz);

    let tMaxC = dx === 0 ? Infinity : (stepC > 0 ? c + 1 - fx0 : fx0 - c) * tDeltaC;
    let tMaxR = dz === 0 ? Infinity : (stepR > 0 ? r + 1 - fz0 : fz0 - r) * tDeltaR;

    const maxSteps = Math.abs(gc - c) + Math.abs(gr - r) + 4;

    for (let step = 0; step < maxSteps; step++) {
      if (c === gc && r === gr) {
        return true;
      }

      if (Math.abs(tMaxC - tMaxR) < 1e-4) {
        // Grazing a cell corner: both orthogonal flank cells must be clear
        if (!this.isCellWalkable(c + stepC, r) || !this.isCellWalkable(c, r + stepR)) {
          return false;
        }
        c += stepC;
        r += stepR;
        tMaxC += tDeltaC;
        tMaxR += tDeltaR;
      } else if (tMaxC < tMaxR) {
        c += stepC;
        tMaxC += tDeltaC;
      } else {
        r += stepR;
        tMaxR += tDeltaR;
      }

      if (!this.isCellWalkable(c, r)) {
        return false;
      }
    }

    return c === gc && r === gr;
  }

  private isCellWalkable(c: number, r: number): boolean {
    if (c < 0 || c >= this.cols || r < 0 || r >= this.rows) {
      return false;
    }
    return this.blocked[r * this.cols + c] === 0;
  }

  private colToWorld(c: number): number {
    return this.minX + (c + 0.5) * this.cellSize;
  }

  private rowToWorld(r: number): number {
    return this.minZ + (r + 0.5) * this.cellSize;
  }

  private octileHeuristic(c: number, r: number, gc: number, gr: number): number {
    const dx = Math.abs(c - gc);
    const dz = Math.abs(r - gr);
    return dx + dz + (SQRT2 - 2) * (dx < dz ? dx : dz);
  }

  private heapPush(nodeIdx: number): void {
    const pos = this.heapSize++;
    this.heapNodes[pos] = nodeIdx;
    this.heapPos[nodeIdx] = pos;
    this.siftUp(pos);
  }

  private heapPop(): number {
    const top = this.heapNodes[0];
    this.heapPos[top] = -1;
    const last = this.heapNodes[--this.heapSize];
    if (this.heapSize > 0) {
      this.heapNodes[0] = last;
      this.heapPos[last] = 0;
      this.siftDown(0);
    }
    return top;
  }

  private heapDecreaseKey(nodeIdx: number): void {
    const pos = this.heapPos[nodeIdx];
    if (pos >= 0) {
      this.siftUp(pos);
    }
  }

  private siftUp(pos: number): void {
    const node = this.heapNodes[pos];
    const nodeF = this.fScore[node];

    while (pos > 0) {
      const parentPos = (pos - 1) >> 1;
      const parent = this.heapNodes[parentPos];
      if (this.fScore[parent] <= nodeF) {
        break;
      }
      this.heapNodes[pos] = parent;
      this.heapPos[parent] = pos;
      pos = parentPos;
    }

    this.heapNodes[pos] = node;
    this.heapPos[node] = pos;
  }

  private siftDown(pos: number): void {
    const size = this.heapSize;
    const node = this.heapNodes[pos];
    const nodeF = this.fScore[node];

    while (true) {
      const left = (pos << 1) + 1;
      if (left >= size) {
        break;
      }
      const right = left + 1;
      let smallestPos = left;
      let smallest = this.heapNodes[left];
      let smallestF = this.fScore[smallest];

      if (right < size) {
        const rightNode = this.heapNodes[right];
        const rightF = this.fScore[rightNode];
        if (rightF < smallestF) {
          smallestPos = right;
          smallest = rightNode;
          smallestF = rightF;
        }
      }

      if (smallestF >= nodeF) {
        break;
      }

      this.heapNodes[pos] = smallest;
      this.heapPos[smallest] = pos;
      pos = smallestPos;
    }

    this.heapNodes[pos] = node;
    this.heapPos[node] = pos;
  }
}
