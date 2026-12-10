import * as THREE from 'three';
import type { PerkId } from '../types';

export interface TextureLibrary {
  concrete: THREE.CanvasTexture;
  brick: THREE.CanvasTexture;
  floor: THREE.CanvasTexture;
  ceiling: THREE.CanvasTexture;
  metal: THREE.CanvasTexture;
  wood: THREE.CanvasTexture;
  crate: THREE.CanvasTexture;
  sandbag: THREE.CanvasTexture;
  labTile: THREE.CanvasTexture;
  asphalt: THREE.CanvasTexture;
  papCamo: THREE.CanvasTexture;
  bloodDecal: THREE.CanvasTexture;
}

/** Deterministic PRNG (Mulberry32) so procedural textures look consistent and organic. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function makeCanvas(width: number, height: number): {
  canvas: HTMLCanvasElement;
  ctx: CanvasRenderingContext2D | null;
} {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  return { canvas, ctx };
}

function finalizeTexture(
  canvas: HTMLCanvasElement,
  repeat = true,
  anisotropy = 4
): THREE.CanvasTexture {
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  if (repeat) {
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
  } else {
    tex.wrapS = THREE.ClampToEdgeWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
  }
  tex.anisotropy = anisotropy;
  tex.needsUpdate = true;
  return tex;
}

function addSpeckleNoise(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  rand: () => number,
  count: number,
  minSize: number,
  maxSize: number,
  lightAlpha: number,
  darkAlpha: number
): void {
  for (let i = 0; i < count; i++) {
    const x = rand() * w;
    const y = rand() * h;
    const sz = minSize + rand() * (maxSize - minSize);
    if (rand() > 0.5) {
      ctx.fillStyle = `rgba(230,235,240,${(rand() * lightAlpha).toFixed(3)})`;
    } else {
      ctx.fillStyle = `rgba(12,14,16,${(rand() * darkAlpha).toFixed(3)})`;
    }
    ctx.fillRect(x, y, sz, sz);
  }
}

function buildConcreteTexture(): THREE.CanvasTexture {
  const size = 512;
  const { canvas, ctx } = makeCanvas(size, size);
  if (!ctx) return finalizeTexture(canvas, true);
  const rand = mulberry32(104729);

  // Base weathered bunker concrete tone
  ctx.fillStyle = '#5c605e';
  ctx.fillRect(0, 0, size, size);

  // Broad mottled tonal patches
  for (let i = 0; i < 90; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const r = 24 + rand() * 75;
    const g = ctx.createRadialGradient(x, y, 2, x, y, r);
    const shade = Math.floor(65 + rand() * 50);
    g.addColorStop(0, `rgba(${shade},${shade + 2},${shade - 2},0.18)`);
    g.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = g;
    ctx.fillRect(x - r, y - r, r * 2, r * 2);
  }

  // Horizontal poured concrete formwork seams
  const bands = 4;
  for (let b = 0; b < bands; b++) {
    const y = (b * size) / bands;
    ctx.fillStyle = 'rgba(18,20,22,0.45)';
    ctx.fillRect(0, y, size, 3);
    ctx.fillStyle = 'rgba(195,200,196,0.16)';
    ctx.fillRect(0, y + 3, size, 2);

    // Formwork tie-rod holes
    for (let k = 0; k < 4; k++) {
      const hx = ((k + 0.5) * size) / 4;
      const hy = y + size / (bands * 2);
      ctx.fillStyle = 'rgba(15,16,18,0.6)';
      ctx.beginPath();
      ctx.arc(hx, hy, 4.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = 'rgba(160,165,160,0.25)';
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
  }

  // Damp grime streaks dripping downward
  for (let i = 0; i < 28; i++) {
    const sx = rand() * size;
    const sy = rand() * size * 0.55;
    const sh = 60 + rand() * 190;
    const sw = 4 + rand() * 14;
    const grad = ctx.createLinearGradient(sx, sy, sx, sy + sh);
    grad.addColorStop(0, 'rgba(22,26,20,0.34)');
    grad.addColorStop(0.6, 'rgba(28,32,24,0.16)');
    grad.addColorStop(1, 'rgba(28,32,24,0)');
    ctx.fillStyle = grad;
    ctx.fillRect(sx, sy, sw, sh);
  }

  // Jagged hairline structural cracks
  ctx.strokeStyle = 'rgba(16,18,20,0.68)';
  for (let c = 0; c < 7; c++) {
    let cx = rand() * size;
    let cy = rand() * size;
    ctx.lineWidth = 1 + rand() * 1.4;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    const segs = 6 + Math.floor(rand() * 8);
    for (let s = 0; s < segs; s++) {
      cx += (rand() - 0.5) * 34;
      cy += (rand() - 0.35) * 30;
      ctx.lineTo(cx, cy);
    }
    ctx.stroke();
  }

  // Fine mineral aggregate noise
  addSpeckleNoise(ctx, size, size, rand, 6500, 1, 2.8, 0.14, 0.22);

  return finalizeTexture(canvas, true);
}

function buildBrickTexture(): THREE.CanvasTexture {
  const size = 512;
  const { canvas, ctx } = makeCanvas(size, size);
  if (!ctx) return finalizeTexture(canvas, true);
  const rand = mulberry32(204917);

  // Dark weathered mortar background
  ctx.fillStyle = '#2c2927';
  ctx.fillRect(0, 0, size, size);

  const rows = 12;
  const cols = 6;
  const brickH = size / rows;
  const brickW = size / cols;
  const mortar = 4;

  for (let r = 0; r < rows; r++) {
    const offset = (r % 2) * (brickW * 0.5);
    for (let c = -1; c <= cols; c++) {
      const bx = c * brickW + offset + mortar * 0.5;
      const by = r * brickH + mortar * 0.5;
      const bw = brickW - mortar;
      const bh = brickH - mortar;

      const baseR = 92 + Math.floor(rand() * 34);
      const baseG = 54 + Math.floor(rand() * 20);
      const baseB = 46 + Math.floor(rand() * 18);
      const soot = 0.72 + rand() * 0.35;

      ctx.fillStyle = `rgb(${Math.floor(baseR * soot)},${Math.floor(baseG * soot)},${Math.floor(baseB * soot)})`;
      ctx.fillRect(bx, by, bw, bh);

      // Top highlight bevel & bottom shadow
      ctx.fillStyle = 'rgba(210,185,170,0.12)';
      ctx.fillRect(bx, by, bw, 3);
      ctx.fillStyle = 'rgba(10,8,8,0.32)';
      ctx.fillRect(bx, by + bh - 4, bw, 4);

      // Subtle chipped corner or dark scorch mark
      if (rand() < 0.28) {
        ctx.fillStyle = 'rgba(18,16,15,0.28)';
        ctx.fillRect(bx + rand() * bw * 0.5, by + rand() * bh * 0.4, bw * 0.35, bh * 0.45);
      }
    }
  }

  // Soot & water-stain wash
  for (let i = 0; i < 20; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const rad = 35 + rand() * 80;
    const grad = ctx.createRadialGradient(x, y, 4, x, y, rad);
    grad.addColorStop(0, 'rgba(12,11,10,0.28)');
    grad.addColorStop(1, 'rgba(12,11,10,0)');
    ctx.fillStyle = grad;
    ctx.fillRect(x - rad, y - rad, rad * 2, rad * 2);
  }

  addSpeckleNoise(ctx, size, size, rand, 5000, 1, 2.5, 0.1, 0.22);
  return finalizeTexture(canvas, true);
}

function buildFloorTexture(): THREE.CanvasTexture {
  const size = 512;
  const { canvas, ctx } = makeCanvas(size, size);
  if (!ctx) return finalizeTexture(canvas, true);
  const rand = mulberry32(309123);

  ctx.fillStyle = '#474a4b';
  ctx.fillRect(0, 0, size, size);

  // 2x2 industrial concrete floor tiles
  const tiles = 2;
  const tileSz = size / tiles;
  for (let ty = 0; ty < tiles; ty++) {
    for (let tx = 0; tx < tiles; tx++) {
      const x = tx * tileSz;
      const y = ty * tileSz;
      const tone = 68 + Math.floor(rand() * 14);
      ctx.fillStyle = `rgb(${tone},${tone + 2},${tone + 3})`;
      ctx.fillRect(x + 3, y + 3, tileSz - 6, tileSz - 6);

      // Subtle bevel edge
      ctx.strokeStyle = 'rgba(180,190,195,0.12)';
      ctx.lineWidth = 2;
      ctx.strokeRect(x + 5, y + 5, tileSz - 10, tileSz - 10);

      // Expansion joint grooves
      ctx.strokeStyle = 'rgba(14,16,18,0.72)';
      ctx.lineWidth = 4;
      ctx.strokeRect(x + 2, y + 2, tileSz - 4, tileSz - 4);
    }
  }

  // Oil stains and weathered grime patches
  for (let i = 0; i < 36; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const r = 18 + rand() * 68;
    const g = ctx.createRadialGradient(x, y, 2, x, y, r);
    const dark = rand() > 0.35;
    g.addColorStop(0, dark ? 'rgba(18,20,22,0.28)' : 'rgba(125,120,110,0.15)');
    g.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = g;
    ctx.fillRect(x - r, y - r, r * 2, r * 2);
  }

  // Boot scuffs & hairline floor cracks
  ctx.strokeStyle = 'rgba(20,22,24,0.45)';
  for (let i = 0; i < 12; i++) {
    let cx = rand() * size;
    let cy = rand() * size;
    ctx.lineWidth = 1 + rand();
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    for (let s = 0; s < 5; s++) {
      cx += (rand() - 0.5) * 28;
      cy += (rand() - 0.5) * 28;
      ctx.lineTo(cx, cy);
    }
    ctx.stroke();
  }

  addSpeckleNoise(ctx, size, size, rand, 7000, 1, 2.6, 0.14, 0.24);
  return finalizeTexture(canvas, true);
}

function buildCeilingTexture(): THREE.CanvasTexture {
  const size = 512;
  const { canvas, ctx } = makeCanvas(size, size);
  if (!ctx) return finalizeTexture(canvas, true);
  const rand = mulberry32(412881);

  ctx.fillStyle = '#33373b';
  ctx.fillRect(0, 0, size, size);

  // Coffered reinforced concrete ceiling panels
  const cells = 2;
  const cellSz = size / cells;
  for (let cy = 0; cy < cells; cy++) {
    for (let cx = 0; cx < cells; cx++) {
      const x = cx * cellSz;
      const y = cy * cellSz;
      ctx.fillStyle = '#282c30';
      ctx.fillRect(x + 14, y + 14, cellSz - 28, cellSz - 28);

      ctx.strokeStyle = 'rgba(12,14,16,0.75)';
      ctx.lineWidth = 6;
      ctx.strokeRect(x + 14, y + 14, cellSz - 28, cellSz - 28);

      ctx.strokeStyle = 'rgba(120,130,140,0.14)';
      ctx.lineWidth = 2;
      ctx.strokeRect(x + 18, y + 18, cellSz - 36, cellSz - 36);
    }
  }

  addSpeckleNoise(ctx, size, size, rand, 4500, 1, 3, 0.08, 0.22);
  return finalizeTexture(canvas, true);
}

function buildMetalTexture(): THREE.CanvasTexture {
  const size = 512;
  const { canvas, ctx } = makeCanvas(size, size);
  if (!ctx) return finalizeTexture(canvas, true);
  const rand = mulberry32(551019);

  ctx.fillStyle = '#484f57';
  ctx.fillRect(0, 0, size, size);

  // Corrugated vertical ribs
  const ribs = 16;
  const ribW = size / ribs;
  for (let i = 0; i < ribs; i++) {
    const x = i * ribW;
    const grad = ctx.createLinearGradient(x, 0, x + ribW, 0);
    grad.addColorStop(0, '#363c43');
    grad.addColorStop(0.28, '#5f6872');
    grad.addColorStop(0.55, '#4c545d');
    grad.addColorStop(0.85, '#2b3036');
    grad.addColorStop(1, '#383e45');
    ctx.fillStyle = grad;
    ctx.fillRect(x, 0, ribW, size);
  }

  // Horizontal welded seam plates
  ctx.fillStyle = 'rgba(15,18,22,0.65)';
  ctx.fillRect(0, size / 2 - 3, size, 6);
  ctx.fillRect(0, 0, size, 4);

  // Rivets along seams
  for (let i = 0; i < 8; i++) {
    const rx = (i + 0.5) * (size / 8);
    for (const ry of [14, size / 2 - 14, size / 2 + 14, size - 14]) {
      ctx.fillStyle = '#202428';
      ctx.beginPath();
      ctx.arc(rx + 1, ry + 1, 4.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#737d87';
      ctx.beginPath();
      ctx.arc(rx, ry, 3.6, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // Subtle rust weathering patches
  for (let i = 0; i < 24; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const r = 14 + rand() * 48;
    const g = ctx.createRadialGradient(x, y, 2, x, y, r);
    g.addColorStop(0, 'rgba(116,58,28,0.28)');
    g.addColorStop(1, 'rgba(116,58,28,0)');
    ctx.fillStyle = g;
    ctx.fillRect(x - r, y - r, r * 2, r * 2);
  }

  addSpeckleNoise(ctx, size, size, rand, 3500, 1, 2.2, 0.14, 0.18);
  return finalizeTexture(canvas, true);
}

function buildWoodTexture(): THREE.CanvasTexture {
  const size = 256;
  const { canvas, ctx } = makeCanvas(size, size);
  if (!ctx) return finalizeTexture(canvas, true);
  const rand = mulberry32(661991);

  ctx.fillStyle = '#6c4d32';
  ctx.fillRect(0, 0, size, size);

  // Horizontal plank grain fibers
  for (let y = 0; y < size; y += 2) {
    const wave = Math.sin(y * 0.12) * 10 + (rand() - 0.5) * 16;
    const r = Math.max(40, Math.min(145, 108 + wave));
    const g = Math.max(25, Math.min(110, 76 + wave * 0.7));
    const b = Math.max(15, Math.min(75, 48 + wave * 0.5));
    ctx.fillStyle = `rgb(${Math.floor(r)},${Math.floor(g)},${Math.floor(b)})`;
    ctx.fillRect(0, y, size, 2);
  }

  // Plank separation lines
  for (let p = 1; p < 4; p++) {
    const py = (p * size) / 4;
    ctx.fillStyle = 'rgba(20,12,6,0.75)';
    ctx.fillRect(0, py - 1, size, 3);
  }

  // Wood knots
  for (let k = 0; k < 5; k++) {
    const kx = 24 + rand() * (size - 48);
    const ky = 20 + rand() * (size - 40);
    ctx.strokeStyle = 'rgba(34,20,10,0.55)';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.ellipse(kx, ky, 12 + rand() * 8, 5 + rand() * 3, 0, 0, Math.PI * 2);
    ctx.stroke();
    ctx.fillStyle = 'rgba(26,15,7,0.7)';
    ctx.beginPath();
    ctx.ellipse(kx, ky, 4, 2.5, 0, 0, Math.PI * 2);
    ctx.fill();
  }

  // Splinters & weathering
  addSpeckleNoise(ctx, size, size, rand, 1800, 1, 2.5, 0.1, 0.24);
  return finalizeTexture(canvas, true);
}

function buildCrateTexture(): THREE.CanvasTexture {
  const size = 256;
  const { canvas, ctx } = makeCanvas(size, size);
  if (!ctx) return finalizeTexture(canvas, true);
  const rand = mulberry32(773123);

  // Olive-drab military crate base
  ctx.fillStyle = '#474f38';
  ctx.fillRect(0, 0, size, size);

  // Inner recessed wood slats
  for (let i = 0; i < 6; i++) {
    const y = 26 + i * 34;
    ctx.fillStyle = i % 2 === 0 ? '#424a34' : '#4a533b';
    ctx.fillRect(24, y, size - 48, 32);
    ctx.fillStyle = 'rgba(15,18,12,0.55)';
    ctx.fillRect(24, y + 32, size - 48, 2);
  }

  // Diagonal reinforcement brace
  ctx.save();
  ctx.strokeStyle = '#565f44';
  ctx.lineWidth = 22;
  ctx.beginPath();
  ctx.moveTo(22, size - 22);
  ctx.lineTo(size - 22, 22);
  ctx.stroke();
  ctx.strokeStyle = 'rgba(14,18,10,0.55)';
  ctx.lineWidth = 2;
  ctx.strokeRect(22, 22, size - 44, size - 44);
  ctx.restore();

  // Outer perimeter wooden frame
  ctx.strokeStyle = '#596348';
  ctx.lineWidth = 22;
  ctx.strokeRect(11, 11, size - 22, size - 22);

  // Dark steel corner brackets & bolts
  ctx.fillStyle = '#25292c';
  const bSz = 26;
  ctx.fillRect(0, 0, bSz, bSz);
  ctx.fillRect(size - bSz, 0, bSz, bSz);
  ctx.fillRect(0, size - bSz, bSz, bSz);
  ctx.fillRect(size - bSz, size - bSz, bSz, bSz);

  // Military stencil lettering
  ctx.fillStyle = 'rgba(232,208,118,0.78)';
  ctx.font = 'bold 20px monospace';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText('AMMO 7.62 MM', size / 2, size / 2 - 12);
  ctx.font = 'bold 14px monospace';
  ctx.fillText('SECTOR 04 - LOT 115', size / 2, size / 2 + 16);

  addSpeckleNoise(ctx, size, size, rand, 1800, 1, 2.2, 0.1, 0.22);
  return finalizeTexture(canvas, true);
}

function buildSandbagTexture(): THREE.CanvasTexture {
  const size = 256;
  const { canvas, ctx } = makeCanvas(size, size);
  if (!ctx) return finalizeTexture(canvas, true);
  const rand = mulberry32(884211);

  ctx.fillStyle = '#3b3324';
  ctx.fillRect(0, 0, size, size);

  const rows = 5;
  const cols = 2;
  const rh = size / rows;
  const cw = size / cols;

  for (let r = 0; r < rows; r++) {
    const off = (r % 2) * (cw * 0.5);
    for (let c = -1; c <= cols; c++) {
      const x = c * cw + off + 4;
      const y = r * rh + 4;
      const w = cw - 8;
      const h = rh - 8;

      const grad = ctx.createLinearGradient(x, y, x, y + h);
      grad.addColorStop(0, '#968666');
      grad.addColorStop(0.35, '#807052');
      grad.addColorStop(0.85, '#594d38');
      grad.addColorStop(1, '#3b3222');

      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.roundRect(x, y, w, h, 14);
      ctx.fill();

      ctx.strokeStyle = 'rgba(24,18,10,0.65)';
      ctx.lineWidth = 2;
      ctx.stroke();
    }
  }

  // Coarse burlap crosshatch weave
  ctx.strokeStyle = 'rgba(42,34,20,0.22)';
  ctx.lineWidth = 1;
  for (let i = 0; i < size; i += 4) {
    ctx.beginPath();
    ctx.moveTo(i, 0);
    ctx.lineTo(i, size);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(0, i);
    ctx.lineTo(size, i);
    ctx.stroke();
  }

  addSpeckleNoise(ctx, size, size, rand, 1800, 1, 2, 0.12, 0.22);
  return finalizeTexture(canvas, true);
}

function buildPapCamoTexture(): THREE.CanvasTexture {
  const size = 512;
  const { canvas, ctx } = makeCanvas(size, size);
  if (!ctx) return finalizeTexture(canvas, true);
  const rand = mulberry32(115935);

  // Deep iridescent obsidian-steel chrome base
  const bg = ctx.createLinearGradient(0, 0, size, size);
  bg.addColorStop(0, '#0a1626');
  bg.addColorStop(0.5, '#132740');
  bg.addColorStop(1, '#091422');
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, size, size);

  // Etched fine metallic hex / diamond lattice
  ctx.strokeStyle = 'rgba(90,190,255,0.16)';
  ctx.lineWidth = 1;
  const step = 32;
  for (let y = 0; y < size; y += step) {
    for (let x = 0; x < size; x += step) {
      ctx.beginPath();
      ctx.moveTo(x + step / 2, y);
      ctx.lineTo(x + step, y + step / 2);
      ctx.lineTo(x + step / 2, y + step);
      ctx.lineTo(x, y + step / 2);
      ctx.closePath();
      ctx.stroke();
    }
  }

  // Glowing electric-cyan circuit traces
  ctx.save();
  ctx.shadowColor = '#2df0ff';
  ctx.shadowBlur = 10;
  ctx.strokeStyle = '#4af6ff';
  ctx.lineWidth = 2.6;
  for (let i = 0; i < 42; i++) {
    let x = Math.floor(rand() * 16) * 32;
    let y = Math.floor(rand() * 16) * 32;
    ctx.beginPath();
    ctx.moveTo(x, y);
    for (let s = 0; s < 4; s++) {
      const dir = Math.floor(rand() * 4);
      const len = (1 + Math.floor(rand() * 3)) * 32;
      if (dir === 0) x += len;
      else if (dir === 1) x -= len;
      else if (dir === 2) y += len;
      else y -= len;
      ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Glowing node junctions
    ctx.fillStyle = '#c8fdff';
    ctx.beginPath();
    ctx.arc(x, y, 3.8, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();

  // Molten gold ornate runic filigree rings & accents
  ctx.save();
  ctx.shadowColor = '#ffb82e';
  ctx.shadowBlur = 8;
  ctx.strokeStyle = '#ffca4b';
  ctx.lineWidth = 2.2;
  for (let i = 0; i < 16; i++) {
    const cx = 32 + Math.floor(rand() * 14) * 32;
    const cy = 32 + Math.floor(rand() * 14) * 32;
    const r = 10 + (i % 3) * 8;
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(cx - r - 6, cy);
    ctx.lineTo(cx + r + 6, cy);
    ctx.moveTo(cx, cy - r - 6);
    ctx.lineTo(cx, cy + r + 6);
    ctx.stroke();
  }
  ctx.restore();

  return finalizeTexture(canvas, true);
}

function buildBloodDecalTexture(): THREE.CanvasTexture {
  const size = 256;
  const { canvas, ctx } = makeCanvas(size, size);
  if (!ctx) return finalizeTexture(canvas, false);
  const rand = mulberry32(991155);

  ctx.clearRect(0, 0, size, size);
  const cx = size / 2;
  const cy = size / 2;

  // Main dark crimson irregular pool
  for (let i = 0; i < 18; i++) {
    const ang = rand() * Math.PI * 2;
    const dist = rand() * 36;
    const rx = cx + Math.cos(ang) * dist;
    const ry = cy + Math.sin(ang) * dist;
    const rad = 14 + rand() * 28;
    const g = ctx.createRadialGradient(rx, ry, 2, rx, ry, rad);
    g.addColorStop(0, 'rgba(92,8,8,0.88)');
    g.addColorStop(0.65, 'rgba(68,5,5,0.68)');
    g.addColorStop(1, 'rgba(48,3,3,0)');
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(rx, ry, rad, 0, Math.PI * 2);
    ctx.fill();
  }

  // Radial spray streaks & peripheral droplets
  for (let i = 0; i < 36; i++) {
    const ang = rand() * Math.PI * 2;
    const d1 = 22 + rand() * 34;
    const d2 = d1 + 14 + rand() * 52;
    ctx.strokeStyle = `rgba(82,7,7,${(0.35 + rand() * 0.45).toFixed(2)})`;
    ctx.lineWidth = 1.2 + rand() * 3.2;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(cx + Math.cos(ang) * d1, cy + Math.sin(ang) * d1);
    ctx.lineTo(cx + Math.cos(ang) * d2, cy + Math.sin(ang) * d2);
    ctx.stroke();

    ctx.fillStyle = 'rgba(78,6,6,0.75)';
    ctx.beginPath();
    ctx.arc(cx + Math.cos(ang) * (d2 + 4), cy + Math.sin(ang) * (d2 + 4), 1.5 + rand() * 3.5, 0, Math.PI * 2);
    ctx.fill();
  }

  return finalizeTexture(canvas, false);
}

function buildLabTileTexture(): THREE.CanvasTexture {
  const size = 512;
  const { canvas, ctx } = makeCanvas(size, size);
  if (!ctx) return finalizeTexture(canvas, true);
  const rand = mulberry32(115404);

  // Dark clinical grout base
  ctx.fillStyle = '#253133';
  ctx.fillRect(0, 0, size, size);

  const cols = 6;
  const rows = 8;
  const tileW = size / cols;
  const tileH = size / rows;
  const grout = 4;

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const tx = c * tileW + grout * 0.5;
      const ty = r * tileH + grout * 0.5;
      const tw = tileW - grout;
      const th = tileH - grout;

      // Sterile-grimy pale mint-slate ceramic variation
      const base = 132 + Math.floor(rand() * 24);
      const tintR = base - 8 + Math.floor(rand() * 6);
      const tintG = base + 8 + Math.floor(rand() * 8);
      const tintB = base + 6 + Math.floor(rand() * 8);
      ctx.fillStyle = `rgb(${tintR},${tintG},${tintB})`;
      ctx.fillRect(tx, ty, tw, th);

      // Glossy top-left ceramic highlight & bottom-right bevel shadow
      ctx.fillStyle = 'rgba(235,250,248,0.18)';
      ctx.fillRect(tx, ty, tw, 3);
      ctx.fillRect(tx, ty, 2, th);
      ctx.fillStyle = 'rgba(18,28,30,0.24)';
      ctx.fillRect(tx, ty + th - 3, tw, 3);

      // Occasional hairline tile crack or discolored specimen stain
      if (rand() < 0.16) {
        ctx.strokeStyle = 'rgba(22,30,32,0.52)';
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(tx + rand() * tw, ty + rand() * th * 0.3);
        ctx.lineTo(tx + rand() * tw, ty + th * (0.5 + rand() * 0.45));
        ctx.stroke();
      }
    }
  }

  // Subtle clinical containment stripe band across mid-wall
  ctx.fillStyle = 'rgba(20,128,136,0.26)';
  ctx.fillRect(0, size * 0.48, size, 22);
  ctx.fillStyle = 'rgba(10,20,24,0.35)';
  ctx.fillRect(0, size * 0.48 - 2, size, 2);
  ctx.fillRect(0, size * 0.48 + 22, size, 2);

  // Grimy chemical condensation & Element-115 teal seepage streaks
  for (let i = 0; i < 24; i++) {
    const sx = rand() * size;
    const sy = rand() * size * 0.55;
    const sh = 50 + rand() * 170;
    const sw = 5 + rand() * 16;
    const grad = ctx.createLinearGradient(sx, sy, sx, sy + sh);
    const bio = rand() < 0.35;
    grad.addColorStop(0, bio ? 'rgba(22,86,82,0.28)' : 'rgba(28,32,30,0.32)');
    grad.addColorStop(0.6, bio ? 'rgba(22,86,82,0.12)' : 'rgba(28,32,30,0.14)');
    grad.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = grad;
    ctx.fillRect(sx, sy, sw, sh);
  }

  addSpeckleNoise(ctx, size, size, rand, 4800, 1, 2.2, 0.12, 0.2);
  return finalizeTexture(canvas, true);
}

function buildAsphaltTexture(): THREE.CanvasTexture {
  const size = 512;
  const { canvas, ctx } = makeCanvas(size, size);
  if (!ctx) return finalizeTexture(canvas, true);
  const rand = mulberry32(464024);

  // Dark weathered military helipad tarmac base
  ctx.fillStyle = '#272b30';
  ctx.fillRect(0, 0, size, size);

  // Broad weathered tarmac & oil/scorch mottling
  for (let i = 0; i < 85; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const r = 20 + rand() * 72;
    const g = ctx.createRadialGradient(x, y, 2, x, y, r);
    const tone = Math.floor(24 + rand() * 34);
    g.addColorStop(0, `rgba(${tone},${tone + 2},${tone + 5},0.28)`);
    g.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = g;
    ctx.fillRect(x - r, y - r, r * 2, r * 2);
  }

  // Subtle paved slab tar-seam lines
  ctx.fillStyle = 'rgba(10,12,15,0.62)';
  ctx.fillRect(0, size / 2 - 2, size, 4);
  ctx.fillRect(size / 2 - 2, 0, 4, size);

  // Branching jagged frost/impact cracks across the asphalt
  ctx.strokeStyle = 'rgba(8,10,12,0.82)';
  for (let c = 0; c < 11; c++) {
    let cx = rand() * size;
    let cy = rand() * size;
    ctx.lineWidth = 1.1 + rand() * 1.6;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    const segs = 6 + Math.floor(rand() * 7);
    for (let s = 0; s < segs; s++) {
      cx += (rand() - 0.5) * 38;
      cy += (rand() - 0.5) * 38;
      ctx.lineTo(cx, cy);
    }
    ctx.stroke();
  }

  // Coarse mineral gravel aggregate speckles
  addSpeckleNoise(ctx, size, size, rand, 11000, 1, 2.5, 0.16, 0.34);
  return finalizeTexture(canvas, true);
}

export function createTextureLibrary(): TextureLibrary {
  return {
    concrete: buildConcreteTexture(),
    brick: buildBrickTexture(),
    floor: buildFloorTexture(),
    ceiling: buildCeilingTexture(),
    metal: buildMetalTexture(),
    wood: buildWoodTexture(),
    crate: buildCrateTexture(),
    sandbag: buildSandbagTexture(),
    labTile: buildLabTileTexture(),
    asphalt: buildAsphaltTexture(),
    papCamo: buildPapCamoTexture(),
    bloodDecal: buildBloodDecalTexture(),
  };
}

/** Draws a hand-sketched chalk weapon silhouette tailored to the weapon name. */
function drawChalkWeaponSilhouette(
  ctx: CanvasRenderingContext2D,
  weaponName: string
): void {
  const key = weaponName.toUpperCase();
  ctx.beginPath();

  if (key.includes('OLYMPIA')) {
    // Over-under double-barrel shotgun
    ctx.moveTo(82, 138);
    ctx.lineTo(155, 114);
    ctx.lineTo(195, 112);
    ctx.lineTo(426, 102);
    ctx.lineTo(426, 114);
    ctx.lineTo(205, 124);
    ctx.lineTo(190, 136);
    ctx.lineTo(156, 134);
    ctx.lineTo(94, 162);
    ctx.closePath();
    // Second barrel line
    ctx.moveTo(202, 117);
    ctx.lineTo(426, 108);
  } else if (key.includes('STAKEOUT')) {
    // Pump-action trench shotgun
    ctx.moveTo(86, 140);
    ctx.lineTo(150, 112);
    ctx.lineTo(200, 108);
    ctx.lineTo(422, 104);
    ctx.lineTo(422, 114);
    ctx.lineTo(356, 116);
    ctx.lineTo(356, 128);
    ctx.lineTo(266, 130);
    ctx.lineTo(266, 120);
    ctx.lineTo(196, 126);
    ctx.lineTo(164, 140);
    ctx.lineTo(96, 162);
    ctx.closePath();
  } else if (key.includes('MP40')) {
    // Iconic WWII MP40 SMG with long vertical magazine
    ctx.moveTo(106, 122);
    ctx.lineTo(175, 108);
    ctx.lineTo(320, 108);
    ctx.lineTo(402, 112);
    ctx.lineTo(402, 120);
    ctx.lineTo(318, 122);
    ctx.lineTo(298, 126);
    ctx.lineTo(286, 186);
    ctx.lineTo(270, 186);
    ctx.lineTo(280, 126);
    ctx.lineTo(212, 126);
    ctx.lineTo(196, 164);
    ctx.lineTo(178, 160);
    ctx.lineTo(192, 126);
    ctx.lineTo(106, 134);
    ctx.closePath();
  } else if (key.includes('PPSH')) {
    // Iconic WWII PPSh-41 SMG with perforated barrel shroud & 71-round drum magazine
    ctx.moveTo(86, 134);
    ctx.lineTo(164, 112);
    ctx.lineTo(290, 108);
    ctx.lineTo(422, 108);
    ctx.lineTo(422, 120);
    ctx.lineTo(314, 122);
    ctx.lineTo(298, 128);
    ctx.lineTo(246, 128);
    ctx.lineTo(206, 134);
    ctx.lineTo(168, 138);
    ctx.lineTo(94, 160);
    ctx.closePath();
    // Circular 71-round drum magazine under receiver
    ctx.moveTo(306, 152);
    ctx.arc(274, 152, 32, 0, Math.PI * 2);
  } else if (key.includes('AK') || key.includes('STG')) {
    // Assault rifle / carbine with curved banana magazine
    ctx.moveTo(84, 132);
    ctx.lineTo(168, 108);
    ctx.lineTo(316, 106);
    ctx.lineTo(340, 96);
    ctx.lineTo(418, 108);
    ctx.lineTo(418, 118);
    ctx.lineTo(324, 122);
    ctx.lineTo(292, 128);
    ctx.lineTo(306, 178);
    ctx.lineTo(284, 182);
    ctx.lineTo(268, 128);
    ctx.lineTo(212, 128);
    ctx.lineTo(196, 166);
    ctx.lineTo(178, 162);
    ctx.lineTo(190, 128);
    ctx.lineTo(90, 152);
    ctx.closePath();
  } else {
    // M14 / Classic battle rifle silhouette
    ctx.moveTo(76, 136);
    ctx.lineTo(164, 110);
    ctx.lineTo(312, 106);
    ctx.lineTo(432, 106);
    ctx.lineTo(432, 115);
    ctx.lineTo(322, 118);
    ctx.lineTo(272, 124);
    ctx.lineTo(270, 164);
    ctx.lineTo(246, 164);
    ctx.lineTo(246, 124);
    ctx.lineTo(186, 126);
    ctx.lineTo(86, 158);
    ctx.closePath();
  }
}

export function createWallChalkTexture(
  weaponName: string,
  cost: number
): THREE.CanvasTexture {
  const w = 512;
  const h = 256;
  const { canvas, ctx } = makeCanvas(w, h);
  if (!ctx) return finalizeTexture(canvas, false);

  ctx.clearRect(0, 0, w, h);

  // Subtle chalk smudge aura behind outline
  const aura = ctx.createRadialGradient(w / 2, h / 2, 24, w / 2, h / 2, 210);
  aura.addColorStop(0, 'rgba(195,240,255,0.16)');
  aura.addColorStop(1, 'rgba(195,240,255,0)');
  ctx.fillStyle = aura;
  ctx.fillRect(0, 0, w, h);

  // Sketchy chalk double-pass glow outline
  ctx.save();
  ctx.shadowColor = '#a8f0ff';
  ctx.shadowBlur = 14;
  ctx.strokeStyle = 'rgba(242,250,255,0.95)';
  ctx.lineWidth = 4.5;
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';
  drawChalkWeaponSilhouette(ctx, weaponName);
  ctx.stroke();

  // Slightly offset chalk grain double-stroke
  ctx.shadowBlur = 4;
  ctx.strokeStyle = 'rgba(255,255,255,0.55)';
  ctx.lineWidth = 2;
  ctx.translate(2, -1.5);
  drawChalkWeaponSilhouette(ctx, weaponName);
  ctx.stroke();
  ctx.restore();

  // Hand-drawn chalk border brackets
  ctx.save();
  ctx.strokeStyle = 'rgba(235,246,255,0.65)';
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.moveTo(28, 48);
  ctx.lineTo(28, 22);
  ctx.lineTo(64, 22);
  ctx.moveTo(w - 64, 22);
  ctx.lineTo(w - 28, 22);
  ctx.lineTo(w - 28, 48);
  ctx.moveTo(28, h - 48);
  ctx.lineTo(28, h - 22);
  ctx.lineTo(64, h - 22);
  ctx.moveTo(w - 64, h - 22);
  ctx.lineTo(w - 28, h - 22);
  ctx.lineTo(w - 28, h - 48);
  ctx.stroke();
  ctx.restore();

  // Weapon Name & Cost in glowing chalk lettering
  ctx.save();
  ctx.shadowColor = '#9eeeff';
  ctx.shadowBlur = 10;
  ctx.fillStyle = '#f4fbff';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.font = 'bold 34px "Courier New", monospace';
  ctx.fillText(weaponName.toUpperCase(), w / 2, 50);

  ctx.fillStyle = '#ffe999';
  ctx.shadowColor = '#ffcf54';
  ctx.font = 'bold 28px "Courier New", monospace';
  ctx.fillText(`[ ${cost} PTS ]`, w / 2, 214);
  ctx.restore();

  return finalizeTexture(canvas, false);
}

export interface PerkFallbackSignSpec {
  title: string;
  subtitle: string;
  bgHex: string;
  accentHex: string;
}

export const PERK_FALLBACK_SIGNS: Record<PerkId, PerkFallbackSignSpec> = {
  quick_revive: {
    title: 'QUICK REVIVE',
    subtitle: 'SELF-REVIVE - 500',
    bgHex: '#0d4e78',
    accentHex: '#46dcff',
  },
  juggernog: {
    title: 'JUGGERNOG',
    subtitle: 'MAX HEALTH - 2500',
    bgHex: '#7d1118',
    accentHex: '#ff4949',
  },
  speed_cola: {
    title: 'SPEED COLA',
    subtitle: '2X RELOAD - 3000',
    bgHex: '#0e5c2c',
    accentHex: '#3dff88',
  },
  double_tap: {
    title: 'DOUBLE TAP II',
    subtitle: '2X FIRE & DMG - 2000',
    bgHex: '#804507',
    accentHex: '#ffc13b',
  },
  stamin_up: {
    title: 'STAMIN-UP',
    subtitle: 'SPRINT BOOST - 2000',
    bgHex: '#8a6206',
    accentHex: '#ffe64d',
  },
  phd_slider: {
    title: 'PHD SLIDER',
    subtitle: 'BLAST SLIDE - 2000',
    bgHex: '#4c1d95',
    accentHex: '#d8b4fe',
  },
  deadshot: {
    title: 'DEADSHOT DAIQUIRI',
    subtitle: 'CRIT & RECOIL - 1500',
    bgHex: '#7c2d12',
    accentHex: '#fdba74',
  },
  mule_kick: {
    title: 'MULE KICK',
    subtitle: '3RD WEAPON - 3000',
    bgHex: '#064e3b',
    accentHex: '#6ee7b7',
  },
};

export function createPerkSignTexture(
  title: string,
  subtitle: string,
  bgHex: string,
  accentHex: string
): THREE.CanvasTexture {
  const w = 512;
  const h = 256;
  const { canvas, ctx } = makeCanvas(w, h);
  if (!ctx) return finalizeTexture(canvas, false);

  // Backlit vintage soda-machine radial gradient
  const grad = ctx.createRadialGradient(w / 2, h / 2, 18, w / 2, h / 2, 290);
  grad.addColorStop(0, accentHex);
  grad.addColorStop(0.55, bgHex);
  grad.addColorStop(1, '#121216');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);

  // Retro sunburst rays
  ctx.save();
  ctx.translate(w / 2, h / 2);
  ctx.fillStyle = 'rgba(255,255,255,0.08)';
  for (let i = 0; i < 16; i++) {
    ctx.rotate((Math.PI * 2) / 16);
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.lineTo(-14, -300);
    ctx.lineTo(14, -300);
    ctx.closePath();
    ctx.fill();
  }
  ctx.restore();

  // Art-deco double pinstripe bezel
  ctx.strokeStyle = 'rgba(255,248,225,0.92)';
  ctx.lineWidth = 6;
  ctx.strokeRect(14, 14, w - 28, h - 28);
  ctx.strokeStyle = 'rgba(20,20,24,0.65)';
  ctx.lineWidth = 3;
  ctx.strokeRect(24, 24, w - 48, h - 48);

  // Title banner
  ctx.save();
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.font = '900 54px Impact, "Arial Black", sans-serif';
  ctx.lineWidth = 8;
  ctx.strokeStyle = 'rgba(10,10,14,0.88)';
  ctx.strokeText(title.toUpperCase(), w / 2, 102, w - 76);
  ctx.fillStyle = '#fff9eb';
  ctx.fillText(title.toUpperCase(), w / 2, 102, w - 76);

  // Ribbon plate for subtitle
  ctx.fillStyle = 'rgba(12,14,18,0.82)';
  ctx.fillRect(58, 152, w - 116, 52);
  ctx.strokeStyle = accentHex;
  ctx.lineWidth = 3;
  ctx.strokeRect(58, 152, w - 116, 52);

  ctx.font = 'bold 26px "Courier New", monospace';
  ctx.fillStyle = '#fff4d2';
  ctx.fillText(subtitle.toUpperCase(), w / 2, 179, w - 140);
  ctx.restore();

  // Subtle retro glass sheen lines
  ctx.fillStyle = 'rgba(255,255,255,0.05)';
  for (let y = 0; y < h; y += 6) {
    ctx.fillRect(0, y, w, 2);
  }

  return finalizeTexture(canvas, false);
}

export function createPerkFallbackSignTexture(perkId: PerkId): THREE.CanvasTexture {
  const spec = PERK_FALLBACK_SIGNS[perkId];
  return createPerkSignTexture(spec.title, spec.subtitle, spec.bgHex, spec.accentHex);
}

export function createDoorSignTexture(
  title: string,
  cost: number
): THREE.CanvasTexture {
  const w = 512;
  const h = 256;
  const { canvas, ctx } = makeCanvas(w, h);
  if (!ctx) return finalizeTexture(canvas, false);

  // Dark weathered steel placard
  ctx.fillStyle = '#1b1f24';
  ctx.fillRect(0, 0, w, h);

  // Top & Bottom yellow/black hazard chevron stripes
  const drawChevrons = (yStart: number, bandH: number) => {
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, yStart, w, bandH);
    ctx.clip();
    ctx.fillStyle = '#e5a812';
    ctx.fillRect(0, yStart, w, bandH);
    ctx.fillStyle = '#141619';
    for (let x = -bandH; x < w + bandH; x += 48) {
      ctx.beginPath();
      ctx.moveTo(x, yStart + bandH);
      ctx.lineTo(x + 24, yStart + bandH);
      ctx.lineTo(x + 24 + bandH, yStart);
      ctx.lineTo(x + bandH, yStart);
      ctx.closePath();
      ctx.fill();
    }
    ctx.restore();
  };

  drawChevrons(0, 34);
  drawChevrons(h - 34, 34);

  // Inner metallic frame
  ctx.strokeStyle = '#5a636e';
  ctx.lineWidth = 4;
  ctx.strokeRect(12, 42, w - 24, h - 84);

  // Corner bolts
  for (const [bx, by] of [
    [24, 54],
    [w - 24, 54],
    [24, h - 54],
    [w - 24, h - 54],
  ]) {
    ctx.fillStyle = '#7e8894';
    ctx.beginPath();
    ctx.arc(bx, by, 5, 0, Math.PI * 2);
    ctx.fill();
  }

  // Stenciled text
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = '#f2f5f8';
  ctx.font = 'bold 30px "Courier New", monospace';
  ctx.fillText(title.toUpperCase(), w / 2, 98, w - 72);

  ctx.fillStyle = '#ffcb3d';
  ctx.font = '900 42px Impact, "Arial Black", sans-serif';
  ctx.fillText(`UNLOCK - ${cost} PTS`, w / 2, 162, w - 72);

  return finalizeTexture(canvas, false);
}

/** Crisp yellow-and-black industrial stencil sign for crouch/slide maintenance vents. */
export function createVentSignTexture(label = 'DUCK / SLIDE'): THREE.CanvasTexture {
  const w = 512;
  const h = 160;
  const { canvas, ctx } = makeCanvas(w, h);
  if (!ctx) return finalizeTexture(canvas, false);

  // Heavy industrial matte steel plate
  ctx.fillStyle = '#15181c';
  ctx.fillRect(0, 0, w, h);

  const drawChevrons = (yStart: number, bandH: number) => {
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, yStart, w, bandH);
    ctx.clip();
    ctx.fillStyle = '#f2b705';
    ctx.fillRect(0, yStart, w, bandH);
    ctx.fillStyle = '#111316';
    for (let x = -bandH; x < w + bandH; x += 40) {
      ctx.beginPath();
      ctx.moveTo(x, yStart + bandH);
      ctx.lineTo(x + 20, yStart + bandH);
      ctx.lineTo(x + 20 + bandH, yStart);
      ctx.lineTo(x + bandH, yStart);
      ctx.closePath();
      ctx.fill();
    }
    ctx.restore();
  };

  drawChevrons(0, 24);
  drawChevrons(h - 24, 24);

  // Inner border & industrial corner rivets
  ctx.strokeStyle = '#f2b705';
  ctx.lineWidth = 3;
  ctx.strokeRect(10, 30, w - 20, h - 60);

  ctx.fillStyle = '#8b95a1';
  for (const [rx, ry] of [
    [22, 42],
    [w - 22, 42],
    [22, h - 42],
    [w - 22, h - 42],
  ]) {
    ctx.beginPath();
    ctx.arc(rx, ry, 4, 0, Math.PI * 2);
    ctx.fill();
  }

  // Stenciled DUCK / SLIDE warning + low-clearance subtext
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = '#ffd22e';
  ctx.font = '900 46px Impact, "Arial Black", sans-serif';
  ctx.fillText(label.toUpperCase(), w / 2, 74, w - 84);

  ctx.fillStyle = '#dce3ea';
  ctx.font = 'bold 18px "Courier New", monospace';
  ctx.fillText('LOW CLEARANCE 1.45M - MAINTENANCE DUCT', w / 2, 114, w - 84);

  return finalizeTexture(canvas, false);
}

/** Seamless yellow-and-black industrial hazard chevron texture for vent surrounds & trim. */
export function createHazardStripeTexture(): THREE.CanvasTexture {
  const size = 256;
  const { canvas, ctx } = makeCanvas(size, size);
  if (!ctx) return finalizeTexture(canvas, true);
  const rand = mulberry32(909012);

  ctx.fillStyle = '#e8ac14';
  ctx.fillRect(0, 0, size, size);

  ctx.fillStyle = '#14171a';
  const step = 64;
  for (let x = -size; x < size * 2; x += step) {
    ctx.beginPath();
    ctx.moveTo(x, size);
    ctx.lineTo(x + step * 0.5, size);
    ctx.lineTo(x + step * 0.5 + size, 0);
    ctx.lineTo(x + size, 0);
    ctx.closePath();
    ctx.fill();
  }

  addSpeckleNoise(ctx, size, size, rand, 1200, 1, 2.2, 0.08, 0.24);
  return finalizeTexture(canvas, true);
}

/** Weathered military helipad landing circle & H stencil decal for Reactor Yard. */
export function createHelipadMarkTexture(): THREE.CanvasTexture {
  const size = 512;
  const { canvas, ctx } = makeCanvas(size, size);
  if (!ctx) return finalizeTexture(canvas, false);
  const rand = mulberry32(353511);

  ctx.clearRect(0, 0, size, size);

  const cx = size / 2;
  const cy = size / 2;

  // Outer dashed safety ring
  ctx.save();
  ctx.strokeStyle = 'rgba(226,184,56,0.52)';
  ctx.lineWidth = 14;
  ctx.setLineDash([36, 22]);
  ctx.beginPath();
  ctx.arc(cx, cy, 224, 0, Math.PI * 2);
  ctx.stroke();
  ctx.setLineDash([]);

  // Inner solid circle
  ctx.strokeStyle = 'rgba(220,224,228,0.44)';
  ctx.lineWidth = 16;
  ctx.beginPath();
  ctx.arc(cx, cy, 178, 0, Math.PI * 2);
  ctx.stroke();

  // Bold weathered "H" landing pad emblem
  ctx.fillStyle = 'rgba(226,184,56,0.5)';
  ctx.fillRect(cx - 78, cy - 96, 34, 192);
  ctx.fillRect(cx + 44, cy - 96, 34, 192);
  ctx.fillRect(cx - 48, cy - 18, 96, 36);
  ctx.restore();

  // Grime & scorch wear over paint
  ctx.globalCompositeOperation = 'destination-out';
  for (let i = 0; i < 60; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const r = 10 + rand() * 34;
    const g = ctx.createRadialGradient(x, y, 2, x, y, r);
    g.addColorStop(0, `rgba(0,0,0,${(0.18 + rand() * 0.35).toFixed(2)})`);
    g.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = g;
    ctx.fillRect(x - r, y - r, r * 2, r * 2);
  }
  ctx.globalCompositeOperation = 'source-over';

  return finalizeTexture(canvas, false);
}

export function createSignTexture(
  text: string,
  bgHex: string,
  fgHex: string
): THREE.CanvasTexture {
  const w = 512;
  const h = 144;
  const { canvas, ctx } = makeCanvas(w, h);
  if (!ctx) return finalizeTexture(canvas, false);

  ctx.fillStyle = bgHex;
  ctx.fillRect(0, 0, w, h);

  // Distressed border trim
  ctx.strokeStyle = fgHex;
  ctx.lineWidth = 6;
  ctx.strokeRect(10, 10, w - 20, h - 20);

  ctx.strokeStyle = 'rgba(0,0,0,0.45)';
  ctx.lineWidth = 2;
  ctx.strokeRect(18, 18, w - 36, h - 36);

  // Corner rivets
  ctx.fillStyle = fgHex;
  for (const [rx, ry] of [
    [26, 26],
    [w - 26, 26],
    [26, h - 26],
    [w - 26, h - 26],
  ]) {
    ctx.beginPath();
    ctx.arc(rx, ry, 4, 0, Math.PI * 2);
    ctx.fill();
  }

  ctx.fillStyle = fgHex;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.font = 'bold 30px "Courier New", monospace';
  ctx.fillText(text.toUpperCase(), w / 2, h / 2 + 2, w - 72);

  return finalizeTexture(canvas, false);
}
