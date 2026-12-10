import * as THREE from 'three';

interface ParticleSlot {
  active: boolean;
  age: number;
  maxAge: number;
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  gravity: number;
  drag: number;
  bounce: number;
  sx: number;
  sy: number;
  sz: number;
  endScale: number;
  rx: number;
  ry: number;
  rz: number;
  vrx: number;
  vry: number;
  vrz: number;
  r: number;
  g: number;
  b: number;
}

interface PooledLight {
  light: THREE.PointLight;
  active: boolean;
  age: number;
  maxAge: number;
  startIntensity: number;
}

interface PooledSprite {
  sprite: THREE.Sprite;
  mat: THREE.SpriteMaterial;
  active: boolean;
  age: number;
  maxAge: number;
  startScale: number;
  endScale: number;
  startOpacity: number;
  vy: number;
}

interface PooledTracer {
  mesh: THREE.Mesh;
  mat: THREE.MeshBasicMaterial;
  active: boolean;
  age: number;
  maxAge: number;
  length: number;
  baseRadius: number;
  startOpacity: number;
}

interface PooledRing {
  mesh: THREE.Mesh;
  mat: THREE.MeshBasicMaterial;
  active: boolean;
  delay: number;
  age: number;
  maxAge: number;
  vx: number;
  vy: number;
  vz: number;
  startScale: number;
  endScale: number;
  startOpacity: number;
}

interface PooledSphere {
  mesh: THREE.Mesh;
  mat: THREE.MeshBasicMaterial;
  active: boolean;
  age: number;
  maxAge: number;
  startScale: number;
  endScale: number;
  startOpacity: number;
  startColor: THREE.Color;
  endColor: THREE.Color;
}

interface PooledLightning {
  coreLine: THREE.Line;
  coreMat: THREE.LineBasicMaterial;
  forkLine: THREE.Line;
  forkMat: THREE.LineBasicMaterial;
  active: boolean;
  age: number;
  maxAge: number;
  flickerTimer: number;
  basePos: THREE.Vector3;
}

interface PooledChainLightning {
  coreLine: THREE.Line;
  coreMat: THREE.LineBasicMaterial;
  forkLine: THREE.Line;
  forkMat: THREE.LineBasicMaterial;
  anchors: THREE.Vector3[];
  anchorCount: number;
  active: boolean;
  age: number;
  maxAge: number;
  flickerTimer: number;
}

interface PooledGroundRing {
  mesh: THREE.Mesh;
  mat: THREE.MeshBasicMaterial;
  active: boolean;
  delay: number;
  age: number;
  maxAge: number;
  startRadius: number;
  endRadius: number;
  startOpacity: number;
}

interface PooledGroundTelegraph {
  borderMesh: THREE.Mesh;
  borderMat: THREE.MeshBasicMaterial;
  fillMesh: THREE.Mesh;
  fillMat: THREE.MeshBasicMaterial;
  active: boolean;
  age: number;
  maxAge: number;
  radius: number;
}

const SOLID_POOL_SIZE = 360;
const GLOW_POOL_SIZE = 320;
const LIGHT_POOL_SIZE = 1;
const SPRITE_POOL_SIZE = 24;
const TRACER_POOL_SIZE = 36;
const RING_POOL_SIZE = 56;
const SPHERE_POOL_SIZE = 12;
const LIGHTNING_POOL_SIZE = 4;
const LIGHTNING_SEGMENTS = 10;
const CHAIN_LIGHTNING_POOL_SIZE = 10;
const CHAIN_MAX_ANCHORS = 18;
const CHAIN_MAX_VERTICES = 128;
const GROUND_RING_POOL_SIZE = 16;
const TELEGRAPH_POOL_SIZE = 6;

function createRadialGlowTexture(): THREE.Texture {
  if (typeof document === 'undefined') {
    const data = new Uint8Array([255, 255, 255, 255]);
    const tex = new THREE.DataTexture(data, 1, 1);
    tex.needsUpdate = true;
    return tex;
  }
  const size = 128;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    const cx = size * 0.5;
    const grad = ctx.createRadialGradient(cx, cx, 0, cx, cx, cx);
    grad.addColorStop(0.0, 'rgba(255,255,255,1.0)');
    grad.addColorStop(0.22, 'rgba(255,255,255,0.85)');
    grad.addColorStop(0.55, 'rgba(255,255,255,0.28)');
    grad.addColorStop(1.0, 'rgba(255,255,255,0.0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, size, size);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  return tex;
}

function createEmptyParticle(): ParticleSlot {
  return {
    active: false,
    age: 0,
    maxAge: 1,
    x: 0,
    y: -999,
    z: 0,
    vx: 0,
    vy: 0,
    vz: 0,
    gravity: -12,
    drag: 0.98,
    bounce: 0.25,
    sx: 0.05,
    sy: 0.05,
    sz: 0.05,
    endScale: 0.1,
    rx: 0,
    ry: 0,
    rz: 0,
    vrx: 0,
    vry: 0,
    vrz: 0,
    r: 1,
    g: 1,
    b: 1,
  };
}

export class VFXManager {
  private readonly scene: THREE.Scene;
  private readonly root: THREE.Group;

  private readonly glowTexture: THREE.Texture;
  private readonly unitBoxGeo: THREE.BoxGeometry;
  private readonly tracerGeo: THREE.CylinderGeometry;
  private readonly ringGeo: THREE.TorusGeometry;
  private readonly sphereGeo: THREE.SphereGeometry;
  private readonly groundRingGeo: THREE.RingGeometry;
  private readonly telegraphBorderGeo: THREE.RingGeometry;
  private readonly telegraphFillGeo: THREE.CircleGeometry;

  private readonly solidInstanced: THREE.InstancedMesh;
  private readonly solidSlots: ParticleSlot[] = [];
  private solidCursor = 0;

  private readonly glowInstanced: THREE.InstancedMesh;
  private readonly glowSlots: ParticleSlot[] = [];
  private glowCursor = 0;

  private readonly lights: PooledLight[] = [];
  private readonly sprites: PooledSprite[] = [];
  private readonly tracers: PooledTracer[] = [];
  private readonly rings: PooledRing[] = [];
  private readonly spheres: PooledSphere[] = [];
  private readonly lightnings: PooledLightning[] = [];
  private readonly chainLightnings: PooledChainLightning[] = [];
  private readonly groundRings: PooledGroundRing[] = [];
  private readonly telegraphs: PooledGroundTelegraph[] = [];

  // Scratch objects to avoid per-frame allocations
  private readonly dummyObj = new THREE.Object3D();
  private readonly tmpVecA = new THREE.Vector3();
  private readonly tmpVecB = new THREE.Vector3();
  private readonly tmpVecC = new THREE.Vector3();
  private readonly tmpVecD = new THREE.Vector3();
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpColor = new THREE.Color();
  private readonly upAxis = new THREE.Vector3(0, 1, 0);
  private readonly zAxis = new THREE.Vector3(0, 0, 1);

  constructor(scene: THREE.Scene) {
    this.scene = scene;
    this.root = new THREE.Group();
    this.root.name = 'vfx_root';
    this.scene.add(this.root);

    this.glowTexture = createRadialGlowTexture();
    this.unitBoxGeo = new THREE.BoxGeometry(1, 1, 1);
    this.tracerGeo = new THREE.CylinderGeometry(1, 1, 1, 5, 1, true);
    this.ringGeo = new THREE.TorusGeometry(0.18, 0.028, 6, 18);
    this.sphereGeo = new THREE.SphereGeometry(1, 14, 12);
    this.groundRingGeo = new THREE.RingGeometry(0.76, 1.0, 32);
    this.telegraphBorderGeo = new THREE.RingGeometry(0.88, 1.0, 36);
    this.telegraphFillGeo = new THREE.CircleGeometry(1.0, 36);

    // Solid particle pool (blood droplets, wood splinters, dark explosion debris)
    const solidMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
    this.solidInstanced = new THREE.InstancedMesh(this.unitBoxGeo, solidMat, SOLID_POOL_SIZE);
    this.solidInstanced.frustumCulled = false;
    this.solidInstanced.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.initInstancedPool(this.solidInstanced, this.solidSlots, SOLID_POOL_SIZE);
    this.root.add(this.solidInstanced);

    // Glow additive particle pool (sparks, fire embers, electric crackles, Thundergun streaks)
    const glowMat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.92,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.glowInstanced = new THREE.InstancedMesh(this.unitBoxGeo, glowMat, GLOW_POOL_SIZE);
    this.glowInstanced.frustumCulled = false;
    this.glowInstanced.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.initInstancedPool(this.glowInstanced, this.glowSlots, GLOW_POOL_SIZE);
    this.root.add(this.glowInstanced);

    // Pre-allocated PointLights (always visible with intensity=0 when idle to avoid shader recompiles)
    for (let i = 0; i < LIGHT_POOL_SIZE; i++) {
      const light = new THREE.PointLight(0xffffff, 0, 8, 2);
      light.position.set(0, -50, 0);
      this.root.add(light);
      this.lights.push({
        light,
        active: false,
        age: 0,
        maxAge: 0.1,
        startIntensity: 0,
      });
    }

    // Pooled additive/translucent sprites (muzzle flash, plasma impact, blood mist, scorch glow)
    for (let i = 0; i < SPRITE_POOL_SIZE; i++) {
      const mat = new THREE.SpriteMaterial({
        map: this.glowTexture,
        color: 0xffffff,
        transparent: true,
        opacity: 0,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      const sprite = new THREE.Sprite(mat);
      sprite.visible = false;
      this.root.add(sprite);
      this.sprites.push({
        sprite,
        mat,
        active: false,
        age: 0,
        maxAge: 0.1,
        startScale: 0.5,
        endScale: 0.1,
        startOpacity: 1,
        vy: 0,
      });
    }

    // Pooled bullet tracers
    for (let i = 0; i < TRACER_POOL_SIZE; i++) {
      const mat = new THREE.MeshBasicMaterial({
        color: 0xffe4a0,
        transparent: true,
        opacity: 0,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      const mesh = new THREE.Mesh(this.tracerGeo, mat);
      mesh.visible = false;
      this.root.add(mesh);
      this.tracers.push({
        mesh,
        mat,
        active: false,
        age: 0,
        maxAge: 0.08,
        length: 1,
        baseRadius: 0.014,
        startOpacity: 0.9,
      });
    }

    // Pooled expanding rings (Ray Gun plasma rings, Thundergun shockwaves, Explosion/Lightning rings)
    for (let i = 0; i < RING_POOL_SIZE; i++) {
      const mat = new THREE.MeshBasicMaterial({
        color: 0x39ff14,
        transparent: true,
        opacity: 0,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      const mesh = new THREE.Mesh(this.ringGeo, mat);
      mesh.visible = false;
      this.root.add(mesh);
      this.rings.push({
        mesh,
        mat,
        active: false,
        delay: 0,
        age: 0,
        maxAge: 0.3,
        vx: 0,
        vy: 0,
        vz: 0,
        startScale: 0.4,
        endScale: 2.5,
        startOpacity: 0.95,
      });
    }

    // Pooled expanding spheres (explosion fireball cores & blast shells)
    for (let i = 0; i < SPHERE_POOL_SIZE; i++) {
      const mat = new THREE.MeshBasicMaterial({
        color: 0xff8822,
        transparent: true,
        opacity: 0,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      const mesh = new THREE.Mesh(this.sphereGeo, mat);
      mesh.visible = false;
      this.root.add(mesh);
      this.spheres.push({
        mesh,
        mat,
        active: false,
        age: 0,
        maxAge: 0.4,
        startScale: 0.25,
        endScale: 3.0,
        startOpacity: 0.9,
        startColor: new THREE.Color(0xfff4b0),
        endColor: new THREE.Color(0xff3300),
      });
    }

    // Pooled Hellhound vertical jagged lightning bolts
    for (let i = 0; i < LIGHTNING_POOL_SIZE; i++) {
      const coreGeo = new THREE.BufferGeometry();
      coreGeo.setAttribute(
        'position',
        new THREE.BufferAttribute(new Float32Array((LIGHTNING_SEGMENTS + 1) * 3), 3)
      );
      const coreMat = new THREE.LineBasicMaterial({
        color: 0xe6ffff,
        transparent: true,
        opacity: 0,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      const coreLine = new THREE.Line(coreGeo, coreMat);
      coreLine.visible = false;
      coreLine.frustumCulled = false;

      const forkGeo = new THREE.BufferGeometry();
      forkGeo.setAttribute(
        'position',
        new THREE.BufferAttribute(new Float32Array((LIGHTNING_SEGMENTS + 1) * 3), 3)
      );
      const forkMat = new THREE.LineBasicMaterial({
        color: 0x55bbff,
        transparent: true,
        opacity: 0,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      const forkLine = new THREE.Line(forkGeo, forkMat);
      forkLine.visible = false;
      forkLine.frustumCulled = false;

      this.root.add(coreLine);
      this.root.add(forkLine);
      this.lightnings.push({
        coreLine,
        coreMat,
        forkLine,
        forkMat,
        active: false,
        age: 0,
        maxAge: 0.4,
        flickerTimer: 0,
        basePos: new THREE.Vector3(),
      });
    }

    // Pooled chained electric lightning arcs (Wunderwaffe DG-2, Dead Wire, Tesla Abomination)
    for (let i = 0; i < CHAIN_LIGHTNING_POOL_SIZE; i++) {
      const coreGeo = new THREE.BufferGeometry();
      coreGeo.setAttribute(
        'position',
        new THREE.BufferAttribute(new Float32Array(CHAIN_MAX_VERTICES * 3), 3)
      );
      coreGeo.setDrawRange(0, 0);
      const coreMat = new THREE.LineBasicMaterial({
        color: 0xffffff,
        transparent: true,
        opacity: 0,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      const coreLine = new THREE.Line(coreGeo, coreMat);
      coreLine.visible = false;
      coreLine.frustumCulled = false;

      const forkGeo = new THREE.BufferGeometry();
      forkGeo.setAttribute(
        'position',
        new THREE.BufferAttribute(new Float32Array(CHAIN_MAX_VERTICES * 3), 3)
      );
      forkGeo.setDrawRange(0, 0);
      const forkMat = new THREE.LineBasicMaterial({
        color: 0x67e8f9,
        transparent: true,
        opacity: 0,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      const forkLine = new THREE.Line(forkGeo, forkMat);
      forkLine.visible = false;
      forkLine.frustumCulled = false;

      const anchors: THREE.Vector3[] = [];
      for (let a = 0; a < CHAIN_MAX_ANCHORS; a++) {
        anchors.push(new THREE.Vector3());
      }

      this.root.add(coreLine);
      this.root.add(forkLine);
      this.chainLightnings.push({
        coreLine,
        coreMat,
        forkLine,
        forkMat,
        anchors,
        anchorCount: 0,
        active: false,
        age: 0,
        maxAge: 0.28,
        flickerTimer: 0,
      });
    }

    // Pooled flat expanding ground shockwave rings (PhD Slider, Panzer Leap Slam, Shatter Blast)
    for (let i = 0; i < GROUND_RING_POOL_SIZE; i++) {
      const mat = new THREE.MeshBasicMaterial({
        color: 0xa855f7,
        transparent: true,
        opacity: 0,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
        side: THREE.DoubleSide,
      });
      const mesh = new THREE.Mesh(this.groundRingGeo, mat);
      mesh.rotation.x = -Math.PI * 0.5;
      mesh.visible = false;
      this.root.add(mesh);
      this.groundRings.push({
        mesh,
        mat,
        active: false,
        delay: 0,
        age: 0,
        maxAge: 0.42,
        startRadius: 0.25,
        endRadius: 4.0,
        startOpacity: 0.92,
      });
    }

    // Pooled pulsing ground warning telegraphs (Boss Leap Slam / AoE warnings)
    for (let i = 0; i < TELEGRAPH_POOL_SIZE; i++) {
      const borderMat = new THREE.MeshBasicMaterial({
        color: 0xef4444,
        transparent: true,
        opacity: 0,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
        side: THREE.DoubleSide,
      });
      const borderMesh = new THREE.Mesh(this.telegraphBorderGeo, borderMat);
      borderMesh.rotation.x = -Math.PI * 0.5;
      borderMesh.visible = false;

      const fillMat = new THREE.MeshBasicMaterial({
        color: 0xef4444,
        transparent: true,
        opacity: 0,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
        side: THREE.DoubleSide,
      });
      const fillMesh = new THREE.Mesh(this.telegraphFillGeo, fillMat);
      fillMesh.rotation.x = -Math.PI * 0.5;
      fillMesh.visible = false;

      this.root.add(borderMesh);
      this.root.add(fillMesh);
      this.telegraphs.push({
        borderMesh,
        borderMat,
        fillMesh,
        fillMat,
        active: false,
        age: 0,
        maxAge: 1.0,
        radius: 3.0,
      });
    }
  }

  private initInstancedPool(
    mesh: THREE.InstancedMesh,
    slots: ParticleSlot[],
    count: number
  ): void {
    this.dummyObj.position.set(0, -999, 0);
    this.dummyObj.rotation.set(0, 0, 0);
    this.dummyObj.scale.set(0, 0, 0);
    this.dummyObj.updateMatrix();
    this.tmpColor.setRGB(1, 1, 1);

    for (let i = 0; i < count; i++) {
      slots.push(createEmptyParticle());
      mesh.setMatrixAt(i, this.dummyObj.matrix);
      mesh.setColorAt(i, this.tmpColor);
    }
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) {
      mesh.instanceColor.needsUpdate = true;
    }
  }

  private acquireSolidSlot(): ParticleSlot {
    for (let n = 0; n < SOLID_POOL_SIZE; n++) {
      const idx = (this.solidCursor + n) % SOLID_POOL_SIZE;
      if (!this.solidSlots[idx].active) {
        this.solidCursor = (idx + 1) % SOLID_POOL_SIZE;
        return this.solidSlots[idx];
      }
    }
    const slot = this.solidSlots[this.solidCursor];
    this.solidCursor = (this.solidCursor + 1) % SOLID_POOL_SIZE;
    return slot;
  }

  private acquireGlowSlot(): ParticleSlot {
    for (let n = 0; n < GLOW_POOL_SIZE; n++) {
      const idx = (this.glowCursor + n) % GLOW_POOL_SIZE;
      if (!this.glowSlots[idx].active) {
        this.glowCursor = (idx + 1) % GLOW_POOL_SIZE;
        return this.glowSlots[idx];
      }
    }
    const slot = this.glowSlots[this.glowCursor];
    this.glowCursor = (this.glowCursor + 1) % GLOW_POOL_SIZE;
    return slot;
  }

  private spawnLight(
    pos: THREE.Vector3,
    color: number,
    intensity: number,
    distance: number,
    duration: number
  ): void {
    let chosen: PooledLight | null = null;
    let oldestRatio = -1;
    for (const item of this.lights) {
      if (!item.active) {
        chosen = item;
        break;
      }
      const ratio = item.age / Math.max(0.001, item.maxAge);
      if (ratio > oldestRatio) {
        oldestRatio = ratio;
        chosen = item;
      }
    }
    if (!chosen) return;
    if (chosen.active && chosen.light.intensity > intensity * 1.35) {
      return;
    }
    chosen.active = true;
    chosen.age = 0;
    chosen.maxAge = duration;
    chosen.startIntensity = intensity;
    chosen.light.color.setHex(color);
    chosen.light.intensity = intensity;
    chosen.light.distance = distance;
    chosen.light.position.copy(pos);
  }

  private spawnSprite(
    pos: THREE.Vector3,
    color: number,
    startScale: number,
    endScale: number,
    duration: number,
    startOpacity = 0.95,
    additive = true,
    vy = 0
  ): void {
    let chosen: PooledSprite | null = null;
    let oldestRatio = -1;
    for (const item of this.sprites) {
      if (!item.active) {
        chosen = item;
        break;
      }
      const ratio = item.age / Math.max(0.001, item.maxAge);
      if (ratio > oldestRatio) {
        oldestRatio = ratio;
        chosen = item;
      }
    }
    if (!chosen) return;
    chosen.active = true;
    chosen.age = 0;
    chosen.maxAge = duration;
    chosen.startScale = startScale;
    chosen.endScale = endScale;
    chosen.startOpacity = startOpacity;
    chosen.vy = vy;
    chosen.mat.color.setHex(color);
    chosen.mat.opacity = startOpacity;
    chosen.mat.blending = additive ? THREE.AdditiveBlending : THREE.NormalBlending;
    chosen.mat.rotation = Math.random() * Math.PI * 2;
    chosen.sprite.position.copy(pos);
    chosen.sprite.scale.set(startScale, startScale, 1);
    chosen.sprite.visible = true;
  }

  private acquireTracer(): PooledTracer {
    let chosen = this.tracers[0];
    let oldestRatio = -1;
    for (const t of this.tracers) {
      if (!t.active) return t;
      const ratio = t.age / Math.max(0.001, t.maxAge);
      if (ratio > oldestRatio) {
        oldestRatio = ratio;
        chosen = t;
      }
    }
    return chosen;
  }

  private acquireRing(): PooledRing {
    let chosen = this.rings[0];
    let oldestRatio = -1;
    for (const r of this.rings) {
      if (!r.active) return r;
      const ratio = r.age / Math.max(0.001, r.maxAge);
      if (ratio > oldestRatio) {
        oldestRatio = ratio;
        chosen = r;
      }
    }
    return chosen;
  }

  private acquireSphere(): PooledSphere {
    let chosen = this.spheres[0];
    let oldestRatio = -1;
    for (const s of this.spheres) {
      if (!s.active) return s;
      const ratio = s.age / Math.max(0.001, s.maxAge);
      if (ratio > oldestRatio) {
        oldestRatio = ratio;
        chosen = s;
      }
    }
    return chosen;
  }

  public spawnMuzzleFlash(pos: THREE.Vector3, color = 0xffc055): void {
    this.spawnLight(pos, color, 20, 10, 0.065);
    this.spawnSprite(pos, color, 0.48, 0.12, 0.06, 0.95, true);
    this.spawnSprite(pos, 0xffffff, 0.24, 0.05, 0.045, 1.0, true);

    this.tmpColor.setHex(color);
    for (let i = 0; i < 3; i++) {
      const p = this.acquireGlowSlot();
      p.active = true;
      p.age = 0;
      p.maxAge = 0.07 + Math.random() * 0.05;
      p.x = pos.x;
      p.y = pos.y;
      p.z = pos.z;
      p.vx = (Math.random() - 0.5) * 3.5;
      p.vy = (Math.random() - 0.5) * 3.5;
      p.vz = (Math.random() - 0.5) * 3.5;
      p.gravity = -4;
      p.drag = 0.92;
      p.bounce = 0.1;
      p.sx = 0.025;
      p.sy = 0.025;
      p.sz = 0.06;
      p.endScale = 0.05;
      p.rx = Math.random() * Math.PI;
      p.ry = Math.random() * Math.PI;
      p.rz = Math.random() * Math.PI;
      p.vrx = 8;
      p.vry = 8;
      p.vrz = 8;
      p.r = this.tmpColor.r;
      p.g = this.tmpColor.g;
      p.b = this.tmpColor.b;
    }
  }

  public spawnTracer(start: THREE.Vector3, end: THREE.Vector3, color = 0xffe6a3): void {
    this.tmpVecA.subVectors(end, start);
    const len = this.tmpVecA.length();
    if (len < 0.05) return;

    const tracer = this.acquireTracer();
    tracer.active = true;
    tracer.age = 0;
    tracer.maxAge = 0.08;
    tracer.length = len;
    tracer.baseRadius = 0.013;
    tracer.startOpacity = 0.88;
    tracer.mat.color.setHex(color);
    tracer.mat.opacity = tracer.startOpacity;

    this.tmpVecB.addVectors(start, end).multiplyScalar(0.5);
    tracer.mesh.position.copy(this.tmpVecB);
    this.tmpVecA.normalize();
    this.tmpQuat.setFromUnitVectors(this.upAxis, this.tmpVecA);
    tracer.mesh.quaternion.copy(this.tmpQuat);
    tracer.mesh.scale.set(tracer.baseRadius, len, tracer.baseRadius);
    tracer.mesh.visible = true;
  }

  public spawnRayBolt(start: THREE.Vector3, end: THREE.Vector3, upgraded: boolean): void {
    const primaryColor = upgraded ? 0xff1e42 : 0x39ff14;
    const hotColor = upgraded ? 0xff99aa : 0xc6ff99;

    this.tmpVecA.subVectors(end, start);
    const totalLen = this.tmpVecA.length();
    if (totalLen < 0.05) return;
    const dir = this.tmpVecB.copy(this.tmpVecA).normalize();

    // Central plasma bolt streak
    const tracer = this.acquireTracer();
    tracer.active = true;
    tracer.age = 0;
    tracer.maxAge = 0.16;
    tracer.length = totalLen;
    tracer.baseRadius = 0.032;
    tracer.startOpacity = 0.95;
    tracer.mat.color.setHex(hotColor);
    tracer.mat.opacity = 0.95;
    tracer.mesh.position.addVectors(start, end).multiplyScalar(0.5);
    this.tmpQuat.setFromUnitVectors(this.upAxis, dir);
    tracer.mesh.quaternion.copy(this.tmpQuat);
    tracer.mesh.scale.set(tracer.baseRadius, totalLen, tracer.baseRadius);
    tracer.mesh.visible = true;

    // Iconic CoD Zombies Ray Gun expanding plasma torus rings along the path
    const ringCount = Math.min(8, Math.max(4, Math.floor(totalLen * 0.65)));
    const ringQuat = this.tmpQuat.setFromUnitVectors(this.zAxis, dir).clone();
    const ringSpeed = Math.min(34, Math.max(14, totalLen * 3.0));

    for (let i = 0; i < ringCount; i++) {
      const t = i / Math.max(1, ringCount - 1);
      const ring = this.acquireRing();
      ring.active = true;
      ring.delay = t * 0.065;
      ring.age = 0;
      ring.maxAge = 0.24 + t * 0.08;
      ring.startScale = 0.45 + t * 0.25;
      ring.endScale = 2.4 + t * 0.9;
      ring.startOpacity = 0.95;
      ring.mat.color.setHex(i % 2 === 0 ? primaryColor : hotColor);
      ring.mat.opacity = ring.delay > 0 ? 0 : ring.startOpacity;

      const distAlong = Math.min(totalLen * 0.88, 0.35 + t * totalLen * 0.8);
      ring.mesh.position.copy(start).addScaledVector(dir, distAlong);
      ring.mesh.quaternion.copy(ringQuat);
      ring.mesh.scale.setScalar(ring.startScale);
      ring.mesh.visible = ring.delay <= 0;

      const drift = ringSpeed * 0.22;
      ring.vx = dir.x * drift;
      ring.vy = dir.y * drift;
      ring.vz = dir.z * drift;
    }

    // Plasma impact glow + light at end point
    this.spawnSprite(end, primaryColor, 0.9, 2.3, 0.24, 0.92, true);
    this.spawnSprite(end, hotColor, 0.45, 1.1, 0.16, 1.0, true);
    this.spawnLight(end, primaryColor, 28, 12, 0.24);

    // Plasma impact sparkles
    this.tmpColor.setHex(primaryColor);
    for (let i = 0; i < 12; i++) {
      const p = this.acquireGlowSlot();
      p.active = true;
      p.age = 0;
      p.maxAge = 0.22 + Math.random() * 0.22;
      p.x = end.x;
      p.y = end.y;
      p.z = end.z;
      const theta = Math.random() * Math.PI * 2;
      const phi = (Math.random() - 0.3) * Math.PI;
      const spd = 2.5 + Math.random() * 5.5;
      p.vx = Math.cos(theta) * Math.cos(phi) * spd;
      p.vy = Math.sin(phi) * spd + 1.5;
      p.vz = Math.sin(theta) * Math.cos(phi) * spd;
      p.gravity = -8;
      p.drag = 0.94;
      p.bounce = 0.35;
      p.sx = 0.055;
      p.sy = 0.055;
      p.sz = 0.055;
      p.endScale = 0.05;
      p.rx = Math.random() * Math.PI;
      p.ry = Math.random() * Math.PI;
      p.rz = Math.random() * Math.PI;
      p.vrx = 6;
      p.vry = 6;
      p.vrz = 6;
      p.r = this.tmpColor.r;
      p.g = this.tmpColor.g;
      p.b = this.tmpColor.b;
    }
  }

  public spawnThundergunWave(origin: THREE.Vector3, dir: THREE.Vector3): void {
    const forward = this.tmpVecA.copy(dir).normalize();
    const ringQuat = this.tmpQuat.setFromUnitVectors(this.zAxis, forward).clone();

    // 6 massive expanding white/cyan compressed-air shockwave rings blasting forward
    for (let i = 0; i < 6; i++) {
      const ring = this.acquireRing();
      ring.active = true;
      ring.delay = i * 0.025;
      ring.age = 0;
      ring.maxAge = 0.34 + i * 0.035;
      ring.startScale = 1.0 + i * 0.22;
      ring.endScale = 6.8 + i * 1.15;
      ring.startOpacity = 0.85 - i * 0.08;
      ring.mat.color.setHex(i % 2 === 0 ? 0xe8fbff : 0x6ceeff);
      ring.mat.opacity = ring.delay > 0 ? 0 : ring.startOpacity;

      ring.mesh.position.copy(origin).addScaledVector(forward, 0.55 + i * 0.22);
      ring.mesh.quaternion.copy(ringQuat);
      ring.mesh.scale.setScalar(ring.startScale);
      ring.mesh.visible = ring.delay <= 0;

      const spd = 28 + i * 3.5;
      ring.vx = forward.x * spd;
      ring.vy = forward.y * spd;
      ring.vz = forward.z * spd;
    }

    // Muzzle air-blast flash & light
    this.tmpVecB.copy(origin).addScaledVector(forward, 0.6);
    this.spawnLight(this.tmpVecB, 0xa8f4ff, 36, 18, 0.25);
    this.spawnSprite(this.tmpVecB, 0xdffbff, 1.3, 3.6, 0.22, 0.85, true);

    // High-velocity white/cyan wind-streak particles in a forward cone
    for (let i = 0; i < 24; i++) {
      const p = this.acquireGlowSlot();
      p.active = true;
      p.age = 0;
      p.maxAge = 0.22 + Math.random() * 0.2;
      p.x = origin.x + forward.x * 0.5 + (Math.random() - 0.5) * 0.4;
      p.y = origin.y + forward.y * 0.5 + (Math.random() - 0.5) * 0.4;
      p.z = origin.z + forward.z * 0.5 + (Math.random() - 0.5) * 0.4;
      const spd = 16 + Math.random() * 18;
      p.vx = (forward.x + (Math.random() - 0.5) * 0.55) * spd;
      p.vy = (forward.y + (Math.random() - 0.5) * 0.45) * spd;
      p.vz = (forward.z + (Math.random() - 0.5) * 0.55) * spd;
      p.gravity = -1.5;
      p.drag = 0.93;
      p.bounce = 0.1;
      p.sx = 0.04;
      p.sy = 0.04;
      p.sz = 0.26;
      p.endScale = 0.1;
      p.rx = Math.random() * Math.PI;
      p.ry = Math.random() * Math.PI;
      p.rz = Math.random() * Math.PI;
      p.vrx = 4;
      p.vry = 4;
      p.vrz = 4;
      const isCyan = i % 3 === 0;
      p.r = isCyan ? 0.45 : 0.92;
      p.g = isCyan ? 0.92 : 0.98;
      p.b = 1.0;
    }
  }

  public spawnBloodBurst(pos: THREE.Vector3, isHeadshot: boolean, count?: number): void {
    const num = count ?? (isHeadshot ? 24 : 11);

    for (let i = 0; i < num; i++) {
      const p = this.acquireSolidSlot();
      p.active = true;
      p.age = 0;
      p.maxAge = (isHeadshot ? 0.55 : 0.38) + Math.random() * 0.32;
      p.x = pos.x + (Math.random() - 0.5) * 0.14;
      p.y = pos.y + (Math.random() - 0.5) * 0.14;
      p.z = pos.z + (Math.random() - 0.5) * 0.14;

      const angle = Math.random() * Math.PI * 2;
      const horiz = (isHeadshot ? 1.8 : 1.0) + Math.random() * (isHeadshot ? 4.4 : 2.8);
      p.vx = Math.cos(angle) * horiz;
      p.vy = (isHeadshot ? 2.2 : 0.8) + Math.random() * (isHeadshot ? 4.8 : 2.6);
      p.vz = Math.sin(angle) * horiz;
      p.gravity = -14.5;
      p.drag = 0.97;
      p.bounce = 0.12;

      const sz = (isHeadshot ? 0.048 : 0.036) + Math.random() * 0.042;
      p.sx = sz;
      p.sy = sz * (0.8 + Math.random() * 0.6);
      p.sz = sz;
      p.endScale = 0.15;
      p.rx = Math.random() * Math.PI;
      p.ry = Math.random() * Math.PI;
      p.rz = Math.random() * Math.PI;
      p.vrx = (Math.random() - 0.5) * 10;
      p.vry = (Math.random() - 0.5) * 10;
      p.vrz = (Math.random() - 0.5) * 10;

      // Rich varied crimson blood tones
      const shade = 0.45 + Math.random() * 0.42;
      p.r = shade;
      p.g = 0.02 + Math.random() * 0.035;
      p.b = 0.02 + Math.random() * 0.03;
    }

    // Crimson blood mist puff (extra dramatic cloud on headshot)
    if (isHeadshot) {
      this.spawnSprite(pos, 0x8f0808, 0.35, 1.35, 0.36, 0.72, false, 0.45);
      this.tmpVecA.set(pos.x, pos.y + 0.12, pos.z);
      this.spawnSprite(this.tmpVecA, 0xba1010, 0.25, 0.95, 0.28, 0.65, false, 0.7);
    } else {
      this.spawnSprite(pos, 0x7d0808, 0.18, 0.55, 0.22, 0.5, false, 0.15);
    }
  }

  public spawnSparks(pos: THREE.Vector3, count = 9): void {
    this.spawnSprite(pos, 0xffcc66, 0.26, 0.06, 0.09, 0.85, true);

    for (let i = 0; i < count; i++) {
      const p = this.acquireGlowSlot();
      p.active = true;
      p.age = 0;
      p.maxAge = 0.18 + Math.random() * 0.22;
      p.x = pos.x;
      p.y = pos.y;
      p.z = pos.z;

      const angle = Math.random() * Math.PI * 2;
      const spd = 2.0 + Math.random() * 5.2;
      p.vx = Math.cos(angle) * spd;
      p.vy = 1.0 + Math.random() * 4.0;
      p.vz = Math.sin(angle) * spd;
      p.gravity = -12.5;
      p.drag = 0.95;
      p.bounce = 0.45;

      p.sx = 0.022;
      p.sy = 0.022;
      p.sz = 0.09 + Math.random() * 0.06;
      p.endScale = 0.05;
      p.rx = Math.random() * Math.PI;
      p.ry = Math.random() * Math.PI;
      p.rz = Math.random() * Math.PI;
      p.vrx = (Math.random() - 0.5) * 16;
      p.vry = (Math.random() - 0.5) * 16;
      p.vrz = (Math.random() - 0.5) * 16;

      // Bright yellow-orange sparks
      p.r = 1.0;
      p.g = 0.55 + Math.random() * 0.42;
      p.b = 0.12 + Math.random() * 0.22;
    }
  }

  public spawnExplosion(pos: THREE.Vector3, radius: number, color = 0xff6a1a): void {
    const clampedRadius = Math.max(1.2, radius);

    // Intense flash PointLight
    this.spawnLight(pos, color, 58, clampedRadius * 4.5, 0.48);

    // Inner white-hot fireball core
    const inner = this.acquireSphere();
    inner.active = true;
    inner.age = 0;
    inner.maxAge = 0.34;
    inner.startScale = 0.28;
    inner.endScale = clampedRadius * 0.58;
    inner.startOpacity = 0.95;
    inner.startColor.setHex(0xfff6c2);
    inner.endColor.setHex(color);
    inner.mat.color.copy(inner.startColor);
    inner.mat.opacity = inner.startOpacity;
    inner.mesh.position.copy(pos);
    inner.mesh.scale.setScalar(inner.startScale);
    inner.mesh.visible = true;

    // Outer fiery shell
    const outer = this.acquireSphere();
    outer.active = true;
    outer.age = 0;
    outer.maxAge = 0.5;
    outer.startScale = 0.35;
    outer.endScale = clampedRadius * 0.85;
    outer.startOpacity = 0.68;
    outer.startColor.setHex(color);
    outer.endColor.setHex(0x7a1204);
    outer.mat.color.copy(outer.startColor);
    outer.mat.opacity = outer.startOpacity;
    outer.mesh.position.copy(pos);
    outer.mesh.scale.setScalar(outer.startScale);
    outer.mesh.visible = true;

    // Horizontal shockwave ring
    const ring = this.acquireRing();
    ring.active = true;
    ring.delay = 0;
    ring.age = 0;
    ring.maxAge = 0.38;
    ring.startScale = 0.7;
    ring.endScale = clampedRadius * 3.6;
    ring.startOpacity = 0.9;
    ring.mat.color.setHex(color);
    ring.mat.opacity = ring.startOpacity;
    ring.mesh.position.set(pos.x, Math.max(0.14, pos.y), pos.z);
    ring.mesh.rotation.set(Math.PI * 0.5, 0, 0);
    ring.mesh.scale.setScalar(ring.startScale);
    ring.mesh.visible = true;
    ring.vx = 0;
    ring.vy = 0;
    ring.vz = 0;

    // Bright blast halo sprite
    this.spawnSprite(pos, color, clampedRadius * 0.7, clampedRadius * 2.1, 0.36, 0.9, true, 0.5);

    // Fiery glowing embers
    this.tmpColor.setHex(color);
    for (let i = 0; i < 28; i++) {
      const p = this.acquireGlowSlot();
      p.active = true;
      p.age = 0;
      p.maxAge = 0.35 + Math.random() * 0.4;
      p.x = pos.x + (Math.random() - 0.5) * 0.3;
      p.y = pos.y + Math.random() * 0.25;
      p.z = pos.z + (Math.random() - 0.5) * 0.3;

      const theta = Math.random() * Math.PI * 2;
      const spd = 2.5 + Math.random() * (clampedRadius * 2.4);
      p.vx = Math.cos(theta) * spd;
      p.vy = 2.0 + Math.random() * (clampedRadius * 2.0);
      p.vz = Math.sin(theta) * spd;
      p.gravity = -11;
      p.drag = 0.94;
      p.bounce = 0.35;

      const sz = 0.06 + Math.random() * 0.08;
      p.sx = sz;
      p.sy = sz;
      p.sz = sz * 1.6;
      p.endScale = 0.05;
      p.rx = Math.random() * Math.PI;
      p.ry = Math.random() * Math.PI;
      p.rz = Math.random() * Math.PI;
      p.vrx = (Math.random() - 0.5) * 14;
      p.vry = (Math.random() - 0.5) * 14;
      p.vrz = (Math.random() - 0.5) * 14;

      const hot = Math.random();
      p.r = Math.min(1, this.tmpColor.r + hot * 0.3);
      p.g = Math.min(1, this.tmpColor.g * (0.5 + hot * 0.7));
      p.b = Math.min(1, this.tmpColor.b * 0.6 + (hot > 0.75 ? 0.35 : 0));
    }

    // Dark rubble / shrapnel debris chunks
    for (let i = 0; i < 18; i++) {
      const p = this.acquireSolidSlot();
      p.active = true;
      p.age = 0;
      p.maxAge = 0.55 + Math.random() * 0.45;
      p.x = pos.x + (Math.random() - 0.5) * 0.35;
      p.y = pos.y + 0.15;
      p.z = pos.z + (Math.random() - 0.5) * 0.35;

      const theta = Math.random() * Math.PI * 2;
      const spd = 2.2 + Math.random() * (clampedRadius * 1.9);
      p.vx = Math.cos(theta) * spd;
      p.vy = 2.6 + Math.random() * 5.2;
      p.vz = Math.sin(theta) * spd;
      p.gravity = -15;
      p.drag = 0.97;
      p.bounce = 0.28;

      const sz = 0.07 + Math.random() * 0.09;
      p.sx = sz;
      p.sy = sz * 0.7;
      p.sz = sz * 1.1;
      p.endScale = 0.2;
      p.rx = Math.random() * Math.PI;
      p.ry = Math.random() * Math.PI;
      p.rz = Math.random() * Math.PI;
      p.vrx = (Math.random() - 0.5) * 12;
      p.vry = (Math.random() - 0.5) * 12;
      p.vrz = (Math.random() - 0.5) * 12;

      const ash = 0.14 + Math.random() * 0.18;
      p.r = ash * 1.15;
      p.g = ash;
      p.b = ash * 0.9;
    }
  }

  public spawnWoodSplinters(pos: THREE.Vector3): void {
    const count = 12;
    for (let i = 0; i < count; i++) {
      const p = this.acquireSolidSlot();
      p.active = true;
      p.age = 0;
      p.maxAge = 0.5 + Math.random() * 0.35;
      p.x = pos.x + (Math.random() - 0.5) * 0.5;
      p.y = pos.y + (Math.random() - 0.5) * 0.35;
      p.z = pos.z + (Math.random() - 0.5) * 0.5;

      const angle = Math.random() * Math.PI * 2;
      const spd = 1.2 + Math.random() * 3.2;
      p.vx = Math.cos(angle) * spd;
      p.vy = 1.2 + Math.random() * 2.8;
      p.vz = Math.sin(angle) * spd;
      p.gravity = -13.5;
      p.drag = 0.97;
      p.bounce = 0.3;

      // Thin flat wood splinter shape
      p.sx = 0.11 + Math.random() * 0.12;
      p.sy = 0.024 + Math.random() * 0.018;
      p.sz = 0.032 + Math.random() * 0.025;
      p.endScale = 0.35;
      p.rx = Math.random() * Math.PI;
      p.ry = Math.random() * Math.PI;
      p.rz = Math.random() * Math.PI;
      p.vrx = (Math.random() - 0.5) * 14;
      p.vry = (Math.random() - 0.5) * 14;
      p.vrz = (Math.random() - 0.5) * 14;

      // Warm splintered timber colors
      const tone = 0.42 + Math.random() * 0.25;
      p.r = tone * 1.15;
      p.g = tone * 0.78;
      p.b = tone * 0.44;
    }
  }

  public spawnHellhoundLightning(pos: THREE.Vector3): void {
    // Acquire jagged vertical bolt
    let bolt = this.lightnings[0];
    let oldestRatio = -1;
    for (const l of this.lightnings) {
      if (!l.active) {
        bolt = l;
        break;
      }
      const ratio = l.age / Math.max(0.001, l.maxAge);
      if (ratio > oldestRatio) {
        oldestRatio = ratio;
        bolt = l;
      }
    }

    bolt.active = true;
    bolt.age = 0;
    bolt.maxAge = 0.42;
    bolt.flickerTimer = 0;
    bolt.basePos.copy(pos);
    this.populateLightningGeometry(bolt);
    bolt.coreMat.opacity = 1.0;
    bolt.forkMat.opacity = 0.85;
    bolt.coreLine.visible = true;
    bolt.forkLine.visible = true;

    // Intense blue-white sky strike flash + ground scorch
    this.tmpVecA.set(pos.x, pos.y + 1.2, pos.z);
    this.spawnLight(this.tmpVecA, 0x88d8ff, 65, 22, 0.4);

    this.tmpVecB.set(pos.x, Math.max(0.12, pos.y + 0.12), pos.z);
    this.spawnSprite(this.tmpVecB, 0x99eeff, 1.4, 3.8, 0.38, 0.95, true);
    this.spawnSprite(this.tmpVecB, 0xff7733, 0.8, 2.2, 0.45, 0.75, true);

    // Expanding ground electric shockwave ring
    const ring = this.acquireRing();
    ring.active = true;
    ring.delay = 0;
    ring.age = 0;
    ring.maxAge = 0.42;
    ring.startScale = 0.6;
    ring.endScale = 7.5;
    ring.startOpacity = 0.95;
    ring.mat.color.setHex(0x66ddff);
    ring.mat.opacity = ring.startOpacity;
    ring.mesh.position.set(pos.x, 0.1, pos.z);
    ring.mesh.rotation.set(Math.PI * 0.5, 0, 0);
    ring.mesh.scale.setScalar(ring.startScale);
    ring.mesh.visible = true;
    ring.vx = 0;
    ring.vy = 0;
    ring.vz = 0;

    // Crackling electric sparks bursting from impact point
    for (let i = 0; i < 20; i++) {
      const p = this.acquireGlowSlot();
      p.active = true;
      p.age = 0;
      p.maxAge = 0.24 + Math.random() * 0.28;
      p.x = pos.x + (Math.random() - 0.5) * 0.4;
      p.y = 0.15 + Math.random() * 1.4;
      p.z = pos.z + (Math.random() - 0.5) * 0.4;

      const angle = Math.random() * Math.PI * 2;
      const spd = 2.5 + Math.random() * 6.5;
      p.vx = Math.cos(angle) * spd;
      p.vy = 1.5 + Math.random() * 5.0;
      p.vz = Math.sin(angle) * spd;
      p.gravity = -10;
      p.drag = 0.94;
      p.bounce = 0.4;
      p.sx = 0.03;
      p.sy = 0.03;
      p.sz = 0.15;
      p.endScale = 0.05;
      p.rx = Math.random() * Math.PI;
      p.ry = Math.random() * Math.PI;
      p.rz = Math.random() * Math.PI;
      p.vrx = 14;
      p.vry = 14;
      p.vrz = 14;

      const isFire = i % 4 === 0;
      p.r = isFire ? 1.0 : 0.55;
      p.g = isFire ? 0.55 : 0.9;
      p.b = isFire ? 0.18 : 1.0;
    }
  }

  private populateLightningGeometry(bolt: PooledLightning): void {
    const coreAttr = bolt.coreLine.geometry.getAttribute('position') as THREE.BufferAttribute;
    const forkAttr = bolt.forkLine.geometry.getAttribute('position') as THREE.BufferAttribute;
    const base = bolt.basePos;
    const topY = Math.max(base.y + 8.5, 8.8);

    for (let i = 0; i <= LIGHTNING_SEGMENTS; i++) {
      const t = i / LIGHTNING_SEGMENTS;
      const y = base.y + (topY - base.y) * t;
      const jitter = i === 0 || i === LIGHTNING_SEGMENTS ? 0 : (1 - Math.abs(t - 0.5) * 1.2) * 0.85;
      const cx = base.x + (Math.random() - 0.5) * jitter;
      const cz = base.z + (Math.random() - 0.5) * jitter;
      coreAttr.setXYZ(i, cx, y, cz);

      const forkSpread = i === 0 ? 0 : 0.35 + t * 0.95;
      const fx = cx + (Math.random() - 0.5) * forkSpread;
      const fz = cz + (Math.random() - 0.5) * forkSpread;
      forkAttr.setXYZ(i, fx, y, fz);
    }
    coreAttr.needsUpdate = true;
    forkAttr.needsUpdate = true;
  }

  private acquireChainLightning(): PooledChainLightning {
    let chosen = this.chainLightnings[0];
    let oldestRatio = -1;
    for (const item of this.chainLightnings) {
      if (!item.active) return item;
      const ratio = item.age / Math.max(0.001, item.maxAge);
      if (ratio > oldestRatio) {
        oldestRatio = ratio;
        chosen = item;
      }
    }
    return chosen;
  }

  private acquireGroundRing(): PooledGroundRing {
    let chosen = this.groundRings[0];
    let oldestRatio = -1;
    for (const item of this.groundRings) {
      if (!item.active) return item;
      const ratio = item.age / Math.max(0.001, item.maxAge);
      if (ratio > oldestRatio) {
        oldestRatio = ratio;
        chosen = item;
      }
    }
    return chosen;
  }

  private acquireTelegraph(): PooledGroundTelegraph {
    let chosen = this.telegraphs[0];
    let oldestRatio = -1;
    for (const item of this.telegraphs) {
      if (!item.active) return item;
      const ratio = item.age / Math.max(0.001, item.maxAge);
      if (ratio > oldestRatio) {
        oldestRatio = ratio;
        chosen = item;
      }
    }
    return chosen;
  }

  private populateChainLightningGeometry(slot: PooledChainLightning): void {
    if (slot.anchorCount < 2) return;
    const coreAttr = slot.coreLine.geometry.getAttribute('position') as THREE.BufferAttribute;
    const forkAttr = slot.forkLine.geometry.getAttribute('position') as THREE.BufferAttribute;

    const hops = slot.anchorCount - 1;
    const subSegs = Math.max(2, Math.min(6, Math.floor((CHAIN_MAX_VERTICES - 1) / hops)));

    let vIdx = 0;
    for (let h = 0; h < hops; h++) {
      const a = slot.anchors[h];
      const b = slot.anchors[h + 1];

      this.tmpVecA.subVectors(b, a);
      const hopLen = this.tmpVecA.length();
      if (hopLen < 0.001) continue;
      this.tmpVecA.multiplyScalar(1 / hopLen);

      // Build perpendicular basis (tmpVecB, tmpVecC)
      if (Math.abs(this.tmpVecA.y) > 0.92) {
        this.tmpVecB.set(1, 0, 0);
      } else {
        this.tmpVecB.crossVectors(this.tmpVecA, this.upAxis).normalize();
      }
      this.tmpVecC.crossVectors(this.tmpVecB, this.tmpVecA).normalize();

      const maxJitter = Math.min(0.42, 0.1 + hopLen * 0.065);
      const startStep = h === 0 ? 0 : 1;

      for (let s = startStep; s <= subSegs; s++) {
        if (vIdx >= CHAIN_MAX_VERTICES) break;
        const t = s / subSegs;
        const envelope = s === 0 || s === subSegs ? 0 : Math.sin(t * Math.PI);
        const j1 = (Math.random() - 0.5) * 2 * maxJitter * envelope;
        const j2 = (Math.random() - 0.5) * 2 * maxJitter * envelope;

        const cx =
          a.x + (b.x - a.x) * t + this.tmpVecB.x * j1 + this.tmpVecC.x * j2;
        const cy =
          a.y + (b.y - a.y) * t + this.tmpVecB.y * j1 + this.tmpVecC.y * j2;
        const cz =
          a.z + (b.z - a.z) * t + this.tmpVecB.z * j1 + this.tmpVecC.z * j2;
        coreAttr.setXYZ(vIdx, cx, cy, cz);

        const fj1 = (Math.random() - 0.5) * 2.8 * maxJitter * envelope;
        const fj2 = (Math.random() - 0.5) * 2.8 * maxJitter * envelope;
        forkAttr.setXYZ(
          vIdx,
          cx + this.tmpVecB.x * fj1 + this.tmpVecC.x * fj2,
          cy + this.tmpVecB.y * fj1 + this.tmpVecC.y * fj2,
          cz + this.tmpVecB.z * fj1 + this.tmpVecC.z * fj2
        );
        vIdx++;
      }
    }

    slot.coreLine.geometry.setDrawRange(0, vIdx);
    slot.forkLine.geometry.setDrawRange(0, vIdx);
    coreAttr.needsUpdate = true;
    forkAttr.needsUpdate = true;
  }

  public spawnLightningChain(points: THREE.Vector3[], color = 0x67e8f9): void {
    if (points.length < 2) return;

    const slot = this.acquireChainLightning();
    const count = Math.min(points.length, CHAIN_MAX_ANCHORS);
    for (let i = 0; i < count; i++) {
      slot.anchors[i].copy(points[i]);
    }
    slot.anchorCount = count;
    slot.active = true;
    slot.age = 0;
    slot.maxAge = 0.28;
    slot.flickerTimer = 0;

    // Bright white-tinted electric core + saturated arc fork
    this.tmpColor.setHex(color);
    slot.forkMat.color.copy(this.tmpColor);
    slot.coreMat.color.setRGB(
      this.tmpColor.r + (1 - this.tmpColor.r) * 0.62,
      this.tmpColor.g + (1 - this.tmpColor.g) * 0.62,
      this.tmpColor.b + (1 - this.tmpColor.b) * 0.62
    );
    slot.coreMat.opacity = 1.0;
    slot.forkMat.opacity = 0.92;
    slot.coreLine.visible = true;
    slot.forkLine.visible = true;
    this.populateChainLightningGeometry(slot);

    // Single pooled dynamic light flash at primary impact target
    this.spawnLight(points[1], color, 34, 14, 0.24);

    // Crackling arc nodes & sparks at chained targets (capped for WebGL budget)
    const nodeLimit = Math.min(count, 7);
    for (let i = 1; i < nodeLimit; i++) {
      const nodePos = points[i];
      this.spawnSprite(nodePos, color, 0.45, 1.35, 0.22, 0.9, true);
      for (let s = 0; s < 3; s++) {
        const p = this.acquireGlowSlot();
        p.active = true;
        p.age = 0;
        p.maxAge = 0.18 + Math.random() * 0.16;
        p.x = nodePos.x + (Math.random() - 0.5) * 0.18;
        p.y = nodePos.y + (Math.random() - 0.5) * 0.18;
        p.z = nodePos.z + (Math.random() - 0.5) * 0.18;
        const ang = Math.random() * Math.PI * 2;
        const spd = 2.0 + Math.random() * 4.5;
        p.vx = Math.cos(ang) * spd;
        p.vy = 1.0 + Math.random() * 3.2;
        p.vz = Math.sin(ang) * spd;
        p.gravity = -9;
        p.drag = 0.93;
        p.bounce = 0.3;
        p.sx = 0.026;
        p.sy = 0.026;
        p.sz = 0.12;
        p.endScale = 0.05;
        p.rx = Math.random() * Math.PI;
        p.ry = Math.random() * Math.PI;
        p.rz = Math.random() * Math.PI;
        p.vrx = 14;
        p.vry = 14;
        p.vrz = 14;
        p.r = Math.min(1, this.tmpColor.r + 0.25);
        p.g = Math.min(1, this.tmpColor.g + 0.2);
        p.b = Math.min(1, this.tmpColor.b + 0.2);
      }
    }
  }

  public spawnFlamethrowerBurst(
    origin: THREE.Vector3,
    dir: THREE.Vector3,
    range: number
  ): void {
    const safeRange = Math.max(1.5, range);
    this.tmpVecA.copy(dir);
    if (this.tmpVecA.lengthSq() < 0.0001) {
      this.tmpVecA.set(0, 0, -1);
    } else {
      this.tmpVecA.normalize();
    }

    if (Math.abs(this.tmpVecA.y) > 0.92) {
      this.tmpVecB.set(1, 0, 0);
    } else {
      this.tmpVecB.crossVectors(this.tmpVecA, this.upAxis).normalize();
    }
    this.tmpVecC.crossVectors(this.tmpVecB, this.tmpVecA).normalize();

    // Warm orange light flash at nozzle jet
    this.tmpVecD.copy(origin).addScaledVector(this.tmpVecA, Math.min(1.6, safeRange * 0.28));
    this.spawnLight(this.tmpVecD, 0xff6b1a, 24, 12, 0.18);

    // Expanding flame puff sprites along the cone
    for (let s = 0; s < 3; s++) {
      const frac = 0.14 + s * 0.26;
      this.tmpVecD
        .copy(origin)
        .addScaledVector(this.tmpVecA, safeRange * frac)
        .addScaledVector(this.tmpVecB, (Math.random() - 0.5) * 0.35 * frac)
        .addScaledVector(this.tmpVecC, (Math.random() - 0.5) * 0.25 * frac);
      const col = s === 0 ? 0xffe066 : s === 1 ? 0xff8c1a : 0xef4444;
      this.spawnSprite(
        this.tmpVecD,
        col,
        0.35 + frac * 0.5,
        1.15 + frac * 1.4,
        0.24 + s * 0.06,
        0.78,
        true,
        1.1
      );
    }

    // Bright orange/amber expanding fire puff particles rushing along cone
    const puffCount = 18;
    for (let i = 0; i < puffCount; i++) {
      const p = this.acquireGlowSlot();
      const depth = Math.random();
      const coneSpread = 0.08 + depth * 0.28;
      const sideA = (Math.random() - 0.5) * 2 * coneSpread;
      const sideB = (Math.random() - 0.5) * 2 * coneSpread;

      p.active = true;
      p.age = 0;
      p.maxAge = 0.24 + Math.random() * 0.24;
      p.x = origin.x + this.tmpVecA.x * (0.25 + depth * 0.7) + this.tmpVecB.x * sideA * 0.4;
      p.y = origin.y + this.tmpVecA.y * (0.25 + depth * 0.7) + this.tmpVecC.y * sideB * 0.4;
      p.z = origin.z + this.tmpVecA.z * (0.25 + depth * 0.7) + this.tmpVecB.z * sideA * 0.4;

      const speed = (safeRange * 1.65) * (0.65 + Math.random() * 0.55);
      p.vx = (this.tmpVecA.x + this.tmpVecB.x * sideA + this.tmpVecC.x * sideB) * speed;
      p.vy = (this.tmpVecA.y + this.tmpVecB.y * sideA + this.tmpVecC.y * sideB) * speed + 0.55;
      p.vz = (this.tmpVecA.z + this.tmpVecB.z * sideA + this.tmpVecC.z * sideB) * speed;
      p.gravity = 2.6; // hot fire rises!
      p.drag = 0.92;
      p.bounce = 0.05;

      const baseSize = 0.14 + Math.random() * 0.14;
      p.sx = baseSize;
      p.sy = baseSize;
      p.sz = baseSize * 1.35;
      p.endScale = 2.15;
      p.rx = Math.random() * Math.PI;
      p.ry = Math.random() * Math.PI;
      p.rz = Math.random() * Math.PI;
      p.vrx = (Math.random() - 0.5) * 6;
      p.vry = (Math.random() - 0.5) * 6;
      p.vrz = (Math.random() - 0.5) * 6;

      // Yellow-white core -> vivid amber -> fiery orange-red outer puffs
      const heat = Math.random();
      p.r = 1.0;
      p.g = 0.24 + heat * 0.62;
      p.b = heat > 0.78 ? 0.35 : 0.05;
    }
  }

  public spawnShockwaveRing(pos: THREE.Vector3, maxRadius: number, color: number): void {
    const targetRadius = Math.max(0.8, maxRadius);
    const groundY = Math.max(0.06, pos.y + 0.05);

    // Primary crisp expanding ground shockwave + trailing harmonic ring
    for (let i = 0; i < 2; i++) {
      const ring = this.acquireGroundRing();
      ring.active = true;
      ring.delay = i * 0.055;
      ring.age = 0;
      ring.maxAge = i === 0 ? 0.42 : 0.34;
      ring.startRadius = 0.28 + i * 0.12;
      ring.endRadius = targetRadius * (i === 0 ? 1.0 : 0.78);
      ring.startOpacity = i === 0 ? 0.95 : 0.68;
      ring.mat.color.setHex(color);
      ring.mat.opacity = ring.delay > 0 ? 0 : ring.startOpacity;
      ring.mesh.position.set(pos.x, groundY + i * 0.015, pos.z);
      ring.mesh.scale.setScalar(ring.startRadius);
      ring.mesh.visible = ring.delay <= 0;
    }

    // Center flash sprite + single pooled PointLight
    this.tmpVecA.set(pos.x, groundY + 0.22, pos.z);
    this.spawnSprite(this.tmpVecA, color, targetRadius * 0.35, targetRadius * 1.15, 0.28, 0.8, true);
    this.spawnLight(this.tmpVecA, color, 32, targetRadius * 3.2, 0.3);

    // Radial low ground sparks sweeping outward with the shockwave
    this.tmpColor.setHex(color);
    for (let i = 0; i < 14; i++) {
      const p = this.acquireGlowSlot();
      p.active = true;
      p.age = 0;
      p.maxAge = 0.26 + Math.random() * 0.22;
      const ang = (i / 14) * Math.PI * 2 + (Math.random() - 0.5) * 0.25;
      const spd = targetRadius * (1.8 + Math.random() * 1.1);
      p.x = pos.x + Math.cos(ang) * 0.25;
      p.y = groundY + 0.08;
      p.z = pos.z + Math.sin(ang) * 0.25;
      p.vx = Math.cos(ang) * spd;
      p.vy = 0.9 + Math.random() * 1.8;
      p.vz = Math.sin(ang) * spd;
      p.gravity = -9.5;
      p.drag = 0.92;
      p.bounce = 0.25;
      p.sx = 0.045;
      p.sy = 0.045;
      p.sz = 0.14;
      p.endScale = 0.08;
      p.rx = Math.random() * Math.PI;
      p.ry = ang;
      p.rz = Math.random() * Math.PI;
      p.vrx = 6;
      p.vry = 6;
      p.vrz = 6;
      p.r = Math.min(1, this.tmpColor.r + 0.18);
      p.g = Math.min(1, this.tmpColor.g + 0.18);
      p.b = Math.min(1, this.tmpColor.b + 0.18);
    }
  }

  public spawnGroundTelegraph(
    pos: THREE.Vector3,
    radius: number,
    duration: number,
    color = 0xef4444
  ): void {
    const slot = this.acquireTelegraph();
    const safeRadius = Math.max(0.5, radius);
    const safeDuration = Math.max(0.1, duration);
    const groundY = Math.max(0.05, pos.y + 0.05);

    slot.active = true;
    slot.age = 0;
    slot.maxAge = safeDuration;
    slot.radius = safeRadius;

    slot.borderMat.color.setHex(color);
    slot.borderMat.opacity = 0.85;
    slot.borderMesh.position.set(pos.x, groundY + 0.01, pos.z);
    slot.borderMesh.scale.setScalar(safeRadius);
    slot.borderMesh.visible = true;

    slot.fillMat.color.setHex(color);
    slot.fillMat.opacity = 0.22;
    slot.fillMesh.position.set(pos.x, groundY, pos.z);
    slot.fillMesh.scale.setScalar(0.06);
    slot.fillMesh.visible = true;
  }

  public spawnArmorSparks(pos: THREE.Vector3): void {
    // Crisp cyan/white ceramic shatter flash + single pooled light
    this.spawnSprite(pos, 0x38bdf8, 0.36, 1.05, 0.18, 0.92, true);
    this.spawnSprite(pos, 0xf8fafc, 0.22, 0.5, 0.11, 1.0, true);
    this.spawnLight(pos, 0x38bdf8, 22, 9, 0.16);

    // High-velocity glowing cyan/ice-white metallic shards
    for (let i = 0; i < 16; i++) {
      const p = this.acquireGlowSlot();
      p.active = true;
      p.age = 0;
      p.maxAge = 0.26 + Math.random() * 0.26;
      p.x = pos.x + (Math.random() - 0.5) * 0.2;
      p.y = pos.y + (Math.random() - 0.5) * 0.2;
      p.z = pos.z + (Math.random() - 0.5) * 0.2;

      const angle = Math.random() * Math.PI * 2;
      const spd = 2.6 + Math.random() * 5.8;
      p.vx = Math.cos(angle) * spd;
      p.vy = 1.4 + Math.random() * 4.4;
      p.vz = Math.sin(angle) * spd;
      p.gravity = -13.5;
      p.drag = 0.95;
      p.bounce = 0.52;

      p.sx = 0.045 + Math.random() * 0.03;
      p.sy = 0.016;
      p.sz = 0.075 + Math.random() * 0.055;
      p.endScale = 0.1;
      p.rx = Math.random() * Math.PI;
      p.ry = Math.random() * Math.PI;
      p.rz = Math.random() * Math.PI;
      p.vrx = (Math.random() - 0.5) * 20;
      p.vry = (Math.random() - 0.5) * 20;
      p.vrz = (Math.random() - 0.5) * 20;

      const isWhite = i % 3 === 0;
      p.r = isWhite ? 0.94 : 0.22;
      p.g = isWhite ? 0.98 : 0.78 + Math.random() * 0.2;
      p.b = 1.0;
    }

    // Solid fractured ceramic/steel plate chips
    for (let i = 0; i < 6; i++) {
      const p = this.acquireSolidSlot();
      p.active = true;
      p.age = 0;
      p.maxAge = 0.36 + Math.random() * 0.28;
      p.x = pos.x + (Math.random() - 0.5) * 0.18;
      p.y = pos.y + (Math.random() - 0.5) * 0.18;
      p.z = pos.z + (Math.random() - 0.5) * 0.18;
      const angle = Math.random() * Math.PI * 2;
      const spd = 1.8 + Math.random() * 3.8;
      p.vx = Math.cos(angle) * spd;
      p.vy = 1.6 + Math.random() * 3.4;
      p.vz = Math.sin(angle) * spd;
      p.gravity = -15;
      p.drag = 0.96;
      p.bounce = 0.4;
      p.sx = 0.065;
      p.sy = 0.018;
      p.sz = 0.055;
      p.endScale = 0.25;
      p.rx = Math.random() * Math.PI;
      p.ry = Math.random() * Math.PI;
      p.rz = Math.random() * Math.PI;
      p.vrx = (Math.random() - 0.5) * 18;
      p.vry = (Math.random() - 0.5) * 18;
      p.vrz = (Math.random() - 0.5) * 18;
      p.r = 0.45;
      p.g = 0.76;
      p.b = 0.95;
    }
  }

  public update(dt: number): void {
    const step = Math.min(dt, 0.1);
    if (step <= 0) return;

    this.updateParticlePool(this.solidInstanced, this.solidSlots, step);
    this.updateParticlePool(this.glowInstanced, this.glowSlots, step);

    // Update pooled lights
    for (const item of this.lights) {
      if (!item.active) continue;
      item.age += step;
      if (item.age >= item.maxAge) {
        item.active = false;
        item.light.intensity = 0;
        item.light.position.set(0, -50, 0);
      } else {
        const remain = 1 - item.age / item.maxAge;
        item.light.intensity = item.startIntensity * remain * remain;
      }
    }

    // Update pooled sprites
    for (const item of this.sprites) {
      if (!item.active) continue;
      item.age += step;
      if (item.age >= item.maxAge) {
        item.active = false;
        item.sprite.visible = false;
        item.mat.opacity = 0;
      } else {
        const t = item.age / item.maxAge;
        const scale = item.startScale + (item.endScale - item.startScale) * t;
        item.sprite.scale.set(scale, scale, 1);
        item.sprite.position.y += item.vy * step;
        item.mat.opacity = item.startOpacity * (1 - t);
      }
    }

    // Update pooled tracers
    for (const item of this.tracers) {
      if (!item.active) continue;
      item.age += step;
      if (item.age >= item.maxAge) {
        item.active = false;
        item.mesh.visible = false;
        item.mat.opacity = 0;
      } else {
        const remain = 1 - item.age / item.maxAge;
        item.mat.opacity = item.startOpacity * remain;
        const r = item.baseRadius * (0.4 + 0.6 * remain);
        item.mesh.scale.set(r, item.length, r);
      }
    }

    // Update pooled rings
    for (const item of this.rings) {
      if (!item.active) continue;
      if (item.delay > 0) {
        item.delay -= step;
        if (item.delay <= 0) {
          item.mesh.visible = true;
          item.mat.opacity = item.startOpacity;
        }
        continue;
      }
      item.age += step;
      if (item.age >= item.maxAge) {
        item.active = false;
        item.mesh.visible = false;
        item.mat.opacity = 0;
      } else {
        const t = item.age / item.maxAge;
        const easeOut = 1 - (1 - t) * (1 - t);
        const sc = item.startScale + (item.endScale - item.startScale) * easeOut;
        item.mesh.scale.setScalar(sc);
        item.mesh.position.x += item.vx * step;
        item.mesh.position.y += item.vy * step;
        item.mesh.position.z += item.vz * step;
        item.mat.opacity = item.startOpacity * (1 - t);
      }
    }

    // Update pooled explosion spheres
    for (const item of this.spheres) {
      if (!item.active) continue;
      item.age += step;
      if (item.age >= item.maxAge) {
        item.active = false;
        item.mesh.visible = false;
        item.mat.opacity = 0;
      } else {
        const t = item.age / item.maxAge;
        const easeOut = 1 - Math.pow(1 - t, 3);
        const sc = item.startScale + (item.endScale - item.startScale) * easeOut;
        item.mesh.scale.setScalar(sc);
        item.mat.color.copy(item.startColor).lerp(item.endColor, t);
        item.mat.opacity = item.startOpacity * (1 - t * t);
      }
    }

    // Update pooled Hellhound lightning bolts
    for (const bolt of this.lightnings) {
      if (!bolt.active) continue;
      bolt.age += step;
      if (bolt.age >= bolt.maxAge) {
        bolt.active = false;
        bolt.coreLine.visible = false;
        bolt.forkLine.visible = false;
        bolt.coreMat.opacity = 0;
        bolt.forkMat.opacity = 0;
      } else {
        bolt.flickerTimer += step;
        if (bolt.flickerTimer >= 0.055) {
          bolt.flickerTimer = 0;
          this.populateLightningGeometry(bolt);
        }
        const remain = 1 - bolt.age / bolt.maxAge;
        const strobe = 0.7 + Math.random() * 0.3;
        bolt.coreMat.opacity = remain * strobe;
        bolt.forkMat.opacity = remain * 0.8 * strobe;
      }
    }

    // Update pooled chained lightning arcs
    for (const chain of this.chainLightnings) {
      if (!chain.active) continue;
      chain.age += step;
      if (chain.age >= chain.maxAge) {
        chain.active = false;
        chain.coreLine.visible = false;
        chain.forkLine.visible = false;
        chain.coreMat.opacity = 0;
        chain.forkMat.opacity = 0;
      } else {
        chain.flickerTimer += step;
        if (chain.flickerTimer >= 0.045) {
          chain.flickerTimer = 0;
          this.populateChainLightningGeometry(chain);
        }
        const remain = 1 - chain.age / chain.maxAge;
        const strobe = 0.72 + Math.random() * 0.28;
        chain.coreMat.opacity = remain * strobe;
        chain.forkMat.opacity = remain * 0.88 * strobe;
      }
    }

    // Update pooled flat ground shockwave rings
    for (const ring of this.groundRings) {
      if (!ring.active) continue;
      if (ring.delay > 0) {
        ring.delay -= step;
        if (ring.delay <= 0) {
          ring.mesh.visible = true;
          ring.mat.opacity = ring.startOpacity;
        }
        continue;
      }
      ring.age += step;
      if (ring.age >= ring.maxAge) {
        ring.active = false;
        ring.mesh.visible = false;
        ring.mat.opacity = 0;
      } else {
        const t = ring.age / ring.maxAge;
        const easeOut = 1 - Math.pow(1 - t, 2.4);
        const rad = ring.startRadius + (ring.endRadius - ring.startRadius) * easeOut;
        ring.mesh.scale.setScalar(rad);
        ring.mat.opacity = ring.startOpacity * (1 - t);
      }
    }

    // Update pooled pulsing ground warning telegraphs
    for (const tg of this.telegraphs) {
      if (!tg.active) continue;
      tg.age += step;
      if (tg.age >= tg.maxAge) {
        tg.active = false;
        tg.borderMesh.visible = false;
        tg.fillMesh.visible = false;
        tg.borderMat.opacity = 0;
        tg.fillMat.opacity = 0;
      } else {
        const t = tg.age / tg.maxAge;
        const pulseRate = 12 + t * 24;
        const pulse = 0.55 + 0.45 * Math.sin(tg.age * pulseRate);
        tg.borderMat.opacity = 0.65 + 0.35 * pulse;
        const fillRadius = Math.max(0.06, tg.radius * t);
        tg.fillMesh.scale.setScalar(fillRadius);
        tg.fillMat.opacity = (0.18 + t * 0.36) * (0.7 + 0.3 * pulse);
      }
    }
  }

  private updateParticlePool(
    mesh: THREE.InstancedMesh,
    slots: ParticleSlot[],
    dt: number
  ): void {
    let dirtyMatrix = false;
    let dirtyColor = false;
    const dragPow = dt * 60;

    for (let i = 0; i < slots.length; i++) {
      const p = slots[i];
      if (!p.active) continue;

      p.age += dt;
      if (p.age >= p.maxAge) {
        p.active = false;
        this.dummyObj.position.set(0, -999, 0);
        this.dummyObj.scale.set(0, 0, 0);
        this.dummyObj.updateMatrix();
        mesh.setMatrixAt(i, this.dummyObj.matrix);
        dirtyMatrix = true;
        continue;
      }

      const damping = Math.pow(p.drag, dragPow);
      p.vx *= damping;
      p.vz *= damping;
      p.vy += p.gravity * dt;

      p.x += p.vx * dt;
      p.y += p.vy * dt;
      p.z += p.vz * dt;

      if (p.y < 0.03) {
        p.y = 0.03;
        p.vy = Math.abs(p.vy) * p.bounce;
        p.vx *= 0.65;
        p.vz *= 0.65;
        p.vrx *= 0.5;
        p.vry *= 0.5;
        p.vrz *= 0.5;
      }

      p.rx += p.vrx * dt;
      p.ry += p.vry * dt;
      p.rz += p.vrz * dt;

      const t = p.age / p.maxAge;
      const sc = 1 + (p.endScale - 1) * t;

      this.dummyObj.position.set(p.x, p.y, p.z);
      this.dummyObj.rotation.set(p.rx, p.ry, p.rz);
      this.dummyObj.scale.set(p.sx * sc, p.sy * sc, p.sz * sc);
      this.dummyObj.updateMatrix();
      mesh.setMatrixAt(i, this.dummyObj.matrix);
      dirtyMatrix = true;

      // Fade brightness slightly near end for glow/solid smoothness
      const fade = 1 - t * 0.45;
      this.tmpColor.setRGB(p.r * fade, p.g * fade, p.b * fade);
      mesh.setColorAt(i, this.tmpColor);
      dirtyColor = true;
    }

    if (dirtyMatrix) {
      mesh.instanceMatrix.needsUpdate = true;
    }
    if (dirtyColor && mesh.instanceColor) {
      mesh.instanceColor.needsUpdate = true;
    }
  }

  public clear(): void {
    this.dummyObj.position.set(0, -999, 0);
    this.dummyObj.rotation.set(0, 0, 0);
    this.dummyObj.scale.set(0, 0, 0);
    this.dummyObj.updateMatrix();

    for (let i = 0; i < this.solidSlots.length; i++) {
      this.solidSlots[i].active = false;
      this.solidInstanced.setMatrixAt(i, this.dummyObj.matrix);
    }
    this.solidInstanced.instanceMatrix.needsUpdate = true;

    for (let i = 0; i < this.glowSlots.length; i++) {
      this.glowSlots[i].active = false;
      this.glowInstanced.setMatrixAt(i, this.dummyObj.matrix);
    }
    this.glowInstanced.instanceMatrix.needsUpdate = true;

    for (const item of this.lights) {
      item.active = false;
      item.light.intensity = 0;
      item.light.position.set(0, -50, 0);
    }
    for (const item of this.sprites) {
      item.active = false;
      item.sprite.visible = false;
      item.mat.opacity = 0;
    }
    for (const item of this.tracers) {
      item.active = false;
      item.mesh.visible = false;
      item.mat.opacity = 0;
    }
    for (const item of this.rings) {
      item.active = false;
      item.mesh.visible = false;
      item.mat.opacity = 0;
    }
    for (const item of this.spheres) {
      item.active = false;
      item.mesh.visible = false;
      item.mat.opacity = 0;
    }
    for (const bolt of this.lightnings) {
      bolt.active = false;
      bolt.coreLine.visible = false;
      bolt.forkLine.visible = false;
      bolt.coreMat.opacity = 0;
      bolt.forkMat.opacity = 0;
    }
    for (const chain of this.chainLightnings) {
      chain.active = false;
      chain.coreLine.visible = false;
      chain.forkLine.visible = false;
      chain.coreMat.opacity = 0;
      chain.forkMat.opacity = 0;
    }
    for (const ring of this.groundRings) {
      ring.active = false;
      ring.mesh.visible = false;
      ring.mat.opacity = 0;
    }
    for (const tg of this.telegraphs) {
      tg.active = false;
      tg.borderMesh.visible = false;
      tg.fillMesh.visible = false;
      tg.borderMat.opacity = 0;
      tg.fillMat.opacity = 0;
    }
  }
}
