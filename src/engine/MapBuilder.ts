import * as THREE from 'three';
import type {
  AABB,
  BarrierWindowDef,
  BarrierWindowRuntime,
  DoorDef,
  DoorRuntime,
  LightDef,
  MapDefinition,
  MysteryBoxPadDef,
  PackAPunchDef,
  PerkId,
  PerkMachineDef,
  PowerSwitchDef,
  WallBuyDef,
  WallDef,
  WeaponId,
} from '../types';
import {
  createDoorSignTexture,
  createPerkSignTexture,
  createSignTexture,
  createTextureLibrary,
  createWallChalkTexture,
  type TextureLibrary,
} from './textures';
import {
  cloneModelWithUniqueMaterials,
  type LoadedAssets,
} from './AssetLoader';

export interface BuiltMap {
  group: THREE.Group;
  staticColliders: AABB[];
  doors: DoorRuntime[];
  barriers: BarrierWindowRuntime[];
  perkMeshes: Map<
    PerkId,
    {
      group: THREE.Group;
      light: THREE.PointLight;
      screenMat: THREE.MeshStandardMaterial;
    }
  >;
  mysteryBoxPads: Array<{
    def: MysteryBoxPadDef;
    group: THREE.Group;
    boxGroup: THREE.Group;
    lid: THREE.Object3D;
    beam: THREE.Mesh;
    light: THREE.PointLight;
    weaponMount: THREE.Group;
  }>;
  powerSwitch: {
    group: THREE.Group;
    lever: THREE.Object3D;
    light: THREE.PointLight;
  };
  packAPunch: {
    group: THREE.Group;
    light: THREE.PointLight;
    slotMount: THREE.Group;
    glowMat: THREE.MeshStandardMaterial;
  };
  wallBuyMeshes: Map<string, THREE.Group>;
  dynamicLights: Array<{
    light: THREE.PointLight;
    baseIntensity: number;
    mode: LightDef['mode'];
    phase: number;
  }>;
  textures: TextureLibrary;
  skyMoonLight: THREE.DirectionalLight;
  hemiLight: THREE.HemisphereLight;
}

interface VirtualLightEntry {
  light: THREE.PointLight;
  anchor: THREE.Object3D;
}

interface MapAnimData {
  scene: THREE.Scene;
  flames: Array<{ mesh: THREE.Mesh; baseScaleY: number; phase: number }>;
  embers: Array<{ mesh: THREE.Mesh; baseX: number; baseZ: number; phase: number }>;
  fluorescentMats: THREE.MeshStandardMaterial[];
  emergencyMats: THREE.MeshStandardMaterial[];
  perkBeaconMats: Array<{ perkId: PerkId; mat: THREE.MeshStandardMaterial }>;
  teslaRings: THREE.Object3D[];
  teslaCoreMat: THREE.MeshStandardMaterial | null;
  papGears: THREE.Object3D[];
  papTubeMat: THREE.MeshStandardMaterial | null;
  powerBeaconMat: THREE.MeshStandardMaterial | null;
  moonMat: THREE.MeshBasicMaterial | null;
  moonHaloMat: THREE.MeshBasicMaterial | null;
  bayFogMats: THREE.MeshBasicMaterial[];
  virtualLights: VirtualLightEntry[];
  pooledLights: THREE.PointLight[];
  hellhoundBlend: number;
  powerBlend: number;
}

const VIRTUAL_LIGHT_ANCHOR_NAME = 'VirtualLightAnchor';
const POOLED_LIGHT_COUNT = 3;

/**
 * Registers a detached virtual PointLight anchored to a lightweight Object3D in parent.
 * Keeps `.light` readable/writable by callers while avoiding adding dozens of real
 * PointLights to the WebGL fragment shader loop.
 */
function registerVirtualLight(
  parent: THREE.Object3D,
  anim: MapAnimData,
  light: THREE.PointLight,
  x: number,
  y: number,
  z: number
): void {
  light.position.set(x, y, z);
  const anchor = new THREE.Object3D();
  anchor.name = VIRTUAL_LIGHT_ANCHOR_NAME;
  anchor.position.set(x, y, z);
  parent.add(anchor);
  anim.virtualLights.push({ light, anchor });
}

interface PerkVisualSpec {
  title: string;
  subtitle: string;
  bodyHex: number;
  bgHex: string;
  accentHex: string;
  glowHex: number;
  requiresPower: boolean;
}

const PERK_VISUALS: Record<PerkId, PerkVisualSpec> = {
  quick_revive: {
    title: 'QUICK REVIVE',
    subtitle: 'SELF-REVIVE // 500',
    bodyHex: 0x1a5c8a,
    bgHex: '#0d4e78',
    accentHex: '#46dcff',
    glowHex: 0x3edaff,
    requiresPower: false,
  },
  juggernog: {
    title: 'JUGGERNOG',
    subtitle: 'MAX HEALTH // 2500',
    bodyHex: 0x8f1c22,
    bgHex: '#7d1118',
    accentHex: '#ff4949',
    glowHex: 0xff3b3b,
    requiresPower: true,
  },
  speed_cola: {
    title: 'SPEED COLA',
    subtitle: '2X RELOAD // 3000',
    bodyHex: 0x176e39,
    bgHex: '#0e5c2c',
    accentHex: '#3dff88',
    glowHex: 0x34ff7d,
    requiresPower: true,
  },
  double_tap: {
    title: 'DOUBLE TAP II',
    subtitle: '2X FIRE & DMG // 2000',
    bodyHex: 0x9c5b10,
    bgHex: '#804507',
    accentHex: '#ffc13b',
    glowHex: 0xffb733,
    requiresPower: true,
  },
  stamin_up: {
    title: 'STAMIN-UP',
    subtitle: 'SPRINT BOOST // 2000',
    bodyHex: 0xa67c0e,
    bgHex: '#8a6206',
    accentHex: '#ffe64d',
    glowHex: 0xffe042,
    requiresPower: true,
  },
};

const WEAPON_DISPLAY_NAMES: Record<WeaponId, string> = {
  m1911: 'M1911',
  m14: 'M14',
  olympia: 'OLYMPIA',
  mp40: 'MP40',
  stakeout: 'STAKEOUT',
  ak74u: 'AK-74u',
  stg44: 'STG-44',
  rpk: 'RPK',
  galil: 'GALIL',
  l96a1: 'L96A1',
  raygun: 'RAY GUN',
  thundergun: 'THUNDERGUN',
};

const POINT_LIGHT_DECAY = 1.35;
const CEILING_Y = 4.6;

/** Creates a BoxGeometry with world-proportional UVs so shared textures never stretch. */
function makeTiledBoxGeometry(
  w: number,
  h: number,
  d: number,
  tileSize = 2.4
): THREE.BoxGeometry {
  const geo = new THREE.BoxGeometry(w, h, d);
  const uv = geo.attributes.uv as THREE.BufferAttribute;
  // BoxGeometry face order: +X, -X, +Y, -Y, +Z, -Z (4 vertices each)
  const faceDims: Array<[number, number]> = [
    [d, h],
    [d, h],
    [w, d],
    [w, d],
    [w, h],
    [w, h],
  ];
  for (let f = 0; f < 6; f++) {
    const [fw, fh] = faceDims[f];
    const scaleU = Math.max(0.25, fw / tileSize);
    const scaleV = Math.max(0.25, fh / tileSize);
    for (let v = 0; v < 4; v++) {
      const idx = f * 4 + v;
      uv.setXY(idx, uv.getX(idx) * scaleU, uv.getY(idx) * scaleV);
    }
  }
  uv.needsUpdate = true;
  return geo;
}

/** Creates a PlaneGeometry with world-proportional UVs. */
function makeTiledPlaneGeometry(
  w: number,
  h: number,
  tileSize = 2.6
): THREE.PlaneGeometry {
  const geo = new THREE.PlaneGeometry(w, h);
  const uv = geo.attributes.uv as THREE.BufferAttribute;
  const su = Math.max(0.5, w / tileSize);
  const sv = Math.max(0.5, h / tileSize);
  for (let i = 0; i < uv.count; i++) {
    uv.setXY(i, uv.getX(i) * su, uv.getY(i) * sv);
  }
  uv.needsUpdate = true;
  return geo;
}

function createSoftFogTexture(): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 256;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    const g = ctx.createRadialGradient(128, 150, 12, 128, 138, 124);
    g.addColorStop(0, 'rgba(255,255,255,0.68)');
    g.addColorStop(0.5, 'rgba(220,235,255,0.28)');
    g.addColorStop(1, 'rgba(200,220,255,0)');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, 256, 256);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createRuneTexture(): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 128;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.clearRect(0, 0, 256, 128);
    ctx.save();
    ctx.shadowColor = '#ffbe30';
    ctx.shadowBlur = 16;
    ctx.fillStyle = '#ffe585';
    ctx.font = '900 92px Georgia, serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('?  ?', 128, 68);
    ctx.restore();
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makeRotatedAABB(
  cx: number,
  cz: number,
  w: number,
  h: number,
  d: number,
  rotationY: number,
  tag: string,
  blocksBullets = true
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
    tag,
    blocksBullets,
  };
}

function buildTeslaCore(
  wall: WallDef,
  metalMat: THREE.MeshLambertMaterial,
  concreteMat: THREE.MeshLambertMaterial,
  anim: MapAnimData
): THREE.Group {
  const g = new THREE.Group();
  g.position.set(wall.x, 0, wall.z);

  const darkSteel = new THREE.MeshStandardMaterial({
    color: 0x2a3038,
    roughness: 0.45,
    metalness: 0.75,
  });
  const copperMat = new THREE.MeshStandardMaterial({
    color: 0xb86d36,
    roughness: 0.35,
    metalness: 0.82,
  });
  const coreGlowMat = new THREE.MeshStandardMaterial({
    color: 0x2688b8,
    emissive: 0x35dcff,
    emissiveIntensity: 0.25,
    roughness: 0.2,
    metalness: 0.1,
  });
  anim.teslaCoreMat = coreGlowMat;

  // Heavy octagonal base plinth
  const plinth = new THREE.Mesh(
    new THREE.CylinderGeometry(1.55, 1.72, 0.72, 8),
    concreteMat
  );
  plinth.position.y = 0.36;
  plinth.receiveShadow = true;
  g.add(plinth);

  const baseRing = new THREE.Mesh(
    new THREE.CylinderGeometry(1.38, 1.48, 0.24, 16),
    darkSteel
  );
  baseRing.position.y = 0.84;
  g.add(baseRing);

  // Upper ceiling crown housing
  const crown = new THREE.Mesh(
    new THREE.CylinderGeometry(1.65, 1.45, 0.7, 8),
    metalMat
  );
  crown.position.y = CEILING_Y - 0.35;
  g.add(crown);

  // Central luminous plasma core shaft
  const coreShaft = new THREE.Mesh(
    new THREE.CylinderGeometry(0.48, 0.48, CEILING_Y - 1.4, 16),
    coreGlowMat
  );
  coreShaft.position.y = CEILING_Y * 0.5;
  g.add(coreShaft);

  // Translucent containment glass cylinder
  const glassTube = new THREE.Mesh(
    new THREE.CylinderGeometry(0.76, 0.76, CEILING_Y - 1.5, 16, 1, true),
    new THREE.MeshStandardMaterial({
      color: 0x8ad8ff,
      transparent: true,
      opacity: 0.22,
      roughness: 0.12,
      metalness: 0.2,
      side: THREE.DoubleSide,
    })
  );
  glassTube.position.y = CEILING_Y * 0.5;
  g.add(glassTube);

  // 3 stacked oversized copper Tesla coil rings
  for (const ry of [1.45, 2.35, 3.25]) {
    const torus = new THREE.Mesh(
      new THREE.TorusGeometry(1.06, 0.14, 10, 24),
      copperMat
    );
    torus.rotation.x = Math.PI / 2;
    torus.position.y = ry;
    g.add(torus);
  }

  // 2 rotating electric energy arc rings (animated in updateMapEnvironment)
  for (let i = 0; i < 2; i++) {
    const ringPivot = new THREE.Group();
    ringPivot.position.y = 1.9 + i * 1.05;
    const arc = new THREE.Mesh(
      new THREE.TorusGeometry(1.26, 0.045, 8, 28),
      coreGlowMat
    );
    arc.rotation.x = Math.PI / 2 + (i === 0 ? 0.28 : -0.28);
    ringPivot.add(arc);
    g.add(ringPivot);
    anim.teslaRings.push(ringPivot);
  }

  // 4 perimeter structural steel cage columns framing the reactor
  for (let i = 0; i < 4; i++) {
    const ang = (i * Math.PI) / 2 + Math.PI / 4;
    const strut = new THREE.Mesh(
      new THREE.BoxGeometry(0.24, CEILING_Y - 0.6, 0.24),
      darkSteel
    );
    strut.position.set(Math.cos(ang) * 1.42, CEILING_Y * 0.5, Math.sin(ang) * 1.42);
    g.add(strut);
  }

  return g;
}

function buildBurningBarrel(
  x: number,
  z: number,
  metalMat: THREE.MeshLambertMaterial,
  anim: MapAnimData
): THREE.Group {
  const g = new THREE.Group();
  g.position.set(x, 0, z);

  // Rusted corrugated steel oil drum
  const drumMat = metalMat.clone();
  drumMat.color.setHex(0x6e4f3e);
  const drum = new THREE.Mesh(
    new THREE.CylinderGeometry(0.35, 0.34, 0.96, 14),
    drumMat
  );
  drum.position.y = 0.48;
  drum.castShadow = true;
  drum.receiveShadow = true;
  g.add(drum);

  // Raised steel barrel hoops
  const hoopMat = new THREE.MeshLambertMaterial({
    color: 0x2c2420,
  });
  for (const hy of [0.22, 0.52, 0.82]) {
    const hoop = new THREE.Mesh(
      new THREE.TorusGeometry(0.355, 0.022, 6, 16),
      hoopMat
    );
    hoop.rotation.x = Math.PI / 2;
    hoop.position.y = hy;
    g.add(hoop);
  }

  // Glowing coal/ember bed inside rim
  const coalBed = new THREE.Mesh(
    new THREE.CylinderGeometry(0.3, 0.28, 0.08, 12),
    new THREE.MeshBasicMaterial({ color: 0xff5a14 })
  );
  coalBed.position.y = 0.93;
  g.add(coalBed);

  // Layered flickering flame cones
  const flameConfigs = [
    { r: 0.26, h: 0.62, color: 0xff4b0a, opacity: 0.72, y: 1.18, phase: x * 1.7 },
    { r: 0.18, h: 0.48, color: 0xff941a, opacity: 0.85, y: 1.15, phase: z * 2.1 },
    { r: 0.1, h: 0.32, color: 0xffe46b, opacity: 0.92, y: 1.1, phase: (x + z) * 1.3 },
  ];
  for (const fc of flameConfigs) {
    const mat = new THREE.MeshBasicMaterial({
      color: fc.color,
      transparent: true,
      opacity: fc.opacity,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const cone = new THREE.Mesh(new THREE.ConeGeometry(fc.r, fc.h, 7), mat);
    cone.position.y = fc.y;
    g.add(cone);
    anim.flames.push({ mesh: cone, baseScaleY: 1, phase: fc.phase });
  }

  // Rising drifting fire embers
  const emberMat = new THREE.MeshBasicMaterial({
    color: 0xffbe42,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  for (let i = 0; i < 6; i++) {
    const spark = new THREE.Mesh(new THREE.BoxGeometry(0.035, 0.035, 0.035), emberMat);
    const bx = (Math.cos(i * 1.9) * 0.16);
    const bz = (Math.sin(i * 2.3) * 0.16);
    spark.position.set(bx, 1.1 + i * 0.22, bz);
    g.add(spark);
    anim.embers.push({ mesh: spark, baseX: bx, baseZ: bz, phase: i * 1.05 + x });
  }

  return g;
}

function buildDoor(
  def: DoorDef,
  metalMat: THREE.MeshLambertMaterial,
  parentGroup: THREE.Group
): DoorRuntime {
  const span = def.orientation === 'x' ? def.w : def.d;
  const thick = def.orientation === 'x' ? def.d : def.w;
  const yaw = def.orientation === 'z' ? Math.PI / 2 : 0;

  // Stationary steel door frame jambs (stays in place when blast door slides up)
  const frameGroup = new THREE.Group();
  frameGroup.position.set(def.x, 0, def.z);
  frameGroup.rotation.y = yaw;

  const frameMat = new THREE.MeshLambertMaterial({
    color: 0x262b30,
  });
  const hazardMat = new THREE.MeshLambertMaterial({
    color: 0xd99b14,
  });

  // Left & right guide tracks
  for (const sx of [-1, 1]) {
    const jamb = new THREE.Mesh(
      new THREE.BoxGeometry(0.22, def.h + 0.12, thick + 0.16),
      frameMat
    );
    jamb.position.set(sx * (span / 2 - 0.05), def.h / 2, 0);
    frameGroup.add(jamb);

    const stripe = new THREE.Mesh(
      new THREE.BoxGeometry(0.06, 0.9, thick + 0.2),
      hazardMat
    );
    stripe.position.set(sx * (span / 2 - 0.12), 1.4, 0);
    frameGroup.add(stripe);
  }

  // Top blast-door header beam
  const topBeam = new THREE.Mesh(
    new THREE.BoxGeometry(span + 0.25, 0.22, thick + 0.22),
    frameMat
  );
  topBeam.position.set(0, def.h + 0.04, 0);
  frameGroup.add(topBeam);
  parentGroup.add(frameGroup);

  // Moving blast gate group
  const doorGroup = new THREE.Group();
  doorGroup.position.set(def.x, 0, def.z);

  const gateInner = new THREE.Group();
  gateInner.rotation.y = yaw;
  doorGroup.add(gateInner);

  const gateSlab = new THREE.Mesh(
    makeTiledBoxGeometry(span - 0.24, def.h - 0.08, thick - 0.12, 2.0),
    metalMat
  );
  gateSlab.position.y = def.h / 2;
  gateSlab.castShadow = true;
  gateSlab.receiveShadow = true;
  gateInner.add(gateSlab);

  // Heavy horizontal reinforced steel crossbars
  for (const by of [0.35, 1.35, 2.45, 3.25]) {
    const bar = new THREE.Mesh(
      new THREE.BoxGeometry(span - 0.2, 0.16, thick + 0.02),
      frameMat
    );
    bar.position.y = by;
    gateInner.add(bar);
  }

  // Bottom yellow hazard bumper
  const bumper = new THREE.Mesh(
    new THREE.BoxGeometry(span - 0.22, 0.28, thick + 0.04),
    hazardMat
  );
  bumper.position.y = 0.16;
  gateInner.add(bumper);

  // Stenciled cost sign mounted on BOTH sides of the blast door
  const signTex = createDoorSignTexture(def.name, def.cost);
  const signMat = new THREE.MeshLambertMaterial({
    map: signTex,
    emissive: 0xffffff,
    emissiveMap: signTex,
    emissiveIntensity: 0.42,
  });
  const signGeo = new THREE.PlaneGeometry(2.2, 1.1);
  const frontSign = new THREE.Mesh(signGeo, signMat);
  frontSign.position.set(0, 1.9, thick / 2 + 0.03);
  gateInner.add(frontSign);

  const backSign = new THREE.Mesh(signGeo, signMat);
  backSign.position.set(0, 1.9, -(thick / 2 + 0.03));
  backSign.rotation.y = Math.PI;
  gateInner.add(backSign);

  parentGroup.add(doorGroup);

  const collider: AABB = {
    minX: def.x - def.w / 2,
    maxX: def.x + def.w / 2,
    minY: def.y - def.h / 2,
    maxY: def.y + def.h / 2,
    minZ: def.z - def.d / 2,
    maxZ: def.z + def.d / 2,
    tag: 'door',
    doorId: def.id,
    blocksBullets: true,
  };

  return {
    def,
    isOpen: false,
    openProgress: 0,
    mesh: doorGroup,
    collider,
  };
}

function buildBarrierWindow(
  def: BarrierWindowDef,
  woodMat: THREE.MeshLambertMaterial,
  brickMat: THREE.MeshLambertMaterial,
  floorMat: THREE.MeshLambertMaterial,
  fogTex: THREE.CanvasTexture,
  anim: MapAnimData,
  parentGroup: THREE.Group,
  staticColliders: AABB[]
): BarrierWindowRuntime {
  const group = new THREE.Group();
  group.position.set(def.x, 0, def.z);
  const yaw = Math.atan2(def.normalX, def.normalZ);
  group.rotation.y = yaw;

  const frameMat = new THREE.MeshLambertMaterial({
    color: 0x2b3036,
  });

  const winW = 2.2;
  const sillY = 0.8;
  const topY = 2.6;
  const winH = topY - sillY; // 1.8m

  // Welded steel window frame around the 2.2m x 1.8m opening
  const sillCap = new THREE.Mesh(new THREE.BoxGeometry(winW + 0.16, 0.1, 0.72), frameMat);
  sillCap.position.set(0, sillY + 0.02, 0);
  group.add(sillCap);

  const topCap = new THREE.Mesh(new THREE.BoxGeometry(winW + 0.16, 0.12, 0.72), frameMat);
  topCap.position.set(0, topY - 0.02, 0);
  group.add(topCap);

  for (const sx of [-1, 1]) {
    const jamb = new THREE.Mesh(new THREE.BoxGeometry(0.12, winH, 0.72), frameMat);
    jamb.position.set(sx * (winW / 2 - 0.02), sillY + winH / 2, 0);
    group.add(jamb);
  }

  // 6 angled wooden barricade planks across the window opening
  const plankMeshes: THREE.Mesh[] = [];
  const plankGeo = new THREE.BoxGeometry(winW + 0.24, 0.21, 0.07);
  const boltGeo = new THREE.CylinderGeometry(0.025, 0.025, 0.09, 6);
  const boltMat = new THREE.MeshLambertMaterial({
    color: 0x1e2024,
  });

  const plankYOffsets = [0.98, 1.24, 1.5, 1.76, 2.04, 2.34];
  const plankAngles = [0.04, -0.055, 0.03, -0.035, 0.06, -0.045];
  const plankZOffsets = [0.16, 0.07, 0.18, 0.06, 0.15, 0.08];

  for (let i = 0; i < 6; i++) {
    const plank = new THREE.Mesh(plankGeo, woodMat);
    plank.position.set(0, plankYOffsets[i], plankZOffsets[i]);
    plank.rotation.z = plankAngles[i];
    plank.castShadow = true;
    plank.receiveShadow = true;

    for (const bx of [-0.96, 0.96]) {
      const bolt = new THREE.Mesh(boltGeo, boltMat);
      bolt.rotation.x = Math.PI / 2;
      bolt.position.set(bx, 0, 0);
      plank.add(bolt);
    }

    group.add(plank);
    plankMeshes.push(plank);
  }

  // =========================================================================
  // Exterior Foggy Spawn Bay (local -Z from -0.3 out to -4.7, width 3.2m)
  // Zombies spawn in the mist at z=-3.2 and march straight to z=-1.15!
  // =========================================================================
  const bayW = 3.2;
  const bayD = 4.4;
  const bayCenterZ = -(0.3 + bayD / 2); // -2.5

  const bayFloorMat = floorMat.clone();
  bayFloorMat.color.setHex(0x3a3d42);
  const bayFloor = new THREE.Mesh(
    makeTiledPlaneGeometry(bayW, bayD + 0.4, 2.4),
    bayFloorMat
  );
  bayFloor.rotation.x = -Math.PI / 2;
  bayFloor.position.set(0, -0.015, bayCenterZ + 0.1);
  bayFloor.receiveShadow = true;
  group.add(bayFloor);

  const bayWallMat = brickMat.clone();
  bayWallMat.color.setHex(0x4b4e54);

  // Left & Right bay walls
  for (const sx of [-1, 1]) {
    const sideWall = new THREE.Mesh(
      makeTiledBoxGeometry(0.28, 4.2, bayD, 2.4),
      bayWallMat
    );
    sideWall.position.set(sx * (bayW / 2 - 0.14), 2.1, bayCenterZ);
    group.add(sideWall);
  }

  // Dark back backdrop wall sealing off the exterior bay
  const backWall = new THREE.Mesh(
    makeTiledBoxGeometry(bayW, 4.2, 0.3, 2.4),
    bayWallMat
  );
  backWall.position.set(0, 2.1, -(0.3 + bayD));
  group.add(backWall);

  // Corrugated steel bay canopy roof
  const bayRoof = new THREE.Mesh(
    new THREE.BoxGeometry(bayW, 0.2, bayD + 0.2),
    frameMat
  );
  bayRoof.position.set(0, 4.1, bayCenterZ);
  group.add(bayRoof);

  // Layered eerie backlit fog mist planes inside the spawn bay
  for (const [fz, opacity] of [
    [-1.85, 0.22],
    [-3.35, 0.36],
  ] as const) {
    const fogMat = new THREE.MeshBasicMaterial({
      map: fogTex,
      color: 0x5c84b8,
      transparent: true,
      opacity,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    const mist = new THREE.Mesh(new THREE.PlaneGeometry(3.0, 2.8), fogMat);
    mist.position.set(0, 1.45, fz);
    group.add(mist);
    anim.bayFogMats.push(fogMat);
  }

  parentGroup.add(group);

  // Invisible player-blocker across the window cutout so players can't jump out,
  // while blocksBullets: false lets bullets & line-of-sight pass straight through!
  const isZNormal = Math.abs(def.normalZ) > 0.5;
  const blockerW = isZNormal ? winW : 0.6;
  const blockerD = isZNormal ? 0.6 : winW;
  staticColliders.push({
    minX: def.x - blockerW / 2,
    maxX: def.x + blockerW / 2,
    minY: sillY,
    maxY: topY,
    minZ: def.z - blockerD / 2,
    maxZ: def.z + blockerD / 2,
    tag: 'barrier_window_blocker',
    blocksBullets: false,
  });

  return {
    def,
    planks: 6,
    maxPlanks: 6,
    plankMeshes,
    group,
    repairProgress: 0,
    lastTornAt: 0,
  };
}

function buildPerkMachine(
  def: PerkMachineDef,
  anim: MapAnimData,
  parentGroup: THREE.Group,
  staticColliders: AABB[]
): {
  group: THREE.Group;
  light: THREE.PointLight;
  screenMat: THREE.MeshStandardMaterial;
} {
  const spec = PERK_VISUALS[def.id];
  const group = new THREE.Group();
  group.position.set(def.x, 0, def.z);
  group.rotation.y = def.rotationY;

  const bodyMat = new THREE.MeshStandardMaterial({
    color: spec.bodyHex,
    roughness: 0.42,
    metalness: 0.38,
  });
  const chromeMat = new THREE.MeshStandardMaterial({
    color: 0xc8d0d8,
    roughness: 0.22,
    metalness: 0.88,
  });
  const darkMetal = new THREE.MeshStandardMaterial({
    color: 0x1e2228,
    roughness: 0.55,
    metalness: 0.7,
  });

  // Base plinth
  const base = new THREE.Mesh(new THREE.BoxGeometry(1.18, 0.16, 0.92), darkMetal);
  base.position.y = 0.08;
  group.add(base);

  // Main retro vending cabinet body
  const cabinet = new THREE.Mesh(new THREE.BoxGeometry(1.1, 1.72, 0.82), bodyMat);
  cabinet.position.y = 1.02;
  cabinet.castShadow = true;
  cabinet.receiveShadow = true;
  group.add(cabinet);

  // Authentic rounded 1950s arch crown on top
  const crown = new THREE.Mesh(
    new THREE.CylinderGeometry(0.55, 0.55, 0.82, 16, 1, false, 0, Math.PI),
    bodyMat
  );
  crown.rotation.z = Math.PI / 2;
  crown.rotation.y = Math.PI / 2;
  crown.position.y = 1.88;
  group.add(crown);

  // Chrome vertical side trim strips
  for (const sx of [-0.54, 0.54]) {
    const trim = new THREE.Mesh(new THREE.BoxGeometry(0.05, 1.72, 0.06), chromeMat);
    trim.position.set(sx, 1.02, 0.41);
    group.add(trim);
  }

  // Illuminated marquee sign panel
  const signTex = createPerkSignTexture(
    spec.title,
    spec.subtitle,
    spec.bgHex,
    spec.accentHex
  );
  const screenMat = new THREE.MeshStandardMaterial({
    map: signTex,
    emissive: 0xffffff,
    emissiveMap: signTex,
    emissiveIntensity: spec.requiresPower ? 0.15 : 0.6,
    roughness: 0.25,
    metalness: 0.1,
  });
  const marquee = new THREE.Mesh(new THREE.PlaneGeometry(0.96, 0.48), screenMat);
  marquee.position.set(0, 1.62, 0.422);
  group.add(marquee);

  // Glass bottle display showcase recess + 4 glowing miniature Perk bottles
  const showcaseBack = new THREE.Mesh(
    new THREE.BoxGeometry(0.86, 0.44, 0.06),
    darkMetal
  );
  showcaseBack.position.set(0, 1.08, 0.39);
  group.add(showcaseBack);

  const bottleMat = new THREE.MeshStandardMaterial({
    color: spec.glowHex,
    emissive: spec.glowHex,
    emissiveIntensity: spec.requiresPower ? 0.25 : 0.8,
    roughness: 0.18,
    metalness: 0.1,
  });
  for (let b = 0; b < 4; b++) {
    const bx = -0.27 + b * 0.18;
    const bottle = new THREE.Mesh(
      new THREE.CylinderGeometry(0.032, 0.044, 0.22, 8),
      bottleMat
    );
    bottle.position.set(bx, 1.03, 0.44);
    group.add(bottle);

    const neck = new THREE.Mesh(
      new THREE.CylinderGeometry(0.014, 0.025, 0.08, 8),
      chromeMat
    );
    neck.position.set(bx, 1.17, 0.44);
    group.add(neck);
  }

  // Lower bottle-dispensing chute + chrome handle
  const chute = new THREE.Mesh(new THREE.BoxGeometry(0.62, 0.32, 0.08), darkMetal);
  chute.position.set(-0.08, 0.52, 0.41);
  group.add(chute);

  const coinBox = new THREE.Mesh(new THREE.BoxGeometry(0.18, 0.28, 0.08), chromeMat);
  coinBox.position.set(0.36, 0.58, 0.42);
  group.add(coinBox);

  // Virtual perk point light illuminating machine & surrounding floor via pooled light slot
  const light = new THREE.PointLight(
    spec.glowHex,
    spec.requiresPower ? 0.8 : 9.0,
    11,
    POINT_LIGHT_DECAY
  );
  registerVirtualLight(group, anim, light, 0, 1.65, 0.82);

  parentGroup.add(group);

  staticColliders.push(
    makeRotatedAABB(def.x, def.z, 1.18, 2.35, 0.92, def.rotationY, `perk_${def.id}`)
  );

  return { group, light, screenMat };
}

function buildMysteryBoxPad(
  def: MysteryBoxPadDef,
  index: number,
  woodMat: THREE.MeshLambertMaterial,
  runeTex: THREE.CanvasTexture,
  anim: MapAnimData,
  parentGroup: THREE.Group,
  staticColliders: AABB[]
): BuiltMap['mysteryBoxPads'][number] {
  const group = new THREE.Group();
  group.position.set(def.x, 0, def.z);
  group.rotation.y = def.rotationY;

  const ironMat = new THREE.MeshLambertMaterial({
    color: 0x26282c,
  });
  const chestWoodMat = woodMat.clone();
  chestWoodMat.color.setHex(0x6b482c);
  const goldMat = new THREE.MeshLambertMaterial({
    color: 0xffc94a,
    emissive: 0xffaa20,
    emissiveIntensity: 0.7,
  });

  // Floor pad platform (always visible even when chest relocates)
  const pad = new THREE.Mesh(new THREE.BoxGeometry(2.4, 0.12, 1.12), ironMat);
  pad.position.y = 0.06;
  pad.receiveShadow = true;
  group.add(pad);

  // Subtle floor runes on pad
  const padRuneMat = new THREE.MeshBasicMaterial({
    map: runeTex,
    transparent: true,
    opacity: 0.55,
    depthWrite: false,
  });
  const padRune = new THREE.Mesh(new THREE.PlaneGeometry(1.5, 0.72), padRuneMat);
  padRune.rotation.x = -Math.PI / 2;
  padRune.position.set(0, 0.13, 0);
  group.add(padRune);

  // Main wooden Mystery Box chest
  const boxGroup = new THREE.Group();
  boxGroup.position.y = 0.12;
  group.add(boxGroup);

  // Chest body walls (hollowed feel with glowing golden interior bed)
  const chestW = 2.08;
  const chestH = 0.66;
  const chestD = 0.84;

  const chestBody = new THREE.Mesh(
    makeTiledBoxGeometry(chestW, chestH, chestD, 1.5),
    chestWoodMat
  );
  chestBody.position.y = chestH / 2;
  chestBody.castShadow = true;
  chestBody.receiveShadow = true;
  boxGroup.add(chestBody);

  // Glowing golden interior surface at top of chest base
  const glowBed = new THREE.Mesh(
    new THREE.PlaneGeometry(chestW - 0.18, chestD - 0.16),
    new THREE.MeshBasicMaterial({ color: 0xffe478 })
  );
  glowBed.rotation.x = -Math.PI / 2;
  glowBed.position.y = chestH + 0.006;
  boxGroup.add(glowBed);

  // Forged iron corner & perimeter straps
  for (const bx of [-chestW / 2 + 0.05, 0, chestW / 2 - 0.05]) {
    const strap = new THREE.Mesh(
      new THREE.BoxGeometry(0.11, chestH + 0.03, chestD + 0.04),
      ironMat
    );
    strap.position.set(bx, chestH / 2, 0);
    boxGroup.add(strap);
  }
  const latch = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.22, 0.08), goldMat);
  latch.position.set(0, chestH - 0.12, chestD / 2 + 0.03);
  boxGroup.add(latch);

  // Glowing golden ?? emblems on front face
  const frontRune = new THREE.Mesh(
    new THREE.PlaneGeometry(1.3, 0.56),
    new THREE.MeshBasicMaterial({
      map: runeTex,
      transparent: true,
      depthWrite: false,
    })
  );
  frontRune.position.set(0, chestH * 0.5, chestD / 2 + 0.025);
  boxGroup.add(frontRune);

  // Hinged lid pivoted cleanly at rear upper edge (z = -chestD/2)
  const lid = new THREE.Group();
  lid.position.set(0, chestH, -chestD / 2);
  boxGroup.add(lid);

  const lidSlab = new THREE.Mesh(
    makeTiledBoxGeometry(chestW + 0.04, 0.16, chestD + 0.04, 1.5),
    chestWoodMat
  );
  lidSlab.position.set(0, 0.08, chestD / 2);
  lidSlab.castShadow = true;
  lid.add(lidSlab);

  for (const bx of [-chestW / 2 + 0.05, 0, chestW / 2 - 0.05]) {
    const lidStrap = new THREE.Mesh(
      new THREE.BoxGeometry(0.11, 0.19, chestD + 0.08),
      ironMat
    );
    lidStrap.position.set(bx, 0.08, chestD / 2);
    lid.add(lidStrap);
  }

  const lidRune = new THREE.Mesh(
    new THREE.PlaneGeometry(1.35, 0.62),
    new THREE.MeshBasicMaterial({
      map: runeTex,
      transparent: true,
      depthWrite: false,
    })
  );
  lidRune.rotation.x = -Math.PI / 2;
  lidRune.position.set(0, 0.17, chestD / 2);
  lid.add(lidRune);

  // Floating weapon mount inside the open chest
  const weaponMount = new THREE.Group();
  weaponMount.position.set(0, chestH + 0.18, 0);
  boxGroup.add(weaponMount);

  // Tall translucent sky-beam cylinder visible across the whole bunker
  const beamMat = new THREE.MeshBasicMaterial({
    color: 0xffe07a,
    transparent: true,
    opacity: 0.22,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
  const beam = new THREE.Mesh(
    new THREE.CylinderGeometry(0.45, 0.3, 28, 16, 1, true),
    beamMat
  );
  beam.position.set(0, 14.2, 0);
  const innerBeam = new THREE.Mesh(
    new THREE.CylinderGeometry(0.18, 0.14, 28, 12, 1, true),
    new THREE.MeshBasicMaterial({
      color: 0xfff8d6,
      transparent: true,
      opacity: 0.28,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
    })
  );
  beam.add(innerBeam);
  group.add(beam);

  const light = new THREE.PointLight(0xffcf52, index === 0 ? 14 : 0, 14, POINT_LIGHT_DECAY);
  registerVirtualLight(group, anim, light, 0, 1.3, 0.25);

  // Default: Pad #0 (Armory) active until Interactables takes over
  const active = index === 0;
  boxGroup.visible = active;
  beam.visible = active;

  parentGroup.add(group);

  staticColliders.push(
    makeRotatedAABB(def.x, def.z, 2.35, 0.95, 1.05, def.rotationY, `mystery_box_${def.id}`)
  );

  return {
    def,
    group,
    boxGroup,
    lid,
    beam,
    light,
    weaponMount,
  };
}

function buildPowerSwitch(
  def: PowerSwitchDef,
  anim: MapAnimData,
  parentGroup: THREE.Group,
  staticColliders: AABB[]
): BuiltMap['powerSwitch'] {
  const group = new THREE.Group();
  group.position.set(def.x, def.y, def.z);
  group.rotation.y = def.rotationY;

  const consoleMat = new THREE.MeshStandardMaterial({
    color: 0x3b424a,
    roughness: 0.55,
    metalness: 0.68,
  });
  const darkMetal = new THREE.MeshStandardMaterial({
    color: 0x1d2126,
    roughness: 0.5,
    metalness: 0.78,
  });
  const redHandleMat = new THREE.MeshStandardMaterial({
    color: 0xcc2424,
    roughness: 0.35,
    metalness: 0.25,
  });

  // Pedestal base descending from def.y to floor (Y = 0)
  const pedH = def.y - 0.35;
  const pedestal = new THREE.Mesh(
    new THREE.BoxGeometry(0.92, pedH, 0.54),
    consoleMat
  );
  pedestal.position.set(0, -def.y + pedH / 2, -0.04);
  group.add(pedestal);

  // Main industrial breaker cabinet
  const box = new THREE.Mesh(new THREE.BoxGeometry(0.84, 0.96, 0.44), consoleMat);
  box.position.set(0, 0.12, 0);
  box.castShadow = true;
  group.add(box);

  // Recessed faceplate
  const face = new THREE.Mesh(new THREE.BoxGeometry(0.68, 0.78, 0.04), darkMetal);
  face.position.set(0, 0.12, 0.22);
  group.add(face);

  // Overhead power conduits rising to ceiling
  const conduitH = CEILING_Y - (def.y + 0.55);
  for (const cx of [-0.22, 0.22]) {
    const pipe = new THREE.Mesh(
      new THREE.CylinderGeometry(0.055, 0.055, conduitH, 10),
      darkMetal
    );
    pipe.position.set(cx, 0.55 + conduitH / 2, -0.06);
    group.add(pipe);
  }

  // Articulated power lever (starts UP at -0.65 rad, flips DOWN to +0.65 rad when powerOn)
  const lever = new THREE.Group();
  lever.position.set(0, 0.06, 0.24);
  lever.rotation.x = -0.65;
  group.add(lever);

  for (const lx of [-0.14, 0.14]) {
    const arm = new THREE.Mesh(new THREE.BoxGeometry(0.045, 0.045, 0.34), darkMetal);
    arm.position.set(lx, 0, 0.16);
    lever.add(arm);
  }
  const grip = new THREE.Mesh(
    new THREE.CylinderGeometry(0.042, 0.042, 0.38, 12),
    redHandleMat
  );
  grip.rotation.z = Math.PI / 2;
  grip.position.set(0, 0, 0.33);
  lever.add(grip);

  // Status beacon bulb (flashing red -> steady green on activation)
  const beaconMat = new THREE.MeshStandardMaterial({
    color: 0xff2a20,
    emissive: 0xff2a20,
    emissiveIntensity: 1.4,
    roughness: 0.2,
  });
  anim.powerBeaconMat = beaconMat;

  const beacon = new THREE.Mesh(new THREE.SphereGeometry(0.095, 12, 10), beaconMat);
  beacon.position.set(0, 0.72, 0.05);
  group.add(beacon);

  // Overhead stenciled "MAIN POWER" sign
  const signTex = createSignTexture('MAIN POWER', '#1c2024', '#ffcb38');
  const sign = new THREE.Mesh(
    new THREE.PlaneGeometry(1.45, 0.42),
    new THREE.MeshStandardMaterial({
      map: signTex,
      emissive: 0xffffff,
      emissiveMap: signTex,
      emissiveIntensity: 0.42,
      roughness: 0.5,
    })
  );
  sign.position.set(0, 1.15, 0.16);
  group.add(sign);

  const light = new THREE.PointLight(0xff3022, 12, 12, POINT_LIGHT_DECAY);
  registerVirtualLight(group, anim, light, 0, 0.85, 0.65);

  parentGroup.add(group);

  staticColliders.push(
    makeRotatedAABB(def.x, def.z, 1.0, 2.2, 0.65, def.rotationY, 'power_switch')
  );

  return { group, lever, light };
}

function buildPackAPunch(
  def: PackAPunchDef,
  papCamoTex: THREE.CanvasTexture,
  anim: MapAnimData,
  parentGroup: THREE.Group,
  staticColliders: AABB[]
): BuiltMap['packAPunch'] {
  const group = new THREE.Group();
  group.position.set(def.x, 0, def.z);
  group.rotation.y = def.rotationY;

  const darkSteel = new THREE.MeshStandardMaterial({
    color: 0x222831,
    roughness: 0.42,
    metalness: 0.78,
  });
  const brassMat = new THREE.MeshStandardMaterial({
    color: 0xc29342,
    roughness: 0.34,
    metalness: 0.85,
  });
  const glowMat = new THREE.MeshStandardMaterial({
    map: papCamoTex,
    emissive: 0x2de8ff,
    emissiveMap: papCamoTex,
    emissiveIntensity: 0.18,
    roughness: 0.25,
    metalness: 0.55,
  });

  // Monumental base plinth
  const base = new THREE.Mesh(new THREE.BoxGeometry(2.24, 0.24, 1.24), darkSteel);
  base.position.y = 0.12;
  group.add(base);

  // Main machine chassis
  const body = new THREE.Mesh(new THREE.BoxGeometry(2.04, 1.9, 1.06), darkSteel);
  body.position.y = 1.19;
  body.castShadow = true;
  body.receiveShadow = true;
  group.add(body);

  // Glowing Pack-a-Punch etched circuit side & front accent panels
  const frontPanel = new THREE.Mesh(new THREE.BoxGeometry(1.72, 0.62, 0.06), glowMat);
  frontPanel.position.set(0, 0.62, 0.53);
  group.add(frontPanel);

  // Brass architectural frame rails
  for (const sx of [-0.98, 0.98]) {
    const rail = new THREE.Mesh(new THREE.BoxGeometry(0.12, 2.0, 0.14), brassMat);
    rail.position.set(sx, 1.2, 0.5);
    group.add(rail);
  }

  // Twin vertical glowing plasma glass cylinders on shoulders
  const tubeMat = new THREE.MeshStandardMaterial({
    color: 0x1e88b8,
    emissive: 0x38ecff,
    emissiveIntensity: 0.2,
    roughness: 0.15,
    metalness: 0.2,
  });
  anim.papTubeMat = tubeMat;
  for (const sx of [-0.82, 0.82]) {
    const tube = new THREE.Mesh(
      new THREE.CylinderGeometry(0.11, 0.11, 1.4, 12),
      tubeMat
    );
    tube.position.set(sx, 1.48, 0.48);
    group.add(tube);

    const capTop = new THREE.Mesh(
      new THREE.CylinderGeometry(0.14, 0.14, 0.1, 12),
      brassMat
    );
    capTop.position.set(sx, 2.2, 0.48);
    group.add(capTop);
  }

  // Weapon intake bay & roller slot (aligned with Blender pack_a_punch.glb chute at y=0.92)
  const bayBack = new THREE.Mesh(
    new THREE.BoxGeometry(1.24, 0.44, 0.22),
    new THREE.MeshStandardMaterial({ color: 0x0b0f14, roughness: 0.8 })
  );
  bayBack.position.set(0, 0.92, 0.46);
  group.add(bayBack);

  const bayTrim = new THREE.Mesh(new THREE.BoxGeometry(1.32, 0.07, 0.14), brassMat);
  bayTrim.position.set(0, 0.7, 0.55);
  group.add(bayTrim);

  const slotStrip = new THREE.Mesh(new THREE.BoxGeometry(1.16, 0.06, 0.06), glowMat);
  slotStrip.position.set(0, 1.14, 0.54);
  group.add(slotStrip);

  // Slot mount where upgrading weapons slide in and re-emerge
  const slotMount = new THREE.Group();
  slotMount.position.set(0, 0.92, 0.62);
  group.add(slotMount);

  // Rotating ornamental brass cogwheels on top shoulders
  for (const sx of [-0.62, 0.62]) {
    const gearGroup = new THREE.Group();
    gearGroup.position.set(sx, 2.34, 0.12);
    const wheel = new THREE.Mesh(
      new THREE.CylinderGeometry(0.28, 0.28, 0.08, 12),
      brassMat
    );
    wheel.rotation.x = Math.PI / 2;
    gearGroup.add(wheel);
    for (let t = 0; t < 8; t++) {
      const ang = (t * Math.PI * 2) / 8;
      const tooth = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.14, 0.09), brassMat);
      tooth.position.set(Math.cos(ang) * 0.3, Math.sin(ang) * 0.3, 0);
      tooth.rotation.z = ang;
      gearGroup.add(tooth);
    }
    group.add(gearGroup);
    anim.papGears.push(gearGroup);
  }

  // Ornate illuminated Pack-a-Punch marquee crown
  const signTex = createPerkSignTexture(
    'PACK-A-PUNCH',
    `UPGRADE WEAPON // ${def.cost}`,
    '#0e2240',
    '#4af2ff'
  );
  const marqueeMat = new THREE.MeshStandardMaterial({
    map: signTex,
    emissive: 0xffffff,
    emissiveMap: signTex,
    emissiveIntensity: 0.22,
    roughness: 0.25,
  });
  const marqueeBox = new THREE.Mesh(new THREE.BoxGeometry(1.88, 0.56, 0.32), darkSteel);
  marqueeBox.position.set(0, 2.48, 0.36);
  group.add(marqueeBox);

  const marqueeFace = new THREE.Mesh(new THREE.PlaneGeometry(1.76, 0.48), marqueeMat);
  marqueeFace.position.set(0, 2.48, 0.53);
  group.add(marqueeFace);

  const light = new THREE.PointLight(0x3ce8ff, 2.5, 16, POINT_LIGHT_DECAY);
  registerVirtualLight(group, anim, light, 0, 1.9, 1.15);

  parentGroup.add(group);

  staticColliders.push(
    makeRotatedAABB(def.x, def.z, 2.24, 2.8, 1.24, def.rotationY, 'pack_a_punch')
  );

  return { group, light, slotMount, glowMat };
}

function buildWallBuy(def: WallBuyDef, parentGroup: THREE.Group): THREE.Group {
  const group = new THREE.Group();
  group.position.set(def.x, def.y, def.z);
  group.rotation.y = Math.atan2(def.normalX, def.normalZ);

  const displayName = WEAPON_DISPLAY_NAMES[def.weaponId] ?? def.weaponId.toUpperCase();
  const chalkTex = createWallChalkTexture(displayName, def.cost);

  const chalkMat = new THREE.MeshBasicMaterial({
    map: chalkTex,
    transparent: true,
    depthWrite: false,
    polygonOffset: true,
    polygonOffsetFactor: -1,
  });
  const chalkPlane = new THREE.Mesh(new THREE.PlaneGeometry(1.65, 0.82), chalkMat);
  chalkPlane.position.z = 0.015;
  group.add(chalkPlane);

  // Subtle soft chalk glow halo behind the decal (no extra PointLight cost)
  const haloMat = new THREE.MeshBasicMaterial({
    map: chalkTex,
    color: 0x8beeff,
    transparent: true,
    opacity: 0.24,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const haloPlane = new THREE.Mesh(new THREE.PlaneGeometry(1.72, 0.88), haloMat);
  haloPlane.position.z = 0.008;
  group.add(haloPlane);

  parentGroup.add(group);
  return group;
}

function addWallSign(
  parentGroup: THREE.Group,
  text: string,
  bgHex: string,
  fgHex: string,
  x: number,
  y: number,
  z: number,
  rotY: number,
  w = 2.6,
  h = 0.7
): void {
  const tex = createSignTexture(text, bgHex, fgHex);
  const mat = new THREE.MeshLambertMaterial({
    map: tex,
    emissive: 0xffffff,
    emissiveMap: tex,
    emissiveIntensity: 0.38,
  });
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(w, h), mat);
  mesh.position.set(x, y, z);
  mesh.rotation.y = rotY;
  parentGroup.add(mesh);
}

export function buildMap(scene: THREE.Scene, mapDef: MapDefinition): BuiltMap {
  const textures = createTextureLibrary();
  const softFogTex = createSoftFogTexture();
  const runeTex = createRuneTexture();

  const group = new THREE.Group();
  group.name = 'DeadSectorMap';
  scene.add(group);

  // Atmospheric night-bunker fog & sky background (readable, never pitch black!)
  scene.background = new THREE.Color(0x0b121d);
  scene.fog = new THREE.FogExp2(0x0c1420, 0.021);

  const pooledLights: THREE.PointLight[] = [];
  for (let i = 0; i < POOLED_LIGHT_COUNT; i++) {
    const pl = new THREE.PointLight(0xffffff, 0, 22, POINT_LIGHT_DECAY);
    pl.position.set(0, 2, 12);
    group.add(pl);
    pooledLights.push(pl);
  }

  const anim: MapAnimData = {
    scene,
    flames: [],
    embers: [],
    fluorescentMats: [],
    emergencyMats: [],
    perkBeaconMats: [],
    teslaRings: [],
    teslaCoreMat: null,
    papGears: [],
    papTubeMat: null,
    powerBeaconMat: null,
    moonMat: null,
    moonHaloMat: null,
    bayFogMats: [],
    virtualLights: [],
    pooledLights,
    hellhoundBlend: 0,
    powerBlend: 0,
  };
  group.userData.anim = anim;
  group.userData.virtualLights = anim.virtualLights;
  group.userData.pooledLights = anim.pooledLights;
  group.userData.proceduralTextures = {
    concrete: textures.concrete,
    brick: textures.brick,
    floor: textures.floor,
    ceiling: textures.ceiling,
    metal: textures.metal,
    wood: textures.wood,
    crate: textures.crate,
    sandbag: textures.sandbag,
  };

  // Fast MeshLambertMaterial palette for screen-filling static bunker architecture
  const materials: Record<WallDef['material'], THREE.MeshLambertMaterial> = {
    concrete: new THREE.MeshLambertMaterial({
      map: textures.concrete,
    }),
    brick: new THREE.MeshLambertMaterial({
      map: textures.brick,
    }),
    metal: new THREE.MeshLambertMaterial({
      map: textures.metal,
    }),
    wood: new THREE.MeshLambertMaterial({
      map: textures.wood,
    }),
    pillar: new THREE.MeshLambertMaterial({
      map: textures.concrete,
      color: 0xa4acb2,
    }),
    trim: new THREE.MeshLambertMaterial({
      map: textures.metal,
      color: 0x6c7580,
    }),
    crate: new THREE.MeshLambertMaterial({
      map: textures.crate,
    }),
    sandbag: new THREE.MeshLambertMaterial({
      map: textures.sandbag,
    }),
  };

  const floorMat = new THREE.MeshLambertMaterial({
    map: textures.floor,
  });
  const ceilingMat = new THREE.MeshLambertMaterial({
    map: textures.ceiling,
  });
  const girderMat = new THREE.MeshLambertMaterial({
    color: 0x2b323a,
  });

  // =========================================================================
  // 1. GLOBAL LIGHTING (Hemisphere ambient + Directional Moonlight)
  // =========================================================================
  const hemiLight = new THREE.HemisphereLight(0x6382b0, 0x2e2822, 0.92);
  hemiLight.position.set(0, 24, 0);
  group.add(hemiLight);

  const skyMoonLight = new THREE.DirectionalLight(0x8db8f8, 1.08);
  skyMoonLight.position.set(-14, 34, 16);
  skyMoonLight.target.position.set(0, 0, 12);
  group.add(skyMoonLight);
  group.add(skyMoonLight.target);

  // =========================================================================
  // 2. FLOORS & CEILINGS (with Courtyard Shattered Skylight & Moon!)
  // =========================================================================
  for (const z of mapDef.zones) {
    const zw = z.maxX - z.minX + 0.6;
    const zd = z.maxZ - z.minZ + 0.6;
    const cx = (z.minX + z.maxX) / 2;
    const cz = (z.minZ + z.maxZ) / 2;

    const floor = new THREE.Mesh(makeTiledPlaneGeometry(zw, zd, 2.5), floorMat);
    floor.rotation.x = -Math.PI / 2;
    floor.position.set(cx, 0, cz);
    floor.receiveShadow = true;
    group.add(floor);

    if (z.id !== 'courtyard') {
      // Solid concrete bunker ceiling for interior wings
      const ceil = new THREE.Mesh(makeTiledPlaneGeometry(zw, zd, 2.8), ceilingMat);
      ceil.rotation.x = Math.PI / 2;
      ceil.position.set(cx, CEILING_Y, cz);
      group.add(ceil);
    }
  }

  // Courtyard perimeter ceiling ring leaving a dramatic 12m x 12m open skylight (X[-6,6], Z[6,18])
  const skylightBands: Array<[number, number, number, number]> = [
    [0, 3.85, 24.6, 4.3], // North band Z: [1.7, 6.0]
    [0, 20.15, 24.6, 4.3], // South band Z: [18.0, 22.3]
    [-9.15, 12.0, 6.3, 12.0], // West band X: [-12.3, -6.0]
    [9.15, 12.0, 6.3, 12.0], // East band X: [6.0, 12.3]
  ];
  for (const [bx, bz, bw, bd] of skylightBands) {
    const slab = new THREE.Mesh(makeTiledPlaneGeometry(bw, bd, 2.8), ceilingMat);
    slab.rotation.x = Math.PI / 2;
    slab.position.set(bx, CEILING_Y, bz);
    group.add(slab);
  }

  // Broken twisted steel rebar girders & shattered concrete rim across Courtyard Skylight
  const skylightBeams: Array<[number, number, number, number, number, number]> = [
    [-2.5, 4.66, 9.2, 12.4, 0.22, 0.22],
    [1.8, 4.66, 14.8, 12.4, 0.22, 0.22],
    [-4.8, 4.62, 11.4, 0.22, 0.24, 12.2],
    [4.4, 4.62, 12.5, 0.22, 0.24, 12.2],
  ];
  for (let i = 0; i < skylightBeams.length; i++) {
    const [bx, by, bz, bw, bh, bd] = skylightBeams[i];
    const girder = new THREE.Mesh(new THREE.BoxGeometry(bw, bh, bd), girderMat);
    girder.position.set(bx, by, bz);
    if (i === 0) girder.rotation.z = 0.05;
    if (i === 1) girder.rotation.z = -0.06;
    group.add(girder);
  }

  // Upper ruined bunker parapet wall around the skylight roofline (adds dramatic silhouette!)
  const parapetH = 2.0;
  const parapetY = CEILING_Y + parapetH / 2;
  for (const [px, pz, pw, pd] of [
    [0, 5.85, 12.6, 0.35],
    [0, 18.15, 12.6, 0.35],
    [-6.15, 12.0, 0.35, 12.6],
    [6.15, 12.0, 0.35, 12.6],
  ]) {
    const para = new THREE.Mesh(
      makeTiledBoxGeometry(pw, parapetH, pd, 2.4),
      materials.concrete
    );
    para.position.set(px, parapetY, pz);
    group.add(para);
  }

  // Eerie Full Moon & Halo visible above Courtyard Skylight
  const moonMat = new THREE.MeshBasicMaterial({ color: 0xd6e8ff, fog: false });
  const moonHaloMat = new THREE.MeshBasicMaterial({
    map: softFogTex,
    color: 0x6ea6ff,
    transparent: true,
    opacity: 0.42,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    fog: false,
  });
  anim.moonMat = moonMat;
  anim.moonHaloMat = moonHaloMat;

  const moon = new THREE.Mesh(new THREE.CircleGeometry(2.8, 24), moonMat);
  moon.position.set(-4.5, 29, 4.5);
  moon.lookAt(0, 1.65, 12);
  group.add(moon);

  const moonHalo = new THREE.Mesh(new THREE.PlaneGeometry(14, 14), moonHaloMat);
  moonHalo.position.set(-4.5, 28.8, 4.5);
  moonHalo.lookAt(0, 1.65, 12);
  group.add(moonHalo);

  // Exposed structural I-beam ceiling rafters in Armory, Corridor & Generator Hall
  for (const rz of [-6, 0, 6, 12]) {
    const beamW = new THREE.Mesh(new THREE.BoxGeometry(13.4, 0.24, 0.28), girderMat);
    beamW.position.set(-19, CEILING_Y - 0.14, rz);
    group.add(beamW);

    const beamE = new THREE.Mesh(new THREE.BoxGeometry(13.4, 0.24, 0.28), girderMat);
    beamE.position.set(19, CEILING_Y - 0.14, rz);
    group.add(beamE);
  }
  for (const rz of [-20, -14, -6, -1]) {
    const beamG = new THREE.Mesh(new THREE.BoxGeometry(23.4, 0.28, 0.32), girderMat);
    beamG.position.set(0, CEILING_Y - 0.16, rz);
    group.add(beamG);
  }

  // Heavy braided overhead industrial conduit pipes linking Power Switch -> Tesla Core -> PaP
  const addOverheadPipe = (
    x1: number,
    z1: number,
    x2: number,
    z2: number,
    y = CEILING_Y - 0.34,
    radius = 0.08
  ) => {
    const dx = x2 - x1;
    const dz = z2 - z1;
    const len = Math.hypot(dx, dz);
    const pipe = new THREE.Mesh(
      new THREE.CylinderGeometry(radius, radius, len, 8),
      girderMat
    );
    pipe.position.set((x1 + x2) / 2, y, (z1 + z2) / 2);
    pipe.rotation.z = Math.PI / 2;
    pipe.rotation.y = -Math.atan2(dz, dx);
    group.add(pipe);
  };
  addOverheadPipe(6.5, -23.4, 0.0, -10.0, CEILING_Y - 0.32, 0.09);
  addOverheadPipe(0.0, -10.0, 0.0, -22.85, CEILING_Y - 0.32, 0.1);
  addOverheadPipe(-19.0, -9.2, -19.0, 17.0, CEILING_Y - 0.36, 0.07);
  addOverheadPipe(19.0, -9.2, 19.0, 17.0, CEILING_Y - 0.36, 0.07);

  // =========================================================================
  // 3. WALLS, PILLARS, COVER, & STATIC COLLIDERS
  // =========================================================================
  const staticColliders: AABB[] = [];

  for (const wall of mapDef.walls) {
    if (wall.id === 'gen_tesla_core') {
      const tesla = buildTeslaCore(wall, materials.metal, materials.concrete, anim);
      tesla.name = 'ProceduralTeslaCore';
      group.add(tesla);
    } else {
      const tileSz =
        wall.material === 'crate' || wall.material === 'sandbag' ? 1.2 : 2.4;
      const mesh = new THREE.Mesh(
        makeTiledBoxGeometry(wall.w, wall.h, wall.d, tileSz),
        materials[wall.material]
      );
      mesh.position.set(wall.x, wall.y, wall.z);
      mesh.castShadow = wall.h < 3.0;
      mesh.receiveShadow = true;
      group.add(mesh);

      // Decorative concrete base plinth & crown collar on tall pillars
      if (wall.material === 'pillar') {
        const baseCap = new THREE.Mesh(
          new THREE.BoxGeometry(wall.w + 0.18, 0.22, wall.d + 0.18),
          girderMat
        );
        baseCap.position.set(wall.x, 0.11, wall.z);
        group.add(baseCap);
      }
    }

    staticColliders.push({
      minX: wall.x - wall.w / 2,
      maxX: wall.x + wall.w / 2,
      minY: wall.y - wall.h / 2,
      maxY: wall.y + wall.h / 2,
      minZ: wall.z - wall.d / 2,
      maxZ: wall.z + wall.d / 2,
      tag: wall.id,
      blocksBullets: wall.blocksBullets !== false,
    });
  }

  // =========================================================================
  // 4. BUYABLE BLAST DOORS
  // =========================================================================
  const doors: DoorRuntime[] = mapDef.doors.map((d) =>
    buildDoor(d, materials.metal, group)
  );

  // =========================================================================
  // 5. BOARDABLE BARRIER WINDOWS + EXTERIOR SPAWN BAYS
  // =========================================================================
  const barriers: BarrierWindowRuntime[] = mapDef.barriers.map((b) =>
    buildBarrierWindow(
      b,
      materials.wood,
      materials.brick,
      floorMat,
      softFogTex,
      anim,
      group,
      staticColliders
    )
  );

  // =========================================================================
  // 6. PERK-A-COLA MACHINES
  // =========================================================================
  const perkMeshes: BuiltMap['perkMeshes'] = new Map();
  for (const pm of mapDef.perkMachines) {
    perkMeshes.set(pm.id, buildPerkMachine(pm, anim, group, staticColliders));
  }

  // =========================================================================
  // 7. MYSTERY BOX PADS
  // =========================================================================
  const mysteryBoxPads = mapDef.mysteryBoxPads.map((pad, idx) =>
    buildMysteryBoxPad(pad, idx, materials.wood, runeTex, anim, group, staticColliders)
  );

  // =========================================================================
  // 8. POWER SWITCH CONSOLE & PACK-A-PUNCH MACHINE
  // =========================================================================
  const powerSwitch = buildPowerSwitch(
    mapDef.powerSwitch,
    anim,
    group,
    staticColliders
  );
  const packAPunch = buildPackAPunch(
    mapDef.packAPunch,
    textures.papCamo,
    anim,
    group,
    staticColliders
  );

  // =========================================================================
  // 9. WALL-BUY CHALK DECALS
  // =========================================================================
  const wallBuyMeshes = new Map<string, THREE.Group>();
  for (const wb of mapDef.wallBuys) {
    wallBuyMeshes.set(wb.id, buildWallBuy(wb, group));
  }

  // =========================================================================
  // 10. DYNAMIC LIGHTS (VIRTUALIZED), BURNING OIL DRUMS & CEILING FIXTURES
  // =========================================================================
  const dynamicLights: BuiltMap['dynamicLights'] = [];
  for (let i = 0; i < mapDef.lights.length; i++) {
    const ld = mapDef.lights[i];
    const startIntensity = ld.mode === 'power_on' ? 0 : ld.intensity;
    const light = new THREE.PointLight(
      ld.color,
      startIntensity,
      ld.distance,
      POINT_LIGHT_DECAY
    );
    registerVirtualLight(group, anim, light, ld.x, ld.y, ld.z);

    dynamicLights.push({
      light,
      baseIntensity: ld.intensity,
      mode: ld.mode,
      phase: i * 1.37 + ld.x * 0.13,
    });

    if (ld.mode === 'fire') {
      const barrel = buildBurningBarrel(ld.x, ld.z, materials.metal, anim);
      group.add(barrel);
      staticColliders.push({
        minX: ld.x - 0.38,
        maxX: ld.x + 0.38,
        minY: 0,
        maxY: 1.05,
        minZ: ld.z - 0.38,
        maxZ: ld.z + 0.38,
        tag: `fire_barrel_${i}`,
        blocksBullets: true,
      });
    } else if (ld.mode === 'power_on' && ld.y > 3.5) {
      // Industrial hanging twin-tube fluorescent ceiling hood
      const fixture = new THREE.Group();
      fixture.position.set(ld.x, CEILING_Y - 0.18, ld.z);

      const hood = new THREE.Mesh(
        new THREE.BoxGeometry(1.7, 0.12, 0.42),
        girderMat
      );
      fixture.add(hood);

      const tubeMat = new THREE.MeshStandardMaterial({
        color: 0xdff2ff,
        emissive: 0xd8f0ff,
        emissiveIntensity: 0.08,
        roughness: 0.2,
      });
      anim.fluorescentMats.push(tubeMat);

      for (const tz of [-0.09, 0.09]) {
        const tube = new THREE.Mesh(
          new THREE.CylinderGeometry(0.032, 0.032, 1.54, 8),
          tubeMat
        );
        tube.rotation.z = Math.PI / 2;
        tube.position.set(0, -0.07, tz);
        fixture.add(tube);
      }
      group.add(fixture);
    } else if (ld.mode === 'power_off') {
      // Caged red bunker emergency strobe fixture
      const sconce = new THREE.Group();
      sconce.position.set(ld.x, CEILING_Y - 0.16, ld.z);

      const mount = new THREE.Mesh(
        new THREE.CylinderGeometry(0.18, 0.22, 0.12, 10),
        girderMat
      );
      sconce.add(mount);

      const bulbMat = new THREE.MeshStandardMaterial({
        color: 0xff3022,
        emissive: 0xff2618,
        emissiveIntensity: 1.5,
        roughness: 0.25,
      });
      anim.emergencyMats.push(bulbMat);

      const bulb = new THREE.Mesh(new THREE.SphereGeometry(0.13, 10, 8), bulbMat);
      bulb.position.y = -0.11;
      sconce.add(bulb);
      group.add(sconce);
    }
  }

  // =========================================================================
  // 11. DIRECTIONAL BUNKER SIGNAGE & ATMOSPHERIC FLOOR BLOOD DECALS
  // =========================================================================
  // Courtyard North wall heroic banner facing Spawn
  addWallSign(
    group,
    'SECTOR 04 // RESTORE POWER',
    '#1b1e22',
    '#e8b93a',
    0,
    3.15,
    2.34,
    0,
    4.6,
    0.95
  );
  // Doorway header directional signs
  addWallSign(group, '<- WEST ARMORY', '#1c2026', '#f0f4f8', -11.66, 4.05, 10, Math.PI / 2, 2.5, 0.62);
  addWallSign(group, 'EAST MESS HALL ->', '#1c2026', '#f0f4f8', 11.66, 4.05, 10, -Math.PI / 2, 2.5, 0.62);
  addWallSign(group, 'GENERATOR // POWER ->', '#221818', '#ffcf48', -12.34, 4.05, -6, -Math.PI / 2, 2.7, 0.62);
  addWallSign(group, '<- GENERATOR // POWER', '#221818', '#ffcf48', 12.34, 4.05, -6, Math.PI / 2, 2.7, 0.62);
  addWallSign(group, 'PACK-A-PUNCH CHAMBER', '#0e1d30', '#4af0ff', 0, 4.05, -23.66, 0, 3.6, 0.72);

  // Subtle floor blood splatter decals near barrier windows & battle scars
  const bloodMat = new THREE.MeshBasicMaterial({
    map: textures.bloodDecal,
    transparent: true,
    opacity: 0.78,
    depthWrite: false,
    polygonOffset: true,
    polygonOffsetFactor: -1,
  });
  const bloodSpots: Array<[number, number, number, number]> = [
    [-6.0, 20.6, 1.9, 0.4],
    [6.2, 20.4, 1.7, 2.1],
    [-10.4, 19.8, 1.5, 1.2],
    [-24.4, -2.8, 1.8, 0.8],
    [24.3, 10.9, 1.8, 2.7],
    [-10.3, -16.8, 1.6, 1.7],
    [10.2, -17.2, 1.7, 0.3],
    [-2.2, 6.2, 1.4, 1.1],
  ];
  for (const [bx, bz, bsz, brot] of bloodSpots) {
    const decal = new THREE.Mesh(new THREE.PlaneGeometry(bsz, bsz), bloodMat);
    decal.rotation.x = -Math.PI / 2;
    decal.rotation.z = brot;
    decal.position.set(bx, 0.012, bz);
    group.add(decal);
  }

  // Ensure world transforms are fresh and prime the 3 pooled lights around Spawn on Frame 0
  group.updateMatrixWorld(true);
  syncPooledLights(anim, _defaultFocusPos);

  return {
    group,
    staticColliders,
    doors,
    barriers,
    perkMeshes,
    mysteryBoxPads,
    powerSwitch,
    packAPunch,
    wallBuyMeshes,
    dynamicLights,
    textures,
    skyMoonLight,
    hemiLight,
  };
}

// Reusable scratch objects to avoid per-frame allocations in updateMapEnvironment
const _cNormalBg = new THREE.Color(0x0b121d);
const _cPowerBg = new THREE.Color(0x0f1826);
const _cHellBg = new THREE.Color(0x1e0504);

const _cNormalFog = new THREE.Color(0x0c1420);
const _cPowerFog = new THREE.Color(0x131e2d);
const _cHellFog = new THREE.Color(0x2a0806);

const _cMoonNormal = new THREE.Color(0x8db8f8);
const _cMoonHell = new THREE.Color(0xff5226);

const _cHemiSkyNormal = new THREE.Color(0x6382b0);
const _cHemiSkyPower = new THREE.Color(0x88a8c9);
const _cHemiSkyHell = new THREE.Color(0xb03a24);

const _cHemiGndNormal = new THREE.Color(0x2e2822);
const _cHemiGndPower = new THREE.Color(0x3a3734);
const _cHemiGndHell = new THREE.Color(0x33140e);

const _cBayFogNormal = new THREE.Color(0x5c84b8);
const _cBayFogHell = new THREE.Color(0xd9381e);

const _cMoonDiscNormal = new THREE.Color(0xd6e8ff);
const _cMoonDiscHell = new THREE.Color(0xff421c);

const _cTmp1 = new THREE.Color();
const _cTmp2 = new THREE.Color();
const _defaultFocusPos = new THREE.Vector3(0, 1.6, 12);
const _vLightWorld = new THREE.Vector3();

// Pre-allocated top-K scratch slots for zero-GC virtual light selection
const _topScores = new Float64Array(POOLED_LIGHT_COUNT);
const _topIndices = new Int32Array(POOLED_LIGHT_COUNT);
const _topPosX = new Float64Array(POOLED_LIGHT_COUNT);
const _topPosY = new Float64Array(POOLED_LIGHT_COUNT);
const _topPosZ = new Float64Array(POOLED_LIGHT_COUNT);

function syncPooledLights(anim: MapAnimData, focusPos: THREE.Vector3): void {
  const pool = anim.pooledLights;
  const virtuals = anim.virtualLights;
  const k = pool.length;

  for (let i = 0; i < k; i++) {
    _topScores[i] = -1;
    _topIndices[i] = -1;
  }

  const fx = focusPos.x;
  const fy = focusPos.y;
  const fz = focusPos.z;

  for (let i = 0; i < virtuals.length; i++) {
    const entry = virtuals[i];
    const intensity = entry.light.intensity;
    if (intensity <= 0.01) continue;

    entry.anchor.getWorldPosition(_vLightWorld);
    const dx = _vLightWorld.x - fx;
    const dy = _vLightWorld.y - fy;
    const dz = _vLightWorld.z - fz;
    const distSq = dx * dx + dy * dy + dz * dz;
    const score = intensity / (1 + distSq * 0.035);

    // Insert into sorted top-K slots (descending score)
    if (score <= _topScores[k - 1]) continue;
    let slot = k - 1;
    while (slot > 0 && score > _topScores[slot - 1]) {
      _topScores[slot] = _topScores[slot - 1];
      _topIndices[slot] = _topIndices[slot - 1];
      _topPosX[slot] = _topPosX[slot - 1];
      _topPosY[slot] = _topPosY[slot - 1];
      _topPosZ[slot] = _topPosZ[slot - 1];
      slot--;
    }
    _topScores[slot] = score;
    _topIndices[slot] = i;
    _topPosX[slot] = _vLightWorld.x;
    _topPosY[slot] = _vLightWorld.y;
    _topPosZ[slot] = _vLightWorld.z;
  }

  for (let s = 0; s < k; s++) {
    const pl = pool[s];
    const idx = _topIndices[s];
    if (idx >= 0) {
      const src = virtuals[idx].light;
      pl.position.set(_topPosX[s], _topPosY[s], _topPosZ[s]);
      pl.color.copy(src.color);
      pl.intensity = src.intensity;
      pl.distance = src.distance;
      pl.decay = src.decay;
    } else {
      pl.intensity = 0;
    }
  }
}

export function updateMapEnvironment(
  built: BuiltMap,
  powerOn: boolean,
  isHellhoundRound: boolean,
  time: number,
  dt: number,
  focusPos?: THREE.Vector3
): void {
  const anim = built.group.userData.anim as MapAnimData | undefined;
  const step = Math.min(1, Math.max(0, dt) * 2.5);

  if (anim) {
    const targetPower = powerOn ? 1 : 0;
    const targetHell = isHellhoundRound ? 1 : 0;
    anim.powerBlend += (targetPower - anim.powerBlend) * step;
    anim.hellhoundBlend += (targetHell - anim.hellhoundBlend) * step;

    const p = anim.powerBlend;
    const h = anim.hellhoundBlend;

    // 1. Scene background & Fog smooth transition (normal -> powered -> hellhound crimson)
    _cTmp1.copy(_cNormalBg).lerp(_cPowerBg, p).lerp(_cHellBg, h);
    if (anim.scene.background instanceof THREE.Color) {
      anim.scene.background.copy(_cTmp1);
    }

    if (anim.scene.fog instanceof THREE.FogExp2) {
      _cTmp2.copy(_cNormalFog).lerp(_cPowerFog, p).lerp(_cHellFog, h);
      anim.scene.fog.color.copy(_cTmp2);
      const baseDensity = 0.021 - p * 0.004;
      anim.scene.fog.density = baseDensity + h * 0.014;
    }

    // 2. Hemisphere & Moonlight atmosphere (compensates cleanly for 3-light pool!)
    built.hemiLight.color
      .copy(_cHemiSkyNormal)
      .lerp(_cHemiSkyPower, p)
      .lerp(_cHemiSkyHell, h);
    built.hemiLight.groundColor
      .copy(_cHemiGndNormal)
      .lerp(_cHemiGndPower, p)
      .lerp(_cHemiGndHell, h);
    built.hemiLight.intensity = 0.92 + p * 0.48 - h * 0.1;

    const stormPulse =
      h > 0.1
        ? 0.85 + Math.pow(Math.max(0, Math.sin(time * 3.7) * Math.sin(time * 9.3)), 4) * 0.9
        : 1.0;
    built.skyMoonLight.color.copy(_cMoonNormal).lerp(_cMoonHell, h);
    built.skyMoonLight.intensity = (1.08 + p * 0.22) * stormPulse;

    // 3. Skylight Moon & Exterior Bay Mist tint
    if (anim.moonMat) {
      anim.moonMat.color.copy(_cMoonDiscNormal).lerp(_cMoonDiscHell, h);
    }
    if (anim.moonHaloMat) {
      anim.moonHaloMat.color.copy(_cMoonNormal).lerp(_cMoonHell, h);
      anim.moonHaloMat.opacity = 0.4 + h * 0.25;
    }
    for (const fm of anim.bayFogMats) {
      fm.color.copy(_cBayFogNormal).lerp(_cBayFogHell, h);
    }

    // 4. Burning oil barrel flames & rising embers
    for (const fl of anim.flames) {
      const flick =
        0.82 +
        Math.sin(time * 11.5 + fl.phase) * 0.16 +
        Math.sin(time * 23.1 + fl.phase * 1.9) * 0.1;
      fl.mesh.scale.set(
        0.92 + Math.sin(time * 9 + fl.phase) * 0.12,
        fl.baseScaleY * flick,
        0.92 + Math.cos(time * 8.5 + fl.phase) * 0.12
      );
      fl.mesh.rotation.y = time * 1.4 + fl.phase;
    }
    for (const em of anim.embers) {
      const cycle = (time * 0.65 + em.phase) % 1;
      em.mesh.position.y = 1.0 + cycle * 1.45;
      em.mesh.position.x = em.baseX + Math.sin(time * 3.2 + em.phase * 4) * 0.14;
      em.mesh.position.z = em.baseZ + Math.cos(time * 2.8 + em.phase * 3) * 0.14;
      const sc = Math.max(0.01, (1 - cycle) * 1.1);
      em.mesh.scale.setScalar(sc);
    }

    // 5. Ceiling Fluorescent Tubes & Emergency Red Strobes
    for (const mat of anim.fluorescentMats) {
      mat.emissiveIntensity = 0.06 + p * 1.55;
    }
    const emergencyPulse = 0.55 + 0.45 * Math.sin(time * 3.4);
    for (const mat of anim.emergencyMats) {
      mat.emissiveIntensity = (1 - p) * (0.9 + emergencyPulse * 0.8);
    }

    // 6. Central Tesla Turbine Reactor Coils & Plasma Pulse
    const spinSpeed = 0.35 + p * 2.8;
    for (let i = 0; i < anim.teslaRings.length; i++) {
      anim.teslaRings[i].rotation.y += dt * spinSpeed * (i % 2 === 0 ? 1 : -1.25);
    }
    if (anim.teslaCoreMat) {
      const hum = 0.85 + 0.15 * Math.sin(time * 7.5);
      anim.teslaCoreMat.emissiveIntensity = (0.18 + p * 1.85) * hum;
    }

    // 7. Pack-a-Punch Gears & Plasma Tubes
    const papSpin = 0.15 + p * 1.9;
    for (let i = 0; i < anim.papGears.length; i++) {
      anim.papGears[i].rotation.z += dt * papSpin * (i === 0 ? 1 : -1);
    }
    if (anim.papTubeMat) {
      anim.papTubeMat.emissiveIntensity =
        (0.15 + p * 1.5) * (0.88 + 0.12 * Math.sin(time * 5.2));
    }

    // 8. Power Switch Lever & Status Beacon
    const targetLeverX = powerOn ? 0.65 : -0.65;
    built.powerSwitch.lever.rotation.x +=
      (targetLeverX - built.powerSwitch.lever.rotation.x) * Math.min(1, dt * 8);

    if (anim.powerBeaconMat) {
      if (powerOn) {
        anim.powerBeaconMat.color.setHex(0x28ff6e);
        anim.powerBeaconMat.emissive.setHex(0x28ff6e);
        anim.powerBeaconMat.emissiveIntensity = 1.6;
        built.powerSwitch.light.color.setHex(0x28ff6e);
        built.powerSwitch.light.intensity = 14;
      } else {
        const blink = 0.45 + 0.55 * Math.sin(time * 4.5);
        anim.powerBeaconMat.color.setHex(0xff2a20);
        anim.powerBeaconMat.emissive.setHex(0xff2a20);
        anim.powerBeaconMat.emissiveIntensity = 0.7 + blink * 1.2;
        built.powerSwitch.light.color.setHex(0xff2a20);
        built.powerSwitch.light.intensity = 6 + blink * 9;
      }
    }
  }

  // 9. Dynamic Zone Lights (fire flicker, emergency strobe, power-on fluorescents)
  const pFactor = anim ? anim.powerBlend : powerOn ? 1 : 0;
  for (const dl of built.dynamicLights) {
    if (dl.mode === 'fire') {
      const flick =
        0.84 +
        Math.sin(time * 10.7 + dl.phase) * 0.12 +
        Math.sin(time * 21.3 + dl.phase * 1.7) * 0.08;
      dl.light.intensity = dl.baseIntensity * flick;
    } else if (dl.mode === 'power_off') {
      const pulse = 0.65 + 0.35 * Math.sin(time * 3.1 + dl.phase);
      dl.light.intensity = dl.baseIntensity * pulse * (1 - pFactor * 0.92);
    } else if (dl.mode === 'power_on') {
      dl.light.intensity = dl.baseIntensity * pFactor;
    } else {
      // 'always'
      dl.light.intensity = dl.baseIntensity * (isHellhoundRound ? 0.75 : 1.0);
    }
  }

  // 10. Perk-a-Cola Machines Illumination
  for (const [perkId, entry] of built.perkMeshes.entries()) {
    const spec = PERK_VISUALS[perkId];
    if (!spec.requiresPower) {
      // Quick Revive stays warmly lit even before power, brightening further after power
      const hum = 0.94 + 0.06 * Math.sin(time * 4.0);
      entry.light.intensity = (9.5 + pFactor * 6.5) * hum;
      entry.screenMat.emissiveIntensity = 0.30 + pFactor * 0.22;
    } else {
      entry.light.intensity = 0.6 + pFactor * 15.5;
      entry.screenMat.emissiveIntensity = 0.08 + pFactor * 0.44;
    }
  }
  if (anim) {
    for (const pb of anim.perkBeaconMats) {
      const spec = PERK_VISUALS[pb.perkId];
      if (!spec.requiresPower) {
        pb.mat.emissiveIntensity = 0.75 + pFactor * 0.85;
      } else {
        pb.mat.emissiveIntensity = 0.12 + pFactor * 1.45;
      }
    }
  }

  // 11. Pack-a-Punch Main Glow
  const papPulse = 0.9 + 0.1 * Math.sin(time * 4.6);
  built.packAPunch.glowMat.emissiveIntensity = (0.18 + pFactor * 1.15) * papPulse;
  built.packAPunch.light.color.setHex(0x3ce8ff);
  built.packAPunch.light.intensity = (2.2 + pFactor * 22.0) * papPulse;

  // 12. Subtle Mystery Box Sky-Beam Rotation
  for (const pad of built.mysteryBoxPads) {
    if (pad.beam.visible) {
      pad.beam.rotation.y = time * 0.45;
    }
  }

  // 13. Sync top-3 highest-contribution virtual lights into the 3 real pooled PointLights
  if (anim) {
    syncPooledLights(anim, focusPos ?? _defaultFocusPos);
  }
}

const PERK_ENAMEL_TINTS: Record<PerkId, number> = {
  quick_revive: 0x2284c7, // cerulean
  juggernog: 0xb52028, // crimson
  speed_cola: 0x1d8a47, // emerald
  double_tap: 0xc97616, // amber
  stamin_up: 0xb8961c, // gold/olive
};

/**
 * Hot-swaps procedural surface textures for Nano Banana PBR textures and upgrades
 * hero props (Perk machines, Mystery Box pads, Pack-a-Punch, Tesla Core) with
 * real Blender 4.0.2 `.glb` models once loaded. Safe to omit in headless tests.
 */
export function applyLoadedAssets(built: BuiltMap, assets: LoadedAssets): void {
  const anim = built.group.userData.anim as MapAnimData | undefined;
  const procTex = built.group.userData.proceduralTextures as
    | Record<
        'concrete' | 'brick' | 'floor' | 'ceiling' | 'metal' | 'wood' | 'crate' | 'sandbag',
        THREE.Texture
      >
    | undefined;

  // -------------------------------------------------------------------------
  // 1. Upgrade bunker PBR surface textures (preserving UV repeats & custom signs!)
  // -------------------------------------------------------------------------
  if (procTex) {
    const texMap = new Map<
      THREE.Texture,
      { replacement: THREE.Texture; colorTint?: number }
    >();
    if (assets.textures.concrete) {
      texMap.set(procTex.concrete, { replacement: assets.textures.concrete });
      texMap.set(procTex.ceiling, {
        replacement: assets.textures.concrete,
        colorTint: 0x767c85,
      });
    }
    if (assets.textures.brick) {
      texMap.set(procTex.brick, { replacement: assets.textures.brick });
    }
    if (assets.textures.floor) {
      texMap.set(procTex.floor, { replacement: assets.textures.floor });
    }
    if (assets.textures.metal) {
      texMap.set(procTex.metal, { replacement: assets.textures.metal });
    }
    if (assets.textures.wood) {
      texMap.set(procTex.wood, { replacement: assets.textures.wood });
    }
    if (assets.textures.crate) {
      texMap.set(procTex.crate, { replacement: assets.textures.crate });
    }
    if (assets.textures.sandbag) {
      texMap.set(procTex.sandbag, { replacement: assets.textures.sandbag });
    }

    const upgradedMats = new Set<THREE.Material>();
    built.group.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (!mesh.isMesh || !mesh.material) return;
      const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      for (const m of mats) {
        if (upgradedMats.has(m)) continue;
        if (
          !(
            m instanceof THREE.MeshStandardMaterial ||
            m instanceof THREE.MeshLambertMaterial
          ) ||
          !m.map
        ) {
          continue;
        }
        const swap = texMap.get(m.map);
        if (!swap) continue;
        upgradedMats.add(m);

        const oldMap = m.map;
        const nextTex = swap.replacement.clone();
        nextTex.wrapS = oldMap.wrapS;
        nextTex.wrapT = oldMap.wrapT;
        nextTex.repeat.copy(oldMap.repeat);
        nextTex.offset.copy(oldMap.offset);
        nextTex.center.copy(oldMap.center);
        nextTex.rotation = oldMap.rotation;
        nextTex.colorSpace = THREE.SRGBColorSpace;
        nextTex.anisotropy = 4;
        nextTex.needsUpdate = true;

        m.map = nextTex;
        if (swap.colorTint !== undefined) {
          m.color.setHex(swap.colorTint);
        }
        m.needsUpdate = true;
      }
    });
  }

  // Keep built.textures.papCamo updated if Nano Banana PaP camo loaded
  if (assets.textures.papCamo) {
    const papTex = assets.textures.papCamo.clone();
    papTex.wrapS = THREE.RepeatWrapping;
    papTex.wrapT = THREE.RepeatWrapping;
    papTex.colorSpace = THREE.SRGBColorSpace;
    papTex.anisotropy = 4;
    papTex.needsUpdate = true;
    (built.textures as unknown as Record<string, THREE.Texture>).papCamo = papTex;
  }

  // -------------------------------------------------------------------------
  // 2. Swap 5 Perk-a-Cola Machines -> perk_machine.glb + Nano Banana posters
  // -------------------------------------------------------------------------
  if (assets.props.perk_machine) {
    if (anim) anim.perkBeaconMats = [];
    for (const [perkId, entry] of built.perkMeshes.entries()) {
      const spec = PERK_VISUALS[perkId];
      const enamelHex = PERK_ENAMEL_TINTS[perkId] ?? spec.bodyHex;

      // Remove procedural cabinet meshes while preserving entry.light & virtual light anchor
      for (let i = entry.group.children.length - 1; i >= 0; i--) {
        const child = entry.group.children[i];
        if (child !== entry.light && child.name !== VIRTUAL_LIGHT_ANCHOR_NAME) {
          entry.group.remove(child);
        }
      }

      const clone = cloneModelWithUniqueMaterials(assets.props.perk_machine);
      clone.name = `PerkModel_${perkId}`;
      entry.group.add(clone);

      let posterMat: THREE.MeshStandardMaterial | null = null;
      const rawPoster = assets.textures.perks[perkId];
      if (rawPoster) {
        const posterTex = rawPoster.clone();
        posterTex.flipY = false; // glTF 0..1 planar UVs on MarqueePanel
        posterTex.colorSpace = THREE.SRGBColorSpace;
        posterTex.anisotropy = 4;
        posterTex.needsUpdate = true;
        posterMat = new THREE.MeshStandardMaterial({
          map: posterTex,
          emissive: new THREE.Color(0xffffff),
          emissiveMap: posterTex,
          emissiveIntensity: spec.requiresPower ? 0.15 : 0.68,
          roughness: 0.25,
          metalness: 0.06,
        });
      }

      clone.traverse((obj) => {
        const mesh = obj as THREE.Mesh;
        if (!mesh.isMesh) return;
        mesh.castShadow = true;
        mesh.receiveShadow = true;

        const isMarquee =
          mesh.name === 'MarqueePanel' ||
          mesh.parent?.name === 'MarqueePanel' ||
          (!Array.isArray(mesh.material) &&
            mesh.material?.name === 'Mat_PerkMarquee');

        if (isMarquee && posterMat) {
          mesh.material = posterMat;
          entry.screenMat = posterMat;
          return;
        }

        const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
        for (const m of mats) {
          if (!(m instanceof THREE.MeshStandardMaterial)) continue;
          if (m.name === 'Mat_PerkBody') {
            m.color.setHex(enamelHex);
            m.needsUpdate = true;
          } else if (m.name === 'Mat_PerkBeaconGlow') {
            m.color.setHex(spec.glowHex);
            m.emissive.setHex(spec.glowHex);
            m.emissiveIntensity = spec.requiresPower ? 0.15 : 0.85;
            m.needsUpdate = true;
            if (anim) {
              anim.perkBeaconMats.push({ perkId, mat: m });
            }
          } else if (isMarquee && !posterMat) {
            entry.screenMat = m;
          }
        }
      });
    }
  }

  // -------------------------------------------------------------------------
  // 3. Swap 3 Mystery Box Pads -> mystery_box.glb + real hinged Lid node
  // -------------------------------------------------------------------------
  if (assets.props.mystery_box) {
    for (const pad of built.mysteryBoxPads) {
      const prevLidRotX = pad.lid.rotation.x;

      // Remove procedural chest meshes while keeping weaponMount (beam & light live on pad.group)
      for (let i = pad.boxGroup.children.length - 1; i >= 0; i--) {
        const child = pad.boxGroup.children[i];
        if (child !== pad.weaponMount) {
          pad.boxGroup.remove(child);
        }
      }

      const clone = cloneModelWithUniqueMaterials(assets.props.mystery_box);
      clone.name = `MysteryBoxModel_${pad.def.id}`;
      // 1.1x matches the 2.4m iron floor pad & Interactables weaponMount base Y=0.84 cleanly
      clone.scale.setScalar(1.1);
      clone.traverse((obj) => {
        const mesh = obj as THREE.Mesh;
        if (mesh.isMesh) {
          mesh.castShadow = true;
          mesh.receiveShadow = true;
        }
      });
      pad.boxGroup.add(clone);

      const lidNode = clone.getObjectByName('Lid');
      if (lidNode) {
        lidNode.rotation.x = prevLidRotX;
        pad.lid = lidNode;
      }
    }
  }

  // -------------------------------------------------------------------------
  // 4. Swap Pack-a-Punch Machine -> pack_a_punch.glb
  // -------------------------------------------------------------------------
  if (assets.props.pack_a_punch) {
    const papGroup = built.packAPunch.group;
    for (let i = papGroup.children.length - 1; i >= 0; i--) {
      const child = papGroup.children[i];
      if (
        child !== built.packAPunch.light &&
        child !== built.packAPunch.slotMount &&
        child.name !== VIRTUAL_LIGHT_ANCHOR_NAME
      ) {
        papGroup.remove(child);
      }
    }

    const clone = cloneModelWithUniqueMaterials(assets.props.pack_a_punch);
    clone.name = 'PackAPunchModel';
    // 1.18x centers the real Blender intake bay right on slotMount (0, 0.92, 0.62)
    clone.scale.setScalar(1.18);
    papGroup.add(clone);

    if (anim) {
      anim.papGears = [];
      anim.papTubeMat = null;
    }

    let foundBlueGlow: THREE.MeshStandardMaterial | null = null;
    let foundFaceplate: THREE.MeshStandardMaterial | null = null;

    clone.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (!mesh.isMesh) return;
      mesh.castShadow = true;
      mesh.receiveShadow = true;

      const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      for (const m of mats) {
        if (!(m instanceof THREE.MeshStandardMaterial)) continue;
        if (m.name === 'Mat_PaPBlueGlow') {
          m.emissive.setHex(0x2de8ff);
          m.emissiveIntensity = 0.25;
          m.needsUpdate = true;
          foundBlueGlow = m;
        } else if (
          m.name === 'Mat_PaPFaceplate' ||
          mesh.name === 'Faceplate' ||
          mesh.parent?.name === 'Faceplate'
        ) {
          if (m.map) {
            m.emissive.setHex(0xffffff);
            m.emissiveMap = m.map;
            m.emissiveIntensity = 0.22;
            m.needsUpdate = true;
          }
          foundFaceplate = m;
        }
      }
    });

    if (foundBlueGlow) {
      built.packAPunch.glowMat = foundBlueGlow;
    } else if (foundFaceplate) {
      built.packAPunch.glowMat = foundFaceplate;
    }
    if (anim && foundFaceplate) {
      anim.papTubeMat = foundFaceplate;
    }
  }

  // -------------------------------------------------------------------------
  // 5. Swap Central Tesla Turbine Core -> tesla_core.glb
  // -------------------------------------------------------------------------
  if (assets.props.tesla_core) {
    const oldTesla =
      built.group.getObjectByName('ProceduralTeslaCore') ??
      built.group.getObjectByName('TeslaCoreModel');
    const tx = oldTesla ? oldTesla.position.x : 0;
    const tz = oldTesla ? oldTesla.position.z : -10;
    if (oldTesla) {
      built.group.remove(oldTesla);
    }

    const clone = cloneModelWithUniqueMaterials(assets.props.tesla_core);
    clone.name = 'TeslaCoreModel';
    clone.position.set(tx, 0, tz);
    // Scale cleanly to span floor-to-ceiling (4.6m) inside the 3.2m collider footprint
    clone.scale.set(1.32, CEILING_Y / 4.405, 1.32);
    built.group.add(clone);

    if (anim) {
      anim.teslaRings = [];
      anim.teslaCoreMat = null;
      const crown = clone.getObjectByName('TorusCrown');
      if (crown) {
        anim.teslaRings.push(crown);
      }
    }

    clone.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (!mesh.isMesh) return;
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      for (const m of mats) {
        if (!(m instanceof THREE.MeshStandardMaterial)) continue;
        if (m.name === 'Mat_TeslaCyanGlow') {
          m.emissive.setHex(0x35dcff);
          m.emissiveIntensity = 0.22;
          m.needsUpdate = true;
          if (anim) anim.teslaCoreMat = m;
        }
      }
    });
  }
}

export function getActiveColliders(built: BuiltMap): AABB[] {
  const active: AABB[] = [...built.staticColliders];
  for (const door of built.doors) {
    if (!door.isOpen) {
      active.push(door.collider);
    }
  }
  return active;
}

export function setDoorOpenVisual(door: DoorRuntime, dt: number): void {
  if (!door.isOpen) {
    door.openProgress = 0;
    door.mesh.position.y = 0;
    return;
  }
  door.openProgress = Math.min(1, door.openProgress + Math.max(0, dt) * 1.45);
  // Smooth ease-out cubic lift into bunker ceiling bulkhead
  const eased = 1 - Math.pow(1 - door.openProgress, 3);
  door.mesh.position.y = eased * (door.def.h - 0.12);
}

export function syncBarrierPlanks(barrier: BarrierWindowRuntime): void {
  const count = Math.max(0, Math.min(barrier.maxPlanks, Math.floor(barrier.planks)));
  for (let i = 0; i < barrier.plankMeshes.length; i++) {
    barrier.plankMeshes[i].visible = i < count;
  }
}
