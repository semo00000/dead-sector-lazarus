import * as THREE from 'three';
import type {
  AABB,
  AmmoCacheDef,
  ArmorBenchDef,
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
  PERK_FALLBACK_SIGNS,
  createDoorSignTexture,
  createHazardStripeTexture,
  createHelipadMarkTexture,
  createPerkFallbackSignTexture,
  createPerkSignTexture,
  createSignTexture,
  createTextureLibrary,
  createVentSignTexture,
  createWallChalkTexture,
  type TextureLibrary,
} from './textures';
import {
  cloneModelWithUniqueMaterials,
  type LoadedAssets,
} from './AssetLoader';

type ExtendedLoadedTextures = LoadedAssets['textures'] & {
  labTile?: THREE.Texture;
  helipadAsphalt?: THREE.Texture;
};

type ExtendedLoadedProps = LoadedAssets['props'] & {
  armor_bench?: THREE.Group;
  ammo_crate?: THREE.Group;
  crashed_heli?: THREE.Group;
};

export interface VentGrateRuntime {
  id: string;
  linkedDoorId: string;
  shutter: THREE.Group;
  openHeight: number;
  collider: AABB;
  statusLedMat: THREE.MeshStandardMaterial;
}

export interface BuiltMap {
  group: THREE.Group;
  staticColliders: AABB[];
  doors: DoorRuntime[];
  ventGrates: VentGrateRuntime[];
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
  armorBenches: Array<{
    def: ArmorBenchDef;
    group: THREE.Group;
    light: THREE.PointLight;
  }>;
  ammoCaches: Array<{
    def: AmmoCacheDef;
    group: THREE.Group;
  }>;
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
  embers: Array<{ mesh: THREE.Mesh; baseX: number; baseY: number; baseZ: number; phase: number }>;
  fluorescentMats: THREE.MeshStandardMaterial[];
  emergencyMats: THREE.MeshStandardMaterial[];
  perkBeaconMats: Array<{ perkId: PerkId; mat: THREE.MeshStandardMaterial }>;
  labVatMats: THREE.MeshStandardMaterial[];
  labSpecimens: Array<{ mesh: THREE.Object3D; baseY: number; phase: number }>;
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
    ...PERK_FALLBACK_SIGNS.quick_revive,
    bodyHex: 0x1a5c8a,
    glowHex: 0x3edaff,
    requiresPower: false,
  },
  juggernog: {
    ...PERK_FALLBACK_SIGNS.juggernog,
    bodyHex: 0x8f1c22,
    glowHex: 0xff3b3b,
    requiresPower: true,
  },
  speed_cola: {
    ...PERK_FALLBACK_SIGNS.speed_cola,
    bodyHex: 0x176e39,
    glowHex: 0x34ff7d,
    requiresPower: true,
  },
  double_tap: {
    ...PERK_FALLBACK_SIGNS.double_tap,
    bodyHex: 0x9c5b10,
    glowHex: 0xffb733,
    requiresPower: true,
  },
  stamin_up: {
    ...PERK_FALLBACK_SIGNS.stamin_up,
    bodyHex: 0xa67c0e,
    glowHex: 0xffe042,
    requiresPower: true,
  },
  phd_slider: {
    ...PERK_FALLBACK_SIGNS.phd_slider,
    bodyHex: 0x6b21a8,
    glowHex: 0xc084fc,
    requiresPower: true,
  },
  deadshot: {
    ...PERK_FALLBACK_SIGNS.deadshot,
    bodyHex: 0x9a3412,
    glowHex: 0xf97316,
    requiresPower: true,
  },
  mule_kick: {
    ...PERK_FALLBACK_SIGNS.mule_kick,
    bodyHex: 0x065f46,
    glowHex: 0x10b981,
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
  ppsh41: 'PPSH-41',
  rpk: 'RPK',
  mg42: 'MG42',
  galil: 'GALIL',
  l96a1: 'L96A1',
  raygun: 'RAY GUN',
  raygun_mk2: 'RAY GUN MK II',
  thundergun: 'THUNDERGUN',
  wunderwaffe: 'WUNDERWAFFE DG-2',
};

const POINT_LIGHT_DECAY = 1.35;
const CEILING_Y = 4.6;
const VENT_CLEARANCE_H = 1.45;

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
    const bx = Math.cos(i * 1.9) * 0.16;
    const bz = Math.sin(i * 2.3) * 0.16;
    spark.position.set(bx, 1.1 + i * 0.22, bz);
    g.add(spark);
    anim.embers.push({ mesh: spark, baseX: bx, baseY: 1.0, baseZ: bz, phase: i * 1.05 + x });
  }

  return g;
}

function buildCrashedHeli(
  wall: WallDef,
  metalMat: THREE.MeshLambertMaterial
): THREE.Group {
  const root = new THREE.Group();
  root.name = 'ProceduralCrashedHeli';
  root.position.set(wall.x, 0, wall.z);

  // Tilted crashed-hull pivot resting cleanly inside the 6.2m x 2.5m x 2.8m collider
  const wreck = new THREE.Group();
  wreck.position.set(0, 0.08, 0);
  wreck.rotation.z = -0.11;
  wreck.rotation.y = 0.07;
  root.add(wreck);

  const hullMat = metalMat.clone();
  hullMat.color.setHex(0x414b3c); // Weathered military olive-drab steel
  const scorchedMat = new THREE.MeshLambertMaterial({ color: 0x1e2226 });
  const darkMetal = new THREE.MeshStandardMaterial({
    color: 0x262c32,
    roughness: 0.52,
    metalness: 0.72,
  });
  const glassMat = new THREE.MeshStandardMaterial({
    color: 0x101c26,
    emissive: 0x183448,
    emissiveIntensity: 0.35,
    roughness: 0.18,
    metalness: 0.45,
  });
  const accentMat = new THREE.MeshLambertMaterial({ color: 0xc29328 });

  // Main armored troop cabin fuselage
  const cabin = new THREE.Mesh(makeTiledBoxGeometry(3.4, 1.55, 1.95, 1.8), hullMat);
  cabin.position.set(0.35, 1.05, 0);
  cabin.castShadow = true;
  cabin.receiveShadow = true;
  wreck.add(cabin);

  // Tapered armored nose & shattered cockpit canopy (+X forward)
  const noseLower = new THREE.Mesh(new THREE.BoxGeometry(1.15, 0.85, 1.72), hullMat);
  noseLower.position.set(2.42, 0.74, 0);
  noseLower.rotation.z = -0.18;
  wreck.add(noseLower);

  const canopy = new THREE.Mesh(new THREE.BoxGeometry(1.05, 0.76, 1.62), glassMat);
  canopy.position.set(2.26, 1.38, 0);
  canopy.rotation.z = -0.46;
  wreck.add(canopy);

  // Recessed side cargo bay openings on both flanks
  for (const sz of [-1, 1]) {
    const doorway = new THREE.Mesh(new THREE.BoxGeometry(1.35, 1.05, 0.08), scorchedMat);
    doorway.position.set(0.3, 1.0, sz * 0.96);
    wreck.add(doorway);

    // Military hazard rescue stripe along flank
    const stripe = new THREE.Mesh(new THREE.BoxGeometry(3.2, 0.12, 0.04), accentMat);
    stripe.position.set(0.35, 0.48, sz * 0.99);
    wreck.add(stripe);
  }

  // Bent tubular landing skids embedded into tarmac
  for (const sz of [-0.95, 0.95]) {
    const skid = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.06, 3.6, 8), darkMetal);
    skid.rotation.z = Math.PI / 2;
    skid.position.set(0.55, 0.14, sz);
    wreck.add(skid);

    for (const sx of [-0.4, 1.4]) {
      const strut = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.045, 0.45, 8), darkMetal);
      strut.position.set(sx, 0.34, sz * 0.82);
      strut.rotation.x = sz > 0 ? -0.35 : 0.35;
      wreck.add(strut);
    }
  }

  // Swept tail boom (-X) & vertical tail stabilizer fin
  const tailBoom = new THREE.Mesh(new THREE.BoxGeometry(2.35, 0.56, 0.62), hullMat);
  tailBoom.position.set(-1.95, 1.32, 0);
  tailBoom.rotation.z = 0.08;
  wreck.add(tailBoom);

  const tailFin = new THREE.Mesh(new THREE.BoxGeometry(0.68, 1.25, 0.18), hullMat);
  tailFin.position.set(-2.95, 1.85, 0);
  tailFin.rotation.z = 0.28;
  wreck.add(tailFin);

  const tailRotorHub = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.14, 0.24, 10), darkMetal);
  tailRotorHub.rotation.x = Math.PI / 2;
  tailRotorHub.position.set(-2.98, 2.28, 0.16);
  wreck.add(tailRotorHub);

  for (let b = 0; b < 2; b++) {
    const tBlade = new THREE.Mesh(new THREE.BoxGeometry(0.09, 0.88, 0.03), scorchedMat);
    tBlade.position.set(-2.98, 2.28, 0.24);
    tBlade.rotation.z = b * (Math.PI / 2) + 0.4;
    wreck.add(tBlade);
  }

  // Top turbine engine cowling, exhaust ports & sheared 3-blade main rotor
  const turbine = new THREE.Mesh(new THREE.BoxGeometry(1.75, 0.48, 1.15), scorchedMat);
  turbine.position.set(0.45, 1.98, 0);
  wreck.add(turbine);

  const rotorMast = new THREE.Mesh(new THREE.CylinderGeometry(0.12, 0.16, 0.42, 10), darkMetal);
  rotorMast.position.set(0.55, 2.34, 0);
  wreck.add(rotorMast);

  const rotorAngles = [0.25, 2.35, -1.7];
  const bladeLengths = [2.65, 2.35, 1.55]; // One blade snapped short on impact
  for (let i = 0; i < 3; i++) {
    const bladePivot = new THREE.Group();
    bladePivot.position.set(0.55, 2.48, 0);
    bladePivot.rotation.y = rotorAngles[i];
    const blade = new THREE.Mesh(
      new THREE.BoxGeometry(bladeLengths[i], 0.04, 0.22),
      darkMetal
    );
    blade.position.set(bladeLengths[i] * 0.5, -0.06, 0);
    blade.rotation.z = -0.14 - i * 0.05;
    bladePivot.add(blade);
    wreck.add(bladePivot);
  }

  return root;
}

/** Persistent flickering engine fire & ember glow mounted at the Crashed Extraction Chopper. */
function buildCrashedHeliFire(wall: WallDef, anim: MapAnimData): THREE.Group {
  const g = new THREE.Group();
  g.name = 'CrashedHeliFire';
  g.position.set(wall.x + 0.35, 0, wall.z);

  const emberCore = new THREE.Mesh(
    new THREE.CylinderGeometry(0.55, 0.68, 0.14, 12),
    new THREE.MeshBasicMaterial({ color: 0xff5212 })
  );
  emberCore.position.set(0, 1.98, 0);
  g.add(emberCore);

  const flameSpecs = [
    { r: 0.48, h: 1.15, color: 0xff4508, opacity: 0.68, x: 0, y: 2.42, z: 0, phase: 0.7 },
    { r: 0.34, h: 0.88, color: 0xff8c1a, opacity: 0.82, x: 0.12, y: 2.35, z: -0.08, phase: 2.2 },
    { r: 0.22, h: 0.62, color: 0xffe066, opacity: 0.9, x: -0.08, y: 2.26, z: 0.06, phase: 3.8 },
  ];
  for (const fc of flameSpecs) {
    const mat = new THREE.MeshBasicMaterial({
      color: fc.color,
      transparent: true,
      opacity: fc.opacity,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const cone = new THREE.Mesh(new THREE.ConeGeometry(fc.r, fc.h, 7), mat);
    cone.position.set(fc.x, fc.y, fc.z);
    g.add(cone);
    anim.flames.push({ mesh: cone, baseScaleY: 1, phase: fc.phase });
  }

  const emberMat = new THREE.MeshBasicMaterial({
    color: 0xffbc3b,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  for (let i = 0; i < 8; i++) {
    const spark = new THREE.Mesh(new THREE.BoxGeometry(0.045, 0.045, 0.045), emberMat);
    const bx = Math.cos(i * 1.6) * 0.38;
    const bz = Math.sin(i * 2.1) * 0.32;
    spark.position.set(bx, 2.0 + i * 0.22, bz);
    g.add(spark);
    anim.embers.push({
      mesh: spark,
      baseX: bx,
      baseY: 2.0,
      baseZ: bz,
      phase: i * 0.78 + 4.1,
    });
  }

  return g;
}

/** Glowing Element-115 Specimen Containment Tank for Containment Lab vats. */
function buildLabSpecimenTank(
  wall: WallDef,
  metalMat: THREE.MeshLambertMaterial,
  anim: MapAnimData,
  variant: 'cyan' | 'emerald'
): THREE.Group {
  const g = new THREE.Group();
  g.name = `Element115Tank_${wall.id}`;
  g.position.set(wall.x, 0, wall.z);

  const darkSteel = new THREE.MeshStandardMaterial({
    color: 0x222a30,
    roughness: 0.45,
    metalness: 0.78,
  });
  const fluidHex = variant === 'cyan' ? 0x16e4ff : 0x22f598;
  const glassTint = variant === 'cyan' ? 0x7ceeff : 0x7cffc4;

  const fluidMat = new THREE.MeshStandardMaterial({
    color: fluidHex,
    emissive: fluidHex,
    emissiveIntensity: 0.42,
    transparent: true,
    opacity: 0.56,
    roughness: 0.15,
    metalness: 0.08,
  });
  anim.labVatMats.push(fluidMat);

  // Heavy octagonal base pedestal
  const base = new THREE.Mesh(new THREE.CylinderGeometry(0.8, 0.88, 0.56, 8), darkSteel);
  base.position.y = 0.28;
  base.receiveShadow = true;
  g.add(base);

  const collarLow = new THREE.Mesh(new THREE.CylinderGeometry(0.74, 0.78, 0.16, 16), metalMat);
  collarLow.position.y = 0.64;
  g.add(collarLow);

  // Ceiling manifold housing
  const crown = new THREE.Mesh(new THREE.CylinderGeometry(0.88, 0.78, 0.64, 8), darkSteel);
  crown.position.y = CEILING_Y - 0.32;
  g.add(crown);

  // Inner luminous Element-115 containment fluid column
  const fluidH = CEILING_Y - 1.38;
  const fluidCol = new THREE.Mesh(
    new THREE.CylinderGeometry(0.54, 0.54, fluidH, 16),
    fluidMat
  );
  fluidCol.position.y = 0.72 + fluidH * 0.5;
  g.add(fluidCol);

  // Outer reinforced glass cylinder
  const glassShell = new THREE.Mesh(
    new THREE.CylinderGeometry(0.68, 0.68, fluidH + 0.06, 16, 1, true),
    new THREE.MeshStandardMaterial({
      color: glassTint,
      transparent: true,
      opacity: 0.24,
      roughness: 0.1,
      metalness: 0.22,
      side: THREE.DoubleSide,
    })
  );
  glassShell.position.y = 0.72 + fluidH * 0.5;
  g.add(glassShell);

  // Suspended Element-115 crystal / biological specimen silhouette floating inside the fluid
  const specimenPivot = new THREE.Group();
  const specimenBaseY = 2.25;
  specimenPivot.position.y = specimenBaseY;

  const coreMat = new THREE.MeshStandardMaterial({
    color: 0x0b161a,
    emissive: fluidHex,
    emissiveIntensity: 0.75,
    roughness: 0.3,
    metalness: 0.45,
  });
  const crystal = new THREE.Mesh(new THREE.OctahedronGeometry(0.32, 0), coreMat);
  crystal.scale.set(0.85, 1.85, 0.85);
  specimenPivot.add(crystal);

  for (const ry of [-0.48, 0.48]) {
    const ring = new THREE.Mesh(new THREE.TorusGeometry(0.36, 0.035, 6, 16), darkSteel);
    ring.rotation.x = Math.PI / 2 + (ry > 0 ? 0.25 : -0.25);
    ring.position.y = ry;
    specimenPivot.add(ring);
  }
  g.add(specimenPivot);
  anim.labSpecimens.push({
    mesh: specimenPivot,
    baseY: specimenBaseY,
    phase: variant === 'cyan' ? 0.4 : 2.9,
  });

  // 4 external steel protective cage struts + clamping rings
  for (let i = 0; i < 4; i++) {
    const ang = (i * Math.PI) / 2 + Math.PI / 4;
    const strut = new THREE.Mesh(
      new THREE.BoxGeometry(0.11, CEILING_Y - 0.5, 0.11),
      darkSteel
    );
    strut.position.set(Math.cos(ang) * 0.74, CEILING_Y * 0.5, Math.sin(ang) * 0.74);
    g.add(strut);
  }
  for (const cy of [1.55, 2.55, 3.55]) {
    const clamp = new THREE.Mesh(new THREE.TorusGeometry(0.72, 0.04, 6, 20), darkSteel);
    clamp.rotation.x = Math.PI / 2;
    clamp.position.y = cy;
    g.add(clamp);
  }

  return g;
}

/** High perimeter steel floodlight tower illuminating open-sky North Reactor Yard. */
function buildFloodlightTower(
  x: number,
  z: number,
  targetX: number,
  targetZ: number,
  girderMat: THREE.MeshLambertMaterial,
  anim: MapAnimData
): THREE.Group {
  const g = new THREE.Group();
  g.position.set(x, 0, z);
  g.rotation.y = Math.atan2(targetX - x, targetZ - z);

  const mastH = 7.2;
  const mast = new THREE.Mesh(new THREE.BoxGeometry(0.24, mastH, 0.24), girderMat);
  mast.position.y = mastH / 2;
  g.add(mast);

  // Heavy base anchor plate
  const foot = new THREE.Mesh(new THREE.BoxGeometry(0.62, 0.35, 0.62), girderMat);
  foot.position.y = 0.175;
  g.add(foot);

  // Crossbar housing at top of tower
  const crossbar = new THREE.Mesh(new THREE.BoxGeometry(1.35, 0.16, 0.2), girderMat);
  crossbar.position.set(0, mastH, 0.12);
  g.add(crossbar);

  const lampMat = new THREE.MeshStandardMaterial({
    color: 0xdff2ff,
    emissive: 0xcbe8ff,
    emissiveIntensity: 0.22,
    roughness: 0.2,
  });
  anim.fluorescentMats.push(lampMat);

  for (const lx of [-0.42, 0.42]) {
    const head = new THREE.Group();
    head.position.set(lx, mastH - 0.04, 0.24);
    head.rotation.x = 0.46; // Angled downward into the yard

    const shroud = new THREE.Mesh(new THREE.BoxGeometry(0.42, 0.28, 0.22), girderMat);
    head.add(shroud);

    const lens = new THREE.Mesh(new THREE.PlaneGeometry(0.36, 0.22), lampMat);
    lens.position.z = 0.115;
    head.add(lens);
    g.add(head);
  }

  return g;
}

interface CrouchVentConfig {
  id: string;
  linkedDoorId: string;
  x: number;
  z: number;
  width: number;
  thickness: number;
  orientation: 'x' | 'z'; // axis the vent width spans along
}

/**
 * Builds a crouch-only maintenance vent (1.45m clearance) with steel duct framing,
 * hazard chevron stripes, DUCK / SLIDE stencil plates, and a door-linked security grate.
 */
function buildCrouchVent(
  cfg: CrouchVentConfig,
  metalMat: THREE.MeshLambertMaterial,
  hazardTex: THREE.CanvasTexture,
  ventSignTex: THREE.CanvasTexture,
  parentGroup: THREE.Group
): VentGrateRuntime {
  const yaw = cfg.orientation === 'z' ? Math.PI / 2 : 0;
  const span = cfg.width;
  const thick = cfg.thickness;
  const h = VENT_CLEARANCE_H;

  const group = new THREE.Group();
  group.name = `CrouchVent_${cfg.id}`;
  group.position.set(cfg.x, 0, cfg.z);
  group.rotation.y = yaw;

  const ductSteelMat = new THREE.MeshLambertMaterial({ color: 0x2a3138 });
  const hazardMat = new THREE.MeshLambertMaterial({ map: hazardTex });
  const signMat = new THREE.MeshLambertMaterial({
    map: ventSignTex,
    emissive: 0xffffff,
    emissiveMap: ventSignTex,
    emissiveIntensity: 0.44,
  });

  const ductDepth = thick + 0.28;

  // Heavy steel duct side jambs positioned just outside clear opening
  for (const sx of [-1, 1]) {
    const jamb = new THREE.Mesh(
      new THREE.BoxGeometry(0.14, h + 0.16, ductDepth),
      ductSteelMat
    );
    jamb.position.set(sx * (span / 2 + 0.04), (h + 0.16) / 2, 0);
    group.add(jamb);

    // Hazard stripe vertical accent strips on both faces of each jamb
    for (const sz of [-1, 1]) {
      const sideStrip = new THREE.Mesh(
        new THREE.BoxGeometry(0.1, h - 0.06, 0.03),
        hazardMat
      );
      sideStrip.position.set(sx * (span / 2 + 0.04), h / 2, sz * (ductDepth / 2 + 0.01));
      group.add(sideStrip);
    }
  }

  // Heavy steel top duct lintel above 1.45m opening
  const topBeam = new THREE.Mesh(
    new THREE.BoxGeometry(span + 0.26, 0.16, ductDepth + 0.04),
    ductSteelMat
  );
  topBeam.position.set(0, h + 0.08, 0);
  group.add(topBeam);

  // Hazard stripe band running across the top lintel lip on BOTH sides
  for (const sz of [-1, 1]) {
    const topHazard = new THREE.Mesh(
      makeTiledBoxGeometry(span + 0.16, 0.12, 0.03, 0.75),
      hazardMat
    );
    topHazard.position.set(0, h + 0.08, sz * (ductDepth / 2 + 0.025));
    group.add(topHazard);
  }

  // Riveted floor steel threshold plate
  const threshold = new THREE.Mesh(
    new THREE.BoxGeometry(span + 0.04, 0.03, ductDepth),
    ductSteelMat
  );
  threshold.position.set(0, 0.015, 0);
  group.add(threshold);

  // DUCK / SLIDE stencil sign plates mounted on BOTH sides above the vent opening
  const signGeo = new THREE.PlaneGeometry(1.62, 0.5);
  for (const sz of [-1, 1]) {
    const plate = new THREE.Mesh(signGeo, signMat);
    plate.position.set(0, h + 0.52, sz * (thick / 2 + 0.035));
    if (sz < 0) plate.rotation.y = Math.PI;
    group.add(plate);
  }

  // Lock status indicator LED bar on top lintel (red when sealed, green when unlocked)
  const statusLedMat = new THREE.MeshStandardMaterial({
    color: 0xff2b20,
    emissive: 0xff2b20,
    emissiveIntensity: 1.4,
    roughness: 0.2,
  });
  for (const sz of [-1, 1]) {
    const led = new THREE.Mesh(new THREE.BoxGeometry(0.32, 0.06, 0.04), statusLedMat);
    led.position.set(0, h + 0.21, sz * (ductDepth / 2 + 0.01));
    group.add(led);
  }

  // Sliding security grate shutter (starts closed at y = 0; rises into header when linked door opens)
  const shutter = new THREE.Group();
  shutter.name = `VentShutter_${cfg.id}`;
  group.add(shutter);

  const grateMat = metalMat.clone();
  grateMat.color.setHex(0x49525c);

  // Outer shutter frame rails
  const bottomBar = new THREE.Mesh(
    makeTiledBoxGeometry(span - 0.04, 0.14, 0.12, 0.65),
    hazardMat
  );
  bottomBar.position.set(0, 0.09, 0);
  shutter.add(bottomBar);

  const midBar = new THREE.Mesh(new THREE.BoxGeometry(span - 0.04, 0.1, 0.11), ductSteelMat);
  midBar.position.set(0, h * 0.52, 0);
  shutter.add(midBar);

  const topRail = new THREE.Mesh(new THREE.BoxGeometry(span - 0.04, 0.1, 0.11), ductSteelMat);
  topRail.position.set(0, h - 0.06, 0);
  shutter.add(topRail);

  // Heavy vertical steel security bars (visible grate allowing glimpse into locked sector)
  const barCount = 7;
  for (let i = 0; i < barCount; i++) {
    const bx = -span / 2 + 0.14 + (i * (span - 0.28)) / (barCount - 1);
    const vBar = new THREE.Mesh(
      new THREE.CylinderGeometry(0.032, 0.032, h - 0.14, 8),
      grateMat
    );
    vBar.position.set(bx, h / 2, 0);
    shutter.add(vBar);
  }

  parentGroup.add(group);

  const halfW = cfg.orientation === 'x' ? span / 2 : thick / 2;
  const halfD = cfg.orientation === 'x' ? thick / 2 : span / 2;
  const collider: AABB = {
    minX: cfg.x - halfW,
    maxX: cfg.x + halfW,
    minY: 0,
    maxY: h,
    minZ: cfg.z - halfD,
    maxZ: cfg.z + halfD,
    tag: `vent_grate_${cfg.id}`,
    doorId: cfg.linkedDoorId,
    blocksBullets: true,
  };

  return {
    id: cfg.id,
    linkedDoorId: cfg.linkedDoorId,
    shutter,
    openHeight: h - 0.04,
    collider,
    statusLedMat,
  };
}

/** Builds an Armor & Tactical Bench (armor plates, Monkey Bombs, Ammo Mods) with virtual light. */
function buildArmorBench(
  def: ArmorBenchDef,
  metalMat: THREE.MeshLambertMaterial,
  anim: MapAnimData,
  parentGroup: THREE.Group,
  staticColliders: AABB[]
): BuiltMap['armorBenches'][number] {
  const group = new THREE.Group();
  group.name = `ArmorBench_${def.id}`;
  group.position.set(def.x, 0, def.z);
  group.rotation.y = def.rotationY;

  const darkSteel = new THREE.MeshStandardMaterial({
    color: 0x232a32,
    roughness: 0.48,
    metalness: 0.72,
  });
  const benchMat = metalMat.clone();
  benchMat.color.setHex(0x4b5563);
  const armorPlateMat = new THREE.MeshStandardMaterial({
    color: 0x1d4ed8,
    emissive: 0x1e40af,
    emissiveIntensity: 0.32,
    roughness: 0.3,
    metalness: 0.55,
  });
  const cyanLedMat = new THREE.MeshStandardMaterial({
    color: 0x38bdf8,
    emissive: 0x38bdf8,
    emissiveIntensity: 1.5,
    roughness: 0.2,
  });
  const oliveMat = new THREE.MeshLambertMaterial({ color: 0x4b5838 });

  // Heavy steel workbench legs & lower tactical storage shelf
  for (const lx of [-0.84, 0.84]) {
    for (const lz of [-0.34, 0.34]) {
      const leg = new THREE.Mesh(new THREE.BoxGeometry(0.1, 0.94, 0.1), darkSteel);
      leg.position.set(lx, 0.47, lz);
      group.add(leg);
    }
  }
  const lowerShelf = new THREE.Mesh(new THREE.BoxGeometry(1.78, 0.08, 0.72), darkSteel);
  lowerShelf.position.set(0, 0.24, 0);
  group.add(lowerShelf);

  // Tabletop slab
  const tableTop = new THREE.Mesh(new THREE.BoxGeometry(1.9, 0.1, 0.84), benchMat);
  tableTop.position.set(0, 0.95, 0);
  tableTop.castShadow = true;
  tableTop.receiveShadow = true;
  group.add(tableTop);

  // Rear perforated steel tool pegboard & overhead work-lamp hood
  const backboard = new THREE.Mesh(new THREE.BoxGeometry(1.86, 1.05, 0.08), darkSteel);
  backboard.position.set(0, 1.5, -0.36);
  group.add(backboard);

  const canopy = new THREE.Mesh(new THREE.BoxGeometry(1.9, 0.12, 0.54), darkSteel);
  canopy.position.set(0, 2.02, -0.14);
  group.add(canopy);

  const ledTube = new THREE.Mesh(new THREE.BoxGeometry(1.52, 0.05, 0.08), cyanLedMat);
  ledTube.position.set(0, 1.94, -0.02);
  group.add(ledTube);

  // Displayed ceramic ballistic armor vest & spare ceramic plates on benchtop
  const vestTorso = new THREE.Mesh(new THREE.BoxGeometry(0.46, 0.5, 0.18), armorPlateMat);
  vestTorso.position.set(-0.46, 1.24, -0.05);
  vestTorso.rotation.x = -0.18;
  group.add(vestTorso);

  for (let p = 0; p < 3; p++) {
    const plate = new THREE.Mesh(new THREE.BoxGeometry(0.32, 0.04, 0.36), armorPlateMat);
    plate.position.set(0.15, 1.02 + p * 0.05, 0.05);
    plate.rotation.y = p * 0.08;
    group.add(plate);
  }

  // Elemental Ammo Mod canister resting on right side of bench
  const canister = new THREE.Mesh(
    new THREE.CylinderGeometry(0.11, 0.11, 0.36, 12),
    cyanLedMat
  );
  canister.position.set(0.64, 1.18, -0.04);
  group.add(canister);

  // Tactical Monkey Bomb olive supply crate on lower shelf
  const tacticalCrate = new THREE.Mesh(new THREE.BoxGeometry(0.64, 0.34, 0.48), oliveMat);
  tacticalCrate.position.set(0.32, 0.45, 0);
  group.add(tacticalCrate);

  // Clean military ARMOR BENCH sign mounted cleanly on canopy fascia
  const signTex = createSignTexture('ARMOR BENCH', '#0f1d2e', '#38bdf8');
  const signMesh = new THREE.Mesh(
    new THREE.PlaneGeometry(1.56, 0.36),
    new THREE.MeshLambertMaterial({
      map: signTex,
      emissive: 0xffffff,
      emissiveMap: signTex,
      emissiveIntensity: 0.46,
    })
  );
  signMesh.position.set(0, 2.02, 0.14);
  group.add(signMesh);

  // Virtual tactical cyan work light (zero extra active scene PointLights!)
  const light = new THREE.PointLight(0x38bdf8, 10, 11, POINT_LIGHT_DECAY);
  registerVirtualLight(group, anim, light, 0, 1.78, 0.62);

  parentGroup.add(group);
  staticColliders.push(
    makeRotatedAABB(def.x, def.z, 1.92, 2.05, 0.88, def.rotationY, `armor_bench_${def.id}`)
  );

  return { def, group, light };
}

/** Builds a military Ammo Cache crate for refilling any equipped weapon's ammo. */
function buildAmmoCache(
  def: AmmoCacheDef,
  metalMat: THREE.MeshLambertMaterial,
  hazardTex: THREE.CanvasTexture,
  parentGroup: THREE.Group,
  staticColliders: AABB[]
): BuiltMap['ammoCaches'][number] {
  const group = new THREE.Group();
  group.name = `AmmoCache_${def.id}`;
  group.position.set(def.x, 0, def.z);
  group.rotation.y = def.rotationY;

  const crateSteel = metalMat.clone();
  crateSteel.color.setHex(0x4b563c); // Olive-drab armored munitions steel
  const darkIron = new THREE.MeshLambertMaterial({ color: 0x20252b });
  const brassMat = new THREE.MeshStandardMaterial({
    color: 0xd4a63a,
    roughness: 0.34,
    metalness: 0.8,
  });
  const hazardMat = new THREE.MeshLambertMaterial({ map: hazardTex });

  // Steel base skids
  for (const sx of [-0.54, 0.54]) {
    const skid = new THREE.Mesh(new THREE.BoxGeometry(0.18, 0.1, 0.84), darkIron);
    skid.position.set(sx, 0.05, 0);
    group.add(skid);
  }

  // Main reinforced munitions chest
  const body = new THREE.Mesh(makeTiledBoxGeometry(1.48, 0.66, 0.82, 1.4), crateSteel);
  body.position.y = 0.43;
  body.castShadow = true;
  body.receiveShadow = true;
  group.add(body);

  // Heavy hinged armored lid
  const lid = new THREE.Mesh(new THREE.BoxGeometry(1.54, 0.12, 0.88), darkIron);
  lid.position.y = 0.8;
  group.add(lid);

  // Front yellow/black hazard trim bar & twin brass locking clasps
  const hazardStrip = new THREE.Mesh(
    makeTiledBoxGeometry(1.46, 0.09, 0.04, 0.7),
    hazardMat
  );
  hazardStrip.position.set(0, 0.15, 0.42);
  group.add(hazardStrip);

  for (const lx of [-0.46, 0.46]) {
    const clasp = new THREE.Mesh(new THREE.BoxGeometry(0.1, 0.18, 0.06), brassMat);
    clasp.position.set(lx, 0.72, 0.43);
    group.add(clasp);
  }

  // Stacked portable ammo tins on top of the chest
  for (const [ax, az, rot] of [
    [-0.36, -0.06, 0.12],
    [0.24, 0.04, -0.2],
  ] as const) {
    const tin = new THREE.Mesh(new THREE.BoxGeometry(0.38, 0.22, 0.2), darkIron);
    tin.position.set(ax, 0.97, az);
    tin.rotation.y = rot;
    group.add(tin);

    const handle = new THREE.Mesh(new THREE.BoxGeometry(0.18, 0.04, 0.04), brassMat);
    handle.position.set(ax, 1.1, az);
    handle.rotation.y = rot;
    group.add(handle);
  }

  // Illuminated AMMO CACHE front stencil plate
  const signTex = createSignTexture('AMMO CACHE', '#1c2216', '#facc15');
  const signMesh = new THREE.Mesh(
    new THREE.PlaneGeometry(1.16, 0.34),
    new THREE.MeshLambertMaterial({
      map: signTex,
      emissive: 0xffffff,
      emissiveMap: signTex,
      emissiveIntensity: 0.45,
    })
  );
  signMesh.position.set(0, 0.46, 0.425);
  group.add(signMesh);

  parentGroup.add(group);
  staticColliders.push(
    makeRotatedAABB(def.x, def.z, 1.54, 1.05, 0.9, def.rotationY, `ammo_cache_${def.id}`)
  );

  return { def, group };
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
    `WEAPON UPGRADE - ${def.cost}`,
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

export function buildMap(
  scene: THREE.Scene,
  mapDef: MapDefinition,
  assets?: LoadedAssets
): BuiltMap {
  const textures = createTextureLibrary();
  const softFogTex = createSoftFogTexture();
  const runeTex = createRuneTexture();
  const hazardTex = createHazardStripeTexture();
  const ventSignTex = createVentSignTexture('DUCK / SLIDE');
  const helipadMarkTex = createHelipadMarkTexture();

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
    labVatMats: [],
    labSpecimens: [],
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
    labTile: textures.labTile,
    asphalt: textures.asphalt,
  };

  const extTextures = assets?.textures as ExtendedLoadedTextures | undefined;

  // Fast MeshLambertMaterial palette for screen-filling static bunker architecture
  const materials: Record<WallDef['material'], THREE.MeshLambertMaterial> = {
    concrete: new THREE.MeshLambertMaterial({
      map: extTextures?.concrete ?? textures.concrete,
    }),
    brick: new THREE.MeshLambertMaterial({
      map: extTextures?.brick ?? textures.brick,
    }),
    metal: new THREE.MeshLambertMaterial({
      map: extTextures?.metal ?? textures.metal,
    }),
    wood: new THREE.MeshLambertMaterial({
      map: extTextures?.wood ?? textures.wood,
    }),
    pillar: new THREE.MeshLambertMaterial({
      map: extTextures?.concrete ?? textures.concrete,
      color: 0xa4acb2,
    }),
    trim: new THREE.MeshLambertMaterial({
      map: extTextures?.metal ?? textures.metal,
      color: 0x6c7580,
    }),
    crate: new THREE.MeshLambertMaterial({
      map: extTextures?.crate ?? textures.crate,
    }),
    sandbag: new THREE.MeshLambertMaterial({
      map: extTextures?.sandbag ?? textures.sandbag,
    }),
    lab_tile: new THREE.MeshLambertMaterial({
      map: extTextures?.labTile ?? textures.labTile,
    }),
    asphalt: new THREE.MeshLambertMaterial({
      map: extTextures?.helipadAsphalt ?? textures.asphalt,
    }),
  };

  const floorMat = new THREE.MeshLambertMaterial({
    map: extTextures?.floor ?? textures.floor,
  });
  const labFloorMat = new THREE.MeshLambertMaterial({
    map: extTextures?.floor ?? textures.floor,
    color: 0x8ea6a4, // Sterile-grimy clinical slate tint for Containment Lab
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
  // 2. FLOORS & CEILINGS FOR ALL 6 ZONES
  //    (Courtyard Shattered Skylight + Open-Sky North Reactor Yard!)
  // =========================================================================
  for (const z of mapDef.zones) {
    const zw = z.maxX - z.minX + 0.6;
    const zd = z.maxZ - z.minZ + 0.6;
    const cx = (z.minX + z.maxX) / 2;
    const cz = (z.minZ + z.maxZ) / 2;

    const zoneFloorMat =
      z.id === 'reactor_yard'
        ? materials.asphalt
        : z.id === 'containment_lab'
          ? labFloorMat
          : floorMat;
    const floorTileSize = z.id === 'reactor_yard' ? 3.2 : 2.5;

    const floor = new THREE.Mesh(
      makeTiledPlaneGeometry(zw, zd, floorTileSize),
      zoneFloorMat
    );
    floor.rotation.x = -Math.PI / 2;
    floor.position.set(cx, 0, cz);
    floor.receiveShadow = true;
    group.add(floor);

    // Courtyard has its shattered skylight ring; North Reactor Yard is OPEN-SKY (no ceiling slab!)
    if (z.id !== 'courtyard' && z.id !== 'reactor_yard') {
      const ceil = new THREE.Mesh(makeTiledPlaneGeometry(zw, zd, 2.8), ceilingMat);
      ceil.rotation.x = Math.PI / 2;
      ceil.position.set(cx, CEILING_Y, cz);
      group.add(ceil);
    }
  }

  // North Reactor Yard Helipad tactical H landing circle decal on dark cracked asphalt
  const helipadDecal = new THREE.Mesh(
    new THREE.PlaneGeometry(13.5, 13.5),
    new THREE.MeshBasicMaterial({
      map: helipadMarkTex,
      transparent: true,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -1,
    })
  );
  helipadDecal.rotation.x = -Math.PI / 2;
  helipadDecal.position.set(0, 0.015, -35.5);
  group.add(helipadDecal);

  // High perimeter steel floodlight towers around Open-Sky North Reactor Yard
  const floodTowers: Array<[number, number]> = [
    [-17.1, -45.1],
    [17.1, -45.1],
    [-17.1, -24.9],
    [17.1, -24.9],
  ];
  for (const [fx, fz] of floodTowers) {
    group.add(buildFloodlightTower(fx, fz, 0, -35.5, girderMat, anim));
  }

  // Steel coping trim along North Reactor Yard open-sky perimeter wall tops
  for (const [cx, cz, cw, cd] of [
    [0, -46.0, 36.8, 0.72],
    [-18.0, -35.0, 0.72, 22.6],
    [18.0, -35.0, 0.72, 22.6],
  ]) {
    const coping = new THREE.Mesh(new THREE.BoxGeometry(cw, 0.24, cd), girderMat);
    coping.position.set(cx, CEILING_Y + 0.12, cz);
    group.add(coping);
  }

  // Subtle high night-sky starfield visible above open-sky Reactor Yard & Courtyard skylight (1 draw call)
  const starCount = 120;
  const starPositions = new Float32Array(starCount * 3);
  for (let i = 0; i < starCount; i++) {
    const s1 = Math.sin(i * 12.9898 + 78.233) * 43758.5453;
    const s2 = Math.sin(i * 93.9898 + 11.713) * 24634.6345;
    const s3 = Math.sin(i * 45.164 + 63.726) * 19283.1234;
    const r1 = s1 - Math.floor(s1);
    const r2 = s2 - Math.floor(s2);
    const r3 = s3 - Math.floor(s3);
    starPositions[i * 3] = -42 + r1 * 84;
    starPositions[i * 3 + 1] = 28 + r2 * 14;
    starPositions[i * 3 + 2] = -68 + r3 * 102;
  }
  const starGeo = new THREE.BufferGeometry();
  starGeo.setAttribute('position', new THREE.BufferAttribute(starPositions, 3));
  const starMat = new THREE.PointsMaterial({
    color: 0xcbe0ff,
    size: 0.35,
    sizeAttenuation: true,
    transparent: true,
    opacity: 0.72,
    fog: false,
  });
  group.add(new THREE.Points(starGeo, starMat));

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

  // Eerie Full Moon & Halo visible above Courtyard Skylight and Open-Sky Reactor Yard
  const moonMat = new THREE.MeshBasicMaterial({
    color: 0xd6e8ff,
    fog: false,
    side: THREE.DoubleSide,
  });
  const moonHaloMat = new THREE.MeshBasicMaterial({
    map: softFogTex,
    color: 0x6ea6ff,
    transparent: true,
    opacity: 0.42,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    fog: false,
    side: THREE.DoubleSide,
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

  // Exposed structural I-beam ceiling rafters in Armory, Corridor, Containment Lab & Generator Hall
  for (const rz of [-6, 0, 6, 12]) {
    const beamW = new THREE.Mesh(new THREE.BoxGeometry(13.4, 0.24, 0.28), girderMat);
    beamW.position.set(-19, CEILING_Y - 0.14, rz);
    group.add(beamW);

    const beamE = new THREE.Mesh(new THREE.BoxGeometry(13.4, 0.24, 0.28), girderMat);
    beamE.position.set(19, CEILING_Y - 0.14, rz);
    group.add(beamE);

    const beamLab = new THREE.Mesh(new THREE.BoxGeometry(13.4, 0.22, 0.26), girderMat);
    beamLab.position.set(-33, CEILING_Y - 0.13, rz);
    group.add(beamLab);
  }
  for (const rz of [-20, -14, -6, -1]) {
    const beamG = new THREE.Mesh(new THREE.BoxGeometry(23.4, 0.28, 0.32), girderMat);
    beamG.position.set(0, CEILING_Y - 0.16, rz);
    group.add(beamG);
  }

  // Recessed cyan industrial ceiling light fixtures in Containment Lab
  const addLabCyanFixture = (lx: number, lz: number, len = 2.2) => {
    const fixture = new THREE.Group();
    fixture.position.set(lx, CEILING_Y - 0.05, lz);

    const bezel = new THREE.Mesh(new THREE.BoxGeometry(0.68, 0.08, len + 0.18), girderMat);
    fixture.add(bezel);

    const cyanMat = new THREE.MeshStandardMaterial({
      color: 0x67f2ff,
      emissive: 0x22e8ff,
      emissiveIntensity: 0.14,
      roughness: 0.2,
    });
    anim.fluorescentMats.push(cyanMat);

    const panel = new THREE.Mesh(new THREE.BoxGeometry(0.5, 0.04, len), cyanMat);
    panel.position.y = -0.045;
    fixture.add(panel);
    group.add(fixture);
  };
  addLabCyanFixture(-33.0, -5.8, 2.0);
  addLabCyanFixture(-33.0, 4.0, 2.4);
  addLabCyanFixture(-33.0, 13.8, 2.0);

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
  addOverheadPipe(
    mapDef.powerSwitch.x,
    mapDef.powerSwitch.z,
    0.0,
    -10.0,
    CEILING_Y - 0.32,
    0.09
  );
  addOverheadPipe(0.0, -10.0, 0.0, -22.85, CEILING_Y - 0.32, 0.1);
  addOverheadPipe(-19.0, -9.2, -19.0, 17.0, CEILING_Y - 0.36, 0.07);
  addOverheadPipe(19.0, -9.2, 19.0, 17.0, CEILING_Y - 0.36, 0.07);
  addOverheadPipe(-33.0, -9.2, -33.0, 17.0, CEILING_Y - 0.36, 0.07);

  // =========================================================================
  // 3. WALLS, PILLARS, COVER, HERO STRUCTURES & STATIC COLLIDERS
  // =========================================================================
  const staticColliders: AABB[] = [];

  for (const wall of mapDef.walls) {
    if (wall.id === 'gen_tesla_core') {
      const tesla = buildTeslaCore(wall, materials.metal, materials.concrete, anim);
      tesla.name = 'ProceduralTeslaCore';
      group.add(tesla);
    } else if (wall.id === 'ry_heli_hull') {
      group.add(buildCrashedHeli(wall, materials.metal));
      group.add(buildCrashedHeliFire(wall, anim));
    } else if (wall.id === 'lab_vat_n') {
      group.add(buildLabSpecimenTank(wall, materials.metal, anim, 'cyan'));
    } else if (wall.id === 'lab_vat_s') {
      group.add(buildLabSpecimenTank(wall, materials.metal, anim, 'emerald'));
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
  // 4. BUYABLE BLAST DOORS & CROUCH-ONLY MAINTENANCE VENTS (DOOR-LINKED)
  // =========================================================================
  const doors: DoorRuntime[] = mapDef.doors.map((d) =>
    buildDoor(d, materials.metal, group)
  );

  const ventConfigs: CrouchVentConfig[] = [
    // Vent A: West Armory <-> Containment Lab (x = -26, z: [13.5, 15.3])
    {
      id: 'vent_armory_lab',
      linkedDoorId: 'door_armory_lab',
      x: -26.0,
      z: 14.4,
      width: 1.8,
      thickness: 0.6,
      orientation: 'z',
    },
    // Vent B: Generator Hall <-> North Reactor Yard (z = -24, x: [-11.0, -9.2])
    {
      id: 'vent_generator_reactor',
      linkedDoorId: 'door_generator_reactor',
      x: -10.1,
      z: -24.0,
      width: 1.8,
      thickness: 0.6,
      orientation: 'x',
    },
  ];

  const ventGrates: VentGrateRuntime[] = ventConfigs.map((cfg) =>
    buildCrouchVent(cfg, materials.metal, hazardTex, ventSignTex, group)
  );

  // Attach each vent grate to its governing door so setDoorOpenVisual opens both in sync
  for (const door of doors) {
    const linked = ventGrates.filter((vg) => vg.linkedDoorId === door.def.id);
    if (linked.length > 0) {
      door.mesh.userData.linkedVentGrates = linked;
    }
  }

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
  // 6. PERK-A-COLA MACHINES (ALL 8 PERKS)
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
  // 8. POWER SWITCH CONSOLE, PACK-A-PUNCH, ARMOR BENCHES & AMMO CACHES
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
  const armorBenches = (mapDef.armorBenches ?? []).map((bench) =>
    buildArmorBench(bench, materials.metal, anim, group, staticColliders)
  );
  const ammoCaches = (mapDef.ammoCaches ?? []).map((cache) =>
    buildAmmoCache(cache, materials.metal, hazardTex, group, staticColliders)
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

    if (ld.mode === 'fire' && ld.zone !== 'reactor_yard') {
      // Burning oil drums (Reactor Yard's fire light illuminates the Crashed Chopper engine!)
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
    } else if (ld.mode === 'power_on' && ld.y > 3.5 && ld.zone !== 'reactor_yard') {
      if (ld.zone === 'containment_lab') {
        addLabCyanFixture(ld.x, ld.z, 1.8);
      } else {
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
      }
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
  // 11. DIRECTIONAL MILITARY BUNKER SIGNAGE & ATMOSPHERIC FLOOR BLOOD DECALS
  // =========================================================================
  addWallSign(
    group,
    'SECTOR 04 - RESTORE POWER',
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
  addWallSign(group, 'GENERATOR & POWER ->', '#221818', '#ffcf48', -12.34, 4.05, -6, -Math.PI / 2, 2.7, 0.62);
  addWallSign(group, '<- GENERATOR & POWER', '#221818', '#ffcf48', 12.34, 4.05, -6, Math.PI / 2, 2.7, 0.62);
  addWallSign(group, 'PACK-A-PUNCH CHAMBER', '#0e1d30', '#4af0ff', 0, 4.05, -23.66, 0, 3.6, 0.72);
  // New sector header signs: North Reactor Yard & Containment Lab
  addWallSign(group, 'REACTOR YARD', '#1c2024', '#ffcb38', 7.5, 4.05, -23.66, 0, 2.7, 0.64);
  addWallSign(group, 'GENERATOR HALL', '#1c2024', '#e2e8f0', 7.5, 4.05, -24.34, Math.PI, 2.7, 0.64);
  addWallSign(group, 'CONTAINMENT LAB', '#0f2528', '#38f2ff', -25.66, 4.05, 3.0, Math.PI / 2, 2.8, 0.64);
  addWallSign(group, 'WEST ARMORY', '#1c2026', '#e2e8f0', -26.34, 4.05, 3.0, -Math.PI / 2, 2.5, 0.64);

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
    [-8.0, -44.2, 1.8, 1.4],
    [7.8, -44.0, 1.7, 2.6],
    [-38.2, -2.8, 1.7, 0.5],
    [-38.2, 11.2, 1.6, 2.2],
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

  const built: BuiltMap = {
    group,
    staticColliders,
    doors,
    ventGrates,
    barriers,
    perkMeshes,
    mysteryBoxPads,
    powerSwitch,
    packAPunch,
    armorBenches,
    ammoCaches,
    wallBuyMeshes,
    dynamicLights,
    textures,
    skyMoonLight,
    hemiLight,
  };

  if (assets) {
    applyLoadedAssets(built, assets);
  }

  return built;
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
      em.mesh.position.y = em.baseY + cycle * 1.45;
      em.mesh.position.x = em.baseX + Math.sin(time * 3.2 + em.phase * 4) * 0.14;
      em.mesh.position.z = em.baseZ + Math.cos(time * 2.8 + em.phase * 3) * 0.14;
      const sc = Math.max(0.01, (1 - cycle) * 1.1);
      em.mesh.scale.setScalar(sc);
    }

    // 5. Ceiling Fluorescent Tubes, Floodlights & Emergency Red Strobes
    for (const mat of anim.fluorescentMats) {
      mat.emissiveIntensity = 0.08 + p * 1.55;
    }
    const emergencyPulse = 0.55 + 0.45 * Math.sin(time * 3.4);
    for (const mat of anim.emergencyMats) {
      mat.emissiveIntensity = (1 - p) * (0.9 + emergencyPulse * 0.8);
    }

    // 5b. Containment Lab Element-115 Specimen Containment Tanks
    for (let i = 0; i < anim.labVatMats.length; i++) {
      const bioPulse = 0.86 + 0.14 * Math.sin(time * 2.8 + i * 2.1);
      anim.labVatMats[i].emissiveIntensity = (0.34 + p * 1.25) * bioPulse;
    }
    for (const sp of anim.labSpecimens) {
      sp.mesh.position.y = sp.baseY + Math.sin(time * 1.6 + sp.phase) * 0.14;
      sp.mesh.rotation.y += dt * (0.45 + p * 0.65);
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
  phd_slider: 0x7e22ce, // royal purple
  deadshot: 0xc2410c, // burnt orange
  mule_kick: 0x059669, // jade green
};

/** Helper to normalize a cloned GLB prop to a target footprint and rest it cleanly on Y = 0. */
function fitGlbPropToGround(
  template: THREE.Group,
  targetMaxSpan: number,
  name: string
): THREE.Group {
  const wrapper = new THREE.Group();
  wrapper.name = name;
  const clone = cloneModelWithUniqueMaterials(template);
  clone.updateMatrixWorld(true);

  const box = new THREE.Box3().setFromObject(clone);
  const size = new THREE.Vector3();
  const center = new THREE.Vector3();
  box.getSize(size);
  box.getCenter(center);

  const maxSpan = Math.max(size.x, size.z, size.y, 0.01);
  const scale = targetMaxSpan / maxSpan;

  clone.position.set(-center.x, -box.min.y, -center.z);
  clone.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    if (mesh.isMesh) {
      mesh.castShadow = true;
      mesh.receiveShadow = true;
    }
  });

  const pivot = new THREE.Group();
  pivot.add(clone);
  pivot.scale.setScalar(scale);
  wrapper.add(pivot);
  return wrapper;
}

/**
 * Hot-swaps procedural surface textures for Nano Banana PBR textures and upgrades
 * hero props (Perk machines, Mystery Box pads, Pack-a-Punch, Tesla Core,
 * Armor Benches, Ammo Caches, Crashed Extraction Chopper) with real Blender `.glb`
 * models once loaded. Safe to omit in headless tests.
 */
function disposeObjectSubtree(obj: THREE.Object3D): void {
  obj.traverse((child) => {
    if (child instanceof THREE.Mesh) {
      child.geometry?.dispose();
      const mats = Array.isArray(child.material) ? child.material : [child.material];
      for (const m of mats) {
        if (m) m.dispose();
      }
    }
  });
}

export function applyLoadedAssets(built: BuiltMap, assets: LoadedAssets, maxAnisotropy = 4): void {
  const anim = built.group.userData.anim as MapAnimData | undefined;
  const extTextures = assets.textures as ExtendedLoadedTextures;
  const extProps = assets.props as ExtendedLoadedProps;
  const procTex = built.group.userData.proceduralTextures as
    | Record<
        | 'concrete'
        | 'brick'
        | 'floor'
        | 'ceiling'
        | 'metal'
        | 'wood'
        | 'crate'
        | 'sandbag'
        | 'labTile'
        | 'asphalt',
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
    if (extTextures.concrete) {
      texMap.set(procTex.concrete, { replacement: extTextures.concrete });
      texMap.set(procTex.ceiling, {
        replacement: extTextures.concrete,
        colorTint: 0x767c85,
      });
    }
    if (extTextures.brick) {
      texMap.set(procTex.brick, { replacement: extTextures.brick });
    }
    if (extTextures.floor) {
      texMap.set(procTex.floor, { replacement: extTextures.floor });
    }
    if (extTextures.metal) {
      texMap.set(procTex.metal, { replacement: extTextures.metal });
    }
    if (extTextures.wood) {
      texMap.set(procTex.wood, { replacement: extTextures.wood });
    }
    if (extTextures.crate) {
      texMap.set(procTex.crate, { replacement: extTextures.crate });
    }
    if (extTextures.sandbag) {
      texMap.set(procTex.sandbag, { replacement: extTextures.sandbag });
    }
    if (extTextures.labTile) {
      texMap.set(procTex.labTile, { replacement: extTextures.labTile });
    }
    if (extTextures.helipadAsphalt) {
      texMap.set(procTex.asphalt, { replacement: extTextures.helipadAsphalt });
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
        nextTex.anisotropy = maxAnisotropy;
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
  if (extTextures.papCamo) {
    const papTex = extTextures.papCamo.clone();
    papTex.wrapS = THREE.RepeatWrapping;
    papTex.wrapT = THREE.RepeatWrapping;
    papTex.colorSpace = THREE.SRGBColorSpace;
    papTex.anisotropy = maxAnisotropy;
    papTex.needsUpdate = true;
    (built.textures as unknown as Record<string, THREE.Texture>).papCamo = papTex;
  }

  // -------------------------------------------------------------------------
  // 2. Swap All 8 Perk-a-Cola Machines -> perk_machine.glb + Nano Banana posters
  // -------------------------------------------------------------------------
  if (extProps.perk_machine) {
    if (anim) anim.perkBeaconMats = [];
    for (const [perkId, entry] of built.perkMeshes.entries()) {
      const spec = PERK_VISUALS[perkId];
      const enamelHex = PERK_ENAMEL_TINTS[perkId] ?? spec.bodyHex;

      // Remove procedural cabinet meshes while preserving entry.light & virtual light anchor
      for (let i = entry.group.children.length - 1; i >= 0; i--) {
        const child = entry.group.children[i];
        if (child !== entry.light && child.name !== VIRTUAL_LIGHT_ANCHOR_NAME) {
          entry.group.remove(child);
          disposeObjectSubtree(child);
        }
      }

      const clone = cloneModelWithUniqueMaterials(extProps.perk_machine);
      clone.name = `PerkModel_${perkId}`;
      entry.group.add(clone);

      const rawPoster = extTextures.perks?.[perkId];
      const posterTex = rawPoster
        ? rawPoster.clone()
        : createPerkFallbackSignTexture(perkId);
      posterTex.flipY = false; // glTF 0..1 planar UVs on MarqueePanel
      posterTex.colorSpace = THREE.SRGBColorSpace;
      posterTex.anisotropy = maxAnisotropy;
      posterTex.needsUpdate = true;
      const posterMat = new THREE.MeshStandardMaterial({
        map: posterTex,
        emissive: new THREE.Color(0xffffff),
        emissiveMap: posterTex,
        emissiveIntensity: spec.requiresPower ? 0.15 : 0.68,
        roughness: 0.25,
        metalness: 0.06,
      });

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

        if (isMarquee) {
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
          }
        }
      });
    }
  }

  // -------------------------------------------------------------------------
  // 3. Swap Mystery Box Pads -> mystery_box.glb + real hinged Lid node
  // -------------------------------------------------------------------------
  if (extProps.mystery_box) {
    for (const pad of built.mysteryBoxPads) {
      const prevLidRotX = pad.lid.rotation.x;

      // Remove procedural chest meshes while keeping weaponMount (beam & light live on pad.group)
      for (let i = pad.boxGroup.children.length - 1; i >= 0; i--) {
        const child = pad.boxGroup.children[i];
        if (child !== pad.weaponMount) {
          pad.boxGroup.remove(child);
        }
      }

      const clone = cloneModelWithUniqueMaterials(extProps.mystery_box);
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
  if (extProps.pack_a_punch) {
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

    const clone = cloneModelWithUniqueMaterials(extProps.pack_a_punch);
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
  if (extProps.tesla_core) {
    const oldTesla =
      built.group.getObjectByName('ProceduralTeslaCore') ??
      built.group.getObjectByName('TeslaCoreModel');
    const tx = oldTesla ? oldTesla.position.x : 0;
    const tz = oldTesla ? oldTesla.position.z : -10;
    if (oldTesla) {
      built.group.remove(oldTesla);
    }

    const clone = cloneModelWithUniqueMaterials(extProps.tesla_core);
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

  // -------------------------------------------------------------------------
  // 6. Swap Armor & Tactical Benches -> armor_bench.glb
  // -------------------------------------------------------------------------
  if (extProps.armor_bench) {
    for (const bench of built.armorBenches) {
      for (let i = bench.group.children.length - 1; i >= 0; i--) {
        const child = bench.group.children[i];
        if (child !== bench.light && child.name !== VIRTUAL_LIGHT_ANCHOR_NAME) {
          bench.group.remove(child);
        }
      }
      const fitted = fitGlbPropToGround(
        extProps.armor_bench,
        1.9,
        `ArmorBenchModel_${bench.def.id}`
      );
      bench.group.add(fitted);
    }
  }

  // -------------------------------------------------------------------------
  // 7. Swap Ammo Cache Crates -> ammo_crate.glb
  // -------------------------------------------------------------------------
  if (extProps.ammo_crate) {
    for (const cache of built.ammoCaches) {
      for (let i = cache.group.children.length - 1; i >= 0; i--) {
        cache.group.remove(cache.group.children[i]);
      }
      const fitted = fitGlbPropToGround(
        extProps.ammo_crate,
        1.5,
        `AmmoCacheModel_${cache.def.id}`
      );
      cache.group.add(fitted);
    }
  }

  // -------------------------------------------------------------------------
  // 8. Swap Crashed Extraction Chopper -> crashed_heli.glb (keeps engine fire!)
  // -------------------------------------------------------------------------
  if (extProps.crashed_heli) {
    const oldHeli =
      built.group.getObjectByName('ProceduralCrashedHeli') ??
      built.group.getObjectByName('CrashedHeliModel');
    const hx = oldHeli ? oldHeli.position.x : 0;
    const hz = oldHeli ? oldHeli.position.z : -35.5;
    if (oldHeli) {
      built.group.remove(oldHeli);
    }
    const fitted = fitGlbPropToGround(extProps.crashed_heli, 6.2, 'CrashedHeliModel');
    fitted.position.set(hx, 0, hz);
    built.group.add(fitted);
  }
}

export function getActiveColliders(built: BuiltMap): AABB[] {
  const active: AABB[] = [...built.staticColliders];
  const openDoorIds = new Set<string>();
  for (const door of built.doors) {
    if (door.isOpen) {
      openDoorIds.add(door.def.id);
    } else {
      active.push(door.collider);
    }
  }
  if (built.ventGrates) {
    for (const vg of built.ventGrates) {
      if (!openDoorIds.has(vg.linkedDoorId)) {
        active.push(vg.collider);
      }
    }
  }
  return active;
}

export function setDoorOpenVisual(door: DoorRuntime, dt: number): void {
  const linkedVents = door.mesh.userData.linkedVentGrates as
    | VentGrateRuntime[]
    | undefined;

  if (!door.isOpen) {
    door.openProgress = 0;
    door.mesh.position.y = 0;
    if (linkedVents) {
      for (const vg of linkedVents) {
        vg.shutter.position.y = 0;
        vg.statusLedMat.color.setHex(0xff2b20);
        vg.statusLedMat.emissive.setHex(0xff2b20);
      }
    }
    return;
  }

  door.openProgress = Math.min(1, door.openProgress + Math.max(0, dt) * 1.45);
  // Smooth ease-out cubic lift into bunker ceiling bulkhead
  const eased = 1 - Math.pow(1 - door.openProgress, 3);
  door.mesh.position.y = eased * (door.def.h - 0.12);

  if (linkedVents) {
    for (const vg of linkedVents) {
      vg.shutter.position.y = eased * vg.openHeight;
      vg.statusLedMat.color.setHex(0x22ff66);
      vg.statusLedMat.emissive.setHex(0x22ff66);
    }
  }
}

export function syncBarrierPlanks(barrier: BarrierWindowRuntime): void {
  const count = Math.max(0, Math.min(barrier.maxPlanks, Math.floor(barrier.planks)));
  for (let i = 0; i < barrier.plankMeshes.length; i++) {
    barrier.plankMeshes[i].visible = i < count;
  }
}
